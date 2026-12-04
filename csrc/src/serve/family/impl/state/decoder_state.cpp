#include <api/family/decoder_state.h>
#include "core/elastic_kv_region.h"

#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace sinfer::family {
namespace {

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

PagedKVCacheLayout plan_cache(LayoutBuilder& builder, std::uint32_t layers, std::uint32_t capacity,
                              std::int32_t kv_heads, std::int32_t head_dim, DType dtype,
                              std::int32_t quant_group, std::int32_t table_rows,
                              std::uint32_t physical_page_groups,
                              const std::vector<std::uint32_t>& skip_layers,
                              std::int32_t indexer_head_dim, bool elastic = false,
                              std::uint32_t physical_page_cap = 0, bool overcommit = false,
                              std::int32_t global_kv_heads = 0,
                              std::int32_t global_head_dim = 0,
                              const std::vector<std::uint32_t>& global_layers = {},
                              DType indexer_dtype = DType::BF16,
                              std::optional<KvLayerRange> owned_layers = std::nullopt,
                              const std::vector<std::int32_t>& layer_windows = {},
                              KvWindowClassSize window_class = {}) {
    if (layers == 0 ||
        layers > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        kv_heads <= 0 || head_dim <= 0 || table_rows <= 0) {
        throw std::invalid_argument("Paged KV cache geometry is invalid");
    }
    const auto owned = owned_layers.value_or(KvLayerRange{0, layers});
    if (owned.first > owned.last || owned.last > layers) {
        throw std::invalid_argument("Paged KV stage layer range is invalid");
    }
    // I8 carries a per-group scale plane pair; FP8_E4M3FN stores raw e4m3 codes
    // with no side planes, so it has the same plane count as BF16 and can be
    // mixed with it layer by layer.
    // A packed FP4 cache (kPagedKVFp4Dtype) is two byte planes a layer as well: its block scales
    // ride in each row.
    const bool grouped = dtype == DType::I8;
    const bool codes   = dtype == DType::FP8_E4M3FN || dtype == kPagedKVFp4Dtype;
    if (dtype == kPagedKVFp4Dtype && head_dim % 16 != 0) {
        throw std::invalid_argument("a packed FP4 KV cache needs a head dim that is a multiple of 16");
    }
    if ((!grouped && !codes && (dtype != DType::BF16 || quant_group != 0)) ||
        (codes && quant_group != 0) ||
        (grouped && (quant_group != kKvQuantGroup || head_dim % quant_group != 0))) {
        throw std::invalid_argument("Paged KV cache dtype or quantization is invalid");
    }
    if (grouped && !skip_layers.empty()) {
        // The int8 pool is homogeneous: its layers own four planes each, so a
        // skipped layer would change the plane stride the views index with.
        throw std::invalid_argument(
            "kv-cache-dtype-skip-layers requires an fp8 cache (int8 is all-or-nothing)");
    }
    for (const std::uint32_t skipped : skip_layers) {
        if (skipped >= layers) {
            throw std::invalid_argument("kv-cache-dtype-skip-layers names layer " +
                                        std::to_string(skipped) + ", but the model has " +
                                        std::to_string(layers) + " full-attention layers");
        }
    }

    const std::uint32_t logical_pages = page_count(capacity);
    if (physical_page_groups < logical_pages) {
        throw std::invalid_argument("Paged KV physical pages are below logical capacity");
    }

    PagedKVPoolSpec pool_spec;
    pool_spec.page_group_count      = physical_page_groups;
    pool_spec.logical_page_capacity = logical_pages;
    pool_spec.table_rows            = table_rows;
    pool_spec.elastic               = elastic;
    pool_spec.physical_page_cap     = elastic ? physical_page_cap : 0;
    pool_spec.overcommit            = elastic && overcommit;
    const std::size_t planes_per_layer =
        (grouped ? 4ULL : 2ULL) + (indexer_head_dim > 0 ? 1ULL : 0ULL);
    pool_spec.planes.reserve(static_cast<std::size_t>(owned.last - owned.first) * planes_per_layer);
    std::vector<DType> layer_dtypes(layers, dtype);
    for (const std::uint32_t skipped : skip_layers) { layer_dtypes[skipped] = DType::BF16; }
    // A second attention geometry sizes the planes of the layers that use it. The plane
    // *count* per layer is unchanged, so the stride the views index with is untouched --
    // only the extent of each plane differs, which is what makes this a contained change.
    std::vector<std::int32_t> layer_kv_heads(layers, kv_heads);
    std::vector<std::int32_t> layer_head_dim(layers, head_dim);
    const bool second_geometry = global_kv_heads > 0 && global_head_dim > 0;
    for (const std::uint32_t global : global_layers) {
        if (global >= layers) {
            throw std::invalid_argument("the global attention geometry names layer " +
                                        std::to_string(global) + ", but the model has " +
                                        std::to_string(layers) + " full-attention layers");
        }
        if (!second_geometry) {
            throw std::invalid_argument(
                "layers are named as using the global attention geometry, but none is stated");
        }
        if (grouped && global_head_dim % quant_group != 0) {
            throw std::invalid_argument(
                "the global attention geometry's head dim is not a multiple of the KV quant group");
        }
        layer_kv_heads[global] = global_kv_heads;
        layer_head_dim[global] = global_head_dim;
    }
    if (!layer_windows.empty() && layer_windows.size() != layers) {
        throw std::invalid_argument("Paged KV layer windows do not cover every full-attention layer");
    }
    bool any_window = false;
    for (std::uint32_t layer = owned.first; layer < owned.last; ++layer) {
        const DType layer_dtype = layer_dtypes[layer];
        const std::int32_t heads = layer_kv_heads[layer];
        const std::int32_t width = layer_head_dim[layer];
        // Every plane of a windowed layer (scales and indexer included) shares its window class
        // pages: the layer's views read them through one block table.
        const std::int32_t window = layer_windows.empty() ? 0 : layer_windows[layer];
        if (window < 0) { throw std::invalid_argument("Paged KV layer window must not be negative"); }
        any_window = any_window || window > 0;
        const std::int32_t row = paged_kv_row_extent(layer_dtype, width);
        pool_spec.planes.push_back({layer_dtype, row, heads, 256, window});
        pool_spec.planes.push_back({layer_dtype, row, heads, 256, window});
        if (grouped) {
            pool_spec.planes.push_back({DType::FP16, width / quant_group, heads, 256, window});
            pool_spec.planes.push_back({DType::FP16, width / quant_group, heads, 256, window});
        }
        // Indexer precision is independent of K/V quantization: rounding selection
        // controls can change which tokens the model attends to.
        if (indexer_head_dim > 0) {
            pool_spec.planes.push_back({indexer_dtype, indexer_head_dim, 1, 256, window});
        }
    }
    if (any_window) {
        pool_spec.window_lane_pages     = window_class.lane_pages;
        pool_spec.window_image_pages    = window_class.image_pages;
        pool_spec.window_forward_tokens = window_class.forward_tokens;
        // M3-C: the pool rounds the transient to its granules and adds one (plan_paged_kv_pool).
        pool_spec.window_elastic        = window_class.elastic;
        pool_spec.window_floor_pages    = window_class.transient_pages;
        pool_spec.window_lane_charge    = window_class.lane_charge;
    }
    return PagedKVCacheLayout{
        .pool        = plan_paged_kv_pool(builder, pool_spec),
        .first_layer = owned.first,
        .layers      = owned.last - owned.first,
        .max_context = capacity,
        .kv_heads    = kv_heads,
        .head_dim    = head_dim,
        .dtype        = dtype,
        .quant_group  = quant_group,
        .indexer_head_dim = indexer_head_dim,
        .layer_dtypes = {layer_dtypes.begin() + owned.first, layer_dtypes.begin() + owned.last},
        .layer_kv_heads = second_geometry ? std::vector<std::int32_t>{
                                              layer_kv_heads.begin() + owned.first,
                                              layer_kv_heads.begin() + owned.last}
                                          : std::vector<std::int32_t>{},
        .layer_head_dim = second_geometry ? std::vector<std::int32_t>{
                                              layer_head_dim.begin() + owned.first,
                                              layer_head_dim.begin() + owned.last}
                                          : std::vector<std::int32_t>{},
        .layer_windows = any_window ? std::vector<std::int32_t>{layer_windows.begin() + owned.first,
                                                                layer_windows.begin() + owned.last}
                                    : std::vector<std::int32_t>{},
    };
}

} // namespace

class DecoderCheckpointStore {
public:
    struct Slot {
        std::uint32_t page;
        LinearAttentionStatePool linear;
        NgramPleStatePool ple;
        std::unique_ptr<CyclicKVCache> dflash;

        Slot(std::uint32_t page_id, DeviceSpan backing, const DecoderCheckpointLayout& layout)
            : page(page_id), linear(backing, layout.linear_attention) {
            if (layout.ple) { ple = NgramPleStatePool(backing, *layout.ple); }
            if (layout.dflash) { dflash = std::make_unique<CyclicKVCache>(backing, *layout.dflash); }
        }
    };

    DecoderCheckpointLayout layout;
    std::unique_ptr<ElasticKvRegion> region;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::uint32_t> free;
    std::size_t peak_bytes = 0;
    std::uint64_t revision = 0;

    DecoderCheckpointStore(const DecoderCheckpointLayout& plan, const PagedKVElasticOptions& options)
        : layout(plan), slots(plan.lanes) {
        if (plan.capacity == 0 || plan.capacity > plan.lanes) {
            throw std::invalid_argument("Invalid conversation checkpoint capacity");
        }
        if (plan.slot_bytes) {
            region = std::make_unique<ElasticKvRegion>(ElasticKvRegionSpec{
                .device = options.device, .fence_stream = options.fence_stream,
                .bytes = plan.reservation_bytes(), .page_count = plan.capacity,
                .granule_pages = 1, .reserve_granules = 0, .cap_pages = plan.capacity,
                .free_bytes_probe = options.free_bytes_probe,
                .planes = {{.offset = 0, .page_bytes = plan.slot_bytes}}});
        }
        for (auto page = plan.capacity; page > 0; --page) { free.push_back(page - 1); }
    }
};

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    DecoderStateLayout layout;
    layout.text_kv = plan_cache(builder, spec.full_attention_layers, spec.capacity, spec.kv_heads,
                                spec.attention_head_dim, spec.kv_dtype, spec.kv_quant_group,
                                spec.kv_table_rows, spec.text_physical_page_groups,
                                spec.kv_skip_layers, spec.indexer_head_dim, spec.elastic_kv,
                                spec.text_physical_page_cap, spec.elastic_kv_overcommit,
                                spec.global_kv_heads, spec.global_attention_head_dim,
                                spec.global_geometry_layers, spec.indexer_dtype, spec.text_kv_layers,
                                spec.layer_windows, spec.window_class);
    if (spec.enable_mtp) {
        layout.mtp_kv = plan_cache(builder, spec.mtp_layers, spec.capacity, spec.kv_heads,
                                   spec.attention_head_dim, spec.kv_dtype, spec.kv_quant_group,
                                   spec.kv_table_rows, spec.mtp_physical_page_groups,
                                   {}, spec.mtp_indexer ? spec.indexer_head_dim : 0,
                                   false, 0, false, 0, 0, {}, spec.indexer_dtype);
    }
    layout.linear_attention = plan_linear_attention_state_pool(builder, spec.linear_attention);
    if (spec.ple) { layout.ple = plan_ngram_ple_state_pool(builder, *spec.ple); }
    return layout;
}

PagedKVCache::PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout,
                           const PagedKVElasticOptions* elastic)
    : pool_(backing, layout.pool, elastic), first_layer_(layout.first_layer),
      layers_(layout.layers), max_context_(layout.max_context),
      kv_heads_(layout.kv_heads), head_dim_(layout.head_dim), dtype_(layout.dtype),
      quant_group_(layout.quant_group), indexer_head_dim_(layout.indexer_head_dim),
      layer_dtypes_(layout.layer_dtypes), layer_kv_heads_(layout.layer_kv_heads),
      layer_head_dim_(layout.layer_head_dim), layer_windows_(layout.layer_windows) {}

PagedKVCacheView::PagedKVCacheView(const PagedKVCache& cache, Tensor block_table,
                                   Tensor window_block_table) noexcept
    : cache_(&cache), block_table_(block_table), window_block_table_(window_block_table) {}

std::uint32_t PagedKVCacheView::max_context() const noexcept {
    return cache_ == nullptr ? 0 : cache_->max_context();
}

PagedKVLayerView PagedKVCacheView::layer_view(std::uint32_t layer) const {
    if (cache_ == nullptr) { throw std::logic_error("Paged KV execution view is empty"); }
    return cache_->layer_view(layer, block_table_, window_block_table_);
}

PagedKVCacheView PagedKVCache::execution_view(const PagedKVAllocation& allocation) const {
    if (!allocation.belongs_to(pool_)) {
        throw std::invalid_argument("Paged KV allocation belongs to another cache pool");
    }
    return PagedKVCacheView(*this, allocation.block_table(),
                            pool_.has_window_class() ? allocation.window_block_table() : Tensor());
}

PagedKVLayerView PagedKVCache::layer_view(std::uint32_t layer, Tensor block_table,
                                          Tensor window_block_table) const {
    if (layer < first_layer_ || layer - first_layer_ >= layers_) {
        throw std::out_of_range("Paged KV layer is outside this stage");
    }
    // A windowed layer's planes are addressed through the window class's table.
    if (layer_windowed(layer)) { block_table = window_block_table; }
    layer -= first_layer_;
    // Only the int8 cache adds scale planes, so it alone widens the stride; an
    // fp8 layer occupies the same two planes a bf16 layer does, which is what
    // lets the two be mixed within one pool.
    const bool grouped       = dtype_ == DType::I8;
    const std::size_t stride =
        (grouped ? 4ULL : 2ULL) + (indexer_head_dim_ > 0 ? 1ULL : 0ULL);
    const std::size_t base   = static_cast<std::size_t>(layer) * stride;
    return PagedKVLayerView{
        .k_pages       = pool_.plane(base),
        .v_pages       = pool_.plane(base + 1),
        .k_scale_pages = grouped ? pool_.plane(base + 2) : Tensor(),
        .v_scale_pages = grouped ? pool_.plane(base + 3) : Tensor(),
        .indexer_pages = indexer_head_dim_ > 0 ? pool_.plane(base + (grouped ? 4ULL : 2ULL)) : Tensor(),
        .block_table   = block_table,
        .head_dim      = layer_head_dim(layer),
        .num_kv_heads  = layer_kv_heads(layer),
        .dtype         = layer_dtype(layer),
        .quant_group   = quant_group_,
    };
}

PagedKVBatchLayerView PagedKVCache::batch_layer_view(std::uint32_t layer) const {
    if (layer < first_layer_ || layer - first_layer_ >= layers_) {
        throw std::out_of_range("Paged KV layer is outside this stage");
    }
    const bool windowed = layer_windowed(layer);
    layer -= first_layer_;
    // Only the int8 cache adds scale planes, so it alone widens the stride; an
    // fp8 layer occupies the same two planes a bf16 layer does, which is what
    // lets the two be mixed within one pool.
    const bool grouped       = dtype_ == DType::I8;
    const std::size_t stride =
        (grouped ? 4ULL : 2ULL) + (indexer_head_dim_ > 0 ? 1ULL : 0ULL);
    const std::size_t base   = static_cast<std::size_t>(layer) * stride;
    return PagedKVBatchLayerView{
        .k_pages       = pool_.plane(base),
        .v_pages       = pool_.plane(base + 1),
        .k_scale_pages = grouped ? pool_.plane(base + 2) : Tensor(),
        .v_scale_pages = grouped ? pool_.plane(base + 3) : Tensor(),
        .indexer_pages = indexer_head_dim_ > 0 ? pool_.plane(base + (grouped ? 4ULL : 2ULL)) : Tensor(),
        .block_tables  = windowed ? pool_.window_block_tables() : pool_.block_tables(),
        .head_dim      = layer_head_dim(layer),
        .num_kv_heads  = layer_kv_heads(layer),
        .dtype         = layer_dtype(layer),
        .quant_group   = quant_group_,
    };
}

std::size_t DecoderStateLayout::kv_payload_bytes() const noexcept {
    return text_kv.payload_bytes() + (mtp_kv ? mtp_kv->payload_bytes() : 0);
}

DecoderState::DecoderState(DeviceSpan backing, const DecoderStateLayout& layout,
                           const PagedKVElasticOptions* elastic)
    : text_kv(backing, layout.text_kv, elastic), linear_attention(backing, layout.linear_attention) {
    if (layout.mtp_kv) { mtp_kv.emplace(backing, *layout.mtp_kv); }
    if (layout.ple) { ple = NgramPleStatePool(backing, *layout.ple); }
}

DecoderState::~DecoderState() = default;

void DecoderState::configure_checkpoints(const DecoderCheckpointLayout& layout,
                                         const PagedKVElasticOptions& options) {
    if (checkpoints_) { throw std::logic_error("Conversation checkpoints already configured"); }
    checkpoints_ = std::make_unique<DecoderCheckpointStore>(layout, options);
    linear_attention.checkpoint_slots.resize(layout.lanes);
    if (!ple.empty()) { ple.checkpoint_slots.resize(layout.lanes); }
}

bool DecoderState::has_checkpoint(std::uint32_t lane) const noexcept {
    return checkpoints_ && lane < checkpoints_->slots.size() && checkpoints_->slots[lane];
}

bool DecoderState::try_acquire_checkpoint(std::uint32_t lane) {
    if (!checkpoints_ || lane >= checkpoints_->slots.size()) {
        throw std::out_of_range("Conversation checkpoint lane is out of range");
    }
    auto& store = *checkpoints_;
    if (store.slots[lane]) { return true; }
    if (store.free.empty()) { return false; }
    const auto page = store.free.back();
    DeviceSpan backing{};
    if (store.region) {
        store.region->acquire_page(static_cast<std::int32_t>(page));
        store.peak_bytes = std::max(store.peak_bytes, store.region->mapped_bytes());
        backing = {static_cast<std::byte*>(store.region->base()) + page * store.layout.slot_bytes,
                   store.layout.slot_bytes};
    }
    try {
        store.slots[lane] = std::make_unique<DecoderCheckpointStore::Slot>(page, backing, store.layout);
    } catch (...) {
        if (store.region) { store.region->release_page(static_cast<std::int32_t>(page)); }
        throw;
    }
    store.free.pop_back();
    ++store.revision;
    linear_attention.checkpoint_slots[lane] = &store.slots[lane]->linear;
    if (!ple.empty()) { ple.checkpoint_slots[lane] = &store.slots[lane]->ple; }
    return true;
}

bool DecoderState::can_acquire_checkpoint(std::uint32_t lane) const noexcept {
    return checkpoints_ && lane < checkpoints_->slots.size() &&
           (checkpoints_->slots[lane] || !checkpoints_->free.empty());
}

std::uint64_t DecoderState::checkpoint_revision() const noexcept {
    return checkpoints_ ? checkpoints_->revision : 0;
}

void DecoderState::release_checkpoint(std::uint32_t lane) noexcept {
    if (!has_checkpoint(lane)) { return; }
    auto& store = *checkpoints_;
    const auto page = store.slots[lane]->page;
    linear_attention.checkpoint_slots[lane] = nullptr;
    if (!ple.empty()) { ple.checkpoint_slots[lane] = nullptr; }
    store.slots[lane].reset();
    if (store.region) { store.region->release_page(static_cast<std::int32_t>(page)); }
    store.free.push_back(page);
    ++store.revision;
}

CyclicKVCache& DecoderState::checkpoint_dflash(std::uint32_t lane) {
    if (!has_checkpoint(lane) || !checkpoints_->slots[lane]->dflash) {
        throw std::logic_error("DFlash conversation checkpoint is not allocated");
    }
    return *checkpoints_->slots[lane]->dflash;
}

std::size_t DecoderState::checkpoint_mapped_bytes() const noexcept {
    return checkpoints_ && checkpoints_->region ? checkpoints_->region->mapped_bytes() : 0;
}

std::size_t DecoderState::checkpoint_reservation_bytes() const noexcept {
    return checkpoints_ ? checkpoints_->layout.reservation_bytes() : 0;
}

std::uint32_t DecoderState::checkpoint_capacity() const noexcept {
    return checkpoints_ && checkpoints_->layout.slot_bytes ? checkpoints_->layout.capacity : 0;
}

std::size_t DecoderState::checkpoint_peak_bytes() const noexcept {
    return checkpoints_ ? std::max(checkpoints_->peak_bytes, checkpoint_mapped_bytes()) : 0;
}

void DecoderState::reset_checkpoint_peak() noexcept {
    if (checkpoints_) { checkpoints_->peak_bytes = checkpoint_mapped_bytes(); }
}

void DecoderState::flush_checkpoint_releases() {
    if (checkpoints_ && checkpoints_->region) {
        checkpoints_->region->flush_reserve_release();
        checkpoints_->region->wait_idle();
    }
}

void DecoderState::copy_state_slot(std::int32_t src, std::int32_t dst, cudaStream_t stream) {
    static const bool trace = std::getenv("SUROGATE_SERVE_ROUND_TRACE") != nullptr;
    if (trace) { std::fprintf(stderr, "round-trace: copy_state_slot %d -> %d\n", src, dst); }
    linear_attention.copy_slot(src, dst, stream);
    if (!ple.empty()) { ple.copy_slot(src, dst, stream); }
}

void DecoderState::reset_state_slot(std::int32_t slot, cudaStream_t stream) {
    static const bool trace = std::getenv("SUROGATE_SERVE_ROUND_TRACE") != nullptr;
    if (trace) { std::fprintf(stderr, "round-trace: reset_state_slot %d\n", slot); }
    linear_attention.zero_slot(slot, stream);
    if (!ple.empty()) { ple.reset_slot(slot, stream); }
}

PagedKVCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const PagedKVCache* DecoderState::mtp_cache() const noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

} // namespace sinfer::family
