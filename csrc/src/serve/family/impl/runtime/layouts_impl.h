#include <filesystem>
#include "family/impl/runtime/instance.h"
#include "family/impl/runtime/layouts.h"
#include "family/impl/runtime/kv_precision.h"
#include "family/impl/runtime/cache_layers.h"
#include "family/impl/runtime/attention_workspace.h"
#include "family/impl/adaptive_dflash.h"
#include "family/impl/runtime/residual_policy.h"
#include "family/impl/runtime/visit_round.h"
#include "family/impl/runtime/dspark_round.h"
#include "api/ops/batch_invariant.h"
#include "ops/linear/marlin/marlin_plane.h"
#include "family/impl/runtime/linear_state_slots.h"
#include "family/impl/runtime/vision_context.h"
#include "api/ops/qsa_indexer.h"
#include "api/ops/gqa_workspace.h"
#include "family/impl/runtime/workspace_recipe.h"

#include "core/device.h"
#include "api/ops/gated_delta_net.h"
#include "api/ops/gdn_gating_proj.h"
#include "api/ops/gdn_input_proj.h"
#include "api/ops/linear_add.h"
#include "api/ops/linear_swiglu.h"
#include "api/family/round_state.h"
#include "api/ops/sampling.h"
#include "api/ops/speculative_round.h"
#include "api/ops/gqa_attention.h"
#include "api/ops/bidirectional_gqa_attention.h"
#include "api/ops/swa.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {
namespace {

/// How many of a checkpoint's layers attend, and how many are linear.
///
/// The same question `ModelConfig` answers, and it has to be answered the same way: from the
/// artifact's schedule where it declares one, and from the target's compiled period otherwise.
/// Counting these two differently is how a state pool comes to be sized for a layer inventory
/// the runtime does not have.
[[nodiscard]] inline std::int32_t geometry_full_attention_layers(const family::TextGeometry& g) {
    std::int32_t count = 0;
    for (std::int32_t layer = 0; layer < g.layers; ++layer) {
        const bool attends = g.layer_attends(layer);
        // A layer that shares an earlier layer's keys and values holds no planes of its own,
        // so it is not one of the cache's layers. The Gemma 4 E-series ends in a run of
        // twenty such layers out of thirty-five; sizing the pool for all of them would
        // reserve 57 % more cache than the model can use.
        count += (attends && g.layer_owns_kv(layer)) ? 1 : 0;
    }
    return count;
}

[[nodiscard]] inline std::int32_t geometry_gdn_layers(const family::TextGeometry& g) {
    return g.linear_layer_count();
}

[[nodiscard]] inline bool geometry_layer_is_windowed(const family::TextGeometry& g,
                                                     std::int32_t layer) {
    return g.layer_is_windowed(layer);
}

/// The full-attention layers that attend at the *second* geometry, in the numbering the KV
/// pool uses -- which counts only attending layers, so it is not the model layer index on a
/// hybrid stack. Empty unless the model states two geometries, which is every family but
/// Gemma 4.
[[nodiscard]] inline std::vector<std::uint32_t>
geometry_global_geometry_layers(const family::TextGeometry& g) {
    std::vector<std::uint32_t> out;
    if (!g.has_global_attention_geometry()) { return out; }
    std::uint32_t kv_layer = 0;
    for (std::int32_t layer = 0; layer < g.layers; ++layer) {
        const bool attends = g.layer_attends(layer);
        // Owners only, in the same order and by the same rule the pool is built with.
        if (!attends || !g.layer_owns_kv(layer)) { continue; }
        if (!geometry_layer_is_windowed(g, layer)) { out.push_back(kv_layer); }
        ++kv_layer;
    }
    return out;
}

/// Window-bounded KV pages (window-bounded KV design):
/// on unless SUROGATE_SERVE_KV_WINDOW_PAGING=0, which keeps every windowed layer on full-context
/// pages as before (the A/B for token identity).
[[nodiscard]] inline bool kv_window_paging_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("SUROGATE_SERVE_KV_WINDOW_PAGING");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

/// The sliding window of each KV-owning attention layer, in the pool's numbering (0 = whole
/// context), or empty when no layer has one -- which leaves the pool exactly as it was. The
/// window is the one attention runs with (layer_sliding_window, residual_policy.h), so a page the
/// kernels can read is never released. A target whose KV planes are not one per layer (Inkling's
/// per-visit planes) states them itself: `static std::vector<std::int32_t> kv_layer_windows(g)`.
template <class V>
[[nodiscard]] std::vector<std::int32_t> variant_kv_layer_windows(const family::TextGeometry& g) {
    if (!kv_window_paging_enabled()) { return {}; }
    std::vector<std::int32_t> out;
    if constexpr (requires { V::kv_layer_windows(g); }) {
        out = V::kv_layer_windows(g);
    } else {
        for (std::int32_t layer = 0; layer < g.layers; ++layer) {
            if (!g.layer_attends(layer) || !g.layer_owns_kv(layer)) { continue; }
            out.push_back(layer_sliding_window(layer, g));
        }
    }
    const bool any = std::any_of(out.begin(), out.end(), [](std::int32_t w) { return w > 0; });
    return any ? out : std::vector<std::int32_t>{};
}

} // namespace

namespace {

[[nodiscard]] constexpr std::size_t round_up_256(std::size_t bytes) noexcept {
    return (bytes + 255U) & ~static_cast<std::size_t>(255U);
}

template <class V>
inline constexpr bool has_glm_indexer_v = requires { V::has_glm_indexer; };
template <class V>
inline constexpr bool has_qsa_indexer_v = requires { V::has_qsa_indexer; };
/// A per-token sparse-attention indexer the target runs itself (NemoChonk's DSA): BF16 keys of
/// geometry.indexer_head_dim beside each attention layer's K/V, the MTP layer's included.
template <class V>
inline constexpr bool has_dsa_indexer_v = requires { V::has_dsa_indexer; };

// QSA indexer width of the target (design/INFERENCE.md, phase 4), or 0 when the model has no
// indexer: the KV cache then carries one extra BF16 plane per full-attention layer.
// Transient bytes one full-attention layer's QSA indexer needs for `tokens` columns over a
// history of `keys` cells; zero for a target without an indexer.
template <class V>
[[nodiscard]] std::size_t variant_indexer_workspace_bytes(const family::TextGeometry& g, std::int32_t tokens,
                                                          std::int32_t keys) noexcept {
    if constexpr (requires { V::has_glm_indexer; }) {
        return V::indexer_workspace_capacity_bytes(g, tokens, keys);
    } else if constexpr (!requires { V::has_qsa_indexer; }) {
        (void)tokens;
        (void)keys;
        return 0;
    } else {
        const auto columns = static_cast<std::size_t>(std::max(tokens, 1));
        const auto width   = static_cast<std::size_t>(g.indexer_head_dim);
        const auto heads   = static_cast<std::size_t>(g.indexer_heads);
        const std::size_t raw_keys  = round_up_256(columns * width * sizeof(std::uint16_t));
        const std::size_t queries   = round_up_256(columns * width * heads * sizeof(std::uint16_t));
        const ops::QsaIndexerGeometry geometry{.head_dim   = g.indexer_head_dim,
                                               .heads      = g.indexer_heads,
                                               .block      = g.indexer_block,
                                               .top_k      = g.indexer_top_k,
                                               .rotary_dim = 0,
                                               .rope_theta = 0.0F,
                                               .rms_eps    = 0.0F};
        // The mask, and the per-tile block lists a one-sequence chunk carries beside it.
        const std::size_t mask =
            round_up_256(static_cast<std::size_t>(ops::qsa_block_mask_words(keys, g.indexer_block)) *
                         columns * sizeof(std::int32_t)) +
            ops::qsa_tile_union_bytes(static_cast<std::int32_t>(columns), keys, g.indexer_block);
        const std::size_t scores =
            ops::qsa_indexer_select_workspace_capacity_bytes(static_cast<std::int32_t>(columns),
                                                             keys, geometry);
        const auto positions = round_up_256(columns * 3 * sizeof(std::int32_t));
        return raw_keys + 2 * queries + mask + std::max(scores, positions);
    }
}


constexpr std::size_t kMiB        = 1024ULL * 1024ULL;

/// One DFlash graph topology class's memory allowance: the target's measured bound for its own DSpark rounds when it
/// states one (`dflash_graph_allowance_per_class_bytes`, inkling2) and serves DSpark, else the family's 64 / 96 MiB --
/// also for a DSpark-capable target that serves a DFlash checkpoint, whose rounds are the family's.
template <class V>
[[nodiscard]] std::uint64_t dflash_graph_class_allowance_bytes(const TextGeometry& geometry,
                                                               std::uint64_t final_visible) {
    if constexpr (requires { V::dflash_graph_allowance_per_class_bytes; }) {
        if (family::dspark_drafter<V>(geometry)) { return V::dflash_graph_allowance_per_class_bytes; }
    } else {
        (void)geometry;
    }
    return (final_visible <= 4096 ? 64ULL : 96ULL) * kMiB;
}
constexpr std::size_t kArenaAlign = 256ULL;

enum class GdnWorkspacePath : std::uint8_t {
    Prefill,
    Snapshot,
    ReplayRecord,
};

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

/// The storage a request for `Auto` resolves to for this geometry on a device of compute
/// capability `sm`: BF16 when every layer is attention or the device is Hopper, e4m3 when
/// linear-attention layers carry the stack elsewhere. KvCacheStorage::Auto documents the
/// measurements behind the split.
KvCacheStorage resolve_kv_storage(KvCacheStorage storage, const family::TextGeometry& geometry,
                                  int sm) {
    if (storage != KvCacheStorage::Auto) { return storage; }
    // A target that states its own default (Inkling-2: unit-scale e4m3, as its reference serves it).
    if (family::kv_storage_fp8_default<Variant>()) { return KvCacheStorage::Fp8E4M3; }
    return geometry_gdn_layers(geometry) == 0 || sm == 90 ? KvCacheStorage::BFloat16
                                                          : KvCacheStorage::Fp8E4M3;
}

DType kv_storage_dtype(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16: return DType::BF16;
    case KvCacheStorage::Int8Group64: return DType::I8;
    case KvCacheStorage::Fp8E4M3: return DType::FP8_E4M3FN;
    case KvCacheStorage::Fp4E2M1: return kPagedKVFp4Dtype;
    case KvCacheStorage::Auto: break; // resolved against the geometry before this
    }
    throw std::invalid_argument("KV cache storage must be resolved before it is a dtype");
}

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

template <class ProfileAllowance>
std::size_t graph_topology_allowance(const std::vector<GraphExecutionProfile>& profiles,
                                     ProfileAllowance&& profile_allowance, const char* label) {
    std::vector<std::pair<std::uint32_t, std::size_t>> classes;
    for (const GraphExecutionProfile profile : profiles) {
        const std::size_t allowance = profile_allowance(profile);
        const auto existing = std::find_if(classes.begin(), classes.end(), [&](const auto& entry) {
            return entry.first == profile.topology_class;
        });
        if (existing == classes.end()) {
            classes.emplace_back(profile.topology_class, allowance);
        } else {
            existing->second = std::max(existing->second, allowance);
        }
    }

    std::size_t total = 0;
    for (const auto& [topology_class, allowance] : classes) {
        (void)topology_class;
        total = checked_add(total, allowance, label);
    }
    return total;
}

TensorLayout add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

/// A speculative round's verify writes the PLE state after each of its columns, so a round
/// that rejects some can commit the state its last accepted column left.
std::optional<NgramPleStatePoolSpec> speculative_ple_spec(std::optional<NgramPleStatePoolSpec> spec,
                                                          const SequencePlanImpl& plan) {
    if (spec && plan.speculative_backend != SpeculativeBackend::None) {
        spec->snapshot_width = static_cast<std::int32_t>(plan.draft_window + 1U);
    }
    return spec;
}

PersistentLayout persistent_layout(const SequencePlanImpl& plan) {
    const std::int32_t linear_state_slots =
        LinearStateSlots::state_slot_count(plan.max_concurrency);
    const auto effective_prefill_chunk =
        static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity));
    const std::uint32_t logical_pages  = page_count(plan.capacity);
    // The Main pool's laid-out span; every other consumer of the physical count (MTP, DFlash,
    // the reservation) uses plan.main_page_groups, the cap.
    const std::uint32_t physical_pages = plan.main_page_virtual != 0 ? plan.main_page_virtual
                                                                     : plan.main_page_groups;
    const std::uint64_t mtp_extra_pages =
        plan.features.mtp()
            ? static_cast<std::uint64_t>(plan.max_concurrency) *
                  ((static_cast<std::uint64_t>(plan.draft_window - 1U) + kPagedKVPageSize - 1U) /
                   static_cast<std::uint32_t>(kPagedKVPageSize))
            : 0ULL;
    const std::uint32_t mtp_physical_pages = static_cast<std::uint32_t>(
        checked_i32(static_cast<std::uint64_t>(plan.main_page_groups) + mtp_extra_pages,
                    "MTP Paged KV physical pages exceed int32"));
    // Window class of the text pool: a constant, so the capacity curve stays affine in the
    // full-context pages, and its stride counts only the planes that keep the whole context.
    std::vector<std::int32_t> layer_windows = variant_kv_layer_windows<Variant>(plan.geometry);
    // Extra text-pool planes a target appends after its own (DSpark's draft KV, family/impl/runtime/dspark_round.h),
    // with their windows; empty for every other target, which leaves the pool exactly as it was.
    // A pipeline puts them on the LAST stage only (the drafter runs beside the head; 2-card 1M).
    const bool stage_holds_last_layer =
        plan.pipeline_stage_last == 0 || plan.pipeline_stage_last >= static_cast<std::int32_t>(plan.geometry.layers);
    const std::vector<std::int32_t> extra_kv_planes =
        stage_holds_last_layer ? family::variant_extra_kv_planes<Variant>(plan.geometry, plan.features)
                               : std::vector<std::int32_t>{};
    if (!layer_windows.empty()) {
        layer_windows.insert(layer_windows.end(), extra_kv_planes.begin(), extra_kv_planes.end());
    }
    KvWindowClassSize window_class;
    if (!layer_windows.empty()) {
        const auto window_tokens =
            static_cast<std::uint32_t>(*std::max_element(layer_windows.begin(), layer_windows.end()));
        static const std::uint32_t image_windows = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_KV_WINDOW_IMAGES");
            return raw ? static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10)) : 8U;
        }();
        // A pipeline stage holds one round per micro-batch group in flight (PipelineProgram:
        // one group per stage unless SUROGATE_SERVE_PIPELINE_GROUPS says otherwise); 4 covers
        // the 2- and 4-card splits, the env value any other.
        const bool stage = !(plan.pipeline_stage_first == 0 && plan.pipeline_stage_last == 0) &&
                           (plan.pipeline_stage_first > 0 || plan.pipeline_stage_last < plan.geometry.layers);
        std::uint32_t rounds = 1;
        if (stage) {
            const char* raw = std::getenv("SUROGATE_SERVE_PIPELINE_GROUPS");
            const long groups = raw != nullptr && *raw != '\0' ? std::strtol(raw, nullptr, 10) : 0;
            rounds = std::min(plan.max_concurrency, groups >= 1 ? static_cast<std::uint32_t>(groups) : 4U);
        }
        window_class = plan_kv_window_class(window_tokens, plan.max_concurrency,
                                            static_cast<std::uint32_t>(effective_prefill_chunk),
                                            image_windows, rounds);
        if (plan.kv_window_elastic && plan.elastic_kv) {
            // M3-C (KV-lever design C): the static bound above becomes the virtual
            // span; the device holds the round transient (+ a granule) and what holders are charged.
            window_class.elastic         = true;
            window_class.lane_charge     = kv_window_lane_charge(window_tokens);
            const std::uint32_t steady   = plan.max_concurrency * window_class.lane_charge;
            window_class.transient_pages = window_class.lane_pages > steady ? window_class.lane_pages - steady : 1U;
        }
    }
    LayoutBuilder builder;
    PersistentLayout out;
    out.decoder = family::plan_decoder_state(
        builder, family::DecoderStateSpec{
                     .full_attention_layers     = static_cast<std::uint32_t>(
                         geometry_full_attention_layers(plan.geometry) +
                         static_cast<std::int32_t>(extra_kv_planes.size())),
                     .text_kv_layers = [&] {
                         family::KvLayerRange range = family::detail::stage_kv_layers(
                             plan.geometry, plan.pipeline_stage_first, plan.pipeline_stage_last);
                         range.last += static_cast<std::uint32_t>(extra_kv_planes.size());
                         return range;
                     }(),
                     .mtp_layers                = plan.geometry.mtp_layers,
                     .capacity                  = plan.capacity,
                     .kv_heads                  = plan.geometry.kv_heads,
                     .attention_head_dim        = plan.geometry.head_dim,
                     .global_kv_heads           = plan.geometry.global_kv_heads,
                     .global_attention_head_dim = plan.geometry.global_head_dim,
                     .global_geometry_layers    = geometry_global_geometry_layers(plan.geometry),
                     .kv_dtype                  = plan.kv_dtype,
                     .kv_quant_group            = plan.kv_quant_group,
                     .indexer_head_dim          = has_glm_indexer_v<Variant>
                         ? plan.geometry.indexer_head_dim * 3
                         : has_qsa_indexer_v<Variant>
                               ? ops::kQsaIndexerStorageHeadDim : plan.geometry.indexer_head_dim,
                     .indexer_dtype = has_glm_indexer_v<Variant> ? DType::FP32 : DType::BF16,
                     .mtp_indexer = has_glm_indexer_v<Variant> || has_dsa_indexer_v<Variant>,
                     .kv_skip_layers            = plan.kv_skip_layers,
                     .enable_mtp                = plan.features.mtp(),
                     .elastic_kv                = plan.elastic_kv,
                     .kv_table_rows             = static_cast<std::int32_t>(plan.max_concurrency),
                     .text_physical_page_groups = physical_pages,
                     .text_physical_page_cap    = plan.elastic_kv ? plan.main_page_groups : 0U,
                     .elastic_kv_overcommit     = plan.elastic_kv && plan.elastic_kv_overcommit,
                     .mtp_physical_page_groups  = mtp_physical_pages,
                     .layer_windows             = std::move(layer_windows),
                     .window_class              = window_class,
                     // A visit-schedule target keeps its per-visit conv state in this pool
                     // (family/impl/runtime/visit_round.h); every other target's spec is unchanged.
                     .linear_attention = [&]() -> LinearAttentionStatePoolSpec {
                         if constexpr (family::visit_schedule<Variant>()) {
                             return family::visit_state_spec_if<Variant>(plan.geometry, linear_state_slots);
                         } else {
                             return LinearAttentionStatePoolSpec
                             {
                                 .layers         = geometry_gdn_layers(plan.geometry),
                                 // A short convolution runs over the residual width itself and
                                 // carries no recurrent image; a delta net convolves its own fused
                                 // q|k|v and the recurrent matrix is the mixer. One pool, two
                                 // shapes, and the mixer kind is what tells them apart.
                                 .conv_channels  = schedule::kLinearMixer == family::LinearMixer::ShortConv
                                                       ? plan.geometry.hidden
                                                       : plan.geometry.convolution_dim(),
                                 .conv_width     = plan.geometry.gdn_conv_state_width(),
                                 .value_heads    = schedule::kLinearMixer == family::LinearMixer::ShortConv
                                                       ? 0
                                                       : plan.geometry.gdn_value_heads,
                                 .value_head_dim = schedule::kLinearMixer == family::LinearMixer::ShortConv
                                                       ? 0
                                                       : plan.geometry.gdn_value_head_dim,
                                 .key_head_dim   = schedule::kLinearMixer == family::LinearMixer::ShortConv
                                                       ? 0
                                                       : plan.geometry.gdn_key_head_dim,
                                 .slot_count     = linear_state_slots,
                                 .conv_dtype     = DType::BF16,
                             };
                         }
                     }(),
                     .ple = speculative_ple_spec(
                         ResidualHooks<Variant>::ple_state_spec(plan.geometry, linear_state_slots),
                         plan),
                 });
    LayoutBuilder checkpoint_builder;
    auto checkpoint_linear = out.decoder.linear_attention.spec;
    checkpoint_linear.slot_count = 1;
    out.checkpoints.linear_attention =
        plan_linear_attention_state_pool(checkpoint_builder, checkpoint_linear);
    if (out.decoder.ple) {
        auto checkpoint_ple = out.decoder.ple->spec;
        checkpoint_ple.slot_count     = 1;
        checkpoint_ple.snapshot_width = 0;
        out.checkpoints.ple = plan_ngram_ple_state_pool(checkpoint_builder, checkpoint_ple);
    }
    // A visit-schedule target keeps (and folds) its own linear state: no ReplaySSM records.
    if (plan.speculative_backend != SpeculativeBackend::None && geometry_gdn_layers(plan.geometry) > 0 &&
        !family::visit_schedule<Variant>()) {
        out.replay_records = plan_gdn_replay_records(
            builder, GdnReplayRecordSpec{
                         .layers          = geometry_gdn_layers(plan.geometry),
                         .record_capacity =
                             static_cast<std::int32_t>(decode_batch_capacity(plan.max_concurrency, plan.speculative_backend)),
                         .width           = static_cast<std::int32_t>(plan.draft_window + 1U),
                         .conv_channels   = plan.geometry.convolution_dim(),
                         .qk_heads        = plan.geometry.gdn_key_heads,
                         .value_heads     = plan.geometry.gdn_value_heads,
                         .key_dim         = plan.geometry.gdn_key_head_dim,
                         .value_dim       = plan.geometry.gdn_value_head_dim,
                         // A per-channel forget gate records a plane where a per-head one
                         // records a pair; the spec says which, and the fold reads it back.
                         .diagonal_gate =
                             family::linear_mixer_gate_is_per_channel(schedule::kLinearMixer),
                         // MTP and DFlash defer each round's fold into the lane's next verify
                         // (gated delta net only; DFlash on one device, not across pipeline
                         // stages): SUROGATE_SERVE_DEFER_GDN_FOLD=0 folds every round instead.
                         .pending_slots =
                             (plan.speculative_backend == SpeculativeBackend::Mtp ||
                              (plan.speculative_backend == SpeculativeBackend::DFlash &&
                               plan.pipeline_stage_first == 0 && plan.pipeline_stage_last == 0)) &&
                                     !family::linear_mixer_gate_is_per_channel(schedule::kLinearMixer) &&
                                     deferred_gdn_fold_enabled()
                                 ? static_cast<std::int32_t>(plan.max_concurrency)
                                 : 0,
                     });
    }
    // A visit-schedule target's verify records, planned so --kv-capacity auto counts them (were a DeviceBuffer).
    if constexpr (family::visit_schedule<Variant>()) {
        if (plan.speculative_backend != SpeculativeBackend::None) {
            const LinearAttentionStatePoolSpec state = family::visit_state_spec_if<Variant>(plan.geometry, linear_state_slots);
            const auto channels = static_cast<std::size_t>(state.conv_channels);
            const auto visits   = static_cast<std::size_t>(state.layers);
            const auto width    = static_cast<std::size_t>(plan.draft_window + 1U);
            const auto rows     = static_cast<std::size_t>(decode_batch_capacity(plan.max_concurrency, plan.speculative_backend));
            const std::size_t old_bytes = (channels * 3 * visits * rows * 2 + 255) & ~std::size_t{255};
            out.visit_records = builder.add(old_bytes + channels * width * visits * rows * 2, 256, "visit records");
        }
        if (const std::size_t state = family::visit_target_state_bytes_if<Variant>(); state > 0) {
            out.visit_target_state = builder.add(state, 256, "visit target state");
        }
    }
    if constexpr (Variant::supports_dflash) {
        if (plan.features.dflash()) {
            DFlashPersistentLayout& dflash = out.dflash.emplace();
            dflash.geometry = plan.geometry.dflash;
            const DType draft_kv_dtype =
                plan.kv_dtype == DType::FP8_E4M3FN ? DType::FP8_E4M3FN : DType::BF16;
            dflash.local = plan_cyclic_kv_cache(
                builder, plan.geometry.dflash.local_layers, plan.geometry.dflash.local_capacity,
                plan.geometry.dflash.kv_heads, plan.geometry.dflash.head_dim,
                static_cast<std::int32_t>(plan.max_concurrency), draft_kv_dtype);
            out.checkpoints.dflash = plan_cyclic_kv_cache(
                checkpoint_builder, plan.geometry.dflash.local_layers, plan.geometry.dflash.local_capacity,
                plan.geometry.dflash.kv_heads, plan.geometry.dflash.head_dim,
                1, draft_kv_dtype);
            if (plan.geometry.dflash.local_layers < plan.geometry.dflash.layers) {
                PagedKVPoolSpec full_pool{
                    .page_group_count      = plan.main_page_groups,
                    .logical_page_capacity = logical_pages,
                    .table_rows            = static_cast<std::int32_t>(plan.max_concurrency),
                    .plane_order           = PagedKVPlaneOrder::HeadMajor,
                    .planes =
                        {
                            {draft_kv_dtype, plan.geometry.dflash.head_dim,
                             plan.geometry.dflash.kv_heads, 256},
                            {draft_kv_dtype, plan.geometry.dflash.head_dim,
                             plan.geometry.dflash.kv_heads, 256},
                        },
                };
                dflash.full = family::PagedKVCacheLayout{
                    .pool        = plan_paged_kv_pool(builder, full_pool),
                    .layers      = 1,
                    .max_context = plan.capacity,
                    .kv_heads    = plan.geometry.dflash.kv_heads,
                    .head_dim    = plan.geometry.dflash.head_dim,
                    .dtype       = draft_kv_dtype,
                    .quant_group = 0,
                };
            }
            const auto feature_columns = plan.pipeline_stage_last > 0
                ? std::max(effective_prefill_chunk,
                    static_cast<std::int32_t>(decode_batch_capacity(plan.max_concurrency, plan.speculative_backend) * (plan.draft_window + 1U)))
                : effective_prefill_chunk;
            dflash.prefill_features = add_tensor(
                builder, DType::BF16, {plan.geometry.dflash.feature_rows, feature_columns},
                "DFlash prefill target features");
            dflash.prefill_positions = add_tensor(builder, DType::I32, {effective_prefill_chunk},
                                                  "DFlash prefill target positions");
            dflash.pending_features  = add_tensor(builder, DType::BF16,
                                                  {plan.geometry.dflash.feature_rows,
                                                   static_cast<std::int32_t>(plan.draft_window + 1U),
                                                   static_cast<std::int32_t>(plan.max_concurrency)},
                                                  "DFlash pending target features");
            if (family::dspark_drafter<Variant>(plan.geometry)) {
                // DSpark: each lane's Markov feature (mix row 3 of its last committed column), read by the proposal.
                dflash.dspark_f_rnn = add_tensor(builder, DType::BF16,
                                                 {plan.geometry.dflash.hidden,
                                                  static_cast<std::int32_t>(plan.max_concurrency)},
                                                 "DSpark per-lane Markov feature");
            }
        }
    }

    // A trunk-block draft head folds into the wide residual and hands it back, so the hidden
    // that crosses a round boundary -- into the head, into the continuation store, out of the
    // verify -- is the residual, not the model width. Identical for every other family, whose
    // residual is its hidden.
    const std::int32_t round_hidden =
        plan.features.mtp() && mtp_block_is_trunk_layer<Variant>() ? plan.geometry.residual
                                                                   : plan.geometry.hidden;
    out.round = family::begin_round_state_layout(
        builder, family::RoundStateSpec{.hidden         = round_hidden,
                                         .output_rows    = plan.geometry.output_rows,
                                         .batch_capacity = decode_batch_capacity(plan.max_concurrency, plan.speculative_backend),
                                         .draft_window   = plan.draft_window,
                                         .enable_mtp     = plan.features.mtp(),
                                         .enable_dflash  = plan.features.dflash(),
                                         .logits_dtype   = family::logits_dtype<Variant>()});
    out.prefill_hidden = add_tensor(
        builder, DType::BF16, {round_hidden, effective_prefill_chunk}, "step prefill hidden");
    family::complete_round_state_layout(builder, out.round);
    const auto i32 = [&](std::size_t n, const char* label) {
        return add_tensor(builder, DType::I32, {static_cast<std::int32_t>(n)}, label);
    };
    out.token_counts =
        add_tensor(builder, DType::I32,
                   {plan.geometry.token_domain, static_cast<std::int32_t>(plan.max_concurrency)},
                   "sampling token counts");
    out.token_bitmask = add_tensor(builder, DType::I32,
        {(plan.geometry.token_domain + 31) / 32, static_cast<std::int32_t>(plan.max_concurrency)},
        "sampling allowed tokens");
    if (plan.draft_window > 0) {
        out.speculative_token_bitmask = add_tensor(builder, DType::I32,
            {(plan.geometry.token_domain + 31) / 32, static_cast<int32_t>(plan.draft_window + 1),
             static_cast<int32_t>(decode_batch_capacity(plan.max_concurrency, plan.speculative_backend))}, "speculative allowed tokens");
    }
    out.logit_bias = add_tensor(builder, DType::FP32,
        {plan.geometry.token_domain, static_cast<std::int32_t>(plan.max_concurrency)},
        "sampling logit bias");
    const auto config_words = static_cast<std::int32_t>(
        (sizeof(ops::SamplingConfig) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t));
    out.sampling_config = add_tensor(
        builder, DType::I32, {config_words, static_cast<std::int32_t>(plan.max_concurrency)},
        "sampling config");
    // These carry a lane's hidden from one round to the next, which is where a trunk-block
    // draft head reads its `h` from -- so they widen with the round's hidden.
    const std::int32_t persistent_hidden =
        plan.features.mtp() && mtp_block_is_trunk_layer<Variant>() ? plan.geometry.residual
                                                                   : plan.geometry.hidden;
    out.tail_hidden = add_tensor(
        builder, DType::BF16, {persistent_hidden, static_cast<std::int32_t>(plan.max_concurrency)},
        "tail hidden");
    out.rewrite_checkpoint_hidden = add_tensor(
        builder, DType::BF16, {persistent_hidden, static_cast<std::int32_t>(plan.max_concurrency)},
        "rewrite checkpoint hidden");
    out.bytes = builder.finish(kArenaAlign, "persistent layout");
    out.checkpoints.slot_bytes = checkpoint_builder.finish(kElasticKvGranuleBytes, "conversation snapshot");
    out.checkpoints.lanes = plan.max_concurrency;
    // One turn checkpoint per lane. A retained conversation on a model with recurrent state can
    // resume from its checkpoint when the next prompt does not extend it token for token (the
    // template drops the turn's thinking once a new user message arrives, re-renders a tool
    // call, or trims a reply's whitespace); a lane without one prefills the whole conversation
    // again. The budget was an eighth of one context's KV, which gave the 35B Qwen3.5-MoE seven
    // checkpoints for sixteen lanes at a 200k context with FP8 KV, and one at 32k. Eight agents
    // on a DGX Spark then recomputed four 100k-token conversations in 160 turns; one per lane,
    // none. A checkpoint costs what the lane's live recurrent state does (32 MiB there) and is
    // mapped only while a lane holds one; the count does not depend on the KV capacity, so the
    // memory curve stays affine.
    // SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=N keeps fewer (at least one) where memory is short.
    out.checkpoints.capacity = plan.max_concurrency;
    if (out.checkpoints.slot_bytes) {
        static const std::uint32_t limit = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_CONVERSATION_CHECKPOINTS");
            return raw ? static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10)) : 0U;
        }();
        if (limit != 0) {
            out.checkpoints.capacity = std::min(limit, plan.max_concurrency);
        }
    }
    out.kv_payload_bytes =
        out.decoder.kv_payload_bytes() + (out.dflash ? out.dflash->kv_payload_bytes() : 0);
    // The reservation charges the planes' exact bytes, which grow linearly with the page
    // count as the capacity curve requires; the padded span the region reserves (each plane
    // on a mapping quantum) is virtual and at most one granule wider. The region commits its
    // cap in whole granules, though, up to one granule past the cap's pages, so that last
    // granule is charged too: one granule less a page, a constant that keeps the curve affine.
    if (out.decoder.text_kv.pool.spec.elastic) {
        // The full-context planes only: window-class planes sit in the arena (a constant).
        std::size_t full_plane_bytes = 0;
        for (const auto& plane : out.decoder.text_kv.pool.planes) {
            if (plane.spec.window == 0) { full_plane_bytes += plane.storage.region.bytes; }
        }
        const std::size_t per_page = full_plane_bytes / physical_pages;
        const std::uint32_t granule = std::max(out.decoder.text_kv.pool.elastic_granule_pages, 1U);
        out.elastic_plane_bytes =
            per_page * (static_cast<std::size_t>(plan.main_page_groups) + granule - 1U);
        // M3-C: an elastic window class's floor (whole granules) is held for the engine's life;
        // its other pages come out of the main pages above through the ledger. A constant.
        const auto& text_pool = out.decoder.text_kv.pool;
        if (text_pool.spec.window_elastic && text_pool.window_elastic_bytes != 0) {
            std::size_t window_page_bytes = 0;
            for (const auto& plane : text_pool.planes) {
                if (plane.spec.window > 0) { window_page_bytes += plane.storage.region.bytes / plane.storage.shape[3]; }
            }
            out.elastic_plane_bytes += window_page_bytes * text_pool.spec.window_floor_pages;
            // The charge as the pool computes it (one page's stride summed over the window planes,
            // over the same sum for the full-context planes, rounded up; PagedKVPool's
            // window_page_bytes_ / main_page_bytes_): the capacity curve adds it per lane
            // (make_sequence_planner_impl). Not from the region bytes: a plane's storage is
            // rounded up to whole granules, so bytes / pages depends on the page count.
            std::size_t window_stride = 0, main_stride = 0;
            for (const auto& plane : text_pool.planes) {
                if (plane.spec.leading_extent <= 0 || plane.spec.head_extent <= 0) { continue; }
                const std::size_t stride = static_cast<std::size_t>(
                    Tensor(nullptr, plane.spec.dtype,
                           {plane.spec.leading_extent, static_cast<std::int32_t>(kPagedKVPageSize),
                            plane.spec.head_extent, 1})
                        .bytes());
                (plane.spec.window > 0 ? window_stride : main_stride) += stride;
            }
            out.kv_window_lane_charge_pages =
                kv_window_main_equivalent(text_pool.spec.window_lane_charge, window_stride, main_stride);
            out.kv_window_page_charge_pages = kv_window_main_equivalent(1, window_stride, main_stride);
        }
    }
    return out;
}

template <class Target>
std::size_t post_mixer_workspace_capacity(const SequencePlanImpl& plan, family::TextPhase phase,
                                         std::int32_t first, std::int32_t last) {
    if constexpr (requires { Target::post_mixer_workspace_capacity_bytes(
        plan.geometry, plan.weights_profile, phase, first, last, plan.lora_enabled); }) {
        return Target::post_mixer_workspace_capacity_bytes(
            plan.geometry, plan.weights_profile, phase, first, last, plan.lora_enabled);
    } else {
        return Target::post_mixer_workspace_capacity_bytes(
            plan.geometry, plan.weights_profile, phase, first, last);
    }
}

/// The most merged tokens ONE vision item is planned for. The frontend admits at most 32,768 for all
/// the images of a request together, but the tower encodes one item at a time
/// (request_plan_impl.h checks each against the workspace), and the registry gives a Qwen-VL tower
/// the largest image its artifact's pixel processor makes as max_image_tokens
/// (declared_vision_geometry). Sizing for 32,768 there reserved 1.24 GiB more than any image can
/// use: Qwen4 (16,384 at most) did not start at 262,144 with MTP and the tower on the card.
/// Gemma, Inkling and Muse towers bound their own items (vision_tower.cpp) and, with SigLIP2 and
/// encoder-free towers, keep 32,768 here.
[[nodiscard]] inline std::uint32_t planned_vision_item_tokens(const family::VisionGeometry& g) noexcept {
    constexpr std::uint32_t kFrontendMergedLimit = 32768;
    const bool qwen_vl = !g.muse_glimmer && !g.inkling && !g.pixtral && !g.gemma_version && !g.siglip2 && !g.encoder_free;
    // Pixtral's frontend refuses an image past max_image_tokens (its largest grid), as Qwen's does.
    return (qwen_vl || g.pixtral) && g.max_image_tokens > 0
               ? std::min(kFrontendMergedLimit, static_cast<std::uint32_t>(g.max_image_tokens))
               : kFrontendMergedLimit;
}

WorkspacePlan build_workspace_plan(const SequencePlanImpl& plan) {
    const std::uint32_t chunk_u32 = std::min(plan.prefill_chunk, plan.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        plan.draft_window >= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const auto chunk  = static_cast<std::int32_t>(chunk_u32);
    const auto drafts = static_cast<std::int32_t>(plan.draft_window);
    const auto verify = drafts + 1;
    const auto batch_capacity = static_cast<std::int32_t>(decode_batch_capacity(plan.max_concurrency, plan.speculative_backend));
    const ops::GqaExecutionEnvelope text_envelope{1, plan.capacity};

    const auto matrix  = [](WorkspaceLayoutBuilder& layout, DType dtype, std::int32_t rows,
                           std::int32_t tokens) { (void)layout.alloc(dtype, {rows, tokens}); };
    const auto scratch = [](WorkspaceLayoutBuilder& layout, std::size_t bytes) {
        if (bytes == 0) { return; }
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    const auto finish = [](const WorkspaceLayoutBuilder& layout) { return layout.peak_bytes(1); };

    const auto text_common_root = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens) {
        (void)workspace_recipe::text_prefill_roots(
            layout, plan.geometry, tokens, plan.features.vision ? 3 : 1, plan.features.vision ? tokens : 0);
    };
    const auto attention_stage = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                     std::int32_t last, family::TextPhase phase,
                                     std::int32_t batch_size, std::int32_t min_width,
                                     std::int32_t max_width, ops::GqaExecutionEnvelope envelope,
                                     bool mtp = false) {
        auto stage = layout.scope();
        (void)workspace_recipe::text_attention_projection(layout, plan.geometry, last);
        scratch(layout, Variant::attention_projection_workspace_capacity_bytes(plan.geometry, plan.weights_profile,
                                                                               phase, first, last));
        // Marlin-tile residency (PATCHES.md #60) produces the fused parent whole
        // and splits it afterwards, so the plan must carry a [parent_rows, T]
        // staging buffer. Reserved whenever adoption is enabled, because an
        // adopted weight has no other route and a short workspace would be a
        // hard failure rather than a fallback.
        scratch(layout, ops::detail::marlin_fused_parent_bytes(
                            plan.geometry.query_size() * 2 + plan.geometry.kv_size() * 2, last));
        (void)workspace_recipe::text_attention_results(layout, plan.geometry, last);
        // QSA indexer (design/INFERENCE.md, phase 4): raw keys, queries and their norm, the
        // per-column block mask and the selection's score scratch. Reserved whenever the target
        // has an indexer — the selection engages only past its budget, but the append runs for
        // every column of every round, and a short workspace would be a hard failure.
        if (mtp) {
            // A trunk-block MTP head attends densely and has no text indexer.
        } else if constexpr (has_glm_indexer_v<Variant>) {
            (void)layout.alloc_bytes(variant_indexer_workspace_bytes<Variant>(
                plan.geometry, last, static_cast<std::int32_t>(envelope.max_visible_keys)));
        } else if constexpr (has_qsa_indexer_v<Variant>) {
            const auto mask_bytes =
                round_up_256(static_cast<std::size_t>(ops::qsa_block_mask_words(
                                 envelope.max_visible_keys, plan.geometry.indexer_block)) *
                             last * sizeof(std::int32_t)) +
                ops::qsa_tile_union_bytes(last, static_cast<std::int32_t>(envelope.max_visible_keys),
                                          plan.geometry.indexer_block);
            // Selection retains its mask and tile lists; projections and scores are released
            // before GQA.
            (void)layout.alloc_bytes(mask_bytes);
            scratch(layout, variant_indexer_workspace_bytes<Variant>(
                plan.geometry, last, static_cast<std::int32_t>(envelope.max_visible_keys)) - mask_bytes);
        } else {
            scratch(layout, variant_indexer_workspace_bytes<Variant>(
                plan.geometry, last, static_cast<std::int32_t>(envelope.max_visible_keys)));
        }
        scratch(layout, family::detail::attention_workspace_capacity_bytes(
                            plan.geometry, plan.kv_dtype, envelope,
                            batch_size, min_width, max_width));
        scratch(layout, Variant::attention_output_projection_workspace_capacity_bytes(plan.geometry, plan.weights_profile, phase, first, last));
    };
    const auto gdn_stage = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                               std::int32_t last, family::TextPhase phase, GdnWorkspacePath path,
                               std::int32_t batch_size, std::int32_t min_width,
                               std::int32_t max_width) {
        auto stage = layout.scope();
        if constexpr (schedule::kLinearMixer == family::LinearMixer::ShortConv) {
            // The short-convolution mixer's whole round: the projection's three stacked parts,
            // the convolved value, and the two linears at either end. None of the delta net's
            // roots exist here -- their widths are the recurrent state's, which is zero.
            (void)workspace_recipe::short_conv(layout, plan.geometry, last);
            scratch(layout, Variant::short_conv_projection_workspace_capacity_bytes(
                                plan.geometry, plan.weights_profile, phase, first, last));
            scratch(layout, Variant::gdn_output_projection_workspace_capacity_bytes(
                                plan.geometry, plan.weights_profile, phase, first, last));
            return;
        }
        (void)workspace_recipe::gdn_control(layout, plan.geometry, last, schedule::kLinearMixer);
        scratch(layout, Variant::gdn_norm_control_projection_workspace_capacity_bytes(plan.geometry, first, last));
        (void)workspace_recipe::gdn_projection(layout, plan.geometry, last);
        if (path == GdnWorkspacePath::Snapshot) {
            scratch(layout, Variant::gdn_input_projection_snapshot_workspace_capacity_bytes(plan.geometry, plan.weights_profile, phase, batch_size, min_width, max_width));
        } else if (path == GdnWorkspacePath::ReplayRecord) {
            scratch(layout, Variant::gdn_input_projection_record_workspace_capacity_bytes(plan.geometry, plan.weights_profile, phase, batch_size, min_width, max_width));
        } else {
            auto conv_scope = layout.scope();
            (void)workspace_recipe::gdn_prefill_conv(layout, plan.geometry, last);
            scratch(layout, Variant::gdn_input_projection_workspace_capacity_bytes(plan.geometry, plan.weights_profile, phase, first, last));
            scratch(layout, ops::detail::marlin_fused_parent_bytes(
                                plan.geometry.key_dim() * 2 + plan.geometry.value_dim() * 2, last));
        }
        (void)workspace_recipe::gdn_recurrent_output(layout, plan.geometry, last);
        if (path == GdnWorkspacePath::Prefill) {
            scratch(layout,
                    ops::gated_delta_net_workspace_capacity_bytes(
                        plan.geometry.gdn_key_heads, plan.geometry.gdn_value_heads, true, first, last));
        }
        (void)workspace_recipe::gdn_normalized_output(layout, plan.geometry, last);
        scratch(layout, Variant::gdn_output_projection_workspace_capacity_bytes(plan.geometry, plan.weights_profile, phase, first, last));
    };
    const auto post_mixer_stage = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                      std::int32_t last, family::TextPhase phase) {
        auto stage = layout.scope();
        (void)workspace_recipe::post_mixer_hidden(layout, plan.geometry, last);
        scratch(layout, post_mixer_workspace_capacity<Variant>(plan, phase, first, last));
    };
    const auto target_body = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                 std::int32_t last, family::TextPhase phase, GdnWorkspacePath path,
                                 std::int32_t batch_size, std::int32_t min_width,
                                 std::int32_t max_width, ops::GqaExecutionEnvelope envelope) {
        // A visit-schedule target replaces the layer loop and books its own round
        // (family/impl/runtime/visit_round.h).
        if constexpr (family::visit_schedule<Variant>()) {
            (void)path;
            (void)min_width;
            scratch(layout, family::visit_workspace_if<Variant>(
                                plan.geometry, phase, batch_size, max_width, last,
                                envelope.max_visible_keys, plan.lora_enabled));
            return;
        }
        // The embedded input a per-layer-input family keeps beside the residual. The layers
        // write the residual in place, so `capture_per_layer_source` copies the embedding once
        // and holds it from the round's arena for the whole layer loop -- and nothing booked
        // it, so the plan was one residual-width plane short of what the round allocates, at
        // every column. Live, not scratch: the epilogue of the *last* layer still reads it.
        if constexpr (ResidualHooks<Variant>::per_layer_inputs) {
            matrix(layout, plan.geometry.residual_dtype(), plan.geometry.residual, last);
        }
        if constexpr (ResidualHooks<Variant>::prologue) {
            // The staged column facts (ids are the caller's) and the prologue's own scratch.
            matrix(layout, DType::I32, 1, last);
            matrix(layout, DType::I32, 1, last);
            matrix(layout, DType::I32, 1, last);
            scratch(layout,
                    ResidualHooks<Variant>::layer_prologue_workspace_capacity_bytes(plan.geometry, first, last));
        }
        attention_stage(layout, first, last, phase, batch_size, min_width, max_width, envelope);
        // A pure-attention target has no linear mixer, so it needs none of the
        // GDN scratch -- and cannot size it anyway: every extent below derives
        // from a GDN head count that is zero here, which the tensor constructor
        // rejects rather than silently allocating nothing.
        // Runtime, not `if constexpr`: how many layers are linear is the checkpoint's, and a
        // family whose schedule allows GDN may still be handed a checkpoint with none.
        if (geometry_gdn_layers(plan.geometry) > 0) {
            gdn_stage(layout, first, last, phase, path, batch_size, min_width, max_width);
        } else {
            (void)path;
        }
        post_mixer_stage(layout, first, last, phase);
        // The block's tail, where a family that folds a per-layer input runs one. The policy
        // and the target have both had this figure all along; nothing asked for it, so a
        // Gemma 4 E-series booked nothing for the epilogue's three GEMMs and its six planes.
        // A BF16 artifact survived that because its W8 linears take no transient storage and
        // leave the layout's booking for them unspent; a GGUF-served one spends it and the
        // arena came up short by a constant, at startup, before the first token.
        if constexpr (ResidualHooks<Variant>::per_layer_inputs) {
            scratch(layout, ResidualHooks<Variant>::layer_epilogue_workspace_capacity_bytes(
                                plan.geometry, first, last));
        }
    };
    const auto collapse_scratch = [&]<class V = Variant>(WorkspaceLayoutBuilder& layout,
                                                         std::int32_t columns) {
        if constexpr (mtp_block_is_trunk_layer<V>()) {
            matrix(layout, DType::BF16, plan.geometry.hidden, columns);
            scratch(layout, V::mtp_collapse_workspace_capacity_bytes(plan.geometry, columns, columns));
        }
    };
    const auto proposal_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t columns) {
        collapse_scratch(layout, columns);
        // An FP32-logits target proposes through its own head into FP32 scratch (TextContext::proposal_argmax).
        if constexpr (family::logits_fp32<Variant>()) {
            if (plan.proposal_head != ProposalHead::Optimized) {
                matrix(layout, DType::FP32, plan.geometry.output_rows, columns);
            }
        }
        if (plan.proposal_head == ProposalHead::Optimized) {
            matrix(layout, DType::BF16, plan.geometry.draft_vocab, columns);
        }
    };
    const auto mtp_stem = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                              bool preembedded) {
        (void)workspace_recipe::mtp_stem(layout, plan.geometry, tokens, !preembedded);
    };
    // A draft head that unfolds its attended latent itself has scratch of its own between
    // the attention and the residual add; the one-linear tail has none.
    const auto mtp_output_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                        std::int32_t last) {
        scratch(layout, mtp_attention_output_capacity_bytes<Variant>(plan.geometry, first, last));
    };
    const auto mtp_trunk_core = [&]<class V = Variant>(WorkspaceLayoutBuilder& layout,
        std::int32_t first, std::int32_t last, bool preembedded, std::int32_t batch,
        std::int32_t min_width, std::int32_t max_width, ops::GqaExecutionEnvelope envelope) {
        if constexpr (mtp_block_is_trunk_layer<V>()) {
            auto core = layout.scope();
            (void)workspace_recipe::mtp_trunk_stem(layout, plan.geometry, last, !preembedded);
            scratch(layout, V::mtp_fold_workspace_capacity_bytes(plan.geometry, first, last));
            attention_stage(layout, first, last, family::TextPhase::Verify, batch,
                            min_width, max_width, envelope, true);
            post_mixer_stage(layout, first, last, family::TextPhase::Verify);
        }
    };
    const auto mtp_full_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::GqaExecutionEnvelope envelope) {
        if constexpr (family::mtp_visit_head<Variant>()) {
            scratch(layout, family::mtp_visit_workspace_if<Variant>(plan.geometry, 1, tokens, envelope.max_visible_keys));
            return;
        }
        if constexpr (mtp_block_is_trunk_layer<Variant>()) {
            mtp_trunk_core(layout, tokens, tokens, false, 1, tokens, tokens, envelope);
            return;
        }
        auto core = layout.scope();
        mtp_stem(layout, tokens, false);
        (void)workspace_recipe::mtp_attention_projection(layout, plan.geometry, tokens);
        scratch(layout, Variant::mtp_attention_projection_workspace_capacity_bytes(plan.geometry, tokens, tokens));
        (void)workspace_recipe::mtp_attention_results(layout, plan.geometry, tokens);
        if constexpr (has_glm_indexer_v<Variant>) {
            (void)layout.alloc_bytes(variant_indexer_workspace_bytes<Variant>(
                plan.geometry, tokens, static_cast<std::int32_t>(text_envelope.max_visible_keys)));
        }
        scratch(layout, ops::gqa_attention_history_workspace_capacity_bytes(
                            plan.geometry.head_dim, plan.geometry.query_heads,
                            plan.geometry.kv_heads, plan.kv_dtype, envelope,
                            1, tokens, tokens));
        (void)workspace_recipe::mtp_post_attention(layout, plan.geometry, tokens);
        mtp_output_scratch(layout, tokens, tokens);
        scratch(layout, Variant::mtp_post_mixer_workspace_capacity_bytes(plan.geometry, tokens, tokens));
    };
    const auto mtp_full_call = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::GqaExecutionEnvelope envelope, bool build_proposal) {
        auto call = layout.scope();
        matrix(layout, DType::I32, 1, tokens);
        mtp_full_core(layout, tokens, envelope);
        if (build_proposal) {
            auto proposal = layout.scope();
            proposal_scratch(layout, 1);
        }
    };
    const auto mtp_trunk_prefill_core = [&]<class V = Variant>(WorkspaceLayoutBuilder& layout,
        std::int32_t first, std::int32_t last, bool preembedded) {
        if constexpr (mtp_block_is_trunk_layer<V>()) {
            auto core = layout.scope();
            (void)workspace_recipe::mtp_trunk_stem(layout, plan.geometry, last, !preembedded);
            scratch(layout, V::mtp_fold_workspace_capacity_bytes(plan.geometry, first, last));
            {
                auto attention = layout.scope();
                (void)workspace_recipe::text_attention_projection(layout, plan.geometry, last);
                scratch(layout, V::attention_projection_workspace_capacity_bytes(plan.geometry,
                    plan.weights_profile, family::TextPhase::Verify, first, last));
                matrix(layout, DType::BF16, plan.geometry.kv_size(), last);
                matrix(layout, DType::BF16, plan.geometry.query_size(), 1);
                matrix(layout, DType::BF16, plan.geometry.query_size(), 1);
                scratch(layout, ops::gqa_attention_history_workspace_capacity_bytes(
                    plan.geometry.head_dim, plan.geometry.query_heads, plan.geometry.kv_heads,
                    plan.kv_dtype, text_envelope, 1, 1, 1));
                scratch(layout, V::attention_output_projection_workspace_capacity_bytes(plan.geometry,
                    plan.weights_profile, family::TextPhase::Verify, 1, 1));
            }
            post_mixer_stage(layout, 1, 1, family::TextPhase::Verify);
        }
    };
    const auto mtp_prefill_chunk = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                       std::int32_t last, bool preembedded) {
        auto call = layout.scope();
        if constexpr (family::mtp_visit_head<Variant>()) {
            (void)first; (void)preembedded;
            matrix(layout, DType::I32, 1, 1);
            scratch(layout, family::mtp_visit_workspace_if<Variant>(
                                plan.geometry, 1, last,
                                std::max<std::uint32_t>(text_envelope.max_visible_keys, static_cast<std::uint32_t>(last))));
            proposal_scratch(layout, 1);
            return;
        }
        if constexpr (mtp_block_is_trunk_layer<Variant>()) {
            mtp_trunk_prefill_core(layout, first, last, preembedded);
            proposal_scratch(layout, 1);
            return;
        }
        matrix(layout, DType::BF16, plan.geometry.hidden, 1);
        matrix(layout, DType::BF16, plan.geometry.hidden, 1);
        {
            auto bulk = layout.scope();
            mtp_stem(layout, last, preembedded);
            matrix(layout, DType::BF16, plan.geometry.kv_size(), last);
            matrix(layout, DType::BF16, plan.geometry.kv_size(), last);
            scratch(layout, Variant::mtp_kv_projection_workspace_capacity_bytes(plan.geometry, first, last));
            if constexpr (has_glm_indexer_v<Variant>) {
                scratch(layout, variant_indexer_workspace_bytes<Variant>(
                    plan.geometry, last, static_cast<std::int32_t>(text_envelope.max_visible_keys)));
            }
            matrix(layout, DType::BF16, plan.geometry.kv_size(), last);
        }
        matrix(layout, DType::BF16, plan.geometry.query_size(), 1);
        matrix(layout, DType::BF16, plan.geometry.query_size(), 1);
        scratch(layout, Variant::mtp_q_gate_projection_workspace_capacity_bytes(plan.geometry, 1, 1));
        if constexpr (has_glm_indexer_v<Variant>) {
            (void)layout.alloc_bytes(variant_indexer_workspace_bytes<Variant>(
                plan.geometry, 1, static_cast<std::int32_t>(text_envelope.max_visible_keys)));
        }
        matrix(layout, DType::BF16, plan.geometry.query_size(), 1);
        matrix(layout, DType::I32, 3, 1);
        matrix(layout, DType::BF16, plan.geometry.query_size(), 1);
        scratch(layout, ops::gqa_attention_history_workspace_capacity_bytes(
                            plan.geometry.head_dim, plan.geometry.query_heads,
                            plan.geometry.kv_heads, plan.kv_dtype,
                            text_envelope, 1, 1, 1));
        matrix(layout, DType::BF16, plan.geometry.hidden, 1);
        mtp_output_scratch(layout, 1, 1);
        matrix(layout, DType::BF16, plan.geometry.hidden, 1);
        scratch(layout, Variant::mtp_post_mixer_workspace_capacity_bytes(plan.geometry, 1, 1));
        proposal_scratch(layout, 1);
    };

    // A mixed round samples on top of its prompt chunk's live roots: the prompts that finish
    // in it (up to kMaximumPrefillSegments) and then its decode rows (up to the batch). Booking
    // one row here left the chunk's roots plus a full batch's sampler to the ordinary round's
    // figure, which holds only `batch` columns -- enough while the chunk's layer scratch
    // dominates, short where a large vocabulary's sampler does: Gemma 4 E4B (262K tokens) at
    // 64 users ran out by ~1 MB in a mixed round with 63 decode rows.
    const std::int32_t mixed_sample_rows =
        std::max(batch_capacity, std::min<std::int32_t>(family::kMaximumPrefillSegments,
                                                        static_cast<std::int32_t>(plan.max_concurrency)));

    WorkspacePlan out;
    WorkspaceLayoutBuilder text_prefill;
    text_common_root(text_prefill, chunk);
    target_body(text_prefill, 1, chunk, family::TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                1, chunk, text_envelope);
    scratch(text_prefill, ops::sampling_workspace_capacity_bytes(plan.geometry.token_domain, 1,
                                                                 mixed_sample_rows));
    out.text_prefill = finish(text_prefill);

    for (std::int32_t batch = 1; batch <= batch_capacity; ++batch) {
        WorkspaceLayoutBuilder ordinary;
        matrix(ordinary, plan.geometry.residual_dtype(), plan.geometry.residual, batch);
        target_body(ordinary, batch, batch, family::TextPhase::Verify, GdnWorkspacePath::Snapshot,
                    batch, 1, 1, text_envelope);
        scratch(ordinary,
                ops::sampling_workspace_capacity_bytes(plan.geometry.token_domain, batch, batch));
        out.ordinary_round = std::max(out.ordinary_round, finish(ordinary));
    }

    if (plan.features.mtp()) {
        WorkspaceLayoutBuilder mtp_prefill;
        text_common_root(mtp_prefill, chunk);
        target_body(mtp_prefill, 1, chunk, family::TextPhase::Prefill, GdnWorkspacePath::Prefill,
                    1, 1, chunk, text_envelope);
        if constexpr (mtp_block_is_trunk_layer<Variant>()) {
            // finish_prefill retains the wide residual for MTP and a collapsed LM-head view.
            collapse_scratch(mtp_prefill, chunk);
        }
        matrix(mtp_prefill, DType::I32, 1, chunk);
        if (plan.features.vision) {
            matrix(mtp_prefill, DType::BF16, plan.geometry.hidden, chunk);
            (void)workspace_recipe::visual_scatter_indices(mtp_prefill, chunk);
        }
        mtp_prefill_chunk(mtp_prefill, 1, chunk, plan.features.vision);
        for (std::int32_t i = 1; i < drafts; ++i) {
            matrix(mtp_prefill, DType::BF16,
                   mtp_block_is_trunk_layer<Variant>() ? plan.geometry.residual : plan.geometry.hidden, 1);
            mtp_full_call(mtp_prefill, 1, text_envelope, true);
        }
        // The same mixed-round sampler as text_prefill's, over this chunk's live state.
        scratch(mtp_prefill, ops::sampling_workspace_capacity_bytes(plan.geometry.token_domain, 1,
                                                                    mixed_sample_rows));
        out.mtp_prefill = finish(mtp_prefill);

        WorkspaceLayoutBuilder mtp_batch;
        mtp_full_call(mtp_batch, verify, text_envelope, false);
        WorkspaceLayoutBuilder mtp_ar;
        mtp_full_call(mtp_ar, 1, text_envelope, true);
        WorkspaceLayoutBuilder mtp_align;
        mtp_full_call(mtp_align, 1, text_envelope, false);
        WorkspaceLayoutBuilder mtp_proposal;
        proposal_scratch(mtp_proposal, 1);
        const std::size_t accept = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
            plan.geometry.token_domain, drafts, drafts, 1, 1, family::split_accept_routes<Variant>(plan.geometry));
        out.mtp_round = std::max({accept, finish(mtp_batch), finish(mtp_ar), finish(mtp_proposal)});
        out.ordinary_round = std::max(out.ordinary_round, finish(mtp_align));

        for (std::int32_t batch = 1; batch <= batch_capacity; ++batch) {
            const std::int32_t aggregate = batch * verify;
            WorkspaceLayoutBuilder target;
            matrix(target, plan.geometry.residual_dtype(), plan.geometry.residual, aggregate);
            target_body(target, aggregate, aggregate, family::TextPhase::Verify,
                        GdnWorkspacePath::ReplayRecord, batch, verify, verify, text_envelope);

            const auto mtp_decode_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t width) {
                const std::int32_t tokens = batch * width;
                if constexpr (family::mtp_visit_head<Variant>()) {
                    (void)tokens;
                    scratch(layout, family::mtp_visit_workspace_if<Variant>(plan.geometry, batch, width,
                                                                            text_envelope.max_visible_keys));
                    return;
                }
                if constexpr (mtp_block_is_trunk_layer<Variant>()) {
                    mtp_trunk_core(layout, tokens, tokens, false, batch, width, width, text_envelope);
                    return;
                }
                auto core                 = layout.scope();
                mtp_stem(layout, tokens, false);
                (void)workspace_recipe::mtp_attention_projection(layout, plan.geometry, tokens);
                scratch(layout,
                        Variant::mtp_attention_projection_workspace_capacity_bytes(plan.geometry, tokens, tokens));
                (void)workspace_recipe::mtp_attention_results(layout, plan.geometry, tokens);
                if constexpr (has_glm_indexer_v<Variant>) {
                    (void)layout.alloc_bytes(variant_indexer_workspace_bytes<Variant>(
                        plan.geometry, tokens, static_cast<std::int32_t>(text_envelope.max_visible_keys)));
                }
                scratch(layout, ops::gqa_attention_history_workspace_capacity_bytes(
                                    plan.geometry.head_dim, plan.geometry.query_heads,
                                    plan.geometry.kv_heads, plan.kv_dtype,
                                    text_envelope, batch, width, width));
                (void)workspace_recipe::mtp_post_attention(layout, plan.geometry, tokens);
                mtp_output_scratch(layout, tokens, tokens);
                scratch(layout, Variant::mtp_post_mixer_workspace_capacity_bytes(plan.geometry, tokens, tokens));
            };

            WorkspaceLayoutBuilder alignment;
            mtp_decode_core(alignment, verify);
            WorkspaceLayoutBuilder ar;
            mtp_decode_core(ar, 1);
            WorkspaceLayoutBuilder proposal;
            proposal_scratch(proposal, batch);
            const std::size_t batch_accept =
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                    plan.geometry.token_domain, drafts, drafts, batch, batch,
                    family::split_accept_routes<Variant>(plan.geometry));
            out.mtp_round = std::max({out.mtp_round, finish(target), finish(alignment), finish(ar),
                                      finish(proposal), batch_accept});
        }
    }

    if (plan.features.dflash()) {
        if constexpr (!Variant::supports_dflash) {
            throw std::logic_error("unsupported target reached DFlash scratch planning");
        } else {
            const auto dflash_context_capacity = [&](std::int32_t tokens, bool compact_input) {
                WorkspaceLayoutBuilder layout;
                if (compact_input) {
                    matrix(layout, DType::BF16, plan.geometry.dflash.feature_rows, tokens);
                }
                if (family::dspark_drafter<Variant>(plan.geometry)) {
                    scratch(layout, family::dspark_append_workspace_bytes_if<Variant>(tokens));
                    return finish(layout);
                }
                (void)workspace_recipe::dflash_context(layout, tokens, plan.geometry.dflash);
                {
                    auto layer = layout.scope();
                    (void)workspace_recipe::dflash_context_layer(layout, tokens, plan.geometry.dflash);
                }
                return finish(layout);
            };
            const auto dflash_proposal_capacity = [&](std::int32_t width, std::int32_t batch) {
                WorkspaceLayoutBuilder layout;
                if (family::dspark_drafter<Variant>(plan.geometry)) {
                    scratch(layout, family::dspark_propose_workspace_bytes_if<Variant>(batch, plan.capacity));
                    return finish(layout);
                }
                const std::int32_t tokens = width * batch;
                matrix(layout, DType::BF16, plan.geometry.dflash.hidden, tokens);
                {
                    auto attention = layout.scope();
                    (void)workspace_recipe::dflash_attention(layout, tokens, plan.geometry.dflash);
                    (void)workspace_recipe::dflash_conv(layout, tokens, plan.geometry.dflash);
                    scratch(layout,
                            std::max(ops::swa_workspace_capacity_bytes({0, plan.capacity}, width,
                                                                       width, batch),
                                     ops::bidirectional_gqa_attention_workspace_capacity_bytes(
                                         {0, plan.capacity}, width, width, batch)));
                    scratch(layout, ops::linear_add_workspace_capacity_bytes(
                                        QType::W8G32_F16S, plan.geometry.dflash.hidden,
                                        plan.geometry.dflash.query_size(), tokens, tokens));
                }
                {
                    auto mlp = layout.scope();
                    (void)workspace_recipe::dflash_mlp(layout, tokens, plan.geometry.dflash);
                    (void)workspace_recipe::dflash_conv(layout, tokens, plan.geometry.dflash);
                    scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                        QType::W8G32_F16S, 2 * plan.geometry.dflash.intermediate,
                                        plan.geometry.dflash.hidden, tokens, tokens));
                    scratch(layout, ops::linear_add_workspace_capacity_bytes(
                                        QType::W8G32_F16S, plan.geometry.dflash.hidden,
                                        plan.geometry.dflash.intermediate, tokens, tokens));
                }
                matrix(layout, DType::BF16, plan.geometry.dflash.hidden, drafts * batch);
                matrix(layout, DType::BF16, plan.geometry.dflash.hidden, drafts * batch);
                if (plan.proposal_head == ProposalHead::Optimized) {
                    matrix(layout, DType::BF16, plan.geometry.draft_vocab, drafts * batch);
                } else {
                    matrix(layout, DType::BF16, plan.geometry.output_rows, drafts * batch);
                }
                if (plan.geometry.dflash.has_selector()) {
                    (void)workspace_recipe::dflash_selector(layout, drafts * batch,
                                                            plan.geometry.dflash);
                }
                return finish(layout);
            };

            out.dflash_context = dflash_context_capacity(chunk, false);
            for (auto window : dflash_draft_windows(plan.draft_window, plan.adaptive_dflash,
                                                    family::dspark_drafter<Variant>(plan.geometry))) {
                const auto round_width = static_cast<std::int32_t>(window + 1);
                for (std::int32_t batch = 1; batch <= batch_capacity; ++batch) {
                    const std::int32_t aggregate = round_width * batch;
                    WorkspaceLayoutBuilder target;
                    matrix(target, plan.geometry.residual_dtype(), plan.geometry.residual,
                           aggregate);
                    target_body(target, aggregate, aggregate, family::TextPhase::Verify,
                                window == 0 ? GdnWorkspacePath::Snapshot : GdnWorkspacePath::ReplayRecord,
                                batch, round_width, round_width,
                                text_envelope);
                    const std::size_t accept =
                        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                            plan.geometry.token_domain, window, window, batch, batch,
                            family::split_accept_routes<Variant>(plan.geometry)); // the accept's split routes
                    const std::size_t proposal =
                        window == 0 ? 0 : dflash_proposal_capacity(round_width, batch);
                    out.dflash_round =
                        std::max({out.dflash_round, finish(target), accept,
                                  dflash_context_capacity(verify * batch, true), proposal});
                }
            }
        }
    }

    if (plan.features.vision) {
        constexpr std::uint32_t kFrontendSegmentLimit = 768 / 2;
        const std::uint32_t merged = std::min(plan.capacity, planned_vision_item_tokens(plan.vision_geometry));
        // Reserve the workspace of the tower declared by this checkpoint.
        out.vision_encode          = schedule::VisionContext::workspace_capacity_bytes(
            plan.vision_geometry, merged,
            std::min(merged, kFrontendSegmentLimit));
    }

    out.capacity = std::max({out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round,
                             out.dflash_context, out.dflash_round, out.vision_encode});
    return out;
}

void validate_target_options(const EngineOptions& options,
                             const family::TextGeometry& geometry) {
    if (geometry.max_context <= 0 || !geometry.attention_schedule_declared || !geometry.windowed_schedule_declared) {
        throw std::invalid_argument("sequence planning requires complete checkpoint geometry");
    }
    const auto maximum = static_cast<std::uint32_t>(geometry.max_context);
    if (options.max_context == 0 || options.max_context > maximum) {
        throw std::invalid_argument("max_context exceeds the checkpoint context capacity");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % kPrefillChunkAlignment != 0) {
        throw std::invalid_argument("prefill_chunk must be a nonzero multiple of 128");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("max_concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    for (const auto layer : options.kv_cache_skip_layers) {
        if (layer >= static_cast<std::uint32_t>(geometry.layers) || !geometry.layer_attends(layer)) {
            throw std::invalid_argument("--kv-cache-dtype-skip-layers must name attention layers in this model");
        }
    }
    const std::uint32_t logical_pages = page_count(options.max_context);
    const std::uint32_t minimum_pages = std::max(logical_pages, options.max_concurrency);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(options.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit: {
        if (options.kv_capacity.explicit_tokens < options.max_context) {
            throw std::invalid_argument("kv_capacity must be at least max_context");
        }
        const std::uint32_t requested_pages = page_count(options.kv_capacity.explicit_tokens);
        // The upper bound is the capacity curve's maximum, which make_sequence_planner_impl
        // checks once it is known: with an elastic window class it counts every lane's window
        // charge (lanes x (logical + charge)), so an automatic capacity resolved at that maximum
        // can be passed back explicitly. Capping it at lanes x logical here refused every
        // 2-stage --kv-capacity auto --max-num-seqs 1 engine (the preflight resolves
        // logical + charge: 1,059,776 tokens at 1M).
        if (requested_pages < minimum_pages) {
            throw std::invalid_argument(
                "kv_capacity is outside the usable range for max_context and max_concurrency");
        }
        break;
    }
    case KvCapacityMode::Automatic:
        break;
    default:
        throw std::invalid_argument("unknown kv_capacity policy");
    }
    if (options.speculative.adaptive && options.speculative.backend != SpeculativeBackend::DFlash) {
        throw std::invalid_argument("adaptive speculation requires DFlash");
    }
    switch (options.speculative.backend) {
    case SpeculativeBackend::None:
        if (options.speculative.draft_tokens != 0 ||
            options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "disabled speculative decoding requires draft_tokens=0 and the full proposal head");
        }
        break;
    case SpeculativeBackend::Mtp:
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kMaximumMtpDraftTokens) {
            throw std::invalid_argument("MTP draft window must be in [1,5]");
        }
        break;
    case SpeculativeBackend::DFlash:
        if (geometry.dflash.layers == 0 || options.max_context > geometry.dflash.max_context ||
            options.speculative.draft_tokens >= geometry.dflash.block_size) {
            throw std::invalid_argument("DFlash options exceed the checkpoint context or block size");
        }
        if (kMaximumDFlashDraftTokens == 0) {
            throw std::invalid_argument("DFlash is not supported by this target");
        }
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kMaximumDFlashDraftTokens) {
            throw std::invalid_argument("DFlash draft window must be in [1,15]");
        }
        break;
    }
    // No compute-capability gate here on purpose.
    //
    // There used to be `if (device.sm() != 120) throw "Qwen3.6 family runtime
    // requires compute capability 12.0"`. It was defensible while this runtime
    // belonged to one target. It stopped being defensible when a second target
    // was built on it: every target instantiates this template
    // (`impl/runtime/instantiate.h`), so one target's device requirement became
    // all fourteen targets' requirement. sm_89 was refused for a BF16 llama,
    // which needs nothing from Blackwell and is hardware
    // `SUROGATE_SERVE_CUDA_ARCHS` builds for by default.
    //
    // The constraint it was reaching for is per weights profile, not per
    // device and not per target. Only `qwen3_5` and `qwen3_5_moe` declare an
    // FP4 profile at all (`api/targets/*/package.h`); every other target's
    // `WeightsProfile` is `GroupwiseInt`.
    //
    // The build pins `sinfer_nvfp4_tma` and `sinfer_trtllm_moe` to
    // `CUDA_ARCHITECTURES 120a`, so an sm_89 fatbin carries no cubin for those
    // and CUDA refuses at the point of use. It does NOT cover the dense W4A4
    // mma kernel: `nvfp4_w4a4.cu` builds inside `sinfer_ops` at the full arch
    // set, so an sm_89 cubin exists whose body is `__trap()`. The build cannot
    // be the whole story, which is why the refusal lives in
    // `make_sequence_planner_impl` below, keyed on the profile.
    //
    // This function cannot see `weights_profile`, which is the likely reason
    // it reached for the device instead. Keep any new refusal where the
    // profile is in scope rather than re-adding a device check here.
}

std::unique_ptr<SequencePlanImpl> build_sequence_candidate(const SequencePlanningInputs& inputs,
                                                           std::uint32_t main_page_groups) {
    if (main_page_groups == 0) {
        throw std::invalid_argument("Main KV physical page count must be positive");
    }
    auto impl                 = std::make_unique<SequencePlanImpl>();
    impl->weights_profile     = inputs.weights_profile;
    impl->lora_enabled        = inputs.lora_enabled;
    // Base rounds on an engine armed for adapters (ProgramImplCore::base_rounds_ says why not
    // under --batch-invariant, on a pipeline stage or with SUROGATE_SERVE_MARLIN_FP8=1). A stage
    // is what configure_stage makes one: any layer range but 0/0 and the whole model.
    const bool pipeline_stage =
        !(inputs.pipeline_stage_first == 0 && inputs.pipeline_stage_last == 0) &&
        (inputs.pipeline_stage_first > 0 || inputs.pipeline_stage_last < inputs.geometry.layers);
    impl->base_rounds = inputs.lora_enabled && !ops::batch_invariant() && !pipeline_stage &&
                        !ops::detail::marlin_fp8_adoption_opted_in();
    impl->geometry            = inputs.geometry;
    impl->vision_geometry = inputs.vision_geometry;
    impl->capacity            = inputs.capacity;
    impl->main_page_groups    = main_page_groups;
    // Elastic: lay out the virtual maximum (every lane at full context); the physical cap
    // stays main_page_groups, which is what the reservation and admission are sized from.
    impl->main_page_virtual   = main_page_groups;
    if (inputs.elastic_kv) {
        const std::uint64_t virtual_pages =
            static_cast<std::uint64_t>(inputs.max_concurrency) * page_count(inputs.capacity);
        impl->main_page_virtual = static_cast<std::uint32_t>(
            std::max<std::uint64_t>({main_page_groups,
                                     std::min<std::uint64_t>(virtual_pages,
                                                             std::numeric_limits<std::uint32_t>::max()),
                                     inputs.main_page_virtual_floor}));
    }
    impl->kv_capacity         = static_cast<std::uint32_t>(checked_i32(
        static_cast<std::uint64_t>(main_page_groups) * static_cast<std::uint32_t>(kPagedKVPageSize),
        "resolved Paged KV capacity exceeds int32"));
    impl->max_concurrency     = inputs.max_concurrency;
    impl->prefill_chunk       = inputs.prefill_chunk;
    impl->pipeline_stage_first = inputs.pipeline_stage_first;
    impl->pipeline_stage_last  = inputs.pipeline_stage_last;
    impl->pipeline_import_pinned = inputs.pipeline_import_pinned;
    impl->pipeline_boundary_columns = inputs.pipeline_boundary_columns;
    impl->adaptive_dflash           = inputs.adaptive_dflash;
    impl->draft_window        = inputs.draft_window;
    impl->speculative_max_lanes = inputs.speculative_max_lanes;
    impl->speculative_backend = inputs.speculative_backend;
    impl->proposal_head       = inputs.proposal_head;
    impl->features            = inputs.features;
    impl->use_cuda_graph      = inputs.use_cuda_graph;
    impl->device              = inputs.device;
    impl->kv_dtype            = inputs.kv_dtype;
    impl->kv_quant_group      = inputs.kv_quant_group;
    impl->kv_skip_layers      = inputs.kv_skip_layers;
    impl->elastic_kv          = inputs.elastic_kv;
    impl->elastic_kv_overcommit = inputs.elastic_kv_overcommit;
    impl->kv_window_elastic     = inputs.kv_window_elastic;
    impl->prefix_cache_host_bytes = inputs.prefix_cache_host_bytes;
    impl->weights_identity        = inputs.weights_identity;
    impl->persistent          = persistent_layout(*impl);
    impl->workspace           = build_workspace_plan(*impl);
    if (impl->features.vision) {
        constexpr std::uint32_t kFrontendMergedLimit = 32768;
        const std::uint32_t merged = std::min({impl->capacity, planned_vision_item_tokens(impl->vision_geometry), impl->vision_geometry.gemma_version ? static_cast<std::uint32_t>(impl->vision_geometry.max_image_tokens) : kFrontendMergedLimit});
        const family::VisionGeometry& vision = impl->vision_geometry;
        impl->request_transient_capacity_bytes =
            schedule::VisionContext::encoding_transient_bytes(vision, merged,
                vision.attention_mode ? std::size_t(impl->prefill_chunk) * impl->geometry.residual *
                    dtype_size(impl->geometry.residual_dtype()) : 0);
        // Gemma images need independent encoder/text residuals to reach packed prefill.
        // Freeze a bounded pool at startup; automatic KV sizing accounts for every byte.
        if (vision.gemma_version == 4) {
            impl->request_transient_capacity_bytes = checked_mul(
                impl->request_transient_capacity_bytes, std::min(impl->max_concurrency, 8U),
                "concurrent Gemma image transients");
        }
    }
    if (impl->use_cuda_graph) {
        // Definitions remain per execution profile, but only one executable is instantiated for
        // each reachable node-topology class. These bounds cover the largest profile installed in
        // each class and the driver/module state materialized while qualifying all definitions.
        if (impl->speculative_backend == SpeculativeBackend::None) {
            // The per-lane bound is one flavor's graphs, and with base rounds every ordinary
            // family is captured twice (prepare_graphs): the adapter-capable routes and their
            // base twins. Counting one flavor refused a 35B-A3B NVFP4 armed for adapters at 43
            // lanes: 701 MiB of ordinary graphs (9.9 MiB a lane adapter-capable, 6.3 base -- each
            // inside its 12) against 516 MiB. MTP's per-class bound below already holds both
            // flavors (the same engine with MTP 2: 289 MiB against 2.56 GiB at 32 lanes);
            // DFlash's is larger still.
            impl->graph_allowance_bytes = checked_mul(
                checked_mul(ordinary_graph_allowance_per_lane_bytes<Variant>(impl->weights_profile),
                            decode_batch_capacity(impl->max_concurrency, impl->speculative_backend),
                            "ordinary exact-b graph allowance"),
                impl->base_rounds ? 2U : 1U, "ordinary graph allowance for both round flavors");
        } else if (impl->speculative_backend == SpeculativeBackend::Mtp) {
            const auto profiles = mtp_graph_profiles(impl->capacity, impl->draft_window);
            const std::size_t per_batch_allowance = graph_topology_allowance(
                profiles,
                [&](GraphExecutionProfile profile) {
                    const std::uint64_t final_visible = std::min<std::uint64_t>(
                        impl->capacity,
                        static_cast<std::uint64_t>(profile.max) + 2ULL * impl->draft_window);
                    return (final_visible <= 4096 ? 12ULL : 82ULL) * kMiB;
                },
                "MTP graph allowance");
            impl->graph_allowance_bytes =
                checked_mul(per_batch_allowance, decode_batch_capacity(impl->max_concurrency, impl->speculative_backend),
                            "MTP exact-b graph allowance");
        } else {
            for (auto window : dflash_draft_windows(impl->draft_window, impl->adaptive_dflash,
                                                    family::dspark_drafter<Variant>(impl->geometry))) {
                const auto class_allowance = [&](std::uint32_t batch_size) {
                    const auto profiles = dflash_graph_profiles(impl->capacity, window, batch_size);
                    return graph_topology_allowance(
                        profiles,
                        [&](GraphExecutionProfile profile) {
                            const std::uint64_t final_visible = std::min<std::uint64_t>(
                                impl->capacity,
                                static_cast<std::uint64_t>(profile.max) + window + 1ULL);
                            return dflash_graph_class_allowance_bytes<Variant>(impl->geometry, final_visible);
                        },
                        "DFlash graph allowance");
                };
                for (std::uint32_t batch_size = 1;
                     batch_size <= decode_batch_capacity(impl->max_concurrency, impl->speculative_backend); ++batch_size) {
                    impl->graph_allowance_bytes =
                        checked_add(impl->graph_allowance_bytes, class_allowance(batch_size),
                                    "DFlash exact-b graph allowance");
                }
            }
        }
    }

    impl->device_reservation_bytes = checked_add(
        checked_add(
            checked_add(checked_add(impl->persistent.bytes, impl->persistent.elastic_plane_bytes,
                                    "sequence memory plan"),
                        impl->workspace.capacity, "sequence memory plan"),
            impl->request_transient_capacity_bytes, "request transient reservation"),
        checked_add(impl->graph_allowance_bytes, impl->persistent.checkpoints.reservation_bytes(),
                    "conversation snapshot allowance"), "sequence graph allowance");
    // Window KV (diagnostics, SUROGATE_SERVE_PLAN_DUMP=1): the device reservation by part, one line per candidate.
    static const bool plan_dump = std::getenv("SUROGATE_SERVE_PLAN_DUMP") != nullptr;
    if (plan_dump) {
        const auto mib = [](std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
        const WorkspacePlan& w = impl->workspace;
        std::fprintf(stderr,
                     "plan-dump: pages %u | persistent %.1f MiB (kv payload %.1f) elastic planes %.1f | workspace %.1f "
                     "(text_prefill %.1f ordinary_round %.1f mtp_prefill %.1f mtp_round %.1f dflash_context %.1f "
                     "dflash_round %.1f vision %.1f) | request transient %.1f | graphs %.1f | checkpoints %.1f | "
                     "total %.1f MiB\n",
                     main_page_groups, mib(impl->persistent.bytes), mib(impl->persistent.kv_payload_bytes),
                     mib(impl->persistent.elastic_plane_bytes), mib(w.capacity), mib(w.text_prefill),
                     mib(w.ordinary_round), mib(w.mtp_prefill), mib(w.mtp_round), mib(w.dflash_context),
                     mib(w.dflash_round), mib(w.vision_encode), mib(impl->request_transient_capacity_bytes),
                     mib(impl->graph_allowance_bytes), mib(impl->persistent.checkpoints.reservation_bytes()),
                     mib(impl->device_reservation_bytes));
    }
    return impl;
}

} // namespace

/// Do these weights need the sm_120 block-scaled FP4 MMA? Twelve of the
/// fourteen targets have no FP4 profile, and this answers for them.
///
/// A target that does declares a non-template overload beside its
/// `WeightsProfile` enum; ADL finds it and it wins over this template on exact
/// match. `if constexpr (requires ...)` cannot be used instead: the function
/// below is not a template, Variant being a concrete typedef per include, so
/// an undeclared name there is a compile error rather than a quiet false.
///
/// Know the cost of this fallback: it answers false for any target that has
/// no overload, which is right for the twelve that declare no FP4 profile and
/// WRONG-AND-SILENT for a target that gains one and forgets the one-liner, or
/// whose includes put `package.h` after `instantiate.h`. There is no compile
/// error in either case, only a device abort on sm_89. The backstop for that
/// is in `validate_nvfp4_weight`, which asks the weight's qtype rather than
/// the profile and does not depend on this dispatch being right.
template <class Profile>
constexpr bool weights_profile_needs_sm120(Profile) noexcept {
    return false;
}

std::unique_ptr<family::detail::SequencePlannerImpl<Variant>>
make_sequence_planner_impl(DeviceContext& device, const EngineOptions& options,
                           WeightsProfile weights_profile,
                           const family::TextGeometry& geometry, const family::VisionGeometry& vision_geometry) {
    validate_target_options(options, geometry);
    // `fp4_tensor_cores`, not `>= 120`. The FP4 archives are pinned to the build's sm_12x
    // targets, and an `a` target loads on exactly its own architecture: `120a` on sm_120,
    // `121a` on sm_121 (DGX Spark), never on sm_100/103 (B200/B300). On a device the build has
    // no FP4 cubin for, the driver falls back to the only other PTX in the fatbin, compute_89,
    // which was built with __CUDA_ARCH__ == 890 and whose W4A4 body is __trap(); Hopper's sm_90a
    // cubin traps on W4A4 the same way.
    if (weights_profile_needs_sm120(weights_profile) && !fp4_tensor_cores(device.sm())) {
        throw std::invalid_argument(
            "this checkpoint's NVFP4 weights need an sm_120 or sm_121 GPU; "
            "serve a non-FP4 export of the model on this device");
    }
    if (options.enable_vision && ((vision_geometry.layers <= 0 && !vision_geometry.encoder_free) || vision_geometry.output_hidden != geometry.hidden)) {
        throw std::invalid_argument("vision planning requires the checkpoint's vision geometry");
    }
    const KvCacheStorage kv_storage = resolve_kv_storage(options.kv_cache, geometry, device.sm());
    if (kv_storage == KvCacheStorage::Fp4E2M1) {
        // The packed rows hold FP4 values exactly; values that never went through the round trip
        // would be rounded on the way in and read back different from the round's own keys.
        const char* forced = std::getenv("SUROGATE_SERVE_KV_FP4_ROUND_TRIP");
        const bool round_trip = forced != nullptr ? std::string_view(forced) == "1"
                                                  : geometry.kv_fp4_round_trip != 0;
        if (!round_trip) {
            throw std::invalid_argument(
                "--kv-cache-dtype fp4 stores the model's own FP4 K/V; this checkpoint does not read "
                "its K/V through the FP4 round trip (geometry.kv_fp4_round_trip)");
        }
        // The kernels over packed rows are built for one attention geometry only (kGqaKvFp4Served in
        // ops/kernel/gqa_attention_kv_fp4.cuh); refuse others here, before any cache fill runs.
        if (geometry.head_dim != 256 || geometry.query_heads != 16 || geometry.kv_heads != 2) {
            throw std::invalid_argument(
                "--kv-cache-dtype fp4 is served for 16 query heads over 2 KV heads of 256 only");
        }
        // Hopper prefills through FA3, which reads no packed rows.
        if (device.sm() == 90) {
            throw std::invalid_argument("--kv-cache-dtype fp4 is not served on Hopper (sm_90)");
        }
    }
    SequencePlanningInputs inputs{
        .weights_profile = weights_profile,
        .geometry        = geometry,
        .vision_geometry = vision_geometry,
        .capacity        = options.max_context,
        .max_concurrency = options.max_concurrency,
        .prefill_chunk   = std::min(
            std::max(options.prefill_chunk,
                     options.enable_vision && vision_geometry.attention_mode
                           ? ((static_cast<std::uint32_t>(vision_geometry.max_image_tokens) + 127U) /
                            128U) *
                               128U
                           : 0U),
            options.max_context),
        .adaptive_dflash       = options.speculative.adaptive,
        .draft_window          = options.speculative.draft_tokens,
        // A pipeline's stages keep one lane wherever they run, so they always agree.
        .speculative_max_lanes = options.speculative.max_lanes != 0 ? options.speculative.max_lanes
                                 : options.pipeline_stage_last != 0 ? kDefaultSpeculationLanes
                                                                    : default_speculation_lanes(device.sm()),
        .speculative_backend   = options.speculative.backend,
        .kv_dtype              = kv_storage_dtype(kv_storage),
        .kv_quant_group = kv_storage == KvCacheStorage::Int8Group64 ? family::kKvQuantGroup : 0,
        .kv_skip_layers = family::detail::kv_precision_layers(geometry, options.kv_cache_skip_layers),
        .elastic_kv                = options.elastic_kv,
        .elastic_kv_overcommit     = options.elastic_kv_overcommit,
        .kv_window_elastic         = [&] {
            // M3-C: the window class follows demand on the elastic pool.
            const char* raw = std::getenv("SUROGATE_SERVE_KV_WINDOW_ELASTIC");
            if (raw != nullptr && *raw != '\0') { return options.elastic_kv && std::strcmp(raw, "0") != 0; }
            // An explicit capacity plans as auto does, so the same token count reserves the same
            // memory: the window pages are charged to the Main pages instead of a static class sized
            // for every lane at once. Before, an explicit capacity kept that static class beside
            // the full count of Main pages: Inkling-2-Mini with DFlash, 8 lanes at 262,144, reserved
            // 2,746 MiB of window class where auto held a 672 MiB floor, and the capacity auto had
            // resolved (558,592 tokens) was refused at startup when passed back explicitly.
            // A pipeline stage with an operator's explicit capacity keeps the static class: the
            // stages' charges differ, and only the auto preflight shares pages net of them
            // (runtime/engine/pipeline_kv_share.h); a stage whose explicit capacity is that shared
            // resolution counts as auto (EngineOptions::kv_capacity_resolved_automatically).
            const bool pipeline_stage =
                !(options.pipeline_stage_first == 0 && options.pipeline_stage_last == 0) &&
                (options.pipeline_stage_first > 0 || options.pipeline_stage_last < geometry.layers);
            return options.elastic_kv && (options.kv_capacity.mode == KvCapacityMode::Automatic ||
                                          options.kv_capacity_resolved_automatically || !pipeline_stage);
        }(),
        .proposal_head             = options.speculative.proposal_head,
        .features                  = family::startup_features(options),
        .use_cuda_graph            = options.use_cuda_graph,
        .lora_enabled              = options.lora_enable || !options.lora_payloads.empty(),
        .device                    = options.device,
        .pipeline_stage_first      = options.pipeline_stage_first,
        .pipeline_stage_last       = options.pipeline_stage_last,
        .pipeline_import_pinned    = options.pipeline_import_pinned,
        .pipeline_boundary_columns = options.pipeline_boundary_columns,
        .prefix_cache_host_bytes   = options.prefix_cache_host_bytes,
        .weights_identity          = [&] {
            std::uint64_t h = 0xcbf29ce484222325ULL;
            const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ULL; };
            for (const char c : options.artifact_path.string()) { mix(static_cast<unsigned char>(c)); }
            std::error_code error;
            mix(static_cast<std::uint64_t>(std::filesystem::file_size(options.artifact_path, error)));
            const auto written = std::filesystem::last_write_time(options.artifact_path, error);
            if (!error) { mix(static_cast<std::uint64_t>(written.time_since_epoch().count())); }
            return h;
        }(),
    };
    const std::uint32_t logical_pages = page_count(inputs.capacity);
    std::uint32_t minimum_pages = std::max(logical_pages, inputs.max_concurrency);
    std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(inputs.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }

    auto planner     = std::make_unique<family::detail::SequencePlannerImpl<Variant>>();
    planner->inputs  = inputs;
    planner->minimum = build_sequence_candidate(inputs, minimum_pages);
    // M3-C: an elastic window class charges every text allocation its window pages in the
    // main ledger, so one full-context request needs logical_pages + charge and every lane at full
    // context max_concurrency x that. Without it the curve topped out at max_concurrency x
    // logical_pages: --max-num-seqs 1 --max-model-len 98304 resolved 1,536 pages and refused a
    // 92.6k prompt (1,447 pages + 175 charged) with nothing else in the pool (one RTX 5090).
    // The lane term of the minimum keeps its meaning (every graph-capture row holds one page, now
    // charged one window page as well). Zero charge (every model without an elastic window class)
    // leaves the curve as it was.
    // An operator's explicit capacity (not a pipeline stage's shared resolution of auto).
    const bool operator_capacity =
        options.kv_capacity.mode == KvCapacityMode::Explicit && !options.kv_capacity_resolved_automatically;
    if (const std::uint32_t charge = planner->minimum->persistent.kv_window_lane_charge_pages; charge != 0) {
        const std::uint64_t per_lane = static_cast<std::uint64_t>(logical_pages) + charge;
        // An operator's explicit capacity also holds every lane with one page and its window
        // charge at once, as the static class did (one page a lane, the window beside it): the
        // default --max-model-len capacity of a small-window model with many lanes would
        // otherwise admit fewer lanes than it has (Gemma 3, 8,192 x 16 lanes: 223 pages, two
        // short requests). Auto keeps its own minimum; it resolves far above it.
        const std::uint64_t lane_term =
            operator_capacity ? charge : planner->minimum->persistent.kv_window_page_charge_pages;
        const std::uint64_t minimum64 = std::max<std::uint64_t>(
            per_lane, static_cast<std::uint64_t>(inputs.max_concurrency) * (1ULL + lane_term));
        maximum_pages64 = static_cast<std::uint64_t>(inputs.max_concurrency) * per_lane;
        if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("maximum Main KV page count exceeds uint32");
        }
        minimum_pages    = static_cast<std::uint32_t>(minimum64);
        // Every candidate lays out the curve's whole span: with the span following the page count
        // past lanes x logical_pages, a plane's granule rounding made bytes per page differ between
        // the minimum, minimum + 1 and the resolved count, and small auto shapes (16,384 x 4,
        // 32,768 x 4) refused to start: "physical sequence layout is not affine" (M5).
        inputs.main_page_virtual_floor = static_cast<std::uint32_t>(maximum_pages64);
        planner->inputs  = inputs;
        planner->minimum = build_sequence_candidate(inputs, minimum_pages);
        if (planner->minimum->persistent.kv_window_lane_charge_pages != charge) {
            throw std::logic_error("KV window lane charge depends on the page count");
        }
    }
    const auto maximum_pages = static_cast<std::uint32_t>(maximum_pages64);
    // Window KV: the upper bound validate_target_options leaves to the curve. A pipeline stage's shared
    // capacity resolved from auto is the smallest stage's resolution of its own curve, so it never exceeds
    // this stage's maximum (lanes x (logical + window charge)); one that does means the stages planned
    // different curves, and clamping it here would give this stage a pool the others do not share.
    if (options.kv_capacity.mode == KvCapacityMode::Explicit && options.kv_capacity_resolved_automatically &&
        page_count(options.kv_capacity.explicit_tokens) > maximum_pages) {
        throw std::invalid_argument(
            "pipeline stage KV capacity " + std::to_string(options.kv_capacity.explicit_tokens) +
            " tokens exceeds this stage's maximum of " +
            std::to_string(static_cast<std::uint64_t>(maximum_pages) * kPagedKVPageSize) +
            " (max_concurrency x (max_context + window charge))");
    }
    // An operator's explicit capacity: at most what every lane at full context holds (with an
    // elastic window class, its charge too), the curve's maximum and auto's largest resolution.
    if (operator_capacity && page_count(options.kv_capacity.explicit_tokens) > maximum_pages) {
        throw std::invalid_argument("kv_capacity is outside the usable range for max_context and max_concurrency");
    }
    planner->curve   = runtime::SequenceCapacityCurve{
          .main_page_tokens                     = static_cast<std::uint32_t>(kPagedKVPageSize),
          .minimum_main_page_groups             = minimum_pages,
          .maximum_main_page_groups             = maximum_pages,
          .minimum_device_reservation_bytes     = planner->minimum->device_reservation_bytes,
          .bytes_per_additional_main_page_group = 0,
          .window_lane_charge_pages             = planner->minimum->persistent.kv_window_lane_charge_pages,
          .graph_allowance_bytes                = planner->minimum->graph_allowance_bytes,
    };
    if (minimum_pages < maximum_pages) {
        auto adjacent = build_sequence_candidate(inputs, minimum_pages + 1U);
        if (adjacent->device_reservation_bytes < planner->minimum->device_reservation_bytes) {
            throw std::logic_error("Sequence layout has a negative KV capacity stride");
        }
        planner->curve.bytes_per_additional_main_page_group =
            adjacent->device_reservation_bytes - planner->minimum->device_reservation_bytes;
    }
    return planner;
}

std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<family::detail::SequencePlannerImpl<Variant>> planner,
                            std::uint32_t main_page_groups) {
    if (planner == nullptr || planner->minimum == nullptr) {
        throw std::invalid_argument("Qwen3.6 sequence planner is empty");
    }
    const std::size_t expected = planner->curve.reservation_bytes(main_page_groups);
    std::unique_ptr<SequencePlanImpl> plan;
    if (main_page_groups == planner->curve.minimum_main_page_groups) {
        plan = std::move(planner->minimum);
    } else {
        plan = build_sequence_candidate(planner->inputs, main_page_groups);
    }
    if (plan->device_reservation_bytes != expected) {
        throw std::logic_error(
            "Qwen3.6 physical sequence layout is not affine in Main KV page capacity");
    }
    return plan;
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS
