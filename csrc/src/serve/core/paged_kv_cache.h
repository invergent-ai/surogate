#pragma once

#include "core/elastic_kv_region.h"
#include "core/kv_window_pages.h"
#include "core/layout.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sinfer {

inline constexpr std::int32_t kPagedKVPageSize = 64;
static_assert(kKvWindowPageTokens == static_cast<std::uint32_t>(kPagedKVPageSize),
              "the window page manager counts in the pool's pages");
// Mapping quantum of an elastic pool's planes: the CUDA VMM minimum on every device we serve.
// Fixed at plan time so the layout is a pure host computation; the region checks it against
// the device's actual granularity when it reserves.
inline constexpr std::size_t kElasticKvGranuleBytes = std::size_t{2} << 20;

/// The K/V dtype of a packed FP4 cache (KvCacheStorage::Fp4E2M1): its planes are bytes, a row of
/// a head's D values being D/2 bytes of E2M1 codes then D/16 E4M3 block scales
/// (ops/kernel/gqa_attention_kv_fp4.cuh). U8 is no other cache's dtype.
inline constexpr DType kPagedKVFp4Dtype = DType::U8;

/// Leading extent of a K or V plane row of `head_dim` values stored as `dtype`: the values
/// themselves, or the packed FP4 row's bytes.
[[nodiscard]] constexpr std::int32_t paged_kv_row_extent(DType dtype, std::int32_t head_dim) noexcept {
    return dtype == kPagedKVFp4Dtype ? head_dim / 2 + head_dim / 16 : head_dim;
}

/**
 * Non-owning, single-sequence view consumed by growing-cache Ops.
 *
 * Physical plane order is fixed by the owning homogeneous pool and validated by the consuming
 * Op. block_table is one contiguous I32 logical-block row.
 */
struct PagedKVLayerView {
    Tensor k_pages;
    Tensor v_pages;
    Tensor k_scale_pages;
    Tensor v_scale_pages;
    // Model-specific indexer state, sharing K/V pages and block tables.
    // QSA: BF16 keys. GLM: three FP32 components (key, gate, pooled key).
    Tensor indexer_pages;
    Tensor block_table;
    std::int32_t head_dim     = 0;
    std::int32_t num_kv_heads = 0;
    DType dtype               = DType::BF16;
    std::int32_t quant_group  = 0;
};

/**
 * Non-owning multi-sequence view consumed by batched growing-cache Ops.
 *
 * Physical planes and the complete block-table matrix are shared by every logical row in one
 * invocation. block_tables is contiguous I32 [logical_pages, table_rows]; the consuming Op
 * receives its per-row table selectors separately.
 */
struct PagedKVBatchLayerView {
    Tensor k_pages;
    Tensor v_pages;
    Tensor k_scale_pages;
    Tensor v_scale_pages;
    Tensor indexer_pages; // see PagedKVLayerView
    Tensor block_tables;
    std::int32_t head_dim     = 0;
    std::int32_t num_kv_heads = 0;
    DType dtype               = DType::BF16;
    std::int32_t quant_group  = 0;
};

// A pool plane is storage-only. Consumers assign K/V/layer meaning to plane indices.
struct PagedKVPlaneSpec {
    DType dtype                 = DType::BF16;
    std::int32_t leading_extent = 0;
    std::int32_t head_extent    = 0;
    std::size_t alignment       = 256;
    // Tokens a query of this plane's layer reads back through its sliding window, 0 for a layer
    // that attends to the whole context. A plane with a window belongs to the pool's WINDOW class
    // (DESIGN-window-kv.md): own page ids, free list and block table, and only the pages the
    // window can still read stay mapped. A pool none of whose planes has one is today's pool.
    std::int32_t window          = 0;
};

enum class PagedKVPlaneOrder : std::uint8_t {
    PageMajor,
    HeadMajor,
};

struct PagedKVPoolSpec {
    std::uint32_t page_group_count      = 0;
    std::uint32_t logical_page_capacity = 0;
    std::int32_t table_rows             = 0;
    PagedKVPlaneOrder plane_order       = PagedKVPlaneOrder::PageMajor;
    // Planes live in their own demand-mapped region (core/elastic_kv_region.h) rather than
    // the backing arena; physical memory then follows the pages in use. PageMajor only.
    bool elastic                        = false;
    // Elastic pools: the pages that may hold physical memory at once. Admission is bounded by
    // this, the page count above being only the virtual span any one sequence may reach into.
    // Zero means the whole pool.
    std::uint32_t physical_page_cap     = 0;
    // Elastic pools: the cap above is a guaranteed floor, not a ceiling; entitlements past it
    // go through the region's device-wide gate (ElasticKvRegion::try_entitle), so admission
    // is bounded by the page count and by what the device actually has free.
    bool overcommit                     = false;
    std::vector<PagedKVPlaneSpec> planes;
    // Window class size (ignored when no plane has a window; kv_window_pages.h
    // plan_kv_window_class): pages for the lanes, pages for shared-prefix window images, and
    // the most tokens one forward writes (each forward maps only that far ahead).
    std::uint32_t window_lane_pages     = 0;
    std::uint32_t window_image_pages    = 0;
    std::uint32_t window_forward_tokens = 0;
    // M3-C (KV-lever design C; elastic pools only): the window planes are
    // demand-mapped in their own region, whose guaranteed size is `window_floor_pages`; every
    // reserved allocation is charged `window_lane_charge` window pages in THIS pool's page ledger
    // (as main-page equivalents), shared-prefix window images their own pages when captured.
    // The lane / image page counts above are then only the virtual span.
    bool window_elastic                 = false;
    std::uint32_t window_floor_pages    = 0;
    std::uint32_t window_lane_charge    = 0;
};

struct PagedKVPlaneLayout {
    PagedKVPlaneSpec spec;
    TensorRegion storage;
};

struct PagedKVPoolLayout {
    PagedKVPoolSpec spec;
    std::vector<PagedKVPlaneLayout> planes;
    TensorRegion block_tables;
    // Elastic pools: the planes' offsets are relative to a separate region of this many
    // bytes, mapped in granules of this many pages. Zero for pools inside the arena.
    std::size_t elastic_plane_bytes     = 0;
    std::uint32_t elastic_granule_pages = 0;
    // Window class: its largest window, its page count (lanes + images + the sentinel, which is
    // the last page) and its block tables. Zero / empty when no plane has a window.
    std::uint32_t window_tokens        = 0;
    std::uint32_t window_page_count    = 0;
    TensorRegion window_block_tables;
    // Elastic window class (M3-C): its planes' offsets are relative to a separate region of this
    // many bytes, mapped in granules of this many window pages. Zero for a class in the arena.
    std::size_t window_elastic_bytes     = 0;
    std::uint32_t window_granule_pages   = 0;

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
    [[nodiscard]] std::size_t metadata_bytes() const noexcept;
};

/// What an elastic pool needs from its engine to map on demand.
struct PagedKVElasticOptions {
    int device                     = 0;
    std::size_t (*free_bytes_probe)() = nullptr; ///< tests: what the overcommit gate reads as free
    cudaStream_t fence_stream      = nullptr;
    std::uint32_t reserve_granules = 4;
    std::size_t headroom_bytes     = 0;       ///< overcommit: what the gate leaves free
};

[[nodiscard]] PagedKVPoolLayout plan_paged_kv_pool(LayoutBuilder& builder,
                                                   const PagedKVPoolSpec& spec);

class PagedKVAllocation;
class PagedKVPool;
struct PagedKVResize;

/// A copy of one sequence's window-class pages behind a frontier, owned by a shared prefix entry
/// so a fork can copy them back (window pages are never borrowed: borrowed ones would live as
/// long as any fork's prefix chain). Its pages come from the class's image region and return
/// there when the image dies.
class PagedKVWindowImage {
public:
    PagedKVWindowImage(const PagedKVWindowImage&)            = delete;
    PagedKVWindowImage& operator=(const PagedKVWindowImage&) = delete;
    ~PagedKVWindowImage();

    [[nodiscard]] std::uint32_t tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const KvWindowSlot> slots() const noexcept { return slots_; }

private:
    friend class PagedKVPool;
    PagedKVWindowImage() = default;
    PagedKVPool* pool_ = nullptr;
    std::uint32_t tokens_ = 0;
    std::uint32_t charge_ = 0; ///< elastic class: main-ledger pages this image is charged
    std::vector<KvWindowSlot> slots_; ///< logical page of the source, physical page of the image
};

/// Window-class occupancy, for startup lines and the window-paging tests.
struct PagedKVWindowOccupancy {
    std::uint32_t window_tokens = 0;
    std::uint32_t lane_pages    = 0;
    std::uint32_t image_pages   = 0;
    std::uint32_t lane_in_use   = 0;
    std::uint32_t lane_peak     = 0;
    std::uint32_t image_in_use  = 0;
    std::size_t page_bytes      = 0; ///< bytes one window page occupies across the class's planes
    // Elastic class (M3-C); zero for a class in the arena.
    bool elastic                  = false;
    std::uint32_t granule_pages   = 0;
    std::uint32_t mapped_pages    = 0; ///< window pages whose granule is mapped (in use + reserve + holes)
    std::uint32_t floor_pages     = 0;
    std::uint32_t charged_pages   = 0; ///< window pages charged to holders (allocations, images)
    std::uint32_t moved_pages     = 0; ///< compaction moves so far
};

struct PagedKVHostImage {
    std::uint32_t pages = 0;
    std::vector<std::vector<std::byte>> planes;
    [[nodiscard]] std::size_t bytes() const noexcept {
        std::size_t total = 0;
        for (const auto& plane : planes) { total += plane.size(); }
        return total;
    }
};

/**
 * Physical occupancy of one pool at an instant, for demand-mapped-KV sizing.
 *
 * The pool's pages are all physically resident today, so `pages_in_use` is the demand a
 * VMM-backed pool would have had to map. `resident_pages_at_granule` is what such a pool
 * could not have unmapped: pages are mapped in granules (the CUDA VMM minimum is 2 MiB per
 * mapping, and a plane-major pool must map that much in every plane), and a granule stays
 * resident while any single page in it is in use. The gap between the two is what page
 * layout costs; the gap between `page_group_count` and `pages_in_use` is the whole prize.
 */
struct PagedKVOccupancy {
    std::uint32_t page_group_count          = 0;
    std::uint32_t entitled_pages            = 0;
    std::uint32_t pages_in_use              = 0;
    std::uint32_t granule_pages             = 0; ///< 0 when the plane order is not page-mappable
    std::uint32_t resident_pages_at_granule = 0;
    /// Pages whose granule is physically mapped right now: every page for a pool inside the
    /// arena, the demand-mapped set (in use plus the reserve) for an elastic one.
    std::uint32_t mapped_pages              = 0;
    std::uint32_t capacity_pages            = 0; ///< pages admission may commit (see PagedKVPoolSpec)
    std::size_t page_bytes                  = 0; ///< bytes one page occupies across every plane
    // Elastic window class (M3-C); zero without one. Window pages are counted in window pages of
    // `window_page_bytes` each (all window planes), not in main pages.
    std::uint32_t window_mapped_pages       = 0; ///< window pages whose granule is mapped
    std::uint32_t window_charged_pages      = 0; ///< window pages charged to holders in the main ledger
    std::uint32_t window_floor_pages        = 0; ///< the class's guaranteed (planned) pages
    std::uint32_t window_granule_pages      = 0; ///< window pages per mapping granule
    std::size_t window_page_bytes           = 0;
};

class PagedKVPool : private KvWindowPageSource {
public:
    /// `elastic` is consulted only when the layout's spec is elastic, and is then required.
    PagedKVPool(DeviceSpan backing, const PagedKVPoolLayout& layout,
                const PagedKVElasticOptions* elastic = nullptr);

    PagedKVPool(const PagedKVPool&)            = delete;
    PagedKVPool& operator=(const PagedKVPool&) = delete;
    PagedKVPool(PagedKVPool&&)                 = delete;
    PagedKVPool& operator=(PagedKVPool&&)      = delete;

    [[nodiscard]] std::uint32_t page_group_count() const noexcept;
    /// Pages admission may commit: the physical cap of an elastic pool, else every page.
    [[nodiscard]] std::uint32_t capacity_pages() const noexcept;
    [[nodiscard]] std::uint32_t logical_page_capacity() const noexcept;
    [[nodiscard]] std::int32_t table_row_count() const noexcept;
    [[nodiscard]] std::size_t plane_count() const noexcept;
    [[nodiscard]] const Tensor& plane(std::size_t index) const;
    [[nodiscard]] const Tensor& block_tables() const noexcept;
    [[nodiscard]] Tensor block_table_row(std::int32_t row) const;

    [[nodiscard]] std::uint32_t entitled_pages() const noexcept;
    [[nodiscard]] std::uint32_t mapped_pages() const noexcept;
    [[nodiscard]] std::uint32_t free_pages() const noexcept;
    /// With an elastic window class the allocation's window charge is part of the test.
    [[nodiscard]] bool can_reserve(std::uint32_t page_entitlement) const noexcept;
    /// May an allocation's entitlement go from `old_pages` to `new_pages`? Page arithmetic,
    /// and for an overcommitting elastic pool the device gate; admission asks this.
    [[nodiscard]] bool can_replace_entitlement(std::uint32_t old_pages,
                                               std::uint32_t new_pages) const noexcept;
    /// As above with `extra` more ledger pages booked beside the entitlement (an elastic window
    /// class's charge for an allocation not made yet; not part of the logical-capacity test).
    [[nodiscard]] bool can_replace_entitlement(std::uint32_t old_pages, std::uint32_t new_pages,
                                               std::uint32_t extra) const noexcept;
    [[nodiscard]] PagedKVAllocation reserve(std::uint32_t page_entitlement);
    /// As reserve, charging `window_pages` window pages instead of the class's lane charge (graph
    /// capture rows hold one). Same as reserve without an elastic window class.
    [[nodiscard]] PagedKVAllocation reserve(std::uint32_t page_entitlement, std::uint32_t window_pages);
    // Full prefix pages remain owned by source. The incomplete boundary page is
    // private, copied device-to-device before any suffix writes can reach it.
    [[nodiscard]] PagedKVAllocation fork_prefix(std::shared_ptr<const PagedKVAllocation> source,
        std::uint32_t tokens, std::uint32_t page_entitlement, cudaStream_t stream);
    // Hands the first `pages` mapped pages of `allocation` to a new allocation, which
    // `allocation` then borrows like a fork: they stay mapped and in place, and outlive it
    // while anything else forks them. Pool totals are unchanged; only ownership moves.
    [[nodiscard]] std::shared_ptr<const PagedKVAllocation> share_prefix(PagedKVAllocation& allocation,
                                                                        std::uint32_t pages);
    void copy_pages(std::span<const std::int32_t> source, std::span<const std::int32_t> destination,
                    cudaStream_t stream) const;

    /// Occupancy snapshot. `granule_bytes` is the mapping quantum a demand-mapped pool would
    /// use per plane (the CUDA VMM minimum allocation granularity). Allocation-free, so callers
    /// holding the execution lock in a noexcept path can use it.
    [[nodiscard]] PagedKVOccupancy
    occupancy(std::size_t granule_bytes = 2ULL * 1024ULL * 1024ULL) const noexcept;

    // Zeros only the named physical page groups across every storage plane.
    void zero_pages(std::span<const std::int32_t> page_ids, cudaStream_t stream = nullptr,
                    int byte = 0);
    // Images are in logical page order and include every plane, including quantization
    // scales and indexer state. The caller fences the stream before using/freeing host data.
    [[nodiscard]] PagedKVHostImage download_pages(std::span<const std::int32_t> page_ids,
                                                 cudaStream_t stream) const;
    void upload_pages(const PagedKVHostImage& image, std::span<const std::int32_t> page_ids,
                       cudaStream_t stream) const;
    // The same image in caller-owned host memory, one destination per plane of
    // `image_plane_bytes(plane, page_ids.size())` bytes. Nothing waits: into page-locked memory
    // the copies stay asynchronous on `stream`, which orders them against later use.
    [[nodiscard]] std::size_t image_plane_bytes(std::size_t plane, std::size_t pages) const;
    void download_pages_to(std::span<const std::int32_t> page_ids, std::span<std::byte* const> planes,
                           cudaStream_t stream) const;
    /// `planes` hold an image of `image_pages` pages; its first `page_ids.size()` are restored.
    void upload_pages_from(std::span<const std::byte* const> planes, std::uint32_t image_pages,
                           std::span<const std::int32_t> page_ids, cudaStream_t stream) const;

    /// The demand-mapped plane region, or null for a pool inside the arena.
    [[nodiscard]] ElasticKvRegion* elastic_region() noexcept { return elastic_.get(); }

    // ---- Window class (DESIGN-window-kv.md). Every call below is a no-op or empty for a pool
    // without windowed planes, and every function above then acts on all planes exactly as
    // before; with a window class, the functions above (copies, images, zeroing, occupancy)
    // act on the FULL-context planes only and these on the windowed ones.
    [[nodiscard]] bool has_window_class() const noexcept { return window_tokens_ != 0; }
    [[nodiscard]] std::uint32_t window_tokens() const noexcept { return window_tokens_; }
    [[nodiscard]] std::uint32_t window_forward_tokens() const noexcept { return window_forward_tokens_; }
    [[nodiscard]] bool plane_windowed(std::size_t plane) const noexcept {
        return plane < plane_windowed_.size() && plane_windowed_[plane];
    }
    /// Planes outside the window class, which image / copy / zero calls above address in order:
    /// `plane_count()` when the pool has no window class.
    [[nodiscard]] std::size_t full_plane_count() const noexcept { return full_planes_.size(); }
    [[nodiscard]] std::size_t window_plane_count() const noexcept { return window_planes_.size(); }
    /// The `k`-th full-context plane (= `plane(k)` without a window class) / windowed plane.
    [[nodiscard]] const Tensor& full_plane(std::size_t k) const { return planes_.at(full_planes_.at(k)); }
    [[nodiscard]] const Tensor& window_plane(std::size_t k) const { return planes_.at(window_planes_.at(k)); }
    [[nodiscard]] const Tensor& window_block_tables() const noexcept { return window_block_tables_; }
    [[nodiscard]] Tensor window_block_table_row(std::int32_t row) const;
    [[nodiscard]] std::int32_t window_sentinel_page() const noexcept { return window_sentinel_; }
    /// Bytes of `pages` pages of the `k`-th windowed plane in a host image.
    [[nodiscard]] std::size_t window_image_plane_bytes(std::size_t k, std::size_t pages) const;
    void download_window_pages_to(std::span<const std::int32_t> physical,
                                  std::span<std::byte* const> planes, cudaStream_t stream) const;
    void upload_window_pages_from(std::span<const std::byte* const> planes, std::uint32_t image_pages,
                                  std::span<const std::int32_t> physical, cudaStream_t stream) const;
    /// Copies `allocation`'s window pages behind `tokens` into image pages; null when they are
    /// not all live or the image region is full (a shared-prefix capture is opportunistic).
    [[nodiscard]] std::shared_ptr<const PagedKVWindowImage>
    capture_window_image(const PagedKVAllocation& allocation, std::uint32_t tokens, cudaStream_t stream);
    [[nodiscard]] PagedKVWindowOccupancy window_occupancy() const noexcept;

    // ---- Elastic window class (M3-C). All of these are zero / no-ops without one.
    [[nodiscard]] bool window_elastic() const noexcept { return window_elastic_ != nullptr; }
    [[nodiscard]] ElasticKvRegion* window_elastic_region() noexcept { return window_elastic_.get(); }
    /// Main-ledger pages `window_pages` window pages stand for (0 without an elastic class).
    [[nodiscard]] std::uint32_t window_charge_for(std::uint32_t window_pages) const noexcept;
    /// The charge a reserve() books for a sequence's window pages.
    [[nodiscard]] std::uint32_t window_lane_charge_pages() const noexcept {
        return window_charge_for(window_lane_charge_);
    }
    /// At a round boundary: empties the highest granules of the class into holes below (bitwise
    /// page copies on `stream`; the owners' slots and block-table entries follow), so physical
    /// memory tracks the pages in use. Pages of `pinned` allocations stay where they are (a host
    /// copy may still read them); images and the sentinel never move. Returns pages moved.
    std::uint32_t compact_window_class(std::span<const PagedKVAllocation* const> pinned, cudaStream_t stream,
                                       std::uint32_t max_moves = 64);

private:
    friend class PagedKVAllocation;
    friend class PagedKVWindowImage;

    // KvWindowPageSource: the lane region of the window class.
    [[nodiscard]] std::int32_t take_window_page() override;
    void give_back_window_page(std::int32_t physical) noexcept override;
    void copy_window_pages(std::span<const std::int32_t> source, std::span<const std::int32_t> destination,
                           cudaStream_t stream) const;
    void zero_window_page(std::int32_t page, cudaStream_t stream) const;
    [[nodiscard]] bool window_page_writable(std::int32_t page) const noexcept {
        return page >= 0 && static_cast<std::uint32_t>(page) < window_page_count_ && page != window_sentinel_;
    }
    /// Pages of the image region, lowest first; elastic classes map them. Null when it is full.
    [[nodiscard]] std::int32_t take_window_image_page();
    void give_back_window_image_page(std::int32_t page) noexcept;
    /// The ledger has room for `pages` more (capacity and, under overcommit, the device gate).
    [[nodiscard]] bool ledger_fits(std::uint32_t pages) const noexcept;
    /// Elastic class: book / return window pages in the window region's entitlement.
    void charge_window_pages(std::int64_t delta) noexcept;
    void register_window_holder(PagedKVAllocation* holder) { window_holders_.push_back(holder); }
    void replace_window_holder(PagedKVAllocation* from, PagedKVAllocation* to) noexcept;
    void transfer_planes(const std::vector<std::size_t>& planes, std::uint32_t page_limit,
                         std::span<const std::int32_t> ids, std::span<std::byte* const> host,
                         std::uint32_t image_pages, bool to_device, cudaStream_t stream) const;
    friend void resize_paged_kv_bundle(std::span<const PagedKVResize> changes);

    [[nodiscard]] std::vector<std::int32_t> take_pages(std::uint32_t count,
                                                       std::int32_t preferred_first);
    void return_pages(std::span<const std::int32_t> pages) noexcept;
    void add_entitlement(std::uint32_t pages) noexcept;
    void replace_entitlement(std::uint32_t old_pages, std::uint32_t new_pages) noexcept;
    void acquire_row(std::int32_t row);
    void release_row(std::int32_t row) noexcept;

    PagedKVPoolSpec spec_;
    std::unique_ptr<ElasticKvRegion> elastic_; ///< owns the planes' memory when elastic
    // Overcommit: the entitlement total the device gate last approved. Admission asks with
    // can_reserve/can_replace_entitlement and reserves a moment later; the per-round ledger
    // resync in between must not make the reservation ask the gate a second time.
    mutable std::uint32_t gate_approved_total_ = 0;
    [[nodiscard]] bool gate_allows(std::uint32_t total_pages) const noexcept;
    std::vector<Tensor> planes_;
    Tensor block_tables_;
    std::vector<std::int32_t> free_page_ids_;

    std::vector<bool> row_in_use_;
    std::uint32_t entitled_pages_ = 0;
    std::uint32_t mapped_pages_   = 0;

    // Window class; all empty / zero for a pool without windowed planes.
    std::vector<bool> plane_windowed_;
    std::vector<std::size_t> full_planes_;   ///< indices into planes_, in order
    std::vector<std::size_t> window_planes_; ///< indices into planes_, in order
    std::uint32_t window_tokens_         = 0;
    std::uint32_t window_forward_tokens_ = 0;
    std::uint32_t window_lane_pages_     = 0;
    std::uint32_t window_image_pages_    = 0;
    std::int32_t window_sentinel_        = -1;
    Tensor window_block_tables_;
    std::vector<std::int32_t> window_lane_free_;  ///< sorted descending: the back is the lowest page
    std::vector<std::int32_t> window_image_free_; ///< sorted descending
    std::uint32_t window_lane_peak_ = 0;
    std::uint32_t window_page_count_ = 0;
    // Elastic window class (M3-C).
    std::unique_ptr<ElasticKvRegion> window_elastic_;
    std::uint32_t window_lane_charge_   = 0; ///< window pages per reserved allocation
    std::uint32_t window_floor_pages_   = 0;
    std::uint32_t window_charged_pages_ = 0; ///< window pages charged to allocations and images
    std::uint32_t window_moved_pages_   = 0;
    std::size_t window_page_bytes_      = 0; ///< one window page across the class's planes
    std::size_t main_page_bytes_        = 0; ///< one page across the full-context planes
    std::vector<PagedKVAllocation*> window_holders_; ///< allocations with a window class (compaction)
};

class PagedKVAllocation {
public:
    PagedKVAllocation() noexcept = default;
    ~PagedKVAllocation();

    PagedKVAllocation(const PagedKVAllocation&)            = delete;
    PagedKVAllocation& operator=(const PagedKVAllocation&) = delete;
    PagedKVAllocation(PagedKVAllocation&& other) noexcept;
    PagedKVAllocation& operator=(PagedKVAllocation&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] std::uint32_t page_entitlement() const noexcept;
    [[nodiscard]] std::uint32_t owned_entitlement() const noexcept;
    [[nodiscard]] std::uint32_t borrowed_pages() const noexcept { return borrowed_pages_; }
    /// The allocation the first `borrowed_pages()` pages are borrowed from (a fork's source, a
    /// shared prefix), null when none are; it may borrow in turn.
    [[nodiscard]] const PagedKVAllocation* prefix() const noexcept { return prefix_.get(); }
    [[nodiscard]] std::uint32_t mapped_page_count() const noexcept;
    [[nodiscard]] std::uint32_t mapped_token_capacity() const noexcept;
    [[nodiscard]] std::int32_t bound_row() const noexcept;
    [[nodiscard]] std::span<const std::int32_t> page_ids() const noexcept;
    [[nodiscard]] bool belongs_to(const PagedKVPool& pool) const noexcept;

    void set_page_entitlement(std::uint32_t pages);
    void cancel_unmapped_entitlement() noexcept;
    void materialize_pages(std::uint32_t pages, cudaStream_t stream = nullptr);
    void materialize_tokens(std::uint32_t tokens, cudaStream_t stream = nullptr);
    /// With a stream, the trimmed block-table entries are overwritten on it with an
    /// out-of-range page id, so a kernel that still addresses a trimmed page faults instead of
    /// reading whatever lane owns that page next. Without one the entries go stale.
    void trim_pages(std::uint32_t pages, cudaStream_t stream = nullptr);
    void trim_tokens(std::uint32_t tokens, cudaStream_t stream = nullptr);

    void bind_row(std::int32_t row, cudaStream_t stream = nullptr);
    void publish_mapping(cudaStream_t stream = nullptr) const;
    void unbind_row() noexcept;
    [[nodiscard]] Tensor block_table() const;

    void release() noexcept;

    // ---- Window class (no-ops / empty when the pool has none; DESIGN-window-kv.md section 3).
    /// Before a forward whose first query is `first` and whose writes end at `end`.
    void window_prepare(std::uint32_t first, std::uint32_t end, std::span<const std::uint32_t> pins,
                        cudaStream_t stream);
    /// After `committed` tokens are final: keep the window behind it and the pins.
    void window_settle(std::uint32_t committed, std::span<const std::uint32_t> pins, cudaStream_t stream);
    [[nodiscard]] bool window_covers(std::uint32_t tokens) const noexcept { return window_.covers(tokens); }
    [[nodiscard]] std::span<const KvWindowSlot> window_slots() const noexcept { return window_.slots(); }
    /// Elastic window class (M3-C): main-ledger pages booked for this allocation's window pages,
    /// on top of `owned_entitlement()`; 0 otherwise. Admission arithmetic that releases or keeps
    /// an allocation counts both.
    [[nodiscard]] std::uint32_t window_charge() const noexcept { return window_charge_; }
    /// Fresh pages for `logical` (ascending, unmapped), returned in that order, for an upload.
    [[nodiscard]] std::vector<std::int32_t> window_map_restored(std::span<const std::uint32_t> logical,
                                                                cudaStream_t stream);
    /// A fork's window: fresh pages holding a copy of the image's.
    void window_restore_from_image(const PagedKVWindowImage& image, cudaStream_t stream);
    /// Graph-capture rows: one private window page behind every logical page of the row.
    void window_capture_fill(cudaStream_t stream);
    [[nodiscard]] Tensor window_block_table() const;

private:
    friend class PagedKVPool;
    friend void resize_paged_kv_bundle(std::span<const PagedKVResize> changes);

    PagedKVAllocation(PagedKVPool& pool, std::uint32_t page_entitlement);
    void publish_range(std::uint32_t first_page, std::uint32_t page_count,
                       cudaStream_t stream) const;
    void publish_window(const KvWindowChange& change, cudaStream_t stream) const;
    void publish_window_row(cudaStream_t stream) const;

    PagedKVPool* pool_ = nullptr;
    std::shared_ptr<const PagedKVAllocation> prefix_;
    std::uint32_t borrowed_pages_ = 0;
    std::vector<std::int32_t> page_ids_;
    std::uint32_t page_entitlement_ = 0;
    std::int32_t bound_row_         = -1;
    KvWindowPages window_; ///< inactive (window 0) unless the pool has a window class
    std::uint32_t window_charge_       = 0; ///< main-ledger pages (elastic window class)
    std::uint32_t window_charge_pages_ = 0; ///< the window pages they stand for
};

struct PagedKVReservation {
    PagedKVPool* pool              = nullptr;
    std::uint32_t page_entitlement = 0;
};

// Reserves every requested pool or leaves all pools unchanged.
[[nodiscard]] std::vector<PagedKVAllocation>
reserve_paged_kv_bundle(std::span<const PagedKVReservation> reservations);

struct PagedKVResize {
    PagedKVAllocation* allocation  = nullptr;
    std::uint32_t mapped_pages     = 0;
    std::uint32_t page_entitlement = 0;
};

// Atomically validates a retained-claim/truncate resize vector, then applies it at a GPU boundary.
void resize_paged_kv_bundle(std::span<const PagedKVResize> changes);

} // namespace sinfer
