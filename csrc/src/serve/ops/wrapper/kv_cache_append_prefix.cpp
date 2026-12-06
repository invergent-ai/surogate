#include "core/limits.h"
#include "api/ops/kv_cache_append_prefix.h"

#include "ops/launcher/kv_cache_append_prefix.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::ops {
namespace {

constexpr std::int32_t kHeadDim = 128;
constexpr std::uint32_t kWindow = 4096;

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid shape for " +
                                    std::string(name));
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* name) {
    if (!tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument("kv_cache_append_prefix: " + std::string(name) +
                                    " must be contiguous and non-null");
    }
}

void require_vector_aligned(const Tensor& tensor, const char* name) {
    require_contiguous_nonnull(tensor, name);
    if ((reinterpret_cast<std::uintptr_t>(tensor.data) & 15u) != 0u) {
        throw std::invalid_argument("kv_cache_append_prefix: " + std::string(name) +
                                    " must be 16-byte aligned");
    }
}

detail::KVCacheAppendPrefixPlan validate_inputs(const Tensor& k, const Tensor& v,
                                                const Tensor& positions, const Tensor& counts,
                                                const Tensor& selectors,
                                                KVCacheAppendPrefixExecutionEnvelope envelope) {
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("kv_cache_append_prefix: k/v must be BF16");
    }
    if (positions.dtype != DType::I32 || counts.dtype != DType::I32 ||
        selectors.dtype != DType::I32) {
        throw std::invalid_argument(
            "kv_cache_append_prefix: positions/counts/selectors must be I32");
    }
    const std::int32_t tokens = k.ne[2];
    const std::int32_t batch  = k.ne[3];
    if (tokens < 1) { throw std::invalid_argument("kv_cache_append_prefix: T must be positive"); }
    if (batch < 1 || batch > kMaximumBatchColumns) {
        throw std::invalid_argument("kv_cache_append_prefix: B is out of range");
    }
    const std::int32_t heads = k.ne[1];
    if (heads != 2 && heads != 4 && heads != 8) {
        throw std::invalid_argument("kv_cache_append_prefix: K/V heads must be 2, 4 or 8");
    }
    require_shape(k, kHeadDim, heads, tokens, batch, "k");
    require_shape(v, kHeadDim, heads, tokens, batch, "v");
    require_shape(positions, tokens, batch, 1, 1, "positions");
    require_shape(counts, batch, 1, 1, 1, "counts");
    require_shape(selectors, batch, 1, 1, 1, "selectors");
    require_vector_aligned(k, "k");
    require_vector_aligned(v, "v");
    require_contiguous_nonnull(positions, "positions");
    require_contiguous_nonnull(counts, "counts");
    require_contiguous_nonnull(selectors, "selectors");
    return detail::kv_cache_append_prefix_resolve_plan(tokens, envelope);
}

void validate_paged_cache(const PagedKVBatchLayerView& cache, std::int32_t kv_heads,
                          KVCacheAppendPrefixExecutionEnvelope envelope) {
    if ((cache.dtype != DType::BF16 && cache.dtype != DType::FP8_E4M3FN) ||
        cache.quant_group != 0 || cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim ||
        cache.k_pages.ne[2] <= 0 || cache.k_pages.ne[2] != cache.v_pages.ne[2] ||
        cache.block_tables.ne[0] <= 0 ||
        envelope.max_count >
            static_cast<std::uint32_t>(cache.block_tables.ne[0]) * kPagedKVPageSize) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid paged cache");
    }
    const std::int32_t physical_pages = cache.k_pages.ne[2];
    if (cache.k_pages.dtype != cache.dtype || cache.v_pages.dtype != cache.dtype ||
        cache.k_pages.ne[0] != kHeadDim || cache.k_pages.ne[1] != kPagedKVPageSize ||
        cache.k_pages.ne[3] != kv_heads || cache.v_pages.ne[0] != kHeadDim ||
        cache.v_pages.ne[1] != kPagedKVPageSize || cache.v_pages.ne[2] != physical_pages ||
        cache.v_pages.ne[3] != kv_heads || cache.k_scale_pages.data != nullptr ||
        cache.v_scale_pages.data != nullptr || cache.block_tables.dtype != DType::I32 ||
        cache.block_tables.ne[1] <= 0 || cache.block_tables.ne[2] != 1 ||
        cache.block_tables.ne[3] != 1) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid paged cache tensors");
    }
    require_vector_aligned(cache.k_pages, "cache k pages");
    require_vector_aligned(cache.v_pages, "cache v pages");
    require_contiguous_nonnull(cache.block_tables, "cache block tables");
}

void validate_cyclic_cache(const CyclicKVCacheLayerView& cache, std::int32_t kv_heads,
                           KVCacheAppendPrefixExecutionEnvelope envelope) {
    if (cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim || (cache.capacity != 2048 && cache.capacity != kWindow) ||
        cache.padded_capacity < cache.capacity ||
        cache.padded_capacity >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        envelope.max_count > cache.capacity) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid cyclic cache");
    }
    const auto padded = static_cast<std::int32_t>(cache.padded_capacity);
    if ((cache.k.dtype != DType::BF16 && cache.k.dtype != DType::FP8_E4M3FN) ||
        cache.v.dtype != cache.k.dtype || cache.k.ne[0] != kHeadDim || cache.k.ne[1] != padded ||
        cache.k.ne[2] != kv_heads || cache.v.ne[0] != kHeadDim || cache.v.ne[1] != padded ||
        cache.v.ne[2] != kv_heads || cache.v.ne[3] != cache.lane_capacity ||
        cache.lane_capacity <= 0 || cache.k.ne[3] != cache.lane_capacity) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid cyclic cache tensors");
    }
    require_vector_aligned(cache.k, "cache k");
    require_vector_aligned(cache.v, "cache v");
}

} // namespace

void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            PagedKVBatchLayerView cache, cudaStream_t stream) {
    const auto plan = validate_inputs(k, v, positions, counts, table_rows, envelope);
    validate_paged_cache(cache, k.ne[1], envelope);
    detail::kv_cache_append_prefix_launch(k, v, positions, counts, table_rows, cache, plan, stream);
}

void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& lanes,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            CyclicKVCacheLayerView cache, cudaStream_t stream) {
    const auto plan = validate_inputs(k, v, positions, counts, lanes, envelope);
    validate_cyclic_cache(cache, k.ne[1], envelope);
    detail::kv_cache_append_prefix_launch(k, v, positions, counts, lanes, cache, plan, stream);
}

} // namespace sinfer::ops
