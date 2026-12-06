#include "ops/launcher/kv_cache_append_prefix.h"

#include "core/device.h"
#include "ops/kernel/kv_cache_append_prefix.cuh"

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace sinfer::ops::detail {
namespace {

constexpr int kBlock = 256;

void validate_plan(const Tensor& k, const KVCacheAppendPrefixPlan& plan) {
    if (plan.tokens != k.ne[2] || plan.min_count < 0 || plan.max_count < plan.min_count ||
        plan.max_count > plan.tokens) {
        throw std::invalid_argument("kv_cache_append_prefix: inconsistent plan");
    }
}

template <int Heads, typename CacheT>
void launch_paged(const Tensor& k, const Tensor& v, const Tensor& positions, const Tensor& counts,
                  const Tensor& table_rows, PagedKVBatchLayerView cache,
                  const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    validate_plan(k, plan);
    if (plan.max_count == 0) return;
    auto* cache_k       = static_cast<CacheT*>(cache.k_pages.data);
    auto* cache_v       = static_cast<CacheT*>(cache.v_pages.data);
    const auto* input_k = static_cast<const __nv_bfloat16*>(k.data);
    const auto* input_v = static_cast<const __nv_bfloat16*>(v.data);
    const auto* pos     = static_cast<const std::int32_t*>(positions.data);
    const auto* count   = static_cast<const std::int32_t*>(counts.data);
    const auto* rows    = static_cast<const std::int32_t*>(table_rows.data);
    const auto* tables  = static_cast<const std::int32_t*>(cache.block_tables.data);

    constexpr int tokens_per_block = kBlock / (Heads * 8);
    const dim3 grid(1 + (plan.max_count - 1) / tokens_per_block, k.ne[3], 1);
    kv_cache_append_prefix_paged_kernel<Heads><<<grid, kBlock, 0, stream>>>(
        input_k, input_v, pos, count, rows, cache_k, cache_v, tables, cache.k_pages.ne[2],
        cache.block_tables.ne[0], plan.min_count, plan.max_count, plan.tokens);
    CUDA_CHECK(cudaGetLastError());
}

template <int Heads, typename CacheT>
void launch_cyclic(const Tensor& k, const Tensor& v, const Tensor& positions, const Tensor& counts,
                   const Tensor& lanes, CyclicKVCacheLayerView cache,
                   const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    validate_plan(k, plan);
    if (plan.max_count == 0) return;
    auto* cache_k       = static_cast<CacheT*>(cache.k.data);
    auto* cache_v       = static_cast<CacheT*>(cache.v.data);
    const auto* input_k = static_cast<const __nv_bfloat16*>(k.data);
    const auto* input_v = static_cast<const __nv_bfloat16*>(v.data);
    const auto* pos     = static_cast<const std::int32_t*>(positions.data);
    const auto* count   = static_cast<const std::int32_t*>(counts.data);
    const auto* lane    = static_cast<const std::int32_t*>(lanes.data);
    const int padded    = static_cast<int>(cache.padded_capacity);

    constexpr int tokens_per_block = kBlock / (Heads * 8);
    const dim3 grid(1 + (plan.max_count - 1) / tokens_per_block, k.ne[3], 1);
    kv_cache_append_prefix_cyclic_kernel<Heads><<<grid, kBlock, 0, stream>>>(
        input_k, input_v, pos, count, lane, cache_k, cache_v, plan.min_count, plan.max_count,
        plan.tokens, padded, static_cast<int>(cache.capacity));
    CUDA_CHECK(cudaGetLastError());
}

/// `launch<CacheT>(heads)` with the head count as a template argument.
template <class Launch>
void with_heads(std::int32_t heads, Launch&& launch) {
    switch (heads) {
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    default: throw std::invalid_argument("kv_cache_append_prefix: K/V heads must be 2, 4 or 8");
    }
}

} // namespace

KVCacheAppendPrefixPlan
kv_cache_append_prefix_resolve_plan(std::int32_t tokens,
                                    KVCacheAppendPrefixExecutionEnvelope envelope) {
    if (tokens < 1) {
        throw std::invalid_argument("kv_cache_append_prefix plan: T must be positive");
    }
    if (envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument("kv_cache_append_prefix plan: invalid execution envelope");
    }
    return {
        .tokens    = tokens,
        .min_count = static_cast<std::int32_t>(envelope.min_count),
        .max_count = static_cast<std::int32_t>(envelope.max_count),
    };
}

void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& table_rows,
                                   PagedKVBatchLayerView cache, const KVCacheAppendPrefixPlan& plan,
                                   cudaStream_t stream) {
    if (cache.dtype == kPagedKVFp4Dtype) {
        throw std::invalid_argument("kv_cache_append_prefix: a packed FP4 KV cache is not served here");
    }
    with_heads(k.ne[1], [&](auto heads) {
        if (cache.dtype == DType::FP8_E4M3FN) {
            launch_paged<decltype(heads)::value, std::uint8_t>(k, v, positions, counts, table_rows, cache, plan, stream);
        } else {
            launch_paged<decltype(heads)::value, __nv_bfloat16>(k, v, positions, counts, table_rows, cache, plan, stream);
        }
    });
}

void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& lanes,
                                   CyclicKVCacheLayerView cache,
                                   const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    with_heads(k.ne[1], [&](auto heads) {
        if (cache.k.dtype == DType::FP8_E4M3FN) {
            launch_cyclic<decltype(heads)::value, std::uint8_t>(k, v, positions, counts, lanes, cache, plan, stream);
        } else {
            launch_cyclic<decltype(heads)::value, __nv_bfloat16>(k, v, positions, counts, lanes, cache, plan, stream);
        }
    });
}

} // namespace sinfer::ops::detail
