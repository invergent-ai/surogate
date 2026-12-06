#include "ops/launcher/swa.h"

#include "core/device.h"
#include "ops/kernel/bidirectional_gqa_attention.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

template <int Tokens, class Launch>
void dispatch_token_case(Launch&& launch) {
    launch.template operator()<Tokens>();
}

template <class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
#define SINFER_SWA_TOKEN_CASE(TOKENS)                                                              \
    case TOKENS:                                                                                   \
        dispatch_token_case<TOKENS>(launch);                                                       \
        return
        SINFER_SWA_TOKEN_CASE(1);
        SINFER_SWA_TOKEN_CASE(2);
        SINFER_SWA_TOKEN_CASE(3);
        SINFER_SWA_TOKEN_CASE(4);
        SINFER_SWA_TOKEN_CASE(5);
        SINFER_SWA_TOKEN_CASE(6);
        SINFER_SWA_TOKEN_CASE(7);
        SINFER_SWA_TOKEN_CASE(8);
        SINFER_SWA_TOKEN_CASE(9);
        SINFER_SWA_TOKEN_CASE(10);
        SINFER_SWA_TOKEN_CASE(11);
        SINFER_SWA_TOKEN_CASE(12);
        SINFER_SWA_TOKEN_CASE(13);
        SINFER_SWA_TOKEN_CASE(14);
        SINFER_SWA_TOKEN_CASE(15);
        SINFER_SWA_TOKEN_CASE(16);
#undef SINFER_SWA_TOKEN_CASE
    default:
        throw std::invalid_argument("swa: unsupported T");
    }
}

} // namespace

SwaPlan swa_resolve_plan(std::int32_t tokens, SwaContextExecutionEnvelope envelope) {
    if (tokens < 1 || tokens > 16) { throw std::invalid_argument("swa plan: T must be 1..16"); }
    if (envelope.min_context > envelope.max_context) {
        throw std::invalid_argument("swa plan: invalid envelope");
    }
    // Graph envelopes whose longest context fits three key tiles avoid the second kernel and
    // workspace round trip. At four tiles, split-KV is already faster for every qualified T.
    constexpr std::uint32_t direct_context_limit = 96;
    const bool direct                            = envelope.max_context <= direct_context_limit;
    constexpr std::int32_t key_block             = 32;
    const std::uint32_t context_rows             = std::min(envelope.max_context, 4095u);
    const std::int32_t context_tiles =
        static_cast<std::int32_t>((context_rows + key_block - 1u) / key_block);
    constexpr std::int32_t split_limit = 32;
    return {
        .route          = direct ? SwaRoute::Direct : SwaRoute::SplitKv,
        .tokens         = tokens,
        .warps          = (tokens + 3) / 4,
        .split_capacity = direct ? 1 : std::min(split_limit, std::max(1, context_tiles)),
        .max_context    = static_cast<std::int32_t>(envelope.max_context),
    };
}

const char* swa_route_name(SwaRoute route) {
    switch (route) {
    case SwaRoute::Direct:
        return "direct";
    case SwaRoute::SplitKv:
        return "split_kv";
    }
    return "unknown";
}

template <typename CacheT, int Window, int KVH, int G>
void swa_launch_typed(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                      const Tensor& positions, const Tensor& valid_columns, const Tensor& lanes,
                      float scale, const CyclicKVCacheLayerView& context, const SwaPlan& plan,
                      Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l, Tensor& out,
                      cudaStream_t stream, bool causal_block) {
    dispatch_tokens(q.ne[2], [&]<int Tokens>() {
        // A CTA holds one K/V head's G query heads for every token: 16 rows a warp, at most
        // two key tiles of rows (Q is staged through the K/V buffers).
        constexpr int Warps = (Tokens * G + 15) / 16;
        if constexpr (Warps * 16 > 64) {
            throw std::invalid_argument("swa: too many query rows per K/V head for this T");
        } else {
        const bool direct = plan.route == SwaRoute::Direct;
        if (plan.warps != (Tokens + 3) / 4 || plan.split_capacity < 1 ||
            plan.split_capacity > kSwaMaxCandidateSplit || (direct && plan.split_capacity != 1)) {
            throw std::invalid_argument("swa: inconsistent plan");
        }
        constexpr int KeyBlock = 32;
        constexpr std::size_t SmemBytes =
            2u * KeyBlock * kBidirectionalGqaHeadDim * sizeof(__nv_bfloat16);
        if (direct) {
            const dim3 direct_grid(KVH, 1, q.ne[3]);
            swa_split_partial_kernel<Tokens, Warps, KeyBlock, true, CacheT, Window, KVH, G>
                <<<direct_grid, Warps * 32, SmemBytes, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data),
                    static_cast<const __nv_bfloat16*>(query_k.data),
                    static_cast<const __nv_bfloat16*>(query_v.data),
                    static_cast<const std::int32_t*>(positions.data),
                    static_cast<const std::int32_t*>(valid_columns.data),
                    static_cast<const std::int32_t*>(lanes.data),
                    static_cast<const CacheT*>(context.k.data),
                    static_cast<const CacheT*>(context.v.data),
                    static_cast<int>(context.padded_capacity), plan.max_context, 1, scale,
                    static_cast<__nv_bfloat16*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                    static_cast<__nv_bfloat16*>(out.data), causal_block);
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        const dim3 partial_grid(KVH, plan.split_capacity, q.ne[3]);
        swa_split_partial_kernel<Tokens, Warps, KeyBlock, false, CacheT, Window, KVH, G>
            <<<partial_grid, Warps * 32, SmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(query_k.data),
                static_cast<const __nv_bfloat16*>(query_v.data),
                static_cast<const std::int32_t*>(positions.data),
                static_cast<const std::int32_t*>(valid_columns.data),
                static_cast<const std::int32_t*>(lanes.data),
                static_cast<const CacheT*>(context.k.data),
                static_cast<const CacheT*>(context.v.data),
                static_cast<int>(context.padded_capacity), plan.max_context, plan.split_capacity,
                scale, static_cast<__nv_bfloat16*>(partial_acc.data),
                static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                static_cast<__nv_bfloat16*>(out.data), causal_block);
        CUDA_CHECK(cudaGetLastError());

        constexpr int ReduceWarps = 1;
        constexpr int ReduceRows  = KVH * G * Tokens;
        const dim3 reduce_grid((ReduceRows + ReduceWarps - 1) / ReduceWarps, 1, q.ne[3]);
        swa_reduce_kernel<Tokens, KeyBlock, ReduceWarps, Window, KVH * G>
            <<<reduce_grid, ReduceWarps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(partial_acc.data),
                static_cast<const float*>(partial_m.data),
                static_cast<const float*>(partial_l.data),
                static_cast<const std::int32_t*>(positions.data),
                static_cast<const std::int32_t*>(valid_columns.data), plan.max_context,
                plan.split_capacity, static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        }
    });
}

void swa_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                const Tensor& positions, const Tensor& valid_columns, const Tensor& lanes,
                float scale, const CyclicKVCacheLayerView& context, const SwaPlan& plan,
                Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l, Tensor& out,
                cudaStream_t stream, bool causal_block) {
    const auto typed = [&]<int Window, int KVH, int G>() {
        if (context.k.dtype == DType::FP8_E4M3FN) {
            swa_launch_typed<std::uint8_t, Window, KVH, G>(q, query_k, query_v, positions, valid_columns,
                lanes, scale, context, plan, partial_acc, partial_m, partial_l, out, stream,
                causal_block);
        } else {
            swa_launch_typed<__nv_bfloat16, Window, KVH, G>(q, query_k, query_v, positions, valid_columns,
                lanes, scale, context, plan, partial_acc, partial_m, partial_l, out, stream,
                causal_block);
        }
    };
    // The head layouts served: 32 query heads over 8 K/V heads (Qwen3.5 and Inkling-2 drafters)
    // and 16 over 2 (Qwen4's).
    const auto launch = [&]<int Window>() {
        if (query_k.ne[1] == 8 && q.ne[1] == 32) {
            typed.template operator()<Window, 8, 4>();
        } else if (query_k.ne[1] == 2 && q.ne[1] == 16) {
            typed.template operator()<Window, 2, 8>();
        } else {
            throw std::invalid_argument("swa: unsupported query / K/V head layout");
        }
    };
    if (context.capacity == 2048) { launch.template operator()<2048>(); }
    else { launch.template operator()<4096>(); }
}

} // namespace sinfer::ops::detail
