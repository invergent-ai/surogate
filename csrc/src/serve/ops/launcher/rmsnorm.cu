// sinfer::ops - RMSNorm launcher: finite semantic dispatch over general row geometries.
#include "ops/launcher/rmsnorm.h"

#include "ops/kernel/rmsnorm.cuh"
#include "core/device.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace sinfer::ops::detail {

using sinfer::ops::GatedRmsGate;
namespace {

// Here rather than in rmsnorm.cuh, which other kernels include, so it has one definition.
template <typename Gain>
__global__ void rmsnorm_fp32_kernel(const float* x, const Gain* weight,
                                    __nv_bfloat16* out, int d, float eps, bool unit_offset) {
    __shared__ float sums[8];
    const auto base = static_cast<std::int64_t>(blockIdx.x) * d;
    float sum = 0.0F;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { sum += x[base + i] * x[base + i]; }
    const float total = block_reduce_sum<256>(sum, sums);
    __shared__ float inv;
    if (threadIdx.x == 0) { inv = rsqrtf(total / d + eps); }
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float gain = rmsnorm_load_gain(weight, i) + (unit_offset ? 1.0F : 0.0F);
        out[base + i] = __float2bfloat16_rn((x[base + i] * inv) * gain);
    }
}

// The block size of the CTA kernel launch_rmsnorm runs an aligned row of width `d` on, or 0 for
// another kernel. Only for widths the d128, warp and d2048 kernels have not taken first.
constexpr int rmsnorm_cta_block(std::int32_t d) {
    if (d >= 512 && d <= 3072 && d % 512 == 0) { return 256; }
    if (d > 3072 && d <= 8192 && d % 1024 == 0) { return 512; }
    // The widths between those -- 640, 768 and 1152 (Gemma 3 270M, EmbeddingGemma, Gemma 3 1B),
    // 3840 and 5376 (Gemma 3 12B, 27B) -- on the same kernel, its last pass partly idle. The
    // generic kernel reads each element twice, one BF16 at a time: 53.5 us a call at
    // [768, 7040] on a DGX Spark.
    if (d % 64 == 0 && d <= 8192) { return d <= 1536 ? 128 : (d <= 3072 ? 256 : 512); }
    return 0;
}

// The CTA kernel's register budget at each block size it is launched with.
template <int Block>
inline constexpr int kRmsCtaMaxPairs = Block == 512 ? 8 : 6;

template <RmsEpilogue Epilogue, int Block, typename GainPair>
void launch_rmsnorm_cta(const __nv_bfloat16* x, const GainPair* weight,
                        const __nv_bfloat16* z, __nv_bfloat16* out, std::int32_t d,
                        std::int64_t rows, float eps, cudaStream_t stream) {
    rmsnorm_cta_bf16x2_kernel<Epilogue, Block, kRmsCtaMaxPairs<Block>, GainPair>
        <<<static_cast<unsigned int>(rows), Block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x), weight,
            reinterpret_cast<const __nv_bfloat162*>(z), reinterpret_cast<__nv_bfloat162*>(out), d,
            rows, eps);
}

template <bool UnitOffset, int Block>
void launch_rmsnorm_add_rmsnorm_cta(const Tensor& x, const Tensor& weight,
                                    const Tensor& next_weight, Tensor& residual, Tensor& out,
                                    std::int32_t d, std::int64_t rows, float eps,
                                    cudaStream_t stream) {
    rmsnorm_add_rmsnorm_cta_bf16x2_kernel<UnitOffset, Block, kRmsCtaMaxPairs<Block>>
        <<<static_cast<unsigned int>(rows), Block, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(x.data),
            static_cast<const __nv_bfloat162*>(weight.data),
            static_cast<const __nv_bfloat162*>(next_weight.data),
            static_cast<__nv_bfloat162*>(residual.data), static_cast<__nv_bfloat162*>(out.data), d,
            rows, eps);
}

template <bool UnitOffset>
void launch_rmsnorm_add_rmsnorm(int block, const Tensor& x, const Tensor& weight,
                                const Tensor& next_weight, Tensor& residual, Tensor& out,
                                std::int32_t d, std::int64_t rows, float eps, cudaStream_t stream) {
    if (block == 128) {
        launch_rmsnorm_add_rmsnorm_cta<UnitOffset, 128>(x, weight, next_weight, residual, out, d,
                                                        rows, eps, stream);
    } else if (block == 256) {
        launch_rmsnorm_add_rmsnorm_cta<UnitOffset, 256>(x, weight, next_weight, residual, out, d,
                                                        rows, eps, stream);
    } else {
        launch_rmsnorm_add_rmsnorm_cta<UnitOffset, 512>(x, weight, next_weight, residual, out, d,
                                                        rows, eps, stream);
    }
}

// GainPair is __nv_bfloat162 for a BF16 gain and float2 for an FP32 one (the kernels widen
// either to FP32 the same way; see rmsnorm_load_gain2). `Gain` is the one-channel type.
template <RmsEpilogue Epilogue, typename GainPair>
void launch_rmsnorm_typed(const Tensor& x, const Tensor& weight, const Tensor* z, Tensor& out,
                          std::int32_t d, std::int64_t rows, float eps, bool aligned2,
                          cudaStream_t stream) {
    using Gain = std::conditional_t<std::is_same_v<GainPair, float2>, float, __nv_bfloat16>;
    const auto* x_bf16 = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w_one  = static_cast<const Gain*>(weight.data);
    const auto* w_pair = static_cast<const GainPair*>(weight.data);
    const auto* z_bf16 = z != nullptr ? static_cast<const __nv_bfloat16*>(z->data) : nullptr;
    auto* out_bf16     = static_cast<__nv_bfloat16*>(out.data);

    if (aligned2 && d == 128 &&
        (Epilogue == RmsEpilogue::Plain || Epilogue == RmsEpilogue::PlainAdd)) {
        // Plain per-head D128 is latency-bound for Q32/KV8 rows. Four rows per CTA follows the
        // measured lower envelope from T=1 through the 1024-token prefill point.
        constexpr int kBlock         = 128;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        rmsnorm_d128_bf16x2_kernel<Epilogue, kBlock, GainPair>
            <<<blocks, kBlock, 0, stream>>>(reinterpret_cast<const __nv_bfloat162*>(x_bf16), w_pair,
                                            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 64 && d <= 256 && d % 64 == 0) {
        constexpr int kBlock         = 512;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        rmsnorm_warp_bf16x2_kernel<Epilogue, kBlock, GainPair><<<blocks, kBlock, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_bf16), w_pair,
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps);
    } else if (aligned2 && d == 2048 &&
               (Epilogue == RmsEpilogue::Plain || Epilogue == RmsEpilogue::PlainAdd)) {
        // The 512-thread CTA is faster than 128/256-thread alternatives at every measured DFlash
        // extent and reaches the same-topology payload floor at the prefill endpoint.
        rmsnorm_d2048_bf16x2_kernel<Epilogue, GainPair><<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_bf16), w_pair,
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (const int block = aligned2 ? rmsnorm_cta_block(d) : 0; block == 128) {
        launch_rmsnorm_cta<Epilogue, 128>(x_bf16, w_pair, z_bf16, out_bf16, d, rows, eps, stream);
    } else if (block == 256) {
        launch_rmsnorm_cta<Epilogue, 256>(x_bf16, w_pair, z_bf16, out_bf16, d, rows, eps, stream);
    } else if (block == 512) {
        launch_rmsnorm_cta<Epilogue, 512>(x_bf16, w_pair, z_bf16, out_bf16, d, rows, eps, stream);
    } else {
        rmsnorm_generic_kernel<Epilogue, Gain><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            x_bf16, w_one, z_bf16, out_bf16, d, rows, eps);
    }
}

// `aligned2` is the BF16-pair alignment of x / z / out; an FP32 gain is read in float2 pairs and
// also needs its own 8-byte alignment, else the row goes to the generic kernel.
template <RmsEpilogue Epilogue>
void launch_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* z, Tensor& out,
                    std::int32_t d, std::int64_t rows, float eps, bool aligned2,
                    cudaStream_t stream) {
    if (weight.data != nullptr && weight.dtype == DType::FP32) {
        const bool gain_aligned = (reinterpret_cast<std::uintptr_t>(weight.data) & (alignof(float2) - 1)) == 0;
        launch_rmsnorm_typed<Epilogue, float2>(x, weight, z, out, d, rows, eps, aligned2 && gain_aligned,
                                               stream);
        return;
    }
    launch_rmsnorm_typed<Epilogue, __nv_bfloat162>(x, weight, z, out, d, rows, eps, aligned2, stream);
}

} // namespace

bool rmsnorm_add_rmsnorm_launch(const Tensor& x, const Tensor& weight, const Tensor& next_weight,
                                float eps, bool unit_offset, Tensor& residual, Tensor& out,
                                cudaStream_t stream) {
    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = x.numel() / d;
    const auto addresses    = reinterpret_cast<std::uintptr_t>(x.data) |
                           reinterpret_cast<std::uintptr_t>(weight.data) |
                           reinterpret_cast<std::uintptr_t>(next_weight.data) |
                           reinterpret_cast<std::uintptr_t>(residual.data) |
                           reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 = (addresses & (alignof(__nv_bfloat162) - 1)) == 0;
    // Only where both separate launches would take the CTA kernel, with the same block: widths
    // up to 256 take the warp kernels, and a plain gain at 2048 the d2048 kernel.
    const int block = aligned2 && d > 256 && !(d == 2048 && !unit_offset) ? rmsnorm_cta_block(d) : 0;
    if (block == 0) { return false; }
    if (unit_offset) {
        launch_rmsnorm_add_rmsnorm<true>(block, x, weight, next_weight, residual, out, d, rows, eps,
                                         stream);
    } else {
        launch_rmsnorm_add_rmsnorm<false>(block, x, weight, next_weight, residual, out, d, rows,
                                          eps, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void rmsnorm_add_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                        Tensor& out, cudaStream_t stream) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm_add: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm_add: row count exceeds CUDA grid limit");
    }
    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 =
        ((x_addr | w_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;
    // The destination is also the operand read: every kernel reads z[i] and
    // writes out[i] from the one thread, so aliasing them is well defined.
    if (unit_offset) {
        launch_rmsnorm<RmsEpilogue::OffsetAdd>(x, weight, &out, out, d, rows, eps, aligned2,
                                               stream);
    } else {
        launch_rmsnorm<RmsEpilogue::PlainAdd>(x, weight, &out, out, d, rows, eps, aligned2, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, Tensor& out, cudaStream_t stream) {
    rmsnorm_launch(x, weight, eps, unit_offset, z, GatedRmsGate::Silu, out, stream);
}

void rmsnorm_unweighted_launch(const Tensor& x, float eps, Tensor& out, cudaStream_t stream) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }
    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    // No weight in the alignment test, because there is no weight to read.
    const bool aligned2 = ((x_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;
    launch_rmsnorm<RmsEpilogue::Unweighted>(x, Tensor{}, nullptr, out, d, rows, eps, aligned2,
                                            stream);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, GatedRmsGate gate, Tensor& out, cudaStream_t stream) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto z_addr = z != nullptr ? reinterpret_cast<std::uintptr_t>(z->data) : 0;
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 =
        ((x_addr | w_addr | z_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;

    if (z != nullptr && gate == GatedRmsGate::Sigmoid) {
        launch_rmsnorm<RmsEpilogue::GatedSigmoid>(x, weight, z, out, d, rows, eps, aligned2,
                                                  stream);
    } else if (z != nullptr) {
        launch_rmsnorm<RmsEpilogue::Gated>(x, weight, z, out, d, rows, eps, aligned2, stream);
    } else if (unit_offset) {
        launch_rmsnorm<RmsEpilogue::Offset>(x, weight, nullptr, out, d, rows, eps, aligned2,
                                            stream);
    } else {
        launch_rmsnorm<RmsEpilogue::Plain>(x, weight, nullptr, out, d, rows, eps, aligned2, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_fp32_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                         Tensor& out, cudaStream_t stream) {
    if (weight.dtype == DType::FP32) {
        rmsnorm_fp32_kernel<float><<<static_cast<unsigned>(x.numel() / x.ne[0]), 256, 0, stream>>>(
            static_cast<const float*>(x.data), static_cast<const float*>(weight.data),
            static_cast<__nv_bfloat16*>(out.data), x.ne[0], eps, unit_offset);
    } else {
        rmsnorm_fp32_kernel<__nv_bfloat16><<<static_cast<unsigned>(x.numel() / x.ne[0]), 256, 0, stream>>>(
            static_cast<const float*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(out.data), x.ne[0], eps, unit_offset);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
