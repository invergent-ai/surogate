#include "api/ops/kv_fp4_round_trip.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace sinfer::ops {
namespace {

constexpr int kThreads = 256;

// One thread per block of 16 values: the block's arithmetic is independent of every other
// block, so the launch shape never changes a value.
__global__ void kv_fp4_round_trip_kernel(__nv_bfloat16* __restrict__ x, std::int64_t blocks) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= blocks) { return; }
    __nv_bfloat16* p = x + b * kKvFp4Block;
    float v[kKvFp4Block];
    float amax = 0.0F;
    bool nan   = false;
#pragma unroll
    for (int i = 0; i < kKvFp4Block; ++i) {
        v[i] = __bfloat162float(p[i]);
        amax = fmaxf(amax, fabsf(v[i]));
        nan  = nan || isnan(v[i]);
    }
    // A NaN poisons its block, as the reference's amax does (fmaxf would skip it and the clamp
    // below would turn the NaN itself into -6 x scale: a fault made to look like a value).
    if (nan) {
#pragma unroll
        for (int i = 0; i < kKvFp4Block; ++i) { p[i] = __float2bfloat16_rn(__int_as_float(0x7FC00000)); }
        return;
    }
    // fp32(1/6) as the reference's Python constant becomes in fp32; the multiply rounds once.
    constexpr float kSixth = static_cast<float>(1.0 / 6.0);
    float scale = fminf(fmaxf(__fmul_rn(amax, kSixth), 0x1p-9F), 448.0F);
    scale = static_cast<float>(__nv_fp8_e4m3(scale)); // round to nearest even, in range
#pragma unroll
    for (int i = 0; i < kKvFp4Block; ++i) {
        float s = __fdiv_rn(v[i], scale);
        s = fminf(fmaxf(s, -6.0F), 6.0F);
        const float mag  = fabsf(s);
        const float step = mag < 2.0F ? 0.5F : (mag < 4.0F ? 1.0F : 2.0F);
        const float sgn  = s > 0.0F ? 1.0F : (s < 0.0F ? -1.0F : 0.0F);
        const float q    = rintf(mag / step) * step * sgn; // step is a power of two: exact
        p[i] = __float2bfloat16_rn(q * scale);
    }
}

} // namespace

void kv_fp4_round_trip(Tensor& x, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || x.data == nullptr || !x.is_contiguous() || x.ne[0] <= 0 ||
        (x.ne[0] % kKvFp4Block) != 0) {
        throw std::invalid_argument("kv_fp4_round_trip: x must be contiguous BF16 with rows of 16k values");
    }
    const std::int64_t blocks = x.numel() / kKvFp4Block;
    if (blocks == 0) { return; }
    const auto grid = static_cast<unsigned>((blocks + kThreads - 1) / kThreads);
    kv_fp4_round_trip_kernel<<<grid, kThreads, 0, stream>>>(static_cast<__nv_bfloat16*>(x.data), blocks);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops
