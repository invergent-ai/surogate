// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// The trainer's K/V FP4 round trip (Qwen4: full-attention K and V after the key norm and RoPE). The arithmetic is
// the serving engine's ops::kv_fp4_round_trip (serve/ops/kv_fp4_round_trip), value for value, so a trainer forward
// and an engine forward round the same K/V identically. Built with -fmad=false (CMakeLists.txt).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "kernels/kernels.h"
#include "utilities/utils.h"

namespace {

constexpr int kBlock = 16;
constexpr int kThreads = 256;

// One thread per block of 16 values.
__global__ void kv_fp4_round_trip_kernel(__nv_bfloat16* __restrict__ x,
                                         std::int64_t rows,
                                         int row_channels,
                                         int region_start,
                                         int blocks_per_row) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= rows * blocks_per_row) return;
    const std::int64_t row = b / blocks_per_row;
    const int block = static_cast<int>(b - row * blocks_per_row);
    __nv_bfloat16* p = x + row * row_channels + region_start + block * kBlock;
    float v[kBlock];
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < kBlock; ++i) {
        v[i] = __bfloat162float(p[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    constexpr float kSixth = static_cast<float>(1.0 / 6.0);
    float scale = fminf(fmaxf(__fmul_rn(amax, kSixth), 0x1p-9F), 448.0F);
    scale = static_cast<float>(__nv_fp8_e4m3(scale));  // round to nearest even, in range
#pragma unroll
    for (int i = 0; i < kBlock; ++i) {
        float s = __fdiv_rn(v[i], scale);
        s = fminf(fmaxf(s, -6.0F), 6.0F);
        const float mag = fabsf(s);
        const float step = mag < 2.0F ? 0.5F : (mag < 4.0F ? 1.0F : 2.0F);
        const float sgn = s > 0.0F ? 1.0F : (s < 0.0F ? -1.0F : 0.0F);
        const float q = rintf(mag / step) * step * sgn;  // step is a power of two: exact
        p[i] = __float2bfloat16_rn(q * scale);
    }
}

}  // namespace

void kv_fp4_round_trip(nv_bfloat16* x, long rows, int row_channels, int region_start, int region_len,
                       cudaStream_t stream) {
    if (x == nullptr || rows < 0 || region_start < 0 || region_len < 0 || region_start % kBlock != 0 ||
        region_len % kBlock != 0 || region_start + region_len > row_channels) {
        throw std::invalid_argument("kv_fp4_round_trip: region must be whole 16-value blocks inside the row");
    }
    const int blocks_per_row = region_len / kBlock;
    const std::int64_t blocks = static_cast<std::int64_t>(rows) * blocks_per_row;
    if (blocks == 0) return;
    const auto grid = static_cast<unsigned>((blocks + kThreads - 1) / kThreads);
    kv_fp4_round_trip_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x), rows, row_channels, region_start, blocks_per_row);
    CUDA_CHECK(cudaGetLastError());
}
