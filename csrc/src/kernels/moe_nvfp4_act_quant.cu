// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// W4A4 emulation for routed NVFP4 experts (Qwen4 release: ModelOpt NVFP4 experts with a static per-expert
// `input_scale`). The serving engine runs wide prefill rounds through TRT-LLM's CUTLASS MoE runner, which quantizes
// each expert input row to FP4 (E2M1 values, one E4M3 scale per 16 values, a per-expert global scale) before its
// block-scaled GEMMs; the trainer's experts multiply BF16 activations (W4A16). This kernel applies the runner's
// activation quantization to the trainer's expert inputs and writes the dequantized values, so the BF16 GEMM that
// follows sees the same activation grid as the served model.
//
// Arithmetic: TRT-LLM cvt_warp_fp16_to_fp4 (quantization_utils.cuh, the default fast-math, E4M3-scale variant the
// engine instantiates): SF = gs * (amax * rcp.approx(6)); SF8 = e4m3_rne(SF); out_scale = rcp.approx(SF8 *
// rcp.approx(gs)); q = cvt.rn.satfinite.e2m1(x * out_scale). The engine's gs is fp32(1 / input_scale) (converter
// qwen4exp/checkpoint.py: act_scale = 1.0 / input_scale), and its epilogue multiplies by input_scale * weight_scale_2,
// so the activation's dequantized value is q * SF8 * input_scale. Built with -fmad=false (CMakeLists.txt) so no
// product is contracted into an FMA.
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

__device__ __forceinline__ float rcp_approx_ftz(float a) {
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

// cvt.rn.satfinite.e2m1: round to the nearest of {0, 0.5, 1, 1.5, 2, 3, 4, 6} (ties to the even code), saturate
// at 6. The grid step is a power of two inside each binade, so mag / step and the product back are exact.
__device__ __forceinline__ float e2m1_rne(float s) {
    s = fminf(fmaxf(s, -6.0F), 6.0F);
    const float mag = fabsf(s);
    const float step = mag < 2.0F ? 0.5F : (mag < 4.0F ? 1.0F : 2.0F);
    const float q = rintf(mag / step) * step;
    return s < 0.0F ? -q : q;
}

// One thread per block of 16 values.
__global__ void moe_nvfp4_act_fake_quant_kernel(__nv_bfloat16* __restrict__ out,
                                                const __nv_bfloat16* __restrict__ in,
                                                const int* __restrict__ offsets,
                                                int num_experts,
                                                const float* __restrict__ input_scale,
                                                std::int64_t rows,
                                                int blocks_per_row,
                                                int K) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= rows * blocks_per_row) return;
    const std::int64_t row = b / blocks_per_row;
    const int block = static_cast<int>(b - row * blocks_per_row);
    // The expert of this row: the last e in [0, E) with offsets[e] <= row (empty experts repeat an offset).
    int lo = 0, hi = num_experts;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (offsets[mid] <= row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const float in_s = input_scale[lo];
    const float gs = __fdiv_rn(1.0F, in_s);
    const __nv_bfloat16* p = in + row * K + block * kBlock;
    __nv_bfloat16* o = out + row * K + block * kBlock;
    float v[kBlock];
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < kBlock; ++i) {
        v[i] = __bfloat162float(p[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float sf = gs * (amax * rcp_approx_ftz(6.0F));
    const float sf8 = static_cast<float>(__nv_fp8_e4m3(sf));  // round to nearest even, saturating
    // TRT-LLM tests the E4M3 scale (SFValue != 0): a scale that underflows to 0 gives 0, not rcp(0) = inf.
    const float out_scale = sf8 != 0.0F ? rcp_approx_ftz(sf8 * rcp_approx_ftz(gs)) : 0.0F;
#pragma unroll
    for (int i = 0; i < kBlock; ++i) {
        const float q = e2m1_rne(v[i] * out_scale);
        o[i] = __float2bfloat16_rn((q * sf8) * in_s);  // q * sf8 is exact in FP32
    }
}

}  // namespace

void moe_nvfp4_act_fake_quant(nv_bfloat16* out, const nv_bfloat16* in, const int* expert_offsets, int num_experts,
                              const float* input_scale, long rows, int K, cudaStream_t stream) {
    if (out == nullptr || in == nullptr || expert_offsets == nullptr || input_scale == nullptr || num_experts <= 0 ||
        rows < 0 || K <= 0 || K % kBlock != 0) {
        throw std::invalid_argument("moe_nvfp4_act_fake_quant: needs rows of whole 16-value blocks and the scales");
    }
    const int blocks_per_row = K / kBlock;
    const std::int64_t blocks = static_cast<std::int64_t>(rows) * blocks_per_row;
    if (blocks == 0) return;
    const auto grid = static_cast<unsigned>((blocks + kThreads - 1) / kThreads);
    moe_nvfp4_act_fake_quant_kernel<<<grid, kThreads, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(out),
                                                                   reinterpret_cast<const __nv_bfloat16*>(in),
                                                                   expert_offsets,
                                                                   num_experts,
                                                                   input_scale,
                                                                   rows,
                                                                   blocks_per_row,
                                                                   K);
    CUDA_CHECK(cudaGetLastError());
}
