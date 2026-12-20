// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The gated delta rule of a step of several calls (delta_rule.h). Each thread block takes one
// call, one value head and 32 of its 128 value columns: the state's [128 keys x 32 values] part
// stays in registers for the 8 tokens, each of the 4 warps holding 32 key rows, one value column
// per lane. The column sums over the keys add each warp's 32 rows in order, then the 4 warps'
// partial sums in a fixed order, so the results are deterministic.
#include "delta_rule.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace sinfer::turns {
namespace {

constexpr int kSeq = 8, kKeyHeads = 16, kValueHeads = 32, kDim = 128;
static_assert(kSeq == kDeltaRuleSeq && kKeyHeads == kDeltaRuleKeyHeads && kValueHeads == kDeltaRuleValueHeads &&
                  kDim == kDeltaRuleDim,
              "delta_rule.h's geometry");
constexpr int kTile = 32, kTiles = kDim / kTile, kWarps = 4, kThreads = 32 * kWarps, kRows = kDim / kWarps;

__global__ void __launch_bounds__(kThreads) recurrence(const DeltaRule d) {
    const int tile = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int kh = h / (kValueHeads / kKeyHeads);  // the query and key head (repeat_interleave)
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float sq[kSeq][kDim], sk[kSeq][kDim], sv[kSeq][kTile], decay[kSeq], beta[kSeq];
    __shared__ float sums[2][kWarps][kTile];

    const __nv_bfloat16* mixed = static_cast<const __nv_bfloat16*>(d.mixed) + int64_t(b) * d.mixed_stride_b;
    const auto at = [&](int t, int64_t channel) {
        return __bfloat162float(mixed[int64_t(t) * d.mixed_stride_t + channel * d.mixed_stride_c]);
    };
    for (int i = threadIdx.x; i < 2 * kSeq * kDim; i += kThreads) {
        const int which = i / (kSeq * kDim), t = (i / kDim) % kSeq, c = i % kDim;
        (which == 0 ? sq : sk)[t][c] = at(t, int64_t(which * kKeyHeads + kh) * kDim + c);
    }
    for (int i = threadIdx.x; i < kSeq * kTile; i += kThreads) {
        const int t = i / kTile, c = i % kTile;
        sv[t][c] = at(t, int64_t(2 * kKeyHeads + h) * kDim + tile * kTile + c);
    }
    if (threadIdx.x < kSeq) {
        const int t = threadIdx.x;
        const int64_t i = (int64_t(b) * kSeq + t) * kValueHeads + h;
        decay[t] = expf(d.g[i]);
        beta[t] = __bfloat162float(static_cast<const __nv_bfloat16*>(d.beta)[i]);
    }
    __syncthreads();
    // The queries' and keys' L2 normalisation (x / sqrt(sum x^2 + 1e-6)), then the queries times
    // 1/sqrt(128): warp w takes rows w, w + 4, ... of the 8 queries and 8 keys.
    for (int r = warp; r < 2 * kSeq; r += kWarps) {
        float* row = r < kSeq ? sq[r] : sk[r - kSeq];
        float sum = 0.0f;
        for (int c = lane; c < kDim; c += 32) sum += row[c] * row[c];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv = rsqrtf(sum + 1e-6f);
        for (int c = lane; c < kDim; c += 32) row[c] = r < kSeq ? row[c] * inv * 0.08838834764831845f : row[c] * inv;
    }
    __syncthreads();

    bool fresh = d.all_fresh;
    for (int i = 0; i < d.fresh && !fresh; ++i) fresh = d.fresh_rows[i] == b;
    const int k0 = warp * kRows;
    float* state = d.state + ((d.slots[b] * kValueHeads + h) * kDim + k0) * kDim + tile * kTile + lane;
    float s[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) s[r] = fresh ? 0.0f : state[int64_t(r) * kDim];
    __nv_bfloat16* out = static_cast<__nv_bfloat16*>(d.out) + (int64_t(b) * kSeq * kValueHeads + h) * kDim + tile * kTile + lane;
    for (int t = 0; t < kSeq; ++t) {
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            s[r] *= decay[t];
            kv += s[r] * sk[t][k0 + r];
        }
        sums[0][warp][lane] = kv;
        __syncthreads();
        kv = (sums[0][0][lane] + sums[0][1][lane]) + (sums[0][2][lane] + sums[0][3][lane]);
        const float delta = (sv[t][lane] - kv) * beta[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            s[r] += sk[t][k0 + r] * delta;
            o += s[r] * sq[t][k0 + r];
        }
        sums[1][warp][lane] = o;
        __syncthreads();
        if (warp == 0) {
            o = (sums[1][0][lane] + sums[1][1][lane]) + (sums[1][2][lane] + sums[1][3][lane]);
            out[int64_t(t) * kValueHeads * kDim] = __float2bfloat16_rn(o);
        }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) state[int64_t(r) * kDim] = s[r];
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("turns: delta rule ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

bool delta_rule_supported() {
    static const bool supported = [] {
        cudaFuncAttributes attr;
        const bool ok = cudaFuncGetAttributes(&attr, recurrence) == cudaSuccess;
        (void)cudaGetLastError();  // no kernel image for this device: not an error of a later call
        return ok;
    }();
    return supported;
}

void delta_rule(const DeltaRule& d, void* stream) {
    if (d.batch <= 0) return;
    if (d.batch > 65535) throw std::runtime_error("turns: delta rule: more than 65535 calls in a step");
    if (d.mixed == nullptr || d.g == nullptr || d.beta == nullptr || d.state == nullptr || d.slots == nullptr ||
        d.out == nullptr || (d.fresh > 0 && d.fresh_rows == nullptr))
        throw std::runtime_error("turns: delta rule: an input is missing");
    recurrence<<<dim3(kTiles, kValueHeads, d.batch), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(d);
    check(cudaGetLastError(), "launch");
}

}  // namespace sinfer::turns
