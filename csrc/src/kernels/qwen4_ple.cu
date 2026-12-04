// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4's PLE n-gram layer in the trainer (runtime/ops/qwen4_ple.cpp). The forward repeats the serving engine's
// ngram_ple (serve/ops/ngram_ple/ngram_ple.cu) value for value: the hash, the FP8 row decode, the per-stream gate
// and the dilated convolution. The table and every PLE weight are frozen; the backward only carries the gradient of
// the residual the gate reads (the query path), plus the identity path.
//
//   emb   = concat_h table[row(h,t)]                       [heads*head_dim]
//   key   = key_w . emb                                    [streams*hidden]   (GEMM in the op)
//   value = value_w . emb                                  [hidden]           (GEMM in the op)
//   kn_s  = rmsnorm(key_s) * (1 + norm_key_s),  qn_s = rmsnorm(r_s) * (1 + norm_query_s)
//   y_s   = <kn_s, qn_s> / sqrt(hidden),  z_s = sign(y_s) sqrt(max(|y_s|, 1e-6)),  g_s = sigmoid(z_s)
//   gv_s  = g_s value,   n_s = gv_s * rsqrt(g_s^2 mean(value^2) + eps) * (1 + norm_conv_s)
//   a     = sum_k w[c,k] n[t - (kernel-1-k) dilation, c]
//   r'    = r + gv + silu(a)
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "kernels/kernels.h"
#include "utilities/utils.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxStreams = 8;
constexpr int kMaxHistory = 16;

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Block-wide sum; every thread gets the total (fixed order: per-warp shuffle, then warps in order).
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    value = warp_sum(value);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) total += scratch[w];
    return total;
}

// rows[b, t, h] for the window's tokens. Predecessors before the window come from `history` [B, ngram-1]
// (oldest first; -1 = none); a missing or EOS predecessor cuts the context (it and every older one read as EOS).
__global__ void rows_kernel(const int* __restrict__ ids, const int* __restrict__ history, Qwen4PleHash hash, int T,
                            int* __restrict__ rows) {
    const int bt = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(threadIdx.x);
    if (h >= hash.heads) return;
    const int b = bt / T;
    const int t = bt - b * T;
    const int hist = hash.ngram - 1;
    std::int64_t ctx[3];
    ctx[0] = ids[bt];
    bool cut = false;
    for (int k = 1; k < hash.ngram; ++k) {
        int token = -1;
        if (!cut) {
            const int source = t - k;
            if (source >= 0) {
                token = ids[b * T + source];
            } else if (history != nullptr && -source <= hist) {
                token = history[b * hist + (hist + source)];
            }
        }
        cut = cut || token < 0 || token == hash.eos_token;
        ctx[k] = cut ? hash.eos_token : token;
    }
    const int per_gram = hash.heads / (hash.ngram - 1);
    const int order = 2 + h / per_gram;
    std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * hash.multipliers[0];
    for (int j = 1; j < order; ++j) mixed ^= static_cast<std::uint64_t>(ctx[j]) * hash.multipliers[j];
    rows[static_cast<std::int64_t>(bt) * hash.heads + h] =
        static_cast<int>(mixed % static_cast<std::uint64_t>(hash.head_vocab_sizes[h]) + hash.head_offsets[h]);
}

// The last ngram-1 tokens of each row (older entries from `history` when T is shorter): the next window's history.
__global__ void history_out_kernel(const int* __restrict__ ids, const int* __restrict__ history, int T, int hist,
                                   int B, int* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= B * hist) return;
    const int b = i / hist;
    const int j = i - b * hist;              // oldest first
    const int source = T - (hist - j);       // position in this window
    int token = -1;
    if (source >= 0) {
        token = ids[b * T + source];
    } else if (history != nullptr && -source <= hist) {
        token = history[b * hist + (hist + source)];
    }
    out[i] = token;
}

__global__ void gather_fp8_kernel(const int* __restrict__ rows, const std::uint8_t* __restrict__ table,
                                  float multiplier, int head_dim, int heads, __nv_bfloat16* __restrict__ emb) {
    const std::int64_t t = blockIdx.x;
    const int values = heads * head_dim;
    for (int v = static_cast<int>(threadIdx.x); v < values; v += kThreads) {
        const int head = v / head_dim;
        const int within = v - head * head_dim;
        const std::int64_t row = rows[t * heads + head];
        __nv_fp8_e4m3 code;
        code.__x = table[row * head_dim + within];
        emb[t * values + v] = __float2bfloat16_rn(__fmul_rn(static_cast<float>(code), multiplier));
    }
}

// Per token: the per-stream gates, gv = g value and n = its normalisation (the engine's gate_kernel).
// stats (optional) [N, 2*streams + 2]: g_s, y_s (streams each), mean(value^2), 0.
__global__ void gate_forward_kernel(const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ key,
                                    const __nv_bfloat16* __restrict__ value, const __nv_bfloat16* __restrict__ nk_w,
                                    const __nv_bfloat16* __restrict__ nq_w, const __nv_bfloat16* __restrict__ nc_w,
                                    int hidden, int streams, float eps, __nv_bfloat16* __restrict__ gated,
                                    __nv_bfloat16* __restrict__ normalized, float* __restrict__ stats) {
    __shared__ float scratch[kThreads / 32];
    __shared__ float inv_key[kMaxStreams];
    __shared__ float inv_query[kMaxStreams];
    __shared__ float gate[kMaxStreams];
    const std::int64_t t = blockIdx.x;
    const int width = hidden * streams;
    const std::int64_t base = t * width;
    const __nv_bfloat16* x = residual + base;
    const __nv_bfloat16* k = key + base;
    const __nv_bfloat16* v = value + t * hidden;
    for (int s = 0; s < streams; ++s) {
        float sum_k = 0.0F, sum_x = 0.0F;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const float kv = __bfloat162float(k[s * hidden + d]);
            const float xv = __bfloat162float(x[s * hidden + d]);
            sum_k = fmaf(kv, kv, sum_k);
            sum_x = fmaf(xv, xv, sum_x);
        }
        const float total_k = block_sum(sum_k, scratch);
        const float total_x = block_sum(sum_x, scratch);
        if (threadIdx.x == 0) {
            inv_key[s] = rsqrtf(total_k / static_cast<float>(hidden) + eps);
            inv_query[s] = rsqrtf(total_x / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    for (int s = 0; s < streams; ++s) {
        float dot = 0.0F;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i = s * hidden + d;
            const float kn = __bfloat162float(k[i]) * inv_key[s] * (1.0f + __bfloat162float(nk_w[i]));
            const float qn = __bfloat162float(x[i]) * inv_query[s] * (1.0f + __bfloat162float(nq_w[i]));
            dot = fmaf(kn, qn, dot);
        }
        const float total = block_sum(dot, scratch);
        if (threadIdx.x == 0) {
            const float scaled = total * rsqrtf(static_cast<float>(hidden));
            const float magnitude = sqrtf(fmaxf(fabsf(scaled), 1e-6F));
            gate[s] = sigmoid_f(copysignf(magnitude, scaled));
            if (stats != nullptr) {
                stats[t * (2 * streams + 2) + s] = gate[s];
                stats[t * (2 * streams + 2) + streams + s] = scaled;
            }
        }
    }
    __syncthreads();
    float sum_v = 0.0F;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
        const float vv = __bfloat162float(v[d]);
        sum_v = fmaf(vv, vv, sum_v);
    }
    const float mean_v2 = block_sum(sum_v, scratch) / static_cast<float>(hidden);
    if (stats != nullptr && threadIdx.x == 0) {
        stats[t * (2 * streams + 2) + 2 * streams] = mean_v2;
        stats[t * (2 * streams + 2) + 2 * streams + 1] = 0.0F;
    }
    for (int s = 0; s < streams; ++s) {
        const float g = gate[s];
        const float inv = rsqrtf(mean_v2 * g * g + eps);
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i = s * hidden + d;
            const float gv = g * __bfloat162float(v[d]);
            gated[base + i] = __float2bfloat16_rn(gv);
            normalized[base + i] = __float2bfloat16_rn(gv * inv * (1.0f + __bfloat162float(nc_w[i])));
        }
    }
}

// n at window position `pos` of row b, channel c: a column of this window, or of the tail [B, width, hist]
// (time fastest, oldest first) before it; zero beyond.
__device__ __forceinline__ float conv_input(const __nv_bfloat16* __restrict__ normalized,
                                            const __nv_bfloat16* __restrict__ tail, int b, int T, int width, int c,
                                            int pos, int hist) {
    if (pos >= 0) return __bfloat162float(normalized[(static_cast<std::int64_t>(b) * T + pos) * width + c]);
    if (tail == nullptr || -pos > hist) return 0.0F;
    return __bfloat162float(tail[(static_cast<std::int64_t>(b) * width + c) * hist + (hist + pos)]);
}

// conv weight: HF layout [width, 1, kernel] (tap k of channel c at c*kernel + k); tap k reads (kernel-1-k)*dilation
// positions back. r' = bf16(r + gv + silu(a)); `pre` (optional, FP32) keeps a.
// Grid: x = token (b*T + t; gridDim.x allows 2^31-1, gridDim.y only 65,535), y = block of kThreads channels.
__global__ void conv_forward_kernel(const __nv_bfloat16* __restrict__ residual_in,
                                    const __nv_bfloat16* __restrict__ gated,
                                    const __nv_bfloat16* __restrict__ normalized,
                                    const __nv_bfloat16* __restrict__ tail, const __nv_bfloat16* __restrict__ weight,
                                    int T, int width, int kernel, int dilation, int hist,
                                    __nv_bfloat16* __restrict__ residual_out, float* __restrict__ pre) {
    const int bt = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * kThreads + static_cast<int>(threadIdx.x);
    if (c >= width) return;
    const int b = bt / T;
    const int t = bt - b * T;
    float acc = 0.0F;
    for (int k = 0; k < kernel; ++k) {
        const int back = (kernel - 1 - k) * dilation;
        const float w = __bfloat162float(weight[static_cast<std::int64_t>(c) * kernel + k]);
        acc = fmaf(w, conv_input(normalized, tail, b, T, width, c, t - back, hist), acc);
    }
    const std::int64_t i = static_cast<std::int64_t>(bt) * width + c;
    const float value = __bfloat162float(residual_in[i]) + __bfloat162float(gated[i]) + silu_f(acc);
    residual_out[i] = __float2bfloat16_rn(value);
    if (pre != nullptr) pre[i] = acc;
}

// The next window's tail: the last `hist` n columns of each row (older ones from this window's tail).
__global__ void tail_out_kernel(const __nv_bfloat16* __restrict__ normalized, const __nv_bfloat16* __restrict__ tail,
                                int B, int T, int width, int hist, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(B) * width * hist;
    if (i >= total) return;
    const int j = static_cast<int>(i % hist);
    const std::int64_t bc = i / hist;
    const int c = static_cast<int>(bc % width);
    const int b = static_cast<int>(bc / width);
    out[i] = __float2bfloat16_rn(conv_input(normalized, tail, b, T, width, c, T - hist + j, hist));
}

// d_a = d_out * silu'(a), then
//   d_n[t, c] = sum_k w[c,k] d_a[t + back_k, c] over this window (+ d_tail_in for the last hist positions)
//   d_tail_out[b, c, j] = sum_k w[c,k] d_a[j - hist + back_k, c]   (the gradient of this window's tail)
//                         + d_tail_in[b, c, j - T] for j >= T       (a window shorter than hist passes the older
//                                                                     part of its tail on to the next one)
// d_a is computed on the fly from `pre`.
__device__ __forceinline__ float d_a_at(const __nv_bfloat16* __restrict__ d_out, const float* __restrict__ pre,
                                        std::int64_t i) {
    const float a = pre[i];
    const float s = sigmoid_f(a);
    return __bfloat162float(d_out[i]) * (s * (1.0f + a * (1.0f - s)));
}

__global__ void conv_backward_kernel(const __nv_bfloat16* __restrict__ d_out, const float* __restrict__ pre,
                                     const __nv_bfloat16* __restrict__ weight, const float* __restrict__ d_tail_in,
                                     int T, int width, int kernel, int dilation, int hist, float* __restrict__ d_n) {
    const int bt = static_cast<int>(blockIdx.x);  // grid as conv_forward_kernel
    const int c = static_cast<int>(blockIdx.y) * kThreads + static_cast<int>(threadIdx.x);
    if (c >= width) return;
    const int b = bt / T;
    const int t = bt - b * T;
    float acc = 0.0F;
    for (int k = 0; k < kernel; ++k) {
        const int back = (kernel - 1 - k) * dilation;
        const int p = t + back;
        if (p < T) {
            const float w = __bfloat162float(weight[static_cast<std::int64_t>(c) * kernel + k]);
            acc = fmaf(w, d_a_at(d_out, pre, (static_cast<std::int64_t>(b) * T + p) * width + c), acc);
        }
    }
    if (d_tail_in != nullptr && t >= T - hist) {
        acc += d_tail_in[(static_cast<std::int64_t>(b) * width + c) * hist + (t - (T - hist))];
    }
    d_n[static_cast<std::int64_t>(bt) * width + c] = acc;
}

__global__ void conv_tail_grad_kernel(const __nv_bfloat16* __restrict__ d_out, const float* __restrict__ pre,
                                      const __nv_bfloat16* __restrict__ weight, const float* __restrict__ d_tail_in,
                                      int B, int T, int width, int kernel, int dilation, int hist,
                                      float* __restrict__ d_tail_out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(B) * width * hist;
    if (i >= total) return;
    const int j = static_cast<int>(i % hist);
    const std::int64_t bc = i / hist;
    const int c = static_cast<int>(bc % width);
    const int b = static_cast<int>(bc / width);
    const int pos = j - hist;  // position of this tail entry relative to the window start (negative)
    float acc = 0.0F;
    for (int k = 0; k < kernel; ++k) {
        const int p = pos + (kernel - 1 - k) * dilation;
        if (p >= 0 && p < T) {
            const float w = __bfloat162float(weight[static_cast<std::int64_t>(c) * kernel + k]);
            acc = fmaf(w, d_a_at(d_out, pre, (static_cast<std::int64_t>(b) * T + p) * width + c), acc);
        }
    }
    // The next window's tail entry j - T is this window's tail entry j when T < hist (tail_out_kernel); the
    // backward kernel only adds the d_tail_in entries that land on this window's own positions.
    if (d_tail_in != nullptr && j >= T) acc += d_tail_in[bc * hist + (j - T)];
    d_tail_out[i] = acc;
}

// Per token: the query-path gradient of the residual, added to d_out (the identity path) into d_residual.
//   dL/dg_s = sum_d v_d [ d_out_i + d_n_i (1 + nc_i) eps inv^3 ],  inv = rsqrt(g^2 m + eps)
//   dL/dy_s = dL/dg_s g(1-g) * (|y| > 1e-6 ? 0.5 / sqrt(|y|) : 0)
//   dL/dqn_i = dL/dy_s / sqrt(hidden) * kn_i
//   dL/dr_i  = invq (1 + nq_i) dL/dqn_i - r_i invq^3 / hidden * sum_j r_j (1 + nq_j) dL/dqn_j
__global__ void gate_backward_kernel(const __nv_bfloat16* __restrict__ d_out, const float* __restrict__ d_n,
                                     const __nv_bfloat16* __restrict__ residual,
                                     const __nv_bfloat16* __restrict__ key, const __nv_bfloat16* __restrict__ value,
                                     const float* __restrict__ stats, const __nv_bfloat16* __restrict__ nk_w,
                                     const __nv_bfloat16* __restrict__ nq_w, const __nv_bfloat16* __restrict__ nc_w,
                                     int hidden, int streams, float eps, __nv_bfloat16* __restrict__ d_residual) {
    __shared__ float scratch[kThreads / 32];
    __shared__ float coef[kMaxStreams];
    __shared__ float inv_key[kMaxStreams];
    __shared__ float inv_query[kMaxStreams];
    __shared__ float proj[kMaxStreams];
    const std::int64_t t = blockIdx.x;
    const int width = hidden * streams;
    const std::int64_t base = t * width;
    const __nv_bfloat16* x = residual + base;
    const __nv_bfloat16* k = key + base;
    const __nv_bfloat16* v = value + t * hidden;
    const float* st = stats + t * (2 * streams + 2);
    const float m = st[2 * streams];
    for (int s = 0; s < streams; ++s) {
        const float g = st[s];
        const float inv = rsqrtf(m * g * g + eps);
        const float dn_scale = eps * inv * inv * inv;
        float sum_g = 0.0F, sum_k = 0.0F, sum_x = 0.0F;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i = s * hidden + d;
            const float vv = __bfloat162float(v[d]);
            const float dgv = __bfloat162float(d_out[base + i]);
            const float dn = d_n[base + i] * (1.0f + __bfloat162float(nc_w[i])) * dn_scale;
            sum_g = fmaf(vv, dgv + dn, sum_g);
            const float kv = __bfloat162float(k[i]);
            const float xv = __bfloat162float(x[i]);
            sum_k = fmaf(kv, kv, sum_k);
            sum_x = fmaf(xv, xv, sum_x);
        }
        const float dg = block_sum(sum_g, scratch);
        const float total_k = block_sum(sum_k, scratch);
        const float total_x = block_sum(sum_x, scratch);
        if (threadIdx.x == 0) {
            inv_key[s] = rsqrtf(total_k / static_cast<float>(hidden) + eps);
            inv_query[s] = rsqrtf(total_x / static_cast<float>(hidden) + eps);
            const float y = st[streams + s];
            const float ay = fabsf(y);
            const float dz_dy = ay > 1e-6F ? 0.5F / sqrtf(ay) : 0.0F;
            coef[s] = dg * g * (1.0f - g) * dz_dy * rsqrtf(static_cast<float>(hidden));  // dL/d(dot) . (1)
        }
    }
    __syncthreads();
    // proj_s = sum_j r_j (1 + nq_j) dL/dqn_j, with dL/dqn_j = coef_s kn_j
    for (int s = 0; s < streams; ++s) {
        float acc = 0.0F;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i = s * hidden + d;
            const float kn = __bfloat162float(k[i]) * inv_key[s] * (1.0f + __bfloat162float(nk_w[i]));
            acc = fmaf(__bfloat162float(x[i]) * (1.0f + __bfloat162float(nq_w[i])), coef[s] * kn, acc);
        }
        const float total = block_sum(acc, scratch);
        if (threadIdx.x == 0) proj[s] = total;
    }
    __syncthreads();
    for (int s = 0; s < streams; ++s) {
        const float iq = inv_query[s];
        const float iq3 = iq * iq * iq / static_cast<float>(hidden);
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i = s * hidden + d;
            const float kn = __bfloat162float(k[i]) * inv_key[s] * (1.0f + __bfloat162float(nk_w[i]));
            const float dqn = coef[s] * kn;
            const float dr = iq * (1.0f + __bfloat162float(nq_w[i])) * dqn - __bfloat162float(x[i]) * iq3 * proj[s];
            d_residual[base + i] = __float2bfloat16_rn(__bfloat162float(d_out[base + i]) + dr);
        }
    }
}

unsigned grid_for(std::int64_t count) { return static_cast<unsigned>((count + kThreads - 1) / kThreads); }

// conv_forward_kernel / conv_backward_kernel: one block row per token on x (up to 2^31-1 tokens), the channel
// blocks on y (at most 65,535, i.e. widths up to 16.7M).
dim3 conv_grid(int B, int T, int width) {
    const std::int64_t tokens = static_cast<std::int64_t>(B) * T;
    if (B <= 0 || T <= 0 || width <= 0 || tokens > 0x7fffffffLL || grid_for(width) > 65535u) {
        throw std::invalid_argument("qwen4_ple: conv shape outside the launch limits");
    }
    return dim3(static_cast<unsigned>(tokens), grid_for(width));
}

void check_launch() { CUDA_CHECK(cudaGetLastError()); }

}  // namespace

void qwen4_ple_rows(int* rows, const int* ids, const int* history, int* history_out, int B, int T,
                    const Qwen4PleHash& hash, cudaStream_t stream) {
    if (hash.ngram < 2 || hash.ngram > 3 || hash.heads <= 0 || hash.heads > 32 || B <= 0 || T <= 0) {
        throw std::invalid_argument("qwen4_ple_rows: invalid hash or shape");
    }
    rows_kernel<<<B * T, 32, 0, stream>>>(ids, history, hash, T, rows);
    check_launch();
    if (history_out != nullptr) {
        const int hist = hash.ngram - 1;
        history_out_kernel<<<grid_for(static_cast<std::int64_t>(B) * hist), kThreads, 0, stream>>>(
            ids, history, T, hist, B, history_out);
        check_launch();
    }
}

void qwen4_ple_gather_fp8(nv_bfloat16* emb, const int* rows, const std::uint8_t* table, float multiplier, long N,
                          int heads, int head_dim, cudaStream_t stream) {
    if (N <= 0) return;
    gather_fp8_kernel<<<static_cast<unsigned>(N), kThreads, 0, stream>>>(rows, table, multiplier, head_dim, heads,
                                                                           emb);
    check_launch();
}

void qwen4_ple_gate_forward(nv_bfloat16* gated, nv_bfloat16* normalized, float* stats, const nv_bfloat16* residual,
                            const nv_bfloat16* key, const nv_bfloat16* value, const nv_bfloat16* norm_key,
                            const nv_bfloat16* norm_query, const nv_bfloat16* norm_conv, long N, int hidden,
                            int streams, float eps, cudaStream_t stream) {
    if (streams < 1 || streams > kMaxStreams) throw std::invalid_argument("qwen4_ple: at most 8 streams");
    if (N <= 0) return;
    gate_forward_kernel<<<static_cast<unsigned>(N), kThreads, 0, stream>>>(
        residual, key, value, norm_key, norm_query, norm_conv, hidden, streams, eps, gated, normalized, stats);
    check_launch();
}

void qwen4_ple_conv_forward(nv_bfloat16* residual_out, float* pre, nv_bfloat16* tail_out,
                            const nv_bfloat16* residual_in, const nv_bfloat16* gated, const nv_bfloat16* normalized,
                            const nv_bfloat16* tail, const nv_bfloat16* weight, int B, int T, int width, int kernel,
                            int dilation, cudaStream_t stream) {
    const int hist = (kernel - 1) * dilation;
    if (kernel < 1 || dilation < 1 || hist > kMaxHistory) throw std::invalid_argument("qwen4_ple: conv geometry");
    if (tail_out != nullptr && hist > 0) {
        tail_out_kernel<<<grid_for(static_cast<std::int64_t>(B) * width * hist), kThreads, 0, stream>>>(
            normalized, tail, B, T, width, hist, tail_out);
        check_launch();
    }
    conv_forward_kernel<<<conv_grid(B, T, width), kThreads, 0, stream>>>(residual_in, gated, normalized, tail, weight,
                                                                         T, width, kernel, dilation, hist,
                                                                         residual_out, pre);
    check_launch();
}

void qwen4_ple_backward(nv_bfloat16* d_residual, float* d_n, float* d_tail_out, const nv_bfloat16* d_out,
                        const float* pre, const float* d_tail_in, const nv_bfloat16* residual, const nv_bfloat16* key,
                        const nv_bfloat16* value, const float* stats, const nv_bfloat16* norm_key,
                        const nv_bfloat16* norm_query, const nv_bfloat16* norm_conv, const nv_bfloat16* weight,
                        int B, int T, int hidden, int streams, int kernel, int dilation, float eps,
                        cudaStream_t stream) {
    const int width = hidden * streams;
    const int hist = (kernel - 1) * dilation;
    if (kernel < 1 || dilation < 1 || hist > kMaxHistory) throw std::invalid_argument("qwen4_ple: conv geometry");
    conv_backward_kernel<<<conv_grid(B, T, width), kThreads, 0, stream>>>(d_out, pre, weight, d_tail_in, T, width,
                                                                          kernel, dilation, hist, d_n);
    check_launch();
    if (d_tail_out != nullptr && hist > 0) {
        conv_tail_grad_kernel<<<grid_for(static_cast<std::int64_t>(B) * width * hist), kThreads, 0, stream>>>(
            d_out, pre, weight, d_tail_in, B, T, width, kernel, dilation, hist, d_tail_out);
        check_launch();
    }
    gate_backward_kernel<<<static_cast<unsigned>(static_cast<long>(B) * T), kThreads, 0, stream>>>(
        d_out, d_n, residual, key, value, stats, norm_key, norm_query, norm_conv, hidden, streams, eps, d_residual);
    check_launch();
}
