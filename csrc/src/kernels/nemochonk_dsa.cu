// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// NemoChonk-Nano's DSA indexer selection for training (runtime/ops/nemochonk_dsa.cpp). The serving engine attends, on
// the model's MQA layers, only to the 2,048 positions its frozen indexer selects once a query sees more than 2,048
// positions (serve/targets/nemochonk/impl/dsa.cu). The trainer computes the selection with the engine's own kernels,
// copied operation for operation and built with the same (default) nvcc floating-point flags, so equal queries, head
// weights and keys give the engine's selection. The projections that feed them are the caller's (cuBLASLt in training,
// a batch-invariant GEMM in the engine): a query or key can differ in its last BF16 bit, and a near-tied position can
// then be selected differently.
//   q_ix  = bf16(LayerNorm(x; q_norm, q_norm_bias)) . wq^T           [4 heads x 128]  (the projection is the caller's)
//   key   = e4m3(bf16(LayerNorm(x . wk^T; k_norm, k_norm_bias)) / s) with s = amax / 448 rounded up to a power of two
//   w     = bf16(weights . x)                                          [4], FP32 sums in the engine's thread order
//   score = sum_h relu(q8_h . key) * (w_h * s_q,h * 128^-0.5 * 4^-0.5) * s_key   (FP8 tensor cores, FP32 sums)
//   a query at position p keeps its 2,048 highest-scoring positions s <= p (ties: the lower position), ascending;
//   every position when p < 2,048.
// The differences from the engine's file are the layout: the keys of one row sit in a contiguous plane of 256-byte
// cells (cell s = position s: 128 e4m3 codes, the FP32 scale at byte 128, as the engine's paged indexer plane), one
// row per call (the engine's one-lane prompt group), positions p0 .. p0 + rows - 1, and the selection written as -1
// padded lists of `width` entries.
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "utilities/utils.h"

namespace {

constexpr int kHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kTopK = 2048;
constexpr float kFp8Max = 448.0F;
constexpr int kQTile = 32;        // queries per scoring CTA
constexpr int kKTile = 64;        // keys per scoring CTA tile
constexpr int kKeyCellBytes = kHeadDim * 2;
constexpr std::size_t kScoreBudget = 32ULL << 20;  // FP32 score rows held at once (the engine's budget)
constexpr int kScoreKTiles = 4;

__device__ __forceinline__ float bf(const __nv_bfloat16 x) { return __bfloat162float(x); }

// indexer.py's _ue8m0_scale_from_amax: amax / 448 rounded up to a power of two (floor 0).
__device__ __forceinline__ float ue8m0_scale(float amax) {
    const float scale = amax / kFp8Max;
    return __uint_as_float((__float_as_uint(scale) + 0x007FFFFFU) & 0x7F800000U);
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, o)); }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    __syncthreads();
    if (lane == 0) { red[warp] = v; }
    __syncthreads();
    float total = 0.0F;
    for (int i = 0; i < warps; ++i) { total += red[i]; }
    return total;
}

// ---- LayerNorm / head weights (the engine's layernorm_kernel / head_weights_kernel) ---------------------------------

__global__ void dsa_layernorm_kernel(const __nv_bfloat16* x, int D, const __nv_bfloat16* w, const __nv_bfloat16* b,
                                     float eps, __nv_bfloat16* out) {
    __shared__ float red[32];
    const long long base = static_cast<long long>(blockIdx.x) * D;
    float s = 0.0F;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { s += bf(x[base + i]); }
    const float mean = block_sum(s, red) / static_cast<float>(D);
    float v = 0.0F;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = bf(x[base + i]) - mean;
        v += d * d;
    }
    const float rstd = rsqrtf(block_sum(v, red) / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        out[base + i] = __float2bfloat16((bf(x[base + i]) - mean) * rstd * bf(w[i]) + bf(b[i]));
    }
}

__global__ void dsa_head_weights_kernel(const __nv_bfloat16* x, int D, const __nv_bfloat16* W, __nv_bfloat16* out) {
    __shared__ float red[32];
    const long long base = static_cast<long long>(blockIdx.x) * D;
    for (int h = 0; h < kHeads; ++h) {
        float s = 0.0F;
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            s = fmaf(bf(W[static_cast<long long>(h) * D + i]), bf(x[base + i]), s);
        }
        const float total = block_sum(s, red);
        if (threadIdx.x == 0) { out[static_cast<long long>(blockIdx.x) * kHeads + h] = __float2bfloat16(total); }
    }
}

// ---- key append (the engine's append_kernel, indexer key only) ------------------------------------------------------

// One CTA of 128 threads per row: thread i owns indexer dim i.
__global__ void dsa_append_keys_kernel(const __nv_bfloat16* raw_key, const __nv_bfloat16* norm,
                                       const __nv_bfloat16* norm_bias, float eps, std::uint8_t* keys) {
    __shared__ float red[32];
    const int col = blockIdx.x;
    const int i = threadIdx.x;
    const float x = bf(raw_key[static_cast<long long>(col) * kHeadDim + i]);
    const float mean = block_sum(x, red) / kHeadDim;
    const float d = x - mean;
    const float rstd = rsqrtf(block_sum(d * d, red) / kHeadDim + eps);
    const float y = bf(__float2bfloat16(d * rstd * bf(norm[i]) + bf(norm_bias[i])));
    __shared__ float amax_s[kHeadDim / 32];
    const float wmax = warp_max(fabsf(y));
    if (i % 32 == 0) { amax_s[i / 32] = wmax; }
    __syncthreads();
    float amax = 0.0F;
#pragma unroll
    for (int w = 0; w < kHeadDim / 32; ++w) { amax = fmaxf(amax, amax_s[w]); }
    const float scale = ue8m0_scale(amax);
    const float inv = scale == 0.0F ? 0.0F : 1.0F / scale;
    auto* key_cell = keys + static_cast<long long>(col) * kKeyCellBytes;
    key_cell[i] = __nv_cvt_float_to_fp8(y * inv, __NV_SATFINITE, __NV_E4M3);
    if (i == 0) { *reinterpret_cast<float*>(key_cell + kHeadDim) = scale; }
}

// ---- scoring (the engine's quantize_queries_kernel / score_kernel, one lane) -----------------------------------------

struct ScoreTiles {
    int c_begin = 0, c_end = 0;  // the pass's rows
    int count = 0;               // the call's rows
    int p0 = 0;                  // position of row 0
    int base_tile = 0;
    int max_keys = 0;            // score row stride
};

__global__ void dsa_quantize_queries_kernel(const __nv_bfloat16* q, const __nv_bfloat16* w, std::uint8_t* q8,
                                            float* wq) {
    const int col = blockIdx.x, h = threadIdx.x / 32, l = threadIdx.x % 32;
    const __nv_bfloat16* src = q + static_cast<long long>(col) * (kHeads * kHeadDim) + h * kHeadDim + 4 * l;
    float x[4];
    float amax = 0.0F;
    for (int e = 0; e < 4; ++e) {
        x[e] = bf(src[e]);
        amax = fmaxf(amax, fabsf(x[e]));
    }
    amax = warp_max(amax);
    const float scale = ue8m0_scale(amax);
    const float inv = scale == 0.0F ? 0.0F : 1.0F / scale;
    std::uint32_t word = 0;
    for (int e = 0; e < 4; ++e) {
        word |= static_cast<std::uint32_t>(__nv_cvt_float_to_fp8(x[e] * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * e);
    }
    reinterpret_cast<std::uint32_t*>(q8 + static_cast<long long>(col) * (kHeads * kHeadDim) + h * kHeadDim)[l] = word;
    if (l == 0) {
        const float weight = bf(w[static_cast<long long>(col) * kHeads + h]);
        wq[static_cast<long long>(col) * kHeads + h] = weight * scale * (0.08838834764831845F * 0.5F);  // 128^-0.5 * 4^-0.5
    }
}

__device__ __forceinline__ void ldsm_x4_b8(unsigned (&r)[4], const void* p) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma_e4m3(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

constexpr int kS8Row = kHeadDim + 16;  // bytes per staged row (conflict-free ldmatrix)
constexpr std::size_t kScoreSmem = static_cast<std::size_t>(kQTile * kHeads + kKTile) * kS8Row +
                                   kQTile * (kKTile + 1) * sizeof(float) +
                                   (kQTile * kHeads + kKTile) * sizeof(float) + kQTile * 3 * sizeof(int);
static_assert(kScoreSmem <= 48 * 1024, "the scoring CTA must fit the default dynamic shared memory");

// CTA: 32 query rows x kScoreKTiles tiles of 64 keys, on FP8 tensor cores (the engine's score_kernel; see there).
__global__ void __launch_bounds__(256) dsa_score_kernel(const std::uint8_t* q8, const float* wqg,
                                                        const std::uint8_t* keys, ScoreTiles st, float* scores) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto* as = smem;                                            // [128][144]
    auto* bs = as + kQTile * kHeads * kS8Row;                   // [64][144]
    auto* ss = reinterpret_cast<float*>(bs + kKTile * kS8Row);  // [32][65] a tile's scores
    auto* wq = ss + kQTile * (kKTile + 1);                      // [128] folded head weights, row 4 j + h
    auto* ksc = wq + kQTile * kHeads;                           // [64] key scales
    auto* qpos = reinterpret_cast<int*>(ksc + kKTile);          // [32] position, -1 when not scored
    auto* qcol = qpos + kQTile;
    auto* meta = qcol + kQTile;  // [1] max position

    const int g = st.base_tile + static_cast<int>(blockIdx.y);
    const int first = g * kQTile;
    const int last = min(min(first + kQTile, st.count), st.c_end);
    const int kb = static_cast<int>(blockIdx.x) * kKTile * kScoreKTiles;
    const int tid = threadIdx.x;
    if (tid < kQTile) {
        const int col = first + tid;
        int p = -1;
        if (col < last && col >= st.c_begin) {
            p = st.p0 + col;
            if (p + 1 <= kTopK) { p = -1; }  // selects everything: no scores
        }
        qpos[tid] = p;
        qcol[tid] = col;
        int m = p;
        for (int o = 16; o > 0; o >>= 1) { m = max(m, __shfl_xor_sync(0xffffffffU, m, o)); }
        if (tid == 0) { meta[1] = m; meta[0] = 0; }
    }
    __syncthreads();
    const int max_pos = meta[1];
    if (max_pos < 0 || kb > max_pos) { return; }
    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (int c = tid; c < kQTile * (kHeads * kHeadDim / 16); c += blockDim.x) {
        const int j = c / 32, part = c % 32, h = part / 8, off = (part % 8) * 16;
        uint4 val = zero;
        if (qpos[j] >= 0) {
            val = *reinterpret_cast<const uint4*>(q8 + static_cast<long long>(qcol[j]) * (kHeads * kHeadDim) + part * 16);
        }
        *reinterpret_cast<uint4*>(as + (kHeads * j + h) * kS8Row + off) = val;
    }
    if (tid < kQTile * kHeads) {
        const int j = tid / kHeads;
        wq[tid] = qpos[j] >= 0 ? wqg[static_cast<long long>(qcol[j]) * kHeads + tid % kHeads] : 0.0F;
    }
    const int warp = tid / 32, l = tid % 32;
    const int gq = l / 4, t4 = l % 4;
    const int r0 = 16 * warp + gq, r1 = r0 + 8;  // rows 4 j + h
    for (int t = 0; t < kScoreKTiles; ++t) {
        const int k0 = kb + t * kKTile;
        if (k0 > max_pos) { break; }
        __syncthreads();  // the previous tile's keys and scores are consumed (first tile: the queries are staged)
        for (int c = tid; c < kKTile * (kHeadDim / 16); c += blockDim.x) {
            const int r = c / 8, part = c % 8, s = k0 + r;
            uint4 val = zero;
            if (s <= max_pos) {
                val = *reinterpret_cast<const uint4*>(keys + static_cast<long long>(s) * kKeyCellBytes + part * 16);
            }
            *reinterpret_cast<uint4*>(bs + r * kS8Row + part * 16) = val;
        }
        if (tid < kKTile) {
            const int s = k0 + tid;
            ksc[tid] = s <= max_pos ? *reinterpret_cast<const float*>(keys + static_cast<long long>(s) * kKeyCellBytes +
                                                                      kHeadDim)
                                    : 0.0F;
        }
        __syncthreads();
        float acc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { acc[i][e] = 0.0F; }
        }
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 32; ++kk) {
            unsigned a[4];
            ldsm_x4_b8(a, as + (16 * warp + (l % 16)) * kS8Row + kk * 32 + (l / 16) * 16);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                unsigned b[4];
                ldsm_x4_b8(b, bs + (16 * np + (l / 16) * 8 + (l % 8)) * kS8Row + kk * 32 + ((l / 8) % 2) * 16);
                mma_e4m3(acc[2 * np], a, b[0], b[1]);
                mma_e4m3(acc[2 * np + 1], a, b[2], b[3]);
            }
        }
        const float w0 = wq[r0], w1 = wq[r1];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v0 = fmaxf(acc[nt][e], 0.0F) * w0, v1 = fmaxf(acc[nt][2 + e], 0.0F) * w1;
                v0 += __shfl_xor_sync(0xffffffffU, v0, 4);
                v1 += __shfl_xor_sync(0xffffffffU, v1, 4);
                v0 += __shfl_xor_sync(0xffffffffU, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffU, v1, 8);
                if ((gq & 3) == 0) {
                    const int key = nt * 8 + 2 * t4 + e;
                    ss[(r0 / kHeads) * (kKTile + 1) + key] = v0 * ksc[key];
                    ss[(r1 / kHeads) * (kKTile + 1) + key] = v1 * ksc[key];
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < kQTile * kKTile; idx += blockDim.x) {
            const int j = idx / kKTile, r = idx % kKTile, s = k0 + r, p = qpos[j];
            if (p >= 0 && s <= p) {
                scores[static_cast<long long>(qcol[j] - st.c_begin) * st.max_keys + s] = ss[j * (kKTile + 1) + r];
            }
        }
    }
}

// ---- top-k (the engine's topk_kernel) ---------------------------------------------------------------------------------

constexpr int kSelectThreads = 512;

__device__ __forceinline__ unsigned order_key(float f) {
    if (f != f) { f = -FLT_MAX; }  // NaN ranks last
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000U) ? ~b : (b | 0x80000000U);
}

__device__ __forceinline__ void load8(const float* row, int i, int n, unsigned (&u)[8]) {
    if (i + 8 <= n) {
        const float4 a = *reinterpret_cast<const float4*>(row + i), b = *reinterpret_cast<const float4*>(row + i + 4);
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) { u[e] = order_key(f[e]); }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { u[e] = i + e < n ? order_key(row[i + e]) : 0U; }
    }
}

constexpr int kTopkBins = 2048;  // 11-bit digits: passes of 11, 11 and 10 bits

// One CTA per row: radix-select the 2048th largest score, then every position above it and the lowest positions equal
// to it, ascending; the rest of the row's list is -1.
__global__ void __launch_bounds__(kSelectThreads) dsa_topk_kernel(const float* scores, int c_begin, int p0,
                                                                  int max_keys, std::int32_t* lists, int width) {
    using Scan = cub::BlockScan<int, kSelectThreads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned hist[kTopkBins];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_remaining;
    const int col = c_begin + static_cast<int>(blockIdx.x);
    std::int32_t* out = lists + static_cast<long long>(col) * width;
    const int n = p0 + col + 1;
    if (n <= kTopK) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) { out[i] = i < n ? i : -1; }
        return;
    }
    const int tid = threadIdx.x, wl = tid % 32;
    const float* row = scores + static_cast<long long>(blockIdx.x) * max_keys;
    constexpr int kTile = kSelectThreads * 8;
    if (tid == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_remaining = kTopK;
    }
    constexpr int kShift[3] = {21, 10, 0};
    constexpr int kBits[3] = {11, 11, 10};
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = kShift[pass];
        const unsigned digit_mask = (1U << kBits[pass]) - 1U;
        for (int i = tid; i < kTopkBins; i += blockDim.x) { hist[i] = 0; }
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (int start = 0; start < n; start += kTile) {
            const int i = start + tid * 8;
            unsigned u[8];
            load8(row, i, n, u);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const bool in = i + e < n && (u[e] & mask) == prefix;
                const unsigned bin = (u[e] >> shift) & digit_mask;
                const unsigned peers = __match_any_sync(0xffffffffU, in ? bin : 0xFFFFFFFFU);
                if (in && wl == __ffs(peers) - 1) { atomicAdd(&hist[bin], static_cast<unsigned>(__popc(peers))); }
            }
        }
        __syncthreads();
        const int bins = 1 << kBits[pass];
        const int per = bins / kSelectThreads;  // 4 or 2
        int mine = 0;
        for (int j = 0; j < per; ++j) { mine += static_cast<int>(hist[bins - 1 - tid * per - j]); }
        int above, total;
        Scan(scan).ExclusiveSum(mine, above, total);
        const int remaining = s_remaining;
        __syncthreads();
        int run = above;
        for (int j = 0; j < per; ++j) {
            const int b = bins - 1 - tid * per - j;
            const int h = static_cast<int>(hist[b]);
            if (run < remaining && run + h >= remaining) {
                s_prefix = prefix | (static_cast<unsigned>(b) << shift);
                s_mask = mask | (digit_mask << shift);
                s_remaining = remaining - run;
            }
            run += h;
        }
        __syncthreads();
    }
    const unsigned threshold = s_prefix;
    int eq_budget = s_remaining;  // positions equal to the threshold still to take, lowest first
    int base = 0;
    for (int start = 0; start < n; start += kTile) {
        const int i = start + tid * 8;
        unsigned u[8];
        load8(row, i, n, u);
        int gt = 0, eq = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            gt += i + e < n && u[e] > threshold ? 1 : 0;
            eq += i + e < n && u[e] == threshold ? 1 : 0;
        }
        int before, total;  // packed: greater-than counts in the low 16 bits, equal counts in the high
        Scan(scan).ExclusiveSum(gt | (eq << 16), before, total);
        const int gt_before = before & 0xFFFF, eq_before = before >> 16;
        int at = base + gt_before + min(eq_before, eq_budget);
        int eq_seen = eq_before;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (i + e >= n) { break; }
            if (u[e] > threshold) {
                out[at++] = i + e;
            } else if (u[e] == threshold) {
                if (eq_seen < eq_budget) { out[at++] = i + e; }
                ++eq_seen;
            }
        }
        const int taken_eq = min(total >> 16, eq_budget);
        base += (total & 0xFFFF) + taken_eq;
        eq_budget -= taken_eq;
        __syncthreads();  // the scan storage is reused
    }
    for (int i = base + tid; i < width; i += blockDim.x) { out[i] = -1; }
}

std::size_t up256(std::size_t b) { return (b + 255U) & ~std::size_t{255}; }

int score_stride(int max_keys) { return (std::max(max_keys, 1) + 3) / 4 * 4; }

// Rows scored per pass: whole 32s within the score budget (the engine's one-lane prompt chunk).
int score_chunk(int count, int stride) {
    const auto rows = static_cast<std::int64_t>(kScoreBudget / (static_cast<std::size_t>(stride) * sizeof(float)));
    const auto chunk = std::max<std::int64_t>(kQTile, rows / kQTile * kQTile);
    return static_cast<int>(std::min<std::int64_t>(count, chunk));
}

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(std::string("nemochonk_dsa: ") + message);
}

}  // namespace

void nemochonk_dsa_layernorm(nv_bfloat16* out, const nv_bfloat16* x, const nv_bfloat16* w, const nv_bfloat16* b, int D,
                             long T, float eps, cudaStream_t stream) {
    if (T <= 0) return;
    dsa_layernorm_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(x, D, w, b, eps, out);
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_dsa_head_weights(nv_bfloat16* out, const nv_bfloat16* x, const nv_bfloat16* W, int D, long T,
                                cudaStream_t stream) {
    if (T <= 0) return;
    dsa_head_weights_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(x, D, W, out);
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_dsa_append_keys(std::uint8_t* keys, const nv_bfloat16* raw_keys, const nv_bfloat16* norm,
                               const nv_bfloat16* norm_bias, float eps, long T, cudaStream_t stream) {
    if (T <= 0) return;
    dsa_append_keys_kernel<<<static_cast<unsigned>(T), kHeadDim, 0, stream>>>(raw_keys, norm, norm_bias, eps, keys);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t nemochonk_dsa_select_workspace_bytes(int rows, int kv_len) {
    const auto stride = static_cast<std::size_t>(score_stride(kv_len));
    const auto count = static_cast<std::size_t>(std::max(rows, 1));
    return up256(count * kHeads * kHeadDim) + up256(count * kHeads * sizeof(float)) +
           up256(static_cast<std::size_t>(score_chunk(std::max(rows, 1), static_cast<int>(stride))) * stride *
                 sizeof(float));
}

void nemochonk_dsa_select(int* lists, int width, const nv_bfloat16* queries, const nv_bfloat16* weights,
                          const std::uint8_t* keys, int rows, int p0, int kv_len, std::byte* workspace,
                          std::size_t workspace_bytes, cudaStream_t stream) {
    require(width >= kTopK, "the lists must hold the 2,048 selected positions");
    require(p0 >= 0 && p0 + rows <= kv_len, "the rows reach past the keys");
    if (rows <= 0) return;
    require(workspace_bytes >= nemochonk_dsa_select_workspace_bytes(rows, kv_len), "select workspace too small");
    const int stride = score_stride(kv_len);
    const int chunk = score_chunk(rows, stride);
    auto* bytes = reinterpret_cast<unsigned char*>(workspace);
    auto* q8 = reinterpret_cast<std::uint8_t*>(bytes);
    bytes += up256(static_cast<std::size_t>(rows) * kHeads * kHeadDim);
    auto* wq = reinterpret_cast<float*>(bytes);
    bytes += up256(static_cast<std::size_t>(rows) * kHeads * sizeof(float));
    auto* scores = reinterpret_cast<float*>(bytes);
    dsa_quantize_queries_kernel<<<rows, kHeads * 32, 0, stream>>>(queries, weights, q8, wq);
    CUDA_CHECK(cudaGetLastError());
    for (int c_begin = 0; c_begin < rows; c_begin += chunk) {
        const int c_end = std::min(rows, c_begin + chunk);
        ScoreTiles st;
        st.c_begin = c_begin;
        st.c_end = c_end;
        st.count = rows;
        st.p0 = p0;
        st.max_keys = stride;
        st.base_tile = c_begin / kQTile;
        const int tiles = (c_end - c_begin + kQTile - 1) / kQTile;
        const int max_keys = p0 + c_end;  // the pass's last row sees positions 0 .. p0 + c_end - 1
        const dim3 grid((max_keys + kKTile * kScoreKTiles - 1) / (kKTile * kScoreKTiles), tiles);
        dsa_score_kernel<<<grid, 256, kScoreSmem, stream>>>(q8, wq, keys, st, scores);
        CUDA_CHECK(cudaGetLastError());
        dsa_topk_kernel<<<c_end - c_begin, kSelectThreads, 0, stream>>>(scores, c_begin, p0, stride, lists, width);
        CUDA_CHECK(cudaGetLastError());
    }
}
