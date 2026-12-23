// NemoChonk's DSA sparse attention (dsa.h). Indexer keys are quantized to e4m3 once, when appended; queries once per
// round; the scoring runs on FP8 tensor cores. The attention reads only the selected rows: on tensor cores for
// prompt-width groups, CUDA cores otherwise.

#include "targets/nemochonk/impl/dsa.h"

#include "core/device.h"

#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace sinfer::targets::nemochonk::dsa {
namespace {

constexpr int kPage       = 64;   // kPagedKVPageSize
constexpr float kFp8Max   = 448.0F;
constexpr int kQTile      = 32;   // queries per scoring CTA
constexpr int kKTile      = 64;   // keys per scoring CTA
constexpr int kSplitKeys  = 256;  // selected keys per attention CTA when a small round splits
constexpr int kMaxSplits  = kTopK / kSplitKeys;
constexpr int kAttnKTile  = 32;   // keys staged per attention step
constexpr int kKeyCellBytes = kHeadDim * 2; // an indexer cell: the BF16 plane's 256 bytes, holding e4m3 codes + scale
constexpr std::size_t kScoreBudget = 32ULL << 20; // FP32 score rows held at once (kbench: L2-sized beats 128 MiB)
constexpr int kScoreKTiles = 4;   // 64-key tiles a scoring CTA walks with its queries staged once

__device__ __forceinline__ float bf(const __nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ bool live_column(const Columns& c, int col, int& lane) {
    lane = col / c.width;
    return c.valid == nullptr || col % c.width < c.valid[lane];
}

__device__ __forceinline__ long long cell_of(const Cache& k, int row, int pos) {
    const int* t = k.tables + static_cast<long long>(row) * k.table_stride;
    return static_cast<long long>(t[pos / kPage]) * kPage + pos % kPage;
}

// indexer.py's _ue8m0_scale_from_amax: amax / 448 rounded up to a power of two (floor 0: params.json sets none).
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

// ---- LayerNorm / head weights ------------------------------------------------------------------------------------

__global__ void layernorm_kernel(const __nv_bfloat16* x, int D, const __nv_bfloat16* w, const __nv_bfloat16* b,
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

__global__ void head_weights_kernel(const __nv_bfloat16* x, int D, const __nv_bfloat16* W, __nv_bfloat16* out) {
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

// ---- append ------------------------------------------------------------------------------------------------------

// One CTA of 128 threads per column: thread i owns indexer dim i and K/V dims 2i, 2i + 1.
__global__ void append_kernel(const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* raw_key,
                              const __nv_bfloat16* norm, const __nv_bfloat16* norm_bias, float eps, Columns columns,
                              Cache cache) {
    __shared__ float red[32];
    const int col = blockIdx.x;
    int lane;
    if (!live_column(columns, col, lane)) { return; }
    const int pos     = columns.positions[col];
    const long long cell = cell_of(cache, columns.table_rows[lane], pos);
    const int i       = threadIdx.x;
    const float x     = bf(raw_key[static_cast<long long>(col) * kHeadDim + i]);
    const float mean  = block_sum(x, red) / kHeadDim;
    const float d     = x - mean;
    const float rstd  = rsqrtf(block_sum(d * d, red) / kHeadDim + eps);
    // The indexer key as the scorer reads it: bf16(LayerNorm), then e4m3 codes under a power-of-two scale from its
    // amax (indexer.py), stored once here -- codes [0, 128) and the FP32 scale at byte 128 of the cell's 256.
    const float y = bf(__float2bfloat16(d * rstd * bf(norm[i]) + bf(norm_bias[i])));
    __shared__ float amax_s[kHeadDim / 32];
    const float wmax = warp_max(fabsf(y));
    if (i % 32 == 0) { amax_s[i / 32] = wmax; }
    __syncthreads();
    float amax = 0.0F;
#pragma unroll
    for (int w = 0; w < kHeadDim / 32; ++w) { amax = fmaxf(amax, amax_s[w]); }
    const float scale = ue8m0_scale(amax);
    const float inv   = scale == 0.0F ? 0.0F : 1.0F / scale;
    auto* key_cell = static_cast<std::uint8_t*>(cache.keys) + cell * kKeyCellBytes;
    key_cell[i] = __nv_cvt_float_to_fp8(y * inv, __NV_SATFINITE, __NV_E4M3);
    if (i == 0) { *reinterpret_cast<float*>(key_cell + kHeadDim) = scale; }
    if (k == nullptr) { return; }
    const long long src = static_cast<long long>(col) * kAttnDim + 2 * i;
    const long long dst = cell * kAttnDim + 2 * i;
    if (cache.fp8) {
        auto* kc = static_cast<std::uint8_t*>(cache.k);
        auto* vc = static_cast<std::uint8_t*>(cache.v);
        for (int j = 0; j < 2; ++j) {
            kc[dst + j] = __nv_cvt_float_to_fp8(bf(k[src + j]), __NV_SATFINITE, __NV_E4M3);
            vc[dst + j] = __nv_cvt_float_to_fp8(bf(v[src + j]), __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(cache.k) + dst)[0] =
            reinterpret_cast<const __nv_bfloat162*>(k + src)[0];
        reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(cache.v) + dst)[0] =
            reinterpret_cast<const __nv_bfloat162*>(v + src)[0];
    }
}

// ---- scoring -----------------------------------------------------------------------------------------------------

struct ScoreTiles {
    int c_begin = 0, c_end = 0;   // the chunk's columns
    int tiles_per_lane = 0;
    int base_tile = 0;
    int max_keys = 0;              // score row stride
};

// Queries as the scorer reads them, once per round: per (column, head) e4m3 codes under a power-of-two scale from the
// row's amax, and the head weight folded with that scale and 128^-0.5 * 4^-0.5. q8 [count][4][128], wq [count][4].
__global__ void quantize_queries_kernel(const __nv_bfloat16* q, const __nv_bfloat16* w, Columns columns,
                                        std::uint8_t* q8, float* wq) {
    const int col = blockIdx.x, h = threadIdx.x / 32, l = threadIdx.x % 32;
    int lane;
    const bool live = live_column(columns, col, lane);
    const __nv_bfloat16* src = q + static_cast<long long>(col) * (kHeads * kHeadDim) + h * kHeadDim + 4 * l;
    float x[4];
    float amax = 0.0F;
    for (int e = 0; e < 4; ++e) {
        x[e] = live ? bf(src[e]) : 0.0F;
        amax = fmaxf(amax, fabsf(x[e]));
    }
    amax = warp_max(amax);
    const float scale = ue8m0_scale(amax);
    const float inv   = scale == 0.0F ? 0.0F : 1.0F / scale;
    std::uint32_t word = 0;
    for (int e = 0; e < 4; ++e) {
        word |= static_cast<std::uint32_t>(__nv_cvt_float_to_fp8(x[e] * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * e);
    }
    reinterpret_cast<std::uint32_t*>(q8 + static_cast<long long>(col) * (kHeads * kHeadDim) + h * kHeadDim)[l] = word;
    if (l == 0) {
        const float weight = live ? bf(w[static_cast<long long>(col) * kHeads + h]) : 0.0F;
        wq[static_cast<long long>(col) * kHeads + h] = weight * scale * (0.08838834764831845F * 0.5F); // 128^-0.5 * 4^-0.5
    }
}

__device__ __forceinline__ void ldsm_x4_b8(unsigned (&r)[4], const void* p) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_e4m3(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

constexpr int kS8Row = kHeadDim + 16; // bytes per staged row (conflict-free ldmatrix)
constexpr std::size_t kScoreSmem = static_cast<std::size_t>(kQTile * kHeads + kKTile) * kS8Row +
                                   kQTile * (kKTile + 1) * sizeof(float) +
                                   (kQTile * kHeads + kKTile) * sizeof(float) + kQTile * 3 * sizeof(int);

// CTA: 32 query columns of one lane x kScoreKTiles tiles of 64 keys, on FP8 tensor cores: rows (4 j + h) of e4m3 query heads against e4m3
// keys (m16n8k32, FP32 accumulation: the products are exact, only the 128-term sums' order is the MMA's). Warp w owns
// rows [16w, 16w + 16) = queries 4w .. 4w + 3, all 64 keys; the 4 heads of a query sit in lanes 4 apart and are summed
// by shuffles: score = sum_h relu(q8_h . k8) w'_h, times the key scale.
__global__ void __launch_bounds__(256) score_kernel(const std::uint8_t* q8, const float* wqg, Columns columns,
                                                    Cache cache, ScoreTiles st, float* scores) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto* as   = smem;                                              // [128][144]
    auto* bs   = as + kQTile * kHeads * kS8Row;                     // [64][144]
    auto* ss   = reinterpret_cast<float*>(bs + kKTile * kS8Row);    // [32][65] a tile's scores
    auto* wq   = ss + kQTile * (kKTile + 1);                        // [128] folded head weights, row 4 j + h
    auto* ksc  = wq + kQTile * kHeads;                              // [64] key scales
    auto* qpos = reinterpret_cast<int*>(ksc + kKTile);              // [32] position, -1 when not scored
    auto* qcol = qpos + kQTile;
    auto* meta = qcol + kQTile;                                     // [0] lane, [1] max position

    const int g = st.base_tile + static_cast<int>(blockIdx.y);
    const int lane_id = g / st.tiles_per_lane;
    const int first   = lane_id * columns.width + (g % st.tiles_per_lane) * kQTile;
    const int last    = min(min(first + kQTile, (lane_id + 1) * columns.width), st.c_end);
    const int kb      = static_cast<int>(blockIdx.x) * kKTile * kScoreKTiles;
    const int tid     = threadIdx.x;
    if (tid < kQTile) {
        const int col = first + tid;
        int p = -1;
        int lane;
        if (col < last && col >= st.c_begin && live_column(columns, col, lane)) {
            p = columns.positions[col];
            if (p + 1 <= kTopK) { p = -1; } // selects everything: no scores
        }
        qpos[tid] = p;
        qcol[tid] = col;
        int m = p;
        for (int o = 16; o > 0; o >>= 1) { m = max(m, __shfl_xor_sync(0xffffffffU, m, o)); }
        if (tid == 0) { meta[1] = m; meta[0] = lane_id; }
    }
    __syncthreads();
    const int max_pos = meta[1];
    if (max_pos < 0 || kb > max_pos) { return; }
    const int row = columns.table_rows[lane_id];
    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (int c = tid; c < kQTile * (kHeads * kHeadDim / 16); c += blockDim.x) {
        const int j = c / 32, part = c % 32, h = part / 8, off = (part % 8) * 16;
        uint4 val = zero;
        if (qpos[j] >= 0) { val = *reinterpret_cast<const uint4*>(q8 + static_cast<long long>(qcol[j]) * (kHeads * kHeadDim) + part * 16); }
        *reinterpret_cast<uint4*>(as + (kHeads * j + h) * kS8Row + off) = val;
    }
    if (tid < kQTile * kHeads) {
        const int j = tid / kHeads;
        wq[tid] = qpos[j] >= 0 ? wqg[static_cast<long long>(qcol[j]) * kHeads + tid % kHeads] : 0.0F;
    }
    const int warp = tid / 32, l = tid % 32;
    const int gq = l / 4, t4 = l % 4;
    const int r0 = 16 * warp + gq, r1 = r0 + 8;        // rows 4 j + h
    for (int t = 0; t < kScoreKTiles; ++t) {
        const int k0 = kb + t * kKTile;
        if (k0 > max_pos) { break; }
        __syncthreads(); // the previous tile's keys and scores are consumed (first tile: the queries are staged)
        for (int c = tid; c < kKTile * (kHeadDim / 16); c += blockDim.x) {
            const int r = c / 8, part = c % 8, s = k0 + r;
            uint4 val = zero;
            if (s <= max_pos) {
                val = *reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(cache.keys) +
                                                      cell_of(cache, row, s) * kKeyCellBytes + part * 16);
            }
            *reinterpret_cast<uint4*>(bs + r * kS8Row + part * 16) = val;
        }
        if (tid < kKTile) {
            const int s = k0 + tid;
            ksc[tid] = s <= max_pos ? *reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(cache.keys) +
                                                                      cell_of(cache, row, s) * kKeyCellBytes + kHeadDim)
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

// ---- top-k -------------------------------------------------------------------------------------------------------

constexpr int kSelectThreads = 512;

__device__ __forceinline__ unsigned order_key(float f) {
    if (f != f) { f = -FLT_MAX; } // NaN ranks last
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000U) ? ~b : (b | 0x80000000U);
}

// Loads scores [i, i + 8) of a row whose stride keeps 16-byte alignment (kScoreAlign); past n reads as the lowest key.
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

constexpr int kTopkBins = 2048; // 11-bit digits: passes of 11, 11 and 10 bits

// One CTA per column: radix-select the 2048th largest score (3 passes over 11 / 11 / 10 bits of the order key), then
// write every position above it and the lowest positions equal to it, ascending. Each thread takes 8 consecutive
// scores at a time (two 16-byte loads), histogram updates are aggregated per warp (most scores share their top bits),
// and the compaction scans once per 4096 positions.
__global__ void __launch_bounds__(kSelectThreads) topk_kernel(const float* scores, Columns columns, int c_begin,
                                                              int max_keys, std::int32_t* indices,
                                                              std::int32_t* counts) {
    using Scan = cub::BlockScan<int, kSelectThreads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned hist[kTopkBins];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_remaining;
    const int col = c_begin + static_cast<int>(blockIdx.x);
    std::int32_t* out = indices + static_cast<long long>(col) * kTopK;
    int lane;
    if (!live_column(columns, col, lane)) {
        if (threadIdx.x == 0) { counts[col] = 0; }
        return;
    }
    const int n = columns.positions[col] + 1;
    if (n <= kTopK) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) { out[i] = i; }
        if (threadIdx.x == 0) { counts[col] = n; }
        return;
    }
    const int tid = threadIdx.x, wl = tid % 32;
    const float* row = scores + static_cast<long long>(blockIdx.x) * max_keys;
    constexpr int kTile = kSelectThreads * 8;
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_remaining = kTopK; }
    constexpr int kShift[3] = {21, 10, 0};
    constexpr int kBits[3]  = {11, 11, 10};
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
        // the bin holding the remaining-th largest: thread t sums bins [top - 4t - 3, top - 4t] (descending order)
        const int bins = 1 << kBits[pass];
        const int per  = bins / kSelectThreads; // 4 or 2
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
                s_prefix    = prefix | (static_cast<unsigned>(b) << shift);
                s_mask      = mask | (digit_mask << shift);
                s_remaining = remaining - run;
            }
            run += h;
        }
        __syncthreads();
    }
    const unsigned threshold = s_prefix;
    int eq_budget            = s_remaining; // positions equal to the threshold still to take, lowest first
    int base                 = 0;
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
        int before, total; // packed: greater-than counts in the low 16 bits, equal counts in the high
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
        __syncthreads(); // the scan storage is reused
    }
    if (tid == 0) { counts[col] = base; }
}

// ---- sparse attention --------------------------------------------------------------------------------------------

constexpr int kKsRow = kAttnDim + 2; // bf16 per staged key / value row (+1 word: banks)
constexpr int kQsRow = kAttnDim + 2; // floats per staged query head (a warp's two heads read other banks)
constexpr std::size_t kAttendSmem = kQHeads * kQsRow * sizeof(float) + kAttnKTile * kKsRow * 2 +
                                    kAttnKTile * kKsRow * 2 + kQHeads * kAttnKTile * sizeof(float) +
                                    kTopK * sizeof(int);

// One thread's share of a staged key / value tile: row tid / 8, elements [32 (tid % 8), +32) of K and of V (64 bytes
// each in BF16, 32 in FP8), loaded a tile ahead.
struct KvSlice {
    uint4 k[4], v[4];
};

__device__ __forceinline__ void load_kv_slice(const Cache& cache, int cell, int part, KvSlice& x) {
    if (cell < 0) { return; }
    if (cache.fp8) {
        const auto* kc = reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(cache.k) +
                                                        static_cast<long long>(cell) * kAttnDim + part * 32);
        const auto* vc = reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(cache.v) +
                                                        static_cast<long long>(cell) * kAttnDim + part * 32);
        x.k[0] = kc[0]; x.k[1] = kc[1]; x.v[0] = vc[0]; x.v[1] = vc[1];
    } else {
        const auto* kc = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(cache.k) +
                                                        static_cast<long long>(cell) * kAttnDim + part * 32);
        const auto* vc = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(cache.v) +
                                                        static_cast<long long>(cell) * kAttnDim + part * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) { x.k[i] = kc[i]; x.v[i] = vc[i]; }
    }
}

// The slice into the staged tile as BF16 (FP8 codes widened pairwise, exact in BF16; a missing key as zeros).
__device__ __forceinline__ void store_kv_slice(const Cache& cache, int cell, const KvSlice& x, __nv_bfloat162* kd,
                                               __nv_bfloat162* vd) {
    if (cell < 0) {
        const __nv_bfloat162 z = __floats2bfloat162_rn(0.0F, 0.0F);
        for (int e = 0; e < 16; ++e) { kd[e] = z; vd[e] = z; }
    } else if (cache.fp8) {
        const auto* kwords = reinterpret_cast<const std::uint32_t*>(x.k);
        const auto* vwords = reinterpret_cast<const std::uint32_t*>(x.v);
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const auto kp = static_cast<__nv_fp8x2_storage_t>((kwords[e / 2] >> (16 * (e % 2))) & 0xFFFFU);
            const auto vp = static_cast<__nv_fp8x2_storage_t>((vwords[e / 2] >> (16 * (e % 2))) & 0xFFFFU);
            const float2 kf = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(kp, __NV_E4M3)));
            const float2 vf = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(vp, __NV_E4M3)));
            kd[e] = __floats2bfloat162_rn(kf.x, kf.y);
            vd[e] = __floats2bfloat162_rn(vf.x, vf.y);
        }
    } else {
        const auto* kc = reinterpret_cast<const __nv_bfloat162*>(x.k);
        const auto* vc = reinterpret_cast<const __nv_bfloat162*>(x.v);
        for (int e = 0; e < 16; ++e) { kd[e] = kc[e]; vd[e] = vc[e]; }
    }
}

// CTA (split, column): thread t owns head t / 16; for the scores keys t%16 and t%16 + 16 of a staged tile, for the
// output the dim pairs 2(t%16) + 32j. The CTA resolves its keys' cache cells once, then loads each tile's K / V rows
// into registers while it computes the tile before (the arithmetic of a tile is unchanged: same staged values, same
// order).
__global__ void __launch_bounds__(256) attend_kernel(const __nv_bfloat16* q, const std::int32_t* indices,
                                                     const std::int32_t* counts, Columns columns, Cache cache,
                                                     float scale, int splits, float* partial_o, float* partial_ml,
                                                     __nv_bfloat16* out) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto* qs    = reinterpret_cast<float*>(smem);                         // [16][258]
    auto* ks    = reinterpret_cast<__nv_bfloat16*>(qs + kQHeads * kQsRow); // [32][258]
    auto* vs    = ks + kAttnKTile * kKsRow;                               // [32][258]
    auto* ps    = reinterpret_cast<float*>(vs + kAttnKTile * kKsRow);     // [16][32]
    auto* cells = reinterpret_cast<int*>(ps + kQHeads * kAttnKTile);      // [kTopK]: the keys' cells, from `begin`
    const int split = static_cast<int>(blockIdx.x), col = static_cast<int>(blockIdx.y), tid = threadIdx.x;
    const int h = tid / 16, sub = tid % 16;
    int lane;
    const bool live = live_column(columns, col, lane);
    const int n     = live ? counts[col] : 0;
    const int begin = split * kSplitKeys;
    const int end   = splits == 1 ? n : min(n, begin + kSplitKeys);
    float m = -INFINITY, l = 0.0F;
    float acc[16] = {};
    if (begin < end) {
        const int row = columns.table_rows[lane];
        for (int i = tid; i < kQHeads * kAttnDim; i += blockDim.x) {
            qs[i / kAttnDim * kQsRow + i % kAttnDim] = bf(q[static_cast<long long>(col) * kQHeads * kAttnDim + i]) * scale;
        }
        const std::int32_t* list = indices + static_cast<long long>(col) * kTopK;
        for (int i = tid; i < end - begin; i += blockDim.x) {
            cells[i] = static_cast<int>(cell_of(cache, row, list[begin + i]));
        }
        __syncthreads();
        const int r_load = tid / 8, part = tid % 8; // the 32 elements of tile row r_load this thread stages
        const auto tile_cell = [&](int kt) { return r_load < min(kAttnKTile, end - kt) ? cells[kt - begin + r_load] : -1; };
        KvSlice next;
        load_kv_slice(cache, tile_cell(begin), part, next);
        for (int kt = begin; kt < end; kt += kAttnKTile) {
            const int nk = min(kAttnKTile, end - kt);
            __syncthreads(); // the previous tile's readers are done with ks / vs / ps
            store_kv_slice(cache, tile_cell(kt), next,
                           reinterpret_cast<__nv_bfloat162*>(ks + r_load * kKsRow + part * 32),
                           reinterpret_cast<__nv_bfloat162*>(vs + r_load * kKsRow + part * 32));
            if (kt + kAttnKTile < end) { load_kv_slice(cache, tile_cell(kt + kAttnKTile), part, next); }
            __syncthreads();
            float s[2];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int r = sub + 16 * kk;
                const auto* kr = reinterpret_cast<const __nv_bfloat162*>(ks + r * kKsRow);
                const float* qh = qs + h * kQsRow;
                float dot = 0.0F;
#pragma unroll 8
                for (int d2 = 0; d2 < kAttnDim / 2; ++d2) {
                    const float2 kv = __bfloat1622float2(kr[d2]);
                    dot = fmaf(qh[2 * d2], kv.x, fmaf(qh[2 * d2 + 1], kv.y, dot));
                }
                s[kk] = r < nk ? dot : -INFINITY;
            }
            float tmax = fmaxf(s[0], s[1]);
            for (int o = 8; o > 0; o >>= 1) { tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffU, tmax, o)); }
            const float m_new = fmaxf(m, tmax);
            const float alpha = __expf(m - m_new);
            const float p0 = __expf(s[0] - m_new), p1 = __expf(s[1] - m_new);
            ps[h * kAttnKTile + sub]      = p0;
            ps[h * kAttnKTile + sub + 16] = p1;
            float psum = p0 + p1;
            for (int o = 8; o > 0; o >>= 1) { psum += __shfl_xor_sync(0xffffffffU, psum, o); }
            l = l * alpha + psum;
            m = m_new;
#pragma unroll
            for (int e = 0; e < 16; ++e) { acc[e] *= alpha; }
            __syncwarp();
            for (int r = 0; r < nk; ++r) {
                const float p = ps[h * kAttnKTile + r];
                const auto* vr = reinterpret_cast<const __nv_bfloat162*>(vs + r * kKsRow);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 vv = __bfloat1622float2(vr[sub + 16 * j]);
                    acc[2 * j]     = fmaf(p, vv.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(p, vv.y, acc[2 * j + 1]);
                }
            }
        }
    }
    if (splits == 1) {
        const float inv = l > 0.0F ? 1.0F / l : 0.0F;
        __nv_bfloat16* o = out + static_cast<long long>(col) * kQHeads * kAttnDim + h * kAttnDim;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            reinterpret_cast<__nv_bfloat162*>(o)[sub + 16 * j] = __floats2bfloat162_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);
        }
        return;
    }
    const long long slot = static_cast<long long>(col) * splits + split;
    float* o = partial_o + slot * kQHeads * kAttnDim + h * kAttnDim;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        reinterpret_cast<float2*>(o)[sub + 16 * j] = make_float2(acc[2 * j], acc[2 * j + 1]);
    }
    if (sub == 0) {
        partial_ml[slot * kQHeads * 2 + 2 * h]     = m;
        partial_ml[slot * kQHeads * 2 + 2 * h + 1] = l;
    }
}

__global__ void combine_kernel(const float* partial_o, const float* partial_ml, int splits, __nv_bfloat16* out) {
    const int col = static_cast<int>(blockIdx.x);
    for (int i = threadIdx.x; i < kQHeads * kAttnDim; i += blockDim.x) {
        const int h = i / kAttnDim;
        float mx = -INFINITY;
        for (int s = 0; s < splits; ++s) {
            mx = fmaxf(mx, partial_ml[(static_cast<long long>(col) * splits + s) * kQHeads * 2 + 2 * h]);
        }
        float num = 0.0F, den = 0.0F;
        if (mx > -INFINITY) {
            for (int s = 0; s < splits; ++s) {
                const long long slot = static_cast<long long>(col) * splits + s;
                const float ms = partial_ml[slot * kQHeads * 2 + 2 * h];
                if (ms == -INFINITY) { continue; }
                const float f = __expf(ms - mx);
                num = fmaf(f, partial_o[slot * kQHeads * kAttnDim + i], num);
                den = fmaf(f, partial_ml[slot * kQHeads * 2 + 2 * h + 1], den);
            }
        }
        out[static_cast<long long>(col) * kQHeads * kAttnDim + i] = __float2bfloat16(den > 0.0F ? num / den : 0.0F);
    }
}

// ---- tensor-core sparse attention for prompt-width groups ----------------------------------------------------------
// CTA = one query column (16 heads), 4 warps, the column's selected keys in tiles of 32 gathered into shared memory.
// S = Q K^T on mma.m16n8k16 (warp w: keys [8w, 8w + 8)), online softmax per head in shared memory, O += P V (warp w:
// dims [64w, 64w + 64), V through ldmatrix.trans); P is rounded to BF16 for the MMA, l sums the FP32 p.
constexpr int kTcKeys    = 32;
constexpr int kTcRow     = kAttnDim + 8; // bf16 per staged row (conflict-free ldmatrix)
constexpr int kTcPRow    = kTcKeys + 8;
constexpr int kTcSRow    = kTcKeys + 1;
constexpr int kTcThreads = 128;
constexpr int kTcMinWidth = 64; // columns per lane from which a group attends on tensor cores
constexpr std::size_t kTcSmem = (kQHeads * kTcRow + 2 * kTcKeys * kTcRow + kQHeads * kTcPRow) * 2 +
                                kQHeads * kTcSRow * 4 + 3 * kQHeads * 4 + kTcKeys * 8;

__device__ __forceinline__ void tc_ldsm_x4(unsigned (&r)[4], const void* p) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void tc_ldsm_x4_trans(unsigned (&r)[4], const void* p) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void tc_mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tc_cp_async16(void* smem, const void* gmem) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}

__global__ void __launch_bounds__(kTcThreads) attend_tc_kernel(const __nv_bfloat16* q, const std::int32_t* indices,
                                                              const std::int32_t* counts, Columns columns, Cache cache,
                                                              float scale, __nv_bfloat16* out) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto* qs    = reinterpret_cast<__nv_bfloat16*>(smem);                // [16][264]
    auto* ks    = qs + kQHeads * kTcRow;                                 // [32][264]
    auto* vs    = ks + kTcKeys * kTcRow;                                 // [32][264]
    auto* pb    = vs + kTcKeys * kTcRow;                                 // [16][40]
    auto* ss    = reinterpret_cast<float*>(pb + kQHeads * kTcPRow);      // [16][33]
    auto* mrow  = ss + kQHeads * kTcSRow;                                // [16]
    auto* lrow  = mrow + kQHeads;                                        // [16]
    auto* arow  = lrow + kQHeads;                                        // [16]
    auto* cells = reinterpret_cast<long long*>(arow + kQHeads);         // [32]
    const int col = static_cast<int>(blockIdx.x), tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, t4 = lane % 4;
    int ln;
    const bool live = live_column(columns, col, ln);
    const int n     = live ? counts[col] : 0;
    __nv_bfloat16* oc = out + static_cast<long long>(col) * kQHeads * kAttnDim;
    if (n <= 0) {
        for (int i = tid; i < kQHeads * kAttnDim / 8; i += kTcThreads) {
            reinterpret_cast<uint4*>(oc)[i] = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    const int row = columns.table_rows[ln];
    const std::int32_t* list = indices + static_cast<long long>(col) * kTopK;
    for (int c = tid; c < kQHeads * kAttnDim / 8; c += kTcThreads) {
        const int h = c / (kAttnDim / 8), part = c % (kAttnDim / 8);
        *reinterpret_cast<uint4*>(qs + h * kTcRow + part * 8) =
            *reinterpret_cast<const uint4*>(q + static_cast<long long>(col) * kQHeads * kAttnDim + h * kAttnDim + part * 8);
    }
    if (tid < kQHeads) {
        mrow[tid] = -INFINITY;
        lrow[tid] = 0.0F;
    }
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0F; }
    }
    for (int kt = 0; kt < n; kt += kTcKeys) {
        const int nk = min(kTcKeys, n - kt);
        __syncthreads(); // the previous tile's P V is done with vs / pb
        if (tid < kTcKeys) { cells[tid] = tid < nk ? cell_of(cache, row, list[kt + tid]) : -1; }
        __syncthreads();
        for (int c = tid; c < 2 * kTcKeys * (kAttnDim / 8); c += kTcThreads) {
            const int which = c / (kTcKeys * (kAttnDim / 8)), r = (c / (kAttnDim / 8)) % kTcKeys, part = c % (kAttnDim / 8);
            __nv_bfloat16* dst = (which != 0 ? vs : ks) + r * kTcRow + part * 8;
            const long long cell = cells[r];
            if (cell < 0) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            } else if (cache.fp8) {
                const auto* src = static_cast<const std::uint8_t*>(which != 0 ? cache.v : cache.k) + cell * kAttnDim + part * 8;
                const uint2 raw = *reinterpret_cast<const uint2*>(src);
                const std::uint32_t words[2] = {raw.x, raw.y};
                __nv_bfloat162 o4[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto pr = static_cast<__nv_fp8x2_storage_t>((words[i / 2] >> (16 * (i % 2))) & 0xFFFFU);
                    const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pr, __NV_E4M3)));
                    o4[i] = __floats2bfloat162_rn(f.x, f.y);
                }
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o4);
            } else {
                tc_cp_async16(dst, static_cast<const __nv_bfloat16*>(which != 0 ? cache.v : cache.k) + cell * kAttnDim + part * 8);
            }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
        __syncthreads();
        float sacc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int kk = 0; kk < kAttnDim / 16; kk += 2) {
            unsigned a0[4], a1[4], b[4];
            tc_ldsm_x4(a0, qs + (lane % 16) * kTcRow + kk * 16 + (lane / 16) * 8);
            tc_ldsm_x4(a1, qs + (lane % 16) * kTcRow + (kk + 1) * 16 + (lane / 16) * 8);
            tc_ldsm_x4(b, ks + (8 * warp + (lane % 8)) * kTcRow + kk * 16 + (lane / 8) * 8);
            tc_mma(sacc, a0, b[0], b[1]);
            tc_mma(sacc, a1, b[2], b[3]);
        }
        {
            const int key = 8 * warp + 2 * t4;
            ss[g * kTcSRow + key]           = key < nk ? sacc[0] * scale : -INFINITY;
            ss[g * kTcSRow + key + 1]       = key + 1 < nk ? sacc[1] * scale : -INFINITY;
            ss[(g + 8) * kTcSRow + key]     = key < nk ? sacc[2] * scale : -INFINITY;
            ss[(g + 8) * kTcSRow + key + 1] = key + 1 < nk ? sacc[3] * scale : -INFINITY;
        }
        __syncthreads();
        {
            const int h = tid / 8, j = tid % 8;
            const float m_old = mrow[h];
            float sv[4], tmax = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sv[i] = ss[h * kTcSRow + 4 * j + i];
                tmax  = fmaxf(tmax, sv[i]);
            }
            for (int o = 4; o > 0; o >>= 1) { tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffU, tmax, o)); }
            const float m_new = fmaxf(m_old, tmax);
            float psum = 0.0F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p = __expf(sv[i] - m_new);
                psum += p;
                pb[h * kTcPRow + 4 * j + i] = __float2bfloat16(p);
            }
            for (int o = 4; o > 0; o >>= 1) { psum += __shfl_xor_sync(0xffffffffU, psum, o); }
            if (j == 0) {
                const float alpha = __expf(m_old - m_new);
                lrow[h] = lrow[h] * alpha + psum;
                mrow[h] = m_new;
                arow[h] = alpha;
            }
        }
        __syncthreads();
        const float al0 = arow[g], al1 = arow[g + 8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= al0;
            acc[nt][1] *= al0;
            acc[nt][2] *= al1;
            acc[nt][3] *= al1;
        }
#pragma unroll
        for (int kk = 0; kk < kTcKeys / 16; ++kk) {
            unsigned a[4];
            tc_ldsm_x4(a, pb + (lane % 16) * kTcPRow + kk * 16 + (lane / 16) * 8);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                unsigned b[4];
                const int d0 = 64 * warp + 16 * np;
                tc_ldsm_x4_trans(b, vs + (kk * 16 + ((lane / 8) % 2) * 8 + (lane % 8)) * kTcRow + d0 + (lane / 16) * 8);
                tc_mma(acc[2 * np], a, b[0], b[1]);
                tc_mma(acc[2 * np + 1], a, b[2], b[3]);
            }
        }
    }
    const float l0 = lrow[g], l1 = lrow[g + 8];
    const float i0 = l0 > 0.0F ? 1.0F / l0 : 0.0F, i1 = l1 > 0.0F ? 1.0F / l1 : 0.0F;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = 64 * warp + 8 * nt + 2 * t4;
        reinterpret_cast<__nv_bfloat162*>(oc + g * kAttnDim + d)[0] = __floats2bfloat162_rn(acc[nt][0] * i0, acc[nt][1] * i0);
        reinterpret_cast<__nv_bfloat162*>(oc + (g + 8) * kAttnDim + d)[0] =
            __floats2bfloat162_rn(acc[nt][2] * i1, acc[nt][3] * i1);
    }
}

int attend_splits(std::int32_t count) { return count <= 48 ? kMaxSplits : 1; }

std::size_t up256(std::size_t b) { return (b + 255U) & ~std::size_t{255}; }

std::int32_t score_stride(std::int32_t max_keys) { return (std::max(max_keys, 1) + 3) / 4 * 4; }

/// Columns scored per pass: all of a multi-lane round (it is narrow), whole 32s of a one-lane prompt chunk otherwise.
std::int32_t score_chunk(std::int32_t count, std::int32_t batch, std::int32_t max_keys) {
    if (batch > 1) { return count; }
    const auto rows = static_cast<std::int64_t>(kScoreBudget / (static_cast<std::size_t>(max_keys) * sizeof(float)));
    const auto chunk = std::max<std::int64_t>(kQTile, rows / kQTile * kQTile);
    return static_cast<std::int32_t>(std::min<std::int64_t>(count, chunk));
}

} // namespace

void layernorm(const void* x, std::int32_t D, std::int32_t T, const void* w, const void* b, float eps, void* out,
               cudaStream_t stream) {
    if (T <= 0) { return; }
    layernorm_kernel<<<T, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), D, static_cast<const __nv_bfloat16*>(w),
                                            static_cast<const __nv_bfloat16*>(b), eps, static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void head_weights(const void* x, std::int32_t D, std::int32_t T, const void* W, void* out, cudaStream_t stream) {
    if (T <= 0) { return; }
    head_weights_kernel<<<T, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), D,
                                               static_cast<const __nv_bfloat16*>(W), static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void append(const void* k, const void* v, const void* raw_key, const void* key_norm, const void* key_norm_bias,
            float eps, const Columns& columns, const Cache& cache, cudaStream_t stream) {
    if (columns.count <= 0) { return; }
    if (cache.keys == nullptr) { throw std::logic_error("nemochonk dsa: the KV cache has no indexer plane"); }
    append_kernel<<<columns.count, kHeadDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k), static_cast<const __nv_bfloat16*>(v),
        static_cast<const __nv_bfloat16*>(raw_key), static_cast<const __nv_bfloat16*>(key_norm),
        static_cast<const __nv_bfloat16*>(key_norm_bias), eps, columns, cache);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t select_workspace_bytes(std::int32_t count, std::int32_t batch, std::int32_t max_keys) {
    const auto keys = static_cast<std::size_t>(score_stride(max_keys));
    const auto columns = static_cast<std::size_t>(std::max(count, 1));
    return up256(columns * kHeads * kHeadDim) + up256(columns * kHeads * sizeof(float)) +
           up256(static_cast<std::size_t>(score_chunk(std::max(count, 1), batch, score_stride(max_keys))) * keys *
                 sizeof(float));
}

void select(const void* q, const void* w, const Columns& columns, const Cache& cache, std::int32_t max_keys,
            void* workspace, std::size_t workspace_bytes, std::int32_t* indices, std::int32_t* counts,
            cudaStream_t stream) {
    if (columns.count <= 0) { return; }
    if (cache.keys == nullptr) { throw std::logic_error("nemochonk dsa: the KV cache has no indexer plane"); }
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kScoreSmem)));
        return true;
    }();
    (void)configured;
    max_keys = std::max(max_keys, 1);
    const std::int32_t stride = score_stride(max_keys); // score rows 16-byte aligned for the top-k's vector loads
    const std::int32_t chunk  = score_chunk(columns.count, columns.batch, stride);
    if (workspace_bytes < select_workspace_bytes(columns.count, columns.batch, max_keys)) {
        throw std::logic_error("nemochonk dsa: select workspace too small");
    }
    auto* bytes  = static_cast<unsigned char*>(workspace);
    auto* q8     = reinterpret_cast<std::uint8_t*>(bytes);
    bytes += up256(static_cast<std::size_t>(columns.count) * kHeads * kHeadDim);
    auto* wq     = reinterpret_cast<float*>(bytes);
    bytes += up256(static_cast<std::size_t>(columns.count) * kHeads * sizeof(float));
    auto* scores = reinterpret_cast<float*>(bytes);
    quantize_queries_kernel<<<columns.count, kHeads * 32, 0, stream>>>(static_cast<const __nv_bfloat16*>(q),
                                                                        static_cast<const __nv_bfloat16*>(w), columns,
                                                                        q8, wq);
    CUDA_CHECK(cudaGetLastError());
    const int tiles_per_lane = (columns.width + kQTile - 1) / kQTile;
    for (std::int32_t c_begin = 0; c_begin < columns.count; c_begin += chunk) {
        const std::int32_t c_end = std::min(columns.count, c_begin + chunk);
        ScoreTiles st;
        st.c_begin        = c_begin;
        st.c_end          = c_end;
        st.tiles_per_lane = tiles_per_lane;
        st.max_keys       = stride;
        int tiles;
        if (columns.batch > 1) {
            st.base_tile = 0;
            tiles        = tiles_per_lane * columns.batch;
        } else {
            st.base_tile = c_begin / kQTile;
            tiles        = (c_end - c_begin + kQTile - 1) / kQTile;
        }
        const dim3 grid((max_keys + kKTile * kScoreKTiles - 1) / (kKTile * kScoreKTiles), tiles);
        score_kernel<<<grid, 256, kScoreSmem, stream>>>(q8, wq, columns, cache, st, scores);
        CUDA_CHECK(cudaGetLastError());
        topk_kernel<<<c_end - c_begin, kSelectThreads, 0, stream>>>(scores, columns, c_begin, stride, indices, counts);
        CUDA_CHECK(cudaGetLastError());
    }
}

std::size_t attend_workspace_bytes(std::int32_t count) {
    const int splits = attend_splits(count);
    if (splits == 1) { return 0; }
    const auto slots = static_cast<std::size_t>(count) * splits;
    return up256(slots * kQHeads * kAttnDim * sizeof(float)) + up256(slots * kQHeads * 2 * sizeof(float));
}

void attend(const void* q, const std::int32_t* indices, const std::int32_t* counts, const Columns& columns,
            const Cache& cache, float scale, void* workspace, void* out, cudaStream_t stream) {
    if (columns.count <= 0) { return; }
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(attend_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kAttendSmem)));
        return true;
    }();
    (void)configured;
    const int splits = attend_splits(columns.count);
    if (splits == 1 && columns.width >= kTcMinWidth) {
        // prompt-width groups: tensor cores (decode / verify widths keep the CUDA-core kernel below, so speculative
        // rounds attend exactly as plain decode does)
        static const bool tc_configured = [] {
            CUDA_CHECK(cudaFuncSetAttribute(attend_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kTcSmem)));
            return true;
        }();
        (void)tc_configured;
        attend_tc_kernel<<<columns.count, kTcThreads, kTcSmem, stream>>>(
            static_cast<const __nv_bfloat16*>(q), indices, counts, columns, cache, scale, static_cast<__nv_bfloat16*>(out));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    float* partial_o  = nullptr;
    float* partial_ml = nullptr;
    if (splits > 1) {
        const auto slots = static_cast<std::size_t>(columns.count) * splits;
        partial_o  = static_cast<float*>(workspace);
        partial_ml = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) +
                                              up256(slots * kQHeads * kAttnDim * sizeof(float)));
    }
    attend_kernel<<<dim3(splits, columns.count), 256, kAttendSmem, stream>>>(
        static_cast<const __nv_bfloat16*>(q), indices, counts, columns, cache, scale, splits, partial_o, partial_ml,
        static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
    if (splits > 1) {
        combine_kernel<<<columns.count, 256, 0, stream>>>(partial_o, partial_ml, splits, static_cast<__nv_bfloat16*>(out));
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace sinfer::targets::nemochonk::dsa
