// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Paged attention of a step's continuing calls (attention.h). Each thread block takes one call,
// one KV head (its 4 query heads x 8 tokens: 32 query rows) and one split of the call's context,
// in tiles of 64 tokens copied from the pool's blocks to shared memory (e4m3 converted to BF16
// with its scale, exactly), and computes with BF16 tensor-core products accumulated in FP32.
#include "attention.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sinfer::turns {
namespace {

using namespace nvcuda;

constexpr int kHeadDim = 256, kKvHeads = 4, kRows = 32, kSeq = 8, kBlockTokens = 512, kTile = 64;
static_assert(kSeq == kPagedAttentionSeq && kBlockTokens == kPagedAttentionBlockTokens, "attention.h's geometry");
constexpr int kThreads = 256;
constexpr int kLdK = kHeadDim + 8;  // shared-memory row strides, in elements
constexpr int kLdS = kTile + 4;
constexpr int kLdP = kTile + 8;
constexpr int kSmemQ = kRows * kLdK * 2, kSmemKv = kTile * kLdK * 2, kSmemS = kRows * kLdS * 4,
              kSmemP = kRows * kLdP * 2, kSmemStats = 2 * kRows * 4;
constexpr int kSmem = kSmemQ + kSmemKv + kSmemS + kSmemP + kSmemStats;

struct Call {
    int row, past, first, blocks;  // row in q/out, cached tokens before the step, first block in `blocks`, blocks
};

__device__ Call call_of(const PagedAttention& a, int c) {
    const int32_t* m = a.meta + 4 * c;
    return {m[0], m[1], m[2], m[3]};
}

// The split's tokens [begin, end) of a context of `tokens` tokens in `blocks` blocks.
__device__ void split_range(int blocks, int tokens, int splits, int s, int* begin, int* end) {
    const int per = (blocks + splits - 1) / splits;
    *begin = min(tokens, s * per * kBlockTokens);
    *end = min(tokens, (s + 1) * per * kBlockTokens);
}

// The call's 32 query rows of KV head h ([4 heads x 8 tokens, 256], contiguous in q) to shared memory.
__device__ void load_q(const PagedAttention& a, const Call& call, int h, __nv_bfloat16* sq) {
    const uint4* src = reinterpret_cast<const uint4*>(a.q) + (int64_t(call.row) * 16 + h * 4) * kSeq * kHeadDim / 8;
    for (int i = threadIdx.x; i < kRows * kHeadDim / 8; i += kThreads) {
        const int r = i / (kHeadDim / 8), c = i % (kHeadDim / 8);
        *reinterpret_cast<uint4*>(sq + r * kLdK + c * 8) = src[i];
    }
}

// Keys or values of tokens t0 .. t0 + 63 of KV head h to shared memory as BF16; tokens past the
// context's end as zeros.
__device__ void load_tile(const PagedAttention& a, const Call& call, int h, int t0, int tokens, const void* store,
                          const void* scale, __nv_bfloat16* skv) {
    if (!a.fp8) {
        for (int i = threadIdx.x; i < kTile * kHeadDim / 8; i += kThreads) {
            const int u = i / (kHeadDim / 8), c = i % (kHeadDim / 8), pos = t0 + u;
            uint4 x = make_uint4(0, 0, 0, 0);
            if (pos < tokens) {
                const int64_t row = int64_t(a.blocks[call.first + pos / kBlockTokens]) * kBlockTokens + pos % kBlockTokens;
                x = reinterpret_cast<const uint4*>(store)[(h * a.total_rows + row) * (kHeadDim / 8) + c];
            }
            *reinterpret_cast<uint4*>(skv + u * kLdK + c * 8) = x;
        }
        return;
    }
    for (int i = threadIdx.x; i < kTile * kHeadDim / 16; i += kThreads) {
        const int u = i / (kHeadDim / 16), c = i % (kHeadDim / 16), pos = t0 + u;
        __align__(16) __nv_bfloat16 v[16];
        if (pos < tokens) {
            const int64_t row = int64_t(a.blocks[call.first + pos / kBlockTokens]) * kBlockTokens + pos % kBlockTokens;
            const uint4 x = reinterpret_cast<const uint4*>(store)[(h * a.total_rows + row) * (kHeadDim / 16) + c];
            const float s = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scale)[h * a.total_rows + row]);
            const unsigned char* b = reinterpret_cast<const unsigned char*>(&x);
            for (int j = 0; j < 16; ++j) {
                __nv_fp8_e4m3 e;
                e.__x = b[j];
                v[j] = __float2bfloat16_rn(float(e) * s);  // exact: a power-of-two scale
            }
        } else {
            for (int j = 0; j < 16; ++j) v[j] = __float2bfloat16_rn(0.0f);
        }
        uint4* dst = reinterpret_cast<uint4*>(skv + u * kLdK + c * 16);
        dst[0] = reinterpret_cast<const uint4*>(v)[0];
        dst[1] = reinterpret_cast<const uint4*>(v)[1];
    }
}

// Scores of the tile: S [32, 64] fp32 = Q [32, 256] x K^T, each of the 8 warps one 16 x 16 part.
__device__ void tile_scores(const __nv_bfloat16* sq, const __nv_bfloat16* sk, float* ss) {
    const int w = threadIdx.x / 32, m = w / 4, n = w % 4;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = 0; k < kHeadDim / 16; ++k) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, sq + m * 16 * kLdK + k * 16, kLdK);
        wmma::load_matrix_sync(fb, sk + n * 16 * kLdK + k * 16, kLdK);
        wmma::mma_sync(acc, fa, fb, acc);
    }
    wmma::store_matrix_sync(ss + m * 16 * kLdS + n * 16, acc, kLdS, wmma::mem_row_major);
}

// Row r = query head in the group x 8 + token i sees the cached tokens and the step's first i + 1.
__device__ bool visible(const Call& call, int r, int pos) { return pos <= call.past + r % kSeq; }

struct Smem {
    __nv_bfloat16 *q, *kv, *p;
    float *s, *row_max, *row_sum;
};

__device__ Smem smem_of(unsigned char* base) {
    Smem m;
    m.q = reinterpret_cast<__nv_bfloat16*>(base);
    m.kv = reinterpret_cast<__nv_bfloat16*>(base + kSmemQ);
    m.s = reinterpret_cast<float*>(base + kSmemQ + kSmemKv);
    m.p = reinterpret_cast<__nv_bfloat16*>(base + kSmemQ + kSmemKv + kSmemS);
    m.row_max = reinterpret_cast<float*>(base + kSmemQ + kSmemKv + kSmemS + kSmemP);
    m.row_sum = m.row_max + kRows;
    return m;
}

// Pass 1: each split's largest visible score per row and the sum of exp(score - largest).
__global__ void __launch_bounds__(kThreads) split_max(PagedAttention a) {
    extern __shared__ __align__(128) unsigned char smem[];
    const Smem sm = smem_of(smem);
    const int s = blockIdx.x, h = blockIdx.y, c = blockIdx.z;
    const Call call = call_of(a, c);
    const int tokens = call.past + kSeq;
    int begin, end;
    split_range(call.blocks, tokens, a.splits, s, &begin, &end);
    const int r = threadIdx.x / 8, g = threadIdx.x % 8;  // 8 threads a row, 8 columns each
    float m = -INFINITY, l = 0.0f;
    if (begin < end) load_q(a, call, h, sm.q);
    for (int t0 = begin; t0 < end; t0 += kTile) {
        __syncthreads();
        load_tile(a, call, h, t0, tokens, a.k, a.k_scale, sm.kv);
        __syncthreads();
        tile_scores(sm.q, sm.kv, sm.s);
        __syncthreads();
        float tile_max = -INFINITY;
        for (int j = g * 8; j < g * 8 + 8; ++j)
            if (t0 + j < tokens && visible(call, r, t0 + j)) tile_max = fmaxf(tile_max, sm.s[r * kLdS + j]);
        for (int o = 4; o > 0; o /= 2) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, o, 8));
        const float next = fmaxf(m, tile_max);
        float sum = 0.0f;  // nothing visible (next is -inf): 0, and the shuffles below run on every lane
        for (int j = g * 8; j < g * 8 + 8; ++j)
            if (t0 + j < tokens && visible(call, r, t0 + j)) sum += expf(sm.s[r * kLdS + j] - next);
        for (int o = 4; o > 0; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o, 8);
        l = (m == -INFINITY ? 0.0f : l * expf(m - next)) + sum;
        m = next;
    }
    if (g == 0) {
        float* out = a.partial_max + ((int64_t(c) * kKvHeads + h) * a.splits + s) * 2 * kRows;
        out[r] = m;
        out[kRows + r] = l;
    }
}

// Pass 2: the split's scores again, their softmax over the whole context rounded to BF16, times
// the values, accumulated in FP32 per split.
__global__ void __launch_bounds__(kThreads) split_values(PagedAttention a) {
    extern __shared__ __align__(128) unsigned char smem[];
    const Smem sm = smem_of(smem);
    const int s = blockIdx.x, h = blockIdx.y, c = blockIdx.z;
    const Call call = call_of(a, c);
    const int tokens = call.past + kSeq;
    int begin, end;
    split_range(call.blocks, tokens, a.splits, s, &begin, &end);
    const int w = threadIdx.x / 32, r = threadIdx.x / 8, g = threadIdx.x % 8;
    if (threadIdx.x < kRows) {
        const float* p = a.partial_max + (int64_t(c) * kKvHeads + h) * a.splits * 2 * kRows;
        float m = -INFINITY, l = 0.0f;
        for (int j = 0; j < a.splits; ++j) m = fmaxf(m, p[j * 2 * kRows + threadIdx.x]);
        for (int j = 0; j < a.splits; ++j) {
            const float mj = p[j * 2 * kRows + threadIdx.x];
            if (mj != -INFINITY) l += p[j * 2 * kRows + kRows + threadIdx.x] * expf(mj - m);
        }
        sm.row_max[threadIdx.x] = m;
        sm.row_sum[threadIdx.x] = l;
    }
    // Warp w: rows 16 (w % 2) .. + 15 of the output, columns 64 (w / 2) .. + 63: 4 fragments.
    const int m16 = w % 2, n64 = w / 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
    for (auto& f : acc) wmma::fill_fragment(f, 0.0f);
    if (begin < end) load_q(a, call, h, sm.q);
    for (int t0 = begin; t0 < end; t0 += kTile) {
        __syncthreads();
        load_tile(a, call, h, t0, tokens, a.k, a.k_scale, sm.kv);
        __syncthreads();
        tile_scores(sm.q, sm.kv, sm.s);
        __syncthreads();
        const float row_max = sm.row_max[r], row_sum = sm.row_sum[r];
        for (int j = g * 8; j < g * 8 + 8; ++j) {
            const bool seen = t0 + j < tokens && visible(call, r, t0 + j);
            const float p = seen ? expf(sm.s[r * kLdS + j] - row_max) / row_sum : 0.0f;
            sm.p[r * kLdP + j] = __float2bfloat16_rn(p);
        }
        load_tile(a, call, h, t0, tokens, a.v, a.v_scale, sm.kv);
        __syncthreads();
        for (int k = 0; k < kTile / 16; ++k) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, sm.p + m16 * 16 * kLdP + k * 16, kLdP);
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, sm.kv + k * 16 * kLdK + (n64 * 4 + j) * 16, kLdK);
                wmma::mma_sync(acc[j], fa, fb, acc[j]);
            }
        }
    }
    float* out = a.partial_out + ((int64_t(c) * kKvHeads + h) * a.splits + s) * kRows * kHeadDim;
    for (int j = 0; j < 4; ++j)
        wmma::store_matrix_sync(out + m16 * 16 * kHeadDim + (n64 * 4 + j) * 16, acc[j], kHeadDim, wmma::mem_row_major);
}

// Pass 3: the splits added in order, to BF16, into the call's rows of the output.
__global__ void __launch_bounds__(kThreads) add_splits(PagedAttention a) {
    const int h = blockIdx.y, c = blockIdx.z;
    const Call call = call_of(a, c);
    const float* in = a.partial_out + (int64_t(c) * kKvHeads + h) * a.splits * kRows * kHeadDim;
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(a.out) + (int64_t(call.row) * 16 * kSeq + h * kRows) * kHeadDim;
    for (int e = blockIdx.x * kThreads + threadIdx.x; e < kRows * kHeadDim; e += gridDim.x * kThreads) {
        float sum = 0.0f;
        for (int j = 0; j < a.splits; ++j) sum += in[int64_t(j) * kRows * kHeadDim + e];
        out[e] = __float2bfloat16_rn(sum);
    }
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("turns: paged attention ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

int paged_attention_splits(int calls, int max_blocks, int sms) {
    const int target = 2 * std::max(1, sms);
    const int per = std::max(1, calls * kKvHeads);
    const int blocks = std::max(1, max_blocks);
    const int splits = std::clamp((target + per - 1) / per, 1, blocks);
    // No empty split: as many as the longest context fills at its blocks per split.
    const int blocks_per_split = (blocks + splits - 1) / splits;
    return (blocks + blocks_per_split - 1) / blocks_per_split;
}

int64_t paged_attention_partials(int calls, int sms) { return 2 * int64_t(std::max(1, sms)) + int64_t(kKvHeads) * calls; }

int paged_attention_sms() {
    static const int sms = [] {
        int device = 0, count = 0;
        check(cudaGetDevice(&device), "device");
        check(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device), "multiprocessor count");
        return count;
    }();
    return sms;
}

bool paged_attention_supported() {
    static const bool supported = [] {
        cudaFuncAttributes attr;
        const bool ok = cudaFuncGetAttributes(&attr, split_max) == cudaSuccess;
        (void)cudaGetLastError();  // no kernel image for this device: not an error of a later call
        return ok;
    }();
    return supported;
}

void paged_attention(const PagedAttention& a, void* stream) {
    if (a.calls <= 0) return;
    static const bool configured = [] {
        check(cudaFuncSetAttribute(split_max, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem), "shared memory");
        check(cudaFuncSetAttribute(split_values, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem), "shared memory");
        return true;
    }();
    (void)configured;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid(a.splits, kKvHeads, a.calls);
    split_max<<<grid, kThreads, kSmem, st>>>(a);
    check(cudaGetLastError(), "launch");
    split_values<<<grid, kThreads, kSmem, st>>>(a);
    check(cudaGetLastError(), "launch");
    add_splits<<<dim3(4, kKvHeads, a.calls), kThreads, 0, st>>>(a);
    check(cudaGetLastError(), "launch");
}

}  // namespace sinfer::turns
