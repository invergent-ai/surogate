// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4's QSA block selection for training (runtime/ops/qwen4_qsa.cpp). The serving engine attends, on its full-
// attention layers, only to the blocks of 4 cached tokens its indexer selects once a query sees more than
// budget + block - 1 tokens. The trainer reproduces that selection from the same inputs with the engine's own
// arithmetic (serve ops/qsa_indexer/qsa_indexer.cu, ops/kernel/rmsnorm.cuh d128 kernel, ops/kernel/rope.cuh generic
// kernel), operation for operation and with the same compiler flags, so a block the engine selects is the block the
// trainer attends to:
//   block key  = bf16(rope(rmsnorm(mean of the block's 4 raw keys) * gain)) at the block's first position
//                (float powf / sincosf angles, the engine's fold kernel);
//   query      = bf16(rope(bf16(rmsnorm(q) * gain))) per head (d128 rmsnorm; double-precision angles, explicitly
//                rounded rotation, the engine's generic rope kernel);
//   score      = sum over heads of relu(query . block key), FP32 in the engine's 8-lane order;
//   selection  = the `budget` highest-scoring complete blocks (ties: lowest block first) and the open tail block;
//                every block when the complete blocks fit the budget.
// The rest of this file is bookkeeping for the attention kernels (tile unions, key-tile row lists). It counts in mask
// bits, whatever a bit covers, and so also serves NemoChonk-Nano's DSA selection (one position per bit,
// kernels/nemochonk_dsa.cu).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "utilities/utils.h"

namespace {

constexpr int kHeadDim = 128;  // the indexer width
constexpr int kBlock = 4;      // cells per block
constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xFFFFFFFFU;
constexpr int kPerLane = kHeadDim / kWarp;  // 4 values of the head per lane
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * kWarp;
// Score scratch bound, as the engine's: the rows are scored in tiles so the scratch does not grow with the rows.
constexpr std::int64_t kSelectScratchBytes = 16LL << 20;

// Scoring geometry (the engine's qsa_score_kernel).
constexpr int kScoreThreads = 128;
constexpr int kScoreLanes = 8;
constexpr int kScoreGroups = kWarp / kScoreLanes;
constexpr int kScoreDims = kHeadDim / kScoreLanes;
constexpr int kScoreUnroll = 4;
constexpr int kWarpBlocks = kScoreGroups * kScoreUnroll;  // 16
constexpr int kScoreStep = kScoreThreads / kWarp * kWarpBlocks;
constexpr int kMinScoreSpan = 4 * kScoreStep;

// The cut (the engine's qsa_cut_kernel).
constexpr int kCutThreads = 512;
constexpr int kCutWarps = kCutThreads / kWarp;
constexpr int kCutUnroll = 8;
constexpr int kRadixBits = 8;
constexpr int kRadixBins = 1 << kRadixBits;
constexpr int kLaneBins = kRadixBins / kWarp;

template <int Width = kWarp>
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(kFullMask, x, offset, Width);
    return x;
}

template <int Width = kWarp>
__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x += __shfl_down_sync(kFullMask, x, offset, Width);
    return x;
}

// RoPE position of `token` on `axis` (axis-major planes `axis_stride` apart; one plane = every axis).
__device__ __forceinline__ int rope_position(const Qwen4QsaRope& rope, int token, int axis) {
    return rope.positions[(rope.axes == 3 ? static_cast<std::int64_t>(axis) * rope.axis_stride : 0) + token];
}

// The engine's fold-kernel angle: float powf for the frequency, sincosf for the rotation.
__device__ __forceinline__ void rope_sincos(float position, int pair, int rotary_dim, float theta, float* sine,
                                            float* cosine) {
    const float frequency = powf(theta, -2.0F * static_cast<float>(pair) / static_cast<float>(rotary_dim));
    sincosf(position * frequency, sine, cosine);
}

// One warp per block of the window: mean of its 4 raw keys, RMSNorm with the folded gain, split-half rope at the
// block's first position, BF16. The arithmetic of the engine's qsa_append_fold_kernel line for line (its partner
// shuffle and contraction-sensitive expressions included).
__global__ void qsa_fold_kernel(__nv_bfloat16* __restrict__ block_keys,
                                const __nv_bfloat16* __restrict__ raw,
                                int blocks,
                                const float* __restrict__ key_norm,
                                float eps,
                                Qwen4QsaRope rope) {
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int block = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (block >= blocks) return;
    const int d0 = lane * kPerLane;
    const int first = block * kBlock;
    float value[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { value[i] = 0.0F; }
    for (int c = 0; c < kBlock; ++c) {
        const __nv_bfloat16* cell = raw + static_cast<std::int64_t>(first + c) * kHeadDim + d0;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) { value[i] += __bfloat162float(cell[i]); }
    }
    float square = 0.0F;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        value[i] /= static_cast<float>(kBlock);
        square += value[i] * value[i];
    }
    square = warp_reduce_sum(square);
    square = __shfl_sync(0xFFFFFFFFU, square, 0);
    const float scale = rsqrtf(square / static_cast<float>(kHeadDim) + eps);
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { value[i] *= scale * key_norm[d0 + i]; }

    const int rotary_dim = rope.rotary_dim;
    const int half = rotary_dim / 2;
    float partner[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int d = d0 + i;
        const int mate = d < half ? d + half : d - half;
        float mate_value = 0.0F;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const float candidate = __shfl_sync(0xFFFFFFFFU, value[j], mate / kPerLane);
            if (mate % kPerLane == j) { mate_value = candidate; }
        }
        partner[i] = mate_value;
    }
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int d = d0 + i;
        if (d >= rotary_dim) { continue; }
        const int pair = d < half ? d : d - half;
        float sin_a, cos_a;
        const int axis = pair % 3 == 1 && pair < 3 * rope.height_pairs ? 1 :
                         pair % 3 == 2 && pair < 3 * rope.width_pairs ? 2 : 0;
        rope_sincos(static_cast<float>(rope_position(rope, first, axis)), pair, rotary_dim, rope.theta, &sin_a,
                    &cos_a);
        value[i] = d < half ? value[i] * cos_a - partner[i] * sin_a
                            : value[i] * cos_a + partner[i] * sin_a;
    }
    __nv_bfloat16* dst = block_keys + static_cast<std::int64_t>(block) * kHeadDim + d0;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { dst[i] = __float2bfloat16(value[i]); }
}

// Per-head query RMSNorm: the engine's rmsnorm_d128_bf16x2_kernel (Plain epilogue, FP32 gain pairs). One warp per
// 128-wide row, four rows per CTA.
__global__ void __launch_bounds__(128) qsa_query_norm_kernel(__nv_bfloat162* __restrict__ out,
                                                             const __nv_bfloat162* __restrict__ x,
                                                             const float2* __restrict__ weight,
                                                             std::int64_t rows,
                                                             float eps) {
    constexpr int kWarpsPerBlock = 128 / kWarp;
    constexpr int kPairsPerRow = 64;
    const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0 = lane;
    const int pair1 = lane + kWarp;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 w0 = weight[pair0];
    const float2 w1 = weight[pair1];
    const float2 x0 = __bfloat1622float2(value0);
    const float2 x1 = __bfloat1622float2(value1);
    float sum = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    sum = warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum * (1.0f / 128.0f) + eps) : 0.0f;
    inv = __shfl_sync(kFullMask, inv, 0);
    const auto epilogue = [](float v, float scale, float w) {
        float value = v * scale * w;
        return value;
    };
    out[row_base + pair0] = __floats2bfloat162_rn(epilogue(x0.x, inv, w0.x), epilogue(x0.y, inv, w0.y));
    out[row_base + pair1] = __floats2bfloat162_rn(epilogue(x1.x, inv, w1.x), epilogue(x1.y, inv, w1.y));
}

// Split-half rope of the queries, in place: the engine's generic rope kernel (double-precision angle, float
// coefficients, rotation rounded as spelled out). One CTA per token, one thread per (head, pair).
__global__ void qsa_query_rope_kernel(__nv_bfloat16* __restrict__ q, int tokens, int heads, Qwen4QsaRope rope) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) return;
    const int half = rope.rotary_dim / 2;
    extern __shared__ float coefficients[];  // [half] cos, then [half] sin
    for (int pair = static_cast<int>(threadIdx.x); pair < half; pair += static_cast<int>(blockDim.x)) {
        int axis = 0;
        if (rope.axes == 3) {
            axis = pair % 3 == 1 && pair / 3 < rope.height_pairs ? 1
                 : pair % 3 == 2 && pair / 3 < rope.width_pairs ? 2 : 0;
        }
        const double power = -2.0 * pair / rope.rotary_dim;
        const double frequency = pow(static_cast<double>(rope.theta), power);
        const double angle = static_cast<double>(rope_position(rope, token, axis)) * frequency * 1.0F;
        double sine, cosine;
        sincos(angle, &sine, &cosine);
        coefficients[pair] = static_cast<float>(cosine);
        coefficients[half + pair] = static_cast<float>(sine);
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < heads * half; i += static_cast<int>(blockDim.x)) {
        const int head = i / half;
        const int pair = i % half;
        __nv_bfloat16* row = q + (static_cast<std::int64_t>(token) * heads + head) * kHeadDim;
        const float first = __bfloat162float(row[pair]);
        const float second = __bfloat162float(row[pair + half]);
        const float c = coefficients[pair];
        const float s = coefficients[half + pair];
        row[pair] = __float2bfloat16_rn(__fmaf_rn(first, c, -__fmul_rn(second, s)));
        row[pair + half] = __float2bfloat16_rn(__fmaf_rn(second, c, __fmul_rn(first, s)));
    }
}

// The engine's qsa_score_kernel over contiguous block keys: lane `member` of an 8-lane group holds dims
// [8m, 8m+8) and [64+8m, 64+8m+8) of every head; the dot is accumulated over those 16 values, reduced across the 8
// lanes, rectified per head and summed over the heads in head order.
template <int Heads>
__global__ void __launch_bounds__(kScoreThreads) qsa_score_kernel(const __nv_bfloat16* __restrict__ q,
                                                                  int first_position,
                                                                  int row_offset,
                                                                  const __nv_bfloat16* __restrict__ keys,
                                                                  int budget_blocks,
                                                                  int span,
                                                                  float* __restrict__ scores,
                                                                  int score_stride) {
    const int row = static_cast<int>(blockIdx.y);
    const int scored = (first_position + row_offset + row + 1) / kBlock;
    const int begin = static_cast<int>(blockIdx.x) * span;
    if (scored <= budget_blocks || begin >= scored) { return; }
    const int end = min(begin + span, scored);
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const int group = lane / kScoreLanes;
    const int member = lane % kScoreLanes;

    float qv[Heads][kScoreDims];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const __nv_bfloat16* src = q + (static_cast<std::int64_t>(row) * Heads + h) * kHeadDim + member * 8;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 packed = *reinterpret_cast<const uint4*>(src + half * (kHeadDim / 2));
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 v = __bfloat1622float2(pairs[i]);
                qv[h][half * 8 + 2 * i] = v.x;
                qv[h][half * 8 + 2 * i + 1] = v.y;
            }
        }
    }

    float* row_scores = scores + static_cast<std::int64_t>(row) * score_stride;
    for (int first = begin + warp * kWarpBlocks; first < end; first += kScoreStep) {
        const __nv_bfloat16* page = keys + static_cast<std::int64_t>(first) * kHeadDim + member * 8;
        uint4 key_words[kScoreUnroll][2];
#pragma unroll
        for (int u = 0; u < kScoreUnroll; ++u) {
            const int slot = u * kScoreGroups + group;
            const __nv_bfloat16* key = page + slot * kHeadDim;
            if (first + slot < end) {
                key_words[u][0] = *reinterpret_cast<const uint4*>(key);
                key_words[u][1] = *reinterpret_cast<const uint4*>(key + kHeadDim / 2);
            } else {
                key_words[u][0] = key_words[u][1] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
#pragma unroll
        for (int u = 0; u < kScoreUnroll; ++u) {
            float kv[kScoreDims];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&key_words[u][half]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 v = __bfloat1622float2(pairs[i]);
                    kv[half * 8 + 2 * i] = v.x;
                    kv[half * 8 + 2 * i + 1] = v.y;
                }
            }
            float total = 0.0F;
#pragma unroll
            for (int h = 0; h < Heads; ++h) {
                float dot = 0.0F;
#pragma unroll
                for (int i = 0; i < kScoreDims; ++i) { dot += qv[h][i] * kv[i]; }
                dot = warp_sum<kScoreLanes>(dot);
                total += fmaxf(dot, 0.0F);
            }
            const int block = first + u * kScoreGroups + group;
            if (member == 0 && block < end) { row_scores[block] = total; }
        }
    }
}

// The engine's qsa_cut_kernel: one CTA per query row; four 8-bit radix passes find the budget-th largest score
// exactly (the scores are non-negative, so their bits order like the floats); blocks above it are in, blocks equal
// to it fill the rest of the budget in block order; the open tail block is always in; every complete block is in
// when they fit the budget.
__global__ void __launch_bounds__(kCutThreads) qsa_cut_kernel(int first_position,
                                                              int row_offset,
                                                              std::uint32_t* __restrict__ mask,
                                                              int mask_stride,
                                                              int words,
                                                              int budget_blocks,
                                                              const float* __restrict__ scores,
                                                              int score_stride) {
    const int row = static_cast<int>(blockIdx.x);
    const int visible = first_position + row_offset + row + 1;
    const int scored = visible / kBlock;
    const int touched = (visible + kBlock - 1) / kBlock;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    const bool covered = scored <= budget_blocks;
    std::uint32_t* row_mask = mask + static_cast<std::int64_t>(row) * mask_stride;
    const auto* bits = reinterpret_cast<const unsigned*>(scores + static_cast<std::int64_t>(row) * score_stride);

    __shared__ unsigned histogram[kCutWarps][kRadixBins];
    __shared__ unsigned cut_prefix;
    __shared__ unsigned cut_rank;
    __shared__ int warp_ties[kCutWarps];

    unsigned threshold = 0U;
    unsigned ties_in = 0U;
    if (!covered) {
        unsigned prefix = 0U, decided = 0U, rank = static_cast<unsigned>(budget_blocks);
        for (int shift = 32 - kRadixBits; shift >= 0; shift -= kRadixBits) {
            for (int i = tid; i < kCutWarps * kRadixBins; i += kCutThreads) {
                histogram[i / kRadixBins][i % kRadixBins] = 0U;
            }
            __syncthreads();
            for (int base = 0; base < scored; base += kCutThreads * kCutUnroll) {
                unsigned value[kCutUnroll];
#pragma unroll
                for (int u = 0; u < kCutUnroll; ++u) {
                    const int b = base + u * kCutThreads + tid;
                    value[u] = b < scored ? bits[b] : 0U;
                }
#pragma unroll
                for (int u = 0; u < kCutUnroll; ++u) {
                    const int b = base + u * kCutThreads + tid;
                    const bool counted = b < scored && (value[u] & decided) == prefix;
                    const unsigned digit = counted ? (value[u] >> shift) & (kRadixBins - 1) : kRadixBins;
                    const unsigned peers = __match_any_sync(kFullMask, digit);
                    if (counted && lane == __ffs(peers) - 1) {
                        atomicAdd(&histogram[warp][digit], static_cast<unsigned>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            for (int bin = tid; bin < kRadixBins; bin += kCutThreads) {
                unsigned total = 0U;
#pragma unroll
                for (int w = 0; w < kCutWarps; ++w) { total += histogram[w][bin]; }
                histogram[0][bin] = total;
            }
            __syncthreads();
            if (warp == 0) {
                unsigned count[kLaneBins];
                unsigned sum = 0U;
#pragma unroll
                for (int i = 0; i < kLaneBins; ++i) {
                    count[i] = histogram[0][kRadixBins - 1 - lane * kLaneBins - i];
                    sum += count[i];
                }
                unsigned running = sum;
#pragma unroll
                for (int offset = 1; offset < kWarp; offset <<= 1) {
                    const unsigned other = __shfl_up_sync(kFullMask, running, offset);
                    if (lane >= offset) { running += other; }
                }
                const unsigned crossing = __ballot_sync(kFullMask, running >= rank);
                if (lane == __ffs(crossing) - 1) {
                    unsigned above = running - sum;
#pragma unroll
                    for (int i = 0; i < kLaneBins; ++i) {
                        if (above + count[i] >= rank) {
                            const unsigned bin = kRadixBins - 1 - lane * kLaneBins - i;
                            cut_prefix = prefix | (bin << shift);
                            cut_rank = rank - above;
                            break;
                        }
                        above += count[i];
                    }
                }
            }
            __syncthreads();
            prefix = cut_prefix;
            rank = cut_rank;
            decided |= static_cast<unsigned>(kRadixBins - 1) << shift;
        }
        threshold = prefix;
        ties_in = rank;
    }

    const int per_warp = (words + kCutWarps - 1) / kCutWarps;
    const int w_begin = min(words, warp * per_warp);
    const int w_end = min(words, w_begin + per_warp);
    const auto score_of = [&](int w) {
        const int b = w * kWarp + lane;
        return w < w_end && b < scored && !covered ? bits[b] : 0U;
    };
    unsigned tie_rank = 0U;
    if (!covered) {
        unsigned ties = 0U;
        for (int w0 = w_begin; w0 < w_end; w0 += kCutUnroll) {
            unsigned value[kCutUnroll];
#pragma unroll
            for (int u = 0; u < kCutUnroll; ++u) { value[u] = score_of(w0 + u); }
#pragma unroll
            for (int u = 0; u < kCutUnroll; ++u) {
                const int b = (w0 + u) * kWarp + lane;
                ties += __popc(__ballot_sync(kFullMask, w0 + u < w_end && b < scored && value[u] == threshold));
            }
        }
        if (lane == 0) { warp_ties[warp] = static_cast<int>(ties); }
        __syncthreads();
        for (int w = 0; w < warp; ++w) { tie_rank += static_cast<unsigned>(warp_ties[w]); }
    }
    for (int w0 = w_begin; w0 < w_end; w0 += kCutUnroll) {
        unsigned value[kCutUnroll];
#pragma unroll
        for (int u = 0; u < kCutUnroll; ++u) { value[u] = score_of(w0 + u); }
#pragma unroll
        for (int u = 0; u < kCutUnroll; ++u) {
            const int w = w0 + u;
            if (w >= w_end) { break; }
            const int b = w * kWarp + lane;
            const bool complete = b < scored;
            unsigned word = __ballot_sync(kFullMask, complete && (covered || value[u] > threshold)) |
                            __ballot_sync(kFullMask, !complete && b < touched);
            unsigned tied = __ballot_sync(kFullMask, complete && !covered && value[u] == threshold);
            const unsigned count = static_cast<unsigned>(__popc(tied));
            const unsigned quota = ties_in > tie_rank ? ties_in - tie_rank : 0U;
            if (quota >= count) {
                word |= tied;
            } else {
                for (unsigned i = 0; i < quota; ++i) {
                    word |= tied & (0U - tied);
                    tied &= tied - 1U;
                }
            }
            tie_rank += count;
            if (lane == 0) { row_mask[w] = word; }
        }
    }
}

int multiprocessors() {
    int device = 0, sms = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        return 1;
    }
    return std::max(sms, 1);
}

int score_span(int rows, std::int64_t blocks) {
    const std::int64_t wanted = std::max<std::int64_t>(1, (2 * multiprocessors() + rows - 1) / rows);
    const std::int64_t most = std::max<std::int64_t>(1, (blocks + kMinScoreSpan - 1) / kMinScoreSpan);
    const std::int64_t splits = std::min(wanted, most);
    const std::int64_t span = (blocks + splits - 1) / splits;
    return static_cast<int>((span + kScoreStep - 1) / kScoreStep * kScoreStep);
}

int select_row_tile(int rows, int keys) {
    const std::int64_t blocks = (keys + kBlock - 1) / kBlock;
    if (blocks <= 0) return rows > 0 ? rows : 1;
    const std::int64_t tile = kSelectScratchBytes / (blocks * static_cast<std::int64_t>(sizeof(float)));
    return static_cast<int>(std::max<std::int64_t>(1, std::min<std::int64_t>(tile, rows)));
}

// For each tile of `tile_rows` consecutive mask rows, the blocks any of its rows selected, ascending (the engine's
// qsa_tile_union_kernel with a row stride and a tile height).
constexpr int kUnionThreads = 256;

__global__ void __launch_bounds__(kUnionThreads) qsa_tile_union_kernel(const std::uint32_t* __restrict__ mask,
                                                                       int mask_stride,
                                                                       int words,
                                                                       int rows,
                                                                       int tile_rows,
                                                                       int* __restrict__ lists,
                                                                       int list_stride,
                                                                       int* __restrict__ counts) {
    extern __shared__ std::uint32_t union_words[];
    __shared__ int warp_counts[kUnionThreads / kWarp];
    const int tile = static_cast<int>(blockIdx.x);
    const int first = tile * tile_rows;
    const int last = min(first + tile_rows, rows);
    const int tid = static_cast<int>(threadIdx.x);
    for (int w = tid; w < words; w += kUnionThreads) {
        std::uint32_t bits = 0U;
        for (int row = first; row < last; ++row) bits |= mask[static_cast<std::int64_t>(row) * mask_stride + w];
        union_words[w] = bits;
    }
    __syncthreads();
    const int per = (words + kUnionThreads - 1) / kUnionThreads;
    const int w_begin = min(tid * per, words);
    const int w_end = min(w_begin + per, words);
    int count = 0;
    for (int w = w_begin; w < w_end; ++w) count += __popc(union_words[w]);
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    int inclusive = count;
#pragma unroll
    for (int offset = 1; offset < kWarp; offset <<= 1) {
        const int below = __shfl_up_sync(kFullMask, inclusive, offset);
        if (lane >= offset) inclusive += below;
    }
    if (lane == kWarp - 1) warp_counts[warp] = inclusive;
    __syncthreads();
    int slot = inclusive - count, total = 0;
    for (int w = 0; w < kUnionThreads / kWarp; ++w) {
        if (w < warp) slot += warp_counts[w];
        total += warp_counts[w];
    }
    int* list = lists + static_cast<std::int64_t>(tile) * list_stride;
    for (int w = w_begin; w < w_end; ++w) {
        for (std::uint32_t bits = union_words[w]; bits != 0U; bits &= bits - 1U) {
            const int at = slot++;
            if (at < list_stride) list[at] = w * kWarp + __ffs(static_cast<int>(bits)) - 1;
        }
    }
    if (tid == 0) counts[tile] = total;
}

// Key tiles of `tile_blocks` consecutive blocks (tile_blocks divides 32): per tile, how many mask rows select any of
// its blocks (pass 0), then those rows in ascending order (pass 1, after the offsets are known). One thread per tile.
__global__ void qsa_key_tile_rows_kernel(const std::uint32_t* __restrict__ mask,
                                         int mask_stride,
                                         int rows,
                                         int key_tiles,
                                         int tile_blocks,
                                         int* __restrict__ counts,
                                         const int* __restrict__ offsets,
                                         int* __restrict__ row_lists) {
    const int tile = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (tile >= key_tiles) return;
    const int first_block = tile * tile_blocks;
    const int word = first_block / kWarp;
    const int shift = first_block % kWarp;
    const std::uint32_t field = (tile_blocks >= kWarp ? 0xFFFFFFFFU : ((1U << tile_blocks) - 1U)) << shift;
    if (offsets == nullptr) {
        int n = 0;
        for (int r = 0; r < rows; ++r) n += (mask[static_cast<std::int64_t>(r) * mask_stride + word] & field) != 0U;
        counts[tile] = n;
        return;
    }
    int at = offsets[tile];
    for (int r = 0; r < rows; ++r) {
        if ((mask[static_cast<std::int64_t>(r) * mask_stride + word] & field) != 0U) row_lists[at++] = r;
    }
}

// Exclusive scan of `n` counts in one CTA (n is at most a few tens of thousands).
constexpr int kScanThreads = 1024;
__global__ void __launch_bounds__(kScanThreads) qsa_exclusive_scan_kernel(const int* __restrict__ counts,
                                                                          int* __restrict__ offsets,
                                                                          int n) {
    __shared__ int partial[kScanThreads];
    const int tid = static_cast<int>(threadIdx.x);
    const int per = (n + kScanThreads - 1) / kScanThreads;
    const int begin = min(tid * per, n), end = min(begin + per, n);
    int sum = 0;
    for (int i = begin; i < end; ++i) sum += counts[i];
    partial[tid] = sum;
    __syncthreads();
    for (int offset = 1; offset < kScanThreads; offset <<= 1) {
        const int other = tid >= offset ? partial[tid - offset] : 0;
        __syncthreads();
        partial[tid] += other;
        __syncthreads();
    }
    int running = partial[tid] - sum;
    for (int i = begin; i < end; ++i) {
        offsets[i] = running;
        running += counts[i];
    }
    if (tid == kScanThreads - 1) offsets[n] = partial[tid];
}

// One warp per row: the row's set bits, ascending, then -1 to the list's width.
__global__ void qsa_mask_to_lists_kernel(int* __restrict__ lists, int width, const std::uint32_t* __restrict__ mask,
                                         int mask_stride, int words, int rows) {
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int row = static_cast<int>(blockIdx.x) * (blockDim.x / kWarp) + warp;
    if (row >= rows) return;
    const std::uint32_t* row_mask = mask + static_cast<std::int64_t>(row) * mask_stride;
    int* list = lists + static_cast<std::int64_t>(row) * width;
    int filled = 0;
    for (int base = 0; base < words; base += kWarp) {
        const int w = base + lane;
        const std::uint32_t bits = w < words ? row_mask[w] : 0U;
        const int count = __popc(bits);
        int inclusive = count;
#pragma unroll
        for (int offset = 1; offset < kWarp; offset <<= 1) {
            const int below = __shfl_up_sync(kFullMask, inclusive, offset);
            if (lane >= offset) inclusive += below;
        }
        int at = filled + inclusive - count;
        for (std::uint32_t b = bits; b != 0U; b &= b - 1U) {
            if (at < width) list[at] = w * kWarp + __ffs(static_cast<int>(b)) - 1;
            ++at;
        }
        filled += __shfl_sync(kFullMask, inclusive, kWarp - 1);
    }
    for (int i = filled + lane; i < width; i += kWarp) list[i] = -1;
}

// One warp per row: the bitmask of a row's block list (entries < 0 end it).
__global__ void qsa_lists_to_mask_kernel(std::uint32_t* __restrict__ mask, int mask_stride, int words,
                                         const int* __restrict__ lists, int width, int rows) {
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int row = static_cast<int>(blockIdx.x) * (blockDim.x / kWarp) + warp;
    if (row >= rows) return;
    std::uint32_t* row_mask = mask + static_cast<std::int64_t>(row) * mask_stride;
    for (int w = lane; w < words; w += kWarp) row_mask[w] = 0U;
    __syncwarp();
    const int* list = lists + static_cast<std::int64_t>(row) * width;
    for (int i = lane; i < width; i += kWarp) {
        const int b = list[i];
        if (b >= 0 && b / kWarp < words) atomicOr(&row_mask[b / kWarp], 1U << (b % kWarp));
    }
}

__global__ void qsa_unit_offset_gain_kernel(float* __restrict__ out, const __nv_bfloat16* __restrict__ w, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i < n) out[i] = __bfloat162float(w[i]) + 1.0F;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(std::string("qwen4_qsa: ") + message);
}

}  // namespace

void qwen4_qsa_mask_to_lists(int* lists, int width, const std::uint32_t* mask, int mask_stride, int words, int rows,
                             cudaStream_t stream) {
    if (rows == 0) return;
    qsa_mask_to_lists_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(lists, width, mask, mask_stride, words, rows);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_qsa_lists_to_mask(std::uint32_t* mask, int mask_stride, int words, const int* lists, int width, int rows,
                             cudaStream_t stream) {
    if (rows == 0) return;
    qsa_lists_to_mask_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(mask, mask_stride, words, lists, width, rows);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_qsa_unit_offset_gain(float* gain, const nv_bfloat16* zero_centred, int n, cudaStream_t stream) {
    if (n <= 0) return;
    qsa_unit_offset_gain_kernel<<<(n + 127) / 128, 128, 0, stream>>>(gain, zero_centred, n);
    CUDA_CHECK(cudaGetLastError());
}

int sparse_attention_mask_words(int keys, int block) {
    require(block > 0, "the mask's block must be positive");
    const int blocks = (keys + block - 1) / block;
    return (blocks + kWarp - 1) / kWarp;
}

int qwen4_qsa_mask_words(int keys) { return sparse_attention_mask_words(keys, kBlock); }

std::size_t qwen4_qsa_select_scratch_floats(int rows, int keys) {
    const std::size_t blocks = static_cast<std::size_t>((keys + kBlock - 1) / kBlock);
    return static_cast<std::size_t>(select_row_tile(rows, keys)) * blocks;
}

void qwen4_qsa_fold_blocks(nv_bfloat16* block_keys, const nv_bfloat16* raw_keys, int tokens, const float* key_gain,
                           float eps, const Qwen4QsaRope& rope, cudaStream_t stream) {
    require(tokens % kBlock == 0, "a window must hold whole blocks of 4 tokens");
    require(rope.rotary_dim > 0 && rope.rotary_dim <= kHeadDim && rope.rotary_dim % 2 == 0,
            "rotary_dim must be even and within the 128-wide head");
    const int blocks = tokens / kBlock;
    if (blocks == 0) return;
    qsa_fold_kernel<<<(blocks + kWarps - 1) / kWarps, kThreads, 0, stream>>>(block_keys, raw_keys, blocks, key_gain,
                                                                            eps, rope);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_qsa_queries(nv_bfloat16* queries, const nv_bfloat16* raw_queries, int tokens, int heads,
                       const float* query_gain, float eps, const Qwen4QsaRope& rope, cudaStream_t stream) {
    require(reinterpret_cast<std::uintptr_t>(query_gain) % alignof(float2) == 0, "the query gain must be 8-byte aligned");
    const std::int64_t rows = static_cast<std::int64_t>(tokens) * heads;
    if (rows == 0) return;
    qsa_query_norm_kernel<<<static_cast<unsigned>((rows + 3) / 4), 128, 0, stream>>>(
        reinterpret_cast<__nv_bfloat162*>(queries), reinterpret_cast<const __nv_bfloat162*>(raw_queries),
        reinterpret_cast<const float2*>(query_gain), rows, eps);
    CUDA_CHECK(cudaGetLastError());
    const int half = rope.rotary_dim / 2;
    qsa_query_rope_kernel<<<tokens, 128, 2 * half * sizeof(float), stream>>>(queries, tokens, heads, rope);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_qsa_select(std::uint32_t* mask, int mask_stride, const nv_bfloat16* queries, int heads,
                      const nv_bfloat16* block_keys, int rows, int first_position, int keys, int budget_blocks,
                      float* scratch, cudaStream_t stream) {
    const int words = qwen4_qsa_mask_words(keys);
    require(mask_stride >= words, "the mask rows are narrower than the history's block words");
    require(first_position + rows <= keys, "the window's rows reach past the keys");
    require(heads == 4 || heads == 8, "unregistered indexer head count");
    if (rows == 0) return;
    const int blocks = (keys + kBlock - 1) / kBlock;
    const int tile = select_row_tile(rows, keys);
    const int span = score_span(std::min(tile, rows), blocks);
    for (int first = 0; first < rows; first += tile) {
        const int count = std::min(tile, rows - first);
        const nv_bfloat16* q_rows = queries + static_cast<std::int64_t>(first) * kHeadDim * heads;
        std::uint32_t* row_mask = mask + static_cast<std::int64_t>(first) * mask_stride;
        const dim3 grid((blocks + span - 1) / span, count);
        if (heads == 4) {
            qsa_score_kernel<4><<<grid, kScoreThreads, 0, stream>>>(q_rows, first_position, first, block_keys,
                                                                     budget_blocks, span, scratch, blocks);
        } else {
            qsa_score_kernel<8><<<grid, kScoreThreads, 0, stream>>>(q_rows, first_position, first, block_keys,
                                                                     budget_blocks, span, scratch, blocks);
        }
        CUDA_CHECK(cudaGetLastError());
        qsa_cut_kernel<<<count, kCutThreads, 0, stream>>>(first_position, first, row_mask, mask_stride, words,
                                                          budget_blocks, scratch, blocks);
        CUDA_CHECK(cudaGetLastError());
    }
}

void qwen4_qsa_tile_union(int* lists, int list_stride, int* counts, const std::uint32_t* mask, int mask_stride,
                          int words, int rows, int tile_rows, cudaStream_t stream) {
    const int tiles = (rows + tile_rows - 1) / tile_rows;
    if (tiles == 0) return;
    const auto smem = static_cast<int>(words * sizeof(std::uint32_t));
    require(smem <= 48 * 1024, "tile union: the history's mask row exceeds 48 KiB");
    qsa_tile_union_kernel<<<tiles, kUnionThreads, smem, stream>>>(mask, mask_stride, words, rows, tile_rows, lists,
                                                                   list_stride, counts);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_qsa_key_tile_rows(int* row_lists, int* offsets, int* counts, const std::uint32_t* mask, int mask_stride,
                             int rows, int key_tiles, int tile_blocks, cudaStream_t stream) {
    require(tile_blocks > 0 && kWarp % tile_blocks == 0, "key tiles must divide a 32-block mask word");
    if (key_tiles == 0) return;
    const int threads = 128;
    const int grid = (key_tiles + threads - 1) / threads;
    qsa_key_tile_rows_kernel<<<grid, threads, 0, stream>>>(mask, mask_stride, rows, key_tiles, tile_blocks, counts,
                                                           nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
    qsa_exclusive_scan_kernel<<<1, kScanThreads, 0, stream>>>(counts, offsets, key_tiles);
    CUDA_CHECK(cudaGetLastError());
    qsa_key_tile_rows_kernel<<<grid, threads, 0, stream>>>(mask, mask_stride, rows, key_tiles, tile_blocks, counts,
                                                           offsets, row_lists);
    CUDA_CHECK(cudaGetLastError());
}
