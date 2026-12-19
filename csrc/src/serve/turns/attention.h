// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Attention of several continuing calls over their cached keys and values, read in place from the
// K/V pool's blocks (BF16, or e4m3 with a power-of-two scale per token and head), in one set of
// launches for all calls of a step. The arithmetic follows the step's matrix-product attention
// (lm.cpp, LanguageModel::core): FP32 scores of the BF16 queries (already scaled by 1/16) and keys,
// the causal mask over the step's own 8 tokens, an FP32 softmax over the whole context, the
// probabilities rounded to BF16, and their product with the values accumulated in FP32, rounded
// to BF16. The context is split over thread blocks: a first pass finds each split's largest score
// and its sum of exponentials, a second recomputes the scores and accumulates the values with the
// softmax of the whole context, and a third adds the splits in a fixed order. The results are
// deterministic; they differ from the matrix products' in their last bits.
#pragma once
#include <cstdint>

namespace sinfer::turns {

struct PagedAttention {
    const void* q = nullptr;        // [B, 16, 8, 256] bf16: the step's queries over 16, all B rows
    const void* k = nullptr;        // a layer's pool storage [4, total_rows, 256]: bf16, or e4m3 bytes
    const void* v = nullptr;
    const void* k_scale = nullptr;  // e4m3: the scales [4, total_rows] bf16; else null
    const void* v_scale = nullptr;
    int64_t total_rows = 0;         // the pool's rows: blocks x 512
    // Per call attended, 4 ints: its row in q and out, its cached tokens before the step, the
    // index in `blocks` of its first block, and its blocks; then the blocks themselves.
    const int32_t* meta = nullptr;
    const int32_t* blocks = nullptr;
    int calls = 0;       // calls attended
    int max_blocks = 0;  // the most blocks of a call
    int splits = 1;      // thread blocks a call's context is split over, per KV head
    float* partial_max = nullptr;  // [calls, 4, splits, 2, 32] scratch: largest score, sum of exponentials
    float* partial_out = nullptr;  // [calls, 4, splits, 32, 256] scratch
    void* out = nullptr;           // [B, 16, 8, 256] bf16: the rows of the calls attended
    bool fp8 = false;
};

/// Splits for `calls` calls of up to `max_blocks` blocks on a GPU of `sms` multiprocessors.
int paged_attention_splits(int calls, int max_blocks, int sms);

/// Launches the passes on `stream` (a cudaStream_t). Throws std::runtime_error on a launch error.
void paged_attention(const PagedAttention& a, void* stream);

}  // namespace sinfer::turns
