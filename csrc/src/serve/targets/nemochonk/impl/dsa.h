#pragma once

// NemoChonk's DSA (DeepSeek-style sparse attention) on its 8 MQA layers and the MTP layer, reference
// mistral_large5/nvidia/indexer.py + sparse_mqa.py in Mistral's vLLM fork (16916ca):
//
//   q_ix = wq . LayerNorm(x)                [4 heads x 128]      (x: the attention input, after attn_norm)
//   k_ix = LayerNorm(wk . x)                [128], one per token, cached beside the token's K/V
//   w    = weights . x                      [4]
//   score(s) = sum_h w_h * relu(q8_h . k8_s) * qscale_h * kscale_s * 128^-0.5 * 4^-0.5
//   attention of a query at position p reads only the top-2048 positions s <= p by score (all of them when p < 2048)
//
// q8 / k8 are e4m3 with one power-of-two FP32 scale per head row / per key (dsa.fp8_indexer, the "ue8m0" scales of
// indexer.py: amax / 448 rounded up to a power of two). The cache keeps the BF16 LayerNorm'd key and the score
// quantizes it on the fly, which gives the reference's bits.
//
// Columns of a round group: column c of `count` belongs to lane c / width, at positions[c]; it is live when
// c % width < valid[lane] (all columns when valid is null). Dead columns write nothing and attend to nothing.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::targets::nemochonk::dsa {

inline constexpr std::int32_t kHeads    = 4;
inline constexpr std::int32_t kHeadDim  = 128;
inline constexpr std::int32_t kTopK     = 2048;
inline constexpr std::int32_t kQHeads   = 16;  ///< the MQA's query heads
inline constexpr std::int32_t kAttnDim  = 256; ///< the MQA's head dim (one KV head)

struct Columns {
    std::int32_t count = 0; ///< width * batch
    std::int32_t width = 0;
    std::int32_t batch = 1;
    const std::int32_t* positions  = nullptr; ///< device I32 [count]
    const std::int32_t* table_rows = nullptr; ///< device I32 [batch]
    const std::int32_t* valid      = nullptr; ///< device I32 [batch], or null
};

/// The layer's paged planes: K/V rows of 256 (BF16, or e4m3 codes) and indexer rows (the runtime's 128-wide BF16 plane,
/// 256 bytes a cell, holding the key's 128 e4m3 codes and, at byte 128, its FP32 scale), at cell
/// (block_table[row][pos / 64] * 64 + pos % 64).
struct Cache {
    void* k     = nullptr;
    void* v     = nullptr;
    bool fp8    = false;
    void* keys  = nullptr;
    const std::int32_t* tables = nullptr;
    std::int32_t table_stride  = 0; ///< I32 entries per block-table row
};

/// out[:, t] = bf16(LayerNorm(x[:, t]) * w + b), FP32 statistics; x / out contiguous BF16 [D, T].
void layernorm(const void* x, std::int32_t D, std::int32_t T, const void* w, const void* b, float eps, void* out,
               cudaStream_t stream);

/// out[h, t] = bf16(sum_d W[h, d] x[d, t]) for the 4 head-weight rows (W BF16 [4, D]).
void head_weights(const void* x, std::int32_t D, std::int32_t T, const void* W, void* out, cudaStream_t stream);

/// Writes each live column's indexer key (raw BF16 [128, count]: LayerNorm'd, rounded to BF16, quantized to e4m3 under
/// a power-of-two scale from its amax, as indexer.py), and, when k / v are given (BF16 [256, count] each), its K/V row,
/// as the attention op would (e4m3 codes: satfinite round-to-nearest).
void append(const void* k, const void* v, const void* raw_key, const void* key_norm, const void* key_norm_bias,
            float eps, const Columns& columns, const Cache& cache, cudaStream_t stream);

/// Bytes `select` needs for a group of `count` columns over at most `max_keys` positions.
[[nodiscard]] std::size_t select_workspace_bytes(std::int32_t count, std::int32_t batch, std::int32_t max_keys);

/// Each live column's top-2048 positions, ascending, into indices I32 [2048, count]; counts[c] how many (0 for a dead
/// column). q BF16 [512, count], w BF16 [4, count]; the columns' own keys are already appended.
void select(const void* q, const void* w, const Columns& columns, const Cache& cache, std::int32_t max_keys,
            void* workspace, std::size_t workspace_bytes, std::int32_t* indices, std::int32_t* counts,
            cudaStream_t stream);

/// Bytes `attend` needs for `count` columns.
[[nodiscard]] std::size_t attend_workspace_bytes(std::int32_t count);

/// out[:, h, c] = sum_i softmax_i(scale * q[:, h, c] . K[s_i]) V[s_i] over the column's selected positions s_i; q / out
/// BF16 [256, 16, count]. A column with none writes zeros.
void attend(const void* q, const std::int32_t* indices, const std::int32_t* counts, const Columns& columns,
            const Cache& cache, float scale, void* workspace, void* out, cudaStream_t stream);

} // namespace sinfer::targets::nemochonk::dsa
