#pragma once

// NemoChonk-Nano's own device kernels (target design: the 40-block visit schedule in forward.cpp). Plain,
// correctness-first kernels written to the arithmetic of an unfused PyTorch reference of the model (written for this port,
// validated against Mistral's vLLM fork): BF16 storage, FP32 math, BF16 rounding where the reference rounds.
//
// Layouts: a "plane" is column-major [rows, T] with `ld` elements between columns. The wide residual is
// [S * D, T]: stream s of column t at x + t * ld + s * D.

#include "api/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::targets::nemochonk::kernels {

/// Lanes of a round, as the GDP kernels walk them: lane b owns round columns [column + b * width, + valid_b), valid_b =
/// valid ? valid[b] : width, and the state slot slots ? slots[b] : slot.
struct Lanes {
    std::int32_t count  = 0;
    std::int32_t column = 0;
    std::int32_t width  = 0;
    const std::int32_t* slots = nullptr; ///< device I32 [count], or null: `slot` for every lane
    std::int32_t slot   = 0;
    const std::int32_t* valid = nullptr; ///< device I32 [count], or null: all `width` columns
    /// False for a speculative verify: the columns' outputs are computed from the evolving state, but the slot keeps
    /// the state from before the round (the commit replays the accepted columns, detail::Variant::visit_fold).
    bool persist = true;
};

/// x[:, t] = [e, e, e] with e = table[ids[t]] (BF16 [vocab, D] rows); `ld` >= streams * D.
void embed_streams(const std::int32_t* ids, std::int32_t T, const void* table, std::int32_t D, std::int32_t streams,
                   void* x, std::int64_t ld, cudaStream_t stream);

/// x[:, indices[v]] = [e, e, e] with e = visual[:, v] (BF16 [D, V] contiguous): the image tokens' embeddings, as vLLM's
/// inputs_embeds.repeat(1, streams).
void scatter_streams(const void* visual, std::int32_t V, const std::int32_t* indices, std::int32_t D,
                     std::int32_t streams, void* x, std::int64_t ld, cudaStream_t stream);

/// out[:, t] = bf16(rms(bf16(sum_i sigmoid(read[i]) * x_i[:, t])) * w) -- the wide residual's read and the block's
/// RMSNorm. `read` BF16 [streams], `weight` BF16 [D]; out contiguous [D, T].
void read_norm(const void* x, std::int64_t ld, std::int32_t T, std::int32_t D, std::int32_t streams, const void* read,
               const void* weight, float eps, void* out, cudaStream_t stream);

/// x_i[:, t] = bf16(x_i * (1 - max_forget * sigmoid(-retention[i])) + 2 * sigmoid(write[i]) * u[:, t]), with
/// u = bf16(u1 + u2) when u2 is given. `u1` / `u2` contiguous BF16 [D, T].
void write(void* x, std::int64_t ld, std::int32_t T, std::int32_t D, std::int32_t streams, const void* u1,
           const void* u2, const void* write_logit, const void* retention_logit, float max_forget,
           cudaStream_t stream);

/// In place on BF16 [n]: y = bf16(c * tanh(x / c)); x = bf16(relu(y)^2).
void clamped_relu2(void* x, std::int64_t n, float clamp, cudaStream_t stream);

/// Plain RMSNorm of BF16 [D, T] (contiguous) with BF16 weight [D]: out = bf16(x * rsqrt(mean(x^2) + eps) * w).
void rmsnorm(const void* x, std::int32_t D, std::int32_t T, const void* weight, float eps, void* out,
             cudaStream_t stream);
/// The same over column strides `ldx` / `ldo` (elements).
void rmsnorm_strided(const void* x, std::int64_t ldx, std::int32_t D, std::int32_t T, const void* weight, float eps,
                     void* out, std::int64_t ldo, cudaStream_t stream);

/// out = bf16(a + b) over BF16 [n] (FP32 add; `out` may alias either input).
void add(const void* a, const void* b, void* out, std::int64_t n, cudaStream_t stream);

/// GDP causal depthwise conv + SiLU over the first `channels` rows of `in` (BF16 plane, column stride `ld_in`):
/// out[c, t] = bf16(silu(sum_j w[c, j] * x[c, t - 3 + j])), x before the lane's first column read from the BF16 conv
/// state [channels, 3] (oldest first) of its slot; the state is advanced in place. `state` = slot 0 of the layer, slots
/// `slot_stride` elements apart. `weight` BF16 [channels, 4]; out contiguous [channels, T].
void gdp_conv(const void* in, std::int64_t ld_in, std::int32_t channels, const void* weight, void* state,
              std::int64_t slot_stride, const Lanes& lanes, void* out, cudaStream_t stream);

struct GdpShape {
    std::int32_t heads       = 24;
    std::int32_t key_dim     = 128;
    std::int32_t value_dim   = 64;
    std::int32_t householder = 3;
};

/// The gated delta product recurrence and its gated RMSNorm output, per lane and head:
///   S *= exp(-exp(a_log) * softplus(decay + dt_bias));  for j < H: S += sigmoid(beta_j) (v_j - S k_j) k_j^T;
///   o = S q;  out = bf16(rms_64(bf16(o) * silu(gate)) * o_norm)
/// q / k L2-normalised (eps 1e-6), q scaled by key_dim^-0.5. `qkv` contiguous [q | k | v rows, T] (conv output);
/// `proj` the in-projection plane (column stride ld_proj) whose rows [gate_row, +H*dv) are the output gate and
/// [decay_row, +H) / [beta_row, +H*householder) the raw decay / beta. State FP32 [dk, dv, heads] per slot (`state` =
/// slot 0, `slot_stride` FP32 elements apart), advanced in place. `out` contiguous BF16 [heads * dv, T].
///
/// With `prep` (FP32 [columns, heads, 12], columns = the lanes' column span) and lanes at least kGdpScanMinWidth wide
/// (prompt groups), the recurrence runs as three kernels -- per-token scales / decay / betas in parallel, a scan that
/// splits each head's value rows over 4 CTAs with the next tokens' inputs prefetched, the gated norm in parallel --
/// which differs from the one-kernel path only in the summation order of the 128-wide dot products. Decode, verify
/// and fold widths always take the one-kernel path, so speculative rounds replay plain decode exactly.
inline constexpr std::int32_t kGdpScanMinWidth = 64;
inline constexpr std::int32_t kGdpPrepFloats   = 12;
void gdp_recurrent(const GdpShape& shape, const void* qkv, const void* proj, std::int64_t ld_proj,
                   std::int32_t gate_row, std::int32_t decay_row, std::int32_t beta_row, const void* a_log,
                   const void* dt_bias, const void* o_norm, float eps, float* state, std::int64_t slot_stride,
                   const Lanes& lanes, void* out, cudaStream_t stream, float* prep = nullptr);

/// Sigmoid router: scores = sigmoid(logits) (FP32 [E, T]), top-k of scores + bias (FP32 [E]), weights =
/// scores / sum * scale. ids I32 [T, k], weights FP32 [T, k], both slot-major per token.
void route(const float* logits, std::int32_t E, std::int32_t T, const float* bias, std::int32_t k, float scale,
           std::int32_t* ids, float* weights, cudaStream_t stream);

/// Pairs (token, slot) of a routed round grouped by expert: `order` I32 [P] the pair ids sorted by expert (in any
/// order within an expert), `tiles` I32 [max_tiles, 3] = (expert, first sorted index, count <= kTile), `tile_count`
/// I32 [1].
inline constexpr std::int32_t kExpertTile = 8;
[[nodiscard]] std::int32_t max_expert_tiles(std::int32_t pairs, std::int32_t experts) noexcept;
[[nodiscard]] std::size_t expert_plan_bytes(std::int32_t pairs, std::int32_t experts) noexcept;
struct ExpertPlan {
    std::int32_t* order      = nullptr; ///< [P]
    std::int32_t* position   = nullptr; ///< [P]: the sorted index of pair p
    std::int32_t* tiles      = nullptr; ///< [max_tiles * 3]
    std::int32_t* tile_count = nullptr; ///< [1]
    std::int32_t* scratch    = nullptr; ///< [2 * experts]
    std::int32_t pairs       = 0;
    std::int32_t experts     = 0;
    std::int32_t max_tiles   = 0; ///< for kExpertTile, so an upper bound at either tile size
    /// Pairs per tile: kExpertTile for the GEMV (decode / verify widths), kExpertMmaTile for the tensor-core GEMM that
    /// prompt rounds take (set it before plan_experts).
    std::int32_t tile        = kExpertTile;
};
inline constexpr std::int32_t kExpertMmaTile = 64;
/// Rounds of at least this many tokens plan 64-pair tiles and run the experts on tensor cores: the GEMM streams the
/// weights once per 64 pairs of an expert instead of once per 8, and draws level with the GEMV near 192 tokens
/// (top-10 of 512 experts, GB10: 2048 tokens 7.3 + 6.5 ms vs 49.6 + 85.2 ms).
inline constexpr std::int32_t kExpertMmaMinTokens = 192;
[[nodiscard]] ExpertPlan carve_expert_plan(void* bytes, std::int32_t pairs, std::int32_t experts) noexcept;
void plan_experts(const std::int32_t* ids, std::int32_t pairs, std::int32_t experts, const ExpertPlan& plan,
                  cudaStream_t stream);

/// One NVFP4 bank (codes [E * N, K / 2], scales in the 128x4 tiles, per-expert FP32 second level).
struct Nvfp4Bank {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    const float* second        = nullptr; ///< [E]
    std::int32_t rows          = 0;       ///< N per expert
    std::int32_t columns       = 0;       ///< K
};

/// Up projection of the routed pairs: h[:, i] = clamped_relu2(bf16(W1_e . z[:, token(order[i])])) for every sorted pair
/// i (BF16 [N1, P]); `z` contiguous BF16 [K1, T]; pair p = token * k + slot.
void experts_up(const Nvfp4Bank& w1, const ExpertPlan& plan, const std::int32_t* ids, std::int32_t k, const void* z,
                float clamp, void* h, cudaStream_t stream);
/// Down projection: y[:, i] = W2_e . h[:, i] (FP32 [N2, P], sorted pair order).
void experts_down(const Nvfp4Bank& w2, const ExpertPlan& plan, const std::int32_t* ids, std::int32_t k, const void* h,
                  float* y, cudaStream_t stream);
/// The up projection without its activation, for an adapter round: h[:, i] = bf16(W1_e . z[:, token(order[i])]); the
/// round adds its delta and then runs clamped_relu2 over h, which equals experts_up when the delta is zero.
void experts_up_raw(const Nvfp4Bank& w1, const ExpertPlan& plan, const std::int32_t* ids, std::int32_t k, const void* z,
                    void* h, cudaStream_t stream);

/// The routed experts' adapters of one round: `table` the store's device bank table of the block (2 e: expert e's w1,
/// 2 e + 1: its w2; alpha / r folded into A), and the round's slot per token (`token_slot` [T]) or one device cell for
/// the whole round (`uniform_slot`); a negative slot adds nothing.
inline constexpr std::int32_t kMaxExpertLoraRank = 64;
struct ExpertLora {
    const ops::LoraBank* table        = nullptr;
    const std::int32_t* token_slot    = nullptr;
    const std::int32_t* uniform_slot  = nullptr;
    std::int32_t max_rank             = 0;
};
/// out[:, i] += B_e (A_e x_i) for every sorted pair i of expert e = ids[order[i]], bank table[2 e + part]: x_i =
/// x[:, token] when `gather` (w1's input z [K, T]) else x[:, i] (w2's input h [K, P]); `out` [N, P] in sorted pair order,
/// FP32 (w2's y) or BF16 (w1's raw h, rounded once after the add).
void experts_lora(const ExpertLora& lora, std::int32_t part, const ExpertPlan& plan, const std::int32_t* ids,
                  std::int32_t k, const void* x, std::int32_t K, bool gather, void* out, bool fp32_out, std::int32_t N,
                  cudaStream_t stream);

/// out[:, t] = bf16(sum_slot weights[t, slot] * y[:, position[t * k + slot]]) (BF16 [N2, T]).
void combine_experts(const float* y, std::int32_t N2, std::int32_t T, std::int32_t k, const float* weights,
                     const ExpertPlan& plan, void* out, cudaStream_t stream);

/// FP32 logits from a row-split W8G32_F16S head: out[c * ldo + r] = sum_k bf16(code * scale) * x[c * ldx + k], for
/// T columns (any T; up to 16 per weight pass, each column's sums in an order that does not depend on T). K a multiple
/// of 256.
void w8_head_fp32(const void* x, std::int64_t ldx, std::int32_t T, const void* codes, const void* scales,
                  std::int32_t N, std::int32_t K, float* out, std::int64_t ldo, cudaStream_t stream);

/// One normalised read of the 3-stream residual: out = rmsnorm(bf16(sum_s sigmoid(read_s) x_s)) * weight. A null
/// `out` skips it.
struct WideReadArgs {
    const void* read   = nullptr;
    const void* weight = nullptr;
    void* out          = nullptr;
};

/// The D = 3072, 3-stream residual's read (up to two reads of the same streams in one pass).
void wide_read(const void* x, std::int64_t ld, std::int32_t T, const WideReadArgs& a, const WideReadArgs& b, float eps,
               cudaStream_t stream);

/// The residual write (u = bf16(u1 + u2) when u2 is non-null), then up to two reads of the written streams.
void wide_write(void* x, std::int64_t ld, std::int32_t T, const void* u1, const void* u2, const void* write_logit,
                const void* retention_logit, float max_forget, const WideReadArgs& a, const WideReadArgs& b,
                float eps, cudaStream_t stream);

} // namespace sinfer::targets::nemochonk::kernels
