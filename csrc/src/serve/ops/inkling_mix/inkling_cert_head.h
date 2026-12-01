#pragma once
// A certified greedy LM head for inkling2 (SUROGATE_SERVE_INKLING_CERT_HEAD=1, with SUROGATE_SERVE_INKLING_PACK12=1).
//
// A greedy verify reads its logits only through argmax (no logprobs, bias, bitmask or suppressed tokens), so the head
// need only compute exactly the rows that can win. A 4-bit proxy of the head (int4 codes, one 8-bit scale per 16
// values, the decoded weight exact in BF16) gives every row an upper bound on its exact logit:
//
//   exact_v <= proxy_v + |x| * bound_v,   bound_v = |w_v - p_v| + 2^-10 (|w_v| + |p_v|)
//
// (Cauchy-Schwarz on the quantisation residual; the 2^-10 term covers the FP32 accumulation of both dots), every term
// rounded upward. The round then
//   1. prepares: whether every row of the round is such a greedy row, and |x| per column, rounded up;
//   2. runs the proxy: upper bounds per (column, row), and per column the row with the largest proxy (the seed);
//   3. computes the seeds' 16-row blocks exactly (the pack12 head kernel, so the same bits as the full head);
//   4. turns the best softcapped exact value F per column into a raw cutoff c: any y < c has softcap(y) < F;
//   5. marks every 16-row block holding a row of the domain whose upper bound reaches a column's cutoff;
//   6. runs the pack12 head over the marked blocks; the others get -inf (softcap: -30, below F).
// The argmax over the domain is then the full head's, ties included. A round with any other row computes every
// block, as without the option.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops {

struct SamplingConfig;

constexpr int kInklingCertMaxTokens = 8;

/// Device state of a certified round.
struct InklingCertState {
    std::uint32_t eligible;                       ///< every row a plain greedy row, finite |x|
    std::uint32_t fallback;                       ///< a cutoff could not be formed: compute every block
    float norms[kInklingCertMaxTokens];           ///< |x| per column, rounded up
    float cutoff[kInklingCertMaxTokens];          ///< raw logit cutoff per column
    unsigned long long seed[kInklingCertMaxTokens]; ///< (ordered proxy value << 32) | ~row, 0 = none
};

/// Whether SUROGATE_SERVE_INKLING_CERT_HEAD=1.
[[nodiscard]] bool inkling_cert_head_enabled() noexcept;

/// Builds the proxy of the BF16 [rows, k] head at `weight` (load time, synchronises `stream`). False: no proxy.
bool inkling_cert_head_prepare(const void* weight, std::int32_t rows, std::int32_t k, cudaStream_t stream);

/// Bytes of the proxy, its bounds and scratch.
[[nodiscard]] std::size_t inkling_cert_head_bytes() noexcept;

/// The certified head into FP32 logits [tokens][ldc] (raw, before the softcap): lane-major columns, `lanes` rows of
/// `configs`. False (nothing launched): the caller runs the full head.
bool inkling_cert_lm_head(const void* weight, std::int32_t rows, std::int32_t k, const void* x, std::int32_t tokens,
                          std::int32_t lanes, float* logits, std::int32_t ldc, const SamplingConfig* configs,
                          std::int32_t domain, float cap, cudaStream_t stream);

/// The proxy's own BF16 logits [tokens][ldc] (a drafter's head: SUROGATE_SERVE_DFLASH_DRAFT_HEAD=int4). False: no
/// proxy of `weight`.
bool inkling_proxy_logits(const void* weight, std::int32_t rows, std::int32_t k, const void* x, std::int32_t tokens,
                          void* logits, std::int32_t ldc, cudaStream_t stream);

/// Whether SUROGATE_SERVE_DFLASH_DRAFT_HEAD=int4.
[[nodiscard]] bool inkling_draft_head_int4_requested() noexcept;

/// inkling_gemm_inv.cu: the pack12 FP32 head in a certified round's modes -- 1: only the seed blocks of `state`;
/// 2: the blocks `need` marks (every block when the state is ineligible or fell back), -inf in the rest. False: the
/// weight has no pack12 copy.
bool inkling_gemm_inv_p12_cert(const void* weight, std::int32_t n, std::int32_t k, const void* x, std::int32_t tokens,
                               float* out, std::int32_t ldc, const InklingCertState* state, int mode,
                               const std::uint8_t* need, cudaStream_t stream);

} // namespace sinfer::ops
