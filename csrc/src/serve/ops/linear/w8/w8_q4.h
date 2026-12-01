#pragma once
// A 4-bit copy of a W8G32_F16S row-split weight for decode widths (SUROGATE_SERVE_DFLASH_Q4=1): the DFlash drafter's
// linears, which only propose -- the target verifies every draft, so the drafter's precision moves acceptance, never
// the output. The copy is the q4 tile format (ops/inkling_mix/q4_tile.cuh: int4 codes, an 8-bit scale per 16 values,
// re-quantised from the W8 values), half the bytes the W8 routes stream. A linear with at most eight columns on a
// registered weight runs the 4-bit GEMM (a CTA per 16-row block, its four warps splitting k, a fixed-order reduction);
// every other call keeps its W8 route.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace sinfer::ops {

/// Whether SUROGATE_SERVE_DFLASH_Q4=1.
[[nodiscard]] bool w8_q4_enabled() noexcept;

/// Registers a 4-bit copy of `w` (load time, outside capture; synchronises `stream`). False: not a row-split
/// W8G32_F16S weight with 16-row blocks and k a multiple of 64, or no memory.
bool w8_q4_prepare(const Weight& w, cudaStream_t stream);

/// Whether `w` has a registered copy.
[[nodiscard]] bool w8_q4_has(const Weight& w) noexcept;

/// Bytes of every registered copy.
[[nodiscard]] std::size_t w8_q4_bytes() noexcept;

namespace detail {
/// The 4-bit GEMM for out = x . w^T when `w` has a copy and the call fits (BF16 x [k, T <= 8] and out [n, T],
/// contiguous). False: nothing launched.
bool w8_q4_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
/// linear_swiglu on a registered [gate; up] parent: out [n / 2, T] = silu(x . gate^T) * (x . up^T). False: nothing
/// launched.
bool w8_q4_swiglu_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
} // namespace detail

} // namespace sinfer::ops
