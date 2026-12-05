#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace sinfer::ops {

/// Values per block of the K/V FP4 round trip: one E4M3 scale per 16 consecutive values.
inline constexpr int kKvFp4Block = 16;

/**
 * The K/V FP4 round trip some checkpoints are trained with (Qwen4-35B-A3B): every block of 16
 * consecutive values of a row (after the key norm and RoPE) is replaced, in place, by
 *
 *   scale = e4m3_rne(min(max(amax * fp32(1/6), 2^-9), 448))
 *   s     = clamp(x / scale, -6, 6)                      (IEEE division, round to nearest)
 *   q     = rint(|s| / step) * step * sign(s),  step = 0.5 below 2, 1 below 4, else 2
 *   x'    = bf16(q * scale)                              (exact: q * scale fits BF16)
 *
 * i.e. FP4 E2M1 values with one E4M3 scale per block, rounded half to even, as the reference
 * runtimes compute it (SGLang `fake_quant_compressed_kv` / `rope_tail_fake_quant_fp4` with
 * `compressed_kv`, vLLM's NVFP4 K/V store). Zero blocks stay zero; a block holding a NaN becomes
 * all NaN (the reference's amax propagates it).
 *
 * `x` is BF16, contiguous, with `x.ne[0]` (the head width) a multiple of 16; blocks never cross
 * a row. Every value's result depends only on its own block: batch- and chunk-invariant.
 */
void kv_fp4_round_trip(Tensor& x, cudaStream_t stream);

} // namespace sinfer::ops
