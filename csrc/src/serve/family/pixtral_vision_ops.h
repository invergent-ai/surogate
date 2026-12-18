#pragma once
// The Pixtral vision tower's CUDA leaves (pixtral_vision_ops.cu). Kept apart from pixtral_vision.h so the .cu does not
// include the vision API headers, whose brace-initialised widths nvcc refuses as narrowing.
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace sinfer::family {
// q, k BF16 [head_dim, heads, T] contiguous, rotated in place over interleaved pairs (2i, 2i + 1):
//   (a, b) -> (a c - b s, a s + b c) in fp32, one rounding to BF16,
// with (c, s) = tables[i][row[t]] for the first head_dim / 4 pairs and tables[head_dim / 4 + i'][col[t]] for the rest.
// `positions` I32 [T, 2] = the payload's position_ids (rows, then columns); `table` FP32 [pairs, side, 2] (cos, sin) of
// vLLM's precompute_freqs_cis_2d over a `side` x `side` grid.
void pixtral_vision_rope(const Tensor& positions, const Tensor& table, int side, Tensor& q, Tensor& k,
                         cudaStream_t stream);
} // namespace sinfer::family
