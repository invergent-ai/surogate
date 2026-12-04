#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace sinfer::ops {

/**
 * Applies RMSNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   gain[d]  = unit_offset ? 1 + weight[d] : weight[d]
 *   ideal[d,r] = x[d,r] * inv_r * gain[d].
 *
 * `x` is BF16 or FP32 and `out` is BF16 with the same contiguous shape; weight is BF16 or FP32 [D]
 * (FP32 for a gain BF16 cannot hold, such as a folded `1 + w`; a FP32 gain holding BF16 values
 * gives the BF16 gain's bits), and eps is positive and finite. Input, weight, and output must not overlap. The oracle evaluates `ideal`
 * naively in FP64 from the represented inputs. The BF16 output is promoted and compared directly
 * with that result; output storage rounding belongs to the Op's numerical criterion, not the
 * oracle. Kernel reduction, staging, and accumulator precision are implementation choices. There
 * is no workspace or persistent state side effect.
 */
void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream);

/**
 * The same normalisation, accumulated into `out` rather than written over it:
 *
 *   ideal[d,r] = out[d,r] + bf16(x[d,r] * inv_r * gain[d])
 *
 * where bf16() is round-to-nearest-even. The normalised term is rounded before
 * the addition, so this is bit-identical to `rmsnorm` into a scratch plane
 * followed by `residual_add` -- which is the pair it exists to replace, and
 * which the reference implementation also performs in that order.
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors and must not overlap
 * each other; `out` is read and written. Shape, weight and eps rules are
 * `rmsnorm`'s. There is no workspace or persistent state side effect.
 */
void rmsnorm_add(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
                 cudaStream_t stream);

/**
 * The two norms around a residual add, as a sandwich-norm layer closes one block and opens the
 * next (Gemma's post-attention norm, residual add, pre-feedforward norm):
 *
 *   residual[d,r] = residual[d,r] + bf16(x[d,r] * inv_r(x) * gain[d])
 *   ideal[d,r]    = residual[d,r] * inv_r(residual) * next_gain[d]
 *
 * with both gains `1 + w` under `unit_offset`. The bits are those `rmsnorm_add(x, weight, eps,
 * unit_offset, residual)` followed by `rmsnorm(residual, next_weight, eps, unit_offset, out)`
 * leave; where its one-pass kernel covers the width (aligned rows wider than 256, up to 8192, on
 * the CTA kernel both ops would take) the second norm reads the residual from registers rather
 * than memory, and elsewhere it runs those two ops.
 *
 * `x`, `residual` and `out` are same-shaped contiguous BF16 tensors, none aliasing another; the
 * gains are BF16 [D]. Shape, weight and eps rules are `rmsnorm`'s. There is no workspace or
 * persistent state side effect.
 */
void rmsnorm_add_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& next_weight,
                         float eps, bool unit_offset, Tensor& residual, Tensor& out,
                         cudaStream_t stream);

/**
 * The same normalisation with no gain at all:
 *
 *   inv_r      = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   ideal[d,r] = x[d,r] * inv_r.
 *
 * There is no weight, rather than a weight of ones: Gemma 4 normalises its attention value
 * with `RMSNorm(dim, with_scale=False)`, which owns no parameter, and a caller would
 * otherwise have to keep a ones vector somewhere on the device for a kernel to multiply by.
 *
 * This is *not* `l2norm`, which is the other weightless normalisation in this directory:
 * that one divides by `sqrt(sum_d x^2 + eps)` where this divides by `sqrt(mean_d x^2 + eps)`,
 * so they differ by `sqrt(D)` and place their eps differently.
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors and eps is positive and finite. Input
 * and output must not overlap. The oracle evaluates `ideal` naively in FP64 from the
 * represented input; output storage rounding belongs to the Op's numerical criterion. There
 * is no workspace or persistent state side effect.
 */
void rmsnorm_unweighted(const Tensor& x, float eps, Tensor& out, cudaStream_t stream);

} // namespace sinfer::ops
