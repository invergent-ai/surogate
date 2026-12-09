#pragma once

#include "utilities/tensor.h"
#include <cuda_runtime.h>

// Scalar value head on the final-norm hidden state (PPO critic): out[t] = scale * sum_c x[t, c] * w[c], FP32
// accumulation. x is [rows, columns] BF16 or FP32; w is FP32 [columns]; out is FP32 [rows].
void value_head_forward(float* out, const Tensor& x, const float* w, long rows, long columns, cudaStream_t stream,
                        float scale = 1.0f);
// Backward of the same map for a per-row gradient dv (FP32 [rows]):
//   dx[t, c] = dv[t] * w[c]          (written; dx is BF16 or FP32 [rows, columns])
//   dw[c]   += sum_t dv[t] * x[t, c]  (FP32, accumulated in place; one thread per column, deterministic)
void value_head_backward(Tensor* dx, float* dw, const float* dv, const Tensor& x, const float* w, long rows, long columns,
                         cudaStream_t stream);
