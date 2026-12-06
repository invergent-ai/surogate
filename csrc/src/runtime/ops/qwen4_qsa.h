// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 QSA sparse attention for training (ops/qwen4_qsa.cpp): the selection and the sparse attention as free
// functions over device pointers, used by the executor's ops and by the kernel tests (binding).
#pragma once

#include <cstddef>

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/kernels.h"

class Qwen4QsaKernels;

namespace dsl::qsa {

/// out [tokens, rows] BF16 = x [tokens, k] . weight [rows, k]^T (BF16), as the serving engine's projection computes it
/// (its cuBLASLt description and heuristic), so that equal inputs give equal bits.
void project(cublasLtHandle_t handle, const nv_bfloat16* weight, int rows, int k, const void* x, int tokens, void* out,
             cudaStream_t stream);

/// Block selection of `rows` query rows at positions p0 .. p0 + rows - 1, over the block keys of positions
/// [0, kv_len) (block_keys [kv_len / block, 128], every complete block from position 0).
struct SelectArgs {
    const nv_bfloat16* queries = nullptr;  ///< [rows, heads, 128]: raw projections, or final (normed + roped)
    bool raw_queries = true;               ///< apply the per-head RMSNorm (q_gain, eps) and rope first
    const float* q_gain = nullptr;
    float eps = 1e-6F;
    Qwen4QsaRope rope;                     ///< positions indexed by query row
    const nv_bfloat16* block_keys = nullptr;
    int rows = 0, p0 = 0, kv_len = 0, heads = 0, top_k = 0, block = 0;
};
[[nodiscard]] std::size_t select_workspace_bytes(const SelectArgs& a);
/// selected [rows, top_k / block + 1] INT32: each row's blocks, ascending, -1 padded.
void select(const SelectArgs& a, int* selected, std::byte* workspace, cudaStream_t stream);

/// Sparse attention of one window: T query rows at positions p0 .. p0 + T - 1 over keys [0, kv_len) (rows of
/// k / v kv_stride elements apart), each row attending to the keys of its selected blocks up to its own position.
struct AttentionArgs {
    const void* qkv = nullptr;  ///< [T, Hq + 2 Hkv, Hs] BF16
    const void* k = nullptr;
    const void* v = nullptr;
    int kv_stride = 0;
    const int* selected = nullptr;  ///< [T, top_k / block + 1]
    int T = 0, p0 = 0, kv_len = 0, Hq = 0, Hkv = 0, Hs = 0, top_k = 0, block = 0;
    float scale = 0.0F;
};
[[nodiscard]] std::size_t attention_workspace_bytes(const Qwen4QsaKernels& kernels, const AttentionArgs& a,
                                                    bool backward);
/// out [T, Hq, Hs] BF16, lse [Hq, T] FP32.
void attention_forward(const Qwen4QsaKernels& kernels, const AttentionArgs& a, void* out, void* lse,
                       std::byte* workspace, cudaStream_t stream);
/// dQ into the query section of dqkv [T, Hq + 2 Hkv, Hs]; dK / dV of every key added into the FP32 accumulators
/// [kv_len, Hkv, Hs]; then rows [p0, p0 + T) of the accumulators written to dqkv's K / V sections (complete once
/// every later window has run its backward).
void attention_backward(const Qwen4QsaKernels& kernels, const AttentionArgs& a, const void* out, const void* d_out,
                        const void* lse, void* dqkv, float* dk_accum, float* dv_accum, std::byte* workspace,
                        cudaStream_t stream);
/// Stack bytes of the sparse backward at `rows` rows over a 262,144-position history (the workspace, and the FP32
/// dK / dV of a window read from its own QKV), whatever the kernels' tile sizes.
[[nodiscard]] long attention_backward_stack_bound(long rows, long hq, long hkv, long hs, int top_k, int block);

}  // namespace dsl::qsa
