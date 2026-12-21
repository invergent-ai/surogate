// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Sparse attention kernels over an indexer's selection (Triton, surogate/kernels/triton/qwen4_qsa.py), loaded from the
// JIT manifests: Qwen4's QSA (blocks of 4 positions) or NemoChonk-Nano's DSA (single positions).
#pragma once

#include <array>
#include <string>
#include <unordered_map>

#include <cuda_runtime.h>

#include "runtime/jit/jit_kernel.h"

class Qwen4QsaKernels {
public:
    Qwen4QsaKernels() = default;
    Qwen4QsaKernels(const Qwen4QsaKernels&) = delete;
    Qwen4QsaKernels& operator=(const Qwen4QsaKernels&) = delete;
    Qwen4QsaKernels(Qwen4QsaKernels&&) = default;
    Qwen4QsaKernels& operator=(Qwen4QsaKernels&&) = default;

    void load(const std::unordered_map<std::string, std::string>& manifests);
    [[nodiscard]] bool is_ready() const { return mKernels.size() == 4; }
    /// Query rows per forward / dQ program (each with every query head of one KV head).
    [[nodiscard]] int tile_rows() const;
    /// Keys per dK / dV program.
    [[nodiscard]] int key_tile() const;
    /// Positions per selected entry the kernels were compiled for (QSA 4, DSA 1).
    [[nodiscard]] int block() const;

    /// Pointers are device addresses; row r of the window sits at absolute position p0 + r.
    struct Args {
        const void* qkv = nullptr;     ///< [T, H + 2 HKV, D] BF16
        const void* k = nullptr;       ///< key rows kv_stride elements apart
        const void* v = nullptr;
        int kv_stride = 0;
        const void* mask = nullptr;    ///< [T, mask_stride] INT32
        int mask_stride = 0;
        int heads = 0;     ///< query heads (checked against the compiled kernels)
        int kv_heads = 0;
        int head_dim = 0;
        int T = 0;
        int p0 = 0;
        int kv_len = 0;
        int block = 0;     ///< positions per selected entry (checked against the compiled kernels)
        float scale = 0.0F;
    };
    void forward(const Args& a, const void* lists, const void* counts, int list_stride, void* out, void* lse,
                 cudaStream_t stream) const;
    /// dQ into the query section of dqkv [T, H + 2 HKV, D] BF16; dK / dV added into the FP32 accumulators
    /// [kv_len, HKV, D]; delta [H, T] FP32 scratch.
    void backward(const Args& a, const void* lists, const void* counts, int list_stride, const void* row_lists,
                  const void* row_offsets, const void* row_counts, int key_tiles, const void* out, const void* d_out,
                  const void* lse, void* delta, void* dqkv, void* dk_accum, void* dv_accum, cudaStream_t stream) const;

private:
    [[nodiscard]] int constant(const char* kernel, const char* name) const;
    void check_geometry(const Args& a) const;
    template <typename... Args>
    void launch(const char* name, dim3 grid, cudaStream_t stream, Args... args) const {
        std::array<void*, sizeof...(Args)> params{static_cast<void*>(&args)...};
        mKernels.at(name).launch_triton(grid, params.data(), static_cast<int>(params.size()), stream);
    }
    std::unordered_map<std::string, JitKernel> mKernels;
};
