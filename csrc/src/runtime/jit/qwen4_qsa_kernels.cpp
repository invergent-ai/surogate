// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
#include "runtime/jit/qwen4_qsa_kernels.h"

#include <stdexcept>

namespace {
constexpr std::array Names = {"qsa_fwd", "qsa_delta", "qsa_dq", "qsa_dkdv"};
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string("sparse attention (QSA / DSA): ") + message);
}
}  // namespace

void Qwen4QsaKernels::load(const std::unordered_map<std::string, std::string>& manifests) {
    for (const auto* name : Names)
        if (auto it = manifests.find(name); it != manifests.end())
            mKernels.insert_or_assign(name, JitKernel::load_manifest(it->second));
    require(mKernels.empty() || is_ready(), "incomplete kernel manifests");
}

int Qwen4QsaKernels::constant(const char* kernel, const char* name) const {
    require(is_ready(), "kernels not compiled (compile_jit_kernels() with an IR that uses QSA or DSA attention)");
    const int value = mKernels.at(kernel).meta().const_int(name, -1);
    require(value > 0, "a kernel manifest lacks its tile constants");
    return value;
}

int Qwen4QsaKernels::tile_rows() const { return constant("qsa_fwd", "R"); }

int Qwen4QsaKernels::key_tile() const { return constant("qsa_dkdv", "BKT"); }

int Qwen4QsaKernels::block() const { return constant("qsa_fwd", "BLOCK"); }

void Qwen4QsaKernels::check_geometry(const Args& a) const {
    require(a.heads == constant("qsa_fwd", "H") && a.kv_heads == constant("qsa_fwd", "HKV") &&
                a.head_dim == constant("qsa_fwd", "D") && a.block == block() && a.block == constant("qsa_dkdv", "BLOCK"),
            "the attention geometry (or the selection's block) differs from the compiled kernels");
    require(a.T % tile_rows() == 0, "the window's rows must fill whole tiles");
}

void Qwen4QsaKernels::forward(const Args& a, const void* lists, const void* counts, int list_stride, void* out,
                              void* lse, cudaStream_t stream) const {
    check_geometry(a);
    const int R = tile_rows();
    launch("qsa_fwd", dim3(a.T / R, a.kv_heads), stream, a.qkv, a.k, a.v, a.mask, lists, counts, out, lse, a.T, a.p0,
           a.kv_stride, a.mask_stride, list_stride, a.scale);
}

void Qwen4QsaKernels::backward(const Args& a, const void* lists, const void* counts, int list_stride,
                               const void* row_lists, const void* row_offsets, const void* row_counts, int key_tiles,
                               const void* out, const void* d_out, const void* lse, void* delta, void* dqkv,
                               void* dk_accum, void* dv_accum, cudaStream_t stream) const {
    check_geometry(a);
    const int R = tile_rows();
    const int hkv = a.kv_heads;
    launch("qsa_delta", dim3(a.T), stream, out, d_out, delta, a.T);
    launch("qsa_dq", dim3(a.T / R, hkv), stream, a.qkv, a.k, a.v, a.mask, lists, counts, d_out, lse,
           static_cast<const void*>(delta), dqkv, a.T, a.p0, a.kv_stride, a.mask_stride, list_stride, a.scale);
    if (key_tiles > 0) {
        launch("qsa_dkdv", dim3(key_tiles, hkv), stream, a.qkv, a.k, a.v, a.mask, row_lists, row_offsets, row_counts,
               d_out, lse, static_cast<const void*>(delta), dk_accum, dv_accum, a.T, a.p0, a.kv_len, a.kv_stride,
               a.mask_stride, a.scale);
    }
}
