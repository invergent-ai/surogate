// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The gated delta rule of a Gated DeltaNet layer for a step of several calls, in one launch: each
// call's recurrent state is read from its slot of the pool and written back in place. It computes
// what chunk_gated_delta_rule (lm.h) computes, the reference's chunked form, as the recurrence it
// unrolls, token by token, in FP32: the queries and keys L2-normalised, the queries scaled by
// 1/sqrt(128), then per value head h (its query and key head h / 2) and token t
//
//   S     = exp(g[t]) * S
//   delta = beta[t] * (v[t] - S^T k[t])
//   S     = S + k[t] delta^T
//   o[t]  = S^T q[t]
//
// with S [128 keys, 128 values]. The outputs are rounded to BF16. Its sums run in another order
// than the chunked form's matrix products and triangular solves, so the outputs can differ from
// it in their last bits.
#pragma once
#include <cstdint>

namespace sinfer::turns {

// The geometry the kernel is built for: tokens per call, key and value heads, head size.
constexpr int kDeltaRuleSeq = 8, kDeltaRuleKeyHeads = 16, kDeltaRuleValueHeads = 32, kDeltaRuleDim = 128;

struct DeltaRule {
    // The convolution's outputs [B, 8, 8192] bf16 at these element strides (batch, token, channel):
    // queries in channels 0 .. 2047 (16 heads), keys 2048 .. 4095, values 4096 .. 8191 (32 heads).
    const void* mixed = nullptr;
    int64_t mixed_stride_b = 0, mixed_stride_t = 0, mixed_stride_c = 0;
    const float* g = nullptr;      // [B, 8, 32] fp32: the log decays
    const void* beta = nullptr;    // [B, 8, 32] bf16
    float* state = nullptr;        // a layer's pool states [slots, 32, 128 keys, 128 values] fp32
    const int64_t* slots = nullptr;       // [B] the calls' slots
    const int64_t* fresh_rows = nullptr;  // [fresh] rows whose context is fresh: they start from zero
    int fresh = 0;
    bool all_fresh = false;        // every row starts from zero
    void* out = nullptr;           // [B, 8, 32, 128] bf16
    int batch = 0;
};

/// Whether the kernel has an image for the current device (built for its architecture).
bool delta_rule_supported();

/// Launches it on `stream` (a cudaStream_t). Throws std::runtime_error on a launch error.
void delta_rule(const DeltaRule& d, void* stream);

}  // namespace sinfer::turns
