// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Audio encoder of Realtime1-Mini-ATD: three stride-2 3x3 convolutions over 100-frame blocks,
// a linear projection to 1280, 32 pre-LN transformer layers with interleaved RoPE and causal
// attention over the 39 rows of a 300-frame window, then LayerNorm and a two-layer GELU head
// to 2560. The chunk's audio slots are rows 35..38.
#pragma once
#include "config.h"
#include "weights.h"

#include <ATen/ATen.h>

#include <map>
#include <string>
#include <vector>

namespace sinfer::turns {

/// Intermediate tensors kept for parity tests (names as in the golden data).
struct EncoderTrace {
    std::map<std::string, at::Tensor> tensors;
};

class Encoder {
public:
    Encoder(const Checkpoint& checkpoint, const at::Device& device);

    /// `window`: normalised log-mel [128, 300] fp32 (any device). Returns all 39 rows [39, 2560]
    /// in bf16 on the device; rows 35..38 are the chunk's audio slots.
    at::Tensor forward(const at::Tensor& window, EncoderTrace* trace = nullptr) const;

    /// `windows` [B, 128, 300]: one window per call. Returns [B, 39, 2560]. Trace tensors hold
    /// every call's rows.
    at::Tensor forward_batch(const at::Tensor& windows, EncoderTrace* trace = nullptr) const;

    /// forward_batch() from the windows in bf16 on the device [B, 128, 300]: the part without a
    /// host transfer, which StepGraphs captures.
    at::Tensor forward_features(const at::Tensor& features, EncoderTrace* trace = nullptr) const;

    /// The transformer and head from layer `first_layer` on: `rows` [39, 1280] bf16 on the device
    /// is the input of that layer (the conv front's output for layer 0). Returns [39, 2560].
    at::Tensor transformer(const at::Tensor& rows, int first_layer, EncoderTrace* trace = nullptr) const;

    /// transformer() for B calls: `calls` [B, 39, 1280]; returns [B, 39, 2560].
    at::Tensor transformer_batch(const at::Tensor& calls, int first_layer, EncoderTrace* trace = nullptr) const;

    /// The RoPE table, bf16 [32000, 32, 2], computed on the CPU as the reference does.
    static at::Tensor rope_table();

private:
    struct Layer {
        at::Tensor ln1_w, ln1_b, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
        at::Tensor ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
    };
    at::Device device_;
    at::Tensor conv1_w_, conv1_b_, conv2_w_, conv2_b_, conv3_w_, conv3_b_, conv_out_w_;
    std::vector<Layer> layers_;
    at::Tensor ln_post_w_, ln_post_b_, proj1_w_, proj1_b_, proj2_w_, proj2_b_;
    at::Tensor freqs_;  // [39, 32, 2] bf16 on the device
};

}  // namespace sinfer::turns
