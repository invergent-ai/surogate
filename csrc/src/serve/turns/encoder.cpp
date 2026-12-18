// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Op for op as the reference encoder (shapes, dtypes and layouts included), so cuDNN, cuBLAS
// and SDPA see the same problems.
#include "encoder.h"

#include <cstdio>

namespace sinfer::turns {
namespace {

constexpr double kLayerNormEps = 1e-5;
constexpr int kRopePairs = kEncHeadDim / 2;

// apply_rotary_emb: interleaved pairs in fp32 against the bf16 table, back to the input dtype.
at::Tensor rotary(const at::Tensor& x, const at::Tensor& freqs) {
    const at::Tensor xs = x.to(at::kFloat).reshape({x.size(0), kEncRows, kEncHeads, kRopePairs, 2});
    const at::Tensor f = freqs.view({1, kEncRows, 1, kRopePairs, 2});
    const at::Tensor x0 = xs.select(-1, 0), x1 = xs.select(-1, 1);
    const at::Tensor f0 = f.select(-1, 0), f1 = f.select(-1, 1);
    const at::Tensor out = at::stack({at::sub(at::mul(x0, f0), at::mul(x1, f1)),
                                      at::add(at::mul(x1, f0), at::mul(x0, f1))}, -1);
    return out.flatten(3).to(x.scalar_type());
}

}  // namespace

at::Tensor Encoder::rope_table() {
    // precompute_freqs_cis(max_source_positions, head_dim, base), on the CPU.
    const at::Tensor exps = at::div(at::arange(0, kEncHeadDim, 2, at::TensorOptions().dtype(at::kLong))
                                        .slice(0, 0, kRopePairs).to(at::kFloat), kEncHeadDim);
    const at::Tensor inv = at::mul(at::reciprocal(at::pow(at::Scalar(kEncRopeBase), exps)), 1.0);
    const at::Tensor t = at::arange(kEncRopePositions, at::TensorOptions().dtype(at::kLong));
    const at::Tensor angles = at::outer(t, inv);
    const at::Tensor cis = at::polar(at::ones_like(angles), angles);
    return at::stack({at::real(cis), at::imag(cis)}, -1).to(at::kBFloat16);
}

Encoder::Encoder(const Checkpoint& ck, const at::Device& device) : device_(device) {
    const auto bf16 = at::kBFloat16;
    auto load = [&](const std::string& name, std::vector<int64_t> shape) {
        return ck.load("audio_encoder." + name, shape, bf16, device);
    };
    conv1_w_ = load("conv2d1.weight", {kEncConv, 1, 3, 3});
    conv1_b_ = load("conv2d1.bias", {kEncConv});
    conv2_w_ = load("conv2d2.weight", {kEncConv, kEncConv, 3, 3});
    conv2_b_ = load("conv2d2.bias", {kEncConv});
    conv3_w_ = load("conv2d3.weight", {kEncConv, kEncConv, 3, 3});
    conv3_b_ = load("conv2d3.bias", {kEncConv});
    conv_out_w_ = load("conv_out.weight", {kEncDim, kEncConv * (kMels / 8)});
    layers_.resize(kEncLayers);
    for (int i = 0; i < kEncLayers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        Layer& l = layers_[i];
        l.ln1_w = load(p + "self_attn_layer_norm.weight", {kEncDim});
        l.ln1_b = load(p + "self_attn_layer_norm.bias", {kEncDim});
        l.q_w = load(p + "self_attn.q_proj.weight", {kEncDim, kEncDim});
        l.q_b = load(p + "self_attn.q_proj.bias", {kEncDim});
        l.k_w = load(p + "self_attn.k_proj.weight", {kEncDim, kEncDim});
        l.k_b = load(p + "self_attn.k_proj.bias", {kEncDim});
        l.v_w = load(p + "self_attn.v_proj.weight", {kEncDim, kEncDim});
        l.v_b = load(p + "self_attn.v_proj.bias", {kEncDim});
        l.o_w = load(p + "self_attn.out_proj.weight", {kEncDim, kEncDim});
        l.o_b = load(p + "self_attn.out_proj.bias", {kEncDim});
        l.ln2_w = load(p + "final_layer_norm.weight", {kEncDim});
        l.ln2_b = load(p + "final_layer_norm.bias", {kEncDim});
        l.fc1_w = load(p + "fc1.weight", {kEncFfn, kEncDim});
        l.fc1_b = load(p + "fc1.bias", {kEncFfn});
        l.fc2_w = load(p + "fc2.weight", {kEncDim, kEncFfn});
        l.fc2_b = load(p + "fc2.bias", {kEncDim});
    }
    ln_post_w_ = load("ln_post.weight", {kEncDim});
    ln_post_b_ = load("ln_post.bias", {kEncDim});
    proj1_w_ = load("proj1.weight", {kEncDim, kEncDim});
    proj1_b_ = load("proj1.bias", {kEncDim});
    proj2_w_ = load("proj2.weight", {kHidden, kEncDim});
    proj2_b_ = load("proj2.bias", {kHidden});
    freqs_ = rope_table().slice(0, 0, kEncRows).to(device);
}

at::Tensor Encoder::forward(const at::Tensor& window, EncoderTrace* trace) const {
    return forward_batch(window.unsqueeze(0), trace).squeeze(0);
}

at::Tensor Encoder::forward_batch(const at::Tensor& windows, EncoderTrace* trace) const {
    return forward_features(windows.to(at::TensorOptions().device(device_).dtype(at::kBFloat16)), trace);
}

at::Tensor Encoder::forward_features(const at::Tensor& feats, EncoderTrace* trace) const {
    auto keep = [&](const char* name, const at::Tensor& t) {
        if (trace != nullptr) trace->tensors[name] = t.detach().clone();
    };
    // pack_audio_blocks: [128, 300] -> 3 blocks [3, 1, 128, 100] (a transposed view, as there),
    // the calls' blocks one after the other.
    const int64_t batch = feats.size(0);
    at::Tensor x =
        feats.transpose(1, 2).reshape({batch * kEncBlocks, kEncBlockFrames, kMels}).transpose(1, 2).unsqueeze(1);
    x = at::gelu(at::conv2d(x, conv1_w_, conv1_b_, {2, 2}, {1, 1}));
    x = at::gelu(at::conv2d(x, conv2_w_, conv2_b_, {2, 2}, {1, 1}));
    x = at::conv2d(x, conv3_w_, conv3_b_, {2, 2}, {1, 1});
    keep("enc_conv3_pre_gelu", x);
    x = at::gelu(x);
    // [3B, 480, 16, 13] -> [3B, 13, 7680] -> conv_out -> [B, 39, 1280]
    const int64_t f = x.size(2), t = x.size(3);
    x = x.permute({0, 3, 1, 2}).contiguous().view({batch * kEncBlocks, t, kEncConv * f});
    x = at::linear(x, conv_out_w_);
    keep("enc_conv_out", x);
    return transformer_batch(x.reshape({batch, kEncRows, kEncDim}), 0, trace);
}

at::Tensor Encoder::transformer(const at::Tensor& rows, int first_layer, EncoderTrace* trace) const {
    return transformer_batch(rows.unsqueeze(0), first_layer, trace).squeeze(0);
}

at::Tensor Encoder::transformer_batch(const at::Tensor& calls, int first_layer, EncoderTrace* trace) const {
    auto keep = [&](const char* name, const at::Tensor& t) {
        if (trace != nullptr) trace->tensors[name] = t.detach().clone();
    };
    // The rows of all calls [B * 39, 1280]: the GEMMs and norms see them at once, the attention
    // one 39-row segment per call.
    const int64_t batch = calls.size(0);
    at::Tensor h = calls.reshape({batch * kEncRows, kEncDim});
    const double scale = 1.0 / 8.0;  // head_dim ** -0.5
    for (int i = first_layer; i < kEncLayers; ++i) {
        const Layer& l = layers_[i];
        at::Tensor residual = h;
        at::Tensor a = at::layer_norm(h, {kEncDim}, l.ln1_w, l.ln1_b, kLayerNormEps);
        at::Tensor q = at::linear(a, l.q_w, l.q_b).reshape({batch, kEncRows, kEncHeads, kEncHeadDim});
        at::Tensor k = at::linear(a, l.k_w, l.k_b).reshape({batch, kEncRows, kEncHeads, kEncHeadDim});
        const at::Tensor v = at::linear(a, l.v_w, l.v_b).reshape({batch, kEncRows, kEncHeads, kEncHeadDim});
        q = rotary(q, freqs_);
        k = rotary(k, freqs_);
        // One 39-row segment per call, causal: _sdpa_varlen_attention's is_causal path.
        at::Tensor o = at::scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), {},
                                                        0.0, /*is_causal=*/true, scale);
        // The segments' outputs, concatenated in order.
        o = o.transpose(1, 2).contiguous();
        o = o.reshape({batch * kEncRows, -1}).contiguous();
        h = at::add(residual, at::linear(o, l.o_w, l.o_b));
        residual = h;
        a = at::layer_norm(h, {kEncDim}, l.ln2_w, l.ln2_b, kLayerNormEps);
        a = at::linear(at::gelu(at::linear(a, l.fc1_w, l.fc1_b)), l.fc2_w, l.fc2_b);
        h = at::add(residual, a);
        if (trace != nullptr && (i == 0 || i == 15 || i == 31)) {
            char name[16];
            std::snprintf(name, sizeof name, "enc_layer%02d", i);
            keep(name, h);
        }
    }
    h = at::layer_norm(h, {kEncDim}, ln_post_w_, ln_post_b_, kLayerNormEps);
    keep("enc_ln_post", h);
    h = at::linear(at::gelu(at::linear(h, proj1_w_, proj1_b_)), proj2_w_, proj2_b_);
    keep("enc_out", h);
    return h.view({batch, kEncRows, kHidden});
}

}  // namespace sinfer::turns
