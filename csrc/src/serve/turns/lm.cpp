// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Op for op as the reference (transformers 5.18/5.19 Qwen3.5 Gated DeltaNet, MLP and
// zero-centred RMSNorm; the checkpoint's gated attention and 1-D rotary; SDPA through
// transformers' sdpa_attention_forward), with the same shapes and dtypes, so the kernels see
// the same problems.
#include "lm.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace sinfer::turns {
namespace {

constexpr int kChunk = 64;  // chunk size of the gated delta rule

// Qwen3_5RMSNorm: fp32 normalisation times (1 + weight), back to the input dtype.
at::Tensor rms_norm(const at::Tensor& x, const at::Tensor& one_plus_w) {
    const at::Tensor xf = x.to(at::kFloat);
    const at::Tensor y = at::mul(xf, at::rsqrt(at::add(at::mean(at::pow(xf, 2), {-1}, true), kRmsEps)));
    return at::mul(y, one_plus_w).to(x.scalar_type());
}

at::Tensor one_plus(const at::Tensor& w) { return at::add(w.to(at::kFloat), 1.0); }

at::Tensor l2norm(const at::Tensor& x) {
    return at::mul(x, at::rsqrt(at::add(at::sum(at::mul(x, x), {-1}, true), 1e-6)));
}

at::Tensor rotate_half(const at::Tensor& x) {
    const int64_t half = x.size(-1) / 2;
    return at::cat({at::neg(x.slice(-1, half)), x.slice(-1, 0, half)}, -1);
}

}  // namespace

std::pair<at::Tensor, at::Tensor> chunk_gated_delta_rule(const at::Tensor& query_in, const at::Tensor& key_in,
                                                         const at::Tensor& value_in, const at::Tensor& g,
                                                         const at::Tensor& beta_in, const at::Tensor& initial_state) {
    const auto initial_dtype = query_in.scalar_type();
    const int64_t batch = key_in.size(0), seq = key_in.size(1), k_dim = key_in.size(3);
    const int64_t v_heads = value_in.size(2), v_dim = value_in.size(3);
    auto prep = [](const at::Tensor& x) {
        return x.transpose(1, 2).to(at::kFloat, false, false, at::MemoryFormat::Contiguous);
    };
    at::Tensor query = prep(query_in), key = prep(key_in), value = prep(value_in);
    at::Tensor beta = prep(beta_in), decay = prep(g);
    query = l2norm(query);
    key = l2norm(key);
    query = at::mul(query, std::pow(double(query.size(-1)), -0.5));

    const int64_t pad = (kChunk - seq % kChunk) % kChunk;
    query = at::constant_pad_nd(query, {0, 0, 0, pad}, 0);
    key = at::constant_pad_nd(key, {0, 0, 0, pad}, 0);
    value = at::constant_pad_nd(value, {0, 0, 0, pad}, 0);
    beta = at::constant_pad_nd(beta, {0, pad}, 0);
    decay = at::constant_pad_nd(decay, {0, pad}, 0);
    const int64_t chunks = (seq + pad) / kChunk;

    at::Tensor v_beta = at::mul(value, beta.unsqueeze(-1));
    at::Tensor k_beta = at::mul(key, beta.unsqueeze(-1));
    auto split = [](const at::Tensor& x) { return x.reshape({x.size(0), x.size(1), -1, kChunk, x.size(-1)}); };
    query = split(query);
    key = split(key);
    k_beta = split(k_beta);
    v_beta = split(v_beta);
    decay = decay.reshape({decay.size(0), decay.size(1), -1, kChunk});

    const at::Tensor upper = at::ones({kChunk, kChunk}, query.options().dtype(at::kBool)).triu(1);
    const at::Tensor cum = decay.cumsum(3);
    const at::Tensor pairwise =
        at::sub(cum.unsqueeze(4), cum.unsqueeze(3)).masked_fill(upper, -std::numeric_limits<double>::infinity()).exp();
    const at::Tensor ut = at::mul(at::matmul(k_beta, key.transpose(-1, -2)), pairwise);
    const at::Tensor intra = at::mul(at::matmul(query, key.transpose(-1, -2)), pairwise);
    const at::Tensor decayed_k_beta = at::mul(k_beta, cum.exp().unsqueeze(-1));
    const at::Tensor new_values = at::linalg_solve_triangular(ut, v_beta, /*upper=*/false, /*left=*/true,
                                                              /*unitriangular=*/true);
    const at::Tensor k_cumdecay = at::linalg_solve_triangular(ut, decayed_k_beta, false, true, true);

    at::Tensor state = initial_state.defined()
                           ? initial_state.to(new_values)
                           : at::zeros({batch, v_heads, k_dim, v_dim}, new_values.options());
    at::Tensor out = at::zeros_like(new_values);
    query = at::mul(query, cum.exp().unsqueeze(-1));
    key = at::mul(key, at::sub(cum.slice(-1, kChunk - 1), cum).exp().unsqueeze(-1));
    const at::Tensor chunk_decay = cum.select(-1, kChunk - 1).exp().unsqueeze(-1).unsqueeze(-1);
    for (int64_t i = 0; i < chunks; ++i) {
        const at::Tensor v_new = at::sub(new_values.select(2, i), at::matmul(k_cumdecay.select(2, i), state));
        const at::Tensor inter = at::matmul(query.select(2, i), state);
        out.select(2, i).copy_(at::add(inter, at::matmul(intra.select(2, i), v_new)));
        state = at::add(at::mul(state, chunk_decay.select(2, i)), at::matmul(key.select(2, i).transpose(-1, -2), v_new));
    }
    out = out.reshape({batch, v_heads, -1, v_dim}).slice(2, 0, seq);
    out = out.transpose(1, 2).to(initial_dtype, false, false, at::MemoryFormat::Contiguous);
    return {out, state};
}

at::Tensor LanguageModel::inv_freq(const at::Device& device) {
    const at::Tensor exps = at::div(at::arange(0, kRotaryDim, 2, at::TensorOptions().dtype(at::kLong))
                                        .to(at::TensorOptions().device(device).dtype(at::kFloat)),
                                    kRotaryDim);
    return at::mul(at::reciprocal(at::pow(at::Scalar(kRopeTheta), exps)), 1.0);
}

LanguageModel::LanguageModel(const Checkpoint& ck, const ModelConfig& config, const at::Device& device)
    : device_(device) {
    const auto bf16 = at::kBFloat16;
    auto load = [&](const std::string& name, std::vector<int64_t> shape) {
        return ck.load("model.language_model." + name, shape, bf16, device);
    };
    layers_.resize(kLayers);
    for (int i = 0; i < kLayers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        Layer& l = layers_[i];
        l.ln_in = one_plus(load(p + "input_layernorm.weight", {kHidden}));
        l.ln_post = one_plus(load(p + "post_attention_layernorm.weight", {kHidden}));
        l.gate_w = load(p + "mlp.gate_proj.weight", {kIntermediate, kHidden});
        l.up_w = load(p + "mlp.up_proj.weight", {kIntermediate, kHidden});
        l.down_w = load(p + "mlp.down_proj.weight", {kHidden, kIntermediate});
        if (is_attention_layer(i)) {
            Attention a;
            a.q_w = load(p + "self_attn.q_proj.weight", {kHeads * kHeadDim * 2, kHidden});
            a.k_w = load(p + "self_attn.k_proj.weight", {kKvHeads * kHeadDim, kHidden});
            a.v_w = load(p + "self_attn.v_proj.weight", {kKvHeads * kHeadDim, kHidden});
            a.o_w = load(p + "self_attn.o_proj.weight", {kHidden, kHeads * kHeadDim});
            a.q_norm = one_plus(load(p + "self_attn.q_norm.weight", {kHeadDim}));
            a.k_norm = one_plus(load(p + "self_attn.k_norm.weight", {kHeadDim}));
            l.slot = int(attention_.size());
            attention_.push_back(std::move(a));
        } else {
            Linear g;
            const int64_t value_dim = int64_t(kLinValueHeads) * kLinValueDim;
            g.qkv_w = load(p + "linear_attn.in_proj_qkv.weight", {kConvDim, kHidden});
            g.z_w = load(p + "linear_attn.in_proj_z.weight", {value_dim, kHidden});
            g.b_w = load(p + "linear_attn.in_proj_b.weight", {kLinValueHeads, kHidden});
            g.a_w = load(p + "linear_attn.in_proj_a.weight", {kLinValueHeads, kHidden});
            g.conv_w = load(p + "linear_attn.conv1d.weight", {kConvDim, 1, kConvKernel});
            // -A_log.float().exp(), a constant of the layer.
            g.neg_a = at::neg(at::exp(load(p + "linear_attn.A_log", {kLinValueHeads}).to(at::kFloat)));
            g.dt_bias = load(p + "linear_attn.dt_bias", {kLinValueHeads});
            g.norm_w = load(p + "linear_attn.norm.weight", {kLinValueDim});
            g.out_w = load(p + "linear_attn.out_proj.weight", {kHidden, value_dim});
            l.slot = int(linear_.size());
            linear_.push_back(std::move(g));
        }
    }
    final_norm_ = one_plus(load("norm.weight", {kHidden}));

    // Only a handful of embedding rows are ever looked up: keep those, not the 1.3 GB table.
    std::vector<int64_t> ids(config.turn_ids.begin(), config.turn_ids.end());
    for (int64_t id : {config.turn_slot, config.audio_start, config.audio_pad, config.audio_end, config.playing,
                       config.idle}) {
        if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
    }
    for (std::size_t i = 0; i < ids.size(); ++i) table_row_[ids[i]] = int64_t(i);
    const std::string embed = "model.language_model.embed_tokens.weight";
    if (ck.entry(embed).shape != std::vector<int64_t>{kVocab, kHidden}) {
        throw std::runtime_error("checkpoint tensor " + embed + " is not [252288, 2560]");
    }
    table_ = ck.rows(embed, ids, kHidden, bf16, device);
    head_ = table_.slice(0, 0, kTurnClasses).contiguous();
    inv_freq_ = inv_freq(device);
}

LmState LanguageModel::new_state(int64_t capacity) const {
    LmState s;
    const auto bf16 = at::TensorOptions().device(device_).dtype(at::kBFloat16);
    for (int i = 0; i < kLinearLayers; ++i) {
        s.conv.push_back(at::zeros({1, kConvDim, kConvKernel}, bf16));
        s.rec.push_back(at::zeros({1, kLinValueHeads, kLinKeyDim, kLinValueDim}, bf16.dtype(at::kFloat)));
    }
    for (int i = 0; i < kAttentionLayers; ++i) {
        s.k.push_back(at::empty({1, kKvHeads, capacity, kHeadDim}, bf16));
        s.v.push_back(at::empty({1, kKvHeads, capacity, kHeadDim}, bf16));
    }
    s.capacity = capacity;
    return s;
}

at::Tensor LanguageModel::embed(const std::array<int64_t, kTokensPerChunk>& ids, const at::Tensor& audio) const {
    std::vector<int64_t> rows;
    for (int64_t id : ids) {
        const auto it = table_row_.find(id);
        if (it == table_row_.end()) throw std::logic_error("embed: token id " + std::to_string(id) + " not kept");
        rows.push_back(it->second);
    }
    const at::Tensor index = at::tensor(rows, at::TensorOptions().dtype(at::kLong)).to(device_);
    at::Tensor x = at::embedding(table_, index).unsqueeze(0);  // [1, 8, 2560]
    x.select(0, 0).slice(0, 2, 2 + kAudioSlots).copy_(audio.to(x.scalar_type()));
    return x;
}

at::Tensor LanguageModel::gdn(const at::Tensor& x, const Linear& w, LmState& state, int slot) const {
    const int64_t batch = x.size(0), seq = x.size(1);
    at::Tensor mixed = at::linear(x, w.qkv_w).transpose(1, 2);  // [1, 8192, 8]
    const at::Tensor z = at::linear(x, w.z_w).reshape({batch, seq, -1, kLinValueDim});
    const at::Tensor b = at::linear(x, w.b_w);
    const at::Tensor a = at::linear(x, w.a_w);

    // cache.update_conv_state, then causal_conv1d_fn over the cached columns and the new ones.
    at::Tensor& conv_state = state.conv[slot];
    at::Tensor full;
    if (state.length == 0) {
        full = mixed;  // seq 8 >= kernel 4: no padding
    } else {
        full = at::cat({conv_state, mixed}, -1);
    }
    conv_state.copy_(full.slice(-1, full.size(-1) - kConvKernel));
    const int64_t full_len = full.size(-1);
    at::Tensor conv = at::conv1d(full.to(w.conv_w.scalar_type()), w.conv_w, {}, {1}, {kConvKernel - 1}, {1}, kConvDim)
                          .slice(-1, 0, full_len);
    conv = at::silu(conv).to(full.scalar_type());
    mixed = conv.slice(-1, full_len - seq).transpose(1, 2);  // [1, 8, 8192]

    const int64_t key_dim = int64_t(kLinKeyHeads) * kLinKeyDim;
    at::Tensor query = mixed.slice(-1, 0, key_dim).reshape({batch, seq, -1, kLinKeyDim});
    at::Tensor key = mixed.slice(-1, key_dim, 2 * key_dim).reshape({batch, seq, -1, kLinKeyDim});
    const at::Tensor value = mixed.slice(-1, 2 * key_dim).reshape({batch, seq, -1, kLinValueDim});
    const at::Tensor beta = at::sigmoid(b);
    const at::Tensor g = at::mul(w.neg_a, at::softplus(at::add(a.to(at::kFloat), w.dt_bias)));
    query = query.repeat_interleave(kLinValueHeads / kLinKeyHeads, 2);
    key = key.repeat_interleave(kLinValueHeads / kLinKeyHeads, 2);

    auto [core, last] = chunk_gated_delta_rule(query, key, value, g, beta,
                                               state.length == 0 ? at::Tensor() : state.rec[slot]);
    state.rec[slot].copy_(last);

    // Qwen3_5RMSNormGated over head_v_dim, then out_proj.
    const at::Tensor c = core.reshape({-1, kLinValueDim});
    const at::Tensor zz = z.reshape({-1, kLinValueDim});
    const at::Tensor cf = c.to(at::kFloat);
    at::Tensor y = at::mul(cf, at::rsqrt(at::add(at::mean(at::pow(cf, 2), {-1}, true), kRmsEps)));
    y = at::mul(w.norm_w, y.to(c.scalar_type()));
    y = at::mul(y, at::silu(zz.to(at::kFloat))).to(c.scalar_type());
    return at::linear(y.reshape({batch, seq, -1}), w.out_w);
}

at::Tensor LanguageModel::attend(const at::Tensor& x, const Attention& w, LmState& state, int slot,
                                 const at::Tensor& cos, const at::Tensor& sin) const {
    const int64_t batch = x.size(0), seq = x.size(1);
    const auto chunks = at::linear(x, w.q_w).view({batch, seq, -1, kHeadDim * 2}).chunk(2, -1);
    const at::Tensor gate = chunks[1].reshape({batch, seq, -1});
    at::Tensor q = chunks[0].reshape({batch, seq, -1}).view({batch, seq, -1, kHeadDim});
    at::Tensor k = at::linear(x, w.k_w).view({batch, seq, -1, kHeadDim});
    q = rms_norm(q, w.q_norm).transpose(1, 2);
    k = rms_norm(k, w.k_norm).transpose(1, 2);
    const at::Tensor v = at::linear(x, w.v_w).view({batch, seq, -1, kHeadDim}).transpose(1, 2);

    // apply_rotary_pos_emb on the first 64 dims, in bf16.
    const at::Tensor c = cos.unsqueeze(1), s = sin.unsqueeze(1);
    auto rope = [&](const at::Tensor& t) {
        const at::Tensor rot = t.slice(-1, 0, kRotaryDim), pass = t.slice(-1, kRotaryDim);
        return at::cat({at::add(at::mul(rot, c), at::mul(rotate_half(rot), s)), pass}, -1);
    };
    q = rope(q);
    k = rope(k);

    const int64_t past = state.length;
    if (past + seq > state.capacity) throw std::runtime_error("turns: context longer than the KV capacity");
    state.k[slot].slice(2, past, past + seq).copy_(k);
    state.v[slot].slice(2, past, past + seq).copy_(v);
    const double scale = std::pow(double(kHeadDim), -0.5);
    at::Tensor out;
    if (past == 0) {
        // No cached tokens: no mask, is_causal, GQA inside SDPA (use_gqa_in_sdpa).
        out = at::scaled_dot_product_attention(q, k.contiguous(), v.contiguous(), {}, 0.0, /*is_causal=*/true, scale,
                                               /*enable_gqa=*/true);
    } else {
        // A boolean causal mask over the cache and repeat_kv to 16 heads.
        const int64_t kv_len = past + seq;
        const auto opts = at::TensorOptions().device(device_).dtype(at::kLong);
        const at::Tensor mask = at::le(at::arange(kv_len, opts).unsqueeze(0), at::add(at::arange(seq, opts), past).unsqueeze(1))
                                    .view({1, 1, seq, kv_len});
        const int64_t rep = kHeads / kKvHeads;
        auto repeat_kv = [&](const at::Tensor& t) {
            return t.slice(2, 0, kv_len).unsqueeze(2).expand({batch, kKvHeads, rep, kv_len, kHeadDim})
                .reshape({batch, kHeads, kv_len, kHeadDim});
        };
        out = at::scaled_dot_product_attention(q, repeat_kv(state.k[slot]), repeat_kv(state.v[slot]), mask, 0.0,
                                               /*is_causal=*/false, scale);
    }
    out = out.transpose(1, 2).contiguous().reshape({batch, seq, -1}).contiguous();
    out = at::mul(out, at::sigmoid(gate));
    return at::linear(out, w.o_w);
}

at::Tensor LanguageModel::step(const at::Tensor& embeds, LmState& state, LmTrace* trace) const {
    const int64_t seq = embeds.size(1);
    // FishAtdRotaryEmbedding for positions length .. length + 7.
    const at::Tensor positions =
        at::add(at::arange(seq, at::TensorOptions().device(device_).dtype(at::kLong)), state.length).view({1, -1});
    const at::Tensor freqs =
        at::matmul(inv_freq_.unsqueeze(0).unsqueeze(-1).to(at::kFloat).expand({1, -1, 1}),
                   positions.unsqueeze(1).to(at::kFloat))
            .transpose(1, 2);
    const at::Tensor emb = at::cat({freqs, freqs}, -1);
    const at::Tensor cos = emb.cos().to(embeds.scalar_type()), sin = emb.sin().to(embeds.scalar_type());

    at::Tensor h = embeds;
    for (int i = 0; i < kLayers; ++i) {
        const Layer& l = layers_[i];
        at::Tensor residual = h;
        at::Tensor x = rms_norm(h, l.ln_in);
        x = is_attention_layer(i) ? attend(x, attention_[l.slot], state, l.slot, cos, sin)
                                  : gdn(x, linear_[l.slot], state, l.slot);
        h = at::add(residual, x);
        residual = h;
        x = rms_norm(h, l.ln_post);
        x = at::linear(at::mul(at::silu(at::linear(x, l.gate_w)), at::linear(x, l.up_w)), l.down_w);
        h = at::add(residual, x);
        if (trace != nullptr) {
            char name[16];
            std::snprintf(name, sizeof name, "lm_layer%02d", i);
            trace->tensors[name] = h.select(0, 0).clone();
        }
    }
    state.length += seq;
    h = rms_norm(h, final_norm_);
    if (trace != nullptr) trace->tensors["lm_norm"] = h.select(0, 0).clone();
    return at::linear(h.slice(1, seq - 1), head_).to(at::kFloat).view({kTurnClasses});
}

}  // namespace sinfer::turns
