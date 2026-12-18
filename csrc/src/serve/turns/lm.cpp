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
    const std::string embed = kEmbedTable;
    if (ck.entry(embed).shape != std::vector<int64_t>{kVocab, kHidden}) {
        throw std::runtime_error("checkpoint tensor " + embed + " is not [252288, 2560]");
    }
    table_ = ck.rows(embed, ids, kHidden, bf16, device);
    head_ = table_.slice(0, 0, kTurnClasses).contiguous();
    inv_freq_ = inv_freq(device);
}

LmPool LanguageModel::new_pool(int64_t slots, int64_t capacity) const {
    if (slots < 1) throw std::invalid_argument("a context pool needs at least one slot");
    LmPool p;
    const auto bf16 = at::TensorOptions().device(device_).dtype(at::kBFloat16);
    for (int i = 0; i < kLinearLayers; ++i) {
        p.conv.push_back(at::zeros({slots, kConvDim, kConvKernel}, bf16));
        p.rec.push_back(at::zeros({slots, kLinValueHeads, kLinKeyDim, kLinValueDim}, bf16.dtype(at::kFloat)));
    }
    for (int i = 0; i < kAttentionLayers; ++i) {
        p.k.push_back(at::empty({slots, kKvHeads, capacity, kHeadDim}, bf16));
        p.v.push_back(at::empty({slots, kKvHeads, capacity, kHeadDim}, bf16));
    }
    p.slots = slots;
    p.capacity = capacity;
    return p;
}

LmState pool_state(const LmPool& pool, int64_t slot) {
    if (slot < 0 || slot >= pool.slots) throw std::out_of_range("context slot " + std::to_string(slot));
    LmState s;
    const auto row = [&](const at::Tensor& t) { return t.slice(0, slot, slot + 1); };
    for (const auto& t : pool.conv) s.conv.push_back(row(t));
    for (const auto& t : pool.rec) s.rec.push_back(row(t));
    for (const auto& t : pool.k) s.k.push_back(row(t));
    for (const auto& t : pool.v) s.v.push_back(row(t));
    s.capacity = pool.capacity;
    s.pool = &pool;
    s.slot = slot;
    return s;
}

LmState LanguageModel::new_state(int64_t capacity) const {
    auto pool = std::make_shared<LmPool>(new_pool(1, capacity));
    LmState s = pool_state(*pool, 0);
    s.owned = std::move(pool);
    return s;
}

at::Tensor LanguageModel::embed(const std::array<int64_t, kTokensPerChunk>& ids, const at::Tensor& audio) const {
    return embed(std::vector<std::array<int64_t, kTokensPerChunk>>{ids}, audio.unsqueeze(0));
}

at::Tensor LanguageModel::embed(const std::vector<std::array<int64_t, kTokensPerChunk>>& ids,
                                const at::Tensor& audio) const {
    return embed_from_rows(embed_rows(ids).to(device_), audio);
}

at::Tensor LanguageModel::embed_rows(const std::vector<std::array<int64_t, kTokensPerChunk>>& ids) const {
    std::vector<int64_t> rows;
    for (const auto& chunk : ids) {
        for (int64_t id : chunk) {
            const auto it = table_row_.find(id);
            if (it == table_row_.end()) throw std::logic_error("embed: token id " + std::to_string(id) + " not kept");
            rows.push_back(it->second);
        }
    }
    return at::tensor(rows, at::TensorOptions().dtype(at::kLong));
}

at::Tensor LanguageModel::embed_from_rows(const at::Tensor& rows, const at::Tensor& audio) const {
    const int64_t batch = audio.size(0);
    at::Tensor x = at::embedding(table_, rows).view({batch, kTokensPerChunk, kHidden});  // [B, 8, 2560]
    x.slice(1, 2, 2 + kAudioSlots).copy_(audio.to(x.scalar_type()));
    return x;
}

at::Tensor LanguageModel::gdn(const at::Tensor& x, const Linear& w, Batch& calls, int slot) const {
    const int64_t batch = x.size(0), seq = x.size(1);
    at::Tensor mixed = at::linear(x, w.qkv_w).transpose(1, 2);  // [B, 8192, 8]
    const at::Tensor z = at::linear(x, w.z_w).reshape({batch, seq, -1, kLinValueDim});
    const at::Tensor b = at::linear(x, w.b_w);
    const at::Tensor a = at::linear(x, w.a_w);

    // The rows' states: a single call's own views; a batch's gathered from the pool, with the
    // fresh rows' zeroed, which is what a fresh state holds.
    LmState& first = *calls.states[0];
    auto gather = [&](bool rec) {
        if (!calls.by_index) return (rec ? first.rec : first.conv)[slot];
        at::Tensor rows = (rec ? calls.pool->rec : calls.pool->conv)[slot].index_select(0, calls.index);
        if (calls.any_fresh) rows.index_fill_(0, calls.fresh_rows, 0);
        return rows;
    };
    auto scatter = [&](bool rec, const at::Tensor& rows) {
        if (!calls.by_index) (rec ? first.rec : first.conv)[slot].copy_(rows);
        else (rec ? calls.pool->rec : calls.pool->conv)[slot].index_copy_(0, calls.index, rows);
    };

    // cache.update_conv_state, then causal_conv1d_fn over the cached columns and the new ones. A
    // fresh row's zero columns change none of its outputs: the convolution pads with zeros.
    at::Tensor full;
    if (calls.all_fresh) {
        full = mixed;  // seq 8 >= kernel 4: no padding
    } else {
        full = at::cat({gather(false), mixed}, -1);
    }
    scatter(false, full.slice(-1, full.size(-1) - kConvKernel));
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

    auto [core, last] = chunk_gated_delta_rule(
        query, key, value, g, beta,
        calls.all_fresh ? at::Tensor() : gather(true));
    scatter(true, last);

    // Qwen3_5RMSNormGated over head_v_dim, then out_proj.
    const at::Tensor c = core.reshape({-1, kLinValueDim});
    const at::Tensor zz = z.reshape({-1, kLinValueDim});
    const at::Tensor cf = c.to(at::kFloat);
    at::Tensor y = at::mul(cf, at::rsqrt(at::add(at::mean(at::pow(cf, 2), {-1}, true), kRmsEps)));
    y = at::mul(w.norm_w, y.to(c.scalar_type()));
    y = at::mul(y, at::silu(zz.to(at::kFloat))).to(c.scalar_type());
    return at::linear(y.reshape({batch, seq, -1}), w.out_w);
}

LanguageModel::Batch LanguageModel::batch(const std::vector<LmState*>& states, int64_t seq,
                                          const at::Tensor& index) const {
    const int64_t size = int64_t(states.size());
    Batch calls{states, size};
    calls.by_index = index.defined() || size > 1;
    const auto longs = at::TensorOptions().device(device_).dtype(at::kLong);
    std::vector<int64_t> slots, fresh;
    for (int64_t r = 0; r < size; ++r) {
        const LmState& state = *states[std::size_t(r)];
        calls.lengths.push_back(state.length);
        slots.push_back(state.slot);
        if (state.length == 0) fresh.push_back(r);
        if (state.length + seq > state.capacity) throw std::runtime_error("turns: context longer than the KV capacity");
    }
    calls.all_fresh = int64_t(fresh.size()) == size;
    calls.any_fresh = !fresh.empty();
    if (calls.by_index) {
        calls.pool = states[0]->pool;
        std::vector<int64_t> sorted = slots;
        std::sort(sorted.begin(), sorted.end());
        for (const LmState* state : states) {
            if (state->pool == nullptr || state->pool != calls.pool)
                throw std::invalid_argument("turns: the calls of a batch must hold slots of one pool");
        }
        if (!calls.pool->shared_rows && std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw std::invalid_argument("turns: a batch holds a slot twice");
        calls.index = index.defined() ? index : at::tensor(slots, at::TensorOptions().dtype(at::kLong)).to(device_);
        if (calls.any_fresh && !calls.all_fresh)
            calls.fresh_rows = at::tensor(fresh, at::TensorOptions().dtype(at::kLong)).to(device_);
    }
    // One continuing call: its causal mask over the cache, as the reference builds it. Several
    // calls: row i of a call sees the cached tokens and its own first i + 1, so only the last
    // seq x seq block of its scores is masked.
    if (size == 1 && calls.lengths[0] > 0) {
        const int64_t past = calls.lengths[0], kv_len = past + seq;
        calls.masks.push_back(
            at::le(at::arange(kv_len, longs).unsqueeze(0), at::add(at::arange(seq, longs), past).unsqueeze(1))
                .view({1, 1, seq, kv_len}));
    } else if (size > 1 && !calls.all_fresh) {
        calls.tail = at::full({seq, seq}, -std::numeric_limits<float>::infinity(),
                              at::TensorOptions().device(device_).dtype(at::kFloat))
                         .triu(1);
    }
    return calls;
}

void LanguageModel::rotary(Flow& f, int64_t batch, int64_t seq, int64_t length, const at::Tensor& lengths) const {
    const auto longs = at::TensorOptions().device(device_).dtype(at::kLong);
    const at::Tensor positions = !lengths.defined()
                                     ? at::add(at::arange(seq, longs), length).view({1, -1})
                                     : at::add(at::arange(seq, longs).unsqueeze(0), lengths.unsqueeze(1));
    const at::Tensor freqs =
        at::matmul(inv_freq_.unsqueeze(0).unsqueeze(-1).to(at::kFloat).expand({batch, -1, 1}),
                   positions.unsqueeze(1).to(at::kFloat))
            .transpose(1, 2);
    const at::Tensor emb = at::cat({freqs, freqs}, -1);
    f.cos = emb.cos().to(at::kBFloat16);
    f.sin = emb.sin().to(at::kBFloat16);
}

void LanguageModel::segment(int s, Flow& f, Batch& calls, LmTrace* trace) const {
    const auto keep = [&](int layer, const at::Tensor& h) {
        if (trace == nullptr) return;
        char name[16];
        std::snprintf(name, sizeof name, "lm_layer%02d", layer);
        trace->tensors[name] = h.select(0, 0).clone();
    };
    // The MLP half of layer i.
    const auto mlp = [&](int i, const at::Tensor& h) {
        const Layer& l = layers_[std::size_t(i)];
        const at::Tensor x = rms_norm(h, l.ln_post);
        const at::Tensor out = at::add(h, at::linear(at::mul(at::silu(at::linear(x, l.gate_w)), at::linear(x, l.up_w)),
                                                     l.down_w));
        keep(i, out);
        return out;
    };
    at::Tensor h;
    int first = 0;
    if (s == 0) {
        h = f.h;
    } else {
        // Attention layer s - 1 after its core: the gated output projection, the residual, the MLP.
        const int layer = s * kFullAttentionInterval - 1;
        const Attention& w = attention_[std::size_t(layers_[std::size_t(layer)].slot)];
        const int64_t batch = f.residual.size(0), seq = f.residual.size(1);
        at::Tensor out = f.attn.transpose(1, 2).contiguous().reshape({batch, seq, -1}).contiguous();
        out = at::mul(out, at::sigmoid(f.gate));
        h = mlp(layer, at::add(f.residual, at::linear(out, w.o_w)));
        first = layer + 1;
    }
    for (int i = first; i < kLayers; ++i) {
        const Layer& l = layers_[std::size_t(i)];
        if (!is_attention_layer(i)) {
            h = mlp(i, at::add(h, gdn(rms_norm(h, l.ln_in), linear_[std::size_t(l.slot)], calls, l.slot)));
            continue;
        }
        // Attention layer i up to its core.
        const Attention& w = attention_[std::size_t(l.slot)];
        const at::Tensor x = rms_norm(h, l.ln_in);
        const int64_t batch = x.size(0), seq = x.size(1);
        const auto chunks = at::linear(x, w.q_w).view({batch, seq, -1, kHeadDim * 2}).chunk(2, -1);
        f.gate = chunks[1].reshape({batch, seq, -1});
        at::Tensor q = chunks[0].reshape({batch, seq, -1}).view({batch, seq, -1, kHeadDim});
        at::Tensor k = at::linear(x, w.k_w).view({batch, seq, -1, kHeadDim});
        q = rms_norm(q, w.q_norm).transpose(1, 2);
        k = rms_norm(k, w.k_norm).transpose(1, 2);
        f.v = at::linear(x, w.v_w).view({batch, seq, -1, kHeadDim}).transpose(1, 2);
        // apply_rotary_pos_emb on the first 64 dims, in bf16.
        const at::Tensor c = f.cos.unsqueeze(1), sn = f.sin.unsqueeze(1);
        auto rope = [&](const at::Tensor& t) {
            const at::Tensor rot = t.slice(-1, 0, kRotaryDim), pass = t.slice(-1, kRotaryDim);
            return at::cat({at::add(at::mul(rot, c), at::mul(rotate_half(rot), sn)), pass}, -1);
        };
        f.q = rope(q);
        f.k = rope(k);
        // 1/16: scaling the bf16 queries by it is exact, so the scores equal scale * (q . k).
        f.scaled = batch > 1 ? at::mul(f.q, std::pow(double(kHeadDim), -0.5)) : at::Tensor();
        f.residual = h;
        return;
    }
    const int64_t batch = h.size(0), seq = h.size(1);
    h = rms_norm(h, final_norm_);
    if (trace != nullptr) trace->tensors["lm_norm"] = h.select(0, 0).clone();
    f.logits = at::linear(h.slice(1, seq - 1), head_).to(at::kFloat).view({batch, kTurnClasses});
}

void LanguageModel::core(int s, Flow& f, Batch& calls) const {
    const int64_t batch = f.q.size(0), seq = f.q.size(2);
    // Each call attends over its own cache.
    const double scale = std::pow(double(kHeadDim), -0.5);
    std::vector<at::Tensor> outs;
    for (int64_t r = 0; r < batch; ++r) {
        LmState& state = *calls.states[std::size_t(r)];
        const at::Tensor qr = f.q.slice(0, r, r + 1), kr = f.k.slice(0, r, r + 1), vr = f.v.slice(0, r, r + 1);
        const int64_t past = state.length;
        if (past + seq > state.capacity) throw std::runtime_error("turns: context longer than the KV capacity");
        state.k[s].slice(2, past, past + seq).copy_(kr);
        state.v[s].slice(2, past, past + seq).copy_(vr);
        if (past == 0) {
            // No cached tokens: no mask, is_causal, GQA inside SDPA (use_gqa_in_sdpa).
            outs.push_back(at::scaled_dot_product_attention(qr, kr.contiguous(), vr.contiguous(), {}, 0.0,
                                                            /*is_causal=*/true, scale, /*enable_gqa=*/true));
        } else if (batch > 1) {
            // A step of several calls: the 4 query heads of a KV head as one GEMM over the cache,
            // fp32 scores and softmax, then bf16 probabilities times V with fp32 accumulation. The
            // reference's SDPA (the memory-efficient kernel, 16 blocks for 8 query rows) costs about
            // 10x more at 8,000 cached tokens; the outputs differ in their last bits, as the batched
            // GEMMs' do (docs/inference/turns.md, "Parity with the reference").
            const int64_t kv_len = past + seq, rep = kHeads / kKvHeads;
            const at::Tensor kc = state.k[s].select(0, 0).slice(1, 0, kv_len);  // [4, kv_len, 256]
            const at::Tensor vc = state.v[s].select(0, 0).slice(1, 0, kv_len);
            const at::Tensor qg = f.scaled.select(0, r).reshape({kKvHeads, rep * seq, kHeadDim});
            const at::Tensor scores = at::bmm(qg, kc.transpose(1, 2), at::kFloat);  // [4, 4 x 8, kv_len]
            scores.view({kKvHeads, rep, seq, kv_len}).slice(-1, past).add_(calls.tail);
            const at::Tensor probs = at::softmax(scores, -1).to(vc.scalar_type());
            outs.push_back(at::bmm(probs, vc, at::kFloat).to(f.q.scalar_type()).view({1, kHeads, seq, kHeadDim}));
        } else {
            // A boolean causal mask over the cache and repeat_kv to 16 heads.
            const int64_t kv_len = past + seq;
            const int64_t rep = kHeads / kKvHeads;
            auto repeat_kv = [&](const at::Tensor& t) {
                return t.slice(2, 0, kv_len).unsqueeze(2).expand({1, kKvHeads, rep, kv_len, kHeadDim})
                    .reshape({1, kHeads, kv_len, kHeadDim});
            };
            outs.push_back(at::scaled_dot_product_attention(qr, repeat_kv(state.k[s]), repeat_kv(state.v[s]),
                                                            calls.masks[std::size_t(r)], 0.0, /*is_causal=*/false,
                                                            scale));
        }
    }
    f.attn = batch == 1 ? outs[0] : at::cat(outs, 0);
}

at::Tensor LanguageModel::step(const at::Tensor& embeds, LmState& state, LmTrace* trace) const {
    return step(embeds, std::vector<LmState*>{&state}, trace).view({kTurnClasses});
}

at::Tensor LanguageModel::step(const at::Tensor& embeds, const std::vector<LmState*>& states, LmTrace* trace) const {
    const int64_t size = embeds.size(0), seq = embeds.size(1);
    if (size < 1 || std::size_t(size) != states.size())
        throw std::invalid_argument("turns: a step needs one state per row of its embeddings");
    Batch calls = batch(states, seq);
    Flow f;
    f.h = embeds;
    rotary(f, size, seq, calls.lengths[0],
           size == 1 ? at::Tensor()
                     : at::tensor(calls.lengths, at::TensorOptions().dtype(at::kLong)).to(device_));
    for (int s = 0; s <= kAttentionLayers; ++s) {
        segment(s, f, calls, trace);
        if (s < kAttentionLayers) core(s, f, calls);
    }
    for (LmState* state : states) state->length += seq;
    return f.logits;
}

}  // namespace sinfer::turns
