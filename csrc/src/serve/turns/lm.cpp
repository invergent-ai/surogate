// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Op for op as the reference (transformers 5.18/5.19 Qwen3.5 Gated DeltaNet, MLP and
// zero-centred RMSNorm; the checkpoint's gated attention and 1-D rotary; SDPA through
// transformers' sdpa_attention_forward), with the same shapes and dtypes, so the kernels see
// the same problems. Steps of several calls attend with the paged attention kernel and run the
// gated delta rule with the recurrent kernel instead (attention.h, delta_rule.h).
#include "lm.h"

#include "attention.h"
#include "delta_rule.h"

#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// K/V storage. The pool's [4, blocks x 512, 256] view of a layer's keys or values, row
// block x 512 + offset holding a block's position offset; scales [4, blocks x 512].
constexpr double kFp8Max = 448.0;

at::Tensor flat(const at::Tensor& store) { return store.view({kKvHeads, -1, kHeadDim}); }

// e4m3 storage as its bytes: PyTorch's CUDA index_copy_ and index_select take no FP8 tensors, and
// moving the bytes is the same copy.
at::Tensor bytes(const at::Tensor& t) {
    return t.scalar_type() == at::kFloat8_e4m3fn ? t.view(at::kByte) : t;
}

// Stores `x` [4, n, 256] bf16 in rows `rows` [n] of a layer's storage: as it is, or (with
// `scale`) as e4m3 with each row's power-of-two scale, the smallest that keeps its largest
// magnitude within 448. Dividing by it is exact, so the conversion's rounding is the only one.
void store(const at::Tensor& storage, const at::Tensor& scale, const at::Tensor& x, const at::Tensor& rows) {
    if (!scale.defined()) {
        flat(storage).index_copy_(1, rows, x);
        return;
    }
    const at::Tensor amax = x.abs().amax(-1).to(at::kFloat);  // [4, n]
    at::Tensor s = at::exp2(at::ceil(at::log2(at::clamp_min(at::div(amax, kFp8Max), std::ldexp(1.0, -126)))));
    s = at::where(at::gt(amax, at::mul(s, kFp8Max)), at::mul(s, 2.0), s);  // a rounded log2 never overflows
    const at::Tensor q = at::div(x.to(at::kFloat), s.unsqueeze(-1)).to(at::kFloat8_e4m3fn);
    flat(bytes(storage)).index_copy_(1, rows, bytes(q));
    scale.view({kKvHeads, -1}).index_copy_(1, rows, s.to(at::kBFloat16));
}

// Steps of several calls attend with the paged attention kernel (attention.h), unless
// SUROGATE_TURNS_ATTENTION=gemm selects the matrix products that gather each call's cache, or the
// kernel has no image for the GPU's architecture.
static_assert(kKvBlockTokens == kPagedAttentionBlockTokens && kHeads == 16 && kKvHeads == 4 && kHeadDim == 256,
              "the paged attention kernel (attention.cu) is built for this geometry");
bool paged_attention_on() {
    static const bool on = [] {
        const char* v = std::getenv("SUROGATE_TURNS_ATTENTION");
        return v == nullptr || std::string(v) != "gemm";
    }();
    return on;
}

// Steps of several calls run the gated delta rule with the recurrent kernel (delta_rule.h),
// unless SUROGATE_TURNS_GDN=chunked selects the reference's chunked form, or the kernel has no
// image for the GPU's architecture. A step of one call always runs the chunked form.
static_assert(kLinKeyHeads == kDeltaRuleKeyHeads && kLinValueHeads == kDeltaRuleValueHeads &&
                  kLinKeyDim == kDeltaRuleDim && kLinValueDim == kDeltaRuleDim && kTokensPerChunk == kDeltaRuleSeq,
              "the delta rule kernel (delta_rule.cu) is built for this geometry");
bool delta_rule_on() {
    static const bool on = [] {
        const char* v = std::getenv("SUROGATE_TURNS_GDN");
        return v == nullptr || std::string(v) != "chunked";
    }();
    return on;
}

// The first `tokens` positions of the context in `blocks` [n] (int64, on the device), as stored.
at::Tensor gather(const at::Tensor& storage, const at::Tensor& blocks, int64_t tokens) {
    const at::Tensor picked = bytes(storage).index_select(1, blocks).view(storage.scalar_type());
    return picked.view({kKvHeads, -1, kHeadDim}).slice(1, 0, tokens);
}

// The same as bf16 values: e4m3 times its power-of-two scale is exact in bf16.
at::Tensor gather_values(const at::Tensor& storage, const at::Tensor& scale, const at::Tensor& blocks,
                         int64_t tokens) {
    const at::Tensor x = gather(storage, blocks, tokens);
    if (!scale.defined()) return x;
    const at::Tensor s = scale.index_select(1, blocks).view({kKvHeads, -1}).slice(1, 0, tokens);
    return at::mul(x.to(at::kBFloat16), s.unsqueeze(-1));
}

at::Tensor scale_of(const LmPool& pool, int layer, bool values) {
    if (pool.kv_dtype != KvDtype::Fp8E4M3) return at::Tensor();
    return values ? pool.v_scale[std::size_t(layer)] : pool.k_scale[std::size_t(layer)];
}

// The pool rows of positions from .. from + count of `state`'s context.
void rows_of(const LmState& state, int64_t from, int64_t count, std::vector<int64_t>& out) {
    for (int64_t p = from; p < from + count; ++p)
        out.push_back(int64_t(state.blocks.at(std::size_t(p / kKvBlockTokens))) * kKvBlockTokens + p % kKvBlockTokens);
}

at::Tensor device_longs(const std::vector<int64_t>& values, const at::Device& device) {
    return at::tensor(values, at::TensorOptions().dtype(at::kLong)).to(device);
}

at::Tensor blocks_of(const LmState& state, int64_t tokens, const at::Device& device) {
    const int64_t n = kv_blocks_for(tokens);
    if (n > int64_t(state.blocks.size())) throw std::logic_error("turns: a context without the K/V blocks it reads");
    return device_longs(std::vector<int64_t>(state.blocks.begin(), state.blocks.begin() + n), device);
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

KvBlockList::KvBlockList(int64_t blocks) : total_(blocks) {
    for (int64_t b = blocks - 1; b >= 0; --b) free_.push_back(int32_t(b));  // handed out from block 0 up
}

bool KvBlockList::take(int64_t count, std::vector<int32_t>& to) {
    std::lock_guard lock(mutex_);
    if (count > int64_t(free_.size())) return false;
    for (int64_t i = 0; i < count; ++i) {
        to.push_back(free_.back());
        free_.pop_back();
    }
    return true;
}

void KvBlockList::give(const int32_t* blocks, std::size_t count) {
    std::lock_guard lock(mutex_);
    // Last taken, first given again: a call's blocks go back in the order a new context takes them.
    for (std::size_t i = count; i > 0; --i) free_.push_back(blocks[i - 1]);
}

int64_t KvBlockList::free() const {
    std::lock_guard lock(mutex_);
    return int64_t(free_.size());
}

LmPool LanguageModel::new_pool(int64_t slots, int64_t capacity, KvDtype dtype, int64_t blocks) const {
    if (slots < 1) throw std::invalid_argument("a context pool needs at least one slot");
    if (blocks < 0) blocks = slots * kv_blocks_for(capacity);
    if (blocks < 1 || blocks > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("a context pool needs at least one K/V block");
    LmPool p;
    const auto bf16 = at::TensorOptions().device(device_).dtype(at::kBFloat16);
    for (int i = 0; i < kLinearLayers; ++i) {
        p.conv.push_back(at::zeros({slots, kConvDim, kConvKernel}, bf16));
        p.rec.push_back(at::zeros({slots, kLinValueHeads, kLinKeyDim, kLinValueDim}, bf16.dtype(at::kFloat)));
    }
    const bool fp8 = dtype == KvDtype::Fp8E4M3;
    const auto kv = bf16.dtype(fp8 ? at::kFloat8_e4m3fn : at::kBFloat16);
    for (int i = 0; i < kAttentionLayers; ++i) {
        p.k.push_back(at::empty({kKvHeads, blocks, kKvBlockTokens, kHeadDim}, kv));
        p.v.push_back(at::empty({kKvHeads, blocks, kKvBlockTokens, kHeadDim}, kv));
        if (fp8) {
            p.k_scale.push_back(at::empty({kKvHeads, blocks, kKvBlockTokens}, bf16));
            p.v_scale.push_back(at::empty({kKvHeads, blocks, kKvBlockTokens}, bf16));
        }
    }
    p.kv_dtype = dtype;
    p.slots = slots;
    p.capacity = capacity;
    p.blocks = blocks;
    p.free_blocks = std::make_shared<KvBlockList>(blocks);
    return p;
}

LmState pool_state(const LmPool& pool, int64_t slot) {
    if (slot < 0 || slot >= pool.slots) throw std::out_of_range("context slot " + std::to_string(slot));
    LmState s;
    const auto row = [&](const at::Tensor& t) { return t.slice(0, slot, slot + 1); };
    for (const auto& t : pool.conv) s.conv.push_back(row(t));
    for (const auto& t : pool.rec) s.rec.push_back(row(t));
    if (pool.shared_rows)
        for (int64_t b = 0; b < pool.blocks; ++b) s.blocks.push_back(int32_t(b));
    s.capacity = pool.capacity;
    s.pool = &pool;
    s.slot = slot;
    return s;
}

bool reserve_kv(LmState& state, int64_t tokens) {
    if (tokens > state.capacity) throw std::runtime_error("turns: context longer than the KV capacity");
    const int64_t need = kv_blocks_for(tokens) - int64_t(state.blocks.size());
    if (need <= 0) return true;
    if (state.pool == nullptr || state.pool->shared_rows) return false;
    return state.pool->free_blocks->take(need, state.blocks);
}

void release_kv(LmState& state, std::size_t keep) {
    if (state.blocks.size() <= keep) return;
    if (state.pool != nullptr && !state.pool->shared_rows)
        state.pool->free_blocks->give(state.blocks.data() + keep, state.blocks.size() - keep);
    state.blocks.resize(keep);
}

at::Tensor cached_kv(const LmState& state, int layer, bool values, int64_t tokens) {
    const LmPool& pool = *state.pool;
    const at::Tensor& storage = values ? pool.v.at(std::size_t(layer)) : pool.k.at(std::size_t(layer));
    return gather(storage, blocks_of(state, tokens, storage.device()), tokens);
}

at::Tensor cached_kv_scales(const LmState& state, int layer, bool values, int64_t tokens) {
    const at::Tensor scale = scale_of(*state.pool, layer, values);
    if (!scale.defined()) return scale;
    return scale.index_select(1, blocks_of(state, tokens, scale.device())).view({kKvHeads, -1}).slice(1, 0, tokens);
}

at::Tensor read_kv(const LmState& state, int layer, bool values, int64_t tokens) {
    const LmPool& pool = *state.pool;
    const at::Tensor& storage = values ? pool.v.at(std::size_t(layer)) : pool.k.at(std::size_t(layer));
    return gather_values(storage, scale_of(pool, layer, values), blocks_of(state, tokens, storage.device()), tokens);
}

void write_kv(LmState& state, int layer, const at::Tensor& k, const at::Tensor& v, int64_t from) {
    const LmPool& pool = *state.pool;
    const int64_t count = k.size(2);
    if (from + count > int64_t(state.blocks.size()) * kKvBlockTokens)
        throw std::logic_error("turns: K/V written past the context's blocks");
    std::vector<int64_t> rows;
    rows_of(state, from, count, rows);
    const at::Tensor index = device_longs(rows, k.device());
    store(pool.k.at(std::size_t(layer)), scale_of(pool, layer, false), k.select(0, 0), index);
    store(pool.v.at(std::size_t(layer)), scale_of(pool, layer, true), v.select(0, 0), index);
}

void copy_kv(const LmState& from, LmState& to, int64_t tokens) {
    if (from.pool->kv_dtype != to.pool->kv_dtype) throw std::invalid_argument("turns: K/V copied between dtypes");
    if (tokens > int64_t(to.blocks.size()) * kKvBlockTokens)
        throw std::logic_error("turns: K/V copied past the context's blocks");
    if (tokens == 0) return;
    std::vector<int64_t> rows;
    rows_of(to, 0, tokens, rows);
    const at::Tensor index = device_longs(rows, to.pool->k.front().device());
    for (int l = 0; l < kAttentionLayers; ++l) {
        for (bool values : {false, true}) {
            const at::Tensor& dst = values ? to.pool->v[std::size_t(l)] : to.pool->k[std::size_t(l)];
            flat(bytes(dst)).index_copy_(1, index, bytes(cached_kv(from, l, values, tokens)));
            const at::Tensor scale = scale_of(*to.pool, l, values);
            if (scale.defined())
                scale.view({kKvHeads, -1}).index_copy_(1, index, cached_kv_scales(from, l, values, tokens));
        }
    }
}

LmState LanguageModel::new_state(int64_t capacity, KvDtype dtype) const {
    auto pool = std::make_shared<LmPool>(new_pool(1, capacity, dtype));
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

    const at::Tensor beta = at::sigmoid(b);
    const at::Tensor g = at::mul(w.neg_a, at::softplus(at::add(a.to(at::kFloat), w.dt_bias)));
    at::Tensor core;
    if (calls.size > 1 && seq == kDeltaRuleSeq && delta_rule_on() && x.is_cuda() && delta_rule_supported()) {
        // Several calls: the recurrence in one launch, on the states in their pool slots.
        const at::Tensor& state = calls.pool->rec[std::size_t(slot)];
        TORCH_CHECK(mixed.scalar_type() == at::kBFloat16 && g.scalar_type() == at::kFloat && g.is_contiguous() &&
                        beta.scalar_type() == at::kBFloat16 && beta.is_contiguous() && calls.by_index &&
                        calls.index.scalar_type() == at::kLong && calls.index.is_contiguous() &&
                        state.scalar_type() == at::kFloat && state.is_contiguous(),
                    "turns: the delta rule kernel's inputs");
        core = at::empty({batch, seq, kLinValueHeads, kLinValueDim}, mixed.options());
        DeltaRule d;
        d.mixed = mixed.data_ptr();
        d.mixed_stride_b = mixed.stride(0);
        d.mixed_stride_t = mixed.stride(1);
        d.mixed_stride_c = mixed.stride(2);
        d.g = g.data_ptr<float>();
        d.beta = beta.data_ptr();
        d.state = state.data_ptr<float>();
        d.slots = calls.index.data_ptr<int64_t>();
        d.all_fresh = calls.all_fresh;
        if (calls.any_fresh && !calls.all_fresh) {
            d.fresh_rows = calls.fresh_rows.data_ptr<int64_t>();
            d.fresh = int(calls.fresh_rows.numel());
        }
        d.out = core.data_ptr();
        d.batch = int(batch);
        delta_rule(d, at::cuda::getCurrentCUDAStream(x.device().index()).stream());
    } else {
        const int64_t key_dim = int64_t(kLinKeyHeads) * kLinKeyDim;
        at::Tensor query = mixed.slice(-1, 0, key_dim).reshape({batch, seq, -1, kLinKeyDim});
        at::Tensor key = mixed.slice(-1, key_dim, 2 * key_dim).reshape({batch, seq, -1, kLinKeyDim});
        const at::Tensor value = mixed.slice(-1, 2 * key_dim).reshape({batch, seq, -1, kLinValueDim});
        query = query.repeat_interleave(kLinValueHeads / kLinKeyHeads, 2);
        key = key.repeat_interleave(kLinValueHeads / kLinKeyHeads, 2);
        auto [out, last] = chunk_gated_delta_rule(query, key, value, g, beta,
                                                  calls.all_fresh ? at::Tensor() : gather(true));
        scatter(true, last);
        core = out;
    }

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
    std::vector<int64_t> slots, fresh, kv;  // kv: the new tokens' pool rows, then each row's blocks
    std::vector<int64_t> block_counts;
    for (int64_t r = 0; r < size; ++r) {
        LmState& state = *states[std::size_t(r)];
        calls.lengths.push_back(state.length);
        slots.push_back(state.slot);
        if (state.length == 0) fresh.push_back(r);
        if (!reserve_kv(state, state.length + seq)) throw KvPoolEmpty();
        rows_of(state, state.length, seq, kv);
    }
    for (int64_t r = 0; r < size; ++r) {
        const LmState& state = *states[std::size_t(r)];
        const int64_t n = kv_blocks_for(state.length + seq);
        kv.insert(kv.end(), state.blocks.begin(), state.blocks.begin() + n);
        block_counts.push_back(n);
    }
    // One copy to the device for every row's K/V positions.
    const at::Tensor kv_index = device_longs(kv, device_);
    calls.kv_rows = kv_index.slice(0, 0, size * seq);
    for (int64_t r = 0, first = size * seq; r < size; first += block_counts[std::size_t(r)], ++r)
        calls.kv_blocks.push_back(kv_index.slice(0, first, first + block_counts[std::size_t(r)]));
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
        if (paged_attention_on() && device_.is_cuda() && seq == kPagedAttentionSeq && paged_attention_supported()) {
            std::vector<int32_t> meta, blocks;
            for (int64_t r = 0; r < size; ++r) {
                const LmState& state = *states[std::size_t(r)];
                if (calls.lengths[std::size_t(r)] == 0) continue;
                const int n = int(block_counts[std::size_t(r)]);
                meta.insert(meta.end(), {int32_t(r), int32_t(calls.lengths[std::size_t(r)]), int32_t(blocks.size()), n});
                blocks.insert(blocks.end(), state.blocks.begin(), state.blocks.begin() + n);
                calls.attn_max_blocks = std::max(calls.attn_max_blocks, n);
                ++calls.attn_calls;
            }
            meta.insert(meta.end(), blocks.begin(), blocks.end());
            calls.attn_meta = at::tensor(meta, at::TensorOptions().dtype(at::kInt)).to(device_, /*non_blocking=*/false);
        }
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
    // The calls' new K/V into their blocks, all rows at once.
    const LmPool& pool = *calls.states[0]->pool;
    const at::Tensor k_scale = scale_of(pool, s, false), v_scale = scale_of(pool, s, true);
    const auto rows = [&](const at::Tensor& t) { return t.transpose(0, 1).reshape({kKvHeads, batch * seq, kHeadDim}); };
    store(pool.k[std::size_t(s)], k_scale, rows(f.k), calls.kv_rows);
    store(pool.v[std::size_t(s)], v_scale, rows(f.v), calls.kv_rows);
    const double scale = std::pow(double(kHeadDim), -0.5);
    // Several calls with the paged attention kernel: the continuing calls in one set of launches,
    // reading their caches in place; a fresh context, as below.
    if (calls.attn_calls > 0) {
        TORCH_CHECK(f.scaled.is_contiguous() && f.scaled.size(1) == kHeads && f.scaled.size(3) == kHeadDim,
                    "turns: paged attention needs contiguous queries [B, 16, 8, 256]");
        f.attn = at::empty(f.scaled.sizes(), f.scaled.options());
        const int sms = paged_attention_sms();
        PagedAttention a;
        a.q = f.scaled.data_ptr();
        a.k = pool.k[std::size_t(s)].data_ptr();
        a.v = pool.v[std::size_t(s)].data_ptr();
        a.fp8 = k_scale.defined();
        a.k_scale = a.fp8 ? k_scale.data_ptr() : nullptr;
        a.v_scale = a.fp8 ? v_scale.data_ptr() : nullptr;
        a.total_rows = pool.k[std::size_t(s)].numel() / (kKvHeads * kHeadDim);
        a.calls = calls.attn_calls;
        a.max_blocks = calls.attn_max_blocks;
        a.splits = paged_attention_splits(a.calls, a.max_blocks, sms);
        a.meta = calls.attn_meta.data_ptr<int32_t>();
        a.blocks = a.meta + 4 * a.calls;
        const auto floats = at::TensorOptions().device(f.q.device()).dtype(at::kFloat);
        // Sized by the bound, so the warm-up's largest step reserves the most a later step needs.
        const int64_t slots = paged_attention_partials(int(batch), sms);
        const at::Tensor partial_max = at::empty({slots * 2 * 32}, floats);
        const at::Tensor partial_out = at::empty({slots * 32 * kHeadDim}, floats);
        a.partial_max = partial_max.data_ptr<float>();
        a.partial_out = partial_out.data_ptr<float>();
        a.out = f.attn.data_ptr();
        paged_attention(a, at::cuda::getCurrentCUDAStream(f.q.device().index()).stream());
        for (int64_t r = 0; r < batch; ++r) {
            if (calls.states[std::size_t(r)]->length != 0) continue;
            f.attn.slice(0, r, r + 1).copy_(at::scaled_dot_product_attention(
                f.q.slice(0, r, r + 1), f.k.slice(0, r, r + 1).contiguous(), f.v.slice(0, r, r + 1).contiguous(), {},
                0.0, /*is_causal=*/true, scale, /*enable_gqa=*/true));
        }
        return;
    }
    // Each call attends over its own cache.
    std::vector<at::Tensor> outs;
    for (int64_t r = 0; r < batch; ++r) {
        const LmState& state = *calls.states[std::size_t(r)];
        const at::Tensor qr = f.q.slice(0, r, r + 1), kr = f.k.slice(0, r, r + 1), vr = f.v.slice(0, r, r + 1);
        const int64_t past = state.length;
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
            const at::Tensor& blocks = calls.kv_blocks[std::size_t(r)];
            const at::Tensor kc = gather_values(pool.k[std::size_t(s)], k_scale, blocks, kv_len);  // [4, kv_len, 256]
            const at::Tensor vc = gather_values(pool.v[std::size_t(s)], v_scale, blocks, kv_len);
            const at::Tensor qg = f.scaled.select(0, r).reshape({kKvHeads, rep * seq, kHeadDim});
            const at::Tensor scores = at::bmm(qg, kc.transpose(1, 2), at::kFloat);  // [4, 4 x 8, kv_len]
            scores.view({kKvHeads, rep, seq, kv_len}).slice(-1, past).add_(calls.tail);
            const at::Tensor probs = at::softmax(scores, -1).to(vc.scalar_type());
            outs.push_back(at::bmm(probs, vc, at::kFloat).to(f.q.scalar_type()).view({1, kHeads, seq, kHeadDim}));
        } else {
            // A boolean causal mask over the cache and repeat_kv to 16 heads.
            const int64_t kv_len = past + seq;
            const int64_t rep = kHeads / kKvHeads;
            const at::Tensor& blocks = calls.kv_blocks[std::size_t(r)];
            auto repeat_kv = [&](const at::Tensor& t) {  // t [4, kv_len, 256]
                return t.unsqueeze(0).unsqueeze(2).expand({1, kKvHeads, rep, kv_len, kHeadDim})
                    .reshape({1, kHeads, kv_len, kHeadDim});
            };
            const at::Tensor kc = gather_values(pool.k[std::size_t(s)], k_scale, blocks, kv_len);
            const at::Tensor vc = gather_values(pool.v[std::size_t(s)], v_scale, blocks, kv_len);
            outs.push_back(at::scaled_dot_product_attention(qr, repeat_kv(kc), repeat_kv(vc),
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
