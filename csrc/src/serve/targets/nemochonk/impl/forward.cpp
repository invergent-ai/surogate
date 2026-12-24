// NemoChonk-Nano forward: `Variant::run_visits` walks blocks [first_visit, last_visit) of the 40 over the round's
// 3-stream wide residual. Per block (ref_model.py NemoChonkRef.forward):
//   xa = norm(read(attn_read))                     (and, for an MoE block, sc = norm(read(shortcut_read)) -- the
//                                                    streams at the START of the block feed the router / experts)
//   u  = GDP(xa) or MQA(xa);  streams = write(attn, u)
//   FFN: xf = norm(read(ffn_read)); u = dense(xf) or latent_moe(sc) + shared(xf); streams = write(ffn, u)
// The GDP state (conv history + FP32 recurrent matrix) lives in the runtime's linear-state pool, one state layer per
// GDP block; the MQA keys / values in the text KV pool, one plane per attention block.

#include "targets/nemochonk/impl/variant.h"
#include "targets/nemochonk/impl/kernels.h"
#include "targets/nemochonk/impl/dsa.h"

#include "api/ops/gqa_attention.h"
#include "api/ops/inkling_mix.h"
#include "api/ops/linear.h"
#include "api/ops/lora_store.h"
#include "core/device.h"
#include "family/impl/lora_hook.h"
#include "core/paged_kv_cache.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sinfer::targets::nemochonk::detail {
namespace {

using C = TextConfig;
constexpr int D = C::hidden;

struct Group {
    std::int32_t column = 0;
    std::int32_t width  = 0;
    std::int32_t batch  = 1;
    Tensor positions;  ///< I32 [W, B]
    Tensor valid;      ///< I32 [B] or empty
    Tensor table_rows; ///< I32 [B] (device)
    kernels::Lanes lanes;
    const family::VisitSegment* segment = nullptr;
    bool record = false; ///< a speculative verify block: its GDP state is folded at commit (visit_fold)
    ops::GqaExecutionEnvelope envelope{};
};

struct Round {
    family::VisitRound* r; ///< the trunk's round, or null for the MTP head (no state, records or routing capture)
    const load::Weights& w;
    WorkspaceArena& work;
    cudaStream_t s;
    std::int32_t T;
    std::int64_t ld; ///< residual column stride (elements)
    std::vector<Group> groups;
};

Tensor alloc(Round& rd, DType dtype, std::int32_t rows, std::int32_t columns) {
    return rd.work.alloc(dtype, {rows, columns});
}

/// A dense projection (BF16 or W8G32 row-split); W8's split-K routes take their scratch from the round's arena.
void linear(Round& rd, const Tensor& x, const Weight& w, Tensor& out) {
    ops::linear(x, w, out, ops::LinearPolicy::A16Only, rd.work, rd.s);
}

/// An adapter round's delta on a projection just computed (nothing without a bank for (w, port) or outside an
/// adapter round): the bindings are package.cpp's bind_lora.
void lora(Round& rd, const Weight& w, std::int32_t port, const Tensor& x, Tensor& out) {
    family::apply_lora(w, port, x, out, rd.s);
}

/// The routed experts' adapters of this round for block `b`, or false (no adapter round, or no bank table).
bool expert_adapters(const load::BlockWeights& b, std::int32_t T, kernels::ExpertLora& out) {
    if (!ops::lora_active()) { return false; }
    const ops::LoraRound& round = ops::lora_current_round();
    if (!round.valid()) { return false; }
    const ops::LoraStore& store = ops::lora_store_for_current_device();
    const ops::LoraBank* table  = store.bank_table(b.experts_w1.codes);
    if (table == nullptr) { return false; }
    const ops::LoraBank* host = store.host_bank_table(b.experts_w1.codes);
    if (host != nullptr && (host[0].k != C::latent || host[0].n != C::expert_hidden || host[1].k != C::expert_hidden ||
                            host[1].n != C::latent || host[0].rank > kernels::kMaxExpertLoraRank)) {
        throw std::logic_error("nemochonk expert LoRA: the bank table does not hold (w1, w2) of the experts' shapes");
    }
    out          = {};
    out.table    = table;
    out.max_rank = host != nullptr ? host[0].rank : store.max_rank();
    if (round.slots != nullptr) {
        if (round.slots->ne[0] < T) { throw std::logic_error("nemochonk expert LoRA: the round's slots miss columns"); }
        out.token_slot = static_cast<const std::int32_t*>(round.slots->data);
    } else {
        out.uniform_slot = round.uniform_cell;
    }
    return true;
}

} // namespace

// ---- verify records -----------------------------------------------------------------------------------------------
// The runtime plans one "visit records" region per program for a visit-schedule target that speculates: sized for
// Inkling's conv records (old [C, 3, visits, rows] + inputs [C, width, visits, rows], C = the state spec's conv
// channels), which NemoChonk lays out its own way: the verify block's raw in_proj columns, [visit][row][column]
// [18528] BF16, which fit (16896 x (3 + W) >= 18528 x W for W <= 31).

std::size_t visit_records_capacity(const family::VisitRecords& r) {
    const auto C    = static_cast<std::size_t>(C::gdp_conv_rows);
    const auto v    = static_cast<std::size_t>(r.visits);
    const auto rows = static_cast<std::size_t>(r.batch_max);
    const std::size_t old_bytes = (C * 3 * v * rows * 2 + 255) & ~std::size_t{255};
    return old_bytes + C * static_cast<std::size_t>(r.width_max) * v * rows * 2;
}

std::size_t verify_record_bytes(const family::VisitRecords& r) {
    return static_cast<std::size_t>(C::gdp_in_stored) * static_cast<std::size_t>(r.width_max) *
           static_cast<std::size_t>(r.visits) * static_cast<std::size_t>(r.batch_max) * 2;
}

std::int64_t record_offset(const family::VisitRecords& r, std::int32_t visit, std::int32_t row, std::int32_t column) {
    return ((static_cast<std::int64_t>(visit) * r.batch_max + row) * r.width_max + column) * C::gdp_in_stored;
}

namespace {

PagedKVBatchLayerView kv_batch_view(const Round& rd, std::uint32_t plane) {
    if (!rd.r->sequence_kv.valid()) { return rd.r->text_kv->batch_layer_view(plane); }
    const PagedKVLayerView v = rd.r->sequence_kv.layer_view(plane);
    PagedKVBatchLayerView out;
    out.k_pages       = v.k_pages;
    out.v_pages       = v.v_pages;
    out.k_scale_pages = v.k_scale_pages;
    out.v_scale_pages = v.v_scale_pages;
    out.block_tables  = Tensor(v.block_table.data, DType::I32, {static_cast<std::int32_t>(v.block_table.ne[0]), 1});
    out.head_dim      = v.head_dim;
    out.num_kv_heads  = v.num_kv_heads;
    out.dtype         = v.dtype;
    out.quant_group   = v.quant_group;
    return out;
}

/// Copies GDP state layer `layer` of slot `from` into slot `to` (conv history and recurrent matrix).
void copy_state(const Round& rd, std::uint32_t layer, std::int32_t from, std::int32_t to) {
    const LinearAttentionStatePool& pool = *rd.r->state;
    const Tensor cs = pool.conv_slot(layer, from), cd = pool.conv_slot(layer, to);
    const Tensor rs = pool.recurrent_slot(layer, from), rdst = pool.recurrent_slot(layer, to);
    CUDA_CHECK(cudaMemcpyAsync(cd.data, cs.data, cs.bytes(), cudaMemcpyDeviceToDevice, rd.s));
    CUDA_CHECK(cudaMemcpyAsync(rdst.data, rs.data, rs.bytes(), cudaMemcpyDeviceToDevice, rd.s));
}

// ---- mixers -----------------------------------------------------------------------------------------------------

void gdp(Round& rd, const load::BlockWeights& b, const Tensor& xa, Tensor& u) {
    auto scope = rd.work.scope();
    const std::int32_t T = rd.T;
    const std::int32_t ld = b.gdp_in.n; // stored rows: 18528, or 18560 padded
    Tensor proj = alloc(rd, DType::BF16, ld, T);
    linear(rd, xa, b.gdp_in, proj);
    { // the trainer's four adapters over the fused rows: wqkv | wo_gate | w_decay | w_beta (before the verify records)
        Tensor qkv_rows = proj.slice(0, 0, C::gdp_conv_rows);
        Tensor gate_rows = proj.slice(0, C::gdp_gate_row, C::gdp_out_rows);
        Tensor decay_rows = proj.slice(0, C::gdp_decay_row, C::gdp_heads);
        Tensor beta_rows = proj.slice(0, C::gdp_beta_row, C::gdp_heads * C::gdp_householder);
        lora(rd, b.gdp_in, kGdpQkvPort, xa, qkv_rows);
        lora(rd, b.gdp_in, kGdpGatePort, xa, gate_rows);
        lora(rd, b.gdp_in, kGdpDecayPort, xa, decay_rows);
        lora(rd, b.gdp_in, kGdpBetaPort, xa, beta_rows);
    }
    for (const Group& g : rd.groups) {
        if (!g.record) { continue; }
        // The verify block's in_proj columns, lane b's at [visit][b][0, width): the commit replays the accepted ones.
        for (std::int32_t lane = 0; lane < g.batch; ++lane) {
            auto* dst = static_cast<std::uint16_t*>(rd.r->records.old) +
                        record_offset(rd.r->records, b.mixer_index, lane, 0);
            const auto* src = static_cast<const std::uint16_t*>(proj.data) +
                              static_cast<std::int64_t>(g.column + lane * g.width) * ld;
            CUDA_CHECK(cudaMemcpy2DAsync(dst, static_cast<std::size_t>(C::gdp_in_stored) * 2, src,
                                         static_cast<std::size_t>(ld) * 2, static_cast<std::size_t>(C::gdp_in_rows) * 2,
                                         static_cast<std::size_t>(g.width), cudaMemcpyDeviceToDevice, rd.s));
        }
    }
    Tensor qkv = alloc(rd, DType::BF16, C::gdp_conv_rows, T);
    Tensor o   = alloc(rd, DType::BF16, C::gdp_out_rows, T);
    Tensor prep = alloc(rd, DType::FP32, C::gdp_heads * kernels::kGdpPrepFloats, T);
    const auto layer = static_cast<std::uint32_t>(b.mixer_index);
    const LinearAttentionStatePool& pool = *rd.r->state;
    void* conv           = pool.conv.at(layer).data;
    float* recurrent     = static_cast<float*>(pool.recurrent.at(layer).data);
    const std::int64_t conv_stride      = pool.conv_slot_stride_elements();
    const std::int64_t recurrent_stride = pool.recurrent_slot_stride_elements() / 2; // FP32 elements
    const kernels::GdpShape shape{C::gdp_heads, C::gdp_key_dim, C::gdp_value_dim, C::gdp_householder};
    const auto run = [&](const kernels::Lanes& lanes) {
        kernels::gdp_conv(proj.data, ld, C::gdp_conv_rows, b.gdp_conv, conv, conv_stride, lanes, qkv.data, rd.s);
        kernels::gdp_recurrent(shape, qkv.data, proj.data, ld, C::gdp_gate_row, C::gdp_decay_row,
                               C::gdp_beta_row, b.gdp_a_log, b.gdp_dt_bias, b.gdp_o_norm, C::rms_epsilon, recurrent,
                               recurrent_stride, lanes, o.data, rd.s, static_cast<float*>(prep.data));
    };
    for (const Group& g : rd.groups) {
        const family::VisitSegment* seg = g.segment;
        if (seg != nullptr && seg->checkpoint_slot >= 0 && seg->checkpoint_column > 0 &&
            seg->checkpoint_column < seg->count) {
            // A rewrite checkpoint inside the segment: the state before column `checkpoint_column`.
            kernels::Lanes head = g.lanes, tail = g.lanes;
            head.width  = seg->checkpoint_column;
            tail.column = g.lanes.column + seg->checkpoint_column;
            tail.width  = seg->count - seg->checkpoint_column;
            run(head);
            copy_state(rd, layer, seg->state_slot, seg->checkpoint_slot);
            run(tail);
        } else {
            if (seg != nullptr && seg->checkpoint_slot >= 0 && seg->checkpoint_column == 0) {
                copy_state(rd, layer, seg->state_slot, seg->checkpoint_slot);
            }
            run(g.lanes);
            if (seg != nullptr && seg->checkpoint_slot >= 0 && seg->checkpoint_column >= seg->count) {
                copy_state(rd, layer, seg->state_slot, seg->checkpoint_slot);
            }
        }
        if (seg != nullptr && seg->capture_slot >= 0) { copy_state(rd, layer, seg->state_slot, seg->capture_slot); }
    }
    linear(rd, o, b.gdp_wo, u);
    lora(rd, b.gdp_wo, 0, o, u);
}

dsa::Cache dsa_cache(const PagedKVBatchLayerView& cache) {
    if (cache.num_kv_heads != C::kv_heads || cache.head_dim != C::head_dim) {
        throw std::logic_error("nemochonk: the attention cache is not [256, 1]");
    }
    if (cache.dtype != DType::BF16 && cache.dtype != DType::FP8_E4M3FN) {
        throw std::invalid_argument("nemochonk: DSA serves a BF16 or FP8 KV cache");
    }
    dsa::Cache c;
    c.k            = cache.k_pages.data;
    c.v            = cache.v_pages.data;
    c.fp8          = cache.dtype == DType::FP8_E4M3FN;
    c.keys         = cache.indexer_pages.data;
    c.tables       = static_cast<const std::int32_t*>(cache.block_tables.data);
    c.table_stride = cache.block_tables.ne[0];
    return c;
}

/// MQA with its DSA indexer. Every column's indexer key is cached; a group whose queries see at most 2048 keys runs the
/// dense attention op (the selection is everything), a longer one selects each query's top-2048 positions and attends
/// to those (dsa.h).
void mqa(Round& rd, const load::BlockWeights& b, const Tensor& xa, Tensor& u, const PagedKVBatchLayerView& cache) {
    auto scope = rd.work.scope();
    const std::int32_t T = rd.T;
    Tensor q   = alloc(rd, DType::BF16, C::q_rows, T);
    Tensor k   = alloc(rd, DType::BF16, C::head_dim, T);
    Tensor v   = alloc(rd, DType::BF16, C::head_dim, T);
    Tensor out = alloc(rd, DType::BF16, C::q_rows, T);
    ops::linear_rows(xa, b.wqkv, 0, q, &rd.work, rd.s);
    ops::linear_rows(xa, b.wqkv, C::q_rows, k, &rd.work, rd.s);
    ops::linear_rows(xa, b.wqkv, C::q_rows + C::head_dim, v, &rd.work, rd.s);
    family::apply_lora_qkv(b.wqkv, xa, q, k, v, rd.s); // ports 0 / 1 / 2: wq / wk / wv
    // The indexer projections run the batch-invariant GEMM (an element's bits follow its own column only): on cuBLASLt
    // a verify round's 4 columns and a decode step's 1 round differently, which flips near-tied top-2048 selections and
    // broke speculative decoding's match with plain decode past 2048 keys.
    const auto inv_linear = [&](const Tensor& x, const Weight& w, Tensor& out) {
        ops::inkling_gemm_inv(w.qdata, w.n, w.k, x.data, T, out.data, DType::BF16, w.n, {}, nullptr, 0, rd.s);
    };
    Tensor ixk = alloc(rd, DType::BF16, C::ix_head_dim, T);
    inv_linear(xa, b.ix_wk, ixk);
    // SUROGATE_SERVE_NEMO_DSA=0 attends densely past 2048 keys (the earlier path; for A/B checks only)
    static const bool dsa_on = [] {
        const char* e = std::getenv("SUROGATE_SERVE_NEMO_DSA");
        return e == nullptr || std::string(e) != "0";
    }();
    const auto group_sparse_of = [](const Group& g) {
        return dsa_on && g.envelope.max_visible_keys > static_cast<std::uint32_t>(C::ix_top_k);
    };
    bool sparse = false;
    for (const Group& g : rd.groups) { sparse = sparse || group_sparse_of(g); }
    Tensor ixq, ixw;
    if (sparse) {
        Tensor qin = alloc(rd, DType::BF16, D, T);
        dsa::layernorm(xa.data, D, T, b.ix_q_norm, b.ix_q_norm_bias, C::ix_eps, qin.data, rd.s);
        ixq = alloc(rd, DType::BF16, C::ix_heads * C::ix_head_dim, T);
        inv_linear(qin, b.ix_wq, ixq);
        ixw = alloc(rd, DType::BF16, C::ix_heads, T);
        dsa::head_weights(xa.data, D, T, b.ix_weights.qdata, ixw.data, rd.s);
    }
    const dsa::Cache dc = dsa_cache(cache);
    const auto col_ptr = [](const Tensor& t, std::int32_t rows, std::int32_t column) {
        return static_cast<std::uint16_t*>(t.data) + static_cast<std::int64_t>(column) * rows;
    };
    for (const Group& g : rd.groups) {
        dsa::Columns cols;
        cols.count      = g.width * g.batch;
        cols.width      = g.width;
        cols.batch      = g.batch;
        cols.positions  = static_cast<const std::int32_t*>(g.positions.data);
        cols.table_rows = static_cast<const std::int32_t*>(g.table_rows.data);
        cols.valid      = static_cast<const std::int32_t*>(g.valid.data);
        const bool group_sparse = group_sparse_of(g);
        if (!group_sparse) {
            const auto at = [&](const Tensor& t, std::int32_t rows, std::int32_t heads) {
                return Tensor(col_ptr(t, rows, g.column), DType::BF16, {C::head_dim, heads, g.width, g.batch});
            };
            Tensor qg = at(q, C::q_rows, C::query_heads);
            Tensor kg = at(k, C::head_dim, 1);
            Tensor vg = at(v, C::head_dim, 1);
            Tensor og = at(out, C::q_rows, C::query_heads);
            ops::gqa_attention(qg, kg, vg, g.positions, g.valid, g.table_rows, kAttentionScale, cache, g.envelope,
                               rd.work, og, rd.s);
            dsa::append(nullptr, nullptr, col_ptr(ixk, C::ix_head_dim, g.column), b.ix_k_norm, b.ix_k_norm_bias,
                        C::ix_eps, cols, dc, rd.s);
            continue;
        }
        auto gscope = rd.work.scope();
        dsa::append(col_ptr(k, C::head_dim, g.column), col_ptr(v, C::head_dim, g.column),
                    col_ptr(ixk, C::ix_head_dim, g.column), b.ix_k_norm, b.ix_k_norm_bias, C::ix_eps, cols, dc, rd.s);
        const auto max_keys = static_cast<std::int32_t>(g.envelope.max_visible_keys);
        Tensor indices = rd.work.alloc(DType::I32, {C::ix_top_k, cols.count});
        Tensor counts  = rd.work.alloc(DType::I32, {cols.count});
        const std::size_t select_bytes = dsa::select_workspace_bytes(cols.count, cols.batch, max_keys);
        {
            auto sscope   = rd.work.scope();
            Tensor scores = rd.work.alloc(DType::U8, {static_cast<std::int32_t>(select_bytes)});
            dsa::select(col_ptr(ixq, C::ix_heads * C::ix_head_dim, g.column), col_ptr(ixw, C::ix_heads, g.column), cols,
                        dc, max_keys, scores.data, select_bytes, static_cast<std::int32_t*>(indices.data),
                        static_cast<std::int32_t*>(counts.data), rd.s);
        }
        const std::size_t attend_bytes = dsa::attend_workspace_bytes(cols.count);
        Tensor partial = attend_bytes > 0 ? rd.work.alloc(DType::U8, {static_cast<std::int32_t>(attend_bytes)}) : Tensor();
        dsa::attend(col_ptr(q, C::q_rows, g.column), static_cast<const std::int32_t*>(indices.data),
                    static_cast<const std::int32_t*>(counts.data), cols, dc, kAttentionScale, partial.data,
                    col_ptr(out, C::q_rows, g.column), rd.s);
    }
    linear(rd, out, b.wo, u);
    lora(rd, b.wo, 0, out, u);
}

// ---- FFNs -------------------------------------------------------------------------------------------------------

void dense_ffn(Round& rd, const Weight& w1, const Weight& w2, std::int32_t hidden, const Tensor& x, Tensor& out) {
    auto scope = rd.work.scope();
    Tensor h = alloc(rd, DType::BF16, hidden, rd.T);
    linear(rd, x, w1, h);
    lora(rd, w1, 0, x, h);
    kernels::clamped_relu2(h.data, static_cast<std::int64_t>(hidden) * rd.T, C::clamp, rd.s);
    linear(rd, h, w2, out);
    lora(rd, w2, 0, h, out);
}

void routed(Round& rd, const load::BlockWeights& b, const Tensor& sc, Tensor& out) {
    auto scope = rd.work.scope();
    const std::int32_t T = rd.T, K = C::experts_per_token, P = T * K;
    Tensor logits = alloc(rd, DType::FP32, C::experts, T);
    ops::inkling_gemm_inv(b.gate.qdata, C::experts, D, sc.data, T, logits.data, DType::FP32, C::experts, {}, nullptr,
                          0, rd.s);
    Tensor ids = rd.work.alloc(DType::I32, {P});
    Tensor wts = rd.work.alloc(DType::FP32, {P});
    kernels::route(static_cast<const float*>(logits.data), C::experts, T, b.router_bias, K, C::routed_scale,
                   static_cast<std::int32_t*>(ids.data), static_cast<float*>(wts.data), rd.s);
    Tensor z = alloc(rd, DType::BF16, C::latent, T);
    linear(rd, sc, b.latent_down, z);
    lora(rd, b.latent_down, 0, sc, z);
    Tensor plan_bytes = rd.work.alloc(DType::U8, {static_cast<std::int32_t>(kernels::expert_plan_bytes(P, C::experts))});
    kernels::ExpertPlan plan = kernels::carve_expert_plan(plan_bytes.data, P, C::experts);
    // prompt-width rounds: 64-pair tiles on tensor cores; decode / verify widths: the GEMV (8-pair tiles)
    if (T >= kernels::kExpertMmaMinTokens) { plan.tile = kernels::kExpertMmaTile; }
    kernels::plan_experts(static_cast<const std::int32_t*>(ids.data), P, C::experts, plan, rd.s);
    Tensor h = alloc(rd, DType::BF16, C::expert_hidden, P);
    const auto* id = static_cast<const std::int32_t*>(ids.data);
    kernels::ExpertLora adapters;
    const bool adapted = expert_adapters(b, T, adapters);
    if (adapted) { // the delta goes in before the activation: raw bf16(W1 z), + B1 A1 z, then clamped_relu2
        kernels::experts_up_raw(b.experts_w1, plan, id, K, z.data, h.data, rd.s);
        kernels::experts_lora(adapters, 0, plan, id, K, z.data, C::latent, /*gather=*/true, h.data, /*fp32_out=*/false,
                              C::expert_hidden, rd.s);
        kernels::clamped_relu2(h.data, static_cast<std::int64_t>(C::expert_hidden) * P, C::clamp, rd.s);
    } else {
        kernels::experts_up(b.experts_w1, plan, id, K, z.data, C::clamp, h.data, rd.s);
    }
    Tensor y = alloc(rd, DType::FP32, C::latent, P);
    kernels::experts_down(b.experts_w2, plan, id, K, h.data, static_cast<float*>(y.data), rd.s);
    if (adapted) {
        kernels::experts_lora(adapters, 1, plan, id, K, h.data, C::expert_hidden, /*gather=*/false, y.data,
                              /*fp32_out=*/true, C::latent, rd.s);
    }
    Tensor lat = alloc(rd, DType::BF16, C::latent, T);
    kernels::combine_experts(static_cast<const float*>(y.data), C::latent, T, K, static_cast<const float*>(wts.data),
                             plan, lat.data, rd.s);
    Tensor latn = alloc(rd, DType::BF16, C::latent, T);
    kernels::rmsnorm(lat.data, C::latent, T, b.latent_norm, C::rms_epsilon, latn.data, rd.s);
    linear(rd, latn, b.latent_up, out);
    lora(rd, b.latent_up, 0, latn, out);
    if (rd.r != nullptr && rd.r->routing.ids != nullptr && rd.r->routing.top_k == K) {
        CUDA_CHECK(cudaMemcpyAsync(rd.r->routing.ids + static_cast<std::int64_t>(b.index) * rd.r->routing.columns * K,
                                   ids.data, static_cast<std::size_t>(P) * 4, cudaMemcpyDeviceToDevice, rd.s));
    }
}

/// The block-start reads of `b` (the mixer's, and an MoE block's shortcut) into `xa` / `sc`.
kernels::WideReadArgs attn_read_of(const load::BlockWeights& b, Tensor& xa) {
    return {b.attn_read, b.attn_norm, xa.data};
}
kernels::WideReadArgs shortcut_read_of(const load::BlockWeights& b, Tensor& sc) {
    return b.kind.ffn == load::Ffn::Moe ? kernels::WideReadArgs{b.shortcut_read, b.shortcut_norm, sc.data}
                                        : kernels::WideReadArgs{};
}

/// One block. `xa` (and `sc` for an MoE block) hold its block-start reads on entry; the block's last write leaves
/// those of `next` (when non-null) in them, so every residual pass is one launch.
void run_block(Round& rd, const load::BlockWeights& b, const load::BlockWeights* next, Tensor& xa, Tensor& sc) {
    auto scope = rd.work.scope();
    const std::int32_t T = rd.T;
    void* x = rd.r->x.data;
    const float eps = C::rms_epsilon;
    Tensor u = alloc(rd, DType::BF16, D, T);
    if (b.kind.mixer == load::Mixer::Gdp) {
        gdp(rd, b, xa, u);
    } else {
        mqa(rd, b, xa, u, kv_batch_view(rd, static_cast<std::uint32_t>(b.mixer_index)));
    }
    const kernels::WideReadArgs next_a = next != nullptr ? attn_read_of(*next, xa) : kernels::WideReadArgs{};
    const kernels::WideReadArgs next_s = next != nullptr ? shortcut_read_of(*next, sc) : kernels::WideReadArgs{};
    if (b.kind.ffn == load::Ffn::None) {
        kernels::wide_write(x, rd.ld, T, u.data, nullptr, b.attn_write, b.attn_retention, C::max_forget, next_a, next_s,
                            eps, rd.s);
        return;
    }
    Tensor xf = alloc(rd, DType::BF16, D, T);
    kernels::wide_write(x, rd.ld, T, u.data, nullptr, b.attn_write, b.attn_retention, C::max_forget,
                        {b.ffn_read, b.ffn_norm, xf.data}, {}, eps, rd.s);
    if (b.kind.ffn == load::Ffn::Dense) {
        dense_ffn(rd, b.w1, b.w2, C::dense_intermediate, xf, u);
        kernels::wide_write(x, rd.ld, T, u.data, nullptr, b.ffn_write, b.ffn_retention, C::max_forget, next_a, next_s,
                            eps, rd.s);
        return;
    }
    Tensor shared = alloc(rd, DType::BF16, D, T);
    dense_ffn(rd, b.shared_w1, b.shared_w2, C::shared_hidden, xf, shared);
    routed(rd, b, sc, u);
    kernels::wide_write(x, rd.ld, T, u.data, shared.data, b.ffn_write, b.ffn_retention, C::max_forget, next_a, next_s,
                        eps, rd.s);
}

const load::Weights& weights_of(const RuntimeModelView& model) {
    const BlockPayload* p = !model.full_layers.empty() ? &model.full_layers.front().projection
                            : !model.gdn_layers.empty() ? &model.gdn_layers.front().projection
                                                        : nullptr;
    if (p == nullptr || p->model == nullptr || p->model->weights == nullptr) {
        throw std::logic_error("nemochonk: the model view carries no blocks");
    }
    return *p->model->weights;
}

/// SUROGATE_SERVE_NEMO_DUMP=<dir> (parity work only; synchronises the stream): the first eager prompt round of at
/// least SUROGATE_SERVE_NEMO_DUMP_MIN columns (default 8) writes the residual after the embedding and after every block
/// as `<dir>/b<k>.bin` (k = 0 the embedding, k = block + 1), raw BF16 [T, 3 x 3072].
struct Dump {
    const char* dir = std::getenv("SUROGATE_SERVE_NEMO_DUMP");
    int min_columns = [] {
        const char* raw = std::getenv("SUROGATE_SERVE_NEMO_DUMP_MIN");
        return raw != nullptr ? std::atoi(raw) : 8;
    }();
    bool done   = false;
    bool active = false;
    void write(const Round& rd, int k) const {
        if (!active) { return; }
        const std::size_t bytes = static_cast<std::size_t>(rd.T) * C::residual * 2;
        std::vector<std::uint16_t> host(bytes / 2);
        CUDA_CHECK(cudaStreamSynchronize(rd.s));
        CUDA_CHECK(cudaMemcpy2D(host.data(), C::residual * 2, rd.r->x.data, static_cast<std::size_t>(rd.ld) * 2,
                                C::residual * 2, static_cast<std::size_t>(rd.T), cudaMemcpyDeviceToHost));
        const std::string path = std::string(dir) + "/b" + std::to_string(k) + ".bin";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(host.data(), 1, bytes, f);
            std::fclose(f);
        }
    }
};

Dump& dump_state() {
    thread_local Dump d; // per thread: pipeline stages may run on several
    return d;
}


} // namespace

void Variant::run_visits(const ModelView& model, family::VisitRound& r) {
    if (r.work == nullptr || r.state == nullptr || r.x.data == nullptr || r.positions.data == nullptr) {
        throw std::logic_error("nemochonk: incomplete visit round");
    }
    if (r.x.ne[0] != C::residual) { throw std::logic_error("nemochonk: the residual is not [3 x 3072, T]"); }
    if (!r.sequence_kv.valid() && r.text_kv == nullptr) { throw std::logic_error("nemochonk: a round needs a KV view"); }
    const load::Weights& w = weights_of(model);
    Round rd{&r, w, *r.work, r.stream, r.x.ne[1], r.x.nb[1] / 2, {}};
    auto round_scope = rd.work.scope();
    // Segments: one sequence each (B = 1). Their KV rows go to the device with one host copy before the first block.
    constexpr int kSegInts = 4; // 16-byte aligned rows for the attention's I32 metadata
    std::vector<std::int32_t> seg_ints;
    Tensor seg_dev;
    if (!r.segments.empty()) {
        seg_dev = rd.work.alloc(DType::I32, {static_cast<std::int32_t>(kSegInts * r.segments.size())});
    }
    for (std::size_t i = 0; i < r.segments.size(); ++i) {
        const family::VisitSegment& seg = r.segments[i];
        Group g;
        g.column    = seg.column;
        g.width     = seg.count;
        g.batch     = 1;
        g.positions = Tensor(static_cast<std::int32_t*>(r.positions.data) + seg.column, DType::I32, {seg.count, 1});
        auto* ints  = static_cast<std::int32_t*>(seg_dev.data) + kSegInts * i;
        std::int32_t row = 0;
        if (seg.table_row.data != nullptr && !r.sequence_kv.valid()) {
            g.table_rows = seg.table_row.view({1});
        } else {
            if (!r.sequence_kv.valid() && seg.kv_table_row < 0) {
                throw std::logic_error("nemochonk: a segment without a KV row");
            }
            row          = r.sequence_kv.valid() ? 0 : seg.kv_table_row;
            g.table_rows = Tensor(ints, DType::I32, {1});
        }
        seg_ints.insert(seg_ints.end(), {row, 0, 0, 0});
        g.lanes   = kernels::Lanes{.count = 1, .column = seg.column, .width = seg.count, .slots = nullptr,
                                   .slot = seg.state_slot, .valid = nullptr};
        g.segment = &seg;
        // A prompt segment's first column sees kv_base + 1 keys; the bound needs only to hold for every row.
        g.envelope.min_visible_keys = 1;
        g.envelope.max_visible_keys = std::max<std::uint32_t>(r.max_visible_keys, static_cast<std::uint32_t>(seg.count));
        rd.groups.push_back(g);
    }
    if (!seg_ints.empty()) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(rd.s, &capture));
        if (capture != cudaStreamCaptureStatusNone) {
            throw std::logic_error("nemochonk: prompt segments are not captured into graphs");
        }
        CUDA_CHECK(cudaMemcpyAsync(seg_dev.data, seg_ints.data(), seg_ints.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, rd.s));
    }
    if (r.block != nullptr && r.block->batch > 0) {
        const family::VisitBlock& b = *r.block;
        const bool record = b.mode == family::VisitStateMode::Record;
        if (record && (r.records.old == nullptr || b.width > r.records.width_max || b.batch > r.records.batch_max ||
                       r.records.visits != C::gdp_blocks ||
                       visit_records_capacity(r.records) < verify_record_bytes(r.records))) {
            throw std::logic_error("nemochonk: a verify round without room in the visit records");
        }
        Group g;
        g.column     = b.column;
        g.width      = b.width;
        g.batch      = b.batch;
        g.positions  = b.positions;
        g.valid      = b.valid_columns;
        g.table_rows = b.kv_table_rows;
        g.envelope   = b.envelope;
        g.lanes      = kernels::Lanes{.count = b.batch, .column = b.column, .width = b.width,
                                      .slots = static_cast<const std::int32_t*>(b.state_slots.data), .slot = 0,
                                      .valid = static_cast<const std::int32_t*>(b.valid_columns.data),
                                      .persist = !record};
        g.record     = record;
        rd.groups.push_back(g);
    }
    if (rd.groups.empty()) { throw std::logic_error("nemochonk: a round with no columns"); }
    if (r.sequence_kv.valid() && r.block != nullptr && r.block->batch > 0) {
        throw std::logic_error("nemochonk: a single-sequence round cannot carry a decode block");
    }
    // The blocks this engine runs: its pipeline stage's [first_visit, last_visit), all of which it holds, up to the
    // served depth (load::stage_bind_options; a stage past the depth hands the residual on untouched).
    if (r.first_visit != w.first_block || r.last_visit != w.stage_last) {
        throw std::logic_error("nemochonk: the round's blocks [" + std::to_string(r.first_visit) + ", " +
                               std::to_string(r.last_visit) + ") are not this engine's stage [" +
                               std::to_string(w.first_block) + ", " + std::to_string(w.stage_last) + ")");
    }
    const int end = w.last_block;
    Dump& d = dump_state();
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(rd.s, &capturing));
    d.active = d.dir != nullptr && !d.done && capturing == cudaStreamCaptureStatusNone && !r.segments.empty() &&
               (d.min_columns < 0 ? rd.T == -d.min_columns : rd.T >= d.min_columns) && r.first_visit == 0;
    d.write(rd, 0);
    // The block-start reads live at round scope: each block's last write leaves the next block's in them.
    Tensor xa = rd.work.alloc(DType::BF16, {D, rd.T});
    Tensor sc = rd.work.alloc(DType::BF16, {D, rd.T});
    if (r.first_visit < end) {
        const load::BlockWeights& first = w.blocks.at(static_cast<std::size_t>(r.first_visit));
        kernels::wide_read(r.x.data, rd.ld, rd.T, attn_read_of(first, xa), shortcut_read_of(first, sc), C::rms_epsilon,
                           rd.s);
    }
    for (int v = r.first_visit; v < end; ++v) {
        const load::BlockWeights* next = v + 1 < end ? &w.blocks.at(static_cast<std::size_t>(v + 1)) : nullptr;
        run_block(rd, w.blocks.at(static_cast<std::size_t>(v)), next, xa, sc);
        d.write(rd, v + 1);
    }
    if (d.active) {
        d.done   = true;
        d.active = false;
        std::fprintf(stderr, "nemochonk: dumped %d blocks of a %d-column round to %s\n", end, rd.T, d.dir);
    }
}

// ---- commit: replay the accepted verify columns into the GDP state ------------------------------------------------
// The verify round left every slot at its state from before the round and recorded the round's raw in_proj columns;
// the same conv + recurrence kernels, persisting this time, run the accepted prefix of each row. Rows ride as lanes
// (lane i = record row i, `valid` = its accepted count, 0 for a row that keeps its old state), fold_columns at a
// time through a scratch in the target state: [ints: slots | counts] [qkv BF16 16896 x fold_columns]
// [o BF16 1536 x fold_columns].

namespace {
constexpr std::size_t kFoldInts = 2 * 64;
constexpr std::size_t align256(std::size_t b) { return (b + 255U) & ~std::size_t{255}; }
constexpr std::size_t kFoldQkvOffset = align256(kFoldInts * sizeof(std::int32_t));
constexpr std::size_t kFoldOOffset =
    kFoldQkvOffset + align256(static_cast<std::size_t>(C::gdp_conv_rows) * C::fold_columns * 2);
constexpr std::size_t kFoldBytes =
    kFoldOOffset + align256(static_cast<std::size_t>(C::gdp_out_rows) * C::fold_columns * 2);
} // namespace

std::size_t Variant::visit_target_state_bytes() { return kFoldBytes; }

void Variant::visit_fold(const ModelView& model, std::span<const ops::InklingConvFoldRow> rows,
                         const family::VisitRecords& records, LinearAttentionStatePool& pool, void* target_state,
                         cudaStream_t stream) {
    if (rows.empty()) { return; }
    if (records.old == nullptr || target_state == nullptr || records.visits != C::gdp_blocks ||
        records.width_max <= 0 || records.width_max > C::fold_columns) {
        throw std::logic_error("nemochonk: a commit without verify records or fold scratch");
    }
    const load::Weights& w = weights_of(model);
    std::int32_t row_count = 0;
    for (const auto& r : rows) {
        if (r.row < 0 || r.row >= records.batch_max) { throw std::logic_error("nemochonk: a fold row outside the records"); }
        row_count = std::max(row_count, r.row + 1);
    }
    auto* bytes = static_cast<std::byte*>(target_state);
    auto* ints  = reinterpret_cast<std::int32_t*>(bytes);
    void* qkv   = bytes + kFoldQkvOffset;
    void* o     = bytes + kFoldOOffset;
    const std::int32_t per_chunk = std::min<std::int32_t>(C::fold_columns / records.width_max, 64);
    const kernels::GdpShape shape{C::gdp_heads, C::gdp_key_dim, C::gdp_value_dim, C::gdp_householder};
    const std::int64_t conv_stride      = pool.conv_slot_stride_elements();
    const std::int64_t recurrent_stride = pool.recurrent_slot_stride_elements() / 2; // FP32 elements
    for (std::int32_t first = 0; first < row_count; first += per_chunk) {
        const std::int32_t lanes_n = std::min(per_chunk, row_count - first);
        std::array<std::int32_t, kFoldInts> host{};
        bool any = false;
        for (const auto& r : rows) {
            if (r.row < first || r.row >= first + lanes_n) { continue; }
            host[static_cast<std::size_t>(r.row - first)]      = r.slot;
            host[static_cast<std::size_t>(64 + r.row - first)] = std::max(r.committed, 0);
            any = any || r.committed > 0;
        }
        if (!any) { continue; }
        CUDA_CHECK(cudaMemcpyAsync(ints, host.data(), sizeof(host), cudaMemcpyHostToDevice, stream));
        const kernels::Lanes lanes{.count = lanes_n, .column = 0, .width = records.width_max, .slots = ints, .slot = 0,
                                   .valid = ints + 64, .persist = true};
        for (const load::BlockWeights& b : w.blocks) {
            // A pipeline stage folds the GDP blocks it runs; every stage folds on the same rows.
            if (b.kind.mixer != load::Mixer::Gdp || !b.resident) { continue; }
            const auto layer = static_cast<std::uint32_t>(b.mixer_index);
            const auto* proj =
                static_cast<const std::uint16_t*>(records.old) + record_offset(records, b.mixer_index, first, 0);
            kernels::gdp_conv(proj, C::gdp_in_stored, C::gdp_conv_rows, b.gdp_conv, pool.conv.at(layer).data,
                              conv_stride, lanes, qkv, stream);
            kernels::gdp_recurrent(shape, qkv, proj, C::gdp_in_stored, C::gdp_gate_row, C::gdp_decay_row,
                                   C::gdp_beta_row, b.gdp_a_log, b.gdp_dt_bias, b.gdp_o_norm, C::rms_epsilon,
                                   static_cast<float*>(pool.recurrent.at(layer).data), recurrent_stride, lanes, o,
                                   stream);
        }
    }
}

std::size_t Variant::visit_workspace_capacity_bytes(const family::TextGeometry&, family::TextPhase,
                                                    std::int32_t batch_size, std::int32_t max_width,
                                                    std::int32_t max_columns, std::uint32_t max_visible_keys,
                                                    bool) {
    const auto up = [](std::size_t bytes) { return (bytes + 255U) & ~std::size_t{255}; };
    const std::int32_t T = std::max<std::int32_t>({max_columns, std::max(batch_size, 1) * std::max(max_width, 1), 1});
    const std::size_t t  = static_cast<std::size_t>(T);
    const std::size_t P  = t * C::experts_per_token;
    std::size_t bytes = up(64 * 4 * 4);                    // segment ints
    bytes += 5 * up(t * D * 2);                            // xa, u, sc, xf, shared
    const std::size_t gdp_bytes = up(t * C::gdp_in_stored * 2) + up(t * C::gdp_conv_rows * 2) + up(t * C::gdp_out_rows * 2) +
                                  up(t * C::gdp_heads * kernels::kGdpPrepFloats * 4);
    std::size_t mqa_bytes = 2 * up(t * C::q_rows * 2) + 2 * up(t * C::head_dim * 2) + up(t * C::ix_head_dim * 2);
    if (max_visible_keys > static_cast<std::uint32_t>(C::ix_top_k)) {
        // the DSA path: LayerNorm'd input, indexer queries / head weights, the selections, scores and split partials
        const auto keys = static_cast<std::int32_t>(max_visible_keys);
        std::size_t select = 0, attend = 0;
        if (max_columns > 0) {
            select = std::max(select, dsa::select_workspace_bytes(max_columns, 1, keys));
            attend = std::max(attend, dsa::attend_workspace_bytes(max_columns));
        }
        if (batch_size > 0 && max_width > 0) {
            select = std::max(select, dsa::select_workspace_bytes(batch_size * max_width, batch_size, keys));
            attend = std::max(attend, dsa::attend_workspace_bytes(batch_size * max_width));
        }
        mqa_bytes += up(t * D * 2) + up(t * C::ix_heads * C::ix_head_dim * 2) + up(t * C::ix_heads * 2) +
                     up(t * C::ix_top_k * 4) + up(t * 4) + up(select) + up(attend) + (4U << 10);
    }
    const std::size_t dense     = up(t * C::dense_intermediate * 2);
    const std::size_t moe       = up(t * C::shared_hidden * 2) + up(t * C::experts * 4) + 2 * up(P * 4) +
                            up(t * C::latent * 2) * 3 + up(kernels::expert_plan_bytes(static_cast<std::int32_t>(P), C::experts)) +
                            up(P * C::expert_hidden * 2) + up(P * C::latent * 4);
    // attention: the op's own scratch at the widest prompt and decode shapes, either cache dtype
    std::size_t attention = 0;
    ops::GqaExecutionEnvelope envelope;
    envelope.min_visible_keys = 1;
    envelope.max_visible_keys = std::max<std::uint32_t>(
        {max_visible_keys, 1U, static_cast<std::uint32_t>(std::max(max_columns, 0)), static_cast<std::uint32_t>(std::max(max_width, 0))});
    for (const DType dtype : {DType::BF16, DType::FP8_E4M3FN}) {
        if (max_columns > 0) {
            attention = std::max(attention, ops::gqa_attention_workspace_capacity_bytes(
                                                C::head_dim, C::query_heads, C::kv_heads, dtype, envelope, 1, 1,
                                                max_columns));
        }
        if (batch_size > 0 && max_width > 0) {
            attention = std::max(attention, ops::gqa_attention_workspace_capacity_bytes(
                                                C::head_dim, C::query_heads, C::kv_heads, dtype, envelope, batch_size,
                                                1, max_width));
        }
    }
    // the W8 projections' split-K scratch, booked on top of every phase (each call takes it inside its phase's scope)
    std::size_t w8 = 0;
    const std::int32_t tokens = std::max<std::int32_t>(T, 1);
    for (const auto [n, k] : {std::pair{C::gdp_in_rows, D}, std::pair{C::gdp_in_stored, D}, std::pair{D, C::gdp_out_rows}, std::pair{C::q_rows, D},
                              std::pair{C::head_dim, D}, std::pair{D, C::q_rows}, std::pair{C::dense_intermediate, D},
                              std::pair{D, C::dense_intermediate}, std::pair{C::latent, D}, std::pair{D, C::latent},
                              std::pair{C::shared_hidden, D}, std::pair{D, C::shared_hidden}}) {
        w8 = std::max(w8, ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, n, k, ops::LinearPolicy::A16Only, 1,
                                                               tokens));
    }
    bytes += std::max({gdp_bytes, mqa_bytes + up(attention), dense, moe}) + up(w8);
    return bytes + (8U << 20);
}

// ---- the MTP draft head ---------------------------------------------------------------------------------------------
// One layer on a single residual stream (params.json mtp: megatron norms, MoE with shortcut, NoPE MQA with its own KV
// plane), reference mistral_large5/nvidia/mtp.py:
//   x   = fc([norm_e(embed(token)); norm_h(h)])                 h: the target's final normed hidden (or the head's own)
//   r   = x + wo(attn(attn_norm(x)))
//   out = norm(r + (routed(shortcut_norm(x)) + shared(ffn_norm(r))))
// The DSA indexer is not run (dense attention), as in the trunk.

void Variant::mtp_forward_visit(const ModelView& model, const family::MtpVisitCall& call) {
    const load::Weights& w = weights_of(model);
    if (!w.mtp) { throw std::logic_error("nemochonk: the MTP head is not bound"); }
    if (call.work == nullptr || call.width <= 0 || call.batch <= 0) {
        throw std::logic_error("nemochonk: an incomplete MTP head call");
    }
    const load::MtpWeights& m = *w.mtp;
    const load::BlockWeights& b = m.block;
    const std::int32_t T = call.width * call.batch;
    if (call.ids.numel() != T || call.hidden.ne[0] != D || call.hidden.ne[1] != T || call.positions.numel() != T) {
        throw std::logic_error("nemochonk: MTP head shapes");
    }
    if (call.out.data != nullptr && (call.out.ne[0] != D || (call.out.ne[1] != T && call.out.ne[1] != 1))) {
        throw std::logic_error("nemochonk: MTP head output shape");
    }
    Round rd{nullptr, w, *call.work, call.stream, T, D, {}};
    auto scope = rd.work.scope();
    Group g;
    g.column     = 0;
    g.width      = call.width;
    g.batch      = call.batch;
    g.positions  = call.positions.view({call.width, call.batch});
    g.valid      = call.valid_columns;
    g.table_rows = call.kv_table_rows;
    g.envelope   = call.envelope;
    rd.groups.push_back(g);
    const float eps = C::rms_epsilon;
    const cudaStream_t s = rd.s;

    // the input projection over [norm_e(e); norm_h(h)]
    Tensor x = alloc(rd, DType::BF16, D, T);
    {
        auto stem = rd.work.scope();
        const void* e = nullptr;
        if (call.input_embeddings != nullptr) {
            e = call.input_embeddings->data;
        } else {
            Tensor emb = alloc(rd, DType::BF16, D, T);
            kernels::embed_streams(static_cast<const std::int32_t*>(call.ids.data), T, model.token_embedding.qdata, D,
                                   1, emb.data, D, s);
            e = emb.data;
        }
        Tensor cat = alloc(rd, DType::BF16, 2 * D, T);
        kernels::rmsnorm_strided(e, D, D, T, m.norm_e, eps, cat.data, 2 * D, s);
        kernels::rmsnorm_strided(call.hidden.data, call.hidden.nb[1] / 2, D, T, m.norm_h, eps,
                                 static_cast<std::uint16_t*>(cat.data) + D, 2 * D, s);
        linear(rd, cat, m.fc, x);
    }
    // the attention, over the head's plane
    Tensor sc = alloc(rd, DType::BF16, D, T);
    kernels::rmsnorm(x.data, D, T, b.shortcut_norm, eps, sc.data, s);
    {
        auto attention = rd.work.scope();
        Tensor an = alloc(rd, DType::BF16, D, T);
        kernels::rmsnorm(x.data, D, T, b.attn_norm, eps, an.data, s);
        Tensor u = alloc(rd, DType::BF16, D, T);
        mqa(rd, b, an, u, call.cache);
        kernels::add(x.data, u.data, x.data, static_cast<std::int64_t>(D) * T, s); // x is r from here
    }
    // the FFN: shared on ffn_norm(r), routed on the shortcut read of the pre-attention x
    {
        auto ffn = rd.work.scope();
        Tensor fn = alloc(rd, DType::BF16, D, T);
        kernels::rmsnorm(x.data, D, T, b.ffn_norm, eps, fn.data, s);
        Tensor shared = alloc(rd, DType::BF16, D, T);
        dense_ffn(rd, b.shared_w1, b.shared_w2, C::shared_hidden, fn, shared);
        Tensor u = alloc(rd, DType::BF16, D, T);
        routed(rd, b, sc, u);
        kernels::add(u.data, shared.data, u.data, static_cast<std::int64_t>(D) * T, s);
        kernels::add(x.data, u.data, x.data, static_cast<std::int64_t>(D) * T, s);
    }
    if (call.out.data == nullptr) { return; }
    const std::int32_t first = call.out.ne[1] == 1 ? T - 1 : 0;
    kernels::rmsnorm(static_cast<const std::uint16_t*>(x.data) + static_cast<std::int64_t>(first) * D, D, T - first,
                     m.norm, eps, call.out.data, s);
}

std::size_t Variant::mtp_visit_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t batch,
                                                        std::int32_t width, std::uint32_t max_visible_keys) {
    const auto up = [](std::size_t bytes) { return (bytes + 255U) & ~std::size_t{255}; };
    const std::int32_t T = std::max(batch, 1) * std::max(width, 1);
    const std::size_t t  = static_cast<std::size_t>(T);
    // x, sc and the stem (embedding, [2D, T] input) or the attention's / FFN's planes, then the block's own scratch
    // (its widest phase, as one round of `batch` rows of `width` columns)
    const std::size_t head = 2 * up(t * D * 2) + up(t * D * 2) + up(t * 2 * D * 2) + 3 * up(t * D * 2);
    const std::size_t fc = ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, D, 2 * D, ops::LinearPolicy::A16Only,
                                                                1, T);
    return head + up(fc) +
           visit_workspace_capacity_bytes(geometry, family::TextPhase::Verify, batch, width, T, max_visible_keys, false);
}

} // namespace sinfer::targets::nemochonk::detail
