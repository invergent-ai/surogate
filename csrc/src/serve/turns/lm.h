// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Language model of Realtime1-Mini-ATD: a 32-layer Qwen3.5-style hybrid (Gated DeltaNet in 24
// layers, gated GQA attention with q/k RMSNorm and partial RoPE in 8), stepped 8 tokens per
// 320 ms chunk with persistent per-call state. Only the 8 turn-token rows of the tied output
// head are computed.
#pragma once
#include "config.h"
#include "weights.h"

#include <ATen/ATen.h>

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sinfer::turns {

/// Thrown when a context needs a K/V block and its pool has none free.
struct KvPoolEmpty : std::runtime_error {
    KvPoolEmpty() : std::runtime_error("turns: no free K/V block") {}
};

/// The free K/V blocks of a pool.
class KvBlockList {
public:
    explicit KvBlockList(int64_t blocks);
    /// `count` blocks appended to `to`; false, taking none, if fewer are free.
    bool take(int64_t count, std::vector<int32_t>& to);
    void give(const int32_t* blocks, std::size_t count);
    int64_t free() const;
    int64_t total() const { return total_; }

private:
    mutable std::mutex mutex_;
    std::vector<int32_t> free_;
    int64_t total_ = 0;
};

/// The contexts of `slots` calls: their GDN states one tensor per layer and kind, so that a
/// batched step gathers and scatters them by slot index; their K/V in blocks shared by the slots.
struct LmPool {
    std::vector<at::Tensor> conv;  // per linear layer [slots, 8192, 4] bf16 (pre-convolution inputs)
    std::vector<at::Tensor> rec;   // per linear layer [slots, 32, 128, 128] fp32
    std::vector<at::Tensor> k, v;  // per attention layer [4, blocks, 512, 256] bf16 or e4m3
    std::vector<at::Tensor> k_scale, v_scale;  // Fp8E4M3: per attention layer [4, blocks, 512] bf16
    KvDtype kv_dtype = KvDtype::BFloat16;
    int64_t slots = 0, capacity = 0, blocks = 0;  // capacity: the most tokens one context holds
    std::shared_ptr<KvBlockList> free_blocks;
    /// A warm-up pool: its one slot stands for every row of a step, which all hold every block
    /// (their writes race; nothing reads them).
    bool shared_rows = false;
};

/// One call's context: views of its slot's rows in a pool, and the K/V blocks it holds. Moved, not
/// copied: two copies would give back the same blocks. Move-assign only to a state that holds no
/// blocks: the blocks it holds would not go back to the pool.
struct LmState {
    LmState() = default;
    LmState(LmState&&) = default;
    LmState& operator=(LmState&&) = default;
    LmState(const LmState&) = delete;
    LmState& operator=(const LmState&) = delete;

    std::vector<at::Tensor> conv;  // per linear layer [1, 8192, 4] bf16 (pre-convolution inputs)
    std::vector<at::Tensor> rec;   // per linear layer [1, 32, 128, 128] fp32
    std::vector<int32_t> blocks;   // its K/V blocks in the pool, in context order
    int64_t length = 0;            // tokens in the context; 0 = fresh (next step is a prefill)
    int64_t capacity = 0;
    const LmPool* pool = nullptr;  // the pool the views are of, and the slot's row in it
    int64_t slot = 0;
    std::shared_ptr<LmPool> owned;  // a state made on its own holds its one-slot pool
};

/// The views of `slot` in `pool`, at length 0, holding no K/V block (a warm-up pool's: all).
LmState pool_state(const LmPool& pool, int64_t slot);

/// Gives `state` the K/V blocks for a context of `tokens` tokens (at most its capacity); false,
/// taking none, if its pool has too few free.
bool reserve_kv(LmState& state, int64_t tokens);
/// Gives back the state's K/V blocks after its first `keep`.
void release_kv(LmState& state, std::size_t keep = 0);
/// Runs `f` when it goes out of scope, also when an exception passes (for warm-up contexts' K/V
/// blocks).
template <class F>
class OnExit {
public:
    explicit OnExit(F f) : f_(std::move(f)) {}
    ~OnExit() { f_(); }
    OnExit(const OnExit&) = delete;
    OnExit& operator=(const OnExit&) = delete;

private:
    F f_;
};
/// Attention layer `layer`'s first `tokens` cached keys (`values`: values) of `state`, as stored:
/// [4, tokens, 256] in the pool's dtype; and (Fp8E4M3) their scales [4, tokens].
at::Tensor cached_kv(const LmState& state, int layer, bool values, int64_t tokens);
at::Tensor cached_kv_scales(const LmState& state, int layer, bool values, int64_t tokens);
/// The same, read back as bf16 values [4, tokens, 256].
at::Tensor read_kv(const LmState& state, int layer, bool values, int64_t tokens);
/// Stores `k` and `v` [1, 4, T, 256] bf16 as attention layer `layer`'s positions from .. from + T
/// of `state`, which holds blocks for them.
void write_kv(LmState& state, int layer, const at::Tensor& k, const at::Tensor& v, int64_t from);
/// The first `tokens` positions of `from`'s K/V, as stored, into `to` (a pool of the same dtype),
/// which holds blocks for them.
void copy_kv(const LmState& from, LmState& to, int64_t tokens);

struct LmTrace {
    std::map<std::string, at::Tensor> tensors;  // lm_layerNN [8, 2560], lm_norm [8, 2560]
};

class LanguageModel {
public:
    LanguageModel(const Checkpoint& checkpoint, const ModelConfig& config, const at::Device& device);

    /// State for one call holding up to `capacity_tokens` context tokens, in a pool of its own
    /// with the blocks for them. The `dtype` defaults here and in new_pool are the reference's
    /// storage, for the tests and tools; they are not the server's default (kDefaultKvDtype), so
    /// server code passes the dtype it serves.
    LmState new_state(int64_t capacity_tokens, KvDtype dtype = KvDtype::BFloat16) const;

    /// Contexts for `slots` calls of up to `capacity_tokens` tokens each, zeroed GDN states, and
    /// `blocks` K/V blocks (-1: enough for every slot's whole context).
    LmPool new_pool(int64_t slots, int64_t capacity_tokens, KvDtype dtype = KvDtype::BFloat16,
                    int64_t blocks = -1) const;

    /// The chunk's input embeddings [1, 8, 2560] bf16: ids [next, audio_start, pad x4,
    /// audio_end, state], with the 4 pad rows replaced by `audio` [4, 2560].
    at::Tensor embed(const std::array<int64_t, kTokensPerChunk>& ids, const at::Tensor& audio) const;

    /// The chunks' input embeddings [B, 8, 2560] bf16: `audio` [B, 4, 2560] in the pad rows.
    at::Tensor embed(const std::vector<std::array<int64_t, kTokensPerChunk>>& ids, const at::Tensor& audio) const;

    /// embed() in two halves: the rows of the kept embedding table that `ids` look up [B x 8]
    /// int64 on the CPU, and the embeddings from those rows (on the device).
    at::Tensor embed_rows(const std::vector<std::array<int64_t, kTokensPerChunk>>& ids) const;
    at::Tensor embed_from_rows(const at::Tensor& rows, const at::Tensor& audio) const;

    /// One chunk: runs the 8 positions after state.length, appends them to the state and
    /// returns the 8 turn logits of the last position, fp32 [8] on the device (bf16 values).
    at::Tensor step(const at::Tensor& embeds, LmState& state, LmTrace* trace = nullptr) const;

    /// One chunk for each of B calls: `embeds` [B, 8, 2560], states[b] the context of row b; the
    /// states of a batch of more than one are distinct slots of one pool. Returns the logits
    /// [B, 8] fp32 on the device. Row b's arithmetic is the single-call step's, except that the
    /// GEMMs see B rows and fresh and continuing contexts share a step.
    at::Tensor step(const at::Tensor& embeds, const std::vector<LmState*>& states, LmTrace* trace = nullptr) const;

    /// LM RoPE inverse frequencies [32] fp32, computed on `device` as the reference does.
    static at::Tensor inv_freq(const at::Device& device);

private:
    struct Linear {  // Gated DeltaNet layer
        at::Tensor qkv_w, z_w, b_w, a_w, conv_w, neg_a, dt_bias, norm_w, out_w;
    };
    struct Attention {
        at::Tensor q_w, k_w, v_w, o_w, q_norm, k_norm;  // norms hold (1 + weight) in fp32
    };
    struct Layer {
        at::Tensor ln_in, ln_post;  // (1 + weight) in fp32
        at::Tensor gate_w, up_w, down_w;
        int slot = 0;  // index into the linear or attention lists and the state vectors
    };
    at::Device device_;
    std::vector<Layer> layers_;
    std::vector<Linear> linear_;
    std::vector<Attention> attention_;
    at::Tensor final_norm_;
    at::Tensor head_;   // [8, 2560] bf16: embedding rows of the turn tokens (tied head)
    at::Tensor table_;  // embedding rows of every id embed() may see
    std::map<int64_t, int64_t> table_row_;
    at::Tensor inv_freq_;

    // A step runs in kAttentionLayers + 1 segments with an attention core between each two: the
    // segments have fixed shapes for a batch size and no host synchronisation, so StepGraphs
    // captures them as CUDA graphs; the cores' shapes follow the calls' context lengths.
    friend class StepGraphs;
    // The calls of one step: their states, the slot indices to gather and scatter their GDN
    // states by, and where their K/V goes.
    struct Batch {
        const std::vector<LmState*>& states;
        int64_t size = 0;
        bool all_fresh = true, any_fresh = false;
        bool by_index = false;          // the GDN states through the pool by `index` (else the one call's views)
        const LmPool* pool = nullptr;
        at::Tensor index;               // [B] slots (by_index)
        at::Tensor fresh_rows;          // rows whose context is fresh, when only some are
        std::vector<at::Tensor> masks;  // one call: the causal mask over its cache (continuing)
        at::Tensor tail;                // B > 1: -inf above the diagonal of the last seq x seq scores
        std::vector<int64_t> lengths;   // the rows' context lengths before the step
        at::Tensor kv_rows;             // [B x seq] int64: the new tokens' rows in the pool's [4, blocks x 512, 256] view
        std::vector<at::Tensor> kv_blocks;  // per row: the blocks of its context after the step, [n] int64
        // B > 1 with the paged attention kernel (attention.h): per continuing row its row, cached
        // tokens, first block and blocks, then the blocks, int32 on the device.
        at::Tensor attn_meta;
        int attn_calls = 0, attn_max_blocks = 0;
    };
    // The tensors a segment hands to the next attention core and segment.
    struct Flow {
        at::Tensor h;              // the residual stream [B, 8, 2560] bf16 (the step's input embeddings)
        at::Tensor cos, sin;       // the rows' rotary tables [B, 8, 64] bf16
        at::Tensor residual;       // the residual stream before the attention layer whose core runs next
        at::Tensor q, k, v, gate;  // its projections after RoPE: q [B, 16, 8, 256], k and v [B, 4, 8, 256];
                                   // the output gate [B, 8, 4096]
        at::Tensor scaled;         // several calls: q / 16
        at::Tensor attn;           // the core's output [B, 16, 8, 256]
        at::Tensor logits;         // after the last segment: [B, 8] fp32
    };
    /// The calls' states for one step. Several calls gather and scatter their GDN states through
    /// the pool by slot index; one call through its own views, unless `index` (the calls' slots
    /// [B] int64 on the device, StepGraphs') is given. Gives each state the K/V blocks the step
    /// needs (KvPoolEmpty if the pool has too few free).
    Batch batch(const std::vector<LmState*>& states, int64_t seq, const at::Tensor& index = {}) const;
    /// FishAtdRotaryEmbedding of the positions lengths .. lengths + 7 of each row: one call's
    /// from its length, several calls' (or a graph's) from `lengths` [B] int64 on the device.
    void rotary(Flow& f, int64_t batch, int64_t seq, int64_t length, const at::Tensor& lengths) const;
    /// Segment s: after attention layer s - 1's core (s > 0), its output projection and MLP; the
    /// GDN layers up to attention layer s; then its projections (s < kAttentionLayers) or the
    /// final norm and head (the last segment).
    void segment(int s, Flow& f, Batch& calls, LmTrace* trace) const;
    /// Attention layer s's core: each call's new K/V into its cache, and its attention over it.
    void core(int s, Flow& f, Batch& calls) const;
    at::Tensor gdn(const at::Tensor& x, const Linear& w, Batch& batch, int slot) const;
};

/// transformers' torch_chunk_gated_delta_rule (chunk 64, use_qk_l2norm_in_kernel=True), op for
/// op. q, k: [B, S, H, Dk]; v: [B, S, H, Dv]; g, beta: [B, S, H]. Returns the output
/// [B, S, H, Dv] in q's dtype and the final state [B, H, Dk, Dv] fp32.
std::pair<at::Tensor, at::Tensor> chunk_gated_delta_rule(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                                         const at::Tensor& g, const at::Tensor& beta,
                                                         const at::Tensor& initial_state);

}  // namespace sinfer::turns
