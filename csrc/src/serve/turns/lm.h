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
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sinfer::turns {

/// The contexts of `slots` calls, one tensor per layer and kind, so that a batched step gathers
/// and scatters the GDN states of its calls by slot index.
struct LmPool {
    std::vector<at::Tensor> conv;  // per linear layer [slots, 8192, 4] bf16 (pre-convolution inputs)
    std::vector<at::Tensor> rec;   // per linear layer [slots, 32, 128, 128] fp32
    std::vector<at::Tensor> k, v;  // per attention layer [slots, 4, capacity, 256] bf16
    int64_t slots = 0, capacity = 0;
    /// A warm-up pool: its one slot stands for every row of a step (their writes race; nothing
    /// reads them).
    bool shared_rows = false;
};

/// One call's context: views of its slot's rows in a pool.
struct LmState {
    std::vector<at::Tensor> conv;  // per linear layer [1, 8192, 4] bf16 (pre-convolution inputs)
    std::vector<at::Tensor> rec;   // per linear layer [1, 32, 128, 128] fp32
    std::vector<at::Tensor> k, v;  // per attention layer [1, 4, capacity, 256] bf16
    int64_t length = 0;            // tokens in the context; 0 = fresh (next step is a prefill)
    int64_t capacity = 0;
    const LmPool* pool = nullptr;  // the pool the views are of, and the slot's row in it
    int64_t slot = 0;
    std::shared_ptr<LmPool> owned;  // a state made on its own holds its one-slot pool
};

/// The views of `slot` in `pool`, at length 0.
LmState pool_state(const LmPool& pool, int64_t slot);

struct LmTrace {
    std::map<std::string, at::Tensor> tensors;  // lm_layerNN [8, 2560], lm_norm [8, 2560]
};

class LanguageModel {
public:
    LanguageModel(const Checkpoint& checkpoint, const ModelConfig& config, const at::Device& device);

    /// State for one call holding up to `capacity_tokens` context tokens, in a pool of its own.
    LmState new_state(int64_t capacity_tokens) const;

    /// Contexts for `slots` calls of up to `capacity_tokens` tokens each, zeroed GDN states.
    LmPool new_pool(int64_t slots, int64_t capacity_tokens) const;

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
    // The calls of one step: their states, and the slot indices to gather and scatter their GDN
    // states by.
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
    /// [B] int64 on the device, StepGraphs') is given.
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
