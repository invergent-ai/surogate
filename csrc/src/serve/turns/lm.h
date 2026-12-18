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

    struct Batch;  // the per-step view of the calls' states
    at::Tensor gdn(const at::Tensor& x, const Linear& w, Batch& batch, int slot) const;
    at::Tensor attend(const at::Tensor& x, const Attention& w, Batch& batch, int slot, const at::Tensor& cos,
                      const at::Tensor& sin) const;
};

/// transformers' torch_chunk_gated_delta_rule (chunk 64, use_qk_l2norm_in_kernel=True), op for
/// op. q, k: [B, S, H, Dk]; v: [B, S, H, Dv]; g, beta: [B, S, H]. Returns the output
/// [B, S, H, Dv] in q's dtype and the final state [B, H, Dk, Dv] fp32.
std::pair<at::Tensor, at::Tensor> chunk_gated_delta_rule(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                                         const at::Tensor& g, const at::Tensor& beta,
                                                         const at::Tensor& initial_state);

}  // namespace sinfer::turns
