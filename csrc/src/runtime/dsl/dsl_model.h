// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// DSL model wrapper (IR validation + execution).

#ifndef SUROGATE_SRC_DSL_DSL_MODEL_H
#define SUROGATE_SRC_DSL_DSL_MODEL_H

#include "kernels/candidate_objective.h"

#include <atomic>
#include <memory>
#include <optional>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <cublas_v2.h>

#include "runtime/dsl/buffer_plan.h"
#include "runtime/dsl/stage_boundary.h"
#include "runtime/dsl/ir.h"
#include "runtime/dsl/dsl_runtime_config.h"
#include "runtime/dsl/hook_registry.h"
#include "runtime/core/model_config.h"
#include "runtime/lora/lora_config.h"
#include "runtime/lora/lora_grads_manager.h"
#include "runtime/lora/lora_optimizer_state.h"
#include "runtime/lora/lora_run_state.h"
#include "runtime/lora/lora_weights_manager.h"
#include "runtime/qlora/qlora_config.h"
#include "runtime/qlora/dsl_qlora_pipeline.h"
#include "runtime/optimizers/optimizer.h"
#include "runtime/training/model.h"
#include "utilities/allocator.h"
#include "utilities/tensor_container.h"
#include "runtime/core/qlora_provider.h"
#include "runtime/dsl/mapping_spec.h"
#include "runtime/executor/glm_decode_state.h"
#include "kernels/decode_sampling.h"

namespace modules {
struct HfMapping;
}  // namespace modules

namespace optimizers {
class AdamWOptimizer;
class AdamW8BitOptimizer;
class NorMuonOptimizer;
}  // namespace optimizers

namespace dsl {

class IGraphExecutor;
class GraphExecutor;
class DslParamStore;
class DslGradStore;
class DslRunState;
class DslWeightManager;

struct GrpoNativeLossConfig {
    float loss_scale = 1.0f;
    float ipo_mask_low = 0.2f;
    float ipo_mask_high = 0.2f;
    float adv_tau = 1.0f;
    float teacher_tau = 0.0f;
    float kl_tau = 1.0e-3f;
    float ratio_clip = 7.389056f;  // e^2 cap on the PG importance ratio
};

struct GrpoNativeMetrics {
    float policy_loss = 0.0f;
    float mismatch_kl = 0.0f;
    float masked_mismatch_kl = 0.0f;
    float unmasked_mismatch_kl = 0.0f;
    float is_masked = 0.0f;
    float is_masked_low = 0.0f;
    float is_masked_high = 0.0f;
    float teacher_kl = 0.0f;
    float keep_tokens = 0.0f;
    float total_tokens = 0.0f;
};

struct DpoNativeLossConfig {
    float loss_scale = 1.0f;
    float beta = 0.1f;
    // Divide each sequence's response-token logprob sum by its response length
    // (SimPO-style); off for minimal pairs where chosen/rejected lengths match.
    bool length_norm = false;
};

struct DpoNativeMetrics {
    float loss = 0.0f;      ///< mean -log sigmoid(beta * margin) over pairs
    float accuracy = 0.0f;  ///< fraction of pairs with margin > 0
    float margin = 0.0f;    ///< mean margin
    /// Raw pair count the means were normalized by (before the max(.,1) clamp);
    /// lets callers re-weight when combining across data-parallel ranks.
    float pair_count = 0.0f;
};

/// Configuration for the offline knowledge-distillation step.
/// Total loss: ce_weight * CE + kd_weight * tau^2 * KL(teacher_topk || student).
struct KdLossConfig {
    bool candidate_only = false;
    CandidateObjective candidate_objective = CandidateObjective::CrossEntropy;
    int top_k = 32;
    float temperature = 1.0f;
    float kd_weight = 0.5f;
    float ce_weight = 0.5f;
};

class EmptyTensorContainer final : public ITensorContainer {
public:
    void iterate_tensors(const std::function<void(std::string, const TensorShard&)>&) override {
    }
};

class DslModel final : public IModel {
public:
    // Concrete optimizer implementations access DslModel's private state
    // (params, grads, weight manager, LoRA hooks) through friendship.
    friend class ::optimizers::AdamWOptimizer;
    friend class ::optimizers::AdamW8BitOptimizer;
    friend class ::optimizers::NorMuonOptimizer;

    DslModel(const PretrainedConfig& config,
             const RuntimeOptions& options,
             const std::string& ir_json,
             const std::shared_ptr<TensorAllocator>& allocator,
             const std::optional<modules::ModularLoRAConfig>& lora_config = std::nullopt,
             const modules::QLoRAConfig& qlora_config = modules::QLoRAConfig{},
             int shard_idx = 0,
             int num_shards = 1);
    ~DslModel() override;

    void forward(Tensor inputs, Tensor position_ids, NCCLCommunicator& comm, int micro_step) override;
    float validate(Tensor inputs, Tensor position_ids, Tensor targets, NCCLCommunicator& comm, int micro_step) override;
    void backward(Tensor inputs, Tensor targets, NCCLCommunicator& comm, int grad_accum_steps, int micro_step) override;

    // ---- Chunked-sequence training (KV-checkpointed chunks) ----
    void set_sequence_chunk(int idx, int count, const ChunkPackMeta* pack = nullptr) override;
    void zero_sequence_chunk_dkv() override;
    void forward_no_save(Tensor inputs, Tensor position_ids, NCCLCommunicator& comm, int micro_step) override;

    // ---- Debug-only dispatch-PP sub-range parity (BF16 full-FT, resident) --
    // Whole-graph forward; returns the final hidden state flattened to host f32.
    std::vector<float> dispatch_pp_forward_hidden(Tensor inputs, Tensor position_ids, NCCLCommunicator& comm);
    // Forward as two contiguous block sub-ranges [0..split] then [split+1..last],
    // the boundary residual round-tripped through host; returns final hidden f32.
    std::vector<float>
    dispatch_pp_forward_subranges(Tensor inputs, Tensor position_ids, NCCLCommunicator& comm, int split_after_block);
    // Run one forward stage (blocks [lo..hi]) eagerly, leaving state resident.
    // When inject_layer >= 0, inject ``inject_host`` into get_residual(inject_layer)
    // first (the cross-GPU activation handoff). Read the result via the executor's
    // debug readers (debug_read_residual_bytes / last_block_hidden_f32).
    // include_head=false stops the last stage at its last block (no final norm, lm-head or
    // loss), for a chunked backward's KV sweep, which only rebuilds the blocks' chunk state.
    /// dispatch-PP stage boundary: the two tensors of block `layer` that the next stage reads (its residual and its
    /// sublayer output); their gradients, backward, are the same names with a "d_" prefix. Default
    /// blocks[L].res_att / blocks[L].mlp_down; a model may declare others in its IR config as
    /// "stage_boundary_fields" = "<residual template>,<output template>" with {L} for the layer index (qwen4_exp:
    /// "layer{L}.res_out,blocks[{L}].mlp_down", its wide hyper-connection residual).
    [[nodiscard]] std::pair<std::string, std::string> stage_boundary_names(int layer) const;

    void dispatch_pp_forward_stage(Tensor inputs,
                                   Tensor position_ids,
                                   NCCLCommunicator& comm,
                                   int lo,
                                   int hi,
                                   StageBoundary inject_named,
                                   bool preserve_output,
                                   bool include_head = true);
    // Run one backward stage (blocks [lo..hi]) on this GPU. Forward only this
    // stage's blocks from fwd_inject (block lo-1's residual, captured in the
    // forward pass; empty for lo==0, which forwards from the embedding), then run
    // the bounded backward for [lo..hi]. Forwarding just the stage -- instead of
    // the whole model -- bounds resident activations to one stage, so deep
    // linear-attention models don't overflow the compute stack at longer seq.
    // is_loss_stage (the stage owning the last block) backpropagates from the
    // loss; otherwise inject the incoming boundary gradients (inject_named:
    // d_blocks[hi].res_att / .mlp_down). Read results via the executor readers
    // (block_grad_norms, read_named_bytes for d_blocks[lo-1].*).
    // custom_dloss_cpu (optional, host [B*T]): when set AND this is the loss stage,
    // the backward is seeded from these per-token gradients instead of the built-in
    // cross-entropy. This is what lets GRPO/DPO-style objectives run under
    // dispatch-PP; it mirrors backward_grpo()'s custom_dloss_gpu injection. Ignored
    // on non-loss stages (they only propagate incoming boundary gradients).
    void dispatch_pp_backward_stage(Tensor inputs,
                                    Tensor targets,
                                    Tensor position_ids,
                                    NCCLCommunicator& comm,
                                    int lo,
                                    int hi,
                                    bool is_loss_stage,
                                    StageBoundary fwd_inject,
                                    StageBoundary inject_named,
                                    int micro_step = 0,
                                    int total_micro = 1,
                                    const float* custom_dloss_cpu = nullptr);
    // Whole-graph backward; returns per-block weight-grad L2 norms (block order).
    std::vector<float>
    dispatch_pp_grad_norms_whole(Tensor inputs, Tensor targets, Tensor position_ids, NCCLCommunicator& comm);
    // One full dispatch-PP training step through the forced-eager sub-range
    // executor: forward (computes the loss), backward (grads to the store), then
    // the optimizer update. Returns the step's mean loss. Single-GPU end-to-end
    // convergence keystone (the cross-GPU stage handoff is validated separately).
    float dispatch_pp_train_step(Tensor inputs,
                                 Tensor targets,
                                 Tensor position_ids,
                                 NCCLCommunicator& comm,
                                 const optimizers::OptimizerConfig& opt_config,
                                 int step_idx);
    // --- Multi-GPU dispatch training-step host-transfer primitives ---
    // Read the weight gradients for the parameters of blocks [lo..hi] (and, when
    // include_nonblock, the non-block params: lm_head / final norm) to host,
    // keyed by parameter name. The cross-GPU grad collection for the fused step.
    std::vector<std::pair<std::string, std::vector<std::byte>>>
    dispatch_pp_read_block_grads(int lo, int hi, bool include_head, bool include_embed);
    // Write gradients from host into the grad store by name (host -> device).
    void dispatch_pp_write_grads(const std::vector<std::pair<std::string, std::vector<std::byte>>>& items);
    // Zero the grad accumulators before a backward wavefront. The diagonal schedule
    // hits a stage's microbatches out of order, so grads are pre-zeroed once and every
    // backward_stage accumulates (rather than per-task zeroing).
    void dispatch_pp_zero_grads();
    // Read / write every parameter weight to / from host (the master broadcast).
    std::vector<std::pair<std::string, std::vector<std::byte>>> dispatch_pp_read_weights();
    void dispatch_pp_write_weights(const std::vector<std::pair<std::string, std::vector<std::byte>>>& items);
    // Run the optimizer over the (collected) grad store on this GPU, normalized per valid
    // token by the count published with set_dispatch_pp_valid_tokens (ValidTokenCount is not
    // populated on the collecting GPU since the dispatch backward skips the DP loss reduce),
    // or not at all for custom gradients. step_idx is 1-based.
    float
    dispatch_pp_apply_optimizer(NCCLCommunicator& comm, const optimizers::OptimizerConfig& opt_config, int step_idx);
    // Raw (summed) loss from the last forward — readable without ValidTokenCount,
    // which the dispatch backward leaves unset. Monotone with the mean loss, so it
    // tracks convergence.
    [[nodiscard]] float dispatch_pp_raw_loss() const;
    // Forward of the loss-owning stage, returning per-token logprobs. Use this
    // instead of dispatch_pp_forward_stage for the last stage: that one preserves
    // its output boundary for the next stage and skips finalize, which is wrong
    // (and crashes the launch) once the lm-head/loss ops are in range.
    std::vector<float> dispatch_pp_forward_loss_stage(
        Tensor inputs,
        Tensor targets,
        Tensor position_ids,
        NCCLCommunicator& comm,
        int lo,
        int hi,
        StageBoundary fwd_inject);
    // Per-token logprobs (B*T, = -losses) from the last forward that ran the loss
    // ops. GRPO computes its per-token gradients from these, then feeds them back
    // through dispatch_pp_backward_stage's custom_dloss_cpu.
    std::vector<float> dispatch_pp_read_logprobs();
    // Forwards with or without the LoRA delta: off detaches the executor's LoRA run state, as
    // compute_ref_logprobs does, so the base model's log-probs come from the policy's kernels.
    void set_dispatch_pp_lora_forward(bool on);
    // No-grad scoring under dispatch-PP: stage forwards keep no saves (and recycle each layer's op buffers), and the
    // loss stage writes log-probs + the top-1 token through the scoring kernels instead of the training loss.
    void set_dispatch_pp_no_grad(bool on) {
        mDispatchPpNoGrad = on;
    }
    [[nodiscard]] bool dispatch_pp_no_grad() const {
        return mDispatchPpNoGrad;
    }
    // Top-1 token per position of the last scoring forward (compute_logprobs with SUROGATE_LOGPROB_ARGMAX=1, or a
    // no-grad dispatch-PP loss stage), B*T entries, -1 where the target was masked; empty after a compute_logprobs
    // without the switch.
    [[nodiscard]] const std::vector<std::int32_t>& last_argmax() const {
        return mLastArgmax;
    }
    // W4A4 emulation of the routed NVFP4 experts: the checkpoint's per-expert ModelOpt input_scale, host array
    // [layers][2][experts] (0 = gate/up input, 1 = down input), copied to this GPU. Used by the MoE GEMM ops when
    // SUROGATE_TRAIN_W4A4_EMULATION=1.
    void set_moe_act_input_scales(const float* host, int layers, int experts);
    /// Value-head mode (PPO critic): host FP32 [hidden] weights; nullptr turns the mode off (the LM head again).
    /// The weights are copied; the gradient accumulator is zeroed on every set.
    void set_value_head(const float* host_w, long columns);
    /// Copies the accumulated value-head weight gradient (FP32 [hidden]) to host and zeroes it on the device.
    void take_value_head_grad(float* host_out, long columns);
    [[nodiscard]] bool value_head_active() const noexcept;
    /// Zero the value-head weight gradient where the LoRA gradients are zeroed (micro-step 0).
    void value_head_start_micro_step(cudaStream_t stream, int micro_step);
    // Valid (non-pad) tokens the loss stage counted for the last microbatch; the multi-GPU
    // trainer sums these across microbatches and publishes the total via the setter below so
    // dispatch_pp_apply_optimizer (which runs on the master GPU, not the loss GPU) can scale
    // the grad norm per valid token instead of per total (padded) token.
    // token_scale=false: the step's gradients came from custom per-token seeds (GRPO/DPO)
    // the caller already normalized (its loss_scale is folded into custom_dloss), so the
    // optimizer must not divide by the count as well -- as step_grpo_native_window.
    [[nodiscard]] int dispatch_pp_loss_valid_tokens() const {
        return mDispatchPpLossValidTokens;
    }
    void set_dispatch_pp_valid_tokens(int n, bool token_scale = true) {
        mDispatchPpValidTokens = n;
        mDispatchPpTokenScale = token_scale;
    }
    // Backward as two contiguous block sub-ranges (high range first, boundary
    // grad round-tripped through host); returns per-block grad norms.
    std::vector<float> dispatch_pp_grad_norms_subranges(Tensor inputs,
                                                        Tensor targets,
                                                        Tensor position_ids,
                                                        NCCLCommunicator& comm,
                                                        int split_after_block);
    void update(NCCLCommunicator& comm,
                float learning_rate,
                float beta_1,
                float beta_2,
                int t,
                float epsilon,
                float weight_decay,
                float grad_clip) override;
    void update_with_config(NCCLCommunicator& comm, const optimizers::OptimizerConfig& config, int step) override;
    /// The step the optimizer sees for the caller's step: the caller's step shifted by the offset fixed at the first
    /// update after a checkpoint load (so the count goes on from the checkpoint's own, or from 1 after a restart),
    /// >= 1. The same caller step gives the same result when asked again.
    int effective_optimizer_step(int step);
    /// Records an optimizer update that ran at this effective step (what the next checkpoint records).
    void note_optimizer_step(int effective_step);
    /// Restarts the LoRA optimizer on purpose: zero Adam moments, and the next update runs at step 1 (bias correction
    /// from the start) whatever step the caller passes. For one process that trains several adapters in turn (PPO
    /// actor / critic) and loads an adapter that is to start a fresh optimizer. AdamW and 8-bit AdamW only.
    void reset_lora_optimizer();
    /// Why reset_lora_optimizer would refuse (nullptr = it would not); read on the host before any work.
    [[nodiscard]] const char* lora_optimizer_reset_refusal() const noexcept;
    void update_with_graph_params(NCCLCommunicator& comm,
                                  const optimizers::OptimizerConfig& config,
                                  const float* opt_params,
                                  const int* opt_step);
    void prepare_optimizer_state_for_graph(NCCLCommunicator& comm, const optimizers::OptimizerConfig& config);
    void zero_grads(cudaStream_t stream);
    /// Starts an optimizer step whose first window may not be micro-step 0 (chunked GRPO skips
    /// unoccupied chunks, so its windows start wherever the occupied ones do): the executor's
    /// start-of-step work, then zeroed gradients once the previous update has read them. Later
    /// windows of the step accumulate onto those zeros, which is what micro-step 0 would do.
    void begin_training_step();
    void set_internal_graphs_enabled(bool enabled);
    [[nodiscard]] bool internal_graphs_enabled() const;
    [[nodiscard]] bool has_capture_unsafe_ops() const;
    /// Whether the forward graph has layers that carry state from token to token outside attention (gated delta
    /// rule, causal conv1d). Under chunked-sequence training they do not isolate packed documents.
    [[nodiscard]] bool has_recurrent_sequence_ops() const;
    /// Whether the forward graph has an op that refuses packed documents outright (Qwen4's per-layer n-gram
    /// embedding, qwen4_ple). Under chunked-sequence training its own check cannot see the documents.
    [[nodiscard]] bool has_document_refusing_ops() const;
    /// Whether the forward graph has a layer whose state runs from one packed document into the next, chunked or not
    /// (the Mamba2 selective scan: its kernels take no document starts).
    [[nodiscard]] bool has_document_crossing_ops() const;
    void prepare_bwd_cross_layer_for_capture();

    /// Enable cap-and-pad for outer-capture safety. See
    /// `IGraphExecutor::enable_doc_masking_pad_to_max`.
    void enable_doc_masking_pad_to_max(int max_num_docs, int num_micro_steps);

    /// Stage cu_seqlens for a specific micro-step before cudaGraphLaunch.
    /// Called by the trainer to update each ms's slice in the pinned host
    /// buffer; the captured H2D memcpy reads from a stable per-ms address.
    void stage_cu_seqlens_for_micro_step(int micro_step, const std::int32_t* cu_seqlens_cpu, int count, int total_q);

    /// Re-issue cu_seqlens H2D memcpy for the given micro-step. Called
    /// from DslModel::backward in cap-and-pad mode so each ms's backward
    /// kernels see its own cu_seqlens (the captured graph contains all
    /// forwards before any backward, and the GPU buffer is shared, so
    /// without re-issue every backward sees the LAST forward's data).
    void reissue_cu_seqlens_for_micro_step(int micro_step);

    ITensorContainer& weights() override;
    ITensorContainer& opt_momentum() override;
    ITensorContainer& opt_momentum_scales() override;
    ITensorContainer& opt_variance() override;
    ITensorContainer& opt_variance_scales() override;

    // LoRA adapter API (no-op for non-LoRA models).
    // dtype: as ModularLoRAWeightsManager::export_to_file (unset keeps the master dtype, BF16 rounds FP32 masters).
    void export_adapter(const std::string& directory,
                        NCCLCommunicator& comm,
                        const std::string& base_model_path = "",
                        std::optional<ETensorDType> dtype = std::nullopt);
    void import_adapter(const std::string& file_name, NCCLCommunicator& comm);
    void save_lora_checkpoint(const std::string& checkpoint_dir, NCCLCommunicator& comm) override;
    void load_lora_checkpoint(const std::string& checkpoint_dir, NCCLCommunicator& comm) override;

    [[nodiscard]] bool lora_enabled() const override {
        return mLoRAConfig.has_value() && mLoRAConfig->enabled();
    }
    [[nodiscard]] bool qlora_enabled() const {
        return lora_enabled() && mQLoRAConfig.is_quantized();
    }
    [[nodiscard]] bool is_moe_model() const {
        return mIsMoEModel;
    }
    [[nodiscard]] std::size_t lora_num_parameters() const {
        return mLoRAWeights ? mLoRAWeights->num_parameters() : 0;
    }
    [[nodiscard]] std::size_t qlora_quantized_weights_bytes() const;
    [[nodiscard]] float qlora_memory_savings_ratio() const;
    [[nodiscard]] std::size_t saved_buffers_total_bytes() const;
    [[nodiscard]] int saved_buffers_count() const;
    [[nodiscard]] const std::unordered_map<std::string, size_t>& saved_buffers_sizes() const;
    DslModel& base_model() {
        return *this;
    }
    [[nodiscard]] const modules::ModelConfig& config() const {
        return mModelConfig;
    }

    // Weight streaming/sharding support
    [[nodiscard]] bool is_weight_streaming_enabled() const;
    [[nodiscard]] DslWeightManager* weight_manager() {
        return mWeightManager.get();
    }
    /// Frozen resident BF16 parameters for in-process serving. No copies are made.
    std::vector<std::pair<std::string, Tensor>> shared_base_weights();

    /// Debuggability (design/buffer-runtime-v4.md Phase 4 debug surface):
    /// read-only access to the concrete graph executor so tooling can reach
    /// the compiled forward/backward graphs + phase arenas without friending.
    /// Returns nullptr if no executor has been constructed yet.
    [[nodiscard]] const GraphExecutor* graph_executor() const;
    [[nodiscard]] GraphExecutor* graph_executor();

    /// Device memory of this GPU by owner (bytes): the quantized-base weight manager's report ("wm.*"), the
    /// parameters the store keeps itself ("params.blocks" / "params.global": HC mixers, routers, ...), the phase
    /// arenas ("arena.*"), the run-state stack, LoRA weights / gradients, and cudaMemGetInfo's used bytes.
    std::vector<std::pair<std::string, std::size_t>> memory_report();

    modules::ModularLoRAWeightsManager& lora_weights();
    modules::ModularLoRAGradsManager& lora_grads();
    modules::LoRARunState& lora_run_state();
    /// 64-bit digest of this GPU's LoRA training state: the master A / B of the layers it holds, the LoRA optimizer
    /// moments (AdamW, 8-bit AdamW or NorMuon) and the optimizer step bookkeeping. Equal digests on two trainers
    /// mean the same adapters and the same next update (cross-pipeline data parallelism checks it).
    std::uint64_t lora_state_digest();
    [[nodiscard]] const modules::ModularLoRAConfig& lora_config() const {
        return *mLoRAConfig;
    }
    const DslGradStore& grads() const;
    [[nodiscard]] const HookRegistry& hook_registry() const {
        return mHookRegistry;
    }

    std::vector<std::byte> rng_state() const override;
    void set_rng_state(const std::vector<std::byte>& state) override;

    /// Set the path to a PEFT adapter to merge into base weights during import.
    /// Must be called before import_weights().
    void set_adapter_path(const std::string& path) {
        mAdapterPath = path;
    }

    /// Compute per-token log-probabilities for a batch of sequences.
    ///
    /// input_ids: CPU int32 token IDs, shape [B, T] (row-major).
    /// targets:   CPU int32 target IDs, shape [B, T]; -100 = masked positions.
    /// B, T:      Batch size and sequence length.
    /// use_lora:  If true and LoRA is enabled, apply LoRA adapters (policy model).
    ///            If false, skip LoRA (reference model).
    ///
    /// Returns a vector of B*T float log-probabilities; masked positions receive 0.
    /// position_ids: Optional CPU int32 position IDs, shape [B, T].
    ///               If nullptr, sequential [0..T-1] per row is used.
    ///               Provide explicit position_ids for packed sequences.
    /// temperatures: Optional CPU float per-token temperatures, shape [B, T].
    ///               If nullptr, uses temperature=1.0 for all tokens.
    std::vector<float> compute_logprobs(const std::int32_t* input_ids,
                                        const std::int32_t* targets,
                                        int B,
                                        int T,
                                        bool use_lora,
                                        NCCLCommunicator& comm,
                                        const std::int32_t* position_ids = nullptr,
                                        const float* temperatures = nullptr);

    /// Evaluate selected next-token logits using the resident policy, without saving backward activations.
    std::vector<float> next_token_logits(const std::int32_t* input_ids,
                                         const std::int32_t* last_positions,
                                         int B,
                                         int T,
                                         NCCLCommunicator& comm,
                                         GlmDecodeState* decode = nullptr,
                                         const std::vector<GlmDecodeState*>& decode_states = {},
                                         const DecodeSamplingRequest* sampling = nullptr,
                                         DecodeSampleResult* samples = nullptr);
    std::vector<float> decode_logits(const std::int32_t* input_ids, int T, bool reset,
                                     int capacity, NCCLCommunicator& comm);
    void reset_decode_state();

    /// Rollout Routing Replay capture for colocated serving. While on, every next_token_logits forward (decode
    /// sessions, persistent decode and the full re-forward path - never a training forward, never with replay)
    /// records the experts dispatch_moe_topk selected: decode sessions append them to their own log, the full
    /// re-forward path keeps the last forward's rows. Numerics are unchanged. Safe to call from any thread.
    void set_routing_capture(bool enabled) {
        mRoutingCaptureWanted.store(enabled);
    }
    struct RoutingCaptureRows {
        int start = -1;   ///< first position covered (-1: nothing captured)
        int layers = 0;   ///< model blocks (all NumLayers; dense blocks stay -1)
        int top_k = 0;
        int batch = 0;    ///< last_routing_capture only: rows are [batch * tokens_per_row][layers][top_k]
        std::vector<std::int16_t> rows;  ///< [n][layers][top_k]
    };
    /// Rows a decode session ran through the model (session < 0: the persistent decode state of decode_logits).
    RoutingCaptureRows decode_session_routing(std::int64_t session) const;
    /// Rows of the last full re-forward (next_token_logits without a decode state), positions from 0 per row.
    RoutingCaptureRows last_routing_capture() const;
    std::vector<float> decode_batch_logits(const std::int64_t* sessions,
                                           const std::int32_t* ids,
                                           const std::int32_t* offsets,
                                           const std::int32_t* resets,
                                           int count,
                                           int capacity,
                                           NCCLCommunicator& comm,
                                           const DecodeSamplingRequest* sampling = nullptr,
                                           DecodeSampleResult* samples = nullptr);
    void release_decode_sessions(const std::vector<std::int64_t>& sessions);
    bool cache_decode_prefix(std::int64_t session, std::int64_t prefix);
    bool restore_decode_prefix(std::int64_t prefix, std::int64_t session);
    void release_decode_prefixes(const std::vector<std::int64_t>& prefixes);
    bool evict_decode_prefix();
    void set_decode_cache_budget(std::int64_t bytes);
    void set_decode_memory_budget(std::int64_t bytes);
    void prepare_decode_workspace(int B, int T, int capacity, const DecodeSamplingRequest* sampling);
    std::vector<bool> admit_decode_sessions(const std::int64_t* sessions,
                                            const std::int32_t* counts,
                                            const std::int32_t* resets,
                                            int count,
                                            int capacity,
                                            const DecodeSamplingRequest* sampling = nullptr);
    std::unordered_map<std::string, std::int64_t> decode_batch_stats() const;
    std::unordered_map<std::string, std::int64_t> decode_cache_stats() const {
        return mGlmDecodeState ? mGlmDecodeState->stats() : std::unordered_map<std::string, std::int64_t>{};
    }

    /// Run one training micro-step with externally-computed per-token gradient multipliers.
    ///
    /// Equivalent to forward() + backward() but replaces the standard d_loss=1.0 seeding
    /// with the provided per-token gradient values.  Used by GRPO to feed
    /// -dL/d(log_prob_policy)[t] (the gradient w.r.t. the token loss -log p) directly through the LM-head backward.
    ///
    /// inputs:              Forward input tensor (from get_input_buffer()).
    /// position_ids:        Position IDs tensor (from get_position_ids_buffer()).
    /// targets:             Target token IDs tensor (from get_target_buffer()).
    /// per_token_grads_cpu: CPU float32 per-token gradient multipliers, shape [B*T].
    ///   per_token_grads_cpu[b*T + t] = -dL / d(log_prob_policy)[b, t] (dL/dv in value-head mode).
    ///   Masked positions (target==-100) should have 0 gradient.
    /// temperatures: Optional CPU float per-token temperatures, shape [B*T].
    ///   If nullptr, uses temperature=1.0 for all tokens.
    /// grad_accum_steps:    Total gradient accumulation steps.
    /// micro_step:          Current micro-step index within grad_accum_steps.
    void step_with_custom_loss(Tensor inputs,
                               Tensor position_ids,
                               Tensor targets,
                               const float* per_token_grads_cpu,
                               int grad_accum_steps,
                               int micro_step,
                               NCCLCommunicator& comm,
                               const float* temperatures = nullptr);

    /// GRPO single-pass forward: runs training forward (saves activations) AND
    /// returns per-token log-probabilities extracted from the loss buffer.
    /// The caller should compute per-token GRPO gradients from the returned logprobs
    /// and then call backward_grpo() to complete the micro-step.
    ///
    /// logprob[t] = -loss[t] where loss[t] = logsumexp - logit[target[t]].
    /// Masked positions (target == -100) receive 0.
    std::vector<float> forward_for_grpo(Tensor inputs,
                                        Tensor position_ids,
                                        Tensor targets,
                                        int grad_accum_steps,
                                        int micro_step,
                                        NCCLCommunicator& comm,
                                        const float* temperatures = nullptr);

    /// GRPO backward pass using activations saved by forward_for_grpo().
    /// Must be called after forward_for_grpo() in the same micro-step.
    void backward_grpo(Tensor inputs,
                       Tensor targets,
                       const float* per_token_grads_cpu,
                       int grad_accum_steps,
                       int micro_step,
                       NCCLCommunicator& comm);

    void step_grpo_native(Tensor inputs,
                          Tensor position_ids,
                          Tensor targets,
                          const float* inference_logprobs_cpu,
                          const float* advantages_cpu,
                          const std::uint8_t* loss_mask_cpu,
                          const std::int32_t* sample_starts_cpu,
                          const std::int32_t* sample_ends_cpu,
                          int sample_count,
                          int grad_accum_steps,
                          int micro_step,
                          NCCLCommunicator& comm,
                          const GrpoNativeLossConfig& loss_config,
                          const float* temperatures_cpu = nullptr,
                          const float* teacher_logprobs_cpu = nullptr);

    /// Chunked-sequence GRPO (mirrors MultiGPUPyTrainer::step_chunked).
    /// Upload the FULL packed sequence's per-token arrays and sample ranges
    /// once per micro-batch, then execute per-chunk windows: re-forward the
    /// chunk, seed its backward with the GRPO custom dloss computed over the
    /// window (kernel reads the full arrays at global coordinates), backward.
    /// Caller manages set_sequence_chunk()/forward_no_save() phases exactly
    /// like the SFT chunked step.
    void grpo_native_upload_full(const float* inference_logprobs_cpu,
                                 const float* advantages_cpu,
                                 const std::uint8_t* loss_mask_cpu,
                                 const std::int32_t* sample_starts_cpu,
                                 const std::int32_t* sample_ends_cpu,
                                 int sample_count,
                                 long total_tokens,
                                 bool zero_metrics,
                                 const float* temperatures_cpu = nullptr,
                                 const float* teacher_logprobs_cpu = nullptr);
    void step_grpo_native_window(Tensor inputs,
                                 Tensor position_ids,
                                 Tensor targets,
                                 long window_start,
                                 int sample_count,
                                 int grad_accum_steps,
                                 int micro_step,
                                 NCCLCommunicator& comm,
                                 const GrpoNativeLossConfig& loss_config,
                                 bool has_temperatures,
                                 bool has_teacher_logprobs);
    GrpoNativeMetrics consume_grpo_native_metrics();

    /// Knowledge-distillation training step: standard SFT forward + backward
    /// with a top-K teacher signal injected into the fused LM-head loss.
    /// Unlike the GRPO steps this keeps standard loss semantics: CE losses and
    /// ValidTokenCount accumulate across micro-steps, gradients are normalized
    /// by 1/valid_token_count (mUseTokenScale), and get_loss() reports mean CE.
    ///
    /// kd_ids_cpu / kd_logprobs_cpu: CPU arrays of shape [B*T*top_k] holding
    /// the teacher's top-K token ids / raw logprobs, row i aligned with
    /// targets[i]. The KD loss metric accumulates on device; read it once per
    /// optimizer step via consume_kd_loss_sum().
    void step_with_kd(Tensor inputs,
                      Tensor position_ids,
                      Tensor targets,
                      const std::int32_t* kd_ids_cpu,
                      const float* kd_logprobs_cpu,
                      int grad_accum_steps,
                      int micro_step,
                      NCCLCommunicator& comm,
                      const KdLossConfig& kd_config);

    /// Rank-local sum of the KD loss over all micro-steps since the last call
    /// (synchronous D2H read; zeroes the accumulator).
    float consume_kd_loss_sum();

    /// Offline DPO micro-step: forward over a packed batch of (chosen, rejected)
    /// sequences, compute the per-pair sigmoid-DPO gradient against precomputed
    /// reference log-probs, and backward through the LM head. Reuses the GRPO
    /// native scratch (the inference_logprobs buffer carries ref_logprobs).
    ///
    /// ref_logprobs_cpu: CPU FP32 [B*T] reference per-token logprob in the shifted
    ///   layout (ref[out_idx] = logprob of logical token out_idx+1; masked = any).
    /// sample_starts/ends_cpu: token ranges [start,end) of each packed sequence.
    /// pair_chosen/pair_rejected_cpu: per pair, the chosen/rejected SAMPLE index.
    void step_dpo_native(Tensor inputs,
                         Tensor position_ids,
                         Tensor targets,
                         const float* ref_logprobs_cpu,
                         const std::uint8_t* loss_mask_cpu,
                         const std::int32_t* sample_starts_cpu,
                         const std::int32_t* sample_ends_cpu,
                         int sample_count,
                         const std::int32_t* pair_chosen_cpu,
                         const std::int32_t* pair_rejected_cpu,
                         int pair_count,
                         int grad_accum_steps,
                         int micro_step,
                         NCCLCommunicator& comm,
                         const DpoNativeLossConfig& loss_config);
    DpoNativeMetrics consume_dpo_native_metrics();

    /// Per-token reference log-probs for DPO, via the SAME fused-loss forward
    /// step_dpo_native uses (fp8- and multi-GPU-safe), with NO backward. Returns
    /// logprob[i] = -loss[i] in the shifted layout (logprob of logical token i+1),
    /// matching the ref_logprobs the dpo_dloss kernel expects. Call at init: LoRA B
    /// is zero so the forward equals the start checkpoint = π_ref. Unlike
    /// compute_logprobs (forward-only + full logits) this neither trips the GDN
    /// forward-save path nor the fp8 full-logits lm-head GEMM.
    std::vector<float> compute_ref_logprobs(Tensor inputs, Tensor position_ids, Tensor targets, NCCLCommunicator& comm);

    void init_weights(NCCLCommunicator& comm) override;
    void import_weights(const std::string& file_name, bool allow_cast, NCCLCommunicator& comm) override;

    /// Import model weights from external GPU pointers (zero-copy from vLLM).
    ///
    /// Quantized weights are borrowed from the external source (no disk I/O).
    /// Non-quantized weights (norms, biases, embeddings) are still loaded from SafeTensors.
    ///
    /// @param safetensors_path  Path to HF SafeTensors (for non-quantized weights).
    /// @param external_weights  Externally-owned quantized weight descriptors.
    /// @param comm              NCCL communicator.
    void import_weights_from_external(const std::string& safetensors_path,
                                      const std::vector<qlora::ExternalWeight>& external_weights,
                                      NCCLCommunicator& comm);
    void on_restore_checkpoint(NCCLCommunicator& comm) override;
    void export_weights(const std::string& file_name, NCCLCommunicator& comm) override;
    void prepare_optimizer_for_checkpoint_load() override;

    void allocate_run_state(const RuntimeOptions& options,
                            NCCLCommunicator& comm,
                            int B,
                            int T,
                            bool allocate_optimizer) override;

    /// Schedule deferred QLoRA offloading auto-tune.  The actual tuning
    /// happens at the start of step 1 (inside invalidate_cache) after all
    /// lazy runtime allocations from step 0 are settled.
    void auto_tune_offloading();

    /// Destroy every CUDA-graph capture (whole-graph, per-layer forward/
    /// backward, split-attention segment graphs) and clear the stack
    /// checkpoints that referenced them. Intended to be called after the
    /// DSL stack buffer has been swapped — any captured tensor addresses
    /// from before the swap are invalid.
    void invalidate_cuda_graphs();

    float get_loss() const override;
    float get_accuracy() const override;

    std::string_view model_type() const override;
    IRunState& get_run_state() const override;

    // Type alias for backward compatibility — canonical definition is dsl::MappingSpec.
    using MappingSpec = ::dsl::MappingSpec;

private:
    void validate_ir();
    const Module& pick_model_module(const IRFile& ir) const;
    void validate_config_mapping(const Module& module) const;
    void validate_param_shapes(const Module& module) const;
    void calculate_gradient_norm(NCCLCommunicator& comm, float grad_clip, cudaStream_t stream, bool grads_reduced);
    void allocate_lora_run_state(NCCLCommunicator& comm, int B, int T);
    void ensure_lora_run_state(NCCLCommunicator& comm, int B, int T);
    void update_lora_adamw(NCCLCommunicator& comm,
                           float learning_rate,
                           float beta_1,
                           float beta_2,
                           int t,
                           float epsilon,
                           float weight_decay,
                           float grad_clip);
    void update_lora_adamw_graph(NCCLCommunicator& comm, float grad_clip, const float* opt_params, const int* opt_step);
    void update_lora_adamw_8bit(NCCLCommunicator& comm,
                                float learning_rate,
                                float beta_1,
                                float beta_2,
                                int t,
                                float epsilon,
                                float weight_decay,
                                float grad_clip);
    void
    update_lora_adamw_8bit_graph(NCCLCommunicator& comm, float grad_clip, const float* opt_params, const int* opt_step);
    void update_lora_normuon(NCCLCommunicator& comm, const optimizers::OptimizerConfig& config, int step);
    void calculate_lora_gradient_norm(NCCLCommunicator& comm, float grad_clip);
    /// A checkpoint load that cannot restore the optimizer moments: refuses if this trainer already holds optimizer
    /// state, otherwise makes the next update step 1 of a fresh optimizer.
    void restart_lora_optimizer(NCCLCommunicator& comm, const char* why);
    /// The step state a checkpoint load leaves: the next update's effective step (0 = the caller's step as is).
    void set_loaded_optimizer_step(int next);
    /// The optimizer step a checkpoint saved now records: the last update's effective step, or the step before the
    /// one a load set up for the next update; 0 if unknown.
    int recorded_optimizer_step() const;
    bool optimizer_step_known() const;
    void populate_lora_norm_pointers(NCCLCommunicator& comm, cudaStream_t stream);
    void initialize_lora_multi_tensor_state(NCCLCommunicator& comm, cudaStream_t stream);
    void initialize_lora_adamw_state(NCCLCommunicator& comm, cudaStream_t stream);
    void update_lora_grad_pointers(NCCLCommunicator& comm, cudaStream_t stream);
    void update_lora_adamw_grad_pointers(NCCLCommunicator& comm, cudaStream_t stream);

    std::unique_ptr<PretrainedConfig> mConfig;
    modules::ModelConfig mModelConfig;
    RuntimeOptions mOptions{};
    std::shared_ptr<TensorAllocator> mAllocator;
    std::unique_ptr<DslRunState> mRunState;
    IRFile mIr;
    const Module* mModule = nullptr;
    DslRuntimeConfig mRuntimeConfig;
    std::vector<BlockSchemaPlanRecord> mBlockSchemaPlanRecords;
    HookRegistry mHookRegistry;
    std::unique_ptr<DslParamStore> mParams;
    std::unique_ptr<DslGradStore> mGrads;
    std::unique_ptr<DslWeightManager> mWeightManager;  // Optional - for streaming/sharding
    EmptyTensorContainer mEmpty;
    std::unique_ptr<optimizers::Optimizer> mOptimizer;
    std::unique_ptr<IGraphExecutor> mExecutor;
    std::vector<std::byte> mRngState;

    // LoRA state (optional)
    std::optional<modules::ModularLoRAConfig> mLoRAConfig;
    /// NemoChonk: each block's release sublayer indices [mixer_layer, ffn_layer] (ffn_layer -1: no FFN), the layout
    /// its adapters are exported under (adapter_config.json "nemochonk_blocks"). Empty for every other model.
    std::vector<std::vector<int>> mNemoChonkBlocks;
    std::unique_ptr<modules::ModularLoRAWeightsManager> mLoRAWeights;
    std::unique_ptr<modules::ModularLoRAGradsManager> mLoRAGrads;
    std::unique_ptr<modules::LoRARunState> mLoRARunState;
    std::unique_ptr<modules::LoRAAdamWState> mLoRAAdamWState;
    std::unique_ptr<modules::LoRAAdamW8BitState> mLoRAAdamW8BitState;
    std::unique_ptr<modules::LoRANorMuonState> mLoRANorMuonState;
    bool mIsMoEModel = false;
    bool mUseTokenScale = true;  // apply 1/valid_token_count in global_norm_sqrt
    // dispatch-PP: grads are collected complete onto this GPU by hand (not via DDP),
    // so the optimizer must skip the cross-GPU grad/norm all-reduce that would
    // deadlock waiting for the idle pool.
    bool mDispatchPpLocalGrads = false;
    bool mDispatchPpNoGrad = false;
    std::vector<std::int32_t> mLastArgmax;
    // Scoring scratch (device): per-position log-probs and top-1 ids for no-grad passes; grown on demand.
    // with_logprobs = false: only the top-1 ids (compute_logprobs writes its log-probs elsewhere).
    float* mScoreLpDev = nullptr;
    std::int32_t* mScoreArgmaxDev = nullptr;
    std::size_t mScoreCap = 0;
    void ensure_score_scratch(std::size_t tokens, bool with_logprobs = true);
    float* mMoeActScalesDev = nullptr;
    // The optimizer's own step count across checkpoint loads. A load sets mOptStepNext, the effective step of the next
    // update (the checkpoint's recorded step + 1; 1 when the moments could not be restored); that update fixes
    // mOptStepOffset = caller's step - mOptStepNext. mOptStepLast is the effective step of the last update that ran,
    // which a checkpoint records. Without a recorded step (older checkpoints) the caller's step is used as is.
    int mOptStepNext = 0;
    int mOptStepOffset = 0;
    int mOptStepLast = 0;
    float* mValueHeadDev = nullptr;      // FP32 [hidden] value-head weights (value-head mode)
    float* mValueHeadGradDev = nullptr;  // FP32 [hidden] accumulated dL/dw
    long mValueHeadColumns = 0;
    float mDispatchPpLastLoss = 0.0f;         // mean loss stashed by the dispatch backward's forward
    int mDispatchPpLossValidTokens = 0;       // valid (non-pad) target tokens the loss stage counted
                                              // for the current microbatch (read back per microbatch)
    int mDispatchPpValidTokens = 0;           // valid tokens summed over the step's microbatches,
                                              // published onto the optimizer GPU for valid-token
                                              // grad-norm scaling (the dispatch path skips reduce_loss)
    bool mDispatchPpTokenScale = true;        // false: custom (pre-normalized) gradients, no 1/valid
    bool mDocMaskingActive = false;           // set by forward(), cleared by backward()
    bool mSequenceChunkActive = false;        // chunked-sequence mode (doc masking handled per chunk)
    float* mGrpoInvTemperatureGpu = nullptr;  // persists from forward_for_grpo() to backward_grpo()

    // Adapter merge state (optional — stacked LoRA)
    std::string mAdapterPath;
    std::unique_ptr<GlmDecodeState> mGlmDecodeState;
    std::atomic<bool> mRoutingCaptureWanted{false};
    RoutingCaptureRows mLastRoutingCapture;
    void record_routing_capture(const std::vector<std::int16_t>& captured, int B, int T, int layers, int top_k,
                                GlmDecodeState* decode, const std::vector<GlmDecodeState*>& decode_states);
    std::shared_ptr<DecodePagePool> mDecodePagePool = std::make_shared<DecodePagePool>();
    std::unordered_map<std::int64_t, std::shared_ptr<GlmDecodeState>> mDecodeSessions;
    std::unordered_map<std::int64_t, std::pair<std::shared_ptr<GlmDecodeState>, std::uint64_t>> mDecodePrefixes;
    std::uint64_t mDecodePrefixClock = 0;
    std::int64_t mDecodePrefixHits = 0, mDecodePrefixEvictions = 0;
    std::vector<DecodeCacheSpec> mDecodeCacheSpecs;
    DecodeWorkspaceAllocator mDecodeMetadataAllocator;
    Tensor mDecodeMetadata;
    DecodeSampler mDecodeSampler;
    std::int64_t mDecodeBatchSplits = 0;

    // QLoRA state (optional)
    modules::QLoRAConfig mQLoRAConfig;
    int mShardIdx = 0;
    int mNumShards = 1;
    // Nodes the data-parallel world spans (set by allocate_run_state). Only the first node
    // writes checkpoints, so state that differs between nodes would not survive a resume.
    int mNumNodes = 1;
    std::unique_ptr<QLoRAWeightProvider> mQLoRAProvider;

    std::unordered_map<std::string, MappingSpec> mHfMapping;
    std::unordered_map<std::string, MappingSpec> mHfExport;
};

}  // namespace dsl

#endif  // SUROGATE_SRC_DSL_DSL_MODEL_H
