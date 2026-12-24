// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// Copyright (c) 2025, IST Austria, developed by Erik Schultheis
// SPDX-License-Identifier: Apache-2.0
//

#ifndef SUROGATE_SRC_BINDING_PY_TRAIN_H
#define SUROGATE_SRC_BINDING_PY_TRAIN_H

#include <chrono>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <thread>
#include <functional>
#include <unordered_map>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "runtime/dsl/stage_boundary.h"

#include "config/pretrained_config.h"
#include "runtime/training/runtime_options.h"
#include "config/lora_adapter_config.h"
#include "runtime/qlora/qlora_config.h"
#include "runtime/qlora/dsl_qlora_pipeline.h"
#include "runtime/optimizers/optimizer_config.h"
#include "runtime/dsl/dsl_debug.h"
#include "kernels/decode_sampling.h"

class DataLoader;
class IModel;
class IGPUUtilTracker;
struct GPUUtilInfo;
struct sSegmentMemory;
class CommunicatorThreadsPack;
class NCCLCommunicator;
class PairCommunicator;
class PeerLink;

//! \brief A multi-GPU trainer wrapper to be used for python bindings
//! \details When wrapping the C++ Surogate core for Python, the  main source of difficulty is handling
//! multi-GPU support. The C++ version supports both multi-process and multi-thread, with
//! multi-thread being the more interesting (due to cudaMemcpy) option.
//! However, mapping multi-threading to python is problematic due to GIL (maybe that will be better once
//! free-threaded python is widely used); hence, this wrapper is used to hide all worker threads
//! from the python interface.
//!
//! Internally, we start up one thread per GPU, and keep track of its training state (`sThreadContext`).
//! Each interface function wraps the desired model call into a std::function that gets sent to the thread
//! context. Each thread runs an infinite loop, and picks up the work it has been sent. Interface functions
//! only return once the work is done. If the work function does not synchronize with the GPU, "done" in this
//! case means that the CPU execution has finished, but the GPU might still be busy. This allows overlap of
//! python execution with GPU execution.
//!
//! As a consequence of this implementation strategy, data loading in python will be slightly different than in the
//! C++ implementation. For C++, each thread has its own DataLoader, providing `B*T` tokens each step. For python,
//! we have only one interface-visible thread, which gets `nGPU*B*T` tokens per step, and splits them into `B*T`-sized
//! chunks for each GPU.
// Captured Rollout Routing Replay rows (see MultiGPUPyTrainer::decode_session_routing / last_routing_capture).
struct RoutingCaptureRows {
    int start = -1;  ///< first position covered; -1 when nothing was captured
    int layers = 0;
    int top_k = 0;
    int batch = 0;  ///< last_routing_capture: number of rows (sequences)
    std::vector<std::int16_t> rows;
};

class MultiGPUPyTrainer {
public:
    //! Single-node constructor (original)
    MultiGPUPyTrainer(int ngpus,
                      const PretrainedConfig& config,
                      RuntimeOptions options,
                      int batch_size,
                      int seq_len,
                      int grad_accum,
                      bool memcpy_all_gather,
                      bool memcpy_send_recv,
                      std::optional<LoRAAdapterConfig> lora_config = std::nullopt,
                      std::optional<modules::QLoRAConfig> qlora_config = std::nullopt);

    //! Multi-node constructor (for Ray distributed training)
    MultiGPUPyTrainer(int ngpus,
                      int node_rank,
                      int num_nodes,
                      const void* nccl_id,
                      const PretrainedConfig& config,
                      RuntimeOptions options,
                      int batch_size,
                      int seq_len,
                      int grad_accum,
                      bool memcpy_all_gather,
                      bool memcpy_send_recv,
                      std::optional<LoRAAdapterConfig> lora_config = std::nullopt,
                      std::optional<modules::QLoRAConfig> qlora_config = std::nullopt);

    ~MultiGPUPyTrainer();

    void set_adapter_path(std::string path);
    void import_weights(std::string path);
    void import_weights_from_external(std::string safetensors_path,
                                      std::vector<std::vector<qlora::ExternalWeight>> per_gpu_weights);
    void export_model(std::string path);
    // dtype "" keeps the adapter's master dtype (checkpoints); "bf16" rounds FP32 masters to BF16 (broadcasts to a
    // BF16 serving engine).
    void export_adapter(std::string path, std::string base_model_path = "", std::string dtype = "");
    void import_adapter(std::string path);
    void init_weights();
    // `loader` (optional) has its position saved with / restored from the checkpoint
    // (checkpoint.json "data-loader": seed, epoch, file_index, chunk_index); only the
    // rank-0 worker touches it, since one loader serves every local rank.
    void load_checkpoint(std::string directory, int step, DataLoader* loader = nullptr);
    void save_checkpoint(std::string directory, int step, DataLoader* loader = nullptr);
    // position_ids: [rows, T] (one plane, repeated into every plane the model has), or with
    // position_planes > 1, [position_planes, rows, T] with position_plane_stride = rows * T (MRoPE).
    void step(const std::int32_t* inputs,
              const std::int32_t* targets,
              const std::int32_t* position_ids = nullptr,
              int position_planes = 1,
              std::size_t position_plane_stride = 0);

    /// Chunked-sequence step (KV-checkpointed chunks): forward KV sweep over
    /// chunks 0..N-1, then reverse-order re-forward + backward with exact
    /// dK/dV accumulation. Input arrays are [rows, B, N*T].
    void step_chunked(const std::int32_t* inputs,
                      const std::int32_t* targets,
                      const std::int32_t* position_ids,
                      int seq_chunks);
    // position_ids: as for step().
    float validate(const std::int32_t* inputs,
                   const std::int32_t* targets,
                   const std::int32_t* position_ids = nullptr,
                   int position_planes = 1,
                   std::size_t position_plane_stride = 0);

    /// Chunked-sequence eval: forward-only chunk sweep with per-chunk losses
    /// combined weighted by valid-token counts. Arrays are [rows, B, N*T].
    float validate_chunked(const std::int32_t* inputs,
                           const std::int32_t* targets,
                           const std::int32_t* position_ids,
                           int seq_chunks);
    std::pair<float, float> update_with_config(const optimizers::OptimizerConfig& config, int step);
    std::pair<float, float> train_step_graphed(const std::int32_t* inputs,
                                               const std::int32_t* targets,
                                               const std::int32_t* position_ids,
                                               const optimizers::OptimizerConfig& config,
                                               int step);
    void stop();

    std::vector<GPUUtilInfo> get_gpu_info();

    // MoE stats (returns aux/z/load/router diagnostics plus valid flag)
    // Returns zeros with valid=false for non-MoE models
    std::tuple<float, float, float, float, float, float, float, float, float, float, bool> get_moe_stats();

    int world_size() const;
    int local_world_size() const {
        return static_cast<int>(mContexts.size());
    }
    int batch_size() const {
        return B;
    }
    int seq_length() const {
        return T;
    }

    /// Sequence length step() arrays must carry: the graph T times the
    /// chunked-sequence factor (equal to seq_length() when chunking is off).
    int step_seq_length() const {
        return seq_length() * std::max(1, mOptions.SequenceChunks);
    }
    int grad_accumulation() const {
        return mGradAccumulation;
    }
    void set_grad_accumulation(int n) {
        mGradAccumulation = n;
        mTrainMicroStep = 0;
    }
    const PretrainedConfig& config() const {
        return *mConfig;
    }
    const RuntimeOptions& options() const {
        return mOptions;
    }
    bool is_qlora() const {
        return mLoRAConfig.has_value() && mQLoRAConfig.has_value() && mQLoRAConfig->is_quantized();
    }

    std::vector<std::pair<std::string, sSegmentMemory>> get_allocations(int gpu_id);
    std::vector<std::pair<std::string, long>> get_stack_info(int gpu_id);

    // ============================================================================
    // Phase-tree / region / layout introspection (design/buffer-runtime-v4.md
    // Phase 4 debug surface). All getters run a read-only work item on rank 0
    // and return structured data for the `surogate debug tensor-*` subcommands.
    // ============================================================================

    //! Per-tid layout across forward + backward graphs.
    std::vector<dsl::DebugTensorEntry> get_debug_tensor_layout();

    //! Arena sizes + per-graph coverage / per-region counts.
    dsl::DebugArenaSummary get_debug_arena_summary();

    //! Descriptor/capability counts across forward + backward graphs.
    dsl::DebugDescriptorSummary get_debug_descriptor_summary();

    //! Deterministic fusion rewrite preview across forward + backward graphs.
    dsl::DebugFusionPreview get_debug_fusion_preview();

    //! BufferPlan schema/allocation diagnostics.
    dsl::DebugBufferPlanSummary get_debug_buffer_plan_summary();

    //! Phase tree + flattened instruction stream for one graph.
    dsl::DebugPhaseTree get_debug_phase_tree(bool is_backward);

    //! Tids whose arena byte ranges overlap within the same coloring bucket.
    //! Empty under correct compilation (modulo intentional `alias_of`).
    std::vector<dsl::DebugAliasingPair> get_debug_static_aliasing();

    //! Outputs that took the {B,T,C} shape default, across forward + backward graphs.
    std::vector<dsl::DebugShapeFallback> get_debug_shape_fallbacks();

    //! Single-tensor provenance lookup. If `name` is empty, uses `tid`;
    //! otherwise resolves via the graph's name→tid map.
    dsl::DebugTensorResolution get_debug_tensor_resolution(const std::string& name, int tid, bool is_backward);

    /// Shrink the DSL stack on every rank to the measured high-water mark plus
    /// `safety_bytes`, provided the savings exceed `min_savings_bytes`.
    /// Intended to be called exactly once by the trainer after the first full
    /// training step has returned — at that point the stack is empty and
    /// `max_utilization` reflects the true runtime peak for this (B, T).
    ///
    /// Returns per-rank (new_size, old_size) pairs. (new_size == 0) means
    /// the rank did not resize (either not worth it or stack unused).
    std::vector<std::pair<long, long>> shrink_stack_after_warmup(long safety_bytes, long min_savings_bytes);
    std::vector<std::pair<std::string, Tensor>> get_gradients(int gpu_id);

    // ---- Debug-only dispatch-PP sub-range parity (GPU 0, resident weights) -
    std::vector<float> dispatch_pp_forward_hidden(const std::int32_t* inputs);
    std::vector<float> dispatch_pp_forward_subranges(const std::int32_t* inputs, int split_after_block);
    std::vector<float> dispatch_pp_grad_norms_whole(const std::int32_t* inputs, const std::int32_t* targets);
    std::vector<float>
    dispatch_pp_grad_norms_subranges(const std::int32_t* inputs, const std::int32_t* targets, int split_after_block);
    // Round-robin forward dispatch of contiguous block stages [los[i]..his[i]]
    // across the GPU pool (stage i -> GPU i % ngpu), handing the boundary residual
    // GPU->host->GPU between stages. Returns the final hidden state as flat f32.
    std::vector<float> dispatch_pp_forward_hidden_multigpu(const std::int32_t* inputs,
                                                           const std::vector<int>& los,
                                                           const std::vector<int>& his);
    // Round-robin backward dispatch (reverse stage order) across the GPU pool,
    // handing the boundary gradients GPU->host->GPU. Returns per-block weight-grad
    // L2 norms collected from whichever GPU computed each block.
    std::vector<float> dispatch_pp_grad_norms_multigpu(const std::int32_t* inputs,
                                                       const std::int32_t* targets,
                                                       const std::vector<int>& los,
                                                       const std::vector<int>& his);
    // Per-GPU weight-residency snapshot (GPU 0; the pool is homogeneous): total
    // device-resident weight bytes, the streaming block double-buffer footprint,
    // and the slot count. Proves the dispatch-PP memory invariant — GPU weight
    // residency is bounded by the slot count, not the layer count.
    std::unordered_map<std::string, std::size_t> dispatch_pp_weight_residency();
    std::unordered_map<std::string, std::size_t> memory_report(int gpu);
    std::vector<std::pair<long, long>> set_routing_freeze(int mode);
    // One full single-GPU dispatch-PP training step (forward -> loss, backward ->
    // grads, optimizer update) through the sub-range executor. Returns the loss.
    float dispatch_pp_train_step(const std::int32_t* inputs,
                                 const std::int32_t* targets,
                                 const optimizers::OptimizerConfig& opt_config,
                                 int step_idx);
    // One full multi-GPU dispatch-PP training step: round-robin backward dispatch
    // with cross-GPU boundary handoff -> collect per-stage grads -> optimizer on the
    // master replica -> broadcast updated weights to every GPU. Returns the loss.
    // stale=true defers the optimizer update by one step (the previous step's grads
    // are applied while this step trains on weights one update behind) — the
    // RoundPipe one-step staleness. Call dispatch_pp_flush_pending at the end to
    // apply the last deferred grads.
    // Staged forward that runs THROUGH the loss stage and returns per-token
    // logprobs [num_microbatches * B * T]. The fused training step stops its
    // forward pipeline at stage N-2 (the backward recomputes the last stage), so
    // logprobs are never materialized there. GRPO needs them to form its
    // per-token gradients, which then come back in via custom_dloss below.
    // keep_boundaries: hold on to every stage's output boundary so the next
    // dispatch_pp_train_step_multigpu(reuse_forward=true) over the same rows can take
    // them as its stage inputs instead of running the same forward again.
    // base_model: the base model's log-probs instead (the LoRA delta off, same kernels),
    // e.g. the reference of a KL anchor; keeps nothing and leaves a policy pass's kept
    // boundaries and chunk states as they are.
    // position_ids (optional, host, the layout of inputs): rows of packed documents (a position
    // reset starts one); unchunked rows mask them from each other in every stage. nullptr: each row
    // is one sequence (positions 0 .. row length - 1). The same for dispatch_pp_train_step_multigpu.
    std::vector<float> dispatch_pp_forward_logprobs_multigpu(const std::int32_t* inputs,
                                                             const std::int32_t* targets,
                                                             const std::vector<int>& los,
                                                             const std::vector<int>& his,
                                                             int num_microbatches = 1,
                                                             bool keep_boundaries = false,
                                                             bool base_model = false,
                                                             const std::int32_t* position_ids = nullptr);
    // custom_dloss (optional, host [num_microbatches * B * T]): per-token gradient
    // seeds for the loss stage, replacing the built-in cross-entropy. This is how
    // GRPO/DPO-style objectives run under dispatch-PP — the caller computes the
    // per-token gradients from logprobs and hands them in, exactly as the
    // non-dispatch path does via backward_grpo(). nullptr keeps the CE behaviour.
    // reuse_forward: skip the step's forward when the last log-prob pass kept its
    // boundaries for these exact rows, stages and weights (it recomputes nothing else).
    // zero_grads / apply_update: one optimizer step over several calls (gradient
    // accumulation), so the rows' host state (stage boundaries) is held one call at a time.
    // The first call zeroes the gradients, every call adds its rows' gradients on the
    // stages' GPUs, the last applies them once, normalized by the valid tokens of all calls.
    float dispatch_pp_train_step_multigpu(const std::int32_t* inputs,
                                          const std::int32_t* targets,
                                          const std::vector<int>& los,
                                          const std::vector<int>& his,
                                          const optimizers::OptimizerConfig& opt_config,
                                          int step_idx,
                                          bool stale,
                                          int num_microbatches = 1,
                                          const float* custom_dloss = nullptr,
                                          bool reuse_forward = false,
                                          bool zero_grads = true,
                                          bool apply_update = true,
                                          const std::int32_t* position_ids = nullptr);
    // Grad norm computed by the last dispatch_pp optimizer apply (for the loss display).
    float dispatch_pp_last_grad_norm() const {
        return mDispatchPpLastGradNorm;
    }
    // Loss of the last applied dispatch-PP optimizer step: summed over all its calls (and, under cross-pipeline data
    // parallelism, over every pipeline), per valid token of the whole step.
    float dispatch_pp_last_step_loss() const {
        return mDppLastStepLoss;
    }

    // ---- dispatch-PP cross-pipeline data parallelism ----
    // Several processes (typically one per host) each run the same dispatch-PP stage plan on their own rows. Each
    // local GPU g gets a pair communicator with GPU g of every other pipeline (nccl_ids[g], 128 bytes each, generated
    // by pipeline 0's process). At every optimizer apply the LoRA gradient arenas are summed over the pipelines and
    // the step's valid tokens / loss are summed, so every pipeline applies the same update. Collective.
    // timeout_s bounds every wait on the peers (0 = never); barrier_timeout_s bounds the apply's first exchange, which
    // also waits for the slowest pipeline's rows (< 0 = 4 x timeout_s).
    // Any error of a data-parallel exchange, and any exception out of a dispatch-PP train or scoring call while it is
    // on, tears it down on this pipeline (dispatch_pp_dp_abort), so the peers fail promptly instead of waiting; the
    // trainer itself stays usable. An apply that every pipeline refuses together (their step facts differ) and a
    // failed check_sync leave it up.
    // link_fds: connected sockets to the other pipelines, kept open from the rendezvous (ownership passes here, also
    // when the init fails). Every wait on a peer also ends as soon as one of them closes; closing them (abort, exit)
    // tells the peers at once, whatever NCCL transport they use.
    void dispatch_pp_dp_init(const std::vector<std::string>& nccl_ids,
                             int rank,
                             int size,
                             double timeout_s,
                             double barrier_timeout_s = -1.0,
                             const std::vector<int>& link_fds = {});
    // Collective teardown of the pair communicators (mid-step: dispatch_pp_dp_abort).
    void dispatch_pp_dp_close();
    // Local teardown (not collective): this pipeline leaves, every peer's next or pending exchange fails promptly,
    // an open accumulation is dropped. For error paths: a pipeline that cannot finish a step the peers expect.
    void dispatch_pp_dp_abort() noexcept;
    [[nodiscard]] bool dispatch_pp_dp_active() const {
        return !mDppDp.empty();
    }
    [[nodiscard]] int dispatch_pp_dp_rank() const {
        return mDppDpRank;
    }
    [[nodiscard]] int dispatch_pp_dp_size() const {
        return mDppDpSize;
    }
    // Host values summed over the pipelines (collective); e.g. gradients of parameters kept outside the trainer.
    std::vector<double> dispatch_pp_dp_allreduce(const std::vector<double>& values);
    // Every local GPU's LoRA state digest (lora_state_digest); throws when another pipeline's differs (collective).
    // extra_digest: the caller's digest of state kept outside the trainer (e.g. a value head and its optimizer),
    // compared across the pipelines in the same call.
    std::vector<std::uint64_t> dispatch_pp_dp_check_sync(std::uint64_t extra_digest = 0);
    // Timing of the last apply's cross-pipeline exchange: {wait_s, reduce_s, bytes}.
    std::unordered_map<std::string, double> dispatch_pp_dp_last_timing() const {
        return {{"wait_s", mDppDpLastWaitS}, {"reduce_s", mDppDpLastReduceS},
                {"bytes", static_cast<double>(mDppDpLastBytes)}};
    }
    // Top-1 token per position of the last scoring pass, laid out like its log-probs; -1 where the target was masked.
    // compute_logprobs: only with SUROGATE_LOGPROB_ARGMAX=1, empty otherwise. dispatch_pp_forward_logprobs_multigpu:
    // only with SUROGATE_LOGPROB_NO_GRAD=1 (-1 also for windows not run), all -1 otherwise.
    const std::vector<std::int32_t>& last_logprob_argmax() const {
        return mLastArgmax;
    }
    // W4A4 emulation of the routed NVFP4 experts: the checkpoint's per-expert input_scale, [layers][2][experts]
    // (0 = gate/up, 1 = down), copied to every GPU.
    void set_moe_act_input_scales(const float* host, int layers, int experts);
    /// Value-head mode on every GPU (PPO critic): FP32 [hidden] weights, nullptr = off. See DslModel::set_value_head.
    void set_value_head(const float* host_w, long columns);
    /// Sum over GPUs of the accumulated value-head weight gradient; zeroes the accumulators.
    std::vector<float> take_value_head_grad(long columns);
    /// Fresh LoRA optimizer on every GPU (zero moments, next update at step 1). See DslModel::reset_lora_optimizer.
    void reset_lora_optimizer();
    // Apply the last deferred (stale) gradients, if any.
    void dispatch_pp_flush_pending(const optimizers::OptimizerConfig& opt_config);
    std::vector<std::pair<std::string, Tensor>> get_lora_gradients(int gpu_id);
    std::vector<std::pair<std::string, Tensor>> get_lora_weights(int gpu_id);
    std::vector<std::pair<std::string, Tensor>> get_shared_base_weights();
    int get_valid_token_count(int gpu_id);
    // Per-position training losses of the current optimizer step on one GPU: the
    // run state's [B*T] loss buffer, which each forward adds its per-token losses
    // into (zeroed at micro-step 0). After the last micro-step the reduction has
    // overwritten element 0 with the step total; every other element is intact.
    std::vector<float> get_token_losses(int gpu_id);
    void set_visual_inputs(const std::int32_t* visual_pos_masks,
                           const float* visual_embeds,
                           const std::vector<const float*>& deepstack_visual_embeds);

    // Rollout Routing Replay (R3): the rollout engine's expert choices for the next micro-batch(es).
    // rows: int16 [local_gpus][num_layers][num_tokens][top_k] (contiguous per GPU), num_tokens = B * step_seq_length();
    // a row starting with -1 is not replayed. Stays set until clear_routing_replay(); the MoE top-k op then uses these
    // experts instead of its own selection (chunked steps read each chunk's slice).
    void set_routing_replay(const std::int16_t* rows, int num_layers, long num_tokens, int top_k);
    void clear_routing_replay();
    // Per GPU: {rows with an out-of-range expert id since the last set, forwards whose shape did not match}.
    std::vector<std::pair<long, long>> routing_replay_diagnostics();
    // Colocate R3 capture: while enabled, serving forwards (decode sessions, persistent decode, next_token_logits)
    // record each token's selected experts. Training forwards and replayed forwards are never captured.
    void set_routing_capture(bool enabled);
    // A decode session's (-1: the persistent decode state's) captured rows, token-major [n][num_layers][top_k],
    // for positions [start, start + n). start == -1 when nothing was captured.
    RoutingCaptureRows decode_session_routing(std::int64_t session);
    // The last next_token_logits forward's rows, [batch][tokens][num_layers][top_k] (start 0).
    RoutingCaptureRows last_routing_capture();

    // Compute per-token log-probabilities for a batch [B, T].
    // use_lora=true applies LoRA (policy model); use_lora=false skips LoRA (reference model).
    // position_ids: optional [B, T] position IDs for packed sequences (nullptr = sequential).
    // Returns B*T float log-probs; masked positions (target==-100) receive 0.
    std::vector<float> decode_logits(const std::int32_t* input_ids, int T, bool reset);
    void reset_decode_state();
    std::vector<float> decode_batch_logits(const std::int64_t* sessions,
                                           const std::int32_t* ids,
                                           const std::int32_t* offsets,
                                           const std::int32_t* resets,
                                           int count);
    void release_decode_sessions(const std::vector<std::int64_t>& sessions);
    bool cache_decode_prefix(std::int64_t session, std::int64_t prefix);
    bool restore_decode_prefix(std::int64_t prefix, std::int64_t session);
    void release_decode_prefixes(const std::vector<std::int64_t>& prefixes);
    std::vector<DecodeSampleResult> decode_batch_sample(const std::int64_t* sessions,
                                                        const std::int32_t* ids,
                                                        const std::int32_t* offsets,
                                                        const std::int32_t* resets,
                                                        int count,
                                                        const DecodeSamplingRequest* sampling);
    std::unordered_map<std::string, std::int64_t> get_decode_batch_stats();
    void set_decode_cache_budget(std::int64_t bytes);
    void set_decode_memory_budget(std::int64_t bytes);
    std::vector<bool> admit_decode_sessions(const std::int64_t* sessions,
                                            const std::int32_t* counts,
                                            const std::int32_t* resets,
                                            int count,
                                            const DecodeSamplingRequest* sampling = nullptr);
    std::unordered_map<std::string, std::int64_t> get_decode_cache_stats();
    std::vector<float> next_token_logits(const std::int32_t* input_ids,
                                         const std::int32_t* last_positions, int B, int T);

    std::vector<float> compute_logprobs(const std::int32_t* input_ids,
                                        const std::int32_t* targets,
                                        int B,
                                        int T,
                                        bool use_lora,
                                        const std::int32_t* position_ids = nullptr,
                                        const float* temperatures = nullptr);

    // GRPO: run one training micro-step with externally-computed per-token gradient multipliers.
    // per_token_grads[b*T + t] = -dL/d(log_prob_policy)[b, t] (the gradient w.r.t. the token loss -log p; dL/dv in
    // value-head mode).
    // Replaces the standard d_loss=1.0 seeding; call update_with_config() after grad_accum steps.
    void step_with_custom_loss(const std::int32_t* inputs,
                               const std::int32_t* targets,
                               const float* per_token_grads,
                               const std::int32_t* position_ids = nullptr,
                               const float* temperatures = nullptr);

    // GRPO single-pass: training forward that saves activations AND returns logprobs.
    // Returns B*T float logprobs extracted from the loss buffer (logprob = -loss).
    // Call backward_grpo() after computing per-token grads from these logprobs.
    // position_ids: [rows, T] (one plane, repeated into every plane the model has), or with
    // position_planes > 1, [position_planes, rows, T] with position_plane_stride = rows * T (MRoPE).
    std::vector<float> forward_for_grpo(const std::int32_t* inputs,
                                        const std::int32_t* targets,
                                        const std::int32_t* position_ids = nullptr,
                                        const float* temperatures = nullptr,
                                        int position_planes = 1,
                                        std::size_t position_plane_stride = 0);

    // GRPO backward pass using activations saved by forward_for_grpo().
    // Inputs/targets/position_ids are reused from forward_for_grpo (already in GPU buffers).
    void backward_grpo(const float* per_token_grads);

    void step_grpo_native(const std::int32_t* inputs,
                          const std::int32_t* targets,
                          const float* inference_logprobs,
                          const float* advantages,
                          const std::uint8_t* loss_mask,
                          const std::int32_t* sample_starts,
                          const std::int32_t* sample_ends,
                          int sample_count,
                          const std::int32_t* position_ids,
                          const float* temperatures,
                          const float* teacher_logprobs,
                          float loss_scale,
                          float ipo_mask_low,
                          float ipo_mask_high,
                          float adv_tau,
                          float teacher_tau,
                          float kl_tau,
                          float ratio_clip,
                          int position_planes = 1,
                          std::size_t position_plane_stride = 0);
    /// Chunked-sequence GRPO micro-step (mirrors step_chunked): KV sweep over
    /// chunks, then reverse re-forward + windowed GRPO dloss + backward.
    /// Taken automatically by step_grpo_native when SequenceChunks > 1;
    /// per-token arrays and sample ranges are GLOBAL over [rows, B, N*T].
    void step_grpo_native_chunked(const std::int32_t* inputs,
                                  const std::int32_t* targets,
                                  const float* inference_logprobs,
                                  const float* advantages,
                                  const std::uint8_t* loss_mask,
                                  const std::int32_t* sample_starts,
                                  const std::int32_t* sample_ends,
                                  int sample_count,
                                  const std::int32_t* position_ids,
                                  const float* temperatures,
                                  const float* teacher_logprobs,
                                  float loss_scale,
                                  float ipo_mask_low,
                                  float ipo_mask_high,
                                  float adv_tau,
                                  float teacher_tau,
                                  float kl_tau,
                                  float ratio_clip,
                                  int seq_chunks,
                                  int position_planes = 1);
    std::unordered_map<std::string, float> get_grpo_native_metrics();

    // Knowledge-distillation training micro-step: standard SFT forward/backward
    // with a top-K teacher signal. kd_ids/kd_logprobs are host arrays of shape
    // [ngpu*B, T, top_k], sliced per GPU like inputs/targets.
    void step_with_kd(const std::int32_t* inputs,
                      const std::int32_t* targets,
                      const std::int32_t* kd_ids,
                      const float* kd_logprobs,
                      const std::int32_t* position_ids,
                      int top_k,
                      float temperature,
                      float kd_weight,
                      float ce_weight,
                      bool candidate_only = false,
                      const std::string& candidate_objective = "cross_entropy");

    // Mean KD loss per valid token accumulated since the last call (rank-0
    // local, mirroring get_grpo_native_metrics). Consumes the accumulator on
    // every rank.
    float get_kd_loss();
    // Host-array layout for step_dpo_native. Per-token arrays and sample/pair
    // arrays are either shared by every GPU row (rows == 1) or carry one row
    // per host batch row. When sample_rows > 1, each sample/pair row is padded
    // with -1 to its configured capacity.
    struct DpoHostLayout {
        int token_rows = 1;
        int sample_rows = 1;
        long token_len = 0;
        long input_rows = 0;
        long input_cols = 0;
    };

    // Offline DPO micro-step. Pair arrays shard together with sample arrays.
    void step_dpo_native(const std::int32_t* inputs,
                         const std::int32_t* targets,
                         const float* ref_logprobs,
                         const std::uint8_t* loss_mask,
                         const std::int32_t* sample_starts,
                         const std::int32_t* sample_ends,
                         int sample_count,
                         const std::int32_t* pair_chosen,
                         const std::int32_t* pair_rejected,
                         int pair_count,
                         const std::int32_t* position_ids,
                         float loss_scale,
                         float beta,
                         int length_norm,
                         DpoHostLayout layout);
    std::unordered_map<std::string, float> get_dpo_native_metrics();

    // DPO reference log-probs via the fused-loss forward (fp8/multi-GPU-safe).
    // `inputs`/`targets`/`position_ids` are [host_rows*B, T] (one B-block per host
    // batch row). Returns logprobs for ALL host rows, [host_rows*B*T] in row order.
    std::vector<float> compute_ref_logprobs_dpo(const std::int32_t* inputs,
                                                const std::int32_t* targets,
                                                const std::int32_t* position_ids,
                                                int input_rows);

private:
    std::unique_ptr<PretrainedConfig> mConfig;  // unique_ptr to preserve polymorphism
    RuntimeOptions mOptions;
    std::optional<LoRAAdapterConfig> mLoRAConfig;
    std::optional<modules::QLoRAConfig> mQLoRAConfig;
    int B;
    int T;

    int mTrainMicroStep = 0;
    int mEvalStep = 0;
    int mGradAccumulation = 1;
    // Controls metric aggregation after a DPO step with distinct host rows.
    bool mDpoShardedRows = false;

    std::unique_ptr<CommunicatorThreadsPack> mThreads;
    struct sFullStepGraphState {
        Tensor chunk_pos_scratch;  ///< pinned [planes, B, chunk_T] staging for chunked pos ids
        cudaGraphExec_t graph_exec = nullptr;
        bool captured = false;
        int captured_B = 0;
        int captured_T = 0;
        int captured_grad_accum = 0;
        bool has_stack_checkpoint = false;
        std::byte* stack_top = nullptr;
        std::size_t stack_alloc_count = 0;
        int captured_doc_cap = 0;
        Tensor opt_params;
        Tensor opt_step;
        std::vector<Tensor> inputs;
        std::vector<Tensor> targets;
        std::vector<Tensor> position_ids;

        /// Destroy the captured graph and clear capture/stack-checkpoint
        /// state. Leaves the pinned I/O buffers (`opt_params`, `opt_step`,
        /// `inputs`, `targets`, `position_ids`) intact — those are still
        /// valid after a stack resize since they live in the allocator.
        void reset_capture() {
            if (graph_exec) {
                (void)cudaGraphExecDestroy(graph_exec);
                graph_exec = nullptr;
            }
            captured = false;
            has_stack_checkpoint = false;
            stack_top = nullptr;
            stack_alloc_count = 0;
            captured_doc_cap = 0;
        }
    };
    struct sThreadContext {
        NCCLCommunicator* Communicator;
        std::unique_ptr<IModel> Model;
        std::unique_ptr<IGPUUtilTracker> GPUUtil;
        std::unique_ptr<sFullStepGraphState> FullStepGraph;
        std::function<void(sThreadContext& ctx)> Work;
    };
    std::vector<sThreadContext> mContexts;
    // Rollout Routing Replay under chunked-sequence steps: the replay rows cover the full [B, T_full] step sequence
    // while each chunk forward (and its backward recompute) runs [B, T] tokens, so every chunk reads the rows from its
    // first token. With B == 1 that is a contiguous slice; B > 1 interleaves rows across batch entries, which a slice
    // cannot express, so it is refused while replay is active. No-op without replay.
    static void set_chunk_replay_offset(sThreadContext& ctx, long chunk_start, int batch);
    /// Rollout Routing Replay rows are set (set_routing_replay) and not cleared yet.
    [[nodiscard]] bool routing_replay_active() const;
    /// Refuses, before any work runs, a call that reads replay rows it cannot slice per chunk or per micro-step:
    /// batch_size > 1 under chunked-sequence training, or a path without per-chunk offsets (`where` names it).
    void check_routing_replay(const char* where, bool supported) const;
    /// One host row of a chunked step: its position ids and what supervises it (SFT targets, -100 = none; or a GRPO
    /// loss mask), `length` tokens each.
    struct SupervisedRow {
        const std::int32_t* positions = nullptr;
        const std::int32_t* targets = nullptr;
        const std::uint8_t* loss_mask = nullptr;
        long host_row = 0;  ///< the row's index in the host arrays (named in the error)
    };
    /// Chunked-sequence training isolates packed documents in attention only: a gated-delta-rule state or a causal
    /// conv tail runs along the whole row. Refuses (std::invalid_argument, before any work) rows whose supervised
    /// tokens follow a document start (a position reset) on a model with such layers, unless
    /// RuntimeOptions::AllowPackedChunkedGdn, which warns once instead (Qwen4's qwen4_ple refuses packed documents in
    /// any case). A reset after the last supervised token (padding) passes: only the router aux / z losses, which
    /// cover every token, read the state carried into it.
    void check_packed_chunked_documents(const char* where, const std::vector<SupervisedRow>& rows, long length) const;
    /// The same refusal for an unchunked call on a model whose Mamba2 scan carries its state from one packed document
    /// into the next; nothing to do for any other model, or with doc_masking off (a row is one sequence then).
    void check_packed_documents(const char* where,
                                const std::int32_t* positions,
                                const std::int32_t* targets,
                                const std::uint8_t* loss_mask) const;
    [[nodiscard]] bool refuses_packed_documents() const;
    [[noreturn]] static void refuse_packed_document(const char* where, long row, long start);
    /// dispatch-PP with position ids ([rows, length], a reset starts a packed document): the refusals above for the
    /// call's rows. Unchunked rows (chunks 1) need it only for a Mamba2 scan; under sequence chunks the
    /// gated-delta-rule / causal-conv carries refuse as check_packed_chunked_documents does. Nothing without positions.
    void dpp_check_packed_documents(const char* where,
                                    const std::int32_t* positions,
                                    const std::int32_t* targets,
                                    long rows,
                                    long length,
                                    int chunks) const;
    /// The host rows of [rows, length] arrays the local ranks read in a chunked step (rank i: row block
    /// host_batch_row_for_local_rank(i)); a GRPO loss mask is the one row block every rank uploads. Empty without
    /// position ids.
    [[nodiscard]] std::vector<SupervisedRow> chunked_rows(const std::int32_t* positions,
                                                          const std::int32_t* targets,
                                                          const std::uint8_t* loss_mask,
                                                          long length) const;
    std::mutex mGlobalMutex;
    std::atomic<bool> mIsRunning = false;
    std::atomic<bool> mHasCrashed = false;
    std::atomic<int> mIsReady = 0;
    std::atomic<int> mWorkDone = 0;

    // dispatch-PP async per-GPU dispatch: launch work on a single GPU without the
    // global barrier of run_work, and wait per-GPU later. This lets the stage
    // scheduler run different stages/microbatches on different GPUs concurrently.
    // Per-GPU monotonic counters: dispatch bumps Pending, the worker bumps Done after
    // it finishes a work item; the GPU is free when Done==Pending. The synchronous
    // run_work path (and mWorkDone) is unchanged.
    std::unique_ptr<std::atomic<int>[]> mCtxPending;
    std::unique_ptr<std::atomic<int>[]> mCtxDone;
    void init_async_slots(std::size_t n);
    void dispatch_async(std::function<void(sThreadContext& ctx)> work, int gpu);
    // Rethrow a crashed worker's own exception (once); afterwards a generic "defunct" error.
    [[noreturn]] void rethrow_worker_crash();
    void wait_gpu(int gpu);
    // Stall diagnostics for the waiting loops of run_work / wait_gpu (comm.h WorkerPhase): print the worker phase table
    // and ask every worker for a native backtrace (written on the next poke), at most once per SUROGATE_DPP_STALL_DUMP_S
    // (default 300 s). Returns false when rate-limited (nothing printed, no new request). Called on a 45 s no-progress
    // window and when one worker stays in one phase longer than that interval.
    bool diagnose_stall(const char* why);
    void check_long_phase(std::chrono::steady_clock::time_point& last_check);
    std::chrono::steady_clock::time_point mLastStallDump{};

    std::function<void(sThreadContext& ctx)> fetch_work(sThreadContext& ctx);
    void run_work(std::function<void(sThreadContext& ctx)> work, int idx = -1);
    void main_loop(NCCLCommunicator& comm);
    void print_timing_breakdown(int step, int micro_steps);

    // dispatch-PP: apply collected grads on the master GPU (optimizer) and broadcast
    // the updated weights to every replica. opt_step_1based is the Adam step index.
    // token_scale: divide by valid_tokens (built-in CE); off for custom_dloss gradients,
    // which the caller normalized already.
    void dispatch_pp_apply_grads_(const std::vector<std::pair<std::string, std::vector<std::byte>>>& collected,
                                  const optimizers::OptimizerConfig& opt_config,
                                  int opt_step_1based,
                                  int valid_tokens,
                                  bool token_scale);
    // dispatch-PP one-step-stale state: gradients deferred from the previous step,
    // and the count of optimizer updates applied so far (1-based Adam step).
    std::vector<std::pair<std::string, std::vector<std::byte>>> mDispatchPpPendingGrads;
    int mDispatchPpAppliedStep = 0;
    int mDispatchPpPendingValidTokens = 0;  // valid-token count for the deferred (stale) grads
    bool mDispatchPpPendingTokenScale = true;
    float mDispatchPpLastGradNorm = 0.0f;
    /// dispatch-PP stage-local LoRA (each GPU holds and trains only its own stages' adapters): asked of GPU 0's model
    /// once (-1 = not yet asked).
    int mDispatchPpLoraStageLocal = -1;
    bool dispatch_pp_lora_stage_local();
    /// Stage-local LoRA: every layer of stage s must belong to GPU s % gpus under the plan the adapters were
    /// allocated with (SUROGATE_DISPATCH_STAGE_BLOCKS); a layer run elsewhere would skip its adapters.
    void check_lora_stage_plan(const std::vector<int>& los, const std::vector<int>& his, const char* caller);
    // Boundaries kept by the last log-prob pass (keep_boundaries): [stage][microbatch] output of
    // each stage but the last, valid for the rows/stages/weights summarized by mDppKeptKey.
    std::vector<std::vector<dsl::StageBoundary>> mDppKeptBoundaries;
    std::vector<std::int32_t> mLastArgmax;
    std::uint64_t mDppKeptKey = 0;
    // Bumped by every dispatch-PP weight update (and by adapter imports / checkpoint loads), so kept boundaries never
    // outlive their weights.
    std::uint64_t mDppWeightVersion = 0;
    // New LoRA weights from outside an update (import_adapter, load_checkpoint, reset_lora_optimizer): invalidate the
    // kept dispatch-PP boundaries.
    void dpp_weights_replaced();
    // Refuse to replace the LoRA weights / optimizer while stale dispatch-PP gradients are pending.
    void refuse_open_dpp_step(const char* where) const;
    // Value-head mode is on (set_value_head): training needs a custom per-token gradient dL/dv.
    bool mValueHeadOn = false;
    // Refuse a train call without dL/dv in value-head mode, before any GPU work.
    void refuse_value_head(const char* where) const;
    // An optimizer step open over several train-step calls (apply_update=false so far): the valid tokens of its
    // calls, and what the remaining calls must share with them.
    bool mDppAccumOpen = false;
    long mDppAccumValidTokens = 0;
    bool mDppAccumTokenScale = true;
    std::vector<int> mDppAccumLos, mDppAccumHis;
    std::uint64_t mDppAccumWeightVersion = 0;
    // Loss summed over the valid tokens of the open optimizer step's calls (per-token loss x valid tokens).
    double mDppAccumLossSum = 0.0;
    float mDppLastStepLoss = 0.0f;

    // Cross-pipeline data parallelism (dispatch_pp_dp_init): one pair communicator per local GPU, linking it with
    // the same GPU index of every other pipeline. Empty = off.
    std::vector<std::unique_ptr<PairCommunicator>> mDppDp;
    int mDppDpRank = 0;
    int mDppDpSize = 1;
    std::shared_ptr<PeerLink> mDppDpLink;  // liveness link to the other pipelines (see dispatch_pp_dp_init)
    std::int64_t mDppDpSeq = 0;            // host-level exchanges so far (dpp_dp_header_)
    // Tests only (env SUROGATE_DPP_DP_TEST_FAULT, read at init): "after_sum" fails this pipeline after its gradient
    // sums, before the commit, so a test can check that no pipeline applies the update.
    std::string mDppDpTestFault;
    void dpp_dp_test_fault_after_sum_() const;
    double mDppDpBarrierTimeoutS = 0.0;  // the apply's first exchange (waits for the slowest pipeline)
    double mDppDpLastWaitS = 0.0;        // the step-totals exchange: waiting for the slowest pipeline
    double mDppDpLastReduceS = 0.0;      // the gradient-arena sums
    std::size_t mDppDpLastBytes = 0;
    // Set when every pipeline refused the current apply together (their step facts differ): data parallelism stays up.
    bool mDppDpRefusedTogether = false;
    /// Sums the step's loss and valid tokens over the pipelines (GPU 0's pair), after checking that every pipeline
    /// applies the same step (stage plan, step index, loss kind, value-head mode, optimizer configuration).
    void dpp_dp_step_totals_(double& loss_sum,
                             long& valid_tokens,
                             const std::vector<int>& los,
                             const std::vector<int>& his,
                             int step_idx,
                             bool token_scale,
                             const optimizers::OptimizerConfig& opt_config);
    /// Sums this GPU's LoRA gradient arenas with its pair, in place; returns the bytes summed.
    std::size_t dpp_dp_sum_lora_grads_(sThreadContext& ctx);
    /// After this pipeline's gradient sums succeeded: one small exchange on GPU 0's pair that completes only when every
    /// pipeline got there. A pipeline whose sums failed has torn its pairs down, so the others fail here and none of
    /// them applies the update (GPU 0's thread).
    void dpp_dp_commit_(sThreadContext& ctx);
    /// Every host-level data-parallel call (an apply, dispatch_pp_dp_allreduce, check_sync) first agrees with the other
    /// pipelines on a fixed-size header (kind, payload size, sequence number), so callers that went out of step are
    /// refused on every pipeline (and data parallelism torn down) instead of pairing different exchanges.
    enum class DppDpCall : std::int64_t { Apply = 1, Allreduce = 2, CheckSync = 3 };
    void dpp_dp_header_(DppDpCall kind, std::int64_t n);
    /// Refuses (before any work) what cross-pipeline data parallelism cannot keep in step; tears it down first, so
    /// the peers do not wait for this pipeline.
    void dpp_dp_refuse_(const char* where);
    /// Runs `work` on the GPU threads (idx as run_work) and catches per GPU, so a failed exchange with the peers does
    /// not end the trainer's worker threads. Returns the first error, if any.
    std::exception_ptr dpp_dp_try_work_(const std::function<void(sThreadContext& ctx)>& work, int idx);
    /// dpp_dp_try_work_; on an error, tears data parallelism down on this pipeline and rethrows.
    void dpp_dp_run_(const std::function<void(sThreadContext& ctx)>& work, int idx);

    // Under cross-pipeline data parallelism, an exception leaving a dispatch-PP train or scoring call tears the pair
    // communicators down on this pipeline (dispatch_pp_dp_abort): the peers would otherwise wait for this pipeline
    // until their timeout. Not when every pipeline refused the apply together (mDppDpRefusedTogether).
    class DppDpErrorGuard {
    public:
        explicit DppDpErrorGuard(MultiGPUPyTrainer& trainer);
        ~DppDpErrorGuard();
        DppDpErrorGuard(const DppDpErrorGuard&) = delete;
        DppDpErrorGuard& operator=(const DppDpErrorGuard&) = delete;

    private:
        MultiGPUPyTrainer& mTrainer;
        bool mActive;
        int mUncaught;
    };
};

#endif  //SUROGATE_SRC_BINDING_PY_TRAIN_H
