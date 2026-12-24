// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// Compiled operation dispatch for DSL Graph executor.
//
// This module eliminates runtime dispatch overhead by pre-compiling operations
// into direct function pointer calls with pre-resolved tensors and attributes.

#ifndef SUROGATE_SRC_EXECUTOR_COMPILED_OPS_H
#define SUROGATE_SRC_EXECUTOR_COMPILED_OPS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "runtime/dsl/forward_plan.h"
#include "runtime/dsl/hook_registry.h"
#include "runtime/executor/execution_request.h"
#include "runtime/ep/ep_state.h"
#include "runtime/training/model.h"
#include "runtime/executor/graph_executor_internal.h"
#include "runtime/executor/saved_tensor_cache.h"
#include "runtime/dsl/ir.h"
#include "runtime/dsl/tensor_slot.h"
#include "runtime/dsl/tensor_slot_registry.h"
#include "runtime/dsl/stage_boundary.h"
#include "kernels/kernels.h"
#include "runtime/lora/lora_types.h"
#include "utilities/stack.h"
#include "utilities/tensor.h"
#include "runtime/dsl/graph_compiler.h"
#include "runtime/jit/gated_delta_rule_kernels.h"
#include "runtime/jit/kimi_delta_rule_kernels.h"
#include "runtime/jit/glm_dsa_kernels.h"
#include "runtime/jit/qwen4_qsa_kernels.h"
#include "runtime/jit/glm_matmul_kernels.h"

namespace ep {
class EPStrategy;
}  // namespace ep

namespace modules {
struct ModelConfig;
class ModularLoRAConfig;
class ModularLoRAWeightsManager;
class ModularLoRAGradsManager;
struct LoRARunState;
enum class MatmulOp;
enum class ForwardHookPoint;
enum class BackwardHookPoint;
using ForwardHook = std::function<void(int, cudaStream_t, ForwardHookPoint, void*)>;
using BackwardHook = std::function<void(int, bool, cudaStream_t, BackwardHookPoint, void*)>;
}  // namespace modules

namespace recipes {
class Recipe;
}  // namespace recipes

class NCCLCommunicator;
struct RuntimeOptions;

namespace dsl {

class DslRunState;
class DslParamStore;
class DslGradStore;
class DslWeightManager;

// ============================================================================
// Compiled Executor
// ============================================================================

class CompiledExecutor {
public:
    // EPStrategy moves forward/backward dispatch + combine off the executor
    // but still needs to drive the executor's tensor resolution, per-layer
    // MoE bookkeeping, and the NCCL/LoRA handles it depends on. Grant access.
    friend class ::ep::EPStrategy;

    CompiledExecutor(DslRunState& run_state,
                     DslParamStore& weights,
                     DslGradStore& grads,
                     const modules::ModelConfig& config,
                     const RuntimeOptions& options);
    ~CompiledExecutor();

    // Execute a compiled forward graph
    void
    execute_forward(const CompiledGraph& graph, NCCLCommunicator& comm, bool full, const modules::ForwardHook* hook);

    // Replay a single layer's forward ops to regenerate activations for backward.
    // This is the torch-style gradient checkpointing: save only the layer input (residual),
    // discard intermediates during forward, replay forward during backward.
    // After this call, stack contains the replayed data. The caller must restore the stack
    // after backward ops consume the data.
    void replay_layer_forward(int layer_idx,
                              long B,
                              long T,
                              const CompiledGraph& fwd_graph,
                              const modules::ForwardHook* hook);

    // Execute a compiled backward graph
    // When skip_zeroing is true, gradient buffers are assumed to already be zeroed by the caller.
    void execute_backward(const CompiledGraph& graph,
                          NCCLCommunicator& comm,
                          int grad_accum_steps,
                          int micro_step,
                          const modules::BackwardHook* hook,
                          bool skip_zeroing = false);

    // Set optional components
    void set_lora_state(const modules::ModularLoRAConfig* config,
                        modules::ModularLoRAWeightsManager* weights,
                        modules::ModularLoRAGradsManager* grads,
                        modules::LoRARunState* run_state);

    void set_weight_manager(DslWeightManager* weight_manager);
    void set_recipe(const recipes::Recipe* recipe);
    void set_hook_context(void* context);
    void set_schema_hook_registry(const HookRegistry* registry);

    /// Set profile-provided, task-scoped execution context. The compiled op
    /// layer owns interpretation because these pointers are consumed by
    /// task-specific ops; graph_executor only forwards the request boundary.
    void set_execution_request_context(const ExecutionRequest* request) {
        mExecutionRequest = request;
        mLogprobsGpu = request ? request->logprobs_gpu : nullptr;
        mArgmaxGpu = request ? request->argmax_gpu : nullptr;
        mInvTemperatureGpu = request ? request->inv_temperature_gpu : nullptr;
        mCustomDLossGpu = request ? request->custom_dloss_gpu : nullptr;
        mSkippedBackwardTensors = request ? &request->skipped_backward_tensors : nullptr;
        mKdTopkIdsGpu = request ? request->kd_topk_ids_gpu : nullptr;
        mKdTopkLogprobsGpu = request ? request->kd_topk_logprobs_gpu : nullptr;
        mKdLossAccumGpu = request ? request->kd_loss_accum_gpu : nullptr;
        mKdTopK = request ? request->kd_top_k : 0;
        mKdTemperature = request ? request->kd_temperature : 1.0f;
        mKdWeight = request ? request->kd_weight : 0.0f;
        mKdCeWeight = request ? request->kd_ce_weight : 1.0f;
        mKdCandidateOnly = request ? request->kd_candidate_only : false;
        mKdCandidateObjective = request ? request->kd_candidate_objective : CandidateObjective::CrossEntropy;
    }

    /// True when a knowledge-distillation teacher signal is attached to the
    /// current execution request.
    bool kd_active() const {
        return mKdTopkIdsGpu != nullptr;
    }

    /// Set document masking context for Flash Attention varlen dispatch.
    /// When set, dispatch_flash_attention routes to flash varlen instead of cuDNN.
    void set_doc_masking_context(const std::int32_t* cu_seqlens_gpu,
                                 const std::int32_t* cu_seqlens_cpu,
                                 int num_docs,
                                 int max_seqlen,
                                 int total_q) {
        mCuSeqlensGpu = cu_seqlens_gpu;
        mCuSeqlensCpu = cu_seqlens_cpu;
        mNumDocs = num_docs;
        mMaxDocSeqlen = max_seqlen;
        mTotalDocTokens = total_q;
    }
    void clear_doc_masking_context() {
        mCuSeqlensGpu = nullptr;
        mCuSeqlensCpu = nullptr;
        mNumDocs = 0;
        mMaxDocSeqlen = 0;
        mTotalDocTokens = 0;
    }

    // ------------------------------------------------------------------
    // Chunked-sequence training (KV-checkpointed chunks). When active,
    // dispatch_flash_attention(+backward) routes to the kvprefix backend
    // with executor-owned per-layer KV caches and FP32 dKV accumulators.
    // ------------------------------------------------------------------
    /// Activate chunk `idx` of `count` (idx = -1 deactivates). The graph's
    /// T is the chunk size; the caches cover count * T rows. `pack` carries
    /// the chunk's document geometry (packed sequences); null = one segment
    /// spanning the whole prefix.
    void set_sequence_chunk(int idx, int count, const IModel::ChunkPackMeta* pack = nullptr);
    bool sequence_chunk_active() const {
        return mChunkCount > 1 && mChunkIdx >= 0;
    }
    int sequence_chunk_idx() const {
        return mChunkIdx;
    }
    bool sequence_chunk_reuse_ep() const {
        return mChunkPack.reuse_ep;
    }
    bool sequence_chunk_kv_sweep() const {
        return sequence_chunk_active() && mChunkPack.kv_sweep;
    }
    /// Zero all layers' dKV accumulators — call once before each reverse
    /// backward sweep.
    void zero_sequence_chunk_dkv();
    /// The same for layers [lo, hi] only: a GPU running several stages starts
    /// one stage's row while another stage is still inside its own.
    void zero_sequence_chunk_dkv(int lo, int hi);
    /// Host copy of one row's chunk state (KV caches, GDN state slots, conv
    /// tails) of layers [lo, hi] after its forward over `chunks` windows, kept
    /// per slot (microbatch): the backward of the same rows restores it instead
    /// of re-running the forward over windows 0 .. chunks-2. Pinned memory, at
    /// most SUROGATE_DISPATCH_CHUNK_SNAPSHOT_GIB (default 4) per executor; a
    /// slot past the budget is not saved, and its backward re-runs the forward.
    void save_sequence_chunk_state(int lo, int hi, int slot, int chunks);
    /// Copies the first `chunks` windows of slot's saved state of layers
    /// [lo, hi] back; false (nothing copied) when no save covers them.
    bool restore_sequence_chunk_state(int lo, int hi, int slot, int chunks);
    /// Mark every saved slot stale (the pinned buffers stay for the next save).
    void invalidate_sequence_chunk_snapshots();
    /// Free all chunked-sequence state (KV caches, accumulators, scratch).
    void free_sequence_chunk_state();

    void set_recompute_fn(std::function<void(int, long, long, bool)> fn);
    void set_recompute_enabled(bool enabled);
    void set_recompute_use_graphs(bool enabled) {
        mRecomputeUseGraphs = enabled;
    }
    void set_capturing(bool capturing) {
        mCapturing = capturing;
    }
    void set_current_micro_step(int micro_step) {
        mMicroStep = micro_step;
    }

    // ---- Debug-only dispatch-PP sub-range execution -----------------------
    // Bound the eager flat-ops forward/backward loop to [lo, hi), optionally
    // skip (re)initialization / finalization so multiple contiguous segments
    // share one executor state, and force the flat-ops path (no instruction
    // stream). Defaults reproduce whole-graph behavior exactly. Resident
    // weights only; not capture-safe (eager single-GPU parity check).
    void set_forward_op_range(std::size_t lo,
                                    std::size_t hi,
                                    bool skip_init,
                                    bool skip_finalize,
                                    bool force_linear) {
        mFwdOpLo = lo;
        mFwdOpHi = hi;
        mFwdSkipInit = skip_init;
        mFwdSkipFinalize = skip_finalize;
        mForceLinear = force_linear;
    }
    void clear_forward_op_range() {
        mFwdOpLo = 0;
        mFwdOpHi = SIZE_MAX;
        mFwdSkipInit = false;
        mFwdSkipFinalize = false;
        mForceLinear = false;
        mPreserveLayer = -1;
    }
    // True while executing a dispatch-PP sub-range (force-linear flat-ops). Used to skip
    // whole-graph prep (e.g. prepare_saved_buffers_for_capture) that assumes full-model.
    bool force_linear() const {
        return mForceLinear;
    }
    void set_backward_op_range(std::size_t lo,
                                     std::size_t hi,
                                     bool skip_init,
                                     bool skip_finalize,
                                     bool force_linear) {
        mBwdOpLo = lo;
        mBwdOpHi = hi;
        mBwdSkipInit = skip_init;
        mBwdSkipFinalize = skip_finalize;
        mForceLinear = force_linear;
    }
    void clear_backward_op_range() {
        mBwdOpLo = 0;
        mBwdOpHi = SIZE_MAX;
        mBwdSkipInit = false;
        mBwdSkipFinalize = false;
        mForceLinear = false;
    }
    // Restrict the backward pass to the ops owning blocks [lo..hi] by their layer
    // attribution (robust to layer_start/end_indices not aligning with boundary
    // view ops). include_loss also runs the loss/lm-head ops (layer < 0). This is
    // the dispatch-PP stage selector; it composes with the op-index range above.
    void set_backward_layer_range(int lo, int hi, bool include_loss, bool include_embed) {
        mBwdLayerLo = lo;
        mBwdLayerHi = hi;
        mBwdLayerLoss = include_loss;
        mBwdLayerEmbed = include_embed;
        mBwdLayerFilter = true;
    }
    void clear_backward_layer_range() {
        mBwdLayerFilter = false;
        mBwdLayerLo = -1;
        mBwdLayerHi = -1;
        mBwdLayerLoss = false;
        mBwdLayerEmbed = false;
    }
    // Inject a host residual into get_residual(layer) after forward init, before
    // the op loop — the cross-GPU activation handoff for the dispatch-PP pool. A
    // resumed stage [lo..] reads get_residual(lo-1) as its first block's input.
    // Keep block ``layer``'s stack tensors (incl. its output = ``x``) live past
    // its layer-end so the cross-GPU boundary can read them. -1 = off.
    void set_preserve_layer(int layer) {
        mPreserveLayer = layer;
    }
    // Skip the per-layer cross-GPU gradient all-reduce. The dispatch-PP
    // backward runs one GPU at a time on the full batch, so a DDP all-reduce would
    // deadlock waiting for idle GPUs (and is unwanted — each GPU owns its blocks).
    void set_skip_grad_reduce(bool skip) {
        mSkipGradReduce = skip;
    }
    // Bind named boundary tensors (each [B,T,hidden] bf16) into the executor after
    // forward init, before the op loop — the cross-GPU handoff. Targets the exact
    // graph tids the resumed stage's first block reads (blocks[hi].res_ffn = the
    // residual, blocks[hi].mlp_down = x). Buffers are owned here and freed on the
    // next inject / clear.
    void set_inject_named(StageBoundary items) {
        mInjectNamed = std::move(items);
    }
    void clear_inject_named();  // frees the device buffers
    void apply_named_inject();  // bind staged named tensors (fwd + bwd boundary handoff)
    // The dispatch-PP boundary tensors the model declares (IR config "stage_boundary_fields":
    // "<residual>,<output>" with {L} for the layer index); empty when it declares none.
    void set_stage_boundary_fields(const std::string& fields) {
        mStageBoundaryTemplates.clear();
        for (std::size_t start = 0; start < fields.size();) {
            std::size_t comma = fields.find(',', start);
            if (comma == std::string::npos) comma = fields.size();
            if (comma > start) mStageBoundaryTemplates.push_back(fields.substr(start, comma - start));
            start = comma + 1;
        }
    }
    // Restore the stack to the stage's post-init base, dropping the (preserved)
    // stage's block allocations after the boundary read — so a GPU reused for a
    // later stage starts clean. No-op if no base was captured.
    void restore_stage_base() {
        if (mStageBaseValid) {
            mRunState.Stack.restore(mStageBase);
            mStageBaseValid = false;
        }
    }

    // dispatch-PP: reset the compute stack to a clean per-step base. The dispatch
    // step's sub-range forwards/backwards run with skip_finalize, so they leave saves
    // and boundary tensors resident on the bump-allocated stack; without a reset they
    // accumulate step over step and overflow it. Call at the start of every dispatch
    // step: the first call captures the (clean, post-init) base; later calls restore
    // to it, reclaiming the previous step's residue. The base stays valid (reusable).
    void dispatch_reset_stack() {
        if (mDispatchStepBaseValid) {
            mRunState.Stack.restore(mDispatchStepBase);
        } else {
            mDispatchStepBase = mRunState.Stack.checkpoint();
            mDispatchStepBaseValid = true;
        }
    }

    // dispatch-PP recompute:false: recycle the persistent saved-tensor cache between
    // resident stages so it doesn't accumulate all num_layers worth (which OOMs the 27B).
    //
    // NOT YET WIRED -- it is NOT gated-delta-safe. Recycling a buffer that mSaved still
    // references corrupts the backward (gated-delta saved states / SaveForBwd persist are
    // read after the reset), which regressed BOTH recompute modes on gated-delta models.
    // A correct per-stage reset needs the backward to fully release its mSaved references
    // for the stage first. Deferred: the win is marginal anyway -- on the transfer-bound
    // 27B, recompute:false's compute saving is masked by weight streaming (~same step time).
    void reset_saved_cache() {
        mSavedCache.reset_to_pool();
    }

    // dispatch-PP: recycle the saved buffers of blocks [lo..hi] into the cache's pool once
    // nothing reads them. Call it after a stage's first-pass forward (the log-prob pass and
    // the train step's boundary forward), since dispatch_pp_backward_stage re-forwards the
    // stage before its backward. Call it again after the stage's backward.
    // Without it a GPU keeps every block of every stage it ran: W FP8 on 4 x RTX 5090 at
    // 8k tokens held 7.3 GB by block 33. The next stage's acquire pops the same-size
    // buffers back, so a GPU holds about one stage's worth.
    // A buffer belongs to the range when its key is "blocks[L]." / "d_blocks[L]." with L in
    // [lo..hi], or "<op_id>." of an op of those blocks in either graph (op-keyed saves:
    // gated rmsnorm, attention, qk-norm). Its mSaved entry goes with it, and the stage's
    // re-forward rebinds both. Returns the recycled bytes.
    std::size_t retire_saved_layers(const CompiledGraph* fwd, const CompiledGraph* bwd, int lo, int hi);
    const SavedTensorCache& saved_cache() const {
        return mSavedCache;
    }

    std::size_t mFwdOpLo = 0;
    std::size_t mFwdOpHi = SIZE_MAX;
    bool mFwdSkipInit = false;
    bool mFwdSkipFinalize = false;
    std::size_t mBwdOpLo = 0;
    std::size_t mBwdOpHi = SIZE_MAX;
    bool mBwdSkipInit = false;
    bool mBwdSkipFinalize = false;
    bool mForceLinear = false;
    int mPreserveLayer = -1;
    bool mSkipGradReduce = false;
    bool mBwdLayerFilter = false;
    int mBwdLayerLo = -1;
    int mBwdLayerHi = -1;
    bool mBwdLayerLoss = false;
    bool mBwdLayerEmbed = false;
    StageBoundary mInjectNamed;
    // Device buffers backing mInjectNamed binds (active), with their byte sizes.
    std::vector<std::pair<void*, std::size_t>> mInjectBuffers;
    // Recycled inject buffers by byte size (boundaries may differ in width) -> no per-call cudaMalloc/cudaFree.
    std::unordered_map<std::size_t, std::vector<void*>> mInjectPool;
    std::vector<std::string> mStageBoundaryTemplates;  // see set_stage_boundary_fields
    DeviceMemoryStack::Checkpoint mStageBase{};
    bool mStageBaseValid = false;
    DeviceMemoryStack::Checkpoint mDispatchStepBase{};
    bool mDispatchStepBaseValid = false;
    void set_debug_dump_fn(std::function<void(const std::vector<std::string>&, int)> fn) {
        mDebugDumpFn = std::move(fn);
    }
    void set_debug_dump_layer_fn(std::function<void(int)> fn) {
        mDebugDumpLayerFn = std::move(fn);
    }
    void set_debug_dump_backward_layer_fn(std::function<void(int)> fn) {
        mDebugDumpBackwardLayerFn = std::move(fn);
    }

    // Cache management
    void set_fp8_cache(std::unordered_map<std::string, FP8WeightCacheEntry>* cache);
    void set_fp8_cache_transposed(std::unordered_map<std::string, FP8WeightCacheEntry>* cache_t);
    void set_moe_fp8_cache(std::unordered_map<std::string, MoEFP8WeightCacheEntry>* cache);
    void set_fp4_cache(std::unordered_map<std::string, FP4WeightCacheEntry>* cache,
                       std::unordered_map<std::string, FP4WeightCacheEntry>* cache_t);
    void set_saved_tensors(std::unordered_map<std::string, Tensor>* saved);
    void set_save_list(const std::vector<std::string>* save_list);
    void set_runtime_bindings(const std::vector<RuntimeBinding>* bindings) {
        mRuntimeBindings = bindings;
    }

    /// Bind phase-tree arenas. When set and arenas are allocated,
    /// persist_saved_layer_tensors writes SaveForBwd tids directly into the
    /// pre-allocated arena slot instead of cudaMalloc'ing per-name buffers.
    void set_phase_arenas(dsl::PhaseArenas* arenas) {
        mPhaseArenas = arenas;
        mBwdZeroListBuilt = false;  // arena pointers changed; rebuild on next bwd
    }
    void set_forward_plan(std::vector<LayerForwardPlan>* plan) {
        mForwardPlan = plan;
    }

    /// Share the forward compiled graph so execute_backward can pre-bind
    /// cross-graph forward-activation tids (region=Unknown in the bwd
    /// graph, but FwdStack in the fwd graph) into mTensors at backward
    /// entry via snapshot/restore.
    void set_forward_graph(const CompiledGraph* graph) {
        mForwardGraph = graph;
    }

    // For embedding backward (requires CPU-side inputs for deterministic bucketing)
    void set_last_inputs_cpu(const Tensor* inputs_cpu);

    // RNG seed for embedding backward
    void set_rng_seed_fn(std::function<unsigned int()> fn);

    // Set embedding output names from forward graph (for binding d_embed_N to d_embeddings)
    void set_embedding_outputs(const std::vector<std::string>& names) {
        mEmbeddingOutputs = names;
    }

    // Set slot registry for DSL-driven tensor mapping
    void set_slot_registry(const TensorSlotRegistry* registry) {
        mSlotRegistry = registry;
    }

    // Set batch/sequence dimensions before execution
    void set_dimensions(long B, long T) {
        mB = B;
        mT = T;
    }

    // Expose mapped tensors for test/debug (returns nullptr if not found).
    const Tensor* try_get_tensor(const std::string& name) const;
    // Debug-only: resolve by SSA-stripped name or fallback to simplified activations.
    const Tensor* try_get_tensor_fuzzy(const std::string& name);

    // Save specified tensors to the saved map (for backward use)
    void save_tensors(const std::vector<std::string>& save_list, bool force_persist = false);
    // Preallocate persistent buffers for saved tensors before CUDA graph capture.
    // This avoids cudaMalloc during capture when recompute requires persistent saves.
    void prepare_saved_buffers_for_capture(const std::vector<std::string>& save_list,
                                           const CompiledGraph* capture_graph = nullptr);

    // Public entry to preallocate the replay-persist arena outside any CUDA
    // stream capture. Needed when full-step graph capture includes paths
    // that would otherwise lazy-allocate via allocate_replay_persist.
    void prepare_replay_persist_arena_for_capture();

    // Resize the bwd_cross_layer arena to fit the high-water mark observed
    // during prior eager backward calls (peak bump usage + total fallback
    // bytes), plus a small slack margin. Frees and re-cudaMallocs the
    // arena when growth is needed; no-op if the current capacity already
    // fits. MUST be called outside CUDA stream capture — the cudaMalloc
    // is illegal under capture. Used to size the arena correctly before
    // a full-step capture, so `allocate_bwd_cross_layer` doesn't need a
    // cudaMalloc fallback during the captured backward.
    void prepare_bwd_cross_layer_for_capture();

    // High-water byte usage observed for the bwd_cross_layer arena since
    // executor construction. Includes both arena bump usage and bytes
    // returned by the cudaMalloc fallback. Used by
    // `prepare_bwd_cross_layer_for_capture` to choose the new arena size.
    [[nodiscard]] std::size_t bwd_cross_layer_high_water_bytes() const {
        return mBwdCrossLayerHighWaterBytes;
    }

    // mem_eff attention backend's per-op scratch arena. Holds the
    // transient buffers (forward output_accum + lse_scratch; backward
    // delta + delta_dense + lse_scratch + MQA dQ/dK/dV partials +
    // kernel workspace) so they don't need to come out of the main
    // stack arena — which inflated graph_peak_stack and tripped a
    // caching-allocator fragmentation cliff at 9.3 GiB on Gemma4-E2B.
    //
    // Use pattern:
    //   prepare_mem_eff_scratch_for_capture(bytes)  // outside capture
    //   mem_eff_scratch_reset()                     // at op start
    //   ptr = mem_eff_scratch_alloc(bytes)          // bump-alloc
    void prepare_mem_eff_scratch_for_capture(std::size_t bytes);
    void mem_eff_scratch_reset();
    std::byte* mem_eff_scratch_alloc(std::size_t bytes);

    /// Tid-only slot resolver: returns `&mTensors[tid]` when slot_to_tid
    /// resolves AND the tid has populated Data. Returns nullptr otherwise.
    /// `DslRunState::active_executor_slot` calls this through the
    /// active-executor back-reference so `block_activation_ptr` can
    /// dispatch tid-first without recursion.
    Tensor* executor_tid_slot(int layer_idx, TensorSlot slot);

    /// Non-guarded variant: returns &mTensors[tid] for any valid tid
    /// regardless of Data state. Writers (mutation sites that set `.Data`
    /// or call temp_acquire on the returned pointer) need this; the
    /// guarded variant rejects null-Data entries which makes it unusable
    /// for "allocate then bind" patterns. Safe because populate_bwd_
    /// stack_bindings seeds shape/dtype at bwd entry.
    Tensor* executor_tid_slot_binding(int layer_idx, TensorSlot slot);

private:
    // Execute an MLP tile group in chunks along the sequence dimension.
    void execute_tiled_experts(const CompiledGraph& graph, const MlpTileGroup& group, bool backward);
    std::unordered_map<std::string, Tensor> mFfnTileTensors;
    Tensor mFfnTileOffsets;
    std::vector<int> mFfnTileHostOffsets;
    bool mFfnTileAccumulate = false;
    static std::string ffn_tile_name(const std::string& name) {
        return name.starts_with("saved.") ? name.substr(6) : name;
    }
    // Used when long_context mode is enabled to reduce peak MLP activation memory.
    void execute_tiled_mlp(const CompiledGraph& graph,
                           const MlpTileGroup& group,
                           long B,
                           long T,
                           const modules::ForwardHook* hook);

    // Execute tiled MLP backward: combined forward recompute + backward per chunk.
    // Recomputes MLP intermediates per-chunk to avoid full-size [B*T, 2M] / [B*T, M] tensors.
    void execute_tiled_mlp_backward(const CompiledGraph& bwd_graph,
                                    const MlpTileGroup& group,
                                    long B,
                                    long T,
                                    const modules::BackwardHook* hook);

    // Save MoE layer tensors to persistent storage at layer boundaries
    void save_moe_layer_tensors(int layer_idx);
    int dispatch_schema_hook(HookEventKind event,
                             int layer_idx,
                             std::string_view schema_id,
                             std::string_view slot_name,
                             void* payload = nullptr);
    int dispatch_schema_layer_hooks(HookEventKind event, int layer_idx, void* payload = nullptr);
    [[nodiscard]] int schema_hook_layer_idx(const CompiledOp& op) const;

public:
    // Direct dispatch functions. Public so op_registry trampolines can
    // take their address; there is no meaningful encapsulation to lose —
    // these functions ARE the executor's per-op entry points.
    void dispatch_embedding(const CompiledOp& op);
    void dispatch_zeros(const CompiledOp& op);
    void dispatch_ones(const CompiledOp& op);
    void dispatch_fused_residual_rmsnorm(const CompiledOp& op);
    void dispatch_rmsnorm(const CompiledOp& op);
    void dispatch_layernorm(const CompiledOp& op);
    void dispatch_view(const CompiledOp& op);
    void dispatch_transpose(const CompiledOp& op);
    void dispatch_split(const CompiledOp& op);
    void dispatch_narrow(const CompiledOp& op);
    void dispatch_concat(const CompiledOp& op);
    void dispatch_add(const CompiledOp& op);
    void dispatch_matmul(const CompiledOp& op, const modules::ForwardHook* hook);
    void dispatch_bias_add(const CompiledOp& op);
    void dispatch_swiglu(const CompiledOp& op);
    void dispatch_gelu_glu(const CompiledOp& op);
    void dispatch_gpt_oss_moe_act(const CompiledOp& op);
    void dispatch_silu(const CompiledOp& op);
    void dispatch_softplus(const CompiledOp& op);
    void dispatch_gelu(const CompiledOp& op);
    void dispatch_relu2(const CompiledOp& op);
    void dispatch_mul(const CompiledOp& op);
    void dispatch_scale(const CompiledOp& op);
    void dispatch_mask_scatter(const CompiledOp& op);
    void dispatch_deepstack_inject(const CompiledOp& op);
    void dispatch_matmul_swiglu(const CompiledOp& op, const modules::ForwardHook* hook);
    void dispatch_qkv_qk_norm(const CompiledOp& op);
    void dispatch_qkv_qk_norm_rope(const CompiledOp& op);
    void dispatch_mrope(const CompiledOp& op);
    void dispatch_rope(const CompiledOp& op);
    void dispatch_flash_attention(const CompiledOp& op);
    void dispatch_cross_entropy_loss(const CompiledOp& op);
    void dispatch_fused_lm_head_loss(const CompiledOp& op);
    void dispatch_fused_lm_head_loss_compact(const CompiledOp& op);
    // MoE forward dispatch
    void dispatch_moe_softmax(const CompiledOp& op);
    void dispatch_moe_sigmoid(const CompiledOp& op);
    void dispatch_moe_topk(const CompiledOp& op);
    void dispatch_moe_permute(const CompiledOp& op);
    void dispatch_moe_grouped_gemm(const CompiledOp& op);
    void dispatch_moe_grouped_gemm_gate_up(const CompiledOp& op);
    void dispatch_moe_grouped_gemm_down(const CompiledOp& op);
    void dispatch_moe_unpermute(const CompiledOp& op);
    void dispatch_moe_expert_bias_add(const CompiledOp& op);
    // Expert Parallelism forward dispatch
    void dispatch_ep_dispatch(const CompiledOp& op);
    void dispatch_ep_combine(const CompiledOp& op);

    // Backward dispatch functions
    void dispatch_view_backward(const CompiledOp& op);
    void dispatch_add_backward(const CompiledOp& op);
    void dispatch_matmul_backward(const CompiledOp& op, const modules::BackwardHook* hook);
    void dispatch_bias_add_backward(const CompiledOp& op);
    void dispatch_swiglu_backward(const CompiledOp& op);
    void dispatch_gelu_glu_backward(const CompiledOp& op);
    void dispatch_gpt_oss_moe_act_backward(const CompiledOp& op);
    void dispatch_silu_backward(const CompiledOp& op);
    void dispatch_softplus_backward(const CompiledOp& op);
    void dispatch_gelu_backward(const CompiledOp& op);
    void dispatch_relu2_backward(const CompiledOp& op);
    void dispatch_mul_backward(const CompiledOp& op);
    void dispatch_scale_backward(const CompiledOp& op);
    void dispatch_narrow_backward(const CompiledOp& op);
    void dispatch_mask_scatter_backward(const CompiledOp& op);
    void dispatch_deepstack_inject_backward(const CompiledOp& op);
    void dispatch_matmul_swiglu_backward(const CompiledOp& op, const modules::BackwardHook* hook);
    void dispatch_qkv_qk_norm_backward(const CompiledOp& op);
    void dispatch_rope_backward(const CompiledOp& op);
    void dispatch_qkv_qk_norm_rope_backward(const CompiledOp& op);
    void dispatch_mrope_backward(const CompiledOp& op);
    void dispatch_flash_attention_backward(const CompiledOp& op);
    void dispatch_zeros_backward(const CompiledOp& op);
    void dispatch_fused_residual_rmsnorm_backward(const CompiledOp& op);
    void dispatch_rmsnorm_backward(const CompiledOp& op);
    void dispatch_layernorm_backward(const CompiledOp& op);
    void dispatch_embedding_backward(const CompiledOp& op);
    void dispatch_cross_entropy_loss_backward(const CompiledOp& op);
    void dispatch_fused_lm_head_loss_backward(const CompiledOp& op);
    void dispatch_fused_lm_head_loss_backward_compact(const CompiledOp& op);

    // Lazily (re)allocate the lm-head row-compaction scratch buffers when BT
    // exceeds the current capacity. Buffers are tiny (~tens of KB total).
    void ensure_lmhead_compact_buffers(int BT);

    // Forward lm_head matmul that picks the FP8-cached path when the recipe and
    // dtypes line up, falling back to the BF16 matmul otherwise. Shared between
    // the standard and row-compaction dispatchers so both benefit from FP8.
    void lm_head_logits_matmul(Tensor& logits,
                               Tensor& weight,
                               Tensor& xF_slice,
                               const std::string& weight_name,
                               int V,
                               int C,
                               int M);

    // Backward lm_head dxF matmul using the FP8 transposed-cache path when
    // available. Returns true on FP8 success; the caller does the BF16
    // fallback matmul on false.
    bool lm_head_dx_matmul(Tensor& d_xF_slice, Tensor& dlogits, const std::string& weight_name, int V, int C, int M);
    // MoE backward dispatch
    void dispatch_moe_softmax_backward(const CompiledOp& op);
    void dispatch_moe_sigmoid_backward(const CompiledOp& op);
    void dispatch_moe_topk_backward(const CompiledOp& op);
    void dispatch_moe_permute_backward(const CompiledOp& op);
    void dispatch_moe_grouped_gemm_backward(const CompiledOp& op);
    void dispatch_moe_grouped_gemm_gate_up_backward(const CompiledOp& op);
    void dispatch_moe_grouped_gemm_down_backward(const CompiledOp& op);
    void dispatch_moe_unpermute_backward(const CompiledOp& op);
    void dispatch_moe_expert_bias_add_backward(const CompiledOp& op);
    // Expert Parallelism backward dispatch
    void dispatch_ep_dispatch_backward(const CompiledOp& op);
    void dispatch_ep_combine_backward(const CompiledOp& op);

    // Mamba/SSM forward dispatch
    void dispatch_mamba_split_proj(const CompiledOp& op);
    void dispatch_mamba_conv1d(const CompiledOp& op);
    void dispatch_mamba_split_conv_out(const CompiledOp& op);
    void dispatch_mamba_ssm_scan(const CompiledOp& op);
    void dispatch_mamba_gated_rmsnorm(const CompiledOp& op);
    void dispatch_mamba_out_proj(const CompiledOp& op, const modules::ForwardHook* hook);
    // Qwen3.5 gated delta rule forward dispatch
    void dispatch_gated_delta_rule_common(const CompiledOp& op, const char* op_name);
    /// Recurrence steps per token of a gated delta rule whose time axis is `op_T` long: 1, or N when the op runs N
    /// steps per token (NemoChonk's gated delta product: op_T = N x the executor's T), so packed documents map onto
    /// the op's sequence (ops/gated_delta_rule.cpp).
    [[nodiscard]] long recurrence_steps_per_token(long op_T) const {
        return (mT > 0 && op_T > mT && op_T % mT == 0) ? op_T / mT : 1;
    }
    void dispatch_chunk_gated_delta_rule(const CompiledOp& op);
    void dispatch_chunk_gated_delta_rule_backward(const CompiledOp& op);
    void dispatch_glm5(const CompiledOp& op);
    void dispatch_glm5_backward(const CompiledOp& op);
    void dispatch_glm_dsa(const CompiledOp& op);
    void dispatch_kv_fp4_round_trip(const CompiledOp& op);
    void dispatch_qwen4_ple(const CompiledOp& op);
    void dispatch_qwen4_ple_backward(const CompiledOp& op);
    /// NemoChonk-Nano wide residual and clamped ReLU² (ops/nemochonk_ops.cpp).
    void dispatch_nemochonk_wide_read(const CompiledOp& op);
    void dispatch_nemochonk_wide_read_backward(const CompiledOp& op);
    void dispatch_nemochonk_wide_write(const CompiledOp& op);
    void dispatch_nemochonk_wide_write_backward(const CompiledOp& op);
    void dispatch_nemochonk_clamped_relu2(const CompiledOp& op);
    void dispatch_nemochonk_clamped_relu2_backward(const CompiledOp& op);
    /// Qwen4 QSA (ops/qwen4_qsa.cpp): the indexer's block selection, and flash_attention's sparse route for windows
    /// whose prefix exceeds the dense budget (flash_attention carries the selection as input 1 and the marker attr
    /// int_params = [top_k, block]).
    void dispatch_qsa_select(const CompiledOp& op);
    /// NemoChonk-Nano's DSA indexer (ops/nemochonk_dsa.cpp): each row's 2,048 selected positions, for flash_attention's
    /// sparse route with int_params = [top_k, 1].
    void dispatch_nemochonk_dsa_select(const CompiledOp& op);
    /// The QSA route of the current window: `fold` = the indexer keeps this window's block keys (every window of a
    /// chunked row that can attend sparsely, packed windows included, so a later sparse window never reads keys this
    /// row did not compute); `sparse` = this window attends to the selected blocks. Layouts the sparse path does not
    /// cover attend densely, with one warning per layout (SUROGATE_TRAIN_QSA=1 makes them an error).
    struct QsaRoute {
        bool fold = false;
        bool sparse = false;
        long p0 = 0;
        long kv_len = 0;
    };
    [[nodiscard]] QsaRoute qsa_route(int top_k, int block);
    bool qsa_attention_forward(const CompiledOp& op, const Tensor& qkv, Tensor& out, Tensor& lse);
    bool qsa_attention_backward(const CompiledOp& op, const Tensor& d_out, const Tensor& out, const Tensor& lse,
                                const Tensor& qkv, Tensor& d_qkv);
    void backward_moe_base_weights(const CompiledOp& op,
                                   const Tensor& dout,
                                   const Tensor& input,
                                   const int* host_offsets,
                                   int num_experts);
    void dispatch_qwen3_5_decay(const CompiledOp& op);
    void dispatch_qwen3_5_decay_backward(const CompiledOp& op);
    void dispatch_repeat_interleave_heads(const CompiledOp& op);
    void dispatch_repeat_interleave_heads_backward(const CompiledOp& op);

    // Mamba/SSM backward dispatch
    void dispatch_mamba_split_proj_backward(const CompiledOp& op);
    void dispatch_mamba_conv1d_backward(const CompiledOp& op);
    void dispatch_mamba_split_conv_out_backward(const CompiledOp& op);
    void dispatch_mamba_ssm_scan_backward(const CompiledOp& op);
    void dispatch_mamba_gated_rmsnorm_backward(const CompiledOp& op);
    void dispatch_mamba_out_proj_backward(const CompiledOp& op, const modules::BackwardHook* hook);

private:
    // Tensor resolution (pre-resolved, O(1) lookup)
    Tensor& resolve_tensor(const TensorRef& ref);
    Tensor& ensure_output_tensor(const TensorRef& ref);

    /// Runtime check gated on SUROGATE_CHECK_OP_IO_ALIASING. Two independent
    /// validators, both logged and (when the env is set to "abort") fatal:
    ///   (1) Within-op aliasing. cuBLAS GEMM and similar kernels have
    ///       undefined behavior when input and output share bytes; this
    ///       catches compile-time coloring that under-reserves a tid.
    ///   (2) Read-after-write provenance. Tracks the tid that last wrote
    ///       each (Data, bytes) range in a provenance map; when a later
    ///       op reads a range whose last-write tid differs from its own
    ///       input tid, flag. Catches cross-op/cross-layer clobbers
    ///       where the address is structurally shared by multiple tids
    ///       (e.g., single-arena FwdStack with all layers' BlockLN1
    ///       routed to one offset) and a scope bug let one tid's write
    ///       overwrite another's still-live data.
    void check_op_io_aliasing(const CompiledOp& op, std::size_t op_idx, const char* phase);

    /// Tid-baked operand binder. Returns the Tensor in
    /// `mTensors[tid]` after ensuring it points at the arena-backed
    /// storage for this tid. Handles the arena-backed regions
    /// (Persistent, Accumulator, FwdStack, BwdStack, SaveForBwd) by
    /// materializing `{arena_ptr + meta.offset, ref.shape, ref.dtype}`
    /// into `mTensors[tid]` on first access. Returns nullptr for tids
    /// that:
    ///   - have no assigned region (Unknown) or offset (SIZE_MAX);
    ///   - live in a region not yet migrated (BwdCrossLayer, MoeSaved —
    ///     those use name-keyed bookkeeping that can't be tid-baked
    ///     from a simple offset);
    ///   - have a SaveForBwd slot but `block_layer_idx < 0` (malformed).
    /// Subsequent calls for the same tid return the cached Tensor without
    /// re-constructing it. Caller must fall through to existing dispatch
    /// (mNamedTensors, slot helpers) when this returns nullptr.
    ///
    /// Initially wired only as a shortcut inside `resolve_tensor()`; the
    /// design doc at `design/tid-baked-dispatch.md` sequences the
    /// follow-on milestones that make this the authoritative path.
    Tensor* bind_from_region(int tid, const TensorRef& ref);

    /// Pre-populate `mTensors[tid]` for every FwdStack tid in `graph` with
    /// an arena-backed Tensor (`Data = fwd_stack_ptr + meta.offset`,
    /// shape/dtype from the producing op output ref). Runs after every
    /// `mTensors.assign` so block-scope forward ops dispatched via the
    /// Mapped-slot path hit the `mTensors[tid].Data` cache in
    /// `ensure_output_tensor` and skip `mRunState.temp_alloc()`.
    void populate_fwd_stack_bindings(const CompiledGraph& graph);
    void populate_bwd_stack_bindings(const CompiledGraph& graph);

    Tensor* try_resolve_saved_live(const std::string& name, const Tensor& saved);
    Tensor resolve_moe_expert_offsets(const CompiledOp& op);
    void attach_moe_fp8_cache(modules::MoeMatmulContext& ctx, const std::string& weight_name);
    void invalidate_moe_fp8_cache(const std::string& weight_name);

    // Get host-side MoE expert offsets for a layer, using cache or syncing from device.
    const int* get_or_sync_moe_host_offsets(int layer_idx, const int* device_offsets, int num_experts);

    // EP replay-aware cache key helpers.
    // For EP, replay forward can run before backward and overwrite per-layer metadata.
    // Keying EP metadata by (layer, replay_slot) prevents replay=1 clobbering replay=0.
    [[nodiscard]] int ep_state_key(int layer_idx) const {
        if (layer_idx < 0) return layer_idx;
        if (mOptions.EPSize <= 1) return layer_idx;
        return (layer_idx << 1) | (mInReplay ? 1 : 0);
    }
    [[nodiscard]] std::string moe_saved_key(int layer_idx, const char* suffix) const {
        std::string key = "blocks[" + std::to_string(layer_idx) + "]." + suffix;
        if (mOptions.EPSize > 1) {
            key += (mInReplay ? "#r1" : "#r0");
        }
        return key;
    }

    // Layer boundary handling
    void handle_layer_start(int layer_idx);
    void handle_layer_end(int layer_idx);
    void bind_runtime_bindings();
    [[nodiscard]] bool needs_non_block_weight_transfer() const;
    void initialize_forward_execution(const CompiledGraph& graph, NCCLCommunicator& comm, bool full);
    void gather_forward_non_block_weights(NCCLCommunicator& comm);
    void prefetch_forward_layer_zero(NCCLCommunicator& comm);
    void persist_forward_saved_layer_tensors(const CompiledGraph& graph,
                                             int layer_idx,
                                             bool fwd_stream_capturing,
                                             bool forward_replay_active,
                                             int& arena_persists,
                                             int& cudaMalloc_persists);
    void dump_forward_debug_tensors();
    void snapshot_forward_execution_state();
    void release_forward_non_block_weights();
    void initialize_backward_execution(const CompiledGraph& graph, NCCLCommunicator& comm, int micro_step);
    void restore_forward_snapshot_for_backward(const CompiledGraph& graph);
    void bind_saved_tensors_for_backward();
    void zero_backward_entry_gradients(bool skip_zeroing);
    void gather_backward_non_block_weights(NCCLCommunicator& comm);
    void prefetch_backward_last_layer(NCCLCommunicator& comm);
    void bind_backward_entry_gradient_tensors();
    void restore_moe_expert_offsets_for_backward();
    void bind_param_gradient_tensors_for_backward();
    // Fold a parameter gradient that a backward op handed back as a different tensor (a temp,
    // or a view of one) into the gradient store's buffer, which is what the optimizer reads.
    void commit_param_grad_outputs(const CompiledOp& op);
    void report_backward_op_profile(const std::unordered_map<std::string, double>& totals_by_op,
                                    const std::unordered_map<std::string, std::size_t>& counts_by_op,
                                    cudaEvent_t start_event,
                                    cudaEvent_t end_event);
    void cleanup_backward_replay_buffers();
    void stabilize_backward_observable_outputs(const std::unordered_set<std::string>& output_names);
    void clear_large_backward_stack_slots_after_replay();
    void release_backward_non_block_weights();

    // State
    DslRunState& mRunState;
    DslParamStore& mWeights;
    DslGradStore& mGrads;
    const modules::ModelConfig& mConfig;
    const RuntimeOptions& mOptions;

    // Expert Parallelism strategy: owns all per-layer EP/LLEP state, the GPU
    // buffer pool, shared cross-layer buffers, and the weight-transfer stream.
    // Built via ep::create_strategy(); defaults to LLEP with per-layer
    // auto-fallback to static mapping when rebalancing isn't warranted.
    //
    // Declared here (immediately after mOptions) so the reference aliases
    // below can be initialized in the same list-order as declaration,
    // avoiding -Wreorder warnings.
    std::unique_ptr<ep::EPStrategy> mEpStrategy;

    // Reference aliases into the strategy's state maps. Existing MoE/EP
    // dispatch code keeps using `mEpStates`/`mLLEPStates`/`mEPLayerMeta`
    // unchanged; each name now resolves to a map owned by the strategy.
    std::unordered_map<int, ep::EpLayerState>& mEpStates;
    std::unordered_map<int, ep::LLEPLayerState>& mLLEPStates;
    std::unordered_map<int, ep::EPLayerMeta>& mEPLayerMeta;

    // JIT-compiled Triton kernels for gated delta rule (loaded once from manifests)
    GatedDeltaRuleKernels mGdrKernels;
    KimiDeltaRuleKernels mKdaKernels;
    GlmMatmulKernels mGlmMatmulKernels;
    GlmDsaKernels mDsaKernels;
    Qwen4QsaKernels mQsaKernels;

    // Log-prob extraction context (null in training mode)
    float* mLogprobsGpu = nullptr;
    std::int32_t* mArgmaxGpu = nullptr;

    // Custom per-token d_loss for GRPO backward (null = standard d_loss=1 seeding)
    float* mCustomDLossGpu = nullptr;
    const float* mInvTemperatureGpu = nullptr;

    // Knowledge-distillation teacher context (null = KD inactive). Consumed by
    // dispatch_fused_lm_head_loss_backward; also gates off the compact row path
    // (KD + row compaction is unsupported).
    const std::int32_t* mKdTopkIdsGpu = nullptr;   // [BT, K] teacher top-K ids
    const float* mKdTopkLogprobsGpu = nullptr;     // [BT, K] raw teacher logprobs
    float* mKdLossAccumGpu = nullptr;              // [1] KD loss accumulator
    int mKdTopK = 0;
    float mKdTemperature = 1.0f;
    float mKdWeight = 0.0f;
    float mKdCeWeight = 1.0f;
    bool mKdCandidateOnly = false;
    CandidateObjective mKdCandidateObjective = CandidateObjective::CrossEntropy;

    // --- LM-head row-compaction state (shared across forward/backward) ---
    // Lazily allocated owned device buffers, shared between dispatch_fused_lm_head_loss_compact
    // and its matching backward inside one micro-step. Sized to the current BT. Only used when
    // RuntimeOptions::SkipIgnoredLMHeadRows is true and mLogprobsGpu is null.
    int* mLmheadCompactValidIdx = nullptr;     // [BT_cap] indices of rows whose target != -100
    int* mLmheadCompactNValidDev = nullptr;    // [1] device int, written by compact_valid_indices
    float* mLmheadCompactLogsumexp = nullptr;  // [BT_cap] per-valid-row logsumexp (forward writes, backward reads)
    int mLmheadCompactBTCap = 0;
    int mLmheadCompactNValid = -1;  // -1 = forward has not run; >=0 = ready for backward
    const ExecutionRequest* mExecutionRequest = nullptr;
    const std::vector<std::string>* mSkippedBackwardTensors = nullptr;

    // Document masking context for Flash Attention varlen (null = disabled)
    /// Chunked-sequence carry for a GDN (gated delta rule) layer: per-chunk
    /// initial states (slot c = state BEFORE chunk c, FP32 as the kernel takes
    /// it -- a BF16 carry rounded the state at every window boundary; slot 0
    /// stays zero) and the FP32 reverse d-state carry.
    struct ChunkGdnState {
        float* states = nullptr;        ///< [(num_chunks+1) * elems]
        float* d_state = nullptr;       ///< [elems] — d_final for the previous chunk
        std::size_t elems = 0;          ///< B*H*K*V
    };
    std::unordered_map<int, ChunkGdnState> mChunkGdn;  ///< by layer_idx
    ChunkGdnState& chunk_gdn_state(long elems, int key);

    /// Chunked-sequence carry for a causal conv layer: per-chunk input tails
    /// (slot c = last kernel-1 columns BEFORE chunk c; slot 0 zero) and the
    /// reverse d-tail carry.
    struct ChunkConvState {
        void* tails = nullptr;     ///< [(num_chunks+1) * elems] input dtype
        void* d_tail = nullptr;    ///< [elems] FP32 (the reverse carry; ops/mamba_conv1d.cpp)
        std::size_t elems = 0;     ///< B*conv_dim*(kernel-1)
        ETensorDType dtype = ETensorDType::BF16;
    };
    std::unordered_map<int, ChunkConvState> mChunkConv;  ///< by layer_idx
    ChunkConvState& chunk_conv_state(long elems, ETensorDType dtype, int key);

    /// Chunked-sequence carry for Qwen4's PLE layer (ops/qwen4_ple.cpp): per-chunk token history (slot c = the
    /// ngram-1 ids before chunk c, oldest first; slot 0 all -1), per-chunk tails of the dilated convolution's
    /// normalised input (slot c = the (kernel-1)*dilation columns before chunk c; slot 0 zero), and the reverse
    /// d-tail carry (FP32).
    struct ChunkPleState {
        int* ids = nullptr;              ///< [(num_chunks+1) * id_elems]
        nv_bfloat16* tails = nullptr;    ///< [(num_chunks+1) * tail_elems]
        float* d_tail = nullptr;         ///< [tail_elems]
        std::size_t id_elems = 0;        ///< B*(ngram-1)
        std::size_t tail_elems = 0;      ///< B*width*hist
    };
    std::unordered_map<int, ChunkPleState> mChunkPle;  ///< by layer_idx
    ChunkPleState& chunk_ple_state(long id_elems, long tail_elems, int key);

    struct ChunkAttnState {
        nv_bfloat16* k = nullptr;
        nv_bfloat16* v = nullptr;
        float* dk = nullptr;
        float* dv = nullptr;
        std::size_t kv_elems = 0;
        std::size_t window_elems = 0;  ///< T * Hkv * Hs: one window's rows
    };
    std::unordered_map<int, ChunkAttnState> mChunkAttn;  ///< by layer_idx
    /// Chunked-sequence carry for an indexer layer: the indexer's keys of the whole row, `window` BF16 elements per
    /// window; window c writes its own. Qwen4's QSA (ops/qwen4_qsa.cpp): one block key per 4 positions (BF16
    /// [num_chunks * T / 4, head_dim]). NemoChonk-Nano's DSA (ops/nemochonk_dsa.cpp): one 256-byte cell per position
    /// (128 e4m3 codes and an FP32 scale, held as 128 BF16 elements).
    struct ChunkQsaState {
        nv_bfloat16* keys = nullptr;
        std::size_t elems = 0;          ///< whole row
        std::size_t window_elems = 0;   ///< one window's keys
    };
    std::unordered_map<int, ChunkQsaState> mChunkQsa;  ///< by layer_idx
    ChunkQsaState& chunk_qsa_state(int layer_idx, std::size_t window);
    /// save_sequence_chunk_state's host copies, by (slot, layer, part); part 0
    /// K, 1 V, 2 GDN state slots, 3 conv tails, 4 / 5 PLE history / tails, 6 QSA block keys / DSA keys.
    struct ChunkSnapshot {
        void* host = nullptr;    ///< pinned
        std::size_t cap = 0;     ///< bytes allocated
        std::size_t bytes = 0;   ///< bytes of the last save
    };
    std::unordered_map<std::uint64_t, ChunkSnapshot> mChunkSnapshots;
    /// Saved (slot, lo, hi) -> windows covered.
    std::unordered_map<std::uint64_t, int> mChunkSnapshotSaved;
    std::size_t mChunkSnapshotBytes = 0;  ///< pinned bytes over all snapshots
    int mChunkIdx = -1;
    int mChunkCount = 0;
    std::int32_t* mChunkCuDev = nullptr;   ///< device: cu_q then cu_k
    std::int32_t* mChunkCuPinned = nullptr;
    std::size_t mChunkCuCap = 0;  ///< capacity in int32 entries (both arrays)
    int mChunkCuUploaded = -1;  ///< chunk idx whose cu arrays are on device
    IModel::ChunkPackMeta mChunkPack;  ///< active chunk's document geometry
    void ensure_chunk_cu_uploaded();
    ChunkAttnState& chunk_attn_state(int layer_idx, int Hkv, int Hs);

    const std::int32_t* mCuSeqlensGpu = nullptr;
    const std::int32_t* mCuSeqlensCpu = nullptr;
    int mNumDocs = 0;
    int mMaxDocSeqlen = 0;
    int mTotalDocTokens = 0;

    // Optional components
    const modules::ModularLoRAConfig* mLoRAConfig = nullptr;
    modules::ModularLoRAWeightsManager* mLoRAWeights = nullptr;
    modules::ModularLoRAGradsManager* mLoRAGrads = nullptr;
    modules::LoRARunState* mLoRARunState = nullptr;
    std::vector<char> mLoraBSeenClean;
    DslWeightManager* mWeightManager = nullptr;
    const recipes::Recipe* mRecipe = nullptr;
    void* mHookContext = nullptr;
    const HookRegistry* mSchemaHookRegistry = nullptr;
    bool mSchemaHookDispatchEnabled = false;
    std::function<void(int, long, long, bool)> mRecomputeFn;
    bool mRecomputeEnabled = false;
    bool mRecomputeUseGraphs = true;
    int mLastRecomputeLayer = -1;
    NCCLCommunicator* mComm = nullptr;
    const CompiledGraph* mForwardGraph = nullptr;  // set via set_forward_graph

    // Caches
    std::unordered_map<std::string, FP8WeightCacheEntry>* mFP8Cache = nullptr;
    std::unordered_map<std::string, FP8WeightCacheEntry>* mFP8CacheT = nullptr;
    std::unordered_map<std::string, MoEFP8WeightCacheEntry>* mMoEFP8Cache = nullptr;
    std::size_t mMoEFP8CacheBytes = 0;
    std::optional<std::size_t> mMoEFP8CacheBudgetBytes;
    std::unordered_map<std::string, FP4WeightCacheEntry>* mFP4Cache = nullptr;
    std::unordered_map<std::string, FP4WeightCacheEntry>* mFP4CacheT = nullptr;
    std::unordered_map<std::string, Tensor>* mSaved = nullptr;
    const std::vector<std::string>* mSaveList = nullptr;  // Tensors to preserve for backward
    const std::vector<RuntimeBinding>* mRuntimeBindings = nullptr;
    dsl::PhaseArenas* mPhaseArenas = nullptr;  // Non-owning; set via set_phase_arenas
    // Per-step bump cursor into the bwd_cross_layer arena. Reset at the
    // start of each backward call; advanced by allocate_bwd_cross_layer.
    std::size_t mBwdCrossLayerBumpOffset = 0;
    struct BwdCrossLayerFreeBlock {
        std::byte* ptr = nullptr;
        std::size_t bytes = 0;
    };
    std::vector<BwdCrossLayerFreeBlock> mBwdCrossLayerFreeBlocks;
    std::unordered_map<std::byte*, std::size_t> mBwdCrossLayerAllocBytes;
    // cudaMalloc fallbacks taken when the arena is exhausted (hybrid models
    // with large per-layer attn_dim variance can overflow the fixed-size
    // arena). Freed at the start of each backward call alongside the bump
    // offset reset.
    std::vector<std::byte*> mBwdCrossLayerFallbacks;
    // High-water byte usage observed in any backward call: peak bump usage
    // plus total fallback bytes for the call. Driven by
    // `allocate_bwd_cross_layer`; consumed by
    // `prepare_bwd_cross_layer_for_capture` to decide arena growth.
    std::size_t mBwdCrossLayerHighWaterBytes = 0;
    // Sum of bytes returned by the cudaMalloc fallback path within the
    // current backward call. Reset alongside the bump cursor at backward
    // entry. Folds into the high-water tally below at allocate time.
    std::size_t mBwdCrossLayerCurrentFallbackBytes = 0;
    std::size_t mBwdCrossLayerCurrentLiveBytes = 0;

    // Cross-step monotonic bump cursor into the moe_saved arena. Never

    /// Allocate `nbytes` in `mPhaseArenas.bwd_cross_layer_ptr`. The arena
    /// is sized at 64 MiB (see graph_executor.cpp) and reset per step.
    /// Throws when the arena isn't bound. On exhaustion, falls back to
    /// cudaMalloc; the fallback pointers are tracked in
    /// `mBwdCrossLayerFallbacks` and released at the start of the next
    /// backward call.
    std::byte* allocate_bwd_cross_layer(std::size_t nbytes);
    void release_bwd_cross_layer(std::byte* ptr);

    /// Allocate `nbytes` for an MoE save buffer. Cross-step monotonic bump in
    /// mPhaseArenas.moe_saved_ptr; cudaMalloc fallback when arena exhausted or
    /// unbound. Caller owns cudaFree of non-arena_backed pointers.
    struct MoeSavedAlloc {
        std::byte* ptr = nullptr;
        bool arena_backed = false;
    };
    MoeSavedAlloc allocate_moe_saved(std::size_t nbytes);
    std::unordered_set<std::string> mSaveSet;  // Fast lookup for save list
    std::vector<LayerForwardPlan>* mForwardPlan = nullptr;
    std::function<void(const std::vector<std::string>&, int)> mDebugDumpFn;
    std::function<void(int)> mDebugDumpLayerFn;
    std::function<void(int)> mDebugDumpBackwardLayerFn;

    // For embedding backward
    const Tensor* mLastInputsCpu = nullptr;
    std::function<unsigned int()> mRngSeedFn;
    std::vector<std::string> mEmbeddingOutputs;         // Forward graph embedding output names
    const TensorSlotRegistry* mSlotRegistry = nullptr;  // DSL slot registry for global gradient binding

    // Execution state
    long mB = 0;
    long mT = 0;
    int mMicroStep = 0;
    int mCurrentLayer = -1;
    int mPrefetchDirection = 1;  // +1 for forward, -1 for backward
    // Backward layer successor map derived from the compiled graph's actual
    // visit order. Hybrid models (Q3.5/Q3.6) run a NON-monotonic backward
    // (all attention layers first, then the linear/GDN pass), so the naive
    // `layer_idx - 1` prefetch guesses wrong for most layers and every
    // mispredicted gather_block degrades to a synchronous weight stream on
    // the critical path. handle_layer_start consults this map when in the
    // backward pass; empty/-1 falls back to layer_idx + mPrefetchDirection.
    std::vector<int> mBwdNextLayer;
    bool mCapturing = false;
    bool mInReplay = false;    ///< True during replay_layer_forward
    int mReplayLayerIdx = -1;  ///< Layer being replayed

    // Deferred stack checkpoint from replay_layer_forward.
    // Stack restore is deferred until backward ops consume the replay data.
    bool mHasDeferredReplayCheckpoint = false;
    DeviceMemoryStack::Checkpoint mDeferredReplayCheckpoint{};
    std::size_t mDeferredReplayTempMark = 0;
    std::vector<void*> mReplayCopiedBuffers;  // persistent copies of stack-resident saved tensors

    // Pre-allocated arena used by replay_layer_forward's stack-to-persistent
    // copies. The arena's base pointer is stable across CUDA graph captures
    // and replays (unlike cudaMallocAsync inside a captured graph, which
    // bakes a capture-time pointer that's re-allocated at replay, yielding
    // stale pointers in captured kernels). Bump-allocated; offset reset at
    // each replay-layer entry so only the current layer's copies occupy
    // the arena.
    std::byte* mReplayPersistArena = nullptr;
    std::size_t mReplayPersistCapacity = 0;
    std::size_t mReplayPersistOffset = 0;

    // mem_eff scratch arena (see prepare_mem_eff_scratch_for_capture
    // header doc above). Bump-allocated; offset reset at each attention
    // op entry so each op owns the whole arena for its scratches.
    std::byte* mMemEffScratchArena = nullptr;
    std::size_t mMemEffScratchCapacity = 0;
    std::size_t mMemEffScratchOffset = 0;
    // Arenas replaced by an on-demand growth (outside capture) while their
    // buffers were still owned by the op in flight; freed stream-ordered at the
    // next mem_eff_scratch_reset().
    std::vector<std::byte*> mRetiredMemEffScratchArenas;

    /// Bump-allocate `bytes` from the replay-persist arena. Allocates the
    /// arena lazily on first call, rounded up to at least 256 MiB. Returns
    /// nullptr if the request is larger than what the arena can provide
    /// (caller falls back to cudaMallocAsync).
    std::byte* allocate_replay_persist(std::size_t bytes);

    /// Pre-allocate the replay-persist arena if not yet allocated. Must be
    /// called outside any CUDA stream capture (cudaMalloc during capture
    /// is illegal). Called by execute_forward at step entry so subsequent
    /// backward capture sees a stable arena base pointer.
    void ensure_replay_persist_arena();

    // Temporary tensor storage (for stack-allocated tensors)
    std::vector<Tensor> mTemps;

    // Provenance map for SUROGATE_CHECK_OP_IO_ALIASING's read-after-write
    // validator. Keys are byte-range start pointers; values are the
    // (slot, layer_idx) pair of the last output written there plus
    // diagnostic metadata. Reads compare (slot, layer_idx) — not tid —
    // so legitimate slot-alias views (e.g., `blocks[0].x_flat` reading a
    // buffer just written as `blocks[0].ln1`, both resolving to
    // BlockLN1) don't trigger. A genuine violation is same address, same
    // slot, but DIFFERENT layer — under shared-arena routing that means
    // layer M's write landed where layer N still expected its own data.
    // Populated only when the env flag is active.
    struct ProvenanceEntry {
        int slot = 0;
        int layer_idx = -1;
        int tid = -1;
        std::size_t op_idx = 0;
        std::size_t bytes = 0;
        std::string name;
        std::string phase;
    };
    std::unordered_map<const std::byte*, ProvenanceEntry> mProvenance;

    // Integer-indexed tensor storage (flat vector indexed by compile-time tensor IDs).
    // Indexed by TensorRef::tensor_id assigned during graph compilation.
    // Eliminates string hashing/comparison in the hot resolve_tensor path.
    std::vector<Tensor> mTensors;
    // Name-indexed tensor overrides for cases where multiple tensor names share one tensor_id/slot.
    std::unordered_map<std::string, Tensor> mNamedTensors;
    // Snapshot of forward's end-state mTensors / mNamedTensors, taken at
    // execute_forward exit (before save_tensors). Restored into mTensors /
    // mNamedTensors at execute_backward entry so backward ops see forward's
    // authoritative runtime pointers — including matmul_swiglu's live-buffer
    // rebinds, Stack-backed temps, and Mapped-slot intermediates.
    std::vector<Tensor> mForwardTensorsSnapshot;
    std::unordered_map<std::string, Tensor> mForwardNamedTensorsSnapshot;
    /// Guard so populate_bwd_stack_bindings builds the activation-gradient
    /// zero list once per compile (not once per bwd step).
    bool mBwdZeroListBuilt = false;
    std::vector<bool> mSaveMask;  // Per-tensor-id: true if in save list (for prune)
    const CompiledGraph* mCurrentGraph = nullptr;

    // Bind a named tensor into the flat vector using the current graph's name-to-id map.
    // No-op if the name is not in the graph (e.g., optional visual embeds when disabled).
    void bind_tensor(const std::string& name, const Tensor& t) {
        if (!name.empty()) {
            mNamedTensors[name] = t;
        }
        if (mCurrentGraph) {
            int id = mCurrentGraph->find_tensor_id(name);
            if (id >= 0 && id < static_cast<int>(mTensors.size())) {
                mTensors[static_cast<std::size_t>(id)] = t;
            }
        }
    }

    // Store a tensor by its pre-resolved TensorRef into the flat vector.
    // Use this in dispatch functions instead of direct mTensors assignment.
    void store_tensor(const TensorRef& ref, const Tensor& t) {
        if (!mFfnTileTensors.empty()) {
            auto it = mFfnTileTensors.find(ffn_tile_name(ref.name));
            if (it != mFfnTileTensors.end()) it->second = t;
        }
        if (!ref.name.empty()) {
            mNamedTensors[ref.name] = t;
        }
        if (ref.tensor_id >= 0 && static_cast<std::size_t>(ref.tensor_id) < mTensors.size()) {
            mTensors[ref.tensor_id] = t;
        }
    }

    /// Invalidate cached Tensor entries for a slot whose backing storage
    /// is about to be freed (e.g. a Stack-allocated slot at layer_end).
    /// Erases mNamedTensors[name] AND nulls mTensors[tid].Data so
    /// resolve_tensor / ensure_output_tensor re-resolve on next access
    /// rather than returning a dangling pointer. Safe on unknown names.
    void invalidate_cached_slot(const std::string& name) {
        if (!name.empty()) {
            mNamedTensors.erase(name);
        }
        if (mCurrentGraph) {
            const int id = mCurrentGraph->find_tensor_id(name);
            if (id >= 0 && id < static_cast<int>(mTensors.size())) {
                mTensors[static_cast<std::size_t>(id)].Data = nullptr;
            }
        }
    }

    // Gradient accumulation tracking (set of gradient tensor names that need accumulation)
    std::unordered_set<std::string> mAccumulateTensors;

    // Persistent storage for MoE expert_offsets (needs to survive from forward to backward)
    std::vector<int> mMoEExpertOffsetsData;
    Tensor mMoEExpertOffsets;              // Views into mMoEExpertOffsetsData
    void* mMoEExpertOffsetsGPU = nullptr;  // Persistent GPU buffer (not stack-allocated)
    size_t mMoEExpertOffsetsGPUSize = 0;   // Size in bytes
    // Pinned staging for the offsets D2H: pageable async D2H can block inside
    // the driver's staging pool when all worker threads copy at once, which
    // convoys with in-stream NCCL kernels into a cross-rank deadlock.
    bool mInBackwardPass = false;  // true while execute_backward runs (incl. replay)
    void* mMoEOffsetsPinned = nullptr;
    size_t mMoEOffsetsPinnedBytes = 0;

    // Host-side MoE expert offsets cache.
    // Key is layer_idx for non-EP, ep_state_key(layer_idx) for EP.
    // Populated once per key (forward: in permute/ep_dispatch; backward: on first access).
    // Avoids redundant D2H synchronization in grouped GEMM ops within the same layer.
    std::unordered_map<int, std::vector<int>> mMoEHostOffsetsCache;
    // Which forward filled mMoEHostOffsetsCache. A saving (training) forward of
    // the same micro-step lets backward reuse it: routing is a pure function of
    // the saved forward and recompute re-derives the same offsets, so the read
    // back once per MoE layer per backward pass is redundant.
    int mMoEHostOffsetsMicroStep = -1;
    bool mMoEHostOffsetsFromSavedForward = false;
    bool mMoEHostOffsetsReusable = false;
    int mMoEExpertOffsetsGPUElems = 0;  // Elements saved into mMoEExpertOffsetsGPU (0 = none)

    // Persistent saved-tensor cache: gated-delta states, rope/qk-norm caches, MoE expert
    // bookkeeping, and the SaveForBwd persist fallback. Single owner of the buffers +
    // arena-backed flags + arena bump; free_all() is the only (arena-aware) release point.
    SavedTensorCache mSavedCache;

    void clear_replay_copied_refs();

    // Reusable per-forward layer tracking vectors (avoid heap allocation every forward call).
    std::vector<DeviceMemoryStack::Checkpoint> mLayerCheckpoints;
    std::vector<std::size_t> mLayerTempMarks;
    std::vector<char> mLayerActive;

    // ========================================================================
    // Split-attention CUDA graph mode
    // ========================================================================
    // When enabled, each layer's forward/backward is split into segments
    // around FlashAttention ops. Non-attention segments are captured as CUDA
    // graphs; attention runs eagerly with dynamic cu_seqlens (doc masking).
    bool mSplitAttentionGraphs = false;
    std::int64_t mForwardSegmentCaptures = 0, mForwardSegmentReplays = 0;
    std::size_t mSegmentDispatchedUntil = 0;  ///< Ops before this index already dispatched by segments

    struct SegmentGraphExec {
        cudaGraphExec_t exec = nullptr;
        DeviceMemoryStack::Checkpoint checkpoint{};
        DeviceMemoryStack::Checkpoint post_checkpoint{};  // stack state AFTER dispatch (for replay advance)
        // Tensor entries produced during capture. On graph replay the dispatch
        // functions don't run, so mTensors isn't populated. We snapshot the
        // entries after the initial capture and restore them on replay so that
        // cross-segment tensor lookups (e.g. attention reading QKV) still work.
        // Stack addresses are stable because the checkpoint is restored before replay.
        std::vector<std::pair<int, Tensor>> tensor_snapshot;         // by tensor_id
        std::vector<std::pair<std::string, Tensor>> named_snapshot;  // by name
        std::vector<std::pair<std::string, Tensor>> saved_snapshot;  // mSaved entries written by dispatch
    };

    // Forward segment graphs: [layer_idx][segment_idx]
    std::vector<std::vector<SegmentGraphExec>> mFwdSegGraphs;
    // Backward segment graphs: [accum_mode 0/1][layer_idx][segment_idx]
    std::vector<std::vector<SegmentGraphExec>> mBwdSegGraphs[2];
    long mSegGraphB = 0, mSegGraphT = 0;

    /// Dispatch a single forward op (extracted from the switch in execute_forward).
    void dispatch_forward_op(const CompiledOp& op, const modules::ForwardHook* hook);
    /// Dispatch a single backward op (extracted from the switch in execute_backward).
    void dispatch_backward_op(const CompiledOp& op, const modules::BackwardHook* hook);

public:
    void set_split_attention_graphs(bool enabled) {
        mSplitAttentionGraphs = enabled;
    }
    std::pair<std::int64_t, std::int64_t> forward_segment_stats() const {
        return {mForwardSegmentCaptures, mForwardSegmentReplays};
    }
    void reset_segment_graphs();
    void resize_segment_graphs(const CompiledGraph& fwd_graph, const CompiledGraph& bwd_graph);
    /// Total bytes of persistent saved buffers (untracked by TensorAllocator).
    size_t saved_buffers_total_bytes() const {
        size_t total = 0;
        for (const auto& [name, sz] : mSavedCache.sizes())
            total += sz;
        return total;
    }
    /// Number of persistent saved buffers.
    int saved_buffers_count() const {
        return static_cast<int>(mSavedCache.sizes().size());
    }
    /// Per-buffer sizes for diagnostics.
    const std::unordered_map<std::string, size_t>& saved_buffers_sizes() const {
        return mSavedCache.sizes();
    }
};

// ============================================================================
// Utility functions
// ============================================================================

// Convert string operation type to enum (used during compilation)
CompiledOpType op_type_from_string(const std::string& op_type);

// Convert enum to string (for debugging)
const char* op_type_to_string(CompiledOpType type);

}  // namespace dsl

#endif  // SUROGATE_SRC_EXECUTOR_COMPILED_OPS_H
