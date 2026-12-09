// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// DSL run state - activation buffers, scratch, and CUDA graph management.

#ifndef SUROGATE_SRC_DSL_DSL_RUN_STATE_H
#define SUROGATE_SRC_DSL_DSL_RUN_STATE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "runtime/dsl/buffer_plan.h"
#include "runtime/dsl/dsl_runtime_config.h"
#include "runtime/dsl/tensor_slot_registry.h"
#include "utilities/stack.h"
#include "runtime/core/run_state_types.h"
#include "runtime/core/residual_manager.h"
#include "runtime/training/model.h"
#include "runtime/training/runtime_options.h"
#include "utilities/allocator.h"
namespace modules {
class FP8ScalingState;
}  // namespace modules

namespace dsl {

class CompiledExecutor;  // forward decl — see runtime/executor/compiled_ops.h
struct CompiledGraph;    // forward decl — see runtime/dsl/graph_compiler.h
struct PhaseArenas;      // forward decl — see runtime/dsl/graph_compiler.h

// DSL run state for graph execution (activation buffers, scratch, etc).
class DslRunState final : public IRunState {
public:
    /// Caller must size the stack via `dsl::required_stack_bytes(plan, ...)`;
    /// this fallback only exists as a last-resort default and is never used
    /// by the production allocation path (see `DslModel::allocate_run_state`).
    static constexpr std::size_t kDefaultStackBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;  // 2 GiB

    DslRunState(const PretrainedConfig& config,
                const DslRuntimeConfig& runtime_config,
                const RuntimeOptions& options,
                int B,
                int T,
                const std::shared_ptr<TensorAllocator>& allocator,
                bool lora_only_mode = false,
                bool prequantized = false,
                std::size_t stack_bytes = kDefaultStackBytes,
                const ActivationLayoutIR* activation_layout = nullptr,
                const std::vector<BlockSchemaPlanRecord>* block_schema_records = nullptr,
                RuntimeRunStateRequirements run_state_requirements = RuntimeRunStateRequirements::causal_lm());
    ~DslRunState();

    /// Swap the backing stack buffer (used to resize the stack after the
    /// backward graph is compiled and peak-modelled more accurately).
    void set_stack_buffer(Tensor buffer, const DeviceMemoryStack::AllocationList& high_mark = {});

    /// Redirect Stack to an externally-owned device buffer. Does not take
    /// ownership — caller must ensure the buffer outlives this DslRunState
    /// or call unbind_external_stack() first. mStackBuffer is unchanged,
    /// so unbinding restores the original backing. Stack must be empty
    /// (no live allocations) at call time.
    void rebase_stack_to_external(std::byte* ptr, std::size_t bytes);

    /// Restore Stack to the previously-owned mStackBuffer. Inverse of
    /// rebase_stack_to_external. Stack must be empty. Fails if the original
    /// was freed via free_allocator_stack_buffer.
    void unbind_external_stack();

    /// Free the TensorAllocator-owned Stack buffer allocated at construction.
    /// After this call, unbind_external_stack is invalid — Stack must stay on
    /// the external buffer for the rest of this DslRunState's lifetime.
    /// Typically called right after rebase_stack_to_external + adopt_external_stack.
    void free_allocator_stack_buffer();

    /// Take ownership of an externally-rebased Stack buffer. The buffer is
    /// cudaFree'd in ~DslRunState, outliving any GraphExecutor that handed it
    /// over. Only call after rebase_stack_to_external.
    void adopt_external_stack(std::byte* ptr, std::size_t bytes);

    /// Reallocate the DSL stack at `new_size_bytes`, freeing the old buffer
    /// first so VRAM is actually reclaimed (otherwise `TensorAllocator`
    /// retains the old allocation until its own destructor runs).
    void resize_stack_to(long new_size_bytes);

    /// Shrink the stack to `Stack.max_utilization() + safety_bytes` if the
    /// savings exceed `min_savings_bytes`. Intended to be called *once* after
    /// the first full forward+backward completes, to recover headroom left by
    /// the upfront heuristic (which must be conservative — see
    /// `dsl::required_stack_bytes`).
    ///
    /// Only shrinks; never grows. The caller must ensure the stack is empty
    /// at the point of this call (post-backward is a natural point — the
    /// DSL frees everything when a step ends).
    ///
    /// @returns the new stack size in bytes if a resize happened, 0 otherwise.
    long shrink_stack_to_high_water_mark(long safety_bytes = 64L * 1024 * 1024,
                                         long min_savings_bytes = 128L * 1024 * 1024);

    /// `block_activation_ptr` / `block_gradient_ptr` consult this back-ref
    /// to route slot lookups through the executor's tid-keyed mTensors
    /// cache. Set by the executor at `execute_forward` /
    /// `execute_backward` / `replay_layer_forward` entry, cleared at exit.
    /// Returns nullptr when no executor is active (e.g., pre-execute
    /// paths, model init).
    void set_active_executor(CompiledExecutor* exec) {
        mActiveExecutor = exec;
    }
    CompiledExecutor* active_executor() const {
        return mActiveExecutor;
    }
    /// Delegate helper: returns `exec->executor_tid_slot(layer_idx, slot)`
    /// when an executor is active, nullptr otherwise. Implemented in
    /// dsl_run_state.cpp to keep this header free of compiled_ops.h.
    Tensor* active_executor_slot(int layer_idx, TensorSlot slot);
    modules::SimplifiedQuantGradients& simplified_quant_grads() {
        return mSimplifiedQuantGrads;
    }
    modules::FP8ForwardQuantActivations& fp8_forward_quants() {
        return mFP8ForwardQuants;
    }

    /// @brief FP8 forward buffer freshness tracking.
    /// When an activation dispatch (swiglu, rmsnorm) pre-quantizes its output
    /// into the FP8 buffer, it sets the corresponding bit. The matmul dispatch
    /// checks and clears the bit to skip redundant quantization.
    enum FP8BufferReady : uint8_t {
        FP8Ready_None = 0,
        FP8Ready_LN1 = 1 << 0,     ///< fp8_forward_quants().ln1 is pre-quantized
        FP8Ready_LN2 = 1 << 1,     ///< fp8_forward_quants().ln2 is pre-quantized
        FP8Ready_Att = 1 << 2,     ///< fp8_forward_quants().att is pre-quantized
        FP8Ready_SwiGLU = 1 << 3,  ///< fp8_forward_quants().swiglu is pre-quantized
    };
    void set_fp8_buffer_ready(FP8BufferReady flag) {
        mFP8BufferReadyFlags |= flag;
    }
    bool consume_fp8_buffer_ready(FP8BufferReady flag) {
        if (mFP8BufferReadyFlags & flag) {
            mFP8BufferReadyFlags &= ~flag;
            return true;
        }
        return false;
    }
    [[nodiscard]] bool is_fp8_buffer_ready(FP8BufferReady flag) const {
        return (mFP8BufferReadyFlags & flag) != 0;
    }
    void reset_fp8_buffer_ready() {
        mFP8BufferReadyFlags = FP8Ready_None;
    }

    /// @brief Zero all activation gradient buffers (d_res_ffn, d_res_att) for all layers.
    /// Call this at the start of each backward pass to prevent stale gradients from accumulating.
    void zero_activation_gradients(cudaStream_t stream);

    /// Set the (ptr, bytes) list of activation-gradient buffers to zero
    /// at bwd entry. Called by CompiledExecutor::populate_bwd_stack_
    /// bindings once per compile; the device-side arrays are re-used
    /// across steps. No-op for count=0.
    void set_activation_grad_zero_list(const std::vector<std::uint64_t>& ptrs, const std::vector<std::uint64_t>& sizes);

    modules::NonBlockActivations& non_block_activations() {
        return mNonBlockActivations;
    }
    modules::NonBlockGradientBuffers& non_block_gradients() {
        return mNonBlockGradients;
    }
    modules::ScratchBuffers& scratch() {
        return mScratch;
    }
    modules::GrpoNativeScratch& grpo_native_scratch() {
        return mGrpoNativeScratch;
    }
    Tensor& rope_freqs(std::string_view name);
    const Tensor& rope_freqs(std::string_view name) const;

    /// Move every non-block activation / gradient / rope buffer whose tid is
    /// Persistent-region into the pre-sized Persistent arena. Mirrors the
    /// weight-rebind pattern in DslParamStore: copy device-resident bytes to
    /// `arenas.persistent_ptr + meta.offset`, free the allocator-owned
    /// buffer, and repoint the Tensor at the arena slot. Called on every
    /// `compile_graphs` recompile (not gated) so rebind re-fires if the
    /// Persistent arena is re-allocated under a new (B,T).
    void
    rebind_non_block_to_persistent_arena(const CompiledGraph& graph, const PhaseArenas& arenas, cudaStream_t stream);

    /// Bytes needed for non-graph persistent buffers that don't have a tid
    /// in the compiled graph (today: the `output` logits scratch used by
    /// `fused_lm_head_loss`). Used by `GraphExecutor` to grow the Persistent
    /// arena beyond the `ForwardParam` / wm / lora slabs. Includes the padding
    /// needed to keep every buffer aligned to 256 bytes.
    std::size_t non_graph_persistent_extras_bytes() const;

    /// Rebind non-graph-tid persistent buffers (`output`) into the arena
    /// slab at a 256-byte-aligned `base`. Bump-allocated in a fixed order; caller must have
    /// reserved exactly `non_graph_persistent_extras_bytes()`.
    void rebind_non_graph_persistent_to_arena(std::byte* base, std::size_t bytes, cudaStream_t stream);

    Tensor& get_residual(int layer_idx, cudaStream_t stream);
    Tensor& get_final_residual();

    // Residual offloading support (for large model training)
    void fetch_residual(int layer_idx, cudaStream_t stream);
    void put_residual(int layer_idx, cudaStream_t stream);
    void mark_residual_ready(int layer_idx, cudaStream_t stream);
    void release_residual(int layer_idx, cudaStream_t stream);
    bool has_residual_offloading() const {
        return mOffloadResiduals;
    }

    /// Immutable buffer plan built at construction. Exposed for stack-sizing
    /// helpers (`dsl::required_stack_bytes`, `dsl::graph_backward_stack_peak`)
    /// and for tests that need to inspect the allocation decisions.
    const BufferPlan& buffer_plan() const {
        return mBufferPlan;
    }

    bool ffn_temps_on_stack() const {
        return mBufferPlan.ffn_temps_on_stack;
    }
    bool large_bwd_temps_on_stack() const {
        return mBufferPlan.large_bwd_temps_on_stack;
    }
    bool is_lora_only_mode() const {
        return mLoraOnlyMode;
    }
    bool has_hybrid_blocks() const {
        return mRuntimeConfig.has_per_layer_dims();
    }
    const DslRuntimeConfig& runtime_config() const {
        return mRuntimeConfig;
    }
    bool is_prequantized() const {
        return mPrequantized;
    }

    /// @brief Get the recompute level
    RecomputeLevel recompute_level() const {
        return mRecomputeLevel;
    }

    /// @brief Check if any recomputation is enabled
    bool recompute_enabled() const {
        return mRecomputeLevel != RecomputeLevel::None;
    }

    cudaStream_t side_stream() const {
        return mSideStream;
    }
    cudaEvent_t side_stream_event() const {
        return mSideStreamEvent;
    }
    cudaEvent_t all_reduce_done_event() const {
        return mAllReduceDone;
    }
    cublasHandle_t cublas_handle() const {
        return mCublasHandle;
    }

    // ========================================================================
    // Per-layer CUDA graphs (for efficient layer-by-layer execution)
    // ========================================================================

    /// @brief Get forward CUDA graph exec for a layer (nullptr if not captured)
    cudaGraphExec_t& forward_block_graph(int layer_idx) {
        return mForwardBlockGraphs.at(static_cast<std::size_t>(layer_idx));
    }

    /// @brief Get backward CUDA graph exec for a layer
    /// @param layer_idx Layer index
    /// @param accumulate If true, returns graph for gradient accumulation mode
    cudaGraphExec_t& backward_block_graph(int layer_idx, bool accumulate) {
        return mBackwardBlockGraphs.at(static_cast<std::size_t>(layer_idx))[accumulate ? 1 : 0];
    }

    /// @brief Get stack checkpoint for forward graph replay (ensures consistent temp addresses)
    DeviceMemoryStack::Checkpoint& forward_block_stack_checkpoint(int layer_idx) {
        return mForwardBlockStackCheckpoints.at(static_cast<std::size_t>(layer_idx));
    }

    /// @brief Get stack checkpoint for backward graph replay
    DeviceMemoryStack::Checkpoint& backward_block_stack_checkpoint(int layer_idx, bool accumulate) {
        return mBackwardBlockStackCheckpoints.at(static_cast<std::size_t>(layer_idx))[accumulate ? 1 : 0];
    }

    /// @brief Reconfigure forward graphs when hook presence changes
    /// Destroys existing graphs to force re-capture with new topology
    void configure_forward_graphs(bool hooked);

    /// @brief Reconfigure backward graphs when hook presence changes
    void configure_backward_graphs(bool hooked);

    /// @brief Reset all CUDA graphs (call when batch/sequence dimensions change)
    void reset_cuda_graphs();

    /// @brief Check if per-layer CUDA graphs are enabled
    bool per_layer_graphs_enabled() const {
        return mPerLayerGraphsEnabled;
    }

    /// @brief Enable/disable per-layer CUDA graphs
    void set_per_layer_graphs_enabled(bool enabled) {
        mPerLayerGraphsEnabled = enabled;
    }

    /// @brief Get number of layers (for graph array sizing)
    int num_layers() const {
        return mNumLayers;
    }

    // IRunState overrides (quantization unsupported in DSL runtime for now).
    [[nodiscard]] bool has_activation_quants() const override {
        return mRunStateRequirements.transformer_quant_state && mMatmulDtype != mActivationDtype;
    }
    [[nodiscard]] bool has_grad_quants() const override {
        return mRunStateRequirements.transformer_quant_state && mGradQuantDtype != mGradDtype;
    }
    [[nodiscard]] bool has_fp8_forward() const override {
        return mRunStateRequirements.transformer_quant_state && mEnableFp8Forward;
    }
    [[nodiscard]] bool has_fp8_hybrid_backward() const override {
        return mRunStateRequirements.transformer_quant_state && mEnableFp8Forward &&
               mGradQuantDtype == ETensorDType::FP8_E5M2;
    }
    [[nodiscard]] bool has_fp8_delayed_scaling() const override {
        return mRunStateRequirements.transformer_quant_state && mFP8ScalingState != nullptr;
    }
    [[nodiscard]] bool has_fp4_forward() const override {
        return false;
    }
    [[nodiscard]] bool has_fp4_backward() const override {
        return false;
    }
    [[nodiscard]] Tensor* get_fp8_forward_buffer(int op) override;
    [[nodiscard]] Tensor* get_gradient_quant_buffer(int op) override;
    [[nodiscard]] modules::FP8ScalingState* get_fp8_scaling_state() override {
        return mFP8ScalingState.get();
    }

    // MoE stats overrides
    [[nodiscard]] MoEStats get_moe_stats() const override;
    void reset_moe_stats() override;
    [[nodiscard]] bool is_moe_model() const override {
        return mNumMoEExperts > 0;
    }

    /// @brief Get device pointer to MoE stats buffer for kernel accumulation.
    /// Layout:
    /// [aux_loss_sum, z_loss_sum, utilization_sum, load_imbalance_sum, layer_count,
    ///  active_experts_sum, max_expert_fraction_sum, min_active_expert_fraction_sum,
    ///  load_cv_sum, router_entropy_sum, router_confidence_sum]
    float* moe_stats_device() {
        return mMoEStatsDevice;
    }

    /// @brief Set MoE config and allocate stats buffers (call once after construction)
    void set_moe_config(int num_experts, float aux_loss_coef, float z_loss_coef);

    /// Knowledge-distillation scratch: device buffers for the top-K teacher
    /// signal plus pinned staging mirrors (event-synced double buffer, GRPO
    /// idiom). Lazily sized by set_kd_config on the first step_with_kd call;
    /// raw allocations are freed in the destructor.
    struct KdNativeScratch {
        static constexpr int kStagingSlots = 2;
        std::int32_t* topk_ids = nullptr;  ///< Device INT32 [max_tokens * top_k]
        float* topk_logprobs = nullptr;    ///< Device FP32 [max_tokens * top_k]
        float* loss_accum = nullptr;       ///< Device FP32 [1] KD loss metric accumulator
        std::int32_t* host_ids[kStagingSlots] = {};  ///< Pinned INT32 [max_tokens * top_k]
        float* host_logprobs[kStagingSlots] = {};    ///< Pinned FP32 [max_tokens * top_k]
        cudaEvent_t copy_done[kStagingSlots] = {};
        bool copy_recorded[kStagingSlots] = {};
        int next_slot = 0;
        int top_k = 0;
        long max_tokens = 0;
    };
    /// @brief Allocate (or re-shape) the KD scratch for `top_k` entries over `max_tokens` tokens.
    void set_kd_config(int top_k, long max_tokens);
    KdNativeScratch& kd_scratch() {
        return mKdScratch;
    }

    [[nodiscard]] int moe_num_experts() const {
        return mNumMoEExperts;
    }
    [[nodiscard]] float moe_aux_loss_coef() const {
        return mMoEAuxLossCoef;
    }
    [[nodiscard]] float moe_z_loss_coef() const {
        return mMoEZLossCoef;
    }

    /// Rollout Routing Replay (R3): the rollout engine's expert choices for the tokens of the current micro-batch,
    /// laid out [layer][token][k] as int16 (a row starting with -1 is not replayed). While set, dispatch_moe_topk
    /// overwrites the computed selection with these rows (kernel moe_topk_replay). Owns its device buffer.
    struct RoutingReplayState {
        std::int16_t* rows = nullptr;  ///< Device INT16 [num_layers * num_tokens * top_k]
        int* bad_rows = nullptr;       ///< Device INT32 [1] rows with an out-of-range expert id
        std::size_t capacity = 0;      ///< Elements allocated in `rows`
        int num_layers = 0;
        long num_tokens = 0;
        int top_k = 0;
        long token_offset = 0;  ///< First token of the current forward within the micro-batch (chunked mode)
        bool active = false;
        long shape_mismatches = 0;  ///< Forwards that found replay set but with a different token count / top_k
        RoutingReplayState() = default;
        RoutingReplayState(const RoutingReplayState&) = delete;
        RoutingReplayState& operator=(const RoutingReplayState&) = delete;
        ~RoutingReplayState() {
            if (rows) cudaFree(rows);
            if (bad_rows) cudaFree(bad_rows);
        }
    };

    /// @brief Copy replay rows ([num_layers][num_tokens][top_k] int16, host) to the device and enable replay.
    void set_routing_replay(const std::int16_t* host_rows, int num_layers, long num_tokens, int top_k,
                            cudaStream_t stream) {
        const std::size_t n = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(num_tokens) *
                              static_cast<std::size_t>(top_k);
        if (n > mRoutingReplay.capacity) {
            if (mRoutingReplay.rows) cudaFree(mRoutingReplay.rows);
            mRoutingReplay.rows = nullptr;
            mRoutingReplay.capacity = 0;
            if (cudaMalloc(&mRoutingReplay.rows, n * sizeof(std::int16_t)) != cudaSuccess) {
                throw std::runtime_error("set_routing_replay: device allocation failed");
            }
            mRoutingReplay.capacity = n;
        }
        if (!mRoutingReplay.bad_rows) {
            if (cudaMalloc(&mRoutingReplay.bad_rows, sizeof(int)) != cudaSuccess) {
                throw std::runtime_error("set_routing_replay: device allocation failed");
            }
        }
        cudaMemcpyAsync(mRoutingReplay.rows, host_rows, n * sizeof(std::int16_t), cudaMemcpyHostToDevice, stream);
        cudaMemsetAsync(mRoutingReplay.bad_rows, 0, sizeof(int), stream);
        mRoutingReplay.num_layers = num_layers;
        mRoutingReplay.num_tokens = num_tokens;
        mRoutingReplay.top_k = top_k;
        mRoutingReplay.token_offset = 0;
        mRoutingReplay.shape_mismatches = 0;
        mRoutingReplay.active = true;
    }
    void clear_routing_replay() noexcept {
        mRoutingReplay.active = false;
    }
    void set_routing_replay_token_offset(long offset) noexcept {
        mRoutingReplay.token_offset = offset;
    }
    /// @brief Replay rows for `layer_idx` covering this forward's `num_tokens` tokens, or nullptr if replay is off,
    /// the layer is out of range, or the shape does not match (counted in shape_mismatches).
    [[nodiscard]] const std::int16_t* routing_replay_rows(int layer_idx, long num_tokens, int top_k) noexcept {
        const auto& r = mRoutingReplay;
        if (!r.active || layer_idx < 0 || layer_idx >= r.num_layers) return nullptr;
        if (top_k != r.top_k || r.token_offset + num_tokens > r.num_tokens) {
            mRoutingReplay.shape_mismatches++;
            return nullptr;
        }
        return r.rows + (static_cast<long>(layer_idx) * r.num_tokens + r.token_offset) * r.top_k;
    }
    [[nodiscard]] int* routing_replay_bad_rows_device() noexcept {
        return mRoutingReplay.bad_rows;
    }
    [[nodiscard]] const RoutingReplayState& routing_replay() const noexcept {
        return mRoutingReplay;
    }

    /// Rollout Routing Replay capture: while active (serving/decode forwards only - DslModel::next_token_logits
    /// begins and ends it), dispatch_moe_topk copies each layer's selected experts into rows [layer][token][k]
    /// (int16, -1 where nothing was written). Never active together with replay. Owns its device buffer.
    struct RoutingCaptureState {
        std::int16_t* rows = nullptr;
        std::size_t capacity = 0;
        int num_layers = 0;
        long num_tokens = 0;
        int top_k = 0;
        bool active = false;
        RoutingCaptureState() = default;
        RoutingCaptureState(const RoutingCaptureState&) = delete;
        RoutingCaptureState& operator=(const RoutingCaptureState&) = delete;
        ~RoutingCaptureState() {
            if (rows) cudaFree(rows);
        }
    };
    /// Makes the capture buffer hold at least `elements` int16 entries (grows only).
    void reserve_routing_capture(std::size_t elements) {
        if (mRoutingCapture.rows && elements <= mRoutingCapture.capacity) return;
        if (mRoutingCapture.rows) {
            cudaFree(mRoutingCapture.rows);  // synchronizes the device
            mRoutingCapture.rows = nullptr;
            mRoutingCapture.capacity = 0;
        }
        if (cudaMalloc(&mRoutingCapture.rows, elements * sizeof(std::int16_t)) != cudaSuccess) {
            mRoutingCapture.rows = nullptr;
            throw std::runtime_error("reserve_routing_capture: device allocation failed");
        }
        mRoutingCapture.capacity = elements;
    }
    void begin_routing_capture(int num_layers, long num_tokens, int top_k, cudaStream_t stream) {
        const std::size_t n = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(num_tokens) *
                              static_cast<std::size_t>(top_k);
        if (!mRoutingCapture.rows || n > mRoutingCapture.capacity) {
            throw std::runtime_error("begin_routing_capture: forward larger than the capture buffer");
        }
        if (cudaMemsetAsync(mRoutingCapture.rows, 0xFF, n * sizeof(std::int16_t), stream) != cudaSuccess) {  // -1
            throw std::runtime_error("begin_routing_capture: clearing the capture buffer failed");
        }
        mRoutingCapture.num_layers = num_layers;
        mRoutingCapture.num_tokens = num_tokens;
        mRoutingCapture.top_k = top_k;
        mRoutingCapture.active = true;
    }
    void end_routing_capture() noexcept {
        mRoutingCapture.active = false;
    }
    /// Capture slice for `layer_idx` covering this forward's `num_tokens` tokens, or nullptr when capture is off,
    /// replay is on, the layer is out of range (e.g. an MTP block), or the forward's shape is not the captured one.
    [[nodiscard]] std::int16_t* routing_capture_rows(int layer_idx, long num_tokens, int top_k) noexcept {
        const auto& c = mRoutingCapture;
        if (!c.active || mRoutingReplay.active || layer_idx < 0 || layer_idx >= c.num_layers) return nullptr;
        if (top_k != c.top_k || num_tokens != c.num_tokens) return nullptr;
        return c.rows + static_cast<long>(layer_idx) * c.num_tokens * c.top_k;
    }
    [[nodiscard]] const RoutingCaptureState& routing_capture() const noexcept {
        return mRoutingCapture;
    }

    /// W4A4 emulation of routed NVFP4 experts: the checkpoint's per-expert `input_scale`, device FP32
    /// [layers][2][experts] (projection 0 = gate/up input, 1 = down input), owned by the model. nullptr when unset.
    const float* moe_act_input_scale = nullptr;
    int moe_act_scale_layers = 0;
    int moe_act_scale_experts = 0;

    /// Scalar value head (PPO critic), owned by the model; nullptr = the LM head as usual. When set, the lm-head loss
    /// op computes v[t] = x_final[t] . value_head_w (FP32 [value_head_columns]) instead of logits: the log-prob mode
    /// returns v (the loss slots hold -v), and the backward takes dL/dv[t] from the custom per-token gradient, writes
    /// dL/dx_final and adds sum_t dL/dv[t] x_final[t] into value_head_dw (FP32; zeroed with the LoRA gradients, by
    /// set_value_head and by take_value_head_grad).
    const float* value_head_w = nullptr;
    float* value_head_dw = nullptr;
    long value_head_columns = 0;
    /// The scales of one layer's projection, or nullptr when the layer is outside the table.
    [[nodiscard]] const float* moe_act_input_scales_for(int layer_idx, int projection) const noexcept {
        if (!moe_act_input_scale || layer_idx < 0 || layer_idx >= moe_act_scale_layers) return nullptr;
        return moe_act_input_scale + (static_cast<long>(layer_idx) * 2 + projection) * moe_act_scale_experts;
    }

    /// Routing freeze, for finite-difference gradient checks of the trainer's own loss: mode 1 records every MoE
    /// layer's selected experts per forward window, mode 2 makes the top-k op use the recorded experts again (the
    /// routing weights are recomputed from the current router, as in Rollout Routing Replay), 0 is off and frees the
    /// records. The window key is set by dispatch-PP before each window forward (a hash of the window's tokens and
    /// first position), so every pass over the same rows (log-prob pass, train step, backward re-forward) finds them.
    void set_routing_freeze(int mode) {
        if (mode == 0) {
            for (auto& [k, v] : mRoutingFreeze) cudaFree(v);
            mRoutingFreeze.clear();
        }
        mRoutingFreezeMode = mode;
        mRoutingFreezeMisses = 0;
    }
    void set_routing_freeze_key(std::uint64_t key) noexcept { mRoutingFreezeKey = key; }
    [[nodiscard]] int routing_freeze_mode() const noexcept { return mRoutingFreezeMode; }
    [[nodiscard]] std::size_t routing_freeze_entries() const noexcept { return mRoutingFreeze.size(); }
    [[nodiscard]] long routing_freeze_misses() const noexcept { return mRoutingFreezeMisses; }
    /// The record of `layer_idx` in the current window ([num_tokens][top_k] int16): created when `create`, else
    /// nullptr (counted as a miss) when that window / layer was never recorded.
    std::int16_t* routing_freeze_rows(int layer_idx, long num_tokens, int top_k, bool create) {
        const std::uint64_t key = mRoutingFreezeKey ^ (0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(layer_idx + 1)) ^
                                  (static_cast<std::uint64_t>(num_tokens) << 20) ^ static_cast<std::uint64_t>(top_k);
        auto it = mRoutingFreeze.find(key);
        if (it != mRoutingFreeze.end()) return it->second;
        if (!create) {
            ++mRoutingFreezeMisses;
            return nullptr;
        }
        std::int16_t* rows = nullptr;
        if (cudaMalloc(&rows, static_cast<std::size_t>(num_tokens) * top_k * sizeof(std::int16_t)) != cudaSuccess) {
            throw std::runtime_error("routing freeze: device allocation failed");
        }
        mRoutingFreeze.emplace(key, rows);
        return rows;
    }

private:
    RoutingCaptureState mRoutingCapture;
    CompiledExecutor* mActiveExecutor = nullptr;  // unowned back-ref
    RoutingReplayState mRoutingReplay;
    std::unordered_map<std::uint64_t, std::int16_t*> mRoutingFreeze;
    std::uint64_t mRoutingFreezeKey = 0;
    int mRoutingFreezeMode = 0;
    long mRoutingFreezeMisses = 0;

    void allocate_non_block_state(const PretrainedConfig& cfg);
    void allocate_simplified_quant_buffers(const PretrainedConfig& cfg, const RuntimeOptions& options);
    void allocate_scratch_buffers(const PretrainedConfig& cfg);
    void allocate_residual_buffers(const PretrainedConfig& cfg, bool offload_residuals);
    void create_cuda_resources();
    void release_cuda_resources() noexcept;

    std::shared_ptr<TensorAllocator> mAllocator;
    DslRuntimeConfig mRuntimeConfig;
    Tensor mStackBuffer{};

    // If non-null, DslRunState owns this buffer and cudaFree's it in ~dtor.
    // Set by adopt_external_stack when GraphExecutor transfers the Stack arena.
    std::byte* mOwnedExternalStack = nullptr;
    std::size_t mOwnedExternalStackBytes = 0;
    RecomputeLevel mRecomputeLevel = RecomputeLevel::Enabled;
    /// Token capacity for GRPO native scratch: B*T*SequenceChunks — chunked
    /// GRPO uploads FULL-sequence arrays once and executes per chunk window.
    long mGrpoTokenCapacity = 0;
    bool mLoraOnlyMode = false;
    bool mPrequantized = false;
    bool mCpuTraining = false;
    ETensorDType mActivationDtype = ETensorDType::BF16;
    ETensorDType mGradDtype = ETensorDType::BF16;
    ETensorDType mMatmulDtype = ETensorDType::BF16;
    ETensorDType mGradQuantDtype = ETensorDType::BF16;
    bool mEnableFp8Forward = false;
    bool mOffloadResiduals = false;
    RuntimeRunStateRequirements mRunStateRequirements;
    int mLMHeadChunks = 1;
    int mAttnBwdChunks = 1;

    modules::NonBlockActivations mNonBlockActivations;
    modules::NonBlockGradientBuffers mNonBlockGradients;
    modules::ScratchBuffers mScratch;
    modules::GrpoNativeScratch mGrpoNativeScratch;
    TensorSlotRegistry mSlotRegistry;
    /// Compile-time buffer-sharing plan. Built once in the constructor (after
    /// the slot registry is initialized from the DSL layout) and consumed by
    /// allocate_simplified_{activations,gradients}. See buffer_plan.h.
    BufferPlan mBufferPlan;
    std::vector<Tensor> mPerLayerRopeFreqs;

    // Precomputed list of activation-gradient buffers to zero at the start of backward.
    // Stored as device arrays of (ptr, bytes) to zero in a single kernel launch.
    Tensor mActGradZeroPtrs{};
    Tensor mActGradZeroSizes{};
    int mActGradZeroCount = 0;

    modules::SimplifiedQuantGradients mSimplifiedQuantGrads;
    modules::FP8ForwardQuantActivations mFP8ForwardQuants;
    uint8_t mFP8BufferReadyFlags = 0;
    Tensor mFP8ForwardStats{};
    Tensor mGradQuantStats{};

    std::unique_ptr<modules::FP8ScalingState> mFP8ScalingState;

    std::unique_ptr<modules::ResidualManager> mResidualManager;

    // CUDA resources
    cudaStream_t mSideStream = nullptr;
    cudaEvent_t mSideStreamEvent = nullptr;
    cudaEvent_t mAllReduceDone = nullptr;    ///< Recorded after async all-reduce completes
    cublasHandle_t mCublasHandle = nullptr;  ///< cuBLAS handle for MoE grouped GEMM

    // Per-layer CUDA graph support
    int mNumLayers = 0;
    bool mPerLayerGraphsEnabled = false;
    bool mForwardGraphsHooked = false;
    bool mBackwardGraphsHooked = false;

    // Per-layer CUDA graph executables
    std::vector<cudaGraphExec_t> mForwardBlockGraphs;
    // Two backward graphs per layer: [0] for accumulate=false (first micro-step),
    // [1] for accumulate=true (subsequent micro-steps with gradient accumulation)
    std::vector<std::array<cudaGraphExec_t, 2>> mBackwardBlockGraphs;

    // Stack checkpoints for CUDA graph compatibility
    // When graphs use temp_alloc, we must restore the stack to the same state
    // before each graph replay so allocations return consistent addresses
    std::vector<DeviceMemoryStack::Checkpoint> mForwardBlockStackCheckpoints;
    std::vector<std::array<DeviceMemoryStack::Checkpoint, 2>> mBackwardBlockStackCheckpoints;

    // Helper to destroy graph arrays
    void destroy_cuda_graphs() noexcept;
    void allocate_graph_arrays(int num_layers);

    // MoE routing stats accumulation buffer (GPU)
    // Layout matches moe_stats_device().
    static constexpr int kMoEStatsSize = 11;
    float* mMoEStatsDevice = nullptr;  ///< Device buffer for kernel accumulation
    float* mMoEStatsHost = nullptr;    ///< Pinned host buffer for readback
    int mNumMoEExperts = 0;            ///< 0 = not MoE
    float mMoEAuxLossCoef = 0.01f;     ///< Auxiliary loss coefficient
    float mMoEZLossCoef = 0.001f;      ///< Router z-loss coefficient

    KdNativeScratch mKdScratch;
    void free_kd_scratch() noexcept;
};

}  // namespace dsl

#endif  // SUROGATE_SRC_DSL_DSL_RUN_STATE_H
