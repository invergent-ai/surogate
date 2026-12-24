// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//

#ifndef SUROGATE_SRC_MODULES_LORA_LORA_GRADS_MANAGER_H
#define SUROGATE_SRC_MODULES_LORA_LORA_GRADS_MANAGER_H

#include <memory>
#include <string>
#include <vector>

#include "lora_types.h"
#include "runtime/dsl/dsl_runtime_config.h"
#include "utilities/tensor.h"
#include "utilities/dtype.h"

class TensorAllocator;
class NCCLCommunicator;

namespace dsl {
class HookRegistry;
}  // namespace dsl

namespace modules {

struct ModelConfig;  // Forward declaration for per-layer block type awareness

/**
 * @brief Modular LoRA gradients manager
 *
 * Manages gradient storage for LoRA adapter training.
 */
class ModularLoRAGradsManager {
public:
    struct Config {
        int num_layers;
        int hidden_size;
        int intermediate_size;
        int num_query_heads;
        int num_kv_heads;
        int head_size;
        ModularLoRAConfig lora_config;
        ETensorDType grad_dtype;
        int shard_idx = 0;
        int num_shards = 1;
        bool is_moe = false;  ///< True for MoE models

        // MoE-specific configuration (only used when is_moe = true)
        int num_experts = 0;            ///< Number of experts per layer (global)
        int moe_intermediate_size = 0;  ///< Per-expert intermediate size (0 = use intermediate_size)
        bool train_router = false;      ///< Train MoE router gate during LoRA fine-tuning
        // Expert Parallelism: grouped expert-LoRA holds only this rank's expert
        // shard. 0 -> num_experts (no EP). Router LoRA stays global-sized.
        int num_grouped_experts = 0;    ///< Local experts for grouped LoRA buffers
        int grouped_expert_base = 0;    ///< Global id of this rank's first expert

        const ModelConfig* model_config = nullptr;  ///< Per-layer block type (hybrid models)

        /// Per-layer attention dims for hybrid models. Must mirror the weights
        /// manager so gradient buffers line up with the LoRA weights.
        std::vector<dsl::BlockTypeDims> per_layer_dims;
        std::vector<LoRAAttentionShapes> attention_shapes;
        /// Per-layer linear-attention (GatedDeltaNet) projection geometry from the DSL
        /// declarations (kLinearAttentionLoRANames order); zero shapes = no adapter.
        std::vector<LoRALinearShapes> linear_shapes;

        /// Per-layer MLP structure — must mirror the weights manager (see
        /// ModularLoRAWeightsManager::Config).
        std::vector<std::uint8_t> layer_has_dense_mlp;
        std::vector<std::uint8_t> layer_has_moe;

        /// Mirrors ModularLoRAWeightsManager::Config::shared_gate_target.
        bool shared_gate_target = false;

        /// dispatch-PP stage-local LoRA: gradient buffers for layer l only where layer_local[l] (mirrors the
        /// weights manager). Empty = every layer.
        std::vector<std::uint8_t> layer_local;

        /// Per-layer routed-expert input / output widths: mirror ModularLoRAWeightsManager::Config (a latent MoE's
        /// latent width). Empty or 0 = hidden_size.
        std::vector<int> expert_in_width;
        std::vector<int> expert_out_width;

        [[nodiscard]] int effective_moe_intermediate() const {
            return moe_intermediate_size > 0 ? moe_intermediate_size : intermediate_size;
        }

        [[nodiscard]] int effective_grouped_experts() const {
            return num_grouped_experts > 0 ? num_grouped_experts : num_experts;
        }

        [[nodiscard]] int expert_in(int layer) const {
            return (layer >= 0 && static_cast<std::size_t>(layer) < expert_in_width.size() &&
                    expert_in_width[static_cast<std::size_t>(layer)] > 0)
                       ? expert_in_width[static_cast<std::size_t>(layer)]
                       : hidden_size;
        }

        [[nodiscard]] int expert_out(int layer) const {
            return (layer >= 0 && static_cast<std::size_t>(layer) < expert_out_width.size() &&
                    expert_out_width[static_cast<std::size_t>(layer)] > 0)
                       ? expert_out_width[static_cast<std::size_t>(layer)]
                       : hidden_size;
        }
    };

    ModularLoRAGradsManager(const Config& config, const std::shared_ptr<TensorAllocator>& allocator);
    ~ModularLoRAGradsManager();

    /**
     * @brief Start a micro-step (for gradient accumulation)
     */
    void start_micro_step(cudaStream_t stream, int micro_step, int total_steps);

    /**
     * @brief Clear all full LoRA gradient buffers.
     */
    void zero_all(cudaStream_t stream);

    /**
     * @brief End a micro-step
     */
    void end_micro_step(cudaStream_t stream, NCCLCommunicator& comm);

    /**
     * @brief Get full gradients for backward pass
     */
    LoRABlockWeights<Tensor>&
    get_block_full(int layer_idx, cudaStream_t stream, NCCLCommunicator& comm, bool& accumulate);

    /**
     * @brief Direct access to a block's full gradient tensors (no stream/comm, no
     * accumulate bookkeeping). Used by the dispatch-PP step, which collects/writes
     * gradients by hand on a single GPU.
     */
    LoRABlockWeights<Tensor>& block_full(int layer_idx) { return mFullGrads.blocks[layer_idx]; }

    /**
     * @brief Get sharded gradients for optimizer
     */
    LoRABlockWeights<TensorShard>& get_block_shard(int layer_idx, cudaStream_t stream);

    /**
     * @brief Notify gradient computation complete for a block
     */
    void notify_block(int layer_idx, cudaStream_t stream, NCCLCommunicator& comm);
    void set_schema_hook_registry(const dsl::HookRegistry* registry, std::vector<std::string> schema_ids_by_layer);
    void reduce_layer_gradients(int layer_idx, cudaStream_t stream, NCCLCommunicator& comm);

    /// The two contiguous gradient arenas every full LoRA gradient tensor views (dense targets, expert targets); an
    /// empty Tensor when there is none. Cross-pipeline data parallelism sums them in place.
    [[nodiscard]] Tensor& dense_arena() { return mDenseArena; }
    [[nodiscard]] Tensor& expert_arena() { return mExpertArena; }
    /// A digest of what the arenas hold: every carved tensor's layer, target, A / B side, shape, dtype and offset, in
    /// carving order, plus the LoRA configuration that shapes an update (rank, expert rank, alpha, RSLoRA, dropout,
    /// master and gradient dtypes). Equal sizes with a different digest mean the arenas hold different parameters at
    /// the same offsets.
    [[nodiscard]] std::uint64_t layout_digest() const { return mLayoutDigest; }

    [[nodiscard]] bool is_first_micro_step() const {
        return mIsFirstMicroStep;
    }
    [[nodiscard]] bool is_last_micro_step() const {
        return mIsLastMicroStep;
    }

private:
    Config mConfig;
    std::shared_ptr<TensorAllocator> mAllocator;

    // Full gradients (for backward computation)
    LoRAWeightsSet<Tensor> mFullGrads;

    // Sharded gradients (after all-reduce, for optimizer)
    LoRAWeightsSet<TensorShard> mShardedGrads;

    bool mIsFirstMicroStep = true;
    bool mIsLastMicroStep = false;
    const dsl::HookRegistry* mSchemaHookRegistry = nullptr;
    std::vector<std::string> mHookSchemaIdsByLayer;
    bool mSchemaHookDispatchEnabled = false;

    // Every LoRA gradient tensor is a view into one of two contiguous arenas,
    // so zeroing is one fill and the data-parallel reduction is one collective
    // per communicator instead of one per adapter tensor: expert-LoRA grads
    // average over the DP group under EP, everything else over the world.
    // Layout is layer-major, so a per-layer sub-range is contiguous as well.
    Tensor mDenseArena{};
    Tensor mExpertArena{};
    std::uint64_t mLayoutDigest = 0;

    void allocate_gradients();
    void carve_gradient_arenas();
    void reduce_gradients(cudaStream_t stream, NCCLCommunicator& comm);
    int dispatch_schema_layer_hooks(int layer_idx, cudaStream_t stream, void* payload = nullptr);
};

}  // namespace modules

#endif  // SUROGATE_SRC_MODULES_LORA_LORA_GRADS_MANAGER_H
