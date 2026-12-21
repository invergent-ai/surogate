// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//

#ifndef SUROGATE_SRC_MODULES_LORA_LORA_WEIGHTS_MANAGER_H
#define SUROGATE_SRC_MODULES_LORA_LORA_WEIGHTS_MANAGER_H

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <functional>

#include "lora_types.h"
#include "runtime/dsl/dsl_runtime_config.h"
#include "utilities/tensor.h"
#include "utilities/tensor_container.h"
#include "utilities/dtype.h"

class TensorAllocator;
class NCCLCommunicator;

namespace modules {

struct ModelConfig;  // Forward declaration for per-layer block type awareness

/// A layer's adapter module paths when a model exports its adapters under its release's own module names (NemoChonk:
/// `layers.<m>.attention.wqkv`, ...), so a serving engine maps them 1:1. An empty path keeps that adapter's PEFT name
/// (`<tensor_prefix>.<L>.self_attn.q_proj`, ...). Tensor names are `<path>.lora_A.weight` / `<path>.lora_B.weight`.
struct LoRAModuleNames {
    std::array<std::string, 4> attention;  ///< q, k, v, o
    std::array<std::string, 5> linear;     ///< kLinearAttentionLoRANames order: in_proj_qkv, z, a, b, out_proj
    std::string mlp_up;
    std::string mlp_down;
    std::string shared_up;
    std::string shared_down;
    std::string experts;      ///< routed experts' prefix; expert e's adapters are <experts>.<e>.<expert_up|expert_down>
    std::string expert_up;    ///< leaf name of the grouped up adapter (empty: PEFT `up_proj` under the PEFT prefix)
    std::string expert_down;  ///< leaf name of the grouped down adapter (empty: PEFT `down_proj` under the PEFT prefix)
};

/**
 * @brief Modular LoRA weights manager
 *
 * Manages LoRA adapter weights for all layers, supporting:
 * - Sharded storage for multi-GPU
 * - Random initialization (Kaiming for A, zeros for B)
 * - Import/export from safetensors
 */
class ModularLoRAWeightsManager : public ITensorContainer {
public:
    struct Config {
        int num_layers;
        int hidden_size;
        int intermediate_size;
        int num_query_heads;
        int num_kv_heads;
        int head_size;
        ModularLoRAConfig lora_config;
        ETensorDType work_dtype = ETensorDType::BF16;  // compute dtype (typically base model dtype)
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

        /// Per-layer attention dims for hybrid models (Gemma4-like sliding/full mix).
        /// Empty for homogeneous models; when populated, Q/K/V/O LoRA weights at
        /// layer ``i`` are sized from ``per_layer_dims[i]`` instead of the global
        /// num_query_heads/num_kv_heads/head_size. Allocating with the global
        /// (smaller) dims when a full-attention layer needs the larger ones lets
        /// apply_lora_contribution read past the end of lora_B (→ NaN/garbage).
        std::vector<dsl::BlockTypeDims> per_layer_dims;
        std::vector<LoRAAttentionShapes> attention_shapes;
        /// Per-layer linear-attention (GatedDeltaNet) projection geometry from the DSL
        /// declarations (kLinearAttentionLoRANames order); zero shapes = no adapter.
        std::vector<LoRALinearShapes> linear_shapes;
        std::string tensor_prefix = "base_model.model.model.layers";
        std::vector<std::array<std::string, 4>> attention_names;

        /// Per-layer MLP structure from the DSL graph (hybrid dense/sparse-MLP
        /// models like Laguna: layer 0 dense SwiGLU, remaining layers MoE).
        /// Empty = unknown; fall back to block-type heuristics. When populated,
        /// these override the block-type-derived layer_is_moe /
        /// layer_is_dense_mlp classification per layer.
        std::vector<std::uint8_t> layer_has_dense_mlp;
        std::vector<std::uint8_t> layer_has_moe;

        /// The model's shared expert declares a gate_proj LoRA target (`shared_gate`: a gated shared expert). Only then
        /// does gate_proj adapt the shared expert's gate; an ungated shared expert has none to adapt.
        bool shared_gate_target = false;

        /// dispatch-PP stage-local LoRA: this rank allocates layer l's adapters only where layer_local[l], the
        /// layers of the stages its GPU runs. Empty = every layer (replicated).
        std::vector<std::uint8_t> layer_local;

        /// Per-layer width the routed experts read (up / gate_up input, expert_in_width) and write (down output,
        /// expert_out_width), from the layer's expert weights [E, out, in]. The hidden size except in a latent MoE
        /// (NemoChonk: 768 against a hidden of 3072). Empty or 0 = hidden_size.
        std::vector<int> expert_in_width;
        std::vector<int> expert_out_width;

        /// Per-layer export module paths replacing the PEFT layout (a model that names its adapters after its
        /// release, NemoChonk). Empty = the PEFT layout for every layer.
        std::vector<LoRAModuleNames> module_names;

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

    ModularLoRAWeightsManager(const Config& config, TensorAllocator& allocator);
    ~ModularLoRAWeightsManager() = default;

    /**
     * @brief Initialize LoRA weights randomly
     *
     * A matrices: Kaiming uniform initialization
     * B matrices: Zeros (so initial output is zero)
     */
    void random_init(int seed, NCCLCommunicator& comm);

    /**
     * @brief Import LoRA adapter from safetensors file
     */
    void import_from_file(const std::string& file_name, NCCLCommunicator& comm);

    /**
     * @brief Export LoRA adapter to safetensors file
     *
     * dtype: the dtype the tensors are written in. Unset keeps the master dtype (checkpoints resume from it);
     * BF16 rounds FP32 masters to nearest-even, the copy a BF16 serving engine loads.
     */
    void export_to_file(const std::string& file_name,
                        NCCLCommunicator& comm,
                        std::optional<ETensorDType> dtype = std::nullopt) const;

    /// True when grouped expert-LoRA holds only an EP-local shard of the experts
    /// (num_grouped_experts < num_experts and grouped buffers exist).
    [[nodiscard]] bool has_ep_local_grouped() const;

    /// dispatch-PP stage-local adapters: this rank holds only its own stages' layers (Config::layer_local).
    [[nodiscard]] bool stage_local() const {
        return !mConfig.layer_local.empty();
    }
    [[nodiscard]] bool layer_is_local(int layer) const {
        return mConfig.layer_local.empty() ||
               (layer >= 0 && static_cast<std::size_t>(layer) < mConfig.layer_local.size() &&
                mConfig.layer_local[static_cast<std::size_t>(layer)] != 0);
    }

    /**
     * @brief Get block weights for forward/backward pass
     *
     * Syncs master → work weights. Redundant calls within the same sync
     * generation (see advance_sync_generation) are skipped automatically.
     */
    LoRABlockWeights<Tensor>& get_block(int layer_idx, cudaStream_t stream);

    /**
     * @brief Get master block weights for optimizer
     */
    LoRABlockWeights<TensorShard>& get_master_block(int layer_idx, cudaStream_t stream);

    /**
     * @brief Advance the sync generation counter.
     *
     * Call once per training step (after the optimizer updates master weights)
     * so that the next get_block() call per layer will re-sync.
     */
    void advance_sync_generation() {
        ++mSyncGeneration;
    }

    /**
     * @brief Get LoRA scaling factor
     */
    [[nodiscard]] float scaling() const {
        return mConfig.lora_config.scaling();
    }

    /// The last import_from_file found no shared-expert gate_proj adapter (an adapter exported before it existed) and
    /// started that adapter fresh.
    [[nodiscard]] bool shared_gate_filled() const { return mSharedGateFilled; }

    /// LoRA scaling factor of the routed-expert adapters (alpha over the routed-expert rank).
    [[nodiscard]] float expert_scaling() const {
        return mConfig.lora_config.expert_scaling();
    }

    /**
     * @brief Check if LoRA is enabled
     */
    [[nodiscard]] bool enabled() const {
        return mConfig.lora_config.enabled();
    }

    /**
     * @brief Get the LoRA configuration
     */
    [[nodiscard]] const ModularLoRAConfig& lora_config() const {
        return mConfig.lora_config;
    }

    /**
     * @brief Check if router training is enabled
     */
    [[nodiscard]] bool train_router() const {
        return mConfig.train_router;
    }

    /// Per-layer linear-attention (GatedDeltaNet) LoRA geometry (empty shapes: no adapter).
    [[nodiscard]] const std::vector<LoRALinearShapes>& linear_shapes() const {
        return mConfig.linear_shapes;
    }

    /**
     * @brief Get number of trainable parameters
     */
    [[nodiscard]] std::size_t num_parameters() const;

    /// Total bytes of LoRA adapter storage (master + work, over every
    /// layer / projection / MoE expert). `GraphExecutor::compile_graphs`
    /// reads this to extend `mPhaseArenas.persistent_bytes` before
    /// allocating the arena. Zero when LoRA is disabled.
    [[nodiscard]] std::size_t total_persistent_bytes() const;

    /// Route LoRA adapter storage through a slab of the Persistent arena.
    /// For each allocated master and work tensor, `cudaMemcpyAsync` the
    /// current bytes into the slab at a bump offset, `mAllocator->free`
    /// the original buffer, and rebind `.Data` to the slab offset. Must
    /// be called after `allocate_phase_arenas` AND after the base-weight
    /// and DslWeightManager rebinds (so earlier slots are already backing
    /// their owners). `arena_base` is expected to be the offset
    /// immediately past those regions; `max_bytes` is the capacity
    /// reserved for LoRA (matches `total_persistent_bytes()`). Returns
    /// actual bytes consumed (<= max_bytes).
    std::size_t rebind_to_persistent_arena(std::byte* arena_base, std::size_t max_bytes, cudaStream_t stream);

    /// Free, before the Persistent arena is allocated, every adapter tensor
    /// rebind_to_persistent_arena() will move into its `max_bytes` slab, while none has been
    /// written yet (the first compile runs before random_init or an adapter import). The rebind
    /// then binds them in place instead of copying uninitialised bytes, so the peak holds the
    /// adapters once. Returns the bytes released.
    std::size_t release_storage_for_persistent_arena(std::size_t max_bytes);
    /// Re-allocate what release_storage_for_persistent_arena() freed (the arena allocation failed).
    void restore_released_storage();

    // ITensorContainer interface
    void iterate_tensors(const std::function<void(std::string, const TensorShard&)>& callback) override;

    /// The PEFT module path layer `layer`'s adapters are exported under, and the names of its
    /// attention projections (q, k, v, o). Anything else that names these tensors -- the trainer's
    /// get_lora_weights / get_lora_gradients -- takes them from here so it agrees with the export.
    [[nodiscard]] std::string layer_prefix(int layer) const;
    [[nodiscard]] std::array<std::string, 4> attention_names(int layer) const;
    /// The model's own module paths for layer `layer` (Config::module_names), or nullptr: the PEFT layout.
    [[nodiscard]] const LoRAModuleNames* module_names(int layer) const {
        return (layer >= 0 && static_cast<std::size_t>(layer) < mConfig.module_names.size())
                   ? &mConfig.module_names[static_cast<std::size_t>(layer)]
                   : nullptr;
    }

private:
    Config mConfig;
    TensorAllocator* mAllocator;
    bool mSharedGateFilled = false;

    // EP export staging: grouped adapters all-gathered across ranks and staged
    // into HOST buffers (device temps are per-layer and freed immediately).
    // Keyed "layer:proj:A|B"; non-empty only inside export_to_file.
    mutable std::unordered_map<std::string, Tensor> mExportGathered;
    mutable std::vector<std::unique_ptr<std::byte[]>> mExportHostBuffers;

    void gather_grouped_for_export(NCCLCommunicator& comm) const;
    void release_export_gathered() const;

    // Stage-local export staging: host copies of every rank's adapter tensors under their export names, set
    // on rank 0 only while it writes the file (iterate_tensors then yields exactly these).
    struct StagedTensor {
        std::string name;
        Tensor host;  ///< Device -1, Data into `bytes`
        std::unique_ptr<std::byte[]> bytes;
    };
    mutable std::vector<StagedTensor> mExportStaged;

    /// A host copy of `t` under `name`, an FP32 tensor rounded to BF16 when dtype asks for it.
    static StagedTensor stage_tensor(std::string name, const TensorShard& t, std::optional<ETensorDType> dtype);
    /// Writes the staged tensors (rank 0 only), then drops them.
    void write_staged(const std::string& file_name, std::vector<StagedTensor> staged) const;
    void export_stage_local(const std::string& file_name,
                            NCCLCommunicator& comm,
                            std::optional<ETensorDType> dtype) const;

    // Master weights (sharded for multi-GPU)
    LoRAWeightsSet<TensorShard> mMaster;

    // Working weights (full precision for compute)
    LoRAWeightsSet<Tensor> mWork;

    // Sync deduplication: skip redundant master→work copies within a training step.
    // Generation starts at 1 so the default-initialized per-block gen (0) triggers
    // the first sync.
    std::uint64_t mSyncGeneration = 1;
    std::vector<std::uint64_t> mBlockSyncGen;  // Per-block last-synced generation

    /// An adapter tensor released for the Persistent arena, and its slot in the slab.
    struct ArenaPending {
        Tensor* tensor = nullptr;
        std::size_t offset = 0;
    };
    std::vector<ArenaPending> mArenaPending;  ///< In slab order
    bool mContentsValid = false;              ///< Adapters were written: from now on a rebind must copy

    void allocate_layer_weights(LoRALayerWeights<TensorShard>& shard,
                                LoRALayerWeights<Tensor>& work,
                                int in_features,
                                int out_features,
                                const std::string& name,
                                int rank = 0);  ///< 0 = the config's rank
    void allocate_block_weights(int layer_idx);
    void allocate_grouped_moe_weights(LoRAGroupedExpertWeights<TensorShard>& master_moe,
                                      LoRAGroupedExpertWeights<Tensor>& work_moe,
                                      int layer_idx);
    void allocate_expert_weights(LoRAExpertWeights<TensorShard>& master_expert,
                                 LoRAExpertWeights<Tensor>& work_expert,
                                 int layer_idx,
                                 int expert_idx);
};

}  // namespace modules

#endif  // SUROGATE_SRC_MODULES_LORA_LORA_WEIGHTS_MANAGER_H
