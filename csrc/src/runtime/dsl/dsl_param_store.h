// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// DSL parameter store - manages model parameters defined by DSL IR.

#ifndef SUROGATE_SRC_DSL_DSL_PARAM_STORE_H
#define SUROGATE_SRC_DSL_DSL_PARAM_STORE_H

#include <functional>
#include <memory>
#include <string>
#include <optional>
#include <unordered_map>
#include <vector>

#include <unordered_set>

#include <cuda_runtime.h>

#include "runtime/core/qlora_provider.h"
#include "utilities/allocator.h"
#include "utilities/tensor_container.h"

namespace dsl {

struct Module;
struct Graph;
struct CompiledGraph;
struct PhaseArenas;
class DslWeightManager;
}  // namespace dsl

struct RuntimeOptions;
struct PretrainedConfig;
namespace modules {
struct ModularLoRAConfig;
}  // namespace modules

namespace dsl {

// Stores model parameters defined by the DSL IR.
class DslParamStore final : public ITensorContainer {
public:
    struct Entry {
        Tensor tensor;
        bool trainable = true;
        bool external = false;                   ///< Provided by QLoRA weight provider (no local storage)
        bool managed_by_weight_manager = false;  ///< Provided by DslWeightManager (no local storage)
        bool storage_alias = false;              ///< Frozen tied output reads the embedding allocation
        bool arena_pending = false;  ///< Storage released ahead of the persistent arena; bound there, not copied
    };

    DslParamStore(const Module& module,
                  const Graph& graph,
                  const RuntimeOptions& options,
                  const PretrainedConfig& config,
                  const std::shared_ptr<TensorAllocator>& allocator,
                  const modules::ModularLoRAConfig* lora_config = nullptr,
                  const std::unordered_set<std::string>* external_params = nullptr,
                  bool use_weight_manager = false);

    Tensor& get(const std::string& name);
    const Tensor& get(const std::string& name) const;
    /// Device bytes of the parameters the store holds itself (not provider- or weight-manager-backed):
    /// {block parameters ("blocks[N]..."), the rest}.
    [[nodiscard]] std::pair<std::size_t, std::size_t> local_device_bytes() const;
    bool has(const std::string& name) const;
    bool is_trainable(const std::string& name) const;
    bool is_external(const std::string& name) const;
    bool is_storage_alias(const std::string& name) const { return mParams.at(name).storage_alias; }
    /// True when the weight's GPU buffer is refilled between uses (streamed /
    /// gathered-on-demand weights). See DslWeightManager::work_is_transient.
    bool work_is_transient(const std::string& name) const;
    /// The (possibly host-pinned) master tensor for a weight-manager-managed
    /// param, or nullptr when the param has no weight-manager master. Used by
    /// LLEP under cpu_training to fetch foreign expert rows from the shared
    /// global pinned masters.
    Tensor* master_tensor(const std::string& name) const;
    /// Return a template tensor (shape + dtype) without forcing provider resolution.
    const Tensor& template_tensor(const std::string& name) const;

    /// Wire an external QLoRA weight provider (optional).
    void set_qlora_provider(QLoRAWeightProvider* provider) {
        mQLoRAProvider = provider;
    }
    /// Access the QLoRA provider (if any).
    [[nodiscard]] QLoRAWeightProvider* qlora_provider() const {
        return mQLoRAProvider;
    }
    /// Wire a DslWeightManager (optional).
    void set_weight_manager(DslWeightManager* manager) {
        mWeightManager = manager;
    }
    /// Set default stream for provider-backed resolution.
    void set_default_stream(cudaStream_t stream) {
        mDefaultStream = stream;
    }

    const std::vector<std::string>& param_names() const {
        return mParamOrder;
    }

    /// Route locally-allocated parameter storage through the Persistent
    /// arena. For each mParams entry whose tid has `RegionKind::Persistent`
    /// with a baked offset, copies the tensor's bytes to
    /// `arenas.persistent_ptr + meta.offset`, frees the original per-weight
    /// allocation, and rebinds `entry.tensor.Data` to the arena offset.
    /// External (QLoRA) and weight-manager-managed entries are skipped —
    /// their rebinds live on `QLoRAWeightProvider` / `DslWeightManager` /
    /// `ModularLoRAWeightsManager` respectively. Must be called after
    /// arenas are allocated and parameter tensors contain their final
    /// values (i.e., after `import_weights`).
    void rebind_to_persistent_arena(const CompiledGraph& graph, const PhaseArenas& arenas, cudaStream_t stream);

    /// Bytes actually needed in the Persistent arena given the set of
    /// locally-allocated (non-external, non-weight-manager-managed) params
    /// in this store. Computed as max(offset + bytes) across those params'
    /// tids in `graph`. Zero if no rebindable param exists. Used by
    /// `GraphExecutor::compile_graphs` to clamp the Persistent arena size
    /// — `compute_arena_sizes` bases its estimate on every ForwardParam
    /// tid in the graph, but QLoRA-external and weight-manager-managed
    /// params should not consume arena bytes (their storage is elsewhere).
    std::size_t rebindable_persistent_bytes(const CompiledGraph& graph) const;

    /// Free, before the persistent arena is allocated, the storage of every parameter
    /// rebind_to_persistent_arena() will move into it, while no weights have been written yet
    /// (the first compile runs before import_weights). The rebind then binds those parameters
    /// in place instead of copying uninitialised bytes. Without this the peak holds the base
    /// weights twice, the per-tensor allocations plus the arena: a bf16 model over ~45 GB could
    /// not train on a 96 GB card. Returns the bytes released.
    std::size_t release_storage_for_persistent_arena(const CompiledGraph& graph, std::size_t arena_bytes);
    /// Re-allocate what release_storage_for_persistent_arena() freed (the arena allocation failed).
    void restore_released_storage();
    /// Parameter contents were written: from now on a rebind must copy them (the weight
    /// manager's too, when it holds the parameters).
    void mark_contents_valid();

    void iterate_tensors(const std::function<void(std::string, const TensorShard&)>& callback) override;

private:
    /// The arena offset `name` is rebound to, or nothing when it stays in its own storage.
    std::optional<std::size_t> persistent_arena_offset(const CompiledGraph& graph,
                                                       const std::string& name,
                                                       const Entry& entry,
                                                       std::size_t arena_bytes) const;

    bool mContentsValid = false;
    std::shared_ptr<TensorAllocator> mAllocator;
    std::unordered_map<std::string, Entry> mParams;
    std::vector<std::string> mParamOrder;
    std::unordered_set<std::string> mExternalParams;
    QLoRAWeightProvider* mQLoRAProvider = nullptr;
    DslWeightManager* mWeightManager = nullptr;
    cudaStream_t mDefaultStream = cudaStreamDefault;
    bool mUsesWeightManager = false;
};

}  // namespace dsl

#endif  // SUROGATE_SRC_DSL_DSL_PARAM_STORE_H
