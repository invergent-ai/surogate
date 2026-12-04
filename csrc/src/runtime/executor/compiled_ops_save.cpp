// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// CompiledExecutor: tensor save / persistence methods.

#include "runtime/executor/compiled_ops.h"
#include "runtime/dsl/tensor_slot_dispatch.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/core.h>

#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/dsl/dsl_runtime.h"
#include "runtime/dsl/dsl_weight_manager.h"
#include "runtime/dsl/tensor_role.h"
#include "runtime/executor/graph_executor_helpers.h"
#include "runtime/executor/graph_executor_utils.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/core/backward_hooks.h"
#include "runtime/core/forward_hooks.h"
#include "runtime/core/fp8_scaling_config.h"
#include "runtime/lora/lora_config.h"
#include "runtime/lora/lora_weights_manager.h"
#include "runtime/core/matmul_context.h"
#include "runtime/core/model_config.h"
#include "runtime/moe/moe_types.h"
#include "recipes/recipe.h"
#include "runtime/training/runtime_options.h"
#include "utilities/comm.h"
#include "utilities/dtype.h"

namespace dsl {

namespace {

// Per-block MoE slots (router_logits, routing_weights, permuted_input,
// expert_*, moe_out, ...) have dedicated TensorSlot enum values. The
// name-based tail covers MoE side-channels deliberately NOT modelled as
// per-block slots: `moe_expert_offsets` / `moe_gather_indices` (global
// scratch) and `ep_*` (expert-parallel internal comms). To add a new MoE
// tensor, extend the TensorSlot enum or update the tail list here.
// Slot-registry predicates shared by prepare_saved_buffers_for_capture and
// save_tensors. Both need to know whether a tensor's declared slot is
// `Shared` (memory hint) or `Mapped` (no backing buffer in the registry,
// so saves must be copied). Collapsed into free functions here because
// both call sites had byte-identical lambdas.
std::optional<bool> is_shared_slot(const TensorSlotRegistry* registry, const std::string& name) {
    if (!registry) return std::nullopt;
    int layer_idx = -1;
    std::string base_field;
    resolve_block_slot(name, &layer_idx, nullptr, &base_field);
    if (layer_idx >= 0) {
        if (auto entry = registry->lookup(base_field)) {
            return entry->memory_hint == ActivationMemoryHint::Shared;
        }
        return std::nullopt;
    }
    if (auto entry = registry->lookup(strip_ssa_suffix(name))) {
        return entry->memory_hint == ActivationMemoryHint::Shared;
    }
    return std::nullopt;
}

std::optional<bool> is_mapped_slot(const TensorSlotRegistry* registry, const std::string& name) {
    if (!registry) return std::nullopt;
    int layer_idx = -1;
    std::string base_field;
    resolve_block_slot(name, &layer_idx, nullptr, &base_field);
    if (layer_idx >= 0) {
        if (auto entry = registry->lookup(base_field)) {
            return entry->slot == TensorSlot::Mapped;
        }
        return std::nullopt;
    }
    if (auto entry = registry->lookup(strip_ssa_suffix(name))) {
        return entry->slot == TensorSlot::Mapped;
    }
    return std::nullopt;
}

std::optional<bool> moe_role_from_tensor_id(const CompiledGraph* graph, int tid) {
    if (!graph) return std::nullopt;
    if (const TensorRole* role = graph->role_for_tensor_id(tid)) {
        return role->is_moe_owned();
    }
    return std::nullopt;
}

bool is_moe_tensor_name(const std::string& n, const char* context = "compiled_ops_save::is_moe_tensor_name") {
    (void)context;
    return tensor_role_is_moe_name(n);
}

bool classify_moe_tensor(const CompiledGraph* graph, int tid, const std::string& name, const char* context) {
    (void)context;
    return moe_role_from_tensor_id(graph, tid).value_or(tensor_role_is_moe_name(name));
}

std::optional<bool> rope_role_from_name(const CompiledGraph* graph, const std::string& name) {
    if (!graph) return std::nullopt;
    if (const TensorRole* role = graph->role_for_name(name)) {
        return role->is_rope_freq();
    }
    return std::nullopt;
}

bool is_rope_freq_name(const CompiledGraph* graph, const std::string& name, const char* context) {
    (void)context;
    return rope_role_from_name(graph, name).value_or(tensor_role_is_rope_name(name));
}

}  // namespace

// Historical note: `strip_autodiff_accum_suffix` and
// `should_alias_autodiff_accum_name` lived here. Both were name-based
// heuristics that attempted to detect autodiff accumulator variants
// (`d_foo_from_N` / `d_foo_accum_N`) by string-matching and then alias them
// to the base `d_foo` slot. The heuristic misclassified intermediate
// gradients as parameter grads — exactly the bug class we retired — so both
// helpers have been deleted. `ensure_output_tensor` now consults
// `TensorMeta::kind == AccumTemp` directly; the classifier is authoritative
// and accumulators always get their own buffer.

void CompiledExecutor::save_moe_layer_tensors(int layer_idx) {
    // Copy MoE tensors from this layer to persistent storage before stack restore.
    // This allows stack memory to be reclaimed while preserving tensors for backward.
    if (mCapturing) {
        return;
    }
    if (mConfig.NumExperts == 0) {
        return;
    }

    if (!mCurrentGraph) return;

    // Build layer prefix pattern (e.g., "blocks[5]." or "layer5.")
    // Check the first block tensor name to determine naming convention
    std::string layer_prefix;
    for (const auto& [n, _] : mCurrentGraph->tensor_name_to_id) {
        if (n.rfind("layer", 0) == 0 && n.size() > 5 && std::isdigit(n[5])) {
            layer_prefix = "layer" + std::to_string(layer_idx) + ".";
            break;
        }
        if (n.rfind("blocks[", 0) == 0) {
            layer_prefix = "blocks[" + std::to_string(layer_idx) + "].";
            break;
        }
    }
    if (layer_prefix.empty()) {
        layer_prefix = "blocks[" + std::to_string(layer_idx) + "].";
    }

    // Iterate through compile-time tensor name map looking for MoE tensors from this layer
    for (const auto& [name, tid] : mCurrentGraph->tensor_name_to_id) {
        // Skip global MoE tensors - these are scratch space reused each layer
        // and are NOT needed for backward (backward uses mMoEExpertOffsetsGPU).
        if (name == "moe_expert_offsets" || name == "moe_gather_indices") {
            continue;
        }

        // Check if tensor belongs to this layer
        if (name.find(layer_prefix) != 0) {
            continue;
        }

        // Check if this is an MoE-related tensor that needs persistent storage.
        const bool is_moe_tensor =
            classify_moe_tensor(mCurrentGraph, tid, name, "CompiledExecutor::save_moe_layer_tensors");

        if (!is_moe_tensor) continue;
        if (tid < 0 || static_cast<std::size_t>(tid) >= mTensors.size()) continue;
        auto& tensor = mTensors[static_cast<std::size_t>(tid)];
        if (!tensor.Data) continue;

        const size_t bytes = tensor.bytes();
        if (bytes == 0) {
            continue;
        }

        // Persist into the saved-tensor cache: arena slot when available, else its free-list
        // pool, else cudaMalloc. Recycle-on-resize and the dispatch per-stage reset are
        // centralized in the cache (no scattered cudaFree).
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing =
            (cudaStreamIsCapturing(mRunState.MainStream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
        void* dst_buffer = mSavedCache.acquire(name, bytes, capturing, name.c_str(), [this](std::size_t b) {
            auto a = allocate_moe_saved(b);
            return SavedTensorCache::ArenaAlloc{a.ptr, a.arena_backed};
        });
        CUDA_CHECK(cudaMemcpyAsync(dst_buffer, tensor.Data, bytes, cudaMemcpyDeviceToDevice, mRunState.MainStream));

        // Update all authoritative tables to point at the persistent buffer.
        // If we only patch mTensors, resolve_tensor() can still pick a stale
        // stack-backed alias from mNamedTensors first.
        Tensor saved_tensor = tensor;
        saved_tensor.Data = static_cast<std::byte*>(dst_buffer);
        tensor = saved_tensor;
        mNamedTensors[name] = saved_tensor;
        if (mSaved) {
            auto saved_it = mSaved->find(name);
            if (saved_it != mSaved->end() || mSaveSet.find(name) != mSaveSet.end()) {
                (*mSaved)[name] = saved_tensor;
            }
        }
    }
}

void CompiledExecutor::prepare_saved_buffers_for_capture(const std::vector<std::string>& save_list,
                                                         const CompiledGraph* capture_graph) {
    if(std::getenv("JEV_SAVED_OFFLOAD_TRACE"))std::fprintf(stderr,"[saved-trace] preallocate_enter device=%d offload=%d capture=%d backward=%d count=%d bytes=%zu\n",mRunState.DeviceId,int(mOptions.OffloadSavedTensors),int(mCapturing),int(mInBackwardPass),mSavedCache.count(),mSavedCache.total_plain_bytes());
    struct TracePrealloc {SavedTensorCache&c;int d;~TracePrealloc(){if(std::getenv("JEV_SAVED_OFFLOAD_TRACE"))std::fprintf(stderr,"[saved-trace] preallocate_exit device=%d count=%d bytes=%zu\n",d,c.count(),c.total_plain_bytes());}} trace_prealloc{mSavedCache,mRunState.DeviceId};

    // Only needed when recompute is enabled or MoE tensors require persistence.
    if (!mSaved) {
        return;
    }

    const bool recompute_enabled = mRecomputeEnabled;
    // When forward replay is active, ALL block tensors will be regenerated
    // by replay_layer_forward during backward — no persistent buffers needed.
    const bool forward_replay_active = recompute_enabled && static_cast<bool>(mRecomputeFn);
    auto contains_ci = [](std::string_view haystack, std::string_view needle) {
        std::string h(haystack);
        std::string n(needle);
        std::transform(h.begin(), h.end(), h.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return h.find(n) != std::string::npos;
    };
    const bool is_qwen3_5_model =
        contains_ci(mConfig.ModelTypeName, "qwen3_5") || contains_ci(mConfig.ModelTypeName, "qwen3.5") ||
        contains_ci(mConfig.ArchitectureName, "qwen3_5") || contains_ci(mConfig.ArchitectureName, "qwen3.5");

    auto prefer_live_tensor = [&](const std::string& tensor_name) -> bool {
        if (!recompute_enabled || !mSlotRegistry) {
            return false;
        }
        // Forward replay: all block tensors are replayed, no persistent save needed
        if (forward_replay_active) {
            int layer_idx = -1;
            std::string field;
            if (parse_block_param(tensor_name, layer_idx, field)) {
                if (is_qwen3_5_model) {
                    const TensorSlot slot = builtin_slot_from_name(strip_ssa_suffix(field));
                    if (slot == TensorSlot::BlockLN1 || slot == TensorSlot::BlockLN1RSTD ||
                        slot == TensorSlot::BlockLN2 || slot == TensorSlot::BlockLN2RSTD) {
                        return false;
                    }
                }
                return true;
            }
        }
        const bool lora_only_mode = mRunState.is_lora_only_mode();
        int layer_idx = -1;
        std::string field;
        if (parse_block_param(tensor_name, layer_idx, field)) {
            return mSlotRegistry->will_recompute(strip_ssa_suffix(field), lora_only_mode);
        }
        return mSlotRegistry->will_recompute(strip_ssa_suffix(tensor_name), lora_only_mode);
    };

    auto should_persist = [&](const std::string& name, bool prefer_live, bool force_persist) -> bool {
        if (force_persist) {
            return true;
        }
        if (!recompute_enabled || prefer_live) {
            return false;
        }
        auto mapped = is_mapped_slot(mSlotRegistry, name);
        if (mapped.has_value() && mapped.value()) {
            return true;
        }
        auto shared = is_shared_slot(mSlotRegistry, name);
        if (shared.has_value()) {
            return shared.value();
        }
        // Unknown tensors default to non-persistent to avoid over-allocating
        // during graph-capture preallocation.
        return false;
    };

    const bool debug_save_buffers = (std::getenv("SUROGATE_DEBUG_SAVE_BUFFERS") != nullptr);
    auto ensure_buffer = [&](const std::string& name, size_t bytes) {
        if (bytes == 0) {
            return;
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing =
            (cudaStreamIsCapturing(mRunState.MainStream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
        mSavedCache.acquire(name, bytes, capturing, name.c_str(), [this](std::size_t b) {
            auto a = allocate_moe_saved(b);
            return SavedTensorCache::ArenaAlloc{a.ptr, a.arena_backed};
        });
    };

    // A `_flat` suffix on a block-level field means "view the tensor as 2D by
    // collapsing the first two dims" — this is just a reinterpretation of the
    // same storage. `flatten_2d()` applies that view when needed; we collapse
    // the field naming lookup into a single source of truth (the slot
    // registry) and keep the flat-ness as a separate boolean.
    auto flatten_2d = [&](Tensor t) -> Tensor {
        if (t.Rank >= 3) {
            return view_tensor(t, {t.Sizes[0] * t.Sizes[1], t.Sizes[2]});
        }
        return t;
    };

    auto resolve_source = [&](const std::string& name) -> std::optional<Tensor> {
        if (mCurrentGraph) {
            int tid = mCurrentGraph->find_tensor_id(name);
            if (tid >= 0 && static_cast<std::size_t>(tid) < mTensors.size() && mTensors[tid].Data) {
                return mTensors[tid];
            }
        }

        // Global / IO slots via the shared helper. `_flat` aliases aren't in
        // the static name→slot table (they have distinct 2D shapes);
        // `resolve_slot_with_flat` handles the suffix stripping centrally.
        bool name_is_flat = false;
        TensorSlot glob_slot = resolve_slot_with_flat(name, &name_is_flat);
        if (Tensor* t = global_activation_ptr(mRunState, glob_slot)) {
            return name_is_flat ? flatten_2d(*t) : *t;
        }
        // FreqCis opts out of the helper because it depends on the original
        // name (qualified or not) for multi-table models.
        if (glob_slot == TensorSlot::FreqCis) {
            return mRunState.rope_freqs(name);
        }
        // Qualified rope references (blocks[N].rope_freqs, …) still need the name.
        if (is_rope_freq_name(mCurrentGraph, name, "compiled_ops_save::resolve_source")) {
            return mRunState.rope_freqs(name);
        }

        int layer_idx = -1;
        bool is_flat = false;
        const TensorSlot slot = resolve_block_slot(name, &layer_idx, &is_flat);
        if (layer_idx < 0 || layer_idx >= static_cast<int>(mConfig.NumLayers)) {
            return std::nullopt;
        }

        // Block-scope activation (including MoE slots) via the shared helper.
        // `is_flat` applies a 2D view when the caller requested `<field>_flat`
        // on a 3D buffer. MoE slots like `moe_out` are already 2D, so
        // flatten_2d is a no-op for them (guarded by Rank >= 3).
        if (Tensor* t = block_activation_ptr(mRunState, layer_idx, slot)) {
            return is_flat ? flatten_2d(*t) : *t;
        }

        return std::nullopt;
    };

    auto infer_block_bytes = [&](const std::string& name, std::size_t& out_bytes) -> bool {
        int layer_idx = -1;
        std::string field;
        if (!parse_block_param(name, layer_idx, field)) {
            return false;
        }
        std::string base_field = strip_ssa_suffix(field);
        const long B = (mB > 0) ? mB : mRunState.B;
        const long T = (mT > 0) ? mT : mRunState.T;
        if (B <= 0 || T <= 0) {
            return false;
        }
        const long C = mConfig.HiddenSize;
        const long D = mRunState.buffer_plan().layer_intermediate(layer_idx);
        long Hq = mConfig.NumQueryHeads;
        long Hkv = mConfig.NumKeyValHeads;
        // Per-layer head counts (Laguna: 48 full / 64 sliding) — q_rstd/lse
        // buffers must follow the layer's head count, not the global config,
        // or CUDA-graph capture prep undersizes them and the capture-time
        // persist silently skips.
        const auto& rc = mRunState.runtime_config();
        if (layer_idx >= 0 && static_cast<std::size_t>(layer_idx) < rc.per_layer_dims.size()) {
            const auto& pld = rc.per_layer_dims[static_cast<std::size_t>(layer_idx)];
            if (pld.head_size > 0 && pld.attn_dim > 0 && (pld.attn_dim % pld.head_size) == 0) {
                Hq = pld.attn_dim / pld.head_size;
            }
            if (pld.head_size > 0 && pld.kv_dim > 0 && (pld.kv_dim % pld.head_size) == 0) {
                Hkv = pld.kv_dim / pld.head_size;
            }
        }
        const long QKV = mRunState.buffer_plan().layer_qkv(layer_idx);
        const long AttnDim = mRunState.buffer_plan().layer_attn_dim(layer_idx);
        const long MUp = mRunState.buffer_plan().layer_mlp_up(layer_idx);

        // `_flat` fields share the backing buffer of their 3D counterpart but
        // carry a 2D shape (B*T, innermost). Strip the suffix so the slot
        // enum dispatch covers both variants in one table.
        const bool is_flat = (base_field.size() >= 5 && base_field.compare(base_field.size() - 5, 5, "_flat") == 0);
        if (is_flat) {
            base_field = base_field.substr(0, base_field.size() - 5);
        }

        std::vector<long> shape;
        ETensorDType dtype = ETensorDType::BF16;
        if (mConfig.NumLayers > 0) {
            if (Tensor* ln1 = block_activation_ptr(mRunState, 0, TensorSlot::BlockLN1)) {
                dtype = ln1->DType;
            }
        }

        // Dispatch the per-slot shape formula. `base_field` at this point has
        // both the SSA suffix and any `_flat` suffix stripped, so a single
        // `builtin_slot_from_name()` call covers every alias.
        switch (builtin_slot_from_name(base_field)) {
            case TensorSlot::BlockLN1:
            case TensorSlot::BlockLN2:
            case TensorSlot::BlockAttOut:
            case TensorSlot::BlockMLPDown:
            case TensorSlot::BlockResidualAtt:
            case TensorSlot::BlockResidualFFN:
            case TensorSlot::BlockHOut:
                shape = is_flat ? std::vector<long>{B * T, C} : std::vector<long>{B, T, C};
                break;
            case TensorSlot::BlockMLPUp:
                shape = is_flat ? std::vector<long>{B * T, MUp} : std::vector<long>{B, T, MUp};
                break;
            case TensorSlot::BlockSwiGLU:
                shape = is_flat ? std::vector<long>{B * T, D} : std::vector<long>{B, T, D};
                break;
            case TensorSlot::BlockQKV:
            case TensorSlot::BlockQKVRoPE:
                shape = is_flat ? std::vector<long>{B * T, QKV} : std::vector<long>{B, T, QKV};
                break;
            case TensorSlot::BlockAtt:
                shape = is_flat ? std::vector<long>{B * T, AttnDim} : std::vector<long>{B, T, AttnDim};
                break;
            case TensorSlot::BlockLN1RSTD:
            case TensorSlot::BlockLN2RSTD:
                shape = {B, T};
                dtype = ETensorDType::FP32;
                break;
            case TensorSlot::BlockQRSTD:
                shape = {B, T, Hq};
                dtype = ETensorDType::FP32;
                break;
            case TensorSlot::BlockKRSTD:
                shape = {B, T, Hkv};
                dtype = ETensorDType::FP32;
                break;
            case TensorSlot::BlockLSE:
                shape = {B, Hq, T};
                dtype = ETensorDType::FP32;
                break;
            default: return false;  // unknown slot — can't infer bytes
        }

        const std::size_t nelem = shape_nelem(shape);
        out_bytes = nelem * static_cast<std::size_t>(get_dtype_size(dtype));
        return out_bytes > 0;
    };

    auto infer_graph_ref_bytes = [&](const std::string& name, std::size_t& out_bytes) -> bool {
        const CompiledGraph* graph = capture_graph ? capture_graph : mCurrentGraph;
        if (!graph) {
            return false;
        }
        auto ref_bytes = [&](const TensorRef& ref, std::size_t& bytes_out) -> bool {
            if (ref.name != name || ref.shape.empty()) {
                return false;
            }
            const std::size_t nelem = shape_nelem(ref.shape);
            if (nelem == 0) {
                return false;
            }
            bytes_out = nelem * static_cast<std::size_t>(get_dtype_size(ref.dtype));
            return bytes_out > 0;
        };
        // Prefer producer shape (outputs), then fallback to consumer refs (inputs).
        for (const auto& op : graph->ops) {
            for (const auto& ref : op.outputs) {
                if (ref_bytes(ref, out_bytes)) {
                    return true;
                }
            }
        }
        for (const auto& op : graph->ops) {
            for (const auto& ref : op.inputs) {
                if (ref_bytes(ref, out_bytes)) {
                    return true;
                }
            }
        }
        return false;
    };

    // Same predicates as save_tensors(), duplicated here because this function
    // (prepare_saved_buffers_for_capture) runs in a different context. They
    // share a slot-enum definition; names are NOT re-compared as strings.
    auto is_lora_hook_activation = [&](const std::string& tensor_name) -> bool {
        if (!mLoRAConfig) {
            return false;
        }
        const TensorSlot slot = resolve_block_slot(tensor_name);
        return slot == TensorSlot::BlockSwiGLU || slot == TensorSlot::BlockAtt;
    };
    auto is_forced_persist_global = [&](const std::string& n) -> bool {
        switch (resolve_slot_with_flat(n)) {
            case TensorSlot::LNFinal:
            case TensorSlot::LNFinalRSTD:
            case TensorSlot::FinalResidual: return true;
            default: return false;
        }
    };
    // is_moe_tensor_name hoisted to file-scope helper above.

    for (const auto& name : save_list) {
        if (mWeights.has(name)) {
            continue;
        }

        // LoRA hook activations (att, swiglu) need persistence for backward LoRA
        // gradient computation — BUT only when forward replay is NOT active.
        // When replay regenerates these tensors, no persistent buffer is needed.
        const bool force_lora_hook = !forward_replay_active && is_lora_hook_activation(name);
        const bool force_persist_name = is_forced_persist_global(name) || force_lora_hook;
        const bool is_moe_tensor = is_moe_tensor_name(name);
        const bool prefer_live = prefer_live_tensor(name);
        const bool force_persist = is_moe_tensor && mConfig.NumExperts > 0;
        const bool need_persist = should_persist(name, prefer_live, force_persist || force_persist_name);

        // Block-level tensors may be stack-backed and persisted by
        // persist_saved_layer_tensors() during execute_forward. Pre-allocate
        // buffers for those only when they can actually require persistence.
        int layer_idx = -1;
        std::string field;
        const bool is_block_tensor = parse_block_param(name, layer_idx, field);
        if (!need_persist && (!is_block_tensor || prefer_live)) {
            continue;
        }

        auto src_opt = resolve_source(name);
        // For capture safety, preallocate block save tensors even when they
        // appear non-stack-backed at prep time. Runtime dispatch may route
        // them through stack-backed storage depending on recompute/layout.
        if (src_opt.has_value() && src_opt->Data) {
            ensure_buffer(name, src_opt->bytes());
            continue;
        }
        std::size_t inferred_bytes = 0;
        if (infer_block_bytes(name, inferred_bytes)) {
            ensure_buffer(name, inferred_bytes);
            continue;
        }
        if (infer_graph_ref_bytes(name, inferred_bytes)) {
            ensure_buffer(name, inferred_bytes);
            continue;
        }
        // Infer sizes for non-block tensors. Dispatch on the slot enum so
        // every alias (including `_flat` suffixes not in the static name→slot
        // table) resolves to the same shape formula in one place.
        {
            const long B = (mB > 0) ? mB : mRunState.B;
            const long T = (mT > 0) ? mT : mRunState.T;
            const long C = mConfig.HiddenSize;
            if (B > 0 && T > 0 && C > 0) {
                TensorSlot slot = resolve_slot_with_flat(name);
                const std::size_t elem_bf16 = static_cast<std::size_t>(get_dtype_size(ETensorDType::BF16));
                std::size_t nbytes = 0;
                switch (slot) {
                    case TensorSlot::LNFinal:        // xF, ln_final (+ xF_flat / ln_final_flat via suffix strip)
                    case TensorSlot::FinalResidual:  // final_residual, residual_final
                    case TensorSlot::Encoded:        // x0, encoded
                        nbytes = static_cast<std::size_t>(B * T * C) * elem_bf16;
                        break;
                    case TensorSlot::LNFinalRSTD: nbytes = static_cast<std::size_t>(B * T) * sizeof(float); break;
                    default: break;
                }
                if (nbytes > 0) {
                    ensure_buffer(name, nbytes);
                }
            }
        }
    }

    // Some ops persist internal saved tensors with op-scoped names that are not
    // in forward.save (e.g., mamba_gated_rmsnorm saves "<op_id>.rstd"/".normed").
    // Pre-allocate those buffers before capture to avoid cudaMalloc in dispatch.
    const CompiledGraph* graph = capture_graph ? capture_graph : mCurrentGraph;
    if (graph) {
        for (const auto& op : graph->ops) {
            if (op.type != CompiledOpType::MambaGatedRMSNorm || op.op_id.empty()) {
                continue;
            }
            if (op.inputs.empty() || op.inputs[0].shape.empty()) {
                continue;
            }
            const auto& x_ref = op.inputs[0];
            const auto x_elems = shape_nelem(x_ref.shape);
            if (x_elems == 0) {
                continue;
            }

            const std::size_t normed_bytes = x_elems * static_cast<std::size_t>(get_dtype_size(x_ref.dtype));
            ensure_buffer(op.op_id + ".out_fallback", normed_bytes);
            ensure_buffer(op.op_id + ".normed", normed_bytes);

            const int groups = op.attrs.n_groups > 0 ? op.attrs.n_groups : 1;
            long rows = x_ref.shape[0];
            if (x_ref.shape.size() >= 3) {
                rows *= x_ref.shape[1];
            }
            if (rows > 0 && groups > 0) {
                const std::size_t rstd_bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups) * sizeof(float);
                ensure_buffer(op.op_id + ".rstd", rstd_bytes);
            }
        }
    }
}

void CompiledExecutor::save_tensors(const std::vector<std::string>& save_list, bool force_persist) {
    if (!mSaved) {
        return;
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    const bool in_capture = (cudaStreamIsCapturing(mRunState.MainStream, &capture_status) == cudaSuccess &&
                             capture_status != cudaStreamCaptureStatusNone);
    const bool capturing = mCapturing || in_capture;

    // Recompute is only active when explicitly enabled for this execution.
    // This gate is set by GraphExecutor after validating runtime options + plan.
    const bool recompute_enabled = mRecomputeEnabled;
    const bool forward_replay_active = recompute_enabled && static_cast<bool>(mRecomputeFn);
    // dispatch-PP forwards a contiguous op sub-range [mFwdOpLo, mFwdOpHi) per stage,
    // so tensors owned by ops OUTSIDE that range were never computed. Their entries in
    // the whole-graph save_list are legitimately absent -- the bounded backward for
    // this stage never references them -- so skip those rather than fail. A full
    // forward (the default 0 / SIZE_MAX range) keeps the hard failure to catch
    // genuinely missing activations. The out-of-range test must be PRECISE: skipping
    // an in-range-but-momentarily-not-live tensor would leave the backward reading a
    // stale buffer (non-deterministic drift), so only ops/blocks provably outside the
    // forwarded range are skipped; in-range misses still throw. Boundary residuals
    // injected for the cross-stage handoff ARE live and are saved via
    // block_activation_ptr below.
    const bool sub_range_forward =
        mCurrentGraph && (mFwdOpLo > 0 || mFwdOpHi < mCurrentGraph->ops.size());
    // A block is forwarded iff its first op falls inside [mFwdOpLo, mFwdOpHi).
    auto block_out_of_range = [&](int layer_idx) -> bool {
        if (!sub_range_forward || !mCurrentGraph || layer_idx < 0 ||
            layer_idx >= static_cast<int>(mCurrentGraph->layer_start_indices.size())) {
            return false;
        }
        const std::size_t ls = mCurrentGraph->layer_start_indices[static_cast<std::size_t>(layer_idx)];
        return ls < mFwdOpLo || ls >= mFwdOpHi;
    };
    // Op-id-keyed saves (e.g. mamba_gated_rmsnorm "<op_id>.normed"/".rstd") carry the
    // producing op's op_id as the name prefix; out-of-range if that op wasn't run.
    // The op_id is not the op's index (Qwen3.5-35B-A3B: op_id 1345 sits at index 1319),
    // so the producer is looked up. Reading the id as an index threw "cannot save tensor
    // 1345.normed" in the 2-block dispatch stage that starts between the two.
    std::unordered_map<std::string_view, std::size_t> op_index_of_id;
    auto opkeyed_out_of_range = [&](const std::string& nm) -> bool {
        if (!sub_range_forward) return false;
        const std::size_t dot = nm.find('.');
        if (dot == 0 || dot == std::string::npos) return false;
        for (std::size_t i = 0; i < dot; ++i) {
            if (nm[i] < '0' || nm[i] > '9') return false;
        }
        if (op_index_of_id.empty()) {
            for (std::size_t i = 0; i < mCurrentGraph->ops.size(); ++i) {
                op_index_of_id.emplace(mCurrentGraph->ops[i].op_id, i);
            }
        }
        const auto it = op_index_of_id.find(std::string_view(nm).substr(0, dot));
        if (it == op_index_of_id.end()) return false;  // unknown producer: keep the hard failure
        return it->second < mFwdOpLo || it->second >= mFwdOpHi;
    };
    // The save list comes from the IR, before graph fusion. A fused op can drop an intermediate
    // (moe_routing_topk_softmax drops router_probs; its backward reads router_logits), so a listed
    // name that no op of the compiled forward produces has nothing to save. Under recompute every
    // block save is metadata only and this never mattered; with recompute off it threw.
    std::unordered_set<std::string_view> forward_outputs;
    auto fused_away = [&](const std::string& nm) -> bool {
        if (!mCurrentGraph) return false;
        if (forward_outputs.empty()) {
            for (const auto& op : mCurrentGraph->ops)
                for (const auto& out : op.outputs)
                    if (!out.name.empty()) forward_outputs.insert(out.name);
        }
        return forward_outputs.find(nm) == forward_outputs.end();
    };
    auto contains_ci = [](std::string_view haystack, std::string_view needle) {
        std::string h(haystack);
        std::string n(needle);
        std::transform(h.begin(), h.end(), h.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return h.find(n) != std::string::npos;
    };
    const bool is_qwen3_5_model =
        contains_ci(mConfig.ModelTypeName, "qwen3_5") || contains_ci(mConfig.ModelTypeName, "qwen3.5") ||
        contains_ci(mConfig.ArchitectureName, "qwen3_5") || contains_ci(mConfig.ArchitectureName, "qwen3.5");

    auto prefer_live_tensor = [&](const std::string& tensor_name) -> bool {
        if (force_persist) {
            return false;
        }
        if (!recompute_enabled || !mSlotRegistry) {
            return false;
        }
        const bool lora_only_mode = mRunState.is_lora_only_mode();
        int layer_idx = -1;
        std::string field;
        if (parse_block_param(tensor_name, layer_idx, field)) {
            const std::string base_field = strip_ssa_suffix(field);
            // When forward replay is active, ALL block tensors will be regenerated
            if (forward_replay_active) {
                // Qwen3.5 replay drifts at RMSNorm boundaries if we drop the exact
                // normalized activations into metadata-only mode. Keep those tensors
                // persistent so replay consumes the saved forward values instead of
                // recomputing them. Dispatch via slot enum so aliases map to the same
                // decision in one place.
                if (is_qwen3_5_model) {
                    const TensorSlot slot = builtin_slot_from_name(base_field);
                    if (slot == TensorSlot::BlockLN1 || slot == TensorSlot::BlockLN1RSTD ||
                        slot == TensorSlot::BlockLN2 || slot == TensorSlot::BlockLN2RSTD) {
                        return false;
                    }
                }
                return true;
            }
            return mSlotRegistry->will_recompute(base_field, lora_only_mode);
        }
        return mSlotRegistry->will_recompute(strip_ssa_suffix(tensor_name), lora_only_mode);
    };

    auto should_persist = [&](const std::string& name, bool prefer_live, bool force_persist_name) -> bool {
        if (force_persist || force_persist_name) {
            return true;
        }
        if (!recompute_enabled || prefer_live) {
            return false;
        }
        auto mapped = is_mapped_slot(mSlotRegistry, name);
        if (mapped.has_value() && mapped.value()) {
            // Slot resolves to Mapped: no persistent buffer, so saved data must be copied.
            return true;
        }
        auto shared = is_shared_slot(mSlotRegistry, name);
        if (shared.has_value()) {
            return shared.value();
        }
        // Unknown tensors default to non-persistent unless explicitly forced.
        return false;
    };

    auto save_tensor_with_policy =
        [&](const std::string& name, const Tensor& src, bool prefer_live, bool force_persist_name) -> void {
        if (force_persist) {
            prefer_live = false;
            force_persist_name = true;
        }
        if (prefer_live) {
            // Save metadata only - will resolve from live buffer or recompute
            Tensor meta = src;
            meta.Data = nullptr;
            (*mSaved)[name] = meta;
            return;
        }

        const bool src_stack_backed = src.Data && mRunState.Stack.owns(src.Data);
        const bool need_persist =
            (should_persist(name, prefer_live, force_persist_name) || src_stack_backed) && src.Data != nullptr;
        if (need_persist && src.Data != nullptr) {
            const size_t bytes = src.bytes();
            const bool need_alloc = (mSavedCache.find(name) == nullptr || mSavedCache.size_of(name) < bytes);
            if (capturing && need_alloc) {
                // During CUDA graph capture we cannot allocate new buffers. Fall back to a
                // metadata-only save so backward resolves from live/recomputed tensors
                // instead of aborting capture.
                Tensor meta = src;
                meta.Data = nullptr;
                (*mSaved)[name] = meta;
                return;
            }
            void* dst_buffer = mSavedCache.acquire(name, bytes, capturing, name.c_str(), [this](std::size_t b) {
                auto a = allocate_moe_saved(b);
                return SavedTensorCache::ArenaAlloc{a.ptr, a.arena_backed};
            });
            CUDA_CHECK(cudaMemcpyAsync(dst_buffer, src.Data, bytes, cudaMemcpyDeviceToDevice, mRunState.MainStream));
            Tensor saved_tensor;
            saved_tensor.DType = src.DType;
            saved_tensor.Rank = src.Rank;
            for (int i = 0; i < src.Rank; ++i) {
                saved_tensor.Sizes[i] = src.Sizes[i];
            }
            saved_tensor.Data = static_cast<std::byte*>(dst_buffer);
            (*mSaved)[name] = saved_tensor;
            return;
        }

        // Non-recompute mode: just store reference
        (*mSaved)[name] = src;
    };

    // LoRA-hook activations (att, swiglu) are the tensors the LoRA backward
    // pass reads directly — they must survive forward→backward even when
    // recompute is enabled. Dispatch on the slot enum: any block-scope slot
    // that corresponds to a LoRA input qualifies.
    auto is_lora_hook_activation = [&](const std::string& tensor_name) -> bool {
        if (!mLoRAConfig) {
            return false;
        }
        const TensorSlot slot = resolve_block_slot(tensor_name);
        return slot == TensorSlot::BlockSwiGLU || slot == TensorSlot::BlockAtt;
    };

    // The set of globals that must always be persisted (even when recompute
    // is enabled) — the lm-head backward reads from these and can't replay
    // them. Encoded here as slot-enum dispatch; `xF_flat` is the one name
    // without a dedicated TensorSlot (it's a 2D view of LNFinal).
    auto is_forced_persist_global = [&](const std::string& n) -> bool {
        // Resolve the slot, honouring `_flat` suffix aliases that aren't in
        // the static name→slot table (they carry their own 2D shape).
        switch (resolve_slot_with_flat(n)) {
            case TensorSlot::LNFinal:  // covers xF, ln_final, xF_flat, ln_final_flat
            case TensorSlot::LNFinalRSTD:
            case TensorSlot::FinalResidual: return true;
            default: return false;
        }
    };

    for (const auto& name : save_list) {
        // A dispatch-PP stage saves its own blocks only. The other blocks' FwdStack tids are
        // pre-bound to the cyclic arena sections, so they looked live, and the MoE ones were
        // force-persisted (with recompute off: 9.3 GB of copies for 23 blocks on one 32k stage).
        if (sub_range_forward) {
            int block = -1;
            std::string field;
            if (parse_block_param(name, block, field) && block_out_of_range(block)) continue;
        }
        // LoRA hook activations (att, swiglu) need persistence for backward LoRA
        // gradient computation — BUT only when forward replay is NOT active.
        // When replay regenerates these tensors, no persistent buffer is needed.
        const bool force_lora_hook = !forward_replay_active && is_lora_hook_activation(name);
        const bool force_persist_name = is_forced_persist_global(name) || force_lora_hook;
        const bool prefer_live = prefer_live_tensor(name);
        // Skip tensors already saved directly by dispatch (e.g. mamba_gated_rmsnorm saves rstd/normed),
        // unless we are forcing a persistent copy to replace metadata-only entries.
        auto saved_it = mSaved->find(name);
        if (saved_it != mSaved->end()) {
            // Layer-end replay bookkeeping pre-seeds metadata-only entries for block tensors.
            // If this tensor should not remain metadata-only, refresh it now with live data.
            const bool needs_refresh = force_persist || force_lora_hook ||
                                       ((saved_it->second.Data == nullptr) && (force_persist_name || !prefer_live));
            if (!needs_refresh) {
                continue;
            }
            mSaved->erase(saved_it);
        }

        // First check intermediate tensors via flat vector (fast path) or mirror map
        Tensor* found_tensor = nullptr;
        if (mCurrentGraph) {
            int tid = mCurrentGraph->find_tensor_id(name);
            if (tid >= 0 && static_cast<std::size_t>(tid) < mTensors.size() && mTensors[tid].Data) {
                found_tensor = &mTensors[tid];
            }
        }
        if (found_tensor) {
            const bool force_persist = is_moe_tensor_name(name) && mConfig.NumExperts > 0;
            save_tensor_with_policy(name, *found_tensor, prefer_live, force_persist || force_persist_name);
            continue;
        }

        // Route through the shared slot-dispatch helpers — every recognized
        // name resolves via builtin_slot_from_name() → {block_activation_ptr,
        // global_activation_ptr}, with the slot enum as the single source of
        // truth. Per-name dispatch (the previous 130-line if/else ladder) lived
        // in THIS file and drifted out of sync with the other resolvers; the
        // shared helpers make every new slot a one-line change in ONE file.
        // `prefer_live` already computed at loop top.

        // Global-scope via the shared slot-dispatch helper. `_flat` aliases
        // (xF_flat, ln_final_flat, …) carry their own 2D shape in the DSL
        // layout so they're NOT added to the static name→slot table — that
        // would clobber the 2D shape with the 3D parent's shape at compile
        // time. `resolve_slot_with_flat` handles the suffix stripping.
        bool is_flat_view = false;
        TensorSlot glob_slot = resolve_slot_with_flat(name, &is_flat_view);
        if (Tensor* t = global_activation_ptr(mRunState, glob_slot)) {
            if (is_flat_view && t->Rank >= 3) {
                Tensor flat = view_tensor(*t, {t->Sizes[0] * t->Sizes[1], t->Sizes[2]});
                save_tensor_with_policy(name, flat, prefer_live, force_persist_name);
            } else {
                save_tensor_with_policy(name, *t, prefer_live, force_persist_name);
            }
            continue;
        }
        if (glob_slot == TensorSlot::FreqCis) {
            save_tensor_with_policy(name, mRunState.rope_freqs(name), prefer_live, force_persist_name);
            continue;
        }
        // Qualified rope references (blocks[N].rope_freqs, …) still need the name.
        if (is_rope_freq_name(mCurrentGraph, name, "compiled_ops_save::save_tensors")) {
            save_tensor_with_policy(name, mRunState.rope_freqs(name), prefer_live, force_persist_name);
            continue;
        }

        // Block-scope fields.
        int layer_idx = -1;
        bool is_flat = false;
        const TensorSlot slot = resolve_block_slot(name, &layer_idx, &is_flat);
        if (layer_idx >= 0) {
            if (Tensor* t = block_activation_ptr(mRunState, layer_idx, slot)) {
                if (is_flat && t->Rank >= 3) {
                    Tensor flat = view_tensor(*t, {t->Sizes[0] * t->Sizes[1], t->Sizes[2]});
                    save_tensor_with_policy(name, flat, prefer_live, force_persist_name);
                } else {
                    save_tensor_with_policy(name, *t, prefer_live, force_persist_name);
                }
                continue;
            }

            // MoE slots now have dedicated TensorSlot enum values — the
            // block_activation_ptr call above already covers them. If the
            // helper returned nullptr, the field isn't a recognized block
            // activation; fall through to the weight-store check.

            if (mWeights.has(name)) {
                (*mSaved)[name] = mWeights.get(name);
                continue;
            }
            if (block_out_of_range(layer_idx) || opkeyed_out_of_range(name)) {
                continue;  // block belongs to a stage not forwarded here
            }
            if (fused_away(name)) {
                continue;
            }
            throw std::runtime_error("CompiledExecutor: cannot save tensor " + name);
        }

        if (mWeights.has(name)) {
            (*mSaved)[name] = mWeights.get(name);
            continue;
        }
        if (opkeyed_out_of_range(name)) {
            continue;  // op-keyed save produced by an op not in this stage's range
        }
        throw std::runtime_error("CompiledExecutor: cannot save tensor " + name);
    }

    // For MoE models, keep the graph-level expert_offsets for the backward pass:
    // the original tensor is stack-allocated and gone by then. A device-to-device
    // copy in stream order into a persistent buffer, no host round trip (the
    // per-layer host copies live in mMoEHostOffsetsCache, filled by permute).
    if (mConfig.NumExperts > 0) {
        mMoEHostOffsetsFromSavedForward = true;
        Tensor* moe_offsets = nullptr;
        if (mCurrentGraph) {
            int tid = mCurrentGraph->find_tensor_id("moe_expert_offsets");
            if (tid >= 0 && static_cast<std::size_t>(tid) < mTensors.size() && mTensors[tid].Data) {
                moe_offsets = &mTensors[tid];
            }
        }
        if (moe_offsets) {
            const Tensor& src = *moe_offsets;
            const int num_elements = static_cast<int>(src.nelem());
            const std::size_t needed_bytes = static_cast<std::size_t>(num_elements) * sizeof(int);
            if (mMoEExpertOffsetsGPU == nullptr || mMoEExpertOffsetsGPUSize < needed_bytes) {
                cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(mRunState.MainStream, &capture_status) == cudaSuccess &&
                    capture_status != cudaStreamCaptureStatusNone) {
                    throw std::runtime_error("save_tensors: MoE expert offsets buffer cannot grow during capture");
                }
                if (mMoEExpertOffsetsGPU) {
                    CUDA_CHECK(cudaFree(mMoEExpertOffsetsGPU));
                }
                CUDA_CHECK(cudaMalloc(&mMoEExpertOffsetsGPU, needed_bytes));
                mMoEExpertOffsetsGPUSize = needed_bytes;
            }
            CUDA_CHECK(cudaMemcpyAsync(
                mMoEExpertOffsetsGPU, src.Data, needed_bytes, cudaMemcpyDeviceToDevice, mRunState.MainStream));
            mMoEExpertOffsetsGPUElems = num_elements;
            // Store metadata for reconstruction in backward
            mMoEExpertOffsets = src;           // Copy the tensor metadata (shape, dtype, etc.)
            mMoEExpertOffsets.Data = nullptr;  // Bound to the persistent buffer in backward
        }
    }
}

Tensor* CompiledExecutor::try_resolve_saved_live(const std::string& name, const Tensor& saved) {
    std::vector<long> shape;
    shape.reserve(static_cast<std::size_t>(saved.Rank));
    for (int i = 0; i < saved.Rank; ++i) {
        shape.push_back(saved.Sizes[i]);
    }

    auto map_view = [&](Tensor& base) -> Tensor* {
        if (!base.Data) {
            return nullptr;
        }
        if (shape.empty() || tensor_shape_matches(base, shape)) {
            return &base;
        }
        if (shape_nelem(shape) != base.nelem()) {
            return nullptr;
        }
        Tensor view = view_tensor(base, shape);
        if (mCurrentGraph) {
            int tid = mCurrentGraph->find_tensor_id(name);
            if (tid >= 0 && static_cast<std::size_t>(tid) < mTensors.size()) {
                mTensors[tid] = view;
                return &mTensors[tid];
            }
        }
        return &base;  // Can't cache view without tensor_id, return base
    };

    // Global / IO slots via the shared helper. `_flat` aliases resolve to the
    // same slot as their 3D counterpart; `map_view` already applies a shape
    // override when the saved shape is 2D, so no explicit flatten here.
    const TensorSlot glob_slot = builtin_slot_from_name(name);
    if (Tensor* t = global_activation_ptr(mRunState, glob_slot)) {
        return map_view(*t);
    }
    if (glob_slot == TensorSlot::FreqCis) {
        return map_view(mRunState.rope_freqs(name));
    }
    if (is_rope_freq_name(mCurrentGraph, name, "compiled_ops_save::resolve_tensor")) {
        return map_view(mRunState.rope_freqs(name));
    }

    int layer_idx = -1;
    std::string base_field;
    const TensorSlot slot = resolve_block_slot(name, &layer_idx, nullptr, &base_field);
    if (layer_idx >= 0) {
        if (layer_idx >= static_cast<int>(mConfig.NumLayers)) {
            return nullptr;
        }
        if (Tensor* t = block_activation_ptr(mRunState, layer_idx, slot)) {
            return map_view(*t);
        }

        // MoE slots are handled by block_activation_ptr above (via enum
        // dispatch) — no separate MoE branch needed here.

        if (base_field == "rope_freqs" || base_field == "freq_cis") {
            return map_view(mRunState.rope_freqs(name));
        }
    }

    return nullptr;
}

Tensor* CompiledExecutor::bind_from_region(int tid, const TensorRef& ref) {
    if (tid < 0 || !mCurrentGraph) return nullptr;
    if (static_cast<std::size_t>(tid) >= mTensors.size()) return nullptr;

    Tensor& cached = mTensors[static_cast<std::size_t>(tid)];
    if (cached.Data) return &cached;  // already bound by a prior op or helper

    const auto& meta = mCurrentGraph->tensor_meta[static_cast<std::size_t>(tid)];
    if (meta.offset == SIZE_MAX) return nullptr;
    if (!mPhaseArenas || !mPhaseArenas->allocated) return nullptr;

    std::byte* base = nullptr;
    switch (meta.region) {
        case dsl::RegionKind::Persistent:
            if (mPhaseArenas->persistent_ptr) {
                base = mPhaseArenas->persistent_ptr + meta.offset;
            }
            break;
        case dsl::RegionKind::PersistentActivation:
            if (mPhaseArenas->persistent_activation_ptr) {
                base = mPhaseArenas->persistent_activation_ptr + meta.offset;
            }
            break;
        case dsl::RegionKind::ModelScopePersistent:
            if (mPhaseArenas->model_scope_persistent_ptr) {
                base = mPhaseArenas->model_scope_persistent_ptr + meta.offset;
            }
            break;
        case dsl::RegionKind::Accumulator:
            if (mPhaseArenas->accumulator_ptr) {
                base = mPhaseArenas->accumulator_ptr + meta.offset;
            }
            break;
        case dsl::RegionKind::FwdStack:
            if (mPhaseArenas->fwd_stack_ptr) {
                base = mPhaseArenas->fwd_stack_ptr + meta.offset;
            }
            break;
        case dsl::RegionKind::BwdStack:
            if (mPhaseArenas->bwd_stack_ptr) {
                base = mPhaseArenas->bwd_stack_ptr + meta.offset;
            }
            break;
        case dsl::RegionKind::SaveForBwd: {
            if (!mPhaseArenas->save_for_bwd_ptr) break;
            if (meta.block_layer_idx < 0) break;
            const auto L = static_cast<std::size_t>(meta.block_layer_idx);
            if (L >= mPhaseArenas->save_for_bwd_block_bases.size()) break;
            base = mPhaseArenas->save_for_bwd_ptr + mPhaseArenas->save_for_bwd_block_bases[L] + meta.offset;
            break;
        }
        default:
            // BwdCrossLayer / MoeSaved / Unknown: not migrated to tid-baked
            // access yet; caller falls back to existing name/slot dispatch.
            break;
    }

    if (!base) return nullptr;

    cached.Data = base;
    cached.DType = ref.dtype;
    cached.Stats = nullptr;
    const int rank = static_cast<int>(ref.shape.size());
    cached.Rank = rank;
    for (int i = 0; i < MAX_TENSOR_DIM; ++i) {
        cached.Sizes[i] = (i < rank) ? ref.shape[i] : 1;
    }
    // Device inherited from the current CUDA context; every arena pointer
    // was cudaMalloc'd on the executor's device.
    int device = 0;
    (void)cudaGetDevice(&device);
    cached.Device = device;
    return &cached;
}

void CompiledExecutor::populate_fwd_stack_bindings(const CompiledGraph& graph) {
    if (!mPhaseArenas || !mPhaseArenas->allocated) return;
    const bool has_fwd_arena = mPhaseArenas->fwd_stack_ptr && mPhaseArenas->fwd_stack_bytes > 0;
    const bool has_save_arena = mPhaseArenas->save_for_bwd_ptr && mPhaseArenas->save_for_bwd_bytes > 0;
    const bool has_msp_arena =
        mPhaseArenas->model_scope_persistent_ptr && mPhaseArenas->model_scope_persistent_bytes > 0;
    const bool has_pact_arena =
        mPhaseArenas->persistent_activation_ptr && mPhaseArenas->persistent_activation_bytes > 0;
    if (!has_fwd_arena && !has_save_arena && !has_msp_arena && !has_pact_arena) return;
    (void)has_msp_arena;  // currently same binding policy as FwdStack / SaveForBwd
    // During execute_backward this is invoked on the forward graph to
    // pre-bind fwd-activation tids into bwd's mTensors via the shared tid
    // namespace. bwd.num_tensors >= fwd.num_tensors, so allow
    // graph.num_tensors <= mTensors.size().
    if (static_cast<std::size_t>(graph.num_tensors) > mTensors.size()) return;

    // Per-tid producing output ref — the canonical shape/dtype source.
    // Last writer wins; the compiler's SSA invariant means there is at
    // most one.
    std::vector<const TensorRef*> producer(static_cast<std::size_t>(graph.num_tensors), nullptr);
    for (const auto& op : graph.ops) {
        for (const auto& out : op.outputs) {
            if (out.tensor_id >= 0 && out.tensor_id < graph.num_tensors) {
                producer[static_cast<std::size_t>(out.tensor_id)] = &out;
            }
        }
    }

    int device = 0;
    (void)cudaGetDevice(&device);

    std::size_t bound = 0;
    std::size_t skipped_no_producer = 0;
    std::size_t skipped_no_shape = 0;
    std::size_t skipped_no_offset = 0;
    std::size_t skipped_non_arena_slot = 0;
    for (int tid = 0; tid < graph.num_tensors; ++tid) {
        const auto& meta = graph.tensor_meta[static_cast<std::size_t>(tid)];
        // Route FwdStack → fwd_stack arena; SaveForBwd → save_for_bwd arena
        // (per-layer base + meta.offset). Under no-recompute,
        // finalize_save_for_bwd promotes block activations that backward
        // reads into SaveForBwd; their mTensors binding has to come from
        // this populate since nothing else writes them before use.
        std::byte* base_ptr = nullptr;
        if (meta.region == dsl::RegionKind::FwdStack && has_fwd_arena) {
            base_ptr = mPhaseArenas->fwd_stack_ptr;
        } else if (meta.region == dsl::RegionKind::SaveForBwd && has_save_arena) {
            if (meta.block_layer_idx >= 0 &&
                static_cast<std::size_t>(meta.block_layer_idx) < mPhaseArenas->save_for_bwd_block_bases.size()) {
                base_ptr = mPhaseArenas->save_for_bwd_ptr +
                           mPhaseArenas->save_for_bwd_block_bases[static_cast<std::size_t>(meta.block_layer_idx)];
            } else {
                continue;
            }
        } else if (meta.region == dsl::RegionKind::ModelScopePersistent && has_msp_arena) {
            base_ptr = mPhaseArenas->model_scope_persistent_ptr;
        } else if (meta.region == dsl::RegionKind::PersistentActivation && has_pact_arena && meta.cross_layer_global) {
            // Intermediate model-scope activations flagged as
            // cross_layer_global — those consumed by backward ops that
            // would otherwise see stale Data under force-capture because
            // rebind_non_block_to_persistent_arena only covers the named
            // buffers (x0/xF/ln_final/…). Gated by the flag so unrelated
            // PersistentActivation tids (e.g. output buffers with their
            // own shape semantics) aren't rebound by producer TensorRef
            // shape here — those stay on their existing alloc path.
            base_ptr = mPhaseArenas->persistent_activation_ptr;
        } else {
            continue;
        }
        if (meta.offset == SIZE_MAX) {
            ++skipped_no_offset;
            continue;
        }
        const TensorRef* out_ref = producer[static_cast<std::size_t>(tid)];
        if (!out_ref) {
            ++skipped_no_producer;
            continue;
        }
        if (out_ref->shape.empty()) {
            ++skipped_no_shape;
            continue;
        }
        Tensor& t = mTensors[static_cast<std::size_t>(tid)];
        const int layer = meta.block_layer_idx;
        // BlockResidualFFN lives on the managed residual stream, not the
        // FwdStack arena; `rs.get_residual(layer)` returns its canonical
        // handle. Every other arena-backed tid (FwdStack or SaveForBwd;
        // including MoE slots and BlockMoeOut's view over BlockMLPDown)
        // takes its Data from `base_ptr + meta.offset` — the coloring
        // gives each slot its own offset, so generic binding produces the
        // right pointer with the producing op's shape/dtype.
        if (out_ref->slot == dsl::TensorSlot::BlockResidualFFN && layer >= 0) {
            const Tensor& r = mRunState.get_residual(layer, mRunState.MainStream);
            if (r.Data) {
                t = r;
                ++bound;
                continue;
            }
        }

        t.Data = base_ptr + meta.offset;
        t.DType = out_ref->dtype;
        t.Rank = static_cast<int>(out_ref->shape.size());
        for (int i = 0; i < MAX_TENSOR_DIM; ++i) {
            t.Sizes[i] = (i < t.Rank) ? out_ref->shape[i] : 1;
        }
        t.Device = device;
        t.Stats = nullptr;
        ++bound;
    }

    if (const char* dbg = std::getenv("SUROGATE_DEBUG_ARENA_CONSUME")) {
        if (std::string(dbg) == "1") {
            std::cerr << "[arena-consume fwd_stack tid] graph=" << graph.name << " bound=" << bound
                      << " skipped_no_producer=" << skipped_no_producer << " skipped_no_shape=" << skipped_no_shape
                      << " skipped_no_offset=" << skipped_no_offset
                      << " skipped_non_arena_slot=" << skipped_non_arena_slot << "\n";
        }
    }
}

void CompiledExecutor::populate_bwd_stack_bindings(const CompiledGraph& graph) {
    // Seed mTensors[tid] for the 11 named block-gradient slots via
    // slot_to_tid lookup, using bwd_stack_ptr + meta.offset for Data and
    // the producer TensorRef for shape/dtype. Mirror of populate_fwd_
    // stack_bindings scoped to named gradient slots — Mapped-slot
    // intermediate tids (transposes, flattened views, etc.) must NOT be
    // pre-bound because their ops write Data via store_tensor with
    // kernel-computed pointers; pre-binding would stale-read before
    // store_tensor fires.
    //
    // Stack-init slots (DQKV/DMLPUp/DSwiGLU under large_bwd_temps_on_
    // stack or when DSL doesn't define the slot) get shape/dtype but
    // Data=nullptr so temp_acquire allocates Stack on first access.
    if (!mPhaseArenas || !mPhaseArenas->allocated) return;
    if (!mPhaseArenas->bwd_stack_ptr || mPhaseArenas->bwd_stack_bytes == 0) return;
    if (static_cast<std::size_t>(graph.num_tensors) > mTensors.size()) return;

    static constexpr dsl::TensorSlot kSlots[] = {
        dsl::TensorSlot::BlockDLN1,
        dsl::TensorSlot::BlockDLN2,
        dsl::TensorSlot::BlockDQKV,
        dsl::TensorSlot::BlockDAtt,
        dsl::TensorSlot::BlockDAttOut,
        dsl::TensorSlot::BlockDMLPUp,
        dsl::TensorSlot::BlockDSwiGLU,
        dsl::TensorSlot::BlockDMLPDown,
        dsl::TensorSlot::BlockDHOut,
        dsl::TensorSlot::BlockDResAtt,
        dsl::TensorSlot::BlockDResFFN,
    };

    const auto& plan = mRunState.buffer_plan();
    auto is_stack_init_slot = [&](dsl::TensorSlot s) {
        switch (s) {
            case dsl::TensorSlot::BlockDMLPUp: return plan.large_bwd_temps_on_stack || !plan.has_mlp_up_slot;
            case dsl::TensorSlot::BlockDSwiGLU: return plan.large_bwd_temps_on_stack || !plan.has_swiglu_slot;
            case dsl::TensorSlot::BlockDQKV: return plan.large_bwd_temps_on_stack;
            default: return false;
        }
    };

    std::vector<const TensorRef*> producer(static_cast<std::size_t>(graph.num_tensors), nullptr);
    for (const auto& op : graph.ops) {
        for (const auto& out : op.outputs) {
            if (out.tensor_id >= 0 && out.tensor_id < graph.num_tensors) {
                producer[static_cast<std::size_t>(out.tensor_id)] = &out;
            }
        }
    }

    // Set-membership check for the kSlots list (tiny, flat scan is fine).
    auto slot_in_list = [&](dsl::TensorSlot s) {
        for (auto sl : kSlots) {
            if (sl == s) return true;
        }
        return false;
    };

    int device = 0;
    (void)cudaGetDevice(&device);
    const int num_layers = static_cast<int>(mConfig.NumLayers);

    // Iterate ALL tids, not just slot_to_tid canonicals. Multiple tids can
    // map to the same (layer, slot) — `d_qkv`, `d_qkv_rope`,
    // `d_qkv_rope_flat` all share BlockDQKV. `slot_to_tid` only stores
    // one canonical tid per slot, so binding only that tid leaves the
    // aliased ones at default (Data=nullptr, Device=-1). When the aliased
    // tid's op runs, `temp_acquire` trips "target.Device=-1". Iterating
    // all tids here catches every one whose producer's slot is in our
    // pre-bind set. Shows up on Gemma4 (d_qkv / d_qkv_rope separate tids
    // with same BwdStack offset after within-frame coloring); Qwen3 only
    // uses one of the names so this loop is a no-op there.
    const int num_tids = graph.num_tensors;
    for (int tid = 0; tid < num_tids; ++tid) {
        if (static_cast<std::size_t>(tid) >= mTensors.size()) continue;
        const auto& meta = graph.tensor_meta[static_cast<std::size_t>(tid)];
        if (meta.region != dsl::RegionKind::BwdStack) continue;
        if (meta.offset == SIZE_MAX) continue;
        if (meta.block_layer_idx < 0) continue;
        const TensorRef* out_ref = producer[static_cast<std::size_t>(tid)];
        if (!out_ref || out_ref->shape.empty()) continue;
        if (!slot_in_list(out_ref->slot)) continue;

        Tensor& t = mTensors[static_cast<std::size_t>(tid)];
        const bool stack_init = is_stack_init_slot(out_ref->slot);
        t.Data = stack_init ? nullptr : (mPhaseArenas->bwd_stack_ptr + meta.offset);
        t.DType = out_ref->dtype;
        t.Rank = static_cast<int>(out_ref->shape.size());
        for (int i = 0; i < MAX_TENSOR_DIM; ++i) {
            t.Sizes[i] = (i < t.Rank) ? out_ref->shape[i] : 1;
        }
        t.Device = device;
        t.Stats = nullptr;
    }

    // Build the activation-gradient zero list once per compile. Zeroes
    // d_res_ffn (all layers except last), d_res_att, d_att_out, d_h_out
    // — these are accumulation targets where stale values leak into the
    // first backward read. DslRunState caches the device arrays.
    if (!mBwdZeroListBuilt) {
        std::vector<std::uint64_t> ptrs;
        std::vector<std::uint64_t> sizes;
        std::unordered_set<std::byte*> seen;
        auto add = [&](const Tensor& t) {
            if (!t.Data) return;
            const std::size_t b = static_cast<std::size_t>(t.bytes());
            if (b == 0) return;
            if (!seen.insert(t.Data).second) return;
            ptrs.push_back(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t.Data)));
            sizes.push_back(static_cast<std::uint64_t>(b));
        };
        auto lookup = [&](int L, dsl::TensorSlot s) -> const Tensor* {
            const int tid = graph.slot_to_tid(L, s);
            if (tid < 0 || static_cast<std::size_t>(tid) >= mTensors.size()) return nullptr;
            return &mTensors[static_cast<std::size_t>(tid)];
        };
        for (int L = 0; L < num_layers; ++L) {
            // d_res_ffn for the last layer is zeroed separately (it receives the loss gradient).
            if (L + 1 < num_layers) {
                if (const Tensor* t = lookup(L, dsl::TensorSlot::BlockDResFFN)) add(*t);
            }
            for (dsl::TensorSlot s :
                 {dsl::TensorSlot::BlockDResAtt, dsl::TensorSlot::BlockDAttOut, dsl::TensorSlot::BlockDHOut}) {
                if (const Tensor* t = lookup(L, s)) add(*t);
            }
        }
        mRunState.set_activation_grad_zero_list(ptrs, sizes);
        mBwdZeroListBuilt = true;
    }
}

Tensor* CompiledExecutor::executor_tid_slot_binding(int layer_idx, TensorSlot slot) {
    if (!mCurrentGraph || slot == TensorSlot::Mapped) return nullptr;
    int tid = mCurrentGraph->slot_to_tid(layer_idx, slot);
    if (tid < 0 && mForwardGraph && mForwardGraph != mCurrentGraph) {
        tid = mForwardGraph->slot_to_tid(layer_idx, slot);
    }
    if (tid < 0 || static_cast<std::size_t>(tid) >= mTensors.size()) return nullptr;
    return &mTensors[static_cast<std::size_t>(tid)];
}

Tensor* CompiledExecutor::executor_tid_slot(int layer_idx, TensorSlot slot) {
    if (!mCurrentGraph) return nullptr;
    // Mapped is the wildcard slot — block_activation_ptr(..., Mapped)
    // returns nullptr (is_block_activation_slot(Mapped) == false), so the
    // tid-first path must do the same. Without this guard, slot_to_tid
    // returns the first Mapped tid per layer (arbitrary, often a 1D
    // Mamba-style decay vector or similar) and the caller gets a
    // shape-wrong tensor.
    if (slot == TensorSlot::Mapped) return nullptr;
    int tid = mCurrentGraph->slot_to_tid(layer_idx, slot);
    // Forward-only slots (res_att, ln2, ln2_rstd, etc.) don't appear in
    // the backward graph's slot→tid map because no backward op declares
    // them as an output with that slot tag — they're forward activations
    // consumed during bwd via snapshot/restore. Fall through to the
    // forward graph's map (shared tid namespace) so the tid-cache lookup
    // still succeeds during backward.
    if (tid < 0 && mForwardGraph && mForwardGraph != mCurrentGraph) {
        tid = mForwardGraph->slot_to_tid(layer_idx, slot);
    }
    if (tid < 0 || static_cast<std::size_t>(tid) >= mTensors.size()) return nullptr;
    Tensor& t = mTensors[static_cast<std::size_t>(tid)];
    return t.Data ? &t : nullptr;
}

Tensor& CompiledExecutor::resolve_tensor(const TensorRef& ref) {
    if (!mFfnTileTensors.empty()) {
        auto it = mFfnTileTensors.find(ffn_tile_name(ref.name));
        if (it != mFfnTileTensors.end()) {
            if (!it->second.Data) throw std::runtime_error("Uninitialized FFN tile: " + ref.name);
            return it->second;
        }
    }
    auto& rs = mRunState;
    const int tid = ref.tensor_id;
    const bool debug_dtype = []() {
        const char* env = std::getenv("SUROGATE_DEBUG_DTYPE_RUNTIME");
        return env && std::string(env) == "1";
    }();
    const bool debug_name = debug_dtype && (ref.name.find("d_xF") != std::string::npos);
    auto log_tensor = [&](const Tensor& t, const char* tag) {
        if (debug_name) {
            fprintf(stderr,
                    "[DEBUG_DTYPE_RUNTIME] resolve_tensor %s %s dtype=%s\n",
                    ref.name.c_str(),
                    tag,
                    dtype_to_str(t.DType));
        }
    };

    // Bypass mNamedTensors for Stack-backed slots. Covers ln1, ln2,
    // qk-norm rstd, LSE, attn_out and h_out — all same-layer
    // producer/consumer, FP32/dtype, small shape.
    const bool bypass_named_for_rstd = [&]() {
        switch (ref.slot) {
            case TensorSlot::BlockLN1RSTD:
            case TensorSlot::BlockLN2RSTD:
            case TensorSlot::BlockQRSTD:
            case TensorSlot::BlockKRSTD:
            case TensorSlot::BlockLSE:
            case TensorSlot::BlockLN1:
            case TensorSlot::BlockLN2:
            case TensorSlot::BlockAttOut:
            case TensorSlot::BlockHOut: return true;
            default: return false;
        }
    }();

    // Tid-baked fast paths for arena-backed regions.
    // persist_saved_layer_tensors / populate_fwd_stack_bindings write the
    // arena Tensor into mTensors[tid]; returning cached here skips the
    // mNamedTensors hashmap lookup and the slot switch below.
    //   - SaveForBwd fires regardless of ref.shape (canonical shape).
    //   - FwdStack fires only when ref.shape is non-empty (caller
    //     declared a view that the pre-bind already materialized); an
    //     empty-shape ref falls through to the canonical-shape cached
    //     path at the tail.
    if (ref.slot != TensorSlot::Saved && tid >= 0 && mCurrentGraph && static_cast<std::size_t>(tid) < mTensors.size()) {
        const auto& meta = mCurrentGraph->tensor_meta[static_cast<std::size_t>(tid)];
        const bool is_save_for_bwd = meta.region == dsl::RegionKind::SaveForBwd;
        const bool is_fwd_stack = meta.region == dsl::RegionKind::FwdStack && !ref.shape.empty();
        if (is_save_for_bwd || is_fwd_stack) {
            Tensor& cached = mTensors[static_cast<std::size_t>(tid)];
            if (cached.Data) {
                log_tensor(cached, is_save_for_bwd ? "baked_save" : "region_fwd_stack_cached");
                return cached;
            }
        }
    }

    if (ref.slot != TensorSlot::Saved && !ref.name.empty() && !bypass_named_for_rstd) {
        auto name_it = mNamedTensors.find(ref.name);
        if (name_it != mNamedTensors.end() && name_it->second.Data) {
            log_tensor(name_it->second, "named");
            return name_it->second;
        }
    }

    // Only resolve gradient tensors via the parameter-grad store when the
    // classifier says kind == ParamGrad. For ActivationGrad / AccumTemp the
    // classifier returns nullopt, correctly skipping this path so the
    // gradient lands in its own per-layer slot / temp.
    if (ref.is_gradient && !ref.name.empty() && mCurrentGraph) {
        if (auto base = base_param_from_grad_kind(ref.tensor_id, *mCurrentGraph)) {
            bool accum = false;
            if (Tensor* grad = mGrads.get_param_grad(*base, accum)) {
                if (grad->Data) {
                    Tensor resolved = *grad;
                    if (!ref.shape.empty() && shape_nelem(ref.shape) == static_cast<std::size_t>(grad->nelem())) {
                        resolved = view_tensor(*grad, ref.shape);
                    }
                    if (tid >= 0) {
                        mTensors[static_cast<std::size_t>(tid)] = resolved;
                        return mTensors[static_cast<std::size_t>(tid)];
                    }
                    return *grad;
                }
            }
        }
    }

    // If shape is specified and this is a pre-allocated slot, we may need to create a view
    if (!ref.shape.empty() && ref.slot != TensorSlot::Mapped && ref.slot != TensorSlot::Saved &&
        ref.slot != TensorSlot::Parameter) {
        // Delegate Block*/MoE*/BlockD*/global slot dispatch to the shared
        // helpers (same pattern as resolve_tensor at the call site below).
        // Targets/Losses/DLoss reach the mNamedTensors cache via entry-time
        // bind_tensor calls; only FreqCis still needs a name-keyed lookup
        // (names vary per-block: freq_cis, rope_freqs_0, rope_freqs_1, ...).
        Tensor* base = block_activation_ptr(rs, ref.layer_idx, ref.slot);
        if (!base) base = block_gradient_ptr(rs, ref.layer_idx, ref.slot);
        if (!base) base = global_activation_ptr(rs, ref.slot);
        if (!base && ref.slot == TensorSlot::FreqCis) {
            base = &rs.rope_freqs(ref.name);
        }
        if (base && base->Data) {
            // Decode runs one shorter sequence inside the trainer's activation
            // capacity. Keep the owner's geometry intact for captured training
            // graphs, and bind only a prefix view in the dedicated executor.
            const bool decode_prefix =
                mExecutionRequest && mExecutionRequest->decoding() && shape_nelem(ref.shape) <= base->nelem();
            Tensor view = decode_prefix ? view_tensor(*base, ref.shape) : view_for_shape(*base, ref.shape, ref.name);
            if (tid >= 0) {
                mTensors[static_cast<std::size_t>(tid)] = view;
                return mTensors[static_cast<std::size_t>(tid)];
            }
            return *base;
        }
    }

    // Check flat tensor vector first for cached/aliased tensors (e.g., view_backward aliases).
    // This is critical because view_backward stores aliases, and subsequent ops
    // (like rmsnorm_backward) must use that aliased tensor, not a fresh temp.
    const bool parameter_may_move = mWeightManager &&
                                    (mWeightManager->is_streaming_enabled() || mWeightManager->is_offload_enabled()) &&
                                    (ref.slot == TensorSlot::Parameter || mWeightManager->has(ref.name));
    if (ref.slot != TensorSlot::Saved && !parameter_may_move && tid >= 0 &&
        mTensors[static_cast<std::size_t>(tid)].Data) {
        log_tensor(mTensors[static_cast<std::size_t>(tid)], "cached");
        return mTensors[static_cast<std::size_t>(tid)];
    }

    // Delegate Block*/MoE*/BlockD* slot dispatch to the shared helpers in
    // tensor_slot_dispatch.h — the switch below used to duplicate all of
    // block_activation_ptr + block_gradient_ptr, drifting out of sync when
    // new slots were added. Now each new Block* slot is a one-line change
    // in tensor_slot_dispatch.cpp.
    if (Tensor* bp = block_activation_ptr(rs, ref.layer_idx, ref.slot)) return *bp;
    if (Tensor* bp = block_gradient_ptr(rs, ref.layer_idx, ref.slot)) return *bp;
    if (Tensor* gp = global_activation_ptr(rs, ref.slot)) return *gp;

    switch (ref.slot) {
        // Targets / Losses / DLoss are bound at execute_forward /
        // execute_backward entry via bind_tensor and resolved by the
        // mNamedTensors / mTensors[tid] fast paths above.
        case TensorSlot::FreqCis: return rs.rope_freqs(ref.name);
        case TensorSlot::Parameter: return mWeights.get(ref.name);
        case TensorSlot::Saved:
            if (mSaved) {
                auto it = mSaved->find(ref.name);
                if (it != mSaved->end()) {
                    auto tensor_matches_ref = [&](const Tensor& t) {
                        if (!t.Data) {
                            return false;
                        }
                        if (t.DType != ref.dtype) {
                            return false;
                        }
                        if (!ref.shape.empty() && shape_nelem(ref.shape) != static_cast<std::size_t>(t.nelem())) {
                            return false;
                        }
                        return true;
                    };
                    // If the saved tensor has actual data, use it directly.
                    // Only resolve from live buffers when Data == nullptr (metadata-only mode).
                    if (tensor_matches_ref(it->second)) {
                        return it->second;
                    }
                    if (tid >= 0 && static_cast<std::size_t>(tid) < mTensors.size() &&
                        tensor_matches_ref(mTensors[static_cast<std::size_t>(tid)])) {
                        return mTensors[static_cast<std::size_t>(tid)];
                    }
                    // Metadata-only: resolve from current live tensors first.
                    if (Tensor* live = try_resolve_saved_live(ref.name, it->second)) {
                        if (tensor_matches_ref(*live)) {
                            return *live;
                        }
                    }
                    // As a last resort, reuse cached tensor-id only if it points to
                    // persistent (non-stack) memory; stack pointers can become stale
                    // across layer checkpoint restores under recompute/capture.
                    if (tid >= 0 && mTensors[static_cast<std::size_t>(tid)].Data &&
                        !mRunState.Stack.owns(mTensors[static_cast<std::size_t>(tid)].Data) &&
                        tensor_matches_ref(mTensors[static_cast<std::size_t>(tid)])) {
                        return mTensors[static_cast<std::size_t>(tid)];
                    }
                    return it->second;
                }
            }
            throw std::runtime_error("CompiledExecutor: saved tensor not found: " + ref.name);
        case TensorSlot::Mapped: {
            // Already checked mTensors[tid] above; if we get here, tensor was not found
            if (tid >= 0 && mTensors[static_cast<std::size_t>(tid)].Data) {
                return mTensors[static_cast<std::size_t>(tid)];
            }
            // Materialize effective tensors on demand (e.g. *_weight_eff = *_weight + 1).
            if (!ref.name.empty() && ref.name.size() > 4 && ref.name.compare(ref.name.size() - 4, 4, "_eff") == 0) {
                const std::string base_name = ref.name.substr(0, ref.name.size() - 4);
                Tensor* base_ptr = nullptr;
                if (mWeights.has(base_name)) {
                    base_ptr = &mWeights.get(base_name);
                } else if (mSaved) {
                    auto it = mSaved->find(base_name);
                    if (it != mSaved->end() && it->second.Data) {
                        base_ptr = &it->second;
                    }
                }
                if (!base_ptr && mCurrentGraph) {
                    const int base_tid = mCurrentGraph->find_tensor_id(base_name);
                    if (base_tid >= 0 && static_cast<std::size_t>(base_tid) < mTensors.size() &&
                        mTensors[static_cast<std::size_t>(base_tid)].Data) {
                        base_ptr = &mTensors[static_cast<std::size_t>(base_tid)];
                    }
                }
                if (base_ptr && base_ptr->Data) {
                    std::vector<long> shape(base_ptr->Sizes.begin(), base_ptr->Sizes.begin() + base_ptr->Rank);
                    Tensor ones = mRunState.temp_alloc(base_ptr->DType, shape, "ones");
                    Tensor eff = mRunState.temp_alloc(base_ptr->DType, shape, "eff");
                    mTemps.push_back(ones);
                    mTemps.push_back(eff);
                    fill_constant(ones, 1.0f, static_cast<std::size_t>(ones.nelem()), mRunState.MainStream);
                    vector_add_sr(eff,
                                  *base_ptr,
                                  ones,
                                  1.0f,
                                  static_cast<long>(base_ptr->nelem()),
                                  0,
                                  mRunState.MainStream);
                    if (tid >= 0 && static_cast<std::size_t>(tid) < mTensors.size()) {
                        mTensors[static_cast<std::size_t>(tid)] = eff;
                        return mTensors[static_cast<std::size_t>(tid)];
                    }
                    throw std::runtime_error("CompiledExecutor: mapped effective tensor requires valid tensor_id: " +
                                             ref.name);
                }
            }
            // A dim-0 piece of a split of a parameter-derived 1-D tensor (Qwen4 hyper-connection mixers: the per-stream
            // gains gamma_i = split(norm + 1)) is Mapped, not saved: it depends on no activation. On the dispatch-PP
            // loss stage the model-scope forward temporaries (the output mix before the LM head) are gone when the
            // backward reads them ("tensor not found: output_hc_gamma3"). Rebuild the piece as a view of its split
            // input, which resolves itself (a "*_eff" input is re-materialised just above).
            if (mForwardGraph && !ref.name.empty()) {
                for (const auto& fop : mForwardGraph->ops) {
                    if (fop.type != CompiledOpType::Split || fop.inputs.size() != 1 || fop.attrs.split_concat_dim != 0)
                        continue;
                    std::size_t piece = fop.outputs.size();
                    for (std::size_t i = 0; i < fop.outputs.size(); ++i)
                        if (fop.outputs[i].name == ref.name) piece = i;
                    if (piece == fop.outputs.size() || fop.attrs.split_sizes.size() != fop.outputs.size()) continue;
                    TensorRef in = fop.inputs[0];
                    Tensor whole;
                    const std::string& iname = in.name;
                    if (iname.size() > 4 && iname.compare(iname.size() - 4, 4, "_eff") == 0 &&
                        mWeights.has(iname.substr(0, iname.size() - 4))) {
                        // param + 1, with the forward's own arithmetic (vector_add of the param and a ones tensor).
                        Tensor& base = mWeights.get(iname.substr(0, iname.size() - 4));
                        std::vector<long> shape(base.Sizes.begin(), base.Sizes.begin() + base.Rank);
                        Tensor ones = mRunState.temp_alloc(base.DType, shape, "ones");
                        whole = mRunState.temp_alloc(base.DType, shape, "eff");
                        mTemps.push_back(ones);
                        mTemps.push_back(whole);
                        fill_constant(ones, 1.0f, static_cast<std::size_t>(ones.nelem()), mRunState.MainStream);
                        vector_add(whole, base, ones, 1.0f, static_cast<long>(base.nelem()), mRunState.MainStream);
                    } else {
                        if (mCurrentGraph) in.tensor_id = mCurrentGraph->find_tensor_id(in.name);
                        whole = resolve_tensor(in);
                    }
                    if (!whole.Data || whole.Rank != 1) break;
                    long start = 0;
                    for (std::size_t i = 0; i < piece; ++i)
                        start += fop.attrs.split_sizes[i];
                    const long len = fop.attrs.split_sizes[piece];
                    if (start + len > whole.nelem()) break;
                    Tensor view = Tensor::from_pointer(static_cast<std::byte*>(whole.Data) +
                                                           static_cast<std::size_t>(start) * get_dtype_size(whole.DType),
                                                       whole.Device,
                                                       whole.DType,
                                                       std::vector<long>{len});
                    if (tid >= 0 && static_cast<std::size_t>(tid) < mTensors.size()) {
                        mTensors[static_cast<std::size_t>(tid)] = view;
                        return mTensors[static_cast<std::size_t>(tid)];
                    }
                    break;
                }
            }
            throw std::runtime_error("CompiledExecutor: tensor not found: " + ref.name);
        }
    }
    // P4.7 error rewriter: include tid context when available, so users see
    // "invalid tensor slot for tid=12 name='blocks[3].att' region=FwdStack"
    // instead of the bare "invalid tensor slot".
    std::ostringstream oss;
    oss << "CompiledExecutor: invalid tensor slot";
    if (mCurrentGraph && ref.tensor_id >= 0) {
        oss << " (" << mCurrentGraph->describe_tensor_id(ref.tensor_id) << ")";
    } else if (!ref.name.empty()) {
        oss << " (name='" << ref.name << "')";
    }
    throw std::runtime_error(oss.str());
}

void CompiledExecutor::check_op_io_aliasing(const CompiledOp& op, std::size_t op_idx, const char* phase) {
    static const int mode = []() {
        const char* e = std::getenv("SUROGATE_CHECK_OP_IO_ALIASING");
        if (!e) return 0;
        const std::string v(e);
        if (v == "1" || v == "on") return 1;
        if (v == "abort") return 2;
        return 0;
    }();
    if (mode == 0) return;

    // Metadata-only reshape ops are *supposed* to share input/output buffers
    // (the "output" is just a differently-shaped view of the input). No
    // kernel writes actually happen.
    switch (op.type) {
        case CompiledOpType::View:
        case CompiledOpType::ViewBackward:
        case CompiledOpType::Narrow:
        case CompiledOpType::NarrowBackward:
        case CompiledOpType::Transpose:
        case CompiledOpType::Split:
        case CompiledOpType::Concat: return;
        default: break;
    }

    struct RefPtr {
        std::byte* data = nullptr;
        std::size_t bytes = 0;
        const TensorRef* ref = nullptr;
    };
    auto resolve_range = [&](const TensorRef& ref) -> RefPtr {
        RefPtr out;
        out.ref = &ref;
        // Skip refs the compiler deliberately left abstract — checking them
        // requires allocating, which would perturb normal execution.
        if (ref.tensor_id < 0) return out;
        try {
            Tensor t = resolve_tensor(ref);
            if (!t.Data) return out;
            // Derive the view's real byte footprint. ref.shape (when set)
            // captures per-use shape overrides; fall back to the resolved
            // tensor's own shape otherwise.
            std::size_t nelem = 0;
            if (!ref.shape.empty()) {
                nelem = 1;
                for (long d : ref.shape)
                    nelem *= static_cast<std::size_t>(d);
            } else {
                nelem = static_cast<std::size_t>(t.nelem());
            }
            if (nelem == 0) return out;
            out.data = t.Data;
            out.bytes = nelem * static_cast<std::size_t>(get_dtype_size(t.DType));
        } catch (...) {
            // resolve_tensor throws on unresolvable refs — not a bug for the
            // check, just a ref that doesn't have runtime storage yet.
        }
        return out;
    };

    std::vector<RefPtr> inputs;
    inputs.reserve(op.inputs.size());
    for (const auto& inp : op.inputs) {
        RefPtr rp = resolve_range(inp);
        if (rp.data && rp.bytes > 0) inputs.push_back(rp);
    }
    std::vector<RefPtr> outputs;
    outputs.reserve(op.outputs.size());
    for (const auto& out : op.outputs) {
        RefPtr rp = resolve_range(out);
        if (rp.data && rp.bytes > 0) outputs.push_back(rp);
    }

    bool any_alias = false;
    for (const auto& i : inputs) {
        for (const auto& o : outputs) {
            std::byte* i_end = i.data + i.bytes;
            std::byte* o_end = o.data + o.bytes;
            if (i_end <= o.data || o_end <= i.data) continue;
            any_alias = true;
            std::fprintf(stderr,
                         "[op-io-alias] %s op_idx=%zu type=%s input='%s'#%d ptr=%p bytes=%zu "
                         "vs output='%s'#%d ptr=%p bytes=%zu\n",
                         phase,
                         op_idx,
                         op_type_to_string(op.type),
                         i.ref->name.c_str(),
                         i.ref->tensor_id,
                         static_cast<void*>(i.data),
                         i.bytes,
                         o.ref->name.c_str(),
                         o.ref->tensor_id,
                         static_cast<void*>(o.data),
                         o.bytes);
        }
    }

    // Read-after-write provenance. Before the op runs, check each input
    // against the map: if the buffer was last written with a DIFFERENT
    // (slot, layer_idx) than the input declares, a prior op clobbered
    // this tid's still-needed data. Comparing on (slot, layer_idx) not
    // tid avoids false positives on slot aliases (e.g., `x_flat` is a
    // different tid than `ln1` but both resolve to BlockLN1). Then
    // publish this op's outputs into the map.
    bool raw_violation = false;
    auto is_activation_slot = [](TensorSlot s) {
        // Forward-activation block slots only. Gradient chain slots
        // (BlockD*) intentionally share storage at different backward
        // stages — `d_mlp_down` → `d_att_out` → `d_res_ffn` reusing
        // the same physical buffer is by-design. Parameters / Mapped
        // don't route via the arena-shared pointer either.
        switch (s) {
            case TensorSlot::BlockLN1:
            case TensorSlot::BlockLN1RSTD:
            case TensorSlot::BlockLN2:
            case TensorSlot::BlockLN2RSTD:
            case TensorSlot::BlockQRSTD:
            case TensorSlot::BlockKRSTD:
            case TensorSlot::BlockQKV:
            case TensorSlot::BlockQKVRoPE:
            case TensorSlot::BlockLSE:
            case TensorSlot::BlockAtt:
            case TensorSlot::BlockAttOut:
            case TensorSlot::BlockMLPUp:
            case TensorSlot::BlockSwiGLU:
            case TensorSlot::BlockMLPDown:
            case TensorSlot::BlockHOut: return true;
            default: return false;
        }
    };
    // For `slot == Saved` refs (backward reads of forward activations
    // via the save list), parse the name to recover the real slot.
    // Without this, backward-graph reads look like Saved and slip past
    // the activation-slot filter.
    auto effective_slot = [&](const TensorRef& ref, int& out_layer) -> TensorSlot {
        out_layer = ref.layer_idx;
        if (ref.slot != TensorSlot::Saved) return ref.slot;
        int lyr = -1;
        const TensorSlot s = resolve_block_slot(ref.name, &lyr, nullptr, nullptr);
        if (lyr >= 0) out_layer = lyr;
        return s;
    };
    for (const auto& i : inputs) {
        if (i.ref->tensor_id < 0) continue;
        if (i.ref->is_gradient) continue;
        int i_layer = -1;
        const TensorSlot i_slot = effective_slot(*i.ref, i_layer);
        if (!is_activation_slot(i_slot)) continue;
        auto it = mProvenance.find(i.data);
        if (it == mProvenance.end()) continue;
        const auto& prov = it->second;
        const bool same_slot = (prov.slot == static_cast<int>(i_slot)) && (prov.layer_idx == i_layer);
        if (same_slot) continue;
        // Different (slot, layer) wrote here last — genuine clobber
        // under shared-arena routing. Require prior write bytes to
        // fully cover this input's range (avoid partial-overlap noise).
        if (prov.bytes < i.bytes) continue;
        raw_violation = true;
        std::fprintf(stderr,
                     "[op-io-alias] RAW %s op_idx=%zu type=%s input='%s'#%d slot=%d L=%d ptr=%p bytes=%zu "
                     "last-written by '%s' slot=%d L=%d (tid=%d op_idx=%zu phase=%s bytes=%zu)\n",
                     phase,
                     op_idx,
                     op_type_to_string(op.type),
                     i.ref->name.c_str(),
                     i.ref->tensor_id,
                     static_cast<int>(i_slot),
                     i_layer,
                     static_cast<void*>(i.data),
                     i.bytes,
                     prov.name.c_str(),
                     prov.slot,
                     prov.layer_idx,
                     prov.tid,
                     prov.op_idx,
                     prov.phase.c_str(),
                     prov.bytes);
    }
    for (const auto& o : outputs) {
        if (o.ref->tensor_id < 0) continue;
        if (o.ref->is_gradient) continue;
        int o_layer = -1;
        const TensorSlot o_slot = effective_slot(*o.ref, o_layer);
        if (!is_activation_slot(o_slot)) continue;
        ProvenanceEntry entry;
        entry.slot = static_cast<int>(o_slot);
        entry.layer_idx = o_layer;
        entry.tid = o.ref->tensor_id;
        entry.op_idx = op_idx;
        entry.bytes = o.bytes;
        entry.name = o.ref->name;
        entry.phase = phase ? phase : "";
        mProvenance[o.data] = entry;
    }

    if ((any_alias || raw_violation) && mode == 2) {
        throw std::runtime_error("SUROGATE_CHECK_OP_IO_ALIASING=abort: see [op-io-alias] log");
    }
}

Tensor& CompiledExecutor::ensure_output_tensor(const TensorRef& ref) {
    if (!mFfnTileTensors.empty()) {
        auto it = mFfnTileTensors.find(ffn_tile_name(ref.name));
        if (it != mFfnTileTensors.end()) {
            if (!it->second.Data) {
                it->second = mRunState.temp_alloc(ref.dtype, ref.shape, "ffn_tile_output");
                mTemps.push_back(it->second);
                if (ref.name.starts_with("d_")) fill_zero(it->second, mRunState.MainStream);
            }
            return it->second;
        }
    }
    const int tid = ref.tensor_id;
    // `normalized_name` exists for historical compatibility with the old
    // accumulator-alias path (strip `_from_N` / `_accum_N`, then look up the
    // base name's buffer). The classifier now tags every such tensor as
    // AccumTemp at compile time, and we ALWAYS refuse to collapse an accum
    // temp onto its base — they're live simultaneously by construction, so
    // aliasing corrupts gradients. Non-accum tensors never have the suffix,
    // so there's nothing left to strip: normalized_name == ref.name always.
    const std::string& normalized_name = ref.name;
    const bool debug_mlp_ensure = []() {
        const char* env = std::getenv("SUROGATE_DEBUG_ENSURE_OUT");
        return env && std::string(env) != "0";
    }();
    auto log_mlp_ensure = [&](const char* path, const Tensor* t = nullptr) {
        if (!debug_mlp_ensure || ref.name.find("mlp_x_flat") == std::string::npos) {
            return;
        }
        std::fprintf(stderr,
                     "[ENSURE_OUT] name=%s normalized=%s path=%s tid=%d slot=%d ptr=%p shape_empty=%d\n",
                     ref.name.c_str(),
                     normalized_name.c_str(),
                     path,
                     tid,
                     static_cast<int>(ref.slot),
                     t ? static_cast<void*>(t->Data) : nullptr,
                     ref.shape.empty() ? 1 : 0);
    };
    const bool debug_dtype = []() {
        const char* env = std::getenv("SUROGATE_DEBUG_DTYPE_RUNTIME");
        return env && std::string(env) == "1";
    }();
    const bool debug_name = debug_dtype && (ref.name.find("d_xF") != std::string::npos);
    if (debug_name) {
        fprintf(stderr,
                "[DEBUG_DTYPE_RUNTIME] ensure_output_tensor enter %s slot=%d ref=%s\n",
                ref.name.c_str(),
                static_cast<int>(ref.slot),
                dtype_to_str(ref.dtype));
    }

    // Fast path: pre-allocated block slots with existing data bypass string parsing.
    // This covers most activation and gradient outputs during forward/backward.
    // Only Mapped/Parameter/Saved slots need the string-heavy resolution below.
    if (ref.slot != TensorSlot::Mapped && ref.slot != TensorSlot::Parameter && ref.slot != TensorSlot::Saved) {
        Tensor& t = resolve_tensor(ref);
        if (t.Data) {
            Tensor resolved = t;
            if (!ref.shape.empty()) {
                const bool decode_prefix =
                    mExecutionRequest && mExecutionRequest->decoding() && shape_nelem(ref.shape) <= t.nelem();
                resolved = decode_prefix ? view_tensor(t, ref.shape) : view_for_shape(t, ref.shape, ref.name);
            }
            if (tid >= 0) {
                mTensors[static_cast<std::size_t>(tid)] = resolved;
                return mTensors[static_cast<std::size_t>(tid)];
            }
            return t;
        }
        // No data — fall through to slow path for alias resolution or temp allocation
    }

    // `ref.is_gradient` is set at compile time on every tensor whose name starts
    // with `d_` — consult it directly instead of re-matching the prefix here.
    if (!normalized_name.empty() && ref.is_gradient) {
        if (const Tensor* base = try_get_tensor(normalized_name)) {
            // try_get_tensor already filters by `base->Data != nullptr`, so
            // we know this path has real storage. Still, guard defensively.
            if (base->Data) {
                Tensor resolved = *base;
                if (!ref.shape.empty() && shape_nelem(ref.shape) == static_cast<std::size_t>(base->nelem())) {
                    resolved = view_tensor(*base, ref.shape);
                }
                if (tid >= 0) {
                    mTensors[static_cast<std::size_t>(tid)] = resolved;
                    log_mlp_ensure("grad_exact", &mTensors[static_cast<std::size_t>(tid)]);
                    return mTensors[static_cast<std::size_t>(tid)];
                }
                throw std::runtime_error("CompiledExecutor: ensure_output_tensor requires valid tensor_id for: " +
                                         ref.name);
            }
        }
        if (const Tensor* base = try_get_tensor_fuzzy(normalized_name)) {
            // try_get_tensor_fuzzy can legitimately return a pointer to a Tensor
            // with `Data == nullptr` — e.g., a slot allocated lazily /
            // configured for recompute and not yet populated. Running an op
            // against such a tensor silently corrupts memory (illegal access
            // at kernel dispatch). Only accept this resolution when the
            // buffer is real; otherwise fall through to fresh allocation.
            if (base->Data) {
                Tensor resolved = *base;
                if (!ref.shape.empty() && shape_nelem(ref.shape) == static_cast<std::size_t>(base->nelem())) {
                    resolved = view_tensor(*base, ref.shape);
                }
                if (tid >= 0) {
                    mTensors[static_cast<std::size_t>(tid)] = resolved;
                    log_mlp_ensure("grad_fuzzy", &mTensors[static_cast<std::size_t>(tid)]);
                    return mTensors[static_cast<std::size_t>(tid)];
                }
                throw std::runtime_error("CompiledExecutor: ensure_output_tensor requires valid tensor_id for: " +
                                         ref.name);
            }
        }
    }

    if (!normalized_name.empty() && mCurrentGraph) {
        // Classifier-backed param-grad routing. Falls through for
        // ActivationGrad / AccumTemp / Scratch — those land in their own
        // storage via the Mapped path below.
        if (auto base = base_param_from_grad_kind(tid, *mCurrentGraph)) {
            bool accum = false;
            if (Tensor* grad = mGrads.get_param_grad(*base, accum)) {
                if (grad->Data) {
                    Tensor resolved = *grad;
                    if (!ref.shape.empty() && shape_nelem(ref.shape) == static_cast<std::size_t>(grad->nelem())) {
                        resolved = view_tensor(*grad, ref.shape);
                    }
                    if (tid >= 0) {
                        mTensors[static_cast<std::size_t>(tid)] = resolved;
                        log_mlp_ensure("param_grad", &mTensors[static_cast<std::size_t>(tid)]);
                        return mTensors[static_cast<std::size_t>(tid)];
                    }
                    return *grad;
                }
            }
        }
    }

    // DSL-driven aliasing: allow gradients to reuse existing activation buffers.
    if (mSlotRegistry && mSlotRegistry->has_dsl_layout() && !ref.name.empty()) {
        std::string base_name = strip_ssa_suffix(normalized_name);
        const bool is_grad_name = starts_with(base_name, "d_");
        std::string parse_name = is_grad_name ? base_name.substr(2) : base_name;
        int layer_idx = -1;
        std::string field;
        std::string lookup_name = base_name;
        if (parse_block_param(parse_name, layer_idx, field)) {
            const std::string base_field = strip_ssa_suffix(field);
            lookup_name = is_grad_name ? ("d_" + base_field) : base_field;
        }
        if (auto slot_entry = mSlotRegistry->lookup(lookup_name)) {
            if (!slot_entry->alias_of.empty()) {
                const std::string alias_field = slot_entry->alias_of;
                std::string alias_name = alias_field;
                if (layer_idx >= 0) {
                    // Reconstruct using the same naming convention as the source tensor
                    if (parse_name.rfind("layer", 0) == 0) {
                        alias_name = "layer" + std::to_string(layer_idx) + "." + alias_field;
                    } else {
                        alias_name = "blocks[" + std::to_string(layer_idx) + "]." + alias_field;
                    }
                }
                if (auto alias_entry = mSlotRegistry->lookup(alias_field)) {
                    TensorRef alias_ref;
                    alias_ref.name = alias_name;
                    alias_ref.layer_idx = layer_idx;
                    alias_ref.slot = alias_entry->slot;
                    alias_ref.shape = ref.shape;
                    alias_ref.dtype = ref.dtype;
                    // Resolve alias tensor_id from current graph
                    if (mCurrentGraph) {
                        alias_ref.tensor_id = mCurrentGraph->find_tensor_id(alias_name);
                    }
                    if (mSaveSet.find(alias_name) != mSaveSet.end()) {
                        alias_ref.slot = TensorSlot::Saved;
                    }
                    try {
                        Tensor& base = resolve_tensor(alias_ref);
                        Tensor view = ref.shape.empty() ? base : view_tensor(base, ref.shape);
                        if (tid >= 0) {
                            mTensors[static_cast<std::size_t>(tid)] = view;
                            log_mlp_ensure("slot_alias", &mTensors[static_cast<std::size_t>(tid)]);
                            return mTensors[static_cast<std::size_t>(tid)];
                        }
                        return base;
                    } catch (const std::exception&) {
                        // Fall through to normal allocation if alias resolution fails.
                    }
                }
            }
        }
    }

    // For pre-allocated slots, just return the tensor
    if (ref.slot != TensorSlot::Mapped) {
        Tensor& t = resolve_tensor(ref);
        if (!t.Data) {
            // `resolve_tensor` can return a slot-canonical `mTensors[tid]`
            // that was cleared by the `last_use` cleanup between
            // `populate_bwd_stack_bindings` and this call. When the canonical
            // tid's last use is at an op earlier than the current op — as
            // happens on Gemma4 where `d_blocks[L].qkv_rope` (canonical for
            // BlockDQKV) is last-used before `qkv_rope_backward` fires for
            // `d_blocks[L].qkv` — the Tensor comes back default-constructed
            // (Device=-1, Rank=0), which trips the temp_acquire device check.
            // Re-populate shape/dtype/device from the ref before acquiring.
            if (t.Device == -1 && !ref.shape.empty()) {
                int dev = 0;
                (void)cudaGetDevice(&dev);
                t.Device = dev;
                t.DType = ref.dtype;
                t.Rank = static_cast<int>(ref.shape.size());
                for (int i = 0; i < MAX_TENSOR_DIM; ++i) {
                    t.Sizes[i] = (i < t.Rank) ? ref.shape[i] : 1;
                }
            }
            mRunState.temp_acquire(t);
            mTemps.push_back(t);
        }
        if (!ref.shape.empty()) {
            Tensor view = view_tensor(t, ref.shape);
            if (tid >= 0) {
                mTensors[static_cast<std::size_t>(tid)] = view;
                log_mlp_ensure("prealloc_view", &mTensors[static_cast<std::size_t>(tid)]);
                return mTensors[static_cast<std::size_t>(tid)];
            }
            return t;  // tid < 0 should not happen for pre-allocated slots
        }
        log_mlp_ensure("prealloc_base", &t);
        return t;
    }

    // For mapped/temporary tensors, check flat vector first
    if (tid >= 0 && mTensors[static_cast<std::size_t>(tid)].Data) {
        if (debug_name) {
            const auto& t = mTensors[static_cast<std::size_t>(tid)];
            fprintf(stderr, "[DEBUG_DTYPE_RUNTIME] reuse tid=%d dtype=%s\n", tid, dtype_to_str(t.DType));
        }
        log_mlp_ensure("mapped_cached", &mTensors[static_cast<std::size_t>(tid)]);
        return mTensors[static_cast<std::size_t>(tid)];
    }

    Tensor t = mRunState.temp_alloc(ref.dtype, ref.shape, "t");

    // Zero gradient tensors to prevent stale values from accumulating.
    if (ref.is_gradient) {
        fill_zero(t, mRunState.MainStream);
    }

    mTemps.push_back(t);
    if (tid >= 0) {
        mTensors[static_cast<std::size_t>(tid)] = t;
        if (debug_name) {
            fprintf(stderr, "[DEBUG_DTYPE_RUNTIME] alloc tid=%d dtype=%s\n", tid, dtype_to_str(t.DType));
        }
        log_mlp_ensure("mapped_alloc", &mTensors[static_cast<std::size_t>(tid)]);
        return mTensors[static_cast<std::size_t>(tid)];
    }
    throw std::runtime_error("CompiledExecutor: ensure_output_tensor requires valid tensor_id for: " + ref.name);
}

}  // namespace dsl
