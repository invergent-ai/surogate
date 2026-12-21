// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// DSL Graph executor (DSL-driven).

#include "runtime/executor/graph_executor.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/buffer_plan.h"
#include "runtime/executor/compiled_ops.h"
#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/executor/op_registry.h"
#include "runtime/executor/glm_decode_state.h"
#include "runtime/dsl/dsl_grad_store.h"
#include "runtime/dsl/dsl_runtime.h"
#include "runtime/dsl/tensor_role.h"
#include "runtime/dsl/tensor_slot_dispatch.h"
#include "runtime/dsl/dsl_weight_manager.h"
#include "runtime/executor/graph_executor_internal.h"
#include "runtime/executor/graph_executor_tensors.h"
#include "runtime/executor/graph_executor_utils.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <sstream>

#include <cuda_fp16.h>
#include "runtime/core/fp8_scaling_state.h"
#include "runtime/core/fp8_scaling_config.h"
#include "runtime/lora/lora_model_utils.h"
#include "runtime/lora/lora_run_state.h"
#include "runtime/core/matmul_context.h"
#include "runtime/core/model_config.h"
#include "runtime/training/runtime_options.h"
#include "utilities/comm.h"
#include "utilities/allocator.h"
#include "utilities/dtype.h"
#include "utilities/tensor.h"
#include "utilities/utils.h"
#include "kernels/kernels.h"
#include "kernels/decode_sampling.h"
#include "recipes/nvfp4/nvfp4_recipe.h"

namespace dsl {
namespace {

inline std::size_t align_up_bytes(std::size_t value, std::size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

// trace_or_execute_cuda_graph_with_stack is now in graph_executor_utils.h

inline bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
        return false;
    }
    return status != cudaStreamCaptureStatusNone;
}

inline bool is_capture_unsafe_op_type(CompiledOpType type) {
    switch (type) {
        // MoE routing / grouped GEMM rely on per-step host metadata and dynamic routing.
        // (MoESigmoid/MoESoftmax are plain element-wise kernels reused by non-MoE
        // models like Qwen3.5; they're capture-safe and intentionally excluded.)
        case CompiledOpType::MoETopK:
        case CompiledOpType::MoEPermute:
        case CompiledOpType::MoEGroupedGemm:
        case CompiledOpType::MoEGroupedGemmGateUp:
        case CompiledOpType::MoEGroupedGemmDown:
        case CompiledOpType::MoEUnpermute:
        case CompiledOpType::MoEExpertBiasAdd:
        case CompiledOpType::MoETopKBackward:
        case CompiledOpType::MoEPermuteBackward:
        case CompiledOpType::MoEGroupedGemmBackward:
        case CompiledOpType::MoEGroupedGemmGateUpBackward:
        case CompiledOpType::MoEGroupedGemmDownBackward:
        case CompiledOpType::MoEUnpermuteBackward:
        case CompiledOpType::MoEExpertBiasAddBackward:
        // EP ops perform per-step host-side split/reorder bookkeeping.
        case CompiledOpType::EpDispatch:
        case CompiledOpType::EpCombine:
        case CompiledOpType::EpDispatchBackward:
        case CompiledOpType::EpCombineBackward:
        // Qwen4 QSA / NemoChonk DSA: the route reads per-window host state; the indexer projection refuses capture.
        case CompiledOpType::QsaSelect:
        case CompiledOpType::NemochonkDsaSelect: return true;
        default: return false;
    }
}

inline bool graph_has_capture_unsafe_ops(const CompiledGraph* g) {
    if (!g) {
        return false;
    }
    for (const auto& op : g->ops) {
        if (is_capture_unsafe_op_type(op.type)) {
            return true;
        }
    }
    return false;
}

inline bool env_flag_enabled(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw) return false;
    std::string value(raw);
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

inline void sync_event_if_not_capturing(cudaEvent_t event, cudaStream_t stream) {
    if (!stream_is_capturing(stream)) {
        CUDA_CHECK(cudaEventSynchronize(event));
    }
}

inline void record_event_if_not_capturing(cudaEvent_t event, cudaStream_t stream) {
    if (!stream_is_capturing(stream)) {
        CUDA_CHECK(cudaEventRecord(event, stream));
    }
}

void reduce_loss(DslRunState& rs, long B, long T, NCCLCommunicator& comm) {
    deterministic_sum(rs.Losses.template get<float>(), rs.Losses.template get<float>(), B * T, rs.MainStream);
    comm.reduce_loss(rs.Losses.template get<float>(), rs.MainStream);
    CUDA_CHECK(cudaMemcpyAsync(rs.LossHost,
                               rs.Losses.template get<float>(),
                               sizeof(float),
                               cudaMemcpyDeviceToHost,
                               rs.MainStream));
}

void add_bias_tensor(Tensor& out, const Tensor& bias, int B, int T, int OC, cudaStream_t stream) {
    if (out.DType != bias.DType) {
        throw std::runtime_error("DSL graph executor: bias_add dtype mismatch");
    }
    if (out.DType == ETensorDType::BF16) {
        add_bias(out.get<nv_bfloat16>(), bias.get<nv_bfloat16>(), B, T, OC, stream);
        return;
    }
    if (out.DType == ETensorDType::FP32) {
        add_bias(out.get<float>(), bias.get<float>(), B, T, OC, stream);
        return;
    }
    throw std::runtime_error("DSL graph executor: bias_add unsupported dtype");
}

Tensor recompute_lora_rmsnorm(modules::LoRARunState& lora_rs,
                              const Tensor& residual,
                              const Tensor& weight,
                              float eps,
                              int B,
                              int T,
                              int C,
                              cudaStream_t stream) {
    if (!lora_rs.recompute_ln.Data || !lora_rs.recompute_rstd.Data) {
        throw std::runtime_error("DSL graph executor: LoRA recompute buffers not allocated");
    }
    rmsnorm_forward(lora_rs.recompute_ln, lora_rs.recompute_rstd, residual, weight, nullptr, eps, B, T, C, stream);
    return lora_rs.recompute_ln;
}

// ---------------------------------------------------------------------------
// Debug tensor dump helpers (env-driven, for onboarding / forward-match tests)
// ---------------------------------------------------------------------------

std::string debug_dump_sanitize(const std::string& name) {
    std::string result;
    result.reserve(name.size());
    for (char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.') {
            result += c;
        } else {
            result += '_';
        }
    }
    return result;
}

/// Where rank `rank` writes its debug dumps: the configured directory for rank 0 (and single-GPU
/// runs), `<dir>/rank<r>` otherwise. Every rank dumps the same tensor names, and a shared
/// directory kept whichever rank wrote last, so a multi-GPU dump mixed rows of different ranks.
static std::string rank_dump_dir(const char* dir, int rank) {
    std::string out(dir);
    if (rank > 0) {
        out += "/rank" + std::to_string(rank);
        std::error_code ec;
        std::filesystem::create_directories(out, ec);
    }
    return out;
}

void debug_dump_tensor(const std::string& name, const Tensor& t, const std::string& dump_dir, cudaStream_t stream) {
    if (!t.Data || t.nelem() <= 0) {
        return;
    }
    const std::string safe = debug_dump_sanitize(name);
    const std::size_t nelem = static_cast<std::size_t>(t.nelem());
    std::vector<float> host_data(nelem);

    if (t.DType == ETensorDType::FP32) {
        CUDA_CHECK(cudaMemcpy(host_data.data(), t.Data, nelem * sizeof(float), cudaMemcpyDeviceToHost));
    } else if (t.DType == ETensorDType::BF16) {
        std::vector<uint16_t> bf16_data(nelem);
        CUDA_CHECK(cudaMemcpy(bf16_data.data(), t.Data, nelem * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < nelem; ++i) {
            uint32_t bits = static_cast<uint32_t>(bf16_data[i]) << 16;
            float val;
            std::memcpy(&val, &bits, sizeof(float));
            host_data[i] = val;
        }
    } else if (t.DType == ETensorDType::FP16) {
        std::vector<uint16_t> fp16_data(nelem);
        CUDA_CHECK(cudaMemcpy(fp16_data.data(), t.Data, nelem * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < nelem; ++i) {
            __half h;
            std::memcpy(&h, &fp16_data[i], sizeof(__half));
            host_data[i] = __half2float(h);
        }
    } else if (t.DType == ETensorDType::INT32) {
        std::vector<int32_t> indices(nelem);
        CUDA_CHECK(cudaMemcpy(indices.data(), t.Data, nelem * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::transform(indices.begin(), indices.end(), host_data.begin(), [](int32_t value) { return float(value); });
    } else {
        // Unsupported dtype for dump — skip silently
        return;
    }

    // Write binary data
    const std::string bin_path = dump_dir + "/" + safe + ".bin";
    FILE* bin_f = std::fopen(bin_path.c_str(), "wb");
    if (bin_f) {
        std::fwrite(host_data.data(), sizeof(float), nelem, bin_f);
        std::fclose(bin_f);
    }

    // Write JSON metadata
    const std::string json_path = dump_dir + "/" + safe + ".json";
    FILE* json_f = std::fopen(json_path.c_str(), "w");
    if (json_f) {
        std::fprintf(json_f, "{\"name\": \"%s\", \"dtype\": \"float32\", \"shape\": [", name.c_str());
        for (int i = 0; i < t.Rank; ++i) {
            std::fprintf(json_f, "%ld%s", t.Sizes[i], (i + 1 < t.Rank) ? ", " : "");
        }
        std::fprintf(json_f, "]}\n");
        std::fclose(json_f);
    }
}

std::vector<std::string> debug_dump_parse_tensor_list(const char* env_val) {
    std::vector<std::string> names;
    if (!env_val || !*env_val) {
        return names;
    }
    std::string s(env_val);
    std::size_t pos = 0;
    while (pos < s.size()) {
        auto next = s.find(',', pos);
        if (next == std::string::npos) {
            next = s.size();
        }
        std::string tok = s.substr(pos, next - pos);
        // Trim whitespace
        while (!tok.empty() && tok.front() == ' ')
            tok.erase(tok.begin());
        while (!tok.empty() && tok.back() == ' ')
            tok.pop_back();
        if (!tok.empty()) {
            names.push_back(std::move(tok));
        }
        pos = next + 1;
    }
    return names;
}

const std::vector<std::string>& debug_dump_tensor_list() {
    // SUROGATE_DEBUG_DUMP_TENSORS, parsed, cached, and re-parsed only when the env
    // value actually changes.
    //
    // The parse must be cached: the layer hook fires 70-700x per multi-step run and
    // re-splitting the comma-separated list every call would be ~500k tiny
    // allocations. But caching it in a plain function-local `static` froze the list
    // for the whole PROCESS -- so a second configuration in the same process (a
    // second test module, or any caller that re-points the dump set) silently kept
    // the first one's tensors, and if the variable was unset at first call dumping
    // never worked again. That made the onboarding tests order-dependent.
    //
    // thread_local, not static: the dump hooks run on one worker thread per GPU,
    // which would otherwise race on the cache.
    thread_local std::string cached_env;
    thread_local std::vector<std::string> cached_names;
    thread_local bool primed = false;

    const char* env_val = std::getenv("SUROGATE_DEBUG_DUMP_TENSORS");
    const std::string current = env_val ? env_val : "";
    if (!primed || current != cached_env) {
        cached_env = current;
        cached_names = debug_dump_parse_tensor_list(env_val);
        primed = true;
    }
    return cached_names;
}

}  // namespace

GraphExecutor::GraphExecutor(const Module& module,
                             DslRunState& run_state,
                             DslParamStore& weights,
                             DslGradStore& grads,
                             const modules::ModelConfig& config,
                             const RuntimeOptions& options,
                             const GraphExecutorOptions& exec_options)
    : mModule(module),
      mRunState(run_state),
      mWeights(weights),
      mGrads(grads),
      mConfig(config),
      mOptions(options),
      mForward(module.forward ? &module.forward.value() : nullptr),
      mBackward(nullptr) {
    mGraphsEnabled = options.UseCudaGraphs;
    mBackwardGraphsEnabled = mGraphsEnabled;
    // Enable per-layer CUDA graphs (more fine-grained than whole-graph capture)
    mPerLayerGraphsEnabled = options.UseCudaGraphs && run_state.per_layer_graphs_enabled();
    init(exec_options);
}

std::vector<DecodeCacheSpec> GraphExecutor::decode_cache_specs() const {
    if (!mCompiledForward) throw std::logic_error("Decode cache planning requires a compiled training graph");
    std::vector<DecodeCacheSpec> result{{-1, "sampling_counts", ETensorDType::INT32, {mConfig.VocabSize}, 0}};
    // Cache geometry follows operators and resolved tensor shapes, never model
    // names. This includes mixed attention/recurrent layers and expert models.
    for (const auto& op : mCompiledForward->ops) {
        const int layer = op_layer_idx(op);
        auto shape = [&](int input) {
            const auto& ref = op.inputs.at(input);
            if (!ref.shape.empty()) return ref.shape;
            const auto tensor = mWeights.template_tensor(ref.name);
            return std::vector<long>(tensor.Sizes.begin(), tensor.Sizes.begin() + tensor.Rank);
        };
        auto add = [&](const char* name, ETensorDType dtype, std::vector<long> dims, int divisor = 0, int window = 0) {
            for (const auto& previous : result) {
                if (previous.layer != layer || previous.name != name) continue;
                if (previous.dtype != dtype || previous.shape != dims || previous.row_divisor != divisor ||
                    previous.window != window)
                    throw std::logic_error("Conflicting decode cache geometry for " + std::string(name));
                return;
            }
            result.push_back({layer, name, dtype, std::move(dims), divisor, window});
        };
        switch (op.type) {
            case CompiledOpType::FlashAttention: {
                auto qkv = Tensor::from_pointer(nullptr, 0, ETensorDType::BF16, shape(0));
                int hq = mConfig.NumQueryHeads, hk = mConfig.NumKeyValHeads;
                int d = derive_head_size(qkv, hq, hk, mConfig.head_size());
                resolve_attn_head_dims(mRunState.runtime_config(), layer, qkv, hq, hk, d);
                int window = op.attrs.window_size;
                if (window <= 0 && mConfig.use_sliding_window && mConfig.is_sliding_layer(layer))
                    window = mConfig.sliding_window_size;
                add("attention_kv", ETensorDType::BF16, {2L * hk * d}, 1, window);
                break;
            }
            case CompiledOpType::MambaConv1d: {
                auto w = shape(1);
                if (w.at(1) > 1) add("convolution", ETensorDType::BF16, {w[0], w[1] - 1});
                break;
            }
            case CompiledOpType::GlmCausalConv1d: {
                auto w = shape(1);
                add("convolution", ETensorDType::BF16, {w.at(0), w.at(2) - 1});
                break;
            }
            case CompiledOpType::ChunkGatedDeltaRule: {
                auto q = shape(0), v = shape(2);
                add("delta_state", ETensorDType::FP32, {1, q.at(2), q.at(3), v.at(3)});
                break;
            }
            case CompiledOpType::KimiDeltaRule: {
                auto q = shape(0);
                add("kda_state", ETensorDType::FP32, {1, q.at(2), q.at(3), q.at(3)});
                break;
            }
            case CompiledOpType::GlmDsaIndexer: {
                const auto d = shape(0).at(3), pool = shape(6).at(0);
                add("index_keys", ETensorDType::BF16, {d}, 1);
                add("index_gate", ETensorDType::BF16, {d}, 1);
                add("index_positions", ETensorDType::INT32, {1}, 1);
                add("index_pooled", ETensorDType::BF16, {d}, pool);
                add("index_ends", ETensorDType::INT32, {1}, pool);
                break;
            }
            case CompiledOpType::GlmDsaAttention:
                if (op.inputs.size() != 4)
                    throw std::logic_error("Paged sparse decode requires its latent projection in the graph");
                add("mla_latent", ETensorDType::BF16, {shape(3).at(1)}, 1);
                break;
            default: break;
        }
    }
    return result;
}

struct GraphExecutor::DecodeVariant {
    long batch = 0, sequence = 0;
    std::uint64_t last_use = 0, calls = 0;
    std::shared_ptr<DecodePagePool> pool;
    std::size_t reserved_bytes = 0;
    PhaseArenas arenas;
    std::unique_ptr<CompiledGraph> graph;
    std::unique_ptr<CompiledExecutor> executor;
    ~DecodeVariant() {
        executor.reset();  // Destroy captures before their storage.
        dsl::release_phase_arenas(arenas);
        if (pool) pool->workspace_bytes -= reserved_bytes;
    }
};

void GraphExecutor::prepare_decode(long B, long T, int capacity, const std::shared_ptr<DecodePagePool>& pool) {
    mDecodeBudget = pool;
    prepare_decode_variant(B, T, capacity);
}

bool GraphExecutor::evict_decode_workspace() {
    if (mDecodeVariants.empty()) return false;
    CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));
    auto oldest = std::min_element(mDecodeVariants.begin(), mDecodeVariants.end(), [](const auto& a, const auto& b) {
        return a->last_use < b->last_use;
    });
    mDecodeVariants.erase(oldest);
    ++mDecodeEvictions;
    return true;
}

GraphExecutor::DecodeVariant& GraphExecutor::prepare_decode_variant(long B, long T, int capacity) {
    auto& rs = mRunState;
    if (!mDecodeCompiler)
        mDecodeCompiler = std::make_unique<GraphCompiler>(mModule, mConfig, mOptions, mWeights, mGrads);
    DecodeVariant* variant = nullptr;
    for (auto& entry : mDecodeVariants)
        if (entry->batch == B && entry->sequence == T) variant = entry.get();
    if (!variant) {
        // Bound activation/capture memory even when prompts use many shapes.
        constexpr std::size_t max_variants = 8;
        if (mDecodeVariants.size() == max_variants) {
            evict_decode_workspace();
        }
        auto entry = std::make_unique<DecodeVariant>();
        entry->batch = B;
        entry->sequence = T;
        mDecodeCompiler->reset_tid_namespace();
        entry->graph = std::make_unique<CompiledGraph>(mDecodeCompiler->compile(*mForward, B, T, false));
        auto& graph = *entry->graph;
        CompiledGraph no_backward;
        finalize_save_for_bwd(graph, no_backward, std::unordered_set<std::string>{}, false);
        graph.compute_layer_segments(true);
        dsl::compute_arena_sizes(entry->arenas, graph, no_backward, mConfig.NumLayers);
        entry->arenas.persistent_bytes = entry->arenas.accumulator_bytes = 0;
        // The trainer already owns its temporary stack. Reuse it when it
        // covers this shape; otherwise allocate a decode-owned stack before
        // any request executes. Size history-dependent work at full capacity
        // so captured stack addresses never need to change as pages grow.
        // Forward groups have different operand layouts from backward groups.
        // Conservatively sum their live outputs and registered operator scratch
        // per layer; clamp private MLP intermediates to their actual tile rows.
        long peak = 0, live = 0;
        for (std::size_t index = 0; index < graph.ops.size(); ++index) {
            const auto& op = graph.ops[index];
            const MlpTileGroup* tile = nullptr;
            for (const auto& group : graph.mlp_tile_groups)
                if (index >= group.start_op_idx && index <= group.end_op_idx) tile = &group;
            for (const auto& ref : op.outputs) {
                if (ref.shape.empty()) continue;
                long elements = 1;
                for (long d : ref.shape)
                    elements *= d;
                if (tile && graph.mlp_tile_internal_tids.count(ref.tensor_id)) {
                    const long rows =
                        std::min(B * T * (tile->grouped_experts ? rs.buffer_plan().TopK : 1), rs.buffer_plan().C);
                    elements = std::min(elements, rows * ref.shape.back());
                }
                // Tiled expert dispatch also uses conversion/LoRA temporaries.
                live += align_stack_bytes(elements * get_dtype_size(ref.dtype)) * (tile ? 4 : 1);
            }
            if (!tile)
                if (const auto* desc = OpRegistry::instance().find(op.type); desc && desc->stack_bound_fn)
                    live += desc->stack_bound_fn(op, rs.buffer_plan());
            peak = std::max(peak, live);
            if (op.layer_end >= 0) live = 0;
        }
        long scratch = 0;
        for (const auto& op : graph.ops) {
            auto aligned = [](long n) {
                return align_stack_bytes(n);
            };
            if (op.type == CompiledOpType::FlashAttention) {
                auto qkv = Tensor::from_pointer(nullptr, 0, ETensorDType::BF16, op.inputs[0].shape);
                int hq = mConfig.NumQueryHeads, hk = mConfig.NumKeyValHeads;
                int d = derive_head_size(qkv, hq, hk, mConfig.head_size());
                resolve_attn_head_dims(rs.runtime_config(), op_layer_idx(op), qkv, hq, hk, d);
                scratch =
                    std::max(scratch,
                             aligned(B * T * hq * ((capacity + DecodePageRows - 1) / DecodePageRows) * (d + 2) * 4));
            } else if (op.type == CompiledOpType::GlmDsaIndexer) {
                const auto& shape = op.inputs[0].shape;
                long p = op.inputs[6].shape[0];
                scratch = std::max(scratch,
                                   aligned(GlmDsaKernels::indexer_workspace_bytes(B,
                                                                                  T,
                                                                                  capacity,
                                                                                  shape[3],
                                                                                  p,
                                                                                  op.outputs[0].shape[2] / p)));
            } else if (op.type == CompiledOpType::GlmDsaAttention) {
                const auto& shape = op.inputs[0].shape;
                const long hd = shape[2] / 3 * shape[3], rank = op.inputs[3].shape[1];
                const long slots =
                    std::min<long>(B * T, GlmDsaKernels::DecodeQueryTile) * std::max<long>(1, op.inputs[1].shape[2]);
                scratch = std::max(scratch,
                                   aligned(slots * rank * 2) + aligned(slots * 2 * hd * 2) + aligned(128 * 2 * hd * 2) +
                                       aligned(slots * 4) + aligned(B * T * shape[2] / 3 * 4));
            } else if (op.type == CompiledOpType::KimiDeltaRule) {
                const auto& shape = op.inputs[0].shape;
                scratch = std::max(scratch, aligned(B * shape[2] * shape[3] * shape[3] * 4));
            } else if (op.type == CompiledOpType::MambaConv1d) {
                const auto& shape = op.inputs[0].shape;
                scratch = std::max(scratch, 2 * aligned(B * shape[1] * (T + op.inputs[1].shape[1] - 1) * 2));
            } else if (op.type == CompiledOpType::FusedLMHeadLoss) {
                scratch = std::max(scratch,
                                   aligned(B * mConfig.VocabSize * 4) + aligned(B * op.inputs[1].shape[1] * 4) +
                                       aligned(B * 4));
            }
        }
        peak += scratch + (1 << 20);
        if (peak > rs.Stack.capacity()) entry->arenas.unified_stack_bytes = peak;
        auto& arenas = entry->arenas;
        const auto bytes = arenas.persistent_activation_bytes + arenas.model_scope_persistent_bytes +
                           arenas.fwd_stack_bytes + arenas.bwd_stack_bytes + arenas.save_for_bwd_bytes +
                           arenas.unified_stack_bytes + arenas.bwd_cross_layer_bytes + arenas.moe_saved_bytes;
        entry->pool = mDecodeBudget;
        if (entry->pool) {
            while (true) {
                try {
                    entry->pool->charge_workspace(bytes);
                    break;
                } catch (const DecodeCapacityError&) {
                    if (!evict_decode_workspace()) throw;
                }
            }
            entry->reserved_bytes = bytes;
        }
        while (true) {
            try {
                dsl::allocate_phase_arenas(arenas);
                break;
            } catch (const cuda_error& error) {
                if (error.code != cudaErrorMemoryAllocation || !evict_decode_workspace()) throw;
                cudaGetLastError();
            }
        }
        entry->executor = std::make_unique<CompiledExecutor>(rs, mWeights, mGrads, mConfig, mOptions);
        auto* executor = entry->executor.get();
        executor->set_schema_hook_registry(mSchemaHookRegistry);
        if (mOptions.TrainingRecipe) executor->set_recipe(mOptions.TrainingRecipe.get());
        executor->resize_segment_graphs(graph, no_backward);
        auto dump_decode = [this, executor](const std::vector<std::string>& names, int layer) {
            const char* dir = std::getenv("SUROGATE_DEBUG_DUMP_DIR");
            if (!dir || !*dir) return;
            const std::string prefix = "blocks[" + std::to_string(layer) + "].";
            for (const auto& name : names) {
                if (layer >= 0 && name.rfind(prefix, 0) != 0) continue;
                if (const Tensor* t = executor->try_get_tensor(name); t && t->Data) {
                    CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));
                    debug_dump_tensor("decode_" + name, *t, dir, mRunState.MainStream);
                }
            }
        };
        executor->set_debug_dump_fn(dump_decode);
        executor->set_debug_dump_layer_fn([dump_decode](int layer) { dump_decode(debug_dump_tensor_list(), layer); });
        variant = entry.get();
        mDecodeVariants.push_back(std::move(entry));
        ++mDecodeCompilations;
    }
    variant->last_use = ++mDecodeClock;
    return *variant;
}

std::unordered_map<std::string, std::int64_t> GraphExecutor::decode_execution_stats() const {
    std::unordered_map<std::string, std::int64_t> stats{{"compiled_decode_shapes", mDecodeCompilations},
                                                        {"resident_decode_shapes", mDecodeVariants.size()},
                                                        {"decode_shape_evictions", mDecodeEvictions},
                                                        {"decode_graph_captures", 0},
                                                        {"decode_graph_replays", 0}};
    for (const auto& variant : mDecodeVariants) {
        const auto [captures, replays] = variant->executor->forward_segment_stats();
        stats["decode_graph_captures"] += captures;
        stats["decode_graph_replays"] += replays;
    }
    return stats;
}

GraphExecutor::~GraphExecutor() {
    mDecodeVariants.clear();
    // Stack arena (if rebased) is owned by DslRunState — adopted buffer
    // persists past this destructor and is cudaFree'd in ~DslRunState.
    // release_phase_arenas below skips unified_stack_ptr because ownership
    // was transferred (the pointer is null in mPhaseArenas after adopt).
    dsl::release_phase_arenas(mPhaseArenas);
    // Clean up CUDA graphs
    if (mForwardGraph) {
        cudaGraphExecDestroy(mForwardGraph);
        mForwardGraph = nullptr;
    }
    for (auto& graph : mBackwardGraph) {
        if (graph) {
            cudaGraphExecDestroy(graph);
            graph = nullptr;
        }
    }
    // Clean up prefetch event
    if (mPrefetchEvent) {
        cudaEventDestroy(mPrefetchEvent);
        mPrefetchEvent = nullptr;
    }
    // Clean up document masking GPU buffer
    if (mCuSeqlensGpu) {
        cudaFree(mCuSeqlensGpu);
        mCuSeqlensGpu = nullptr;
    }
}

void GraphExecutor::set_lora_state(const modules::ModularLoRAConfig* config,
                                   modules::ModularLoRAWeightsManager* weights,
                                   modules::ModularLoRAGradsManager* grads,
                                   modules::LoRARunState* run_state) {
    mLoRAConfig = config;
    mLoRAWeights = weights;
    mLoRAGrads = grads;
    mLoRARunState = run_state;
    if (mCompiledExecutor) {
        mCompiledExecutor->set_lora_state(mLoRAConfig, mLoRAWeights, mLoRAGrads, mLoRARunState);
    }
}

void GraphExecutor::set_weight_manager(DslWeightManager* weight_manager) {
    mWeightManager = weight_manager;
    if (mCompiledExecutor) {
        mCompiledExecutor->set_weight_manager(mWeightManager);
    }
}

void GraphExecutor::reset_cuda_graphs() {
    // Reset whole-graph captures
    if (mForwardGraph) {
        (void)cudaGraphExecDestroy(mForwardGraph);
        mForwardGraph = nullptr;
    }
    for (auto& g : mBackwardGraph) {
        if (g) {
            (void)cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    // Reset per-layer graphs in run state
    mRunState.reset_cuda_graphs();
    // Reset split-attention segment graphs
    if (mCompiledExecutor) {
        mCompiledExecutor->reset_segment_graphs();
    }
}

void GraphExecutor::init(const GraphExecutorOptions& options) {
    if (!mForward) {
        throw std::runtime_error("DSL graph executor: module missing forward graph");
    }

    // Check if module has explicit backward graph
    if (mModule.backward.has_value()) {
        mBackward = &mModule.backward.value();
    } else if (options.auto_backward) {
        // Derive backward graph automatically using autodiff
        DeriveBackwardOptions derive_opts;
        derive_opts.loss_name = options.loss_name;
        derive_opts.auto_save = true;
        derive_opts.accumulate_grads = true;

        try {
            mDerivedBackward = derive_backward_graph(*mForward, derive_opts);
            mBackward = &mDerivedBackward.value();

            // Merge auto-computed saves with forward.save, but filter out graph outputs
            // and any profile-provided exclusions.
            std::unordered_set<std::string> save_set(mForward->save.begin(), mForward->save.end());
            for (const auto& s : mDerivedBackward->save) {
                save_set.insert(s);
            }
            // Remove graph outputs - they don't need to be saved for backward
            for (const auto& [name, _] : mForward->outputs) {
                save_set.erase(name);
            }
            for (const auto& name : options.excluded_save_tensors) {
                save_set.erase(name);
            }
            mSaveList.assign(save_set.begin(), save_set.end());
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("DSL graph executor: autodiff failed: ") + e.what());
        }
    }

    mViewSources.clear();
    mViewSourcesReverse.clear();
    mEmbeddingOutputs.clear();
    if (mForward) {
        for (const auto& op : mForward->operations) {
            const std::string& op_type =
                (op.kernel_type.empty() || op.kernel_type == "custom") ? op.name : op.kernel_type;
            if ((op_type == "view" || op_type == "reshape") && !op.outputs.empty() && !op.inputs.empty()) {
                const std::string& out = op.outputs.at(0);
                const std::string& in = op.inputs.at(0);
                mViewSources.emplace(out, in);
                mViewSourcesReverse.emplace(in, out);
            }
            if (op_type == "embedding" && !op.outputs.empty()) {
                mEmbeddingOutputs.push_back(op.outputs.at(0));
            }
        }
    }

    if (!mBackward) {
        throw std::runtime_error(
            "DSL graph executor: module missing backward graph (set auto_backward=true to derive automatically)");
    }

    auto is_noncapturable_op = [&](const Operation& op) {
        const std::string& op_type = (op.kernel_type.empty() || op.kernel_type == "custom") ? op.name : op.kernel_type;
        const bool is_embedding_bwd = (op_type == "embedding_backward" || op_type == "encoder_backward" ||
                                       op.name == "embedding_backward" || op.name == "encoder_backward");
        return is_embedding_bwd;
    };

    if (mBackward) {
        const auto& ops = mBackward->operations;
        const std::size_t op_count = ops.size();
        std::vector<char> noncapturable(op_count, 0);
        bool has_noncapturable = false;

        for (std::size_t idx = 0; idx < op_count; ++idx) {
            if (is_noncapturable_op(ops[idx])) {
                noncapturable[idx] = 1;
                has_noncapturable = true;
            }
        }

        if (has_noncapturable && op_count > 1) {
            std::unordered_map<std::string, std::size_t> producer;
            producer.reserve(op_count * 2);
            for (std::size_t idx = 0; idx < op_count; ++idx) {
                for (const auto& out : ops[idx].outputs) {
                    if (!out.empty()) {
                        producer[out] = idx;
                    }
                }
            }

            std::unordered_set<std::string> param_grad_outputs;
            param_grad_outputs.reserve(mGrads.param_names().size());
            for (const std::string& param_name : mGrads.param_names()) {
                param_grad_outputs.insert("d_" + param_name);
            }
            auto is_param_grad = [&](const std::string& name) {
                return param_grad_outputs.find(name) != param_grad_outputs.end();
            };

            std::vector<char> core(op_count, 0);
            for (std::size_t idx = 0; idx < op_count; ++idx) {
                bool has_output = false;
                bool all_param_grads = true;
                for (const auto& out : ops[idx].outputs) {
                    if (out.empty()) {
                        continue;
                    }
                    has_output = true;
                    if (!is_param_grad(out)) {
                        all_param_grads = false;
                        break;
                    }
                }
                if (!has_output || !all_param_grads) {
                    core[idx] = 1;
                }
            }

            std::vector<std::size_t> stack;
            stack.reserve(op_count);
            for (std::size_t idx = 0; idx < op_count; ++idx) {
                if (core[idx]) {
                    stack.push_back(idx);
                }
            }
            while (!stack.empty()) {
                std::size_t idx = stack.back();
                stack.pop_back();
                for (const auto& inp : ops[idx].inputs) {
                    if (inp.empty()) {
                        continue;
                    }
                    auto it = producer.find(inp);
                    if (it == producer.end()) {
                        continue;
                    }
                    std::size_t prod_idx = it->second;
                    if (!core[prod_idx]) {
                        core[prod_idx] = 1;
                        stack.push_back(prod_idx);
                    }
                }
            }

            // Only the parameter-gradient ops from the first non-capturable op on move to the tail. Those
            // before it stay where autodiff put them, inside their layer: per-layer gradient streaming
            // (cpu_training, offloaded gradients) hands a layer's gradients off at the layer's end, so an
            // op that finishes a layer's gradient (e.g. the view of a conv weight's gradient back to the
            // weight's shape) must run before it. Moved to the tail, it wrote after the hand-off and the
            // gradient was lost.
            std::size_t first_noncapturable = 0;
            while (!noncapturable[first_noncapturable]) {
                ++first_noncapturable;
            }
            for (std::size_t idx = 0; idx < first_noncapturable; ++idx) {
                core[idx] = 1;
            }

            std::size_t tail_count = 0;
            for (std::size_t idx = 0; idx < op_count; ++idx) {
                if (!core[idx]) {
                    ++tail_count;
                }
            }

            if (tail_count > 0 && tail_count < op_count) {
                Graph* mutable_backward = mDerivedBackward ? &mDerivedBackward.value() : nullptr;
                if (!mutable_backward) {
                    mReorderedBackward = *mBackward;
                    mutable_backward = &mReorderedBackward.value();
                    mBackward = mutable_backward;
                }
                auto& mutable_ops = mutable_backward->operations;
                std::vector<Operation> reordered;
                reordered.reserve(op_count);
                for (std::size_t idx = 0; idx < op_count; ++idx) {
                    if (core[idx]) {
                        reordered.push_back(mutable_ops[idx]);
                    }
                }
                for (std::size_t idx = 0; idx < op_count; ++idx) {
                    if (!core[idx]) {
                        reordered.push_back(mutable_ops[idx]);
                    }
                }
                mutable_ops.swap(reordered);
            }
        }
    }

    // Backward CUDA graphs are not compatible with ops that sync on other streams.
    // If we encounter such ops, capture only the prefix and run the tail uncaptured.
    mBackwardGraphCapturable = true;
    mBackwardGraphCut = mBackward ? mBackward->operations.size() : 0;
    if (mBackward) {
        for (std::size_t idx = 0; idx < mBackward->operations.size(); ++idx) {
            if (is_noncapturable_op(mBackward->operations[idx])) {
                mBackwardGraphCapturable = false;
                mBackwardGraphCut = idx;
                break;
            }
        }
    }
    mBackwardGraphsEnabled = mGraphsEnabled && mBackwardGraphCut > 0;

    // If we didn't derive backward (using explicit backward from module), use forward.save
    if (mSaveList.empty()) {
        mSaveList = mForward->save;
    }

    // Initialize forward plan storage (one per layer)
    if (mForwardPlan.size() != static_cast<std::size_t>(mConfig.NumLayers)) {
        mForwardPlan.resize(static_cast<std::size_t>(mConfig.NumLayers));
    }

    // Initialize compiled execution
    init_compiled_execution();
}

void GraphExecutor::reset_forward_plan() {
    if (mForwardPlan.size() != static_cast<std::size_t>(mConfig.NumLayers)) {
        mForwardPlan.resize(static_cast<std::size_t>(mConfig.NumLayers));
    }
    for (auto& plan : mForwardPlan) {
        plan.qkv = {};
        plan.out_proj = {};
        plan.mlp_up = {};
        plan.mlp_down = {};
        plan.attn = {};
    }
}

void GraphExecutor::record_matmul_plan(int layer_idx, modules::MatmulOp op, const MatmulForwardPlan& plan) {
    if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= mForwardPlan.size()) {
        return;
    }
    auto& layer_plan = mForwardPlan[static_cast<std::size_t>(layer_idx)];
    switch (op) {
        case modules::MatmulOp::QKV: layer_plan.qkv = plan; break;
        case modules::MatmulOp::AttnOut: layer_plan.out_proj = plan; break;
        case modules::MatmulOp::MLPUp: layer_plan.mlp_up = plan; break;
        case modules::MatmulOp::MLPDown: layer_plan.mlp_down = plan; break;
        default: break;
    }
}

void GraphExecutor::record_attn_plan(int layer_idx, const AttnForwardPlan& plan) {
    if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= mForwardPlan.size()) {
        return;
    }
    mForwardPlan[static_cast<std::size_t>(layer_idx)].attn = plan;
}

const LayerForwardPlan* GraphExecutor::forward_plan(int layer_idx) const {
    if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= mForwardPlan.size()) {
        return nullptr;
    }
    return &mForwardPlan[static_cast<std::size_t>(layer_idx)];
}

void GraphExecutor::init_compiled_execution() {
    mCompiler = std::make_unique<GraphCompiler>(mModule, mConfig, mOptions, mWeights, mGrads);
    mCompiledExecutor = std::make_unique<CompiledExecutor>(mRunState, mWeights, mGrads, mConfig, mOptions);

    // Wire up optional components
    mCompiledExecutor->set_lora_state(mLoRAConfig, mLoRAWeights, mLoRAGrads, mLoRARunState);
    mCompiledExecutor->set_weight_manager(mWeightManager);
    if (mOptions.TrainingRecipe) {
        mCompiledExecutor->set_recipe(mOptions.TrainingRecipe.get());
    }
    mCompiledExecutor->set_hook_context(mHookContext);
    mCompiledExecutor->set_schema_hook_registry(mSchemaHookRegistry);
    mCompiledExecutor->set_stage_boundary_fields(get_string_attr(mModule.config, "stage_boundary_fields"));
    mCompiledExecutor->set_recompute_fn([this](int layer_idx, long B, long T, bool /*use_graph*/) {
        if (mCompiledForward) {
            // LoRA replay is slice-driven (see ``CompiledAttrs::lora_slices``).
            // No forward hook is needed; pass nullptr.
            mCompiledExecutor->replay_layer_forward(layer_idx, B, T, *mCompiledForward, nullptr);
        }
    });
    mCompiledExecutor->set_fp8_cache(&mFP8WeightCache);
    mCompiledExecutor->set_fp8_cache_transposed(&mFP8WeightCacheT);
    mCompiledExecutor->set_moe_fp8_cache(&mMoEFP8WeightCache);
    mCompiledExecutor->set_fp4_cache(&mFP4WeightCache, &mFP4WeightCacheT);
    mCompiledExecutor->set_saved_tensors(&mSaved);
    mCompiledExecutor->set_save_list(&mSaveList);
    mCompiledExecutor->set_forward_plan(&mForwardPlan);
    mCompiledExecutor->set_last_inputs_cpu(&mLastInputsCpu);
    mCompiledExecutor->set_rng_seed_fn([this]() { return next_rng_seed(); });
    mCompiledExecutor->set_embedding_outputs(mEmbeddingOutputs);
    mCompiledExecutor->set_slot_registry(&mCompiler->slot_registry());
    auto resolve_debug_dump_tensor = [this](const std::string& name) -> std::optional<Tensor> {
        const bool debug_dump_resolve = []() {
            const char* env = std::getenv("SUROGATE_DEBUG_DUMP_RESOLVE");
            return env && std::string(env) != "0";
        }();
        auto log_debug_dump_choice = [&](const char* branch, const Tensor& t) {
            if (!debug_dump_resolve) {
                return;
            }
            if (name != "xF" && name != "ln_final" && name != "xF_flat" && name != "residual_final" &&
                name != "final_residual" && name != "xN" && name != "residualN") {
                return;
            }
            std::fprintf(stderr,
                         "[DUMP_RESOLVE] name=%s branch=%s ptr=%p rank=%d sizes=[%ld,%ld,%ld,%ld]\n",
                         name.c_str(),
                         branch,
                         t.Data,
                         t.Rank,
                         t.Sizes[0],
                         t.Sizes[1],
                         t.Sizes[2],
                         t.Sizes[3]);
        };
        auto make_flat_view = [](Tensor t) -> Tensor {
            if (t.Rank >= 3) {
                return view_tensor(t, {t.Sizes[0] * t.Sizes[1], t.Sizes[2]});
            }
            return t;
        };
        auto resolve_last_block_output = [this]() -> std::optional<Tensor> {
            if (mConfig.NumLayers <= 0) {
                return std::nullopt;
            }
            const int last_layer = mConfig.NumLayers - 1;
            if (Tensor* h_out = block_activation_ptr(mRunState, last_layer, TensorSlot::BlockHOut);
                h_out && h_out->Data) {
                return *h_out;
            }
            if (Tensor* mlp_down = block_activation_ptr(mRunState, last_layer, TensorSlot::BlockMLPDown);
                mlp_down && mlp_down->Data) {
                return *mlp_down;
            }
            if (Tensor* res_att = block_activation_ptr(mRunState, last_layer, TensorSlot::BlockResidualAtt);
                res_att && res_att->Data) {
                return *res_att;
            }
            return std::nullopt;
        };

        const auto maybe_rope = [&](std::string_view probe) -> std::optional<Tensor> {
            if (tensor_role_is_rope_name(probe)) {
                Tensor t = mRunState.rope_freqs(name);
                if (t.Data) {
                    log_debug_dump_choice("rope", t);
                    return t;
                }
            }
            return std::nullopt;
        };
        if (const Tensor* t = mCompiledExecutor->try_get_tensor(name); t && t->Data) {
            log_debug_dump_choice("direct", *t);
            return *t;
        }

        std::string lookup_name = name;
        const bool is_grad_block_name = starts_with(name, "d_blocks[");
        if (is_grad_block_name) {
            lookup_name = name.substr(2);
        }

        int layer_idx = -1;
        std::string field;
        if (parse_block_param(lookup_name, layer_idx, field)) {
            if (auto rope = maybe_rope(field)) {
                return rope;
            }

            std::string base_field = strip_ssa_suffix(field);
            bool is_flat = false;
            if (base_field.size() >= 5 && base_field.compare(base_field.size() - 5, 5, "_flat") == 0) {
                base_field = base_field.substr(0, base_field.size() - 5);
                is_flat = true;
            }

            // For backward names like "d_blocks[N].h_out", prepend "d_" to the
            // field so we look up the gradient slot (BlockDHOut) in the registry
            // instead of the activation slot (BlockHOut) — block_gradient_ptr
            // only handles BlockD* slots.
            const std::string slot_lookup = is_grad_block_name ? ("d_" + base_field) : base_field;
            const TensorSlot slot = builtin_slot_from_name(slot_lookup);
            if (slot != TensorSlot::Mapped) {
                Tensor* base = is_grad_block_name ? block_gradient_ptr(mRunState, layer_idx, slot)
                                                  : block_activation_ptr(mRunState, layer_idx, slot);
                if (base && base->Data) {
                    Tensor resolved = *base;
                    if (is_flat) {
                        resolved = make_flat_view(resolved);
                    }
                    log_debug_dump_choice(is_grad_block_name ? "block_grad_slot" : "block_slot", resolved);
                    return resolved;
                }
            }
        } else {
            if (auto rope = maybe_rope(name)) {
                return rope;
            }

            std::string base_name = strip_ssa_suffix(name);
            bool is_flat = false;
            if ((base_name == "xN" || base_name == "residualN" || base_name == "residual0" ||
                 base_name == "residual_final" || base_name == "final_residual") &&
                !is_grad_block_name) {
                if (auto last = resolve_last_block_output()) {
                    Tensor resolved = *last;
                    if (base_name.size() >= 5 && base_name.compare(base_name.size() - 5, 5, "_flat") == 0) {
                        resolved = make_flat_view(resolved);
                    }
                    log_debug_dump_choice("last_block_output", resolved);
                    return resolved;
                }
            }
            TensorSlot slot = resolve_slot_with_flat(base_name, &is_flat);
            if (slot != TensorSlot::Mapped && slot != TensorSlot::FreqCis) {
                if (Tensor* base = global_activation_ptr(mRunState, slot); base && base->Data) {
                    Tensor resolved = *base;
                    if (is_flat) {
                        resolved = make_flat_view(resolved);
                    }
                    log_debug_dump_choice("global_slot", resolved);
                    return resolved;
                }
            }
        }
        if (const Tensor* t = mCompiledExecutor->try_get_tensor_fuzzy(name); t && t->Data) {
            log_debug_dump_choice("fuzzy", *t);
            return *t;
        }
        return std::nullopt;
    };

    // Wire up debug dump callback (used by ops for non-finite diagnostics).
    mCompiledExecutor->set_debug_dump_fn(
        [this, resolve_debug_dump_tensor](const std::vector<std::string>& names, int /*layer_idx*/) {
            // Not `static`: caching it froze the destination for the process, so a
            // second dump configuration wrote nothing (the final-stage tensors were
            // silently missing while per-layer dumps still appeared).
            const char* dir_env = std::getenv("SUROGATE_DEBUG_DUMP_DIR");
            if (!dir_env || !*dir_env) {
                return;
            }
            CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));
            for (const auto& name : names) {
                if (auto t = resolve_debug_dump_tensor(name); t.has_value() && t->Data) {
                    debug_dump_tensor(name, *t, rank_dump_dir(dir_env, mDumpRank), mRunState.MainStream);
                }
            }
        });
    // Per-layer forward dump callback: dump block-prefixed tensors at layer boundaries
    // (before shared activation buffers are overwritten by the next layer).
    mCompiledExecutor->set_debug_dump_layer_fn([this, resolve_debug_dump_tensor](int layer_idx) {
        const char* dump_tensors_env = std::getenv("SUROGATE_DEBUG_DUMP_TENSORS");
        // Cached parse that re-parses when the env value changes (see
        // debug_dump_tensor_list): the layer hook fires 70–700× per run, so the
        // split must be cached, but caching it for the whole process froze the
        // dump set at whatever the first caller configured.
        const std::vector<std::string>& tensor_names = debug_dump_tensor_list();
        // Non-static so the Python-side gradient subcommand can rotate per-step
        // dump directories between trainer.step() calls.
        const char* dump_dir_env = std::getenv("SUROGATE_DEBUG_DUMP_DIR");
        if (!dump_tensors_env || !dump_dir_env || !*dump_tensors_env || !*dump_dir_env) {
            return;
        }
        const std::string fwd_prefix = "blocks[" + std::to_string(layer_idx) + "].";
        auto matches_this_layer = [&](const std::string& n) {
            return n.rfind(fwd_prefix, 0) == 0;
        };
        bool found = false;
        for (const auto& name : tensor_names) {
            if (matches_this_layer(name)) {
                found = true;
                break;
            }
        }
        if (!found) {
            return;
        }
        CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));
        for (const auto& name : tensor_names) {
            if (!matches_this_layer(name)) {
                continue;
            }
            if (auto t = resolve_debug_dump_tensor(name); t.has_value() && t->Data) {
                debug_dump_tensor(name, *t, rank_dump_dir(dump_dir_env, mDumpRank), mRunState.MainStream);
            }
        }
    });
    // Backward layer dumps are separate so forward files don't get overwritten
    // during trainer.step().
    mCompiledExecutor->set_debug_dump_backward_layer_fn([this, resolve_debug_dump_tensor](int layer_idx) {
        const char* dump_tensors_env = std::getenv("SUROGATE_DEBUG_DUMP_TENSORS");
        const std::vector<std::string>& tensor_names = debug_dump_tensor_list();
        const char* dump_dir_env = std::getenv("SUROGATE_DEBUG_DUMP_DIR");
        if (!dump_tensors_env || !dump_dir_env || !*dump_tensors_env || !*dump_dir_env) {
            return;
        }
        const std::string bwd_prefix = "d_blocks[" + std::to_string(layer_idx) + "].";
        bool found = false;
        for (const auto& name : tensor_names) {
            if (name.rfind(bwd_prefix, 0) == 0) {
                found = true;
                break;
            }
        }
        if (!found) {
            return;
        }
        CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));
        for (const auto& name : tensor_names) {
            if (name.rfind(bwd_prefix, 0) != 0) {
                continue;
            }
            if (auto t = resolve_debug_dump_tensor(name); t.has_value() && t->Data) {
                debug_dump_tensor(name, *t, rank_dump_dir(dump_dir_env, mDumpRank), mRunState.MainStream);
            }
        }
    });

    // Graphs will be compiled lazily on first forward when B/T are known
    mCompiledB = 0;
    mCompiledT = 0;
}

void GraphExecutor::set_schema_hook_registry(const HookRegistry* registry) {
    mSchemaHookRegistry = registry;
    if (mCompiledExecutor) {
        mCompiledExecutor->set_schema_hook_registry(registry);
    }
}

void GraphExecutor::compile_graphs(long B, long T) {
    if (!mCompiler || !mCompiledExecutor) {
        return;
    }

    // Recompile if batch/sequence dimensions changed
    if (B != mCompiledB || T != mCompiledT) {
        // Once the arenas exist the weights, gradients and non-block activations live in them, and
        // the run state's buffers are sized for the shape they were built for. A recompile here
        // released the arenas first and then rebound every owner from the freed memory: a SIGSEGV
        // in cudaMemcpyAsync (#230). Moving them safely only reaches the forward, which then reads
        // buffers of the built shape at the new one (an illegal address, a shape mismatch, a short
        // workspace, depending on the model). So another shape is refused before anything moves.
        if (mPhaseArenas.allocated) {
            throw std::invalid_argument(
                "DSL graph executor: this model runs at B=" + std::to_string(mCompiledB) + ", T=" +
                std::to_string(mCompiledT) + " (the trainer's batch and sequence length); a pass at B=" +
                std::to_string(B) + ", T=" + std::to_string(T) +
                " is not supported. Pad or split the rows to that shape, or build the trainer for this one.");
        }
        // Reset the tensor-id namespace so the forward+backward pair shares
        // a single tid space. Each compile() inherits the prior compile's
        // tid map, so a tensor name has the same tid in both graphs.
        // This prevents runtime slot collisions in mTensors when a forward
        // TensorRef leaks into backward execution.
        mCompiler->reset_tid_namespace();
        if (mForward) {
            // The backward reads the forward's tensors: an output it reads must have a real shape.
            mCompiledForward = std::make_unique<CompiledGraph>(
                mCompiler->compile(*mForward, B, T, /*is_backward=*/false, /*reader=*/mBackward));
            mCompiledForward->compute_layer_segments();
            mCompiledExecutor->set_forward_graph(mCompiledForward.get());
        }
        if (mBackward) {
            mCompiledBackward =
                std::make_unique<CompiledGraph>(mCompiler->compile(*mBackward, B, T, /*is_backward=*/true));
            mCompiledBackward->compute_layer_segments();
        }
        if (mCompiledForward && !mCompiledForward->mlp_tile_internal_tids.empty()) {
            std::erase_if(mSaveList, [&](const std::string& name) {
                return mCompiledForward->mlp_tile_internal_tids.count(mCompiledForward->find_tensor_id(name));
            });
        }

        // Cross-graph region fixup: promote forward activations consumed by
        // backward to SaveForBwd in both compiles. Filtered to match the
        // runtime save-snapshot path at compiled_ops_execute.cpp.
        //
        // When recompute is active, the forward-replay branch at
        // compiled_ops_execute.cpp pre-empts arena-backed saves entirely:
        // most block tensors are metadata-only (regenerated by replay in
        // backward), and the model-specific exceptions (e.g. qwen3_5
        // ln1/ln1_rstd) go through mSavedCache.buffers() rather than the
        // arena. An arena allocation would be dead weight — pass an empty
        // save list so finalize_save_for_bwd promotes nothing and the
        // SaveForBwd region sizes to 0.
        //
        // When recompute is inactive, the per-layer persist loop runs and
        // can consume the arena for tids in mSaveList. Filter out the
        // names that will still be skipped at runtime (no-Stack-source /
        // zero-byte / recompute-flagged) so the arena is sized to what
        // actually materializes, not to every fwd∧bwd-crossing tid.
        if (mCompiledForward && mCompiledBackward) {
            const bool recompute_active = mOptions.recompute_enabled();
            // Under recompute: pass an empty set so finalize_save_for_bwd
            // promotes zero tids and sizes SaveForBwd to 0 (replay
            // regenerates activations just-in-time, so no save needed).
            // Under no-recompute: pass nullopt so every fwd∧bwd-crossing
            // block tid is promoted to SaveForBwd and gets
            // retain_through_forward applied — name-match filtering
            // against mSaveList misses SSA-alias tids (`x_flat` aliases
            // `ln1`) whose canonical name differs from any save-list
            // entry, leaving them in FwdStack where within-layer coloring
            // clobbers their bytes before save_tensors captures them.
            std::optional<std::unordered_set<std::string>> save_name_arg;
            if (recompute_active) {
                save_name_arg = std::unordered_set<std::string>{};
            }
            dsl::finalize_save_for_bwd(*mCompiledForward,
                                       *mCompiledBackward,
                                       std::move(save_name_arg),
                                       /*fwd_per_layer_sections=*/!recompute_active);

            // Flag PersistentActivation tids whose names appear in
            // mSaveList (the runtime save list) as cross_layer_global.
            // Under force-capture, save_tensors runs both during capture
            // (live mTensors works) and again at step N>0 replay to
            // refresh mSaved pointers — that refresh finds mTensors[tid]
            // null for intermediates like `pli_narrow_layer*` that are in
            // mSaveList but aren't consumed by bwd ops (so
            // finalize_save_for_bwd's consumed_in_bwd detection misses
            // them). Flagging routes them through populate_fwd_stack_bindings'
            // PersistentActivation branch so their Data points into a
            // stable arena slot instead of a stack temp. Block-scoped
            // tensors are excluded — they have their own arena-residency
            // logic in FwdStack/SaveForBwd bindings.
            for (const auto& name : mSaveList) {
                int tid = mCompiledForward->find_tensor_id(name);
                if (tid < 0 || tid >= mCompiledForward->num_tensors) continue;
                auto& fmeta = mCompiledForward->tensor_meta[static_cast<std::size_t>(tid)];
                if (fmeta.is_blocks()) continue;
                if (fmeta.block_layer_idx >= 0) continue;
                if (fmeta.region != dsl::RegionKind::PersistentActivation) continue;
                if (fmeta.cross_layer_global) continue;
                fmeta.cross_layer_global = true;
                if (tid < mCompiledBackward->num_tensors) {
                    mCompiledBackward->tensor_meta[static_cast<std::size_t>(tid)].cross_layer_global = true;
                }
            }
        }

        // Phase-tree arena allocation. Sized from baked offsets. Re-allocated
        // on each (B, T) recompile — sizes may change if shapes change.
        //
        // When SUROGATE_USE_PHASE_STACK=1, also rebase mRunState.Stack onto
        // the unified_stack arena (sized to match the existing Stack capacity).

        // Stack was rebased + adopted by DslRunState in a prior compile; keep
        // it there across (B,T) recompiles. The adopted buffer is owned by
        // DslRunState and survives arena release. We do NOT unbind (that
        // would need the original TensorAllocator-backed buffer, which was
        // freed after the adopt — see below).
        dsl::release_phase_arenas(mPhaseArenas);
        if (mCompiledForward && mCompiledBackward) {
            {
                const std::size_t stack_bytes = mRunState.Stack.capacity();
                // bwd_cross_layer arena. Default 64 MiB; the per-step bump
                // resets at backward start. Eager mode falls back to
                // cudaMalloc on overflow (tracked in mBwdCrossLayerFallbacks
                // and freed on the next non-capture entry). Capture mode
                // can't tolerate the fallback, so before capture begins
                // py_train.cpp calls `prepare_bwd_cross_layer_for_capture`
                // which grows the arena to the eager-measured high-water
                // mark — that avoids paying for the worst case upfront on
                // models where eager actually uses far less.
                std::size_t bwd_cross_layer_bytes = 64ULL * 1024 * 1024;
                if (const char* env = std::getenv("SUROGATE_BWD_CROSS_LAYER_MB")) {
                    char* end = nullptr;
                    const unsigned long mb = std::strtoul(env, &end, 10);
                    if (end != env && mb > 0) {
                        bwd_cross_layer_bytes = static_cast<std::size_t>(mb) * 1024ULL * 1024ULL;
                    }
                }
                // moe_saved arena sized 256 MiB when NumExperts > 0.
                // Cross-step monotonic bump; cudaMalloc fallback on exhaustion.
                // GLM saves through the measured per-tensor cache. Its eager
                // warmup allocates those buffers before graph capture.
                const bool glm =
                    std::any_of(mCompiledForward->ops.begin(), mCompiledForward->ops.end(), [](const CompiledOp& op) {
                        return op.type == CompiledOpType::GlmDsaAttention;
                    });
                const std::size_t moe_saved_bytes = mConfig.NumExperts > 0 && !glm ? 256ULL * 1024 * 1024 : 0;
                dsl::compute_arena_sizes(mPhaseArenas,
                                         *mCompiledForward,
                                         *mCompiledBackward,
                                         static_cast<int>(mConfig.NumLayers),
                                         stack_bytes,
                                         bwd_cross_layer_bytes,
                                         moe_saved_bytes,
                                         &mRunState.buffer_plan());
                // Persistent arena holds only weight-like storage (weights,
                // WM master/work/prefetch, LoRA master/work, non-graph extras)
                // in four slabs:
                //   [0, base)                = base-weight region (layout offsets)
                //   [base, base+wm)          = DslWeightManager master/work/prefetch
                //   [base+wm, base+wm+lora)  = LoRA adapter master/work
                //   [...+extras)             = non-graph persistent extras
                // Base-weight bytes clamp to what DslParamStore can actually
                // rebind — layout estimates over every ForwardParam tid, but
                // QLoRA-external and weight-manager-managed params live in
                // their own storage, so sizing for them would waste tens of
                // GiB. Each slab stays 0 when its owner is absent. QLoRA
                // quantized storage has its own provider-side self-arena
                // (GenericWeightManager::consume_self_arena) — not part of
                // this slab layout because the provider isn't wired until
                // after compile_graphs runs.
                // Non-block activations (encoded/xF/ln_final_rstd/output/
                // freq_cis/d_ln_final) live in a separate
                // `persistent_activation` arena whose offsets come directly
                // from the compiler — no slab math needed.
                std::size_t lora_slab_bytes = 0;
                std::size_t wm_slab_bytes = 0;
                std::size_t base_persistent_bytes = 0;
                std::size_t extras_slab_bytes = 0;
                std::size_t wm_slab_offset = 0;
                std::size_t lora_slab_offset = 0;
                std::size_t extras_slab_offset = 0;
                if (mPhaseArenas.persistent_bytes > 0) {
                    base_persistent_bytes = mWeights.rebindable_persistent_bytes(*mCompiledForward);
                    std::size_t persistent_cursor = base_persistent_bytes;
                    if (mWeightManager) {
                        persistent_cursor = align_up_bytes(persistent_cursor, 256);
                        wm_slab_offset = persistent_cursor;
                        wm_slab_bytes = mWeightManager->total_persistent_bytes();
                        persistent_cursor += wm_slab_bytes;
                    }
                    if (mLoRAWeights) {
                        persistent_cursor = align_up_bytes(persistent_cursor, 256);
                        lora_slab_offset = persistent_cursor;
                        lora_slab_bytes = mLoRAWeights->total_persistent_bytes();
                        persistent_cursor += lora_slab_bytes;
                    }
                    // Non-graph persistent buffers (today: `output` logits
                    // scratch). These have no tid in the compiled graph, so
                    // the `persistent_tids` budget doesn't cover them; grow
                    // the arena here and route via
                    // rebind_non_graph_persistent_to_arena below.
                    extras_slab_bytes = mRunState.non_graph_persistent_extras_bytes();
                    if (extras_slab_bytes > 0) {
                        persistent_cursor = align_up_bytes(persistent_cursor, 256);
                        extras_slab_offset = persistent_cursor;
                        persistent_cursor += extras_slab_bytes;
                    }
                    mPhaseArenas.persistent_bytes = persistent_cursor;
                }
                // Accumulator slab clamps to what DslGradStore can actually
                // rebind; ZeRO-2 / offloaded / streaming / cpu-training
                // configs return 0 and keep allocator-owned gradient storage.
                if (mPhaseArenas.accumulator_bytes > 0) {
                    mPhaseArenas.accumulator_bytes = mGrads.rebindable_accumulator_bytes(*mCompiledBackward);
                }
                // Each owner's storage goes before the arena that replaces it is allocated (nothing
                // is loaded or computed at the first compile), so the peak holds it once: the
                // parameters, the weight manager's masters, work copies and prefetch slots, the
                // LoRA adapters and the gradients.
                if (base_persistent_bytes > 0) {
                    mWeights.release_storage_for_persistent_arena(*mCompiledForward, mPhaseArenas.persistent_bytes);
                }
                if (mWeightManager && wm_slab_bytes > 0) {
                    mWeightManager->release_storage_for_persistent_arena(wm_slab_bytes);
                }
                if (mLoRAWeights && lora_slab_bytes > 0) {
                    mLoRAWeights->release_storage_for_persistent_arena(lora_slab_bytes);
                }
                if (mPhaseArenas.accumulator_bytes > 0) {
                    mGrads.release_storage_for_accumulator_arena(*mCompiledBackward, mPhaseArenas.accumulator_bytes);
                }
                try {
                    dsl::allocate_phase_arenas(mPhaseArenas);
                } catch (...) {
                    mWeights.restore_released_storage();
                    if (mWeightManager) mWeightManager->restore_released_storage();
                    if (mLoRAWeights) mLoRAWeights->restore_released_storage();
                    mGrads.restore_released_storage();
                    throw;
                }
                // Shadow coverage report: of the tids the arena plan claims,
                // how many actually fit (offset+bytes <= region capacity).
                dsl::validate_arena_coverage(mPhaseArenas, *mCompiledForward);
                dsl::validate_arena_coverage(mPhaseArenas, *mCompiledBackward);
                // Op-operand coverage report. Counts TensorRef uses (inputs
                // + outputs across all ops) whose tid resolves to an
                // arena-backed (region, offset) pair.
                dsl::validate_op_operand_coverage(mPhaseArenas, *mCompiledForward);
                dsl::validate_op_operand_coverage(mPhaseArenas, *mCompiledBackward);
                // Bind the arena for in-executor consumption (e.g., SaveForBwd
                // persist writing straight to arena slot instead of cudaMalloc).
                if (mCompiledExecutor) {
                    mCompiledExecutor->set_phase_arenas(&mPhaseArenas);
                }
                // Rebase Stack onto the unified_stack arena on the first
                // (B,T). Stack must be empty here (post-compile, pre-step
                // boundary). Transfer ownership to DslRunState and free the
                // original Stack buffer so total memory doesn't double. On
                // subsequent recompiles the adopted buffer persists — no
                // re-rebase needed.
                if (!mStackRebasedToArena && mPhaseArenas.unified_stack_ptr != nullptr) {
                    mRunState.rebase_stack_to_external(mPhaseArenas.unified_stack_ptr,
                                                       mPhaseArenas.unified_stack_bytes);
                    mRunState.adopt_external_stack(mPhaseArenas.unified_stack_ptr, mPhaseArenas.unified_stack_bytes);
                    mPhaseArenas.unified_stack_ptr = nullptr;
                    mPhaseArenas.unified_stack_bytes = 0;
                    mRunState.free_allocator_stack_buffer();
                    mStackRebasedToArena = true;
                }
                // Debug dump: per-layer per-slot (offset, bytes, region).
                // Sanity-check the coloring output.
                if (const char* dbg = std::getenv("SUROGATE_DEBUG_ACT_OFFSETS")) {
                    if (std::string(dbg) == "1" && mCompiledForward) {
                        dump_simplified_activation_offsets();
                    }
                }
                // Rebind each slab into its reserved region of the
                // Persistent arena. Each call is a no-op when its owner
                // is absent or has nothing device-resident to rebind.
                mWeights.rebind_to_persistent_arena(*mCompiledForward, mPhaseArenas, mRunState.MainStream);
                if (mWeightManager && wm_slab_bytes > 0 && mPhaseArenas.persistent_ptr != nullptr) {
                    std::byte* wm_base = mPhaseArenas.persistent_ptr + wm_slab_offset;
                    mWeightManager->rebind_to_persistent_arena(wm_base, wm_slab_bytes, mRunState.MainStream);
                }
                if (mLoRAWeights && lora_slab_bytes > 0 && mPhaseArenas.persistent_ptr != nullptr) {
                    std::byte* lora_base = mPhaseArenas.persistent_ptr + lora_slab_offset;
                    mLoRAWeights->rebind_to_persistent_arena(lora_base, lora_slab_bytes, mRunState.MainStream);
                }
                if (mPhaseArenas.persistent_activation_ptr != nullptr) {
                    mRunState.rebind_non_block_to_persistent_arena(*mCompiledForward,
                                                                   mPhaseArenas,
                                                                   mRunState.MainStream);
                }
                if (extras_slab_bytes > 0 && mPhaseArenas.persistent_ptr != nullptr) {
                    std::byte* extras_base = mPhaseArenas.persistent_ptr + extras_slab_offset;
                    mRunState.rebind_non_graph_persistent_to_arena(extras_base,
                                                                   extras_slab_bytes,
                                                                   mRunState.MainStream);
                }
                // Route device-resident gradients into the Accumulator arena.
                // No-op when rebindable_accumulator_bytes clamped to 0
                // (ZeRO-2 / offload / streaming / cpu-training configs).
                if (mPhaseArenas.accumulator_bytes > 0 && mPhaseArenas.accumulator_ptr != nullptr) {
                    mGrads.rebind_to_accumulator_arena(*mCompiledBackward, mPhaseArenas, mRunState.MainStream);
                }
            }
        } else if (mCompiledExecutor) {
            mCompiledExecutor->set_phase_arenas(nullptr);
        }

        mCompiledB = B;
        mCompiledT = T;

        // Resize split-attention segment graph storage when dimensions change
        if (mCompiledForward && mCompiledBackward) {
            mCompiledExecutor->resize_segment_graphs(*mCompiledForward, *mCompiledBackward);
        }
    }
}

void GraphExecutor::dump_simplified_activation_offsets() {
    if (!mCompiledForward) return;

    static constexpr const char* kSlotNames[] = {
        "ln1_rstd",
        "ln1",
        "ln2_rstd",
        "ln2",
        "q_rstd",
        "k_rstd",
        "qkv",
        "qkv_rope",
        "lse",
        "att",
        "att_out",
        "residual_att",
        "mlp_up",
        "swiglu",
        "mlp_down",
        "h_out",
    };

    const int num_layers = static_cast<int>(mConfig.NumLayers);
    std::cerr << "[act-offsets] fwd_stack_arena_bytes=" << mPhaseArenas.fwd_stack_bytes << "\n";
    for (int L = 0; L < num_layers; ++L) {
        const std::string prefix = "blocks[" + std::to_string(L) + "].";
        for (const char* slot : kSlotNames) {
            const std::string name = prefix + slot;
            const int tid = mCompiledForward->find_tensor_id(name);
            if (tid < 0) continue;
            const auto& meta = mCompiledForward->tensor_meta[static_cast<std::size_t>(tid)];
            std::cerr << "[act-offsets] L=" << L << " slot=" << slot << " tid=" << tid
                      << " region=" << dsl::region_kind_name(meta.region);
            if (meta.offset != SIZE_MAX)
                std::cerr << " offset=" << meta.offset;
            else
                std::cerr << " offset=UNASSIGNED";
            std::cerr << " bytes=" << meta.bytes << "\n";
        }
    }
}

// ---------------------------------------------------------------------------
// estimate_backward_stack_peak — static analysis of backward graph
//
// Walk the compiled backward graph and compute the peak stack-resident memory
// within any single layer's backward pass.  At runtime the stack is restored
// to initial_checkpoint at every layer_end boundary, so the peak within one
// layer is the binding constraint.
//
// Two sources of stack memory are modelled:
//   1. Graph-level Temporary-slot outputs (shape known at compile time).
//   2. Op-internal temporaries allocated by dispatch functions (estimated from
//      op input shapes for known heavy ops like ChunkGatedDeltaRuleBackward).
// ---------------------------------------------------------------------------
long GraphExecutor::estimate_backward_stack_peak(long B, long T) {
    // Thin wrapper: compile the backward graph if needed, then delegate to
    // `dsl::graph_backward_stack_peak`. The plan provides the stack-residency
    // flags (`large_bwd_temps_on_stack`, `ffn_temps_on_stack`) that used to
    // be queried via `mRunState`.
    compile_graphs(B, T);
    return graph_backward_stack_peak(mCompiledBackward.get(), mRunState.buffer_plan(), [this](const std::string& param) {
        return mWeights.is_trainable(param);
    });
}

void GraphExecutor::set_internal_graphs_enabled(bool enabled) {
    const bool allow = enabled && mOptions.UseCudaGraphs;
    mGraphsEnabled = allow;
    mBackwardGraphsEnabled = allow;
    mPerLayerGraphsEnabled = allow && mRunState.per_layer_graphs_enabled();
}

bool GraphExecutor::internal_graphs_enabled() const {
    return mGraphsEnabled;
}

bool GraphExecutor::has_capture_unsafe_ops() const {
    return graph_has_capture_unsafe_ops(mCompiledForward.get());
}

void GraphExecutor::prepare_bwd_cross_layer_for_capture() {
    if (mCompiledExecutor) {
        mCompiledExecutor->prepare_bwd_cross_layer_for_capture();
    }
}

size_t GraphExecutor::saved_buffers_total_bytes() const {
    return mCompiledExecutor ? mCompiledExecutor->saved_buffers_total_bytes() : 0;
}

int GraphExecutor::saved_buffers_count() const {
    return mCompiledExecutor ? mCompiledExecutor->saved_buffers_count() : 0;
}

const std::unordered_map<std::string, size_t>& GraphExecutor::saved_buffers_sizes() const {
    if (mCompiledExecutor) {
        return mCompiledExecutor->saved_buffers_sizes();
    }
    static const std::unordered_map<std::string, size_t> empty;
    return empty;
}

void GraphExecutor::execute_forward(long B,
                                    long T,
                                    NCCLCommunicator& comm,
                                    bool full,
                                    const modules::ForwardHook* hook,
                                    int micro_step) {
    // LoRA is slice-driven via ``CompiledAttrs::lora_slices``; the forward
    // hook parameter is kept for ABI stability with callers that still
    // build hook values, but nothing is invoked from it.
    (void)hook;

    compile_graphs(B, T);

    if (!mCompiledForward || !mCompiledExecutor) {
        throw std::runtime_error("DSL graph executor: compiled forward graph not available");
    }

    // Scoring has no backward consumer. In particular, hybrid view tensors
    // may have expired by the end of a forward-only pass.
    const bool save_forward = !mActiveExecutionRequest || !mActiveExecutionRequest->disable_forward_saves;
    static const std::vector<std::string> no_saves;
    const auto& save_list = save_forward ? mSaveList : no_saves;
    auto& rs = mRunState;
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    const bool in_capture = (cudaStreamIsCapturing(rs.MainStream, &capture_status) == cudaSuccess &&
                             capture_status != cudaStreamCaptureStatusNone);
    // Some ops are capture-unsafe due to JIT kernels and/or per-step host-side
    // bookkeeping (MoE/EP routing metadata). Route through split mode so these
    // ops run eagerly while other segments can still use CUDA graphs.
    const bool has_capture_unsafe_ops = graph_has_capture_unsafe_ops(mCompiledForward.get());
    // When doc masking or capture-unsafe ops are present, use split-attention mode.
    const bool doc_masking_active_raw = (mDocMaskingNumDocs > 0);
    // Phase-0 discovery knob: bypass the doc-masking gate so we can catalog
    // capture-unsafe call sites. Intentionally NOT capture-correct yet —
    // used only for running the runtime under capture to surface violations.
    const bool force_full_capture = std::getenv("SUROGATE_FORCE_FULL_GRAPH_CAPTURE") != nullptr;
    const bool doc_masking_active = doc_masking_active_raw && !force_full_capture;
    const bool has_tiled_mlp = mCompiledForward && !mCompiledForward->mlp_tile_groups.empty();
    const bool needs_split = doc_masking_active || has_capture_unsafe_ops || has_tiled_mlp;
    const bool capture_unsafe_split_allowed =
        !has_capture_unsafe_ops || env_flag_enabled("SUROGATE_ENABLE_CAPTURE_UNSAFE_SPLIT_GRAPHS");
    const bool use_split_attention =
        save_forward && needs_split && capture_unsafe_split_allowed && mOptions.UseCudaGraphs && !in_capture;
    // The internal forward graph skips every block gather while capturing (handle_layer_start), so
    // with block weights streamed into prefetch slots -- sharded (ZeRO-3) or offload_master -- it
    // would replay whatever the slots held at capture time.
    const bool streamed_blocks = mWeightManager && mWeightManager->needs_block_gather();
    const bool use_graphs = save_forward && mGraphsEnabled && !in_capture && !needs_split && !streamed_blocks;
    if (use_graphs && (mGraphB != B || mGraphT != T)) {
        reset_cuda_graphs();
        mGraphB = B;
        mGraphT = T;
    }
    mCompiledExecutor->set_split_attention_graphs(use_split_attention);
    const bool recompute_active = mOptions.recompute_enabled() && mCompiledForward != nullptr;
    mCompiledExecutor->set_recompute_enabled(recompute_active);
    const bool capturing = use_graphs && mForwardGraph == nullptr;
    if (!use_graphs || capturing) {
        mSaved.clear();
        reset_forward_plan();
    }
    if (capturing) {
        // Preallocate persistent save buffers before CUDA graph capture to avoid cudaMalloc
        // inside save_tensors (which is not allowed during capture).
        mCompiledExecutor->set_dimensions(B, T);
        mCompiledExecutor->prepare_saved_buffers_for_capture(save_list, mCompiledForward.get());
        // Preallocate the replay-persist arena (256 MiB cudaMalloc) outside capture.
        mCompiledExecutor->prepare_replay_persist_arena_for_capture();
        // Preallocate the mem_eff attention scratch arena (~256 MiB) so
        // backend_mem_eff's per-op temps don't need temp_alloc from the
        // stack arena. One attention op at a time, so ~128 MiB per op
        // peak is enough; 256 MiB gives comfortable margin.
        if (std::any_of(mCompiledForward->ops.begin(), mCompiledForward->ops.end(), [](const CompiledOp& op) {
                return op.type == CompiledOpType::FlashAttention;
            }))
            mCompiledExecutor->prepare_mem_eff_scratch_for_capture(1024ull * 1024 * 1024);

        // Prime FP8/FP4 weight caches BEFORE capture so matmul dispatch can consume cached weights
        // without allocating during cudaStreamBeginCapture.
        prime_fp8_weight_cache({});
        prime_profile_fp8_weight_caches(/*backward=*/false, /*transposed=*/false);
        prime_fp4_weight_cache({});
    } else if (!use_graphs && !in_capture && !mCompiledExecutor->force_linear()) {
        // External/full-step CUDA graph capture paths (outside GraphExecutor) can still
        // call save_tensors() while the stream is captured. Preallocate persistent save
        // buffers during regular eager execution so later captured passes don't need
        // cudaMalloc (which is forbidden during capture).
        // Skip for dispatch-PP sub-range execution (force_linear): it never does full-step
        // capture, and pre-allocating the WHOLE graph's saves here would defeat the
        // per-stage residency (it allocated all num_layers worth -> OOM under recompute:false).
        mCompiledExecutor->set_dimensions(B, T);
        // Explicit saved-tensor offload needs layer-local residency. Eager
        // preallocation of every layer defeats it before the first offload
        // hook can run. Genuine graph capture retains its preallocation above.
        if (!mOptions.OffloadSavedTensors) {
            mCompiledExecutor->prepare_saved_buffers_for_capture(save_list, mCompiledForward.get());
        }

        // Prime FP4 weight caches on first call. This covers split-attention mode
        // (sample_packing + CUDA graphs) where use_graphs is false but we still need
        // cached weights to avoid re-quantizing on every matmul.
        if (fp8_weight_cache_enabled()) {
            prime_fp8_weight_cache({});
        }
        if (!mWeightCachesPrimed) {
            prime_fp4_weight_cache({});
            mWeightCachesPrimed = true;
        }
        prime_profile_fp8_weight_caches(/*backward=*/false, /*transposed=*/false);
    } else if (!mWeightCachesPrimed) {
        // Prime FP4 weight caches on first eager execution (e.g., QLoRA where CUDA
        // graphs are disabled). FP4 on-the-fly quantization (two-level block scaling,
        // F8_128x4 swizzle, FP4 packing) is expensive and dominates step time without
        // caching. FP8 caches are NOT primed here: FP8 on-the-fly quantization is
        // cheap (single abs_max + per-element scale), and priming FP8 caches adds
        // ~2x model size in persistent GPU memory (FP8 + FP8 transposed), causing
        // OOM on memory-constrained GPUs with QLoRA.
        if (fp8_weight_cache_enabled()) {
            prime_fp8_weight_cache({});
        }
        prime_fp4_weight_cache({});
        mWeightCachesPrimed = true;
        prime_profile_fp8_weight_caches(/*backward=*/false, /*transposed=*/false);
    }

    auto run_ops = [&]() {
        mCompiledExecutor->set_dimensions(B, T);
        mCompiledExecutor->set_current_micro_step(micro_step);
        mCompiledExecutor->set_recompute_enabled(recompute_active);
        mCompiledExecutor->set_capturing(capturing);
        mCompiledExecutor->execute_forward(*mCompiledForward, comm, full, hook);
        // Save tensors for backward (same list as non-compiled path).
        mCompiledExecutor->save_tensors(save_list);
    };

    trace_or_execute_cuda_graph_with_stack(run_ops,
                                           rs.MainStream,
                                           mForwardGraph,
                                           use_graphs,
                                           rs.Stack,
                                           mForwardCheckpoint);
    // On CUDA graph replay, run_ops isn't executed, so saved tensors are stale.
    // During fresh capture, run_ops records layer-end D2D saves at the right
    // point in the graph. Re-running save_tensors() after launch can recopy
    // from stack slots that have already been restored/reused.
    if (use_graphs && !capturing) {
        mCompiledExecutor->save_tensors(save_list);
    }
    mCompiledExecutor->set_capturing(false);
}

void GraphExecutor::execute_backward(long B,
                                     long T,
                                     NCCLCommunicator& comm,
                                     int grad_accum_steps,
                                     int micro_step,
                                     const modules::BackwardHook* hook,
                                     bool skip_zeroing) {
    compile_graphs(B, T);

    if (!mCompiledBackward || !mCompiledExecutor) {
        throw std::runtime_error("DSL graph executor: compiled backward graph not available");
    }

    auto& rs = mRunState;
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    const bool in_capture = (cudaStreamIsCapturing(rs.MainStream, &capture_status) == cudaSuccess &&
                             capture_status != cudaStreamCaptureStatusNone);
    const bool has_capture_unsafe_ops =
        graph_has_capture_unsafe_ops(mCompiledForward ? mCompiledForward.get() : mCompiledBackward.get());
    const bool force_full_capture_bwd = std::getenv("SUROGATE_FORCE_FULL_GRAPH_CAPTURE") != nullptr;
    const bool doc_masking_active_bwd = (mDocMaskingNumDocs > 0) && !force_full_capture_bwd;
    const bool has_capture_unsafe_bwd = has_capture_unsafe_ops;
    const bool has_tiled_mlp_bwd = mCompiledBackward && !mCompiledBackward->mlp_tile_groups.empty();
    const bool needs_split_bwd = doc_masking_active_bwd || has_capture_unsafe_bwd || has_tiled_mlp_bwd;
    const bool capture_unsafe_split_allowed_bwd =
        !has_capture_unsafe_bwd || env_flag_enabled("SUROGATE_ENABLE_CAPTURE_UNSAFE_SPLIT_GRAPHS");
    const bool use_split_attention_bwd =
        needs_split_bwd && capture_unsafe_split_allowed_bwd && mOptions.UseCudaGraphs && !in_capture;
    const bool use_graphs = mBackwardGraphsEnabled && mBackwardGraphCapturable && !in_capture && !needs_split_bwd;
    mCompiledExecutor->set_split_attention_graphs(use_split_attention_bwd);
    if (use_graphs && (mGraphB != B || mGraphT != T)) {
        reset_cuda_graphs();
        mGraphB = B;
        mGraphT = T;
    }
    const bool recompute_active = mOptions.recompute_enabled() && mCompiledForward != nullptr;
    const int graph_idx = (micro_step > 0) ? 1 : 0;
    const bool capturing = use_graphs && mBackwardGraph[graph_idx] == nullptr;
    if (capturing) {
        // Same reason as forward: avoid allocating inside capture when a recipe wants cached weights.
        prime_fp8_weight_cache({});
        prime_fp8_weight_cache_transposed({});
        prime_profile_fp8_weight_caches(/*backward=*/true, /*transposed=*/false);
        prime_profile_fp8_weight_caches(/*backward=*/true, /*transposed=*/true);
        prime_fp4_weight_cache({});
        mCompiledExecutor->prepare_replay_persist_arena_for_capture();
        if (std::any_of(mCompiledBackward->ops.begin(), mCompiledBackward->ops.end(), [](const CompiledOp& op) {
                return op.type == CompiledOpType::FlashAttentionBackward;
            }))
            mCompiledExecutor->prepare_mem_eff_scratch_for_capture(1024ull * 1024 * 1024);
    } else if (!in_capture) {
        if (fp8_weight_cache_enabled()) {
            prime_fp8_weight_cache_transposed({});
        }
        prime_profile_fp8_weight_caches(/*backward=*/true, /*transposed=*/false);
        prime_profile_fp8_weight_caches(/*backward=*/true, /*transposed=*/true);
    }

    auto run_ops = [&]() {
        mCompiledExecutor->set_dimensions(B, T);
        mCompiledExecutor->set_recompute_enabled(recompute_active);
        mCompiledExecutor->set_recompute_use_graphs(use_graphs && !capturing);
        mCompiledExecutor->set_capturing(capturing);
        mCompiledExecutor->execute_backward(*mCompiledBackward, comm, grad_accum_steps, micro_step, hook, skip_zeroing);
    };

    trace_or_execute_cuda_graph_with_stack(run_ops,
                                           rs.MainStream,
                                           mBackwardGraph[graph_idx],
                                           use_graphs,
                                           rs.Stack,
                                           mBackwardCheckpoint[graph_idx]);
    mCompiledExecutor->set_capturing(false);
}

unsigned int GraphExecutor::next_rng_seed() {
    return static_cast<unsigned int>(mRng());
}

std::vector<std::byte> GraphExecutor::rng_state() const {
    std::stringstream tmp;
    static_cast<std::ostream&>(tmp) << mRng;
    auto view = tmp.rdbuf()->view();
    std::vector<std::byte> state;
    state.reserve(view.size());
    std::transform(view.begin(), view.end(), std::back_inserter(state), [](char c) {
        return static_cast<std::byte>(c);
    });
    return state;
}

void GraphExecutor::set_rng_state(const std::vector<std::byte>& state) {
    std::stringstream tmp;
    tmp.write(reinterpret_cast<const char*>(state.data()), state.size());
    static_cast<std::istream&>(tmp) >> mRng;
}

namespace {

std::vector<RuntimeBinding> materialize_runtime_bindings(const ExecutionRequest& request) {
    std::vector<RuntimeBinding> bindings = request.bindings;
    bindings.reserve(bindings.size() + request.input_copies.size());
    for (const auto& copy : request.input_copies) {
        Tensor destination = copy.destination;
        if (request.decoding()) {
            const std::vector<long> shape(copy.source.Sizes.begin(), copy.source.Sizes.begin() + copy.source.Rank);
            destination = copy.transform == RuntimeCopyTransform::ReplicateSinglePlaneToThree
                              ? view_tensor(destination, {3, request.batch, request.sequence})
                              : view_tensor(destination, shape);
        }
        bindings.push_back(RuntimeBinding{copy.name, destination});
    }
    return bindings;
}

void copy_runtime_inputs(const ExecutionRequest& request, cudaStream_t stream) {
    for (const auto& copy : request.input_copies) {
        if (!copy.source.Data || !copy.destination.Data) {
            throw std::runtime_error("execution request runtime copy '" + copy.name +
                                     "' has null source or destination");
        }
        if (copy.transform == RuntimeCopyTransform::ReplicateSinglePlaneToThree) {
            const std::size_t plane_bytes =
                static_cast<std::size_t>(request.decoding() ? request.batch : copy.destination.Sizes[1]) *
                static_cast<std::size_t>(request.decoding() ? request.sequence : copy.destination.Sizes[2]) *
                get_dtype_size(copy.destination.DType);
            for (int p = 0; p < 3; ++p) {
                auto* dst = static_cast<std::byte*>(copy.destination.Data) + p * plane_bytes;
                CUDA_CHECK(cudaMemcpyAsync(dst, copy.source.Data, copy.source.bytes(), copy.kind, stream));
            }
        } else {
            CUDA_CHECK(
                cudaMemcpyAsync(copy.destination.Data, copy.source.Data, copy.source.bytes(), copy.kind, stream));
        }
    }
}

}  // namespace

void GraphExecutor::begin_step() {
    auto& rs = mRunState;
    if (!stream_is_capturing(rs.MainStream)) {
        CUDA_CHECK(cudaStreamWaitEvent(rs.side_stream(), rs.OptimizerDone, 0));
    }
    if (rs.has_fp8_delayed_scaling()) {
        if (auto* fp8_state = rs.get_fp8_scaling_state()) {
            if (!mFP8ScalingInitialized) {
                fp8_state->reset(rs.MainStream);
                mFP8ScalingInitialized = true;
            }
            fp8_state->zero_recorded_amaxes(rs.MainStream);
        }
    }
    rs.reset_moe_stats();
}

ExecutionResult GraphExecutor::execute_forward(const ExecutionRequest& request, NCCLCommunicator& comm) {
    mDumpRank = comm.world_size() > 1 ? comm.rank() : 0;
    validate_execution_request(request);
    if (request.mode != ExecutionMode::Forward) {
        throw std::runtime_error("GraphExecutor::execute_forward received a non-forward execution request");
    }

    auto& rs = mRunState;
    if (request.micro_step == 0) {
        begin_step();
    }

    if (request.initialize_loss_buffers) {
        fill_zero(rs.Losses, rs.MainStream);
        fill_zero(rs.ValidTokenCount, rs.MainStream);
        fill_zero(rs.CorrectCount, rs.MainStream);
    }

    copy_runtime_inputs(request, rs.MainStream);
    record_event_if_not_capturing(rs.TransferDone, rs.MainStream);

    std::vector<RuntimeBinding> runtime_bindings = materialize_runtime_bindings(request);
    if (request.decoding()) {
        decode_update_counts(request.decode_bindings.at("-1/sampling_counts"),
                             rs.Inputs,
                             request.batch,
                             request.sequence,
                             mConfig.VocabSize,
                             rs.MainStream);
        if (!request.disable_forward_saves || !request.generation_positions_cpu)
            throw std::runtime_error("Decode requires forward-only generation requests");
        auto* variant = &prepare_decode_variant(request.batch, request.sequence, request.decode_state(0)->limit);
        variant->last_use = ++mDecodeClock;
        auto& graph = variant->graph;
        auto& arenas = variant->arenas;
        auto& executor = variant->executor;
        // Warm up kernels and workspace allocations before capturing token steps.
        executor->set_split_attention_graphs(mOptions.UseCudaGraphs && request.sequence == 1 && variant->calls > 0);
        // Captured LoRA kernels retain work-buffer addresses; refresh their data
        // outside capture after adapter import or an optimizer update.
        if (mLoRAWeights)
            for (int layer = 0; layer < mConfig.NumLayers; ++layer)
                mLoRAWeights->get_block(layer, rs.MainStream);
        // Avoid compile_graphs(): it reallocates phase arenas on shape changes,
        // including storage referenced by captured training graphs. Decode uses
        // its own forward activation arena and the resident weight owners.
        static const std::vector<std::string> no_saves;
        std::optional<DeviceMemoryStack> training_stack;
        if (arenas.unified_stack_ptr) {
            training_stack.emplace(std::move(rs.Stack));
            rs.Stack =
                DeviceMemoryStack(arenas.unified_stack_ptr, arenas.unified_stack_bytes, training_stack->device_id());
        }
        auto checkpoint = rs.Stack.checkpoint();
        auto cleanup = [&]() {
            executor->set_execution_request_context(nullptr);
            executor->set_runtime_bindings(nullptr);
            rs.set_active_executor(nullptr);
            rs.Stack.restore(checkpoint);
            if (training_stack) rs.Stack = std::move(*training_stack);
        };
        executor->set_lora_state(mLoRAConfig, mLoRAWeights, mLoRAGrads, mLoRARunState);
        executor->set_dimensions(request.batch, request.sequence);
        executor->set_phase_arenas(&arenas);
        executor->set_forward_graph(graph.get());
        executor->set_save_list(&no_saves);
        executor->set_runtime_bindings(&runtime_bindings);
        executor->set_execution_request_context(&request);
        try {
            executor->execute_forward(*graph, comm, false, nullptr);
            ++variant->calls;
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
        record_event_if_not_capturing(rs.ForwardDone, rs.MainStream);
        return {};
    }
    mCompiledExecutor->set_runtime_bindings(&runtime_bindings);
    mCompiledExecutor->set_execution_request_context(&request);
    mActiveExecutionRequest = &request;

    static const std::vector<std::string> empty_save_list;
    if (request.disable_forward_saves) {
        mCompiledExecutor->set_save_list(&empty_save_list);
    }
    try {
        execute_forward(request.batch, request.sequence, comm, request.full_forward,
                        request.forward_hook, request.micro_step);
    } catch (...) {
        if (request.disable_forward_saves) mCompiledExecutor->set_save_list(&mSaveList);
        mCompiledExecutor->set_execution_request_context(nullptr);
        mCompiledExecutor->set_runtime_bindings(nullptr);
        mActiveExecutionRequest = nullptr;
        throw;
    }
    if (request.disable_forward_saves) {
        mCompiledExecutor->set_save_list(&mSaveList);
    }
    mCompiledExecutor->set_execution_request_context(nullptr);
    mCompiledExecutor->set_runtime_bindings(nullptr);
    mActiveExecutionRequest = nullptr;

    sync_event_if_not_capturing(rs.TransferDone, rs.MainStream);
    record_event_if_not_capturing(rs.ForwardDone, rs.MainStream);
    return {};
}

void GraphExecutor::set_sequence_chunk(int idx, int count, const IModel::ChunkPackMeta* pack) {
    if (mCompiledExecutor) mCompiledExecutor->set_sequence_chunk(idx, count, pack);
}

void GraphExecutor::zero_sequence_chunk_dkv() {
    if (mCompiledExecutor) mCompiledExecutor->zero_sequence_chunk_dkv();
}

void GraphExecutor::zero_sequence_chunk_dkv(int lo, int hi) {
    if (mCompiledExecutor) mCompiledExecutor->zero_sequence_chunk_dkv(lo, hi);
}

void GraphExecutor::save_sequence_chunk_state(int lo, int hi, int slot, int chunks) {
    if (mCompiledExecutor) mCompiledExecutor->save_sequence_chunk_state(lo, hi, slot, chunks);
}

bool GraphExecutor::restore_sequence_chunk_state(int lo, int hi, int slot, int chunks) {
    return mCompiledExecutor && mCompiledExecutor->restore_sequence_chunk_state(lo, hi, slot, chunks);
}

void GraphExecutor::invalidate_sequence_chunk_snapshots() {
    if (mCompiledExecutor) mCompiledExecutor->invalidate_sequence_chunk_snapshots();
}

ExecutionResult GraphExecutor::execute_eval(const ExecutionRequest& request, NCCLCommunicator& comm) {
    mDumpRank = comm.world_size() > 1 ? comm.rank() : 0;
    ExecutionRequest fwd = request;
    fwd.mode = ExecutionMode::Forward;
    execute_forward(fwd, comm);

    ExecutionResult result;
    if (request.reduce_loss_on_completion) {
        auto& rs = mRunState;
        reduce_loss(rs, request.batch, request.sequence, comm);
        comm.all_reduce_sum_int(rs.ValidTokenCount.template get<int>(), /*n=*/1, rs.MainStream);
        comm.all_reduce_sum_int(rs.CorrectCount.template get<int>(), /*n=*/1, rs.MainStream);

        CUDA_CHECK(
            cudaMemcpyAsync(rs.NormHost, rs.ValidTokenCount.Data, sizeof(int), cudaMemcpyDeviceToHost, rs.MainStream));
        CUDA_CHECK(
            cudaMemcpyAsync(rs.AccuracyHost, rs.CorrectCount.Data, sizeof(int), cudaMemcpyDeviceToHost, rs.MainStream));
        CUDA_CHECK(cudaDeviceSynchronize());

        int valid_tokens = *reinterpret_cast<int*>(rs.NormHost);
        int correct_tokens = *reinterpret_cast<int*>(rs.AccuracyHost);
        if (valid_tokens > 0) {
            float avg_valid = static_cast<float>(valid_tokens) / static_cast<float>(std::max(1, comm.world_size()));
            *rs.LossHost /= avg_valid;
            *rs.AccuracyHost = (static_cast<float>(correct_tokens) / static_cast<float>(valid_tokens)) * 100.0f;
        } else {
            *rs.LossHost = 0.0f;
            *rs.AccuracyHost = 0.0f;
        }
        result.loss = *rs.LossHost;
        result.accuracy = *rs.AccuracyHost;
        rs.temp_free(rs.non_block_activations().output);
    }
    return result;
}

ExecutionResult GraphExecutor::execute_backward(const ExecutionRequest& request, NCCLCommunicator& comm) {
    mDumpRank = comm.world_size() > 1 ? comm.rank() : 0;
    validate_execution_request(request);
    if (request.mode != ExecutionMode::Backward) {
        throw std::runtime_error("GraphExecutor::execute_backward received a non-backward execution request");
    }

    auto& rs = mRunState;
    auto& grads = mGrads;
    const auto& config = mConfig;
    rs.GradAccumSteps = std::max(1, request.grad_accum_steps);
    rs.WorldSize = std::max(1, comm.world_size());
    if (request.has_last_inputs_cpu) {
        mLastInputsCpu = request.last_inputs_cpu;
    }

    const bool in_capture = stream_is_capturing(rs.MainStream);
    const cudaStream_t copy_stream = in_capture ? rs.MainStream : rs.side_stream();
    if (!in_capture) {
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, rs.BackwardDone, 0));
    }
    for (const auto& copy : request.input_copies) {
        if (!copy.source.Data || !copy.destination.Data) {
            throw std::runtime_error("execution request runtime copy '" + copy.name +
                                     "' has null source or destination");
        }
        if (copy.transform == RuntimeCopyTransform::ReplicateSinglePlaneToThree) {
            const std::size_t plane_bytes =
                static_cast<std::size_t>(request.decoding() ? request.batch : copy.destination.Sizes[1]) *
                static_cast<std::size_t>(request.decoding() ? request.sequence : copy.destination.Sizes[2]) *
                get_dtype_size(copy.destination.DType);
            for (int p = 0; p < 3; ++p) {
                auto* dst = static_cast<std::byte*>(copy.destination.Data) + p * plane_bytes;
                CUDA_CHECK(cudaMemcpyAsync(dst, copy.source.Data, copy.source.bytes(), copy.kind, copy_stream));
            }
        } else {
            CUDA_CHECK(
                cudaMemcpyAsync(copy.destination.Data, copy.source.Data, copy.source.bytes(), copy.kind, copy_stream));
        }
    }
    if (!request.input_copies.empty()) {
        record_event_if_not_capturing(rs.TransferDone, copy_stream);
    }

    if (request.micro_step == 0) {
        const cudaStream_t grad_stream = in_capture ? rs.MainStream : rs.side_stream();
        grads.start_micro_step(grad_stream, request.micro_step, request.grad_accum_steps);
        record_event_if_not_capturing(rs.side_stream_event(), grad_stream);
    } else {
        grads.start_micro_step(rs.MainStream, request.micro_step, request.grad_accum_steps);
    }

    fill_zero(rs.non_block_gradients().d_ln_final, rs.MainStream);
    if (rs.non_block_gradients().d_embeddings.Data && !rs.is_lora_only_mode()) {
        fill_zero(rs.non_block_gradients().d_embeddings, rs.MainStream);
    }
    if (config.NumLayers > 0) {
        if (Tensor* d_res_ffn = block_gradient_ptr(rs, config.NumLayers - 1, TensorSlot::BlockDResFFN)) {
            fill_zero(*d_res_ffn, rs.MainStream);
        }
    }
    rs.zero_activation_gradients(rs.MainStream);

    const bool last_step = request.micro_step == request.grad_accum_steps - 1;
    // The loss and valid-token all-reduces are enqueued after the backward, not before it. Enqueued
    // here, they would sit in front of the whole backward on the main stream until every other rank
    // had finished its forward, while this rank's worker thread kept enqueueing the backward behind
    // them. A worker that then blocks inside a library call holding a process-wide lock (cuBLAS grouped
    // GEMM held one across a launch; cuDNN's first execute of a plan holds the driver's library lock
    // while it waits for its GPU to go idle) keeps another rank from ever reaching its all-reduce, and
    // every rank hangs (#210, #212). Nothing in the backward reads either value: the gradients are
    // sums, and the optimizer applies the global token count.
    const bool reduce_loss_after_backward = last_step && request.reduce_loss_on_completion && !mSkipGradReduce;
    if (reduce_loss_after_backward) {
        // This rank's loss sum is taken now: in graphs whose loss backward takes the losses buffer as
        // its d_loss, the backward overwrites it with the seed.
        deterministic_sum(rs.LossSum.template get<float>(),
                          rs.Losses.template get<float>(),
                          static_cast<std::size_t>(request.batch) * static_cast<std::size_t>(request.sequence),
                          rs.MainStream);
    }

    if (!in_capture) {
        if (!request.input_copies.empty()) {
            CUDA_CHECK(cudaStreamWaitEvent(rs.MainStream, rs.TransferDone, 0));
        }
        if (request.micro_step == 0) {
            CUDA_CHECK(cudaStreamWaitEvent(rs.MainStream, rs.side_stream_event(), 0));
        }
    }

    std::vector<RuntimeBinding> runtime_bindings = materialize_runtime_bindings(request);
    mCompiledExecutor->set_runtime_bindings(&runtime_bindings);
    mCompiledExecutor->set_execution_request_context(&request);
    mActiveExecutionRequest = &request;
    execute_backward(request.batch,
                     request.sequence,
                     comm,
                     request.grad_accum_steps,
                     request.micro_step,
                     request.backward_hook,
                     /*skip_zeroing=*/true);
    mCompiledExecutor->set_execution_request_context(nullptr);
    mCompiledExecutor->set_runtime_bindings(nullptr);
    mActiveExecutionRequest = nullptr;

    grads.end_micro_step(rs.MainStream, comm);
    if (last_step && comm.world_size() > 1 && !mSkipGradReduce) {
        // The per-layer reductions run on the side stream, eagerly only (a capture skips them).
        if (grads.is_overlapped_enabled() && !in_capture) {
            CUDA_CHECK(cudaEventRecord(rs.side_stream_event(), rs.side_stream()));
            CUDA_CHECK(cudaStreamWaitEvent(rs.MainStream, rs.side_stream_event(), 0));
        }
        grads.reduce_all_async(comm, rs.MainStream, rs.all_reduce_done_event());
    }
    if (reduce_loss_after_backward) {
        // Losses[0] ends up holding the reduced loss, as it did when the sum was taken in place.
        CUDA_CHECK(
            cudaMemcpyAsync(rs.Losses.Data, rs.LossSum.Data, sizeof(float), cudaMemcpyDeviceToDevice, rs.MainStream));
        comm.reduce_loss(rs.Losses.template get<float>(), rs.MainStream);
        CUDA_CHECK(cudaMemcpyAsync(rs.LossHost,
                                   rs.Losses.template get<float>(),
                                   sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   rs.MainStream));
        comm.all_reduce_sum_int(rs.ValidTokenCount.template get<int>(), /*n=*/1, rs.MainStream);
    }
    record_event_if_not_capturing(rs.BackwardDone, rs.MainStream);
    if (!request.input_copies.empty()) {
        sync_event_if_not_capturing(rs.TransferDone, rs.MainStream);
    }
    return {};
}

// ============================================================================
// Document masking (Flash Attention varlen)
// ============================================================================

void GraphExecutor::enable_doc_masking_pad_to_max(int max_num_docs, int num_micro_steps) {
    if (max_num_docs <= 0 || num_micro_steps <= 0) return;
    mDocMaskingPadMaxDocs = max_num_docs;
    mDocMaskingPadMicroSteps = num_micro_steps;
    // mCuSeqlensCpu is laid out as num_micro_steps slices, each of
    // (max_num_docs+1) int32 entries. Each slice has a stable host
    // address (no realloc once reserved), so captured H2D memcpys
    // recording src=mCuSeqlensCpu.data()+slice_offset stay valid across
    // replays.
    const std::size_t slice_count = static_cast<std::size_t>(max_num_docs + 1);
    const std::size_t total_count = static_cast<std::size_t>(num_micro_steps) * slice_count;
    if (mCuSeqlensCpu.capacity() < total_count) {
        mCuSeqlensCpu.reserve(total_count);
    }
    mCuSeqlensCpu.assign(total_count, 0);
}

void GraphExecutor::reissue_cu_seqlens_for_micro_step(int micro_step) {
    if (mDocMaskingPadMaxDocs <= 0 || !mCuSeqlensGpu) return;
    if (micro_step < 0 || micro_step >= mDocMaskingPadMicroSteps) return;
    const std::size_t slice_count = static_cast<std::size_t>(mDocMaskingPadMaxDocs + 1);
    const std::size_t slice_offset = static_cast<std::size_t>(micro_step) * slice_count;
    if (slice_offset + slice_count > mCuSeqlensCpu.size()) return;
    CUDA_CHECK(cudaMemcpyAsync(mCuSeqlensGpu,
                               mCuSeqlensCpu.data() + slice_offset,
                               slice_count * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice,
                               mRunState.MainStream));
}

void GraphExecutor::stage_cu_seqlens_for_micro_step(int micro_step,
                                                    const std::int32_t* cu_seqlens_cpu,
                                                    int count,
                                                    int total_q) {
    if (mDocMaskingPadMaxDocs <= 0) return;
    if (micro_step < 0 || micro_step >= mDocMaskingPadMicroSteps) return;
    const std::size_t slice_count = static_cast<std::size_t>(mDocMaskingPadMaxDocs + 1);
    const std::size_t slice_offset = static_cast<std::size_t>(micro_step) * slice_count;
    if (slice_offset + slice_count > mCuSeqlensCpu.size()) return;
    // Copy actual cu_seqlens entries.
    const int copy_count = std::min(count, mDocMaskingPadMaxDocs + 1);
    for (int i = 0; i < copy_count; ++i) {
        mCuSeqlensCpu[slice_offset + i] = cu_seqlens_cpu[i];
    }
    // Pad trailing slots with total_q so the kernel's per-doc seqlen
    // computation yields 0 for empty docs (early-return in the kernel).
    for (std::size_t i = static_cast<std::size_t>(copy_count); i < slice_count; ++i) {
        mCuSeqlensCpu[slice_offset + i] = total_q;
    }
}

void GraphExecutor::set_doc_masking(const std::int32_t* cu_seqlens_cpu,
                                    int num_docs,
                                    int max_seqlen,
                                    int total_q,
                                    int micro_step) {
    const int count = num_docs + 1;
    // Reserve mCuSeqlensCpu to worst-case (total_q + 1 entries) up front so
    // its data() pointer stays stable across subsequent calls. Under full-
    // step CUDA graph capture the H2D memcpy below is recorded into the
    // captured graph as a memcpy node with the host source pointer baked
    // in; if mCuSeqlensCpu reallocates between capture and replay (or the
    // memcpy uses the caller-supplied parameter, which is itself a
    // transient std::vector::data() that's destroyed when set_doc_masking
    // returns), the replay reads from freed/relocated memory and the
    // captured graph crashes. Source the memcpy from the stable member
    // buffer instead.
    const bool pad_to_max = mDocMaskingPadMaxDocs > 0;
    int memcpy_count = count;
    int slice_offset = 0;
    if (pad_to_max) {
        const int padded_count = mDocMaskingPadMaxDocs + 1;
        const int active_ms = std::clamp(micro_step, 0, mDocMaskingPadMicroSteps - 1);
        slice_offset = active_ms * padded_count;
        memcpy_count = padded_count;
        // Stage actual cu_seqlens for this micro-step into its slice and
        // pad trailing entries with total_q (empty doc slots). The kernel's
        // actual_seqlen_q = cu_seqlens[bidb+1] - cu_seqlens[bidb] is 0
        // for trailing slots, so the per-block early-return makes them
        // no-ops. mCuSeqlensCpu is sized at enable time so the slice is
        // always valid.
        stage_cu_seqlens_for_micro_step(active_ms, cu_seqlens_cpu, count, total_q);
    } else {
        if (mCuSeqlensCpu.capacity() < static_cast<std::size_t>(total_q + 1)) {
            mCuSeqlensCpu.reserve(static_cast<std::size_t>(total_q + 1));
        }
        mCuSeqlensCpu.assign(cu_seqlens_cpu, cu_seqlens_cpu + count);
    }
    if (const char* env = std::getenv("SUROGATE_DEBUG_CU_SEQLENS")) {
        if (env[0] == '1') {
            std::cerr << "[cu_seqlens] gpu=" << mCuSeqlensGpu << " count=" << mCuSeqlensCount << " -> " << memcpy_count
                      << " num_docs=" << num_docs << " max_seqlen=" << max_seqlen << " total_q=" << total_q
                      << " ms=" << micro_step << " pad=" << (pad_to_max ? 1 : 0) << " slice_off=" << slice_offset
                      << " cpu_data=" << static_cast<void*>(mCuSeqlensCpu.data() + slice_offset) << "\n";
        }
    }
    // Grow-only GPU buffer. CUDA graph capture bakes mCuSeqlensGpu into
    // the attention kernel's args buffer; shrinking via cudaFree would
    // leave captured graphs pointing at freed memory, causing wrong-data
    // reads on replay (visible as 1e32 grad norms at gas>1 force-capture).
    if (!mCuSeqlensGpu || mCuSeqlensCount < memcpy_count) {
        if (mCuSeqlensGpu) {
            CUDA_CHECK(cudaFree(mCuSeqlensGpu));
            mCuSeqlensGpu = nullptr;
        }
        // Allocate to worst-case so subsequent shrinks never re-alloc.
        // Worst case per-doc = 1 token → num_docs = total_q; count = total_q+1.
        const int cap_count = std::max(memcpy_count, total_q + 1);
        CUDA_CHECK(cudaMalloc(&mCuSeqlensGpu, static_cast<std::size_t>(cap_count) * sizeof(std::int32_t)));
        mCuSeqlensCount = cap_count;
        if (const char* env = std::getenv("SUROGATE_DEBUG_CU_SEQLENS")) {
            if (env[0] == '1') {
                std::cerr << "[cu_seqlens] allocated gpu=" << mCuSeqlensGpu << " cap=" << cap_count << "\n";
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(mCuSeqlensGpu,
                               mCuSeqlensCpu.data() + slice_offset,
                               static_cast<std::size_t>(memcpy_count) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice,
                               mRunState.MainStream));
    // Under full-step CUDA graph capture the flash-varlen kernel bakes
    // num_docs/max_seqlen/total_q into its kernel-args buffer at capture
    // time. A later step whose max_seqlen exceeds the captured step's
    // silently truncates attention at the captured length; likewise a
    // later step with more docs than captured skips tail docs.
    //
    // Fix (Phase 4 path of least resistance):
    //   max_seqlen → T (sequence_len) — worst-case per-doc bound,
    //     cu_seqlens bounds the real work.
    //   num_docs   → if the new value exceeds the captured cap, force
    //     a graph re-capture (reset_cuda_graphs). Otherwise replay is
    //     safe as long as trailing cu_seqlens entries point at total_q
    //     (empty docs).
    //   total_q    → B*T (the captured buffer is already allocated
    //     worst-case).
    // Activated only under force-full-capture; leaves split-attention
    // path untouched.
    const bool force_full_capture = std::getenv("SUROGATE_FORCE_FULL_GRAPH_CAPTURE") != nullptr;
    int effective_num_docs = num_docs;
    int effective_max_seqlen = max_seqlen;
    int effective_total_q = total_q;
    if (pad_to_max) {
        // Cap-and-pad: lock the kernel-arg dims to worst case. The captured
        // grid (num_m_block, params.b, params.h) is then independent of
        // per-step doc topology — empty docs from padding become per-block
        // no-ops via the kernel's `if (m_block * kBlockM >= actual_seqlen_q)
        // return` guard. max_seqlen=total_q is the broadest single-doc
        // bound (a single doc spanning all tokens).
        effective_num_docs = mDocMaskingPadMaxDocs;
        effective_max_seqlen = total_q;
        effective_total_q = total_q;
    } else if (force_full_capture) {
        // total_q itself is stable across steps (=B*T). num_docs and
        // max_seqlen vary per batch. For captured kernels we track
        // HIGH-WATER values and recapture when either grows past the
        // captured cap. This avoids the previous blanket pin of
        // max_seqlen to total_q, which triggers a mem_eff kernel bug
        // when args.num_queries >> actual per-doc length
        // (reproducible without capture via the ALWAYS_PIN probe —
        // see plan doc Phase 4 attempt 7 for the investigation).
        effective_total_q = total_q;
        if (mForwardGraph == nullptr) {
            // Fresh capture: seed the high-water marks from this call.
            mCapturedNumDocs = num_docs;
            mCapturedMaxSeqlen = max_seqlen;
            effective_num_docs = num_docs;
            effective_max_seqlen = max_seqlen;
        } else if (num_docs != mCapturedNumDocs || max_seqlen != mCapturedMaxSeqlen) {
            // mem_eff's backward kernel produces catastrophically
            // wrong gradients when args.num_queries != actual max
            // doc length in the batch — triggers pin bug
            // (reproducible without capture, see plan Phase 4
            // attempt 7). Any mismatch between captured and current
            // (in either direction) requires a recapture. Trade-off:
            // more recaptures in early training until max_seqlen
            // settles, but each step's kernel args match its actual
            // batch, keeping gradients correct.
            if (const char* dbg = std::getenv("SUROGATE_DEBUG_CU_SEQLENS")) {
                if (dbg[0] == '1') {
                    std::cerr << "[cu_seqlens] RECAPTURE: num_docs " << mCapturedNumDocs << " -> " << num_docs
                              << " max_seqlen " << mCapturedMaxSeqlen << " -> " << max_seqlen << "\n";
                }
            }
            reset_cuda_graphs();
            mCapturedNumDocs = num_docs;
            mCapturedMaxSeqlen = max_seqlen;
            effective_num_docs = num_docs;
            effective_max_seqlen = max_seqlen;
        }
        // else: both num_docs and max_seqlen match the captured values;
        // replay uses the current cu_seqlens (memcpy'd above) directly.
    }
    mDocMaskingNumDocs = effective_num_docs;
    mDocMaskingMaxSeqlen = effective_max_seqlen;
    mDocMaskingTotalQ = effective_total_q;
    if (mCompiledExecutor) {
        mCompiledExecutor->set_doc_masking_context(mCuSeqlensGpu,
                                                   mCuSeqlensCpu.data(),
                                                   effective_num_docs,
                                                   effective_max_seqlen,
                                                   effective_total_q);
    }
}

void GraphExecutor::clear_doc_masking() {
    if (mCompiledExecutor) {
        mCompiledExecutor->clear_doc_masking_context();
    }
    mDocMaskingNumDocs = 0;
    mDocMaskingMaxSeqlen = 0;
    mDocMaskingTotalQ = 0;
    // Keep GPU buffer allocated for reuse (freed in destructor)
}

// ---- Debug-only dispatch-PP sub-range parity helpers ----------------------
namespace {

// Resident output-residual buffer of a transformer block, mirroring the
// fallback chain in resolve_last_block_output (BlockHOut, then MLPDown, then
// ResidualAtt). This is the hidden state handed block -> block.
Tensor* dbg_block_residual_out(DslRunState& rs, int layer) {
    if (Tensor* t = block_activation_ptr(rs, layer, TensorSlot::BlockHOut); t && t->Data) return t;
    if (Tensor* t = block_activation_ptr(rs, layer, TensorSlot::BlockMLPDown); t && t->Data) return t;
    if (Tensor* t = block_activation_ptr(rs, layer, TensorSlot::BlockResidualAtt); t && t->Data) return t;
    return nullptr;
}

// Copy a device tensor (BF16 or FP32) to a host float32 vector.
std::vector<float> dbg_tensor_to_host_f32(const Tensor& t, cudaStream_t stream) {
    const std::size_t n = t.nelem();
    std::vector<float> out(n, 0.0f);
    if (n == 0 || !t.Data) return out;
    if (t.DType == ETensorDType::FP32) {
        CUDA_CHECK(cudaMemcpyAsync(out.data(), t.Data, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (t.DType == ETensorDType::BF16) {
        std::vector<std::uint16_t> tmp(n);
        CUDA_CHECK(cudaMemcpyAsync(tmp.data(), t.Data, n * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < n; ++i) {
            std::uint32_t bits = static_cast<std::uint32_t>(tmp[i]) << 16;
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            out[i] = f;
        }
    } else {
        throw std::runtime_error("dispatch-PP: unsupported tensor dtype for host copy");
    }
    return out;
}

// Round-trip a tensor's raw device bytes through host memory (D2H then H2D into
// the same buffer) — proves the value survives a CPU-boundary handoff.
void dbg_roundtrip_through_host(Tensor& t, cudaStream_t stream) {
    const std::size_t bytes = t.bytes();
    if (bytes == 0 || !t.Data) {
        throw std::runtime_error("dispatch-PP: empty tensor for host round-trip");
    }
    std::vector<std::byte> host(bytes);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), t.Data, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpyAsync(t.Data, host.data(), bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

void GraphExecutor::set_forward_op_range(
    std::size_t lo, std::size_t hi, bool skip_init, bool skip_finalize, bool force_linear) {
    if (mCompiledExecutor)
        mCompiledExecutor->set_forward_op_range(lo, hi, skip_init, skip_finalize, force_linear);
}
void GraphExecutor::clear_forward_op_range() {
    if (mCompiledExecutor) mCompiledExecutor->clear_forward_op_range();
}
void GraphExecutor::set_backward_op_range(
    std::size_t lo, std::size_t hi, bool skip_init, bool skip_finalize, bool force_linear) {
    if (mCompiledExecutor)
        mCompiledExecutor->set_backward_op_range(lo, hi, skip_init, skip_finalize, force_linear);
}
void GraphExecutor::clear_backward_op_range() {
    if (mCompiledExecutor) mCompiledExecutor->clear_backward_op_range();
}
void GraphExecutor::set_backward_layer_range(int lo, int hi, bool include_loss, bool include_embed) {
    if (mCompiledExecutor) mCompiledExecutor->set_backward_layer_range(lo, hi, include_loss, include_embed);
}
void GraphExecutor::clear_backward_layer_range() {
    if (mCompiledExecutor) mCompiledExecutor->clear_backward_layer_range();
}

void GraphExecutor::set_preserve_layer(int layer) {
    if (mCompiledExecutor) mCompiledExecutor->set_preserve_layer(layer);
}

void GraphExecutor::set_skip_grad_reduce(bool skip) {
    mSkipGradReduce = skip;
    if (mCompiledExecutor) mCompiledExecutor->set_skip_grad_reduce(skip);
}

surogate::PinnedBytes GraphExecutor::read_named_bytes(const std::string& name) {
    surogate::PinnedBytes host;
    if (!mCompiledExecutor) return host;
    const Tensor* t = mCompiledExecutor->try_get_tensor(name);
    if (!t || !t->Data || t->bytes() == 0) {
        return host;
    }
    host.resize(t->bytes());  // pooled pinned block, not zero-filled: the copy below is one DMA
    CUDA_CHECK(cudaMemcpyAsync(host.data(), t->Data, t->bytes(), cudaMemcpyDeviceToHost, mRunState.MainStream));
    CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));
    return host;
}

void GraphExecutor::set_inject_named(StageBoundary items) {
    if (mCompiledExecutor) mCompiledExecutor->set_inject_named(std::move(items));
}

void GraphExecutor::clear_inject_named() {
    if (mCompiledExecutor) mCompiledExecutor->clear_inject_named();
}

void GraphExecutor::restore_stage_base() {
    if (mCompiledExecutor) mCompiledExecutor->restore_stage_base();
}

void GraphExecutor::dispatch_reset_stack() {
    if (mCompiledExecutor) mCompiledExecutor->dispatch_reset_stack();
}

void GraphExecutor::reset_saved_cache() {
    if (mCompiledExecutor) mCompiledExecutor->reset_saved_cache();
}

std::size_t GraphExecutor::retire_saved_layers(int lo, int hi, const char* phase, int stage) {
    if (!mCompiledExecutor) return 0;
    const std::size_t retired =
        mCompiledExecutor->retire_saved_layers(mCompiledForward.get(), mCompiledBackward.get(), lo, hi);
    static const bool trace = [] {
        const char* env = std::getenv("SUROGATE_DPP_MEM_TRACE");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    if (trace) {
        const auto& cache = mCompiledExecutor->saved_cache();
        std::size_t free_b = 0, total_b = 0;
        (void)sinfer::device_mem_get_info(&free_b, &total_b);
        constexpr double MiB = 1024.0 * 1024.0;
        std::fprintf(stderr,
                     "[dpp-mem] device=%d phase=%s stage=%d blocks=%d-%d retired=%.0fMiB saved=%d/%.0fMiB "
                     "pool=%.0fMiB stack_used=%.0fMiB stack_peak=%.0fMiB stack_cap=%.0fMiB free=%.0fMiB\n",
                     mRunState.DeviceId,
                     phase ? phase : "-",
                     stage,
                     lo,
                     hi,
                     retired / MiB,
                     cache.count(),
                     cache.total_plain_bytes() / MiB,
                     cache.pool_bytes() / MiB,
                     mRunState.Stack.bytes_used() / MiB,
                     mRunState.Stack.max_utilization() / MiB,
                     mRunState.Stack.capacity() / MiB,
                     free_b / MiB);
    }
    return retired;
}

std::vector<float> GraphExecutor::last_block_hidden_f32() {
    // The last block's output residual is the dispatch-PP boundary hidden. It is
    // a resident block slot while execution state is live (read before finalize),
    // or a named residual tensor. Try the block slot first, then the names the
    // debug-dump path resolves.
    const int last = static_cast<int>(mConfig.NumLayers) - 1;
    if (Tensor* t = dbg_block_residual_out(mRunState, last); t && t->Data) {
        return dbg_tensor_to_host_f32(*t, mRunState.MainStream);
    }
    if (mCompiledExecutor) {
        static const char* kNames[] = {"residual_final", "final_residual", "xF", "ln_final", "xN", "residualN"};
        for (const char* nm : kNames) {
            if (const Tensor* t = mCompiledExecutor->try_get_tensor_fuzzy(nm); t && t->Data) {
                return dbg_tensor_to_host_f32(*t, mRunState.MainStream);
            }
        }
    }
    throw std::runtime_error("last_block_hidden_f32: could not resolve the final hidden state");
}

void GraphExecutor::roundtrip_block_residual(int block) {
    Tensor* t = dbg_block_residual_out(mRunState, block);
    if (!t) {
        throw std::runtime_error("roundtrip_block_residual: no resident residual for block");
    }
    dbg_roundtrip_through_host(*t, mRunState.MainStream);
}

std::vector<float> GraphExecutor::block_grad_norms() {
    const int num_layers = static_cast<int>(mConfig.NumLayers);
    std::vector<double> sumsq(static_cast<std::size_t>(std::max(0, num_layers)), 0.0);
    const auto& gmap = mGrads.grads();
    for (const auto& name : mGrads.param_names()) {
        int layer_idx = -1;
        std::string field;
        if (!parse_block_param(name, layer_idx, field)) {
            continue;  // non-block params (embedding, lm_head, final norm) excluded
        }
        if (layer_idx < 0 || layer_idx >= num_layers) {
            continue;
        }
        auto it = gmap.find(name);
        if (it == gmap.end() || !it->second.Data) {
            continue;
        }
        const std::vector<float> g = dbg_tensor_to_host_f32(it->second, mRunState.MainStream);
        double s = 0.0;
        for (float v : g) {
            s += static_cast<double>(v) * static_cast<double>(v);
        }
        sumsq[static_cast<std::size_t>(layer_idx)] += s;
    }
    std::vector<float> norms(static_cast<std::size_t>(std::max(0, num_layers)), 0.0f);
    for (int L = 0; L < num_layers; ++L) {
        norms[static_cast<std::size_t>(L)] = static_cast<float>(std::sqrt(sumsq[static_cast<std::size_t>(L)]));
    }
    return norms;
}

}  // namespace dsl
