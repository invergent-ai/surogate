// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// Copyright (c) 2025, IST Austria, developed by Erik Schultheis
// SPDX-License-Identifier: Apache-2.0
//

#include "py_train.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <thread>
#include <tuple>
#include <vector>
#include <iostream>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "utilities/gpu_info.h"
#include "utilities/dtype.h"
#include "runtime/training/checkpoint.h"
#include "runtime/training/dataloader.h"
#include "runtime/training/logging.h"
#include "utilities/comm.h"
#include "utilities/pair_comm.h"
#include "kernels/kernels.h"
#include "runtime/training/model.h"
#include "runtime/core/model_factory.h"
#include "runtime/lora/lora_config.h"
#include "runtime/dsl/dsl_model.h"
#include "runtime/dsl/dispatch_pp_plan.h"
#include "runtime/dsl/shared_master_store.h"
#include "runtime/dsl/dsl_weight_manager.h"
#include "runtime/dsl/dsl_grad_store.h"
#include "runtime/dsl/dsl_runtime.h"
#include "runtime/executor/graph_executor.h"
#include "runtime/optimizers/normuon.h"
#include "serve/core/unified_memory.h"

namespace {
bool env_enabled(const char* name) {
    if (!name || !*name) {
        return false;
    }
    const char* value = std::getenv(name);
    if (!value) {
        return false;
    }
    if (std::strcmp(value, "0") == 0 || std::strcmp(value, "false") == 0) {
        return false;
    }
    return true;
}

inline int host_batch_row_for_local_rank(int local_rank, int ep_size) {
    // Default EP behavior: ranks in the same EP group consume the same host row.
    // This keeps non-expert forward/backward numerically aligned across EP ranks.
    if (ep_size > 1) {
        return local_rank / ep_size;
    }
    return local_rank;
}

inline int round_up_pow2_int(int value) {
    if (value <= 1) return 1;
    int rounded = 1;
    while (rounded < value && rounded < (1 << 30)) {
        rounded <<= 1;
    }
    return rounded;
}

long env_long_mb(const char* name, long default_value) {
    const char* value = std::getenv(name);
    if (!value) {
        return default_value;
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    return (end != value && parsed >= 0) ? parsed : default_value;
}

}  // namespace

namespace {
void copy_from_float(void* dst, ETensorDType dtype, const float* src, std::size_t n) {
    if (!dst || n == 0) {
        return;
    }
    if (!src) {
        std::memset(dst, 0, n * get_dtype_size(dtype));
        return;
    }
    switch (dtype) {
        case ETensorDType::FP32: {
            std::memcpy(dst, src, n * sizeof(float));
            break;
        }
        case ETensorDType::BF16: {
            auto* out = reinterpret_cast<nv_bfloat16*>(dst);
            for (std::size_t i = 0; i < n; ++i) {
                out[i] = __float2bfloat16(src[i]);
            }
            break;
        }
        case ETensorDType::FP16: {
            auto* out = reinterpret_cast<half*>(dst);
            for (std::size_t i = 0; i < n; ++i) {
                out[i] = __float2half(src[i]);
            }
            break;
        }
        default: throw std::runtime_error("set_visual_inputs: unsupported dtype for visual embeds");
    }
}

void zero_tensor(Tensor& t) {
    if (t.Data && t.bytes() > 0) {
        std::memset(t.Data, 0, static_cast<std::size_t>(t.bytes()));
    }
}
}  // namespace

static void fill_sequential_position_ids(std::int32_t* dst, int planes, int B, int T) {
    for (int p = 0; p < planes; ++p) {
        for (int b = 0; b < B; ++b) {
            std::int32_t* row = dst + (p * B + b) * T;
            for (int t = 0; t < T; ++t) {
                row[t] = t;
            }
        }
    }
}

/// One GPU's [B, T] slice of host position ids, written into its position buffer.
///
/// `src_planes == 1` is the text layout: one plane, repeated into every plane the buffer has
/// (MRoPE text positions agree on all three axes). `src_planes > 1` is [planes, rows, T] with
/// `plane_stride` = rows * T elements between planes: one plane per rotary axis, as an image needs
/// (its tokens share a temporal position and differ in height and width). The count must match
/// the buffer's; a model with one plane has no use for more.
static void copy_position_planes(Tensor& pos_buf,
                                 const std::int32_t* position_ids,
                                 int src_planes,
                                 std::size_t plane_stride,
                                 int src_row,
                                 std::size_t bt) {
    auto* pb = pos_buf.get<std::int32_t>();
    const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
    const auto row_offset = static_cast<std::ptrdiff_t>(src_row) * static_cast<std::ptrdiff_t>(bt);
    if (src_planes <= 1) {
        const auto* src = position_ids + row_offset;
        for (int p = 0; p < pos_planes; ++p) {
            std::memcpy(pb + p * bt, src, bt * sizeof(std::int32_t));
        }
        return;
    }
    if (src_planes != pos_planes) {
        throw std::invalid_argument(fmt::format(
            "position_ids carry {} planes but the model takes {}", src_planes, pos_planes));
    }
    for (int p = 0; p < pos_planes; ++p) {
        const auto* src = position_ids + static_cast<std::ptrdiff_t>(p) * static_cast<std::ptrdiff_t>(plane_stride) +
                          row_offset;
        std::memcpy(pb + p * bt, src, bt * sizeof(std::int32_t));
    }
}

/// The chunked SFT step and eval read each chunk's packed-document window off position resets
/// (chunk_pack_meta_from_positions), which assumes one plane counting up by one; MRoPE planes do not
/// (an image's tokens hold one temporal position), so chunking them would misplace documents.
static void refuse_chunked_position_planes(const char* what, int position_planes) {
    if (position_planes > 1) {
        throw std::invalid_argument(fmt::format(
            "{}: per-axis (MRoPE) position ids are not supported with sequence chunks; "
            "use sequence_chunks: 1 for image training",
            what));
    }
}

/**
 * @brief Construct a multi-GPU trainer and launch one worker thread per GPU.
 *
 * Creates NCCL communicators and per-rank worker threads, then waits until all workers
 * have initialized their model/run-state and the trainer is ready to accept work.
 *
 * @param ngpus Number of GPUs to use. If 0, use all visible CUDA devices.
 * @param config Model architecture configuration (layer counts, hidden sizes, etc.).
 * @param options Runtime/training options (precision, sharding, etc.).
 * @param batch_size Per-GPU micro-batch size (B).
 * @param seq_len Sequence length (T).
 * @param grad_accum Number of micro-steps to accumulate before calling update().
 * @param memcpy_all_gather If true, use memcpy-based path for all_gather (implementation-defined).
 * @param memcpy_send_recv If true, use memcpy-based path for send/recv (implementation-defined).
 *
 * @throws std::runtime_error If requested GPUs exceed available device count.
 */
MultiGPUPyTrainer::MultiGPUPyTrainer(int ngpus,
                                     const PretrainedConfig& config,
                                     RuntimeOptions options,
                                     int batch_size,
                                     int seq_len,
                                     int grad_accum,
                                     bool memcpy_all_gather,
                                     bool memcpy_send_recv,
                                     std::optional<LoRAAdapterConfig> lora_config,
                                     std::optional<modules::QLoRAConfig> qlora_config)
    : mConfig(config.clone()),
      mOptions(options),
      mLoRAConfig(lora_config),
      mQLoRAConfig(qlora_config),
      B(batch_size),
      T(seq_len),
      mGradAccumulation(grad_accum) {
    int gpus_available = 0;
    CUDA_CHECK(cudaGetDeviceCount(&gpus_available));
    if (ngpus == 0) {
        ngpus = gpus_available;
    }

    if (ngpus > gpus_available) {
        throw std::runtime_error(fmt::format("Requested {} GPUs, only {} available", ngpus, gpus_available));
    }
    mContexts.resize(ngpus);
    init_async_slots(ngpus);
    ::surogate::reset_worker_phases();  // no phase of an earlier trainer in this process is reported
    // The poke handler and its backtrace warm-up (loads the unwinder) now, before any worker runs: never first on a stall.
    ::surogate::install_poke_handler();
    mThreads =
        NCCLCommunicator::launch_communicators(ngpus, memcpy_all_gather, memcpy_send_recv, [&](NCCLCommunicator& comm) {
            try {
                this->main_loop(comm);
            } catch (...) {
                mHasCrashed = true;
                throw;
            }
        });

    while (!mIsRunning && !mHasCrashed) {
        std::this_thread::yield();
    }
    if (mHasCrashed) {
        rethrow_worker_crash();
    }
}

/**
 * @brief Construct a multi-GPU trainer for multi-node training (Ray).
 *
 * Creates NCCL communicators using externally-provided NCCL IDs for cross-node coordination.
 * Used when training is orchestrated by Ray, where NCCL IDs are shared via Ray's object store.
 *
 * @param ngpus Number of local GPUs on this node.
 * @param node_rank This node's rank (0 to num_nodes-1).
 * @param num_nodes Total number of nodes in the cluster.
 * @param nccl_id 128-byte NCCL unique ID for global communicator (shared across all nodes).
 *                Node master communicator is derived internally via ncclCommSplit.
 * @param config Model architecture configuration.
 * @param options Runtime/training options.
 * @param batch_size Per-GPU micro-batch size.
 * @param seq_len Sequence length.
 * @param grad_accum Number of micro-steps before optimizer update.
 * @param memcpy_all_gather Enable memcpy-based all-gather.
 * @param memcpy_send_recv Enable memcpy-based send/recv.
 * @param lora_config Optional LoRA configuration.
 * @param qlora_config Optional QLoRA configuration.
 */
MultiGPUPyTrainer::MultiGPUPyTrainer(int ngpus,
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
                                     std::optional<LoRAAdapterConfig> lora_config,
                                     std::optional<modules::QLoRAConfig> qlora_config)
    : mConfig(config.clone()),
      mOptions(options),
      mLoRAConfig(lora_config),
      mQLoRAConfig(qlora_config),
      B(batch_size),
      T(seq_len),
      mGradAccumulation(grad_accum) {
    int gpus_available = 0;
    CUDA_CHECK(cudaGetDeviceCount(&gpus_available));
    if (ngpus == 0) {
        ngpus = gpus_available;
    }

    if (ngpus > gpus_available) {
        throw std::runtime_error(fmt::format("Requested {} GPUs, only {} available", ngpus, gpus_available));
    }

    // Copy NCCL ID to owned storage. The caller's buffer (nanobind nb::bytes) may be
    // destroyed before the worker threads read the ID in ncclCommInitRank.
    std::array<std::byte, 128> nccl_id_owned{};
    std::memcpy(nccl_id_owned.data(), nccl_id, 128);

    mContexts.resize(ngpus);
    init_async_slots(ngpus);
    ::surogate::reset_worker_phases();  // no phase of an earlier trainer in this process is reported
    // The poke handler and its backtrace warm-up (loads the unwinder) now, before any worker runs: never first on a stall.
    ::surogate::install_poke_handler();
    mThreads = NCCLCommunicator::launch_communicators_multinode(ngpus,
                                                                node_rank,
                                                                num_nodes,
                                                                nccl_id_owned.data(),
                                                                memcpy_all_gather,
                                                                memcpy_send_recv,
                                                                [&](NCCLCommunicator& comm) {
                                                                    try {
                                                                        this->main_loop(comm);
                                                                    } catch (...) {
                                                                        mHasCrashed = true;
                                                                        throw;
                                                                    }
                                                                });

    while (!mIsRunning && !mHasCrashed) {
        std::this_thread::yield();
    }
    if (mHasCrashed) {
        rethrow_worker_crash();
    }
}

/**
 * @brief Stop all workers and join their threads.
 *
 * Signals termination, synchronizes CUDA devices for each initialized context, then joins
 * the NCCL worker threads. Intended to ensure all outstanding GPU work completes before exit.
 */
MultiGPUPyTrainer::~MultiGPUPyTrainer() {
    mIsRunning = false;

    const bool crashed = mHasCrashed.load() || (mThreads && mThreads->has_exception());
    if (crashed) {
        // Workers may be stuck in NCCL collectives waiting for a crashed rank,
        // and their pending kernels would also make cudaDeviceSynchronize hang.
        // Abort the comms so everyone can exit, and skip the device syncs. If
        // they stay wedged (driver-lock deadlocks inside NCCL), force-exit: a
        // dead process releases its GPUs, a deadlocked one pins them forever.
        mThreads->abort_async();
        if (!mThreads->wait_exit_for(15000)) {
            fprintf(stderr,
                    "FATAL: MultiGPUPyTrainer workers wedged in NCCL teardown after a crash; "
                    "forcing process exit to avoid a deadlocked trainer\n");
            fflush(nullptr);
            std::_Exit(134);
        }
    } else {
        // make sure all work has finished
        // Use local_rank() for cudaSetDevice, and don't throw from destructor
        for (auto& ctx : mContexts) {
            if (ctx.Communicator) {
                cudaError_t err = cudaSetDevice(ctx.Communicator->local_rank());
                if (err == cudaSuccess) {
                    cudaDeviceSynchronize();
                }
                // Ignore errors - we're in destructor, possibly after a crash
            }
        }
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    try {
        mThreads->join();
    } catch (const std::exception& e) {
        // The exception was already surfaced to the caller via run_work/wait_gpu;
        // rethrowing from a destructor would terminate the process.
        fprintf(stderr, "MultiGPUPyTrainer teardown after error: %s\n", e.what());
        fflush(stderr);
    } catch (...) {
        fprintf(stderr, "MultiGPUPyTrainer teardown after unknown error\n");
        fflush(stderr);
    }

    // Free the cross-GPU shared base masters (after all streaming work has finished).
    dsl::shared_master_store().clear();
}

/**
 * @brief Set the path to a PEFT adapter to merge into base weights during import.
 *
 * Must be called before import_weights(). The adapter's LoRA deltas will be
 * applied to the BF16 base weights before quantization (QLoRA) or storage (BF16).
 */
void MultiGPUPyTrainer::set_adapter_path(std::string path) {
    run_work([path](sThreadContext& ctx) {
        if (auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) {
            dsl_model->set_adapter_path(path);
        }
    });
}

/**
 * @brief Import model weights from disk on all ranks.
 *
 * Runs a synchronized "work item" across all worker threads/ranks.
 *
 * @param path Path to the weights source (format handled by IModel::import_weights()).
 */
void MultiGPUPyTrainer::import_weights(std::string path) {
    run_work([this, path](sThreadContext& ctx) {
        ctx.Model->import_weights(path, true, *ctx.Communicator);

        // Schedule deferred QLoRA offloading auto-tune.  The actual tuning
        // runs after step 0 completes (inside invalidate_cache) when all lazy
        // runtime allocations are settled and gpu_free reflects steady-state.
        if (auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) {
            dsl_model->auto_tune_offloading();
        }

        // Print memory breakdown if enabled (rank 0 only)
        if (mOptions.DebugMemoryBreakdown && ctx.Communicator->rank() == 0) {
            auto& rs = ctx.Model->get_run_state();
            if (rs.Allocator) {
                auto stats = rs.Allocator->get_allocation_segments();
                auto stack_stats = rs.Stack.get_allocation_stats();

                // Build memory breakdown context
                MemoryBreakdownContext breakdown_ctx;
                breakdown_ctx.enabled = true;
                breakdown_ctx.allocator = rs.Allocator.get();
                breakdown_ctx.hidden_size = mConfig->HiddenSize;
                breakdown_ctx.intermediate_size = mConfig->IntermediateSize;
                breakdown_ctx.num_layers = mConfig->NumLayers;
                breakdown_ctx.batch_size = B;
                breakdown_ctx.seq_length = T;

                // Get QLoRA stats if applicable
                auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!dsl_model) {
                    throw std::runtime_error("memory breakdown requires DSL model");
                }
                if (dsl_model->qlora_enabled()) {
                    breakdown_ctx.qlora_quantized_bytes = dsl_model->qlora_quantized_weights_bytes();
                    breakdown_ctx.qlora_savings_ratio = dsl_model->qlora_memory_savings_ratio();
                }

                // Use a temporary logger to print the breakdown
                TrainingRunLogger logger("", 0, TrainingRunLogger::VERBOSE);
                logger.log_allocator(stats, stack_stats, breakdown_ctx);
            }
        }
    });
}

/**
 * @brief Import weights from external GPU pointers (zero-copy from vLLM).
 *
 * Quantized base weights are borrowed from external GPU memory (no disk I/O).
 * Non-quantized weights (norms, biases, embeddings) are loaded from SafeTensors on disk.
 *
 * @param safetensors_path Path to HuggingFace SafeTensors (for non-quantized weights).
 * @param per_gpu_weights  Per-GPU external weight descriptors (one vector per local GPU).
 */
void MultiGPUPyTrainer::import_weights_from_external(std::string safetensors_path,
                                                     std::vector<std::vector<qlora::ExternalWeight>> per_gpu_weights) {
    if (per_gpu_weights.size() != mContexts.size()) {
        throw std::runtime_error(fmt::format("import_weights_from_external: expected {} GPU weight sets, got {}",
                                             mContexts.size(),
                                             per_gpu_weights.size()));
    }

    // Distribute per-GPU weights to each context
    for (int i = 0; i < (int)mContexts.size(); ++i) {
        mContexts[i].Work = nullptr;  // clear any stale work
    }

    // Store per-GPU weights in a shared vector (captured by reference)
    run_work([this, &safetensors_path, &per_gpu_weights](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("import_weights_from_external: DSL model required");
        }

        const int local_rank = ctx.Communicator->local_rank();
        dsl_model->import_weights_from_external(safetensors_path, per_gpu_weights[local_rank], *ctx.Communicator);

        // Schedule deferred QLoRA offloading auto-tune
        dsl_model->auto_tune_offloading();
    });
}

/**
 * @brief Export the model configuration and weights to a directory.
 *
 * Creates the directory (and parents) if needed, writes `config.json`, and writes
 * `model.safetensors`. Executed as a synchronized work item across ranks (with internal
 * coordination handled by the model/communicator).
 *
 * @param path Output directory path.
 */
void MultiGPUPyTrainer::export_model(std::string path) {
    nlohmann::json source_config = nlohmann::json::object();
    if (!mOptions.DslIrJson.empty()) {
        const auto ir = nlohmann::json::parse(mOptions.DslIrJson);
        if (ir.contains("modules") && !ir["modules"].empty()) {
            source_config = ir["modules"][0].value("hf_config", nlohmann::json::object())
                                .value("source_config", nlohmann::json::object());
        }
    }
    run_work([path, source_config](sThreadContext& ctx) {
        std::filesystem::path p(path);
        std::filesystem::create_directories(p);

        if (ctx.Communicator->rank() == 0) {
            save_pretrained_config(*ctx.Model->get_run_state().Config, (p / "config.json").c_str());
            if (!source_config.empty()) {
                std::ifstream input(p / "config.json");
                const auto resolved = nlohmann::json::parse(input);
                input.close();
                auto complete = source_config;
                complete.update(resolved);
                std::ofstream output(p / "config.json");
                output << complete.dump(2) << '\n';
            }
        }
        ctx.Model->export_weights((p / "model.safetensors").c_str(), *ctx.Communicator);
    });
}

/**
 * @brief Export LoRA adapter weights to a directory.
 *
 * Creates the directory (and parents) if needed, writes `adapter_model.safetensors` and
 * `adapter_config.json` in PEFT-compatible format. Only works if the model is a LoRAModel.
 * Executed as a synchronized work item across ranks.
 *
 * @param path Output directory path.
 * @param base_model_path Optional path/name of base model for adapter_config.json.
 * @param dtype "" writes the master dtype; "bf16" rounds FP32 masters to BF16.
 * @throws std::runtime_error If the model is not a LoRAModel.
 */
void MultiGPUPyTrainer::export_adapter(std::string path, std::string base_model_path, std::string dtype) {
    std::optional<ETensorDType> out;
    if (dtype == "bf16") {
        out = ETensorDType::BF16;
    } else if (!dtype.empty()) {
        throw std::invalid_argument("export_adapter: dtype must be \"\" (the master dtype) or \"bf16\", got \"" + dtype +
                                    "\"");
    }
    run_work([path, base_model_path, out](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("export_adapter: DSL model required");
        }
        if (!dsl_model->lora_enabled()) {
            throw std::runtime_error("export_adapter: DSL model is not configured for LoRA");
        }
        dsl_model->export_adapter(path, *ctx.Communicator, base_model_path, out);
    });
}

void MultiGPUPyTrainer::import_adapter(std::string path) {
    refuse_open_dpp_step("import_adapter");
    run_work([path](sThreadContext& ctx) {
        auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!model || !model->lora_enabled()) {
            throw std::runtime_error("import_adapter: trainer must be configured for LoRA");
        }
        model->import_adapter(path, *ctx.Communicator);
    });
    dpp_weights_replaced();
}

void MultiGPUPyTrainer::refuse_open_dpp_step(const char* where) const {
    // Pending stale gradients of the old weights would be applied to the new ones at the next train step. (An
    // unapplied accumulation, apply_update=false so far, is safe to leave: dpp_weights_replaced bumps the weight
    // version, so continuing it is refused and a zero_grads=true call discards it, as after a gradient probe.)
    if (!mDispatchPpPendingGrads.empty()) {
        throw std::logic_error(std::string(where) +
                               ": stale dispatch-PP gradients are pending; call dispatch_pp_flush_pending first");
    }
}

void MultiGPUPyTrainer::dpp_weights_replaced() {
    ++mDppWeightVersion;
    mDppKeptBoundaries.clear();
}

void MultiGPUPyTrainer::refuse_value_head(const char* where) const {
    if (mValueHeadOn) {
        throw std::invalid_argument(std::string(where) +
                                    ": value-head mode (set_value_head) trains only from per-token gradients dL/dv "
                                    "(custom_dloss); call set_value_head(None) first for a cross-entropy step");
    }
}

/**
 * @brief Initialize model weights on all ranks.
 *
 * Executes model initialization as a synchronized work item across worker threads/ranks.
 */
void MultiGPUPyTrainer::init_weights() {
    run_work([](sThreadContext& ctx) { ctx.Model->init_weights(*ctx.Communicator); });
}

/**
 * @brief Load a training checkpoint.
 *
 * Loads model state for the given training step from a checkpoint directory.
 * Executed as a synchronized work item across ranks.
 *
 * @param directory Checkpoint root directory.
 * @param step Checkpoint step index to load.
 */
void MultiGPUPyTrainer::load_checkpoint(std::string directory, int step, DataLoader* loader) {
    refuse_open_dpp_step("load_checkpoint");
    run_work([directory, step, loader](sThreadContext& ctx) {
        // one DataLoader serves all local ranks: restore it from the local-rank-0 worker only
        // (chunk_index is rank-local, so every node restores from the same record)
        ::load_checkpoint(directory, step, *ctx.Model, ctx.Communicator->local_rank() == 0 ? loader : nullptr, *ctx.Communicator);
    });
    dpp_weights_replaced();
}

/**
 * @brief Save a training checkpoint.
 *
 * Saves model state for the given training step into a checkpoint directory.
 * Executed as a synchronized work item across ranks.
 *
 * @param directory Checkpoint root directory.
 * @param step Checkpoint step index to save.
 */
void MultiGPUPyTrainer::save_checkpoint(std::string directory, int step, DataLoader* loader) {
    run_work([directory, step, loader](sThreadContext& ctx) {
        ::save_checkpoint(directory, step, *ctx.Model, ctx.Communicator->local_rank() == 0 ? loader : nullptr, *ctx.Communicator);
    });
}

/**
 * @brief Run one training micro-step (forward + backward) on all ranks.
 *
 * Copies host input/target token IDs into each rank's device-visible input/target buffers,
 * then runs forward/backward for the current micro-step index.
 *
 * Buffer layout expectation:
 * - `inputs` contains `local_gpus * B * T` int32 tokens laid out contiguously.
 * - EP disabled: rank `i` reads row `i`.
 * - EP enabled: ranks in the same EP group read the same row (`row = local_rank / ep_size`).
 * Same rule applies to `targets`.
 *
 * @param inputs Pointer to host int32 token IDs for all ranks (see layout above).
 * @param targets Pointer to host int32 target token IDs for all ranks (see layout above).
 *
 * @throws std::runtime_error If called more than `grad_accum` times without an update().
 */
void MultiGPUPyTrainer::step(const std::int32_t* inputs,
                             const std::int32_t* targets,
                             const std::int32_t* position_ids,
                             int position_planes,
                             std::size_t position_plane_stride) {
    refuse_value_head("step");
    if (mOptions.SequenceChunks > 1) {
        refuse_chunked_position_planes("step", position_planes);
        step_chunked(inputs, targets, position_ids, mOptions.SequenceChunks);
        return;
    }
    check_packed_documents("step", position_ids, targets, nullptr);
    const int ep_size = std::max(1, mOptions.EPSize);
    for (int i = 0; i < mContexts.size(); ++i) {
        auto& ctx = mContexts.at(i);
        if (!ctx.Model) {
            throw std::runtime_error(fmt::format("step: ctx[{}].Model is null", i));
        }
        auto* ib = ctx.Model->get_input_buffer().get<std::int32_t>();
        auto* tb = ctx.Model->get_target_buffer().get<std::int32_t>();
        Tensor pos_buf = ctx.Model->get_position_ids_buffer();
        auto* pb = pos_buf.get<std::int32_t>();
        const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
        const std::size_t bt = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
        const int src_row = host_batch_row_for_local_rank(i, ep_size);

        std::memcpy(ib, inputs + src_row * B * T, B * T * sizeof(std::int32_t));
        std::memcpy(tb, targets + src_row * B * T, B * T * sizeof(std::int32_t));
        if (position_ids) {
            copy_position_planes(pos_buf, position_ids, position_planes, position_plane_stride, src_row, bt);
        } else {
            fill_sequential_position_ids(pb, pos_planes, B, T);
        }
    }

    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(
            fmt::format("step: micro_step {} >= grad_accumulation {}", mTrainMicroStep, mGradAccumulation));
    }

    const bool do_timing = mOptions.TriggerTimingEvents;
    run_work([micro_idx = mTrainMicroStep, micro_batches = mGradAccumulation, do_timing](sThreadContext& ctx) {
        auto& rs = ctx.Model->get_run_state();
        if (do_timing && rs.TimingForwardStart.size() < static_cast<std::size_t>(micro_batches) + 1) {
            rs.setup_timing_events(micro_batches);
        }
        Tensor inputs = ctx.Model->get_input_buffer();
        Tensor position_ids = ctx.Model->get_position_ids_buffer();
        Tensor targets = ctx.Model->get_target_buffer();
        if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingForwardStart[micro_idx], rs.MainStream));
        ctx.Model->forward(inputs, position_ids, *ctx.Communicator, micro_idx);
        if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingForwardEnd[micro_idx], rs.MainStream));
        if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingBackwardStart[micro_idx], rs.MainStream));
        try {
            ctx.Model->backward(inputs, targets, *ctx.Communicator, micro_batches, micro_idx);
        } catch (const std::exception& e) {
            std::cerr << "backward threw: " << e.what() << std::endl;
            throw;
        }
        if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingBackwardEnd[micro_idx], rs.MainStream));
    });
    ++mTrainMicroStep;
}

namespace {

// Defined beside dpp_stage_window below.
std::string dpp_boundary_grad_name(const dsl::GraphExecutor* ge, const std::string& base);

/// Slice one chunk out of [rows, B, N*T] host arrays into the per-model
/// input/target/position buffers. Position ids get the chunk's global offset
/// so RoPE sees absolute positions.
void copy_chunk_inputs_for_ctx(IModel& model,
                               const std::int32_t* inputs,
                               const std::int32_t* targets,
                               const std::int32_t* position_ids,
                               int src_row,
                               int B,
                               int T,
                               long T_full,
                               long base_pos) {
    auto* ib = model.get_input_buffer().get<std::int32_t>();
    auto* tb = model.get_target_buffer().get<std::int32_t>();
    Tensor pos_buf = model.get_position_ids_buffer();
    auto* pb = pos_buf.get<std::int32_t>();
    const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;

    for (int b = 0; b < B; ++b) {
        const long src_off = (static_cast<long>(src_row) * B + b) * T_full + base_pos;
        std::memcpy(ib + static_cast<long>(b) * T, inputs + src_off, T * sizeof(std::int32_t));
        std::memcpy(tb + static_cast<long>(b) * T, targets + src_off, T * sizeof(std::int32_t));
    }
    for (int p = 0; p < pos_planes; ++p) {
        for (int b = 0; b < B; ++b) {
            std::int32_t* dst = pb + (static_cast<long>(p) * B + b) * T;
            if (position_ids) {
                const long src_off = (static_cast<long>(src_row) * B + b) * T_full + base_pos;
                std::memcpy(dst, position_ids + src_off, T * sizeof(std::int32_t));
            } else {
                for (int t = 0; t < T; ++t) {
                    dst[t] = static_cast<std::int32_t>(base_pos + t);
                }
            }
        }
    }
}

/// Defined further down beside the GRPO chunked step; declared here — inside
/// the SAME anonymous namespace as that definition, so this is a declaration
/// of it rather than a second overload — because the SFT chunked path needs
/// the same packed-doc window metadata.
IModel::ChunkPackMeta chunk_pack_meta_from_positions(const std::int32_t* pr, int T, long base_pos);

}  // namespace

void MultiGPUPyTrainer::set_chunk_replay_offset(sThreadContext& ctx, long chunk_start, int batch) {
    auto* rs = dynamic_cast<dsl::DslRunState*>(&ctx.Model->get_run_state());
    if (!rs || !rs->routing_replay().active) return;
    if (batch != 1) {
        throw std::runtime_error(
            "routing replay with chunked-sequence training needs batch_size 1 (rows are sliced per chunk)");
    }
    rs->set_routing_replay_token_offset(chunk_start);
}

bool MultiGPUPyTrainer::routing_replay_active() const {
    for (const auto& ctx : mContexts) {
        if (!ctx.Model) continue;
        const auto* rs = dynamic_cast<const dsl::DslRunState*>(&ctx.Model->get_run_state());
        if (rs && rs->routing_replay().active) return true;
    }
    return false;
}

void MultiGPUPyTrainer::check_routing_replay(const char* where, bool supported) const {
    if (!routing_replay_active()) return;
    if (!supported) {
        throw std::runtime_error(fmt::format("{}: routing replay is not supported on this path; clear it "
                                             "(clear_routing_replay) or use step / step_grpo_native",
                                             where));
    }
    if (B != 1 && std::max(1, mOptions.SequenceChunks) > 1) {
        throw std::runtime_error(fmt::format(
            "{}: routing replay with chunked-sequence training needs batch_size 1 (rows are sliced per chunk)", where));
    }
}

namespace {
/// The first document start (a position reset: positions[t] != positions[t - 1] + 1, as chunk_pack_meta_from_positions
/// reads documents) at or before the row's last supervised token, or -1. Later resets (padding, an unsupervised last
/// document) are let through: no loss term reads them, except the MoE router aux / z losses, which cover every token.
long supervised_document_start(const std::int32_t* positions,
                               const std::int32_t* targets,
                               const std::uint8_t* loss_mask,
                               long length) {
    long last = -1;
    for (long t = length - 1; t >= 0 && last < 0; --t) {
        if ((targets && targets[t] != -100) || (loss_mask && loss_mask[t] != 0)) last = t;
    }
    for (long t = 1; t <= last; ++t) {
        if (positions[t] != positions[t - 1] + 1) return t;
    }
    return -1;
}
}  // namespace

void MultiGPUPyTrainer::check_packed_chunked_documents(const char* where,
                                                       const std::vector<SupervisedRow>& rows,
                                                       long length) const {
    long row_index = -1;
    long start = -1;
    for (std::size_t r = 0; r < rows.size() && start < 0; ++r) {
        if (!rows[r].positions) continue;  // no position ids: one sequence per row
        start = supervised_document_start(rows[r].positions, rows[r].targets, rows[r].loss_mask, length);
        row_index = rows[r].host_row;
    }
    if (start < 0 || mContexts.empty() || !mContexts.front().Model) return;
    const auto* dsl_model = dynamic_cast<const dsl::DslModel*>(mContexts.front().Model.get());
    if (!dsl_model || !dsl_model->has_recurrent_sequence_ops()) return;
    if (dsl_model->has_document_refusing_ops()) {
        // The unchunked step refuses packed documents for this op (qwen4_ple); the opt-out does not cover it.
        throw std::invalid_argument(fmt::format(
            "{}: row {} packs several documents (a new one starts at token {}) with supervised tokens after that "
            "start; this model's per-layer n-gram embeddings (qwen4_ple) do not support packed documents, chunked or "
            "not. Train one document per row (sample_packing: false; single_sample_bins for GRPO).",
            where, row_index, start));
    }
    if (!mOptions.AllowPackedChunkedGdn) {
        throw std::invalid_argument(fmt::format(
            "{}: row {} packs several documents (a new one starts at token {}) and has supervised tokens after that "
            "start. Under sequence_chunks > 1 only attention keeps documents apart; this model's gated-delta-rule / "
            "causal-conv layers carry their state from one document into the next, which changes the loss and the "
            "gradients. Train one document per row (sample_packing: false; single_sample_bins for GRPO), use "
            "sequence_chunks: 1, or set allow_packed_chunked_gdn to train with the carried state anyway.",
            where, row_index, start));
    }
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        fprintf(stderr,
                "[surogate] warning: %s: packed documents under sequence_chunks > 1 (allow_packed_chunked_gdn): the "
                "gated-delta-rule / causal-conv state is carried across document starts (said once)\n",
                where);
    }
}

void MultiGPUPyTrainer::dpp_check_packed_documents(const char* where,
                                                   const std::int32_t* positions,
                                                   const std::int32_t* targets,
                                                   long rows,
                                                   long length,
                                                   int chunks) const {
    if (!positions) return;
    const auto* dsl_model = mContexts.empty() || !mContexts.front().Model
                                ? nullptr
                                : dynamic_cast<const dsl::DslModel*>(mContexts.front().Model.get());
    if (chunks <= 1 && mOptions.DocMasking && dsl_model && dsl_model->has_document_refusing_ops()) {
        // An op that refuses packed documents (Qwen4's qwen4_ple) refuses any position reset in an unchunked row, a
        // padding segment included; it would throw inside a worker. Refuse here, before any work.
        for (long r = 0; r < rows; ++r) {
            const std::int32_t* p = positions + r * length;
            for (long t = 1; t < length; ++t) {
                if (p[t] == p[t - 1] + 1) continue;
                throw std::invalid_argument(fmt::format(
                    "{}: row {} has a document start at token {} (a position reset); this model's per-layer n-gram "
                    "embeddings (qwen4_ple) do not support packed documents. Train one document per row "
                    "(sample_packing: false), without position ids.",
                    where, r, t));
            }
        }
    }
    std::vector<SupervisedRow> packed;
    for (long r = 0; r < rows; ++r) {
        const std::int32_t* row_targets = targets ? targets + r * length : nullptr;
        const long start = supervised_document_start(positions + r * length, row_targets, nullptr, length);
        if (start < 0) continue;
        if (refuses_packed_documents()) refuse_packed_document(where, r, start);
        packed.push_back({positions + r * length, row_targets, nullptr, r});
    }
    if (chunks > 1 && !packed.empty()) check_packed_chunked_documents(where, packed, length);
}

bool MultiGPUPyTrainer::refuses_packed_documents() const {
    if (!mOptions.DocMasking || mContexts.empty() || !mContexts.front().Model) return false;
    const auto* dsl_model = dynamic_cast<const dsl::DslModel*>(mContexts.front().Model.get());
    return dsl_model && dsl_model->has_document_crossing_ops();
}

void MultiGPUPyTrainer::refuse_packed_document(const char* where, long row, long start) {
    throw std::invalid_argument(fmt::format(
        "{}: row {} packs several documents (a new one starts at token {}) with supervised tokens after that start. "
        "This model's Mamba2 layers (mamba_ssm_scan) carry their state from one document into the next, which changes "
        "the loss and the gradients. Train one document per row (sample_packing: false; single_sample_bins: true for "
        "GRPO).",
        where, row, start));
}

void MultiGPUPyTrainer::check_packed_documents(const char* where,
                                               const std::int32_t* positions,
                                               const std::int32_t* targets,
                                               const std::uint8_t* loss_mask) const {
    if (!refuses_packed_documents()) return;
    for (const SupervisedRow& row : chunked_rows(positions, targets, loss_mask, T)) {
        const long start = supervised_document_start(row.positions, row.targets, row.loss_mask, T);
        if (start >= 0) refuse_packed_document(where, row.host_row, start);
    }
}

std::vector<MultiGPUPyTrainer::SupervisedRow> MultiGPUPyTrainer::chunked_rows(const std::int32_t* positions,
                                                                             const std::int32_t* targets,
                                                                             const std::uint8_t* loss_mask,
                                                                             long length) const {
    std::vector<SupervisedRow> rows;
    if (!positions) return rows;
    const int ep_size = std::max(1, mOptions.EPSize);
    std::vector<int> blocks;
    for (int i = 0; i < static_cast<int>(mContexts.size()); ++i) {
        const int block = host_batch_row_for_local_rank(i, ep_size);
        bool seen = false;
        for (const int b : blocks) seen = seen || b == block;
        if (seen) continue;
        blocks.push_back(block);
        for (int b = 0; b < B; ++b) {
            const long row = static_cast<long>(block) * B + b;
            rows.push_back({positions + row * length, targets ? targets + row * length : nullptr,
                            loss_mask ? loss_mask + static_cast<long>(b) * length : nullptr, row});
        }
    }
    return rows;
}

void MultiGPUPyTrainer::step_chunked(const std::int32_t* inputs,
                                     const std::int32_t* targets,
                                     const std::int32_t* position_ids,
                                     int seq_chunks) {
    refuse_value_head("step_chunked");
    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(
            fmt::format("step_chunked: micro_step {} >= grad_accumulation {}", mTrainMicroStep, mGradAccumulation));
    }
    check_routing_replay("step", /*supported=*/true);
    const int ep_size = std::max(1, mOptions.EPSize);
    const long T_full = static_cast<long>(T) * seq_chunks;
    const int accum_eff = mGradAccumulation * seq_chunks;
    check_packed_chunked_documents("step", chunked_rows(position_ids, targets, nullptr, T_full), T_full);

    auto copy_chunk = [&](int c) {
        const long base_pos = static_cast<long>(c) * T;
        for (int i = 0; i < static_cast<int>(mContexts.size()); ++i) {
            auto& ctx = mContexts.at(i);
            if (!ctx.Model) {
                throw std::runtime_error(fmt::format("step_chunked: ctx[{}].Model is null", i));
            }
            const int src_row = host_batch_row_for_local_rank(i, ep_size);
            copy_chunk_inputs_for_ctx(*ctx.Model, inputs, targets, position_ids, src_row, B, T, T_full, base_pos);
        }
    };

    // Phase A — KV sweep: forward chunks left-to-right filling the per-layer
    // attention KV caches. Saved-tensor persistence is skipped; the loss op
    // lives in backward, so this pass pays layers only.
    // Every chunk is swept: unlike the GRPO path there are no per-sample end
    // offsets here to prove a tail chunk is all padding, and Phase B below
    // walks the full range — the two passes must cover the same chunks.
    for (int c = 0; c < seq_chunks; ++c) {
        copy_chunk(c);
        const int micro_eff = mTrainMicroStep * seq_chunks + c;
        const long base_pos_a = static_cast<long>(c) * T;
        run_work([c, seq_chunks, micro_eff, base_pos_a, this](sThreadContext& ctx) {
            Tensor in = ctx.Model->get_input_buffer();
            Tensor pos = ctx.Model->get_position_ids_buffer();
            const auto meta = chunk_pack_meta_from_positions(pos.get<std::int32_t>(),
                                                            static_cast<int>(this->T), base_pos_a);
            ctx.Model->set_sequence_chunk(c, seq_chunks, &meta);
            set_chunk_replay_offset(ctx, base_pos_a, this->B);
            ctx.Model->forward_no_save(in, pos, *ctx.Communicator, micro_eff);
        });
    }

    // Phase B — reverse re-forward + backward. Each chunk re-forwards against
    // the frozen KV prefix (regenerating its saved tensors), then runs its
    // backward; dK/dV accumulate across chunks in the executor's FP32
    // accumulators, completed exactly because chunks run last-to-first.
    // Grad zero/accumulate, LoRA micro bookkeeping and loss reduction all key
    // off the effective micro index, which counts processed chunks.
    run_work([](sThreadContext& ctx) { ctx.Model->zero_sequence_chunk_dkv(); });
    for (int c = seq_chunks - 1; c >= 0; --c) {
        copy_chunk(c);
        const int micro_eff = mTrainMicroStep * seq_chunks + (seq_chunks - 1 - c);
        run_work([c, seq_chunks, micro_eff, accum_eff, this](sThreadContext& ctx) {
            Tensor in = ctx.Model->get_input_buffer();
            Tensor pos = ctx.Model->get_position_ids_buffer();
            Tensor tgt = ctx.Model->get_target_buffer();
            // The same document geometry as the phase-A forward of this chunk.
            const auto meta = chunk_pack_meta_from_positions(pos.get<std::int32_t>(), static_cast<int>(this->T),
                                                            static_cast<long>(c) * this->T);
            ctx.Model->set_sequence_chunk(c, seq_chunks, &meta);
            set_chunk_replay_offset(ctx, static_cast<long>(c) * this->T, this->B);
            ctx.Model->forward(in, pos, *ctx.Communicator, micro_eff);
            ctx.Model->backward(in, tgt, *ctx.Communicator, accum_eff, micro_eff);
        });
    }
    run_work([](sThreadContext& ctx) {
        ctx.Model->set_sequence_chunk(-1, 0);
        set_chunk_replay_offset(ctx, 0, 1);
    });
    ++mTrainMicroStep;
}

void MultiGPUPyTrainer::set_visual_inputs(const std::int32_t* visual_pos_masks,
                                          const float* visual_embeds,
                                          const std::vector<const float*>& deepstack_visual_embeds) {
    if (!mConfig || !mConfig->UseVisualInputs) {
        if (visual_pos_masks || visual_embeds || !deepstack_visual_embeds.empty()) {
            throw std::runtime_error(
                "set_visual_inputs: visual inputs requested but model config has UseVisualInputs=false");
        }
        return;
    }

    const int world = local_world_size();
    const int ep_size = std::max(1, mOptions.EPSize);
    const std::size_t mask_stride = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
    const std::size_t embed_stride = mask_stride * static_cast<std::size_t>(mConfig->HiddenSize);
    for (int i = 0; i < world; ++i) {
        const int src_row = host_batch_row_for_local_rank(i, ep_size);
        const std::int32_t* mask_ptr = visual_pos_masks ? (visual_pos_masks + src_row * mask_stride) : nullptr;
        const float* embed_ptr = visual_embeds ? (visual_embeds + src_row * embed_stride) : nullptr;
        std::vector<const float*> deepstack_ptrs;
        deepstack_ptrs.reserve(deepstack_visual_embeds.size());
        for (const float* base_ptr : deepstack_visual_embeds) {
            deepstack_ptrs.push_back(base_ptr ? (base_ptr + src_row * embed_stride) : nullptr);
        }
        run_work(
            [mask_ptr, embed_ptr, deepstack_ptrs](sThreadContext& ctx) {
                auto& rs = ctx.Model->get_run_state();
                if (!rs.VisualPosMasks_CPU.Data || !rs.VisualEmbeds_CPU.Data) {
                    if (mask_ptr || embed_ptr || !deepstack_ptrs.empty()) {
                        throw std::runtime_error("set_visual_inputs: visual buffers not allocated in run state");
                    }
                    return;
                }

                if (mask_ptr) {
                    std::memcpy(rs.VisualPosMasks_CPU.Data, mask_ptr, rs.VisualPosMasks_CPU.bytes());
                } else {
                    zero_tensor(rs.VisualPosMasks_CPU);
                }

                copy_from_float(rs.VisualEmbeds_CPU.Data,
                                rs.VisualEmbeds_CPU.DType,
                                embed_ptr,
                                rs.VisualEmbeds_CPU.nelem());

                if (!rs.DeepstackVisualEmbeds_CPU.empty()) {
                    for (std::size_t j = 0; j < rs.DeepstackVisualEmbeds_CPU.size(); ++j) {
                        Tensor& dst = rs.DeepstackVisualEmbeds_CPU[j];
                        const float* src = (j < deepstack_ptrs.size()) ? deepstack_ptrs[j] : nullptr;
                        copy_from_float(dst.Data, dst.DType, src, dst.nelem());
                    }
                }
            },
            i);
    }
}

/**
 * @brief Rollout Routing Replay: hand each GPU the rollout engine's expert choices for its micro-batch rows.
 *
 * @param rows int16 [local_gpus][num_layers][B * step_seq_length][top_k], contiguous per GPU; a row starting with -1
 *        is not replayed. Under chunked-sequence training the rows cover the full sequence and each chunk reads its slice.
 * The copy to each device is issued on that GPU's worker thread before this returns, so @p rows may be freed after.
 */
void MultiGPUPyTrainer::set_routing_replay(const std::int16_t* rows, int num_layers, long num_tokens, int top_k) {
    if (!rows || num_layers <= 0 || top_k <= 0) {
        throw std::runtime_error("set_routing_replay: rows, num_layers and top_k are required");
    }
    const long tokens = static_cast<long>(B) * static_cast<long>(step_seq_length());
    if (num_tokens != tokens) {
        throw std::runtime_error(fmt::format("set_routing_replay: {} token rows, expected B * step_seq_length = {}",
                                             num_tokens, tokens));
    }
    const std::size_t per_gpu =
        static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    for (int i = 0; i < local_world_size(); ++i) {
        const std::int16_t* gpu_rows = rows + static_cast<std::size_t>(i) * per_gpu;
        run_work(
            [gpu_rows, num_layers, tokens, top_k](sThreadContext& ctx) {
                auto* dsl_rs = dynamic_cast<dsl::DslRunState*>(&ctx.Model->get_run_state());
                if (!dsl_rs) {
                    throw std::runtime_error("set_routing_replay: needs the DSL runtime");
                }
                dsl_rs->set_routing_replay(gpu_rows, num_layers, tokens, top_k, dsl_rs->MainStream);
                CUDA_CHECK(cudaStreamSynchronize(dsl_rs->MainStream));
            },
            i);
    }
}

void MultiGPUPyTrainer::clear_routing_replay() {
    run_work([](sThreadContext& ctx) {
        if (auto* dsl_rs = dynamic_cast<dsl::DslRunState*>(&ctx.Model->get_run_state())) {
            dsl_rs->clear_routing_replay();
        }
    });
}

std::vector<std::pair<long, long>> MultiGPUPyTrainer::routing_replay_diagnostics() {
    std::vector<std::pair<long, long>> out(static_cast<std::size_t>(local_world_size()), {0L, 0L});
    for (int i = 0; i < local_world_size(); ++i) {
        run_work(
            [&out, i](sThreadContext& ctx) {
                auto* dsl_rs = dynamic_cast<dsl::DslRunState*>(&ctx.Model->get_run_state());
                if (!dsl_rs || !dsl_rs->routing_replay_bad_rows_device()) return;
                int bad = 0;
                CUDA_CHECK(cudaMemcpyAsync(&bad, dsl_rs->routing_replay_bad_rows_device(), sizeof(int),
                                           cudaMemcpyDeviceToHost, dsl_rs->MainStream));
                CUDA_CHECK(cudaStreamSynchronize(dsl_rs->MainStream));
                out[static_cast<std::size_t>(i)] = {static_cast<long>(bad), dsl_rs->routing_replay().shape_mismatches};
            },
            i);
    }
    return out;
}

/**
 * @brief Run one validation step and return the loss (rank 0).
 *
 * Copies host input/target token IDs into each rank's buffers (same layout as step()),
 * then runs validation. The returned loss is taken from rank 0.
 *
 * @param inputs Pointer to host int32 token IDs for all ranks.
 * @param targets Pointer to host int32 target token IDs for all ranks.
 * @return Loss value computed on rank 0 for this validation micro-step.
 */
float MultiGPUPyTrainer::validate(const std::int32_t* inputs,
                                  const std::int32_t* targets,
                                  const std::int32_t* position_ids,
                                  int position_planes,
                                  std::size_t position_plane_stride) {
    if (mOptions.SequenceChunks > 1) {
        refuse_chunked_position_planes("validate", position_planes);
        return validate_chunked(inputs, targets, position_ids, mOptions.SequenceChunks);
    }
    check_packed_documents("validate", position_ids, targets, nullptr);
    const int ep_size = std::max(1, mOptions.EPSize);
    for (int i = 0; i < mContexts.size(); ++i) {
        auto& ctx = mContexts.at(i);
        auto* ib = ctx.Model->get_input_buffer().get<std::int32_t>();
        auto* tb = ctx.Model->get_target_buffer().get<std::int32_t>();
        Tensor pos_buf = ctx.Model->get_position_ids_buffer();
        auto* pb = pos_buf.get<std::int32_t>();
        const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
        const std::size_t bt = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
        const int src_row = host_batch_row_for_local_rank(i, ep_size);

        std::memcpy(ib, inputs + src_row * B * T, B * T * sizeof(std::int32_t));
        std::memcpy(tb, targets + src_row * B * T, B * T * sizeof(std::int32_t));
        if (position_ids) {
            copy_position_planes(pos_buf, position_ids, position_planes, position_plane_stride, src_row, bt);
        } else {
            fill_sequential_position_ids(pb, pos_planes, B, T);
        }
    }

    float loss;

    run_work([micro_idx = mEvalStep, &loss](sThreadContext& ctx) {
        Tensor inputs = ctx.Model->get_input_buffer();
        Tensor position_ids = ctx.Model->get_position_ids_buffer();
        Tensor targets = ctx.Model->get_target_buffer();
        float calc_loss = ctx.Model->validate(inputs, position_ids, targets, *ctx.Communicator, micro_idx);
        if (ctx.Communicator->rank() == 0) {
            loss = calc_loss;
        }
    });

    ++mEvalStep;

    return loss;
}

float MultiGPUPyTrainer::validate_chunked(const std::int32_t* inputs,
                                          const std::int32_t* targets,
                                          const std::int32_t* position_ids,
                                          int seq_chunks) {
    check_routing_replay("validate", /*supported=*/true);
    check_packed_chunked_documents("validate",
                                   chunked_rows(position_ids, targets, nullptr, static_cast<long>(T) * seq_chunks),
                                   static_cast<long>(T) * seq_chunks);
    // Forward-only chunk sweep: each chunk's eval fills the attention KV and
    // GDN state carries exactly like the training sweep, computes its own
    // token-mean loss, and the chunk losses combine weighted by their global
    // valid-token counts — identical to the dense full-sequence mean.
    const int ep_size = std::max(1, mOptions.EPSize);
    const long T_full = static_cast<long>(T) * seq_chunks;
    double weighted = 0.0;
    long total_valid = 0;

    for (int c = 0; c < seq_chunks; ++c) {
        const long base_pos = static_cast<long>(c) * T;
        for (int i = 0; i < static_cast<int>(mContexts.size()); ++i) {
            auto& ctx = mContexts.at(i);
            const int src_row = host_batch_row_for_local_rank(i, ep_size);
            copy_chunk_inputs_for_ctx(*ctx.Model, inputs, targets, position_ids, src_row, B, T, T_full, base_pos);
        }
        float loss_c = 0.0f;
        run_work([c, seq_chunks, micro_idx = mEvalStep, base_pos, this, &loss_c](sThreadContext& ctx) {
            Tensor in = ctx.Model->get_input_buffer();
            Tensor pos = ctx.Model->get_position_ids_buffer();
            Tensor tgt = ctx.Model->get_target_buffer();
            // Chunk-local document geometry from the sliced positions:
            // win_start = max(0, chunk_start - pos[0]) is exact — in-row doc
            // starts reset positions to 0, and the clamp covers a row-initial
            // document continued from a previous row (attends within the row
            // only, matching dense doc masking).
            const auto* pr = pos.get<std::int32_t>();
            IModel::ChunkPackMeta m;
            const int t0 = static_cast<int>(base_pos);
            m.win_start = std::max(0, t0 - pr[0]);
            m.cu_q = {0};
            m.cu_k = {0};
            int seg_start = 0;
            int doc_start_rel = m.win_start - t0;  // relative to chunk start (<= 0 for first doc)
            auto close_seg = [&](int seg_end) {
                const int q_len = seg_end - seg_start;
                const int k_len = seg_end - doc_start_rel;
                m.cu_q.push_back(m.cu_q.back() + q_len);
                m.cu_k.push_back(m.cu_k.back() + k_len);
                m.max_q = std::max(m.max_q, q_len);
                m.max_k = std::max(m.max_k, k_len);
            };
            for (int t = 1; t < T; ++t) {
                if (pr[t] != pr[t - 1] + 1) {
                    close_seg(t);
                    seg_start = t;
                    doc_start_rel = t;
                }
            }
            close_seg(T);
            m.num_segs = static_cast<int>(m.cu_q.size()) - 1;
            m.kv_len = t0 + static_cast<int>(T) - m.win_start;
            ctx.Model->set_sequence_chunk(c, seq_chunks, &m);
            set_chunk_replay_offset(ctx, base_pos, this->B);
            const float l = ctx.Model->validate(in, pos, tgt, *ctx.Communicator, micro_idx);
            if (ctx.Communicator->rank() == 0) {
                loss_c = l;
            }
        });
        const int valid_c = get_valid_token_count(0);
        if (valid_c > 0) {
            weighted += static_cast<double>(loss_c) * valid_c;
            total_valid += valid_c;
        }
    }
    run_work([](sThreadContext& ctx) {
        ctx.Model->set_sequence_chunk(-1, 0);
        set_chunk_replay_offset(ctx, 0, 1);
    });
    ++mEvalStep;
    return total_valid > 0 ? static_cast<float>(weighted / total_valid) : 0.0f;
}

/**
 * @brief Apply optimizer update with full configuration support.
 *
 * Supports AdamW 8-bit and NorMuon optimizers based on config.type.
 * NorMuon uses orthogonalized momentum for 2D weights (attention, MLP)
 * and AdamW 8-bit for embeddings, norms, and lm_head.
 *
 * @param config Optimizer configuration with all hyperparameters.
 * @param step Zero-based global optimization step index (converted to 1-based internally).
 * @return Pair of (loss, grad_norm).
 */
std::pair<float, float> MultiGPUPyTrainer::update_with_config(const optimizers::OptimizerConfig& config, int step) {
    dpp_dp_refuse_("update_with_config");
    const bool do_timing = mOptions.TriggerTimingEvents;
    run_work([&, do_timing](sThreadContext& ctx) {
        auto& rs = ctx.Model->get_run_state();
        if (do_timing && rs.TimingOptimizerStart) {
            CUDA_CHECK(cudaEventRecord(rs.TimingOptimizerStart, rs.MainStream));
        }
        ctx.Model->update_with_config(*ctx.Communicator, config, step + 1);
        if (do_timing && rs.TimingOptimizerEnd) {
            CUDA_CHECK(cudaEventRecord(rs.TimingOptimizerEnd, rs.MainStream));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    });

    if (do_timing) {
        print_timing_breakdown(step, mGradAccumulation);
    }

    float step_loss, step_norm;
    auto& ctx = mContexts.at(0);
    step_loss = ctx.Model->get_loss();
    step_norm = ctx.Model->get_norm();

    // ensure we're re-gathering on next forward for eval and train
    mTrainMicroStep = 0;
    mEvalStep = 0;

    return {step_loss, step_norm};
}

std::pair<float, float> MultiGPUPyTrainer::train_step_graphed(const std::int32_t* inputs,
                                                              const std::int32_t* targets,
                                                              const std::int32_t* position_ids,
                                                              const optimizers::OptimizerConfig& config,
                                                              int step) {
    dpp_dp_refuse_("train_step_graphed");
    refuse_value_head("train_step_graphed");
    // One call runs every micro-step (and every chunk) while replay rows cover one micro-step.
    check_routing_replay("train_step_graphed", /*supported=*/false);
    const int local_gpus = static_cast<int>(mContexts.size());
    const int micro_steps = mGradAccumulation;
    // Chunked-sequence training: step arrays and pinned staging carry the
    // full sequence (T_step = T * seq_chunks); the graph runs chunk views.
    const int seq_chunks = std::max(1, mOptions.SequenceChunks);
    const int T_step = T * seq_chunks;
    const std::size_t stride = static_cast<std::size_t>(B) * static_cast<std::size_t>(T_step);
    const int pos_planes = (mContexts.empty() || !mContexts.front().Model)
                               ? 1
                               : ((mContexts.front().Model->get_position_ids_buffer().Rank == 3)
                                      ? static_cast<int>(mContexts.front().Model->get_position_ids_buffer().Sizes[0])
                                      : 1);

    // Packed documents under chunks (check_packed_chunked_documents): micro-step j's rank-i rows are row block
    // j * local_gpus + host_batch_row_for_local_rank(i), as staged below. The Mamba2 scan crosses documents unchunked too.
    const bool refuses_packed = refuses_packed_documents();
    if ((seq_chunks > 1 || refuses_packed) && position_ids) {
        std::vector<SupervisedRow> rows;
        const int ep_size = std::max(1, mOptions.EPSize);
        for (int j = 0; j < micro_steps; ++j) {
            for (int i = 0; i < local_gpus; ++i) {
                const long block = static_cast<long>(j) * local_gpus + host_batch_row_for_local_rank(i, ep_size);
                for (int b = 0; b < B; ++b) {
                    const long row = block * B + b;
                    rows.push_back(
                        {position_ids + row * T_step, targets ? targets + row * T_step : nullptr, nullptr, row});
                }
            }
        }
        if (refuses_packed) {
            for (const SupervisedRow& row : rows) {
                const long start = supervised_document_start(row.positions, row.targets, nullptr, T_step);
                if (start >= 0) refuse_packed_document("train_step_graphed", row.host_row, start);
            }
        }
        if (seq_chunks > 1) check_packed_chunked_documents("train_step_graphed", rows, T_step);
    }

    // Chunked-sequence: trailing all-padding chunks are skipped exactly —
    // no valid target lives there and causal attention never looks ahead, so
    // neither loss nor any gradient depends on them. Computed on the FULL
    // host batch (all local ranks' rows) so every rank derives the same
    // count and the collective schedules stay aligned. (Single-node only:
    // multi-node would need a cross-node reduction of the count.)
    std::vector<int> chunk_count_per_micro(static_cast<std::size_t>(micro_steps), seq_chunks);
    if (seq_chunks > 1 && targets) {
        const int rows_per_micro = local_gpus * B;
        for (int j = 0; j < micro_steps; ++j) {
            long last_valid = -1;
            for (int r = 0; r < rows_per_micro; ++r) {
                const std::int32_t* row =
                    targets + (static_cast<std::size_t>(j) * rows_per_micro + r) * static_cast<std::size_t>(T_step);
                for (long t = static_cast<long>(T_step) - 1; t > last_valid; --t) {
                    if (row[t] != -100) {
                        last_valid = t;
                        break;
                    }
                }
                if (last_valid >= static_cast<long>(T_step) - 1) break;
            }
            const int need = static_cast<int>((last_valid + static_cast<long>(T)) / T);
            chunk_count_per_micro[static_cast<std::size_t>(j)] = std::min(seq_chunks, std::max(1, need));
        }
    }

    run_work([&](sThreadContext& ctx) {
        auto& rs = ctx.Model->get_run_state();
        if (!rs.Allocator) {
            throw std::runtime_error("train_step_graphed: missing allocator");
        }

        if (!ctx.FullStepGraph) {
            ctx.FullStepGraph = std::make_unique<sFullStepGraphState>();
        }
        auto& gs = *ctx.FullStepGraph;

        // Reset graph if shape or accumulation changed.
        if (gs.captured && (gs.captured_B != B || gs.captured_T != T_step || gs.captured_grad_accum != micro_steps)) {
            gs.reset_capture();
        }

        // Allocate per-micro-step pinned buffers if needed. They only grow: row packing changes
        // the micro-step count from step to step, and the allocator keeps every pinned buffer
        // until the trainer is destroyed, so re-allocating on each change would leak.
        if (gs.captured_B != B || gs.captured_T != T_step) {
            gs.inputs.clear();
            gs.targets.clear();
            gs.position_ids.clear();
        }
        if (gs.inputs.size() < static_cast<size_t>(micro_steps) ||
            gs.targets.size() < static_cast<size_t>(micro_steps) ||
            gs.position_ids.size() < static_cast<size_t>(micro_steps)) {
            gs.inputs.reserve(micro_steps);
            gs.targets.reserve(micro_steps);
            gs.position_ids.reserve(micro_steps);

            const int rank = ctx.Communicator->local_rank();
            for (int j = static_cast<int>(gs.inputs.size()); j < micro_steps; ++j) {
                auto in_name = fmt::format("graph_inputs_cpu_ms{}_rank{}", j, rank);
                auto tgt_name = fmt::format("graph_targets_cpu_ms{}_rank{}", j, rank);
                auto pos_name = fmt::format("graph_pos_ids_cpu_ms{}_rank{}", j, rank);
                gs.inputs.push_back(rs.Allocator->allocate(
                    ETensorDType::INT32, in_name.c_str(), EAllocationType::PINNED, {B, T_step}));
                gs.targets.push_back(rs.Allocator->allocate(
                    ETensorDType::INT32, tgt_name.c_str(), EAllocationType::PINNED, {B, T_step}));
                if (pos_planes > 1) {
                    gs.position_ids.push_back(rs.Allocator->allocate(ETensorDType::INT32,
                                                                     pos_name.c_str(),
                                                                     EAllocationType::PINNED,
                                                                     {pos_planes, B, T_step}));
                } else {
                    gs.position_ids.push_back(rs.Allocator->allocate(
                        ETensorDType::INT32, pos_name.c_str(), EAllocationType::PINNED, {B, T_step}));
                }
            }

        }
        gs.captured_B = B;
        gs.captured_T = T_step;
        gs.captured_grad_accum = micro_steps;

        // Allocate device-side optimizer parameter buffers if needed.
        // Use the maximum size to support both AdamW and NorMuon
        constexpr int max_opt_params =
            std::max(optimizers::ADAMW_GRAPH_PARAM_COUNT, optimizers::NORMUON_GRAPH_PARAM_COUNT);
        if (!gs.opt_params.Data) {
            auto name = fmt::format("graph_opt_params_rank{}", ctx.Communicator->local_rank());
            gs.opt_params =
                rs.Allocator->allocate(ETensorDType::FP32, name.c_str(), EAllocationType::ON_DEVICE, {max_opt_params});
        }
        if (!gs.opt_step.Data) {
            auto name = fmt::format("graph_opt_step_rank{}", ctx.Communicator->local_rank());
            gs.opt_step = rs.Allocator->allocate(ETensorDType::INT32, name.c_str(), EAllocationType::ON_DEVICE, {1});
        }

        // Stage inputs/targets/position_ids for all micro-steps.
        const int rank = ctx.Communicator->local_rank();
        const int ep_size = std::max(1, mOptions.EPSize);
        const int src_row = host_batch_row_for_local_rank(rank, ep_size);
        for (int j = 0; j < micro_steps; ++j) {
            const std::size_t offset = (static_cast<std::size_t>(j) * static_cast<std::size_t>(local_gpus) +
                                        static_cast<std::size_t>(src_row)) *
                                       stride;
            const std::size_t pos_row_offset = (static_cast<std::size_t>(j) * static_cast<std::size_t>(local_gpus) +
                                                static_cast<std::size_t>(src_row)) *
                                               stride;
            std::memcpy(gs.inputs[j].Data, inputs + offset, stride * sizeof(std::int32_t));
            std::memcpy(gs.targets[j].Data, targets + offset, stride * sizeof(std::int32_t));
            if (position_ids) {
                auto* dst = reinterpret_cast<std::int32_t*>(gs.position_ids[j].Data);
                const auto* src = position_ids + static_cast<std::ptrdiff_t>(pos_row_offset);
                if (pos_planes > 1) {
                    // Python passes 2D [rows, T] position IDs.
                    // Expand to [planes, B, T] by replicating the same packed IDs
                    // across planes (required to preserve doc-boundary resets).
                    for (int p = 0; p < pos_planes; ++p) {
                        std::memcpy(dst + static_cast<std::size_t>(p) * stride, src, stride * sizeof(std::int32_t));
                    }
                } else {
                    std::memcpy(dst, src, stride * sizeof(std::int32_t));
                }
            } else {
                fill_sequential_position_ids(reinterpret_cast<std::int32_t*>(gs.position_ids[j].Data),
                                             pos_planes,
                                             B,
                                             T_step);
            }
        }

        // Update optimizer parameters on device (dynamic LR/step support). The graph's optimizer reads the step the
        // optimizer itself is at (a checkpoint load can shift it from the caller's); the eager fallbacks below take
        // the caller's step and shift it themselves.
        const int opt_step_host = step + 1;
        auto* step_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        const int opt_step_device = step_model ? step_model->effective_optimizer_step(opt_step_host) : opt_step_host;
        if (config.type == optimizers::OptimizerType::NORMUON) {
            // NorMuon graph params layout:
            // [0] = normuon_lr, [1] = normuon_momentum, [2] = normuon_beta2, [3] = weight_decay
            // [4] = adamw_lr, [5] = adamw_beta1, [6] = adamw_beta2, [7] = adamw_eps
            float opt_params_host[optimizers::NORMUON_GRAPH_PARAM_COUNT] = {
                config.normuon_lr > 0 ? config.normuon_lr : config.learning_rate,
                config.normuon_momentum,
                config.normuon_beta2,
                config.weight_decay,
                config.learning_rate,
                config.adamw_beta1,
                config.adamw_beta2,
                config.adamw_epsilon};
            CUDA_CHECK(cudaMemcpyAsync(gs.opt_params.Data,
                                       opt_params_host,
                                       sizeof(opt_params_host),
                                       cudaMemcpyHostToDevice,
                                       rs.MainStream));
        } else {
            float opt_params_host[optimizers::ADAMW_GRAPH_PARAM_COUNT] = {config.learning_rate,
                                                                          config.adamw_beta1,
                                                                          config.adamw_beta2,
                                                                          config.adamw_epsilon,
                                                                          config.weight_decay};
            CUDA_CHECK(cudaMemcpyAsync(gs.opt_params.Data,
                                       opt_params_host,
                                       sizeof(opt_params_host),
                                       cudaMemcpyHostToDevice,
                                       rs.MainStream));
        }
        CUDA_CHECK(cudaMemcpyAsync(gs.opt_step.Data,
                                   &opt_step_device,
                                   sizeof(opt_step_device),
                                   cudaMemcpyHostToDevice,
                                   rs.MainStream));

        // Detect packed sequences with document boundaries in any micro-step.
        // When present, the captured H2D memcpys for cu_seqlens read from
        // per-ms slices of mCuSeqlensCpu and the captured kernel grid
        // bakes in MAX_NUM_DOCS so any topology (within cap) replays
        // correctly. Cap-and-pad mode is enabled before
        // cudaStreamBeginCapture below; per-launch cu_seqlens recomputes
        // happen right before cudaGraphLaunch.
        // Mirror dsl::compute_doc_masking: only WITHIN-ROW transitions
        // count as doc boundaries. Multi-row batches (B>1) without packed
        // sequences would otherwise look like they have "boundaries" at
        // every row transition (pos[T] -> 0), which is wrong.
        bool has_doc_boundaries = false;
        int current_max_num_docs = 0;
        std::vector<std::vector<std::int32_t>> per_ms_cu_seqlens(micro_steps);
        std::vector<int> per_ms_total_q(micro_steps, 0);
        if (mOptions.DocMasking) {
            for (int j = 0; j < micro_steps; ++j) {
                const auto* pos = reinterpret_cast<const std::int32_t*>(gs.position_ids[j].Data);
                auto& cu = per_ms_cu_seqlens[j];
                cu.clear();
                cu.push_back(0);
                for (int b = 0; b < B; ++b) {
                    const int row_base = b * T_step;
                    int doc_start = row_base;
                    for (int t = 1; t < T_step; ++t) {
                        const int idx = row_base + t;
                        if (pos[idx] - pos[idx - 1] != 1) {
                            const int doc_len = idx - doc_start;
                            if (doc_len > 0) cu.push_back(cu.back() + doc_len);
                            doc_start = idx;
                            has_doc_boundaries = true;
                        }
                    }
                    const int last_len = (b + 1) * T_step - doc_start;
                    if (last_len > 0) cu.push_back(cu.back() + last_len);
                }
                per_ms_total_q[j] = static_cast<int>(B * T_step);
                current_max_num_docs = std::max(current_max_num_docs, std::max(0, static_cast<int>(cu.size()) - 1));
            }
        }

        // Outer full-step capture handles sample_packing via the cap-and-pad
        // cu_seqlens machinery (commits 05423b6, e4da4f8 + the saved-tensor
        // policy fix): per-ms cu_seqlens slices in mCuSeqlensCpu, captured
        // H2D memcpys with stable host source pointers, and a captured
        // kernel grid baked at worst-case dims (params.b = MAX_NUM_DOCS,
        // seqlen = total_q). SUROGATE_DEBUG_FORCE_OUTER_CAPTURE is now
        // redundant for the doc-masking gate but kept as an opt-in escape
        // hatch for diagnostic runs. The eager fallback below remains the
        // path used when CUDA graphs are entirely disabled.
        const bool force_outer_capture = std::getenv("SUROGATE_DEBUG_FORCE_OUTER_CAPTURE") != nullptr;
        (void)force_outer_capture;

        if (!mOptions.UseCudaGraphs) {
            const bool do_timing = mOptions.TriggerTimingEvents;
            if (do_timing && rs.TimingForwardStart.size() < static_cast<std::size_t>(micro_steps) + 1) {
                rs.setup_timing_events(micro_steps);
            }
            // Under force-full-capture + doc_masking, GraphExecutor captures
            // mForwardGraph at ms=0 and replays it for ms>0 within the same
            // step. The captured H2D memcpys bake in the source pinned-buffer
            // address (gs.inputs[0], gs.targets[0], gs.position_ids[0]).
            // If we pass gs.inputs[j] for j>0, the replay ignores j's buffer
            // and re-reads [0]'s contents — so ms>0 forwards see ms=0's
            // tokens. Route every micro-step through the [0] buffer and
            // stage fresh data there per micro-step so captured replays
            // read the correct current tokens.
            const bool force_full_capture = std::getenv("SUROGATE_FORCE_FULL_GRAPH_CAPTURE") != nullptr;
            const bool stage_through_zero = force_full_capture && has_doc_boundaries && micro_steps > 1;
            const std::size_t pos_bytes_per_plane = stride * sizeof(std::int32_t);
            const std::size_t pos_total_bytes =
                (pos_planes > 1 ? static_cast<std::size_t>(pos_planes) : 1) * pos_bytes_per_plane;
            if (seq_chunks > 1) {
                // ----------------------------------------------------------
                // Chunked-sequence schedule (KV-checkpointed chunks).
                // Phase A walks chunks left-to-right filling the per-layer
                // attention KV caches; phase B walks right-to-left,
                // re-forwarding each chunk against the frozen KV prefix and
                // running its backward with exact dK/dV accumulation.
                // Effective micro indices count processed chunks, so grad
                // zero/accumulate, LoRA bookkeeping and loss reduction key
                // off them exactly as plain grad accumulation would.
                // ----------------------------------------------------------
                if (B != 1) {
                    throw std::runtime_error("chunked-sequence training requires per-device batch size 1");
                }
                int accum_eff = 0;
                for (int j = 0; j < micro_steps; ++j) accum_eff += chunk_count_per_micro[static_cast<std::size_t>(j)];
                int micro_base = 0;
                const std::size_t chunk_bytes_off = static_cast<std::size_t>(T) * sizeof(std::int32_t);
                auto chunk_view = [&](Tensor& full, int c) {
                    Tensor v = full;
                    v.Sizes[v.Rank - 1] = T;
                    v.Data = static_cast<std::byte*>(full.Data) + static_cast<std::size_t>(c) * chunk_bytes_off;
                    return v;
                };
                // Position ids may carry mRoPE planes ([planes, B, T_step]);
                // a chunk slice is then non-contiguous — stage it through a
                // small pinned scratch (planes x B x T).
                auto pos_chunk_view = [&](Tensor& full, int c) -> Tensor {
                    if (pos_planes <= 1) return chunk_view(full, c);
                    if (!gs.chunk_pos_scratch.Data) {
                        auto name = fmt::format("chunk_pos_scratch_rank{}", ctx.Communicator->local_rank());
                        gs.chunk_pos_scratch = rs.Allocator->allocate(
                            ETensorDType::INT32, name.c_str(), EAllocationType::PINNED, {pos_planes, B, T});
                    }
                    auto* dst = gs.chunk_pos_scratch.get<std::int32_t>();
                    const auto* src = reinterpret_cast<const std::int32_t*>(full.Data);
                    for (int pl = 0; pl < pos_planes; ++pl) {
                        std::memcpy(dst + static_cast<std::size_t>(pl) * T,
                                    src + static_cast<std::size_t>(pl) * T_step + static_cast<std::size_t>(c) * T,
                                    static_cast<std::size_t>(T) * sizeof(std::int32_t));
                    }
                    return gs.chunk_pos_scratch;
                };
                const bool chunk_trace = std::getenv("SUROGATE_CHUNK_TRACE") != nullptr;
                // Per-chunk document geometry from position ids: packed rows
                // restart positions at each document, so a chunk's segments
                // and its contiguous KV window fall out of one linear scan.
                // Unpacked rows (absolute positions) reduce to one segment
                // with win_start 0 — the same code path covers both.
                auto build_chunk_pack = [&](const std::int32_t* pos_row, int c) {
                    IModel::ChunkPackMeta m;
                    const int t0 = c * T;
                    const int t1 = t0 + T;
                    // Document starts are ROW-RELATIVE: position resets mark
                    // boundaries, and the row start is always one — packers
                    // split documents across rows, so a row can begin
                    // mid-document with continued position values (the
                    // partial head attends within the row only, matching the
                    // dense doc-masking semantics).
                    int win_start = 0;  // last doc start <= t0
                    for (int t = 1; t <= t0; ++t) {
                        if (pos_row[t] != pos_row[t - 1] + 1) win_start = t;
                    }
                    m.win_start = win_start;
                    m.cu_q = {0};
                    m.cu_k = {0};
                    int seg_start = t0;
                    int doc_start = win_start;
                    auto close_seg = [&](int seg_end) {
                        const int q_len = seg_end - seg_start;
                        const int k_len = seg_end - doc_start;
                        m.cu_q.push_back(m.cu_q.back() + q_len);
                        m.cu_k.push_back(m.cu_k.back() + k_len);
                        m.max_q = std::max(m.max_q, q_len);
                        m.max_k = std::max(m.max_k, k_len);
                    };
                    for (int t = t0 + 1; t < t1; ++t) {
                        if (pos_row[t] != pos_row[t - 1] + 1) {
                            close_seg(t);
                            seg_start = t;
                            doc_start = t;
                        }
                    }
                    close_seg(t1);
                    m.num_segs = static_cast<int>(m.cu_q.size()) - 1;
                    m.kv_len = t1 - m.win_start;
                    if (std::getenv("SUROGATE_CHUNK_TRACE") && ctx.Communicator->rank() == 0) {
                        fprintf(stderr, "[pack] c=%d win=%d kv=%d segs=%d maxq=%d maxk=%d\n", c, m.win_start,
                                m.kv_len, m.num_segs, m.max_q, m.max_k);
                        fflush(stderr);
                    }
                    return m;
                };
                for (int j = 0; j < micro_steps; ++j) {
                    const int eff_chunks = chunk_count_per_micro[static_cast<std::size_t>(j)];
                    for (int c = 0; c < eff_chunks; ++c) {
                        Tensor in_v = chunk_view(gs.inputs[j], c);
                        Tensor pos_v = pos_chunk_view(gs.position_ids[j], c);
                        Tensor tgt_v = chunk_view(gs.targets[j], c);
                        auto pack =
                            build_chunk_pack(reinterpret_cast<const std::int32_t*>(gs.position_ids[j].Data), c);
                        pack.kv_sweep = true;  // loss ops skipped in the KV sweep
                        ctx.Model->set_sequence_chunk(c, seq_chunks, &pack);
                        // The loss op lives in the forward graph — stage the
                        // chunk's real targets so phase A's loss terms are
                        // sane (they are wiped by the micro-0 zeroing before
                        // phase B accumulates the reported values).
                        rs.Targets_CPU = tgt_v;
                        if (chunk_trace && ctx.Communicator->rank() == 0) {
                            fprintf(stderr, "[chunk] phaseA j=%d c=%d\n", j, c);
                            fflush(stderr);
                        }
                        ctx.Model->forward(in_v, pos_v, *ctx.Communicator, micro_base + c);
                        ::surogate::tick_watchdog_heartbeat();
                    }
                    ctx.Model->zero_sequence_chunk_dkv();
                    for (int c = eff_chunks - 1; c >= 0; --c) {
                        Tensor in_v = chunk_view(gs.inputs[j], c);
                        Tensor pos_v = pos_chunk_view(gs.position_ids[j], c);
                        Tensor tgt_v = chunk_view(gs.targets[j], c);
                        const int micro_eff = micro_base + (eff_chunks - 1 - c);
                        auto pack =
                            build_chunk_pack(reinterpret_cast<const std::int32_t*>(gs.position_ids[j].Data), c);
                        pack.reuse_ep = true;  // phase A cached this chunk's plan+splits
                        ctx.Model->set_sequence_chunk(c, seq_chunks, &pack);
                        rs.Targets_CPU = tgt_v;
                        if (chunk_trace && ctx.Communicator->rank() == 0) {
                            fprintf(stderr, "[chunk] phaseB j=%d c=%d micro_eff=%d\n", j, c, micro_eff);
                            fflush(stderr);
                        }
                        ctx.Model->forward(in_v, pos_v, *ctx.Communicator, micro_eff);
                        ::surogate::tick_watchdog_heartbeat();
                        ctx.Model->backward(in_v, tgt_v, *ctx.Communicator, accum_eff, micro_eff);
                        ::surogate::tick_watchdog_heartbeat();
                    }
                    ctx.Model->set_sequence_chunk(-1, 0);
                    micro_base += eff_chunks;
                }
            } else
            for (int j = 0; j < micro_steps; ++j) {
                if (stage_through_zero && j > 0) {
                    std::memcpy(gs.inputs[0].Data, gs.inputs[j].Data, stride * sizeof(std::int32_t));
                    std::memcpy(gs.targets[0].Data, gs.targets[j].Data, stride * sizeof(std::int32_t));
                    std::memcpy(gs.position_ids[0].Data, gs.position_ids[j].Data, pos_total_bytes);
                }
                Tensor& in_t = stage_through_zero ? gs.inputs[0] : gs.inputs[j];
                Tensor& tgt_t = stage_through_zero ? gs.targets[0] : gs.targets[j];
                Tensor& pos_t = stage_through_zero ? gs.position_ids[0] : gs.position_ids[j];
                rs.Targets_CPU = tgt_t;
                if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingForwardStart[j], rs.MainStream));
                ctx.Model->forward(in_t, pos_t, *ctx.Communicator, j);
                if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingForwardEnd[j], rs.MainStream));
                if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingBackwardStart[j], rs.MainStream));
                ctx.Model->backward(in_t, tgt_t, *ctx.Communicator, micro_steps, j);
                if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingBackwardEnd[j], rs.MainStream));
            }
            if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingOptimizerStart, rs.MainStream));
            ctx.Model->update_with_config(*ctx.Communicator, config, opt_step_host);
            if (do_timing) CUDA_CHECK(cudaEventRecord(rs.TimingOptimizerEnd, rs.MainStream));
            CUDA_CHECK(cudaDeviceSynchronize());
            return;
        }

        if (seq_chunks > 1) {
            throw std::runtime_error(
                "chunked-sequence training requires use_cuda_graphs: false (eager full-step path)");
        }
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("train_step_graphed: only supported for DSL models");
        }
        if (dsl_model->value_head_active()) {  // backstop: refused on the host above
            throw std::runtime_error("train_step_graphed: value-head mode is not supported");
        }
        // Graph replay bypasses DslModel's host-side optimizer entry points.
        dsl_model->reset_decode_state();
        if (config.type != optimizers::OptimizerType::ADAMW && config.type != optimizers::OptimizerType::ADAMW_8BIT &&
            config.type != optimizers::OptimizerType::NORMUON) {
            throw std::runtime_error("train_step_graphed: only supports AdamW, AdamW 8-bit or NorMuon optimizer");
        }

        // CUDA graph capture path (both AdamW and NorMuon support graph capture)
        enum class FullStepGraphMode {
            Full,
            ForwardBackward,
            ForwardOnly
        };
        const char* graph_mode_env = std::getenv("SUROGATE_FULLSTEP_GRAPH_MODE");
        FullStepGraphMode graph_mode = FullStepGraphMode::Full;
        if (graph_mode_env) {
            if (std::strcmp(graph_mode_env, "fwd_bwd") == 0) {
                graph_mode = FullStepGraphMode::ForwardBackward;
            } else if (std::strcmp(graph_mode_env, "fwd") == 0) {
                graph_mode = FullStepGraphMode::ForwardOnly;
            }
        }
        const bool do_graph_backward = (graph_mode != FullStepGraphMode::ForwardOnly);
        const bool do_graph_update = (graph_mode == FullStepGraphMode::Full);
        if (graph_mode != FullStepGraphMode::Full) {
            static bool graph_mode_warned = false;
            if (!graph_mode_warned && ctx.Communicator && ctx.Communicator->rank() == 0) {
                fprintf(stderr,
                        "[CUDA graphs] SUROGATE_FULLSTEP_GRAPH_MODE=%s (debug mode)\n",
                        graph_mode == FullStepGraphMode::ForwardBackward ? "fwd_bwd" : "fwd");
                graph_mode_warned = true;
            }
        }

        const bool warmup_full_graph = !gs.captured && !env_enabled("SUROGATE_DSL_GRAPH_SKIP_WARMUP");
        const bool warmup_skip_bwd = env_enabled("SUROGATE_DSL_GRAPH_WARMUP_SKIP_BWD");
        const bool prev_internal_graphs = dsl_model->internal_graphs_enabled();
        if (prev_internal_graphs) {
            dsl_model->set_internal_graphs_enabled(false);
        }
        if (warmup_full_graph) {
            auto rng_state = dsl_model->rng_state();
            for (int j = 0; j < micro_steps; ++j) {
                rs.Targets_CPU = gs.targets[j];
                dsl_model->forward(gs.inputs[j], gs.position_ids[j], *ctx.Communicator, j);
                if (do_graph_backward && !warmup_skip_bwd) {
                    dsl_model->backward(gs.inputs[j], gs.targets[j], *ctx.Communicator, micro_steps, j);
                }
            }
            dsl_model->zero_grads(rs.MainStream);
            dsl_model->set_rng_state(rng_state);
            CUDA_CHECK(cudaStreamSynchronize(rs.MainStream));

            // Full-step graph capture bakes stack addresses into the graph, so
            // Python cannot safely shrink the DSL stack after step 0. Do the
            // one-shot shrink here: warmup has measured the real high-water
            // mark, and capture has not started yet.
            if (!env_enabled("SUROGATE_DISABLE_STACK_SHRINK")) {
                const long safety_mb = env_long_mb("SUROGATE_FULLSTEP_STACK_SHRINK_SAFETY_MB", 512);
                const long min_savings_mb = env_long_mb("SUROGATE_FULLSTEP_STACK_SHRINK_MIN_SAVINGS_MB", 128);
                auto* dsl_rs = dynamic_cast<dsl::DslRunState*>(&rs);
                if (dsl_rs) {
                    const long old_size = static_cast<long>(dsl_rs->Stack.capacity());
                    const long new_size =
                        dsl_rs->shrink_stack_to_high_water_mark(safety_mb * 1024 * 1024, min_savings_mb * 1024 * 1024);
                    if (new_size > 0) {
                        dsl_model->invalidate_cuda_graphs();
                        if (ctx.Communicator && ctx.Communicator->rank() == 0) {
                            fprintf(stderr,
                                    "[CUDA graphs] DSL stack shrunk before full-step capture: %ld MiB -> %ld MiB\n",
                                    old_size / (1024 * 1024),
                                    new_size / (1024 * 1024));
                        }
                    }
                }
            }
        }

        // After warmup compiles the graph, check for capture-unsafe ops
        // (e.g. JIT Triton GDR kernels). Full-step graph capture cannot wrap
        // these ops, so fall back to the per-step eager path where
        // GraphExecutor uses split-attention per-segment CUDA graphs internally.
        if (dsl_model->has_capture_unsafe_ops()) {
            if (prev_internal_graphs) {
                dsl_model->set_internal_graphs_enabled(true);
            }
            for (int j = 0; j < micro_steps; ++j) {
                rs.Targets_CPU = gs.targets[j];
                dsl_model->forward(gs.inputs[j], gs.position_ids[j], *ctx.Communicator, j);
                dsl_model->backward(gs.inputs[j], gs.targets[j], *ctx.Communicator, micro_steps, j);
            }
            dsl_model->update_with_config(*ctx.Communicator, config, opt_step_host);
            CUDA_CHECK(cudaDeviceSynchronize());
            return;
        }

        int max_num_docs = 64;
        bool max_num_docs_from_env = false;
        if (const char* env = std::getenv("SUROGATE_OUTER_CAPTURE_MAX_DOCS")) {
            char* end = nullptr;
            const long val = std::strtol(env, &end, 10);
            if (end != env && val > 0) {
                max_num_docs = static_cast<int>(val);
                max_num_docs_from_env = true;
            }
        }
        if (has_doc_boundaries && current_max_num_docs > max_num_docs) {
            if (max_num_docs_from_env) {
                throw std::runtime_error(
                    fmt::format("outer capture doc cap exceeded: current batch has {} docs, cap is {}. "
                                "Increase SUROGATE_OUTER_CAPTURE_MAX_DOCS.",
                                current_max_num_docs,
                                max_num_docs));
            }
            const int old_max_num_docs = max_num_docs;
            max_num_docs = round_up_pow2_int(current_max_num_docs);
            static bool warned_auto_doc_cap = false;
            if (!warned_auto_doc_cap && ctx.Communicator && ctx.Communicator->rank() == 0) {
                std::fprintf(stderr,
                             "[CUDA graphs] outer capture doc cap auto-raised: %d -> %d docs\n",
                             old_max_num_docs,
                             max_num_docs);
                warned_auto_doc_cap = true;
            }
        }
        if (gs.captured) {
            if (has_doc_boundaries && (gs.captured_doc_cap <= 0 || current_max_num_docs > gs.captured_doc_cap)) {
                gs.reset_capture();
            } else if (!has_doc_boundaries && gs.captured_doc_cap > 0) {
                has_doc_boundaries = true;
                current_max_num_docs = 1;
                const int total_q = static_cast<int>(B * T);
                for (auto& cu : per_ms_cu_seqlens) {
                    cu.assign({0, total_q});
                }
            }
        }

        if (!gs.captured) {
            dsl_model->prepare_optimizer_state_for_graph(*ctx.Communicator, config);
            // The bwd_cross_layer arena is sized lazily during eager
            // backward (warmup just ran one); grow it now to fit the
            // observed high-water mark before capture begins so the
            // captured backward never falls back to cudaMalloc.
            dsl_model->prepare_bwd_cross_layer_for_capture();
            // Warmup forward syncs LoRA master weights into compute/work
            // weights and marks each block current. If we capture immediately
            // after that, LoRA get_block() skips the master->work sync and the
            // graph never records those copy/convert nodes. Replays would then
            // keep using the warmup adapter weights while the optimizer updates
            // only the master weights.
            if (dsl_model->lora_enabled()) {
                dsl_model->lora_weights().advance_sync_generation();
            }
            // Cap-and-pad: when packed sequences are present, lock the
            // captured kernel grid + scalar args (params.b, seqlen) to
            // worst case so a single captured graph replays correctly
            // for any per-step cu_seqlens topology within
            // SUROGATE_OUTER_CAPTURE_MAX_DOCS, or the observed topology when
            // the env cap is unset. cu_seqlens contents are updated per-launch
            // from a stable pinned host buffer below, before cudaGraphLaunch.
            if (has_doc_boundaries) {
                const int capture_doc_cap = std::min(max_num_docs, round_up_pow2_int(current_max_num_docs));
                dsl_model->enable_doc_masking_pad_to_max(capture_doc_cap, micro_steps);
                gs.captured_doc_cap = capture_doc_cap;
                // Stage warmup-step cu_seqlens for each ms so the captured
                // forward sees consistent shapes during capture.
                const int total_q = static_cast<int>(B * T);
                for (int j = 0; j < micro_steps; ++j) {
                    auto& cu = per_ms_cu_seqlens[j];
                    if (cu.size() <= 1) {
                        // No boundaries this ms — synthesize a single
                        // doc covering the full B*T span.
                        cu.assign({0, total_q});
                    }
                    dsl_model->stage_cu_seqlens_for_micro_step(j, cu.data(), static_cast<int>(cu.size()), total_q);
                }
            }
            // Ensure the main stream is idle before beginning capture (no external dependencies).
            CUDA_CHECK(cudaStreamSynchronize(rs.MainStream));
            auto stack_cp = rs.Stack.checkpoint();
            gs.stack_top = stack_cp.top;
            gs.stack_alloc_count = stack_cp.alloc_count;
            gs.has_stack_checkpoint = true;
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(rs.MainStream, cudaStreamCaptureModeThreadLocal));
            if (auto* wm = dsl_model->weight_manager()) {
                wm->begin_capture(rs.MainStream);
            }
            for (int j = 0; j < micro_steps; ++j) {
                rs.Targets_CPU = gs.targets[j];
                dsl_model->forward(gs.inputs[j], gs.position_ids[j], *ctx.Communicator, j);
                if (do_graph_backward) {
                    dsl_model->backward(gs.inputs[j], gs.targets[j], *ctx.Communicator, micro_steps, j);
                }
            }
            if (do_graph_update) {
                dsl_model->update_with_graph_params(*ctx.Communicator,
                                                    config,
                                                    gs.opt_params.template get<float>(),
                                                    gs.opt_step.template get<int>());
            }
            CUDA_CHECK(cudaStreamEndCapture(rs.MainStream, &graph));
            // Diagnostic: walk captured graph and report memcpy nodes whose
            // host source/dest pointers look suspicious (stack-resident, or
            // outside the pinned-buffer / device-arena ranges we know are
            // stable). Helps localize V#3 — a captured op that references
            // a transient host allocation valid only at capture time.
            if (std::getenv("SUROGATE_DEBUG_DUMP_CAPTURED_GRAPH") != nullptr) {
                size_t num_nodes = 0;
                CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &num_nodes));
                std::vector<cudaGraphNode_t> nodes(num_nodes);
                CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &num_nodes));
                fprintf(stderr, "[graph-dump] %zu nodes\n", num_nodes);
                std::map<int, int> kind_counts;
                std::vector<std::tuple<int, void*, void*, size_t, int>> memcpys;  // idx, src, dst, bytes, kind
                for (size_t i = 0; i < num_nodes; ++i) {
                    cudaGraphNodeType t = cudaGraphNodeTypeEmpty;
                    CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &t));
                    kind_counts[static_cast<int>(t)]++;
                    if (t == cudaGraphNodeTypeMemcpy) {
                        cudaMemcpy3DParms params{};
                        cudaError_t err = cudaGraphMemcpyNodeGetParams(nodes[i], &params);
                        if (err == cudaSuccess) {
                            void* src = params.srcPtr.ptr;
                            void* dst = params.dstPtr.ptr;
                            size_t bytes = params.extent.width * std::max<size_t>(params.extent.height, 1) *
                                           std::max<size_t>(params.extent.depth, 1);
                            memcpys.emplace_back(static_cast<int>(i), src, dst, bytes, static_cast<int>(params.kind));
                        }
                    }
                }
                fprintf(stderr, "[graph-dump] node kinds:");
                for (const auto& [k, c] : kind_counts) {
                    fprintf(stderr, " %d=%d", k, c);
                }
                fprintf(stderr, "\n");
                fprintf(stderr, "[graph-dump] %zu memcpy nodes:\n", memcpys.size());
                for (const auto& [idx, src, dst, bytes, kind] : memcpys) {
                    const char* kname = "?";
                    if (kind == cudaMemcpyHostToDevice)
                        kname = "H2D";
                    else if (kind == cudaMemcpyDeviceToHost)
                        kname = "D2H";
                    else if (kind == cudaMemcpyDeviceToDevice)
                        kname = "D2D";
                    else if (kind == cudaMemcpyHostToHost)
                        kname = "H2H";
                    fprintf(stderr, "  node[%d] %s src=%p dst=%p bytes=%zu\n", idx, kname, src, dst, bytes);
                }
            }
            CUDA_CHECK(cudaGraphInstantiate(&gs.graph_exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            gs.captured = true;
        }

        if (prev_internal_graphs) {
            dsl_model->set_internal_graphs_enabled(true);
        }

        if (gs.has_stack_checkpoint) {
            rs.Stack.restore(DeviceMemoryStack::Checkpoint{gs.stack_top, gs.stack_alloc_count});
        }
        // Per-launch cu_seqlens update: write each ms's cu_seqlens into
        // its slice of the pinned host buffer. The captured H2D memcpys
        // pick up the new contents at the next launch (host pointer is
        // stable, contents change). Without this, the captured graph
        // would replay step 0's cu_seqlens for every subsequent step.
        if (has_doc_boundaries) {
            const int total_q = static_cast<int>(B * T);
            for (int j = 0; j < micro_steps; ++j) {
                auto& cu = per_ms_cu_seqlens[j];
                if (cu.size() <= 1) {
                    cu.assign({0, total_q});
                }
                dsl_model->stage_cu_seqlens_for_micro_step(j, cu.data(), static_cast<int>(cu.size()), total_q);
            }
        }
        CUDA_CHECK(cudaGraphLaunch(gs.graph_exec, rs.MainStream));
        if (auto* wm = dsl_model->weight_manager()) {
            wm->after_graph_launch(rs.MainStream);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        if (do_graph_update) dsl_model->note_optimizer_step(opt_step_device);

        // Refresh loss/norm on host after full-step graph launch.
        CUDA_CHECK(cudaMemcpy(rs.LossHost, rs.Losses.template get<float>(), sizeof(float), cudaMemcpyDeviceToHost));
        auto& dsl_rs = dynamic_cast<dsl::DslRunState&>(dsl_model->get_run_state());
        if (dsl_model->lora_enabled()) {
            auto& lora_rs = dsl_model->lora_run_state();
            CUDA_CHECK(cudaMemcpy(dsl_rs.NormHost,
                                  lora_rs.norm_buffer.template get<float>(),
                                  sizeof(float),
                                  cudaMemcpyDeviceToHost));
        } else {
            CUDA_CHECK(cudaMemcpy(dsl_rs.NormHost,
                                  dsl_rs.scratch().norm_buffer.template get<float>(),
                                  sizeof(float),
                                  cudaMemcpyDeviceToHost));
        }
    });

    // Post-step memory breakdown (step 1 only, after optimizer states are allocated)
    if (step == 1 && mOptions.DebugMemoryBreakdown) {
        auto& ctx0 = mContexts.at(0);
        auto& rs0 = ctx0.Model->get_run_state();
        if (rs0.Allocator) {
            auto stats = rs0.Allocator->get_allocation_segments();
            auto stack_stats = rs0.Stack.get_allocation_stats();
            MemoryBreakdownContext breakdown_ctx;
            breakdown_ctx.enabled = true;
            breakdown_ctx.allocator = rs0.Allocator.get();
            breakdown_ctx.hidden_size = mConfig->HiddenSize;
            breakdown_ctx.intermediate_size = mConfig->IntermediateSize;
            breakdown_ctx.num_layers = mConfig->NumLayers;
            breakdown_ctx.batch_size = B;
            breakdown_ctx.seq_length = T;

            auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx0.Model.get());
            if (dsl_model && dsl_model->qlora_enabled()) {
                breakdown_ctx.qlora_quantized_bytes = dsl_model->qlora_quantized_weights_bytes();
                breakdown_ctx.qlora_savings_ratio = dsl_model->qlora_memory_savings_ratio();
            }

            fprintf(stderr, "\n[Post-Step-0 Memory Breakdown]\n");
            TrainingRunLogger logger("", 0, TrainingRunLogger::VERBOSE);
            logger.log_allocator(stats, stack_stats, breakdown_ctx);
        }
    }

    if (mOptions.TriggerTimingEvents) {
        print_timing_breakdown(step, micro_steps);
    }

    auto& ctx = mContexts.at(0);
    float step_loss = ctx.Model->get_loss();
    float step_norm = ctx.Model->get_norm();

    mTrainMicroStep = 0;
    mEvalStep = 0;

    return {step_loss, step_norm};
}

/**
 * @brief Print a per-phase timing breakdown for the last training step.
 *
 * Uses CUDA timing events recorded around forward, backward, and optimizer phases
 * to compute and print elapsed time for each phase. Only reads events from rank 0.
 *
 * @param step Global step index (for display).
 * @param micro_steps Number of gradient accumulation micro-steps.
 */
void MultiGPUPyTrainer::print_timing_breakdown(int step, int micro_steps) {
    auto& rs = mContexts.at(0).Model->get_run_state();
    const int n = std::min(micro_steps, static_cast<int>(rs.TimingForwardStart.size()));
    if (n == 0) return;

    float total_fwd_ms = 0, total_bwd_ms = 0, opt_ms = 0;
    std::vector<float> fwd_ms(n), bwd_ms(n);

    for (int j = 0; j < n; ++j) {
        if (!rs.TimingForwardStart[j] || !rs.TimingForwardEnd[j]) break;
        CUDA_CHECK(cudaEventElapsedTime(&fwd_ms[j], rs.TimingForwardStart[j], rs.TimingForwardEnd[j]));
        total_fwd_ms += fwd_ms[j];
        if (rs.TimingBackwardStart[j] && rs.TimingBackwardEnd[j]) {
            CUDA_CHECK(cudaEventElapsedTime(&bwd_ms[j], rs.TimingBackwardStart[j], rs.TimingBackwardEnd[j]));
            total_bwd_ms += bwd_ms[j];
        }
    }
    if (rs.TimingOptimizerStart && rs.TimingOptimizerEnd) {
        CUDA_CHECK(cudaEventElapsedTime(&opt_ms, rs.TimingOptimizerStart, rs.TimingOptimizerEnd));
    }

    float total_ms = total_fwd_ms + total_bwd_ms + opt_ms;
    fprintf(stderr,
            "[Time Breakdown] step=%d  fwd: %.1fms  bwd: %.1fms  opt: %.1fms  total: %.1fms",
            step,
            total_fwd_ms,
            total_bwd_ms,
            opt_ms,
            total_ms);

    if (n > 1) {
        fprintf(stderr, "\n");
        for (int j = 0; j < n; ++j) {
            fprintf(stderr, "  micro[%d] fwd: %.1fms  bwd: %.1fms\n", j, fwd_ms[j], bwd_ms[j]);
        }
    } else {
        fprintf(stderr, "\n");
    }
}

/**
 * @brief Query per-GPU utilization information for all ranks.
 *
 * Executes a synchronized work item across ranks and returns the most recent utilization
 * snapshot for each rank/device.
 *
 * @return Vector indexed by rank containing utilization/telemetry info.
 */
std::vector<GPUUtilInfo> MultiGPUPyTrainer::get_gpu_info() {
    std::vector<GPUUtilInfo> infos(mContexts.size());
    run_work([&](sThreadContext& ctx) { infos[ctx.Communicator->rank()] = ctx.GPUUtil->update(); });
    return infos;
}

/**
 * @brief Get MoE training statistics from the last forward pass.
 *
 * Returns accumulated MoE metrics from rank 0's run state. For non-MoE models,
 * returns zeros with valid=false.
 *
 * @return Tuple of MoE load/router diagnostics plus valid flag.
 */
std::tuple<float, float, float, float, float, float, float, float, float, float, bool>
MultiGPUPyTrainer::get_moe_stats() {
    auto& ctx = mContexts.at(0);
    auto& rs = ctx.Model->get_run_state();
    auto stats = rs.get_moe_stats();
    return {stats.aux_loss,
            stats.z_loss,
            stats.expert_utilization,
            stats.load_imbalance,
            stats.active_experts,
            stats.max_expert_fraction,
            stats.min_active_expert_fraction,
            stats.load_cv,
            stats.router_entropy,
            stats.router_confidence,
            stats.valid};
}

/**
 * @brief Request all worker threads to stop processing new work.
 *
 * This sets the running flag to false. The destructor additionally synchronizes and joins.
 */
void MultiGPUPyTrainer::stop() {
    mIsRunning = false;
}

/**
 * @brief Fetch the next queued work item for a specific worker context.
 *
 * Called from the worker thread. If no work is available, returns an empty function.
 * Access is protected by a global mutex since work assignment is shared across ranks.
 *
 * @param ctx The calling worker's thread context.
 * @return A callable work item to execute, or an empty function if none is pending.
 */
auto MultiGPUPyTrainer::fetch_work(sThreadContext& ctx) -> std::function<void(sThreadContext& ctx)> {
    std::lock_guard<std::mutex> lock(mGlobalMutex);
    if (!ctx.Work) {
        return {};
    } else {
        auto work = std::move(ctx.Work);
        return work;
    }
}

void MultiGPUPyTrainer::init_async_slots(std::size_t n) {
    mCtxPending = std::make_unique<std::atomic<int>[]>(n);
    mCtxDone = std::make_unique<std::atomic<int>[]>(n);
    for (std::size_t i = 0; i < n; ++i) {
        mCtxPending[i].store(0, std::memory_order_relaxed);
        mCtxDone[i].store(0, std::memory_order_relaxed);
    }
}

// Launch `work` on GPU `gpu` without blocking the caller; the worker thread for that
// GPU picks it up via fetch_work and bumps mCtxDone when finished. Blocks only if that
// GPU still has an outstanding async item (the natural is_idle backpressure).
void MultiGPUPyTrainer::rethrow_worker_crash() {
    // The worker sets mHasCrashed and rethrows; the launcher stores that exception just
    // after. Give it a moment to land so the caller sees the root cause (an OOM, a
    // CUDA error) rather than only the generic message below.
    for (int i = 0; i < 2000 && mThreads && !mThreads->has_exception(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (mThreads) {
        mThreads->rethrow_exception();  // Clears what it rethrows: only the first caller gets it.
    }
    throw std::runtime_error(
        "MultiGPUPyTrainer: a worker crashed earlier; the trainer is defunct (restart the process)");
}

void MultiGPUPyTrainer::dispatch_async(std::function<void(sThreadContext& ctx)> work, int gpu) {
    if (mHasCrashed.load()) {
        rethrow_worker_crash();
    }
    wait_gpu(gpu);  // ensure the previous async item on this GPU has completed
    {
        std::lock_guard<std::mutex> lock(mGlobalMutex);
        mContexts.at(static_cast<std::size_t>(gpu)).Work = std::move(work);
    }
    mCtxPending[static_cast<std::size_t>(gpu)].fetch_add(1, std::memory_order_release);
}

// Block until GPU `gpu`'s outstanding async work has finished (Done caught up to
// Pending). Propagates worker exceptions like run_work, and watches for a stalled
// worker the same way.
void MultiGPUPyTrainer::wait_gpu(int gpu) {
    const auto g = static_cast<std::size_t>(gpu);
    auto last_progress = std::chrono::steady_clock::now();
    auto last_phase_check = last_progress;
    std::size_t last_done = static_cast<std::size_t>(mCtxDone[g].load(std::memory_order_acquire)) +
                            ::surogate::watchdog_heartbeat();
    while (mCtxDone[g].load(std::memory_order_acquire) < mCtxPending[g].load(std::memory_order_acquire)) {
        if (mThreads->has_exception()) {
            stop();
            // Surviving ranks may be blocked in NCCL collectives waiting for the
            // crashed rank; abort the comms (detached — ncclCommAbort can wedge on
            // driver locks) so they can exit, then surface the root-cause error.
            mThreads->abort_async();
            if (mThreads->wait_exit_for(15000)) {
                mThreads->join();  // will throw, ending the loop
            } else {
                fprintf(stderr,
                        "MultiGPUPyTrainer: workers still wedged after NCCL abort; "
                        "surfacing stored error without join\n");
                fflush(stderr);
                mThreads->rethrow_exception();  // will throw, ending the loop
            }
        }
        // The same lost-wakeup watchdog `run_work` carries, for the same reason: a worker
        // can miss a driver/futex wakeup under heavy multi-threaded CUDA load and wait
        // forever on a condition that has already been met. Without it this loop is a
        // silent spin -- one core at 100%, the GPUs idle, and nothing on stderr to say so,
        // which is how a wedged run reads as a slow one for as long as anyone will wait.
        const std::size_t done_now = static_cast<std::size_t>(mCtxDone[g].load(std::memory_order_acquire)) +
                                     ::surogate::watchdog_heartbeat();
        if (done_now != last_done) {
            last_done = done_now;
            last_progress = std::chrono::steady_clock::now();
        } else if (std::chrono::steady_clock::now() - last_progress > std::chrono::seconds(45)) {
            fprintf(stderr,
                    "MultiGPUPyTrainer: no progress on GPU %d for 45s; poking workers "
                    "(lost-wakeup recovery)\n",
                    gpu);
            fflush(stderr);
            // Dumps the phase table and one backtrace per worker (any work item, not only dispatch-PP), and uses up
            // this interval's dump: a long-phase dump can follow only SUROGATE_DPP_STALL_DUMP_S later.
            diagnose_stall("no progress for 45s");
            mThreads->poke_workers();
            last_progress = std::chrono::steady_clock::now();
        }
        check_long_phase(last_phase_check);
        std::this_thread::yield();
    }
}

bool MultiGPUPyTrainer::diagnose_stall(const char* why) {
    const auto now = std::chrono::steady_clock::now();
    if (mLastStallDump.time_since_epoch().count() != 0 &&
        std::chrono::duration<double>(now - mLastStallDump).count() < ::surogate::stall_dump_interval_s())
        return false;
    mLastStallDump = now;
    ::surogate::dump_worker_phases(stderr, why);
    // The next poke makes every worker write its backtrace (comm.cpp poke handler).
    ::surogate::request_worker_backtraces();
    return true;
}

void MultiGPUPyTrainer::check_long_phase(std::chrono::steady_clock::time_point& last_check) {
    const auto now = std::chrono::steady_clock::now();
    if (now - last_check < std::chrono::seconds(5)) return;
    last_check = now;
    // A worker in one phase this long while the others may still tick the heartbeat: the no-progress window above
    // never opens, so dump here (a stuck stage-unit, a snapshot copy, a re-forward that does not end). Poke only with
    // a fresh request: a rate-limited check neither prints nor interrupts the workers.
    if (::surogate::oldest_worker_phase_age() > ::surogate::stall_dump_interval_s() &&
        diagnose_stall("a worker has been in one phase longer than SUROGATE_DPP_STALL_DUMP_S"))
        mThreads->poke_workers();
}

/**
 * @brief Schedule a work item to run on one rank or all ranks, and wait for completion.
 *
 * If @p idx >= 0, schedules the work only on that rank and treats all other ranks as already done.
 * If @p idx < 0, schedules the work on all ranks.
 *
 * This call blocks until the scheduled work completes (as indicated by @c mWorkDone),
 * or propagates worker thread exceptions.
 *
 * @param work Callable executed within each worker thread, receiving that rank's context.
 * @param idx Target rank index, or -1 to run on all ranks.
 *
 * @throws Rethrows any exception encountered in worker threads.
 */
void MultiGPUPyTrainer::run_work(std::function<void(sThreadContext& ctx)> work, int idx) {
    if (mHasCrashed.load()) {
        // A worker died; the surviving workers may be wedged in NCCL and will never
        // process new work — fail fast instead of spinning on mWorkDone forever.
        rethrow_worker_crash();
    }
    static int work_id = 0;
    int current_work_id = work_id++;
    {
        std::lock_guard<std::mutex> lock(mGlobalMutex);

        if (idx >= 0) {
            mWorkDone = mContexts.size() - 1;
            mContexts.at(idx).Work = work;
            // Keep the async per-GPU counters consistent: the worker bumps Done for
            // every work item (sync or async), so the sync path must bump Pending too.
            if (mCtxPending) mCtxPending[static_cast<std::size_t>(idx)].fetch_add(1, std::memory_order_release);
        } else {
            mWorkDone = 0;
            for (std::size_t i = 0; i < mContexts.size(); ++i) {
                mContexts[i].Work = work;
                if (mCtxPending) mCtxPending[i].fetch_add(1, std::memory_order_release);
            }
        }
    }

    auto last_progress = std::chrono::steady_clock::now();
    auto last_phase_check = last_progress;
    std::size_t last_done = mWorkDone.load() + ::surogate::watchdog_heartbeat();
    while (mWorkDone.load() < mContexts.size()) {
        if (mThreads->has_exception()) {
            stop();
            // Surviving ranks may be blocked in NCCL collectives waiting for the
            // crashed rank; abort the comms (detached — ncclCommAbort can wedge on
            // driver locks) so they can exit, then surface the root-cause error.
            mThreads->abort_async();
            if (mThreads->wait_exit_for(15000)) {
                mThreads->join();  // will throw, ending the loop
            } else {
                fprintf(stderr,
                        "MultiGPUPyTrainer: workers still wedged after NCCL abort; "
                        "surfacing stored error without join\n");
                fflush(stderr);
                mThreads->rethrow_exception();  // will throw, ending the loop
            }
        }
        // Lost-wakeup watchdog: a worker occasionally misses a driver/futex wakeup
        // under heavy multi-threaded CUDA load and waits forever on an already-met
        // condition. A no-op signal forces EINTR + recheck. 45s is far above any
        // legitimate op; poking a healthy worker is harmless.
        const std::size_t done_now = mWorkDone.load() + ::surogate::watchdog_heartbeat();
        if (done_now != last_done) {
            last_done = done_now;
            last_progress = std::chrono::steady_clock::now();
        } else if (std::chrono::steady_clock::now() - last_progress > std::chrono::seconds(45)) {
            fprintf(stderr, "MultiGPUPyTrainer: no worker progress for 45s; poking workers (lost-wakeup recovery)\n");
            fflush(stderr);
            // Dumps the phase table and one backtrace per worker (any work item, not only dispatch-PP), and uses up
            // this interval's dump: a long-phase dump can follow only SUROGATE_DPP_STALL_DUMP_S later.
            diagnose_stall("no progress for 45s");
            mThreads->poke_workers();
            last_progress = std::chrono::steady_clock::now();
        }
        check_long_phase(last_phase_check);
        std::this_thread::yield();
    }
}

/**
 * @brief Worker thread entry point for a given NCCL communicator rank.
 *
 * Initializes per-rank resources (communicator pointer, GPU util tracker, model, run-state),
 * signals readiness, then repeatedly polls for work via fetch_work() and executes it.
 *
 * @param comm Rank-local NCCL communicator (provides rank/world_size and collectives).
 *
 * @throws std::runtime_error If another worker reports a crash during startup waiting phase.
 */
void MultiGPUPyTrainer::main_loop(NCCLCommunicator& comm) {
    sThreadContext& ctx = mContexts.at(comm.local_rank());

    ctx.Communicator = &comm;
    ctx.GPUUtil = IGPUUtilTracker::create();

    // Initialize EP sub-communicators if EP is enabled
    if (mOptions.EPSize > 1) {
        comm.init_ep_groups(mOptions.EPSize);
    }

    auto allocator = std::make_shared<TensorAllocator>();

    if (mLoRAConfig.has_value()) {
        // Convert LoRAAdapterConfig -> modular LoRA config
        modules::ModularLoRAConfig mod_lora;
        mod_lora.rank = mLoRAConfig->Rank;
        mod_lora.expert_rank = mLoRAConfig->ExpertRank;
        mod_lora.alpha = mLoRAConfig->Alpha;
        mod_lora.dropout = mLoRAConfig->Dropout;
        mod_lora.dtype = mLoRAConfig->DType;
        mod_lora.init_a_kaiming = mLoRAConfig->InitAKaimingUniform;
        mod_lora.use_rs_lora = mLoRAConfig->UseRSLoRA;
        mod_lora.train_router = mLoRAConfig->TrainRouter;
        mod_lora.targets.clear();
        if (mLoRAConfig->TargetModules.count("all") > 0) {
            mod_lora.all_targets = true;
            mod_lora.with_all();
        } else {
            for (const auto& name : mLoRAConfig->TargetModules) {
                if (name == "q_k_v_proj") {
                    mod_lora.targets.insert(modules::LoRATarget::Q_PROJ);
                    mod_lora.fused_qkv = true;
                    mod_lora.q_proj_name = name;
                } else if (name == "out_proj") {
                    // Attention output of native fused-QKV models, or the linear-attention
                    // out_proj (GatedDeltaNet); the model build resolves which (dsl_model.cpp).
                    mod_lora.targets.insert(modules::LoRATarget::O_PROJ);
                    mod_lora.targets.insert(modules::LoRATarget::LIN_OUT_PROJ);
                    mod_lora.o_proj_name = name;
                } else if (name == "in_proj_qkv")
                    mod_lora.targets.insert(modules::LoRATarget::LIN_IN_PROJ_QKV);
                else if (name == "in_proj_z")
                    mod_lora.targets.insert(modules::LoRATarget::LIN_IN_PROJ_Z);
                else if (name == "in_proj_a")
                    mod_lora.targets.insert(modules::LoRATarget::LIN_IN_PROJ_A);
                else if (name == "in_proj_b")
                    mod_lora.targets.insert(modules::LoRATarget::LIN_IN_PROJ_B);
                else if (name == "q_proj")
                    mod_lora.targets.insert(modules::LoRATarget::Q_PROJ);
                else if (name == "k_proj")
                    mod_lora.targets.insert(modules::LoRATarget::K_PROJ);
                else if (name == "v_proj")
                    mod_lora.targets.insert(modules::LoRATarget::V_PROJ);
                else if (name == "o_proj") {
                    mod_lora.targets.insert(modules::LoRATarget::O_PROJ);
                    mod_lora.o_proj_explicit = true;
                }
                else if (name == "gate_proj")
                    mod_lora.targets.insert(modules::LoRATarget::GATE_PROJ);
                else if (name == "gate_up_proj")
                    mod_lora.targets.insert(modules::LoRATarget::GATE_UP_PROJ);
                else if (name == "up_proj")
                    mod_lora.targets.insert(modules::LoRATarget::UP_PROJ);
                else if (name == "down_proj")
                    mod_lora.targets.insert(modules::LoRATarget::DOWN_PROJ);
                else if (name == "no_shared_expert")
                    mod_lora.shared_expert = false;
            }
        }

        // Build QLoRA config if provided
        modules::QLoRAConfig qlora_config;
        if (mQLoRAConfig.has_value()) {
            qlora_config = mQLoRAConfig.value();
        }

        // Use factory to create LoRA model with proper architecture dispatch
        ctx.Model = modules::ModelFactory::create_lora_from_pretrained_config(*mConfig,
                                                                              mod_lora,
                                                                              mOptions,
                                                                              comm,
                                                                              allocator,
                                                                              qlora_config);
    } else {
        // Use factory to create base model with proper architecture dispatch
        ctx.Model = modules::ModelFactory::create_from_pretrained_config(*mConfig,
                                                                         mOptions,
                                                                         comm.rank(),
                                                                         comm.world_size(),
                                                                         allocator);
    }

    // DEBUG: GPU memory after model creation (before run state)
    if (mOptions.DebugMemoryBreakdown && comm.rank() == 0) {
        size_t free_mem, total_mem;
        sinfer::device_mem_get_info(&free_mem, &total_mem);
        std::cerr << "[DEBUG-MEM] After model creation: GPU used=" << (total_mem - free_mem) / (1024 * 1024)
                  << " MiB, free=" << free_mem / (1024 * 1024) << " MiB, total=" << total_mem / (1024 * 1024) << " MiB"
                  << std::endl;
    }

    ctx.Model->allocate_run_state(mOptions, comm, B, T, /*allocate_optimizer=*/true);

    // DEBUG: GPU memory after run state allocation
    if (mOptions.DebugMemoryBreakdown && comm.rank() == 0) {
        size_t free_mem, total_mem;
        sinfer::device_mem_get_info(&free_mem, &total_mem);
        std::cerr << "[DEBUG-MEM] After run state alloc: GPU used=" << (total_mem - free_mem) / (1024 * 1024)
                  << " MiB, free=" << free_mem / (1024 * 1024) << " MiB" << std::endl;
    }

    // Default position IDs: [0..T-1] for each sequence in the batch.
    // This keeps Python-side training/tests deterministic even when callers do not provide
    // explicit position ids (unlike the C++ training binary which can load them from .bin files).
    {
        auto* pos = ctx.Model->get_position_ids_buffer().get<std::int32_t>();
        if (!pos) {
            throw std::runtime_error("PositionIDs buffer is not INT32 (unexpected)");
        }
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                pos[b * T + t] = t;
            }
        }
    }

    // Use local GPU count, not global world_size. Each node has its own trainer instance
    // with its own mIsReady counter, so we sync when all LOCAL threads are ready.
    if (mIsReady.fetch_add(1) == static_cast<int>(mContexts.size()) - 1) {
        mIsRunning = true;
    };

    while (!mIsRunning.load()) {
        std::this_thread::yield();
        if (mHasCrashed.load()) throw std::runtime_error("Another worker has crashed, exiting.");
    }

    int loop_iteration = 0;
    while (mIsRunning.load()) {
        if (auto work = fetch_work(ctx); work) {
            try {
                work(ctx);
            } catch (const std::exception& e) {
                std::cerr << "work threw exception: " << e.what() << std::endl;
                throw;
            }
            mWorkDone.fetch_add(1);
            // Per-GPU async completion: mark this GPU's outstanding item done.
            if (mCtxDone) mCtxDone[static_cast<std::size_t>(comm.local_rank())].fetch_add(1, std::memory_order_release);
        } else {
            std::this_thread::yield();
        }
        loop_iteration++;
    }
    if (mHasCrashed.load()) {
        // A peer crashed: it will never reach the barrier, and this device may
        // hold aborted collective kernels — skip the syncs and free best-effort.
        try {
            if (ctx.FullStepGraph) {
                ctx.FullStepGraph->reset_capture();
                ctx.FullStepGraph.reset();
            }
            ctx.Model.reset();
            ctx.GPUUtil.reset();
        } catch (...) {
            // Teardown after a crash; the root cause is already recorded.
        }
        return;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    comm.barrier();

    // free resources
    if (ctx.FullStepGraph) {
        ctx.FullStepGraph->reset_capture();
        ctx.FullStepGraph.reset();
    }
    ctx.Model.reset();
    ctx.GPUUtil.reset();
    CUDA_CHECK(cudaDeviceSynchronize());
}

/**
 * @brief Return the NCCL world size (number of ranks / GPUs).
 *
 * @return World size as reported by rank 0 communicator.
 */
int MultiGPUPyTrainer::world_size() const {
    return mContexts.at(0).Communicator->world_size();
}

/**
 * @brief Get allocator segment allocation info for a specific GPU/rank.
 *
 * Executes a work item only on the specified rank and returns that rank's allocator segments.
 *
 * @param gpu_id Rank/GPU index to query.
 * @return Vector of (segment_name, segment_memory_stats) pairs for that rank.
 */
std::vector<std::pair<std::string, sSegmentMemory>> MultiGPUPyTrainer::get_allocations(int gpu_id) {
    std::vector<std::pair<std::string, sSegmentMemory>> result;
    run_work(
        [&result](sThreadContext& ctx) {
            auto& rs = ctx.Model->get_run_state();
            if (rs.Allocator) {
                result = rs.Allocator->get_allocation_segments();
            }
        },
        gpu_id);
    return result;
}

/**
 * @brief Get run-state stack allocation statistics for a specific GPU/rank.
 *
 * Executes a work item only on the specified rank and returns stack allocation stats.
 *
 * @param gpu_id Rank/GPU index to query.
 * @return Vector of (stat_name, stat_value) pairs for that rank.
 */
std::vector<std::pair<std::string, long>> MultiGPUPyTrainer::get_stack_info(int gpu_id) {
    std::vector<std::pair<std::string, long>> result;
    run_work([&result](sThreadContext& ctx) { result = ctx.Model->get_run_state().Stack.get_allocation_stats(); },
             gpu_id);
    return result;
}

// =============================================================================
// Phase-tree / region / layout introspection (design/buffer-runtime-v4.md).
// =============================================================================
//
// Each getter captures the trainer's (B, T) and force-compiles the forward +
// backward DSL graphs before collecting. The debug collectors read
// `CompiledGraph::tensor_meta` + `phase_tree`, which are only populated by
// `compile_graphs()`, and the trainer constructor itself does NOT trigger
// that — it happens lazily on first forward/backward. Noop for non-DSL
// models (the dynamic_cast to DslModel fails harmlessly).

std::vector<dsl::DebugTensorEntry> MultiGPUPyTrainer::get_debug_tensor_layout() {
    std::vector<dsl::DebugTensorEntry> result;
    const long b = B;
    const long t = T;
    run_work(
        [&result, b, t](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            if (auto* exec = m->graph_executor()) {
                exec->ensure_graphs_compiled(b, t);
            }
            result = dsl::collect_tensor_layout(*m);
        },
        /*gpu_id=*/0);
    return result;
}

dsl::DebugArenaSummary MultiGPUPyTrainer::get_debug_arena_summary() {
    dsl::DebugArenaSummary result{};
    const long b = B;
    const long t = T;
    run_work(
        [&result, b, t](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            if (auto* exec = m->graph_executor()) {
                exec->ensure_graphs_compiled(b, t);
            }
            result = dsl::collect_arena_summary(*m);
        },
        /*gpu_id=*/0);
    return result;
}

dsl::DebugDescriptorSummary MultiGPUPyTrainer::get_debug_descriptor_summary() {
    dsl::DebugDescriptorSummary result{};
    const long b = B;
    const long t = T;
    run_work(
        [&result, b, t](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            if (auto* exec = m->graph_executor()) {
                exec->ensure_graphs_compiled(b, t);
            }
            result = dsl::collect_descriptor_summary(*m);
        },
        /*gpu_id=*/0);
    return result;
}

dsl::DebugFusionPreview MultiGPUPyTrainer::get_debug_fusion_preview() {
    dsl::DebugFusionPreview result{};
    const long b = B;
    const long t = T;
    run_work(
        [&result, b, t](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            if (auto* exec = m->graph_executor()) {
                exec->ensure_graphs_compiled(b, t);
            }
            result = dsl::collect_fusion_preview(*m);
        },
        /*gpu_id=*/0);
    return result;
}

dsl::DebugBufferPlanSummary MultiGPUPyTrainer::get_debug_buffer_plan_summary() {
    dsl::DebugBufferPlanSummary result{};
    run_work(
        [&result](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            result = dsl::collect_buffer_plan_summary(*m);
        },
        /*gpu_id=*/0);
    return result;
}

dsl::DebugPhaseTree MultiGPUPyTrainer::get_debug_phase_tree(bool is_backward) {
    dsl::DebugPhaseTree result;
    const long b = B;
    const long t = T;
    run_work(
        [&result, is_backward, b, t](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            if (auto* exec = m->graph_executor()) {
                exec->ensure_graphs_compiled(b, t);
            }
            result = dsl::collect_phase_tree(*m, is_backward);
        },
        /*gpu_id=*/0);
    return result;
}

std::vector<dsl::DebugAliasingPair> MultiGPUPyTrainer::get_debug_static_aliasing() {
    std::vector<dsl::DebugAliasingPair> result;
    const long b = B;
    const long t = T;
    run_work(
        [&result, b, t](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            if (auto* exec = m->graph_executor()) {
                exec->ensure_graphs_compiled(b, t);
            }
            result = dsl::collect_static_aliasing(*m);
        },
        /*gpu_id=*/0);
    return result;
}

std::vector<dsl::DebugShapeFallback> MultiGPUPyTrainer::get_debug_shape_fallbacks() {
    std::vector<dsl::DebugShapeFallback> result;
    const long b = B;
    const long t = T;
    run_work(
        [&result, b, t](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            if (auto* exec = m->graph_executor()) {
                exec->ensure_graphs_compiled(b, t);
            }
            result = dsl::collect_shape_fallbacks(*m);
        },
        /*gpu_id=*/0);
    return result;
}

dsl::DebugTensorResolution
MultiGPUPyTrainer::get_debug_tensor_resolution(const std::string& name, int tid, bool is_backward) {
    dsl::DebugTensorResolution result;
    const long b = B;
    const long t = T;
    run_work(
        [&result, &name, tid, is_backward, b, t](sThreadContext& ctx) {
            auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!m) {
                return;
            }
            if (auto* exec = m->graph_executor()) {
                exec->ensure_graphs_compiled(b, t);
            }
            result = dsl::resolve_tensor(*m, name, tid, is_backward);
        },
        /*gpu_id=*/0);
    return result;
}

std::vector<std::pair<long, long>> MultiGPUPyTrainer::shrink_stack_after_warmup(long safety_bytes,
                                                                                long min_savings_bytes) {
    std::vector<std::pair<long, long>> results(mContexts.size(), {0L, 0L});
    run_work([&results, safety_bytes, min_savings_bytes](sThreadContext& ctx) {
        auto* dsl_rs = dynamic_cast<dsl::DslRunState*>(&ctx.Model->get_run_state());
        if (!dsl_rs) {
            return;  // Only the DSL run-state has a shrinkable stack.
        }
        const long old_size = static_cast<long>(dsl_rs->Stack.capacity());
        const long new_size = dsl_rs->shrink_stack_to_high_water_mark(safety_bytes, min_savings_bytes);
        if (new_size > 0) {
            // The new stack buffer lives at a different device address, so
            // every CUDA-graph capture that hardcoded the old buffer's
            // pointers is invalid. Tear down:
            //   1. The per-trainer "full-step" graph capture (inputs +
            //      forward + backward + optimizer rolled into one graph).
            //   2. Every graph owned by the GraphExecutor — whole-graph,
            //      per-layer forward/backward, and split-attention
            //      per-segment captures — plus their stack checkpoints.
            // They re-capture on step 1 against the new buffer; one extra
            // capture pass is cheap vs. carrying the inflated upfront
            // allocation for the whole training run.
            if (ctx.FullStepGraph) {
                ctx.FullStepGraph->reset_capture();
            }
            if (auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) {
                dsl_model->invalidate_cuda_graphs();
            }
        }
        results[static_cast<std::size_t>(ctx.Communicator->rank())] = {new_size, old_size};
    });
    return results;
}

/**
 * @brief Collect gradient tensors for a specific GPU/rank.
 *
 * Executes a work item only on the specified rank, synchronizes the device to ensure
 * gradient buffers are ready, then returns a list of named gradient tensor shards.
 * Returned tensor names follow a HuggingFace-like naming convention.
 *
 * @param gpu_id Rank/GPU index to query.
 * @return Vector of (parameter_name, gradient_tensor_shard) pairs for that rank.
 */
std::vector<std::pair<std::string, Tensor>> MultiGPUPyTrainer::get_gradients(int gpu_id) {
    std::vector<std::pair<std::string, Tensor>> result;
    run_work(
        [&result](sThreadContext& ctx) {
            auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!dsl_model) {
                throw std::runtime_error("get_gradients: DSL model required");
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto& grads = dsl_model->grads();
            const auto& grad_map = grads.grads();
            result.reserve(grads.param_names().size());
            for (const auto& name : grads.param_names()) {
                auto it = grad_map.find(name);
                if (it == grad_map.end()) {
                    continue;
                }
                result.emplace_back(name, it->second);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        },
        gpu_id);
    return result;
}

// ---- Debug-only dispatch-PP sub-range parity ------------------------------
// Stage host token ids into GPU 0's device input buffer and fill sequential
// position ids, mirroring step()'s single-GPU staging.
#define DISPATCH_PP_DBG_STAGE(ctx, inputs_ptr, targets_ptr)                                          \
    do {                                                                                             \
        auto* _ib = (ctx).Model->get_input_buffer().get<std::int32_t>();                             \
        std::memcpy(_ib, (inputs_ptr), static_cast<std::size_t>(B) * T * sizeof(std::int32_t));      \
        if ((targets_ptr) != nullptr) {                                                              \
            auto* _tb = (ctx).Model->get_target_buffer().get<std::int32_t>();                        \
            std::memcpy(_tb, (targets_ptr), static_cast<std::size_t>(B) * T * sizeof(std::int32_t)); \
        }                                                                                            \
        Tensor _pos = (ctx).Model->get_position_ids_buffer();                                        \
        auto* _pb = _pos.get<std::int32_t>();                                                        \
        const int _planes = (_pos.Rank == 3) ? static_cast<int>(_pos.Sizes[0]) : 1;                  \
        fill_sequential_position_ids(_pb, _planes, B, T);                                            \
    } while (0)

std::vector<float> MultiGPUPyTrainer::dispatch_pp_forward_hidden(const std::int32_t* inputs) {
    std::vector<float> result;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_forward_hidden: DSL model required");
            DISPATCH_PP_DBG_STAGE(ctx, inputs, nullptr);
            auto out = model->dispatch_pp_forward_hidden(ctx.Model->get_input_buffer(),
                                                         ctx.Model->get_position_ids_buffer(),
                                                         *ctx.Communicator);
            if (ctx.Communicator->local_rank() == 0) result = std::move(out);
        },
        0);
    return result;
}

std::vector<float> MultiGPUPyTrainer::dispatch_pp_forward_subranges(const std::int32_t* inputs, int split_after_block) {
    std::vector<float> result;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_forward_subranges: DSL model required");
            DISPATCH_PP_DBG_STAGE(ctx, inputs, nullptr);
            auto out = model->dispatch_pp_forward_subranges(ctx.Model->get_input_buffer(),
                                                            ctx.Model->get_position_ids_buffer(),
                                                            *ctx.Communicator,
                                                            split_after_block);
            if (ctx.Communicator->local_rank() == 0) result = std::move(out);
        },
        0);
    return result;
}

std::vector<float> MultiGPUPyTrainer::dispatch_pp_grad_norms_whole(const std::int32_t* inputs,
                                                                   const std::int32_t* targets) {
    refuse_value_head("dispatch_pp_grad_norms_whole");
    std::vector<float> result;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_grad_norms_whole: DSL model required");
            DISPATCH_PP_DBG_STAGE(ctx, inputs, targets);
            auto out = model->dispatch_pp_grad_norms_whole(ctx.Model->get_input_buffer(),
                                                           ctx.Model->get_target_buffer(),
                                                           ctx.Model->get_position_ids_buffer(),
                                                           *ctx.Communicator);
            if (ctx.Communicator->local_rank() == 0) result = std::move(out);
        },
        0);
    return result;
}

std::vector<float> MultiGPUPyTrainer::dispatch_pp_grad_norms_subranges(const std::int32_t* inputs,
                                                                       const std::int32_t* targets,
                                                                       int split_after_block) {
    refuse_value_head("dispatch_pp_grad_norms_subranges");
    std::vector<float> result;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_grad_norms_subranges: DSL model required");
            DISPATCH_PP_DBG_STAGE(ctx, inputs, targets);
            auto out = model->dispatch_pp_grad_norms_subranges(ctx.Model->get_input_buffer(),
                                                               ctx.Model->get_target_buffer(),
                                                               ctx.Model->get_position_ids_buffer(),
                                                               *ctx.Communicator,
                                                               split_after_block);
            if (ctx.Communicator->local_rank() == 0) result = std::move(out);
        },
        0);
    return result;
}

std::vector<float> MultiGPUPyTrainer::dispatch_pp_forward_hidden_multigpu(const std::int32_t* inputs,
                                                                          const std::vector<int>& los,
                                                                          const std::vector<int>& his) {
    if (los.size() != his.size() || los.empty()) {
        throw std::runtime_error("dispatch_pp_forward_hidden_multigpu: bad stage ranges");
    }
    check_lora_stage_plan(los, his, "dispatch_pp_forward_hidden_multigpu");
    const int ngpu = static_cast<int>(mContexts.size());
    const int num_stages = static_cast<int>(los.size());
    std::vector<float> result;
    // The fused-residual block returns (mlp_out, residual_after_attn): block hi+1's
    // first op reads blocks[hi].res_att (the residual accumulator after attention)
    // and blocks[hi].mlp_down (x = the previous block's MLP output), folding x in.
    // Hand both over by name through host memory between stage GPUs.
    dsl::StageBoundary boundary;

    for (int si = 0; si < num_stages; ++si) {
        const int gpu = si % ngpu;
        const int lo = los[static_cast<std::size_t>(si)];
        const int hi = his[static_cast<std::size_t>(si)];
        const bool is_last = (si == num_stages - 1);
        dsl::StageBoundary inject_named = boundary;
        dsl::StageBoundary next_boundary;
        std::vector<float> final_hidden;

        run_work(
            [&](sThreadContext& ctx) {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("dispatch_pp_forward_hidden_multigpu: DSL model required");
                DISPATCH_PP_DBG_STAGE(ctx, inputs, nullptr);
                model->dispatch_pp_forward_stage(ctx.Model->get_input_buffer(),
                                                 ctx.Model->get_position_ids_buffer(),
                                                 *ctx.Communicator,
                                                 lo,
                                                 hi,
                                                 std::move(inject_named),
                                                 /*preserve_output=*/!is_last);
                auto* ge = model->graph_executor();
                if (is_last) {
                    final_hidden = ge->last_block_hidden_f32();
                } else {
                    const auto [res_name, x_name] = model->stage_boundary_names(hi);
                    next_boundary.emplace_back(res_name, ge->read_named_bytes(res_name));
                    next_boundary.emplace_back(x_name, ge->read_named_bytes(x_name));
                    // Drop the preserved stage's stack allocations now that the
                    // boundary is read, so this GPU is clean if reused (round-robin).
                    ge->restore_stage_base();
                }
            },
            gpu);

        if (is_last) {
            result = std::move(final_hidden);
        } else {
            boundary = std::move(next_boundary);
        }
    }
    return result;
}

std::vector<float> MultiGPUPyTrainer::dispatch_pp_grad_norms_multigpu(const std::int32_t* inputs,
                                                                      const std::int32_t* targets,
                                                                      const std::vector<int>& los,
                                                                      const std::vector<int>& his) {
    refuse_value_head("dispatch_pp_grad_norms_multigpu");
    if (los.size() != his.size() || los.empty()) {
        throw std::runtime_error("dispatch_pp_grad_norms_multigpu: bad stage ranges");
    }
    check_lora_stage_plan(los, his, "dispatch_pp_grad_norms_multigpu");
    const int ngpu = static_cast<int>(mContexts.size());
    const int num_stages = static_cast<int>(los.size());
    const int num_layers = his.back() + 1;
    std::vector<float> result(static_cast<std::size_t>(num_layers), 0.0f);
    // Backward boundary gradients (d_blocks[lo-1].res_att / .mlp_down) handed from
    // a higher stage's GPU to the next lower stage's GPU through host memory.
    dsl::StageBoundary boundary;

    // Backward visits stages in reverse forward order: the stage owning the last
    // block (and the loss) runs first.
    for (int si = num_stages - 1; si >= 0; --si) {
        const int gpu = si % ngpu;
        const int lo = los[static_cast<std::size_t>(si)];
        const int hi = his[static_cast<std::size_t>(si)];
        const bool is_loss_stage = (si == num_stages - 1);
        dsl::StageBoundary inject_named = boundary;
        dsl::StageBoundary next_boundary;
        std::vector<float> stage_norms;

        run_work(
            [&](sThreadContext& ctx) {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("dispatch_pp_grad_norms_multigpu: DSL model required");
                DISPATCH_PP_DBG_STAGE(ctx, inputs, targets);
                model->dispatch_pp_backward_stage(ctx.Model->get_input_buffer(),
                                                  ctx.Model->get_target_buffer(),
                                                  ctx.Model->get_position_ids_buffer(),
                                                  *ctx.Communicator,
                                                  lo,
                                                  hi,
                                                  is_loss_stage,
                                                  /*fwd_inject=*/{},  // harness: whole-from-start forward fallback
                                                  std::move(inject_named));
                auto* ge = model->graph_executor();
                stage_norms = ge->block_grad_norms();
                if (lo > 0) {
                    const auto [res_fwd, x_fwd] = model->stage_boundary_names(lo - 1);
                    const std::string rn = dpp_boundary_grad_name(model->graph_executor(), "d_" + res_fwd);
                    const std::string xn = dpp_boundary_grad_name(model->graph_executor(), "d_" + x_fwd);
                    next_boundary.emplace_back(rn, ge->read_named_bytes(rn));
                    next_boundary.emplace_back(xn, ge->read_named_bytes(xn));
                }
            },
            gpu);

        for (int L = lo; L <= hi; ++L) {
            result[static_cast<std::size_t>(L)] = stage_norms[static_cast<std::size_t>(L)];
        }
        boundary = std::move(next_boundary);
    }
    return result;
}

float MultiGPUPyTrainer::dispatch_pp_train_step(const std::int32_t* inputs,
                                                const std::int32_t* targets,
                                                const optimizers::OptimizerConfig& opt_config,
                                                int step_idx) {
    dpp_dp_refuse_("dispatch_pp_train_step");
    refuse_value_head("dispatch_pp_train_step");
    float loss = 0.0f;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_train_step: DSL model required");
            DISPATCH_PP_DBG_STAGE(ctx, inputs, targets);
            const float l = model->dispatch_pp_train_step(ctx.Model->get_input_buffer(),
                                                          ctx.Model->get_target_buffer(),
                                                          ctx.Model->get_position_ids_buffer(),
                                                          *ctx.Communicator,
                                                          opt_config,
                                                          step_idx);
            if (ctx.Communicator->local_rank() == 0) loss = l;
        },
        0);
    return loss;
}

namespace {

// SUROGATE_DPP_TIMING=1: host wall time of each phase of the dispatch-PP passes (each mark
// follows the phase's barrier, so it is the time until every GPU of the phase is done).
bool dpp_timing_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("SUROGATE_DPP_TIMING");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return on;
}

struct DppPhaseTimer {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last = start;
    std::string phases;

    void mark(const char* phase) {
        if (!dpp_timing_enabled()) return;
        const auto now = std::chrono::steady_clock::now();
        char buf[96];
        std::snprintf(buf, sizeof(buf), " %s=%.3f", phase, std::chrono::duration<double>(now - last).count());
        phases += buf;
        last = now;
    }
    void print(const char* pass) const {
        if (!dpp_timing_enabled()) return;
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "[dpp-time] %s total=%.3f s:%s\n", pass, total, phases.c_str());
    }
};

// FNV-1a over what a dispatch-PP pass ran on: the token rows, the stage layout, the
// microbatch count and the weight version. Kept boundaries are reused only on a match.
std::uint64_t dpp_rows_key(const std::int32_t* inputs,
                           std::size_t num_tokens,
                           const std::vector<int>& los,
                           const std::vector<int>& his,
                           int num_microbatches,
                           std::uint64_t weight_version,
                           const std::int32_t* positions) {
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* p, std::size_t bytes) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (std::size_t i = 0; i < bytes; ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
    };
    mix(inputs, num_tokens * sizeof(std::int32_t));
    mix(los.data(), los.size() * sizeof(int));
    mix(his.data(), his.size() * sizeof(int));
    mix(&num_microbatches, sizeof(num_microbatches));
    mix(&weight_version, sizeof(weight_version));
    // The documents of the rows (position ids), when given: the same tokens packed otherwise are other rows.
    const unsigned char has_positions = positions != nullptr ? 1 : 0;
    mix(&has_positions, 1);
    if (positions) mix(positions, num_tokens * sizeof(std::int32_t));
    return h;
}

// Chunked-sequence dispatch-PP (sequence_chunks C > 1): a step's rows are C * T tokens long and
// run through every stage as C windows of the graph's T tokens, with the per-layer chunk state
// (attention K/V prefix, GDN and conv carries) kept on the stage's GPU between windows. Windows
// past a row's last target hold only padding and are skipped, the same way in every stage and pass.
std::vector<int> dpp_occupied_chunks(const std::int32_t* targets, int M, long row_tokens, int T, int C) {
    std::vector<int> occupied(static_cast<std::size_t>(M), C);
    if (C <= 1 || targets == nullptr) return occupied;
    for (int m = 0; m < M; ++m) {
        const std::int32_t* row = targets + static_cast<std::size_t>(m) * static_cast<std::size_t>(row_tokens);
        long last = -1;
        for (long i = row_tokens - 1; i >= 0; --i) {
            if (row[i] >= 0) {
                last = i;
                break;
            }
        }
        occupied[static_cast<std::size_t>(m)] = (last < 0) ? 1 : static_cast<int>(last / T) + 1;
    }
    return occupied;
}

// A log-prob pass that keeps its boundaries also saves each row's chunk state per stage (host copies), and
// the train step's backward restores it instead of re-running the stage over the row's earlier windows (the
// KV sweep). SUROGATE_DISPATCH_KV_SWEEP=1 always sweeps (bisection escape).
bool dpp_kv_sweep_forced() {
    static const bool forced = std::getenv("SUROGATE_DISPATCH_KV_SWEEP") != nullptr;
    return forced;
}

// One task per GPU runs every unit of all the stages it holds (stage s on GPU s % gpus). Each turn takes, among its
// stages whose input for their next unit is ready, the one furthest behind (ties: the one further along the flow).
// With more stages than GPUs (virtual stages), a unit that reaches a GPU's later stage is then not held behind its
// earlier stage's remaining units, which shortens the pipeline's fill and drain. Every stage still runs the units of
// `order` in that order, so the arithmetic is the same as one task per stage.
template <class Ready, class Run>
void dpp_run_stages_interleaved(const std::vector<int>& mine, const std::vector<int>& order, bool forward,
                                Ready ready, Run run) {
    std::vector<std::size_t> cur(mine.size(), 0);
    for (;;) {
        int pick = -1;
        bool left = false;
        for (std::size_t i = 0; i < mine.size(); ++i) {
            if (cur[i] >= order.size()) continue;
            left = true;
            if (!ready(mine[i], order[cur[i]])) continue;
            const auto p = static_cast<std::size_t>(pick);
            if (pick < 0 || cur[i] < cur[p] ||
                (cur[i] == cur[p] && (forward ? mine[i] > mine[p] : mine[i] < mine[p]))) {
                pick = static_cast<int>(i);
            }
        }
        if (!left) return;
        if (pick < 0) {
            std::this_thread::yield();
            continue;
        }
        const auto p = static_cast<std::size_t>(pick);
        run(mine[p], cur[p]);
        ++cur[p];
    }
}

// The name under which the stage above a boundary leaves the COMPLETE gradient of a boundary tensor. When the
// tensor is read by several ops above the boundary (Qwen4's wide residual layer{L}.res_out), its gradient arrives
// in parts (d_<name>, d_<name>_from_N) summed by add_grad ops (d_<name>_accum_N); the complete one is the part the
// first op below the boundary reads. A single-consumer boundary keeps its plain d_<name>.
std::string dpp_boundary_grad_name(const dsl::GraphExecutor* ge, const std::string& base) {
    const auto* bwd = ge ? ge->compiled_backward() : nullptr;
    if (!bwd) return base;
    auto is_part = [&](const std::string& n) { return n == base || n.rfind(base + "_", 0) == 0; };
    for (const auto& op : bwd->ops) {
        std::string read;
        bool writes_part = false;
        for (const auto& r : op.inputs)
            if (is_part(r.name)) read = r.name;
        for (const auto& r : op.outputs)
            writes_part = writes_part || is_part(r.name);
        if (!read.empty() && !writes_part) return read;
    }
    return base;
}

// Stage one window into a GPU's input buffers: B rows of T tokens from `inputs` (and `targets`
// when given), rows row_tokens apart, and their position ids: from `positions` (the same layout as
// `inputs`) when given, where a reset starts a packed document; otherwise pos0 .. pos0 + T - 1.
template <class Ctx>
void dpp_stage_window(Ctx& ctx,
                      const std::int32_t* inputs,
                      const std::int32_t* targets,
                      const std::int32_t* positions,
                      int B,
                      int T,
                      long row_tokens,
                      long pos0) {
    auto* ib = ctx.Model->get_input_buffer().template get<std::int32_t>();
    for (int b = 0; b < B; ++b)
        std::memcpy(ib + static_cast<std::size_t>(b) * T,
                    inputs + static_cast<std::size_t>(b) * row_tokens,
                    static_cast<std::size_t>(T) * sizeof(std::int32_t));
    if (targets != nullptr) {
        auto* tb = ctx.Model->get_target_buffer().template get<std::int32_t>();
        for (int b = 0; b < B; ++b)
            std::memcpy(tb + static_cast<std::size_t>(b) * T,
                        targets + static_cast<std::size_t>(b) * row_tokens,
                        static_cast<std::size_t>(T) * sizeof(std::int32_t));
    }
    // Routing freeze (finite-difference checks): key this window's MoE records by its tokens and first position.
    if (auto* frs = dynamic_cast<dsl::DslRunState*>(&ctx.Model->get_run_state());
        frs && frs->routing_freeze_mode() != 0) {
        std::uint64_t h = 1469598103934665603ULL ^ static_cast<std::uint64_t>(pos0);
        for (int b = 0; b < B; ++b) {
            const std::int32_t* row = inputs + static_cast<std::size_t>(b) * row_tokens;
            for (int t = 0; t < T; ++t) {
                h ^= static_cast<std::uint32_t>(row[t]);
                h *= 1099511628211ULL;
            }
        }
        frs->set_routing_freeze_key(h);
    }
    Tensor pos = ctx.Model->get_position_ids_buffer();
    auto* pb = pos.template get<std::int32_t>();
    const int planes = (pos.Rank == 3) ? static_cast<int>(pos.Sizes[0]) : 1;
    for (int p = 0; p < planes; ++p)
        for (int b = 0; b < B; ++b) {
            std::int32_t* row = pb + static_cast<std::size_t>(p * B + b) * T;
            if (positions != nullptr) {
                std::memcpy(row,
                            positions + static_cast<std::size_t>(b) * row_tokens,
                            static_cast<std::size_t>(T) * sizeof(std::int32_t));
                continue;
            }
            for (int t = 0; t < T; ++t)
                row[t] = static_cast<std::int32_t>(pos0 + t);
        }
}

// Point the GPU's executor at window c of C (no-op when not chunked). kv_sweep: a forward that only
// rebuilds the chunk state for a later backward (its loss ops are skipped).
template <class Ctx>
void dpp_set_chunk(Ctx& ctx, int c, int C, int T, bool kv_sweep) {
    if (C <= 1) return;
    Tensor pos = ctx.Model->get_position_ids_buffer();
    auto meta = chunk_pack_meta_from_positions(pos.template get<std::int32_t>(), T, static_cast<long>(c) * T);
    meta.kv_sweep = kv_sweep;
    ctx.Model->set_sequence_chunk(c, C, &meta);
}

}  // namespace

std::vector<float> MultiGPUPyTrainer::dispatch_pp_forward_logprobs_multigpu(const std::int32_t* inputs,
                                                                           const std::int32_t* targets,
                                                                           const std::vector<int>& los,
                                                                           const std::vector<int>& his,
                                                                           int num_microbatches,
                                                                           bool keep_boundaries,
                                                                           bool base_model,
                                                                           const std::int32_t* position_ids) {
    DppDpErrorGuard dp_guard(*this);  // cross-pipeline data parallelism: an error here must not leave peers waiting
    if (los.size() != his.size() || los.empty()) {
        throw std::runtime_error("dispatch_pp_forward_logprobs_multigpu: bad stage ranges");
    }
    check_lora_stage_plan(los, his, "dispatch_pp_forward_logprobs_multigpu");
    if (base_model && keep_boundaries) {
        throw std::runtime_error("dispatch_pp_forward_logprobs_multigpu: a base-model pass keeps no boundaries "
                                 "(the train step runs the policy)");
    }
    DppPhaseTimer timer;
    const int ngpu = static_cast<int>(mContexts.size());
    const int num_stages = static_cast<int>(los.size());
    const int M = std::max(1, num_microbatches);
    // Chunked sequences: each row is C windows of the graph's T tokens, run through every stage in
    // order (unit u = m * C + c), the chunk state carried on the stage's GPU between windows.
    const int C = std::max(1, mOptions.SequenceChunks);
    // Several micro-batches (and chunks) per call while replay rows cover one micro-batch.
    check_routing_replay("dispatch_pp_forward_logprobs_multigpu", /*supported=*/false);
    if (C > 1 && B != 1) {
        throw std::runtime_error("dispatch_pp_forward_logprobs_multigpu: sequence_chunks > 1 needs batch size 1");
    }
    const long row_tokens = static_cast<long>(T) * C;
    const long mb_stride = static_cast<long>(B) * row_tokens;
    dpp_check_packed_documents("dispatch_pp_forward_logprobs_multigpu", position_ids, targets, M * B, row_tokens, C);
    const std::vector<int> occupied = dpp_occupied_chunks(targets, M, row_tokens, T, C);
    const std::vector<int>* occ = &occupied;

    using Boundary = dsl::StageBoundary;

    // Same stage pipeline as the fused training step, with one difference: it runs
    // through the LAST stage too. The training step deliberately stops at N-2 (the
    // backward recomputes the final stage), but GRPO needs the logprobs the loss
    // ops produce *before* it can form its per-token gradients.
    // base_model: the same pass without the LoRA delta (the base model's log-probs, e.g. a KL
    // anchor's reference). It leaves a policy pass's kept boundaries and chunk states alone.
    // No-grad scoring (opt-in: SUROGATE_LOGPROB_NO_GRAD=1, set by the IR builder for Qwen4 graphs; otherwise the
    // training forward with its saves, as before): nothing reads this pass's saves -- the train step's backward
    // re-forwards each stage -- so the stages keep none, and the loss stage scores through the lm-head op's
    // log-prob mode.
    static const bool no_grad = [] {
        const char* e = std::getenv("SUROGATE_LOGPROB_NO_GRAD");
        return e && e[0] == '1';
    }();
    // Restores the scoring flags set below if the pass throws; the normal path restores them in its cleanup.
    struct ScoringFlagsGuard {
        MultiGPUPyTrainer* trainer;
        bool base_model;
        bool active = true;
        ~ScoringFlagsGuard() {
            if (!active) return;
            try {
                trainer->run_work([base = base_model](sThreadContext& ctx) {
                    if (auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) {
                        if (base) m->set_dispatch_pp_lora_forward(true);
                        m->set_dispatch_pp_no_grad(false);
                    }
                });
            } catch (...) {
                // A crashed worker leaves the trainer defunct; the pass's own error is the one to surface.
            }
        }
    } scoring_flags_guard{this, base_model};
    run_work([base_model](sThreadContext& ctx) {
        if (auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) {
            if (auto* ge = m->graph_executor()) {
                ge->dispatch_reset_stack();
                if (!base_model) ge->invalidate_sequence_chunk_snapshots();
            }
            if (base_model) m->set_dispatch_pp_lora_forward(false);
            m->set_dispatch_pp_no_grad(no_grad);
        }
    });
    timer.mark("reset");
    const bool keep_chunk_state = keep_boundaries && C > 1 && !dpp_kv_sweep_forced();

    std::vector<float> logprobs(static_cast<std::size_t>(M) * static_cast<std::size_t>(mb_stride), 0.0f);
    mLastArgmax.assign(logprobs.size(), -1);
    std::int32_t* am_out = mLastArgmax.data();
    const int units = M * C;
    std::vector<std::vector<Boundary>> fwd_out(static_cast<std::size_t>(num_stages),
                                               std::vector<Boundary>(static_cast<std::size_t>(units)));
    const int nflags = std::max(1, num_stages * units);
    std::unique_ptr<std::atomic<int>[]> ready(new std::atomic<int>[nflags]);
    for (int i = 0; i < nflags; ++i)
        ready[i].store(0, std::memory_order_relaxed);
    std::atomic<int>* readyp = ready.get();

    // Units in the order every stage runs them: rows in turn, each row's windows first to last.
    std::vector<int> fwd_order;
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < occupied[static_cast<std::size_t>(m)]; ++c)
            fwd_order.push_back(m * C + c);
    for (int g = 0; g < std::min(ngpu, num_stages); ++g) {
        std::vector<int> mine;
        for (int s = g; s < num_stages; s += ngpu)
            mine.push_back(s);
        float* lp_out = logprobs.data();
        std::vector<std::vector<Boundary>>* fwd_outp = &fwd_out;
        const std::vector<int>* orderp = &fwd_order;
        dispatch_async(
            [this, inputs, targets, position_ids, mb_stride, row_tokens, C, units, occ, num_stages, mine, orderp,
             fwd_outp, &los, &his, readyp, lp_out, am_out, keep_chunk_state](sThreadContext& ctx) {
                // Idle again when the work item ends, also when it throws (no stale phase in a later stall dump).
                const ::surogate::WorkerPhaseIdleGuard idle_on_exit{ctx.Communicator->local_rank()};
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("dispatch_pp_forward_logprobs_multigpu: DSL model required");
                auto* ge = model->graph_executor();
                auto ready = [&](int s, int u) {
                    return s == 0 || readyp[(s - 1) * units + u].load(std::memory_order_acquire) != 0;
                };
                auto run = [&](int s, std::size_t k) {
                    const int lo = los[static_cast<std::size_t>(s)];
                    const int hi = his[static_cast<std::size_t>(s)];
                    const bool is_loss = (s == num_stages - 1);
                    std::vector<Boundary>* my_out = &(*fwd_outp)[static_cast<std::size_t>(s)];
                    std::vector<Boundary>* up_out = (s > 0) ? &(*fwd_outp)[static_cast<std::size_t>(s - 1)] : nullptr;
                    const auto [rn, xn] = model->stage_boundary_names(hi);
                    const int u = (*orderp)[k];
                    const int m = u / C;
                    const int c = u % C;
                    ::surogate::set_worker_phase(ctx.Communicator->local_rank(), ::surogate::WorkerPhase::LogprobUnit, s, u, c);
                    {
                        const std::size_t window =
                            static_cast<std::size_t>(m) * mb_stride + static_cast<std::size_t>(c) * T;
                        Boundary inj;
                        if (up_out) inj = (*up_out)[static_cast<std::size_t>(u)];  // shares the kept bytes
                        // The loss stage needs targets in the model's target buffer for
                        // cross_entropy_forward to write the per-token losses.
                        dpp_stage_window(ctx, inputs + window, is_loss ? targets + window : nullptr,
                                         position_ids ? position_ids + window : nullptr, B, T, row_tokens,
                                         static_cast<long>(c) * T);
                        dpp_set_chunk(ctx, c, C, T, /*kv_sweep=*/false);
                        if (is_loss) {
                            auto lp = model->dispatch_pp_forward_loss_stage(ctx.Model->get_input_buffer(),
                                                                           ctx.Model->get_target_buffer(),
                                                                           ctx.Model->get_position_ids_buffer(),
                                                                           *ctx.Communicator,
                                                                           lo,
                                                                           hi,
                                                                           std::move(inj));
                            std::copy(lp.begin(),
                                      lp.begin() + std::min<std::size_t>(lp.size(), static_cast<std::size_t>(B) * T),
                                      lp_out + window);
                            if (model->dispatch_pp_no_grad()) {
                                const auto& am = model->last_argmax();
                                std::copy(am.begin(),
                                          am.begin() + std::min<std::size_t>(am.size(), static_cast<std::size_t>(B) * T),
                                          am_out + window);
                            }
                        } else {
                            model->dispatch_pp_forward_stage(ctx.Model->get_input_buffer(),
                                                             ctx.Model->get_position_ids_buffer(),
                                                             *ctx.Communicator,
                                                             lo,
                                                             hi,
                                                             std::move(inj),
                                                             /*preserve_output=*/true);
                            Boundary o;
                            o.emplace_back(rn, ge->read_named_bytes(rn));
                            o.emplace_back(xn, ge->read_named_bytes(xn));
                            (*my_out)[static_cast<std::size_t>(u)] = std::move(o);
                        }
                        ge->restore_stage_base();
                        // Nothing reads this pass's saves (the train step's backward re-forwards the
                        // stage), so the GPU's next stage reuses them instead of adding its own.
                        ge->retire_saved_layers(lo, hi, "logprob_fwd", s);
                        readyp[s * units + u].store(1, std::memory_order_release);
                        // One stage-unit done: progress for the lost-wakeup watchdog (a whole pass is one work item per GPU and
                        // can run far longer than its 45 s window; without this tick it pokes busy workers on every long pass).
                        ::surogate::tick_watchdog_heartbeat();
                        // Waiting for the next unit's input is not a phase (the long-phase watchdog ignores idle workers).
                        ::surogate::set_worker_phase(ctx.Communicator->local_rank(), ::surogate::WorkerPhase::Idle);
                    }
                    const int chunks = (*occ)[static_cast<std::size_t>(m)];
                    if (keep_chunk_state && chunks > 1 && c == chunks - 1) {
                        ::surogate::set_worker_phase(ctx.Communicator->local_rank(), ::surogate::WorkerPhase::SnapshotSave, s,
                                                     u, c);
                        ge->save_sequence_chunk_state(lo, hi, m, chunks);
                        ::surogate::set_worker_phase(ctx.Communicator->local_rank(), ::surogate::WorkerPhase::Idle);
                    }
                };
                dpp_run_stages_interleaved(mine, *orderp, /*forward=*/true, ready, run);
                if (C > 1) ctx.Model->set_sequence_chunk(-1, 0);
            },
            g);
    }
    for (int g = 0; g < ngpu; ++g)
        wait_gpu(g);
    timer.mark("pipeline");

    // Leave the executor clean. Intermediate stages ran with set_preserve_layer(hi)
    // and skip_finalize, which is per-step dispatch state; the fused training step
    // clears it on entry, but a caller may follow this with a NON-dispatch call
    // (e.g. forward_for_grpo, export) and would otherwise hit an async launch
    // failure from the stale preserved stage.
    run_work([base_model](sThreadContext& ctx) {
        if (auto* m = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) {
            if (auto* ge = m->graph_executor()) {
                ge->set_preserve_layer(-1);
                ge->dispatch_reset_stack();
            }
            if (base_model) m->set_dispatch_pp_lora_forward(true);
            m->set_dispatch_pp_no_grad(false);
        }
    });
    scoring_flags_guard.active = false;
    // The boundaries are exactly the stage inputs the training step's forward would
    // recompute (same rows, same weights), so a GRPO step can hand them over.
    if (keep_boundaries) {
        mDppKeptBoundaries = std::move(fwd_out);
        mDppKeptKey = dpp_rows_key(inputs,
                                   static_cast<std::size_t>(M) * static_cast<std::size_t>(mb_stride),
                                   los,
                                   his,
                                   M,
                                   mDppWeightVersion,
                                   position_ids);
    } else if (!base_model) {
        mDppKeptBoundaries.clear();
    }
    timer.mark("cleanup");
    timer.print(base_model ? "base_logprob_pass" : "logprob_pass");
    return logprobs;
}

float MultiGPUPyTrainer::dispatch_pp_train_step_multigpu(const std::int32_t* inputs,
                                                         const std::int32_t* targets,
                                                         const std::vector<int>& los,
                                                         const std::vector<int>& his,
                                                         const optimizers::OptimizerConfig& opt_config,
                                                         int step_idx,
                                                         bool stale,
                                                         int num_microbatches,
                                                         const float* custom_dloss,
                                                         bool reuse_forward,
                                                         bool zero_grads,
                                                         bool apply_update,
                                                         const std::int32_t* position_ids) {
    DppDpErrorGuard dp_guard(*this);  // cross-pipeline data parallelism: an error here must not leave peers waiting
    if (!custom_dloss) refuse_value_head("dispatch_pp_train_step_multigpu");
    if (stale && mValueHeadOn) {
        // The LoRA update would lag one step behind the head's, which take_value_head_grad hands out right away.
        throw std::invalid_argument("dispatch_pp_train_step_multigpu: stale (one-step-lagged) updates are refused in "
                                    "value-head mode");
    }
    if (los.size() != his.size() || los.empty()) {
        throw std::runtime_error("dispatch_pp_train_step_multigpu: bad stage ranges");
    }
    check_lora_stage_plan(los, his, "dispatch_pp_train_step_multigpu");
    // Custom per-token gradients come normalized by the caller (GRPO's loss_scale); only the
    // built-in CE sums are divided by the valid tokens.
    const bool token_scale = custom_dloss == nullptr;
    // An optimizer step over several calls: the first zeroes the gradients, every call adds its rows' gradients on
    // the stages' GPUs, the last applies them once. In between the weights must not change, and every call must run
    // the same stages (a stage's gradients stay on its GPU) with the same normalization.
    if (zero_grads) {
        mDppAccumOpen = false;
        mDppAccumValidTokens = 0;
        mDppAccumLossSum = 0.0;
    } else {
        if (!mDppAccumOpen) {
            throw std::runtime_error("dispatch_pp_train_step_multigpu: zero_grads=false continues an optimizer step, "
                                     "but no earlier call left one open (apply_update=false)");
        }
        if (los != mDppAccumLos || his != mDppAccumHis || token_scale != mDppAccumTokenScale ||
            mDppWeightVersion != mDppAccumWeightVersion) {
            throw std::runtime_error("dispatch_pp_train_step_multigpu: the calls of one optimizer step need the same "
                                     "stages, the same loss kind (custom_dloss or not) and unchanged weights");
        }
    }
    if (stale && !(zero_grads && apply_update)) {
        throw std::runtime_error("dispatch_pp_train_step_multigpu: one-step-stale updates take one call per step");
    }
    if (stale && dispatch_pp_dp_active()) {
        throw std::runtime_error("dispatch_pp_train_step_multigpu: one-step-stale updates are not available under "
                                 "cross-pipeline data parallelism");
    }
    const int ngpu = static_cast<int>(mContexts.size());
    const int num_stages = static_cast<int>(los.size());
    const int M = std::max(1, num_microbatches);
    // Chunked sequences (see dispatch_pp_forward_logprobs_multigpu): units u = m * C + c.
    const int C = std::max(1, mOptions.SequenceChunks);
    // Several micro-batches (and chunks) per call while replay rows cover one micro-batch.
    check_routing_replay("dispatch_pp_train_step_multigpu", /*supported=*/false);
    if (C > 1 && B != 1) {
        throw std::runtime_error("dispatch_pp_train_step_multigpu: sequence_chunks > 1 needs batch size 1");
    }
    const long row_tokens = static_cast<long>(T) * C;
    const long mb_stride = static_cast<long>(B) * row_tokens;  // tokens per microbatch
    dpp_check_packed_documents("dispatch_pp_train_step_multigpu", position_ids, targets, M * B, row_tokens, C);
    const int units = M * C;
    const std::vector<int> occupied = dpp_occupied_chunks(targets, M, row_tokens, T, C);
    const std::vector<int>* occ = &occupied;
    float loss = 0.0f;
    DppPhaseTimer timer;

    using Boundary = dsl::StageBoundary;

    // 0. Reset each GPU's compute stack to its clean per-step base. The dispatch
    //    sub-range forwards/backwards run with skip_finalize (so boundary tensors and
    //    saves survive the cross-GPU reads), which leaves residue on the bump-allocated
    //    stack; without this reset it accumulates step over step and overflows.
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (model && model->graph_executor()) model->graph_executor()->dispatch_reset_stack();
        },
        -1);
    timer.mark("reset");

    // 1. Forward-dispatch stages in order with cross-GPU boundary handoff. Capture
    //    each stage's INPUT boundary (block lo-1's residual) so the backward pass can
    //    re-forward just that one stage instead of the whole model -- this bounds
    //    resident activations to a single stage. Only stages [0..N-2] need to run:
    //    each produces the input boundary for the next stage. The last stage's output
    //    is consumed by nothing here (its loss is recomputed in the backward pass), so
    //    running it would just leak resident state. After reading a stage's boundary,
    //    restore the stage base so the preserved activations are reclaimed and the
    //    (reused) GPU starts the next step clean -- otherwise saves accumulate on the
    //    compute stack step over step and eventually overflow it.
    // Forward STAGE-LEVEL PIPELINE: each forward stage [0..N-2] is dispatched to GPU s%N
    // and runs ALL M microbatches there with the stage's weights held RESIDENT (gathered
    // once via the enlarged prefetch, reused for every microbatch) -> the stage streams
    // once per step. Stages run concurrently across GPUs, pipelined by per-(stage,
    // microbatch) ready flags: stage s microbatch m waits for stage s-1 microbatch m's
    // boundary. dispatch_async's is_idle backpressure bounds the in-flight depth to N
    // stages. stage_inputs[s][m] (input to stage s, microbatch m) is captured for the
    // backward; the last stage's forward is recomputed in the backward pass.
    std::vector<std::vector<Boundary>> stage_inputs(static_cast<std::size_t>(num_stages),
                                                    std::vector<Boundary>(static_cast<std::size_t>(units)));
    // A log-prob pass over these rows with these weights already produced every stage's
    // input (keep_boundaries): take them instead of running the same forward again.
    // Stage 0 starts from the embeddings, so its input boundary stays empty.
    bool reused = false;
    if (reuse_forward) {
        reused = mDppKeptBoundaries.size() == static_cast<std::size_t>(num_stages) &&
                 mDppKeptKey == dpp_rows_key(inputs,
                                             static_cast<std::size_t>(M) * static_cast<std::size_t>(mb_stride),
                                             los,
                                             his,
                                             M,
                                             mDppWeightVersion,
                                             position_ids);
        if (reused) {
            for (int s = 1; s < num_stages; ++s)
                for (int u = 0; u < units; ++u)
                    stage_inputs[static_cast<std::size_t>(s)][static_cast<std::size_t>(u)] =
                        std::move(mDppKeptBoundaries[static_cast<std::size_t>(s - 1)][static_cast<std::size_t>(u)]);
        } else {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                             "[dispatch_pp] reuse_forward: no kept boundaries for these rows/weights; "
                             "running the forward (reported once)\n");
            }
        }
    }
    mDppKeptBoundaries.clear();
    if (!reused) {
        const int last_fwd = num_stages - 2;
        std::vector<std::vector<Boundary>> fwd_out(static_cast<std::size_t>(num_stages),
                                                   std::vector<Boundary>(static_cast<std::size_t>(units)));
        const int nflags = std::max(1, num_stages * units);
        std::unique_ptr<std::atomic<int>[]> ready(new std::atomic<int>[nflags]);
        for (int i = 0; i < nflags; ++i)
            ready[i].store(0, std::memory_order_relaxed);
        std::atomic<int>* readyp = ready.get();
        for (int s = 0; s <= last_fwd; ++s) {
            const int lo = los[static_cast<std::size_t>(s)];
            const int hi = his[static_cast<std::size_t>(s)];
            std::vector<Boundary>* my_out = &fwd_out[static_cast<std::size_t>(s)];
            std::vector<Boundary>* up_out = (s > 0) ? &fwd_out[static_cast<std::size_t>(s - 1)] : nullptr;
            std::vector<Boundary>* sin = &stage_inputs[static_cast<std::size_t>(s)];
            dispatch_async(
                [this, inputs, position_ids, mb_stride, row_tokens, M, C, units, occ, s, lo, hi, my_out, up_out, sin,
                 readyp](sThreadContext& ctx) {
                    // Idle again when the work item ends, also when it throws (no stale phase in a later stall dump).
                    const ::surogate::WorkerPhaseIdleGuard idle_on_exit{ctx.Communicator->local_rank()};
                    auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                    if (!model) throw std::runtime_error("dispatch_pp_train_step_multigpu: DSL model required");
                    auto* ge = model->graph_executor();
                    const auto [rn, xn] = model->stage_boundary_names(hi);
                    for (int m = 0; m < M; ++m) {
                        for (int c = 0; c < (*occ)[static_cast<std::size_t>(m)]; ++c) {
                            const int u = m * C + c;
                            Boundary inj;
                            if (up_out) {
                                while (readyp[(s - 1) * units + u].load(std::memory_order_acquire) == 0)
                                    std::this_thread::yield();
                                inj = (*up_out)[static_cast<std::size_t>(u)];
                            }
                            ::surogate::set_worker_phase(ctx.Communicator->local_rank(), ::surogate::WorkerPhase::ForwardUnit, s,
                                                         u, c);
                            (*sin)[static_cast<std::size_t>(u)] = inj;
                            const std::size_t window =
                                static_cast<std::size_t>(m) * mb_stride + static_cast<std::size_t>(c) * T;
                            dpp_stage_window(ctx,
                                             inputs + window,
                                             nullptr,
                                             position_ids ? position_ids + window : nullptr,
                                             B,
                                             T,
                                             row_tokens,
                                             static_cast<long>(c) * T);
                            dpp_set_chunk(ctx, c, C, T, /*kv_sweep=*/false);
                            model->dispatch_pp_forward_stage(ctx.Model->get_input_buffer(),
                                                             ctx.Model->get_position_ids_buffer(),
                                                             *ctx.Communicator,
                                                             lo,
                                                             hi,
                                                             std::move(inj),
                                                             /*preserve_output=*/true);
                            Boundary o;
                            o.emplace_back(rn, ge->read_named_bytes(rn));
                            o.emplace_back(xn, ge->read_named_bytes(xn));
                            ge->restore_stage_base();  // reclaim this microbatch's preserved activations
                            // The saves too: dispatch_pp_backward_stage re-forwards this stage.
                            ge->retire_saved_layers(lo, hi, "fwd", s);
                            (*my_out)[static_cast<std::size_t>(u)] = std::move(o);
                            readyp[s * units + u].store(1, std::memory_order_release);
                            // One stage-unit done: progress for the lost-wakeup watchdog (a whole pass is one work item per GPU and
                            // can run far longer than its 45 s window; without this tick it pokes busy workers on every long pass).
                            ::surogate::tick_watchdog_heartbeat();
                            // Waiting for the next unit's input is not a phase (the long-phase watchdog ignores idle workers).
                            ::surogate::set_worker_phase(ctx.Communicator->local_rank(), ::surogate::WorkerPhase::Idle);
                        }
                    }
                    if (C > 1) ctx.Model->set_sequence_chunk(-1, 0);
                },
                s % ngpu);
        }
        for (int g = 0; g < ngpu; ++g)
            wait_gpu(g);
        if (last_fwd >= 0) {
            for (int u = 0; u < units; ++u)
                stage_inputs[static_cast<std::size_t>(num_stages - 1)][static_cast<std::size_t>(u)] =
                    std::move(fwd_out[static_cast<std::size_t>(last_fwd)][static_cast<std::size_t>(u)]);
        }
    }
    timer.mark(reused ? "forward_reused" : "forward");

    // 2. Backward WAVEFRONT (mirror of the forward). Grads are pre-zeroed on every GPU,
    //    then each backward_stage accumulates (micro_step=1, no per-task zero) -- the
    //    diagonal hits a stage's microbatches out of m-order, so order-independent
    //    accumulation is required. In diagonal wave w, microbatch m runs backward step
    //    t=w-m -> stage s=num_stages-1-t on GPU s%N; the grad boundary d_blocks[lo-1].*
    //    is handed down per microbatch. After the wavefront, each stage's accumulated
    //    grads are collected once from its GPU. A later call of the same optimizer step
    //    (zero_grads=false) adds onto what the earlier calls left there.
    if (zero_grads) {
        run_work(
            [&](sThreadContext& ctx) {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (model) model->dispatch_pp_zero_grads();
            },
            -1);
    }
    timer.mark("zero_grads");

    std::vector<double> loss_per_mb(static_cast<std::size_t>(M), 0.0);
    // Valid (non-pad) tokens per microbatch, counted by the loss stage on its GPU. Summed
    // after the wavefront and published to the optimizer GPU for valid-token grad-norm scaling.
    std::vector<int> valid_per_mb(static_cast<std::size_t>(M), 0);
    {
        // grad_out[s][m] = stage s's grad-input boundary (d_blocks[lo-1].*) for microbatch
        // m, consumed by stage s-1. Each backward stage runs on GPU s%N, all M microbatches
        // resident (grads accumulated, micro_step=1 since pre-zeroed). Pipelined: stage s
        // microbatch m waits for stage s+1 microbatch m's grad boundary.
        std::vector<std::vector<Boundary>> grad_out(static_cast<std::size_t>(num_stages),
                                                    std::vector<Boundary>(static_cast<std::size_t>(units)));
        const int nflags = std::max(1, num_stages * units);
        std::unique_ptr<std::atomic<int>[]> ready(new std::atomic<int>[nflags]);
        for (int i = 0; i < nflags; ++i)
            ready[i].store(0, std::memory_order_relaxed);
        std::atomic<int>* readyp = ready.get();
        std::vector<double>* lpm = &loss_per_mb;
        std::vector<int>* vtpm = &valid_per_mb;
        // Units in the order every stage runs them: rows in turn, each row's windows last to first (the order the
        // dK/dV and GDN/conv state-gradient carries need).
        std::vector<int> bwd_order;
        for (int m = 0; m < M; ++m)
            for (int c = occupied[static_cast<std::size_t>(m)] - 1; c >= 0; --c)
                bwd_order.push_back(m * C + c);
        for (int g = 0; g < std::min(ngpu, num_stages); ++g) {
            std::vector<int> mine;
            for (int s = g; s < num_stages; s += ngpu)
                mine.push_back(s);
            std::vector<std::vector<Boundary>>* grad_outp = &grad_out;
            std::vector<std::vector<Boundary>>* stage_inputsp = &stage_inputs;
            const std::vector<int>* orderp = &bwd_order;
            dispatch_async(
                [this, inputs, targets, position_ids, custom_dloss, mb_stride, row_tokens, M, C, units, occ, num_stages,
                 mine, orderp, grad_outp, stage_inputsp, &los, &his, readyp, lpm, vtpm, reused](sThreadContext& ctx) {
                    // Idle again when the work item ends, also when it throws (no stale phase in a later stall dump).
                    const ::surogate::WorkerPhaseIdleGuard idle_on_exit{ctx.Communicator->local_rank()};
                    auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                    if (!model) throw std::runtime_error("dispatch_pp_train_step_multigpu: DSL model required");
                    auto* ge = model->graph_executor();
                    auto ready = [&](int s, int u) {
                        return s == num_stages - 1 || readyp[(s + 1) * units + u].load(std::memory_order_acquire) != 0;
                    };
                    auto run = [&](int s, std::size_t k) {
                        const int lo = los[static_cast<std::size_t>(s)];
                        const int hi = his[static_cast<std::size_t>(s)];
                        const bool is_loss = (s == num_stages - 1);
                        std::vector<Boundary>* my_g = &(*grad_outp)[static_cast<std::size_t>(s)];
                        std::vector<Boundary>* up_g =
                            (s < num_stages - 1) ? &(*grad_outp)[static_cast<std::size_t>(s + 1)] : nullptr;
                        std::vector<Boundary>* sin = &(*stage_inputsp)[static_cast<std::size_t>(s)];
                        const auto [res_fwd, x_fwd] = model->stage_boundary_names(lo - 1);
                        const std::string rn = dpp_boundary_grad_name(ge, "d_" + res_fwd);
                        const std::string xn = dpp_boundary_grad_name(ge, "d_" + x_fwd);
                        const int u = (*orderp)[k];
                        const int m = u / C;
                        const int c = u % C;
                        const int chunks = (*occ)[static_cast<std::size_t>(m)];
                        const std::size_t row = static_cast<std::size_t>(m) * mb_stride;
                        const int worker = ctx.Communicator->local_rank();
                        ::surogate::set_worker_phase(worker, ::surogate::WorkerPhase::BackwardUnit, s, u, c);
                        // The sweep keeps no block output for a boundary read, so no stage base is captured; the
                        // stack is reset to the step base after each window instead (the chunk state lives
                        // outside the stack).
                        ge->set_preserve_layer(-1);
                        if (C > 1 && c == chunks - 1) {
                            // Chunked, first window of this row on this stage: its chunk state on this GPU was
                            // overwritten by the later rows of the forward. The log-prob pass whose stage inputs
                            // this step reuses saved it after the row's last window: restore that. Otherwise
                            // rebuild it for windows 0 .. chunks-2 (a forward of the stage's blocks only: no head,
                            // no loss). Only the stage's own layers: the GPU may be inside another stage's row.
                            ge->zero_sequence_chunk_dkv(lo, hi);
                            if (reused && chunks > 1)
                                ::surogate::set_worker_phase(worker, ::surogate::WorkerPhase::SnapshotRestore, s, u, c);
                            const bool restored =
                                reused && chunks > 1 && ge->restore_sequence_chunk_state(lo, hi, m, chunks);
                            for (int w = 0; !restored && w + 1 < chunks; ++w) {
                                const int uw = m * C + w;
                                ::surogate::set_worker_phase(worker, ::surogate::WorkerPhase::BackwardReforward, s, u, w);
                                // Shared bytes: the window's own backward needs them too.
                                Boundary finj = (*sin)[static_cast<std::size_t>(uw)];
                                const std::size_t sweep = row + static_cast<std::size_t>(w) * T;
                                dpp_stage_window(ctx, inputs + sweep, nullptr,
                                                 position_ids ? position_ids + sweep : nullptr, B, T, row_tokens,
                                                 static_cast<long>(w) * T);
                                dpp_set_chunk(ctx, w, C, T, /*kv_sweep=*/true);
                                model->dispatch_pp_forward_stage(ctx.Model->get_input_buffer(),
                                                                 ctx.Model->get_position_ids_buffer(),
                                                                 *ctx.Communicator,
                                                                 lo,
                                                                 hi,
                                                                 std::move(finj),
                                                                 /*preserve_output=*/false,
                                                                 /*include_head=*/false);
                                ge->dispatch_reset_stack();
                                ge->retire_saved_layers(lo, hi, "sweep", s);
                            }
                            ::surogate::set_worker_phase(worker, ::surogate::WorkerPhase::BackwardUnit, s, u, c);
                        }
                        const std::size_t window = row + static_cast<std::size_t>(c) * T;
                        Boundary ginj;
                        if (up_g) ginj = std::move((*up_g)[static_cast<std::size_t>(u)]);
                        Boundary finj = std::move((*sin)[static_cast<std::size_t>(u)]);
                        dpp_stage_window(ctx, inputs + window, targets + window,
                                         position_ids ? position_ids + window : nullptr, B, T, row_tokens,
                                         static_cast<long>(c) * T);
                        dpp_set_chunk(ctx, c, C, T, /*kv_sweep=*/false);
                        model->dispatch_pp_backward_stage(ctx.Model->get_input_buffer(),
                                                          ctx.Model->get_target_buffer(),
                                                          ctx.Model->get_position_ids_buffer(),
                                                          *ctx.Communicator,
                                                          lo,
                                                          hi,
                                                          is_loss,
                                                          std::move(finj),
                                                          std::move(ginj),
                                                          /*micro_step=*/1,  // pre-zeroed -> always accumulate
                                                          /*total_micro=*/M * C,
                                                          // This window's slice of the custom per-token
                                                          // gradients (GRPO/DPO); nullptr => built-in CE.
                                                          custom_dloss ? custom_dloss + window : nullptr);
                        if (is_loss) {
                            // Sum over the windows; per valid token at the end of the step.
                            const int valid = model->dispatch_pp_loss_valid_tokens();
                            (*lpm)[static_cast<std::size_t>(m)] +=
                                static_cast<double>(model->dispatch_pp_raw_loss()) * std::max(1, valid);
                            (*vtpm)[static_cast<std::size_t>(m)] += valid;
                        }
                        if (lo > 0) {
                            Boundary gb;
                            gb.emplace_back(rn, ge->read_named_bytes(rn));
                            gb.emplace_back(xn, ge->read_named_bytes(xn));
                            (*my_g)[static_cast<std::size_t>(u)] = std::move(gb);
                        }
                        // Reclaim this window's backward activations before the next. Grads persist in the grad
                        // store and the grad boundary is already read out above; without this the compute stack
                        // accumulates every window. restore_stage_base is a no-op here (the stage base is only
                        // checkpointed in the forward), so reset to the per-step base.
                        ge->dispatch_reset_stack();
                        // The stage's backward consumed its saves; the GPU's next unit reuses the buffers.
                        ge->retire_saved_layers(lo, hi, "bwd", s);
                        readyp[s * units + u].store(1, std::memory_order_release);
                        // One stage-unit done: progress for the lost-wakeup watchdog (a whole pass is one work item per GPU and
                        // can run far longer than its 45 s window; without this tick it pokes busy workers on every long pass).
                        ::surogate::tick_watchdog_heartbeat();
                        // Waiting for the next unit's input is not a phase (the long-phase watchdog ignores idle workers).
                        ::surogate::set_worker_phase(ctx.Communicator->local_rank(), ::surogate::WorkerPhase::Idle);
                    };
                    dpp_run_stages_interleaved(mine, *orderp, /*forward=*/false, ready, run);
                    if (C > 1) ctx.Model->set_sequence_chunk(-1, 0);
                },
                g);
        }
        for (int g = 0; g < ngpu; ++g)
            wait_gpu(g);
    }
    timer.mark("backward");
    double call_loss_sum = 0.0;
    {
        // Per valid token over the call, as the gradients are normalized, not a mean of the rows' means.
        double ls = 0.0;
        long valid = 0;
        for (int m = 0; m < M; ++m) {
            ls += loss_per_mb[static_cast<std::size_t>(m)];
            valid += valid_per_mb[static_cast<std::size_t>(m)];
        }
        loss = static_cast<float>(ls / static_cast<double>(std::max(1L, valid)));
        call_loss_sum = ls;
    }
    int step_valid_tokens = 0;
    for (int v : valid_per_mb)
        step_valid_tokens += v;
    if (!apply_update) {
        // Not the step's last call: the gradients stay accumulated on their stages' GPUs for the next call, and the
        // valid tokens carry over to the call that applies them. These rows' stage boundaries are released here.
        mDppAccumOpen = true;
        mDppAccumValidTokens += step_valid_tokens;
        mDppAccumLossSum += call_loss_sum;
        mDppAccumTokenScale = token_scale;
        mDppAccumLos = los;
        mDppAccumHis = his;
        mDppAccumWeightVersion = mDppWeightVersion;
        timer.print("train_step");
        return loss;
    }
    step_valid_tokens += static_cast<int>(mDppAccumValidTokens);
    {
        // The whole optimizer step: every call, and under cross-pipeline data parallelism every pipeline (the
        // gradients are normalized by the global valid-token count, as one pipeline over all the rows would).
        double step_loss_sum = mDppAccumLossSum + call_loss_sum;
        long step_valid = step_valid_tokens;
        if (dispatch_pp_dp_active()) {
            dpp_dp_step_totals_(step_loss_sum, step_valid, los, his, step_idx, token_scale, opt_config);
        }
        step_valid_tokens = static_cast<int>(step_valid);
        mDppLastStepLoss = static_cast<float>(step_loss_sum / static_cast<double>(std::max(1L, step_valid)));
    }
    mDppAccumOpen = false;
    mDppAccumValidTokens = 0;
    mDppAccumLossSum = 0.0;

    // Collect each stage's accumulated grads from its GPU (grads stay resident on the
    // stage's GPU until read here, after the whole backward wavefront). Stage-local LoRA
    // keeps them there: every GPU updates its own stages' adapters in place.
    const bool lora_stage_local = dispatch_pp_lora_stage_local();
    std::vector<std::pair<std::string, std::vector<std::byte>>> collected;
    for (int si = 0; si < num_stages && !lora_stage_local; ++si) {
        const int gpu = si % ngpu;
        const int lo = los[static_cast<std::size_t>(si)];
        const int hi = his[static_cast<std::size_t>(si)];
        const bool is_loss = (si == num_stages - 1);
        std::vector<std::pair<std::string, std::vector<std::byte>>> stage_grads;
        run_work(
            [&, lo, hi, is_loss](sThreadContext& ctx) {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (model)
                    stage_grads = model->dispatch_pp_read_block_grads(lo,
                                                                      hi,
                                                                      /*include_head=*/is_loss,
                                                                      /*include_embed=*/lo == 0);
            },
            gpu);
        for (auto& g : stage_grads)
            collected.push_back(std::move(g));
    }
    timer.mark("collect_grads");

    // 2. Optimizer + broadcast. In synchronous mode, apply this step's grads now.
    //    In one-step-stale mode, defer: apply the *previous* step's grads (so the
    //    weights this step just trained on are one update behind — the RoundPipe v1
    //    staleness), then stash this step's grads for the next call.
    if (stale && lora_stage_local) {
        throw std::runtime_error("dispatch-PP: one-step-stale updates need replicated LoRA; stage-local adapters "
                                 "apply their gradients in place (unset SUROGATE_DISPATCH_LORA_LOCAL)");
    }
    if (stale) {
        if (!mDispatchPpPendingGrads.empty()) {
            // The deferred grads belong to the previous step — scale by its valid-token count.
            dispatch_pp_apply_grads_(mDispatchPpPendingGrads,
                                     opt_config,
                                     ++mDispatchPpAppliedStep,
                                     mDispatchPpPendingValidTokens,
                                     mDispatchPpPendingTokenScale);
        }
        mDispatchPpPendingGrads = std::move(collected);
        mDispatchPpPendingValidTokens = step_valid_tokens;
        mDispatchPpPendingTokenScale = token_scale;
    } else {
        dispatch_pp_apply_grads_(collected, opt_config, step_idx + 1, step_valid_tokens, token_scale);
    }
    timer.mark("apply");
    timer.print("train_step");
    return loss;
}

void MultiGPUPyTrainer::dispatch_pp_flush_pending(const optimizers::OptimizerConfig& opt_config) {
    if (mDispatchPpPendingGrads.empty()) return;
    dispatch_pp_apply_grads_(mDispatchPpPendingGrads,
                             opt_config,
                             ++mDispatchPpAppliedStep,
                             mDispatchPpPendingValidTokens,
                             mDispatchPpPendingTokenScale);
    mDispatchPpPendingGrads.clear();
}

void MultiGPUPyTrainer::dispatch_pp_apply_grads_(
    const std::vector<std::pair<std::string, std::vector<std::byte>>>& collected,
    const optimizers::OptimizerConfig& opt_config,
    int opt_step_1based,
    int valid_tokens,
    bool token_scale) {
    DppPhaseTimer timer;
    if (dispatch_pp_dp_active() && dispatch_pp_lora_stage_local()) {
        // Cross-pipeline data parallelism: GPU g holds the same stages in every pipeline; sum its gradients there.
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<std::size_t> bytes{0};
        dpp_dp_run_([&](sThreadContext& ctx) { bytes += dpp_dp_sum_lora_grads_(ctx); }, -1);
        dpp_dp_run_(
            [&](sThreadContext& ctx) {
                dpp_dp_test_fault_after_sum_();
                dpp_dp_commit_(ctx);
            },
            0);
        mDppDpLastReduceS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        mDppDpLastBytes = bytes.load();
        timer.mark("dp_sum");
    }
    if (dispatch_pp_lora_stage_local()) {
        // Stage-local adapters: every GPU updates its own stages' adapters where their gradients are. The LoRA norm
        // is summed over the GPUs inside the step (calculate_lora_gradient_norm), so they all run it at once.
        std::vector<float> norms(mContexts.size(), 0.0f);
        run_work([&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_apply_grads_: DSL model required");
            model->set_dispatch_pp_valid_tokens(valid_tokens, token_scale);
            norms[static_cast<std::size_t>(ctx.Communicator->rank())] =
                model->dispatch_pp_apply_optimizer(*ctx.Communicator, opt_config, opt_step_1based);
        });
        mDispatchPpLastGradNorm = norms[0];
        timer.mark("optimizer");
        ++mDppWeightVersion;
        timer.print("apply");
        return;
    }
    // GPU 0 holds the master replica: write the collected grads into its store and
    // run the optimizer there.
    std::exception_ptr dp_error;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_apply_grads_: DSL model required");
            // The loss GPU counted valid tokens; publish the step total here so the optimizer
            // (on this master GPU) scales the grad norm per valid token, not per padded token.
            model->set_dispatch_pp_valid_tokens(valid_tokens, token_scale);
            model->dispatch_pp_write_grads(collected);
            if (dispatch_pp_dp_active()) {
                // Replicated adapters: this master GPU now holds every stage's gradients; sum them over the pipelines.
                // A failed exchange skips the update and surfaces on the host (the worker thread stays alive).
                try {
                    const auto t0 = std::chrono::steady_clock::now();
                    mDppDpLastBytes = dpp_dp_sum_lora_grads_(ctx);
                    mDppDpLastReduceS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    dpp_dp_test_fault_after_sum_();
                    dpp_dp_commit_(ctx);
                } catch (...) {
                    dp_error = std::current_exception();
                    return;
                }
            }
            mDispatchPpLastGradNorm =
                model->dispatch_pp_apply_optimizer(*ctx.Communicator, opt_config, opt_step_1based);
        },
        0);
    if (dp_error) {
        dispatch_pp_dp_abort();
        std::rethrow_exception(dp_error);
    }
    timer.mark("write_grads+optimizer");
    // Broadcast GPU 0's updated weights to every replica so the pool is consistent
    // for the next step's stages (which run on any GPU).
    std::vector<std::pair<std::string, std::vector<std::byte>>> master;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (model) master = model->dispatch_pp_read_weights();
        },
        0);
    timer.mark("read_weights");
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (model) model->dispatch_pp_write_weights(master);
        },
        -1);
    timer.mark("write_weights");
    ++mDppWeightVersion;
    if (dpp_timing_enabled()) {
        std::size_t bytes = 0;
        for (const auto& kv : collected)
            bytes += kv.second.size();
        std::fprintf(stderr, "[dpp-time] apply: %zu grad tensors, %.0f MiB of grads, %zu weight tensors\n",
                     collected.size(), static_cast<double>(bytes) / (1024.0 * 1024.0), master.size());
    }
    timer.print("apply");
}
#undef DISPATCH_PP_DBG_STAGE

void MultiGPUPyTrainer::check_lora_stage_plan(const std::vector<int>& los,
                                              const std::vector<int>& his,
                                              const char* caller) {
    const int ngpu = static_cast<int>(mContexts.size());
    // Stage residency (each GPU holds only its own stages' weights) needs the same GPU for a layer as stage-local
    // LoRA, also when no adapter is attached.
    const bool resident = dsl::dispatch_pp_stage_residency(ngpu);
    if ((!dispatch_pp_lora_stage_local() && !resident) || his.empty()) return;
    const std::vector<int> stage_of = dsl::dispatch_pp_layer_stages(his.back() + 1);
    if (stage_of.empty()) {
        throw std::runtime_error(fmt::format("{}: stage residency / stage-local LoRA need the stage plan "
                                             "(SUROGATE_DISPATCH_STAGE_PLAN or SUROGATE_DISPATCH_STAGE_BLOCKS)",
                                             caller));
    }
    const int num_stages = stage_of.back() + 1;
    if (resident && static_cast<int>(los.size()) != num_stages) {
        throw std::runtime_error(fmt::format("{}: {} stages requested, the plan the weights were placed with has {} "
                                             "(the embedding / lm-head sit on the GPUs of its first / last stage)",
                                             caller, los.size(), num_stages));
    }
    for (std::size_t si = 0; si < los.size(); ++si) {
        const int gpu = static_cast<int>(si) % ngpu;
        for (int L = los[si]; L <= his[si]; ++L) {
            const std::size_t l = static_cast<std::size_t>(L);
            const int owner = l < stage_of.size() ? stage_of[l] % ngpu : -1;
            if (owner != gpu) {
                throw std::runtime_error(fmt::format(
                    "{}: stage {} (layers {}-{}) runs on GPU {}, but stage-local LoRA put layer {}'s adapters on GPU {} "
                    "(SUROGATE_DISPATCH_STAGE_PLAN or SUROGATE_DISPATCH_STAGE_BLOCKS); plan the stages with it",
                    caller, si, los[si], his[si], gpu, L, owner));
            }
        }
    }
}

bool MultiGPUPyTrainer::dispatch_pp_lora_stage_local() {
    if (mDispatchPpLoraStageLocal < 0) {
        bool local = false;
        run_work(
            [&](sThreadContext& ctx) {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                local = model && model->lora_enabled() && model->lora_weights().stage_local();
            },
            0);
        mDispatchPpLoraStageLocal = local ? 1 : 0;
    }
    return mDispatchPpLoraStageLocal == 1;
}

std::vector<std::pair<long, long>> MultiGPUPyTrainer::set_routing_freeze(int mode) {
    std::vector<std::pair<long, long>> out(static_cast<std::size_t>(local_world_size()));
    for (int i = 0; i < local_world_size(); ++i) {
        run_work(
            [&, i](sThreadContext& ctx) {
                auto* rs = dynamic_cast<dsl::DslRunState*>(&ctx.Model->get_run_state());
                if (!rs) throw std::runtime_error("set_routing_freeze: needs the DSL runtime");
                CUDA_CHECK(cudaStreamSynchronize(rs->MainStream));
                out[static_cast<std::size_t>(i)] = {static_cast<long>(rs->routing_freeze_entries()),
                                                    rs->routing_freeze_misses()};
                rs->set_routing_freeze(mode);
            },
            i);
    }
    return out;
}

std::unordered_map<std::string, std::size_t> MultiGPUPyTrainer::memory_report(int gpu) {
    std::unordered_map<std::string, std::size_t> out;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("memory_report: DSL model required");
            for (auto& [k, v] : model->memory_report())
                out[k] = v;
        },
        gpu);
    return out;
}

std::unordered_map<std::string, std::size_t> MultiGPUPyTrainer::dispatch_pp_weight_residency() {
    std::unordered_map<std::string, std::size_t> out;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_weight_residency: DSL model required");
            auto* wm = model->weight_manager();
            if (!wm) {
                // No weight manager => weights are fully resident (not streamed);
                // there are no streaming slots to report.
                out["total_persistent_bytes"] = 0;
                out["gpu_prefetch_buffer_bytes"] = 0;
                out["prefetch_slot_count"] = 0;
                return;
            }
            out["total_persistent_bytes"] = wm->total_persistent_bytes();
            out["gpu_prefetch_buffer_bytes"] = wm->gpu_prefetch_buffer_bytes();
            out["prefetch_slot_count"] = static_cast<std::size_t>(wm->prefetch_slot_count());
        },
        0);
    return out;
}

std::vector<std::pair<std::string, Tensor>> MultiGPUPyTrainer::get_lora_gradients(int gpu_id) {
    std::vector<std::pair<std::string, Tensor>> result;
    run_work(
        [&result](sThreadContext& ctx) {
            // Helper to add LoRA layer gradients
            auto add_layer = [&](const std::string& module_prefix,
                                 const std::optional<modules::LoRALayerWeights<Tensor>>& layer) {
                if (!layer.has_value()) return;
                if (layer->A.Data) result.emplace_back(module_prefix + ".lora_A.weight", layer->A);
                if (layer->B.Data) result.emplace_back(module_prefix + ".lora_B.weight", layer->B);
            };
            auto add_grouped_layer = [&](const std::string& module_prefix,
                                         const std::optional<modules::LoRAGroupedLayerWeights<Tensor>>& layer) {
                if (!layer.has_value()) return;
                if (layer->A.Data) result.emplace_back(module_prefix + ".lora_A.weight", layer->A);
                if (layer->B.Data) result.emplace_back(module_prefix + ".lora_B.weight", layer->B);
            };
            auto contains_ci = [](std::string_view haystack, std::string_view needle) {
                auto to_lower = [](std::string_view in) {
                    std::string out(in);
                    for (auto& c : out)
                        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    return out;
                };
                const std::string h = to_lower(haystack);
                const std::string n = to_lower(needle);
                return h.find(n) != std::string::npos;
            };
            auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!dsl_model) {
                throw std::runtime_error("get_lora_gradients: DSL model required");
            }
            if (!dsl_model->lora_enabled()) {
                throw std::runtime_error("get_lora_gradients: DSL model is not configured for LoRA");
            }
            const auto& config = *ctx.Model->get_run_state().Config;
            const bool is_nemotron = (config.Architecture == PretrainedConfig::NEMOTRON_H) ||
                                     contains_ci(config.ArchitectureName, "nemotron") ||
                                     contains_ci(config.ModelTypeName, "nemotron");
            CUDA_CHECK(cudaDeviceSynchronize());

            for (int l = 0; l < config.NumLayers; ++l) {
                bool unused_accumulate = false;
                auto& block =
                    dsl_model->lora_grads().get_block_full(l, /*stream=*/nullptr, *ctx.Communicator, unused_accumulate);
                // Named as the export names them (the model's layer path and attention names:
                // out_proj on LFM2, the MLA projections on GLM), except Nemotron's mixer layout.
                const auto& names_from = dsl_model->lora_weights();
                const std::string prefix = is_nemotron ? fmt::format("base_model.model.backbone.layers.{}", l)
                                                       : names_from.layer_prefix(l);
                // A model's own module paths (NemoChonk's release names) where the export uses them.
                const modules::LoRAModuleNames* own = is_nemotron ? nullptr : names_from.module_names(l);
                auto own_or = [](const std::string* own_path, std::string peft_path) {
                    return (own_path && !own_path->empty()) ? *own_path : peft_path;
                };

                // Attention LoRA (same for dense and MoE)
                if (is_nemotron) {
                    const std::string mixer_prefix = prefix + ".mixer";
                    add_layer(mixer_prefix + ".q_proj", block.attention.q);
                    add_layer(mixer_prefix + ".k_proj", block.attention.k);
                    add_layer(mixer_prefix + ".v_proj", block.attention.v);
                    add_layer(mixer_prefix + ".o_proj", block.attention.o);
                } else {
                    const auto attention = names_from.attention_names(l);
                    add_layer(own_or(own ? &own->attention[0] : nullptr, prefix + ".self_attn." + attention[0]),
                              block.attention.q);
                    add_layer(own_or(own ? &own->attention[1] : nullptr, prefix + ".self_attn." + attention[1]),
                              block.attention.k);
                    add_layer(own_or(own ? &own->attention[2] : nullptr, prefix + ".self_attn." + attention[2]),
                              block.attention.v);
                    add_layer(own_or(own ? &own->attention[3] : nullptr, prefix + ".self_attn." + attention[3]),
                              block.attention.o);
                }
                // Linear-attention (GatedDeltaNet) mixer LoRA.
                add_layer(own_or(own ? &own->linear[0] : nullptr, prefix + ".linear_attn.in_proj_qkv"),
                          block.linear_attn.in_proj_qkv);
                add_layer(own_or(own ? &own->linear[1] : nullptr, prefix + ".linear_attn.in_proj_z"),
                          block.linear_attn.in_proj_z);
                add_layer(own_or(own ? &own->linear[2] : nullptr, prefix + ".linear_attn.in_proj_a"),
                          block.linear_attn.in_proj_a);
                add_layer(own_or(own ? &own->linear[3] : nullptr, prefix + ".linear_attn.in_proj_b"),
                          block.linear_attn.in_proj_b);
                add_layer(own_or(own ? &own->linear[4] : nullptr, prefix + ".linear_attn.out_proj"),
                          block.linear_attn.out_proj);

                // Dense MLP LoRA (present in dense and hybrid non-MoE blocks).
                if (is_nemotron) {
                    const std::string mixer_prefix = prefix + ".mixer";
                    add_layer(mixer_prefix + ".gate_proj", block.mlp.gate);
                    add_layer(mixer_prefix + ".up_proj", block.mlp.up);
                    add_layer(mixer_prefix + ".down_proj", block.mlp.down);
                } else {
                    add_layer(prefix + ".mlp.gate_proj", block.mlp.gate);
                    add_layer(prefix + ".mlp.gate_up_proj", block.mlp.gate_up);
                    add_layer(own_or(own ? &own->mlp_up : nullptr, prefix + ".mlp.up_proj"), block.mlp.up);
                    add_layer(own_or(own ? &own->mlp_down : nullptr, prefix + ".mlp.down_proj"), block.mlp.down);
                }

                // MoE LoRA (if this layer is an MoE block).
                if (block.moe.use_grouped) {
                    std::string expert_prefix;
                    if (is_nemotron) {
                        expert_prefix = fmt::format("{}.mixer.experts", prefix);
                    } else {
                        expert_prefix = fmt::format("{}.mlp.experts", prefix);
                    }
                    // Own names: the grouped [E, ...] tensors under <experts>.<leaf> (the export's
                    // <experts>.<e>.<leaf> without the expert index).
                    const bool own_experts = own && !own->experts.empty();
                    add_grouped_layer(expert_prefix + ".gate_proj", block.moe.grouped.gate);
                    add_grouped_layer(expert_prefix + ".gate_up_proj", block.moe.grouped.gate_up);
                    add_grouped_layer(own_experts && !own->expert_up.empty() ? own->experts + "." + own->expert_up
                                                                             : expert_prefix + ".up_proj",
                                      block.moe.grouped.up);
                    add_grouped_layer(own_experts && !own->expert_down.empty()
                                          ? own->experts + "." + own->expert_down
                                          : expert_prefix + ".down_proj",
                                      block.moe.grouped.down);
                } else {
                    for (int e = 0; e < (int)block.moe.experts.size(); ++e) {
                        auto& expert = block.moe.experts[e];
                        std::string expert_prefix;
                        if (is_nemotron) {
                            expert_prefix = fmt::format("{}.mixer.experts.{}", prefix, e);
                        } else {
                            expert_prefix = fmt::format("{}.mlp.experts.{}", prefix, e);
                        }
                        add_layer(expert_prefix + ".gate_proj", expert.gate);
                        add_layer(expert_prefix + ".gate_up_proj", expert.gate_up);
                        add_layer(expert_prefix + ".up_proj", expert.up);
                        add_layer(expert_prefix + ".down_proj", expert.down);
                    }
                }
                // Shared experts and the router, as the export writes them.
                if (!is_nemotron) {
                    if (block.moe.shared.has_value()) {
                        add_layer(prefix + ".mlp.shared_experts.gate_proj", block.moe.shared->gate);
                        add_layer(own_or(own ? &own->shared_up : nullptr, prefix + ".mlp.shared_experts.up_proj"),
                                  block.moe.shared->up);
                        add_layer(own_or(own ? &own->shared_down : nullptr, prefix + ".mlp.shared_experts.down_proj"),
                                  block.moe.shared->down);
                    }
                    add_layer(prefix + ".mlp.gate", block.router);
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        },
        gpu_id);
    return result;
}

std::vector<std::pair<std::string, Tensor>> MultiGPUPyTrainer::get_lora_weights(int gpu_id) {
    std::vector<std::pair<std::string, Tensor>> result;
    run_work(
        [&result](sThreadContext& ctx) {
            auto add_layer = [&](const std::string& module_prefix,
                                 const std::optional<modules::LoRALayerWeights<Tensor>>& layer) {
                if (!layer.has_value()) return;
                if (layer->A.Data) result.emplace_back(module_prefix + ".lora_A.weight", layer->A);
                if (layer->B.Data) result.emplace_back(module_prefix + ".lora_B.weight", layer->B);
            };
            auto add_grouped_layer = [&](const std::string& module_prefix,
                                         const std::optional<modules::LoRAGroupedLayerWeights<Tensor>>& layer) {
                if (!layer.has_value()) return;
                if (layer->A.Data) result.emplace_back(module_prefix + ".lora_A.weight", layer->A);
                if (layer->B.Data) result.emplace_back(module_prefix + ".lora_B.weight", layer->B);
            };
            auto contains_ci = [](std::string_view haystack, std::string_view needle) {
                auto to_lower = [](std::string_view in) {
                    std::string out(in);
                    for (auto& c : out)
                        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    return out;
                };
                const std::string h = to_lower(haystack);
                const std::string n = to_lower(needle);
                return h.find(n) != std::string::npos;
            };
            auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!dsl_model) {
                throw std::runtime_error("get_lora_weights: DSL model required");
            }
            if (!dsl_model->lora_enabled()) {
                throw std::runtime_error("get_lora_weights: DSL model is not configured for LoRA");
            }
            const auto& config = *ctx.Model->get_run_state().Config;
            const bool is_nemotron = (config.Architecture == PretrainedConfig::NEMOTRON_H) ||
                                     contains_ci(config.ArchitectureName, "nemotron") ||
                                     contains_ci(config.ModelTypeName, "nemotron");
            CUDA_CHECK(cudaDeviceSynchronize());

            for (int l = 0; l < config.NumLayers; ++l) {
                auto& block = dsl_model->lora_weights().get_block(l, /*stream=*/nullptr);
                // Named as the export names them (the model's layer path and attention names:
                // out_proj on LFM2, the MLA projections on GLM), except Nemotron's mixer layout.
                const auto& names_from = dsl_model->lora_weights();
                const std::string prefix = is_nemotron ? fmt::format("base_model.model.backbone.layers.{}", l)
                                                       : names_from.layer_prefix(l);
                // A model's own module paths (NemoChonk's release names) where the export uses them.
                const modules::LoRAModuleNames* own = is_nemotron ? nullptr : names_from.module_names(l);
                auto own_or = [](const std::string* own_path, std::string peft_path) {
                    return (own_path && !own_path->empty()) ? *own_path : peft_path;
                };

                // Attention LoRA
                if (is_nemotron) {
                    const std::string mixer_prefix = prefix + ".mixer";
                    add_layer(mixer_prefix + ".q_proj", block.attention.q);
                    add_layer(mixer_prefix + ".k_proj", block.attention.k);
                    add_layer(mixer_prefix + ".v_proj", block.attention.v);
                    add_layer(mixer_prefix + ".o_proj", block.attention.o);
                } else {
                    const auto attention = names_from.attention_names(l);
                    add_layer(own_or(own ? &own->attention[0] : nullptr, prefix + ".self_attn." + attention[0]),
                              block.attention.q);
                    add_layer(own_or(own ? &own->attention[1] : nullptr, prefix + ".self_attn." + attention[1]),
                              block.attention.k);
                    add_layer(own_or(own ? &own->attention[2] : nullptr, prefix + ".self_attn." + attention[2]),
                              block.attention.v);
                    add_layer(own_or(own ? &own->attention[3] : nullptr, prefix + ".self_attn." + attention[3]),
                              block.attention.o);
                }
                // Linear-attention (GatedDeltaNet) mixer LoRA.
                add_layer(own_or(own ? &own->linear[0] : nullptr, prefix + ".linear_attn.in_proj_qkv"),
                          block.linear_attn.in_proj_qkv);
                add_layer(own_or(own ? &own->linear[1] : nullptr, prefix + ".linear_attn.in_proj_z"),
                          block.linear_attn.in_proj_z);
                add_layer(own_or(own ? &own->linear[2] : nullptr, prefix + ".linear_attn.in_proj_a"),
                          block.linear_attn.in_proj_a);
                add_layer(own_or(own ? &own->linear[3] : nullptr, prefix + ".linear_attn.in_proj_b"),
                          block.linear_attn.in_proj_b);
                add_layer(own_or(own ? &own->linear[4] : nullptr, prefix + ".linear_attn.out_proj"),
                          block.linear_attn.out_proj);

                // Dense MLP LoRA (present in dense and hybrid non-MoE blocks).
                if (is_nemotron) {
                    const std::string mixer_prefix = prefix + ".mixer";
                    add_layer(mixer_prefix + ".gate_proj", block.mlp.gate);
                    add_layer(mixer_prefix + ".up_proj", block.mlp.up);
                    add_layer(mixer_prefix + ".down_proj", block.mlp.down);
                } else {
                    add_layer(prefix + ".mlp.gate_proj", block.mlp.gate);
                    add_layer(prefix + ".mlp.gate_up_proj", block.mlp.gate_up);
                    add_layer(own_or(own ? &own->mlp_up : nullptr, prefix + ".mlp.up_proj"), block.mlp.up);
                    add_layer(own_or(own ? &own->mlp_down : nullptr, prefix + ".mlp.down_proj"), block.mlp.down);
                }

                // MoE LoRA (if this layer is an MoE block).
                if (block.moe.use_grouped) {
                    std::string expert_prefix;
                    if (is_nemotron) {
                        expert_prefix = fmt::format("{}.mixer.experts", prefix);
                    } else {
                        expert_prefix = fmt::format("{}.mlp.experts", prefix);
                    }
                    // Own names: the grouped [E, ...] tensors under <experts>.<leaf> (the export's
                    // <experts>.<e>.<leaf> without the expert index).
                    const bool own_experts = own && !own->experts.empty();
                    add_grouped_layer(expert_prefix + ".gate_proj", block.moe.grouped.gate);
                    add_grouped_layer(expert_prefix + ".gate_up_proj", block.moe.grouped.gate_up);
                    add_grouped_layer(own_experts && !own->expert_up.empty() ? own->experts + "." + own->expert_up
                                                                             : expert_prefix + ".up_proj",
                                      block.moe.grouped.up);
                    add_grouped_layer(own_experts && !own->expert_down.empty()
                                          ? own->experts + "." + own->expert_down
                                          : expert_prefix + ".down_proj",
                                      block.moe.grouped.down);
                } else {
                    for (int e = 0; e < (int)block.moe.experts.size(); ++e) {
                        auto& expert = block.moe.experts[e];
                        std::string expert_prefix;
                        if (is_nemotron) {
                            expert_prefix = fmt::format("{}.mixer.experts.{}", prefix, e);
                        } else {
                            expert_prefix = fmt::format("{}.mlp.experts.{}", prefix, e);
                        }
                        add_layer(expert_prefix + ".gate_proj", expert.gate);
                        add_layer(expert_prefix + ".gate_up_proj", expert.gate_up);
                        add_layer(expert_prefix + ".up_proj", expert.up);
                        add_layer(expert_prefix + ".down_proj", expert.down);
                    }
                }
                // Shared experts and the router, as the export writes them.
                if (!is_nemotron) {
                    if (block.moe.shared.has_value()) {
                        add_layer(prefix + ".mlp.shared_experts.gate_proj", block.moe.shared->gate);
                        add_layer(own_or(own ? &own->shared_up : nullptr, prefix + ".mlp.shared_experts.up_proj"),
                                  block.moe.shared->up);
                        add_layer(own_or(own ? &own->shared_down : nullptr, prefix + ".mlp.shared_experts.down_proj"),
                                  block.moe.shared->down);
                    }
                    add_layer(prefix + ".mlp.gate", block.router);
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        },
        gpu_id);
    return result;
}

std::vector<std::pair<std::string, Tensor>> MultiGPUPyTrainer::get_shared_base_weights() {
    if (mContexts.size() != 1) { throw std::runtime_error("shared base weights require one GPU"); }
    std::vector<std::pair<std::string, Tensor>> result;
    run_work([&](sThreadContext& ctx) {
        auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!model) { throw std::runtime_error("shared base weights require a DSL model"); }
        result = model->shared_base_weights();
    }, 0);
    return result;
}

std::vector<float> MultiGPUPyTrainer::decode_logits(const std::int32_t* input_ids, int T, bool reset) {
    if (mContexts.size() != 1) throw std::invalid_argument("Persistent decode requires one GPU");
    std::vector<float> result;
    std::exception_ptr error;
    run_work([&](sThreadContext& ctx) {
        try {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("Persistent decode requires a DSL model");
            result = model->decode_logits(input_ids, T, reset, seq_length(), *ctx.Communicator);
        } catch (...) {
            // Request errors (missing prefill, context limit, invalid token)
            // must not terminate the trainer's worker.
            error = std::current_exception();
        }
    }, 0);
    if (error) std::rethrow_exception(error);
    return result;
}

std::vector<float> MultiGPUPyTrainer::decode_batch_logits(const std::int64_t* sessions,
                                                          const std::int32_t* ids,
                                                          const std::int32_t* offsets,
                                                          const std::int32_t* resets,
                                                          int count) {
    if (mContexts.size() != 1) throw std::invalid_argument("Batched decode requires one GPU");
    std::vector<float> result;
    std::exception_ptr error;
    run_work(
        [&](sThreadContext& ctx) {
            try {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("Batched decode requires a DSL model");
                result =
                    model->decode_batch_logits(sessions, ids, offsets, resets, count, seq_length(), *ctx.Communicator);
            } catch (...) {
                error = std::current_exception();
            }
        },
        0);
    if (error) std::rethrow_exception(error);
    return result;
}

void MultiGPUPyTrainer::set_decode_cache_budget(std::int64_t bytes) {
    if (mContexts.size() != 1 || bytes < 0) throw std::invalid_argument("Invalid decode cache budget");
    std::exception_ptr error;
    run_work(
        [&](sThreadContext& ctx) {
            try {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("Decode requires a DSL model");
                if (!bytes) {
                    std::size_t available = 0, total = 0;
                    CUDA_CHECK(sinfer::device_mem_get_info(&available, &total));
                    bytes = std::max<std::size_t>(1, available / 4);
                }
                model->set_decode_cache_budget(bytes);
            } catch (...) {
                error = std::current_exception();
            }
        },
        0);
    if (error) std::rethrow_exception(error);
}

void MultiGPUPyTrainer::set_decode_memory_budget(std::int64_t bytes) {
    if (mContexts.size() != 1 || bytes < 0) throw std::invalid_argument("Invalid decode memory budget");
    std::exception_ptr error;
    run_work(
        [&](sThreadContext& ctx) {
            try {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("Decode requires a DSL model");
                if (!bytes) {
                    std::size_t available = 0, total = 0;
                    CUDA_CHECK(sinfer::device_mem_get_info(&available, &total));
                    bytes = available / 5 * 4 + model->decode_batch_stats().at("decode_memory_reserved_bytes");
                }
                model->set_decode_memory_budget(bytes);
            } catch (...) {
                error = std::current_exception();
            }
        },
        0);
    if (error) std::rethrow_exception(error);
}

std::vector<DecodeSampleResult> MultiGPUPyTrainer::decode_batch_sample(const std::int64_t* sessions,
                                                                       const std::int32_t* ids,
                                                                       const std::int32_t* offsets,
                                                                       const std::int32_t* resets,
                                                                       int count,
                                                                       const DecodeSamplingRequest* sampling) {
    if (mContexts.size() != 1) throw std::invalid_argument("Batched sampling requires one GPU");
    std::vector<DecodeSampleResult> result(count);
    std::exception_ptr error;
    run_work(
        [&](sThreadContext& ctx) {
            try {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("Batched sampling requires a DSL model");
                model->decode_batch_logits(sessions,
                                           ids,
                                           offsets,
                                           resets,
                                           count,
                                           seq_length(),
                                           *ctx.Communicator,
                                           sampling,
                                           result.data());
            } catch (...) {
                error = std::current_exception();
            }
        },
        0);
    if (error) std::rethrow_exception(error);
    return result;
}

std::vector<bool> MultiGPUPyTrainer::admit_decode_sessions(const std::int64_t* sessions,
                                                           const std::int32_t* counts,
                                                           const std::int32_t* resets,
                                                           int count,
                                                           const DecodeSamplingRequest* sampling) {
    if (mContexts.size() != 1) throw std::invalid_argument("Decode admission requires one GPU");
    std::vector<bool> result;
    std::exception_ptr error;
    run_work(
        [&](sThreadContext& ctx) {
            try {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("Decode requires a DSL model");
                result = model->admit_decode_sessions(sessions, counts, resets, count, seq_length(), sampling);
            } catch (...) {
                error = std::current_exception();
            }
        },
        0);
    if (error) std::rethrow_exception(error);
    return result;
}

void MultiGPUPyTrainer::set_routing_capture(bool enabled) {
    // An atomic flag read at the start of each serving forward: safe to set from any thread, without run_work
    // (the rollout server's decode thread may be inside run_work).
    for (auto& ctx : mContexts) {
        if (auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) model->set_routing_capture(enabled);
    }
}

namespace {
RoutingCaptureRows to_capture_rows(dsl::DslModel::RoutingCaptureRows&& rows) {
    return RoutingCaptureRows{rows.start, rows.layers, rows.top_k, rows.batch, std::move(rows.rows)};
}
}  // namespace

RoutingCaptureRows MultiGPUPyTrainer::decode_session_routing(std::int64_t session) {
    RoutingCaptureRows result;
    run_work(
        [&](sThreadContext& ctx) {
            if (auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get()))
                result = to_capture_rows(model->decode_session_routing(session));
        },
        0);
    return result;
}

RoutingCaptureRows MultiGPUPyTrainer::last_routing_capture() {
    RoutingCaptureRows result;
    run_work(
        [&](sThreadContext& ctx) {
            if (auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get()))
                result = to_capture_rows(model->last_routing_capture());
        },
        0);
    return result;
}

void MultiGPUPyTrainer::release_decode_sessions(const std::vector<std::int64_t>& sessions) {
    run_work(
        [&](sThreadContext& ctx) {
            if (auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) model->release_decode_sessions(sessions);
        },
        0);
}

bool MultiGPUPyTrainer::cache_decode_prefix(std::int64_t session, std::int64_t prefix) {
    if (mContexts.size() != 1) throw std::invalid_argument("Prefix caching requires one GPU");
    bool result = false;
    std::exception_ptr error;
    run_work(
        [&](sThreadContext& ctx) {
            try {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("Prefix caching requires a DSL model");
                result = model->cache_decode_prefix(session, prefix);
            } catch (...) {
                error = std::current_exception();
            }
        },
        0);
    if (error) std::rethrow_exception(error);
    return result;
}

bool MultiGPUPyTrainer::restore_decode_prefix(std::int64_t prefix, std::int64_t session) {
    if (mContexts.size() != 1) throw std::invalid_argument("Prefix caching requires one GPU");
    bool result = false;
    std::exception_ptr error;
    run_work(
        [&](sThreadContext& ctx) {
            try {
                auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
                if (!model) throw std::runtime_error("Prefix caching requires a DSL model");
                result = model->restore_decode_prefix(prefix, session);
            } catch (...) {
                error = std::current_exception();
            }
        },
        0);
    if (error) std::rethrow_exception(error);
    return result;
}

void MultiGPUPyTrainer::release_decode_prefixes(const std::vector<std::int64_t>& prefixes) {
    run_work(
        [&](sThreadContext& ctx) {
            if (auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) model->release_decode_prefixes(prefixes);
        },
        0);
}

std::unordered_map<std::string, std::int64_t> MultiGPUPyTrainer::get_decode_batch_stats() {
    std::unordered_map<std::string, std::int64_t> result;
    run_work(
        [&](sThreadContext& ctx) {
            if (auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) result = model->decode_batch_stats();
        },
        0);
    return result;
}

void MultiGPUPyTrainer::reset_decode_state() {
    run_work([](sThreadContext& ctx) {
        if (auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) model->reset_decode_state();
    });
}

std::unordered_map<std::string, std::int64_t> MultiGPUPyTrainer::get_decode_cache_stats() {
    std::unordered_map<std::string, std::int64_t> result;
    run_work(
        [&](sThreadContext& ctx) {
            if (auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get())) result = model->decode_cache_stats();
        },
        0);
    return result;
}

std::vector<float> MultiGPUPyTrainer::next_token_logits(const std::int32_t* input_ids,
                                                       const std::int32_t* last_positions, int B, int T) {
    if (mContexts.size() != 1 || B != batch_size() || T != seq_length()) {
        throw std::invalid_argument("next_token_logits requires one GPU and the trainer's batch/sequence shape");
    }
    std::vector<float> result;
    run_work([&](sThreadContext& ctx) {
        auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!model) { throw std::runtime_error("next_token_logits requires a DSL model"); }
        result = model->next_token_logits(input_ids, last_positions, B, T, *ctx.Communicator);
    }, 0);
    return result;
}

std::vector<float> MultiGPUPyTrainer::compute_logprobs(const std::int32_t* input_ids,
                                                       const std::int32_t* targets,
                                                       int B,
                                                       int T,
                                                       bool use_lora,
                                                       const std::int32_t* position_ids,
                                                       const float* temperatures) {
    std::vector<float> result;
    for (long b = 0; position_ids && b < B && refuses_packed_documents(); ++b) {
        const long start = supervised_document_start(position_ids + b * T, targets + b * T, nullptr, T);
        if (start >= 0) refuse_packed_document("compute_logprobs", b, start);
    }
    run_work([this, &result, input_ids, targets, B, T, use_lora, position_ids, temperatures](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("compute_logprobs: model is not a DslModel");
        }
        auto logprobs =
            dsl_model
                ->compute_logprobs(input_ids, targets, B, T, use_lora, *ctx.Communicator, position_ids, temperatures);
        if (ctx.Communicator->local_rank() == 0) {
            result = std::move(logprobs);
            mLastArgmax = dsl_model->last_argmax();
        }
    });
    return result;
}

void MultiGPUPyTrainer::set_moe_act_input_scales(const float* host, int layers, int experts) {
    run_work([host, layers, experts](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("set_moe_act_input_scales: model is not a DslModel");
        }
        dsl_model->set_moe_act_input_scales(host, layers, experts);
    });
}

void MultiGPUPyTrainer::set_value_head(const float* host_w, long columns) {
    // Checked here, not in the workers: a worker exception ends the trainer.
    if (host_w) {
        if (!mLoRAConfig.has_value()) {
            throw std::invalid_argument("set_value_head: value-head mode needs a LoRA trainer (the critic body is a "
                                        "LoRA adapter; full fine-tuning would leave the LM head untrained)");
        }
        if (columns != static_cast<long>(mConfig->HiddenSize)) {
            throw std::invalid_argument("set_value_head: expected " + std::to_string(mConfig->HiddenSize) +
                                        " weights (the hidden size), got " + std::to_string(columns));
        }
        for (long i = 0; i < columns; ++i) {
            if (!std::isfinite(host_w[i])) throw std::invalid_argument("set_value_head: weights must be finite");
        }
    }
    run_work([host_w, columns](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("set_value_head: model is not a DslModel");
        }
        dsl_model->set_value_head(host_w, columns);
    });
    mValueHeadOn = host_w != nullptr;
}

void MultiGPUPyTrainer::reset_lora_optimizer() {
    for (const auto& ctx : mContexts) {
        const auto* dsl_model = dynamic_cast<const dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("reset_lora_optimizer: model is not a DslModel");
        }
        if (const char* why = dsl_model->lora_optimizer_reset_refusal()) {
            throw std::invalid_argument(std::string("reset_lora_optimizer: ") + why);
        }
    }
    refuse_open_dpp_step("reset_lora_optimizer");
    dpp_weights_replaced();
    run_work([](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("reset_lora_optimizer: model is not a DslModel");
        }
        dsl_model->reset_lora_optimizer();
    });
}

std::vector<float> MultiGPUPyTrainer::take_value_head_grad(long columns) {
    if (!mValueHeadOn) {
        throw std::logic_error("take_value_head_grad: value-head mode is off");
    }
    if (columns != static_cast<long>(mConfig->HiddenSize)) {
        throw std::invalid_argument("take_value_head_grad: expected " + std::to_string(mConfig->HiddenSize) +
                                    " values (the hidden size)");
    }
    std::vector<std::vector<float>> parts(mContexts.size(), std::vector<float>(static_cast<std::size_t>(columns), 0.0f));
    const sThreadContext* base = mContexts.data();
    run_work([&parts, base, columns](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("take_value_head_grad: model is not a DslModel");
        }
        dsl_model->take_value_head_grad(parts[static_cast<std::size_t>(&ctx - base)].data(), columns);
    });
    std::vector<float> out(static_cast<std::size_t>(columns), 0.0f);
    for (const auto& part : parts) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] += part[i];
        }
    }
    return out;
}

void MultiGPUPyTrainer::step_with_custom_loss(const std::int32_t* inputs,
                                              const std::int32_t* targets,
                                              const float* per_token_grads,
                                              const std::int32_t* position_ids,
                                              const float* temperatures) {
    if (mValueHeadOn && world_size() > 1) {
        // The LoRA gradients of a data-parallel step are averaged over the ranks; the head's dL/dw is summed by
        // take_value_head_grad (right for dispatch-PP, where only the loss stage holds it).
        throw std::invalid_argument("step_with_custom_loss: value-head mode trains on one GPU or under dispatch-PP, not data-parallel");
    }
    check_packed_documents("step_with_custom_loss", position_ids, targets, nullptr);
    // Distribute inputs, targets, and position_ids to each GPU's CPU-side buffers.
    const int ep_size = std::max(1, mOptions.EPSize);
    for (int i = 0; i < (int)mContexts.size(); ++i) {
        auto& ctx = mContexts.at(i);
        if (!ctx.Model) {
            throw std::runtime_error(fmt::format("step_with_custom_loss: ctx[{}].Model is null", i));
        }
        auto* ib = ctx.Model->get_input_buffer().get<std::int32_t>();
        auto* tb = ctx.Model->get_target_buffer().get<std::int32_t>();
        Tensor pos_buf = ctx.Model->get_position_ids_buffer();
        auto* pb = pos_buf.get<std::int32_t>();
        const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
        const std::size_t pos_stride =
            static_cast<std::size_t>(pos_planes) * static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
        const int src_row = host_batch_row_for_local_rank(i, ep_size);

        std::memcpy(ib, inputs + src_row * B * T, B * T * sizeof(std::int32_t));
        std::memcpy(tb, targets + src_row * B * T, B * T * sizeof(std::int32_t));
        if (position_ids) {
            // Python binding provides 2D [B, T] position IDs (one plane per GPU).
            // For mRoPE models the buffer is [3, B, T] — replicate the single plane.
            const std::size_t bt = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
            const auto* src = position_ids + static_cast<std::ptrdiff_t>(src_row) * static_cast<std::ptrdiff_t>(bt);
            for (int p = 0; p < pos_planes; ++p) {
                std::memcpy(pb + p * bt, src, bt * sizeof(std::int32_t));
            }
        } else {
            fill_sequential_position_ids(pb, pos_planes, B, T);
        }
    }

    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(fmt::format("step_with_custom_loss: micro_step {} >= grad_accumulation {}",
                                             mTrainMicroStep,
                                             mGradAccumulation));
    }

    run_work([micro_idx = mTrainMicroStep,
              micro_batches = mGradAccumulation,
              per_token_grads,
              temperatures,
              B = this->B,
              T = this->T](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("step_with_custom_loss: model is not a DslModel");
        }

        Tensor inputs_tensor = ctx.Model->get_input_buffer();
        Tensor position_ids_tensor = ctx.Model->get_position_ids_buffer();
        Tensor targets_tensor = ctx.Model->get_target_buffer();

        // Each GPU receives its own slice of the per_token_grads buffer.
        const int gpu_rank = ctx.Communicator->local_rank();
        const int gpu_ep_size = ctx.Communicator->ep_size();
        const int src_row = host_batch_row_for_local_rank(gpu_rank, gpu_ep_size);
        const float* grads_for_this_gpu = per_token_grads + static_cast<std::ptrdiff_t>(src_row) * B * T;
        const float* temps_for_this_gpu = nullptr;
        if (temperatures) {
            temps_for_this_gpu = temperatures + static_cast<std::ptrdiff_t>(src_row) * B * T;
        }

        dsl_model->step_with_custom_loss(inputs_tensor,
                                         position_ids_tensor,
                                         targets_tensor,
                                         grads_for_this_gpu,
                                         micro_batches,
                                         micro_idx,
                                         *ctx.Communicator,
                                         temps_for_this_gpu);
    });

    ++mTrainMicroStep;
}

void MultiGPUPyTrainer::step_grpo_native(const std::int32_t* inputs,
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
                                         int position_planes,
                                         std::size_t position_plane_stride) {
    refuse_value_head("step_grpo_native");
    if (mOptions.SequenceChunks > 1) {
        step_grpo_native_chunked(inputs, targets, inference_logprobs, advantages, loss_mask,
                                 sample_starts, sample_ends, sample_count, position_ids,
                                 temperatures, teacher_logprobs, loss_scale, ipo_mask_low,
                                 ipo_mask_high, adv_tau, teacher_tau, kl_tau, ratio_clip,
                                 mOptions.SequenceChunks, position_planes);
        return;
    }
    check_packed_documents("step_grpo_native", position_ids, nullptr, loss_mask);
    const int ep_size = std::max(1, mOptions.EPSize);
    for (int i = 0; i < (int)mContexts.size(); ++i) {
        auto& ctx = mContexts.at(i);
        if (!ctx.Model) {
            throw std::runtime_error(fmt::format("step_grpo_native: ctx[{}].Model is null", i));
        }
        auto* ib = ctx.Model->get_input_buffer().get<std::int32_t>();
        auto* tb = ctx.Model->get_target_buffer().get<std::int32_t>();
        Tensor pos_buf = ctx.Model->get_position_ids_buffer();
        auto* pb = pos_buf.get<std::int32_t>();
        const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
        const std::size_t bt = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
        const int src_row = host_batch_row_for_local_rank(i, ep_size);

        std::memcpy(ib, inputs + src_row * B * T, B * T * sizeof(std::int32_t));
        std::memcpy(tb, targets + src_row * B * T, B * T * sizeof(std::int32_t));
        if (position_ids) {
            copy_position_planes(pos_buf, position_ids, position_planes, position_plane_stride, src_row, bt);
        } else {
            fill_sequential_position_ids(pb, pos_planes, B, T);
        }
    }

    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(
            fmt::format("step_grpo_native: micro_step {} >= grad_accumulation {}", mTrainMicroStep, mGradAccumulation));
    }

    const dsl::GrpoNativeLossConfig loss_config{
        .loss_scale = loss_scale,
        .ipo_mask_low = ipo_mask_low,
        .ipo_mask_high = ipo_mask_high,
        .adv_tau = adv_tau,
        .teacher_tau = teacher_tau,
        .kl_tau = kl_tau,
        .ratio_clip = ratio_clip,
    };

    run_work([micro_idx = mTrainMicroStep,
              micro_batches = mGradAccumulation,
              inference_logprobs,
              advantages,
              loss_mask,
              sample_starts,
              sample_ends,
              sample_count,
              temperatures,
              teacher_logprobs,
              loss_config,
              B = this->B,
              T = this->T](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("step_grpo_native: model is not a DslModel");
        }

        Tensor inputs_tensor = ctx.Model->get_input_buffer();
        Tensor position_ids_tensor = ctx.Model->get_position_ids_buffer();
        Tensor targets_tensor = ctx.Model->get_target_buffer();

        const int gpu_rank = ctx.Communicator->local_rank();
        const int gpu_ep_size = ctx.Communicator->ep_size();
        const int src_row = host_batch_row_for_local_rank(gpu_rank, gpu_ep_size);
        const float* temps_for_this_gpu = nullptr;
        if (temperatures) {
            temps_for_this_gpu = temperatures + static_cast<std::ptrdiff_t>(src_row) * B * T;
        }

        dsl_model->step_grpo_native(inputs_tensor,
                                    position_ids_tensor,
                                    targets_tensor,
                                    inference_logprobs,
                                    advantages,
                                    loss_mask,
                                    sample_starts,
                                    sample_ends,
                                    sample_count,
                                    micro_batches,
                                    micro_idx,
                                    *ctx.Communicator,
                                    loss_config,
                                    temps_for_this_gpu,
                                    teacher_logprobs);
    });

    ++mTrainMicroStep;
}


namespace {
/// Chunk-local document geometry from sliced positions (identical logic to
/// validate_chunked): position resets mark packed-sample starts; win_start
/// clamps a row-initial document continued from a previous row.
IModel::ChunkPackMeta chunk_pack_meta_from_positions(const std::int32_t* pr, int T, long base_pos) {
    IModel::ChunkPackMeta m;
    const int t0 = static_cast<int>(base_pos);
    m.win_start = std::max(0, t0 - pr[0]);
    m.cu_q = {0};
    m.cu_k = {0};
    int seg_start = 0;
    int doc_start_rel = m.win_start - t0;
    auto close_seg = [&](int seg_end) {
        const int q_len = seg_end - seg_start;
        const int k_len = seg_end - doc_start_rel;
        m.cu_q.push_back(m.cu_q.back() + q_len);
        m.cu_k.push_back(m.cu_k.back() + k_len);
        m.max_q = std::max(m.max_q, q_len);
        m.max_k = std::max(m.max_k, k_len);
    };
    for (int t = 1; t < T; ++t) {
        if (pr[t] != pr[t - 1] + 1) {
            close_seg(t);
            seg_start = t;
            doc_start_rel = t;
        }
    }
    close_seg(T);
    m.num_segs = static_cast<int>(m.cu_q.size()) - 1;
    m.kv_len = t0 + static_cast<int>(T) - m.win_start;
    return m;
}
}  // namespace

void MultiGPUPyTrainer::step_grpo_native_chunked(const std::int32_t* inputs,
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
                                                 int position_planes) {
    refuse_value_head("step_grpo_native_chunked");
    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(fmt::format(
            "step_grpo_native_chunked: micro_step {} >= grad_accumulation {}", mTrainMicroStep, mGradAccumulation));
    }
    check_routing_replay("step_grpo_native", /*supported=*/true);
    // A chunk's packed-document window is read off position resets (chunk_pack_meta_from_positions), which
    // assumes one plane counting up by one; MRoPE planes do not, so chunking them would misplace documents.
    if (position_planes > 1) {
        throw std::invalid_argument(
            "step_grpo_native_chunked: per-axis (MRoPE) position ids are not supported with sequence chunks; "
            "use sequence_chunks: 1 for image prompts");
    }
    const int ep_size = std::max(1, mOptions.EPSize);
    const long T_full = static_cast<long>(T) * seq_chunks;
    check_packed_chunked_documents("step_grpo_native", chunked_rows(position_ids, nullptr, loss_mask, T_full), T_full);
    // Rollout Routing Replay: every chunk forward reads its own slice of the step's rows (set_chunk_replay_offset).
    const int accum_eff = mGradAccumulation * seq_chunks;

    // Skip all-padding tail chunks: with single-sample bins the real tokens
    // end at max(sample_ends); chunks past that contribute nothing (their
    // dloss is all zero) and cost a full re-forward+backward each.
    long max_end = 0;
    for (int s = 0; s < sample_count; ++s) {
        max_end = std::max(max_end, static_cast<long>(sample_ends[s]));
    }
    const int chunks_occupied =
        std::max(1, std::min(seq_chunks, static_cast<int>((max_end + T - 1) / T)));

    const dsl::GrpoNativeLossConfig loss_config{
        .loss_scale = loss_scale,
        .ipo_mask_low = ipo_mask_low,
        .ipo_mask_high = ipo_mask_high,
        .adv_tau = adv_tau,
        .teacher_tau = teacher_tau,
        .kl_tau = kl_tau,
        .ratio_clip = ratio_clip,
    };

    auto copy_chunk = [&](int c) {
        const long base_pos = static_cast<long>(c) * T;
        for (int i = 0; i < static_cast<int>(mContexts.size()); ++i) {
            auto& ctx = mContexts.at(i);
            if (!ctx.Model) {
                throw std::runtime_error(fmt::format("step_grpo_native_chunked: ctx[{}].Model is null", i));
            }
            const int src_row = host_batch_row_for_local_rank(i, ep_size);
            copy_chunk_inputs_for_ctx(*ctx.Model, inputs, targets, position_ids, src_row, B, T, T_full, base_pos);
        }
    };

    // Upload the FULL sequence's GRPO arrays once per micro-batch. Sample
    // ranges are global; the per-chunk kernel windows into them.
    run_work([inference_logprobs,
              advantages,
              loss_mask,
              sample_starts,
              sample_ends,
              sample_count,
              temperatures,
              teacher_logprobs,
              T_full,
              zero_metrics = (mTrainMicroStep == 0),
              B = this->B](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("step_grpo_native_chunked: model is not a DslModel");
        }
        const int gpu_rank = ctx.Communicator->local_rank();
        const int gpu_ep_size = ctx.Communicator->ep_size();
        const int src_row = host_batch_row_for_local_rank(gpu_rank, gpu_ep_size);
        const float* temps_for_this_gpu = nullptr;
        if (temperatures) {
            temps_for_this_gpu = temperatures + static_cast<std::ptrdiff_t>(src_row) * B * T_full;
        }
        dsl_model->grpo_native_upload_full(inference_logprobs,
                                           advantages,
                                           loss_mask,
                                           sample_starts,
                                           sample_ends,
                                           sample_count,
                                           static_cast<long>(B) * T_full,
                                           zero_metrics,
                                           temps_for_this_gpu,
                                           teacher_logprobs);
    });

    // The step's start-of-step work. Micro-step 0 normally does it, but here no window may get
    // micro-step 0: Phase B numbers its windows from the end (so the last one closes the step)
    // and skips unoccupied tail chunks, and Phase A is empty when one chunk is occupied. Without
    // this the LoRA gradients were never zeroed -- step 0 accumulated onto uninitialised memory
    // and every later step onto the previous step's gradients -- and the FP8 delayed-scaling
    // state was never initialised (#270).
    if (mTrainMicroStep == 0) {
        run_work([](sThreadContext& ctx) {
            auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!dsl_model) {
                throw std::runtime_error("step_grpo_native_chunked: model is not a DslModel");
            }
            dsl_model->begin_training_step();
        });
    }

    // Phase A — KV sweep: forward chunks left-to-right filling the per-layer
    // attention KV caches (saved-tensor persistence skipped).
    //
    // The LAST occupied chunk is excluded: its forward writes only state nobody
    // reads. Chunk-carry slots are keyed "state BEFORE chunk c" (ChunkGdnState /
    // ChunkConvState: chunk c-1 writes slot c; attention KV rows are per-chunk),
    // so chunk L's Phase-A outputs (KV rows L, states[L+1], tails[L+1]) have no
    // consumer — Phase B starts at L and re-forwards each chunk, rewriting its
    // own KV rows and saved tensors before its backward reads them. Skipping it
    // saves one full model pass (and under cpu_training one full weight stream)
    // per micro-batch: 1 of 3 sweeps for single-chunk bins.
    // SUROGATE_GRPO_FULL_KV_SWEEP=1 restores the full sweep (bisection escape).
    static const bool full_kv_sweep = std::getenv("SUROGATE_GRPO_FULL_KV_SWEEP") != nullptr;
    const int phase_a_chunks = full_kv_sweep ? chunks_occupied : chunks_occupied - 1;
    for (int c = 0; c < phase_a_chunks; ++c) {
        copy_chunk(c);
        const int micro_eff = mTrainMicroStep * seq_chunks + c;
        const long base_pos_a = static_cast<long>(c) * T;
        run_work([c, seq_chunks, micro_eff, base_pos_a, this](sThreadContext& ctx) {
            Tensor in = ctx.Model->get_input_buffer();
            Tensor pos = ctx.Model->get_position_ids_buffer();
            const auto meta = chunk_pack_meta_from_positions(pos.get<std::int32_t>(),
                                                            static_cast<int>(this->T), base_pos_a);
            ctx.Model->set_sequence_chunk(c, seq_chunks, &meta);
            set_chunk_replay_offset(ctx, base_pos_a, this->B);
            ctx.Model->forward_no_save(in, pos, *ctx.Communicator, micro_eff);
        });
    }

    // Phase B — reverse re-forward + windowed GRPO dloss + backward. dK/dV
    // accumulate across chunks exactly as in step_chunked.
    run_work([](sThreadContext& ctx) { ctx.Model->zero_sequence_chunk_dkv(); });
    const bool has_temps = temperatures != nullptr;
    const bool has_teacher = teacher_logprobs != nullptr;
    for (int c = chunks_occupied - 1; c >= 0; --c) {
        copy_chunk(c);
        const int micro_eff = mTrainMicroStep * seq_chunks + (seq_chunks - 1 - c);
        const long window_start = static_cast<long>(c) * T;
        run_work([c,
                  seq_chunks,
                  micro_eff,
                  accum_eff,
                  window_start,
                  sample_count,
                  loss_config,
                  has_temps,
                  has_teacher](sThreadContext& ctx) {
            auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!dsl_model) {
                throw std::runtime_error("step_grpo_native_chunked: model is not a DslModel");
            }
            Tensor in = ctx.Model->get_input_buffer();
            Tensor pos = ctx.Model->get_position_ids_buffer();
            Tensor tgt = ctx.Model->get_target_buffer();
            const auto meta = chunk_pack_meta_from_positions(pos.get<std::int32_t>(),
                                                            static_cast<int>(in.Sizes[1]), window_start);
            ctx.Model->set_sequence_chunk(c, seq_chunks, &meta);
            set_chunk_replay_offset(ctx, window_start, static_cast<int>(in.Sizes[0]));
            dsl_model->step_grpo_native_window(in,
                                               pos,
                                               tgt,
                                               window_start,
                                               sample_count,
                                               accum_eff,
                                               micro_eff,
                                               *ctx.Communicator,
                                               loss_config,
                                               has_temps,
                                               has_teacher);
        });
    }
    run_work([](sThreadContext& ctx) {
        ctx.Model->set_sequence_chunk(-1, 0);
        set_chunk_replay_offset(ctx, 0, 1);
    });
    ++mTrainMicroStep;
}

void MultiGPUPyTrainer::step_with_kd(const std::int32_t* inputs,
                                     const std::int32_t* targets,
                                     const std::int32_t* kd_ids,
                                     const float* kd_logprobs,
                                     const std::int32_t* position_ids,
                                     int top_k,
                                     float temperature,
                                     float kd_weight,
                                     float ce_weight,
                                     bool candidate_only,
                                     const std::string& candidate_objective) {
    refuse_value_head("step_with_kd");
    const auto objective = parse_candidate_objective(candidate_objective);
    if (objective != CandidateObjective::CrossEntropy &&
        (!candidate_only || !mLoRAConfig.has_value() || !mOptions.TrainingRecipe ||
         !mOptions.TrainingRecipe->is_fp8_hybrid())) {
        throw std::invalid_argument("candidate_objective brier/rps requires candidate_only, LoRA, and fp8_hybrid");
    }
    if (objective != CandidateObjective::CrossEntropy && mOptions.EPSize > 1) {
        throw std::invalid_argument("candidate_objective brier/rps does not support expert parallelism");
    }
    // Validate every rank's candidate rows before starting any worker/collective.
    if (candidate_only) {
        if (top_k < 2 || top_k > 1024 || temperature != 1.0f || kd_weight != 1.0f || ce_weight != 0.0f) {
            throw std::invalid_argument("candidate_only requires K in [2,1024], temperature=1, kd_weight=1, ce_weight=0");
        }
        const std::size_t rows = mContexts.size() * static_cast<std::size_t>(B) * T;
        validate_candidate_rows(targets, kd_ids, rows, top_k, mConfig->VocabSize, objective);
    }

    check_packed_documents("step_with_kd", position_ids, targets, nullptr);
    const int ep_size = std::max(1, mOptions.EPSize);
    for (int i = 0; i < (int)mContexts.size(); ++i) {
        auto& ctx = mContexts.at(i);
        if (!ctx.Model) {
            throw std::runtime_error(fmt::format("step_with_kd: ctx[{}].Model is null", i));
        }
        auto* ib = ctx.Model->get_input_buffer().get<std::int32_t>();
        auto* tb = ctx.Model->get_target_buffer().get<std::int32_t>();
        Tensor pos_buf = ctx.Model->get_position_ids_buffer();
        auto* pb = pos_buf.get<std::int32_t>();
        const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
        const std::size_t bt = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
        const int src_row = host_batch_row_for_local_rank(i, ep_size);

        std::memcpy(ib, inputs + src_row * B * T, B * T * sizeof(std::int32_t));
        std::memcpy(tb, targets + src_row * B * T, B * T * sizeof(std::int32_t));
        if (position_ids) {
            const auto* src = position_ids + static_cast<std::ptrdiff_t>(src_row) * static_cast<std::ptrdiff_t>(bt);
            for (int p = 0; p < pos_planes; ++p) {
                std::memcpy(pb + p * bt, src, bt * sizeof(std::int32_t));
            }
        } else {
            fill_sequential_position_ids(pb, pos_planes, B, T);
        }
    }

    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(
            fmt::format("step_with_kd: micro_step {} >= grad_accumulation {}", mTrainMicroStep, mGradAccumulation));
    }

    const dsl::KdLossConfig kd_config{
        .candidate_only = candidate_only,
        .candidate_objective = objective,
        .top_k = top_k,
        .temperature = temperature,
        .kd_weight = kd_weight,
        .ce_weight = ce_weight,
    };

    run_work([micro_idx = mTrainMicroStep,
              micro_batches = mGradAccumulation,
              kd_ids,
              kd_logprobs,
              kd_config,
              B = this->B,
              T = this->T](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("step_with_kd: model is not a DslModel");
        }

        Tensor inputs_tensor = ctx.Model->get_input_buffer();
        Tensor position_ids_tensor = ctx.Model->get_position_ids_buffer();
        Tensor targets_tensor = ctx.Model->get_target_buffer();

        const int gpu_rank = ctx.Communicator->local_rank();
        const int gpu_ep_size = ctx.Communicator->ep_size();
        const int src_row = host_batch_row_for_local_rank(gpu_rank, gpu_ep_size);
        const std::ptrdiff_t kd_stride = static_cast<std::ptrdiff_t>(B) * static_cast<std::ptrdiff_t>(T) *
                                         static_cast<std::ptrdiff_t>(kd_config.top_k);

        dsl_model->step_with_kd(inputs_tensor,
                                position_ids_tensor,
                                targets_tensor,
                                kd_ids + src_row * kd_stride,
                                kd_logprobs + src_row * kd_stride,
                                micro_batches,
                                micro_idx,
                                *ctx.Communicator,
                                kd_config);
    });

    ++mTrainMicroStep;
}

float MultiGPUPyTrainer::get_kd_loss() {
    float result = 0.0f;
    run_work([&result](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("get_kd_loss: model is not a DslModel");
        }
        // Consume on every rank so accumulators reset; report rank 0 only.
        const float kd_sum = dsl_model->consume_kd_loss_sum();
        if (ctx.Communicator->local_rank() != 0) {
            return;
        }
        auto& rs = dsl_model->get_run_state();
        int valid_tokens = 0;
        if (rs.ValidTokenCount.Data) {
            CUDA_CHECK(cudaMemcpy(&valid_tokens, rs.ValidTokenCount.Data, sizeof(int), cudaMemcpyDeviceToHost));
        }
        const int world_size = std::max(1, ctx.Communicator->world_size());
        const float avg_valid = valid_tokens > 0 ? static_cast<float>(valid_tokens) / world_size : 0.0f;
        result = avg_valid > 0.0f ? kd_sum / avg_valid : 0.0f;
    });
    return result;
}

std::unordered_map<std::string, float> MultiGPUPyTrainer::get_grpo_native_metrics() {
    std::unordered_map<std::string, float> result;
    run_work([&result](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("get_grpo_native_metrics: model is not a DslModel");
        }
        if (ctx.Communicator->local_rank() != 0) {
            return;
        }
        const auto metrics = dsl_model->consume_grpo_native_metrics();
        result = {
            {"policy_loss", metrics.policy_loss},
            {"mismatch_kl", metrics.mismatch_kl},
            {"masked_mismatch_kl", metrics.masked_mismatch_kl},
            {"unmasked_mismatch_kl", metrics.unmasked_mismatch_kl},
            {"is_masked", metrics.is_masked},
            {"is_masked_low", metrics.is_masked_low},
            {"is_masked_high", metrics.is_masked_high},
            {"teacher_kl", metrics.teacher_kl},
            {"keep_tokens", metrics.keep_tokens},
            {"total_tokens", metrics.total_tokens},
        };
    });
    return result;
}

void MultiGPUPyTrainer::step_dpo_native(const std::int32_t* inputs,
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
                                        DpoHostLayout layout) {
    refuse_value_head("step_dpo_native");
    const int ep_size = std::max(1, mOptions.EPSize);
    const int host_rows = std::max(1, (int)mContexts.size() / ep_size);
    if (layout.token_rows != 1 && layout.token_rows != host_rows) {
        throw std::invalid_argument(fmt::format(
            "step_dpo_native: per-token arrays have {} rows; expected 1 (shared) or {} (one per host batch row)",
            layout.token_rows,
            host_rows));
    }
    if (layout.sample_rows != 1 && layout.sample_rows != host_rows) {
        throw std::invalid_argument(fmt::format(
            "step_dpo_native: sample/pair arrays have {} rows; expected 1 (shared) or {} (one per host batch row)",
            layout.sample_rows,
            host_rows));
    }
    if (layout.token_len != 0 && layout.token_len != static_cast<long>(B) * static_cast<long>(T)) {
        throw std::invalid_argument(
            fmt::format("step_dpo_native: per-token arrays have {} elements per row; engine expects B*T = {}x{} = {}",
                        layout.token_len,
                        B,
                        T,
                        static_cast<long>(B) * static_cast<long>(T)));
    }
    if (layout.input_cols != 0 && layout.input_cols != static_cast<long>(T)) {
        throw std::invalid_argument(
            fmt::format("step_dpo_native: input_ids/targets have {} columns; engine expects T = {}",
                        layout.input_cols,
                        T));
    }
    if (layout.input_rows != 0 && layout.input_rows < static_cast<long>(host_rows) * static_cast<long>(B)) {
        throw std::invalid_argument(
            fmt::format("step_dpo_native: input_ids/targets have {} rows; engine consumes {} host rows x B = {}",
                        layout.input_rows,
                        host_rows,
                        static_cast<long>(host_rows) * static_cast<long>(B)));
    }
    check_packed_documents("step_dpo_native", position_ids, targets, nullptr);
    mDpoShardedRows = (layout.token_rows > 1);
    for (int i = 0; i < (int)mContexts.size(); ++i) {
        auto& ctx = mContexts.at(i);
        if (!ctx.Model) {
            throw std::runtime_error(fmt::format("step_dpo_native: ctx[{}].Model is null", i));
        }
        auto* ib = ctx.Model->get_input_buffer().get<std::int32_t>();
        auto* tb = ctx.Model->get_target_buffer().get<std::int32_t>();
        Tensor pos_buf = ctx.Model->get_position_ids_buffer();
        auto* pb = pos_buf.get<std::int32_t>();
        const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
        const std::size_t bt = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
        const int src_row = host_batch_row_for_local_rank(i, ep_size);

        std::memcpy(ib, inputs + src_row * B * T, B * T * sizeof(std::int32_t));
        std::memcpy(tb, targets + src_row * B * T, B * T * sizeof(std::int32_t));
        if (position_ids) {
            const auto* src = position_ids + static_cast<std::ptrdiff_t>(src_row) * static_cast<std::ptrdiff_t>(bt);
            for (int p = 0; p < pos_planes; ++p) {
                std::memcpy(pb + p * bt, src, bt * sizeof(std::int32_t));
            }
        } else {
            fill_sequential_position_ids(pb, pos_planes, B, T);
        }
    }

    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(
            fmt::format("step_dpo_native: micro_step {} >= grad_accumulation {}", mTrainMicroStep, mGradAccumulation));
    }

    const dsl::DpoNativeLossConfig loss_config{
        .loss_scale = loss_scale,
        .beta = beta,
        .length_norm = (length_norm != 0),
    };

    run_work([micro_idx = mTrainMicroStep,
              micro_batches = mGradAccumulation,
              ref_logprobs,
              loss_mask,
              sample_starts,
              sample_ends,
              sample_count,
              pair_chosen,
              pair_rejected,
              pair_count,
              loss_config,
              layout,
              B = this->B,
              T = this->T](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("step_dpo_native: model is not a DslModel");
        }

        Tensor inputs_tensor = ctx.Model->get_input_buffer();
        Tensor position_ids_tensor = ctx.Model->get_position_ids_buffer();
        Tensor targets_tensor = ctx.Model->get_target_buffer();

        const int gpu_rank = ctx.Communicator->local_rank();
        const int gpu_ep_size = ctx.Communicator->ep_size();
        const int src_row = host_batch_row_for_local_rank(gpu_rank, gpu_ep_size);
        const std::ptrdiff_t token_offset = static_cast<std::ptrdiff_t>(src_row) * B * T;

        const float* ref_row = ref_logprobs;
        const std::uint8_t* loss_mask_row = loss_mask;
        if (layout.token_rows > 1) {
            ref_row += token_offset;
            loss_mask_row += token_offset;
        }
        const std::int32_t* starts_row = sample_starts;
        const std::int32_t* ends_row = sample_ends;
        const std::int32_t* pair_chosen_row = pair_chosen;
        const std::int32_t* pair_rejected_row = pair_rejected;
        int row_sample_count = sample_count;
        int row_pair_count = pair_count;
        if (layout.sample_rows > 1) {
            starts_row += static_cast<std::ptrdiff_t>(src_row) * sample_count;
            ends_row += static_cast<std::ptrdiff_t>(src_row) * sample_count;
            int n = 0;
            while (n < sample_count && starts_row[n] >= 0 && ends_row[n] >= 0) {
                ++n;
            }
            row_sample_count = n;
            // Pair rows share the sample-row stride; entries are padded with -1.
            pair_chosen_row += static_cast<std::ptrdiff_t>(src_row) * pair_count;
            pair_rejected_row += static_cast<std::ptrdiff_t>(src_row) * pair_count;
            int p = 0;
            while (p < pair_count && pair_chosen_row[p] >= 0 && pair_rejected_row[p] >= 0) {
                ++p;
            }
            row_pair_count = p;
        }

        dsl_model->step_dpo_native(inputs_tensor,
                                   position_ids_tensor,
                                   targets_tensor,
                                   ref_row,
                                   loss_mask_row,
                                   starts_row,
                                   ends_row,
                                   row_sample_count,
                                   pair_chosen_row,
                                   pair_rejected_row,
                                   row_pair_count,
                                   micro_batches,
                                   micro_idx,
                                   *ctx.Communicator,
                                   loss_config);
    });

    ++mTrainMicroStep;
}

std::unordered_map<std::string, float> MultiGPUPyTrainer::get_dpo_native_metrics() {
    std::vector<dsl::DpoNativeMetrics> per_rank(mContexts.size());
    run_work([&per_rank](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("get_dpo_native_metrics: model is not a DslModel");
        }
        per_rank.at(static_cast<std::size_t>(ctx.Communicator->local_rank())) = dsl_model->consume_dpo_native_metrics();
    });

    // Sharded layout: each data-parallel rank saw a distinct slice of pairs, so
    // combine means weighted by each rank's pair count. Replicated layout: every
    // rank is identical, take rank 0.
    const int ep_size = std::max(1, mOptions.EPSize);
    dsl::DpoNativeMetrics agg;
    if (mDpoShardedRows) {
        float total_pairs = 0.0f;
        for (int r = 0; r < (int)per_rank.size(); r += ep_size) {
            const auto& m = per_rank[static_cast<std::size_t>(r)];
            const float w = std::max(m.pair_count, 0.0f);
            agg.loss += m.loss * w;
            agg.accuracy += m.accuracy * w;
            agg.margin += m.margin * w;
            total_pairs += m.pair_count;
        }
        const float denom = std::max(total_pairs, 1.0f);
        agg.loss /= denom;
        agg.accuracy /= denom;
        agg.margin /= denom;
        agg.pair_count = total_pairs;
    } else {
        agg = per_rank.at(0);
    }

    return {
        {"dpo_loss", agg.loss},
        {"dpo_accuracy", agg.accuracy},
        {"dpo_margin", agg.margin},
        {"dpo_pairs", agg.pair_count},
    };
}
std::vector<float> MultiGPUPyTrainer::compute_ref_logprobs_dpo(const std::int32_t* inputs,
                                                               const std::int32_t* targets,
                                                               const std::int32_t* position_ids,
                                                               int input_rows) {
    const int ep_size = std::max(1, mOptions.EPSize);
    const int engine_host_rows = std::max(1, (int)mContexts.size() / ep_size);
    if (input_rows % B != 0) {
        throw std::invalid_argument(
            fmt::format("compute_ref_logprobs_dpo: input_rows {} not a multiple of B {}", input_rows, B));
    }
    const int host_rows = input_rows / B;
    if (host_rows != engine_host_rows) {
        throw std::invalid_argument(fmt::format("compute_ref_logprobs_dpo: inputs have {} host rows; engine consumes "
                                                "{} (one B-block per data-parallel rank)",
                                                host_rows,
                                                engine_host_rows));
    }
    check_packed_documents("compute_ref_logprobs_dpo", position_ids, targets, nullptr);
    const std::size_t bt = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);

    for (int i = 0; i < (int)mContexts.size(); ++i) {
        auto& ctx = mContexts.at(i);
        if (!ctx.Model) {
            throw std::runtime_error(fmt::format("compute_ref_logprobs_dpo: ctx[{}].Model is null", i));
        }
        auto* ib = ctx.Model->get_input_buffer().get<std::int32_t>();
        auto* tb = ctx.Model->get_target_buffer().get<std::int32_t>();
        Tensor pos_buf = ctx.Model->get_position_ids_buffer();
        auto* pb = pos_buf.get<std::int32_t>();
        const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
        const int src_row = host_batch_row_for_local_rank(i, ep_size);

        std::memcpy(ib, inputs + static_cast<std::ptrdiff_t>(src_row) * B * T, B * T * sizeof(std::int32_t));
        std::memcpy(tb, targets + static_cast<std::ptrdiff_t>(src_row) * B * T, B * T * sizeof(std::int32_t));
        if (position_ids) {
            const auto* src = position_ids + static_cast<std::ptrdiff_t>(src_row) * static_cast<std::ptrdiff_t>(bt);
            for (int p = 0; p < pos_planes; ++p) {
                std::memcpy(pb + p * bt, src, bt * sizeof(std::int32_t));
            }
        } else {
            fill_sequential_position_ids(pb, pos_planes, B, T);
        }
    }

    std::vector<float> result(static_cast<std::size_t>(host_rows) * bt, 0.0f);
    run_work([&result, ep_size, bt, B = this->B, T = this->T](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("compute_ref_logprobs_dpo: model is not a DslModel");
        }
        const int gpu_rank = ctx.Communicator->local_rank();
        const int gpu_ep_size = ctx.Communicator->ep_size();
        // Within an EP group every rank holds the same host row; only the group's
        // first rank writes it back so distinct rows don't race or duplicate.
        if (gpu_ep_size > 1 && (gpu_rank % gpu_ep_size) != 0) {
            (void)dsl_model->compute_ref_logprobs(ctx.Model->get_input_buffer(),
                                                  ctx.Model->get_position_ids_buffer(),
                                                  ctx.Model->get_target_buffer(),
                                                  *ctx.Communicator);
            return;
        }
        const int src_row = host_batch_row_for_local_rank(gpu_rank, gpu_ep_size);
        auto logprobs = dsl_model->compute_ref_logprobs(ctx.Model->get_input_buffer(),
                                                        ctx.Model->get_position_ids_buffer(),
                                                        ctx.Model->get_target_buffer(),
                                                        *ctx.Communicator);
        std::copy(logprobs.begin(), logprobs.end(), result.begin() + static_cast<std::ptrdiff_t>(src_row) * bt);
    });
    return result;
}

std::vector<float> MultiGPUPyTrainer::forward_for_grpo(const std::int32_t* inputs,
                                                       const std::int32_t* targets,
                                                       const std::int32_t* position_ids,
                                                       const float* temperatures,
                                                       int position_planes,
                                                       std::size_t position_plane_stride) {
    check_packed_documents("forward_for_grpo", position_ids, targets, nullptr);
    // Distribute inputs, targets, and position_ids to each GPU's CPU-side buffers.
    const int ep_size = std::max(1, mOptions.EPSize);
    for (int i = 0; i < (int)mContexts.size(); ++i) {
        auto& ctx = mContexts.at(i);
        if (!ctx.Model) {
            throw std::runtime_error(fmt::format("forward_for_grpo: ctx[{}].Model is null", i));
        }
        auto* ib = ctx.Model->get_input_buffer().get<std::int32_t>();
        auto* tb = ctx.Model->get_target_buffer().get<std::int32_t>();
        Tensor pos_buf = ctx.Model->get_position_ids_buffer();
        auto* pb = pos_buf.get<std::int32_t>();
        const int pos_planes = (pos_buf.Rank == 3) ? static_cast<int>(pos_buf.Sizes[0]) : 1;
        const std::size_t bt = static_cast<std::size_t>(B) * static_cast<std::size_t>(T);
        const int src_row = host_batch_row_for_local_rank(i, ep_size);

        std::memcpy(ib, inputs + src_row * B * T, B * T * sizeof(std::int32_t));
        std::memcpy(tb, targets + src_row * B * T, B * T * sizeof(std::int32_t));
        if (position_ids) {
            copy_position_planes(pos_buf, position_ids, position_planes, position_plane_stride, src_row, bt);
        } else {
            fill_sequential_position_ids(pb, pos_planes, B, T);
        }
    }

    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(
            fmt::format("forward_for_grpo: micro_step {} >= grad_accumulation {}", mTrainMicroStep, mGradAccumulation));
    }

    std::vector<float> result;
    run_work([&result,
              micro_idx = mTrainMicroStep,
              micro_batches = mGradAccumulation,
              temperatures,
              B = this->B,
              T = this->T](sThreadContext& ctx) {
        auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        if (!dsl_model) {
            throw std::runtime_error("forward_for_grpo: model is not a DslModel");
        }

        Tensor inputs_tensor = ctx.Model->get_input_buffer();
        Tensor position_ids_tensor = ctx.Model->get_position_ids_buffer();
        Tensor targets_tensor = ctx.Model->get_target_buffer();

        const int gpu_rank = ctx.Communicator->local_rank();
        const int gpu_ep_size = ctx.Communicator->ep_size();
        const int src_row = host_batch_row_for_local_rank(gpu_rank, gpu_ep_size);
        const float* temps_for_this_gpu = nullptr;
        if (temperatures) {
            temps_for_this_gpu = temperatures + static_cast<std::ptrdiff_t>(src_row) * B * T;
        }

        auto logprobs = dsl_model->forward_for_grpo(inputs_tensor,
                                                    position_ids_tensor,
                                                    targets_tensor,
                                                    micro_batches,
                                                    micro_idx,
                                                    *ctx.Communicator,
                                                    temps_for_this_gpu);
        if (ctx.Communicator->local_rank() == 0) {
            result = std::move(logprobs);
        }
    });
    // Don't increment mTrainMicroStep — that happens in backward_grpo.
    return result;
}

void MultiGPUPyTrainer::backward_grpo(const float* per_token_grads) {
    if (mValueHeadOn && world_size() > 1) {
        // The LoRA gradients of a data-parallel step are averaged over the ranks; the head's dL/dw is summed by
        // take_value_head_grad (right for dispatch-PP, where only the loss stage holds it).
        throw std::invalid_argument("backward_grpo: value-head mode trains on one GPU or under dispatch-PP, not data-parallel");
    }
    if (mTrainMicroStep >= mGradAccumulation) {
        throw std::runtime_error(
            fmt::format("backward_grpo: micro_step {} >= grad_accumulation {}", mTrainMicroStep, mGradAccumulation));
    }

    run_work(
        [micro_idx = mTrainMicroStep, micro_batches = mGradAccumulation, per_token_grads, B = this->B, T = this->T](
            sThreadContext& ctx) {
            auto* dsl_model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!dsl_model) {
                throw std::runtime_error("backward_grpo: model is not a DslModel");
            }

            Tensor inputs_tensor = ctx.Model->get_input_buffer();
            Tensor targets_tensor = ctx.Model->get_target_buffer();

            const int gpu_rank = ctx.Communicator->local_rank();
            const int gpu_ep_size = ctx.Communicator->ep_size();
            const int src_row = host_batch_row_for_local_rank(gpu_rank, gpu_ep_size);
            const float* grads_for_this_gpu = per_token_grads + static_cast<std::ptrdiff_t>(src_row) * B * T;

            dsl_model->backward_grpo(inputs_tensor,
                                     targets_tensor,
                                     grads_for_this_gpu,
                                     micro_batches,
                                     micro_idx,
                                     *ctx.Communicator);
        });

    ++mTrainMicroStep;
}

std::vector<float> MultiGPUPyTrainer::get_token_losses(int gpu_id) {
    std::vector<float> result;
    run_work(
        [&result](sThreadContext& ctx) {
            auto& rs = ctx.Model->get_run_state();
            if (!rs.Losses.Data) {
                return;
            }
            result.resize(static_cast<std::size_t>(rs.Losses.nelem()));
            CUDA_CHECK(cudaMemcpyAsync(result.data(),
                                       rs.Losses.Data,
                                       result.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       rs.MainStream));
            CUDA_CHECK(cudaStreamSynchronize(rs.MainStream));
        },
        gpu_id);
    return result;
}

int MultiGPUPyTrainer::get_valid_token_count(int gpu_id) {
    int result = 0;
    run_work(
        [&result](sThreadContext& ctx) {
            auto& rs = ctx.Model->get_run_state();
            if (!rs.ValidTokenCount.Data) {
                result = 0;
                return;
            }
            CUDA_CHECK(
                cudaMemcpyAsync(&result, rs.ValidTokenCount.Data, sizeof(int), cudaMemcpyDeviceToHost, rs.MainStream));
            CUDA_CHECK(cudaStreamSynchronize(rs.MainStream));
        },
        gpu_id);
    return result;
}
