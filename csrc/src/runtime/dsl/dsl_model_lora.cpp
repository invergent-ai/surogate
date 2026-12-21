// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// DSL model LoRA implementation (training, checkpointing, optimizers).

#include "runtime/dsl/dsl_model.h"
#include "runtime/dsl/dsl_model_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "runtime/dsl/dsl_run_state.h"
#include "runtime/lora/lora_checkpoint_plan.h"
#include "runtime/lora/lora_utils.h"
#include "runtime/lora/lora_model_utils.h"
#include "runtime/optimizers/adamw.h"
#include "runtime/optimizers/flash_adamw_8bit.h"
#include "runtime/optimizers/normuon.h"
#include "runtime/core/fp8_scaling_state.h"
#include "kernels/kernels.h"
#include "utilities/comm.h"
#include "utilities/safetensors.h"

#include <cuda_bf16.h>
#include <cmath>

namespace dsl {

// LoRA adapter export/import

void DslModel::export_adapter(const std::string& directory,
                              NCCLCommunicator& comm,
                              const std::string& base_model_path,
                              std::optional<ETensorDType> dtype) {
    if (!lora_enabled()) return;
    namespace fs = std::filesystem;
    fs::path dir(directory);
    if (comm.rank() == 0) {
        fs::create_directories(dir);
    }
    comm.barrier();
    mLoRAWeights->export_to_file((dir / "adapter_model.safetensors").string(), comm, dtype);
    if (comm.rank() == 0) {
        nlohmann::json adapter_config;
        adapter_config["base_model_name_or_path"] = base_model_path;
        adapter_config["peft_type"] = "LORA";
        adapter_config["task_type"] = "CAUSAL_LM";
        adapter_config["r"] = mLoRAConfig->rank;
        adapter_config["lora_alpha"] = mLoRAConfig->alpha;
        adapter_config["lora_dropout"] = mLoRAConfig->dropout;
        adapter_config["fan_in_fan_out"] = false;
        adapter_config["bias"] = "none";
        adapter_config["use_rslora"] = mLoRAConfig->use_rs_lora;
        adapter_config["target_modules"] = modules::detail::targets_to_peft_names(*mLoRAConfig);
        if (mLoRAConfig->routed_expert_rank() != mLoRAConfig->rank && mModelConfig.NumExperts > 0) {
            // PEFT matches rank_pattern keys as `(.*\.)?(key)$` against each module's full name: the routed
            // experts' `experts.<e>.<proj>` (not the shared expert's `shared_experts.<proj>`). One lora_alpha.
            adapter_config["rank_pattern"] = {
                {R"(experts\.\d+\.(gate_proj|up_proj|down_proj|gate_up_proj))", mLoRAConfig->routed_expert_rank()}};
        }
        if (!mNemoChonkBlocks.empty()) {
            // NemoChonk: tensors carry the release's module names (no base_model prefix). target_modules lists their
            // leaf names (PEFT matches a module whose name ends in one); the routed experts' rank pattern names
            // experts.<e>.w1 / w2 (not the shared expert's shared_experts.w1 / w2); nemochonk_blocks gives each block's
            // [mixer sublayer, FFN sublayer] (-1: no FFN), the layout the names were built from.
            std::set<std::string> targets;
            mLoRAWeights->iterate_tensors([&](const std::string& name, const TensorShard&) {
                const auto end = name.find(".lora_");
                if (end == std::string::npos) return;
                const std::string module = name.substr(0, end);
                const auto dot = module.rfind('.');
                targets.insert(dot == std::string::npos ? module : module.substr(dot + 1));
            });
            adapter_config["target_modules"] = targets;
            if (mLoRAConfig->routed_expert_rank() != mLoRAConfig->rank && mModelConfig.NumExperts > 0) {
                adapter_config["rank_pattern"] = {{R"(experts\.\d+\.(w1|w2))", mLoRAConfig->routed_expert_rank()}};
            }
            adapter_config["nemochonk_blocks"] = mNemoChonkBlocks;
        }
        if (mModelConfig.ModelTypeName == "glm5_next") {
            std::set<std::string> targets;
            mLoRAWeights->iterate_tensors([&](const std::string& name, const TensorShard&) {
                constexpr std::string_view prefix = "base_model.model.";
                auto end = name.find(".lora_");
                if (name.starts_with(prefix) && end != std::string::npos)
                    targets.insert(name.substr(prefix.size(), end - prefix.size()));
            });
            adapter_config["target_modules"] = targets;
        }
        std::ofstream config_file(dir / "adapter_config.json");
        config_file << adapter_config.dump(2);
    }
}

void DslModel::import_adapter(const std::string& file_name, NCCLCommunicator& comm) {
    reset_decode_state();
    if (!lora_enabled()) return;
    mLoRAWeights->import_from_file(file_name, comm);
}

// LoRA checkpoint save/load

namespace {
/// The optimizer state file of a LoRA checkpoint, without extension: one shared file, or one per rank when the
/// adapters are dispatch-PP stage-local (each rank's state covers only its own stages' layers).
std::string lora_optimizer_file_stem(bool per_rank, int rank) {
    return per_rank ? fmt::format("lora_optimizer.rank{}", rank) : std::string("lora_optimizer");
}
}  // namespace

void DslModel::save_lora_checkpoint(const std::string& checkpoint_dir, NCCLCommunicator& comm) {
    if (!lora_enabled()) return;
    namespace fs = std::filesystem;

    // dispatch-PP stage-local adapters: each rank's optimizer state covers its own stages' layers, one file per rank.
    const bool per_rank = mLoRAWeights && mLoRAWeights->stage_local();
    const std::string opt_stem = lora_optimizer_file_stem(per_rank, comm.rank());
    const bool write_meta = per_rank || comm.rank() == 0;
    // Decided over every GPU together: the shared file's writer is a collective of all of them, but with replicated
    // dispatch-PP adapters only GPU 0 runs the optimizer, so only GPU 0 holds state (until a checkpoint load gives it
    // to every GPU). A collective entered by GPU 0 alone left the others behind and read their unset writers.
    const int live_here = (mLoRAAdamWState && (mLoRAAdamWState->initialized || mLoRAAdamWState->values_restored)) ||
                          (mLoRAAdamW8BitState &&
                           (mLoRAAdamW8BitState->initialized || mLoRAAdamW8BitState->values_restored)) ||
                          (mLoRANorMuonState && (mLoRANorMuonState->initialized || mLoRANorMuonState->values_restored))
                              ? 1
                              : 0;
    const auto plan = modules::lora_optimizer_write(per_rank, comm.host_all_gather(live_here), comm.rank());
    auto write_state = [&](ITensorContainer& container) {
        const std::string file = (fs::path(checkpoint_dir) / (opt_stem + ".safetensors")).string();
        if (plan == modules::LoRAOptimizerWrite::Collective) {
            write_safetensors(file, container, comm);
        } else {
            write_safetensors(file, container);  // OwnFile / RootAlone: this GPU alone
        }
    };
    // Decided (and any refusal raised) before anything is written: no partial checkpoint directory.
    export_adapter(checkpoint_dir, comm);
    if (plan == modules::LoRAOptimizerWrite::Skip) {
        comm.barrier();
        return;
    }

    if (mLoRAAdamWState && (mLoRAAdamWState->initialized || mLoRAAdamWState->values_restored)) {
        internal::LoRAAdamWStateContainer container(mLoRAAdamWState.get());
        write_state(container);
        if (write_meta) {
            nlohmann::json meta = {{"optimizer_type", "adamw"},
                                   {"total_params", mLoRAAdamWState->total_params},
                                   {"num_tensors", mLoRAAdamWState->num_tensors}};
            if (optimizer_step_known()) meta["optimizer_step"] = recorded_optimizer_step();
            std::ofstream(fs::path(checkpoint_dir) / (opt_stem + ".json")) << meta.dump(2);
        }
    } else if (mLoRAAdamW8BitState && (mLoRAAdamW8BitState->initialized || mLoRAAdamW8BitState->values_restored)) {
        internal::LoRAAdamW8BitStateContainer container(mLoRAAdamW8BitState.get());
        write_state(container);

        if (write_meta) {
            nlohmann::json opt_meta;
            opt_meta["optimizer_type"] = "adamw_8bit";
            opt_meta["total_params"] = mLoRAAdamW8BitState->total_params;
            opt_meta["num_groups"] = mLoRAAdamW8BitState->num_groups;
            opt_meta["num_tensors"] = mLoRAAdamW8BitState->num_tensors;
            if (optimizer_step_known()) opt_meta["optimizer_step"] = recorded_optimizer_step();
            std::ofstream meta_file(fs::path(checkpoint_dir) / (opt_stem + ".json"));
            meta_file << opt_meta.dump(2);
        }
    } else if (mLoRANorMuonState && (mLoRANorMuonState->initialized || mLoRANorMuonState->values_restored)) {
        internal::LoRANorMuonStateContainer container(mLoRANorMuonState.get());
        write_state(container);

        if (write_meta) {
            nlohmann::json opt_meta;
            opt_meta["optimizer_type"] = "normuon";
            opt_meta["total_params"] = mLoRANorMuonState->total_params;
            opt_meta["state_elems"] = mLoRANorMuonState->state_elems;
            opt_meta["num_blocks"] = mLoRANorMuonState->num_blocks;
            nlohmann::json shapes = nlohmann::json::array();
            for (const auto& shape : mLoRANorMuonState->variance_shapes) {
                shapes.push_back({shape.first, shape.second});
            }
            opt_meta["variance_shapes"] = shapes;
            if (optimizer_step_known()) opt_meta["optimizer_step"] = recorded_optimizer_step();
            std::ofstream meta_file(fs::path(checkpoint_dir) / (opt_stem + ".json"));
            meta_file << opt_meta.dump(2);
        }
    }

    comm.barrier();
}

void DslModel::restart_lora_optimizer(NCCLCommunicator& comm, const char* why) {
    // Moments from this process's earlier steps or from an earlier checkpoint load, on any GPU (with replicated
    // dispatch-PP adapters only one GPU runs the optimizer): every GPU refuses together.
    const bool live_here = (mLoRAAdamWState && (mLoRAAdamWState->initialized || mLoRAAdamWState->values_restored)) ||
                           (mLoRAAdamW8BitState && (mLoRAAdamW8BitState->initialized || mLoRAAdamW8BitState->values_restored)) ||
                           (mLoRANorMuonState && (mLoRANorMuonState->initialized || mLoRANorMuonState->values_restored));
    bool live = false;
    for (const int l : comm.host_all_gather(live_here ? 1 : 0)) {
        live = live || l != 0;
    }
    if (live) {
        // The moments of this process's earlier steps would carry over into a "fresh" start.
        throw std::runtime_error(fmt::format("LoRA checkpoint load: the optimizer has to restart ({}), but this "
                                             "trainer already holds optimizer state; load the checkpoint into a fresh "
                                             "trainer",
                                             why));
    }
    set_loaded_optimizer_step(1);
}

const char* DslModel::lora_optimizer_reset_refusal() const noexcept {
    if (!lora_enabled()) {
        return "the model has no LoRA adapters";
    }
    if (mLoRANorMuonState && (mLoRANorMuonState->initialized || mLoRANorMuonState->values_restored)) {
        return "NorMuon state is not supported";
    }
    return nullptr;
}

void DslModel::reset_lora_optimizer() {
    if (const char* why = lora_optimizer_reset_refusal()) {
        throw std::runtime_error(std::string("reset_lora_optimizer: ") + why);
    }
    cudaStream_t stream = mRunState->MainStream;
    // Moments already allocated are zeroed in place (the same values the first update would start from); states not
    // allocated yet start at zero at their first update anyway.
    if (mLoRAAdamWState && mLoRAAdamWState->state1.Data) {
        auto& state = *mLoRAAdamWState;
        CUDA_CHECK(cudaMemsetAsync(state.state1.Data, 0, state.total_params * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(state.state2.Data, 0, state.total_params * sizeof(float), stream));
    }
    if (mLoRAAdamWState) {
        mLoRAAdamWState->values_restored = false;
    }
    if (mLoRAAdamW8BitState && mLoRAAdamW8BitState->state1.Data) {
        auto& state = *mLoRAAdamW8BitState;
        optimizers::init_flash_adamw8bit_state(reinterpret_cast<signed char*>(state.state1.Data),
                                               reinterpret_cast<unsigned char*>(state.state2.Data),
                                               state.scales1.template get<float>(),
                                               state.scales2.template get<float>(),
                                               state.total_params,
                                               stream);
    }
    if (mLoRAAdamW8BitState) {
        mLoRAAdamW8BitState->values_restored = false;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    set_loaded_optimizer_step(1);
}

void DslModel::set_loaded_optimizer_step(int next) {
    mOptStepNext = next;
    mOptStepOffset = 0;
    mOptStepLast = 0;
}

int DslModel::effective_optimizer_step(int step) {
    if (mOptStepNext > 0) {
        mOptStepOffset = step - mOptStepNext;
        mOptStepNext = 0;
    }
    return std::max(1, step - mOptStepOffset);
}

void DslModel::note_optimizer_step(int effective_step) {
    mOptStepLast = effective_step;
}

int DslModel::recorded_optimizer_step() const {
    return mOptStepNext > 0 ? mOptStepNext - 1 : mOptStepLast;
}

bool DslModel::optimizer_step_known() const {
    // A pending count (after a load, a restart or a reset; 0 = the next update is step 1) or an update that ran.
    return mOptStepNext > 0 || mOptStepLast > 0;
}

namespace {
/// (parameters, tensors) of the adapter this trainer holds, in the optimizers' own count.
template <typename Weights>
std::pair<std::size_t, int> lora_optimizer_geometry(Weights& weights, int num_layers) {
    std::size_t params = 0;
    int tensors = 0;
    for (int l = 0; l < num_layers; ++l) {
        modules::for_each_lora_layer_weight(weights.get_master_block(l, nullptr), [&](auto, auto& layer) {
            for (const auto* t : {&layer.A, &layer.B}) {
                if (!t->Data) continue;
                params += t->nelem();
                ++tensors;
            }
        });
    }
    return {params, tensors};
}

void require_optimizer_geometry(const char* optimizer, std::size_t saved_params, long saved_tensors,
                                std::pair<std::size_t, int> current) {
    if (saved_params == current.first && (saved_tensors < 0 || saved_tensors == current.second)) return;
    throw std::runtime_error(fmt::format(
        "LoRA {} checkpoint geometry does not match the adapter: the checkpoint's optimizer state covers {} "
        "parameters in {} tensors, this trainer's adapter has {} in {}. Resume with the lora_target_modules "
        "(and rank) the checkpoint was trained with",
        optimizer, saved_params, saved_tensors, current.first, current.second));
}
}  // namespace

void DslModel::load_lora_checkpoint(const std::string& checkpoint_dir, NCCLCommunicator& comm) {
    reset_decode_state();
    if (!lora_enabled()) return;
    namespace fs = std::filesystem;

    fs::path adapter_file = fs::path(checkpoint_dir) / "adapter_model.safetensors";
    const bool imported = fs::exists(adapter_file);
    if (imported) {
        import_adapter(adapter_file.string(), comm);
    }

    // A checkpoint from before the shared expert's gate_proj took an adapter: its optimizer state has no moments for
    // that adapter, so it cannot be laid onto this one. The adapter itself was restored (the new shared gate starts
    // fresh with B = 0); Adam restarts fresh, as for EP-sharded experts below. Decided over all GPUs together: with
    // stage-local adapters a GPU sees only its own layers.
    const int filled_here = (imported && mLoRAWeights && mLoRAWeights->shared_gate_filled()) ? 1 : 0;
    bool filled_anywhere = false;
    for (const int f : comm.host_all_gather(filled_here)) {
        filled_anywhere = filled_anywhere || f != 0;
    }
    if (filled_anywhere) {
        restart_lora_optimizer(comm, "the checkpoint predates the shared-expert gate_proj adapter");
        if (comm.rank() == 0) {
            fprintf(stderr,
                    "[lora] checkpoint '%s' predates the shared-expert gate_proj adapter: skipping optimizer state "
                    "restore (Adam restarts fresh: zero moments, bias correction from step 1)\n",
                    checkpoint_dir.c_str());
        }
        comm.barrier();
        return;
    }

    if (mLoRAWeights && mLoRAWeights->has_ep_local_grouped()) {
        // Expert adapters (and their optimizer moments) are EP-sharded per rank,
        // but the optimizer state file holds only rank 0's flat blob — loading it
        // would corrupt the other ranks' moments. Restart the optimizer instead.
        restart_lora_optimizer(comm, "EP-sharded expert adapters");
        if (comm.rank() == 0) {
            fprintf(stderr,
                    "[lora] EP-sharded expert adapters: skipping optimizer state restore "
                    "(Adam restarts fresh: zero moments, bias correction from step 1)\n");
        }
        comm.barrier();
        return;
    }

    const std::string opt_stem =
        lora_optimizer_file_stem(mLoRAWeights && mLoRAWeights->stage_local(), comm.rank());
    fs::path opt_file = fs::path(checkpoint_dir) / (opt_stem + ".safetensors");
    fs::path opt_meta_file = fs::path(checkpoint_dir) / (opt_stem + ".json");
    // A checkpoint without optimizer state (saved before the first update): Adam restarts fresh. Decided over all
    // GPUs together, so every GPU reaches the closing barrier; with per-rank files, a partial set is refused.
    const int missing_here = (fs::exists(opt_file) && fs::exists(opt_meta_file)) ? 0 : 1;
    const auto missing_all = comm.host_all_gather(missing_here);
    const auto missing = std::count(missing_all.begin(), missing_all.end(), 1);
    if (missing > 0) {
        if (missing != static_cast<std::ptrdiff_t>(missing_all.size())) {
            throw std::runtime_error(fmt::format("LoRA checkpoint '{}': {} of {} GPUs have no optimizer state file",
                                                 checkpoint_dir, missing, missing_all.size()));
        }
        restart_lora_optimizer(comm, "the checkpoint has no optimizer state");
        if (comm.rank() == 0) {
            fprintf(stderr,
                    "[lora] checkpoint '%s' has no optimizer state: Adam restarts fresh (zero moments, bias correction "
                    "from step 1)\n",
                    checkpoint_dir.c_str());
        }
        comm.barrier();
        return;
    }

    std::ifstream meta_stream(opt_meta_file);
    nlohmann::json opt_meta = nlohmann::json::parse(meta_stream);
    std::string optimizer_type = opt_meta["optimizer_type"].get<std::string>();

    const auto current = lora_optimizer_geometry(*mLoRAWeights, mModelConfig.NumLayers);
    if (optimizer_type == "adamw") {
        require_optimizer_geometry("AdamW", opt_meta.at("total_params").get<size_t>(),
                                   opt_meta.at("num_tensors").get<int>(), current);
        if (!mLoRAAdamWState) mLoRAAdamWState = std::make_unique<modules::LoRAAdamWState>();
        auto& state = *mLoRAAdamWState;
        const auto total_params = opt_meta.at("total_params").get<size_t>();
        const auto num_tensors = opt_meta.at("num_tensors").get<int>();
        if (state.initialized && (state.total_params != total_params || state.num_tensors != num_tensors))
            throw std::runtime_error("LoRA AdamW checkpoint geometry does not match the adapter");
        state.total_params = total_params;
        state.num_tensors = num_tensors;
        if (!state.state1.Data) {
            state.state1 =
                mAllocator->allocate(ETensorDType::FP32, "lora_adamw_state1", {static_cast<long>(total_params)});
            state.state2 =
                mAllocator->allocate(ETensorDType::FP32, "lora_adamw_state2", {static_cast<long>(total_params)});
        }
        internal::LoRAAdamWStateContainer container(&state);
        load_safetensors(opt_file.string(), container, /*allow_cast=*/false);
        state.values_restored = true;
    } else if (optimizer_type == "adamw_8bit") {
        require_optimizer_geometry("AdamW 8-bit", opt_meta.at("total_params").get<size_t>(),
                                   opt_meta.at("num_tensors").get<int>(), current);
        if (!mLoRAAdamW8BitState) {
            mLoRAAdamW8BitState = std::make_unique<modules::LoRAAdamW8BitState>();
        }
        auto& state = *mLoRAAdamW8BitState;
        state.total_params = opt_meta["total_params"].get<size_t>();
        state.num_groups = opt_meta["num_groups"].get<size_t>();
        state.num_tensors = opt_meta["num_tensors"].get<int>();

        if (!state.state1.Data) {
            state.state1 = mAllocator->allocate(ETensorDType::BYTE,
                                                "lora_adamw8bit_state1",
                                                {static_cast<long>(state.total_params)});
            state.state2 = mAllocator->allocate(ETensorDType::BYTE,
                                                "lora_adamw8bit_state2",
                                                {static_cast<long>(state.total_params)});
            state.scales1 = mAllocator->allocate(ETensorDType::FP32,
                                                 "lora_adamw8bit_scales1",
                                                 {static_cast<long>(state.num_groups)});
            state.scales2 = mAllocator->allocate(ETensorDType::FP32,
                                                 "lora_adamw8bit_scales2",
                                                 {static_cast<long>(state.num_groups)});
        }

        internal::LoRAAdamW8BitStateContainer container(&state);
        // Checkpoints from before the FP32 scales hold them in FP16; the cast widens those exactly. The moments are
        // bytes in both, so nothing else is cast.
        load_safetensors(opt_file.string(), container, /*allow_cast=*/true);
        state.values_restored = true;

        // Those FP16 scales rounded to 0 below 2.98e-8, which lost the group's moments, and they stay lost: until the group's
        // second moment has built up again (Adam's step count goes on from the checkpoint) its updates are too large.
        std::vector<float> host_scales(state.num_groups);
        CUDA_CHECK(cudaMemcpy(host_scales.data(), state.scales2.Data, state.num_groups * sizeof(float), cudaMemcpyDefault));
        const auto lost = std::count(host_scales.begin(), host_scales.end(), 0.f);
        if (lost > 0) {
            fprintf(stderr,
                    "[lora] rank %d: %zd of %zu optimizer groups have no second moment (a checkpoint from before the FP32 "
                    "scales); to restart Adam cleanly, load the adapter alone\n",
                    comm.rank(),
                    static_cast<std::ptrdiff_t>(lost),
                    state.num_groups);
        }

    } else if (optimizer_type == "normuon") {
        // NorMuon keeps one variance buffer per tensor, so their count is the tensor count.
        require_optimizer_geometry("NorMuon", opt_meta.at("total_params").get<size_t>(),
                                   static_cast<long>(opt_meta.at("variance_shapes").size()), current);
        if (!mLoRANorMuonState) {
            mLoRANorMuonState = std::make_unique<modules::LoRANorMuonState>();
        }
        auto& state = *mLoRANorMuonState;
        state.total_params = opt_meta["total_params"].get<size_t>();
        state.state_elems = opt_meta["state_elems"].get<size_t>();
        state.num_blocks = opt_meta["num_blocks"].get<size_t>();

        state.variance_shapes.clear();
        for (const auto& shape : opt_meta["variance_shapes"]) {
            state.variance_shapes.emplace_back(shape[0].get<int>(), shape[1].get<int>());
        }

        if (!state.momentum_state.Data) {
            state.momentum_quantiles = mAllocator->allocate(ETensorDType::FP32, "lora_normuon_quantiles", {256});
            std::vector<float> h_quantiles(256);
            optimizers::create_normuon_quantiles(h_quantiles.data());
            CUDA_CHECK(cudaMemcpy(state.momentum_quantiles.Data,
                                  h_quantiles.data(),
                                  256 * sizeof(float),
                                  cudaMemcpyHostToDevice));

            state.momentum_state = mAllocator->allocate(ETensorDType::BYTE, "lora_normuon_momentum",
                                                        {static_cast<long>(state.state_elems)});
            state.momentum_absmax =
                mAllocator->allocate(ETensorDType::FP32, "lora_normuon_absmax", {static_cast<long>(state.num_blocks)});

            // As update_lora_normuon allocates and the checkpoint stores them: one row or column of
            // variances per tensor, not the tensor's own [M, N].
            state.variance_buffers.clear();
            for (const auto& [M, N] : state.variance_shapes) {
                state.variance_buffers.push_back(mAllocator->allocate(
                    ETensorDType::FP32, "lora_normuon_variance",
                    {static_cast<long>(optimizers::normuon_variance_buffer_size(M, N))}));
            }
        }

        internal::LoRANorMuonStateContainer container(&state);
        load_safetensors(opt_file.string(), container, /*allow_cast=*/false);
        state.values_restored = true;
    }

    // The moments continue: the next update is the checkpoint's recorded step + 1 whatever step the caller passes.
    // Older checkpoints record none; the caller's step is used as is. (The recorded step belongs to the checkpoint's
    // optimizer type; resuming with another optimizer type is not supported here.)
    set_loaded_optimizer_step(opt_meta.contains("optimizer_step") ? opt_meta.at("optimizer_step").get<int>() + 1 : 0);

    comm.barrier();
}

// LoRA run state allocation

void DslModel::allocate_lora_run_state(NCCLCommunicator& comm, int B, int T) {
    (void)comm;
    if (!lora_enabled()) return;

    mLoRARunState = std::make_unique<modules::LoRARunState>();
    mLoRARunState->B = B;
    mLoRARunState->T = T;

    auto ctx = mAllocator->with_context("DSL_LoRA_RunState");

    const int rank = mLoRAConfig->rank;
    const int BT = B * T;
    const int qkv_features = std::max(0, mModelConfig.qkv_channels());
    int max_features = std::max({mModelConfig.HiddenSize, mModelConfig.IntermediateSize, qkv_features});
    if (mRuntimeConfig.has_per_layer_dims()) {
        for (const auto& pld : mRuntimeConfig.per_layer_dims) {
            max_features = std::max<int>(max_features, static_cast<int>(pld.intermediate));
            max_features = std::max<int>(max_features, static_cast<int>(pld.attn_dim));
            max_features = std::max<int>(max_features, static_cast<int>(pld.qkv_channels));
            max_features = std::max<int>(max_features, static_cast<int>(pld.mlp_up));
        }
    }
    // Linear-attention (GatedDeltaNet) adapters: in_proj_qkv/z outputs and out_proj's input can exceed
    // every dense size (the packed-delta path needs a slice as wide as the adapter's output).
    if (mLoRAWeights) {
        for (const auto& shapes : mLoRAWeights->linear_shapes()) {
            for (const auto& shape : shapes) max_features = std::max({max_features, shape.input, shape.output});
        }
    }
    if (mModelConfig.moe_config.has_value() && mModelConfig.moe_config->use_shared_expert) {
        const int shared_D =
            mModelConfig.moe_config->shared_expert_size > 0
                ? mModelConfig.moe_config->shared_expert_size
                : (mModelConfig.moe_config->moe_intermediate_size > 0 ? mModelConfig.moe_config->moe_intermediate_size
                                                                      : mModelConfig.IntermediateSize);
        max_features = std::max(max_features, shared_D);
    }
    // A router LoRA's delta is [BT, num_experts]: the slice scratch holds it (apply_lora_slices_forward_fp32).
    if (mLoRAConfig->train_router && mModelConfig.moe_config.has_value()) {
        max_features = std::max(max_features, mModelConfig.moe_config->num_experts);
    }
    const ETensorDType work_dtype = mModelConfig.DType;

    mLoRARunState->intermediate =
        mAllocator->allocate(work_dtype, "lora_intermediate", EAllocationType::ON_DEVICE, {BT, rank});
    mLoRARunState->intermediate2 =
        mAllocator->allocate(work_dtype, "lora_intermediate2", EAllocationType::ON_DEVICE, {BT, rank});
    mLoRARunState->slice =
        mAllocator->allocate(work_dtype, "lora_slice", EAllocationType::ON_DEVICE, {BT, max_features});

    auto& rs = *mRunState;
    const long num_block_sums = std::max<long>(2, static_cast<long>(get_max_num_block_sums(rs.DeviceProp)));
    // +4: [0..N-1] block sums, [N] norm, [N+1] scale, [N+2] amax, [N+3] prescale
    mLoRARunState->norm_buffer =
        mAllocator->allocate(ETensorDType::FP32, "lora_norm_buffer", EAllocationType::ON_DEVICE, {num_block_sums + 4});

    if (mOptions.recompute_enabled()) {
        const int C = mModelConfig.HiddenSize;
        mLoRARunState->recompute_ln =
            mAllocator->allocate(work_dtype, "lora_recompute_ln", EAllocationType::ON_DEVICE, {B, T, C});
        mLoRARunState->recompute_rstd =
            mAllocator->allocate(ETensorDType::FP32, "lora_recompute_rstd", EAllocationType::ON_DEVICE, {B, T});
    }

    if (mIsMoEModel && mModelConfig.moe_config.has_value()) {
        const auto& moe_cfg = *mModelConfig.moe_config;
        const int top_k = moe_cfg.top_k;
        const bool tiled = mOptions.LongContext && mModelConfig.ModelTypeName == "glm5_next" && mOptions.EPSize == 1 &&
                           !mOptions.CpuTraining && mOptions.ModelType == ETensorDType::BF16;
        const int total_tokens = tiled ? std::min(BT * top_k, mModelConfig.HiddenSize) : BT * top_k;
        const int expert_D =
            moe_cfg.moe_intermediate_size > 0 ? moe_cfg.moe_intermediate_size : mModelConfig.IntermediateSize;
        const int moe_M = (is_gated_activation(mModelConfig.activation_type) ? 2 : 1) * expert_D;

        mLoRARunState->moe_lora_intermediate1 = mAllocator->allocate(work_dtype,
                                                                     "moe_lora_intermediate1",
                                                                     EAllocationType::ON_DEVICE,
                                                                     {total_tokens, mLoRAConfig->routed_expert_rank()});
        mLoRARunState->moe_lora_gate =
            mAllocator->allocate(work_dtype, "moe_lora_gate", EAllocationType::ON_DEVICE, {total_tokens, expert_D});
        mLoRARunState->moe_lora_up =
            mAllocator->allocate(work_dtype, "moe_lora_up", EAllocationType::ON_DEVICE, {total_tokens, expert_D});
        mLoRARunState->moe_lora_gate_up =
            mAllocator->allocate(work_dtype, "moe_lora_gate_up", EAllocationType::ON_DEVICE, {total_tokens, moe_M});
    }
}

void DslModel::ensure_lora_run_state(NCCLCommunicator& comm, int B, int T) {
    if (!lora_enabled()) return;
    if (!mLoRARunState || mLoRARunState->B != B || mLoRARunState->T != T) {
        allocate_lora_run_state(comm, B, T);
    }
}

// LoRA gradient norm calculation

void DslModel::populate_lora_norm_pointers(NCCLCommunicator& comm, cudaStream_t stream) {
    auto& lrs = *mLoRARunState;

    std::vector<void*> h_data_ptrs;
    std::vector<size_t> h_sizes;
    std::vector<int> h_dtype_flags;

    auto collect_tensor = [&](const Tensor& t) {
        if (!t.Data) return;
        h_data_ptrs.push_back(t.Data);
        h_sizes.push_back(t.nelem());
        h_dtype_flags.push_back(t.DType == ETensorDType::BF16 ? 1 : 0);
    };

    auto collect_layer = [&](auto, auto& layer) {
        collect_tensor(layer.A);
        collect_tensor(layer.B);
    };

    for (int l = 0; l < mModelConfig.NumLayers; ++l) {
        bool unused_acc = false;
        auto& g = mLoRAGrads->get_block_full(l, stream, comm, unused_acc);

        modules::for_each_lora_layer_weight(g, collect_layer);
    }

    lrs.norm_num_tensors = static_cast<int>(h_data_ptrs.size());
    if (lrs.norm_num_tensors == 0) {
        lrs.norm_ptrs_initialized = true;
        return;
    }

    lrs.norm_data_ptrs = mAllocator->allocate(ETensorDType::BYTE,
                                              "lora_norm_data_ptrs",
                                              EAllocationType::ON_DEVICE,
                                              {(long)(lrs.norm_num_tensors * sizeof(void*))});
    lrs.norm_sizes = mAllocator->allocate(ETensorDType::BYTE,
                                          "lora_norm_sizes",
                                          EAllocationType::ON_DEVICE,
                                          {(long)(lrs.norm_num_tensors * sizeof(size_t))});
    lrs.norm_dtype_flags = mAllocator->allocate(ETensorDType::INT32,
                                                "lora_norm_dtype_flags",
                                                EAllocationType::ON_DEVICE,
                                                {(long)lrs.norm_num_tensors});

    CUDA_CHECK(cudaMemcpyAsync(lrs.norm_data_ptrs.Data,
                               h_data_ptrs.data(),
                               h_data_ptrs.size() * sizeof(void*),
                               cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(lrs.norm_sizes.Data,
                               h_sizes.data(),
                               h_sizes.size() * sizeof(size_t),
                               cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(lrs.norm_dtype_flags.Data,
                               h_dtype_flags.data(),
                               h_dtype_flags.size() * sizeof(int),
                               cudaMemcpyHostToDevice,
                               stream));

    lrs.norm_ptrs_initialized = true;
}

void DslModel::calculate_lora_gradient_norm(NCCLCommunicator& comm, float grad_clip) {
    if (!mLoRARunState || !mLoRAGrads) {
        throw std::logic_error("DslModel::calculate_lora_gradient_norm: LoRA state not initialized");
    }
    auto& rs = *mRunState;
    auto& lrs = *mLoRARunState;
    cudaStream_t stream = rs.MainStream;

    internal::wait_event_if_not_capturing(stream, rs.BackwardDone);

    Tensor& buf = lrs.norm_buffer;
    fill_zero(buf, stream);

    // Buffer layout: [0..N-1] block sums, [N] norm, [N+1] scale, [N+2] amax, [N+3] prescale
    const long num_block_sums = buf.nelem() - 4;
    float* amax_ptr = buf.template get<float>() + num_block_sums + 2;
    float* prescale_ptr = buf.template get<float>() + num_block_sums + 3;

    if (lrs.norm_num_tensors == 0) {
        throw std::logic_error("DslModel::calculate_lora_gradient_norm: no LoRA gradient tensors found. "
                               "Check that lora_target_modules matches actual model projections "
                               "(e.g. q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj).");
    }

    const auto* data_ptrs = reinterpret_cast<const void* const*>(lrs.norm_data_ptrs.Data);
    const auto* sizes = reinterpret_cast<const size_t*>(lrs.norm_sizes.Data);
    const auto* dtype_flags = lrs.norm_dtype_flags.template get<int>();

    // Pass 1: fused amax across all LoRA gradients (1 kernel)
    global_amax_multi_tensor(amax_ptr, data_ptrs, sizes, dtype_flags, lrs.norm_num_tensors, rs.DeviceProp, stream);

    // Compute prescale = 1/amax on device (no host sync needed)
    compute_prescale(prescale_ptr, amax_ptr, stream);

    // Pass 2: fused prescaled norm² across all LoRA gradients (1 kernel)
    global_norm_squared_prescaled_multi_tensor(buf.template get<float>(),
                                               data_ptrs,
                                               sizes,
                                               dtype_flags,
                                               lrs.norm_num_tensors,
                                               prescale_ptr,
                                               rs.DeviceProp,
                                               stream);

    // Reduce partial block sums
    deterministic_sum(buf.template get<float>(), buf.template get<float>(), num_block_sums, stream);

    if (mLoRAWeights && mLoRAWeights->stage_local()) {
        // dispatch-PP stage-local adapters: this rank's gradients are its own stages' layers only, and every GPU runs
        // the step at once. Sum the squared norms over the ranks: buf[0] = amax^2 * prescaled sum, amax = 1.
        float sum_amax[2] = {0.0f, 0.0f};
        CUDA_CHECK(cudaMemcpyAsync(&sum_amax[0], buf.template get<float>(), sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&sum_amax[1], amax_ptr, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Summed over the ranks on the host, in rank order: an NCCL float sum adds in the order of the topology's
        // ring or tree, which can differ between hosts, so two data-parallel pipelines (one per host) could clip by
        // scales a bit apart and their adapters drift. The values are gathered exactly (and abortably, like any NCCL
        // collective of the step): each rank puts its float's bits in its own slot of an int32 sum (x + 0 = x).
        const float local_sq = sum_amax[1] * sum_amax[1] * sum_amax[0];
        const int world = std::max(1, comm.world_size());
        if (!lrs.norm_gather.Data) {
            lrs.norm_gather = mAllocator->allocate(ETensorDType::INT32,
                                                   "lora_norm_gather",
                                                   EAllocationType::ON_DEVICE,
                                                   {static_cast<long>(world)});
        }
        std::vector<std::int32_t> slots(static_cast<std::size_t>(world), 0);
        static_assert(sizeof(std::int32_t) == sizeof(float));
        std::memcpy(&slots[static_cast<std::size_t>(comm.rank())], &local_sq, sizeof(float));
        std::int32_t* d_slots = lrs.norm_gather.template get<std::int32_t>();
        CUDA_CHECK(cudaMemcpyAsync(d_slots, slots.data(), slots.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   stream));
        comm.all_reduce_sum_int(d_slots, world, stream);
        CUDA_CHECK(cudaMemcpyAsync(slots.data(), d_slots, slots.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double total_sq = 0.0;
        for (const std::int32_t bits : slots) {
            float x = 0.0f;
            std::memcpy(&x, &bits, sizeof(float));
            total_sq += static_cast<double>(x);
        }
        const float global_sq[2] = {static_cast<float>(total_sq), 1.0f};
        CUDA_CHECK(cudaMemcpyAsync(buf.template get<float>(), &global_sq[0], sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(amax_ptr, &global_sq[1], sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    float total_tokens = static_cast<float>(rs.B) * static_cast<float>(rs.T) *
                         static_cast<float>(std::max(1, rs.GradAccumSteps)) *
                         static_cast<float>(std::max(1, comm.world_size()));

    // Final: norm = amax * sqrt(prescaled_sum), with token scaling and clipping
    const bool capturing = internal::stream_is_capturing(stream);
    const int* token_count = mUseTokenScale ? rs.ValidTokenCount.template get<int>() : nullptr;
    // Dense/data-parallel LoRA uses all_reduce_avg, whereas ValidTokenCount is
    // globally summed. Undo that averaging before the global token denominator.
    // The same scale feeds both reported norm and optimizer gradient scaling.
    // EP has distinct dense/expert reduction groups; leave that path unchanged.
    // dispatch-PP gradients are whole sums over every microbatch, never averaged: no
    // scale (it multiplied the norm the clip sees, and the reported one, by world_size).
    const float reduction_scale = mUseTokenScale && !comm.ep_enabled() && !mDispatchPpLocalGrads
        ? static_cast<float>(std::max(1, comm.world_size())) : 1.0f;
    global_norm_sqrt_prescaled(buf.template get<float>(),
                               capturing ? nullptr : rs.NormHost,
                               grad_clip,
                               token_count,
                               total_tokens,
                               amax_ptr,
                               rs.DeviceProp,
                               stream,
                               reduction_scale);
    internal::record_event_if_not_capturing(rs.NormDone, stream);
}

// LoRA AdamW 8-bit optimizer

void DslModel::initialize_lora_multi_tensor_state(NCCLCommunicator& comm, cudaStream_t stream) {
    (void)comm;
    auto& state = *mLoRAAdamW8BitState;
    state.grad_ptrs_initialized = false;

    std::vector<void*> h_param_ptrs;
    std::vector<int> h_sizes;
    std::vector<int> h_state_offsets;
    size_t total_params = 0;

    auto collect_tensor = [&](Tensor& param) {
        if (!param.Data) return;
        h_param_ptrs.push_back(param.Data);
        int n = static_cast<int>(param.nelem());
        h_sizes.push_back(n);
        h_state_offsets.push_back(static_cast<int>(total_params));
        total_params += n;
    };

    for (int l = 0; l < mModelConfig.NumLayers; ++l) {
        auto& lora_w = mLoRAWeights->get_master_block(l, stream);
        modules::for_each_lora_layer_weight(lora_w, [&](auto, auto& layer) {
            collect_tensor(layer.A);
            collect_tensor(layer.B);
        });
    }

    if (state.values_restored &&
        (state.total_params != total_params || state.num_tensors != static_cast<int>(h_param_ptrs.size())))
        throw std::runtime_error("LoRA AdamW 8-bit checkpoint geometry does not match the adapter");
    state.num_tensors = static_cast<int>(h_param_ptrs.size());
    state.total_params = total_params;
    state.num_groups = optimizers::flash_adamw8bit_num_scales(total_params);

    state.param_ptrs = mAllocator->allocate(ETensorDType::BYTE,
                                            "lora_mt_param_ptrs",
                                            EAllocationType::ON_DEVICE,
                                            {(long)(state.num_tensors * sizeof(void*))});
    state.grad_ptrs = mAllocator->allocate(ETensorDType::BYTE,
                                           "lora_mt_grad_ptrs",
                                           EAllocationType::ON_DEVICE,
                                           {(long)(state.num_tensors * sizeof(void*))});
    state.tensor_sizes = mAllocator->allocate(ETensorDType::INT32,
                                              "lora_mt_sizes",
                                              EAllocationType::ON_DEVICE,
                                              {(long)state.num_tensors});
    state.state_offsets = mAllocator->allocate(ETensorDType::INT32,
                                               "lora_mt_offsets",
                                               EAllocationType::ON_DEVICE,
                                               {(long)state.num_tensors});

    CUDA_CHECK(cudaMemcpyAsync(state.param_ptrs.Data,
                               h_param_ptrs.data(),
                               h_param_ptrs.size() * sizeof(void*),
                               cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(state.tensor_sizes.Data,
                               h_sizes.data(),
                               h_sizes.size() * sizeof(int),
                               cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(state.state_offsets.Data,
                               h_state_offsets.data(),
                               h_state_offsets.size() * sizeof(int),
                               cudaMemcpyHostToDevice,
                               stream));

    if (!state.state1.Data) {
        state.state1 = mAllocator->allocate(ETensorDType::BYTE,
                                            "lora_adamw8bit_state1",
                                            EAllocationType::ON_DEVICE,
                                            {(long)total_params});
        state.state2 = mAllocator->allocate(ETensorDType::BYTE,
                                            "lora_adamw8bit_state2",
                                            EAllocationType::ON_DEVICE,
                                            {(long)total_params});
        state.scales1 = mAllocator->allocate(ETensorDType::FP32,
                                             "lora_adamw8bit_scales1",
                                             EAllocationType::ON_DEVICE,
                                             {(long)state.num_groups});
        state.scales2 = mAllocator->allocate(ETensorDType::FP32,
                                             "lora_adamw8bit_scales2",
                                             EAllocationType::ON_DEVICE,
                                             {(long)state.num_groups});
    }

    if (!state.values_restored) {
        optimizers::init_flash_adamw8bit_state(reinterpret_cast<signed char*>(state.state1.Data),
                                               reinterpret_cast<unsigned char*>(state.state2.Data),
                                               state.scales1.template get<float>(),
                                               state.scales2.template get<float>(),
                                               total_params,
                                               stream);
    }

    fprintf(stderr,
            "[LoRA] Flash AdamW 8-bit optimizer: %d tensors, %zu params, %.1f MB state (int8 m+v + FP32 scales)\n",
            state.num_tensors,
            total_params,
            (total_params * 2 + state.num_groups * 2 * sizeof(float)) / 1e6);

    state.initialized = true;
}

void DslModel::update_lora_grad_pointers(NCCLCommunicator& comm, cudaStream_t stream) {
    auto& state = *mLoRAAdamW8BitState;
    std::vector<void*> h_grad_ptrs;
    h_grad_ptrs.reserve(state.num_tensors);
    bool unused_acc = false;

    auto collect_layer = [&](auto, auto& layer) {
        if (layer.A.Data) h_grad_ptrs.push_back(layer.A.Data);
        if (layer.B.Data) h_grad_ptrs.push_back(layer.B.Data);
    };

    for (int l = 0; l < mModelConfig.NumLayers; ++l) {
        auto& lora_g = mLoRAGrads->get_block_full(l, stream, comm, unused_acc);
        modules::for_each_lora_layer_weight(lora_g, collect_layer);
    }

    if (h_grad_ptrs.size() != static_cast<std::size_t>(state.num_tensors)) {
        throw std::runtime_error(
            fmt::format("DslModel::update_lora_grad_pointers: grad ptr count mismatch (expected {}, got {})",
                        state.num_tensors,
                        h_grad_ptrs.size()));
    }

    CUDA_CHECK(cudaMemcpyAsync(state.grad_ptrs.Data,
                               h_grad_ptrs.data(),
                               h_grad_ptrs.size() * sizeof(void*),
                               cudaMemcpyHostToDevice,
                               stream));
}

// ----------------------------------------------------------------------------
// Full-precision AdamW LoRA optimizer
// ----------------------------------------------------------------------------

void DslModel::initialize_lora_adamw_state(NCCLCommunicator& comm, cudaStream_t stream) {
    (void)comm;
    auto& state = *mLoRAAdamWState;
    state.grad_ptrs_initialized = false;

    std::vector<void*> h_param_ptrs;
    std::vector<int> h_sizes;
    std::vector<int> h_state_offsets;
    size_t total_params = 0;

    auto collect_tensor = [&](Tensor& param) {
        if (!param.Data) return;
        h_param_ptrs.push_back(param.Data);
        int n = static_cast<int>(param.nelem());
        h_sizes.push_back(n);
        h_state_offsets.push_back(static_cast<int>(total_params));
        total_params += n;
    };

    for (int l = 0; l < mModelConfig.NumLayers; ++l) {
        auto& lora_w = mLoRAWeights->get_master_block(l, stream);
        modules::for_each_lora_layer_weight(lora_w, [&](auto, auto& layer) {
            collect_tensor(layer.A);
            collect_tensor(layer.B);
        });
    }

    if (state.values_restored &&
        (state.total_params != total_params || state.num_tensors != static_cast<int>(h_param_ptrs.size())))
        throw std::runtime_error("LoRA AdamW checkpoint geometry does not match the adapter");
    state.num_tensors = static_cast<int>(h_param_ptrs.size());
    state.total_params = total_params;

    state.param_ptrs = mAllocator->allocate(ETensorDType::BYTE,
                                            "lora_adamw_param_ptrs",
                                            EAllocationType::ON_DEVICE,
                                            {(long)(state.num_tensors * sizeof(void*))});
    state.grad_ptrs = mAllocator->allocate(ETensorDType::BYTE,
                                           "lora_adamw_grad_ptrs",
                                           EAllocationType::ON_DEVICE,
                                           {(long)(state.num_tensors * sizeof(void*))});
    state.tensor_sizes = mAllocator->allocate(ETensorDType::INT32,
                                              "lora_adamw_sizes",
                                              EAllocationType::ON_DEVICE,
                                              {(long)state.num_tensors});
    state.state_offsets = mAllocator->allocate(ETensorDType::INT32,
                                               "lora_adamw_offsets",
                                               EAllocationType::ON_DEVICE,
                                               {(long)state.num_tensors});

    CUDA_CHECK(cudaMemcpyAsync(state.param_ptrs.Data,
                               h_param_ptrs.data(),
                               h_param_ptrs.size() * sizeof(void*),
                               cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(state.tensor_sizes.Data,
                               h_sizes.data(),
                               h_sizes.size() * sizeof(int),
                               cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(state.state_offsets.Data,
                               h_state_offsets.data(),
                               h_state_offsets.size() * sizeof(int),
                               cudaMemcpyHostToDevice,
                               stream));

    if (!state.state1.Data) {
        state.state1 =
            mAllocator->allocate(ETensorDType::FP32, "lora_adamw_m", EAllocationType::ON_DEVICE, {(long)total_params});
        state.state2 =
            mAllocator->allocate(ETensorDType::FP32, "lora_adamw_v", EAllocationType::ON_DEVICE, {(long)total_params});
    }

    if (!state.values_restored) {
        CUDA_CHECK(cudaMemsetAsync(state.state1.Data, 0, total_params * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(state.state2.Data, 0, total_params * sizeof(float), stream));
    }

    fprintf(stderr,
            "[LoRA] Full-precision AdamW optimizer: %d tensors, %zu params, %.1f MB state (FP32 m+v)\n",
            state.num_tensors,
            total_params,
            total_params * 2 * sizeof(float) / 1e6);

    state.initialized = true;
}

void DslModel::update_lora_adamw_grad_pointers(NCCLCommunicator& comm, cudaStream_t stream) {
    auto& state = *mLoRAAdamWState;
    std::vector<void*> h_grad_ptrs;
    h_grad_ptrs.reserve(state.num_tensors);
    bool unused_acc = false;

    auto collect_layer = [&](auto, auto& layer) {
        if (layer.A.Data) h_grad_ptrs.push_back(layer.A.Data);
        if (layer.B.Data) h_grad_ptrs.push_back(layer.B.Data);
    };

    for (int l = 0; l < mModelConfig.NumLayers; ++l) {
        auto& lora_g = mLoRAGrads->get_block_full(l, stream, comm, unused_acc);
        modules::for_each_lora_layer_weight(lora_g, collect_layer);
    }

    if (h_grad_ptrs.size() != static_cast<std::size_t>(state.num_tensors)) {
        throw std::runtime_error(
            fmt::format("DslModel::update_lora_adamw_grad_pointers: grad ptr count mismatch (expected {}, got {})",
                        state.num_tensors,
                        h_grad_ptrs.size()));
    }

    CUDA_CHECK(cudaMemcpyAsync(state.grad_ptrs.Data,
                               h_grad_ptrs.data(),
                               h_grad_ptrs.size() * sizeof(void*),
                               cudaMemcpyHostToDevice,
                               stream));
}

void DslModel::update_lora_adamw(NCCLCommunicator& comm,
                                 float learning_rate,
                                 float beta_1,
                                 float beta_2,
                                 int t,
                                 float epsilon,
                                 float weight_decay,
                                 float grad_clip) {
    if (!mLoRAAdamWState) {
        mLoRAAdamWState = std::make_unique<modules::LoRAAdamWState>();
    }
    auto& rs = *mRunState;
    cudaStream_t stream = rs.MainStream;

    if (!mLoRARunState->norm_ptrs_initialized) {
        populate_lora_norm_pointers(comm, stream);
    }
    calculate_lora_gradient_norm(comm, grad_clip);
    const float* grad_scale = mLoRARunState->norm_buffer.template get<float>() + 1;

    if (!mLoRAAdamWState->initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error("DslModel::update_lora_adamw: optimizer state must be initialized before capture");
        }
        initialize_lora_adamw_state(comm, stream);
    }
    if (!mLoRAAdamWState->grad_ptrs_initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error("DslModel::update_lora_adamw: grad pointers must be initialized before capture");
        }
        update_lora_adamw_grad_pointers(comm, stream);
        mLoRAAdamWState->grad_ptrs_initialized = true;
    }

    auto& state = *mLoRAAdamWState;
    const ETensorDType lora_dtype = mLoRAConfig->dtype;
    if (lora_dtype == ETensorDType::FP32) {
        optimizers::adamw_update_multi_tensor(reinterpret_cast<float**>(state.param_ptrs.Data),
                                              reinterpret_cast<float**>(state.grad_ptrs.Data),
                                              state.tensor_sizes.template get<int>(),
                                              state.num_tensors,
                                              state.state1.template get<float>(),
                                              state.state2.template get<float>(),
                                              state.state_offsets.template get<int>(),
                                              state.total_params,
                                              learning_rate,
                                              beta_1,
                                              beta_2,
                                              t,
                                              epsilon,
                                              weight_decay,
                                              grad_scale,
                                              nullptr,
                                              nullptr,
                                              stream);
    } else if (lora_dtype == ETensorDType::BF16) {
        optimizers::adamw_update_multi_tensor(reinterpret_cast<nv_bfloat16**>(state.param_ptrs.Data),
                                              reinterpret_cast<nv_bfloat16**>(state.grad_ptrs.Data),
                                              state.tensor_sizes.template get<int>(),
                                              state.num_tensors,
                                              state.state1.template get<float>(),
                                              state.state2.template get<float>(),
                                              state.state_offsets.template get<int>(),
                                              state.total_params,
                                              learning_rate,
                                              beta_1,
                                              beta_2,
                                              t,
                                              epsilon,
                                              weight_decay,
                                              grad_scale,
                                              nullptr,
                                              nullptr,
                                              stream);
    } else {
        throw std::runtime_error("DslModel: unsupported LoRA dtype for full-precision AdamW");
    }

    if (rs.has_fp8_delayed_scaling()) {
        if (auto* fp8_state = rs.get_fp8_scaling_state()) {
            delayed_scaling_update(*fp8_state, stream);
        }
    }

    internal::record_event_if_not_capturing(rs.OptimizerDone, stream);
}

void DslModel::update_lora_adamw_graph(NCCLCommunicator& comm,
                                       float grad_clip,
                                       const float* opt_params,
                                       const int* opt_step) {
    if (!mLoRAAdamWState) {
        throw std::logic_error("DslModel::update_lora_adamw_graph: optimizer state not allocated");
    }
    auto& rs = *mRunState;
    cudaStream_t stream = rs.MainStream;

    if (!mLoRARunState->norm_ptrs_initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error(
                "DslModel::update_lora_adamw_graph: norm pointers must be initialized before capture");
        }
        populate_lora_norm_pointers(comm, stream);
    }
    calculate_lora_gradient_norm(comm, grad_clip);
    const float* grad_scale = mLoRARunState->norm_buffer.template get<float>() + 1;

    if (!mLoRAAdamWState->initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error(
                "DslModel::update_lora_adamw_graph: optimizer state must be initialized before capture");
        }
        initialize_lora_adamw_state(comm, stream);
    }
    if (!mLoRAAdamWState->grad_ptrs_initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error(
                "DslModel::update_lora_adamw_graph: grad pointers must be initialized before capture");
        }
        update_lora_adamw_grad_pointers(comm, stream);
        mLoRAAdamWState->grad_ptrs_initialized = true;
    }

    auto& state = *mLoRAAdamWState;
    const ETensorDType lora_dtype = mLoRAConfig->dtype;

    if (lora_dtype == ETensorDType::FP32) {
        optimizers::adamw_update_multi_tensor(reinterpret_cast<float**>(state.param_ptrs.Data),
                                              reinterpret_cast<float**>(state.grad_ptrs.Data),
                                              state.tensor_sizes.template get<int>(),
                                              state.num_tensors,
                                              state.state1.template get<float>(),
                                              state.state2.template get<float>(),
                                              state.state_offsets.template get<int>(),
                                              state.total_params,
                                              /*lr=*/0.f,
                                              /*beta1=*/0.f,
                                              /*beta2=*/0.f,
                                              /*step=*/1,
                                              /*eps=*/0.f,
                                              /*weight_decay=*/1.f,
                                              grad_scale,
                                              opt_params,
                                              opt_step,
                                              stream);
    } else if (lora_dtype == ETensorDType::BF16) {
        optimizers::adamw_update_multi_tensor(reinterpret_cast<nv_bfloat16**>(state.param_ptrs.Data),
                                              reinterpret_cast<nv_bfloat16**>(state.grad_ptrs.Data),
                                              state.tensor_sizes.template get<int>(),
                                              state.num_tensors,
                                              state.state1.template get<float>(),
                                              state.state2.template get<float>(),
                                              state.state_offsets.template get<int>(),
                                              state.total_params,
                                              /*lr=*/0.f,
                                              /*beta1=*/0.f,
                                              /*beta2=*/0.f,
                                              /*step=*/1,
                                              /*eps=*/0.f,
                                              /*weight_decay=*/1.f,
                                              grad_scale,
                                              opt_params,
                                              opt_step,
                                              stream);
    } else {
        throw std::runtime_error("DslModel: unsupported LoRA dtype for full-precision AdamW");
    }

    if (rs.has_fp8_delayed_scaling()) {
        if (auto* fp8_state = rs.get_fp8_scaling_state()) {
            delayed_scaling_update(*fp8_state, stream);
        }
    }

    internal::record_event_if_not_capturing(rs.OptimizerDone, stream);
}

void DslModel::update_lora_adamw_8bit(NCCLCommunicator& comm,
                                      float learning_rate,
                                      float beta_1,
                                      float beta_2,
                                      int t,
                                      float epsilon,
                                      float weight_decay,
                                      float grad_clip) {
    if (!mLoRAAdamW8BitState) {
        throw std::logic_error("DslModel::update_lora_adamw_8bit: optimizer state not allocated");
    }
    auto& rs = *mRunState;
    cudaStream_t stream = rs.MainStream;

    if (!mLoRARunState->norm_ptrs_initialized) {
        populate_lora_norm_pointers(comm, stream);
    }
    calculate_lora_gradient_norm(comm, grad_clip);
    const float* grad_scale = mLoRARunState->norm_buffer.template get<float>() + 1;

    if (!mLoRAAdamW8BitState->initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error(
                "DslModel::update_lora_adamw_8bit_graph: optimizer state must be initialized before capture");
        }
        initialize_lora_multi_tensor_state(comm, stream);
    }
    if (!mLoRAAdamW8BitState->grad_ptrs_initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error(
                "DslModel::update_lora_adamw_8bit_graph: grad pointers must be initialized before capture");
        }
        update_lora_grad_pointers(comm, stream);
        mLoRAAdamW8BitState->grad_ptrs_initialized = true;
    }

    const ETensorDType lora_dtype = mLoRAConfig->dtype;
    if (lora_dtype == ETensorDType::FP32) {
        optimizers::flash_adamw_update_8bit_multi_tensor(
            reinterpret_cast<float**>(mLoRAAdamW8BitState->param_ptrs.Data),
            reinterpret_cast<float**>(mLoRAAdamW8BitState->grad_ptrs.Data),
            mLoRAAdamW8BitState->tensor_sizes.template get<int>(),
            mLoRAAdamW8BitState->num_tensors,
            reinterpret_cast<signed char*>(mLoRAAdamW8BitState->state1.Data),
            reinterpret_cast<unsigned char*>(mLoRAAdamW8BitState->state2.Data),
            mLoRAAdamW8BitState->scales1.template get<float>(),
            mLoRAAdamW8BitState->scales2.template get<float>(),
            mLoRAAdamW8BitState->state_offsets.template get<int>(),
            mLoRAAdamW8BitState->total_params,
            learning_rate,
            beta_1,
            beta_2,
            t,
            epsilon,
            weight_decay,
            grad_scale,
            nullptr,
            nullptr,
            stream);
    } else if (lora_dtype == ETensorDType::BF16) {
        optimizers::flash_adamw_update_8bit_multi_tensor(
            reinterpret_cast<nv_bfloat16**>(mLoRAAdamW8BitState->param_ptrs.Data),
            reinterpret_cast<nv_bfloat16**>(mLoRAAdamW8BitState->grad_ptrs.Data),
            mLoRAAdamW8BitState->tensor_sizes.template get<int>(),
            mLoRAAdamW8BitState->num_tensors,
            reinterpret_cast<signed char*>(mLoRAAdamW8BitState->state1.Data),
            reinterpret_cast<unsigned char*>(mLoRAAdamW8BitState->state2.Data),
            mLoRAAdamW8BitState->scales1.template get<float>(),
            mLoRAAdamW8BitState->scales2.template get<float>(),
            mLoRAAdamW8BitState->state_offsets.template get<int>(),
            mLoRAAdamW8BitState->total_params,
            learning_rate,
            beta_1,
            beta_2,
            t,
            epsilon,
            weight_decay,
            grad_scale,
            nullptr,
            nullptr,
            stream);
    } else {
        throw std::runtime_error("DslModel: unsupported LoRA dtype for AdamW 8-bit");
    }

    if (rs.has_fp8_delayed_scaling()) {
        if (auto* fp8_state = rs.get_fp8_scaling_state()) {
            delayed_scaling_update(*fp8_state, stream);
        }
    }

    internal::record_event_if_not_capturing(rs.OptimizerDone, stream);
}

void DslModel::update_lora_adamw_8bit_graph(NCCLCommunicator& comm,
                                            float grad_clip,
                                            const float* opt_params,
                                            const int* opt_step) {
    if (!mLoRAAdamW8BitState) {
        throw std::logic_error("DslModel::update_lora_adamw_8bit_graph: optimizer state not allocated");
    }
    auto& rs = *mRunState;
    cudaStream_t stream = rs.MainStream;

    if (!mLoRARunState->norm_ptrs_initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error(
                "DslModel::update_lora_adamw_8bit_graph: norm pointers must be initialized before capture");
        }
        populate_lora_norm_pointers(comm, stream);
    }
    calculate_lora_gradient_norm(comm, grad_clip);
    const float* grad_scale = mLoRARunState->norm_buffer.template get<float>() + 1;

    if (!mLoRAAdamW8BitState->initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error(
                "DslModel::update_lora_adamw_8bit_graph: optimizer state must be initialized before capture");
        }
        initialize_lora_multi_tensor_state(comm, stream);
    }
    if (!mLoRAAdamW8BitState->grad_ptrs_initialized) {
        if (internal::stream_is_capturing(stream)) {
            throw std::runtime_error(
                "DslModel::update_lora_adamw_8bit_graph: grad pointers must be initialized before capture");
        }
        update_lora_grad_pointers(comm, stream);
        mLoRAAdamW8BitState->grad_ptrs_initialized = true;
    }

    auto& state = *mLoRAAdamW8BitState;
    const ETensorDType lora_dtype = mLoRAConfig->dtype;

    if (lora_dtype == ETensorDType::FP32) {
        optimizers::flash_adamw_update_8bit_multi_tensor(reinterpret_cast<float**>(state.param_ptrs.Data),
                                                         reinterpret_cast<float**>(state.grad_ptrs.Data),
                                                         state.tensor_sizes.template get<int>(),
                                                         state.num_tensors,
                                                         reinterpret_cast<signed char*>(state.state1.Data),
                                                         reinterpret_cast<unsigned char*>(state.state2.Data),
                                                         state.scales1.template get<float>(),
                                                         state.scales2.template get<float>(),
                                                         state.state_offsets.template get<int>(),
                                                         state.total_params,
                                                         /*lr=*/0.f,
                                                         /*beta1=*/0.f,
                                                         /*beta2=*/0.f,
                                                         /*step=*/1,
                                                         /*eps=*/0.f,
                                                         /*weight_decay=*/1.f,
                                                         grad_scale,
                                                         opt_params,
                                                         opt_step,
                                                         stream);
    } else if (lora_dtype == ETensorDType::BF16) {
        optimizers::flash_adamw_update_8bit_multi_tensor(reinterpret_cast<nv_bfloat16**>(state.param_ptrs.Data),
                                                         reinterpret_cast<nv_bfloat16**>(state.grad_ptrs.Data),
                                                         state.tensor_sizes.template get<int>(),
                                                         state.num_tensors,
                                                         reinterpret_cast<signed char*>(state.state1.Data),
                                                         reinterpret_cast<unsigned char*>(state.state2.Data),
                                                         state.scales1.template get<float>(),
                                                         state.scales2.template get<float>(),
                                                         state.state_offsets.template get<int>(),
                                                         state.total_params,
                                                         /*lr=*/0.f,
                                                         /*beta1=*/0.f,
                                                         /*beta2=*/0.f,
                                                         /*step=*/1,
                                                         /*eps=*/0.f,
                                                         /*weight_decay=*/1.f,
                                                         grad_scale,
                                                         opt_params,
                                                         opt_step,
                                                         stream);
    } else {
        throw std::runtime_error("DslModel: unsupported LoRA dtype for AdamW 8-bit");
    }

    if (rs.has_fp8_delayed_scaling()) {
        if (auto* fp8_state = rs.get_fp8_scaling_state()) {
            delayed_scaling_update(*fp8_state, stream);
        }
    }

    internal::record_event_if_not_capturing(rs.OptimizerDone, stream);
}

// LoRA NorMuon optimizer

void DslModel::update_lora_normuon(NCCLCommunicator& comm, const optimizers::OptimizerConfig& config, int step) {
    auto& rs = *mRunState;
    cudaStream_t main_stream = rs.MainStream;

    if (!mLoRANorMuonState) {
        mLoRANorMuonState = std::make_unique<modules::LoRANorMuonState>();
    }
    auto& state = *mLoRANorMuonState;

    if (!mLoRARunState->norm_ptrs_initialized) {
        populate_lora_norm_pointers(comm, main_stream);
    }
    calculate_lora_gradient_norm(comm, config.grad_clip);

    const float lr = config.normuon_lr > 0 ? config.normuon_lr : config.learning_rate;
    const float momentum = config.normuon_momentum;
    const float beta2 = config.normuon_beta2;
    const float weight_decay = config.weight_decay;
    const bool cautious_wd = config.normuon_cautious_wd;
    const int L = mModelConfig.NumLayers;

    constexpr size_t BLOCK_SIZE = optimizers::NORMUON_BLOCK_SIZE;

    if (!state.initialized) {
        const std::size_t restored_params = state.total_params;
        const auto restored_shapes = state.variance_shapes;
        state.total_params = 0;
        state.state_elems = 0;
        state.max_weight_M = 0;
        state.max_weight_N = 0;
        state.variance_shapes.clear();

        auto add_param = [&](const Tensor& weight) {
            if (!weight.Data) return;
            size_t n = weight.nelem();
            state.total_params += n;
            state.state_elems = (state.state_elems + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
            state.state_elems += n;

            int M = 1, N = static_cast<int>(n);
            if (weight.Rank >= 2) {
                M = static_cast<int>(weight.Sizes[0]);
                N = static_cast<int>(n / static_cast<size_t>(M));
            }
            state.max_weight_M = std::max(state.max_weight_M, static_cast<size_t>(M));
            state.max_weight_N = std::max(state.max_weight_N, static_cast<size_t>(N));
            state.variance_shapes.push_back({M, N});
        };

        for (int l = 0; l < L; ++l) {
            auto& lora_w = mLoRAWeights->get_master_block(l, main_stream);
            modules::for_each_lora_layer_weight(lora_w, [&](auto, auto& layer) {
                add_param(layer.A);
                add_param(layer.B);
            });
        }

        state.num_blocks = (state.state_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (state.values_restored && (restored_params != state.total_params || restored_shapes != state.variance_shapes))
            throw std::runtime_error("LoRA NorMuon checkpoint geometry does not match the adapter");

        if (!state.momentum_quantiles.Data) {
            state.momentum_quantiles = mAllocator->allocate(ETensorDType::FP32, "lora_normuon_quantiles", {256});
            std::vector<float> h_quantiles(256);
            optimizers::create_normuon_quantiles(h_quantiles.data());
            CUDA_CHECK(cudaMemcpy(state.momentum_quantiles.Data, h_quantiles.data(), 256 * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }

        // A checkpoint load already allocated the moments and filled them; starting them over here
        // would resume the adapter with a cold optimizer.
        if (!state.values_restored) {
            state.momentum_state = mAllocator->allocate(ETensorDType::BYTE, "lora_normuon_momentum",
                                                        {static_cast<long>(state.state_elems)});
            state.momentum_absmax =
                mAllocator->allocate(ETensorDType::FP32, "lora_normuon_absmax", {static_cast<long>(state.num_blocks)});

            optimizers::init_normuon_momentum_state(reinterpret_cast<unsigned char*>(state.momentum_state.Data),
                                                    state.momentum_absmax.template get<float>(),
                                                    state.state_elems,
                                                    main_stream);

            state.variance_buffers.clear();
            for (const auto& shape : state.variance_shapes) {
                int M = shape.first;
                int N = shape.second;
                size_t var_size = optimizers::normuon_variance_buffer_size(M, N);
                Tensor var_buf =
                    mAllocator->allocate(ETensorDType::FP32, "lora_normuon_variance", {static_cast<long>(var_size)});
                std::vector<float> ones(var_size, 1.0f);
                CUDA_CHECK(cudaMemcpyAsync(var_buf.Data,
                                           ones.data(),
                                           var_size * sizeof(float),
                                           cudaMemcpyHostToDevice,
                                           main_stream));
                state.variance_buffers.push_back(std::move(var_buf));
            }
        }

        size_t max_dim = std::max(state.max_weight_M, state.max_weight_N);
        size_t max_weight_elems = state.max_weight_M * state.max_weight_N;
        size_t polar_workspace_elems = 4 * max_dim * max_dim + 1;
        size_t polar_size = max_weight_elems + polar_workspace_elems;
        state.polar_workspace =
            mAllocator->allocate(ETensorDType::BF16, "lora_normuon_polar", {static_cast<long>(polar_size)});

        size_t max_weight_size = state.max_weight_M * state.max_weight_N;
        state.momentum_temp =
            mAllocator->allocate(ETensorDType::BF16, "lora_normuon_temp", {static_cast<long>(max_weight_size)});

        CUBLAS_CHECK(cublasCreate(&state.cublas_handle));
        CUBLAS_CHECK(cublasSetStream(state.cublas_handle, main_stream));

        state.initialized = true;
    }

    const ETensorDType lora_dtype = mLoRAConfig->dtype;
    size_t state_offset = 0;
    size_t var_idx = 0;
    bool unused_acc = false;

    auto update_param = [&](Tensor& param, Tensor& grad) {
        if (!param.Data) return;

        const auto& shape = state.variance_shapes[var_idx];
        int M = shape.first;
        int N = shape.second;
        size_t n = param.nelem();

        size_t aligned_offset = (state_offset + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        unsigned char* momentum_ptr = reinterpret_cast<unsigned char*>(state.momentum_state.Data) + aligned_offset;
        float* absmax_ptr = state.momentum_absmax.template get<float>() + (aligned_offset / BLOCK_SIZE);
        float* variance_ptr = state.variance_buffers[var_idx].template get<float>();

        if (lora_dtype == ETensorDType::BF16) {
            optimizers::normuon_update_2d(state.cublas_handle,
                                          param.template get<nv_bfloat16>(),
                                          grad.template get<nv_bfloat16>(),
                                          momentum_ptr,
                                          variance_ptr,
                                          state.polar_workspace.template get<nv_bfloat16>(),
                                          M,
                                          N,
                                          lr,
                                          momentum,
                                          beta2,
                                          cautious_wd ? weight_decay : 0.0f,
                                          state.momentum_quantiles.template get<float>(),
                                          absmax_ptr,
                                          main_stream);
        } else {
            throw std::runtime_error("DSL LoRA NorMuon optimizer only supports BF16 LoRA weights");
        }

        state_offset = aligned_offset + n;
        var_idx++;
    };

    for (int l = 0; l < L; ++l) {
        auto& lora_w = mLoRAWeights->get_master_block(l, main_stream);
        auto& lora_g = mLoRAGrads->get_block_full(l, main_stream, comm, unused_acc);

        modules::for_each_lora_layer_weight_pair(lora_w, lora_g, [&](auto, auto& w_layer, auto& g_layer) {
            update_param(w_layer.A, g_layer.A);
            update_param(w_layer.B, g_layer.B);
        });
    }

    if (rs.has_fp8_delayed_scaling()) {
        if (auto* fp8_state = rs.get_fp8_scaling_state()) {
            delayed_scaling_update(*fp8_state, main_stream);
        }
    }

    internal::record_event_if_not_capturing(rs.OptimizerDone, main_stream);
}

}  // namespace dsl
