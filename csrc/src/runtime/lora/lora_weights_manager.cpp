// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//

#include <unordered_set>
#include "lora_weights_manager.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <fmt/format.h>
#include "kernels/kernels.h"
#include "runtime/core/model_config.h"
#include "utilities/allocator.h"
#include "utilities/comm.h"
#include "utilities/safetensors.h"
#include "utilities/utils.h"

namespace modules {

ModularLoRAWeightsManager::ModularLoRAWeightsManager(const Config& config, TensorAllocator& allocator)
    : mConfig(config),
      mAllocator(&allocator) {
    mMaster.config = config.lora_config;
    mWork.config = config.lora_config;

    if (!enabled()) {
        return;
    }

    auto ctx = mAllocator->with_context("Modular_LoRA_Weights");
    mMaster.blocks.resize(config.num_layers);
    mWork.blocks.resize(config.num_layers);
    mBlockSyncGen.resize(config.num_layers, 0);
    for (int l = 0; l < config.num_layers; ++l) {
        if (!layer_is_local(l)) continue;  // stage-local: another GPU runs (and trains) this layer
        allocate_block_weights(l);
    }
}

void ModularLoRAWeightsManager::allocate_layer_weights(LoRALayerWeights<TensorShard>& shard,
                                                       LoRALayerWeights<Tensor>& work,
                                                       int in_features,
                                                       int out_features,
                                                       const std::string& name,
                                                       int rank) {
    const int r = rank > 0 ? rank : mConfig.lora_config.rank;
    const ETensorDType master_dtype = mConfig.lora_config.dtype;
    const ETensorDType work_dtype = mConfig.work_dtype;

    // Data-parallel LoRA: replicate weights on all ranks (no sharding yet).
    shard.A = TensorShard(
        mAllocator->allocate(master_dtype, (name + "_A").c_str(), EAllocationType::ON_DEVICE, {r, in_features}));
    shard.B = mAllocator->allocate_shard(master_dtype,
                                         /*shard_idx=*/0,
                                         /*num_shards=*/1,
                                         (name + "_B").c_str(),
                                         {out_features, r});

    work.A = mAllocator->allocate(work_dtype, (name + "_A_work").c_str(), EAllocationType::ON_DEVICE, {r, in_features});
    work.B =
        mAllocator->allocate(work_dtype, (name + "_B_work").c_str(), EAllocationType::ON_DEVICE, {out_features, r});
}

void ModularLoRAWeightsManager::allocate_block_weights(int layer_idx) {
    if (!enabled()) return;

    const int C = mConfig.hidden_size;
    const int Hq = mConfig.num_query_heads;
    const int Hkv = mConfig.num_kv_heads;
    const int Hs = mConfig.head_size;
    // For hybrid models (e.g. Gemma4's sliding/full mix, and its shared-KV
    // double-wide MLP), each layer's attention and MLP dims may differ from
    // the global defaults. Use the per-layer dims when available so LoRA
    // weights have the right output size — otherwise lora_B at a
    // full-attention or double-wide-MLP layer is allocated with the
    // smaller default size, and apply_lora_contribution reads past the end
    // of the buffer (→ NaN on the first layer that exercises it).
    int q_out = Hq * Hs;
    int kv_out = Hkv * Hs;
    int D = mConfig.intermediate_size;
    if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < mConfig.per_layer_dims.size()) {
        const auto& d = mConfig.per_layer_dims[static_cast<size_t>(layer_idx)];
        if (d.attn_dim > 0) {
            q_out = static_cast<int>(d.attn_dim);
        }
        // Derive kv_out from the per-layer head_size, assuming Hkv tracks the
        // global config (true for Gemma4 — only head_size varies between
        // sliding and full layers, Hkv is the same).
        if (d.head_size > 0) {
            kv_out = Hkv * static_cast<int>(d.head_size);
        }
        if (d.intermediate > 0) {
            D = static_cast<int>(d.intermediate);
        }
    }
    int q_lora_out = q_out;
    const bool use_shared_expert = mConfig.model_config && mConfig.model_config->moe_config.has_value() &&
                                   mConfig.model_config->moe_config->use_shared_expert &&
                                   mConfig.lora_config.shared_expert;
    const int shared_D = use_shared_expert && mConfig.model_config->moe_config->shared_expert_size > 0
                             ? mConfig.model_config->moe_config->shared_expert_size
                             : mConfig.effective_moe_intermediate();

    auto& master = mMaster.blocks[layer_idx];
    auto& work = mWork.blocks[layer_idx];

    const std::string prefix = fmt::format("lora_layer_{}", layer_idx);

    // Determine block type for this layer (hybrid-aware)
    BlockType bt = BlockType::Dense;  // default: allocate everything
    bool is_hybrid = false;
    bool is_qwen3_5 = false;
    if (mConfig.model_config) {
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
        bt = mConfig.model_config->get_block_type(layer_idx);
        is_hybrid = (mConfig.model_config->architecture == ArchitectureType::Hybrid);
        const bool is_qwen3_family = contains_ci(mConfig.model_config->ModelTypeName, "qwen3") ||
                                     contains_ci(mConfig.model_config->ArchitectureName, "qwen3");
        is_qwen3_5 = contains_ci(mConfig.model_config->ModelTypeName, "qwen3_5") ||
                     contains_ci(mConfig.model_config->ModelTypeName, "qwen3.5") ||
                     contains_ci(mConfig.model_config->ArchitectureName, "qwen3_5") ||
                     contains_ci(mConfig.model_config->ArchitectureName, "qwen3.5");
        is_qwen3_5 = is_hybrid && is_qwen3_family;
    }
    if (is_qwen3_5) {
        // Qwen3.5 full-attention q_proj emits [q, gate] => 2 * (Hq * head_dim).
        q_lora_out = 2 * q_out;
    }
    if (mConfig.lora_config.fused_qkv) q_lora_out = q_out + 2 * kv_out;

    // Attention LoRA: Dense always, Attention always, MoE/SwitchMoE only in non-hybrid.
    // Non-hybrid MoE layers contain both attention AND MoE; hybrid MoE layers have only MoE.
    const bool has_attention = (bt == BlockType::Dense || bt == BlockType::Attention ||
                                ((bt == BlockType::MoE || bt == BlockType::SwitchMoE) && !is_hybrid));
    if (static_cast<std::size_t>(layer_idx) < mConfig.attention_shapes.size()) {
        const auto& shapes = mConfig.attention_shapes[layer_idx];
        auto allocate = [&](int i, bool enabled, auto& master_proj, auto& work_proj, const char* name) {
            if (!enabled || shapes[i].input == 0 || shapes[i].output == 0) return;
            master_proj.emplace();
            work_proj.emplace();
            allocate_layer_weights(*master_proj, *work_proj, shapes[i].input, shapes[i].output, prefix + name);
        };
        allocate(0, mConfig.lora_config.applies_to_q(), master.attention.q, work.attention.q, "_q");
        allocate(1, mConfig.lora_config.applies_to_k(), master.attention.k, work.attention.k, "_k");
        allocate(2, mConfig.lora_config.applies_to_v(), master.attention.v, work.attention.v, "_v");
        allocate(3, mConfig.lora_config.applies_to_o(), master.attention.o, work.attention.o, "_o");
    } else if (has_attention) {
        if (mConfig.lora_config.applies_to_q()) {
            master.attention.q.emplace();
            work.attention.q.emplace();
            allocate_layer_weights(*master.attention.q, *work.attention.q, /*in=*/C, /*out=*/q_lora_out, prefix + "_q");
        }
        if (mConfig.lora_config.applies_to_k()) {
            master.attention.k.emplace();
            work.attention.k.emplace();
            allocate_layer_weights(*master.attention.k, *work.attention.k, /*in=*/C, /*out=*/kv_out, prefix + "_k");
        }
        if (mConfig.lora_config.applies_to_v()) {
            master.attention.v.emplace();
            work.attention.v.emplace();
            allocate_layer_weights(*master.attention.v, *work.attention.v, /*in=*/C, /*out=*/kv_out, prefix + "_v");
        }
        if (mConfig.lora_config.applies_to_o()) {
            master.attention.o.emplace();
            work.attention.o.emplace();
            allocate_layer_weights(*master.attention.o, *work.attention.o, /*in=*/q_out, /*out=*/C, prefix + "_o");
        }
    }

    // Linear-attention (GatedDeltaNet) mixer LoRA, sized from the DSL declarations.
    if (static_cast<std::size_t>(layer_idx) < mConfig.linear_shapes.size()) {
        const auto& shapes = mConfig.linear_shapes[static_cast<std::size_t>(layer_idx)];
        for (int i = 0; i < 5; ++i) {
            const auto& shape = shapes[static_cast<std::size_t>(i)];
            if (!mConfig.lora_config.applies_to_linear(i) || shape.input == 0 || shape.output == 0) continue;
            auto& master_proj = master.linear_attn.at(i);
            auto& work_proj = work.linear_attn.at(i);
            master_proj.emplace();
            work_proj.emplace();
            allocate_layer_weights(*master_proj, *work_proj, shape.input, shape.output,
                                   prefix + "_lin_" + std::string(kLinearAttentionLoRANames[static_cast<std::size_t>(i)]));
        }
    }

    // MoE LoRA: enable for MoE block types or Dense blocks in global MoE models.
    // Hybrid MoE blocks are supported via grouped GEMM LoRA hooks.
    const bool has_global_moe = (mConfig.num_experts > 0);
    bool layer_is_moe =
        (bt == BlockType::MoE || bt == BlockType::SwitchMoE) || (bt == BlockType::Dense && has_global_moe);
    // Dense MLP LoRA:
    // - Dense (non-MoE) or MLP block types
    // - Qwen3.5 hybrid blocks (both full-attention and linear-attention)
    //   contain standard MLP up/down/gate projections.
    const bool layer_is_qwen3_linear_mlp = (bt == BlockType::Mamba) && is_qwen3_5;
    const bool layer_is_qwen3_attention_mlp = (bt == BlockType::Attention) && is_qwen3_5;
    bool layer_is_dense_mlp = (bt == BlockType::MLP) || (bt == BlockType::Dense && !has_global_moe) ||
                              layer_is_qwen3_linear_mlp || layer_is_qwen3_attention_mlp;

    // Per-layer MLP structure from the DSL graph overrides the block-type
    // heuristics. Hybrid dense/sparse-MLP models (Laguna: layer 0 dense
    // SwiGLU, remaining layers MoE) classify every layer as MoE above, which
    // would silently skip the dense layer's MLP LoRA and allocate dead
    // grouped expert buffers for it.
    if (static_cast<std::size_t>(layer_idx) < mConfig.layer_has_moe.size()) {
        layer_is_moe = mConfig.layer_has_moe[static_cast<std::size_t>(layer_idx)] != 0;
    }
    if (static_cast<std::size_t>(layer_idx) < mConfig.layer_has_dense_mlp.size()) {
        layer_is_dense_mlp = mConfig.layer_has_dense_mlp[static_cast<std::size_t>(layer_idx)] != 0;
    }

    if (layer_is_moe && mConfig.num_experts > 0) {
        master.moe.use_grouped = true;
        work.moe.use_grouped = true;
        const bool has_mlp_lora = mConfig.lora_config.applies_to_gate() || mConfig.lora_config.applies_to_gate_up() ||
                                  mConfig.lora_config.applies_to_up() || mConfig.lora_config.applies_to_down();
        if (has_mlp_lora) {
            allocate_grouped_moe_weights(master.moe.grouped, work.moe.grouped, layer_idx);
        }

        if (mConfig.train_router) {
            const int E = mConfig.num_experts;
            const std::string router_prefix = fmt::format("lora_layer_{}_router", layer_idx);
            master.router.emplace();
            work.router.emplace();
            allocate_layer_weights(*master.router, *work.router, /*in=*/C, /*out=*/E, router_prefix);
        }

        if (use_shared_expert) {
            const bool shared_gate = mConfig.lora_config.applies_to_gate() && mConfig.shared_gate_target;
            const bool has_shared_lora =
                shared_gate || mConfig.lora_config.applies_to_up() || mConfig.lora_config.applies_to_down();
            if (has_shared_lora) {
                master.moe.shared.emplace();
                work.moe.shared.emplace();
                if (shared_gate) {
                    master.moe.shared->gate.emplace();
                    work.moe.shared->gate.emplace();
                    allocate_layer_weights(*master.moe.shared->gate,
                                           *work.moe.shared->gate,
                                           /*in=*/C,
                                           /*out=*/shared_D,
                                           prefix + "_shared_gate");
                }
                if (mConfig.lora_config.applies_to_up()) {
                    master.moe.shared->up.emplace();
                    work.moe.shared->up.emplace();
                    allocate_layer_weights(*master.moe.shared->up,
                                           *work.moe.shared->up,
                                           /*in=*/C,
                                           /*out=*/shared_D,
                                           prefix + "_shared_up");
                }
                if (mConfig.lora_config.applies_to_down()) {
                    master.moe.shared->down.emplace();
                    work.moe.shared->down.emplace();
                    allocate_layer_weights(*master.moe.shared->down,
                                           *work.moe.shared->down,
                                           /*in=*/shared_D,
                                           /*out=*/C,
                                           prefix + "_shared_down");
                }
            }
        }
    }
    // Not else-if: hybrid blocks can carry BOTH a dense MLP and MoE experts
    // (Gemma4 MoE variants run them in parallel within one block).
    if (layer_is_dense_mlp) {
        if (mConfig.lora_config.applies_to_gate()) {
            master.mlp.gate.emplace();
            work.mlp.gate.emplace();
            allocate_layer_weights(*master.mlp.gate, *work.mlp.gate, /*in=*/C, /*out=*/D, prefix + "_gate");
        }
        if (mConfig.lora_config.applies_to_up()) {
            master.mlp.up.emplace();
            work.mlp.up.emplace();
            allocate_layer_weights(*master.mlp.up, *work.mlp.up, /*in=*/C, /*out=*/D, prefix + "_up");
        }
        if (mConfig.lora_config.applies_to_down()) {
            master.mlp.down.emplace();
            work.mlp.down.emplace();
            allocate_layer_weights(*master.mlp.down, *work.mlp.down, /*in=*/D, /*out=*/C, prefix + "_down");
        }
    }
    // Non-Qwen3 Mamba/SSM blocks still do not have dedicated LoRA coverage here.
}

void ModularLoRAWeightsManager::allocate_grouped_moe_weights(LoRAGroupedExpertWeights<TensorShard>& master_moe,
                                                             LoRAGroupedExpertWeights<Tensor>& work_moe,
                                                             int layer_idx) {
    // The experts' input / output widths from the layer's expert weights: the hidden size, or a latent MoE's latent
    // width (expert_up LoRA [r, in] x [M, r], expert_down LoRA [r, M] x [out, r]).
    const int C_in = mConfig.expert_in(layer_idx);
    const int C_out = mConfig.expert_out(layer_idx);
    const int D = mConfig.effective_moe_intermediate();
    const int gate_up_out = 2 * D;
    // EP: only this rank's expert shard gets adapters (kernels accept
    // local-sized grouped LoRA tensors; grads reduce is already DP-only).
    const int num_experts = mConfig.effective_grouped_experts();
    const int r = mConfig.lora_config.routed_expert_rank();
    const ETensorDType master_dtype = mConfig.lora_config.dtype;
    const ETensorDType work_dtype = mConfig.work_dtype;
    const std::string prefix = fmt::format("lora_layer_{}_moe", layer_idx);

    auto allocate_grouped = [&](auto& m_layer, auto& w_layer, int in, int out, const std::string& name) {
        m_layer.emplace();
        w_layer.emplace();

        m_layer->A = TensorShard(mAllocator->allocate(master_dtype,
                                                      (name + "_A").c_str(),
                                                      EAllocationType::ON_DEVICE,
                                                      {num_experts, r, in}));
        m_layer->B = mAllocator->allocate_shard(master_dtype, 0, 1, (name + "_B").c_str(), {num_experts, out, r});

        w_layer->A = mAllocator->allocate(work_dtype,
                                          (name + "_A_work").c_str(),
                                          EAllocationType::ON_DEVICE,
                                          {num_experts, r, in});
        w_layer->B = mAllocator->allocate(work_dtype,
                                          (name + "_B_work").c_str(),
                                          EAllocationType::ON_DEVICE,
                                          {num_experts, out, r});
    };

    if (mConfig.lora_config.applies_to_gate()) {
        allocate_grouped(master_moe.gate, work_moe.gate, C_in, D, prefix + "_gate");
    }
    if (mConfig.lora_config.applies_to_gate_up()) {
        allocate_grouped(master_moe.gate_up, work_moe.gate_up, C_in, gate_up_out, prefix + "_gate_up");
    }
    if (mConfig.lora_config.applies_to_up()) {
        allocate_grouped(master_moe.up, work_moe.up, C_in, D, prefix + "_up");
    }
    if (mConfig.lora_config.applies_to_down()) {
        allocate_grouped(master_moe.down, work_moe.down, D, C_out, prefix + "_down");
    }
}

void ModularLoRAWeightsManager::allocate_expert_weights(LoRAExpertWeights<TensorShard>& master_expert,
                                                        LoRAExpertWeights<Tensor>& work_expert,
                                                        int layer_idx,
                                                        int expert_idx) {
    const int C = mConfig.expert_in(layer_idx);  // the experts' input width (hidden, or a latent MoE's latent)
    const int C_out = mConfig.expert_out(layer_idx);
    const int D = mConfig.effective_moe_intermediate();
    const int gate_up_out = 2 * D;
    const std::string prefix = fmt::format("lora_layer_{}_expert_{}", layer_idx, expert_idx);

    if (mConfig.lora_config.applies_to_gate()) {
        master_expert.gate.emplace();
        work_expert.gate.emplace();
        allocate_layer_weights(*master_expert.gate, *work_expert.gate, /*in=*/C, /*out=*/D, prefix + "_gate",
                               mConfig.lora_config.routed_expert_rank());
    }
    if (mConfig.lora_config.applies_to_gate_up()) {
        master_expert.gate_up.emplace();
        work_expert.gate_up.emplace();
        allocate_layer_weights(*master_expert.gate_up,
                               *work_expert.gate_up,
                               /*in=*/C,
                               /*out=*/gate_up_out,
                               prefix + "_gate_up",
                               mConfig.lora_config.routed_expert_rank());
    }
    if (mConfig.lora_config.applies_to_up()) {
        master_expert.up.emplace();
        work_expert.up.emplace();
        allocate_layer_weights(*master_expert.up, *work_expert.up, /*in=*/C, /*out=*/D, prefix + "_up",
                               mConfig.lora_config.routed_expert_rank());
    }
    if (mConfig.lora_config.applies_to_down()) {
        master_expert.down.emplace();
        work_expert.down.emplace();
        allocate_layer_weights(*master_expert.down, *work_expert.down, /*in=*/D, /*out=*/C_out, prefix + "_down",
                               mConfig.lora_config.routed_expert_rank());
    }
}

void ModularLoRAWeightsManager::random_init(int seed, NCCLCommunicator& comm) {
    if (!enabled()) return;
    mContentsValid = true;

    auto init_layer =
        [&](std::optional<LoRALayerWeights<TensorShard>>& layer, int in_features, unsigned long long subsequence) {
            if (!layer.has_value()) return;
            // std consistent with kaiming_uniform_(a=sqrt(5)) => bound = 1/sqrt(fan_in)
            float std_a = 1.0f / std::sqrt(3.0f * static_cast<float>(in_features));
            fill_normal(layer->A, layer->A.nelem(), 0.0f, std_a, seed, subsequence, nullptr);
            fill_zero(layer->B, nullptr);
        };

    auto init_grouped = [&](std::optional<LoRAGroupedLayerWeights<TensorShard>>& layer,
                            int in_features,
                            unsigned long long subsequence) {
        if (!layer.has_value()) return;
        float std_a = 1.0f / std::sqrt(3.0f * static_cast<float>(in_features));
        fill_normal(layer->A, layer->A.nelem(), 0.0f, std_a, seed, subsequence, nullptr);
        fill_zero(layer->B, nullptr);
    };

    const int C = mConfig.hidden_size;
    const int D = mConfig.intermediate_size;
    const int D_moe = mConfig.effective_moe_intermediate();
    const bool use_shared_expert = mConfig.model_config && mConfig.model_config->moe_config.has_value() &&
                                   mConfig.model_config->moe_config->use_shared_expert &&
                                   mConfig.lora_config.shared_expert;
    const int shared_D = use_shared_expert && mConfig.model_config->moe_config->shared_expert_size > 0
                             ? mConfig.model_config->moe_config->shared_expert_size
                             : D_moe;
    const int q_out = mConfig.num_query_heads * mConfig.head_size;
    const int E = mConfig.num_experts;

    for (int l = 0; l < mConfig.num_layers; ++l) {
        auto& b = mMaster.blocks[l];
        unsigned long long base = static_cast<unsigned long long>(l) * 32ULL;
        init_layer(b.attention.q, C, base + 0);
        init_layer(b.attention.k, C, base + 1);
        init_layer(b.attention.v, C, base + 2);
        init_layer(b.attention.o, q_out, base + 3);

        // Linear-attention LoRA.
        for (int i = 0; i < 5; ++i) {
            auto& layer = b.linear_attn.at(i);
            if (layer.has_value()) {
                // A subsequence range of its own: base + k (k < 32) is layer l's, and the per-expert and
                // shared slots already reach past it, so offset far above every per-layer range.
                init_layer(layer, static_cast<int>(layer->A.Sizes[1]),
                           (1ULL << 40) + static_cast<unsigned long long>(l) * 8ULL + static_cast<unsigned long long>(i));
            }
        }

        // Dense MLP LoRA
        init_layer(b.mlp.gate, C, base + 4);
        init_layer(b.mlp.gate_up, C, base + 5);
        init_layer(b.mlp.up, C, base + 6);
        init_layer(b.mlp.down, D, base + 7);

        // MoE expert LoRA (fan-in: the experts' input width, the hidden size or a latent MoE's latent width)
        const int C_expert = mConfig.expert_in(l);
        if (b.moe.use_grouped) {
            init_grouped(b.moe.grouped.gate, C_expert, base + 8);
            init_grouped(b.moe.grouped.gate_up, C_expert, base + 9);
            init_grouped(b.moe.grouped.up, C_expert, base + 10);
            init_grouped(b.moe.grouped.down, D_moe, base + 11);
        } else {
            for (int e = 0; e < (int)b.moe.experts.size(); ++e) {
                auto& expert = b.moe.experts[e];
                // Use separate subsequence space for each expert to avoid correlation
                unsigned long long expert_base = base + 8ULL + static_cast<unsigned long long>(e) * 5ULL;
                init_layer(expert.gate, C_expert, expert_base + 0);
                init_layer(expert.gate_up, C_expert, expert_base + 1);
                init_layer(expert.up, C_expert, expert_base + 2);
                init_layer(expert.down, D_moe, expert_base + 3);
            }
        }

        if (b.moe.shared.has_value()) {
            init_layer(b.moe.shared->up, C, base + 100);
            init_layer(b.moe.shared->down, shared_D, base + 101);
            // Shared gate: its own range above the router's (1 << 41) so no other slot's stream is reused.
            init_layer(b.moe.shared->gate, C, (1ULL << 42) + static_cast<unsigned long long>(l));
        }

        // Router LoRA (train_router): A like every other target, B = 0. Left out, A kept its allocation's
        // contents (zeros in practice), and with A = B = 0 both gradients vanish, so the router LoRA never
        // moved. Its own subsequence range, above the linear-attention one.
        if (b.router.has_value()) {
            init_layer(b.router, C, (1ULL << 41) + static_cast<unsigned long long>(l));
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    comm.barrier();
}

void ModularLoRAWeightsManager::import_from_file(const std::string& file_name, NCCLCommunicator& comm) {
    if (!enabled()) return;
    mContentsValid = true;
    // Every adapter tensor this trainer allocated must come from the file. Loading is by name and skips
    // what the file lacks, so an adapter with fewer modules (e.g. a Qwen3.5-family adapter from before
    // linear-attention LoRA) used to import "successfully" with the missing adapters left at their fresh
    // init -- and a resumed optimizer state sized for the old adapter then indexed past its buffers.
    {
        std::unordered_set<std::string> present;
        try {
            SafeTensorsReader reader(file_name);
            for (const auto& entry : reader.entries()) present.insert(entry.name());
        } catch (std::exception& e) {
            throw std::runtime_error(fmt::format("Error reading adapter file '{}': {}", file_name, e.what()));
        }
        std::vector<std::string> missing;
        std::size_t allocated = 0;
        iterate_tensors([&](std::string name, const TensorShard&) {
            ++allocated;
            if (!present.contains(name)) missing.push_back(std::move(name));
        });
        // Adapters exported before the shared expert's gate_proj took an adapter carry its up / down only. Such an
        // adapter keeps its function exactly: the missing shared gate starts as a fresh one (A ~ N(0, 1/(3C)) from
        // seed 0, the same on every rank; B = 0, so its delta is zero). Only these names may be absent, and only as
        // whole pairs: a file with one half of a pair is refused below like any other missing tensor.
        const bool only_shared_gate =
            !missing.empty() && std::all_of(missing.begin(), missing.end(), [&](const std::string& n) {
                if (n.find(".mlp.shared_experts.gate_proj.lora_") == std::string::npos) return false;
                std::string other = n;
                const auto a = other.find(".lora_A.");
                const auto b = other.find(".lora_B.");
                if (a != std::string::npos) other.replace(a, 8, ".lora_B.");
                else if (b != std::string::npos) other.replace(b, 8, ".lora_A.");
                else return false;
                return !present.contains(other);
            });
        mSharedGateFilled = only_shared_gate;
        if (only_shared_gate) {
            if (mConfig.shard_idx == 0)
                std::fprintf(stderr,
                             "[LoRA] adapter '%s' has no shared-expert gate_proj adapter (%zu tensors, exported before "
                             "it existed): starting it fresh (B = 0, the adapter's function unchanged)\n",
                             file_name.c_str(), missing.size());
            const int C = mConfig.hidden_size;
            const float std_a = 1.0f / std::sqrt(3.0f * static_cast<float>(C));
            for (int l = 0; l < static_cast<int>(mMaster.blocks.size()); ++l) {
                auto& b = mMaster.blocks[static_cast<std::size_t>(l)];
                if (!b.moe.shared.has_value() || !b.moe.shared->gate.has_value()) continue;
                fill_normal(b.moe.shared->gate->A, b.moe.shared->gate->A.nelem(), 0.0f, std_a, /*seed=*/0,
                            (1ULL << 42) + static_cast<unsigned long long>(l), nullptr);
                fill_zero(b.moe.shared->gate->B, nullptr);
            }
            missing.clear();
        }
        if (!missing.empty()) {
            std::string examples;
            for (std::size_t i = 0; i < missing.size() && i < 4; ++i) examples += (i ? ", " : "") + missing[i];
            const bool linear = std::any_of(missing.begin(), missing.end(), [](const std::string& n) {
                return n.find(".linear_attn.") != std::string::npos;
            });
            throw std::runtime_error(fmt::format(
                "adapter '{}' lacks {} of the {} LoRA tensors this trainer's lora_target_modules allocate (e.g. {}). "
                "Configure the trainer with the adapter's own target modules{}",
                file_name, missing.size(), allocated, examples,
                linear ? ": an adapter trained before linear-attention LoRA on a Qwen3.5-family model covers only "
                         "[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj] (`all` now also adapts "
                         "linear_attn.in_proj_qkv/in_proj_z/in_proj_a/in_proj_b/out_proj)"
                       : ""));
        }
    }
    load_safetensors(file_name, *this, /*allow_cast=*/true);
    advance_sync_generation();
    CUDA_CHECK(cudaDeviceSynchronize());
    comm.barrier();
}

bool ModularLoRAWeightsManager::has_ep_local_grouped() const {
    if (mConfig.effective_grouped_experts() >= mConfig.num_experts) {
        return false;
    }
    for (const auto& block : mMaster.blocks) {
        if (!block.moe.use_grouped) continue;
        const auto& g = block.moe.grouped;
        if (g.gate.has_value() || g.gate_up.has_value() || g.up.has_value() || g.down.has_value()) {
            return true;
        }
    }
    return false;
}

void ModularLoRAWeightsManager::gather_grouped_for_export(NCCLCommunicator& comm) const {
    const int local_E = mConfig.effective_grouped_experts();
    const int global_E = mConfig.num_experts;
    const int num_shards = global_E / local_E;
    if (num_shards != comm.world_size()) {
        throw std::runtime_error(
            fmt::format("EP adapter export: expert shards ({}) must equal world size ({}) in v1 "
                        "(ep_size == world_size). Save with dp_size == 1 or merge offline.",
                        num_shards,
                        comm.world_size()));
    }
    const int shard_idx = mConfig.grouped_expert_base / local_E;

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t done = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));

    for (int l = 0; l < (int)mMaster.blocks.size(); ++l) {
        const auto& block = mMaster.blocks[l];
        if (!block.moe.use_grouped) continue;

        // Collect this layer's grouped tensors, then run one A2A transaction.
        std::vector<std::pair<std::string, const TensorShard*>> locals;
        auto add = [&](const std::optional<LoRAGroupedLayerWeights<TensorShard>>& layer, const char* proj) {
            if (!layer.has_value() || !layer->has_value()) return;
            locals.emplace_back(fmt::format("{}:{}:A", l, proj), &layer->A);
            locals.emplace_back(fmt::format("{}:{}:B", l, proj), &layer->B);
        };
        // Keys must match the proj names used by iterate_tensors' lookup.
        add(block.moe.grouped.gate, "gate_proj");
        add(block.moe.grouped.gate_up, "gate_up_proj");
        add(block.moe.grouped.up, "up_proj");
        add(block.moe.grouped.down, "down_proj");
        if (locals.empty()) continue;

        // Gather this layer into device temps, then stage to HOST and free the
        // device memory: keeping all layers' global tensors device-resident
        // (~4.7 GB at Laguna-S scale) OOMs a nearly-full GPU. The writer's
        // copy from the host staging buffer is host-to-host under UVA.
        cudaEvent_t ready = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(ready, nullptr));
        comm.begin_transaction(ready);
        std::vector<std::pair<std::string, Tensor>> device_temps;
        device_temps.reserve(locals.size());
        for (auto& [key, local] : locals) {
            std::vector<long> gshape(local->Sizes.begin(), local->Sizes.begin() + local->Rank);
            gshape[0] = global_E;
            std::size_t bytes = get_dtype_size(local->DType);
            for (long d : gshape) {
                bytes *= static_cast<std::size_t>(d);
            }
            void* ptr = nullptr;
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
            Tensor global_t = Tensor::from_pointer(static_cast<std::byte*>(ptr), local->Device, local->DType, gshape);
            TensorShard src(static_cast<const Tensor&>(*local), shard_idx, num_shards, gshape);
            comm.schedule_all_gather(src, global_t);
            device_temps.emplace_back(key, global_t);
        }
        comm.execute_transaction(done);
        CUDA_CHECK(cudaEventSynchronize(done));
        CUDA_CHECK(cudaEventDestroy(ready));

        for (auto& [key, dev_t] : device_temps) {
            const std::size_t bytes = dev_t.bytes();
            auto host_buf = std::make_unique<std::byte[]>(bytes);
            CUDA_CHECK(cudaMemcpy(host_buf.get(), dev_t.Data, bytes, cudaMemcpyDeviceToHost));
            std::vector<long> gshape(dev_t.Sizes.begin(), dev_t.Sizes.begin() + dev_t.Rank);
            mExportGathered.emplace(key, Tensor::from_pointer(host_buf.get(), dev_t.Device, dev_t.DType, gshape));
            mExportHostBuffers.push_back(std::move(host_buf));
            CUDA_CHECK(cudaFree(dev_t.Data));
        }
    }
    CUDA_CHECK(cudaEventDestroy(done));
    CUDA_CHECK(cudaDeviceSynchronize());
}

void ModularLoRAWeightsManager::release_export_gathered() const {
    // Gathered tensors point into mExportHostBuffers (host memory) — no cudaFree.
    mExportGathered.clear();
    mExportHostBuffers.clear();
}

ModularLoRAWeightsManager::StagedTensor
ModularLoRAWeightsManager::stage_tensor(std::string name, const TensorShard& t, std::optional<ETensorDType> dtype) {
    StagedTensor s;
    s.name = std::move(name);
    const std::size_t bytes = t.bytes();
    std::vector<long> shape(t.Sizes.begin(), t.Sizes.begin() + t.Rank);
    if (dtype == ETensorDType::BF16 && t.DType == ETensorDType::FP32) {
        // Round to nearest even, as the device's float -> bf16 conversion of the work copies does.
        const std::size_t n = t.nelem();
        std::vector<std::uint32_t> f32(n);
        CUDA_CHECK(cudaMemcpy(f32.data(), t.Data, bytes, cudaMemcpyDefault));
        s.bytes = std::make_unique<std::byte[]>(n * sizeof(std::uint16_t));
        auto* out = reinterpret_cast<std::uint16_t*>(s.bytes.get());
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t x = f32[i];
            out[i] = ((x & 0x7fffffffu) > 0x7f800000u)
                         ? static_cast<std::uint16_t>((x >> 16) | 0x40u)  // NaN stays a (quiet) NaN
                         : static_cast<std::uint16_t>((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
        }
        s.host = Tensor::from_pointer(s.bytes.get(), -1, ETensorDType::BF16, shape);
        return s;
    }
    s.bytes = std::make_unique<std::byte[]>(bytes);
    CUDA_CHECK(cudaMemcpy(s.bytes.get(), t.Data, bytes, cudaMemcpyDefault));
    s.host = Tensor::from_pointer(s.bytes.get(), -1, t.DType, shape);
    return s;
}

void ModularLoRAWeightsManager::write_staged(const std::string& file_name, std::vector<StagedTensor> staged) const {
    mExportStaged = std::move(staged);
    try {
        write_safetensors(file_name, const_cast<ModularLoRAWeightsManager&>(*this));
    } catch (...) {
        mExportStaged.clear();
        throw;
    }
    mExportStaged.clear();
}

void ModularLoRAWeightsManager::export_stage_local(const std::string& file_name,
                                                   NCCLCommunicator& comm,
                                                   std::optional<ETensorDType> dtype) const {
    // The ranks (one worker thread each, one process) deposit host copies of their own layers' tensors, under the
    // names and per-expert slices export writes, keyed by the output file; rank 0 takes them all and writes it.
    static std::mutex mutex;
    static std::unordered_map<std::string, std::vector<StagedTensor>> table;
    std::vector<StagedTensor> mine;
    CUDA_CHECK(cudaDeviceSynchronize());
    const_cast<ModularLoRAWeightsManager&>(*this).iterate_tensors([&](std::string name, const TensorShard& t) {
        mine.push_back(stage_tensor(std::move(name), t, dtype));
    });
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto& slot = table[file_name];
        for (auto& s : mine)
            slot.push_back(std::move(s));
    }
    comm.barrier();
    if (comm.rank() == 0) {
        std::vector<StagedTensor> all;
        {
            std::lock_guard<std::mutex> lock(mutex);
            all = std::move(table[file_name]);
            table.erase(file_name);
        }
        write_staged(file_name, std::move(all));
    }
    comm.barrier();
}

void ModularLoRAWeightsManager::export_to_file(const std::string& file_name,
                                               NCCLCommunicator& comm,
                                               std::optional<ETensorDType> dtype) const {
    if (!enabled()) return;
    if (stage_local()) {
        // dispatch-PP stage-local: each rank holds only its own stages' layers.
        export_stage_local(file_name, comm, dtype);
        return;
    }
    if (has_ep_local_grouped()) {
        // Each rank owns a shard of the experts; assemble the full adapter on
        // every rank (all_gather), then rank 0 writes it.
        gather_grouped_for_export(comm);
    }
    if (comm.rank() == 0) {
        if (dtype) {
            // Converted host copies, written as a stage-local export writes its tensors.
            std::vector<StagedTensor> staged;
            CUDA_CHECK(cudaDeviceSynchronize());
            const_cast<ModularLoRAWeightsManager&>(*this).iterate_tensors([&](std::string name, const TensorShard& t) {
                staged.push_back(stage_tensor(std::move(name), t, dtype));
            });
            write_staged(file_name, std::move(staged));
        } else {
            write_safetensors(file_name, const_cast<ModularLoRAWeightsManager&>(*this));
        }
    }
    comm.barrier();
    release_export_gathered();
}

LoRABlockWeights<Tensor>& ModularLoRAWeightsManager::get_block(int layer_idx, cudaStream_t stream) {
    auto& work = mWork.blocks[layer_idx];
    if (!enabled()) return work;

    // Skip sync if this block was already synced during the current generation.
    auto& block_gen = mBlockSyncGen[static_cast<std::size_t>(layer_idx)];
    if (block_gen == mSyncGeneration) {
        return work;
    }
    block_gen = mSyncGeneration;

    auto& master = mMaster.blocks[layer_idx];

    auto sync_tensor = [&](Tensor& dst_t, const TensorShard& src_t, const char* name) {
        if (!dst_t.Data || !src_t.Data) return;
        if (dst_t.nelem() != src_t.nelem()) {
            throw std::logic_error(
                fmt::format("ModularLoRAWeightsManager::get_block: {} nelem mismatch (dst={}, src={})",
                            name,
                            dst_t.nelem(),
                            src_t.nelem()));
        }

        if (dst_t.DType == src_t.DType) {
            CUDA_CHECK(cudaMemcpyAsync(dst_t.Data, src_t.Data, dst_t.bytes(), cudaMemcpyDeviceToDevice, stream));
            return;
        }

        if (dst_t.DType == ETensorDType::BF16 && src_t.DType == ETensorDType::FP32) {
            convert_dtype(dst_t.get<nv_bfloat16>(), src_t.get<float>(), dst_t.nelem(), stream);
            return;
        }
        if (dst_t.DType == ETensorDType::FP32 && src_t.DType == ETensorDType::BF16) {
            convert_dtype(dst_t.get<float>(), src_t.get<nv_bfloat16>(), dst_t.nelem(), stream);
            return;
        }

        throw std::logic_error(
            fmt::format("ModularLoRAWeightsManager::get_block: unsupported dtype cast for {} (src={}, dst={})",
                        name,
                        dtype_to_str(src_t.DType),
                        dtype_to_str(dst_t.DType)));
    };

    auto sync_layer = [&](std::optional<LoRALayerWeights<Tensor>>& dst,
                          const std::optional<LoRALayerWeights<TensorShard>>& src,
                          const char* layer_name) {
        if (!dst.has_value() || !src.has_value()) return;
        sync_tensor(dst->A, src->A, (std::string(layer_name) + ".A").c_str());
        sync_tensor(dst->B, src->B, (std::string(layer_name) + ".B").c_str());
    };

    auto sync_grouped = [&](std::optional<LoRAGroupedLayerWeights<Tensor>>& dst,
                            const std::optional<LoRAGroupedLayerWeights<TensorShard>>& src,
                            const char* layer_name) {
        if (!dst.has_value() || !src.has_value()) return;
        sync_tensor(dst->A, src->A, (std::string(layer_name) + ".A").c_str());
        sync_tensor(dst->B, src->B, (std::string(layer_name) + ".B").c_str());
    };

    sync_layer(work.attention.q, master.attention.q, "q_proj");
    sync_layer(work.attention.k, master.attention.k, "k_proj");
    sync_layer(work.attention.v, master.attention.v, "v_proj");
    sync_layer(work.attention.o, master.attention.o, "o_proj");
    for (int i = 0; i < 5; ++i) {
        const std::string name = "linear_attn." + std::string(kLinearAttentionLoRANames[static_cast<std::size_t>(i)]);
        sync_layer(work.linear_attn.at(i), master.linear_attn.at(i), name.c_str());
    }

    // A block can contain both a dense MLP and grouped experts (Gemma4 MoE).
    // Sync every allocated projection; the dense work buffers must not retain
    // uninitialized data or an adapter from an earlier policy version.
    sync_layer(work.mlp.gate, master.mlp.gate, "gate_proj");
    sync_layer(work.mlp.gate_up, master.mlp.gate_up, "gate_up_proj");
    sync_layer(work.mlp.up, master.mlp.up, "up_proj");
    sync_layer(work.mlp.down, master.mlp.down, "down_proj");

    if (work.moe.use_grouped) {
        sync_grouped(work.moe.grouped.gate, master.moe.grouped.gate, "moe_gate_grouped");
        sync_grouped(work.moe.grouped.gate_up, master.moe.grouped.gate_up, "moe_gate_up_grouped");
        sync_grouped(work.moe.grouped.up, master.moe.grouped.up, "moe_up_grouped");
        sync_grouped(work.moe.grouped.down, master.moe.grouped.down, "moe_down_grouped");
    } else {
        // MoE expert LoRA
        for (int e = 0; e < (int)master.moe.experts.size(); ++e) {
            auto& master_expert = master.moe.experts[e];
            auto& work_expert = work.moe.experts[e];
            std::string expert_prefix = fmt::format("expert_{}", e);
            sync_layer(work_expert.gate, master_expert.gate, (expert_prefix + "_gate").c_str());
            sync_layer(work_expert.gate_up, master_expert.gate_up, (expert_prefix + "_gate_up").c_str());
            sync_layer(work_expert.up, master_expert.up, (expert_prefix + "_up").c_str());
            sync_layer(work_expert.down, master_expert.down, (expert_prefix + "_down").c_str());
        }
    }

    if (work.moe.shared.has_value() && master.moe.shared.has_value()) {
        sync_layer(work.moe.shared->gate, master.moe.shared->gate, "moe_shared_gate");
        sync_layer(work.moe.shared->up, master.moe.shared->up, "moe_shared_up");
        sync_layer(work.moe.shared->down, master.moe.shared->down, "moe_shared_down");
    }

    // Sync router LoRA (when train_router is enabled)
    sync_layer(work.router, master.router, "router");

    return work;
}

LoRABlockWeights<TensorShard>& ModularLoRAWeightsManager::get_master_block(int layer_idx, cudaStream_t stream) {
    (void)stream;
    return mMaster.blocks[layer_idx];
}

std::size_t ModularLoRAWeightsManager::num_parameters() const {
    if (!enabled()) return 0;

    const std::size_t r = static_cast<std::size_t>(mConfig.lora_config.rank);
    const std::size_t C = static_cast<std::size_t>(mConfig.hidden_size);
    const std::size_t D = static_cast<std::size_t>(mConfig.intermediate_size);
    const std::size_t D_moe = static_cast<std::size_t>(mConfig.effective_moe_intermediate());
    const std::size_t Hq = static_cast<std::size_t>(mConfig.num_query_heads);
    const std::size_t Hkv = static_cast<std::size_t>(mConfig.num_kv_heads);
    const std::size_t Hs = static_cast<std::size_t>(mConfig.head_size);
    const std::size_t q_out = Hq * Hs;
    const std::size_t kv_out = Hkv * Hs;
    const std::size_t E = static_cast<std::size_t>(mConfig.num_experts);
    const bool use_shared_expert = mConfig.model_config && mConfig.model_config->moe_config.has_value() &&
                                   mConfig.model_config->moe_config->use_shared_expert &&
                                   mConfig.lora_config.shared_expert;
    const std::size_t shared_D = use_shared_expert && mConfig.model_config->moe_config->shared_expert_size > 0
                                     ? static_cast<std::size_t>(mConfig.model_config->moe_config->shared_expert_size)
                                     : D_moe;

    std::size_t per_layer = 0;

    // Attention LoRA parameters
    if (mConfig.lora_config.applies_to_q()) per_layer += r * C + q_out * r;
    if (mConfig.lora_config.applies_to_k()) per_layer += r * C + kv_out * r;
    if (mConfig.lora_config.applies_to_v()) per_layer += r * C + kv_out * r;
    if (mConfig.lora_config.applies_to_o()) per_layer += r * q_out + C * r;

    // MLP LoRA parameters (dense or MoE)
    if (mConfig.is_moe && E > 0) {
        // Per-expert LoRA for MoE models (at the routed-expert rank)
        const std::size_t re = static_cast<std::size_t>(mConfig.lora_config.routed_expert_rank());
        std::size_t per_expert = 0;
        if (mConfig.lora_config.applies_to_gate()) per_expert += re * C + D_moe * re;
        if (mConfig.lora_config.applies_to_gate_up()) per_expert += re * C + (2 * D_moe) * re;
        if (mConfig.lora_config.applies_to_up()) per_expert += re * C + D_moe * re;
        if (mConfig.lora_config.applies_to_down()) per_expert += re * D_moe + C * re;
        per_layer += per_expert * E;

        if (use_shared_expert) {
            if (mConfig.lora_config.applies_to_gate() && mConfig.shared_gate_target) per_layer += r * C + shared_D * r;
            if (mConfig.lora_config.applies_to_up()) per_layer += r * C + shared_D * r;
            if (mConfig.lora_config.applies_to_down()) per_layer += r * shared_D + C * r;
        }

        // Router LoRA parameters (when train_router is enabled)
        // Router shape: (hidden_size -> num_experts), so lora_A: (r, C), lora_B: (E, r)
        if (mConfig.train_router) {
            per_layer += r * C + E * r;
        }
    } else {
        // Dense MLP LoRA
        if (mConfig.lora_config.applies_to_gate()) per_layer += r * C + D * r;
        if (mConfig.lora_config.applies_to_gate_up()) per_layer += r * C + (2 * D) * r;
        if (mConfig.lora_config.applies_to_up()) per_layer += r * C + D * r;
        if (mConfig.lora_config.applies_to_down()) per_layer += r * D + C * r;
    }

    std::size_t linear = 0;  // linear-attention mixers: exact per-layer geometry
    for (const auto& shapes : mConfig.linear_shapes) {
        for (int i = 0; i < 5; ++i) {
            const auto& shape = shapes[static_cast<std::size_t>(i)];
            if (mConfig.lora_config.applies_to_linear(i) && shape.input > 0 && shape.output > 0)
                linear += r * static_cast<std::size_t>(shape.input) + static_cast<std::size_t>(shape.output) * r;
        }
    }
    return per_layer * static_cast<std::size_t>(mConfig.num_layers) + linear;
}

namespace {

std::size_t align_up_bytes(std::size_t value, std::size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

// Walk every allocated (.Data != nullptr) leaf Tensor/TensorShard in the
// LoRA weights set. `visit` is invoked once per live leaf in a stable,
// layer-major order so master and work traversals match offset-for-offset
// when the same visitor stride is used on both. `TSet` is resolved to the
// caller's const-qualification so the same walker serves both read-only
// sizing and in-place rebinding.
template <typename TSet, typename F>
void for_each_lora_tensor(TSet& set, F&& visit) {
    auto visit_layer = [&](auto& layer) {
        if (!layer.has_value()) return;
        if (layer->A.Data) visit(layer->A);
        if (layer->B.Data) visit(layer->B);
    };
    auto visit_grouped = [&](auto& layer) {
        if (!layer.has_value()) return;
        if (layer->A.Data) visit(layer->A);
        if (layer->B.Data) visit(layer->B);
    };

    for (auto& block : set.blocks) {
        visit_layer(block.attention.q);
        visit_layer(block.attention.k);
        visit_layer(block.attention.v);
        visit_layer(block.attention.o);

        visit_layer(block.linear_attn.in_proj_qkv);
        visit_layer(block.linear_attn.in_proj_z);
        visit_layer(block.linear_attn.in_proj_a);
        visit_layer(block.linear_attn.in_proj_b);
        visit_layer(block.linear_attn.out_proj);

        visit_layer(block.mlp.gate);
        visit_layer(block.mlp.gate_up);
        visit_layer(block.mlp.up);
        visit_layer(block.mlp.down);

        if (block.moe.shared.has_value()) {
            visit_layer(block.moe.shared->gate);
            visit_layer(block.moe.shared->gate_up);
            visit_layer(block.moe.shared->up);
            visit_layer(block.moe.shared->down);
        }

        if (block.moe.use_grouped) {
            visit_grouped(block.moe.grouped.gate);
            visit_grouped(block.moe.grouped.gate_up);
            visit_grouped(block.moe.grouped.up);
            visit_grouped(block.moe.grouped.down);
        } else {
            for (auto& expert : block.moe.experts) {
                visit_layer(expert.gate);
                visit_layer(expert.gate_up);
                visit_layer(expert.up);
                visit_layer(expert.down);
            }
        }

        visit_layer(block.router);
    }
}

}  // namespace

std::size_t ModularLoRAWeightsManager::total_persistent_bytes() const {
    if (!enabled()) return 0;
    std::size_t total = 0;
    for_each_lora_tensor(mMaster, [&](const Tensor& t) {
        total = align_up_bytes(total, 256);
        total += t.bytes();
    });
    for_each_lora_tensor(mWork, [&](const Tensor& t) {
        total = align_up_bytes(total, 256);
        total += t.bytes();
    });
    return total;
}

std::size_t ModularLoRAWeightsManager::release_storage_for_persistent_arena(std::size_t max_bytes) {
    if (!enabled() || mContentsValid || !mArenaPending.empty() || max_bytes == 0) return 0;

    // Lay the slab out before freeing anything, in the rebind's order.
    std::size_t cursor = 0;
    auto plan = [&](auto& tensor) {
        const std::size_t bytes = tensor.bytes();
        if (bytes == 0) return;
        cursor = align_up_bytes(cursor, 256);
        mArenaPending.push_back({&tensor, cursor});
        cursor += bytes;
    };
    for_each_lora_tensor(mMaster, plan);
    for_each_lora_tensor(mWork, plan);
    if (cursor > max_bytes) {
        // Leave everything in place: the rebind reports the shortfall.
        mArenaPending.clear();
        return 0;
    }

    std::size_t released = 0;
    for (const auto& pending : mArenaPending) {
        Tensor& tensor = *pending.tensor;
        released += tensor.bytes();
        float* preserved_stats = tensor.Stats;
        const int device = tensor.Device;
        mAllocator->free(tensor);  // clears Data
        tensor.Device = device;
        tensor.Stats = preserved_stats;
    }
    return released;
}

void ModularLoRAWeightsManager::restore_released_storage() {
    for (const auto& pending : mArenaPending) {
        Tensor& tensor = *pending.tensor;
        std::vector<long> shape(tensor.Sizes.begin(), tensor.Sizes.begin() + tensor.Rank);
        tensor.Data = mAllocator->allocate(tensor.DType, "lora_adapter", EAllocationType::ON_DEVICE, shape).Data;
    }
    mArenaPending.clear();
}

std::size_t ModularLoRAWeightsManager::rebind_to_persistent_arena(std::byte* arena_base,
                                                                  std::size_t max_bytes,
                                                                  cudaStream_t stream) {
    if (!enabled()) return 0;
    if (arena_base == nullptr || max_bytes == 0) {
        restore_released_storage();
        return 0;
    }

    // Released tensors keep the slots release_storage_for_persistent_arena() gave them, at the
    // front of the slab; anything still in its own storage is copied in after them.
    std::size_t cursor = mArenaPending.empty() ? 0 : mArenaPending.back().offset + mArenaPending.back().tensor->bytes();
    if (cursor > max_bytes) {
        throw std::logic_error("ModularLoRAWeightsManager::rebind_to_persistent_arena: released tensors need " +
                               std::to_string(cursor) + " bytes, slab is " + std::to_string(max_bytes));
    }
    std::size_t rebound = 0;

    auto rebind_tensor = [&](auto& tensor) {
        if (tensor.Data == nullptr) return;
        const std::size_t bytes = tensor.bytes();
        if (bytes == 0) return;
        cursor = align_up_bytes(cursor, 256);
        if (cursor + bytes > max_bytes) {
            throw std::runtime_error("ModularLoRAWeightsManager::rebind_to_persistent_arena: slab capacity " +
                                     std::to_string(max_bytes) + " exhausted at cursor " + std::to_string(cursor) +
                                     " needing " + std::to_string(bytes));
        }
        std::byte* slot = arena_base + cursor;
        CUDA_CHECK(cudaMemcpyAsync(slot, tensor.Data, bytes, cudaMemcpyDeviceToDevice, stream));
        float* preserved_stats = tensor.Stats;
        const int device = tensor.Device;
        mAllocator->free(tensor);  // clears tensor.Data
        tensor.Data = slot;
        tensor.Device = device;
        tensor.Stats = preserved_stats;
        cursor += bytes;
        ++rebound;
    };

    for_each_lora_tensor(mMaster, rebind_tensor);
    for_each_lora_tensor(mWork, rebind_tensor);

    // Released before the arena existed, with nothing written yet: bind in place. These were
    // null above, so the copy walk skipped them.
    const std::size_t bound_in_place = mArenaPending.size();
    for (const auto& pending : mArenaPending) {
        pending.tensor->Data = arena_base + pending.offset;
    }
    mArenaPending.clear();

    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (const char* dbg = std::getenv("SUROGATE_DEBUG_ARENA_CONSUME")) {
        if (std::string(dbg) == "1") {
            std::cerr << "[arena-consume lora_persistent] rebound=" << rebound << " bound_in_place=" << bound_in_place
                      << " bytes_used=" << cursor << " slab_bytes=" << max_bytes << "\n";
        }
    }

    return cursor;
}

std::string ModularLoRAWeightsManager::layer_prefix(int layer) const {
    return fmt::format("{}.{}", mConfig.tensor_prefix, layer);
}

std::array<std::string, 4> ModularLoRAWeightsManager::attention_names(int layer) const {
    if (layer >= 0 && static_cast<std::size_t>(layer) < mConfig.attention_names.size()) {
        return mConfig.attention_names[static_cast<std::size_t>(layer)];
    }
    return {mConfig.lora_config.q_proj_name, "k_proj", "v_proj", mConfig.lora_config.o_proj_name};
}

void ModularLoRAWeightsManager::iterate_tensors(const std::function<void(std::string, const TensorShard&)>& callback) {
    if (!enabled()) return;
    if (!mExportStaged.empty()) {
        // Rank 0 writing a stage-local export: every rank's staged tensors, this rank's own included.
        for (const auto& s : mExportStaged)
            callback(s.name, TensorShard(s.host));
        return;
    }
    mContentsValid = true;  // the callback may write (a checkpoint load)

    for (int l = 0; l < (int)mMaster.blocks.size(); ++l) {
        const std::string prefix = layer_prefix(l);
        const auto names = attention_names(l);
        auto& block = mMaster.blocks[l];
        // A model's own module paths (Config::module_names) where it has them; the PEFT layout otherwise.
        const LoRAModuleNames* own = module_names(l);
        auto own_or = [](const std::string* own_path, std::string peft_path) {
            return (own_path && !own_path->empty()) ? *own_path : peft_path;
        };

        auto emit = [&](const std::string& path, const auto& layer) {
            callback(path + ".lora_A.weight", layer->A);
            callback(path + ".lora_B.weight", layer->B);
        };
        if (block.attention.q.has_value()) {
            emit(own_or(own ? &own->attention[0] : nullptr, prefix + ".self_attn." + names[0]), block.attention.q);
        }
        if (block.attention.k.has_value()) {
            emit(own_or(own ? &own->attention[1] : nullptr, prefix + ".self_attn." + names[1]), block.attention.k);
        }
        if (block.attention.v.has_value()) {
            emit(own_or(own ? &own->attention[2] : nullptr, prefix + ".self_attn." + names[2]), block.attention.v);
        }
        if (block.attention.o.has_value()) {
            emit(own_or(own ? &own->attention[3] : nullptr, prefix + ".self_attn." + names[3]), block.attention.o);
        }

        // Linear-attention mixer LoRA: the HF module names (<layer>.linear_attn.<proj>).
        for (int i = 0; i < 5; ++i) {
            const auto& layer = block.linear_attn.at(i);
            if (!layer.has_value()) continue;
            emit(own_or(own ? &own->linear[static_cast<std::size_t>(i)] : nullptr,
                        prefix + ".linear_attn." + std::string(kLinearAttentionLoRANames[static_cast<std::size_t>(i)])),
                 layer);
        }

        // Dense MLP LoRA
        if (block.mlp.gate.has_value()) {
            emit(prefix + ".mlp.gate_proj", block.mlp.gate);
        }
        if (block.mlp.gate_up.has_value()) {
            emit(prefix + ".mlp.gate_up_proj", block.mlp.gate_up);
        }
        if (block.mlp.up.has_value()) {
            emit(own_or(own ? &own->mlp_up : nullptr, prefix + ".mlp.up_proj"), block.mlp.up);
        }
        if (block.mlp.down.has_value()) {
            emit(own_or(own ? &own->mlp_down : nullptr, prefix + ".mlp.down_proj"), block.mlp.down);
        }

        // MoE expert LoRA
        if (block.moe.use_grouped) {
            // Export grouped tensors in per-expert format for PEFT compatibility
            // Grouped tensors have shape [num_grouped_experts, ...], slice along
            // dim 0. Under EP each rank holds a shard of the experts; names use
            // GLOBAL expert ids so per-rank iteration (optimizer, import) stays
            // consistent and export_to_file can assemble the full adapter.
            auto& g = block.moe.grouped;
            // During an EP export, gathered global tensors (all experts) stand in
            // for the local shard; otherwise iterate the local experts under
            // their global ids.
            const bool use_gathered = !mExportGathered.empty();
            const int num_experts = use_gathered ? mConfig.num_experts : mConfig.effective_grouped_experts();
            const int expert_base = use_gathered ? 0 : mConfig.grouped_expert_base;

            // Expert e's module path: <own experts>.<e>.<own leaf> where the model names its adapters, else PEFT's
            // <prefix>.mlp.experts.<e>.<proj>.
            auto expert_module = [&](int e, const char* proj_name, const std::string* own_leaf) {
                if (own && !own->experts.empty() && own_leaf && !own_leaf->empty()) {
                    return fmt::format("{}.{}.{}", own->experts, e, *own_leaf);
                }
                return fmt::format("{}.mlp.experts.{}.{}", prefix, e, proj_name);
            };
            auto export_grouped_layer = [&](const std::optional<LoRAGroupedLayerWeights<TensorShard>>& layer,
                                            const char* proj_name,
                                            const std::string* own_leaf = nullptr) {
                if (!layer.has_value() || !layer->has_value()) return;
                TensorShard A_src = layer->A;
                TensorShard B_src = layer->B;
                if (use_gathered) {
                    auto a_it = mExportGathered.find(fmt::format("{}:{}:A", l, proj_name));
                    auto b_it = mExportGathered.find(fmt::format("{}:{}:B", l, proj_name));
                    if (a_it == mExportGathered.end() || b_it == mExportGathered.end()) {
                        throw std::logic_error(fmt::format(
                            "EP adapter export: missing gathered tensors for layer {} proj {}", l, proj_name));
                    }
                    A_src = TensorShard(a_it->second);
                    B_src = TensorShard(b_it->second);
                }
                for (int e = 0; e < num_experts; ++e) {
                    const std::string module_path = expert_module(expert_base + e, proj_name, own_leaf);
                    // Slice out expert e from dim 0: A[e,:,:] and B[e,:,:]
                    TensorShard A_slice = TensorShard(slice(A_src, 0, e, e + 1));
                    TensorShard B_slice = TensorShard(slice(B_src, 0, e, e + 1));
                    // Remove the leading dimension of size 1 by adjusting shape
                    // A: [1, rank, in] -> [rank, in], B: [1, out, rank] -> [out, rank]
                    A_slice.Rank = A_src.Rank - 1;
                    B_slice.Rank = B_src.Rank - 1;
                    for (int d = 0; d < A_slice.Rank; ++d)
                        A_slice.Sizes[d] = A_slice.Sizes[d + 1];
                    for (int d = 0; d < B_slice.Rank; ++d)
                        B_slice.Sizes[d] = B_slice.Sizes[d + 1];
                    // Update global shape to match local shape (not sharded)
                    std::copy(A_slice.Sizes.begin(), A_slice.Sizes.end(), A_slice.GlobalShape.begin());
                    std::copy(B_slice.Sizes.begin(), B_slice.Sizes.end(), B_slice.GlobalShape.begin());
                    callback(module_path + ".lora_A.weight", A_slice);
                    callback(module_path + ".lora_B.weight", B_slice);
                }
            };

            export_grouped_layer(g.gate, "gate_proj");
            export_grouped_layer(g.gate_up, "gate_up_proj");
            export_grouped_layer(g.up, "up_proj", own ? &own->expert_up : nullptr);
            export_grouped_layer(g.down, "down_proj", own ? &own->expert_down : nullptr);
        } else {
            // MoE expert LoRA (HuggingFace naming convention: .mlp.experts.{e}.{proj})
            for (int e = 0; e < (int)block.moe.experts.size(); ++e) {
                auto& expert = block.moe.experts[e];
                std::string expert_prefix = fmt::format("{}.mlp.experts.{}", prefix, e);
                const bool own_experts = own && !own->experts.empty();
                const std::string own_prefix = own_experts ? fmt::format("{}.{}", own->experts, e) : std::string();

                if (expert.gate.has_value()) {
                    emit(expert_prefix + ".gate_proj", expert.gate);
                }
                if (expert.gate_up.has_value()) {
                    emit(expert_prefix + ".gate_up_proj", expert.gate_up);
                }
                if (expert.up.has_value()) {
                    emit(own_experts && !own->expert_up.empty() ? own_prefix + "." + own->expert_up
                                                                : expert_prefix + ".up_proj",
                         expert.up);
                }
                if (expert.down.has_value()) {
                    emit(own_experts && !own->expert_down.empty() ? own_prefix + "." + own->expert_down
                                                                  : expert_prefix + ".down_proj",
                         expert.down);
                }
            }
        }

        if (block.moe.shared.has_value()) {
            std::string shared_prefix = fmt::format("{}.mlp.shared_experts", prefix);
            if (block.moe.shared->gate.has_value()) {
                emit(shared_prefix + ".gate_proj", block.moe.shared->gate);
            }
            if (block.moe.shared->up.has_value()) {
                emit(own_or(own ? &own->shared_up : nullptr, shared_prefix + ".up_proj"), block.moe.shared->up);
            }
            if (block.moe.shared->down.has_value()) {
                emit(own_or(own ? &own->shared_down : nullptr, shared_prefix + ".down_proj"), block.moe.shared->down);
            }
        }

        // Export router LoRA (if train_router is enabled) - PEFT-compatible format
        if (block.router.has_value() && block.router->has_value()) {
            callback(prefix + ".mlp.gate.lora_A.weight", block.router->A);
            callback(prefix + ".mlp.gate.lora_B.weight", block.router->B);
        }
    }
}

}  // namespace modules
