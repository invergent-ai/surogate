// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// DSL model wrapper (IR validation + execution).

#include "runtime/dsl/dsl_model.h"
#include "runtime/dsl/dispatch_pp_plan.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "runtime/executor/graph_executor.h"
#include "runtime/dsl/dsl_grad_store.h"
#include "runtime/dsl/dsl_runtime.h"
#include "runtime/dsl/tensor_role.h"
#include "runtime/core/qlora_provider.h"
#include "runtime/dsl/dsl_weight_manager.h"
#include "runtime/dsl/dsl_model_internal.h"
#include "runtime/dsl/per_layer_dims.h"
#include "runtime/lora/lora_attention_geometry.h"
#include "kernels/kernels.h"
#include "runtime/core/forward_hooks.h"
#include "runtime/core/backward_hooks.h"
#include "runtime/lora/lora_utils.h"
#include "runtime/lora/lora_model_utils.h"
#include "runtime/qlora/generic_qlora_provider.h"
#include "runtime/qlora/dsl_qlora_pipeline.h"
#include "runtime/executor/graph_executor_utils.h"
#include "runtime/core/model_config.h"
#include "runtime/optimizers/adamw_8bit.h"
#include "runtime/optimizers/adamw_8bit_optimizer.h"
#include "runtime/optimizers/adamw_optimizer.h"
#include "runtime/optimizers/normuon.h"
#include "runtime/optimizers/normuon_optimizer.h"
#include "runtime/core/fp8_scaling_state.h"
#include "utilities/comm.h"
#include "utilities/comm.h"
#include "utilities/dtype.h"
#include "utilities/safetensors.h"
#include "serve/core/unified_memory.h"

namespace dsl {

std::vector<int> dispatch_pp_layer_stages(int num_layers) {
    std::vector<int> stage_of;
    if (num_layers <= 0) return stage_of;
    if (const char* plan = std::getenv("SUROGATE_DISPATCH_STAGE_PLAN"); plan && *plan) {
        std::string_view rest(plan);
        for (int stage = 0; !rest.empty(); ++stage) {
            const std::size_t comma = rest.find(',');
            const int size = std::atoi(std::string(rest.substr(0, comma)).c_str());
            if (size <= 0) {
                throw std::runtime_error(
                    fmt::format("SUROGATE_DISPATCH_STAGE_PLAN={}: stage sizes must be positive", plan));
            }
            stage_of.insert(stage_of.end(), static_cast<std::size_t>(size), stage);
            if (comma == std::string_view::npos) break;
            rest.remove_prefix(comma + 1);
        }
        if (static_cast<int>(stage_of.size()) != num_layers) {
            throw std::runtime_error(fmt::format("SUROGATE_DISPATCH_STAGE_PLAN={} covers {} layers, the model has {}",
                                                 plan, stage_of.size(), num_layers));
        }
        return stage_of;
    }
    const char* sb_env = std::getenv("SUROGATE_DISPATCH_STAGE_BLOCKS");
    const int sb = sb_env ? std::atoi(sb_env) : 0;
    if (sb <= 0) return stage_of;
    stage_of.resize(static_cast<std::size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l)
        stage_of[static_cast<std::size_t>(l)] = l / sb;
    return stage_of;
}

bool dispatch_pp_stage_residency(int gpus) {
    const char* on = std::getenv("SUROGATE_DISPATCH_STAGE_RESIDENCY");
    if (!on || std::string_view(on) != "1") return false;
    const char* local = std::getenv("SUROGATE_DISPATCH_LORA_LOCAL");
    return local && std::string_view(local) == "1" && gpus > 1;
}

namespace {

/// dispatch-PP stage-local LoRA (SUROGATE_DISPATCH_LORA_LOCAL=1, set by the trainers beside the stage plan): stage s
/// runs on GPU s % gpus (MultiGPUPyTrainer's dispatch loop), so rank `rank` keeps adapters, gradients and optimizer
/// state for its own stages' layers only. Empty: replicated on every rank.
std::vector<std::uint8_t> dispatch_pp_lora_local_layers(int num_layers, int rank, int gpus) {
    const char* on = std::getenv("SUROGATE_DISPATCH_LORA_LOCAL");
    if (!on || std::string_view(on) != "1" || gpus <= 1 || num_layers <= 0) return {};
    const std::vector<int> stage_of = dispatch_pp_layer_stages(num_layers);
    if (stage_of.empty()) {
        throw std::runtime_error("SUROGATE_DISPATCH_LORA_LOCAL=1 needs the dispatch-PP stage plan "
                                 "(SUROGATE_DISPATCH_STAGE_BLOCKS or SUROGATE_DISPATCH_STAGE_PLAN)");
    }
    std::vector<std::uint8_t> local(static_cast<std::size_t>(num_layers), 0);
    for (int l = 0; l < num_layers; ++l)
        local[static_cast<std::size_t>(l)] = (stage_of[static_cast<std::size_t>(l)] % gpus) == rank ? 1 : 0;
    return local;
}

/// dispatch-PP stage residency (see create_dsl_qlora_provider): the layers whose weights this GPU imports and keeps.
/// Same plan as stage-local LoRA (a GPU runs exactly the stages whose adapters it holds); empty = every layer
/// (residency off: SUROGATE_DISPATCH_STAGE_RESIDENCY not 1, no stage-local plan, or one GPU).
std::vector<std::uint8_t> dispatch_pp_resident_layers(int num_layers, int rank, int gpus) {
    if (!dispatch_pp_stage_residency(gpus)) return {};
    return dispatch_pp_lora_local_layers(num_layers, rank, gpus);
}

std::string_view trim_optional(std::string_view name) {
    if (!name.empty() && name.back() == '?') {
        return name.substr(0, name.size() - 1);
    }
    return name;
}

bool ends_with(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() && value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool graph_has_kernel(const Module& module, std::string_view kernel) {
    if (!module.forward.has_value()) {
        return false;
    }
    const auto& ops = module.forward->operations;
    for (const auto& op : ops) {
        if (op.kernel_type == kernel || op.name == kernel) {
            return true;
        }
    }
    return false;
}

bool is_qlora_param_name(std::string_view name) {
    const std::string_view clean = trim_optional(name);
    // Router weights are always kept full precision (not quantized in QLoRA).
    if (tensor_role_is_router_name(clean)) {
        return false;
    }
    int layer_idx = -1;
    std::string field;
    if (internal::parse_block_param(clean, layer_idx, field)) {
        if (!field.empty() && field.back() == '?') {
            field.pop_back();
        }
        if (field == "qkv_weight" || field == "out_weight" || field == "o_proj_weight" || field == "mlp_up_weight" ||
            field == "mlp_down_weight" || field == "up_weight" || field == "down_weight" || field == "ln1_weight" ||
            field == "ln2_weight" || field == "q_norm_weight" || field == "k_norm_weight" ||
            tensor_role_is_expert_weight_name(field) || tensor_role_is_shared_expert_name(field)) {
            return true;
        }
        if (ends_with(field, "in_proj_weight") || ends_with(field, "in_proj_bias") ||
            ends_with(field, "out_proj_weight") || ends_with(field, "out_proj_bias") ||
            ends_with(field, "conv1d_weight") || ends_with(field, "conv1d_bias") || ends_with(field, "conv_weight") ||
            ends_with(field, "conv_bias") || ends_with(field, "A_log") || ends_with(field, "D") ||
            ends_with(field, "D_param") || ends_with(field, "dt_bias") || ends_with(field, "gated_norm_weight") ||
            ends_with(field, "norm_weight")) {
            return true;
        }
        // Qwen3.5 hybrid: full-attention block params
        if (field == "full_q_proj_weight" || field == "full_k_proj_weight" || field == "full_v_proj_weight" ||
            field == "full_out_weight" || field == "full_q_proj_bias" || field == "full_k_proj_bias" ||
            field == "full_v_proj_bias" || field == "full_out_bias") {
            return true;
        }
        // Qwen3.5 hybrid: linear-attention (Gated DeltaNet) block params
        if (field == "lin_in_proj_qkv_weight" || field == "lin_in_proj_z_weight" || field == "lin_in_proj_b_weight" ||
            field == "lin_in_proj_a_weight" || field == "lin_out_weight") {
            return true;
        }
        return false;
    }
    return clean == "embedding" || clean == "embeddings" || clean == "embed_tokens" || clean == "final_norm" ||
           clean == "final_norm_weight" || clean == "norm" || clean == "lm_head" || clean == "lm_head_weight";
}

struct DslConfigView {
    std::optional<long> d_model;
    std::optional<long> d_ff;
    std::optional<long> n_layers;
    std::optional<long> num_query_heads;
    std::optional<long> num_kv_heads;
    std::optional<long> head_size;
    std::optional<long> global_head_dim;
    std::optional<long> max_seq;
    std::optional<long> vocab_size;
    std::optional<double> eps;
    std::optional<bool> use_qkv_bias;
    std::optional<bool> use_qk_norm;
    std::optional<long> sliding_window;
    std::optional<std::vector<int>> layer_types;
    std::optional<std::vector<std::string>> layer_type_names;
    std::optional<long> num_experts;
    std::optional<long> num_experts_per_tok;
    std::optional<long> moe_intermediate_size;
    std::optional<bool> norm_topk_prob;
    std::optional<bool> use_shared_expert;
    std::optional<long> shared_expert_intermediate;
    std::optional<long> linear_conv_kernel_dim;
    std::optional<long> linear_key_head_dim;
    std::optional<long> linear_value_head_dim;
    std::optional<long> linear_num_key_heads;
    std::optional<long> linear_num_value_heads;
    std::optional<long> d_per_layer_input;
    std::optional<long> mamba_num_heads;
    std::optional<long> mamba_head_dim;
    std::optional<long> ssm_state_size;
    std::optional<long> n_groups;
    std::optional<std::string> hybrid_pattern;
    std::optional<double> routed_scaling_factor;
    std::optional<std::string> mlp_activation;
    std::optional<double> sliding_rope_theta;
    std::optional<std::string> sliding_rope_type;
    std::optional<double> sliding_partial_rotary_factor;
    std::optional<double> full_rope_theta;
    std::optional<std::string> full_rope_type;
    std::optional<double> full_partial_rotary_factor;
    // Extra scaling params for the full-attention rope (YaRN etc. — Laguna).
    std::optional<double> full_rope_factor;
    std::optional<long> full_rope_original_max_position_embeddings;
    std::optional<double> full_rope_beta_fast;
    std::optional<double> full_rope_beta_slow;
    std::optional<double> full_rope_attention_factor;
};

std::optional<long> get_long_attr(const AttrMap& map, const char* key) {
    if (const auto* value = internal::find_key(&map, key)) {
        if (auto v = internal::as_int(*value)) {
            return *v;
        }
    }
    return std::nullopt;
}

std::optional<double> get_double_attr(const AttrMap& map, const char* key) {
    if (const auto* value = internal::find_key(&map, key)) {
        if (const auto* f64 = std::get_if<double>(&value->value)) {
            return *f64;
        }
        if (const auto* i64 = std::get_if<std::int64_t>(&value->value)) {
            return static_cast<double>(*i64);
        }
    }
    return std::nullopt;
}

std::optional<bool> get_bool_attr(const AttrMap& map, const char* key) {
    if (const auto* value = internal::find_key(&map, key)) {
        if (auto v = internal::as_bool(*value)) {
            return *v;
        }
    }
    return std::nullopt;
}

std::optional<std::string> get_string_attr(const AttrMap& map, const char* key) {
    if (const auto* value = internal::find_key(&map, key)) {
        if (auto v = internal::as_string(*value)) {
            return std::string(*v);
        }
    }
    return std::nullopt;
}

std::optional<std::vector<int>> get_layer_types_attr(const AttrMap& map, const char* key) {
    if (const auto* value = internal::find_key(&map, key)) {
        if (const auto* list = internal::as_list(*value)) {
            std::vector<int> out;
            out.reserve(list->size());
            for (const auto& item : *list) {
                if (auto v = internal::as_int(item)) {
                    out.push_back((*v != 0) ? 1 : 0);
                    continue;
                }
                auto s = internal::as_string(item);
                if (!s) {
                    out.push_back(0);
                    continue;
                }
                const bool sliding = (s->find("sliding") != std::string::npos);
                out.push_back(sliding ? 1 : 0);
            }
            return out;
        }
    }
    return std::nullopt;
}

std::optional<std::vector<std::string>> get_string_list_attr(const AttrMap& map, const char* key) {
    if (const auto* value = internal::find_key(&map, key)) {
        if (const auto* list = internal::as_list(*value)) {
            std::vector<std::string> out;
            out.reserve(list->size());
            for (const auto& item : *list) {
                if (auto s = internal::as_string(item)) {
                    out.emplace_back(*s);
                } else if (auto v = internal::as_int(item)) {
                    out.emplace_back(std::to_string(*v));
                }
            }
            return out;
        }
    }
    return std::nullopt;
}

std::optional<modules::ActivationType> parse_activation_type(std::string_view name) {
    std::string clean;
    clean.reserve(name.size());
    for (char c : name) {
        clean.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (clean == "swiglu") return modules::ActivationType::SwiGLU;
    if (clean == "geglu") return modules::ActivationType::GeGLU;
    if (clean == "relu") return modules::ActivationType::ReLU;
    if (clean == "relu2") return modules::ActivationType::ReLU2;
    if (clean == "gelu" || clean == "gelu_new" || clean == "gelu_fast") {
        return modules::ActivationType::GeLU;
    }
    if (clean == "silu" || clean == "swish") return modules::ActivationType::SiLU;
    return std::nullopt;
}

DslConfigView parse_dsl_config(const Module& module) {
    DslConfigView view;
    const auto& cfg = module.config;
    view.d_model = get_long_attr(cfg, "d_model");
    view.d_ff = get_long_attr(cfg, "d_ff");
    view.n_layers = get_long_attr(cfg, "n_layers");
    view.num_query_heads = get_long_attr(cfg, "num_query_heads");
    view.num_kv_heads = get_long_attr(cfg, "num_kv_heads");
    view.head_size = get_long_attr(cfg, "head_size");
    view.global_head_dim = get_long_attr(cfg, "global_head_dim");
    if (!view.head_size) view.head_size = get_long_attr(cfg, "head_dim");  // Nemotron-H uses head_dim
    view.max_seq = get_long_attr(cfg, "max_seq");
    view.vocab_size = get_long_attr(cfg, "vocab_size");
    view.eps = get_double_attr(cfg, "eps");
    view.use_qkv_bias = get_bool_attr(cfg, "use_qkv_bias");
    view.use_qk_norm = get_bool_attr(cfg, "use_qk_norm");
    view.sliding_window = get_long_attr(cfg, "sliding_window");
    view.layer_types = get_layer_types_attr(cfg, "layer_types");
    view.layer_type_names = get_string_list_attr(cfg, "layer_types");
    view.num_experts = get_long_attr(cfg, "num_experts");
    view.num_experts_per_tok = get_long_attr(cfg, "num_experts_per_tok");
    if (!view.num_experts_per_tok) view.num_experts_per_tok = get_long_attr(cfg, "top_k_experts");
    view.moe_intermediate_size = get_long_attr(cfg, "moe_intermediate_size");
    if (!view.moe_intermediate_size) view.moe_intermediate_size = get_long_attr(cfg, "moe_d_ff");
    view.norm_topk_prob = get_bool_attr(cfg, "norm_topk_prob");
    view.use_shared_expert = get_bool_attr(cfg, "use_shared_expert");
    view.shared_expert_intermediate = get_long_attr(cfg, "shared_expert_intermediate");
    if (!view.shared_expert_intermediate)
        view.shared_expert_intermediate = get_long_attr(cfg, "shared_expert_intermediate_size");
    view.linear_conv_kernel_dim = get_long_attr(cfg, "linear_conv_kernel_dim");
    view.linear_key_head_dim = get_long_attr(cfg, "linear_key_head_dim");
    view.linear_value_head_dim = get_long_attr(cfg, "linear_value_head_dim");
    view.linear_num_key_heads = get_long_attr(cfg, "linear_num_key_heads");
    view.linear_num_value_heads = get_long_attr(cfg, "linear_num_value_heads");
    view.d_per_layer_input = get_long_attr(cfg, "d_per_layer_input");
    if (!view.d_per_layer_input) view.d_per_layer_input = get_long_attr(cfg, "hidden_size_per_layer_input");
    view.mamba_num_heads = get_long_attr(cfg, "mamba_num_heads");
    view.mamba_head_dim = get_long_attr(cfg, "mamba_head_dim");
    view.ssm_state_size = get_long_attr(cfg, "ssm_state_size");
    view.n_groups = get_long_attr(cfg, "n_groups");
    view.hybrid_pattern = get_string_attr(cfg, "hybrid_pattern");
    view.routed_scaling_factor = get_double_attr(cfg, "routed_scaling_factor");
    view.mlp_activation = get_string_attr(cfg, "mlp_activation");
    if (!view.mlp_activation) view.mlp_activation = get_string_attr(cfg, "mlp_hidden_act");
    if (!view.mlp_activation) view.mlp_activation = get_string_attr(cfg, "activation");
    view.sliding_rope_theta = get_double_attr(cfg, "sliding_rope_theta");
    view.sliding_rope_type = get_string_attr(cfg, "sliding_rope_type");
    view.sliding_partial_rotary_factor = get_double_attr(cfg, "sliding_partial_rotary_factor");
    view.full_rope_theta = get_double_attr(cfg, "full_rope_theta");
    view.full_rope_type = get_string_attr(cfg, "full_rope_type");
    view.full_partial_rotary_factor = get_double_attr(cfg, "full_partial_rotary_factor");
    view.full_rope_factor = get_double_attr(cfg, "full_rope_factor");
    view.full_rope_original_max_position_embeddings = get_long_attr(cfg, "full_rope_original_max_position_embeddings");
    view.full_rope_beta_fast = get_double_attr(cfg, "full_rope_beta_fast");
    view.full_rope_beta_slow = get_double_attr(cfg, "full_rope_beta_slow");
    view.full_rope_attention_factor = get_double_attr(cfg, "full_rope_attention_factor");
    return view;
}

/// One NemoChonk block of the release (surogate/dsl/models/nemochonk.py, the serving converter's blocks_of): the
/// sublayer index of its mixer, the FFN kind ("none" / "dense" / "moe") and the sublayer index its FFN tensors sit
/// under (a dense FFN: its own `-`; a latent MoE: the mixer's; -1 without an FFN).
struct NemoChonkBlockLayout {
    int mixer_layer = -1;
    std::string ffn = "none";
    int ffn_layer = -1;
};

/// The first `num_layers` blocks, from the config lists block_mixer_layers / block_ffns / block_ffn_layers (the
/// training view writes them), else from hybrid_layer_pattern. Throws when neither describes `num_layers` blocks.
std::vector<NemoChonkBlockLayout> nemochonk_block_layout(const AttrMap& cfg, int num_layers) {
    auto int_list = [&](const char* key) -> std::optional<std::vector<long>> {
        const auto* value = internal::find_key(&cfg, key);
        const auto* list = value ? internal::as_list(*value) : nullptr;
        if (!list) return std::nullopt;
        std::vector<long> out;
        for (const auto& item : *list) {
            const auto v = internal::as_int(item);
            out.push_back(v ? *v : -1);  // null (no FFN) -> -1
        }
        return out;
    };
    std::vector<NemoChonkBlockLayout> blocks;
    const auto mixer_layers = int_list("block_mixer_layers");
    const auto ffn_layers = int_list("block_ffn_layers");
    const auto ffns = get_string_list_attr(cfg, "block_ffns");
    if (mixer_layers && ffn_layers && ffns) {
        if (mixer_layers->size() != ffn_layers->size() || mixer_layers->size() != ffns->size()) {
            throw std::invalid_argument("nemochonk: block_mixer_layers, block_ffns and block_ffn_layers differ in length");
        }
        for (std::size_t i = 0; i < mixer_layers->size(); ++i) {
            const std::string ffn = (*ffns)[i].empty() ? std::string("none") : (*ffns)[i];
            blocks.push_back({static_cast<int>((*mixer_layers)[i]), ffn, static_cast<int>((*ffn_layers)[i])});
        }
    } else if (const auto pattern = get_string_attr(cfg, "hybrid_layer_pattern")) {
        for (std::size_t i = 0; i < pattern->size(); ++i) {
            const char c = (*pattern)[i];
            if (c == 'M' || c == '*') {
                blocks.push_back({static_cast<int>(i), "none", -1});
            } else if ((c == '-' || c == 'E') && !blocks.empty() && blocks.back().ffn == "none") {
                blocks.back().ffn = c == '-' ? "dense" : "moe";
                blocks.back().ffn_layer = c == '-' ? static_cast<int>(i) : blocks.back().mixer_layer;
            } else {
                throw std::invalid_argument(
                    fmt::format("nemochonk: hybrid_layer_pattern has '{}' at {} outside a release block", c, i));
            }
        }
    }
    if (static_cast<int>(blocks.size()) < num_layers) {
        throw std::invalid_argument(fmt::format(
            "nemochonk: the config describes {} blocks (block_mixer_layers / block_ffns / block_ffn_layers or "
            "hybrid_layer_pattern), the model has {}",
            blocks.size(), num_layers));
    }
    blocks.resize(static_cast<std::size_t>(std::max(num_layers, 0)));
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& b = blocks[i];
        const bool ok = b.mixer_layer >= 0 &&
                        ((b.ffn == "none" && b.ffn_layer < 0) || (b.ffn == "moe" && b.ffn_layer == b.mixer_layer) ||
                         (b.ffn == "dense" && b.ffn_layer > b.mixer_layer));
        if (!ok) {
            throw std::invalid_argument(fmt::format("nemochonk: block {} (mixer at {}, {} FFN at {}) is not a release block",
                                                    i, b.mixer_layer, b.ffn, b.ffn_layer));
        }
    }
    return blocks;
}

/// NemoChonk's adapters under the release's module names, block by block (m = mixer sublayer, f = FFN sublayer):
/// GDP lin_qkv / lin_z / lin_a / lin_b / lin_out -> layers.m.attention.{wqkv, wo_gate, w_decay, w_beta, wo} (wqkv:
/// the fused rows wq | wk | wv); MQA q / k / v / o -> layers.m.attention.{wq, wk, wv, wo}; dense FFN up / down ->
/// layers.f.ffn.ffn.{w1, w2}; a MoE block's mlp up / down slots hold the latent projections (blocks/nemochonk.py:
/// mlp_up_weight = routed_expert_down_proj, D -> latent; mlp_down_weight = routed_expert_up_proj, latent -> D) ->
/// layers.m.routed_expert_down_proj / layers.m.routed_expert_up_proj; shared up / down -> layers.m.shared_experts.{w1,
/// w2}; routed experts up / down -> layers.m.experts.<e>.{w1, w2}.
std::vector<modules::LoRAModuleNames> nemochonk_lora_module_names(const std::vector<NemoChonkBlockLayout>& blocks) {
    std::vector<modules::LoRAModuleNames> names(blocks.size());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& b = blocks[i];
        auto& n = names[i];
        const std::string a = fmt::format("layers.{}.attention", b.mixer_layer);
        n.attention = {a + ".wq", a + ".wk", a + ".wv", a + ".wo"};
        n.linear = {a + ".wqkv", a + ".wo_gate", a + ".w_decay", a + ".w_beta", a + ".wo"};
        if (b.ffn == "dense") {
            n.mlp_up = fmt::format("layers.{}.ffn.ffn.w1", b.ffn_layer);
            n.mlp_down = fmt::format("layers.{}.ffn.ffn.w2", b.ffn_layer);
        } else if (b.ffn == "moe") {
            const std::string f = fmt::format("layers.{}", b.ffn_layer);
            n.mlp_up = f + ".routed_expert_down_proj";
            n.mlp_down = f + ".routed_expert_up_proj";
            n.shared_up = f + ".shared_experts.w1";
            n.shared_down = f + ".shared_experts.w2";
            n.experts = f + ".experts";
            n.expert_up = "w1";
            n.expert_down = "w2";
        }
    }
    return names;
}

DslRuntimeConfig build_runtime_config(const Module& module, const PretrainedConfig& base) {
    DslRuntimeConfig runtime;
    const auto view = parse_dsl_config(module);
    runtime.residual_fp32 = get_bool_attr(module.config, "residual_fp32").value_or(false);
    // FP32 logits only where the model's config asks for them (NemoChonk's unemb_logits_in_fp32); off elsewhere.
    runtime.logits_fp32 = get_bool_attr(module.config, "unemb_logits_in_fp32").value_or(false);
    runtime.moe_plan_from_graph = get_bool_attr(module.config, "moe_plan_from_graph").value_or(false);

    runtime.use_qk_norm = view.use_qk_norm.value_or(base.UseQKNorm);
    // If the IR graph uses qkv_qk_norm(_rope), force-enable qk-norm even when
    // config.json does not expose a flag (e.g., Qwen3 defaults).
    if (!runtime.use_qk_norm &&
        (graph_has_kernel(module, "qkv_qk_norm_rope") || graph_has_kernel(module, "qkv_qk_norm"))) {
        runtime.use_qk_norm = true;
    }
    runtime.num_experts = static_cast<int>(view.num_experts.value_or(0));
    runtime.num_experts_per_tok = static_cast<int>(view.num_experts_per_tok.value_or(0));
    runtime.norm_topk_prob = view.norm_topk_prob.value_or(false);
    runtime.use_shared_expert = view.use_shared_expert.value_or(false);
    runtime.shared_expert_intermediate = static_cast<int>(view.shared_expert_intermediate.value_or(0));
    if (!runtime.use_shared_expert && runtime.shared_expert_intermediate > 0) {
        runtime.use_shared_expert = true;
    }
    runtime.linear_conv_kernel_dim = static_cast<int>(view.linear_conv_kernel_dim.value_or(0));
    runtime.linear_key_head_dim = static_cast<int>(view.linear_key_head_dim.value_or(0));
    runtime.linear_value_head_dim = static_cast<int>(view.linear_value_head_dim.value_or(0));
    runtime.linear_num_key_heads = static_cast<int>(view.linear_num_key_heads.value_or(0));
    runtime.linear_num_value_heads = static_cast<int>(view.linear_num_value_heads.value_or(0));
    runtime.d_per_layer_input = static_cast<int>(view.d_per_layer_input.value_or(0));
    runtime.mamba_num_heads = static_cast<int>(view.mamba_num_heads.value_or(0));
    runtime.mamba_head_dim = static_cast<int>(view.mamba_head_dim.value_or(0));
    runtime.ssm_state_size = static_cast<int>(view.ssm_state_size.value_or(0));
    runtime.n_groups = static_cast<int>(view.n_groups.value_or(0));

    if (view.moe_intermediate_size.has_value()) {
        runtime.moe_intermediate_size = static_cast<int>(view.moe_intermediate_size.value());
    } else if (runtime.num_experts > 0 && view.d_ff.has_value()) {
        runtime.moe_intermediate_size = static_cast<int>(view.d_ff.value());
    }

    // Populate per-layer dims from IR param shapes for hybrid models
    // (different block types with different head/QKV/MLP dims). Shared
    // derivation with GraphCompiler — see runtime/dsl/per_layer_dims.cpp.
    if (module.forward.has_value()) {
        const auto& graph = module.forward.value();
        const int num_layers = static_cast<int>(view.n_layers.value_or(0));
        if (num_layers > 0) {
            const long hq = view.num_query_heads.value_or(0);
            const long default_hkv = view.num_kv_heads.value_or(0);
            const long default_hs = view.head_size.value_or(0);
            const long default_dff = view.d_ff.value_or(0);
            std::vector<BlockTypeDims> dims;
            derive_per_layer_block_dims(graph, num_layers, hq, default_hkv, default_hs, default_dff, dims);
            if (per_layer_dims_vary(dims)) {
                runtime.per_layer_dims = std::move(dims);
            }
        }
    }

    // Per-layer MLP structure from IR param names — hybrid dense/sparse-MLP
    // models (Laguna: layer 0 dense SwiGLU, rest MoE) need this so LoRA and
    // other per-layer consumers don't misclassify layers via block-type
    // heuristics (all Laguna layers classify as MoE because num_experts > 0).
    if (module.forward.has_value()) {
        const auto& graph = module.forward.value();
        const int num_layers = static_cast<int>(view.n_layers.value_or(0));
        if (num_layers > 0) {
            std::vector<std::uint8_t> has_dense(static_cast<std::size_t>(num_layers), 0);
            std::vector<std::uint8_t> has_moe(static_cast<std::size_t>(num_layers), 0);
            bool any_marker = false;
            const long hidden = view.d_model.value_or(base.HiddenSize);
            for (const auto& [name, info] : graph.params) {
                int layer_idx = -1;
                std::string field;
                if (!parse_block_param(name, layer_idx, field)) continue;
                if (layer_idx < 0 || layer_idx >= num_layers) continue;
                if (field == "mlp_up_weight" || field == "mlp_gate_weight" || field == "mlp_down_weight") {
                    has_dense[static_cast<std::size_t>(layer_idx)] = 1;
                    any_marker = true;
                } else if (field == "experts_gate_up" || field == "experts_up" || field == "experts_down") {
                    has_moe[static_cast<std::size_t>(layer_idx)] = 1;
                    any_marker = true;
                    runtime.graph_has_moe = true;
                    // A latent MoE's experts read / write a width other than the hidden size ([E, M, in] /
                    // [E, out, M]); a concrete width differing from the hidden size is recorded for the buffer
                    // plan. Symbolic widths (every other model's "C") stay the hidden size.
                    if (info.shape.size() == 3) {
                        const auto& width = info.shape[field == "experts_down" ? 1 : 2];
                        if (width.kind == DimKind::Concrete && width.value > 0 && width.value != hidden) {
                            runtime.moe_expert_width = std::max(runtime.moe_expert_width, static_cast<int>(width.value));
                        }
                    }
                }
            }
            runtime.graph_moe_known = true;
            if (any_marker) {
                runtime.layer_has_dense_mlp = std::move(has_dense);
                runtime.layer_has_moe = std::move(has_moe);
            }
        }
    }
    // No expert weight said it (e.g. no forward graph): the config's moe_latent_size, which only a latent-MoE model
    // declares (NemoChonk maps it; no other model's config mapping carries the key).
    if (runtime.moe_expert_width == 0) {
        if (const auto latent = get_long_attr(module.config, "moe_latent_size"); latent && *latent > 0) {
            const long hidden = view.d_model.value_or(base.HiddenSize);
            if (*latent != hidden) runtime.moe_expert_width = static_cast<int>(*latent);
        }
    }

    const bool has_layer_specific_rope = view.global_head_dim.has_value() || view.full_rope_theta.has_value() ||
                                         view.full_rope_type.has_value() || view.full_partial_rotary_factor.has_value();
    if (has_layer_specific_rope && view.layer_type_names.has_value() && !view.layer_type_names->empty()) {
        const int num_layers = static_cast<int>(view.layer_type_names->size());
        runtime.per_layer_rope.resize(num_layers);

        const float sliding_theta = static_cast<float>(view.sliding_rope_theta.value_or(base.RopeTheta));
        const std::string sliding_type =
            view.sliding_rope_type.value_or(base.Rope.rope_type.empty() ? std::string("default") : base.Rope.rope_type);
        const float sliding_partial =
            static_cast<float>(view.sliding_partial_rotary_factor.value_or(base.Rope.partial_factor));
        const float full_theta = static_cast<float>(view.full_rope_theta.value_or(1000000.0));
        const std::string full_type = view.full_rope_type.value_or("proportional");
        const float full_partial = static_cast<float>(view.full_partial_rotary_factor.value_or(0.25));
        const long default_hs = view.head_size.value_or(base.head_size());
        const long full_hs = view.global_head_dim.value_or(default_hs);

        for (int i = 0; i < num_layers; ++i) {
            auto& rope_cfg = runtime.per_layer_rope[static_cast<std::size_t>(i)];
            rope_cfg.head_size = default_hs;
            rope_cfg.rope = base.Rope;
            rope_cfg.rope.theta = sliding_theta;
            rope_cfg.rope.rope_type = sliding_type;
            // Sliding layers can be partial-rotary too (the DSL bakes the
            // matching rotary_dim into the rope op and freqs shape; the table
            // built here must agree or the kernel reads misaligned rows).
            if (sliding_partial > 0.0f && sliding_partial < 1.0f) {
                rope_cfg.rope.mode = RoPEConfig::Mode::PARTIAL;
                rope_cfg.rope.partial_factor = sliding_partial;
            }

            const std::string layer_type = internal::to_lower(view.layer_type_names->at(static_cast<std::size_t>(i)));
            const bool full_attention = layer_type.find("full") != std::string::npos;
            if (full_attention) {
                rope_cfg.head_size = full_hs;
                rope_cfg.rope = (full_partial > 0.0f && full_partial < 1.0f)
                                    ? RoPEConfig::partial(full_partial, full_theta)
                                    : RoPEConfig::full(full_theta);
                rope_cfg.rope.rope_type = full_type;
                // YaRN-style scaling params for the full-attention rope (Laguna).
                // RoPEConfig::partial/full reset these, so re-apply from the view.
                if (view.full_rope_factor) {
                    rope_cfg.rope.scaling_factor = static_cast<float>(*view.full_rope_factor);
                }
                if (view.full_rope_original_max_position_embeddings) {
                    rope_cfg.rope.original_max_position_embeddings =
                        static_cast<int>(*view.full_rope_original_max_position_embeddings);
                }
                if (view.full_rope_beta_fast) {
                    rope_cfg.rope.beta_fast = static_cast<float>(*view.full_rope_beta_fast);
                }
                if (view.full_rope_beta_slow) {
                    rope_cfg.rope.beta_slow = static_cast<float>(*view.full_rope_beta_slow);
                }
                if (view.full_rope_attention_factor) {
                    rope_cfg.rope.attention_factor = static_cast<float>(*view.full_rope_attention_factor);
                }
            }

            if (runtime.has_per_layer_dims() && static_cast<std::size_t>(i) < runtime.per_layer_dims.size() &&
                runtime.per_layer_dims[static_cast<std::size_t>(i)].head_size > 0) {
                rope_cfg.head_size = runtime.per_layer_dims[static_cast<std::size_t>(i)].head_size;
            }
        }
    }

    return runtime;
}

std::optional<PretrainedConfig::ArchitectureId> arch_from_string(std::string_view name) {
    std::string lower = internal::to_lower(std::string(name));
    if (lower.find("qwen3moe") != std::string::npos || lower.find("qwen3_moe") != std::string::npos) {
        return PretrainedConfig::QWEN3_MOE;
    }
    if (lower.find("qwen3") != std::string::npos) {
        return PretrainedConfig::QWEN3;
    }
    if (lower.find("qwen2") != std::string::npos || lower.find("qwen25") != std::string::npos ||
        lower.find("qwen2.5") != std::string::npos) {
        return PretrainedConfig::QWEN2;
    }
    if (lower.find("nemotron") != std::string::npos) {
        return PretrainedConfig::NEMOTRON_H;
    }
    if (lower.find("gpt_oss") != std::string::npos || lower.find("gpt-oss") != std::string::npos) {
        return PretrainedConfig::GPT_OSS;
    }
    if (lower.find("llama") != std::string::npos) {
        return PretrainedConfig::LLAMA;
    }
    return std::nullopt;
}

/// HF resolves a missing tie_word_embeddings from the config class default,
/// which is the value the declaration carries; take it when config.json is
/// silent (LFM2-8B-A1B has no key and no lm_head.weight: tied). Must run
/// before the declaration is validated against the config.
void apply_declared_config_defaults(PretrainedConfig& cfg, const Module& module) {
    if (!cfg.TiedWordEmbeddingsSpecified) {
        if (const auto* value = internal::find_key(&module.config, "tie_word_embeddings")) {
            if (auto tied = internal::as_bool(*value)) {
                cfg.TiedWordEmbeddings = *tied;
            }
        }
    }
}

void apply_arch_from_hf_config(PretrainedConfig& cfg, const Module& module) {
    if (const auto* value = internal::find_key(&module.hf_config, "architecture")) {
        if (auto arch = internal::as_string(*value)) {
            if (auto mapped = arch_from_string(*arch)) {
                cfg.Architecture = *mapped;
                return;
            }
        }
    }
    if (const auto* value = internal::find_key(&module.hf_config, "model_type")) {
        if (auto arch = internal::as_string(*value)) {
            if (auto mapped = arch_from_string(*arch)) {
                cfg.Architecture = *mapped;
            }
        }
    }
}

/// Parse a standardised hybrid pattern string into per-layer overrides.
/// M=Mamba, A=Attention, P=MLP, E=MoE, C=Conv; a/c add MoE to attention/conv.
std::vector<modules::LayerOverride> parse_hybrid_pattern_to_overrides(const std::string& pattern) {
    std::vector<modules::LayerOverride> overrides;
    overrides.reserve(pattern.size());
    for (int i = 0; i < static_cast<int>(pattern.size()); ++i) {
        switch (pattern[i]) {
            case 'K':  // Kimi Delta Attention uses the recurrent layer storage.
            case 'M': overrides.push_back(modules::LayerOverride::mamba(i)); break;
            case 'A': overrides.push_back(modules::LayerOverride::attention(i)); break;
            case 'P': overrides.push_back(modules::LayerOverride::mlp(i)); break;
            case 'E': overrides.push_back(modules::LayerOverride::moe(i)); break;
            case 'C': overrides.push_back(modules::LayerOverride::conv(i)); break;
            case 'k': {
                auto layer = modules::LayerOverride::mamba(i);
                layer.is_moe = true;
                overrides.push_back(layer);
                break;
            }
            case 'm':  // GLM's sparse MLA block.
            case 'a':
            case 'c': {
                auto layer = pattern[i] != 'c' ? modules::LayerOverride::attention(i) : modules::LayerOverride::conv(i);
                layer.is_moe = true;
                overrides.push_back(layer);
                break;
            }
            default:
                throw std::runtime_error(fmt::format("Invalid character '{}' at index {} in hybrid_pattern. "
                                                     "Expected 'M', 'A', 'P', 'E', 'C', 'K', 'a', 'c', 'k', or 'm'.",
                                                     pattern[i],
                                                     i));
        }
    }
    return overrides;
}

std::optional<std::vector<modules::LayerOverride>>
parse_layer_types_to_overrides(const std::vector<std::string>& layer_types) {
    std::vector<modules::LayerOverride> overrides;
    overrides.reserve(layer_types.size());

    for (int i = 0; i < static_cast<int>(layer_types.size()); ++i) {
        const std::string lower = internal::to_lower(layer_types[static_cast<std::size_t>(i)]);

        // Qwen3.5 dense convention:
        // - "linear_attention" is the gated-delta (Mamba-typed) token mixer + MLP.
        // - "full_attention" is a standard dense transformer block (attn + MLP).
        if (lower == "linear_attention") {
            overrides.push_back(modules::LayerOverride::mamba(i));
            continue;
        }
        if (lower == "full_attention") {
            overrides.push_back(modules::LayerOverride::dense(i));
            continue;
        }
        // Gemma4: sliding_attention is a dense block with sliding window
        if (lower == "sliding_attention") {
            overrides.push_back(modules::LayerOverride::dense(i));
            continue;
        }

        // Generic hybrid pattern spellings.
        if (lower == "dense") {
            overrides.push_back(modules::LayerOverride::dense(i));
        } else if (lower == "attention" || lower == "attn") {
            overrides.push_back(modules::LayerOverride::attention(i));
        } else if (lower == "mlp") {
            overrides.push_back(modules::LayerOverride::mlp(i));
        } else if (lower == "mamba") {
            overrides.push_back(modules::LayerOverride::mamba(i));
        } else if (lower == "conv" || lower == "short_conv") {
            overrides.push_back(modules::LayerOverride::conv(i));
        } else if (lower == "moe") {
            overrides.push_back(modules::LayerOverride::moe(i));
        } else if (lower == "switch_moe" || lower == "switchmoe") {
            overrides.push_back(modules::LayerOverride::switch_moe(i));
        } else {
            return std::nullopt;
        }
    }
    return overrides;
}

modules::ModelConfig
build_model_config(const Module& module, const PretrainedConfig& base, const DslRuntimeConfig& runtime) {
    const auto view = parse_dsl_config(module);
    modules::ModelConfig cfg;
    cfg.original_config = base.clone();

    // Copy base fields
    cfg.Architecture = base.Architecture;
    cfg.ArchitectureName = base.ArchitectureName;
    cfg.ModelTypeName = base.ModelTypeName;
    cfg.BosTokenId = base.BosTokenId;
    cfg.EosTokenId = base.EosTokenId;
    cfg.PadTokenId = base.PadTokenId;
    cfg.HiddenSize = base.HiddenSize;
    cfg.IntermediateSize = base.IntermediateSize;
    cfg.VocabSize = base.VocabSize;
    cfg.NumQueryHeads = base.NumQueryHeads;
    cfg.NumKeyValHeads = base.NumKeyValHeads;
    cfg.NumLayers = base.NumLayers;
    cfg.HeadDim = base.HeadDim;
    cfg.MaxPositionEmbeddings = base.MaxPositionEmbeddings;
    cfg.RopeTheta = base.RopeTheta;
    cfg.Rope = base.Rope;
    cfg.RmsNormEps = base.RmsNormEps;
    cfg.TiedWordEmbeddings = base.TiedWordEmbeddings;
    cfg.UseQKVBias = base.UseQKVBias;
    cfg.UseQKNorm = base.UseQKNorm;
    cfg.SlidingWindow = base.SlidingWindow;
    cfg.LayerTypes = base.LayerTypes;
    cfg.LayerTypeNames = base.LayerTypeNames;  // what export_model / checkpoints write back as layer_types
    cfg.UseVisualInputs = base.UseVisualInputs;
    cfg.DeepstackVisualLayers = base.DeepstackVisualLayers;
    cfg.DType = base.DType;
    cfg.use_sliding_window = (base.SlidingWindow > 0);
    if (base.SlidingWindow > 0) {
        cfg.sliding_window_size = base.SlidingWindow;
    }

    // Override with DSL-provided values when available
    if (view.d_model) cfg.HiddenSize = static_cast<int>(*view.d_model);
    if (view.d_ff) cfg.IntermediateSize = static_cast<int>(*view.d_ff);
    if (view.n_layers) cfg.NumLayers = static_cast<int>(*view.n_layers);
    if (view.num_query_heads) cfg.NumQueryHeads = static_cast<int>(*view.num_query_heads);
    if (view.num_kv_heads) cfg.NumKeyValHeads = static_cast<int>(*view.num_kv_heads);
    if (view.head_size) cfg.HeadDim = static_cast<int>(*view.head_size);
    if (view.max_seq) cfg.MaxPositionEmbeddings = static_cast<int>(*view.max_seq);
    if (view.vocab_size) cfg.VocabSize = static_cast<int>(*view.vocab_size);
    if (view.eps) cfg.RmsNormEps = static_cast<float>(*view.eps);
    if (view.use_qkv_bias) cfg.UseQKVBias = *view.use_qkv_bias;
    if (view.sliding_window) {
        cfg.use_sliding_window = (*view.sliding_window > 0);
        cfg.sliding_window_size = static_cast<int>(*view.sliding_window);
    }
    if (view.layer_types) {
        cfg.LayerTypes = *view.layer_types;
    }

    cfg.UseQKNorm = runtime.use_qk_norm;
    cfg.use_qk_norm = runtime.use_qk_norm;

    // Infer attention type from head counts
    if (cfg.NumKeyValHeads == 1) {
        cfg.attention_type = modules::AttentionType::MQA;
    } else if (cfg.NumKeyValHeads < cfg.NumQueryHeads) {
        cfg.attention_type = modules::AttentionType::GQA;
    } else {
        cfg.attention_type = modules::AttentionType::MHA;
    }

    // MoE configuration (DSL-driven)
    if (runtime.num_experts > 0) {
        cfg.architecture = modules::ArchitectureType::MoE;
        modules::MoEConfig moe;
        moe.num_experts = runtime.num_experts;
        moe.top_k = runtime.num_experts_per_tok > 0 ? runtime.num_experts_per_tok : 1;
        moe.moe_intermediate_size =
            runtime.moe_intermediate_size > 0 ? runtime.moe_intermediate_size : cfg.IntermediateSize;
        moe.norm_topk_prob = runtime.norm_topk_prob;
        moe.use_shared_expert = runtime.use_shared_expert;
        moe.shared_expert_size = runtime.shared_expert_intermediate;
        if (view.routed_scaling_factor.has_value()) {
            moe.routed_scaling_factor = static_cast<float>(*view.routed_scaling_factor);
        }
        cfg.moe_config = moe;

        cfg.NumExperts = moe.num_experts;
        cfg.NumExpertsPerTok = moe.top_k;
        cfg.MoeIntermediateSize = moe.moe_intermediate_size;
    } else {
        cfg.architecture = modules::ArchitectureType::Dense;
    }

    // Hybrid pattern: build per-layer overrides and refine architecture type.
    // Prefer explicit `hybrid_pattern`; fallback to string `layer_types` (e.g. Qwen3.5).
    if (view.hybrid_pattern.has_value() && !view.hybrid_pattern->empty()) {
        auto overrides = parse_hybrid_pattern_to_overrides(*view.hybrid_pattern);
        if (static_cast<int>(overrides.size()) != cfg.NumLayers) {
            throw std::runtime_error(
                fmt::format("hybrid_pattern length ({}) != NumLayers ({})", overrides.size(), cfg.NumLayers));
        }
        // Propagate global MoE config to MoE layer overrides
        if (cfg.moe_config.has_value()) {
            for (auto& ov : overrides) {
                if (ov.block_type == modules::BlockType::MoE || ov.is_moe) {
                    ov.is_moe = true;
                    ov.num_experts = cfg.moe_config->num_experts;
                    ov.top_k = cfg.moe_config->top_k;
                }
            }
        }
        cfg.layer_overrides = std::move(overrides);
        // Determine if the pattern is truly hybrid (mixed block types)
        bool has_multiple_types = false;
        {
            auto first = cfg.layer_overrides[0].block_type;
            for (const auto& ov : cfg.layer_overrides) {
                if (ov.block_type != first) {
                    has_multiple_types = true;
                    break;
                }
            }
        }
        if (has_multiple_types) {
            cfg.architecture = modules::ArchitectureType::Hybrid;
        }
    } else if (view.layer_type_names.has_value() && !view.layer_type_names->empty()) {
        auto overrides_opt = parse_layer_types_to_overrides(*view.layer_type_names);
        if (overrides_opt.has_value()) {
            auto overrides = std::move(*overrides_opt);
            if (static_cast<int>(overrides.size()) == cfg.NumLayers) {
                cfg.layer_overrides = std::move(overrides);

                bool has_multiple_types = false;
                const auto first = cfg.layer_overrides[0].block_type;
                for (const auto& ov : cfg.layer_overrides) {
                    if (ov.block_type != first) {
                        has_multiple_types = true;
                        break;
                    }
                }
                if (has_multiple_types) {
                    cfg.architecture = modules::ArchitectureType::Hybrid;
                }
            }
        }
    }

    // Infer MLP activation from graph semantics first.
    // Some architectures (e.g. Qwen3.5 linear blocks) use `activation="silu"`
    // for non-MLP ops (mamba_conv1d) while the MLP is still SwiGLU.
    if (graph_has_kernel(module, "swiglu") || graph_has_kernel(module, "matmul_swiglu")) {
        cfg.activation_type = modules::ActivationType::SwiGLU;
    } else if (view.mlp_activation.has_value()) {
        if (auto act = parse_activation_type(*view.mlp_activation)) {
            cfg.activation_type = *act;
        }
    }

    return cfg;
}

/// Convert DslModel::MappingSpec to dsl::MappingSpec for the generic pipeline.
MappingSpec to_pipeline_mapping(const DslModel::MappingSpec& src) {
    MappingSpec dst;
    using SK = DslModel::MappingSpec::Kind;
    using DK = MappingSpec::Kind;
    switch (src.kind) {
        case SK::Direct: dst.kind = DK::Direct; break;
        case SK::Fuse: dst.kind = DK::Fuse; break;
        case SK::Split: dst.kind = DK::Split; break;
        case SK::Transform: dst.kind = DK::Transform; break;
        case SK::TiedTo: dst.kind = DK::TiedTo; break;
        case SK::StackExperts: dst.kind = DK::StackExperts; break;
        default: dst.kind = DK::Unknown; break;
    }
    dst.source = src.source;
    dst.sources = src.sources;
    dst.ranges = src.ranges;
    dst.fn = src.fn;
    dst.target = src.target;
    dst.dim = src.dim;
    dst.optional = src.optional;
    dst.fuse_gate_up = src.fuse_gate_up;
    dst.gate_first = src.gate_first;
    dst.num_experts = src.num_experts;
    return dst;
}

/// Build a MappingTable from DslModel's parsed HF mapping.
MappingTable build_mapping_table(const std::unordered_map<std::string, DslModel::MappingSpec>& hf_mapping) {
    MappingTable table;
    table.reserve(hf_mapping.size());
    for (const auto& kv : hf_mapping) {
        table.emplace(kv.first, to_pipeline_mapping(kv.second));
    }
    return table;
}

/// Build QuantizerConfig from QLoRAConfig and runtime options.
qlora::QuantizerConfig build_quantizer_config(const modules::QLoRAConfig& qlora_cfg, const RuntimeOptions& options) {
    qlora::QuantizerConfig qcfg;

    if (qlora_cfg.is_bnb()) {
        qcfg.format = qlora::QuantFormat::BNB_NF4;
        qcfg.block_size = qlora_cfg.block_size() > 0 ? qlora_cfg.block_size() : 64;
        qcfg.double_quant = qlora_cfg.bnb_double_quant;
        qcfg.double_quant_group_size = qlora_cfg.bnb_double_quant_group_size;
    } else if (qlora_cfg.is_fp8()) {
        qcfg.format = qlora::QuantFormat::FP8_PER_BLOCK;
        qcfg.block_size = qlora_cfg.block_size() > 0 ? qlora_cfg.block_size() : 128;
        qcfg.enable_fp8_forward = options.fp8_forward_enabled();
        qcfg.enable_fp8_hybrid = options.fp8_hybrid_enabled();
    } else if (qlora_cfg.is_fp4()) {
        qcfg.format = qlora::QuantFormat::FP4_BLOCK_2D;
        qcfg.block_size = qlora_cfg.block_size() > 0 ? qlora_cfg.block_size() : 16;
    } else if (qlora_cfg.strategy == modules::QLoRAQuantStrategy::PrequantFP8) {
        qcfg.format = qlora::QuantFormat::FP8_PER_BLOCK;
        qcfg.block_size = 128;
    } else if (qlora_cfg.strategy == modules::QLoRAQuantStrategy::PrequantNVFP4) {
        qcfg.format = qlora::QuantFormat::FP4_BLOCK_2D;
        qcfg.block_size = 16;
    } else if (qlora_cfg.strategy == modules::QLoRAQuantStrategy::PrequantMXFP4) {
        qcfg.format = qlora::QuantFormat::HF_MXFP4;
        qcfg.block_size = 32;
    } else if (qlora_cfg.strategy == modules::QLoRAQuantStrategy::PrequantBnBNF4) {
        qcfg.format = qlora::QuantFormat::BNB_NF4;
        qcfg.block_size = 64;
        // Runtime always uses non-double-quant dequant path (FP32 absmax).
        // Double quant is handled at load time by recovering FP32 absmax.
        qcfg.double_quant = false;
    } else {
        qcfg.format = qlora::QuantFormat::NONE;
    }

    int device_id = 0;
    CUDA_CHECK(cudaGetDevice(&device_id));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));
    qcfg.device_id = device_id;
    qcfg.sm_version = props.major * 10 + props.minor;

    return qcfg;
}

/// Build WeightLoadSpec list from the forward graph parameters.
///
/// Iterates the IR's forward graph params, resolves shapes using the module's
/// config, and creates a WeightLoadSpec for each QLoRA-managed parameter.
std::vector<qlora::WeightLoadSpec> build_weight_specs(const Module& module) {
    if (!module.forward.has_value()) {
        return {};
    }

    const auto& graph = module.forward.value();
    ShapeEnv env = make_shape_env(module, /*B=*/1, /*T=*/1);
    augment_shape_env(env, module.config);

    std::vector<qlora::WeightLoadSpec> specs;
    specs.reserve(graph.params.size());

    for (const auto& kv : graph.params) {
        const std::string& name = kv.first;
        const TensorInfo& info = kv.second;

        // Only include QLoRA-managed parameters
        if (!is_qlora_param_name(name)) {
            continue;
        }

        // Resolve shape from IR dimensions
        auto resolved = resolve_shape(info.shape, env);
        if (resolved.empty()) {
            continue;
        }

        qlora::WeightLoadSpec spec;
        spec.name = name;
        // Store full shape for loading (needed for 3D expert weights).
        spec.shape.assign(resolved.begin(), resolved.end());
        if (resolved.size() >= 3) {
            // 3D weights (e.g., MoE expert weights [E, M, K]):
            // Flatten expert dim into rows for quantizer: M = E*per_M, K = per_K.
            spec.K = static_cast<int>(resolved.back());
            long rows = 1;
            for (size_t d = 0; d + 1 < resolved.size(); ++d) {
                rows *= resolved[d];
            }
            spec.M = static_cast<int>(rows);
        } else {
            spec.M = static_cast<int>(resolved[0]);
            spec.K = resolved.size() >= 2 ? static_cast<int>(resolved[1]) : 0;
        }
        // 1D weights (K=0) cannot be block-quantized — keep them full precision.
        // This covers norms (ln1_weight, ln2_weight, q_norm_weight, k_norm_weight).
        spec.quantize = info.quantizable && spec.K > 0;
        spec.offload_group = info.offload_group;
        spec.sharded = false;  // QLoRA base weights are replicated (not sharded)
        // Propagate target dtype from IR (e.g., FP32 for Mamba SSM params).
        // Defaults to BF16 when IR doesn't specify a dtype.
        spec.target_dtype = info.dtype.value_or(ETensorDType::BF16);

        specs.push_back(std::move(spec));
    }

    return specs;
}

int count_router_fp_weights(const Module& module) {
    if (!module.forward.has_value()) {
        return 0;
    }
    ShapeEnv env = make_shape_env(module, /*B=*/1, /*T=*/1);
    augment_shape_env(env, module.config);

    int count = 0;
    for (const auto& kv : module.forward->params) {
        const std::string& name = kv.first;
        const TensorInfo& info = kv.second;
        if (!tensor_role_is_router_name(name)) {
            continue;
        }
        if (!info.quantizable) {
            continue;
        }
        if (info.shape.empty()) {
            continue;
        }
        auto resolved = resolve_shape(info.shape, env);
        if (resolved.size() < 2) {
            continue;
        }
        if (resolved[1] <= 0) {
            continue;
        }
        ++count;
    }
    return count;
}

}  // namespace

namespace internal {

std::unique_ptr<QLoRAWeightProvider>
create_dsl_qlora_provider(const Module& module,
                          const modules::ModelConfig& model_cfg,
                          const PretrainedConfig& pt_config,
                          const RuntimeOptions& options,
                          const modules::ModularLoRAConfig& lora_cfg,
                          const modules::QLoRAConfig& qlora_cfg,
                          const std::shared_ptr<TensorAllocator>& allocator,
                          const std::unordered_map<std::string, DslModel::MappingSpec>& hf_mapping,
                          int shard_idx,
                          int num_shards,
                          const std::string& adapter_path) {
    // Build the pipeline configuration
    qlora::DslQLoRAPipelineConfig config;
    config.mapping = build_mapping_table(hf_mapping);
    config.weight_specs = build_weight_specs(module);
    config.quantizer_config = build_quantizer_config(qlora_cfg, options);
    config.shard_idx = shard_idx;
    config.num_shards = num_shards;
    config.num_experts = qlora_cfg.num_experts;
    config.moe_intermediate_size = qlora_cfg.moe_intermediate_size;

    // Expert Parallelism: each GPU loads only its local experts
    config.ep_rank = (options.EPSize > 1) ? (shard_idx % options.EPSize) : 0;
    config.ep_size = options.EPSize;

    // Adjust expert weight specs to local dimensions when EP is active.
    // Only slice actual expert weights, not other 3D weights like conv1d in
    // linear attention layers.
    auto is_expert_name = [](const std::string& n) {
        return tensor_role_is_expert_weight_name(n);
    };
    if (config.ep_size > 1) {
        for (auto& spec : config.weight_specs) {
            if (spec.shape.size() < 3 || !is_expert_name(spec.name)) continue;
            const int E = static_cast<int>(spec.shape[0]);
            const int local_E = E / config.ep_size;
            spec.shape[0] = local_E;
            // Recompute M from local shape (flatten non-last dims)
            long rows = 1;
            for (size_t d = 0; d + 1 < spec.shape.size(); ++d) {
                rows *= spec.shape[d];
            }
            spec.M = static_cast<int>(rows);
        }
    }

    // Configure pre-quantized loading if applicable
    if (qlora_cfg.is_prequantized()) {
        config.prequantized = true;
        config.modules_to_not_convert = qlora_cfg.modules_to_not_convert;

        switch (qlora_cfg.strategy) {
            case modules::QLoRAQuantStrategy::PrequantFP8: config.scale_suffix = "_scale_inv"; break;
            case modules::QLoRAQuantStrategy::PrequantNVFP4:
                config.scale_suffix = "_scale";
                if (qlora_cfg.prequant_compressed_tensors) {
                    // compressed-tensors: <weight>_packed, <weight>_scale, <weight>_global_scale (encode)
                    config.data_suffix = "_packed";
                    config.scale2_suffix = "_global_scale";
                    config.scale2_is_encode = true;
                } else {
                    config.scale2_suffix = "_scale_2";
                }
                break;
            case modules::QLoRAQuantStrategy::PrequantMXFP4:
                config.data_suffix = "_blocks";
                config.scale_suffix = "_scales";
                break;
            case modules::QLoRAQuantStrategy::PrequantBnBNF4:
                // BnB NF4: data is hf_name directly, absmax is hf_name + ".absmax"
                config.scale_suffix = ".absmax";
                config.bnb_prequant_double_quant = qlora_cfg.bnb_double_quant;
                break;
            default: break;
        }
    }

    // Configure weight manager
    config.weight_manager_config.device_id = config.quantizer_config.device_id;
    if (options.OffloadExperts && qlora_cfg.is_moe()) {
        config.weight_manager_config.enable_offloading = true;
        config.weight_manager_config.offload_config.device_id = config.quantizer_config.device_id;

        // The Python DSL assigns a single offload_group to ALL expert weights
        // across all layers. Remap to per-layer groups so each layer's experts
        // can be loaded/unloaded independently.
        for (auto& spec : config.weight_specs) {
            if (spec.offload_group < 0) continue;
            // Parse block index from names like "moe_blocks[3].experts_gate_up"
            auto bracket = spec.name.find("blocks[");
            if (bracket == std::string::npos) continue;
            auto close = spec.name.find(']', bracket);
            if (close == std::string::npos) continue;
            auto idx_start = bracket + 7;  // length of "blocks["
            try {
                spec.offload_group = std::stoi(spec.name.substr(idx_start, close - idx_start));
            } catch (...) {
                // Keep original group if parsing fails
            }
        }

        // Initial max_resident_groups (conservative default).
        // Post-import auto-tune in dsl_model_weights.cpp will increase this
        // based on actual GPU free memory after all weights are loaded.
        config.weight_manager_config.offload_config.max_resident_groups = 2;
    }

    // offload_master: offload ALL quantized block weights to CPU pinned memory,
    // stream them layer-by-layer. Reuses the same OffloadManager infrastructure.
    if (options.OffloadMaster) {
        config.weight_manager_config.enable_offloading = true;
        // Two layers resident (current + prefetch) by default. Dispatch-PP widens the window to a
        // whole stage (+2) through SUROGATE_DISPATCH_PREFETCH_BLOCKS, so a stage's weights stay on
        // its GPU across all of its microbatches: the post-step-0 auto-tune that would widen it
        // never runs there (the dispatch stage calls bypass invalidate_cache), and with two slots a
        // 4-block stage re-streamed its weights for every microbatch.
        int resident = 2;
        if (const char* env = std::getenv("SUROGATE_DISPATCH_PREFETCH_BLOCKS")) {
            resident = std::max(resident, std::atoi(env));
        }
        config.weight_manager_config.offload_config.max_resident_groups = resident;
        config.weight_manager_config.offload_config.device_id = config.quantizer_config.device_id;

        // Assign per-layer offload groups to all quantizable block weights
        for (auto& spec : config.weight_specs) {
            if (!spec.quantize) continue;
            auto bracket = spec.name.find("blocks[");
            if (bracket == std::string::npos) continue;
            auto close = spec.name.find(']', bracket);
            if (close == std::string::npos) continue;
            auto idx_start = bracket + 7;  // length of "blocks["
            try {
                spec.offload_group = std::stoi(spec.name.substr(idx_start, close - idx_start));
            } catch (...) {
            }
        }
    }

    // dispatch-PP stage residency: a GPU imports only the weights of the stages it runs (stage s runs on GPU
    // s % gpus, the stage-local LoRA plan), and keeps them resident: its layers' block weights (dense BF16 and the
    // routed experts), the embedding if it runs stage 0, the lm-head if it runs the last stage. Everything else is
    // never loaded, so a GPU no longer holds every layer's BF16 projections (Qwen4: 4.6 GB) and the
    // embedding + lm-head (1.9 GB), and nothing streams per step. A weight of another stage stays a provider name
    // without storage: touching it throws ("weight ... not found"), it is never silently zero.
    // Opt-in with SUROGATE_DISPATCH_STAGE_RESIDENCY=1 (the IR builder sets it for Qwen4 graphs): without it every GPU
    // registers every layer and offload_master streams the quantized ones, as before (residency keeps each GPU's
    // stages resident and turns streaming off, so it needs those stages to fit on the GPU).
    std::size_t resident_dropped_bytes = 0;
    int resident_dropped = 0;
    const std::vector<std::uint8_t> resident = dispatch_pp_resident_layers(model_cfg.NumLayers, shard_idx, num_shards);
    if (!resident.empty()) {
        const std::vector<int> stage_of = dispatch_pp_layer_stages(model_cfg.NumLayers);
        const int num_stages = stage_of.back() + 1;
        const bool tied = pt_config.TiedWordEmbeddings;
        const bool runs_first = (0 % num_shards) == shard_idx;
        const bool runs_last = ((num_stages - 1) % num_shards) == shard_idx;
        std::vector<qlora::WeightLoadSpec> kept;
        kept.reserve(config.weight_specs.size());
        for (auto& spec : config.weight_specs) {
            const std::string_view clean = trim_optional(spec.name);
            int layer = -1;
            std::string field;
            bool keep = true;
            if (internal::parse_block_param(clean, layer, field)) {
                keep = layer >= 0 && layer < static_cast<int>(resident.size()) &&
                       resident[static_cast<std::size_t>(layer)] != 0;
            } else if (clean == "embedding" || clean == "embeddings" || clean == "embed_tokens") {
                keep = runs_first || (tied && runs_last);
            } else if (clean == "lm_head" || clean == "lm_head_weight") {
                keep = runs_last || (tied && runs_first);
            }
            if (!keep) {
                ++resident_dropped;
                long elems = 1;
                for (long d : spec.shape)
                    elems *= d;
                resident_dropped_bytes += static_cast<std::size_t>(elems) *
                                          (spec.quantize ? 1u : get_dtype_size(spec.target_dtype));
                continue;
            }
            spec.offload_group = -1;  // resident on this GPU for the whole run
            kept.push_back(std::move(spec));
        }
        config.weight_specs = std::move(kept);
        config.weight_manager_config.enable_offloading = false;
        config.weight_manager_config.offload_config.max_resident_groups = 0;
        std::string layers;
        for (int l = 0; l < static_cast<int>(resident.size()); ++l) {
            if (!resident[static_cast<std::size_t>(l)]) continue;
            layers += (layers.empty() ? "" : ",") + std::to_string(l);
        }
        fprintf(stderr,
                "[dispatch_pp] stage residency GPU %d/%d: layers [%s]%s%s resident; %d weight specs of other stages "
                "not loaded (~%.2f GB at their stored width, quantized counted at 1 byte / element)\n",
                shard_idx,
                num_shards,
                layers.c_str(),
                runs_first ? " + embedding" : "",
                runs_last ? " + lm_head" : "",
                resident_dropped,
                static_cast<double>(resident_dropped_bytes) / 1e9);
    }

    // Use pooled dequant buffers to limit peak GPU memory.
    // Only one layer's weights are needed at a time (forward or backward),
    // so cache_size=4 (one per weight type: QKV, Out, GateUp, Down) matches
    // the old provider's shared-buffer approach.
    // Under stage residency only the routed experts dequantize (the BF16 dense layers are used in place): two slots
    // hold one layer's gate_up + down stacks (Qwen4: 1.07 + 0.54 GB); four kept two layers' stacks (3.2 GB).
    // SUROGATE_QLORA_DEQUANT_SLOTS overrides the slot count.
    const int num_quantizable = static_cast<int>(
        std::count_if(config.weight_specs.begin(), config.weight_specs.end(), [](const qlora::WeightLoadSpec& s) {
            return s.quantize;
        }));
    if (num_quantizable > 4) {
        config.weight_manager_config.max_dequant_cache_size = resident.empty() ? 4 : 2;
    }
    if (const char* slots = std::getenv("SUROGATE_QLORA_DEQUANT_SLOTS"); slots && *slots) {
        config.weight_manager_config.max_dequant_cache_size = std::max(0, std::atoi(slots));
    }

    const char* format_label = qlora_cfg.is_bnb()                                                  ? "BnB-NF4"
                               : qlora_cfg.is_fp8()                                                ? "FP8"
                               : qlora_cfg.is_fp4()                                                ? "FP4"
                               : qlora_cfg.strategy == modules::QLoRAQuantStrategy::PrequantFP8    ? "Prequant-FP8"
                               : qlora_cfg.strategy == modules::QLoRAQuantStrategy::PrequantNVFP4  ? "Prequant-NVFP4"
                               : qlora_cfg.strategy == modules::QLoRAQuantStrategy::PrequantMXFP4  ? "Prequant-MXFP4"
                               : qlora_cfg.strategy == modules::QLoRAQuantStrategy::PrequantBnBNF4 ? "Prequant-BnB-NF4"
                                                                                                   : "none";

    fprintf(stderr,
            "[QLoRA] Generic provider: %d weight specs (%d quantizable), "
            "format=%s, shard=%d/%d%s\n",
            static_cast<int>(config.weight_specs.size()),
            num_quantizable,
            format_label,
            shard_idx + 1,
            num_shards,
            config.prequantized ? " [pre-quantized]" : "");
    const int router_fp = count_router_fp_weights(module);
    if (router_fp > 0) {
        fprintf(stderr, "[QLoRA] Router weights kept full-precision (excluded from QLoRA): %d\n", router_fp);
    }

    // Adapter merging (stacked LoRA)
    config.adapter_path = adapter_path;

    return std::make_unique<qlora::GenericQLoRAProvider>(std::move(config), pt_config, allocator);
}

}  // namespace internal

DslModel::DslModel(const PretrainedConfig& config,
                   const RuntimeOptions& options,
                   const std::string& ir_json,
                   const std::shared_ptr<TensorAllocator>& allocator,
                   const std::optional<modules::ModularLoRAConfig>& lora_config,
                   const modules::QLoRAConfig& qlora_config,
                   int shard_idx,
                   int num_shards)
    : mConfig(config.clone()),
      mAllocator(allocator ? allocator : std::make_shared<TensorAllocator>()),
      mOptions(options),
      mQLoRAConfig(qlora_config),
      mShardIdx(shard_idx),
      mNumShards(num_shards) {
    if (ir_json.empty()) {
        throw std::runtime_error("DSL model: IR JSON is empty");
    }
    nlohmann::json root = nlohmann::json::parse(ir_json);
    mIr = load_ir_from_json(root);
    if (!mIr.success) {
        std::string error_msg = "DSL model: IR compilation failed";
        if (!mIr.errors.empty()) {
            error_msg += ":\n";
            for (const auto& err : mIr.errors) {
                error_msg += "  - " + err + "\n";
            }
        }
        throw std::runtime_error(error_msg);
    }
    mModule = &pick_model_module(mIr);
    if (mOptions.SequenceChunks > 1 && graph_has_kernel(*mModule, "mamba_ssm_scan")) {
        // flash_attention's K/V, gated-delta-rule states and causal-conv tails run from one chunk into the next; the scan's
        // state does not, and its backward hands no gradient to the chunk before.
        throw std::invalid_argument(fmt::format(
            "sequence_chunks: {} is not supported for this model: its Mamba2 layers (mamba_ssm_scan) would start every "
            "chunk from an empty state, which changes the loss and the gradients. Use sequence_chunks: 1, with a "
            "shorter sequence_len if the step does not fit in memory.",
            mOptions.SequenceChunks));
    }
    if (mModule->forward.has_value()) {
        mBlockSchemaPlanRecords = collect_block_schema_plan_records(*mModule->forward);
        for (const HookTarget& target :
             collect_schema_hook_targets(mBlockSchemaPlanRecords, HookEventKind::AfterProduce)) {
            mHookRegistry.on_after_produce(target, "schema_lora_after_produce", [](HookContext& context) {
                auto* payload = static_cast<AfterProduceHookPayload*>(context.payload);
                if (!payload || payload->lora_applied) {
                    return;
                }
                if (payload->apply_lora) {
                    payload->apply_lora(payload->action_context);
                } else if (payload->apply_lora_action) {
                    payload->apply_lora_action();
                } else {
                    return;
                }
                payload->lora_applied = true;
            });
        }
        for (const HookTarget& target :
             collect_schema_hook_targets(mBlockSchemaPlanRecords, HookEventKind::BeforeConsume)) {
            mHookRegistry.on_before_consume(target, "schema_prefetch", [](HookContext& context) {
                auto* payload = static_cast<BeforeConsumeHookPayload*>(context.payload);
                if (!payload || payload->current_layer_handled || payload->capturing || !payload->weight_manager ||
                    !payload->comm || !payload->weight_manager->needs_block_gather()) {
                    return;
                }
                payload->weight_manager->gather_block(context.layer_idx, *payload->comm, payload->prefetch_stream);
                payload->weight_manager->wait_for_gather(context.layer_idx, payload->wait_stream);
                payload->current_layer_handled = true;
            });
        }
        for (const HookTarget& target :
             collect_schema_hook_targets(mBlockSchemaPlanRecords, HookEventKind::AfterConsume)) {
            mHookRegistry.on_after_consume(target, "schema_release", [](HookContext& context) {
                auto* payload = static_cast<AfterConsumeHookPayload*>(context.payload);
                if (!payload || payload->current_layer_released || payload->capturing || !payload->weight_manager ||
                    !payload->weight_manager->needs_block_gather()) {
                    return;
                }
                payload->weight_manager->release_block(context.layer_idx, payload->release_stream);
                payload->current_layer_released = true;
            });
        }
        for (const HookTarget& target :
             collect_schema_hook_targets(mBlockSchemaPlanRecords, HookEventKind::AfterAllToAll)) {
            mHookRegistry.on_after_all_to_all(target, "schema_after_all_to_all", [](HookContext& context) {
                auto* payload = static_cast<CommunicationHookPayload*>(context.payload);
                if (!payload || !payload->token_all_to_all_completed) {
                    return;
                }
                payload->after_all_to_all_observed = true;
            });
        }
        for (const HookTarget& target :
             collect_schema_hook_targets(mBlockSchemaPlanRecords, HookEventKind::AfterCommunication)) {
            mHookRegistry.on_after_communication(target, "schema_after_communication", [](HookContext& context) {
                auto* payload = static_cast<CommunicationHookPayload*>(context.payload);
                if (!payload || !payload->token_all_to_all_completed) {
                    return;
                }
                payload->after_communication_observed = true;
            });
        }
        for (const HookTarget& target :
             collect_schema_hook_targets(mBlockSchemaPlanRecords, HookEventKind::AfterAllReduce)) {
            mHookRegistry.on_after_all_reduce(target, "schema_after_all_reduce", [](HookContext& context) {
                auto* payload = static_cast<GradientOffloadHookPayload*>(context.payload);
                if (payload && payload->lora_gradients && payload->lora_grads && payload->comm &&
                    !payload->lora_reduced) {
                    payload->lora_grads->reduce_layer_gradients(context.layer_idx,
                                                                payload->compute_stream,
                                                                *payload->comm);
                    payload->lora_reduced = true;
                    return;
                }
                if (!payload || payload->offloaded || payload->capturing || !payload->grads ||
                    !payload->grads->is_streaming_grads()) {
                    return;
                }
                if (payload->comm && payload->comm->world_size() > 1) {
                    CUDA_CHECK(cudaEventRecord(payload->sync_event, payload->compute_stream));
                    CUDA_CHECK(cudaStreamWaitEvent(payload->copy_stream, payload->sync_event, 0));
                    payload->grads->reduce_layer_grads(context.layer_idx, payload->copy_stream, *payload->comm);
                }
                payload->grads->offload_layer_grads(context.layer_idx, payload->compute_stream, payload->copy_stream);
                payload->offloaded = true;
            });
        }
        for (const HookTarget& target :
             collect_schema_hook_targets(mBlockSchemaPlanRecords, HookEventKind::AfterReduceScatter)) {
            mHookRegistry.on_after_reduce_scatter(target, "schema_after_reduce_scatter", [](HookContext& context) {
                auto* payload = static_cast<GradientOffloadHookPayload*>(context.payload);
                if (!payload || !payload->reduce_scattered || payload->sharded_accumulated || !payload->grads) {
                    return;
                }
                payload->grads->accumulate_layer_to_sharded(context.layer_idx, payload->compute_stream);
                payload->sharded_accumulated = true;
            });
        }
    }
    apply_declared_config_defaults(*mConfig, *mModule);
    validate_ir();
    apply_arch_from_hf_config(*mConfig, *mModule);
    mRuntimeConfig = build_runtime_config(*mModule, *mConfig);
    mModelConfig = build_model_config(*mModule, *mConfig, mRuntimeConfig);
    if (mModelConfig.moe_config.has_value()) {
        if (mOptions.RouterAuxLossCoef >= 0.0f) {
            mModelConfig.moe_config->router_aux_loss_coef = mOptions.RouterAuxLossCoef;
        }
        if (mOptions.RouterZLossCoef >= 0.0f) {
            mModelConfig.moe_config->router_z_loss_coef = mOptions.RouterZLossCoef;
        }
    }

    if (const char* assert_schema = std::getenv("SUROGATE_BLOCK_SCHEMA_PLAN_ASSERT");
        assert_schema && std::string_view(assert_schema) == "1") {
        const auto schema_coverage =
            validate_block_schema_plan_coverage(mBlockSchemaPlanRecords, mModelConfig.NumLayers);
        if (!schema_coverage.ok) {
            throw std::runtime_error("DSL model: " + schema_coverage.message);
        }
    }

    // Expert Parallelism: set EPSize and compute NumLocalExperts
    mModelConfig.EPSize = mOptions.EPSize;
    if (mModelConfig.NumExperts > 0) {
        mModelConfig.NumLocalExperts =
            (mModelConfig.EPSize > 1) ? mModelConfig.NumExperts / mModelConfig.EPSize : mModelConfig.NumExperts;
    }

    // Keep base PretrainedConfig in sync with DSL-resolved ModelConfig.
    // This ensures run-state allocations (which use PretrainedConfig) match
    // the compiled graph/kernel expectations derived from ModelConfig.
    *mConfig = static_cast<const PretrainedConfig&>(mModelConfig);

    if (!mModule->forward.has_value()) {
        throw std::runtime_error("DSL model: module missing forward graph");
    }

    std::unordered_set<std::string> external_params;
    // When QLoRA is enabled (quantized base weights), mark base model weights as "external".
    // External params are not allocated in DslParamStore - they're provided on-demand by the
    // QLoRA weight provider which holds quantized weights and dequantizes them as needed.
    // This is critical for memory efficiency: avoids allocating full-precision base weights.
    if (mQLoRAConfig.is_quantized()) {
        for (const auto& kv : mModule->forward->params) {
            const std::string& name = kv.first;
            if (is_qlora_param_name(name)) {
                external_params.insert(name);
            }
        }
    }

    const ETensorDType model_dtype = options.ModelType.value_or(mConfig->DType);
    if (mModelConfig.ModelTypeName == "glm5_next" &&
        (model_dtype != ETensorDType::BF16 || mConfig->DType != ETensorDType::BF16)) {
        throw std::runtime_error("GLM-5.3-Flash native DSA currently requires BF16 model activations");
    }
    const ETensorDType master_dtype = options.MasterDType.value_or(mConfig->DType);
    const bool need_master_work = master_dtype != model_dtype;
    const bool use_weight_manager =
        (options.ShardWeights || options.OffloadMaster || need_master_work) && !mQLoRAConfig.is_quantized();

    // DEBUG: Log weight manager decision
    if (options.DebugMemoryBreakdown) {
        std::cerr << "[DEBUG-MODEL] use_weight_manager=" << use_weight_manager
                  << " (ShardWeights=" << options.ShardWeights << ", OffloadMaster=" << options.OffloadMaster
                  << ", is_quantized=" << mQLoRAConfig.is_quantized() << ", lora=" << lora_config.has_value() << ")"
                  << std::endl;
        size_t free_mem, total_mem;
        sinfer::device_mem_get_info(&free_mem, &total_mem);
        std::cerr << "[DEBUG-MODEL] Before param alloc: GPU used=" << (total_mem - free_mem) / (1024 * 1024)
                  << " MiB, free=" << free_mem / (1024 * 1024) << " MiB" << std::endl;
    }

    mParams = std::make_unique<DslParamStore>(*mModule,
                                              mModule->forward.value(),
                                              options,
                                              *mConfig,
                                              mAllocator,
                                              lora_config ? &*lora_config : nullptr,
                                              external_params.empty() ? nullptr : &external_params,
                                              use_weight_manager);
    std::optional<ETensorDType> grad_dtype_override = options.GradientType;
    mGrads = std::make_unique<DslGradStore>(*mParams,
                                            mAllocator,
                                            options.OffloadGrads,
                                            options.offload_alloc(),
                                            mNumShards,
                                            mConfig->TiedWordEmbeddings,
                                            grad_dtype_override,
                                            options.CpuTraining);
    std::vector<std::string> grad_hook_schema_ids(static_cast<std::size_t>(std::max(mModelConfig.NumLayers, 0)));
    for (const BlockSchemaPlanRecord& record : mBlockSchemaPlanRecords) {
        if (record.layer < 0 || record.layer >= mModelConfig.NumLayers) continue;
        grad_hook_schema_ids[static_cast<std::size_t>(record.layer)] = schema_id_for_hook_target(record);
    }
    mGrads->set_schema_hook_registry(&mHookRegistry, std::move(grad_hook_schema_ids));

    // Create weight manager for streaming/sharding if enabled
    if (use_weight_manager) {
        mWeightManager = std::make_unique<DslWeightManager>(*mModule,
                                                            mModule->forward.value(),
                                                            options,
                                                            *mConfig,
                                                            mAllocator,
                                                            lora_config ? &*lora_config : nullptr,
                                                            mShardIdx,
                                                            mNumShards);
        mParams->set_weight_manager(mWeightManager.get());
    }

    // DEBUG: After weight manager + grad store allocation
    if (options.DebugMemoryBreakdown) {
        size_t free_mem, total_mem;
        sinfer::device_mem_get_info(&free_mem, &total_mem);
        std::cerr << "[DEBUG-MODEL] After param+grad+wm alloc: GPU used=" << (total_mem - free_mem) / (1024 * 1024)
                  << " MiB, free=" << free_mem / (1024 * 1024) << " MiB" << std::endl;
    }

    if (lora_config.has_value() && lora_config->enabled()) {
        mLoRAConfig = lora_config;
        const bool fused_qkv_lora = get_bool_attr(mModule->config, "fused_qkv_lora").value_or(false);
        if (fused_qkv_lora && mLoRAConfig->all_targets) {
            mLoRAConfig->fused_qkv = true;
            mLoRAConfig->q_proj_name = "q_k_v_proj";
            mLoRAConfig->o_proj_name = "out_proj";
            mLoRAConfig->targets.erase(modules::LoRATarget::K_PROJ);
            mLoRAConfig->targets.erase(modules::LoRATarget::V_PROJ);
        }
        if (fused_qkv_lora &&
            ((mLoRAConfig->applies_to_q() && !mLoRAConfig->fused_qkv) ||
             mLoRAConfig->applies_to_k() || mLoRAConfig->applies_to_v() ||
             (mLoRAConfig->applies_to_o() && mLoRAConfig->o_proj_name != "out_proj"))) {
            throw std::invalid_argument("This model uses q_k_v_proj and out_proj LoRA targets; use those names or all.");
        }
        if (!fused_qkv_lora && mLoRAConfig->fused_qkv) {
            throw std::invalid_argument("q_k_v_proj LoRA requires a model with a native fused QKV adapter declaration.");
        }
        mIsMoEModel = (mModelConfig.architecture == modules::ArchitectureType::MoE) ||
                      (mModelConfig.architecture == modules::ArchitectureType::Hybrid) ||
                      mModelConfig.moe_config.has_value();

        modules::ModularLoRAWeightsManager::Config wm{};
        wm.num_layers = mModelConfig.NumLayers;
        wm.hidden_size = mModelConfig.HiddenSize;
        wm.intermediate_size = mModelConfig.IntermediateSize;
        wm.num_query_heads = mModelConfig.NumQueryHeads;
        wm.num_kv_heads = mModelConfig.NumKeyValHeads;
        wm.head_size = mModelConfig.head_size();
        wm.lora_config = *mLoRAConfig;
        wm.work_dtype = mModelConfig.DType;
        wm.shard_idx = mShardIdx;
        wm.num_shards = mNumShards;
        wm.is_moe = mIsMoEModel;
        wm.model_config = &mModelConfig;
        wm.per_layer_dims = mRuntimeConfig.per_layer_dims;
        wm.layer_has_dense_mlp = mRuntimeConfig.layer_has_dense_mlp;
        wm.layer_has_moe = mRuntimeConfig.layer_has_moe;
        // Allocate from the same per-parameter declarations used by dispatch.
        // This covers variable KV heads, gated Q projections, native fused QKV,
        // and K=V/shared-KV layers without inventing absent projection adapters.
        wm.attention_shapes.resize(mModelConfig.NumLayers);
        wm.linear_shapes.assign(static_cast<std::size_t>(std::max(mModelConfig.NumLayers, 0)), modules::LoRALinearShapes{});
        const bool glm_attention_names = mModelConfig.ModelTypeName == "glm5_next";
        if (glm_attention_names) {
            wm.tensor_prefix = "base_model.model.model.language_model.layers";
            wm.attention_names.resize(mModelConfig.NumLayers);
        }
        ShapeEnv lora_env = make_shape_env(*mModule, 1, 1);
        augment_shape_env(lora_env, mModule->config);
        for (const auto& [name, info] : mModule->forward->params) {
            int layer = -1;
            std::string field;
            if (!parse_block_param(name, layer, field) || layer < 0 ||
                layer >= mModelConfig.NumLayers)
                continue;
            // The routed experts' adapter widths from the expert weights [E, out, in]: a latent MoE (NemoChonk)
            // reads and writes its latent width, not the hidden size. Recorded only for a concrete width other than
            // the hidden size; every other model's adapters keep the hidden size.
            if ((field == "experts_up" || field == "experts_gate_up" || field == "experts_down") &&
                info.shape.size() == 3) {
                const bool down = field == "experts_down";
                const auto& width = info.shape[down ? 1 : 2];
                if (width.kind == DimKind::Concrete && width.value > 0 && width.value != mModelConfig.HiddenSize) {
                    auto& widths = down ? wm.expert_out_width : wm.expert_in_width;
                    widths.resize(static_cast<std::size_t>(mModelConfig.NumLayers), 0);
                    widths[static_cast<std::size_t>(layer)] = static_cast<int>(width.value);
                }
            }
            for (const auto& target : info.lora_targets) {
                if (target.name == "shared_gate") wm.shared_gate_target = true;
                const int li = modules::linear_target_index(target.name, target.grouped);
                if (li >= 0) {
                    if (info.shape.size() != 2)
                        throw std::invalid_argument("Linear-attention LoRA parameter must have rank 2: " + name);
                    const auto shape = resolve_shape(info.shape, lora_env);
                    modules::record_linear_geometry(wm.linear_shapes[layer], li, shape[1], shape[0],
                                                    target.offset, target.size, name);
                    continue;
                }
                const int i = modules::attention_target_index(target.name, target.grouped);
                if (i < 0) continue;
                if (info.shape.size() != 2)
                    throw std::invalid_argument("Attention LoRA parameter must have rank 2: " + name);
                const auto shape = resolve_shape(info.shape, lora_env);
                modules::record_attention_geometry(wm.attention_shapes[layer], i,
                    shape[1], shape[0], target.offset, target.size, name);
                if (glm_attention_names) {
                    wm.attention_names[layer][i] =
                        field.rfind("mla_", 0) == 0
                            ? std::array<std::string, 4>{"q_b_proj", "kv_b_proj", "", "o_proj"}[i]
                            : std::array<std::string, 4>{"q_proj", "k_proj", "v_proj", "o_proj"}[i];
                }
            }
        }
        // Linear-attention (GatedDeltaNet) mixers declare their own LoRA targets. On such a
        // model "out_proj" names the mixer's output projection (HF linear_attn.out_proj); the
        // attention output adapter keeps its o_proj name and exists only if asked for.
        const bool has_linear_lora = std::any_of(wm.linear_shapes.begin(), wm.linear_shapes.end(),
            [](const modules::LoRALinearShapes& shapes) {
                return std::any_of(shapes.begin(), shapes.end(),
                                   [](const modules::LoRAProjectionShape& s) { return s.input > 0; });
            });
        mLoRAConfig->has_linear_attention = has_linear_lora;
        if (has_linear_lora && !fused_qkv_lora && mLoRAConfig->o_proj_name == "out_proj") {
            mLoRAConfig->o_proj_name = "o_proj";
            if (!mLoRAConfig->o_proj_explicit && !mLoRAConfig->all_targets)
                mLoRAConfig->targets.erase(modules::LoRATarget::O_PROJ);
        }
        wm.lora_config = *mLoRAConfig;
        if (mIsMoEModel && mModelConfig.moe_config.has_value()) {
            wm.num_experts = mModelConfig.moe_config->num_experts;
            wm.moe_intermediate_size = mModelConfig.moe_config->moe_intermediate_size > 0
                                           ? mModelConfig.moe_config->moe_intermediate_size
                                           : mModelConfig.IntermediateSize;
            wm.train_router = mLoRAConfig->train_router;
            // EP: grouped expert-LoRA holds only this rank's expert shard
            // (13.6 GB/GPU -> 1.7 GB at Laguna-S scale). Router LoRA stays global.
            if (mOptions.EPSize > 1 && wm.num_experts % mOptions.EPSize == 0) {
                wm.num_grouped_experts = wm.num_experts / mOptions.EPSize;
                wm.grouped_expert_base = (mShardIdx % mOptions.EPSize) * wm.num_grouped_experts;
            }
        }
        wm.layer_local = dispatch_pp_lora_local_layers(mModelConfig.NumLayers, mShardIdx, mNumShards);
        if (mModelConfig.ModelTypeName == "nemochonk") {
            // Exported under the release's module names (layers.<sublayer>.attention.wqkv, ...), so the serving
            // engine maps the adapter 1:1; adapter_config.json records the block -> sublayer layout.
            const auto blocks = nemochonk_block_layout(mModule->config, mModelConfig.NumLayers);
            wm.module_names = nemochonk_lora_module_names(blocks);
            mNemoChonkBlocks.clear();
            for (const auto& b : blocks) mNemoChonkBlocks.push_back({b.mixer_layer, b.ffn_layer});
        }
        mLoRAWeights = std::make_unique<modules::ModularLoRAWeightsManager>(wm, *mAllocator);

        modules::ModularLoRAGradsManager::Config gm{};
        gm.num_layers = mModelConfig.NumLayers;
        gm.hidden_size = mModelConfig.HiddenSize;
        gm.intermediate_size = mModelConfig.IntermediateSize;
        gm.num_query_heads = mModelConfig.NumQueryHeads;
        gm.num_kv_heads = mModelConfig.NumKeyValHeads;
        gm.head_size = mModelConfig.head_size();
        gm.lora_config = *mLoRAConfig;
        gm.grad_dtype = mLoRAConfig->dtype;
        gm.shard_idx = mShardIdx;
        gm.num_shards = mNumShards;
        gm.is_moe = mIsMoEModel;
        gm.model_config = &mModelConfig;
        gm.per_layer_dims = mRuntimeConfig.per_layer_dims;
        gm.attention_shapes = wm.attention_shapes;
        gm.linear_shapes = wm.linear_shapes;
        gm.shared_gate_target = wm.shared_gate_target;
        gm.layer_has_dense_mlp = mRuntimeConfig.layer_has_dense_mlp;
        gm.layer_has_moe = mRuntimeConfig.layer_has_moe;
        if (mIsMoEModel && mModelConfig.moe_config.has_value()) {
            gm.num_experts = mModelConfig.moe_config->num_experts;
            gm.moe_intermediate_size = mModelConfig.moe_config->moe_intermediate_size > 0
                                           ? mModelConfig.moe_config->moe_intermediate_size
                                           : mModelConfig.IntermediateSize;
            gm.train_router = mLoRAConfig->train_router;
            if (mOptions.EPSize > 1 && gm.num_experts % mOptions.EPSize == 0) {
                gm.num_grouped_experts = gm.num_experts / mOptions.EPSize;
                gm.grouped_expert_base = (mShardIdx % mOptions.EPSize) * gm.num_grouped_experts;
            }
        }
        gm.layer_local = wm.layer_local;
        gm.expert_in_width = wm.expert_in_width;
        gm.expert_out_width = wm.expert_out_width;
        mLoRAGrads = std::make_unique<modules::ModularLoRAGradsManager>(gm, mAllocator);
        std::vector<std::string> lora_grad_hook_schema_ids(
            static_cast<std::size_t>(std::max(mModelConfig.NumLayers, 0)));
        for (const BlockSchemaPlanRecord& record : mBlockSchemaPlanRecords) {
            if (record.layer < 0 || record.layer >= mModelConfig.NumLayers) continue;
            lora_grad_hook_schema_ids[static_cast<std::size_t>(record.layer)] = schema_id_for_hook_target(record);
        }
        mLoRAGrads->set_schema_hook_registry(&mHookRegistry, std::move(lora_grad_hook_schema_ids));
    }

    for (const auto& kv : mModule->hf_mapping) {
        mHfMapping.emplace(kv.first, internal::parse_mapping_spec(kv.second));
    }
    for (const auto& kv : mModule->hf_export) {
        mHfExport.emplace(kv.first, internal::parse_mapping_spec(kv.second));
    }
}

DslModel::~DslModel() {
    // Scoring scratch and the W4A4 scale table (plain cudaMalloc; errors at teardown are not actionable).
    if (mScoreLpDev) cudaFree(mScoreLpDev);
    if (mScoreArgmaxDev) cudaFree(mScoreArgmaxDev);
    if (mMoeActScalesDev) cudaFree(mMoeActScalesDev);
    if (mValueHeadDev) cudaFree(mValueHeadDev);
    if (mValueHeadGradDev) cudaFree(mValueHeadGradDev);
}

const GraphExecutor* DslModel::graph_executor() const {
    return dynamic_cast<const GraphExecutor*>(mExecutor.get());
}

GraphExecutor* DslModel::graph_executor() {
    return dynamic_cast<GraphExecutor*>(mExecutor.get());
}

modules::ModularLoRAWeightsManager& DslModel::lora_weights() {
    if (!mLoRAWeights) {
        throw std::runtime_error("DSL model: LoRA not enabled");
    }
    return *mLoRAWeights;
}

modules::ModularLoRAGradsManager& DslModel::lora_grads() {
    if (!mLoRAGrads) {
        throw std::runtime_error("DSL model: LoRA not enabled");
    }
    return *mLoRAGrads;
}

modules::LoRARunState& DslModel::lora_run_state() {
    if (!mLoRARunState) {
        throw std::runtime_error("DSL model: LoRA run state not allocated");
    }
    return *mLoRARunState;
}

const DslGradStore& DslModel::grads() const {
    if (!mGrads) {
        throw std::runtime_error("DSL model: gradients not initialized");
    }
    return *mGrads;
}

std::size_t DslModel::qlora_quantized_weights_bytes() const {
    return mQLoRAProvider ? mQLoRAProvider->quantized_weights_bytes() : 0;
}

float DslModel::qlora_memory_savings_ratio() const {
    return mQLoRAProvider ? mQLoRAProvider->memory_savings_ratio() : 1.0f;
}

void DslModel::auto_tune_offloading() {
    if (mQLoRAProvider) {
        mQLoRAProvider->auto_tune_offloading();
    }
}

void DslModel::invalidate_cuda_graphs() {
    if (auto* exec = dynamic_cast<GraphExecutor*>(mExecutor.get())) {
        exec->reset_cuda_graphs();
    }
}

std::size_t DslModel::saved_buffers_total_bytes() const {
    return mExecutor ? mExecutor->saved_buffers_total_bytes() : 0;
}

int DslModel::saved_buffers_count() const {
    return mExecutor ? mExecutor->saved_buffers_count() : 0;
}

const std::unordered_map<std::string, size_t>& DslModel::saved_buffers_sizes() const {
    if (mExecutor) {
        return mExecutor->saved_buffers_sizes();
    }
    static const std::unordered_map<std::string, size_t> empty;
    return empty;
}

void DslModel::validate_ir() {
    if (!mModule) {
        throw std::runtime_error("DSL model: no module selected");
    }
    validate_config_mapping(*mModule);
    validate_param_shapes(*mModule);
}

const Module& DslModel::pick_model_module(const IRFile& ir) const {
    const Module* candidate = nullptr;
    for (const auto& mod : ir.modules) {
        if (mod.kind != "model") {
            continue;
        }
        if (candidate) {
            throw std::runtime_error("DSL model: multiple model modules in IR");
        }
        candidate = &mod;
    }
    if (!candidate) {
        throw std::runtime_error("DSL model: no model module in IR");
    }
    return *candidate;
}

void DslModel::validate_config_mapping(const Module& module) const {
    const AttrMap* mapping = nullptr;
    auto it = module.hf_config.find("param_mapping");
    if (it != module.hf_config.end()) {
        if (const auto* map_ptr = std::get_if<AttrValue::MapPtr>(&it->second.value)) {
            if (*map_ptr) {
                mapping = map_ptr->get();
            }
        }
    }
    if (!mapping) {
        mapping = &module.hf_config;
    }

    for (const auto& kv : *mapping) {
        const auto* hf_key = std::get_if<std::string>(&kv.second.value);
        if (!hf_key) {
            continue;
        }
        auto expected = internal::get_hf_value(*mConfig, *hf_key);
        if (!expected) {
            continue;
        }
        auto it = module.config.find(kv.first);
        if (it == module.config.end()) {
            throw std::runtime_error("DSL model: missing module config param " + kv.first);
        }
        auto actual = internal::attr_to_value(it->second);
        if (kv.first == "d_ff") {
            const auto* auto_adjust_attr = internal::find_key(&module.config, "block_auto_adjust_ff_dim");
            const auto auto_adjust = auto_adjust_attr ? internal::as_bool(*auto_adjust_attr).value_or(false) : false;
            const auto* m_attr = internal::find_key(&module.config, "M");
            const auto m_value = m_attr ? internal::attr_to_value(*m_attr) : std::nullopt;
            if (auto_adjust && actual && m_value && internal::values_match(*actual, *m_value)) {
                continue;
            }
        }
        if (!actual || !internal::values_match(*expected, *actual)) {
            throw std::runtime_error("DSL model: config mismatch for param " + kv.first);
        }
    }
}

void DslModel::validate_param_shapes(const Module& module) const {
    auto env = make_shape_env(module, /*B=*/1, /*T=*/1);
    augment_shape_env(env, module.config);
    for (const auto& kv : module.params) {
        const auto& info = kv.second;
        if (info.shape.empty()) {
            continue;
        }
        auto resolved = resolve_shape(info.shape, env);
        for (const auto dim : resolved) {
            if (dim <= 0) {
                throw std::runtime_error("DSL model: invalid shape for param " + kv.first);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Optimizer dispatch. Per-optimizer kernel logic lives in
// ``runtime/optimizers/<name>_optimizer.cpp``; this file only routes calls
// through ``mOptimizer`` and owns the shared gradient-norm kernel that both
// full-fine-tune and LoRA paths reuse.
// ----------------------------------------------------------------------------

namespace {

void ensure_optimizer(std::unique_ptr<optimizers::Optimizer>& opt, optimizers::OptimizerType type) {
    if (!opt || opt->type() != type) {
        optimizers::OptimizerConfig cfg;
        cfg.type = type;
        opt = optimizers::create_optimizer(cfg);
    }
}

}  // namespace

// Legacy non-config ``update`` entry point (IModel interface). Routes to the
// default 8-bit AdamW optimizer using an ad-hoc OptimizerConfig.
void DslModel::update(NCCLCommunicator& comm,
                      float learning_rate,
                      float beta_1,
                      float beta_2,
                      int t,
                      float epsilon,
                      float weight_decay,
                      float grad_clip) {
    optimizers::OptimizerConfig cfg;
    cfg.type = optimizers::OptimizerType::ADAMW_8BIT;
    cfg.learning_rate = learning_rate;
    cfg.adamw_beta1 = beta_1;
    cfg.adamw_beta2 = beta_2;
    cfg.adamw_epsilon = epsilon;
    cfg.weight_decay = weight_decay;
    cfg.grad_clip = grad_clip;
    update_with_config(comm, cfg, t);
}

void DslModel::update_with_config(NCCLCommunicator& comm, const optimizers::OptimizerConfig& config, int step) {
    reset_decode_state();
    ensure_optimizer(mOptimizer, config.type);
    const int effective = effective_optimizer_step(step);
    mOptimizer->step(*this, comm, config, effective);
    note_optimizer_step(effective);
}

void DslModel::update_with_graph_params(NCCLCommunicator& comm,
                                        const optimizers::OptimizerConfig& config,
                                        const float* opt_params,
                                        const int* opt_step) {
    reset_decode_state();
    if (!opt_params || !opt_step) {
        throw std::logic_error("DslModel::update_with_graph_params: missing optimizer parameter buffers");
    }
    if (config.type != optimizers::OptimizerType::ADAMW && config.type != optimizers::OptimizerType::ADAMW_8BIT &&
        config.type != optimizers::OptimizerType::NORMUON) {
        throw std::logic_error("DslModel::update_with_graph_params: unsupported optimizer type");
    }
    ensure_optimizer(mOptimizer, config.type);
    mOptimizer->step_graph(*this, comm, config, opt_params, opt_step);
}

void DslModel::prepare_optimizer_state_for_graph(NCCLCommunicator& comm, const optimizers::OptimizerConfig& config) {
    if (config.type != optimizers::OptimizerType::ADAMW && config.type != optimizers::OptimizerType::ADAMW_8BIT &&
        config.type != optimizers::OptimizerType::NORMUON) {
        return;
    }
    if (!mRunState) {
        throw std::logic_error("DslModel::prepare_optimizer_state_for_graph called before allocate_run_state()");
    }
    ensure_optimizer(mOptimizer, config.type);
    mOptimizer->prepare_for_graph(*this, comm, config);
}

// Shared gradient-norm kernel (used by both full-fine-tune and LoRA paths).
void DslModel::calculate_gradient_norm(NCCLCommunicator& comm,
                                       float grad_clip,
                                       cudaStream_t stream,
                                       bool grads_reduced) {
    auto& rs = *mRunState;

    Tensor& norm_buffer = rs.scratch().norm_buffer;
    fill_zero(norm_buffer, stream);

    // Under ZeRO-2/3 the eager step reduce-scatters the layer gradients at each layer's end: a rank
    // holds its own slice of each reduced and the rest of the buffer unreduced. Their squares are
    // summed over the own slices and then across the ranks. The other gradients are reduced whole on
    // every rank and are summed locally on top, so every rank computes the same norm.
    const int world = comm.world_size();
    const bool scattered_grads = grads_reduced && world > 1 && !mDispatchPpLocalGrads;
    auto is_scattered = [&](const std::string& name) {
        return scattered_grads && mGrads->is_reduce_scattered(name);
    };
    std::unordered_set<void*> seen_ptrs;
    bool any_scattered = false;
    for (const auto& [name, grad] : mGrads->grads()) {
        if (!grad.Data || grad.nelem() == 0 || !is_scattered(name)) continue;
        if (!seen_ptrs.insert(grad.Data).second) continue;
        // A reduce-scattered gradient splits evenly (DslGradStore::scatters_evenly).
        const long shard = static_cast<long>(grad.nelem()) / world;
        const Tensor own = Tensor::from_pointer(grad.Data + shard * comm.rank() * get_dtype_size(grad.DType),
                                                grad.Device,
                                                grad.DType,
                                                std::array<long, 1>{shard});
        global_norm_squared(norm_buffer, own, shard, rs.DeviceProp, stream);
        any_scattered = true;
    }
    if (any_scattered) {
        deterministic_sum(norm_buffer.template get<float>(),
                          norm_buffer.template get<float>(),
                          norm_buffer.nelem(),
                          stream);
        comm.reduce_norm(norm_buffer.template get<float>(), stream);
        // Keep the sum in [0]; the whole gradients add their per-block partials to the rest.
        CUDA_CHECK(cudaMemsetAsync(norm_buffer.template get<float>() + 1,
                                   0,
                                   (static_cast<std::size_t>(norm_buffer.nelem()) - 1) * sizeof(float),
                                   stream));
    }

    // Track seen Data pointers to avoid double-counting tied gradients (e.g., embedding/lm_head)
    for (const auto& [name, grad] : mGrads->grads()) {
        if (!grad.Data || grad.nelem() == 0 || is_scattered(name)) continue;
        if (!seen_ptrs.insert(grad.Data).second) continue;
        global_norm_squared(norm_buffer, grad, grad.nelem(), rs.DeviceProp, stream);
    }
    deterministic_sum(norm_buffer.template get<float>(),
                      norm_buffer.template get<float>(),
                      norm_buffer.nelem(),
                      stream);

    if (!grads_reduced && world > 1) {
        comm.reduce_norm(norm_buffer.template get<float>(), stream);
    }

    float total_tokens = static_cast<float>(rs.B) * static_cast<float>(rs.T) *
                         static_cast<float>(std::max(1, rs.GradAccumSteps)) *
                         static_cast<float>(std::max(1, comm.world_size()));
    const bool capturing = internal::stream_is_capturing(stream);
    const int* token_count = mUseTokenScale ? rs.ValidTokenCount.template get<int>() : nullptr;
    // Data-parallel gradients are averaged over the ranks (all_reduce_avg, the averaging
    // reduce-scatter of ZeRO-2/3) while ValidTokenCount is the sum over every rank's tokens, so
    // the average is undone before the global token denominator, as the LoRA path does. Without
    // it every multi-GPU full fine-tune scaled its gradients (and the norm it clips and logs) by
    // 1/world_size. dispatch-PP collects whole gradients unaveraged; EP reduces dense and expert
    // gradients in different groups.
    const float reduction_scale = mUseTokenScale && !mDispatchPpLocalGrads && !comm.ep_enabled()
                                      ? static_cast<float>(std::max(1, comm.world_size()))
                                      : 1.0f;
    global_norm_sqrt(rs.scratch().norm_buffer.template get<float>(),
                     capturing ? nullptr : rs.NormHost,
                     grad_clip,
                     token_count,
                     total_tokens,
                     rs.DeviceProp,
                     stream,
                     reduction_scale);
    // Async copy grad_scale to pinned host memory for deferred NaN check.
    if (!capturing) {
        CUDA_CHECK(cudaMemcpyAsync(rs.GradScaleHost,
                                   rs.scratch().norm_buffer.template get<float>() + 1,
                                   sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream));
    }
    internal::record_event_if_not_capturing(rs.NormDone, stream);
}

// Checkpoint container accessors — delegate to the active optimizer.
std::vector<std::pair<std::string, std::size_t>> DslModel::memory_report() {
    std::vector<std::pair<std::string, std::size_t>> out;
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    out.emplace_back("cuda.used", total_b - free_b);
    out.emplace_back("cuda.total", total_b);
    if (auto* p = dynamic_cast<qlora::GenericQLoRAProvider*>(mQLoRAProvider.get())) {
        if (const auto* wm = p->weight_manager()) {
            for (auto& [k, v] : wm->memory_report())
                out.emplace_back("wm." + k, v);
        }
    }
    if (mParams) {
        const auto [blocks, rest] = mParams->local_device_bytes();
        out.emplace_back("params.blocks", blocks);
        out.emplace_back("params.global", rest);
    }
    if (mRunState) {
        out.emplace_back("runstate.stack_capacity", mRunState->Stack.capacity());
        out.emplace_back("runstate.stack_max_used", mRunState->Stack.max_utilization());
    }
    if (mLoRAWeights) out.emplace_back("lora.weights_persistent", mLoRAWeights->total_persistent_bytes());
    if (const GraphExecutor* exec = graph_executor()) {
        const PhaseArenas& a = exec->phase_arenas();
        out.emplace_back("arena.persistent", a.persistent_bytes);
        out.emplace_back("arena.persistent_activation", a.persistent_activation_bytes);
        out.emplace_back("arena.model_scope_persistent", a.model_scope_persistent_bytes);
        out.emplace_back("arena.accumulator", a.accumulator_bytes);
        out.emplace_back("arena.fwd_stack", a.fwd_stack_bytes);
        out.emplace_back("arena.bwd_stack", a.bwd_stack_bytes);
        out.emplace_back("arena.save_for_bwd", a.save_for_bwd_bytes);
        out.emplace_back("arena.unified_stack", a.unified_stack_bytes);
        out.emplace_back("arena.bwd_cross_layer", a.bwd_cross_layer_bytes);
        out.emplace_back("arena.moe_saved", a.moe_saved_bytes);
    }
    return out;
}

ITensorContainer& DslModel::weights() {
    if (lora_enabled()) {
        return *mLoRAWeights;
    }
    return mParams ? static_cast<ITensorContainer&>(*mParams) : mEmpty;
}

ITensorContainer& DslModel::opt_momentum() {
    if (lora_enabled()) {
        return mEmpty;
    }
    if (mOptimizer) {
        if (auto* c = mOptimizer->momentum_container()) {
            return *c;
        }
    }
    return mEmpty;
}

ITensorContainer& DslModel::opt_momentum_scales() {
    return mEmpty;
}

ITensorContainer& DslModel::opt_variance() {
    if (lora_enabled()) {
        return mEmpty;
    }
    if (mOptimizer) {
        if (auto* c = mOptimizer->variance_container()) {
            return *c;
        }
    }
    return mEmpty;
}

ITensorContainer& DslModel::opt_variance_scales() {
    return mEmpty;
}

std::pair<std::string, std::string> DslModel::stage_boundary_names(int layer) const {
    std::string res = "blocks[{L}].res_att", out = "blocks[{L}].mlp_down";
    if (mModule != nullptr) {
        if (auto v = get_string_attr(mModule->config, "stage_boundary_fields")) {
            const auto comma = v->find(',');
            if (comma == std::string::npos || comma == 0 || comma + 1 >= v->size()) {
                throw std::runtime_error("stage_boundary_fields must be \"<residual>,<output>\", got \"" + *v + "\"");
            }
            res = v->substr(0, comma);
            out = v->substr(comma + 1);
        }
    }
    const std::string index = std::to_string(layer);
    auto fill = [&](std::string name) {
        for (std::size_t at = name.find("{L}"); at != std::string::npos; at = name.find("{L}", at + index.size())) {
            name.replace(at, 3, index);
        }
        return name;
    };
    return {fill(res), fill(out)};
}

}  // namespace dsl
