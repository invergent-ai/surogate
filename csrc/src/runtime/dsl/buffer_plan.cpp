// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0

#include "runtime/dsl/buffer_plan.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "runtime/core/model_config.h"
#include "runtime/dsl/graph_compiler.h"
#include "runtime/dsl/ir.h"
#include "runtime/executor/op_registry.h"
#include "utilities/stack.h"

namespace dsl {

namespace {

[[nodiscard]] const AttrMap* attr_map(const AttrValue& value) {
    if (const auto* ptr = std::get_if<AttrValue::MapPtr>(&value.value)) {
        return ptr->get();
    }
    return nullptr;
}

[[nodiscard]] const AttrList* attr_list(const AttrValue& value) {
    if (const auto* ptr = std::get_if<AttrValue::ListPtr>(&value.value)) {
        return ptr->get();
    }
    return nullptr;
}

[[nodiscard]] const AttrValue* find_attr(const AttrMap& map, const std::string& key) {
    const auto it = map.find(key);
    return (it == map.end()) ? nullptr : &it->second;
}

[[nodiscard]] std::string attr_string(const AttrMap& map, const std::string& key) {
    const auto* value = find_attr(map, key);
    if (!value) return {};
    if (const auto* text = std::get_if<std::string>(&value->value)) {
        return *text;
    }
    return {};
}

[[nodiscard]] int attr_int(const AttrMap& map, const std::string& key) {
    const auto* value = find_attr(map, key);
    if (!value) return -1;
    if (const auto* v = std::get_if<std::int64_t>(&value->value)) {
        return static_cast<int>(*v);
    }
    return -1;
}

[[nodiscard]] bool attr_bool(const AttrMap& map, const std::string& key) {
    const auto* value = find_attr(map, key);
    if (!value) return false;
    if (const auto* v = std::get_if<bool>(&value->value)) {
        return *v;
    }
    return false;
}

[[nodiscard]] std::string attr_scalar_to_string(const AttrValue& value) {
    if (const auto* text = std::get_if<std::string>(&value.value)) {
        return *text;
    }
    if (const auto* integer = std::get_if<std::int64_t>(&value.value)) {
        return std::to_string(*integer);
    }
    if (const auto* number = std::get_if<double>(&value.value)) {
        return std::to_string(*number);
    }
    if (const auto* flag = std::get_if<bool>(&value.value)) {
        return *flag ? "true" : "false";
    }
    return {};
}

[[nodiscard]] std::string lower_copy(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const char ch : value) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] BlockSchemaFamilyKind family_kind_from_name(std::string_view block_family) {
    const std::string lower = lower_copy(block_family);
    if (lower.find("moe") != std::string::npos) {
        return BlockSchemaFamilyKind::MoE;
    }
    if (lower.find("mamba") != std::string::npos) {
        return BlockSchemaFamilyKind::Mamba;
    }
    if (lower.find("linear") != std::string::npos) {
        return BlockSchemaFamilyKind::LinearMixer;
    }
    if (!lower.empty()) {
        return BlockSchemaFamilyKind::Dense;
    }
    return BlockSchemaFamilyKind::Unknown;
}

[[nodiscard]] bool parse_positive_long(std::string_view token, long& out) {
    if (token.empty()) {
        return false;
    }
    long value = 0;
    for (const char ch : token) {
        if (!std::isdigit(static_cast<unsigned char>(ch))) {
            return false;
        }
        value = value * 10 + static_cast<long>(ch - '0');
    }
    out = value;
    return true;
}

[[nodiscard]] bool is_dynamic_schema_dim_token(std::string_view token) {
    return token == "dispatched_tokens";
}

[[nodiscard]] bool resolve_schema_dim_token(const BufferPlan& plan,
                                            const BlockSchemaLayerSummary& layer,
                                            std::string_view token,
                                            long& out) {
    if (parse_positive_long(token, out)) {
        return true;
    }
    const bool moe_layer = layer.family_kind == BlockSchemaFamilyKind::MoE;
    const long layer_m = moe_layer && plan.MoeM > 0 ? plan.MoeM : plan.layer_intermediate(layer.layer);
    const long layer_m_up = moe_layer && plan.MoeMUp > 0 ? plan.MoeMUp : plan.layer_mlp_up(layer.layer);
    if (token == "B") {
        out = plan.B;
    } else if (token == "T") {
        out = plan.T;
    } else if (token == "C") {
        out = plan.C;
    } else if (token == "QKV") {
        out = plan.layer_qkv(layer.layer);
    } else if (token == "AttnDim") {
        out = plan.layer_attn_dim(layer.layer);
    } else if (token == "QProjDim") {
        out = 2 * plan.layer_attn_dim(layer.layer);
    } else if (token == "KVDim") {
        out = plan.layer_kv_dim(layer.layer);
    } else if (token == "GateDim") {
        // Laguna attention output-gate width; 0 (unresolvable) when the
        // model has no per-layer gate dims.
        out = plan.layer_gate_dim(layer.layer);
        if (out <= 0) {
            return false;
        }
    } else if (token == "M") {
        out = layer_m;
    } else if (token == "2M" || token == "MUp") {
        out = layer_m_up;
    } else if (token == "E") {
        out = plan.NumExperts;
    } else if (token == "Latent") {
        // A latent MoE's expert width (NemoChonk's expert slots [E, M, Latent]); no other schema uses this token.
        out = plan.MoeIOWidth;
    } else if (token == "TopK") {
        out = plan.TopK;
    } else if (token == "Hq") {
        out = plan.Hq;
    } else if (token == "Hkv") {
        out = plan.Hkv;
    } else if (token == "Hk") {
        out = plan.LinearKeyHeads;
    } else if (token == "Hv") {
        out = plan.LinearValueHeads;
    } else if (token == "Vd") {
        out = plan.LinearValueDim;
    } else if (token == "ValueDim") {
        out = plan.LinearValueHeads * plan.LinearValueDim;
    } else if (token == "ConvK") {
        out = plan.LinearConvK;
    } else if (token == "ConvDim") {
        out = 2 * plan.LinearKeyHeads * plan.LinearKeyDim + plan.LinearValueHeads * plan.LinearValueDim;
    } else if (token == "PLI_D") {
        out = plan.PerLayerInputDim;
    } else if (token == "P") {
        out = plan.MambaProjSize;
    } else if (token == "I") {
        out = plan.MambaIntermediate;
    } else if (token == "D_conv") {
        out = plan.MambaConvDim;
    } else if (token == "H") {
        out = plan.MambaHeads;
    } else if (token == "D") {
        out = plan.MambaHeadDim;
    } else if (token == "N") {
        out = plan.MambaStateSize;
    } else {
        return false;
    }
    return out > 0;
}

[[nodiscard]] bool
resolve_schema_slot_shape(const BufferPlan& plan, const BlockSchemaLayerSummary& layer, BlockSchemaSlotSummary& slot) {
    if (slot.shape_dims.empty()) {
        return false;
    }
    slot.resolved_shape.clear();
    slot.resolved_shape.reserve(slot.shape_dims.size());
    long numel = 1;
    for (const auto& dim : slot.shape_dims) {
        long resolved = 0;
        if (!resolve_schema_dim_token(plan, layer, dim, resolved)) {
            slot.resolved_shape.clear();
            slot.resolved_numel = 0;
            slot.shape_resolved = false;
            slot.shape_dynamic = is_dynamic_schema_dim_token(dim);
            return false;
        }
        slot.resolved_shape.push_back(resolved);
        numel *= resolved;
    }
    slot.resolved_numel = numel;
    slot.shape_resolved = true;
    slot.shape_dynamic = false;
    return true;
}

[[nodiscard]] ETensorDType schema_slot_dtype(const BufferPlan& plan, const BlockSchemaSlotSummary& slot) {
    if (!slot.dtype.empty()) {
        return dtype_from_str(slot.dtype);
    }
    return slot.kind == "activation_grad" ? plan.grad_dtype : plan.act_dtype;
}

[[nodiscard]] bool is_host_stream_resident(const BlockSchemaSlotSummary& slot) {
    return slot.residency == "cpu_pinned_stream" || slot.residency == "cpu_pageable" ||
           slot.residency == "nvme_offload";
}

[[nodiscard]] bool is_persistent_activation_lifetime(const BlockSchemaSlotSummary& slot) {
    return slot.lifetime == "model" || slot.lifetime == "persistent";
}

void assign_schema_allocation_decision(const BufferPlan& plan,
                                       const BlockSchemaLayerSummary& layer,
                                       BlockSchemaSlotSummary& slot) {
    if (!slot.shape_resolved) {
        slot.allocation_lifetime = "unresolved";
        slot.allocation_residency = slot.residency;
        slot.allocation_bytes = 0;
        slot.allocation_local_bytes = 0;
        slot.allocation_authoritative = false;
        return;
    }

    slot.allocation_residency = slot.residency.empty() ? "gpu" : slot.residency;
    slot.allocation_bytes = slot.resolved_bytes;
    slot.allocation_local_bytes = slot.resolved_local_bytes > 0 ? slot.resolved_local_bytes : slot.resolved_bytes;
    slot.allocation_authoritative = true;

    if (slot.kind == "param") {
        slot.allocation_lifetime = slot.distribution_kind == "expert_parallel" && plan.EPSize > 1
                                       ? "persistent_param_local"
                                       : "persistent_param";
        return;
    }
    if (slot.save_for_backward) {
        slot.allocation_lifetime = "save_for_backward";
    } else if (is_persistent_activation_lifetime(slot)) {
        slot.allocation_lifetime = "persistent_activation";
    } else {
        slot.allocation_lifetime = "frame";
    }

    (void)layer;
}

}  // namespace

std::vector<BlockSchemaPlanRecord> collect_block_schema_plan_records(const Graph& graph) {
    std::vector<BlockSchemaPlanRecord> records;
    const auto meta_it = graph.metadata.find("block_schemas");
    if (meta_it == graph.metadata.end()) return records;

    const AttrList* raw_records = attr_list(meta_it->second);
    if (!raw_records) return records;

    records.reserve(raw_records->size());
    for (const AttrValue& raw_record : *raw_records) {
        const AttrMap* record = attr_map(raw_record);
        if (!record) continue;

        BlockSchemaPlanRecord out;
        out.layer = attr_int(*record, "layer");
        out.block_index = attr_int(*record, "block_index");
        out.block_type = attr_string(*record, "block_type");
        out.blocks_param = attr_string(*record, "blocks_param");
        out.block_name = attr_string(*record, "block_name");

        const AttrValue* schema_value = find_attr(*record, "schema");
        const AttrMap* schema = schema_value ? attr_map(*schema_value) : nullptr;
        if (schema) {
            const AttrValue* routing_value = find_attr(*schema, "routing");
            if (const AttrMap* routing = routing_value ? attr_map(*routing_value) : nullptr) {
                out.routing_kind = attr_string(*routing, "kind");
                out.routing_topk = attr_int(*routing, "topk");
                out.routing_topk_param = attr_string(*routing, "topk");
                out.routing_norm_topk_prob = attr_bool(*routing, "norm_topk_prob");
                out.routing_norm_topk_prob_param = attr_string(*routing, "norm_topk_prob");
                out.routing_scoring_bias = attr_bool(*routing, "scoring_bias");
                out.routing_shared_experts = attr_int(*routing, "shared_experts");
                if (out.routing_shared_experts < 0) {
                    out.routing_shared_experts = 0;
                }
                out.routing_shared_experts_param = attr_string(*routing, "shared_experts");
                out.has_routing = !out.routing_kind.empty() && out.routing_kind != "none";
            }
            const AttrValue* ep_value = find_attr(*schema, "ep_topology");
            if (const AttrMap* ep = ep_value ? attr_map(*ep_value) : nullptr) {
                out.ep_size_param = attr_string(*ep, "ep_size_param");
                out.ep_weight_transfer_eligible = attr_bool(*ep, "weight_transfer_eligible");
                out.has_ep_topology = true;
            }

            const AttrValue* attrs_value = find_attr(*schema, "attrs");
            if (const AttrMap* attrs = attrs_value ? attr_map(*attrs_value) : nullptr) {
                out.block_family = attr_string(*attrs, "block_family");
                out.family_kind = family_kind_from_name(out.block_family);
            }

            const AttrValue* slots_value = find_attr(*schema, "slots");
            if (const AttrList* slots = slots_value ? attr_list(*slots_value) : nullptr) {
                out.slot_count = static_cast<int>(slots->size());
                for (const AttrValue& raw_slot : *slots) {
                    const AttrMap* slot = attr_map(raw_slot);
                    if (!slot) continue;
                    BlockSchemaSlotSummary slot_summary;
                    slot_summary.name = attr_string(*slot, "name");
                    const std::string kind = attr_string(*slot, "kind");
                    slot_summary.kind = kind;
                    slot_summary.dtype = attr_string(*slot, "dtype");
                    const std::string lifetime = attr_string(*slot, "lifetime");
                    slot_summary.lifetime = lifetime.empty() ? "layer" : lifetime;
                    slot_summary.grouped = attr_bool(*slot, "grouped");
                    slot_summary.save_for_backward = attr_bool(*slot, "save_for_backward");
                    if (const AttrValue* shape_value = find_attr(*slot, "shape")) {
                        if (const AttrList* shape = attr_list(*shape_value)) {
                            slot_summary.shape_rank = static_cast<int>(shape->size());
                            slot_summary.shape_dims.reserve(shape->size());
                            for (const AttrValue& dim : *shape) {
                                slot_summary.shape_dims.push_back(attr_scalar_to_string(dim));
                            }
                        }
                    }
                    if (kind == "param") {
                        ++out.param_slots;
                    } else {
                        ++out.activation_slots;
                    }
                    if (slot_summary.lifetime == "op") {
                        ++out.op_lifetime_slots;
                    } else if (slot_summary.lifetime == "block") {
                        ++out.block_lifetime_slots;
                    } else if (slot_summary.lifetime == "model") {
                        ++out.model_lifetime_slots;
                    } else if (slot_summary.lifetime == "persistent") {
                        ++out.persistent_lifetime_slots;
                    } else {
                        ++out.layer_lifetime_slots;
                    }
                    const std::string residency = attr_string(*slot, "residency");
                    slot_summary.residency = residency.empty() ? "gpu" : residency;
                    if (residency == "auto") {
                        ++out.auto_resident_slots;
                    } else if (residency == "cpu_pinned_stream") {
                        ++out.cpu_pinned_stream_slots;
                    } else if (residency == "cpu_pageable") {
                        ++out.cpu_pageable_slots;
                    } else if (residency == "nvme_offload") {
                        ++out.nvme_offload_slots;
                    } else {
                        ++out.gpu_resident_slots;
                    }
                    if (const AttrValue* dist_value = find_attr(*slot, "distribution")) {
                        if (const AttrMap* dist = attr_map(*dist_value)) {
                            const std::string dist_kind = attr_string(*dist, "kind");
                            slot_summary.distribution_kind = dist_kind.empty() ? "replicated" : dist_kind;
                            if (dist_kind == "expert_parallel") {
                                ++out.expert_parallel_slots;
                            } else if (dist_kind == "sharded_dim") {
                                ++out.sharded_dim_slots;
                            } else if (dist_kind == "router_replicated") {
                                ++out.router_replicated_slots;
                            } else {
                                ++out.replicated_slots;
                            }
                        } else {
                            slot_summary.distribution_kind = "replicated";
                            ++out.replicated_slots;
                        }
                    } else {
                        slot_summary.distribution_kind = "replicated";
                        ++out.replicated_slots;
                    }
                    if (const AttrValue* streaming_value = find_attr(*slot, "streaming_hint")) {
                        if (const AttrMap* streaming = attr_map(*streaming_value)) {
                            slot_summary.streaming_prefetch_distance = attr_int(*streaming, "prefetch_distance");
                            ++out.streaming_slots;
                        }
                    }
                    out.slots.push_back(std::move(slot_summary));
                }
            }
        }

        if (out.layer < 0 || out.block_type.empty()) continue;
        records.push_back(std::move(out));
    }

    return records;
}

BlockSchemaCoverageValidation validate_block_schema_plan_coverage(const std::vector<BlockSchemaPlanRecord>& records,
                                                                  int num_layers) {
    BlockSchemaCoverageValidation result;
    if (records.empty()) {
        return result;
    }
    if (num_layers < 0) {
        result.ok = false;
        result.message = "NumLayers is negative";
        return result;
    }
    if (records.size() != static_cast<std::size_t>(num_layers)) {
        result.ok = false;
        result.message = "block schema plan record count " + std::to_string(records.size()) + " != NumLayers " +
                         std::to_string(num_layers);
        return result;
    }

    std::vector<bool> seen(static_cast<std::size_t>(num_layers), false);
    for (const auto& record : records) {
        if (record.layer < 0 || record.layer >= num_layers) {
            result.ok = false;
            result.message = "block schema layer " + std::to_string(record.layer) + " outside [0, " +
                             std::to_string(num_layers) + ")";
            return result;
        }
        if (seen[static_cast<std::size_t>(record.layer)]) {
            result.ok = false;
            result.message = "duplicate block schema layer " + std::to_string(record.layer);
            return result;
        }
        seen[static_cast<std::size_t>(record.layer)] = true;
    }
    for (int layer = 0; layer < num_layers; ++layer) {
        if (!seen[static_cast<std::size_t>(layer)]) {
            result.ok = false;
            result.message = "missing block schema layer " + std::to_string(layer);
            return result;
        }
    }
    return result;
}

int resolve_mlp_up_factor(const PretrainedConfig& cfg) {
    if (auto* mc = dynamic_cast<const modules::ModelConfig*>(&cfg)) {
        return mc->mlp_up_factor();
    }
    return 2;  // Default for non-ModelConfig callers; legacy gated-MLP assumption.
}

bool is_hybrid_architecture(const PretrainedConfig& cfg) {
    if (auto* mc = dynamic_cast<const modules::ModelConfig*>(&cfg)) {
        return mc->architecture == modules::ArchitectureType::Hybrid;
    }
    return false;
}

BufferPlan BufferPlan::build(const PretrainedConfig& cfg,
                             const DslRuntimeConfig& runtime_config,
                             const RuntimeOptions& options,
                             const TensorSlotRegistry& slot_registry,
                             bool lora_only_mode,
                             long B,
                             long T,
                             ETensorDType act_dtype,
                             ETensorDType grad_dtype,
                             const std::vector<BlockSchemaPlanRecord>* schema_records) {
    BufferPlan p;

    // ---------------- Dimensions ----------------
    p.B = B;
    p.T = T;
    p.C = cfg.HiddenSize;
    p.Hq = cfg.NumQueryHeads;
    p.Hkv = cfg.NumKeyValHeads;
    const long head_size = cfg.head_size();
    p.AttnDim = p.Hq * head_size;
    p.QKV = head_size * (p.Hq + 2 * p.Hkv);
    p.M = cfg.IntermediateSize;
    p.MUp = static_cast<long>(resolve_mlp_up_factor(cfg)) * p.M;
    p.NumLayers = cfg.NumLayers;

    // Hybrid dims: max dims across all layers drive max-buffer sizing.
    p.per_layer_dims = runtime_config.per_layer_dims;
    if (!p.per_layer_dims.empty()) {
        for (const auto& pld : p.per_layer_dims) {
            p.QKV = std::max(p.QKV, pld.qkv_channels);
            p.AttnDim = std::max(p.AttnDim, pld.attn_dim);
            p.M = std::max(p.M, pld.intermediate);
            p.MUp = std::max(p.MUp, pld.mlp_up);
        }
    }

    p.NumExperts = runtime_config.num_experts;
    p.TopK = (runtime_config.num_experts_per_tok > 0) ? runtime_config.num_experts_per_tok : 1;
    p.EPSize = std::max(options.EPSize, 1);
    p.LinearConvK = runtime_config.linear_conv_kernel_dim;
    p.LinearKeyHeads = runtime_config.linear_num_key_heads;
    p.LinearValueHeads = runtime_config.linear_num_value_heads;
    p.LinearKeyDim = runtime_config.linear_key_head_dim;
    p.LinearValueDim = runtime_config.linear_value_head_dim;
    p.PerLayerInputDim = runtime_config.d_per_layer_input;
    p.MambaHeads = runtime_config.mamba_num_heads;
    p.MambaHeadDim = runtime_config.mamba_head_dim;
    p.MambaStateSize = runtime_config.ssm_state_size;
    p.MambaGroups = runtime_config.n_groups;
    p.MambaIntermediate = p.MambaHeads * p.MambaHeadDim;
    p.MambaConvDim = p.MambaIntermediate + 2 * p.MambaGroups * p.MambaStateSize;
    p.MambaProjSize = p.MambaIntermediate + p.MambaConvDim + p.MambaHeads;
    p.MoeM = (runtime_config.moe_intermediate_size > 0) ? runtime_config.moe_intermediate_size : cfg.IntermediateSize;
    p.MoeMUp = static_cast<long>(resolve_mlp_up_factor(cfg)) * p.MoeM;
    // A latent MoE's experts read / write their latent width (runtime_config.moe_expert_width, from the expert weight
    // shapes or the config's moe_latent_size); every other model's experts the hidden size.
    p.MoeIOWidth = (runtime_config.moe_expert_width > 0) ? runtime_config.moe_expert_width : p.C;
    p.MoeInGraph =
        !(runtime_config.moe_plan_from_graph && runtime_config.graph_moe_known && !runtime_config.graph_has_moe);
    p.MoePlanFromGraph = runtime_config.moe_plan_from_graph;
    p.use_qk_norm = runtime_config.use_qk_norm;

    p.act_dtype = act_dtype;
    p.grad_dtype = grad_dtype;

    // ---------------- Derived modes ----------------
    p.recompute_enabled = options.Recompute >= RecomputeLevel::Enabled;
    p.lora_only = lora_only_mode;
    p.is_hybrid = is_hybrid_architecture(cfg);
    p.has_dsl_layout = slot_registry.has_dsl_layout();

    // ---------------- Slot availability ----------------
    p.has_mlp_up_slot = p.has_dsl_layout && slot_registry.lookup(builtin_slot_name(TensorSlot::BlockMLPUp)).has_value();
    p.has_swiglu_slot =
        p.has_dsl_layout && slot_registry.lookup(builtin_slot_name(TensorSlot::BlockSwiGLU)).has_value();

    // ---------------- Schema-driven dual path ----------------
    p.schema_layers.resize(static_cast<std::size_t>(std::max(p.NumLayers, 0)));
    for (int layer = 0; layer < p.NumLayers; ++layer) {
        p.schema_layers[static_cast<std::size_t>(layer)].layer = layer;
    }
    if (schema_records) {
        p.schema_record_count = static_cast<int>(schema_records->size());
        for (const auto& record : *schema_records) {
            if (record.has_routing) {
                ++p.schema_routing_layers;
            }
            if (record.has_ep_topology) {
                ++p.schema_ep_layers;
            }
            switch (record.family_kind) {
                case BlockSchemaFamilyKind::Dense: ++p.schema_dense_layers; break;
                case BlockSchemaFamilyKind::MoE: ++p.schema_moe_layers; break;
                case BlockSchemaFamilyKind::Mamba: ++p.schema_mamba_layers; break;
                case BlockSchemaFamilyKind::LinearMixer: ++p.schema_linear_mixer_layers; break;
                case BlockSchemaFamilyKind::Unknown: break;
            }
            p.schema_slot_count += record.slot_count;
            p.schema_param_slots += record.param_slots;
            p.schema_activation_slots += record.activation_slots;
            p.schema_op_lifetime_slots += record.op_lifetime_slots;
            p.schema_layer_lifetime_slots += record.layer_lifetime_slots;
            p.schema_block_lifetime_slots += record.block_lifetime_slots;
            p.schema_model_lifetime_slots += record.model_lifetime_slots;
            p.schema_persistent_lifetime_slots += record.persistent_lifetime_slots;
            p.schema_replicated_slots += record.replicated_slots;
            p.schema_sharded_dim_slots += record.sharded_dim_slots;
            p.schema_router_replicated_slots += record.router_replicated_slots;
            p.schema_expert_parallel_slots += record.expert_parallel_slots;
            p.schema_streaming_slots += record.streaming_slots;
            p.schema_gpu_resident_slots += record.gpu_resident_slots;
            p.schema_auto_resident_slots += record.auto_resident_slots;
            p.schema_cpu_pinned_stream_slots += record.cpu_pinned_stream_slots;
            p.schema_cpu_pageable_slots += record.cpu_pageable_slots;
            p.schema_nvme_offload_slots += record.nvme_offload_slots;
            if (record.routing_scoring_bias) {
                ++p.schema_scoring_bias_routing_layers;
            }
            if (record.routing_shared_experts > 0 || !record.routing_shared_experts_param.empty()) {
                ++p.schema_shared_expert_routing_layers;
            }
            if (record.ep_weight_transfer_eligible) {
                ++p.schema_weight_transfer_layers;
            }
            if (record.layer >= 0 && record.layer < p.NumLayers) {
                auto& layer = p.schema_layers[static_cast<std::size_t>(record.layer)];
                layer.has_schema = true;
                layer.block_family = record.block_family;
                layer.family_kind = record.family_kind;
                layer.slot_count = record.slot_count;
                layer.param_slots = record.param_slots;
                layer.activation_slots = record.activation_slots;
                layer.op_lifetime_slots = record.op_lifetime_slots;
                layer.layer_lifetime_slots = record.layer_lifetime_slots;
                layer.block_lifetime_slots = record.block_lifetime_slots;
                layer.model_lifetime_slots = record.model_lifetime_slots;
                layer.persistent_lifetime_slots = record.persistent_lifetime_slots;
                layer.replicated_slots = record.replicated_slots;
                layer.sharded_dim_slots = record.sharded_dim_slots;
                layer.router_replicated_slots = record.router_replicated_slots;
                layer.expert_parallel_slots = record.expert_parallel_slots;
                layer.streaming_slots = record.streaming_slots;
                layer.gpu_resident_slots = record.gpu_resident_slots;
                layer.auto_resident_slots = record.auto_resident_slots;
                layer.cpu_pinned_stream_slots = record.cpu_pinned_stream_slots;
                layer.cpu_pageable_slots = record.cpu_pageable_slots;
                layer.nvme_offload_slots = record.nvme_offload_slots;
                layer.slots = record.slots;
                layer.routing_kind = record.routing_kind;
                layer.routing_topk = record.routing_topk;
                layer.routing_topk_param = record.routing_topk_param;
                layer.routing_norm_topk_prob = record.routing_norm_topk_prob;
                layer.routing_norm_topk_prob_param = record.routing_norm_topk_prob_param;
                layer.routing_scoring_bias = record.routing_scoring_bias;
                layer.routing_shared_experts = record.routing_shared_experts;
                layer.routing_shared_experts_param = record.routing_shared_experts_param;
                layer.ep_size_param = record.ep_size_param;
                layer.ep_weight_transfer_eligible = record.ep_weight_transfer_eligible;
                layer.has_routing = record.has_routing;
                layer.has_ep_topology = record.has_ep_topology;
            }
        }
    }
    for (auto& layer : p.schema_layers) {
        if (!layer.has_schema) {
            continue;
        }
        for (auto& slot : layer.slots) {
            const bool resolved = resolve_schema_slot_shape(p, layer, slot);
            if (slot.kind == "param") {
                if (slot.distribution_kind == "expert_parallel") {
                    ++layer.expert_parallel_param_slots;
                    ++p.schema_expert_parallel_param_slots;
                }
                if (resolved) {
                    slot.resolved_bytes =
                        slot.resolved_numel * static_cast<long>(get_dtype_size(schema_slot_dtype(p, slot)));
                    slot.resolved_local_bytes = (slot.distribution_kind == "expert_parallel" && p.EPSize > 1)
                                                    ? (slot.resolved_bytes / static_cast<long>(p.EPSize))
                                                    : slot.resolved_bytes;
                    assign_schema_allocation_decision(p, layer, slot);
                    ++layer.resolved_param_shape_slots;
                    ++p.schema_resolved_param_shape_slots;
                    layer.resolved_param_shape_bytes += slot.resolved_bytes;
                    p.schema_resolved_param_shape_bytes += slot.resolved_bytes;
                    layer.resolved_param_shape_local_bytes += slot.resolved_local_bytes;
                    p.schema_resolved_param_shape_local_bytes += slot.resolved_local_bytes;
                    if (slot.distribution_kind == "expert_parallel") {
                        p.schema_expert_parallel_param_shape_bytes += slot.resolved_bytes;
                        p.schema_expert_parallel_param_shape_local_bytes += slot.resolved_local_bytes;
                    }
                } else {
                    assign_schema_allocation_decision(p, layer, slot);
                    ++layer.unresolved_param_shape_slots;
                    ++p.schema_unresolved_param_shape_slots;
                }
                continue;
            }
            if (slot.save_for_backward) {
                ++layer.save_for_backward_activation_slots;
                ++p.schema_save_for_backward_activation_slots;
            } else {
                ++layer.frame_activation_slots;
                ++p.schema_frame_activation_slots;
            }
            if (resolved) {
                slot.resolved_bytes =
                    slot.resolved_numel * static_cast<long>(get_dtype_size(schema_slot_dtype(p, slot)));
                slot.resolved_local_bytes = slot.resolved_bytes;
                assign_schema_allocation_decision(p, layer, slot);
                ++layer.resolved_activation_shape_slots;
                ++p.schema_resolved_activation_shape_slots;
                layer.resolved_activation_shape_bytes += slot.resolved_bytes;
                p.schema_resolved_activation_shape_bytes += slot.resolved_bytes;
                if (slot.save_for_backward) {
                    layer.save_for_backward_activation_bytes += slot.resolved_bytes;
                    p.schema_save_for_backward_activation_bytes += slot.resolved_bytes;
                    layer.authoritative_save_for_backward_arena_bytes += slot.allocation_bytes;
                } else {
                    layer.frame_activation_bytes += slot.resolved_bytes;
                    p.schema_frame_activation_bytes += slot.resolved_bytes;
                    if (is_persistent_activation_lifetime(slot)) {
                        layer.authoritative_persistent_activation_bytes += slot.allocation_bytes;
                    } else {
                        layer.authoritative_frame_arena_bytes += slot.allocation_bytes;
                    }
                }
                if (is_host_stream_resident(slot)) {
                    layer.authoritative_host_stream_activation_bytes += slot.allocation_bytes;
                }
            } else {
                assign_schema_allocation_decision(p, layer, slot);
                if (slot.shape_dynamic) {
                    ++layer.dynamic_activation_shape_slots;
                    ++p.schema_dynamic_activation_shape_slots;
                }
                ++layer.unresolved_activation_shape_slots;
                ++p.schema_unresolved_activation_shape_slots;
            }
        }
    }
    if (p.has_dsl_layout) {
        for (auto& layer : p.schema_layers) {
            if (!layer.has_schema) {
                continue;
            }
            for (const auto& slot : layer.slots) {
                if (slot.kind == "param" || slot.name.empty()) {
                    continue;
                }
                const auto registry_entry = slot_registry.lookup(slot.name);
                if (registry_entry.has_value()) {
                    ++layer.registry_registered_activation_slots;
                    ++p.schema_registry_registered_activation_slots;
                    if (slot.save_for_backward) {
                        if (registry_entry->save_for_backward) {
                            ++layer.registry_save_for_backward_activation_slots;
                            ++p.schema_registry_save_for_backward_activation_slots;
                        } else {
                            ++layer.registry_save_for_backward_mismatch_slots;
                            ++p.schema_registry_save_for_backward_mismatch_slots;
                        }
                    }
                } else {
                    ++layer.registry_missing_activation_slots;
                    ++p.schema_registry_missing_activation_slots;
                }
            }
        }
    }
    for (const auto& layer : p.schema_layers) {
        if (!layer.has_schema) {
            continue;
        }
        p.schema_max_layer_activation_shape_bytes =
            std::max(p.schema_max_layer_activation_shape_bytes, layer.resolved_activation_shape_bytes);
        p.schema_authoritative_frame_arena_bytes =
            std::max(p.schema_authoritative_frame_arena_bytes, layer.authoritative_frame_arena_bytes);
        p.schema_authoritative_save_for_backward_arena_bytes += layer.authoritative_save_for_backward_arena_bytes;
        p.schema_authoritative_persistent_activation_bytes += layer.authoritative_persistent_activation_bytes;
        p.schema_authoritative_host_stream_activation_bytes += layer.authoritative_host_stream_activation_bytes;
    }
    p.schema_allocation_unresolved_slots =
        p.schema_unresolved_activation_shape_slots + p.schema_unresolved_param_shape_slots;
    p.schema_authoritative_total_activation_arena_bytes = p.schema_authoritative_frame_arena_bytes +
                                                          p.schema_authoritative_save_for_backward_arena_bytes +
                                                          p.schema_authoritative_persistent_activation_bytes;
    p.schema_allocation_authoritative_layers = static_cast<int>(
        std::count_if(p.schema_layers.begin(), p.schema_layers.end(), [](const BlockSchemaLayerSummary& layer) {
            return layer.has_schema && layer.unresolved_activation_shape_slots == 0 &&
                   layer.unresolved_param_shape_slots == 0 && layer.registry_missing_activation_slots == 0 &&
                   layer.registry_save_for_backward_mismatch_slots == 0;
        }));
    p.schema_allocation_authoritative =
        p.schema_record_count == p.NumLayers && p.NumLayers > 0 &&
        p.schema_allocation_authoritative_layers == p.NumLayers && p.schema_allocation_unresolved_slots == 0 &&
        p.schema_registry_missing_activation_slots == 0 && p.schema_registry_save_for_backward_mismatch_slots == 0;
    if (p.schema_record_count == p.NumLayers && p.NumLayers > 0 && p.schema_max_layer_activation_shape_bytes > 0) {
        p.schema_baseline_max_activation_shape_bytes =
            p.schema_max_layer_activation_shape_bytes * static_cast<long>(p.NumLayers);
        p.schema_activation_shape_savings_bytes =
            std::max(0L, p.schema_baseline_max_activation_shape_bytes - p.schema_resolved_activation_shape_bytes);
    }
    p.schema_expert_parallel_param_shape_savings_bytes =
        std::max(0L, p.schema_expert_parallel_param_shape_bytes - p.schema_expert_parallel_param_shape_local_bytes);

    // ---------------- FFN temps on stack ----------------
    // Only safe when both mlp_up and swiglu are recomputable — otherwise the
    // backward pass can't reconstruct them and we'd have to fall back to
    // persistent saves (severe memory pressure).
    p.can_recompute_ffn_temps = slot_registry.will_recompute(builtin_slot_name(TensorSlot::BlockMLPUp), p.lora_only) &&
                                slot_registry.will_recompute(builtin_slot_name(TensorSlot::BlockSwiGLU), p.lora_only);
    p.ffn_temps_on_stack = p.recompute_enabled && p.lora_only && p.can_recompute_ffn_temps;

    // ---------------- qkv_rope ----------------
    // Separate per-layer qkv_rope whenever recompute is on and QK-norm
    // is used.
    p.need_separate_qkv_rope = p.recompute_enabled && p.use_qk_norm;

    // ---------------- Stack-resident backward temps ----------------
    p.large_bwd_temps_on_stack = p.recompute_enabled;

    return p;
}

const BlockSchemaLayerSummary* BufferPlan::schema_layer(int i) const {
    if (i < 0 || i >= static_cast<int>(schema_layers.size())) {
        return nullptr;
    }
    const auto& layer = schema_layers[static_cast<std::size_t>(i)];
    return layer.has_schema ? &layer : nullptr;
}

const BlockSchemaSlotSummary* BufferPlan::schema_slot(int i, std::string_view name) const {
    const BlockSchemaLayerSummary* layer = schema_layer(i);
    if (!layer) {
        return nullptr;
    }
    for (const auto& slot : layer->slots) {
        if (slot.name == name) {
            return &slot;
        }
    }
    return nullptr;
}

std::vector<std::string>
BufferPlan::schema_activation_slots_missing_from_registry(const TensorSlotRegistry& slot_registry) const {
    std::vector<std::string> missing;
    if (!slot_registry.has_dsl_layout()) {
        return missing;
    }
    for (const auto& layer : schema_layers) {
        if (!layer.has_schema) {
            continue;
        }
        for (const auto& slot : layer.slots) {
            if (slot.kind == "param" || slot.name.empty()) {
                continue;
            }
            if (!slot_registry.lookup(slot.name).has_value()) {
                missing.push_back("layer" + std::to_string(layer.layer) + "." + slot.name);
            }
        }
    }
    return missing;
}

std::vector<std::string>
BufferPlan::schema_save_for_backward_slots_not_saved_in_registry(const TensorSlotRegistry& slot_registry) const {
    std::vector<std::string> mismatched;
    if (!slot_registry.has_dsl_layout()) {
        return mismatched;
    }
    for (const auto& layer : schema_layers) {
        if (!layer.has_schema) {
            continue;
        }
        for (const auto& slot : layer.slots) {
            if (slot.kind == "param" || slot.name.empty() || !slot.save_for_backward) {
                continue;
            }
            const auto registry_entry = slot_registry.lookup(slot.name);
            if (registry_entry.has_value() && !registry_entry->save_for_backward) {
                mismatched.push_back("layer" + std::to_string(layer.layer) + "." + slot.name);
            }
        }
    }
    return mismatched;
}

// ============================================================================
// Stack sizing
// ============================================================================

namespace {

[[nodiscard]] long bytes_of(long count, ETensorDType dtype) {
    return count * static_cast<long>(get_dtype_size(dtype));
}

[[nodiscard]] long tensor_stack_bytes(ETensorDType dtype, const std::vector<long>& shape) {
    if (shape.empty()) return 0;
    long total = static_cast<long>(get_dtype_size(dtype));
    for (long d : shape) {
        total *= d;
    }
    return align_stack_bytes(total);
}

}  // namespace

long BufferPlan::plan_stack_peak_bytes(long mlp_tokens) const {
    // Each block below mirrors a simulation in `allocate_simplified_*` —
    // same allocations, same order, same dtypes. Peak is the max across
    // blocks since each block fully releases before the next runs (the sim
    // `free()`s in reverse at the end of each block).

    // The early estimate may use a tile width. After compilation the graph
    // walk accounts for actual tile groups, or full ops if detection declined.
    const long mlp_rows = mlp_tokens > 0 ? std::min(B * T, mlp_tokens) : B * T;
    // Forward FFN temps: mlp_up + swiglu (both live simultaneously).
    long ffn_peak = 0;
    if (ffn_temps_on_stack) {
        ffn_peak += align_stack_bytes(bytes_of(mlp_rows * MUp, act_dtype));  // mlp_up
        ffn_peak += align_stack_bytes(bytes_of(mlp_rows * M, act_dtype));    // swiglu
    }

    // Backward temps: d_qkv, d_mlp_up, d_swiglu, d_up (all live simultaneously).
    // d_up is gated on has_mlp_up_slot (matches the gradient-slot allowlist).
    long bwd_peak = 0;
    if (large_bwd_temps_on_stack) {
        bwd_peak += align_stack_bytes(bytes_of(B * T * QKV, grad_dtype));  // d_qkv
        if (has_mlp_up_slot) {
            bwd_peak += align_stack_bytes(bytes_of(mlp_rows * MUp, grad_dtype));  // d_mlp_up
        }
        if (has_swiglu_slot) {
            bwd_peak += align_stack_bytes(bytes_of(mlp_rows * M, grad_dtype));  // d_swiglu
        }
        if (has_mlp_up_slot) {
            bwd_peak += align_stack_bytes(bytes_of(mlp_rows * MUp, grad_dtype));  // d_up
        }
    }

    // Scratch sim in allocate_scratch_buffers: just d_qkv, already covered
    // by bwd_peak's first term since large_bwd_temps_on_stack == recompute_enabled.

    return std::max(ffn_peak, bwd_peak);
}

// ----------------------------------------------------------------------------
// Graph-level peak: op-internal + stack-resident outputs in compiled backward
// ----------------------------------------------------------------------------

long graph_backward_stack_peak(const CompiledGraph* bwd_graph,
                               const BufferPlan& plan,
                               const std::function<bool(const std::string&)>& is_trainable) {
    if (bwd_graph == nullptr || bwd_graph->ops.empty()) {
        return 0;
    }

    const bool bwd_on_stack = plan.large_bwd_temps_on_stack;
    const bool ffn_on_stack = plan.ffn_temps_on_stack;

    long peak = 0;
    long current = 0;

    // SUROGATE_DEBUG_STACK_WALK=1: print the peak layer's contributions (op, stack outputs, op-internal bound), to
    // compare with the stack's high-water allocation list (DeviceMemoryStack::get_allocation_stats).
    static const bool walk_trace = [] {
        const char* env = std::getenv("SUROGATE_DEBUG_STACK_WALK");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    struct Contribution {
        std::size_t op = 0;
        const char* kind = "";
        long outputs = 0;
        long bound = 0;
    };
    std::vector<Contribution> layer_contrib, peak_contrib;

    // Tiled groups restore their scratch after each tile. Logical full-size
    // intermediates and the ordinary dispatchers' bounds do not apply to them.
    std::unordered_map<std::size_t, const MlpTileGroup*> tile_starts;
    for (const auto& group : bwd_graph->mlp_tile_groups)
        tile_starts[group.start_op_idx] = &group;

    // A frozen param's gradient is never materialized (see the header). The ref names it d_<param>.
    auto frozen_param_grad = [&](const TensorRef& ref) {
        if (!is_trainable || ref.tensor_id < 0 ||
            static_cast<std::size_t>(ref.tensor_id) >= bwd_graph->tensor_meta.size() ||
            bwd_graph->tensor_meta[static_cast<std::size_t>(ref.tensor_id)].kind != TensorKind::ParamGrad) {
            return false;
        }
        const std::string_view n(ref.name);
        return n.size() > 2 && n.substr(0, 2) == "d_" && !is_trainable(std::string(n.substr(2)));
    };
    // A byte count no op could allocate means the output's shape was never resolved (one 16k plan walked to
    // 8.8e12 MiB); it is left out of the walk, and the outer margins still apply.
    constexpr long kSaneOutputBytes = 1L << 40;
    bool warned_insane = false;

    auto count_outputs = [&](const CompiledOp& op) {
        // (1) Graph-level outputs that land on the stack.
        for (const auto& ref : op.outputs) {
            if (bwd_graph->mlp_tile_internal_tids.count(ref.tensor_id)) continue;
            if (ref.shape.empty()) continue;
            if (frozen_param_grad(ref)) continue;
            bool on_stack = false;
            switch (ref.slot) {
                case TensorSlot::Mapped: on_stack = true; break;
                case TensorSlot::BlockDQKV:
                case TensorSlot::BlockDMLPUp:
                case TensorSlot::BlockDSwiGLU: on_stack = bwd_on_stack; break;
                case TensorSlot::BlockMLPUp:
                case TensorSlot::BlockSwiGLU: on_stack = ffn_on_stack; break;
                default: break;
            }
            if (on_stack) {
                const long bytes = tensor_stack_bytes(ref.dtype, ref.shape);
                if (bytes < 0 || bytes > kSaneOutputBytes) {
                    if (!warned_insane) {
                        std::fprintf(stderr, "[stack plan] ignoring output '%s' of %ld bytes (unresolved shape)\n",
                                     ref.name.c_str(), bytes);
                        warned_insane = true;
                    }
                    continue;
                }
                current += bytes;
            }
        }
    };

    for (std::size_t i = 0; i < bwd_graph->ops.size(); ++i) {
        const auto& op = bwd_graph->ops[i];
        if (const auto it = tile_starts.find(i); it != tile_starts.end()) {
            const auto& group = *it->second;
            bool clamped = false;
            for (std::size_t j = i; j <= group.end_op_idx; ++j) {
                count_outputs(bwd_graph->ops[j]);
                clamped |= bwd_graph->ops[j].type == CompiledOpType::ClampBackward;
            }
            const long rows = std::min(plan.B * plan.T * (group.grouped_experts ? plan.TopK : 1), plan.C);
            const long width = group.grouped_experts ? plan.MoeM
                               : group.shared_expert ? bwd_graph->ops[i].inputs[2].shape.back()
                                                     : plan.M;
            const long up = tensor_stack_bytes(plan.act_dtype, {rows, 2 * width});
            const long act = tensor_stack_bytes(plan.act_dtype, {rows, width});
            // up, d_up, activation, d_activation; GLM additionally keeps the
            // clamped projection and FP32 clamp gradient until tile restore.
            long scratch = 2 * up + 2 * act;
            if (clamped) scratch += up + tensor_stack_bytes(ETensorDType::FP32, {rows, 2 * width});
            if (group.grouped_experts || group.shared_expert)
                scratch += 4 * up + tensor_stack_bytes(plan.act_dtype, {rows, 4 * plan.C});
            peak = std::max(peak, current + scratch);
            i = group.end_op_idx;
            if (bwd_graph->ops[i].layer_end >= 0) current = 0;
            continue;
        }
        const long before_outputs = current;
        count_outputs(op);
        const long op_outputs = current - before_outputs;
        long op_bound = 0;

        // (2) Op-internal temps allocated by dispatch functions — workspaces,
        //     recompute scratch, fused-kernel temps — that are NOT visible
        //     as graph-output TensorRefs. Ops opt in by registering a
        //     `StackBoundFn` alongside their dispatch (see op_registry.h's
        //     `REGISTER_STACK_BOUND`). Ops without a bound contribute 0; the
        //     outer safety margin in `required_stack_bytes` covers them.
        const auto* desc = OpRegistry::instance().find(op.type);
        if (desc && desc->stack_bound_fn) {
            op_bound = desc->stack_bound_fn(op, plan);
            current += op_bound;
        }
        if (walk_trace) {
            layer_contrib.push_back({i, desc ? desc->name.c_str() : "?", op_outputs, op_bound});
            if (current > peak) peak_contrib = layer_contrib;
        }

        peak = std::max(peak, current);

        // At layer_end the runtime restores the stack to initial_checkpoint;
        // op-internal temps within a layer are freed by then.
        if (op.layer_end >= 0) {
            current = 0;
            layer_contrib.clear();
        }
    }

    if (walk_trace && !peak_contrib.empty()) {
        auto sorted = peak_contrib;
        std::sort(sorted.begin(), sorted.end(), [](const Contribution& a, const Contribution& b) {
            return a.outputs + a.bound > b.outputs + b.bound;
        });
        constexpr double MiB = 1024.0 * 1024.0;
        std::fprintf(stderr, "[stack-walk] peak %.0f MiB over %zu ops of its layer; largest:\n", peak / MiB,
                     peak_contrib.size());
        for (std::size_t k = 0; k < std::min<std::size_t>(sorted.size(), 20); ++k) {
            std::fprintf(stderr, "[stack-walk]   op %zu %s: outputs %.0f MiB, internal bound %.0f MiB\n", sorted[k].op,
                         sorted[k].kind, sorted[k].outputs / MiB, sorted[k].bound / MiB);
        }
    }
    return peak;
}

// ----------------------------------------------------------------------------
// Unified stack-size estimator
// ----------------------------------------------------------------------------

namespace {

/// Qwen3.5 hybrid blocks (Mamba + Attention + MLP) under LoRA hit a backward
/// peak around SwiGLU + LoRA hooks that is not captured by either the plan
/// or the graph walk. Gate the extra slacks with this predicate.
[[nodiscard]] bool is_qwen3_5_lora(const BufferPlan& plan, const PretrainedConfig& cfg) {
    if (!plan.lora_only || !plan.is_hybrid) return false;
    return cfg.Architecture == PretrainedConfig::QWEN3;
}

/// Extra bytes to add to the heuristic when `is_qwen3_5_lora` holds,
/// accounting for the unmodeled SwiGLU-backward + LoRA-hook transient peak.
[[nodiscard]] long qwen3_5_lora_heuristic_slack(const BufferPlan& plan, const RuntimeOptions& options) {
    const long dtype_bytes = static_cast<long>(get_dtype_size(plan.act_dtype));
    const long rows = options.LongContext ? std::min(plan.B * plan.T, plan.C) : plan.B * plan.T;
    const long swiglu_peak = rows * plan.MUp * dtype_bytes;
    long slack = std::max(128L * 1024 * 1024, swiglu_peak + 64L * 1024 * 1024);
    if (options.UseCudaGraphs) {
        // CUDA graph capture retains additional transient tensors during
        // replay (mamba_gated_rmsnorm / swiglu backward).
        slack += 512L * 1024 * 1024;
    }
    return slack;
}

/// Minimum stack floor for Qwen3.5 hybrid LoRA — higher with CUDA graphs
/// because capture pins more state. Returns 0 when the predicate doesn't hold.
[[nodiscard]] long
qwen3_5_lora_floor(const BufferPlan& plan, const PretrainedConfig& cfg, const RuntimeOptions& options) {
    if (!is_qwen3_5_lora(plan, cfg)) return 0;
    return options.UseCudaGraphs ? (1536L * 1024 * 1024) : (1024L * 1024 * 1024);
}

/// MoE backward temps are op-internal (`gpt_oss_moe_act_backward` allocates
/// in intermediate dim, not hidden dim) and not yet modeled in
/// `graph_backward_stack_peak`. This reproduces the legacy slack.
[[nodiscard]] long moe_op_internal_estimate(const BufferPlan& plan, bool tiled) {
    if (!plan.has_moe()) return 0;
    // Matches `moe_extra` in the pre-refactor heuristic, but in plan units.
    // With expert parallelism only the local expert shard can appear in any
    // op-internal temp — sizing this at the global count adds GBs of phantom
    // stack for large-expert models (Laguna-S: 4.8 GB at E=256, ep=8).
    constexpr long kBytesBF16 = 2;
    const long local_experts = std::max(1L, plan.NumExperts / static_cast<long>(std::max(plan.EPSize, 1)));
    // The experts' in / out width: C, or a latent MoE's latent width (MoeIOWidth).
    const long io_width = plan.MoeIOWidth > 0 ? plan.MoeIOWidth : plan.C;
    // NemoChonk LoRA (MoePlanFromGraph + lora_only): the frozen NVFP4 experts dequantise into the weight manager's
    // buffers, not the stack, and have no weight gradient; 512 experts x 4096 x 768 would reserve 6.4 GB of stack for
    // nothing. Every other model keeps the estimate as it was.
    const bool experts_off_stack = plan.MoePlanFromGraph && plan.lora_only;
    const long expert_gate_up = experts_off_stack ? 0L : local_experts * plan.MoeMUp * io_width * kBytesBF16;
    const long expert_down = experts_off_stack ? 0L : local_experts * plan.MoeM * io_width * kBytesBF16;
    const long permuted_tokens = 2L * plan.B * plan.T * plan.TopK * io_width * kBytesBF16;
    const long expert_rows = tiled ? std::min(plan.B * plan.T * plan.TopK, plan.C) : plan.B * plan.T * plan.TopK;
    const long moe_bwd_act = (tiled ? 8L : 2L) * expert_rows * plan.MoeMUp * kBytesBF16;
    return expert_gate_up + expert_down + permuted_tokens + moe_bwd_act;
}

/// Extra BF16 slack for ops whose backward peak is not yet modeled.
/// MLP scratch follows the tile width; attention and residual scratch remain full-size.
[[nodiscard]] long unmodeled_bwd_tmp(const BufferPlan& plan, long mlp_tokens) {
    const long BT = plan.B * plan.T;
    const long dtype_bytes = static_cast<long>(get_dtype_size(plan.act_dtype));
    return std::max({BT * plan.C, BT * plan.QKV, mlp_tokens * plan.MUp}) * dtype_bytes;
}

[[nodiscard]] bool schema_allocation_can_tighten_stack(const BufferPlan& plan) {
    // MoE still has large op-internal temps that are not fully represented by
    // stack-bound descriptors, so keep the legacy MoE slack until those are
    // modeled. Non-MoE authoritative schemas can use the compiled graph pass
    // as the safety net and avoid the old plan_peak * 2 upfront estimate.
    return plan.schema_allocation_authoritative && !plan.has_moe() &&
           plan.schema_authoritative_total_activation_arena_bytes > 0;
}

}  // namespace

// Heuristic sizing from the plan-level peak alone. The 2x multiplier
// compensates for the fact that plan-level coverage is ~55% of actual
// runtime peak — remaining gap is filled by `moe_extra`, `extra_tmp`,
// `safety_bytes`, and the various architecture-specific slacks below.
// (CPU training uses 1x because the stack resets every layer boundary.)
static long heuristic_required_bytes(const BufferPlan& plan,
                                     const PretrainedConfig& cfg,
                                     const RuntimeOptions& options,
                                     long moe_stack_slack) {
    const long mlp_tokens = options.LongContext ? std::min(plan.B * plan.T, plan.C) : plan.B * plan.T;
    const long plan_peak = plan.plan_stack_peak_bytes(mlp_tokens);
    const bool schema_tight_stack = schema_allocation_can_tighten_stack(plan);
    const long base_multiplier = (options.CpuTraining || schema_tight_stack) ? 1L : 2L;
    const bool tiled_experts = options.LongContext && cfg.ModelTypeName == "glm5_next" && options.EPSize == 1 &&
                               !options.CpuTraining && options.ModelType == ETensorDType::BF16;
    const long moe_extra = moe_op_internal_estimate(plan, tiled_experts);
    const long safety_floor = schema_tight_stack ? (32L * 1024 * 1024)
                              : plan.lora_only   ? (32L * 1024 * 1024)
                                                 : (64L * 1024 * 1024);
    const long safety_bytes = std::max(safety_floor, plan_peak / 8);
    const long extra_tmp = unmodeled_bwd_tmp(plan, mlp_tokens);

    long required = std::max(1024L * 1024, plan_peak * base_multiplier + moe_extra + safety_bytes + extra_tmp);

    const long slack_bytes = schema_tight_stack    ? (options.CpuTraining ? (64L * 1024 * 1024)
                                                      : plan.lora_only    ? (128L * 1024 * 1024)
                                                                          : (256L * 1024 * 1024))
                             : options.CpuTraining ? (128L * 1024 * 1024)
                             : plan.lora_only      ? (256L * 1024 * 1024)
                                                   : (512L * 1024 * 1024);
    required += slack_bytes;

    if (is_qwen3_5_lora(plan, cfg)) {
        required += qwen3_5_lora_heuristic_slack(plan, options);
    }

    required += moe_stack_slack;

    if (options.UseCudaGraphs) {
        const long graph_extra_slack = plan.lora_only ? (512L * 1024 * 1024) : (1024L * 1024 * 1024);
        required += graph_extra_slack;
    }
    return required;
}

// Graph-walk peak plus a graph-specific safety factor. Used only when the
// compiled backward graph is available — the graph walk accounts for op-
// internal temps (flash attention, Mamba scan, ChunkGatedDeltaRule, ...)
// that the plan-only estimate misses, so a much tighter safety margin
// suffices than the 2x multiplier in the heuristic path.
static long graph_required_bytes(long graph_peak, const RuntimeOptions& options) {
    if (graph_peak <= 0) return 0;
    const long safety = options.CpuTraining ? std::max(64L * 1024 * 1024, graph_peak / 8)
                                            : std::max(128L * 1024 * 1024, graph_peak / 3);
    return graph_peak + safety;
}

// Absolute minimum floors — LoRA 512 MiB, full fine-tune 3 GiB (CPU training
// 512 MiB). CUDA graphs bump these up since capture retains more transient
// state. The `SUROGATE_MIN_STACK_MB` env var, when set, replaces the
// computed floor entirely.
static long min_stack_floor(const BufferPlan& plan, const PretrainedConfig& cfg, const RuntimeOptions& options) {
    long floor = options.CpuTraining ? (512L * 1024 * 1024)
                 : plan.lora_only    ? (512L * 1024 * 1024)
                                     : (3L * 1024 * 1024 * 1024);
    if (options.UseCudaGraphs) {
        floor = std::max(floor, plan.lora_only ? (1024L * 1024 * 1024) : (4L * 1024 * 1024 * 1024));
    }
    floor = std::max(floor, qwen3_5_lora_floor(plan, cfg, options));
    // GLM's FLA/DSA dispatchers publish shape-dependent stack bounds. Keep
    // the heuristic and graph estimates, without the unrelated 3–4 GiB floor.
    if (cfg.ModelTypeName == "glm5_next") floor = 256L * 1024 * 1024;
    if (const char* env = std::getenv("SUROGATE_MIN_STACK_MB")) {
        const long mb = std::max(64L, std::atol(env));
        floor = mb * 1024 * 1024;
    }
    return floor;
}

long required_stack_bytes(const BufferPlan& plan,
                          const CompiledGraph* bwd_graph,
                          const PretrainedConfig& cfg,
                          const RuntimeOptions& options,
                          const std::function<bool(const std::string&)>& is_trainable) {
    // Global MoE slack (applied to both heuristic path and floor). Env-
    // override kept for operator control when a model spikes beyond the
    // built-in 2 GiB allowance.
    long moe_stack_slack = plan.has_moe() && cfg.ModelTypeName != "glm5_next" ? (2048L * 1024 * 1024) : 0L;
    if (const char* env = std::getenv("SUROGATE_STACK_SLACK_MB")) {
        const long mb = std::max(0L, std::atol(env));
        moe_stack_slack = std::max(moe_stack_slack, mb * 1024 * 1024);
    }

    const long heuristic = heuristic_required_bytes(plan, cfg, options, moe_stack_slack);
    const long graph_peak = graph_backward_stack_peak(bwd_graph, plan, is_trainable);
    const long graph_based = graph_required_bytes(graph_peak, options);
    const long floor = min_stack_floor(plan, cfg, options) + moe_stack_slack;

    return std::max({heuristic, graph_based, floor});
}

}  // namespace dsl
