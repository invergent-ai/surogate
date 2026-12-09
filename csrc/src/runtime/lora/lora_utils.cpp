// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//

#include "lora_utils.h"
#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>
#include "utilities/dtype.h"

namespace modules {

std::size_t lora_num_parameters(const ModelConfig& model_config, const ModularLoRAConfig& lora_config) {
    if (!lora_config.enabled()) return 0;

    const std::size_t r = static_cast<std::size_t>(lora_config.rank);
    const std::size_t C = static_cast<std::size_t>(model_config.HiddenSize);
    const std::size_t D = static_cast<std::size_t>(model_config.IntermediateSize);
    const std::size_t Hq = static_cast<std::size_t>(model_config.NumQueryHeads);
    const std::size_t Hkv = static_cast<std::size_t>(model_config.NumKeyValHeads);
    const std::size_t Hs = static_cast<std::size_t>(model_config.head_size());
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
    const bool is_qwen3_5 =
        contains_ci(model_config.ModelTypeName, "qwen3_5") || contains_ci(model_config.ModelTypeName, "qwen3.5") ||
        contains_ci(model_config.ArchitectureName, "qwen3_5") || contains_ci(model_config.ArchitectureName, "qwen3.5");

    const std::size_t q_out = Hq * Hs;
    const std::size_t kv_out = Hkv * Hs;
    const std::size_t q_lora_out = lora_config.fused_qkv ? q_out + 2 * kv_out : (is_qwen3_5 ? 2 * q_out : q_out);
    const bool use_shared_expert = model_config.moe_config.has_value() && model_config.moe_config->use_shared_expert &&
                                   lora_config.shared_expert;
    const std::size_t shared_D =
        use_shared_expert && model_config.moe_config->shared_expert_size > 0
            ? static_cast<std::size_t>(model_config.moe_config->shared_expert_size)
            : static_cast<std::size_t>(model_config.MoeIntermediateSize > 0 ? model_config.MoeIntermediateSize
                                                                            : model_config.IntermediateSize);

    std::size_t per_layer = 0;
    if (lora_config.applies_to_q()) per_layer += r * C + q_lora_out * r;
    if (lora_config.applies_to_k()) per_layer += r * C + kv_out * r;
    if (lora_config.applies_to_v()) per_layer += r * C + kv_out * r;
    if (lora_config.applies_to_o()) per_layer += r * q_out + C * r;
    if (lora_config.applies_to_gate()) per_layer += r * C + D * r;
    if (lora_config.applies_to_gate_up()) per_layer += r * C + (2 * D) * r;
    if (lora_config.applies_to_up()) per_layer += r * C + D * r;
    if (lora_config.applies_to_down()) per_layer += r * D + C * r;

    if (use_shared_expert) {
        if (lora_config.applies_to_gate()) per_layer += r * C + shared_D * r;
        if (lora_config.applies_to_up()) per_layer += r * C + shared_D * r;
        if (lora_config.applies_to_down()) per_layer += r * shared_D + C * r;
    }

    return per_layer * static_cast<std::size_t>(model_config.NumLayers);
}

std::size_t lora_bytes(const ModelConfig& model_config, const ModularLoRAConfig& lora_config) {
    return lora_num_parameters(model_config, lora_config) * get_dtype_size(lora_config.dtype);
}

}  // namespace modules
