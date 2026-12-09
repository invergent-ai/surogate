// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//

#ifndef SUROGATE_SRC_MODULES_LORA_LORA_CONFIG_H
#define SUROGATE_SRC_MODULES_LORA_LORA_CONFIG_H

#include <algorithm>
#include <cmath>
#include <set>
#include <string>

#include "config/lora_adapter_config.h"
#include "utilities/dtype.h"

namespace modules {

/**
 * @brief Target modules for LoRA adaptation
 */
enum class LoRATarget {
    Q_PROJ,        ///< Query projection
    K_PROJ,        ///< Key projection
    V_PROJ,        ///< Value projection
    O_PROJ,        ///< Output projection
    GATE_PROJ,     ///< MLP gate projection
    GATE_UP_PROJ,  ///< Fused MLP gate+up projection (GPT-OSS style)
    UP_PROJ,       ///< MLP up projection
    DOWN_PROJ,     ///< MLP down projection
    LIN_IN_PROJ_QKV,  ///< Linear-attention (GatedDeltaNet) in_proj_qkv
    LIN_IN_PROJ_Z,    ///< Linear-attention in_proj_z
    LIN_IN_PROJ_A,    ///< Linear-attention in_proj_a
    LIN_IN_PROJ_B,    ///< Linear-attention in_proj_b
    LIN_OUT_PROJ      ///< Linear-attention out_proj
};

/**
 * @brief LoRA (Low-Rank Adaptation) configuration
 *
 * Defines hyperparameters for LoRA adapter training.
 * LoRA decomposes weight updates into low-rank matrices:
 *   W' = W + (alpha/r) * B @ A
 * where B is (out_features, rank) and A is (rank, in_features)
 */
struct ModularLoRAConfig {
    /// Rank of the low-rank decomposition
    int rank = 8;

    /// Rank of the routed-expert adapters (the grouped MoE expert banks). 0 = `rank`. Every other target (attention,
    /// linear attention, shared expert, dense MLP, router) keeps `rank`. Exported as PEFT `rank_pattern` over the
    /// routed-expert modules; one `alpha` serves both, so each target's scale is alpha over its own rank.
    int expert_rank = 0;

    /// Scaling factor: output is multiplied by alpha/rank
    float alpha = 16.0f;

    /// Dropout probability applied to LoRA activations (0 = no dropout)
    float dropout = 0.0f;

    /// Data type for LoRA weights
    ETensorDType dtype = ETensorDType::BF16;

    /// Whether this is a Mixture-of-Experts LoRA (one LoRA per expert)
    bool is_moe = false;

    /// Initialize A with Kaiming uniform, B with zeros (following PEFT)
    bool init_a_kaiming = true;

    /// Use RSLoRA scaling (alpha / sqrt(rank) instead of alpha / rank)
    bool use_rs_lora = false;

    /// Train MoE router gate weights during LoRA fine-tuning
    bool train_router = false;

    /// With up_proj / down_proj targeted, also adapt the shared expert's up / down projections. false = routed
    /// experts only (target name "no_shared_expert"; the shape the serving engine binds beside a native shared expert: mlp.experts.E.*).
    bool shared_expert = true;

    /// Native fused QKV uses the Q adapter storage for all three projections.
    bool fused_qkv = false;
    bool all_targets = false;
    std::string q_proj_name = "q_proj";
    std::string o_proj_name = "o_proj";
    /// "o_proj" was requested by name (so an "out_proj" request that resolves to the
    /// linear-attention out_proj does not drop the attention output adapter).
    bool o_proj_explicit = false;
    /// The model declares linear-attention LoRA targets (set from the DSL at model build).
    bool has_linear_attention = false;

    /// Target modules for LoRA adaptation
    std::set<LoRATarget> targets = {LoRATarget::Q_PROJ, LoRATarget::K_PROJ, LoRATarget::V_PROJ, LoRATarget::O_PROJ};

    /**
     * @brief Get the LoRA scaling factor
     */
    [[nodiscard]] float scaling() const {
        if (use_rs_lora) {
            return alpha / std::sqrt(static_cast<float>(rank));
        }
        return alpha / static_cast<float>(rank);
    }

    /// Rank of the routed-expert adapters (`expert_rank`, or `rank` when it is 0).
    [[nodiscard]] int routed_expert_rank() const {
        return expert_rank > 0 ? expert_rank : rank;
    }

    /// Scaling factor of the routed-expert adapters: alpha over their own rank.
    [[nodiscard]] float expert_scaling() const {
        const float r = static_cast<float>(routed_expert_rank());
        return use_rs_lora ? alpha / std::sqrt(r) : alpha / r;
    }

    /// Largest rank any target uses (sizes shared low-rank scratch).
    [[nodiscard]] int max_rank() const {
        return std::max(rank, routed_expert_rank());
    }

    /**
     * @brief Check if LoRA applies to a specific target
     */
    [[nodiscard]] bool applies_to(LoRATarget target) const {
        return targets.count(target) > 0;
    }

    // Convenience accessors
    [[nodiscard]] bool applies_to_q() const {
        return applies_to(LoRATarget::Q_PROJ);
    }
    [[nodiscard]] bool applies_to_k() const {
        return applies_to(LoRATarget::K_PROJ);
    }
    [[nodiscard]] bool applies_to_v() const {
        return applies_to(LoRATarget::V_PROJ);
    }
    [[nodiscard]] bool applies_to_o() const {
        return applies_to(LoRATarget::O_PROJ);
    }
    [[nodiscard]] bool applies_to_gate() const {
        return applies_to(LoRATarget::GATE_PROJ);
    }
    [[nodiscard]] bool applies_to_gate_up() const {
        return applies_to(LoRATarget::GATE_UP_PROJ);
    }
    [[nodiscard]] bool applies_to_up() const {
        return applies_to(LoRATarget::UP_PROJ);
    }
    [[nodiscard]] bool applies_to_down() const {
        return applies_to(LoRATarget::DOWN_PROJ);
    }

    /// Linear-attention target by kLinearAttentionLoRANames index (in_proj_qkv, z, a, b, out_proj).
    [[nodiscard]] bool applies_to_linear(int index) const {
        static constexpr LoRATarget kLinear[5] = {LoRATarget::LIN_IN_PROJ_QKV, LoRATarget::LIN_IN_PROJ_Z,
                                                  LoRATarget::LIN_IN_PROJ_A, LoRATarget::LIN_IN_PROJ_B,
                                                  LoRATarget::LIN_OUT_PROJ};
        return index >= 0 && index < 5 && applies_to(kLinear[index]);
    }

    [[nodiscard]] bool applies_to_attention() const {
        return applies_to_q() || applies_to_k() || applies_to_v() || applies_to_o();
    }

    [[nodiscard]] bool applies_to_mlp() const {
        return applies_to_gate() || applies_to_gate_up() || applies_to_up() || applies_to_down();
    }

    /**
     * @brief Check if LoRA is enabled (rank > 0)
     */
    [[nodiscard]] bool enabled() const {
        return rank > 0;
    }

    /**
     * @brief Enable all attention targets
     */
    ModularLoRAConfig& with_attention() {
        targets.insert(LoRATarget::Q_PROJ);
        targets.insert(LoRATarget::K_PROJ);
        targets.insert(LoRATarget::V_PROJ);
        targets.insert(LoRATarget::O_PROJ);
        return *this;
    }

    /**
     * @brief Enable all MLP targets
     */
    ModularLoRAConfig& with_mlp() {
        targets.insert(LoRATarget::GATE_PROJ);
        targets.insert(LoRATarget::UP_PROJ);
        targets.insert(LoRATarget::DOWN_PROJ);
        return *this;
    }

    /**
     * @brief Enable the linear-attention (GatedDeltaNet) mixer targets
     */
    ModularLoRAConfig& with_linear_attention() {
        targets.insert(LoRATarget::LIN_IN_PROJ_QKV);
        targets.insert(LoRATarget::LIN_IN_PROJ_Z);
        targets.insert(LoRATarget::LIN_IN_PROJ_A);
        targets.insert(LoRATarget::LIN_IN_PROJ_B);
        targets.insert(LoRATarget::LIN_OUT_PROJ);
        return *this;
    }

    /**
     * @brief Enable all targets (every linear projection a model declares for LoRA)
     */
    ModularLoRAConfig& with_all() {
        return with_attention().with_mlp().with_linear_attention();
    }

    /// Create from the user-facing LoRA adapter config (CLI/python).
    static ModularLoRAConfig from_adapter_config(const LoRAAdapterConfig& cfg);

    /// Convert to the user-facing LoRA adapter config (CLI/python).
    [[nodiscard]] LoRAAdapterConfig to_adapter_config() const;
};

/**
 * @brief Builder for LoRA configuration
 */
class LoRAConfigBuilder {
public:
    LoRAConfigBuilder() = default;

    LoRAConfigBuilder& rank(int r) {
        mConfig.rank = r;
        return *this;
    }
    LoRAConfigBuilder& alpha(float a) {
        mConfig.alpha = a;
        return *this;
    }
    LoRAConfigBuilder& dropout(float d) {
        mConfig.dropout = d;
        return *this;
    }
    LoRAConfigBuilder& dtype(ETensorDType dt) {
        mConfig.dtype = dt;
        return *this;
    }
    LoRAConfigBuilder& init_a_kaiming(bool v) {
        mConfig.init_a_kaiming = v;
        return *this;
    }
    LoRAConfigBuilder& use_rs_lora(bool v) {
        mConfig.use_rs_lora = v;
        return *this;
    }

    LoRAConfigBuilder& target(LoRATarget t) {
        mConfig.targets.insert(t);
        return *this;
    }

    LoRAConfigBuilder& attention() {
        mConfig.with_attention();
        return *this;
    }
    LoRAConfigBuilder& mlp() {
        mConfig.with_mlp();
        return *this;
    }
    LoRAConfigBuilder& all() {
        mConfig.with_all();
        return *this;
    }

    LoRAConfigBuilder& clear_targets() {
        mConfig.targets.clear();
        return *this;
    }

    ModularLoRAConfig build() const {
        return mConfig;
    }

private:
    ModularLoRAConfig mConfig;
};

}  // namespace modules

#endif  // SUROGATE_SRC_MODULES_LORA_LORA_CONFIG_H
