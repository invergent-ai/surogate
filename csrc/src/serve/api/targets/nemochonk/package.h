#pragma once

// NemoChonk-Nano (Mistral 5 Nano, vLLM `mistral_large5`; primitive-ai/NemoChonk-Nano-95B-A7B-Preview-NVFP4A16): a
// 40-block hybrid -- 32 gated delta product mixers and 8 sparse-MQA mixers over a 3-stream wide residual, dense and
// latent-MoE FFNs (512 NVFP4 experts, top-10). The engine serves it through the visit schedule
// (targets/nemochonk/impl/forward.cpp), one visit per block.

#include "api/types.h"
#include "api/ops/linear.h"
#include "runtime/contract/types.h"
#include "runtime/contract/transient_region.h"
#include <api/family/frontend.h>
#include <api/family/text_geometry.h>
#include <api/family/target_package.h>
#include <api/family/runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace sinfer {

struct DeviceContext;

namespace artifact {
class Reader;
class Binder;
class MaterializedArtifact;
struct ArtifactIdentity;
struct MaterializationPlan;
} // namespace artifact

namespace targets::nemochonk {

struct Package;

namespace detail {

struct Variant;

enum class WeightsProfile : std::uint8_t {
    /// NVFP4 routed experts (weight-only) beside the release's BF16 trunk or its W8G32 requantisation (one profile:
    /// the bindings read each projection's stored format).
    Bf16TrunkNvfp4Experts,
};

using Frontend       = family::Frontend;
using PreparedPrompt = family::PreparedPrompt;
using OutputSession  = family::OutputSession;

SINFER_TARGET_LOAD_TYPES(nemochonk::Package);

} // namespace detail

struct Package {
    static constexpr std::array<std::string_view, 1> model_ids{"nemochonk-nano"};
    static constexpr std::string_view model_id   = model_ids[0];
    static constexpr std::string_view target_key = "nemochonk";
    static constexpr ops::LinearPolicy linear_policy = ops::LinearPolicy::A16Only;
    /// A pipeline split weighs each block as a stage of its own (registry balanced_stage_bounds): the stage with
    /// the MTP head keeps a second copy of the embedding.
    static constexpr bool pipeline_weighs_one_layer_stages = true;

    [[nodiscard]] static std::uint32_t maximum_context() noexcept;

    using WeightsProfile  = detail::WeightsProfile;
    using LoadPlan        = detail::LoadPlan;
    using LoadedModel     = detail::LoadedModel;
    using Frontend        = detail::Frontend;
    using PreparedPrompt  = detail::PreparedPrompt;
    using OutputSession   = detail::OutputSession;
    using SequencePlanner = family::SequencePlanner<detail::Variant>;
    using SequencePlan    = family::SequencePlan<detail::Variant>;
    using RequestBasePlan = family::RequestBasePlan<detail::Variant>;
    using RequestPlan     = family::RequestPlan<detail::Variant>;
    using Program         = family::Program<detail::Variant>;

    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    [[nodiscard]] static WeightsProfile resolve_weights(const artifact::ArtifactIdentity& identity);
    [[nodiscard]] static LoadPlan plan_load(artifact::Binder& binder, const EngineOptions& options,
                                            WeightsProfile weights_profile);
    [[nodiscard]] static std::unique_ptr<LoadedModel>
    construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized);
    [[nodiscard]] static Frontend make_frontend(const LoadedModel& model, const EngineOptions& options);
    [[nodiscard]] static SequencePlanner make_sequence_planner(DeviceContext& device,
                                                               const EngineOptions& options,
                                                               WeightsProfile weights_profile,
                                                               const family::TextGeometry& geometry,
                                                               const family::VisionGeometry& vision_geometry = {});
    [[nodiscard]] static family::TextGeometry declared_geometry(const artifact::Reader& reader);
    [[nodiscard]] static std::unique_ptr<Program>
    create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device);
};

} // namespace targets::nemochonk
} // namespace sinfer
