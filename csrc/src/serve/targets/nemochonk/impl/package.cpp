// NemoChonk-Nano package: the registry's questions for the `nemochonk` artifact.

#include <api/targets/nemochonk/package.h>
#include <api/family/frontend_resources.h>
#include <api/family/prepared_prompt.h>
#include <api/family/startup_features.h>

#include "artifact/reader.h"
#include "artifact/typed_binding.h"
#include "targets/nemochonk/impl/model.h"
#include "targets/nemochonk/impl/variant.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace sinfer::targets::nemochonk::detail {

SINFER_TARGET_LOAD_PIMPL();

} // namespace sinfer::targets::nemochonk::detail

namespace sinfer::targets::nemochonk {
namespace {

/// The release card: temperature 1.0, top_p 1.0, min_p 0.005 (reasoning effort is a prompt setting, not a mode).
constexpr ModelSamplingDefaults kNemoDefaults{
    .thinking     = {.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F,
                     .presence_penalty = 0.0F, .frequency_penalty = 0.0F},
    .non_thinking = {.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F,
                     .presence_penalty = 0.0F, .frequency_penalty = 0.0F},
};

} // namespace

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kNemoDefaults; }
    throw std::runtime_error("model '" + std::string(model) + "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

std::uint32_t Package::maximum_context() noexcept { return detail::Variant::maximum_context; }

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.architecture != target_key || (identity.weights_id != "release-bf16-trunk+nvfp4-experts" &&
                                                  identity.weights_id != "w8-trunk+nvfp4-experts")) {
        throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                                 "' is not supported by target '" + std::string(target_key) + "'");
    }
    return WeightsProfile::Bf16TrunkNvfp4Experts;
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options, WeightsProfile weights_profile) {
    if (options.pipeline_stage_first != 0 || options.pipeline_stage_last != 0) {
        throw std::invalid_argument("nemochonk: pipeline stages are not served");
    }
    if (options.speculative.backend != SpeculativeBackend::None && options.speculative.backend != SpeculativeBackend::Mtp) {
        throw std::invalid_argument("nemochonk: only --spec mtp is served");
    }
    detail::ArtifactLoadPlan plan;
    plan.bindings.plan     = load::bind_artifact(binder);
    family::bind_pixtral_vision(binder, plan.bindings.vision, detail::TextConfig::hidden, options.enable_vision);
    plan.bindings.geometry = detail::served_geometry(binder.reader());
    // The MTP head attends over its own KV plane: one layer, the trunk's MQA shape (1 KV head x 256).
    if (options.speculative.backend == SpeculativeBackend::Mtp && plan.bindings.geometry.mtp_layers != 1) {
        throw std::invalid_argument("nemochonk: --spec mtp needs an artifact with the mtp/* head (convert it again)");
    }
    plan.bindings.features = family::startup_features(options);
    plan.materialization   = binder.finish();
    return LoadPlan(std::make_unique<LoadPlan::Impl>(weights_profile, std::move(plan)));
}

SINFER_TARGET_CONSTRUCT_LOADED_MODEL();

Package::Frontend Package::make_frontend(const LoadedModel& model, const EngineOptions& options) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    return family::make_frontend(model.impl_->data.frontend,
                                 family::FrontendOptions{
                                     .vision_enabled           = model.impl_->data.runtime.features.vision,
                                     .max_context              = options.max_context,
                                     .media_cache_bytes        = options.media_cache_bytes,
                                     .media_live_bytes         = options.media_live_bytes,
                                     .media_preprocess_threads = options.media_preprocess_threads,
                                     .chat_template_override   = options.chat_template_override,
                                     .registered_tokenizer     = false,
                                 });
}

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                                                        WeightsProfile weights_profile,
                                                        const family::TextGeometry& geometry,
                                                        const family::VisionGeometry& vision_geometry) {
    return family::make_sequence_planner<detail::Variant>(device, options, weights_profile, geometry, vision_geometry);
}

family::TextGeometry Package::declared_geometry(const artifact::Reader& reader) {
    return detail::served_geometry(reader);
}

std::unique_ptr<Package::Program> Package::create_program(const LoadedModel& model, SequencePlan&& plan,
                                                          DeviceContext& device) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    return family::create_program<detail::Variant>(model.impl_->data.runtime, model.impl_->weights_profile,
                                                   std::move(plan), device);
}

} // namespace sinfer::targets::nemochonk
