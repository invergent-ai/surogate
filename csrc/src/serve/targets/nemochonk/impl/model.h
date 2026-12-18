#pragma once

// NemoChonk-Nano: the loaded model as the family runtime sees it. The runtime is told 40 layers (blocks); the
// ModelView's full_layers are the 8 attention blocks and its gdn_layers the 32 GDP blocks, in block order, because
// the runtime's TextContext binds those vectors per layer type. Every payload points at the block it stands for; the
// forward (`run_visits`, forward.cpp) walks all 40 itself.

#include "targets/nemochonk/impl/config.h"
#include "targets/nemochonk/impl/load/bindings.h"
#include "family/impl/load/gemma_vision.h"

#include "artifact/materializer.h"
#include "core/tensor.h"

#include <api/family/frontend_resources.h>
#include <api/family/model_view.h>
#include <api/family/startup_features.h>
#include <api/family/target_package.h>
#include <api/family/text_geometry.h>
#include <api/targets/nemochonk/package.h>

#include <cstdint>

namespace sinfer::targets::nemochonk::detail {

struct NemoModel {
    const load::Weights* weights = nullptr;
};

/// Every payload the runtime's types name: the block it stands for.
struct BlockPayload {
    const NemoModel* model           = nullptr;
    const load::BlockWeights* block = nullptr;
};

using RuntimeModelView = family::ModelView<BlockPayload, BlockPayload, BlockPayload, BlockPayload, BlockPayload,
                                           family::DFlashWeights>;

struct BindingPlan {
    load::BindingPlan plan;
    family::TextGeometry geometry;
    family::StartupFeatures features;
    /// The Pixtral tower (`vision/*`, placed under --vision, otherwise validated only; empty geometry without one).
    family::GemmaVisionPlan vision;
};

struct ArtifactLoadPlan {
    BindingPlan bindings;
    artifact::MaterializationPlan materialization;
};

/// The served geometry: the artifact's (40 blocks, layer_types gdp -> linear_attention, mqa -> full_attention),
/// checked against the compiled constants.
[[nodiscard]] family::TextGeometry served_geometry(const artifact::Reader& reader);

class LoadedModelData {
public:
    LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized);
    LoadedModelData(const LoadedModelData&)            = delete;
    LoadedModelData& operator=(const LoadedModelData&) = delete;
    LoadedModelData(LoadedModelData&&)                 = delete;
    LoadedModelData& operator=(LoadedModelData&&)      = delete;

    artifact::MaterializedArtifact backing;
    family::FrontendResources frontend;
    load::Weights weights;
    NemoModel model;
    RuntimeModelView runtime;
};

SINFER_TARGET_LOADED_MODEL_IMPL();

} // namespace sinfer::targets::nemochonk::detail
