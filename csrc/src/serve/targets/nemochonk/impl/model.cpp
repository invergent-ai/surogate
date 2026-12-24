// NemoChonk-Nano loaded model: the served geometry and the ModelView over the 40 bound blocks.

#include "targets/nemochonk/impl/model.h"

#include "artifact/reader.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace sinfer::targets::nemochonk::detail {

using C = TextConfig;

family::TextGeometry served_geometry(const artifact::Reader& reader) {
    const std::map<std::string, double>& values = reader.geometry();
    const std::vector<std::string>& types      = reader.layer_types();
    family::TextGeometry g = family::TextGeometry::resolved_moe(values, types);
    // The MTP head's KV plane: one layer when the artifact carries the head (geometry.mtp_layers, or for an artifact
    // converted before the key was written, the mtp/fc object).
    if (!values.contains("mtp_layers")) { g.mtp_layers = reader.find("mtp/fc") != nullptr ? 1 : 0; }
    if (g.mtp_layers != 0 && (g.mtp_layers != 1 || reader.find("mtp/fc") == nullptr)) {
        throw std::invalid_argument("nemochonk: geometry.mtp_layers does not match the artifact's mtp/* head");
    }
    // The DSA indexer's key plane beside every attention layer's K/V (resolved_moe reads no indexer keys).
    g.indexer_heads    = C::ix_heads;
    g.indexer_head_dim = C::ix_head_dim;
    g.indexer_top_k    = C::ix_top_k;
    if ((values.contains("indexer_heads") && values.at("indexer_heads") != C::ix_heads) ||
        (values.contains("indexer_head_dim") && values.at("indexer_head_dim") != C::ix_head_dim) ||
        (values.contains("indexer_top_k") && values.at("indexer_top_k") != C::ix_top_k)) {
        throw std::invalid_argument("nemochonk: the artifact's DSA indexer geometry is not NemoChonk-Nano's");
    }
    if (g.hidden != C::hidden || g.residual != C::residual || g.layers != C::layers ||
        g.output_rows != C::output_rows || g.query_heads != C::query_heads || g.kv_heads != C::kv_heads ||
        g.head_dim != C::head_dim || g.experts != C::experts || g.experts_per_token != C::experts_per_token ||
        g.gdn_key_heads != C::gdp_heads || g.gdn_key_head_dim != C::gdp_key_dim ||
        g.gdn_value_head_dim != C::gdp_value_dim || g.rotary_dim != 0) {
        throw std::invalid_argument("nemochonk: the artifact's geometry is not NemoChonk-Nano's");
    }
    return g;
}

LoadedModelData::LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)) {
    frontend = family::take_text_only_frontend_resources(backing, plan.plan.frontend);
    weights  = load::load_weights(plan.plan, backing);
    model.weights = &weights;

    runtime.geometry        = plan.geometry;
    runtime.weights_arena   = &backing.device_arena();
    runtime.features        = plan.features;
    // A pipeline stage keeps only what its place needs (load::stage_bind_options); the views of what it does not
    // keep stay empty, and the family runtime reads them only on the stage that embeds or runs the head.
    runtime.token_embedding = weights.embedding;
    if (weights.has_head) {
        runtime.final_norm = Tensor(const_cast<void*>(weights.final_norm), DType::BF16, {C::hidden});
    }
    runtime.output_head     = weights.output_head;
    runtime.vision_geometry = plan.vision.vision_geometry;
    if (plan.features.vision) { runtime.vision = family::materialize_gemma_vision(backing, plan.vision); }
    for (const load::BlockWeights& b : weights.blocks) {
        const BlockPayload payload{&model, &b};
        if (b.kind.mixer == load::Mixer::Mqa) {
            RuntimeModelView::FullLayer f;
            f.projection = payload;
            f.post_mixer = payload;
            f.output     = b.wo;
            runtime.full_layers.push_back(f);
        } else {
            RuntimeModelView::GdnLayer g;
            g.projection = payload;
            g.post_mixer = payload;
            g.output     = b.gdp_wo;
            runtime.gdn_layers.push_back(g);
        }
    }
    if (plan.features.optimized_proposal()) {
        if (!weights.draft_head) {
            throw std::invalid_argument("nemochonk: a shortlist draft head was asked for, but the artifact has none");
        }
        auto& proposal     = runtime.optimized_proposal.emplace();
        proposal.head      = *weights.draft_head;
        proposal.token_ids = Tensor(const_cast<std::int32_t*>(weights.draft_ids), DType::I32, {weights.draft_vocab});
    }
    // The MTP head runs where the logits are: the whole model, or the last pipeline stage.
    if (plan.features.mtp() && weights.has_head) {
        if (!weights.mtp) { throw std::invalid_argument("nemochonk: --spec mtp, but the artifact carries no mtp/* head"); }
        // The head runs as a whole in Variant::mtp_forward_visit; the view's other members stay empty.
        RuntimeModelView::MtpLayer head;
        head.attention  = BlockPayload{&model, &weights.mtp->block};
        head.post_mixer = head.attention;
        head.input_projection = weights.mtp->fc;
        head.output     = weights.mtp->block.wo;
        runtime.mtp.emplace(head);
    }
    if (weights.first_block == 0 && weights.last_block == C::layers && weights.has_head) {
        std::fprintf(stderr, "nemochonk: %zu blocks bound (%d GDP, %d MQA)\n", weights.blocks.size(),
                     weights.gdp_blocks, weights.mqa_blocks);
    } else {
        std::fprintf(stderr, "nemochonk: blocks [%d, %d) of %d on this device (%d GDP, %d MQA)%s%s%s\n",
                     weights.first_block, weights.last_block, C::layers, weights.gdp_blocks, weights.mqa_blocks,
                     weights.has_embedding ? ", embedding" : "", weights.has_head ? ", LM head" : "",
                     weights.mtp ? ", MTP head" : "");
    }
}

} // namespace sinfer::targets::nemochonk::detail
