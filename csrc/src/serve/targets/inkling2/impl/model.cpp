// Inkling-2-Mini loaded model: the 48-visit served geometry, the ModelView whose 48 FullLayer entries
// alias the 24 physical layers the loader binds, and the load-time query arithmetic (ARTIFACT.md 5).

#include "ops/inkling_mix/inkling_cert_head.h"
#include "ops/inkling_mix/inkling_pack12.h"
#include "core/device.h"
#include "targets/inkling2/impl/model.h"
#include "targets/inkling2/impl/visits.h"
#include "family/impl/load/dflash.h"

#include "api/ops/inkling_attention.h"
#include "artifact/reader.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <cstdio>
#include <string>
#include <vector>

namespace sinfer::targets::inkling2::detail {
namespace {

using C = TextConfig;

std::vector<float> download_f32(const Tensor& t) {
    if (t.data == nullptr || t.dtype != DType::FP32) { throw std::logic_error("inkling2: a query tensor is missing"); }
    std::vector<float> host(static_cast<std::size_t>(t.numel()));
    CUDA_CHECK(cudaMemcpy(host.data(), t.data, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return host;
}

/// fp32(x) * fp32(2304^-0.5), the reference's `copy_(w).mul_(hidden ** -0.5)` on an fp32 parameter.
void scale_queries(std::vector<float>& values) {
    const float scale = static_cast<float>(1.0 / 48.0); // 2304 ** -0.5 = 1/48, rounded to fp32
    for (float& x : values) { x = x * scale; }
}

} // namespace

void derive_attn_res_queries(const load::InklingGlobals& g, DerivedQueries& out) {
    constexpr int D = C::hidden;
    const int cores = C::core_end - C::core_start;
    std::vector<float> host;
    struct Slice {
        Tensor* target;
        std::size_t offset;
        int rows;
    };
    std::vector<Slice> slices;
    const auto append = [&](Tensor* target, std::vector<float> values, int rows) {
        scale_queries(values);
        slices.push_back({target, host.size(), rows});
        host.insert(host.end(), values.begin(), values.end());
    };
    for (int layer = 1; layer < C::physical_layers; ++layer) {
        append(&out.attn[layer], download_f32(g.attn_query.at(layer)), g.attn_query.at(layer).ne[1]);
    }
    for (int layer = 0; layer < C::physical_layers; ++layer) {
        append(&out.mlp[layer], download_f32(g.mlp_query.at(layer)), 1);
    }
    append(&out.output, download_f32(g.output_query), 1);
    const std::vector<float> cross = download_f32(g.cross_pass_queries);
    const std::vector<float> kv    = download_f32(g.cross_pass_kv_queries);
    if (cross.size() != static_cast<std::size_t>(2 * cores) * D || kv.size() != cross.size()) {
        throw std::logic_error("inkling2: cross-pass queries have an unexpected shape");
    }
    for (int j = 0; j < cores; ++j) {
        // (attn, k, v, mlp) = (cross[2j], kv[2j], kv[2j + 1], cross[2j + 1]) (loop.py process_weights_after_loading)
        std::vector<float> m;
        m.reserve(static_cast<std::size_t>(4) * D);
        const auto row = [&](const std::vector<float>& src, int r) {
            m.insert(m.end(), src.begin() + static_cast<std::ptrdiff_t>(r) * D, src.begin() + static_cast<std::ptrdiff_t>(r + 1) * D);
        };
        row(cross, 2 * j);
        row(kv, 2 * j);
        row(kv, 2 * j + 1);
        row(cross, 2 * j + 1);
        append(&out.message[j], std::move(m), 4);
    }
    out.storage = DeviceBuffer(host.size() * sizeof(float));
    out.storage.copy_from_host(host.data(), host.size() * sizeof(float));
    for (const Slice& s : slices) {
        *s.target = Tensor(static_cast<float*>(out.storage.p) + s.offset, DType::FP32, {D, s.rows});
    }
}

namespace {

void derive_rel_tables(const load::InklingWeights& weights, DerivedQueries& out) {
    constexpr std::int64_t kRows = ops::InklingAttentionGeometry::kRelTableRows;
    constexpr int kRel           = TextConfig::d_rel;
    const std::size_t per        = static_cast<std::size_t>(kRel) * kRows * 2;
    out.rel_storage              = DeviceBuffer(per * TextConfig::physical_layers);
    for (int layer = 0; layer < TextConfig::physical_layers; ++layer) {
        const load::InklingLayerWeights& L = weights.layers.at(static_cast<std::size_t>(layer));
        if (L.rel_proj.data == nullptr) { continue; } // a layer bound ValidateOnly (another pipeline stage's)
        Tensor table(static_cast<std::byte*>(out.rel_storage.p) + per * layer, DType::BF16,
                     {kRel, static_cast<std::int32_t>(kRows)});
        ops::inkling_rel_proj_table(L.rel_proj, table, nullptr);
        out.rel_table[static_cast<std::size_t>(layer)] = table;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace

bool inkling_dspark_forced() {
    static const bool forced = [] {
        const char* raw = std::getenv("SUROGATE_SERVE_INKLING_DRAFTER");
        const std::string_view value = raw == nullptr ? std::string_view() : std::string_view(raw);
        if (value.empty() || value == "dflash") { return false; }
        if (value == "dspark") { return true; }
        throw std::invalid_argument("SUROGATE_SERVE_INKLING_DRAFTER must be dspark or dflash");
    }();
    return forced;
}

std::optional<family::DFlashGeometry> dflash_checkpoint_geometry(const artifact::Reader& reader) {
    if (reader.dflash_geometry().empty()) { return std::nullopt; }
    // Feature positions the checkpoint may name: the 48 visits and the final-norm output after them.
    family::DFlashGeometry d = family::DFlashGeometry::resolved(reader.dflash_geometry(), reader.dflash_target_layers(),
                                                                C::hidden, C::layers + 1, C::output_rows);
    static constexpr std::array<int, 4> kCheckpointFeatures{5, 23, 41, C::layers};
    const auto targets = d.target_layers();
    if (targets.size() != kCheckpointFeatures.size() ||
        !std::equal(targets.begin(), targets.end(), kCheckpointFeatures.begin())) {
        throw std::invalid_argument("inkling2: a DFlash checkpoint must read DSpark's features (5, 23, 41, 48)");
    }
    for (std::size_t f = 0; f < kFeatureLabels.size(); ++f) { d.target_feature_layers[f] = kFeatureLabels[f]; }
    if (d.local_layers != d.layers) {
        throw std::invalid_argument("inkling2: a DFlash checkpoint is served with sliding-window layers only");
    }
    return d;
}

family::TextGeometry visit_geometry(const artifact::Reader& reader) {
    std::map<std::string, double> values = reader.geometry();
    const auto layers = values.find("layers");
    if (layers == values.end() || static_cast<int>(layers->second) != C::physical_layers) {
        throw std::invalid_argument("inkling2: the artifact's geometry does not declare 24 physical layers");
    }
    values["layers"]   = C::layers;
    values["residual"] = C::residual;
    std::vector<std::string> types(C::layers);
    for (int v = 0; v < C::layers; ++v) { types[v] = kVisits[v].global ? "full_attention" : "sliding_attention"; }
    family::TextGeometry g = family::TextGeometry::resolved_moe(values, types);
    // The served drafter's geometry for the DFlash runtime, used only under `--speculative dflash`: a DFlash checkpoint
    // the converter added, else (or with SUROGATE_SERVE_INKLING_DRAFTER=dspark) the release's DSpark drafter.
    const load::ArtifactConfig config = load::parse_artifact_config(reader.payload("inkling2/config.json").data);
    const std::optional<family::DFlashGeometry> checkpoint = dflash_checkpoint_geometry(reader);
    if (checkpoint && !(inkling_dspark_forced() && config.dspark)) {
        g.dflash = *checkpoint;
    } else if (config.dspark) {
        g.dflash = dspark_dflash_geometry(config);
    }
    if (g.hidden != C::hidden || g.query_heads != C::query_heads || g.kv_heads != C::kv_heads ||
        g.head_dim != C::head_dim || g.sliding_window != C::window || g.output_rows != C::output_rows ||
        g.token_domain != C::token_domain || g.experts != C::experts || g.experts_per_token != C::experts_per_token) {
        throw std::invalid_argument("inkling2: the artifact's geometry is not Inkling-2-Mini's");
    }
    return g;
}

LoadedModelData::LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)),
      host_bank(plan.host_bank.objects.empty() ? nullptr : family::HostBank::shared(plan.host_bank)) {
    // HostBank objects (the FP8 drafter's BF16 sources) resolve to their pinned host bytes from here on.
    if (host_bank) { host_bank->attach(backing); }
    // The loader binds the text-only set (no pixel configs): take exactly that set.
    frontend = family::take_text_only_frontend_resources(backing, plan.plan.frontend);
    // The release's chat_template.jinja is for HF tooling: vLLM renders Inkling prompts natively from the request
    // (renderers/inkling_encoding.py), and so does the Inkling frontend, which takes that path only when the artifact
    // states no template. The engine's Jinja reader also cannot parse this one. `--chat-template` still overrides.
    frontend.chat_template_jinja.clear();
    weights  = load::load_weights(plan.plan, backing);
    derive_attn_res_queries(weights.globals, queries);
    derive_rel_tables(weights, queries);
    // SUROGATE_SERVE_INKLING_PACK12=1: lossless 12-bit copies of the dense BF16 projections and the LM head, which
    // the invariant GEMM reads at decode widths (ops/inkling_mix/inkling_pack12.h).
    if (ops::inkling_pack12_enabled()) {
        CUDA_CHECK(cudaDeviceSynchronize()); // the loader's uploads may still be in flight on its own streams
        ops::Pack12View view;
        const auto pack = [&](const Weight& w, std::int32_t row_begin, std::int32_t rows) {
            if (w.qtype == QType::BF16_CTRL && w.qdata != nullptr && w.k % 64 == 0) {
                (void)ops::inkling_pack12_get(static_cast<const std::uint16_t*>(w.qdata) +
                                                  static_cast<std::int64_t>(row_begin) * w.k,
                                              rows, w.k, nullptr, view);
            }
        };
        // The slices the forward hands the invariant GEMM (forward.cpp): qkvr whole and as its q-side / K / V
        // groups, wo, the global visits' dynamic-tap projections, and the head.
        for (const auto& L : weights.layers) {
            pack(L.qkvr, 0, C::qkvr_rows);
            pack(L.qkvr, 0, C::qkvr_query_end);
            pack(L.qkvr, C::qkvr_k_begin, C::qkvr_v_begin - C::qkvr_k_begin);
            pack(L.qkvr, C::qkvr_v_begin, C::qkvr_rows - C::qkvr_v_begin);
            pack(L.output, 0, L.output.n);
            if (L.k_conv_proj) { pack(*L.k_conv_proj, 0, L.k_conv_proj->n); }
            if (L.v_conv_proj) { pack(*L.v_conv_proj, 0, L.v_conv_proj->n); }
        }
        if (weights.globals.has_head) { pack(weights.globals.output_head, 0, C::output_rows); }
        std::fprintf(stderr, "inkling2: pack12 copies of the dense BF16 weights: %.1f MiB\n",
                     static_cast<double>(ops::inkling_pack12_bytes()) / (1024.0 * 1024.0));
        if ((ops::inkling_cert_head_enabled() || ops::inkling_draft_head_int4_requested()) && weights.globals.has_head &&
            weights.globals.output_head.qtype == QType::BF16_CTRL &&
            ops::inkling_cert_head_prepare(weights.globals.output_head.qdata, C::output_rows,
                                           weights.globals.output_head.k, nullptr)) {
            std::fprintf(stderr, "inkling2: a 4-bit proxy of the LM head (certified greedy head %s, drafter head %s), "
                                 "%.1f MiB\n",
                         ops::inkling_cert_head_enabled() ? "on" : "off",
                         ops::inkling_draft_head_int4_requested() ? "on" : "off",
                         static_cast<double>(ops::inkling_cert_head_bytes()) / (1024.0 * 1024.0));
        }
    }
    model.weights = &weights;
    model.queries = &queries;
    if (weights.has_draft) {
        // DSpark: the fold and the drafter's derived weights; the runtime's DFlash guards need a payload.
        derive_dspark(weights, dspark, plan.plan.options.draft_linears_host, dspark_fp8_fold_requested());
        model.dspark = &dspark;
        // PACK12: the drafter's 12-bit copies now, so the KV sizing sees them (made on first use they would land
        // after it, in the graph warm rounds).
        if (const std::size_t packed = dspark_pack12_prepare(weights, dspark); packed > 0) {
            std::fprintf(stderr, "inkling2: pack12 copies of the DSpark drafter's BF16 weights: %.1f MiB\n",
                         static_cast<double>(packed) / (1024.0 * 1024.0));
        }
        // The host bank holds the drafter's BF16 dense linears (~0.49 GiB pinned), read once above to quantise them;
        // the FP8 drafter never reads them again (dspark.cpp dense()). Release it (M7 review) -- only if EVERY banked
        // object is one of the 27 draft linears (mtp/layers/<l>/{attn/q,k,v,o,k_ctx,v_ctx; mlp/gate,up,down}; M8b
        // review): a bank holding anything else (e.g. host experts, later) is kept. Detach the objects from the artifact
        // and null their views first, so nothing can dereference freed memory.
        const auto only_draft_linears = [&] {
            static constexpr const char* kSuffix[9] = {"attn/q", "attn/k", "attn/v", "attn/o", "attn/k_ctx",
                                                       "attn/v_ctx", "mlp/gate", "mlp/up", "mlp/down"};
            if (plan.host_bank.objects.size() != weights.draft.layers.size() * 9) { return false; }
            for (const auto& object : plan.host_bank.objects) {
                bool known = false;
                for (std::size_t l = 0; l < weights.draft.layers.size() && !known; ++l) {
                    for (const char* suffix : kSuffix) {
                        if (object.name == "mtp/layers/" + std::to_string(l) + "/" + suffix) {
                            known = true;
                            break;
                        }
                    }
                }
                if (!known) { return false; }
            }
            return true;
        };
        if (host_bank && dspark.fp8 && only_draft_linears()) {
            host_bank->detach(backing);
            for (auto& L : weights.draft.layers) {
                for (Weight* wt : {&L.q, &L.k, &L.v, &L.o, &L.k_ctx, &L.v_ctx, &L.gate, &L.up, &L.down}) {
                    wt->qdata = nullptr;
                    wt->payload = nullptr;
                }
            }
            host_bank.reset();
            std::fprintf(stderr, "inkling2: DSpark FP8 drafter: released the host bank of %zu BF16 draft linears\n",
                         plan.host_bank.objects.size());
        } else if (host_bank && dspark.fp8) {
            std::fprintf(stderr, "inkling2: DSpark FP8 drafter: host bank KEPT (it holds objects other than the 27 draft "
                                 "linears)\n");
        }
    }

    runtime.geometry        = plan.geometry;
    runtime.weights_arena   = &backing.device_arena();
    runtime.features        = plan.features;
    runtime.vision_geometry = plan.plan.vision.vision_geometry;
    if (plan.features.vision) { runtime.vision = family::materialize_gemma_vision(backing, plan.plan.vision); }
    if (plan.features.dflash() && !plan.geometry.dflash.dspark) {
        // A DFlash checkpoint: the family's DFlash weights, run by the family's DFlash bodies.
        runtime.dflash = family::materialize_dflash(plan.plan.dflash, backing, plan.geometry);
    } else if (plan.features.dflash()) {
        // The 2-card split keeps the drafter on the stage with the head (package.cpp); a stage without the head runs
        // the DFlash round's target half only (verify columns from the drafter stage) and binds no drafter.
        const bool drafter_elsewhere = plan.plan.options.draft_placement.has_value() &&
                                       *plan.plan.options.draft_placement == artifact::TensorPlacement::ValidateOnly;
        if (!weights.has_draft && !drafter_elsewhere) {
            throw std::invalid_argument("inkling2: --speculative dflash needs the DSpark drafter");
        }
        runtime.dflash.emplace();
    }
    runtime.token_embedding = weights.globals.embedding;
    runtime.final_norm      = weights.globals.final_norm;
    runtime.output_head     = weights.globals.output_head;
    runtime.full_layers.resize(static_cast<std::size_t>(C::layers));
    for (int v = 0; v < C::layers; ++v) {
        const load::InklingLayerWeights& layer = weights.layers.at(static_cast<std::size_t>(kVisits[v].layer));
        auto& f              = runtime.full_layers[static_cast<std::size_t>(v)];
        f.projection         = VisitPayload{&layer, &model, v};
        f.post_mixer         = MoePayload{&layer, v};
        // Aliases of the physical layer (same device pointers): an adapter registered on a weight applies in
        // every pass of a core layer.
        f.input_norm          = layer.attn_input_norm;
        f.output              = layer.output;
        f.post_attention_norm = layer.moe_input_norm;
    }
}

} // namespace sinfer::targets::inkling2::detail
