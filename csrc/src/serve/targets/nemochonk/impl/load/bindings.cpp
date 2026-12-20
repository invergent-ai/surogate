#include "targets/nemochonk/impl/load/bindings.h"

#include "targets/nemochonk/impl/config.h"

#include "artifact/reader.h"
#include "family/impl/load/routed_nvfp4.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sinfer::targets::nemochonk::load {
namespace {

using artifact::ArtifactError;
using artifact::NumericFormat;
using artifact::ObjectHandle;
using Json = nlohmann::json;
using C    = detail::TextConfig;

constexpr std::string_view kSchema = "nemochonk-artifact/1";

std::uint64_t u64(std::int64_t v) { return static_cast<std::uint64_t>(v); }

struct Bind {
    artifact::Binder& binder;
    ObjectHandle tensor(const std::string& name, NumericFormat format, std::initializer_list<std::uint64_t> shape) {
        return artifact::bind_tensor(binder, name, format, shape, artifact::ScopedPlacement::current());
    }
    ObjectHandle bf16(const std::string& name, std::initializer_list<std::uint64_t> shape) {
        return tensor(name, NumericFormat::BF16, shape);
    }
    /// A dense projection: the release's BF16, or W8G32_F16S row-split (the converter's `--dense w8`).
    artifact::LinearBinding linear(const std::string& name, std::int32_t rows, std::int32_t columns) {
        auto b = artifact::bind_linear(binder, name, rows, columns);
        if (b.format != NumericFormat::BF16 && b.format != NumericFormat::W8G32_F16S) {
            throw ArtifactError(name + ": stored as " + std::string(artifact::format_name(b.format)) +
                                ", this target serves BF16 or W8G32_F16S projections");
        }
        return b;
    }
    /// A matrix a custom kernel reads as BF16 (the embedding gather, the FP32 router GEMM).
    artifact::LinearBinding bf16_linear(const std::string& name, std::int32_t rows, std::int32_t columns) {
        auto b = artifact::bind_linear(binder, name, rows, columns);
        if (b.format != NumericFormat::BF16) {
            throw ArtifactError(name + ": stored as " + std::string(artifact::format_name(b.format)) +
                                ", this target reads it as BF16");
        }
        return b;
    }
    /// The stored row count of a projection the converter may pad: `rows`, or `padded` (zero rows past `rows`).
    std::int32_t stored_rows(const std::string& name, std::int32_t rows, std::int32_t padded) {
        const auto* d = binder.reader().find(name);
        const auto* t = d != nullptr ? std::get_if<artifact::TensorDescriptor>(d) : nullptr;
        return t != nullptr && !t->shape.empty() && t->shape[0] == static_cast<std::uint64_t>(padded) ? padded : rows;
    }
    ExpertBankPlan bank(const std::string& name, std::int32_t rows, std::int32_t columns) {
        ExpertBankPlan p;
        p.bank = tensor(name, NumericFormat::NVFP4, {u64(C::experts) * u64(rows), u64(columns)});
        family::require_identity_divisor(binder, p.bank, name, C::experts * rows, columns);
        p.second = tensor(name + "_scale", NumericFormat::FP32, {u64(C::experts)});
        return p;
    }
};

const void* data(const artifact::MaterializedArtifact& m, ObjectHandle h) { return m.device_data(h); }

/// The placement of a group this engine keeps (the one in force) or does not (validated only).
artifact::TensorPlacement keep(bool kept) {
    return kept ? artifact::ScopedPlacement::current() : artifact::TensorPlacement::ValidateOnly;
}

kernels::Nvfp4Bank bank_of(const artifact::MaterializedArtifact& m, const ExpertBankPlan& p, std::int32_t rows,
                           std::int32_t columns) {
    kernels::Nvfp4Bank b;
    const auto* bytes = static_cast<const std::uint8_t*>(m.device_data(p.bank));
    const std::array<std::uint64_t, 2> shape{u64(C::experts) * u64(rows), u64(columns)};
    const auto geometry = artifact::block_scale_geometry(NumericFormat::NVFP4, shape);
    b.codes   = bytes;
    b.scales  = bytes + geometry.scale_plane_offset;
    b.second  = static_cast<const float*>(m.device_data(p.second));
    b.rows    = rows;
    b.columns = columns;
    return b;
}

} // namespace

BindOptions stage_bind_options(std::int32_t first, std::int32_t last, bool mtp, std::int32_t depth) {
    if (first == 0 && last == 0) { last = C::layers; }
    if (first < 0 || last <= first || last > C::layers) {
        throw std::invalid_argument("nemochonk: a pipeline stage covers blocks [first, last) of 0.." +
                                    std::to_string(C::layers));
    }
    if (depth < 1 || depth > C::layers) {
        throw std::invalid_argument("nemochonk: the served depth is 1.." + std::to_string(C::layers) + " blocks");
    }
    BindOptions o;
    o.first_block = first;
    o.last_block  = std::max(first, std::min(last, depth));
    o.stage_last  = last;
    o.head        = last == C::layers;
    o.mtp         = o.head && mtp;
    o.embedding   = first == 0 || o.mtp;
    return o;
}

std::vector<BlockSchedule> parse_schedule(std::span<const std::byte> json) {
    Json doc;
    try {
        doc = Json::parse(reinterpret_cast<const char*>(json.data()),
                          reinterpret_cast<const char*>(json.data()) + json.size());
    } catch (const Json::exception& e) {
        throw ArtifactError(std::string("nemochonk/config.json: invalid JSON: ") + e.what());
    }
    if (doc.value("schema", std::string()) != kSchema) {
        throw ArtifactError("nemochonk/config.json: schema is not " + std::string(kSchema));
    }
    const Json& blocks = doc.at("blocks");
    if (!blocks.is_array() || blocks.size() != static_cast<std::size_t>(C::layers)) {
        throw ArtifactError("nemochonk/config.json: expected 40 blocks");
    }
    std::vector<BlockSchedule> out;
    for (const Json& b : blocks) {
        BlockSchedule s;
        const std::string mixer = b.at("mixer").get<std::string>(), ffn = b.at("ffn").get<std::string>();
        if (mixer == "gdp") {
            s.mixer = Mixer::Gdp;
        } else if (mixer == "mqa") {
            s.mixer = Mixer::Mqa;
        } else {
            throw ArtifactError("nemochonk/config.json: unknown mixer " + mixer);
        }
        if (ffn == "none") {
            s.ffn = Ffn::None;
        } else if (ffn == "dense") {
            s.ffn = Ffn::Dense;
        } else if (ffn == "moe") {
            s.ffn = Ffn::Moe;
        } else {
            throw ArtifactError("nemochonk/config.json: unknown ffn " + ffn);
        }
        out.push_back(s);
    }
    const Json& t = doc.at("text");
    // The constants are FP32 in the engine and doubles in the JSON: equal to FP32 precision.
    const auto same = [&](const char* key, float want) {
        const double got = t.at(key).get<double>();
        return std::abs(got - static_cast<double>(want)) <= 1e-6 * std::abs(static_cast<double>(want));
    };
    if (t.at("hidden").get<int>() != C::hidden || t.at("streams").get<int>() != C::streams ||
        t.at("gdp_householder").get<int>() != C::gdp_householder || t.at("latent").get<int>() != C::latent ||
        !same("routed_scale", C::routed_scale) || !same("clamp", C::clamp) || !same("max_forget", C::max_forget) ||
        !same("eps", C::rms_epsilon)) {
        throw ArtifactError("nemochonk/config.json: text constants are not NemoChonk-Nano's");
    }
    return out;
}

static void bind_mqa(Bind& b, const std::string& n, BlockPlan& p) {
    constexpr int D = C::hidden;
    p.wqkv    = b.linear(n + "attn/wqkv", C::qkv_rows, D);
    p.wo      = b.linear(n + "attn/wo", D, C::q_rows);
    p.ix_q_norm      = b.bf16(n + "indexer/q_norm", {D});
    p.ix_q_norm_bias = b.bf16(n + "indexer/q_norm_bias", {D});
    p.ix_k_norm      = b.bf16(n + "indexer/k_norm", {C::ix_head_dim});
    p.ix_k_norm_bias = b.bf16(n + "indexer/k_norm_bias", {C::ix_head_dim});
    p.ix_wq          = b.bf16_linear(n + "indexer/wq", C::ix_heads * C::ix_head_dim, D);
    p.ix_wk          = b.bf16_linear(n + "indexer/wk", C::ix_head_dim, D);
    p.ix_weights     = b.bf16_linear(n + "indexer/weights", C::ix_heads, D);
}

static void bind_moe(Bind& b, const std::string& n, BlockPlan& p) {
    constexpr int D = C::hidden;
    p.shortcut_norm = b.bf16(n + "moe/shortcut_norm", {D});
    p.gate          = b.bf16_linear(n + "moe/gate", C::experts, D);
    p.router_bias   = b.tensor(n + "moe/router_bias", NumericFormat::FP32, {C::experts});
    p.latent_down   = b.linear(n + "moe/latent_down", C::latent, D);
    p.latent_norm   = b.bf16(n + "moe/latent_norm", {C::latent});
    p.latent_up     = b.linear(n + "moe/latent_up", D, C::latent);
    p.shared_w1     = b.linear(n + "moe/shared_w1", C::shared_hidden, D);
    p.shared_w2     = b.linear(n + "moe/shared_w2", D, C::shared_hidden);
    p.experts_w1    = b.bank(n + "moe/w1", C::expert_hidden, C::latent);
    p.experts_w2    = b.bank(n + "moe/w2", C::latent, C::expert_hidden);
}

BindingPlan bind_artifact(artifact::Binder& binder, const BindOptions& options) {
    if (options.first_block < 0 || options.last_block < options.first_block || options.last_block > C::layers ||
        options.stage_last < options.last_block || options.stage_last > C::layers) {
        throw std::invalid_argument("nemochonk: resident blocks outside 0.." + std::to_string(C::layers));
    }
    Bind b{binder};
    BindingPlan out;
    out.options = options;
    out.config = artifact::bind_raw_resource(binder, "nemochonk/config.json");
    out.params = artifact::bind_raw_resource(binder, "nemochonk/params.json");
    const std::vector<BlockSchedule> schedule = parse_schedule(binder.payload(out.config).data);
    out.frontend    = family::bind_text_only_frontend_resources(binder);
    constexpr int D = C::hidden;
    {
        const artifact::ScopedPlacement placement(keep(options.embedding));
        out.embedding = b.bf16_linear("text/embedding", C::output_rows, D);
    }
    {
        const artifact::ScopedPlacement placement(keep(options.head));
        out.output_head = b.linear("text/output_head", C::output_rows, D);
        out.final_norm  = b.bf16("text/final_norm", {D});
        out.readout     = b.bf16("text/readout", {C::streams});
    }
    std::int32_t gdp = 0, mqa = 0;
    for (int i = 0; i < C::layers; ++i) {
        BlockPlan p;
        p.kind     = schedule[static_cast<std::size_t>(i)];
        p.resident = i >= options.first_block && i < options.last_block;
        const artifact::ScopedPlacement placement(keep(p.resident));
        const std::string n = "text/blocks/" + std::to_string(i) + "/";
        p.attn_read      = b.bf16(n + "attn_read", {C::streams});
        p.attn_write     = b.bf16(n + "attn_write", {C::streams});
        p.attn_retention = b.bf16(n + "attn_retention", {C::streams});
        p.attn_norm      = b.bf16(n + "attn_norm", {D});
        if (p.kind.mixer == Mixer::Gdp) {
            p.mixer_index = gdp++;
            p.gdp_in_rows = b.stored_rows(n + "gdp/in_proj", C::gdp_in_rows, C::gdp_in_stored);
            p.gdp_in      = b.linear(n + "gdp/in_proj", p.gdp_in_rows, D);
            p.gdp_conv    = b.bf16(n + "gdp/conv", {C::gdp_conv_rows, C::gdp_conv_kernel});
            p.gdp_a_log   = b.bf16(n + "gdp/a_log", {C::gdp_heads});
            p.gdp_dt_bias = b.bf16(n + "gdp/dt_bias", {C::gdp_heads});
            p.gdp_o_norm  = b.bf16(n + "gdp/o_norm", {C::gdp_out_rows});
            p.gdp_wo      = b.linear(n + "gdp/wo", D, C::gdp_out_rows);
        } else {
            p.mixer_index = mqa++;
            bind_mqa(b, n, p);
        }
        if (p.kind.ffn != Ffn::None) {
            p.ffn_read      = b.bf16(n + "ffn_read", {C::streams});
            p.ffn_write     = b.bf16(n + "ffn_write", {C::streams});
            p.ffn_retention = b.bf16(n + "ffn_retention", {C::streams});
            p.ffn_norm      = b.bf16(n + "ffn_norm", {D});
        }
        if (p.kind.ffn == Ffn::Dense) {
            p.w1 = b.linear(n + "ffn/w1", C::dense_intermediate, D);
            p.w2 = b.linear(n + "ffn/w2", D, C::dense_intermediate);
        } else if (p.kind.ffn == Ffn::Moe) {
            p.shortcut_read = b.bf16(n + "moe/shortcut_read", {C::streams});
            bind_moe(b, n, p);
        }
        out.blocks.push_back(std::move(p));
    }
    if (binder.has("text/draft_head")) {
        const auto& values = binder.reader().geometry();
        const auto found   = values.find("draft_vocab");
        out.draft_vocab    = found != values.end() ? static_cast<std::int32_t>(found->second) : 0;
        if (out.draft_vocab <= 0 || out.draft_vocab > C::output_rows) {
            throw ArtifactError("nemochonk: text/draft_head without a valid geometry.draft_vocab");
        }
        // On the device only where MTP or DFlash drafts with it (every stage then: the family's proposal view is
        // per stage); validated only otherwise.
        const artifact::ScopedPlacement placement(keep(options.draft_head));
        const auto head = b.linear("text/draft_head", out.draft_vocab, D);
        const auto ids  = b.tensor("text/draft_head_token_ids", NumericFormat::I32,
                                   {static_cast<std::uint64_t>(out.draft_vocab)});
        if (options.draft_head) {
            out.draft_head = head;
            out.draft_ids  = ids;
        } else {
            out.draft_vocab = 0;
        }
    }
    if (binder.has("mtp/fc")) {
        // Bound either way (every object is consumed); on the device only where the head runs under --spec mtp.
        const artifact::ScopedPlacement placement(keep(options.mtp));
        MtpPlan m;
        m.block.kind     = BlockSchedule{Mixer::Mqa, Ffn::Moe};
        m.block.attn_norm = b.bf16("mtp/attn_norm", {D});
        m.block.ffn_norm  = b.bf16("mtp/ffn_norm", {D});
        bind_mqa(b, "mtp/", m.block);
        bind_moe(b, "mtp/", m.block);
        m.fc     = b.linear("mtp/fc", D, 2 * D);
        m.norm_e = b.bf16("mtp/norm_e", {D});
        m.norm_h = b.bf16("mtp/norm_h", {D});
        m.norm   = b.bf16("mtp/norm", {D});
        if (options.mtp) { out.mtp = std::move(m); }
    }
    return out;
}

static void load_indexer(const artifact::MaterializedArtifact& m, const BlockPlan& p, BlockWeights& t) {
    constexpr int D  = C::hidden;
    t.ix_wq          = artifact::materialized_linear(m, *p.ix_wq, C::ix_heads * C::ix_head_dim, D);
    t.ix_wk          = artifact::materialized_linear(m, *p.ix_wk, C::ix_head_dim, D);
    t.ix_weights     = artifact::materialized_linear(m, *p.ix_weights, C::ix_heads, D);
    t.ix_q_norm      = data(m, p.ix_q_norm);
    t.ix_q_norm_bias = data(m, p.ix_q_norm_bias);
    t.ix_k_norm      = data(m, p.ix_k_norm);
    t.ix_k_norm_bias = data(m, p.ix_k_norm_bias);
}

static void load_moe(const artifact::MaterializedArtifact& m, const BlockPlan& p, BlockWeights& t) {
    constexpr int D = C::hidden;
    const auto linear = [&](const artifact::LinearBinding& binding, std::int32_t rows, std::int32_t columns) {
        return artifact::materialized_linear(m, binding, rows, columns);
    };
    t.shortcut_norm = data(m, p.shortcut_norm);
    t.router_bias   = static_cast<const float*>(data(m, p.router_bias));
    t.latent_norm   = data(m, p.latent_norm);
    t.gate          = linear(*p.gate, C::experts, D);
    t.latent_down   = linear(*p.latent_down, C::latent, D);
    t.latent_up     = linear(*p.latent_up, D, C::latent);
    t.shared_w1     = linear(*p.shared_w1, C::shared_hidden, D);
    t.shared_w2     = linear(*p.shared_w2, D, C::shared_hidden);
    t.experts_w1    = bank_of(m, p.experts_w1, C::expert_hidden, C::latent);
    t.experts_w2    = bank_of(m, p.experts_w2, C::latent, C::expert_hidden);
}

Weights load_weights(const BindingPlan& plan, const artifact::MaterializedArtifact& m) {
    Weights w;
    const auto linear = [&](const artifact::LinearBinding& binding, std::int32_t rows, std::int32_t columns) {
        return artifact::materialized_linear(m, binding, rows, columns);
    };
    constexpr int D  = C::hidden;
    w.first_block    = plan.options.first_block;
    w.last_block     = plan.options.last_block;
    w.stage_last     = plan.options.stage_last;
    w.has_embedding  = plan.options.embedding;
    w.has_head       = plan.options.head;
    if (w.has_embedding) { w.embedding = linear(plan.embedding, C::output_rows, D); }
    if (w.has_head) {
        w.output_head = linear(plan.output_head, C::output_rows, D);
        w.final_norm  = data(m, plan.final_norm);
        w.readout     = data(m, plan.readout);
    }
    w.blocks.resize(plan.blocks.size());
    for (std::size_t i = 0; i < plan.blocks.size(); ++i) {
        const BlockPlan& p = plan.blocks[i];
        BlockWeights& t    = w.blocks[i];
        t.kind             = p.kind;
        t.resident         = p.resident;
        t.index            = static_cast<std::int32_t>(i);
        t.mixer_index      = p.mixer_index;
        if (!p.resident) { continue; } // another stage's block: its objects were validated only
        t.attn_read        = data(m, p.attn_read);
        t.attn_write       = data(m, p.attn_write);
        t.attn_retention   = data(m, p.attn_retention);
        t.attn_norm        = data(m, p.attn_norm);
        if (p.kind.mixer == Mixer::Gdp) {
            ++w.gdp_blocks;
            t.gdp_in      = linear(*p.gdp_in, p.gdp_in_rows, D);
            t.gdp_wo      = linear(*p.gdp_wo, D, C::gdp_out_rows);
            t.gdp_conv    = data(m, p.gdp_conv);
            t.gdp_a_log   = data(m, p.gdp_a_log);
            t.gdp_dt_bias = data(m, p.gdp_dt_bias);
            t.gdp_o_norm  = data(m, p.gdp_o_norm);
        } else {
            ++w.mqa_blocks;
            t.wqkv = linear(*p.wqkv, C::qkv_rows, D);
            t.wo   = linear(*p.wo, D, C::q_rows);
            load_indexer(m, p, t);
        }
        if (p.kind.ffn != Ffn::None) {
            t.ffn_read      = data(m, p.ffn_read);
            t.ffn_write     = data(m, p.ffn_write);
            t.ffn_retention = data(m, p.ffn_retention);
            t.ffn_norm      = data(m, p.ffn_norm);
        }
        if (p.kind.ffn == Ffn::Dense) {
            t.w1 = linear(*p.w1, C::dense_intermediate, D);
            t.w2 = linear(*p.w2, D, C::dense_intermediate);
        } else if (p.kind.ffn == Ffn::Moe) {
            t.shortcut_read = data(m, p.shortcut_read);
            load_moe(m, p, t);
        }
    }
    if (plan.draft_head) {
        w.draft_head  = linear(*plan.draft_head, plan.draft_vocab, D);
        w.draft_ids   = static_cast<const std::int32_t*>(data(m, plan.draft_ids));
        w.draft_vocab = plan.draft_vocab;
    }
    if (plan.mtp) {
        const MtpPlan& p = *plan.mtp;
        MtpWeights x;
        x.block.kind      = p.block.kind;
        x.block.index     = C::layers; // past the trunk: names no block (routing capture skips it)
        x.block.attn_norm = data(m, p.block.attn_norm);
        x.block.ffn_norm  = data(m, p.block.ffn_norm);
        x.block.wqkv      = linear(*p.block.wqkv, C::qkv_rows, D);
        x.block.wo        = linear(*p.block.wo, D, C::q_rows);
        load_indexer(m, p.block, x.block);
        load_moe(m, p.block, x.block);
        x.fc     = linear(p.fc, D, 2 * D);
        x.norm_e = data(m, p.norm_e);
        x.norm_h = data(m, p.norm_h);
        x.norm   = data(m, p.norm);
        w.mtp    = x;
    }
    return w;
}

} // namespace sinfer::targets::nemochonk::load
