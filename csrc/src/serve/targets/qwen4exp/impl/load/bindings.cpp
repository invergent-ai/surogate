#include <array>
#include "targets/qwen4exp/impl/load/bindings.h"
#include "ops/linear/ggml/ggml_dispatch.h"

#include "artifact/reader.h"
#include "artifact/linear_storage.h"
#include "artifact/typed_binding.h"
#include "family/impl/load/routed_nvfp4.h"
#include "api/ops/sparse_moe.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace sinfer::targets::qwen4exp::detail {
namespace {

using artifact::NumericFormat;
using artifact::TensorPlacement;


// Placement of the layer being bound: Device for the layers this program runs, ValidateOnly
// for the layers of other pipeline stages (validated, never uploaded).
thread_local TensorPlacement g_layer_placement = TensorPlacement::Device;

artifact::ObjectHandle device(artifact::Binder& binder, const std::string& name,
                              NumericFormat format, std::initializer_list<std::uint64_t> shape) {
    return artifact::bind_tensor(binder, name, format, shape, g_layer_placement);
}

// A folded zero-centred gain (`1 + w`, unit_offset_objects in the converter): FP32 in artifacts
// converted with the FP32 gain storage, BF16 in older ones (bf16(1 + w), up to 0.38 % off for
// Qwen4's indexer gains). Bound in whichever the artifact stores; the kernels read both.
NumericFormat folded_gain_format(const artifact::Binder& binder, const std::string& name) {
    if (const auto* object = binder.reader().find(name); object != nullptr) {
        if (const auto* tensor = std::get_if<artifact::TensorDescriptor>(object);
            tensor != nullptr && tensor->format == NumericFormat::FP32) {
            return NumericFormat::FP32;
        }
    }
    return NumericFormat::BF16;
}

// The n-gram table's bank entry. The table is read as it lies (no requantisation), so every
// engine on the host can map one shared tmpfs copy of its file stretch instead of pinning a
// private 20 GB copy (HostObjectPlan::shared_file; opt-in: SUROGATE_SERVE_SHARED_HOST_FILES=1).
family::HostObjectPlan shared_table_plan(artifact::Binder& binder, artifact::ObjectHandle handle,
                                         const char* name) {
    const artifact::PayloadSpan span = binder.payload(handle);
    family::HostObjectPlan table{handle, span.data, name};
    table.shared_file        = binder.reader().source_path(span.source).string();
    table.shared_file_offset = span.absolute_offset;
    if (!family::detail::shared_copy_identity(binder.reader().source_descriptor(span.source), span.absolute_offset,
                                              span.data.size(), table.shared_identity)) {
        table.shared_identity = {}; // no identity: the private copy
    }
    return table;
}

artifact::LinearBinding linear(artifact::Binder& binder, const std::string& name,
                               std::int32_t rows, std::int32_t columns) {
    return artifact::bind_linear(binder, name, rows, columns, g_layer_placement);
}

// As `host`, but marks the object for W8→Q4G32AM requantisation at bank load.
artifact::ObjectHandle host_q4(artifact::Binder& binder, HostBankPlan& bank,
                               const std::string& name, NumericFormat format,
                               std::initializer_list<std::uint64_t> shape) {
    const artifact::ObjectHandle handle =
        artifact::bind_tensor(binder, name, format, shape, TensorPlacement::ValidateOnly);
    const artifact::RowSplitGeometry geometry = artifact::row_split_geometry(
        format, std::span<const std::uint64_t>(shape.begin(), shape.size()));
    HostObjectPlan plan = family::host_plan(binder, handle, name);
    plan.q4_rows            = static_cast<std::int64_t>(*shape.begin());
    plan.q4_k               = static_cast<std::int32_t>(*(shape.begin() + 1));
    plan.q4_w8_scale_offset = geometry.scale_plane_offset;
    bank.objects.push_back(std::move(plan));
    return handle;
}


// Validates the object and records its mapping for the pinned host bank.
artifact::ObjectHandle host(artifact::Binder& binder, HostBankPlan& bank, const std::string& name,
                            NumericFormat format, std::initializer_list<std::uint64_t> shape) {
    const artifact::ObjectHandle handle =
        artifact::bind_tensor(binder, name, format, shape, TensorPlacement::ValidateOnly);
    bank.objects.push_back(host_plan(binder, handle, name));
    return handle;
}

HyperConnectionPlan bind_hc(const family::TextGeometry& g, artifact::Binder& binder, const std::string& prefix,
                            bool with_inject) {
    HyperConnectionPlan plan;
    plan.norm = device(binder, prefix + "norm", NumericFormat::FP32, {g.residual});
    // The low-rank projections are BF16 in a GGUF-made artifact and W8 in one converted from
    // the NVFP4 release; the mixer runs either.
    const auto projection = [&](const std::string& name, std::uint64_t rows, std::uint64_t columns) {
        artifact::LinearBinding binding =
            linear(binder, name, static_cast<std::int32_t>(rows), static_cast<std::int32_t>(columns));
        if (binding.format != NumericFormat::BF16 && binding.format != NumericFormat::W8G32_F16S) {
            throw artifact::ArtifactError(name + " must be BF16 or W8G32_F16S");
        }
        return binding;
    };
    plan.down = projection(prefix + "down", g.hc_low_rank, g.residual);
    plan.up   = projection(prefix + "up", g.residual, g.hc_low_rank);
    if (with_inject) {
        plan.inject = device(binder, prefix + "inject", NumericFormat::BF16, {g.hc_streams, g.residual});
    }
    return plan;
}

/// One full-attention block's weights. The MTP draft head binds the same set: its block is
/// structurally a trunk block, so it reads the same objects under its own prefix.
void bind_full_attention(const family::TextGeometry& g, artifact::Binder& binder, const std::string& prefix,
                         FullAttentionPlan& out) {
    out.query_key_gate_value =
        linear(binder, prefix + "query_key_gate_value", (2 * g.query_size() + 2 * g.kv_size()), g.hidden);
    out.query_norm = device(binder, prefix + "query_norm", NumericFormat::BF16,
                            {g.head_dim});
    out.key_norm   = device(binder, prefix + "key_norm", NumericFormat::BF16,
                            {g.head_dim});
    out.output     = linear(binder, prefix + "output", g.hidden, g.query_size());
    // QSA indexer (design/INFERENCE.md, phase 4): resident on the layers this program runs;
    // the selection only engages past `dense_exact_context`.
    out.indexer.query =
        device(binder, prefix + "indexer/query", NumericFormat::BF16,
               {static_cast<std::uint64_t>(g.indexer_heads) * g.indexer_head_dim,
                g.hidden});
    out.indexer.key = device(binder, prefix + "indexer/key", NumericFormat::BF16,
                             {g.indexer_head_dim, g.hidden});
    out.indexer.query_norm_format = folded_gain_format(binder, prefix + "indexer/query_norm");
    out.indexer.key_norm_format   = folded_gain_format(binder, prefix + "indexer/key_norm");
    out.indexer.query_norm = device(binder, prefix + "indexer/query_norm", out.indexer.query_norm_format,
                                    {g.indexer_head_dim});
    out.indexer.key_norm   = device(binder, prefix + "indexer/key_norm", out.indexer.key_norm_format,
                                    {g.indexer_head_dim});
}

MoePlan bind_moe(const family::TextGeometry& g, artifact::Binder& binder, HostBankPlan& bank, const std::string& prefix,
                 family::BankPlanes planes, bool ggml_artifact) {
    // What the bank presents for each routed half. A converted artifact already stores W8
    // row-split planes, and only an explicit `Q4` asks the bank to requantise them. A
    // GGUF-native one names the file's blocks, and the bank either keeps them as they lie (the
    // gather decodes each group on its way into the pool) or turns them into planes on the way
    // into pinned memory -- which planes is per object under `Auto`, so a half stored 4-bit
    // affine becomes Q4G32AM by an exact repack and a wider one becomes W8.
    NumericFormat gate_up_format          = NumericFormat::W8G32_F16S;
    NumericFormat down_format             = NumericFormat::W8G32_F16S;
    family::BankPlanes gate_up_planes     = family::BankPlanes::Native;
    family::BankPlanes down_planes        = family::BankPlanes::Native;
    const auto routed = [&](const std::string& name, std::initializer_list<std::uint64_t> shape,
                            NumericFormat& format, family::BankPlanes& half) {
        const auto rows    = static_cast<std::int32_t>(*shape.begin());
        const auto columns = static_cast<std::int32_t>(*(shape.begin() + 1));
        const auto* stored = std::get_if<artifact::TensorDescriptor>(binder.reader().find(name));
        if (stored != nullptr && stored->format == NumericFormat::NVFP4) {
            // The NVFP4 release's experts: device resident, run by the TRT-LLM runner. The host
            // bank and its slot cache read W8 or GGML planes only, so an offload is refused
            // rather than served at a format nothing reads.
            if (binder.offloads(name) && g_layer_placement == TensorPlacement::Device) {
                throw artifact::ArtifactError(
                    name + ": NVFP4 routed experts stay on the device; serve this artifact without "
                           "--host-moe-layers or --gpu-layers");
            }
            // The load-time Marlin rewrite exists for the qwen3_5_moe binder only; here the flag would
            // leave the experts on the auto route while saying otherwise.
            if (ops::sparse_moe_route() == ops::SparseMoeRoute::Marlin) {
                throw artifact::ArtifactError(
                    name + ": --moe-route marlin is not served for this target; --moe-route w4a16 runs the "
                           "NVFP4 experts weight-only at every width");
            }
            format = NumericFormat::NVFP4;
            const artifact::ObjectHandle handle =
                artifact::bind_tensor(binder, name, NumericFormat::NVFP4, shape, g_layer_placement);
            family::require_identity_divisor(binder, handle, name, rows, columns);
            return handle;
        }
        if (!binder.offloads(name) || g_layer_placement == TensorPlacement::ValidateOnly) {
            const auto binding = artifact::bind_linear(binder, name, rows, columns, g_layer_placement);
            format = binding.format;
            return binding.object;
        }
        if (planes == family::BankPlanes::Q4 && !ggml_artifact) {
            // The requantiser reads W8 planes, which is what a converted artifact stores.
            half = family::BankPlanes::Q4;
            return host_q4(binder, bank, name, NumericFormat::W8G32_F16S, shape);
        }
        const artifact::LinearBinding binding = host_linear(binder, bank, name, rows, columns);
        format = binding.format;
        const family::BankPlanes chosen = family::bank_as_planes(
            bank.objects.back(), rows, columns, artifact::qtype_for(binding.format), planes);
        if (chosen != family::BankPlanes::Native) {
            half   = chosen;
            format = NumericFormat::W8G32_F16S; // what the bank presents to the runtime
        }
        return binding.object;
    };
    MoePlan plan{
        .router_shared_gate = device(binder, prefix + "router_shared_gate", NumericFormat::BF16,
                                     {g.experts + 1, g.hidden}),
        .routed_gate_up = routed(prefix + "routed_gate_up", {g.experts * 2 * g.intermediate, g.hidden},
                                 gate_up_format, gate_up_planes),
        .routed_down    = routed(prefix + "routed_down", {g.experts * g.hidden, g.intermediate},
                                 down_format, down_planes),
        .routed_gate_up_format = gate_up_format,
        .routed_down_format    = down_format,
        .routed_gate_up_planes = gate_up_planes,
        .routed_down_planes    = down_planes,
        .shared_gate_up = linear(binder, prefix + "shared_gate_up", 2 * static_cast<std::uint64_t>(g.shared_intermediate), static_cast<std::uint64_t>(g.hidden)),
        .shared_down =
            linear(binder, prefix + "shared_down", static_cast<std::uint64_t>(g.hidden), static_cast<std::uint64_t>(g.shared_intermediate)),
    };
    // NVFP4 carries its second level per expert per projection; the gate/up block stacks up and
    // gate, so it has two entries per expert and down one.
    if (plan.routed_gate_up_format == NumericFormat::NVFP4) {
        plan.routed_gate_up_scale =
            device(binder, prefix + "routed_gate_up_scale", NumericFormat::FP32, {2 * g.experts});
        plan.routed_gate_up_act_scale =
            device(binder, prefix + "routed_gate_up_act_scale", NumericFormat::FP32, {g.experts});
        plan.routed_gate_up_alpha =
            device(binder, prefix + "routed_gate_up_alpha", NumericFormat::FP32, {g.experts});
    }
    if (plan.routed_down_format == NumericFormat::NVFP4) {
        plan.routed_down_scale =
            device(binder, prefix + "routed_down_scale", NumericFormat::FP32, {g.experts});
        plan.routed_down_act_scale =
            device(binder, prefix + "routed_down_act_scale", NumericFormat::FP32, {g.experts});
        plan.routed_down_alpha =
            device(binder, prefix + "routed_down_alpha", NumericFormat::FP32, {g.experts});
    }
    return plan;
}

template <class T>
void read_i32_array(artifact::Binder& binder, artifact::ObjectHandle handle, std::vector<T>& out) {
    const auto bytes = binder.payload(handle).data;
    if (bytes.size() < out.size() * sizeof(std::int32_t)) {
        throw artifact::ArtifactError("PLE hash constant object is too short");
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::int32_t value = 0;
        std::memcpy(&value, bytes.data() + i * sizeof(std::int32_t), sizeof(value));
        out[i] = static_cast<T>(value);
    }
}

ops::HyperConnectionWeights load_hc(const family::TextGeometry& g, const artifact::MaterializedArtifact& backing,
                                    const HyperConnectionPlan& plan, bool with_inject) {
    ops::HyperConnectionWeights out;
    out.norm = artifact::materialized_tensor(backing, plan.norm, NumericFormat::FP32,
                                             {static_cast<std::int32_t>(g.residual)});
    out.down = artifact::materialized_linear(backing, plan.down, static_cast<std::int32_t>(g.hc_low_rank),
                                             static_cast<std::int32_t>(g.residual));
    out.up   = artifact::materialized_linear(backing, plan.up, static_cast<std::int32_t>(g.residual),
                                             static_cast<std::int32_t>(g.hc_low_rank));
    if (with_inject) {
        out.inject = artifact::materialized_weight(backing, plan.inject, NumericFormat::BF16,
                                                   static_cast<std::int32_t>(g.hc_streams),
                                                   static_cast<std::int32_t>(g.residual));
    }
    return out;
}


SparseMoePayload load_moe(const family::TextGeometry& g, const artifact::MaterializedArtifact& backing, const HostBank& bank,
                          const MoePlan& plan, ops::HyperConnectionWeights mix) {
    SparseMoePayload out;
    out.geometry = g;
    out.gate_up_planes        = plan.routed_gate_up_planes;
    out.down_planes           = plan.routed_down_planes;
    out.op.router_shared_gate = artifact::materialized_weight(
        backing, plan.router_shared_gate, NumericFormat::BF16,
        static_cast<std::int32_t>(g.experts + 1), static_cast<std::int32_t>(g.hidden));
    // Each half as the bank made it. A Q4G32AM object carries its own plane layout, so its
    // Weight holds only the mapped base pointer and shape metadata (the slot cache is then
    // mandatory: no kernel ever reads it as W8 planes -- expert_slot_weights swaps in the
    // pool's). Blocks the bank kept are read by the gather's codec; W8 planes are the pool's
    // own layout, copied straight through.
    const auto routed = [&](artifact::ObjectHandle handle, family::BankPlanes planes,
                            NumericFormat format, std::int32_t rows, std::int32_t columns) {
        if (format == NumericFormat::NVFP4) {
            return family::routed_nvfp4_weight(backing, handle, rows, columns);
        }
        if (bank.find(handle) == nullptr) {
            return artifact::materialized_weight(backing, handle, format, rows, columns);
        }
        const HostObject& object = bank.object(handle);
        if (family::bank_planes_are_affine(planes)) {
            return family::host_affine_weight(planes, object, rows, columns);
        }
        if (format != NumericFormat::W8G32_F16S) {
            return host_ggml_weight(object, format, rows, columns);
        }
        return host_w8_weight(object, rows, columns);
    };
    out.op.routed_gate_up = routed(plan.routed_gate_up, plan.routed_gate_up_planes,
                                   plan.routed_gate_up_format,
                                   static_cast<std::int32_t>(g.experts * 2 * g.intermediate),
                                   static_cast<std::int32_t>(g.hidden));
    out.op.routed_down    = routed(plan.routed_down, plan.routed_down_planes,
                                   plan.routed_down_format,
                                   static_cast<std::int32_t>(g.experts * g.hidden),
                                   static_cast<std::int32_t>(g.intermediate));
    out.op.shared_gate_up = artifact::materialized_linear(backing, plan.shared_gate_up, 2 * g.shared_intermediate,
        g.hidden);
    out.op.shared_down = artifact::materialized_linear(backing, plan.shared_down,
                                                       g.hidden, g.shared_intermediate);
    out.op.experts_per_token = g.experts_per_token;
    const auto scales = [&](const std::optional<artifact::ObjectHandle>& handle, std::int32_t count) {
        return handle.has_value()
                   ? static_cast<const float*>(
                         artifact::materialized_tensor(backing, *handle, NumericFormat::FP32, {count}).data)
                   : nullptr;
    };
    const auto experts = static_cast<std::int32_t>(g.experts);
    out.op.routed_gate_up_scale     = scales(plan.routed_gate_up_scale, 2 * experts);
    out.op.routed_gate_up_act_scale = scales(plan.routed_gate_up_act_scale, experts);
    out.op.routed_gate_up_alpha     = scales(plan.routed_gate_up_alpha, experts);
    out.op.routed_down_scale        = scales(plan.routed_down_scale, experts);
    out.op.routed_down_act_scale    = scales(plan.routed_down_act_scale, experts);
    out.op.routed_down_alpha        = scales(plan.routed_down_alpha, experts);
    out.mix                  = std::move(mix);
    if (const auto* object = bank.find(plan.routed_gate_up)) {
        out.host_gate_up = static_cast<const std::byte*>(object->host);
        out.host_down = static_cast<const std::byte*>(bank.object(plan.routed_down).host);
    }
    return out;
}

// The shortlist's ids must be distinct tokens of the tokenizer: the proposal maps a row's
// argmax back through them.
void validate_draft_ids(const artifact::Binder& binder, artifact::ObjectHandle handle,
                        const family::TextGeometry& g) {
    const auto bytes = binder.payload(handle).data;
    std::vector<bool> seen(static_cast<std::size_t>(g.token_domain), false);
    for (std::size_t i = 0; i < static_cast<std::size_t>(g.draft_vocab); ++i) {
        std::uint32_t id = 0;
        std::memcpy(&id, bytes.data() + i * sizeof(std::uint32_t), sizeof(id));
        if (id >= seen.size() || seen[id]) {
            throw artifact::ArtifactError("invalid draft-head token ids");
        }
        seen[id] = true;
    }
}

} // namespace

family::TextGeometry resolved_geometry(const artifact::Reader& reader) {
    auto geometry = family::TextGeometry::resolved_qwen4exp(reader.geometry(), reader.layer_types());
    if (!reader.dflash_geometry().empty()) {
        geometry.dflash = family::DFlashGeometry::resolved(reader.dflash_geometry(), reader.dflash_target_layers(),
                                                           geometry.hidden, geometry.layers, geometry.output_rows);
        // A tap reads the block input of the layer after it (Variant::dflash_feature): that layer
        // must exist, and must not be the PLE layer, whose prologue would run after the tap.
        for (const int layer : geometry.dflash.target_layers()) {
            if (layer + 1 >= geometry.layers || (geometry.ple_ngram && layer + 1 == geometry.ple_layer)) {
                throw artifact::ArtifactError("qwen4exp: a DFlash target layer needs an ordinary layer after it");
            }
        }
    }
    artifact::resolve_linear_storage(reader, geometry);
    return geometry;
}

ArtifactLoadPlan bind_artifact(artifact::Binder& binder, family::StartupFeatures features,
                               int stage_first, int stage_last, family::BankPlanes bank_planes,
                               LoadProgress progress) {
    const bool staged = stage_last > 0;
    ArtifactLoadPlan load_plan;
    BindingPlan& out    = load_plan.bindings;
    out.host_bank.progress = std::move(progress);
    // Required checkpoint metadata controls every shape bound below.
    out.geometry        = resolved_geometry(binder.reader());
    const auto& g = out.geometry;
    out.text_layers.resize(g.layers);
    out.ple_multipliers.resize(g.ple_ngram);
    out.ple_head_offsets.resize(g.ple_heads());
    out.ple_head_vocab_sizes.resize(g.ple_heads());
    out.frontend        = family::bind_frontend_resources(binder);
    out.features        = features;
    // Whether the artifact stores the GGUF's own blocks or W8 row-split planes: the two take
    // different routes into the bank, and only the first can become Q4G32AM without a
    // requantisation.
    const auto* routed0 = binder.reader().find("text/layers/0/mlp/routed_gate_up");
    const auto* routed0_tensor =
        routed0 != nullptr ? std::get_if<artifact::TensorDescriptor>(routed0) : nullptr;
    const bool routed_is_ggml =
        routed0_tensor != nullptr && routed0_tensor->layout == artifact::StorageLayout::GgmlBlocksV1;
    // A GGUF-native artifact's experts leave the file's block format as they enter the bank --
    // the same bank a converted artifact builds, so the gather is a copy and the host expert
    // path reads planes at memory speed. The blocks stay blocks only under
    // SUROGATE_SERVE_HOST_BANK_NATIVE=1, the A/B switch, where every miss decodes on its way
    // to the device.
    const bool keep_native = std::getenv("SUROGATE_SERVE_HOST_BANK_NATIVE") != nullptr;
    const family::BankPlanes planes =
        (routed_is_ggml && keep_native) ? family::BankPlanes::Native : bank_planes;
    out.token_embedding = linear(binder, "text/token_embedding", g.output_rows, g.hidden);

    for (std::size_t layer = 0; layer < g.layers; ++layer) {
        TextLayerPlan& target    = out.text_layers[layer];
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        target.resident = !staged || (static_cast<int>(layer) >= stage_first &&
                                      static_cast<int>(layer) < stage_last);
        g_layer_placement = target.resident ? TensorPlacement::Device : TensorPlacement::ValidateOnly;
        target.hc_attention      = bind_hc(g, binder, prefix + "hc_attn/", true);
        target.hc_mlp            = bind_hc(g, binder, prefix + "hc_ffn/", true);
        target.is_full_attention = g.layer_attends(static_cast<int>(layer));
        if (target.is_full_attention) {
            bind_full_attention(g, binder, prefix + "attention/", target.attention);
        } else {
            target.gdn.a_log   = device(binder, prefix + "gdn/a_log", NumericFormat::FP32,
                                        {g.gdn_value_heads});
            target.gdn.dt_bias = device(binder, prefix + "gdn/dt_bias", NumericFormat::FP32,
                                        {g.gdn_value_heads});
            target.gdn.convolution =
                device(binder, prefix + "gdn/convolution", NumericFormat::BF16,
                       {g.gdn_conv_kernel, g.convolution_dim()});
            target.gdn.a_b_projection =
                device(binder, prefix + "gdn/a_b_projection", NumericFormat::BF16,
                       {2 * g.gdn_value_heads, g.hidden});
            target.gdn.query_key_value_z =
                linear(binder, prefix + "gdn/query_key_value_z", (g.convolution_dim() + g.value_dim()), g.hidden);
            target.gdn.norm   = device(binder, prefix + "gdn/norm", NumericFormat::BF16,
                                       {g.gdn_value_head_dim});
            target.gdn.output = linear(binder, prefix + "gdn/output", g.hidden, g.value_dim());
        }
        target.has_ple = g.ple_ngram > 0 && static_cast<int>(layer) == g.ple_layer;
        if (target.has_ple) {
            target.ple.key   = device(binder, prefix + "ple/key", NumericFormat::BF16,
                                      {g.residual, g.ple_embed()});
            target.ple.value = device(binder, prefix + "ple/value", NumericFormat::BF16,
                                      {g.hidden, g.ple_embed()});
            target.ple.norm_key =
                device(binder, prefix + "ple/norm_key", NumericFormat::FP32, {g.residual});
            target.ple.norm_query =
                device(binder, prefix + "ple/norm_query", NumericFormat::FP32, {g.residual});
            target.ple.norm_conv =
                device(binder, prefix + "ple/norm_conv", NumericFormat::FP32, {g.residual});
            target.ple.convolution = device(binder, prefix + "ple/convolution", NumericFormat::BF16,
                                            {g.ple_conv_kernel, g.residual});
        }
        target.moe = bind_moe(g, binder, out.host_bank, prefix + "mlp/", planes, routed_is_ggml);
    }
    g_layer_placement = TensorPlacement::Device;

    out.output_mix  = bind_hc(g, binder, "text/output_hc/", false);
    out.output_head = linear(binder, "text/output_head", g.output_rows, g.hidden);

    // The shortlist draft head: rows of the output head for the most frequent tokens, which
    // `--lm-head-draft` proposes through instead of the full vocabulary. Bound whenever the
    // artifact carries it, resident only when the run asked for it.
    const bool has_draft_head = binder.has("text/draft_head");
    if (features.optimized_proposal() && (!has_draft_head || g.draft_vocab <= 0)) {
        throw std::runtime_error(
            "--lm-head-draft needs an artifact converted with a draft head (text/draft_head)");
    }
    if (has_draft_head) {
        const TensorPlacement placement =
            features.optimized_proposal() ? TensorPlacement::Device : TensorPlacement::ValidateOnly;
        out.draft_head = artifact::bind_linear(binder, "text/draft_head", g.draft_vocab, g.hidden,
                                               placement);
        out.draft_head_token_ids = artifact::bind_tensor(
            binder, "text/draft_head_token_ids", NumericFormat::I32,
            {static_cast<std::uint64_t>(g.draft_vocab)}, placement);
        validate_draft_ids(binder, out.draft_head_token_ids, g);
    }

    // The NextN draft head. Bound whenever the artifact carries one, because every object an
    // artifact holds has to be consumed by the target that reads it -- but resident only when
    // the run asked for a draft head, since it is 2.75 GB of weights that an ordinary run
    // never touches.
    out.mtp.present = binder.has("mtp/input_projection");
    if (out.mtp.present != (g.mtp_layers > 0)) {
        throw artifact::ArtifactError("MTP metadata disagrees with the stored objects");
    }
    if (out.mtp.present) {
        MtpPlan& mtp      = out.mtp;
        // ...and on a pipeline, only on the stage that runs the head: the last one.
        mtp.resident      = features.mtp() && (!staged || stage_last >= out.geometry.layers);
        g_layer_placement = mtp.resident ? TensorPlacement::Device : TensorPlacement::ValidateOnly;
        mtp.embedding_norm_format = folded_gain_format(binder, "mtp/embedding_norm");
        mtp.embedding_norm = device(binder, "mtp/embedding_norm", mtp.embedding_norm_format, {g.hidden});
        mtp.hidden_norm    = device(binder, "mtp/hidden_norm", NumericFormat::FP32, {g.residual});
        // fc_embedding and fc_hidden fused side by side, so one matmul over
        // concat(embedding_norm(e), hidden_norm(h)) is fc_embedding@e + fc_hidden@h.
        mtp.input_projection = linear(binder, "mtp/input_projection", g.hidden, 2 * g.hidden);
        mtp.layer.is_full_attention = true;
        mtp.layer.hc_attention      = bind_hc(g, binder, "mtp/layer/hc_attn/", true);
        bind_full_attention(g, binder, "mtp/layer/attention/", mtp.layer.attention);
        mtp.layer.hc_mlp = bind_hc(g, binder, "mtp/layer/hc_ffn/", true);
        mtp.layer.moe    = bind_moe(g, binder, out.host_bank, "mtp/layer/mlp/", planes, routed_is_ggml);
        mtp.head_mix     = bind_hc(g, binder, "mtp/head_hc/", false);
        g_layer_placement = TensorPlacement::Device;
    }

    if (g.ple_ngram) {
        const artifact::ObjectHandle multipliers =
            artifact::bind_tensor(binder, "text/ple/multipliers", NumericFormat::I32,
                                  {2 * g.ple_ngram}, TensorPlacement::ValidateOnly);
        const artifact::ObjectHandle offsets =
            artifact::bind_tensor(binder, "text/ple/head_offsets", NumericFormat::I32,
                                  {g.ple_heads()}, TensorPlacement::ValidateOnly);
        const artifact::ObjectHandle vocab_sizes =
            artifact::bind_tensor(binder, "text/ple/head_vocab_sizes", NumericFormat::I32,
                                  {g.ple_heads()}, TensorPlacement::ValidateOnly);
        std::vector<std::uint32_t> halves(2 * g.ple_ngram);
        read_i32_array(binder, multipliers, halves);
        for (int i = 0; i < g.ple_ngram; ++i) {
            out.ple_multipliers[static_cast<std::size_t>(i)] =
                static_cast<std::uint64_t>(halves[static_cast<std::size_t>(2 * i)]) |
                (static_cast<std::uint64_t>(halves[static_cast<std::size_t>(2 * i + 1)]) << 32U);
        }
        read_i32_array(binder, offsets, out.ple_head_offsets);
        read_i32_array(binder, vocab_sizes, out.ple_head_vocab_sizes);
        std::int64_t previous_end = 0;
        for (int head = 0; head < g.ple_heads(); ++head) {
            const std::int64_t offset = out.ple_head_offsets[head];
            const std::int64_t count = out.ple_head_vocab_sizes[head];
            if (offset < previous_end || count <= 0 || offset + count > g.ple_table_rows) {
                throw artifact::ArtifactError("PLE hash ranges overlap or exceed the stored table");
            }
            previous_end = offset + count;
        }

        const std::array<std::uint64_t, 2> table_shape = {
            static_cast<std::uint64_t>(g.ple_table_rows), static_cast<std::uint64_t>(g.ple_head_dim)};
        if (binder.has("text/ple/table.fp8")) {
            // The release's FP8 codes with one BF16 multiplier per row (converter --ple-table fp8).
            out.ple_table = artifact::bind_tensor(
                binder, "text/ple/table.fp8", NumericFormat::FP8_E4M3FN_ROW_BF16S,
                {table_shape[0], table_shape[1]}, TensorPlacement::ValidateOnly);
            const artifact::RowScaleGeometry geometry =
                artifact::row_scale_geometry(NumericFormat::FP8_E4M3FN_ROW_BF16S, table_shape);
            const auto payload = binder.payload(out.ple_table).data;
            if (payload.size() != geometry.encoded_bytes) {
                throw artifact::ArtifactError("PLE table has " + std::to_string(payload.size()) +
                                              " bytes, expected " + std::to_string(geometry.encoded_bytes));
            }
            out.ple_table_format       = ops::NgramPleTableFormat::Fp8RowBf16;
            out.ple_table_scale_offset = static_cast<std::int64_t>(geometry.scale_plane_offset);
            out.host_bank.objects.push_back(shared_table_plan(binder, out.ple_table, "text/ple/table.fp8"));
        } else {
            // A tensor rather than a raw resource: as IQ4_NL blocks it is describable, so the artifact
            // points at the GGUF's 28.8 GB instead of copying them.
            out.ple_table = artifact::bind_tensor(
                binder, "text/ple/table.iq4nl", NumericFormat::IQ4_NL,
                {table_shape[0], table_shape[1]}, TensorPlacement::ValidateOnly);
            const auto payload = binder.payload(out.ple_table).data;
            const std::uint64_t expected = static_cast<std::uint64_t>(g.ple_table_rows) *
                                           g.ple_table_row_bytes();
            if (payload.size() != expected) {
                throw artifact::ArtifactError("PLE table has " + std::to_string(payload.size()) +
                                              " bytes, expected " + std::to_string(expected));
            }
            out.host_bank.objects.push_back(shared_table_plan(binder, out.ple_table, "text/ple/table.iq4nl"));
        }

    }

    // Optional tower dimensions are declared separately in the artifact.
    out.has_vision = binder.has("vision/patch_embedding");
    if (!out.has_vision && features.vision) {
        throw std::runtime_error(
            "flash-next: --vision was requested but this artifact carries no vision tower "
            "(it was converted from a source that has none)");
    }
    if (out.has_vision) {
        out.vision_geometry = family::VisionGeometry::resolved(binder.reader().vision_geometry());
        const auto& vg = out.vision_geometry;
        if (vg.output_hidden != g.hidden) { throw artifact::ArtifactError("vision output width disagrees with text"); }
        const artifact::TensorPlacement vision_placement =
            features.vision ? artifact::TensorPlacement::Device
                            : artifact::TensorPlacement::ValidateOnly;
        out.vision_backbone =
            family::bind_vision_backbone(binder, vision_placement, vg);
        out.vision_merger_input =
            family::bind_vision_merger_input(binder, vision_placement, vg);
        out.vision_merger_fc2 = artifact::bind_linear(
            binder, "vision/merger/fc2", g.hidden, vg.merger_hidden(), vision_placement);
        out.vision_merger_fc2_bias =
            artifact::bind_tensor(binder, "vision/merger/fc2_bias", artifact::NumericFormat::BF16,
                                  {g.hidden}, vision_placement);
        out.vision_merger_norm =
            family::bind_vision_merger_norm(binder, vision_placement, vg);
    }

    out.has_dflash = g.dflash.layers > 0;
    out.dflash     = family::bind_dflash(binder, g, features);

    load_plan.materialization = binder.finish();
    for (auto& object : out.host_bank.objects) {
        object.artifact_instance = binder.reader().instance_id();
    }
    auto layer_bank = family::collect_host_bank(binder, load_plan.materialization);
    out.host_bank.objects.insert(out.host_bank.objects.end(),
                                 std::make_move_iterator(layer_bank.objects.begin()),
                                 std::make_move_iterator(layer_bank.objects.end()));
    return load_plan;
}

/// One full-attention block's weights, out of the artifact and into the runtime view. The
/// NextN draft head loads through here too: its block is a trunk block, so it is the same
/// statements over the same objects.
void load_full_attention(const family::TextGeometry& g, artifact::MaterializedArtifact& backing, const FullAttentionPlan& attention,
                         ops::HyperConnectionWeights mix_attn, FullAttentionWeights& target) {
    target.projection.geometry = g;
    target.projection.mix                  = std::move(mix_attn);
    target.projection.query_key_gate_value = artifact::materialized_linear(backing, attention.query_key_gate_value,
        (2 * g.query_size() + 2 * g.kv_size()), static_cast<std::int32_t>(g.hidden));
    target.query_norm = artifact::materialized_tensor(backing, attention.query_norm,
                                                      NumericFormat::BF16, {g.head_dim});
    target.key_norm   = artifact::materialized_tensor(backing, attention.key_norm,
                                                      NumericFormat::BF16, {g.head_dim});
    target.projection.indexer.query = artifact::materialized_weight(
        backing, attention.indexer.query, NumericFormat::BF16,
        static_cast<std::int32_t>(g.indexer_heads) * g.indexer_head_dim,
        static_cast<std::int32_t>(g.hidden));
    target.projection.indexer.key = artifact::materialized_weight(
        backing, attention.indexer.key, NumericFormat::BF16, g.indexer_head_dim,
        static_cast<std::int32_t>(g.hidden));
    target.projection.indexer.query_norm = artifact::materialized_tensor(
        backing, attention.indexer.query_norm, attention.indexer.query_norm_format, {g.indexer_head_dim});
    target.projection.indexer.key_norm = artifact::materialized_tensor(
        backing, attention.indexer.key_norm, attention.indexer.key_norm_format, {g.indexer_head_dim});
    target.output = artifact::materialized_linear(backing, attention.output,
                                                  static_cast<std::int32_t>(g.hidden),
                                                  g.query_size());
}

LoadedModelData::LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)), host_bank(HostBank::shared(plan.host_bank)) {
    host_bank->attach(backing);
    // The layer storage is sized here, not by the type: the counts come from the
    // geometry these weights were bound against.
    const auto& g = plan.geometry;
    runtime.geometry = g;
    const auto full_count = std::count_if(plan.text_layers.begin(), plan.text_layers.end(),
                                         [](const auto& layer) { return layer.is_full_attention; });
    runtime.full_layers.resize(full_count);
    runtime.gdn_layers.resize(g.layers - full_count);
    frontend = family::take_frontend_resources(backing, plan.frontend);

    runtime.weights_arena   = &backing.device_arena();
    runtime.features        = plan.features;
    if (plan.features.vision) {
        const auto& vg = plan.vision_geometry;
        runtime.vision_geometry = vg;
        auto& vision = runtime.vision.emplace();
        vision.common = family::materialize_vision_common(
            backing, plan.vision_backbone, plan.vision_merger_input, plan.vision_merger_norm, vg);
        vision.merger_fc2 = artifact::materialized_linear(backing, plan.vision_merger_fc2,
                                                          vg.output_hidden, vg.merger_hidden());
        vision.merger_fc2_bias = artifact::materialized_tensor(backing, plan.vision_merger_fc2_bias,
                                                               NumericFormat::BF16, {g.hidden});
    }
    runtime.token_embedding = artifact::materialized_linear(backing, plan.token_embedding, static_cast<std::int32_t>(g.output_rows),
        static_cast<std::int32_t>(g.hidden));

    std::size_t full_index = 0;
    std::size_t gdn_index  = 0;
    for (std::size_t layer = 0; layer < g.layers; ++layer) {
        const TextLayerPlan& source = plan.text_layers[layer];
        if (!source.resident) { // another stage's layer: keep the index bookkeeping only
            if (source.is_full_attention) { ++full_index; } else { ++gdn_index; }
            continue;
        }
        ops::HyperConnectionWeights mix_attn = load_hc(g, backing, source.hc_attention, true);
        ops::HyperConnectionWeights mix_mlp  = load_hc(g, backing, source.hc_mlp, true);
        if (source.is_full_attention) {
            FullAttentionWeights& target = runtime.full_layers.at(full_index++);
            load_full_attention(g, backing, source.attention, std::move(mix_attn), target);
            target.post_mixer = load_moe(g, backing, *host_bank, source.moe, std::move(mix_mlp));
            target.post_mixer.layer = static_cast<std::int32_t>(layer);
        } else {
            GdnWeights& target = runtime.gdn_layers.at(gdn_index++);
            target.projection.geometry = g;
            target.projection.a_log =
                artifact::materialized_tensor(backing, source.gdn.a_log, NumericFormat::FP32,
                                              {g.gdn_value_heads});
            target.projection.dt_bias =
                artifact::materialized_tensor(backing, source.gdn.dt_bias, NumericFormat::FP32,
                                              {g.gdn_value_heads});
            target.convolution = artifact::materialized_tensor(
                backing, source.gdn.convolution, NumericFormat::BF16,
                {g.convolution_dim(), g.gdn_conv_kernel});
            target.projection.a_b_projection = artifact::materialized_weight(
                backing, source.gdn.a_b_projection, NumericFormat::BF16,
                2 * g.gdn_value_heads, static_cast<std::int32_t>(g.hidden));
            target.projection.query_key_value_z = artifact::materialized_linear(backing, source.gdn.query_key_value_z,
                (g.convolution_dim() + g.value_dim()), static_cast<std::int32_t>(g.hidden));
            target.projection.mix = std::move(mix_attn);
            target.norm = artifact::materialized_tensor(backing, source.gdn.norm, NumericFormat::BF16,
                                                        {g.gdn_value_head_dim});
            target.output = artifact::materialized_linear(backing, source.gdn.output,
                static_cast<std::int32_t>(g.hidden), static_cast<std::int32_t>(g.value_dim()));
            target.post_mixer = load_moe(g, backing, *host_bank, source.moe, std::move(mix_mlp));
            target.post_mixer.layer = static_cast<std::int32_t>(layer);
        }
        if (source.has_ple) {
            PleWeights& ple = runtime.ple;
            ple.layer       = static_cast<int>(layer);
            ple.op.key      = artifact::materialized_weight(backing, source.ple.key,
                                                            NumericFormat::BF16,
                                                            static_cast<std::int32_t>(g.residual),
                                                            g.ple_embed());
            ple.op.value    = artifact::materialized_weight(backing, source.ple.value,
                                                            NumericFormat::BF16,
                                                            static_cast<std::int32_t>(g.hidden),
                                                            g.ple_embed());
            ple.op.norm_key = artifact::materialized_tensor(backing, source.ple.norm_key,
                                                            NumericFormat::FP32,
                                                            {static_cast<std::int32_t>(g.residual)});
            ple.op.norm_query = artifact::materialized_tensor(
                backing, source.ple.norm_query, NumericFormat::FP32,
                {static_cast<std::int32_t>(g.residual)});
            ple.op.norm_conv = artifact::materialized_tensor(
                backing, source.ple.norm_conv, NumericFormat::FP32,
                {static_cast<std::int32_t>(g.residual)});
            ple.op.convolution = artifact::materialized_tensor(
                backing, source.ple.convolution, NumericFormat::BF16,
                {static_cast<std::int32_t>(g.residual), g.ple_conv_kernel});
        }
    }
    if (full_index != runtime.full_layers.size() || gdn_index != runtime.gdn_layers.size()) {
        throw std::logic_error("qwen4exp text topology binding is incomplete");
    }

    // The NextN draft head. Its block loads through the trunk's own loader, because it is a
    // trunk block; only the fold on the way in and the mixer on the way out are its own.
    runtime.mtp_head.present = plan.mtp.present && plan.mtp.resident;
    if (runtime.mtp_head.present) {
        MtpHeadWeights& head = runtime.mtp_head;
        head.embedding_norm  = artifact::materialized_tensor(
            backing, plan.mtp.embedding_norm, plan.mtp.embedding_norm_format,
            {static_cast<std::int32_t>(g.hidden)});
        head.hidden_norm = artifact::materialized_tensor(
            backing, plan.mtp.hidden_norm, NumericFormat::FP32,
            {static_cast<std::int32_t>(g.residual)});
        head.input_projection = artifact::materialized_linear(backing, plan.mtp.input_projection,
            static_cast<std::int32_t>(g.hidden), static_cast<std::int32_t>(2 * g.hidden));
        head.head_mix = load_hc(g, backing, plan.mtp.head_mix, false);
        load_full_attention(g, backing, plan.mtp.layer.attention,
                            load_hc(g, backing, plan.mtp.layer.hc_attention, true),
                            runtime.mtp_block);
        runtime.mtp_block.post_mixer =
            load_moe(g, backing, *host_bank, plan.mtp.layer.moe,
                     load_hc(g, backing, plan.mtp.layer.hc_mlp, true));
        // The head's own expert bank, past the trunk's layers: the slot cache keys on this.
        runtime.mtp_block.post_mixer.layer = static_cast<std::int32_t>(g.layers);
    }

    runtime.output_mix  = load_hc(g, backing, plan.output_mix, false);
    runtime.output_head = artifact::materialized_linear(backing, plan.output_head,
                                                        static_cast<std::int32_t>(g.output_rows),
                                                        static_cast<std::int32_t>(g.hidden));
    if (plan.features.dflash()) {
        runtime.dflash = family::materialize_dflash(plan.dflash, backing, g);
    }
    if (plan.features.optimized_proposal()) {
        auto& proposal     = runtime.optimized_proposal.emplace();
        proposal.head      = artifact::materialized_linear(backing, plan.draft_head, g.draft_vocab,
                                                           static_cast<std::int32_t>(g.hidden));
        proposal.token_ids = artifact::materialized_tensor(backing, plan.draft_head_token_ids,
                                                           NumericFormat::I32, {g.draft_vocab});
    }

    if (g.ple_ngram) {
        PleWeights& ple = runtime.ple;
        ple.hash.ngram  = g.ple_ngram;
        ple.hash.heads  = g.ple_heads();
        ple.hash.eos_token = g.ple_eos_token;
        for (int i = 0; i < g.ple_ngram; ++i) {
            ple.hash.multipliers[i] = plan.ple_multipliers[static_cast<std::size_t>(i)];
        }
        for (int h = 0; h < g.ple_heads(); ++h) {
            ple.hash.head_offsets[h]     = plan.ple_head_offsets[static_cast<std::size_t>(h)];
            ple.hash.head_vocab_sizes[h] = plan.ple_head_vocab_sizes[static_cast<std::size_t>(h)];
        }
        const HostObject& table = host_bank->object(plan.ple_table);
        ple.table.rows          = table.device;
        ple.table.row_count     = g.ple_table_rows;
        ple.table.format        = plan.ple_table_format;
        ple.table.row_bytes     = plan.ple_table_format == ops::NgramPleTableFormat::Fp8RowBf16
                                      ? g.ple_head_dim
                                      : g.ple_table_row_bytes();
        ple.table.head_dim      = g.ple_head_dim;
        ple.table.scale_plane_offset = plan.ple_table_scale_offset;
    }
}

} // namespace sinfer::targets::qwen4exp::detail
