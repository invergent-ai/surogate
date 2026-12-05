#include "api/ops/lora_store.h"
#include "api/ops/linear_swiglu.h"
#include "api/ops/silu_mul.h"
#include "api/ops/lora_router.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "api/ops/sparse_moe.h"

#include "core/device.h"
#include "core/nvtx.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"
#include "ops/sparse_moe/fp8_sm90/fp8_moe_sm90.h"
#include "ops/sparse_moe/marlin/sparse_moe_nvfp4.h"
#include "ops/sparse_moe/trtllm/trtllm_moe.h"
#include "ops/linear/marlin/marlin_nvfp4.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sinfer::ops {
namespace {

struct AddressRange {
    std::uintptr_t begin = 0;
    std::uintptr_t end   = 0;
    std::string name;
};

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

AddressRange address_range(const void* pointer, std::size_t bytes, std::string name) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument("sparse_moe: " + name + " storage must be non-empty");
    }
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error("sparse_moe: " + name + " address range overflows");
    }
    return {begin, begin + bytes, std::move(name)};
}

void require_disjoint(const std::vector<AddressRange>& ranges) {
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        for (std::size_t j = i + 1; j < ranges.size(); ++j) {
            if (ranges[i].begin < ranges[j].end && ranges[j].begin < ranges[i].end) {
                throw std::invalid_argument("sparse_moe: " + ranges[i].name + " overlaps " +
                                            ranges[j].name);
            }
        }
    }
}

std::int32_t require_tensor(const Tensor& tensor, std::int32_t hidden, const char* name) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != hidden || tensor.ne[1] < 1 ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        tensor.data == nullptr || !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid ") + name);
    }
    return tensor.ne[1];
}

/// How wide a stored row is for `layout`, against how wide the math reads.
///
/// `row-split-k128-v1` pads K up to 128 (`row_split_geometry`), so a weight of width 704 is
/// stored 768 wide and its `padded_shape[1]` says so. Every mixture registered before Gemma 4
/// had expert widths that were multiples of 128, so the two always coincided and this check
/// could compare `padded_shape[1]` to `k` directly. The GGML superblock and NVFP4 layouts store
/// K exactly and keep the two equal.
std::int32_t stored_columns(QuantLayout layout, std::int32_t k) {
    if (layout != QuantLayout::RowSplit) { return k; }
    return static_cast<std::int32_t>(round_up<std::int64_t>(k, 128));
}

void require_matrix_metadata(const Weight& weight, std::int32_t n, std::int32_t k,
                             const char* name) {
    if (weight.ndim != 2 || weight.n != n || weight.k != k || weight.shape[0] != n ||
        weight.shape[1] != k || weight.shape[2] != 1 || weight.shape[3] != 1 ||
        weight.padded_shape[0] != n ||
        weight.padded_shape[1] != stored_columns(weight.layout, k) ||
        weight.padded_shape[2] != 1 || weight.padded_shape[3] != 1) {
        throw std::invalid_argument(std::string("sparse_moe: invalid shape for ") + name);
    }
}

void require_router(const Weight& weight, const SparseMoeGeometry& geometry,
                    std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, geometry.router_rows(), geometry.hidden, "router_shared_gate");
    const std::size_t bytes = static_cast<std::size_t>(geometry.router_rows()) * geometry.hidden * 2;
    if (weight.qtype != QType::BF16_CTRL || weight.layout != QuantLayout::Contiguous ||
        weight.qdata == nullptr || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.payload_bytes < bytes || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(
            "sparse_moe: router_shared_gate must be aligned contiguous BF16");
    }
    ranges.push_back(address_range(weight.qdata, bytes, "router_shared_gate"));
}

struct QuantGeometry {
    std::int32_t group_size;
    std::size_t code_bytes_per_group;
    std::size_t high_bytes_per_group;
    std::size_t scale_bytes_per_group = 2;      // fp16 for the row-split codecs
    QuantLayout layout                = QuantLayout::RowSplit;
    DType scale_dtype                 = DType::FP16;
};

QuantGeometry quant_geometry(QType qtype) {
    switch (qtype) {
    case QType::Q4G64_F16S:
        return {64, 32, 0};
    case QType::Q5G64_F16S:
        return {64, 32, 8};
    case QType::Q6G64_F16S:
        return {64, 32, 16};
    case QType::W8G32_F16S:
        return {32, 32, 0};
    case QType::NVFP4:
        // Sixteen values per group, two per code byte, one e4m3 scale byte, and the dense
        // block-scale tiling rather than row-split.
        return {16, 8, 0, 1, QuantLayout::BlockScaleK16M128x4, DType::FP8_E4M3FN};
    default:
        break;
    }
    // A GGML block carries its scales inside itself, so there is one plane and its "code bytes"
    // are the whole block. Both numbers come from the block vocabulary rather than a second
    // table here, so a format the kernels read is a format this accepts.
    if (detail::ggml::is_ggml_qtype(qtype)) {
        const auto type = detail::ggml::ggml_type_for(qtype);
        return {detail::ggml::block_values(type), detail::ggml::block_bytes(type), 0, 0,
                QuantLayout::GgmlBlocks, DType::FP16};
    }
    throw std::invalid_argument("sparse_moe: unsupported quantized weight format");
}

void require_quantized(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                       std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, n, k, name);
    const QuantGeometry geometry = quant_geometry(weight.qtype);
    // The planes are sized and addressed by what the layout *stores*, which is the padded width
    // where the layout pads. Sizing them from `k` would under-count the payload -- so the
    // capacity check would pass on a truncated buffer -- and would hand the overlap check a
    // range shorter than the one the kernels read.
    const std::size_t stored           = static_cast<std::size_t>(stored_columns(weight.layout, k));
    const std::size_t groups           = static_cast<std::size_t>(n) * stored / geometry.group_size;
    const std::size_t code_bytes       = groups * geometry.code_bytes_per_group;
    const std::size_t high_bytes       = groups * geometry.high_bytes_per_group;
    const std::size_t scale_bytes      = groups * geometry.scale_bytes_per_group;
    const std::size_t required_payload = code_bytes + high_bytes + scale_bytes;
    // A superblock format keeps its scales inside the block, so it has no scale plane to check.
    const bool needs_scale_plane = geometry.scale_bytes_per_group != 0;
    if (weight.layout != geometry.layout || weight.scale_dtype != geometry.scale_dtype ||
        weight.group_size != static_cast<std::uint32_t>(geometry.group_size) ||
        weight.group != geometry.group_size || weight.qdata == nullptr ||
                (needs_scale_plane && (weight.scales == nullptr || !aligned_to(weight.scales, 16))) ||
        weight.payload_bytes < required_payload || weight.high_plane_bytes < high_bytes ||
        !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid quantized ") + name);
    }
    if ((high_bytes == 0 && weight.qhigh != nullptr) ||
        (high_bytes != 0 && (weight.qhigh == nullptr || !aligned_to(weight.qhigh, 16)))) {
        throw std::invalid_argument(std::string("sparse_moe: invalid high plane for ") + name);
    }
    ranges.push_back(address_range(weight.qdata, code_bytes, std::string(name) + " code"));
    if (high_bytes != 0) {
        ranges.push_back(address_range(weight.qhigh, high_bytes, std::string(name) + " high"));
    }
    if (needs_scale_plane) {
        ranges.push_back(address_range(weight.scales, scale_bytes, std::string(name) + " scales"));
    }
}

/// A block-scaled FP8 matrix as `artifact::materialized_linear` describes one: [n, k] E4M3 codes,
/// then one FP32 scale per 128 x 128 block, [n / 128, k / 128] row-major. Stacked experts are a
/// whole number of blocks each, so expert e's rows and scales are contiguous runs.
void require_fp8_block(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                       std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, n, k, name);
    const std::size_t code_bytes  = static_cast<std::size_t>(n) * k;
    const std::size_t scale_bytes = static_cast<std::size_t>(n / 128) * (k / 128) * sizeof(float);
    const auto* codes  = static_cast<const std::byte*>(weight.qdata);
    const auto* scales = static_cast<const std::byte*>(weight.scales);
    if (n % 128 != 0 || k % 128 != 0 || weight.layout != QuantLayout::Fp8Block128 ||
        weight.scale_dtype != DType::FP32 || weight.scale_ne[0] != 128 || weight.scale_ne[1] != 128 ||
        weight.qdata == nullptr || weight.scales == nullptr || weight.qhigh != nullptr ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 16) || scales < codes + code_bytes ||
        weight.payload_bytes < static_cast<std::size_t>(scales - codes) + scale_bytes) {
        throw std::invalid_argument(std::string("sparse_moe: invalid block-FP8 ") + name);
    }
    ranges.push_back(address_range(weight.qdata, code_bytes, std::string(name) + " code"));
    ranges.push_back(address_range(weight.scales, scale_bytes, std::string(name) + " scales"));
}

/// A weight-only NVFP4 matrix as the Marlin route reads it: rewritten into Marlin tiles at load
/// (its code and scale planes keep the stored sizes), with one global scale per row block.
void require_nvfp4_marlin(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                          std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, n, k, name);
    if (!detail::nvfp4_marlin_ready(weight) || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: ") + name +
                                    " is NVFP4_A16 but was not rewritten into Marlin tiles at load");
    }
    ranges.push_back(address_range(weight.qdata, static_cast<std::size_t>(n) * k / 2,
                                   std::string(name) + " code"));
    ranges.push_back(address_range(weight.scales, static_cast<std::size_t>(n) * k / 16,
                                   std::string(name) + " scales"));
}

/// The weight-only NVFP4 profile: both routed banks and the shared expert NVFP4_A16 in Marlin
/// tiles, served at every width by `sparse_moe_nvfp4`. The stored per-expert multipliers may
/// ride along (the adoption read them); the W4A4 runner's activation scales may not.
void validate_nvfp4_marlin_weights(const SparseMoeWeights& weights,
                                   const SparseMoeGeometry& geometry,
                                   std::vector<AddressRange>& ranges) {
    require_router(weights.router_shared_gate, geometry, ranges);
    if (!detail::sparse_moe_nvfp4_geometry(geometry)) {
        throw std::invalid_argument(
            "sparse_moe: the weight-only NVFP4 route serves the softmax top-8 of 256 SiLU experts "
            "with a gated shared expert, on widths that are multiples of 128");
    }
    if (weights.router_bias != nullptr || weights.per_expert_scale != nullptr ||
        weights.slot_of_expert != nullptr || weights.routed_gate_up_act_scale != nullptr ||
        weights.routed_gate_up_alpha != nullptr || weights.routed_down_act_scale != nullptr ||
        weights.routed_down_alpha != nullptr) {
        throw std::invalid_argument(
            "sparse_moe: weight-only NVFP4 experts take no router bias, per-expert scale, expert "
            "slot pool, or activation scales");
    }
    require_nvfp4_marlin(weights.routed_gate_up, geometry.routed_gate_rows(), geometry.hidden,
                         "routed_gate_up", ranges);
    require_nvfp4_marlin(weights.routed_down, geometry.routed_down_rows(), geometry.intermediate,
                         "routed_down", ranges);
    if (geometry.has_shared() && weights.shared_gate_up.qtype == QType::NVFP4_A16) {
        require_nvfp4_marlin(weights.shared_gate_up, geometry.shared_rows(), geometry.hidden,
                             "shared_gate_up", ranges);
        require_nvfp4_marlin(weights.shared_down, geometry.hidden, geometry.shared_intermediate,
                             "shared_down", ranges);
    } else if (geometry.has_shared()) {
        // A checkpoint rewritten at load (--moe-route marlin) keeps its shared expert as stored;
        // the route runs it on that format's own kernels.
        require_quantized(weights.shared_gate_up, geometry.shared_rows(), geometry.hidden,
                          "shared_gate_up", ranges);
        require_quantized(weights.shared_down, geometry.hidden, geometry.shared_intermediate,
                          "shared_down", ranges);
    }
}

void validate_weights(const SparseMoeWeights& weights, const SparseMoeGeometry& geometry,
                      std::vector<AddressRange>& ranges) {
    if (detail::sparse_moe_nvfp4_profile(weights.routed_gate_up.qtype, weights.routed_down.qtype)) {
        validate_nvfp4_marlin_weights(weights, geometry, ranges);
        return;
    }
    if (weights.routed_gate_up.qtype == QType::NVFP4_A16 || weights.routed_down.qtype == QType::NVFP4_A16) {
        throw std::invalid_argument(
            "sparse_moe: weight-only NVFP4 routed experts need both gate/up and down NVFP4_A16");
    }
    require_router(weights.router_shared_gate, geometry, ranges);
    const auto is_ggml_k = [](QType qtype) { return detail::ggml::is_ggml_qtype(qtype); };
    const bool fp8_routed =
        detail::sparse_moe_routed_fp8_profile(weights.routed_gate_up.qtype, weights.routed_down.qtype);
    if ((weights.routed_gate_up.qtype == QType::FP8_E4M3FN_BLK128_F32S ||
         weights.routed_down.qtype == QType::FP8_E4M3FN_BLK128_F32S) && !fp8_routed) {
        throw std::invalid_argument(
            "sparse_moe: block-FP8 routed experts need both gate/up and down in block FP8");
    }
    if (fp8_routed) {
        // Narrow rounds read the codes on the decode and small-T kernels, but any round can be
        // wide, and the wide ones have only Hopper's grouped GEMM.
        if (!detail::fp8_moe_sm90::available()) {
            throw std::invalid_argument(
                "sparse_moe: block-FP8 routed experts run on Hopper only (an H100 or H200 with a "
                "build that includes sm_90a); convert the checkpoint to the groupwise-int profile "
                "for other GPUs");
        }
        if (!detail::fp8_moe_sm90::supports(detail::fp8_geometry(geometry))) {
            throw std::invalid_argument(
                "sparse_moe: block-FP8 routed experts need hidden and intermediate widths that "
                "are multiples of 128");
        }
        if (weights.slot_of_expert != nullptr) {
            throw std::invalid_argument(
                "sparse_moe: block-FP8 routed experts do not take an expert slot pool");
        }
    } else if (weights.routed_gate_up.qtype != QType::Q4G64_F16S &&
        weights.routed_gate_up.qtype != QType::W8G32_F16S &&
        weights.routed_gate_up.qtype != QType::NVFP4 && !is_ggml_k(weights.routed_gate_up.qtype)) {
        throw std::invalid_argument(
            "sparse_moe: routed_gate_up must be Q4, W8, NVFP4, block FP8, or a GGML K-quant");
    }
    if (!fp8_routed && weights.routed_down.qtype != QType::Q5G64_F16S &&
        weights.routed_down.qtype != QType::Q6G64_F16S &&
        weights.routed_down.qtype != QType::W8G32_F16S &&
        weights.routed_down.qtype != QType::NVFP4 && !is_ggml_k(weights.routed_down.qtype)) {
        throw std::invalid_argument(
            "sparse_moe: routed_down must be Q5, Q6, W8, NVFP4, block FP8, or a GGML K-quant");
    }
    if (geometry.gating == SparseMoeGating::SigmoidBiasTopK) {
        if (weights.router_bias == nullptr) {
            throw std::invalid_argument(
                "sparse_moe: a sigmoid router selects on the score plus a per-expert bias and "
                "cannot rank without it");
        }
        ranges.push_back(address_range(weights.router_bias,
                                       static_cast<std::size_t>(geometry.experts) * sizeof(float),
                                       "router_bias"));
    } else if (weights.router_bias != nullptr) {
        throw std::invalid_argument(
            "sparse_moe: this mixture's router is a softmax over the logits and has no bias to "
            "rank with; passing one means the caller expects a router this geometry is not");
    }
    if (geometry.per_expert_scaled) {
        if (weights.per_expert_scale == nullptr) {
            throw std::invalid_argument(
                "sparse_moe: this mixture scales its renormalised routing weights by a learned "
                "per-expert vector and cannot weight its winners without it");
        }
        ranges.push_back(address_range(weights.per_expert_scale,
                                       static_cast<std::size_t>(geometry.experts) * sizeof(float),
                                       "per_expert_scale"));
    } else if (weights.per_expert_scale != nullptr) {
        // Not a harmless extra pointer: nothing would read it, so the round would weight its
        // experts by the checkpoint's routing weights alone and say nothing about the tensor it
        // ignored.
        throw std::invalid_argument(
            "sparse_moe: this mixture's router has no per-expert scale; passing one means the "
            "caller expects a router this geometry is not");
    }
    if (geometry.has_shared()) {
        // The native route computes the shared expert with the general projections: GGML blocks,
        // or a release's own BF16 (cuBLASLt), each rounded to BF16 before the routing kernels gate
        // and add it -- the shared MLP as the reference runtimes compute it.
        const bool ggml_pair = detail::ggml::is_ggml_qtype(weights.shared_gate_up.qtype) &&
                               detail::ggml::is_ggml_qtype(weights.shared_down.qtype);
        const bool bf16_pair = weights.shared_gate_up.qtype == QType::BF16_CTRL &&
                               weights.shared_down.qtype == QType::BF16_CTRL;
        if (detail::native_shared(weights) &&
            ((!ggml_pair && !bf16_pair) ||
             geometry.activation != GatedActivation::Silu || geometry.swiglu_limit != 0)) {
            throw std::invalid_argument("sparse_moe: shared weights require paired W8, BF16 or GGML SwiGLU projections");
        }
    } else if (weights.shared_gate_up.qdata != nullptr || weights.shared_down.qdata != nullptr) {
        // A routed-only geometry with shared weights attached is a caller that thinks this
        // mixture has an always-on expert. Nothing downstream would read them, so the round
        // would come out missing a path and say nothing.
        throw std::invalid_argument(
            "sparse_moe: this geometry routes every token, so it must carry no shared weights");
    }
    // NVFP4's second level is not optional: the checkpoint's per-expert global scale spans 3-7x
    // across the experts of one layer, so a missing array is not a small error but a per-expert
    // gain of the wrong size — and it would be silent. Fail here instead.
    if ((weights.routed_gate_up.qtype == QType::NVFP4) != (weights.routed_gate_up_scale != nullptr)) {
        throw std::invalid_argument(
            "sparse_moe: routed_gate_up_scale is required for NVFP4 and rejected otherwise");
    }
    if ((weights.routed_down.qtype == QType::NVFP4) != (weights.routed_down_scale != nullptr)) {
        throw std::invalid_argument(
            "sparse_moe: routed_down_scale is required for NVFP4 and rejected otherwise");
    }
    // The NVFP4 routed profile is served by the vendored W4A4 runner, which also quantises the
    // activations, so it needs the checkpoint's per-expert activation scale and the matching
    // epilogue alpha. Both are as load-bearing as the weight scale and equally silent if absent.
    {
        const bool nvfp4_routed = weights.routed_gate_up.qtype == QType::NVFP4 &&
                                  weights.routed_down.qtype == QType::NVFP4;
        const bool present = weights.routed_gate_up_act_scale != nullptr &&
                             weights.routed_gate_up_alpha != nullptr &&
                             weights.routed_down_act_scale != nullptr &&
                             weights.routed_down_alpha != nullptr;
        const bool any = weights.routed_gate_up_act_scale != nullptr ||
                         weights.routed_gate_up_alpha != nullptr ||
                         weights.routed_down_act_scale != nullptr ||
                         weights.routed_down_alpha != nullptr;
        if (nvfp4_routed ? !present : any) {
            throw std::invalid_argument(
                "sparse_moe: the four routed activation-scale and alpha arrays are required for "
                "NVFP4 routed experts and rejected otherwise");
        }
        if (nvfp4_routed && !detail::trtllm_moe::available()) {
            throw std::invalid_argument(
                "sparse_moe: NVFP4 routed experts need the TRT-LLM MoE runner, which this build "
                "does not contain (it needs the sm_120a architecture)");
        }
    }
    if (fp8_routed) {
        require_fp8_block(weights.routed_gate_up, geometry.routed_gate_rows(), geometry.hidden,
                          "routed_gate_up", ranges);
        require_fp8_block(weights.routed_down, geometry.routed_down_rows(), geometry.intermediate,
                          "routed_down", ranges);
    } else if (weights.slot_of_expert == nullptr) {
        require_quantized(weights.routed_gate_up, geometry.routed_gate_rows(), geometry.hidden,
                          "routed_gate_up", ranges);
        require_quantized(weights.routed_down, geometry.routed_down_rows(), geometry.intermediate,
                          "routed_down", ranges);
    } else {
        // An expert slot pool: the routed weights hold `slots` experts in id-independent order
        // and the per-layer table maps expert ids to row blocks.
        const std::int32_t gate_rows = geometry.expert_rows();
        if (weights.routed_gate_up.n <= 0 || weights.routed_gate_up.n % gate_rows != 0 ||
            weights.routed_down.n <= 0 || weights.routed_down.n % geometry.hidden != 0 ||
            weights.routed_gate_up.n / gate_rows != weights.routed_down.n / geometry.hidden) {
            throw std::invalid_argument(
                "sparse_moe: expert slot pool rows are not a whole number of experts");
        }
        require_quantized(weights.routed_gate_up, weights.routed_gate_up.n, geometry.hidden,
                          "routed_gate_up", ranges);
        require_quantized(weights.routed_down, weights.routed_down.n, geometry.intermediate,
                          "routed_down", ranges);
    }
    if (geometry.has_shared()) {
        const auto shared = [&](const Weight& weight, int rows, int columns, const char* name) {
            if (weight.qtype == QType::BF16_CTRL) {
                // A release's BF16 shared expert (the native route's cuBLASLt projections).
                require_matrix_metadata(weight, rows, columns, name);
                const std::size_t bytes = static_cast<std::size_t>(rows) * columns * 2;
                if (weight.layout != QuantLayout::Contiguous || weight.qdata == nullptr ||
                    weight.qhigh != nullptr || weight.payload_bytes < bytes || !aligned_to(weight.qdata, 16)) {
                    throw std::invalid_argument(std::string("sparse_moe: invalid BF16 ") + name);
                }
                ranges.push_back(address_range(weight.qdata, bytes, name));
            } else if (detail::ggml::is_ggml_qtype(weight.qtype)) {
                require_matrix_metadata(weight, rows, columns, name);
                detail::ggml::require_ggml_weight(weight, name);
                if (weight.segment_count) {
                    for (int i = 0; i < weight.segment_count; ++i) {
                        const auto& segment = weight.segments[i];
                        ranges.push_back(address_range(segment.qdata, segment.bytes, name));
                    }
                } else {
                    ranges.push_back(address_range(weight.qdata, weight.payload_bytes, name));
                }
            } else {
                require_quantized(weight, rows, columns, name, ranges);
            }
        };
        shared(weights.shared_gate_up, geometry.shared_rows(), geometry.hidden, "shared_gate_up");
        shared(weights.shared_down, geometry.hidden, geometry.shared_intermediate, "shared_down");
    }
}

void require_registered(const SparseMoeGeometry& geometry) {
    for (const SparseMoeGeometry& registered : kSparseMoeGeometries) {
        if (geometry == registered) { return; }
    }
    throw std::invalid_argument(
        "sparse_moe: geometry {hidden " + std::to_string(geometry.hidden) + ", experts " +
        std::to_string(geometry.experts) + ", top-k " +
        std::to_string(geometry.experts_per_token) + ", intermediate " +
        std::to_string(geometry.intermediate) + ", shared " +
        std::to_string(geometry.shared_intermediate) + "} is not registered");
}

std::size_t native_shared_capacity(const SparseMoeGeometry& geometry, int first, int last) {
    if (!geometry.has_shared()) { return 0; }
    const auto plane = [last](int rows) { return round_up(std::size_t(rows) * last * 2, std::size_t(256)); };
    // The single-format GGML SwiGLU query also covers mixed gate/up segments.
    const auto gate = linear_swiglu_workspace_capacity_bytes(
        QType::Q8_0, geometry.shared_rows(), geometry.hidden, first, last);
    const auto down = linear_workspace_capacity_bytes(
        QType::Q8_0, geometry.hidden, geometry.shared_intermediate,
        LinearPolicy::A16Only, first, last);
    return plane(geometry.hidden) + plane(geometry.shared_intermediate) + std::max(gate, down);
}

} // namespace

void sparse_moe_prepare(const SparseMoeWeights& weights, std::int32_t max_tokens,
                        cudaStream_t stream) {
    if (weights.routed_gate_up.qtype != QType::NVFP4 ||
        weights.routed_down.qtype != QType::NVFP4) {
        return;
    }
    const SparseMoeGeometry geometry = sparse_moe_geometry(weights);
    require_registered(geometry);
    std::vector<AddressRange> ranges;
    validate_weights(weights, geometry, ranges);
    detail::trtllm_moe::Nvfp4RoutedExperts experts;
    experts.gate_up_codes        = weights.routed_gate_up.qdata;
    experts.gate_up_block_scales = weights.routed_gate_up.scales;
    experts.gate_up_act_scale    = weights.routed_gate_up_act_scale;
    experts.gate_up_alpha        = weights.routed_gate_up_alpha;
    experts.down_codes           = weights.routed_down.qdata;
    experts.down_block_scales    = weights.routed_down.scales;
    experts.down_act_scale       = weights.routed_down_act_scale;
    experts.down_alpha           = weights.routed_down_alpha;
    detail::trtllm_moe::prepare(detail::trtllm_moe::Geometry{geometry.hidden, geometry.experts,
                                                            geometry.experts_per_token,
                                                            geometry.intermediate,
                                                            detail::trtllm_activation(geometry)},
                                experts, max_tokens, stream);
}

SparseMoeGeometry sparse_moe_geometry(const SparseMoeWeights& weights) {
    // Every dimension comes from the weight that carries it. The routed experts' width used to
    // be read off the *shared* expert's down projection, which is right only where the two are
    // equal and meaningless where there is no shared expert at all; `routed_down` is [E*hidden,
    // intermediate] and states it directly.
    const bool shared = weights.shared_down.qdata != nullptr;
    const SparseMoeGeometry geometry{
        .hidden              = weights.router_shared_gate.k,
        // The router's extra row is the shared expert's gate, so it is there exactly when the
        // shared expert is.
        // The extra router row is the shared expert's gate, so it is there exactly when the
        // shared expert is *and* is gated -- GLM-5.3 has one and does not gate it.
        .experts             = weights.router_shared_gate.n -
                               (shared && weights.shared_gated ? 1 : 0),
        .experts_per_token   = weights.experts_per_token,
        .intermediate        = weights.routed_down.k,
        // The router's own bias says which gating this is: a softmax router has no such tensor
        // and a sigmoid one cannot rank without it.
        .gating              = weights.router_bias != nullptr ? SparseMoeGating::SigmoidBiasTopK
                                                              : SparseMoeGating::SoftmaxTopK,
        .routed_scale        = weights.routed_scale,
        .shared_gated        = weights.shared_gated,
        .shared_intermediate = shared ? weights.shared_down.k : 0,
        .swiglu_limit        = weights.swiglu_limit,
        // The gate is the caller's statement, like the clamp and the routed scale: no shape
        // carries it, and a checkpoint served through the wrong one computes a different
        // function silently. `require_registered` is what makes the statement checkable -- a
        // geometry whose numbers match a registered mixture but whose gate does not is refused.
        .activation          = weights.activation,
        // The per-expert scale, like the router bias, states itself by being there.
        .per_expert_scaled   = weights.per_expert_scale != nullptr,
    };
    require_registered(geometry);
    return geometry;
}

/// The widest small-T slice a round of `tokens` runs. Small-T starts at two, so a slice that
/// would leave a single token behind gives one back: 47 runs 45 + 2, never 46 + 1. The first
/// slice is always the widest, which is what a workspace has to hold.
constexpr std::int32_t small_t_first_slice(std::int32_t tokens) noexcept {
    const std::int32_t slice =
        tokens < detail::kSparseMoeSmallTMax ? tokens : detail::kSparseMoeSmallTMax;
    return tokens - slice == 1 ? slice - 1 : slice;
}

/// The widest slice any round in `[min_tokens, max_tokens]` runs. `small_t_first_slice` rises
/// with `tokens` apart from the one dip at 47, and an interval that reaches past 46 also
/// contains a round of exactly 46 unless it starts above it.
std::int32_t small_t_widest_slice(std::int32_t min_tokens, std::int32_t max_tokens) noexcept {
    std::int32_t widest = small_t_first_slice(max_tokens);
    if (max_tokens > detail::kSparseMoeSmallTMax && min_tokens <= detail::kSparseMoeSmallTMax) {
        widest = std::max(widest, static_cast<std::int32_t>(detail::kSparseMoeSmallTMax));
    }
    return widest;
}

/// The narrowest round the routed-NVFP4 profile hands to the vendored runner. Below it our own
/// decode and small-T kernels are faster: the runner permutes, groups and reduces for a batch,
/// and at a handful of rows that scaffolding costs more than the GEMMs it enables. Measured, and
/// overridable so the crossover can be re-measured rather than assumed.
std::atomic<SparseMoeRoute> g_sparse_moe_route{SparseMoeRoute::Auto};
// --moe-route hybrid (set_sparse_moe_runner_min_tokens); 0 = the default crossover.
std::atomic<std::int32_t> g_sparse_moe_runner_min{0};

std::int32_t trtllm_min_tokens() {
    // --moe-route w4a16: never the runner, at any width.
    if (g_sparse_moe_route.load(std::memory_order_relaxed) == SparseMoeRoute::W4A16) {
        return std::numeric_limits<std::int32_t>::max();
    }
    if (const std::int32_t set = g_sparse_moe_runner_min.load(std::memory_order_relaxed); set > 0) {
        return set;
    }
    static const std::int32_t value = [] {
        const char* raw = std::getenv("SUROGATE_SERVE_MOE_TRTLLM_MIN");
        if (raw == nullptr || *raw == '\0') { return kSparseMoeTrtllmMinTokens; }
        const long parsed = std::strtol(raw, nullptr, 10);
        return parsed > 0 ? static_cast<std::int32_t>(parsed) : kSparseMoeTrtllmMinTokens;
    }();
    return value;
}

void set_sparse_moe_route(SparseMoeRoute route) noexcept {
    g_sparse_moe_route.store(route, std::memory_order_relaxed);
}
void set_sparse_moe_runner_min_tokens(std::int32_t tokens) noexcept {
    g_sparse_moe_runner_min.store(tokens > 0 ? tokens : 0, std::memory_order_relaxed);
}
SparseMoeRoute sparse_moe_route() noexcept { return g_sparse_moe_route.load(std::memory_order_relaxed); }

bool sparse_moe_prefill_routing_admitted(QType routed_gate_up, QType routed_down) noexcept {
    return detail::sparse_moe_prefill_routing_admitted_pair(routed_gate_up, routed_down);
}

std::size_t sparse_moe_workspace_capacity_bytes(const SparseMoeGeometry& geometry,
                                                QType routed_gate_up, QType routed_down,
                                                std::int32_t min_tokens, std::int32_t max_tokens,
                                                SparseMoeRouting routing, bool native_shared) {
    require_registered(geometry);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("sparse_moe workspace: invalid token interval");
    }
    // The weight-only NVFP4 profile has one route at every width, sliced above its bound.
    if (detail::sparse_moe_nvfp4_profile(routed_gate_up, routed_down)) {
        return detail::sparse_moe_nvfp4_workspace_bytes(geometry, max_tokens);
    }
    const auto stored_capacity = [&]() -> std::size_t {
        (void)detail::resolve_sparse_moe_decode_plan(geometry, routed_gate_up, routed_down);
        const bool w8_profile = routed_gate_up == QType::W8G32_F16S && routed_down == QType::W8G32_F16S;
        // The NVFP4 routed profile has no kernel of ours at any width: the prefill family carries it
        // from a single token upwards, with the vendored runner computing the routed half.
        const bool nvfp4_profile = routed_gate_up == QType::NVFP4 && routed_down == QType::NVFP4;
        const bool fp8_profile   = detail::sparse_moe_routed_fp8_profile(routed_gate_up, routed_down);
        const std::int32_t prefill_first =
            nvfp4_profile ? trtllm_min_tokens()
            : fp8_profile ? detail::sparse_moe_fp8_prefill_min()
            : w8_profile  ? detail::kSparseMoePrefillW8W8Min
                          : std::min(detail::sparse_moe_ggml_prefill_min(),
                                     routed_down == QType::Q5G64_F16S ? detail::kSparseMoePrefillQ4Q5Min
                                                                      : detail::kSparseMoePrefillQ4Q6Min);
        // Under SparseMoeRouting::WidthInvariant an admitted pair takes the prefill family from one
        // token. Only the prefill interval widens: the width-chosen terms stay, because a call can
        // still fall back to them (an adapter-bound round, a hook that resolves experts), so this
        // capacity covers the ByWidth capacity by construction.
        const bool width_invariant =
            routing == SparseMoeRouting::WidthInvariant &&
            detail::sparse_moe_prefill_routing_admitted_pair(routed_gate_up, routed_down);
        // Adapted rounds execute their columns concurrently in one set of launches; a wide one runs
        // the expert-major kernels in slices of at most kSparseMoeAdapterSlice.
        std::size_t required = detail::sparse_moe_decode_workspace_bytes(geometry, max_tokens);
        if (max_tokens >= detail::kSparseMoeAdapterGroupedMin) {
            required = std::max(required, detail::sparse_moe_decode_workspace_bytes(
                                              geometry, std::min(max_tokens, detail::kSparseMoeAdapterSlice),
                                              true));
        }
        const std::int32_t small_first = std::max(min_tokens, detail::kSparseMoeSmallTMin);
        const std::int32_t small_last =
            std::min({max_tokens, detail::kSparseMoeSmallTMax, prefill_first - 1});
        if (small_first <= small_last) {
            required =
                std::max(required, detail::sparse_moe_small_t_workspace_bytes(geometry, small_last));
        }
        if (nvfp4_profile && small_last >= detail::kSparseMoeSmallTMin) {
            // Between the small-T bound and the runner's first width, an NVFP4 round still walks the
            // small-T path in slices, so the widest slice any round in that band takes sets the
            // requirement.
            const std::int32_t slice =
                small_t_widest_slice(std::max(min_tokens, detail::kSparseMoeSmallTMin),
                                     std::min(max_tokens, prefill_first - 1));
            // A native shared expert's mixture may run adapter rounds there too (their low-rank
            // inputs beside the round).
            required = std::max(required, detail::sparse_moe_small_t_workspace_bytes(geometry, slice, native_shared));
        }
        const std::int32_t prefill_interval_first =
            width_invariant ? min_tokens : std::max(min_tokens, prefill_first);
        if (prefill_interval_first <= max_tokens) {
            required = std::max(required,
                                detail::sparse_moe_prefill_workspace_bytes(
                                    geometry, max_tokens, nvfp4_profile,
                                    detail::sparse_moe_routed_int8_profile(routed_gate_up, routed_down),
                                    fp8_profile));
        }
        return required + (native_shared ? native_shared_capacity(geometry, min_tokens, max_tokens) : 0);
    };
    // --moe-route marlin rewrites an NVFP4 checkpoint's routed experts into that profile at load,
    // after the plan has read their stored format: hold either (the draft head keeps its own).
    if (sparse_moe_route() == SparseMoeRoute::Marlin && routed_gate_up == QType::NVFP4 &&
        routed_down == QType::NVFP4 && detail::sparse_moe_nvfp4_geometry(geometry)) {
        return std::max(stored_capacity(), detail::sparse_moe_nvfp4_workspace_bytes(geometry, max_tokens) +
                                               (std::size_t{4} << 20U)); // the stored shared expert's kernels
    }
    return stored_capacity();
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream) {
    sparse_moe(x, weights, epilogue, destination, workspace, stream, SparseMoeRoundHook{});
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                const SparseMoeRoundHook& hook, SparseMoeRouting routing) {
    // One tensor for both projections, which is what every mixture but Gemma 4 does.
    sparse_moe(x, x, weights, epilogue, destination, workspace, stream, hook, routing);
}

namespace {

thread_local const SparseMoeCaptureTarget* t_capture_target = nullptr;

// The capture a call installs from the thread's target: the round's ids, top-k contiguous per
// token, land at the round's column. Columns past the target's capacity are dropped rather
// than written out of bounds (the runtime sizes the target for its widest forward).
void copy_routing_into_target(void* context, const Tensor& ids, std::int32_t first_token,
                              std::int32_t tokens, cudaStream_t stream) {
    const auto& target = *static_cast<const SparseMoeCaptureTarget*>(context);
    if (target.ids == nullptr || first_token < 0 || first_token >= target.capacity_tokens ||
        tokens <= 0) {
        return;
    }
    const std::int32_t count = std::min(tokens, target.capacity_tokens - first_token);
    CUDA_CHECK(cudaMemcpyAsync(target.ids + static_cast<std::size_t>(first_token) * target.top_k,
                               ids.data,
                               static_cast<std::size_t>(count) * target.top_k * sizeof(std::int32_t),
                               cudaMemcpyDeviceToDevice, stream));
}

// `hook` advanced by `offset` columns, for a round that covers a slice of the call's tokens.
SparseMoeRoundHook shifted(const SparseMoeRoundHook& hook, std::int32_t offset) {
    SparseMoeRoundHook out = hook;
    out.capture_base += offset;
    return out;
}

} // namespace

const SparseMoeCaptureTarget* sparse_moe_capture_target() noexcept { return t_capture_target; }

ScopedSparseMoeCapture::ScopedSparseMoeCapture(const SparseMoeCaptureTarget* target) noexcept
    : previous_(t_capture_target) {
    t_capture_target = target;
}

ScopedSparseMoeCapture::~ScopedSparseMoeCapture() { t_capture_target = previous_; }

void sparse_moe(const Tensor& x, const Tensor& router_x, const SparseMoeWeights& weights,
                SparseMoeEpilogue epilogue, Tensor& destination, WorkspaceArena& workspace,
                cudaStream_t stream, const SparseMoeRoundHook& caller_hook,
                SparseMoeRouting routing) {
    // A capture installed on this thread joins the caller's hook unless the caller brought its
    // own. Path selection below reads only `resolve`/`resolve_experts`, so a capture never
    // changes which kernels run or what they compute.
    SparseMoeRoundHook hook = caller_hook;
    if (hook.capture == nullptr) {
        if (const SparseMoeCaptureTarget* target = sparse_moe_capture_target();
            target != nullptr && target->ids != nullptr) {
            hook.capture         = &copy_routing_into_target;
            hook.capture_context = const_cast<SparseMoeCaptureTarget*>(target);
            hook.capture_base    = 0;
        }
    }
    const SparseMoeRoundHook* round_hook =
        hook.resolve != nullptr || hook.capture != nullptr ? &hook : nullptr;
    if (epilogue != SparseMoeEpilogue::AddResidual) {
        throw std::invalid_argument("sparse_moe: unsupported epilogue");
    }
    const SparseMoeGeometry geometry = sparse_moe_geometry(weights);
    const std::int32_t tokens        = require_tensor(x, geometry.hidden, "x");
    if (require_tensor(destination, geometry.hidden, "destination") != tokens) {
        throw std::invalid_argument("sparse_moe: x and destination token counts must match");
    }
    const bool separate_router_input = router_x.data != x.data;
    if (require_tensor(router_x, geometry.hidden, "router_x") != tokens) {
        throw std::invalid_argument("sparse_moe: x and router_x token counts must match");
    }
    std::vector<AddressRange> ranges;
    ranges.reserve(16);
    ranges.push_back(address_range(x.data, x.bytes(), "x"));
    // The common call passes one tensor twice, and two identical ranges are not an overlap to
    // report -- so it is named only when it is a buffer of its own.
    if (separate_router_input) {
        ranges.push_back(address_range(router_x.data, router_x.bytes(), "router_x"));
    }
    ranges.push_back(address_range(destination.data, destination.bytes(), "destination"));
    validate_weights(weights, geometry, ranges);

    const QType gate_up = weights.routed_gate_up.qtype;
    const QType down    = weights.routed_down.qtype;
    if (detail::sparse_moe_nvfp4_profile(gate_up, down)) {
        // The Marlin route takes every width, adapter rounds included: their deltas run on the
        // route's own expert blocks (marlin_moe_lora.h). The expert cache cannot read Marlin
        // tiles and is refused.
        detail::SparseMoeNvfp4Adapters marlin_adapters;
        const bool adapted = lora_active() && lora_current_round().valid() &&
                             lora_store_for_current_device().bank_table(weights.router_shared_gate.qdata) != nullptr;
        if (adapted) {
            const auto& store         = lora_store_for_current_device();
            const auto& adapter_round = lora_current_round();
            marlin_adapters.banks       = store.bank_table(weights.router_shared_gate.qdata);
            marlin_adapters.slots       = adapter_round.slots
                                              ? static_cast<const std::int32_t*>(adapter_round.slots->data)
                                              : adapter_round.uniform_cell;
            marlin_adapters.slot_stride = adapter_round.slots ? 1 : 0;
            marlin_adapters.slot_count  = store.slots();
            marlin_adapters.rank        = store.max_rank();
            if (marlin_adapters.rank > detail::kSparseMoeNvfp4MaxLoraRank) {
                throw std::invalid_argument("sparse_moe: the Marlin route serves adapters up to rank " +
                                            std::to_string(detail::kSparseMoeNvfp4MaxLoraRank));
            }
        }
        if (hook.resolve != nullptr || hook.resolve_experts != nullptr) {
            throw std::invalid_argument(
                "sparse_moe: weight-only NVFP4 experts do not take an expert cache's round hook");
        }
        const std::size_t required = detail::sparse_moe_nvfp4_workspace_bytes(geometry, tokens);
        if (workspace.base() == nullptr || workspace.capacity() < required ||
            workspace.used() > workspace.capacity() - required) {
            throw std::invalid_argument("sparse_moe: insufficient workspace capacity");
        }
        ranges.push_back(address_range(workspace.base(), workspace.capacity(), "workspace"));
        require_disjoint(ranges);
        nvtx::ScopedRange moe_range(tokens > 1 ? nvtx::Name::SparseMoePrefill
                                               : nvtx::Name::SparseMoeDecode,
                                    nvtx::Category::Moe, static_cast<std::uint64_t>(tokens));
        detail::sparse_moe_nvfp4(geometry, x, router_x, weights, destination, workspace, stream,
                                 round_hook, adapted ? &marlin_adapters : nullptr);
        return;
    }
    // The NVFP4 routed profile has two arms. Wide rounds go to the vendored TRT-LLM runner
    // through the prefill family, which is where its grouped GEMMs pay; narrow ones stay on our
    // decode and small-T kernels, which read the same artifact because the codec carries its
    // [up; gate] row order (`Nvfp4CodecFor::kGateRowsFirst`). Rounds between the small-T bound
    // and the crossover walk small-T in slices, as they did before the runner existed.
    const bool nvfp4_routed = gate_up == QType::NVFP4 && down == QType::NVFP4;
    const bool fp8_routed   = detail::sparse_moe_routed_fp8_profile(gate_up, down);
    // A GGML K-quant has no prefill kernel of this family yet, so without this every round wider
    // than the small-T bound fell to the per-token decode loop -- one launch per prompt token.
    // Walking small-T slices instead is the same arrangement NVFP4 uses for the same reason.
    const auto is_ggml_k_qtype = [](QType qtype) {
        return detail::ggml::is_ggml_qtype(qtype);
    };
    const bool ggml_k_routed = is_ggml_k_qtype(gate_up) && is_ggml_k_qtype(down);
    const auto& adapter_round = lora_current_round();
    const auto* adapters = lora_active() && adapter_round.valid()
        ? lora_store_for_current_device().bank_table(weights.router_shared_gate.qdata) : nullptr;
    const std::int32_t resolve_tokens = hook.max_resolve_tokens > 0
        ? hook.max_resolve_tokens : std::numeric_limits<std::int32_t>::max();
    // A native shared expert (Qwen4's BF16 one) is computed below, outside the routing kernels, and
    // takes its own adapters there (keyed by its projection weights); the mixture's bank table binds
    // routed-expert adapters only (family::bind_lora_moe).
    // Such a round runs the base round's kernels with the routed deltas added: the W4A4 runner's
    // hook at the widths the runner serves, the decode kernels' adapter path below them.
    if (detail::native_shared(weights) && adapters) {
        if (!nvfp4_routed) {
            throw std::invalid_argument("sparse_moe: adapters on native shared experts are not supported");
        }
        const LoraBank* host = lora_store_for_current_device().host_bank_table(weights.router_shared_gate.qdata);
        const auto bound = [&](int index) { return host != nullptr && host[index].a != nullptr; };
        if (host == nullptr || bound(0) || bound(1) ||
            (geometry.has_shared() && (bound(2 + 3 * geometry.experts) || bound(3 + 3 * geometry.experts) ||
                                       bound(4 + 3 * geometry.experts)))) {
            throw std::invalid_argument(
                "sparse_moe: a mixture with a native shared expert serves routed-expert adapters only, "
                "but this layer's adapter table binds its router or shared expert");
        }
    }
    const bool trtllm_adapters = adapters != nullptr && detail::native_shared(weights) && nvfp4_routed &&
                                 tokens >= trtllm_min_tokens();
    if (fp8_routed && adapters) {
        // Adapted rounds run on the decode kernels at every width; nothing has measured them
        // against block-FP8 experts, whose wide rounds would leave the grouped GEMM.
        throw std::invalid_argument("sparse_moe: adapters on block-FP8 routed experts are not supported");
    }
    // Below the runner's crossover (--moe-route w4a16, or SUROGATE_SERVE_MOE_TRTLLM_MIN above 2) a
    // base round of two or more tokens runs the small-T kernels. An adapter round of such a mixture
    // runs them too, with the routed deltas added inside D3 / D4 in the decode kernels' exact form,
    // so a zero adapter keeps the base round's bits at every width. A router or shared-expert bank
    // that carries a gain or bias (applied only by the decode kernels' adapter path) keeps that path.
    const bool small_t_adapters = [&] {
        if (adapters == nullptr || trtllm_adapters || !detail::native_shared(weights) || !nvfp4_routed ||
            tokens < 2 || resolve_tokens < 3 || hook.resolve != nullptr || hook.resolve_experts != nullptr) {
            return false;
        }
        const LoraBank* host = lora_store_for_current_device().host_bank_table(weights.router_shared_gate.qdata);
        const auto adjusts = [&](int index) {
            return host[index].a != nullptr || host[index].gain != nullptr || host[index].bias != nullptr;
        };
        if (host == nullptr || adjusts(0) || adjusts(1)) { return false; }
        return !(geometry.has_shared() && (adjusts(2 + 3 * geometry.experts) || adjusts(3 + 3 * geometry.experts) ||
                                           adjusts(4 + 3 * geometry.experts)));
    }();
    const std::int32_t adapter_slice = std::min(resolve_tokens, detail::kSparseMoeAdapterSlice);
    // The W4A4 runner's result for a token depends on its round's width, so an adapter round on
    // that route keeps the base round's width (the prefill family slices it the same way).
    if (adapters && !trtllm_adapters && !small_t_adapters && tokens > adapter_slice) {
        // Adapter routing is batched too. Keep each hook invocation within the cache's
        // capacity, and each round within the expert-major kernels' slice, and preserve the
        // adapter column IDs when advancing through the request.
        const LoraRound saved_round = adapter_round;
        for (std::int32_t offset = 0; offset < tokens; offset += adapter_slice) {
            const auto count = std::min(adapter_slice, tokens - offset);
            const Tensor input = x.slice(1, offset, count);
            const Tensor router_input = router_x.slice(1, offset, count);
            Tensor output = destination.slice(1, offset, count);
            const SparseMoeRoundHook slice_hook = shifted(hook, offset);
            if (saved_round.slots) {
                ScopedLoraColumns columns(saved_round.slots->slice(0, offset, count));
                sparse_moe(input, router_input, weights, epilogue, output, workspace, stream,
                           slice_hook, routing);
            } else {
                sparse_moe(input, router_input, weights, epilogue, output, workspace, stream,
                           slice_hook, routing);
            }
        }
        return;
    }
    // SparseMoeRouting::WidthInvariant: an admitted pair takes the wide prefill route at every width, so
    // a token's bits do not depend on its round's width. A hook that resolves experts (a bounded
    // expert cache) plans its own narrow path and keeps the width-chosen route.
    const bool width_invariant = routing == SparseMoeRouting::WidthInvariant && !adapters &&
                                 hook.resolve == nullptr && hook.resolve_experts == nullptr &&
                                 detail::sparse_moe_prefill_routing_admitted_pair(gate_up, down);
    const bool use_prefill  = trtllm_adapters ||
                              (!adapters && (width_invariant ? tokens >= 1
                                  : nvfp4_routed
                                  ? tokens >= trtllm_min_tokens()
                                  : detail::sparse_moe_uses_prefill(tokens, gate_up, down)));
    // A wide adapter round allocates the expert-major kernels' tiles and partials; the decode
    // launch takes them where the routed codec has those kernels.
    const bool adapter_grouped = adapters && !small_t_adapters && tokens >= detail::kSparseMoeAdapterGroupedMin;
    const bool use_small_t =
        (!adapters || small_t_adapters) && !use_prefill && resolve_tokens >= 3 &&
        (detail::sparse_moe_uses_small_t(tokens) || ((nvfp4_routed || ggml_k_routed || fp8_routed) && tokens > 1));
    nvtx::ScopedRange moe_range(use_prefill   ? nvtx::Name::SparseMoePrefill
                                : use_small_t ? nvtx::Name::SparseMoeSmallT
                                              : nvtx::Name::SparseMoeDecode,
                                nvtx::Category::Moe, static_cast<std::uint64_t>(tokens));
    std::size_t required = 0;
    if (use_prefill) {
        required = detail::resolve_sparse_moe_prefill_plan(geometry, tokens, gate_up, down,
                                                           width_invariant)
                       .workspace_bytes;
    } else if (use_small_t) {
        // Wide rounds run as slices, so the workspace only has to hold the widest one.
        required = small_t_adapters
                       ? detail::sparse_moe_small_t_workspace_bytes(geometry, small_t_first_slice(tokens), true)
                       : detail::resolve_sparse_moe_small_t_plan(geometry, small_t_first_slice(tokens), gate_up,
                                                                 down)
                             .workspace_bytes;
    } else {
        required = detail::sparse_moe_decode_workspace_bytes(geometry, adapters ? tokens : 1,
                                                             adapter_grouped);
    }
    const bool native_shared = detail::native_shared(weights);
    if (native_shared) { required += native_shared_capacity(geometry, tokens, tokens); }
    if (workspace.base() == nullptr || workspace.capacity() < required ||
        workspace.used() > workspace.capacity() - required) {
        throw std::invalid_argument("sparse_moe: insufficient workspace capacity");
    }
    ranges.push_back(address_range(workspace.base(), workspace.capacity(), "workspace"));
    require_disjoint(ranges);

    auto scope = workspace.scope();
    detail::PreparedSparseMoeWeights prepared(weights);
    if (native_shared) {
        prepared.shared_output = workspace.alloc(DType::BF16, {geometry.hidden, tokens});
        auto shared_scope = workspace.scope();
        Tensor activation = workspace.alloc(DType::BF16, {geometry.shared_intermediate, tokens});
        // A BF16 shared expert's own adapters (family::bind_lora_moe): gate / up deltas onto the two projections
        // before the SwiGLU, the down delta onto the shared output. linear_swiglu runs a BF16 pair as these same two
        // projections and silu_mul, so an adapter round keeps the base round's arithmetic around its deltas.
        const LoraBank* shared_banks[3] = {nullptr, nullptr, nullptr};
        if (lora_active() && adapter_round.valid() && weights.shared_gate_up.qtype == QType::BF16_CTRL) {
            const LoraStore& store = lora_store_for_current_device();
            shared_banks[0] = store.find(weights.shared_gate_up.qdata, kSharedExpertGatePort);
            shared_banks[1] = store.find(weights.shared_gate_up.qdata, kSharedExpertUpPort);
            shared_banks[2] = store.find(weights.shared_down.qdata, kSharedExpertDownPort);
        }
        const bool shared_adapted = shared_banks[0] != nullptr || shared_banks[1] != nullptr || shared_banks[2] != nullptr;
        static const Tensor kNoIds{};
        const Tensor& round_ids = adapter_round.slots != nullptr ? *adapter_round.slots : kNoIds;
        const std::int32_t* round_uniform = adapter_round.uniform ? adapter_round.uniform_cell : nullptr;
        if (shared_banks[0] != nullptr || shared_banks[1] != nullptr) {
            auto gate_scope = workspace.scope();
            Tensor gate = workspace.alloc(DType::BF16, {geometry.shared_intermediate, tokens});
            Tensor up = workspace.alloc(DType::BF16, {geometry.shared_intermediate, tokens});
            linear_projections(x, {
                {weights.shared_gate_up, gate, LinearPolicy::A16Only, 0},
                {weights.shared_gate_up, up, LinearPolicy::A16Only, geometry.shared_intermediate},
            }, &workspace, stream);
            const LoraBank* live[2] = {};
            Tensor* outs[2] = {};
            std::int32_t pairs = 0;
            if (shared_banks[0] != nullptr) { live[pairs] = shared_banks[0]; outs[pairs++] = &gate; }
            if (shared_banks[1] != nullptr) { live[pairs] = shared_banks[1]; outs[pairs++] = &up; }
            lora_delta_fused(x, live, outs, pairs, round_ids, round_uniform, const_cast<Tensor&>(adapter_round.scratch),
                             stream);
            silu_mul(gate, up, activation, stream);
        } else if (routing == SparseMoeRouting::WidthInvariant) {
            // Keep the shared path's rounding boundary fixed for packed prefill
            // rounds too, including a final round containing just one token.
            auto gate_scope = workspace.scope();
            Tensor gate = workspace.alloc(DType::BF16, {geometry.shared_intermediate, tokens});
            Tensor up = workspace.alloc(DType::BF16, {geometry.shared_intermediate, tokens});
            linear_projections(x, {
                {weights.shared_gate_up, gate, LinearPolicy::A16Only, 0},
                {weights.shared_gate_up, up, LinearPolicy::A16Only, geometry.shared_intermediate},
            }, &workspace, stream);
            silu_mul(gate, up, activation, stream);
        } else {
            linear_swiglu(x, weights.shared_gate_up, activation, LinearPolicy::A16Only, workspace, stream);
        }
        linear(activation, weights.shared_down, prepared.shared_output, LinearPolicy::A16Only,
               workspace, stream);
        if (shared_banks[2] != nullptr) {
            const LoraBank* live[1] = {shared_banks[2]};
            Tensor* outs[1] = {&prepared.shared_output};
            lora_delta_fused(activation, live, outs, 1, round_ids, round_uniform,
                             const_cast<Tensor&>(adapter_round.scratch), stream);
        }
        (void)shared_adapted;
    }
    if (use_prefill) {
        if (trtllm_adapters) {
            const auto& store = lora_store_for_current_device();
            detail::SparseMoeRoutedAdapters& routed = prepared.routed_adapters;
            routed.banks         = adapters;
            routed.slots         = adapter_round.slots ? static_cast<const std::int32_t*>(adapter_round.slots->data)
                                                       : adapter_round.uniform_cell;
            routed.slot_stride   = adapter_round.slots ? 1 : 0;
            routed.slot_count    = store.slots();
            routed.rank          = store.max_rank();
            routed.scratch       = store.moe_scratch();
            routed.scratch_bytes = store.moe_scratch_bytes();
            if (routed.slots == nullptr) {
                throw std::logic_error("sparse_moe: an adapter round without its slot selection");
            }
        }
        const detail::SparseMoePrefillPlan plan =
            detail::resolve_sparse_moe_prefill_plan(geometry, tokens, gate_up, down,
                                                    width_invariant);
        const detail::SparseMoePrefillWorkspace views =
            detail::allocate_sparse_moe_prefill_workspace(workspace, geometry, plan.slice_tokens,
                                                          plan.routed_trtllm, plan.routed_int8,
                                                          plan.routed_fp8);
        detail::sparse_moe_prefill_launch(geometry, x, router_x, prepared, destination, plan,
                                          views, stream, round_hook);
        return;
    }
    if (use_small_t) {
        if (small_t_adapters) {
            const auto& store = lora_store_for_current_device();
            detail::SparseMoeRoutedAdapters& routed = prepared.routed_adapters;
            routed.banks       = adapters;
            routed.slots       = adapter_round.slots ? static_cast<const std::int32_t*>(adapter_round.slots->data)
                                                     : adapter_round.uniform_cell;
            routed.slot_stride = adapter_round.slots ? 1 : 0;
            routed.slot_count  = store.slots();
            routed.rank        = store.max_rank();
            if (routed.slots == nullptr) {
                throw std::logic_error("sparse_moe: an adapter round without its slot selection");
            }
        }
        for (std::int32_t offset = 0; offset < tokens;) {
            std::int32_t slice = std::min(small_t_first_slice(tokens - offset), resolve_tokens);
            if (tokens - offset - slice == 1) { --slice; }
            auto slice_scope = workspace.scope();
            const detail::SparseMoeSmallTPlan plan =
                detail::resolve_sparse_moe_small_t_plan(geometry, slice, gate_up, down);
            const detail::SparseMoeSmallTWorkspace views =
                detail::allocate_sparse_moe_small_t_workspace(workspace, geometry, slice, small_t_adapters);
            const Tensor x_slice      = x.slice(1, offset, slice);
            const Tensor router_slice = router_x.slice(1, offset, slice);
            Tensor destination_slice  = destination.slice(1, offset, slice);
            const SparseMoeRoundHook slice_hook = shifted(hook, offset);
            detail::sparse_moe_small_t_launch(geometry, x_slice, router_slice, prepared.slice(offset, slice),
                                              destination_slice, plan, views, stream,
                                              round_hook != nullptr ? &slice_hook : nullptr);
            offset += slice;
        }
        return;
    }
    auto views = detail::allocate_sparse_moe_decode_workspace(workspace, geometry, adapters ? tokens : 1,
                                                              adapter_grouped);
    if (adapters) {
        views.slot_stride = adapter_round.slots ? 1 : 0;
        views.lora_rank   = lora_store_for_current_device().max_rank();
        const auto* slots = adapter_round.slots ? static_cast<const std::int32_t*>(adapter_round.slots->data)
                                                : adapter_round.uniform_cell;
        struct Correction {
            const SparseMoeWeights& weights; const SparseMoeGeometry& geometry;
            const Tensor& scores; const LoraBank* banks; const std::int32_t* slots;
            int stride; const SparseMoeRoundHook* next;
        } correction{weights, geometry, views.scratch, adapters, slots, views.slot_stride, round_hook};
        SparseMoeRoundHook corrected{
            [](void* context, const Tensor& ids, const Tensor& alpha, const Tensor& input,
               Tensor& output, cudaStream_t stream) {
                const auto& c = *static_cast<Correction*>(context);
                lora_router_bias(c.scores, ids, alpha, c.weights.router_bias, c.weights.per_expert_scale,
                                 c.geometry, c.banks, c.slots, c.stride, stream);
                if (c.next && c.next->resolve) {
                    c.next->resolve(c.next->context, ids, alpha, input, output, stream);
                }
            }, &correction};
        // The decode kernels call capture after resolve, so the corrected ids are the ones
        // captured.
        corrected.capture         = hook.capture;
        corrected.capture_context = hook.capture_context;
        corrected.capture_base    = hook.capture_base;
        detail::sparse_moe_decode_launch(geometry, x, router_x, prepared, destination, views,
            stream, weights.router_bias ? &corrected : round_hook, adapters, slots);
        return;
    }
    for (std::int32_t token = 0; token < tokens; ++token) {
        const Tensor x_column      = x.slice(1, token, 1);
        const Tensor router_column = router_x.slice(1, token, 1);
        Tensor destination_column  = destination.slice(1, token, 1);
        const SparseMoeRoundHook token_hook = shifted(hook, token);
        detail::sparse_moe_decode_launch(geometry, x_column, router_column, prepared.slice(token, 1),
                                         destination_column, views, stream,
                                         round_hook != nullptr ? &token_hook : nullptr, adapters,
                                         !adapters ? nullptr : adapter_round.slots
                                            ? static_cast<const std::int32_t*>(adapter_round.slots->data) + token
                                            : adapter_round.uniform_cell);
    }
}

} // namespace sinfer::ops
