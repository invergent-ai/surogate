#include "kernels/decode.h"
// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// Copyright (c) 2025, IST Austria, developed by Erik Schultheis
// SPDX-License-Identifier: Apache-2.0
//

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/ndarray.h>

#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fmt/format.h>

#include "py_train.h"
#include "runtime/optimizers/async_optimizer.h"
#include "runtime/executor/dispatch_pp_phase0.h"
#include "runtime/training/dataloader.h"
#include "runtime/training/checkpoint.h"
#include "runtime/training/logging.h"
#include "runtime/training/matmul_backend.h"
#include "utilities/gpu_info.h"
#include "utilities/safetensors.h"
#include "utilities/sol.h"
#include "utilities/comm.h"
#include "utilities/crash_handler.h"
#include "config/lora_adapter_config.h"
#include "recipes/recipe_factory.h"
#include "runtime/qlora/qlora_config.h"
#include "runtime/qlora/dsl_qlora_pipeline.h"
#include "utilities/dtype.h"
#include "tokenizer/tok_profile.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/mistral_training.h"
#include "runtime/attention/mem_eff/mem_eff_dispatch.h"
#include "kernels/glm5.h"
#include "runtime/jit/kimi_delta_rule_kernels.h"
#include "runtime/jit/glm_dsa_kernels.h"
#include "runtime/jit/qwen4_qsa_kernels.h"
#include "runtime/ops/qwen4_qsa.h"

namespace nb = nanobind;

using TokenArray = nb::ndarray<std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
using TokenArray3 = nb::ndarray<std::int32_t, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu>;
using FloatArray = nb::ndarray<float, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

/// GRPO position ids as the trainer reads them. Text callers pass [rows, T], one plane the
/// trainer repeats into every plane the model has; MRoPE callers pass [planes, rows, T], one per
/// rotary axis, which an image needs (its tokens differ in height and width, not in time).
struct GrpoPositions {
    const std::int32_t* data = nullptr;
    int planes = 1;
    std::size_t plane_stride = 0;
};

static GrpoPositions grpo_positions(const nb::object& obj, std::size_t rows, std::size_t seq) {
    GrpoPositions out;
    if (obj.is_none()) {
        return out;
    }
    if (nb::cast<int>(obj.attr("ndim")) == 3) {
        auto positions = nb::cast<nb::ndarray<int32_t, nb::ndim<3>, nb::c_contig>>(obj);
        if (positions.shape(0) < 1 || positions.shape(1) != rows || positions.shape(2) != seq) {
            throw std::invalid_argument("3D position_ids must be [planes, rows, T] with rows and T of input_ids");
        }
        out.data = positions.data();
        out.planes = static_cast<int>(positions.shape(0));
        out.plane_stride = rows * seq;
        return out;
    }
    auto positions = nb::cast<nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig>>(obj);
    out.data = positions.data();
    return out;
}

static std::vector<DecodeSamplingRequest> decode_sampling_requests(const nb::list& items) {
    std::vector<DecodeSamplingRequest> result;
    for (auto item : items) {
        auto values = nb::cast<nb::dict>(item);
        auto get = [&]<class T>(const char* name, T fallback) {
            return values.contains(name) ? nb::cast<T>(values[name]) : fallback;
        };
        DecodeSamplingRequest request;
        auto& p = request.params;
        p.temperature = get("temperature", p.temperature);
        p.top_p = get("top_p", p.top_p);
        p.min_p = get("min_p", p.min_p);
        p.repetition_penalty = get("repetition_penalty", p.repetition_penalty);
        p.presence_penalty = get("presence_penalty", p.presence_penalty);
        p.frequency_penalty = get("frequency_penalty", p.frequency_penalty);
        p.uniform = get("uniform", p.uniform);
        p.top_k = get("top_k", p.top_k);
        p.top_count = get("top_logprobs", p.top_count);
        p.enabled = get("enabled", true);
        if (values.contains("logit_bias"))
            for (const auto& [token, bias] : nb::cast<std::unordered_map<int, double>>(values["logit_bias"]))
                request.bias.emplace_back(token, bias);
        if (values.contains("blocked_tokens")) request.blocked = nb::cast<std::vector<int>>(values["blocked_tokens"]);
        result.push_back(std::move(request));
    }
    return result;
}

static nb::list decode_sampling_results(const std::vector<DecodeSampleResult>& samples,
                                        const std::vector<DecodeSamplingRequest>& requests,
                                        int vocabulary) {
    nb::list result;
    for (std::size_t row = 0; row < samples.size(); ++row) {
        const auto& sample = samples[row];
        const int top = sample.token >= 0 ? std::min(requests[row].params.top_count, vocabulary) : 0;
        nb::dict value;
        value["token"] = sample.token;
        value["status"] = sample.status;
        value["logprob"] = sample.logprob;
        value["top_ids"] = std::vector<int>(sample.top_ids, sample.top_ids + top);
        value["top_logprobs"] = std::vector<double>(sample.top_logprobs, sample.top_logprobs + top);
        result.append(value);
    }
    return result;
}

template <typename Array>
static Tensor glm_kernel_tensor(const Array& a) {
    Tensor t;
    if (a.ndim() > t.Sizes.size()) throw std::runtime_error("GLM kernel tensor rank is too large");
    const auto dtype = a.dtype();
    if (dtype.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bfloat) && dtype.bits == 16)
        t.DType = ETensorDType::BF16;
    else if (dtype.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) && dtype.bits == 32)
        t.DType = ETensorDType::FP32;
    else if (dtype.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dtype.bits == 32)
        t.DType = ETensorDType::INT32;
    else if (dtype.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) && dtype.bits == 8)
        t.DType = ETensorDType::BYTE;
    else
        throw std::runtime_error("GLM kernel requires FP32/BF16 data or INT32 positions");
    t.Rank = a.ndim();
    t.Data = reinterpret_cast<std::byte*>(a.data());
    for (int i = 0; i < t.Rank; ++i)
        t.Sizes[i] = a.shape(i);
    return t;
}

static RuntimeOptions::Fp8WeightCacheMode fp8_weight_cache_mode_from_str(const std::string& text) {
    std::string mode;
    mode.reserve(text.size());
    for (char c : text) {
        mode.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (mode.empty() || mode == "auto") return RuntimeOptions::Fp8WeightCacheMode::Auto;
    if (mode == "on" || mode == "true" || mode == "1") return RuntimeOptions::Fp8WeightCacheMode::On;
    if (mode == "off" || mode == "false" || mode == "0") return RuntimeOptions::Fp8WeightCacheMode::Off;
    throw std::invalid_argument("fp8_weight_cache must be 'auto', 'on' or 'off', got '" + text + "'");
}

static std::optional<ETensorDType> opt_dtype_from_str(const std::string& dtype_str) {
    if (dtype_str.empty()) {
        return std::nullopt;
    }
    return dtype_from_str(dtype_str);
}

static EMatmulBackend matmul_backend_from_str(const std::string& backend_str) {
    if (backend_str.empty() || backend_str == "auto") {
        return EMatmulBackend::AUTO;
    } else if (backend_str == "cudnn") {
        return EMatmulBackend::CUBLASLT;
    } else if (backend_str == "cutlass") {
        return EMatmulBackend::CUTLASS;
    }
    throw std::runtime_error("Unknown matmul backend: " + backend_str + " (valid: auto, cudnn, cutlass)");
}

static std::string matmul_backend_to_str(EMatmulBackend backend) {
    switch (backend) {
        case EMatmulBackend::AUTO: return "auto";
        case EMatmulBackend::CUBLASLT: return "cudnn";
        case EMatmulBackend::CUTLASS: return "cutlass";
    }
    return "auto";
}

static nb::object cast_opt_dtype(std::optional<ETensorDType> dtype) {
    if (dtype.has_value()) {
        return nb::cast(dtype_to_str(dtype.value()));
    }
    return nb::none();
}

template <typename NBArray, std::size_t NDims>
static inline auto check_shape(const NBArray& arr, std::string_view name, std::array<int, NDims> expected) {
    if (arr.ndim() != expected.size()) {
        throw std::runtime_error(
            fmt::format("Expected {} to have {} dimensions, but got {}", name, expected.size(), arr.ndim()));
    }
    for (int dim = 0; dim < expected.size(); ++dim) {
        if (arr.shape(dim) != expected[dim]) {
            throw std::runtime_error(fmt::format("Expected {} to have extent {} at dimension {}, but got {}",
                                                 name,
                                                 expected[dim],
                                                 dim,
                                                 arr.shape(dim)));
        }
    }
}

nb::dlpack::dtype to_dlpack_dtype(ETensorDType dtype) {
    switch (dtype) {
        case ETensorDType::FP32: return {static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float), 32, 1};
        case ETensorDType::BF16: return {static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bfloat), 16, 1};
        case ETensorDType::INT8: return {static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int), 8, 1};
        case ETensorDType::BYTE: return {static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt), 8, 1};
        case ETensorDType::FP16: return {static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float), 16, 1};
        case ETensorDType::INT32: return {static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int), 32, 1};
        case ETensorDType::FP8_E4M3: return {static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt), 8, 1};  // ugh
    }
    throw std::runtime_error("Unsupported ETensorDType for DLPack export");
}

#define CHECK_SHAPE(obj, ...) check_shape(obj, #obj, std::array{__VA_ARGS__})

// Argument checks of a dispatch-PP train / scoring call. Under cross-pipeline data parallelism an error here (before
// the trainer's own guard) tears data parallelism down like any other error of the call, so the other pipelines do
// not wait for this one. (nanobind's own argument conversion errors happen before this; their caller must call
// dispatch_pp_dp_abort or exit.)
template <typename F>
void dpp_dp_checked(MultiGPUPyTrainer* trainer, F&& checks) {
    try {
        checks();
    } catch (...) {
        if (trainer->dispatch_pp_dp_active()) trainer->dispatch_pp_dp_abort();
        throw;
    }
}

NB_MODULE(_surogate, m) {
    // Install crash handler for better stack traces on segfaults and other crashes
    surogate::install_crash_handler();

    // Capability: packed documents (row packing, sample packing) restart the causal convolution
    // and the gated delta rule's recurrent state of linear-attention layers (Gated DeltaNet) at
    // every document. Builds without it carry both across documents. Read by
    // surogate.train.row_packing before it admits row packing on such a model.
    m.attr("LINEAR_ATTENTION_DOC_BOUNDARIES") = true;

    m.def("_decode_sample",
          [](nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cuda> logits,
             nb::ndarray<int, nb::ndim<2>, nb::c_contig, nb::device::cuda> counts,
             const nb::list& sampling) {
              const int B = logits.shape(0), V = logits.shape(1);
              if (counts.shape(0) != B || counts.shape(1) != V || nb::len(sampling) != B)
                  throw std::invalid_argument("Sampling fixture shape mismatch");
              auto requests = decode_sampling_requests(sampling);
              std::vector<DecodeSampleResult> results(B);
              {
                  nb::gil_scoped_release release;
                  TensorAllocator allocator;
                  auto metadata = allocator.allocate(ETensorDType::BYTE,
                                                     "sampling_fixture",
                                                     EAllocationType::ON_DEVICE,
                                                     {B * static_cast<long>(sizeof(DecodeCacheBinding))});
                  std::vector<DecodeCacheBinding> bindings;
                  for (int row = 0; row < B; ++row)
                      bindings.push_back({counts.data() + row * V, 1, 0});
                  CUDA_CHECK(cudaMemcpy(metadata.Data, bindings.data(), metadata.bytes(), cudaMemcpyHostToDevice));
                  auto source = glm_kernel_tensor(logits);
                  DecodeSampler sampler;
                  sampler.prepare(requests.data(), B, V, source.DType, nullptr);
                  CUDA_CHECK(cudaMemcpyAsync(sampler.logits().Data,
                                             source.Data,
                                             source.bytes(),
                                             cudaMemcpyDeviceToDevice,
                                             nullptr));
                  sampler.run(metadata, nullptr);
                  sampler.copy_results(results.data(), nullptr);
                  CUDA_CHECK(cudaStreamSynchronize(nullptr));
              }
              return decode_sampling_results(results, requests, V);
          });

    nb::class_<GPUUtilInfo>(
        m,
        "GPUUtilInfo",
        "Snapshot of GPU utilization/telemetry.\n\n"
        "All fields are read/write and represent the most recently sampled values.\n"
        "Units are implementation-defined; typically MHz for clocks, W for power, C for temperatures, "
        "and bytes for memory counters.")
        .def(nb::init<>(), "Default constructor (all fields zero-initialized).")
        .def_rw("clock", &GPUUtilInfo::clock, "Current GPU clock (typically MHz).")
        .def_rw("max_clock", &GPUUtilInfo::max_clock, "Maximum GPU clock (typically MHz).")
        .def_rw("power", &GPUUtilInfo::power, "Current GPU power draw (typically W).")
        .def_rw("power_limit", &GPUUtilInfo::power_limit, "Configured power limit (typically W).")
        .def_rw("fan", &GPUUtilInfo::fan, "Fan speed (typically percent).")
        .def_rw("temperature", &GPUUtilInfo::temperature, "GPU temperature (typically Celsius).")
        .def_rw("temp_slowdown", &GPUUtilInfo::temp_slowdown, "Thermal slowdown threshold (typically Celsius).")
        .def_rw("mem_free", &GPUUtilInfo::mem_free, "Free device memory (bytes).")
        .def_rw("mem_total", &GPUUtilInfo::mem_total, "Total device memory (bytes).")
        .def_rw("mem_reserved", &GPUUtilInfo::mem_reserved, "Reserved device memory (bytes).")
        .def_rw("gpu_utilization", &GPUUtilInfo::gpu_utilization, "GPU utilization (typically percent).")
        .def_rw("mem_utilization", &GPUUtilInfo::mem_utilization, "Memory utilization (typically percent).")
        .def_rw("throttle_reason",
                &GPUUtilInfo::throttle_reason,
                "Vendor-specific throttling reason bitmask/string code.")
        .def_rw("pcie_rx", &GPUUtilInfo::pcie_rx, "PCIe receive throughput (implementation-defined units).")
        .def_rw("pcie_tx", &GPUUtilInfo::pcie_tx, "PCIe transmit throughput (implementation-defined units).")
        .def(
            "__repr__",
            [](const GPUUtilInfo& gpu_util) {
                return fmt::format(
                    R"(GPUUtilInfo(clock={}, max_clock={}, fan={}, power={}, power_limit={}, temperature={}, temp_slowdown={}, gpu_util={}, mem_util={}, throttle={}, dram_free={}, dram_total={}, dram_reserved={}, pcie_rx={}, pcie_tx={}))",
                    gpu_util.clock,
                    gpu_util.max_clock,
                    gpu_util.fan,
                    gpu_util.power,
                    gpu_util.power_limit,
                    gpu_util.temperature,
                    gpu_util.temp_slowdown,
                    gpu_util.gpu_utilization,
                    gpu_util.mem_utilization,
                    gpu_util.throttle_reason,
                    gpu_util.mem_free,
                    gpu_util.mem_total,
                    gpu_util.mem_reserved,
                    gpu_util.pcie_rx,
                    gpu_util.pcie_tx);
            },
            "Return a debug string representation.");

    nb::class_<GPUInfo>(m, "GPUInfo", "Information about a single GPU device.")
        .def_rw("device_id", &GPUInfo::device_id, "Device ID (0-indexed).")
        .def_rw("name", &GPUInfo::name, "Device name.")
        .def_rw("total_memory", &GPUInfo::total_memory, "Total device memory (bytes).")
        .def_rw("compute_capability_major", &GPUInfo::compute_capability_major, "Compute capability major version.")
        .def_rw("compute_capability_minor", &GPUInfo::compute_capability_minor, "Compute capability minor version.")
        .def(
            "__repr__",
            [](const GPUInfo& info) {
                return fmt::format(R"(GPUInfo(device_id={}, name='{}', total_memory={}, compute_capability={}.{}))",
                                   info.device_id,
                                   info.name,
                                   info.total_memory,
                                   info.compute_capability_major,
                                   info.compute_capability_minor);
            },
            "Return a debug string representation.");

    nb::class_<SystemInfo>(m,
                           "SystemInfo",
                           "System information utility class.\n\n"
                           "Provides methods to query CUDA, NCCL, cuDNN versions and GPU information.")
        .def_static("get_cuda_driver_version",
                    &SystemInfo::get_cuda_driver_version,
                    "Get CUDA driver version.\n\n"
                    "Returns: Integer version (e.g., 12010 for CUDA 12.1).")
        .def_static("get_cuda_runtime_version",
                    &SystemInfo::get_cuda_runtime_version,
                    "Get CUDA runtime version.\n\n"
                    "Returns: Integer version (e.g., 12010 for CUDA 12.1).")
        .def_static("get_nccl_version",
                    &SystemInfo::get_nccl_version,
                    "Get NCCL version.\n\n"
                    "Returns: Integer version (e.g., 2180 for NCCL 2.18.0).")
        .def_static("get_cudnn_version",
                    &SystemInfo::get_cudnn_version,
                    "Get cuDNN version.\n\n"
                    "Returns: Integer version (e.g., 8906 for cuDNN 8.9.6).")
        .def_static("get_gpu_info",
                    &SystemInfo::get_gpu_info,
                    "Get information about all available GPUs.\n\n"
                    "Returns: List of GPUInfo objects.");

    nb::class_<PretrainedConfig>(m,
                                 "PretrainedConfig",
                                 "Model configuration used to build/initialize a transformer.\n\n"
                                 "Notes:\n"
                                 "- Some defaults depend on `architecture`.\n"
                                 "- `dtype` controls the model's compute/storage type where applicable.\n\n"
                                 "Backwards-compatibility: `LLamaConfig` is an alias of this class.")
        .def(
            "__init__",
            [](PretrainedConfig* t,
               const std::string& arch,
               std::optional<int> bos_token_id,
               std::optional<int> eos_token_id,
               int hidden_size,
               int intermediate_size,
               std::optional<int> vocab_size,
               int num_attention_heads,
               int num_key_value_heads,
               int num_hidden_layers,
               std::optional<int> max_position_embeddings,
               std::optional<float> rope_theta,
               float rms_norm_eps,
               bool tie_word_embeddings,
               std::optional<bool> use_qkv_bias,
               std::string dtype) {
                // default values depend on selected architecture
                PretrainedConfig::ArchitectureId architecture;
                if (arch == "qwen2" || arch == "Qwen2" || arch == "Qwen2ForCausalLM") {
                    architecture = PretrainedConfig::QWEN2;
                    eos_token_id = eos_token_id.value_or(151645);
                    bos_token_id = bos_token_id.value_or(151643);
                    vocab_size = vocab_size.value_or(151936);
                    max_position_embeddings = max_position_embeddings.value_or(32768);
                    rope_theta = rope_theta.value_or(1000000.0);
                    use_qkv_bias = use_qkv_bias.value_or(true);
                } else {
                    throw std::runtime_error("At this point, only qwen2 architecture is supported.");
                }

                new (t) PretrainedConfig();
                t->Architecture = architecture;
                t->BosTokenId = bos_token_id.value();
                t->EosTokenId = eos_token_id.value();
                t->PadTokenId = bos_token_id.value();
                t->HiddenSize = hidden_size;
                t->IntermediateSize = intermediate_size;
                t->VocabSize = vocab_size.value();
                t->NumQueryHeads = num_attention_heads;
                t->NumKeyValHeads = num_key_value_heads;
                t->NumLayers = num_hidden_layers;
                t->MaxPositionEmbeddings = max_position_embeddings.value();
                t->RopeTheta = rope_theta.value();
                t->RmsNormEps = rms_norm_eps;
                t->TiedWordEmbeddings = tie_word_embeddings;
                t->TiedWordEmbeddingsSpecified = true;
                t->UseQKVBias = use_qkv_bias.value();
                t->DType = dtype_from_str(dtype);
            },
            nb::kw_only(),
            nb::arg("architecture"),
            nb::arg("bos_token_id") = nb::none(),
            nb::arg("eos_token_id") = nb::none(),
            nb::arg("hidden_size"),
            nb::arg("intermediate_size"),
            nb::arg("vocab_size") = nb::none(),
            nb::arg("num_attention_heads"),
            nb::arg("num_key_value_heads"),
            nb::arg("num_hidden_layers"),
            nb::arg("max_position_embeddings") = nb::none(),
            nb::arg("rope_theta") = nb::none(),
            nb::arg("rms_norm_eps"),
            nb::arg("tie_word_embeddings"),
            nb::arg("use_qkv_bias") = nb::none(),
            nb::arg("dtype") = "bf16",
            "Create a model configuration.\n\n"
            "Parameters:\n"
            "- architecture: Model family identifier (currently: qwen2).\n"
            "- bos_token_id/eos_token_id: Token IDs; if None, architecture defaults are used.\n"
            "- hidden_size/intermediate_size: Transformer dimensions.\n"
            "- vocab_size: Vocabulary size; if None, architecture default is used.\n"
            "- num_attention_heads/num_key_value_heads: Attention head counts.\n"
            "- num_hidden_layers: Number of transformer blocks.\n"
            "- max_position_embeddings: Max sequence length; if None, architecture default is used.\n"
            "- rope_theta: RoPE base; if None, architecture default is used.\n"
            "- rms_norm_eps: Epsilon for RMSNorm.\n"
            "- tie_word_embeddings: Whether input/output embeddings are tied.\n"
            "- use_qkv_bias: Whether QKV projections use bias; if None, architecture default is used.\n"
            "- dtype: Tensor dtype string (e.g. 'bf16', 'fp16', 'fp32').")
        .def_rw("architecture", &PretrainedConfig::Architecture, "Architecture identifier (enum-backed).")
        .def_rw("bos_token_id", &PretrainedConfig::BosTokenId, "Beginning-of-sequence token id.")
        .def_rw("eos_token_id", &PretrainedConfig::EosTokenId, "End-of-sequence token id.")
        .def_rw("hidden_size", &PretrainedConfig::HiddenSize, "Transformer hidden size.")
        .def_rw("intermediate_size", &PretrainedConfig::IntermediateSize, "FFN intermediate size.")
        .def_rw("vocab_size", &PretrainedConfig::VocabSize, "Vocabulary size.")
        .def_rw("num_attention_heads", &PretrainedConfig::NumQueryHeads, "Number of query attention heads.")
        .def_rw("num_key_value_heads",
                &PretrainedConfig::NumKeyValHeads,
                "Number of key/value attention heads (for GQA/MQA).")
        .def_rw("num_hidden_layers", &PretrainedConfig::NumLayers, "Number of transformer layers/blocks.")
        .def_rw("max_position_embeddings",
                &PretrainedConfig::MaxPositionEmbeddings,
                "Maximum supported sequence length.")
        .def_rw("rope_theta", &PretrainedConfig::RopeTheta, "RoPE base parameter (theta).")
        .def_rw("rms_norm_eps", &PretrainedConfig::RmsNormEps, "Epsilon used in RMSNorm.")
        .def_prop_rw(
            "tie_word_embeddings",
            [](const PretrainedConfig& c) { return c.TiedWordEmbeddings; },
            [](PretrainedConfig& c, bool tied) {
                c.TiedWordEmbeddings = tied;
                c.TiedWordEmbeddingsSpecified = true;
            },
            "Whether input/output embeddings are tied.")
        .def_rw("use_qkv_bias", &PretrainedConfig::UseQKVBias, "Whether QKV projections use bias.")
        .def_prop_rw(
            "dtype",
            [](const PretrainedConfig* cfg) { return dtype_to_str(cfg->DType); },
            [](PretrainedConfig* cfg, const std::string& dtype_str) { cfg->DType = dtype_from_str(dtype_str); },
            "Model dtype as a string (e.g. 'bf16', 'fp16', 'fp32').")
        .def_prop_ro("head_size",
                     &PretrainedConfig::head_size,
                     "Attention head size (= hidden_size / num_attention_heads).")
        .def_prop_ro("qkv_channels", &PretrainedConfig::qkv_channels, "Total QKV channel count used internally.")
        .def_prop_ro("model_name",
                     &PretrainedConfig::model_name,
                     "Canonical model name derived from the configuration.")
        .def_static(
            "from_pretrained",
            [](const std::string& name, const std::string& dtype_str) -> PretrainedConfig* {
                std::string hf_path = get_hf_model_files(name);
                if (hf_path.empty()) {
                    throw std::runtime_error("Could not find model files for " + name);
                }
                std::string config_path = hf_path + "/config.json";
                auto cfg = load_pretrained_config(config_path.c_str(), dtype_from_str(dtype_str));
                return cfg.release();  // Transfer ownership of polymorphic object
            },
            nb::arg("name"),
            nb::arg("dtype"),
            "Load a config.json from a HuggingFace model directory.\n\n"
            "Parameters:\n"
            "- name: HuggingFace model name or local cache key.\n"
            "- dtype: Override dtype for the loaded configuration.\n\n"
            "Returns: PretrainedConfig")
        .def_static(
            "from_name",
            [](const std::string& name, const std::string& dtype_str) -> PretrainedConfig* {
                auto cfg = create_pretrained_config_from_name(name, dtype_from_str(dtype_str));
                if (!cfg) {
                    throw std::runtime_error("Unknown model name: " + name);
                }
                return cfg.release();  // Transfer ownership of polymorphic object
            },
            nb::arg("name"),
            nb::arg("dtype"),
            "Load a configuration from a config.json path or directory.\n\n"
            "Parameters:\n"
            "- name: Path to config.json or a directory containing it.\n"
            "- dtype: Desired dtype.\n\n"
            "Returns: PretrainedConfig");

    nb::class_<RuntimeOptions>(
        m,
        "RuntimeOptions",
        "Execution/training options controlling recomputation, offloading, sharding, and dtypes.\n\n"
        "Recomputation trades compute for memory. Offloading trades host/device transfers for VRAM.\n\n"
        "Backwards-compatibility: `LLamaOptions` is an alias of this class.")
        .def(
            "__init__",
            [](RuntimeOptions* t,
               const std::string& recompute,
               bool offload_residual,
               bool use_cuda_graphs,
               bool trigger_timing_events,
               bool cpu_training,
               bool offload_master,
               bool offload_quants,
               bool offload_optimizer,
               bool offload_grads,
               bool use_zero_copy,
               bool use_write_combined,
               bool shard_weights,
               bool persistent_quants,
               bool shard_gradients,
               bool use_all_to_all_reduce,
               bool init_projections_to_zero,
               bool debug_memory_breakdown,
               int lmhead_chunks,
               bool skip_ignored_lmhead_rows,
               int attn_bwd_chunks,
               bool long_context,
               const std::string matmul_type,
               const std::string gradient_type,
               const std::string master_dtype,
               const std::string& recipe,
               const std::string& matmul_backend,
               bool use_fused_rope,
               const std::string& fp8_weight_cache,
               bool doc_masking,
               int fp8_amax_history,
               bool fp8_pow2_scales,
               bool fp4_four_over_six,
               const std::string& fp4_backend,
               int skip_quant_first_layers,
               int skip_quant_last_layers,
               bool use_dsl_ir) {
                // Build recipe options
                recipes::RecipeConfig recipe_options;
                recipe_options.fp8_amax_history_len = fp8_amax_history;
                recipe_options.fp8_pow2_scales = fp8_pow2_scales;
                recipe_options.fp4_four_over_six = fp4_four_over_six;
                recipe_options.fp4_backend = matmul_backend_from_str(fp4_backend);
                recipe_options.skip_quant_first_layers = skip_quant_first_layers;
                recipe_options.skip_quant_last_layers = skip_quant_last_layers;

                // Create the training recipe
                auto training_recipe = recipes::RecipeFactory::create(recipe.empty() ? "bf16" : recipe, recipe_options);
                EMatmulBackend backend = training_recipe->matmul_backend();
                if (!matmul_backend.empty()) {
                    backend = matmul_backend_from_str(matmul_backend);
                }

                // Parse recompute level
                RecomputeLevel recompute_level = RuntimeOptions::parse_recompute_level(recompute);

                // When cpu_training is enabled, force internal offload flags
                const bool eff_offload_master = cpu_training || offload_master;
                const bool eff_offload_grads = cpu_training || offload_grads;

                new (t) RuntimeOptions{.Recompute = recompute_level,
                                       .OffloadResidual = offload_residual,
                                       .LMHeadChunks = lmhead_chunks,
                                       .SkipIgnoredLMHeadRows = skip_ignored_lmhead_rows,
                                       .AttBwdChunks = attn_bwd_chunks,
                                       .LongContext = long_context,
                                       .UseCudaGraphs = cpu_training ? false : use_cuda_graphs,
                                       .TriggerTimingEvents = trigger_timing_events,
                                       .CpuTraining = cpu_training,
                                       .OffloadMaster = eff_offload_master,
                                       .OffloadQuants = offload_quants,
                                       .OffloadOptimizer = offload_optimizer,
                                       .OffloadGrads = eff_offload_grads,
                                       .UseZeroCopy = use_zero_copy,
                                       .UseWriteCombined = use_write_combined,
                                       .ShardWeights = shard_weights,
                                       .PersistentQuants = persistent_quants,
                                       .ShardGradients = shard_gradients,
                                       .UseAllToAllReduce = use_all_to_all_reduce,
                                       .InitProjectionsToZero = init_projections_to_zero,
                                       .DebugMemoryBreakdown = debug_memory_breakdown,
                                       .TrainingRecipe = std::move(training_recipe),
                                       .RecipeOptions = recipe_options,
                                       .UseFusedRope = use_fused_rope,
                                       .Fp8WeightCache = fp8_weight_cache_mode_from_str(fp8_weight_cache),
                                       .DocMasking = doc_masking,
                                       .UseDslIr = use_dsl_ir,
                                       .MatmulBackend = backend,
                                       .MatmulType = opt_dtype_from_str(matmul_type),
                                       .GradientType = opt_dtype_from_str(gradient_type),
                                       .MasterDType = opt_dtype_from_str(master_dtype)};
            },
            nb::kw_only(),
            nb::arg("recompute") = "true",
            nb::arg("offload_residual") = false,
            nb::arg("use_cuda_graphs") = true,
            nb::arg("trigger_timing_events") = false,
            nb::arg("cpu_training") = false,
            nb::arg("offload_master") = false,
            nb::arg("offload_quants") = false,
            nb::arg("offload_optimizer") = false,
            nb::arg("offload_grads") = false,
            nb::arg("use_zero_copy") = false,
            nb::arg("use_write_combined") = false,
            nb::arg("shard_weights") = false,
            nb::arg("persistent_quants") = false,
            nb::arg("shard_gradients") = false,
            nb::arg("use_all_to_all_reduce") = false,
            nb::arg("init_projections_to_zero") = false,
            nb::arg("debug_memory_breakdown") = false,
            nb::arg("lmhead_chunks") = 1,
            nb::arg("skip_ignored_lmhead_rows") = false,
            nb::arg("attn_bwd_chunks") = 1,
            nb::arg("long_context") = false,
            nb::arg("matmul_type") = "",
            nb::arg("gradient_type") = "",
            nb::arg("master_dtype") = "",
            nb::arg("recipe") = "bf16",
            nb::arg("matmul_backend") = "",
            nb::arg("use_fused_rope") = false,
            nb::arg("fp8_weight_cache") = "auto",
            nb::arg("doc_masking") = true,
            nb::arg("fp8_amax_history") = 1024,
            nb::arg("fp8_pow2_scales") = false,
            nb::arg("fp4_four_over_six") = true,
            nb::arg("fp4_backend") = "cutlass",
            nb::arg("skip_quant_first_layers") = 0,
            nb::arg("skip_quant_last_layers") = 0,
            nb::arg("use_dsl_ir") = true,
            "Create runtime/training options.\n\n"
            "Parameters:\n"
            "- recompute: Enable activation recomputation ('true' or 'false').\n"
            "  - 'false': Save all activations. Maximum memory, fastest training.\n"
            "  - 'true': Recompute intermediates from checkpoints. Saves ~17% VRAM.\n"
            "- offload_*: Offload specific buffers/states; may reduce VRAM at performance cost.\n"
            "- use_cuda_graphs: Enable CUDA graphs where supported.\n"
            "- trigger_timing_events: Log additional timing information.\n"
            "- shard_*: Enable sharding of weights/gradients across GPUs.\n"
            "- use_all_to_all_reduce: Use all-to-all based reduction (if supported by backend).\n"
            "- *_type/master_dtype: Dtype strings (empty means default/auto for optional fields).\n"
            "- recipe: Training recipe (bf16, fp8-hybrid, nvfp4).\n"
            "- matmul_backend: Matmul backend (auto, cublaslt, cutlass).\n"
            "- use_fused_rope: Use fused RoPE kernel with on-the-fly cos/sin computation.\n"
            "- fp8_weight_cache: Cache FP8 copies of frozen weights under fp8-hybrid ('auto', 'on', 'off').\n"
            "- doc_masking: Enable document-level attention masking for packed sequences.\n"
            "- fp8_amax_history: FP8 delayed scaling amax history length (for fp8-hybrid recipe).\n"
            "- fp8_pow2_scales: Round FP8 scales down to powers of two (fp8-hybrid), so a token's\n"
            "  quantized bits do not depend on the other tokens of its tensor.\n"
            "- fp4_backend: FP4 matmul backend (cudnn, cutlass).\n"
            "- skip_quant_first_layers: Skip quantization for first N layers.\n"
            "- skip_quant_last_layers: Skip quantization for last N layers.\n"
            "- use_dsl_ir: Deprecated (DSL backend is always enabled).")
        .def_prop_rw(
            "recompute",
            [](const RuntimeOptions& self) { return std::string(self.recompute_level_name()); },
            [](RuntimeOptions& self, const std::string& level) {
                self.Recompute = RuntimeOptions::parse_recompute_level(level);
            },
            "Enable activation recomputation: 'true' or 'false'.")
        .def_rw("offload_residual", &RuntimeOptions::OffloadResidual, "Offload residual stream buffers.")
        .def_rw("offload_saved_tensors",
                &RuntimeOptions::OffloadSavedTensors,
                "Offload per-layer saved-for-backward tensors to pinned host (requires recompute)")
        .def_rw("lmhead_chunks", &RuntimeOptions::LMHeadChunks, "Split LM head computation into this many chunks.")
        .def_rw("skip_ignored_lmhead_rows",
                &RuntimeOptions::SkipIgnoredLMHeadRows,
                "Drop rows whose target == -100 before the lm_head matmul (Gap 2). "
                "Disables CUDA graphs because n_valid varies per step.")
        .def_rw("attn_bwd_chunks", &RuntimeOptions::AttBwdChunks, "Split attention backward into this many chunks.")
        .def_rw("long_context",
                &RuntimeOptions::LongContext,
                "Enable tiled MLP execution for long context training (reduces memory at long seq_len).")
        .def_rw("use_cuda_graphs", &RuntimeOptions::UseCudaGraphs, "Enable CUDA graphs for steady-state execution.")
        .def_rw("trigger_timing_events", &RuntimeOptions::TriggerTimingEvents, "Log additional timing information.")
        .def_rw("cpu_training",
                &RuntimeOptions::CpuTraining,
                "CPU-RAM centric training: stream weights & gradients per-layer, run optimizer on CPU.")
        .def_rw("offload_master", &RuntimeOptions::OffloadMaster, "Offload FP32 master weights (optimizer state).")
        .def_rw("offload_quants", &RuntimeOptions::OffloadQuants, "Offload quantized weights (if applicable).")
        .def_rw("offload_optimizer",
                &RuntimeOptions::OffloadOptimizer,
                "Offload optimizer state (momentum and variance buffers).")
        .def_rw("offload_grads", &RuntimeOptions::OffloadGrads, "Offload gradients.")
        .def_rw("offload_experts",
                &RuntimeOptions::OffloadExperts,
                "Offload MoE expert NF4 weights to CPU, stream on-demand.")
        .def_rw("selective_expert_dequant",
                &RuntimeOptions::SelectiveExpertDequant,
                "Only dequantize router-selected experts (reduces memory).")
        .def_rw("use_zero_copy", &RuntimeOptions::UseZeroCopy, "Use zero-copy buffers where supported.")
        .def_rw("use_write_combined", &RuntimeOptions::UseWriteCombined, "Use write-combined host memory (pinned).")
        .def_rw("shard_weights", &RuntimeOptions::ShardWeights, "Shard model weights across GPUs.")
        .def_rw("persistent_quants", &RuntimeOptions::PersistentQuants, "Keep quant buffers persistent across steps.")
        .def_rw("shard_gradients", &RuntimeOptions::ShardGradients, "Shard gradients across GPUs.")
        .def_rw("use_all_to_all_reduce",
                &RuntimeOptions::UseAllToAllReduce,
                "Use all-to-all reduce strategy when reducing gradients.")
        .def_rw("init_projections_to_zero",
                &RuntimeOptions::InitProjectionsToZero,
                "Initialize certain projections to zero (for experiments).")
        .def_rw("debug_memory_breakdown",
                &RuntimeOptions::DebugMemoryBreakdown,
                "Print detailed memory breakdown after model allocation.")
        .def_rw("use_fused_rope",
                &RuntimeOptions::UseFusedRope,
                "Use fused RoPE kernel with on-the-fly cos/sin computation.")
        .def_rw("doc_masking",
                &RuntimeOptions::DocMasking,
                "Enable document-level attention masking for packed sequences.")
        .def_rw("glm_rollout_parity",
                &RuntimeOptions::GlmRolloutParity,
                "Use recurrent KDA forward and fixed-reduction GEMMs for GLM GRPO.")
        .def_rw("moe_rollout_parity",
                &RuntimeOptions::MoeRolloutParity,
                "Keep BF16 MoE rollout/scoring arithmetic consistent across batch shapes.")
        .def_rw("use_dsl_ir", &RuntimeOptions::UseDslIr, "Deprecated (DSL backend is always enabled).")
        .def_rw("dsl_ir_json", &RuntimeOptions::DslIrJson, "DSL IR JSON payload (generated at compile time).")
        .def_rw("jit_kernel_manifests",
                &RuntimeOptions::JitKernelManifests,
                "JIT kernel manifests: maps kernel name -> manifest JSON path.")
        .def_rw("router_aux_loss_coef",
                &RuntimeOptions::RouterAuxLossCoef,
                "MoE aux loss coefficient (-1 = use model config).")
        .def_rw("router_z_loss_coef",
                &RuntimeOptions::RouterZLossCoef,
                "MoE z-loss coefficient (-1 = use model config).")
        .def_rw("ep_size", &RuntimeOptions::EPSize, "Expert parallelism size (1 = no EP, all experts replicated).")
        .def_rw("ep_load_balance_threshold",
                &RuntimeOptions::EPLoadBalanceThreshold,
                "LLEP adaptive threshold: LPT activates when max/mean GPU load exceeds this (default 1.3).")
        .def_rw("ep_plan_refresh_interval",
                &RuntimeOptions::EPPlanRefreshInterval,
                "LLEP sticky plans: recompute the LPT plan every N forward dispatches per layer (default 16, 1 = every "
                "step).")
        .def_rw("sequence_chunks",
                &RuntimeOptions::SequenceChunks,
                "Chunked-sequence training: process the sequence as N KV-checkpointed chunks (1 = off).")
        .def_rw("allow_packed_chunked_gdn",
                &RuntimeOptions::AllowPackedChunkedGdn,
                "Chunked-sequence training on a model with gated-delta-rule / causal-conv layers: run rows that pack\n"
                "several supervised documents although those layers carry their state across document starts (only\n"
                "attention isolates documents under chunks). Default false: such a step is refused.")
        .def_prop_rw(
            "matmul_type",
            [](const RuntimeOptions* opt) { return opt->matmul_dtype(); },
            [](RuntimeOptions* opt, const std::string& dtype_str) { opt->MatmulType = opt_dtype_from_str(dtype_str); },
            "Optional override dtype for matmul kernels (empty/None means default).")
        .def_prop_rw(
            "gradient_type",
            [](const RuntimeOptions* opt) { return opt->grad_dtype(); },
            [](RuntimeOptions* opt, const std::string& dtype_str) {
                opt->GradientType = opt_dtype_from_str(dtype_str);
            },
            "Optional override dtype for gradient computations (empty/None means default).")
        .def_prop_rw(
            "master_dtype",
            [](const RuntimeOptions* opt) { return cast_opt_dtype(opt->MasterDType); },
            [](RuntimeOptions* opt, const std::string& dtype_str) { opt->MasterDType = opt_dtype_from_str(dtype_str); },
            "Optional override dtype for master weights (empty/None means default).")
        .def_prop_rw(
            "matmul_backend",
            [](const RuntimeOptions* opt) { return matmul_backend_to_str(opt->MatmulBackend); },
            [](RuntimeOptions* opt, const std::string& backend_str) {
                opt->MatmulBackend = matmul_backend_from_str(backend_str);
            },
            "Matmul backend (auto, cublaslt, cutlass).")
        .def_prop_ro(
            "recipe_name",
            [](const RuntimeOptions* opt) { return std::string(opt->recipe_name()); },
            "Current training recipe name.")
        .def_prop_ro(
            "fp8_enabled",
            [](const RuntimeOptions* opt) { return opt->fp8_forward_enabled(); },
            "Whether FP8 forward pass is enabled.")
        .def_prop_ro("fp4_enabled", &RuntimeOptions::fp4_enabled, "Whether FP4 training is enabled.")
        .def(
            "set_recipe",
            [](RuntimeOptions* opt, const std::string& recipe_name) {
                opt->TrainingRecipe = recipes::RecipeFactory::create(recipe_name, opt->RecipeOptions);
                opt->MatmulBackend = opt->TrainingRecipe->matmul_backend();
            },
            nb::arg("recipe_name"),
            "Set training recipe by name (bf16, fp8-hybrid, nvfp4).");

    nb::class_<LoRAAdapterConfig>(m,
                                  "LoRAAdapterConfig",
                                  "LoRA (Low-Rank Adaptation) adapter configuration.\n\n"
                                  "Controls which modules receive LoRA adapters and with which rank/scaling/dtype.\n\n"
                                  "Backwards-compatibility: `LoRAConfig` is an alias of this class.")
        .def(
            "__init__",
            [](LoRAAdapterConfig* t,
               int rank,
               float alpha,
               float dropout,
               const std::vector<std::string>& target_modules,
               const std::string& dtype,
               bool use_rslora,
               bool train_router,
               int expert_rank) {
                if (expert_rank < 0) throw std::invalid_argument("LoRAAdapterConfig: expert_rank must not be negative");
                new (t) LoRAAdapterConfig{.Rank = rank,
                                          .ExpertRank = expert_rank,
                                          .Alpha = alpha,
                                          .Dropout = dropout,
                                          .TargetModules =
                                              std::set<std::string>(target_modules.begin(), target_modules.end()),
                                          .DType = dtype.empty() ? ETensorDType::BF16 : dtype_from_str(dtype),
                                          .UseRSLoRA = use_rslora,
                                          .TrainRouter = train_router};
            },
            nb::kw_only(),
            nb::arg("rank") = 8,
            nb::arg("alpha") = 16.0f,
            nb::arg("dropout") = 0.0f,
            nb::arg("target_modules") = std::vector<std::string>{"q_proj", "k_proj", "v_proj", "o_proj"},
            nb::arg("dtype") = "bf16",
            nb::arg("use_rslora") = false,
            nb::arg("train_router") = false,
            nb::arg("expert_rank") = 0,
            "Create a LoRA configuration.\n\n"
            "Parameters:\n"
            "- rank: LoRA rank.\n"
            "- alpha: LoRA alpha (scaling numerator).\n"
            "- dropout: LoRA dropout probability.\n"
            "- target_modules: Module name suffixes to apply LoRA to.\n"
            "- dtype: Adapter dtype.\n"
            "- use_rslora: Enable RS-LoRA scaling variant.\n"
            "- train_router: Train MoE router gate during LoRA fine-tuning.\n"
            "- expert_rank: Rank of the routed-expert adapters (0 = rank); exported as PEFT rank_pattern.")
        .def_rw("rank", &LoRAAdapterConfig::Rank, "LoRA rank.")
        .def_rw("expert_rank", &LoRAAdapterConfig::ExpertRank, "Routed-expert LoRA rank (0 = rank).")
        .def_rw("alpha", &LoRAAdapterConfig::Alpha, "LoRA alpha.")
        .def_rw("dropout", &LoRAAdapterConfig::Dropout, "LoRA dropout probability.")
        .def_rw("use_rslora", &LoRAAdapterConfig::UseRSLoRA, "Whether to use RS-LoRA variant.")
        .def_rw("train_router", &LoRAAdapterConfig::TrainRouter, "Train MoE router gate during LoRA fine-tuning.")
        .def_prop_rw(
            "target_modules",
            [](const LoRAAdapterConfig* cfg) {
                return std::vector<std::string>(cfg->TargetModules.begin(), cfg->TargetModules.end());
            },
            [](LoRAAdapterConfig* cfg, const std::vector<std::string>& modules) {
                cfg->TargetModules = std::set<std::string>(modules.begin(), modules.end());
            },
            "List of module suffixes the adapter should apply to.")
        .def_prop_rw(
            "dtype",
            [](const LoRAAdapterConfig* cfg) { return dtype_to_str(cfg->DType); },
            [](LoRAAdapterConfig* cfg, const std::string& dtype_str) { cfg->DType = dtype_from_str(dtype_str); },
            "Adapter dtype as a string.")
        .def_prop_ro("scaling", &LoRAAdapterConfig::scaling, "Computed scaling factor (= alpha / rank, RS-LoRA aware).")
        .def("applies_to",
             &LoRAAdapterConfig::applies_to,
             nb::arg("module_name"),
             "Return True if LoRA should be applied to `module_name`.")
        .def(
            "__repr__",
            [](const LoRAAdapterConfig& cfg) {
                std::string modules;
                for (const auto& m : cfg.TargetModules) {
                    if (!modules.empty()) modules += ", ";
                    modules += "'" + m + "'";
                }
                return fmt::format("LoRAAdapterConfig(rank={}, expert_rank={}, alpha={}, dropout={}, "
                                   "target_modules=[{}], dtype='{}', use_rslora={}, train_router={})",
                                   cfg.Rank,
                                   cfg.ExpertRank,
                                   cfg.Alpha,
                                   cfg.Dropout,
                                   modules,
                                   dtype_to_str(cfg.DType),
                                   cfg.UseRSLoRA,
                                   cfg.TrainRouter);
            },
            "Return a debug string representation.");

    // QLoRA quantization strategy enum
    nb::enum_<modules::QLoRAQuantStrategy>(m, "QLoRAQuantStrategy", "Quantization strategy for QLoRA base weights.")
        .value("NONE", modules::QLoRAQuantStrategy::None, "No quantization (regular LoRA with BF16 base model)")
        .value("FP8", modules::QLoRAQuantStrategy::FP8, "FP8 E4M3 with per-block scales")
        .value("NVFP4", modules::QLoRAQuantStrategy::NVFP4, "FP4 E2M1 with two-level block scales (Blackwell SM100+)")
        .value("BNB", modules::QLoRAQuantStrategy::BitsAndBytes, "BitsAndBytes NF4 with per-block absmax (any GPU)")
        .value("PREQUANT_FP8", modules::QLoRAQuantStrategy::PrequantFP8, "Pre-quantized HF FP8 (DeepSeek-V3/R1)")
        .value("PREQUANT_NVFP4", modules::QLoRAQuantStrategy::PrequantNVFP4, "Pre-quantized HF NVFP4 (ModelOpt)")
        .value("PREQUANT_MXFP4", modules::QLoRAQuantStrategy::PrequantMXFP4, "Pre-quantized HF MXFP4")
        .value("PREQUANT_BNB_NF4", modules::QLoRAQuantStrategy::PrequantBnBNF4, "Pre-quantized HF BitsAndBytes NF4");

    nb::class_<modules::QLoRAConfig>(
        m,
        "QLoRAConfig",
        "QLoRA (Quantized LoRA) configuration for memory-efficient adapter training.\n\n"
        "Configures quantization of base model weights. The base model is stored in a\n"
        "quantized format (FP8, FP4, or NF4) while LoRA adapters remain in full precision.\n\n"
        "Use QLoRAConfig.fp8(), QLoRAConfig.nvfp4(), or QLoRAConfig.bnb() factory methods.")
        .def(
            "__init__",
            [](modules::QLoRAConfig* t,
               bool enabled,
               const std::string& strategy,
               int block_size,
               const std::string& base_dtype,
               const std::string& adapter_dtype) {
                modules::QLoRAQuantStrategy strat = modules::QLoRAQuantStrategy::None;
                if (strategy == "fp8" || strategy == "FP8") {
                    strat = modules::QLoRAQuantStrategy::FP8;
                } else if (strategy == "nvfp4" || strategy == "NVFP4" || strategy == "fp4") {
                    strat = modules::QLoRAQuantStrategy::NVFP4;
                } else if (strategy == "bnb" || strategy == "BNB" || strategy == "bitsandbytes" || strategy == "nf4") {
                    strat = modules::QLoRAQuantStrategy::BitsAndBytes;
                } else if (strategy == "prequant_fp8") {
                    strat = modules::QLoRAQuantStrategy::PrequantFP8;
                } else if (strategy == "prequant_nvfp4") {
                    strat = modules::QLoRAQuantStrategy::PrequantNVFP4;
                } else if (strategy == "prequant_mxfp4") {
                    strat = modules::QLoRAQuantStrategy::PrequantMXFP4;
                } else if (strategy == "prequant_bnb_nf4" || strategy == "prequant_bnb") {
                    strat = modules::QLoRAQuantStrategy::PrequantBnBNF4;
                } else if (!strategy.empty() && strategy != "none") {
                    throw std::runtime_error("Unknown QLoRA strategy: " + strategy +
                                             " (valid: none, fp8, nvfp4, bnb, prequant_fp8, prequant_nvfp4, "
                                             "prequant_mxfp4, prequant_bnb_nf4)");
                }

                new (t) modules::QLoRAConfig{
                    .enabled = enabled,
                    .strategy = strat,
                    .scale_config = {.block_size = block_size},
                    .base_dtype = base_dtype.empty() ? ETensorDType::FP8_E4M3 : dtype_from_str(base_dtype),
                    .adapter_dtype = adapter_dtype.empty() ? ETensorDType::BF16 : dtype_from_str(adapter_dtype)};
            },
            nb::kw_only(),
            nb::arg("enabled") = false,
            nb::arg("strategy") = "none",
            nb::arg("block_size") = 128,
            nb::arg("base_dtype") = "",
            nb::arg("adapter_dtype") = "bf16",
            "Create a QLoRA configuration.\n\n"
            "Parameters:\n"
            "- enabled: Whether QLoRA is enabled.\n"
            "- strategy: Quantization strategy ('none', 'fp8', 'nvfp4', 'bnb').\n"
            "- block_size: Block size for per-block quantization (FP8: 64/128/256, FP4: 16, BnB: 64).\n"
            "- base_dtype: Storage dtype for quantized base weights.\n"
            "- adapter_dtype: Dtype for LoRA adapter weights (not quantized).")
        .def_rw("enabled", &modules::QLoRAConfig::enabled, "Whether QLoRA is enabled.")
        .def_prop_rw(
            "strategy",
            [](const modules::QLoRAConfig* cfg) { return modules::to_string(cfg->strategy); },
            [](modules::QLoRAConfig* cfg, const std::string& strat) {
                if (strat == "fp8" || strat == "FP8") {
                    cfg->strategy = modules::QLoRAQuantStrategy::FP8;
                } else if (strat == "nvfp4" || strat == "NVFP4" || strat == "fp4") {
                    cfg->strategy = modules::QLoRAQuantStrategy::NVFP4;
                } else if (strat == "bnb" || strat == "BNB" || strat == "bitsandbytes" || strat == "nf4") {
                    cfg->strategy = modules::QLoRAQuantStrategy::BitsAndBytes;
                } else if (strat == "prequant_fp8") {
                    cfg->strategy = modules::QLoRAQuantStrategy::PrequantFP8;
                } else if (strat == "prequant_nvfp4") {
                    cfg->strategy = modules::QLoRAQuantStrategy::PrequantNVFP4;
                } else if (strat == "prequant_mxfp4") {
                    cfg->strategy = modules::QLoRAQuantStrategy::PrequantMXFP4;
                } else if (strat == "prequant_bnb_nf4" || strat == "prequant_bnb") {
                    cfg->strategy = modules::QLoRAQuantStrategy::PrequantBnBNF4;
                } else {
                    cfg->strategy = modules::QLoRAQuantStrategy::None;
                }
            },
            "Quantization strategy as a string.")
        .def_prop_rw(
            "block_size",
            [](const modules::QLoRAConfig* cfg) { return cfg->scale_config.block_size; },
            [](modules::QLoRAConfig* cfg, int size) { cfg->scale_config.block_size = size; },
            "Block size for per-block quantization.")
        .def_prop_rw(
            "base_dtype",
            [](const modules::QLoRAConfig* cfg) { return dtype_to_str(cfg->base_dtype); },
            [](modules::QLoRAConfig* cfg, const std::string& dtype_str) {
                cfg->base_dtype = dtype_from_str(dtype_str);
            },
            "Storage dtype for quantized base weights.")
        .def_prop_rw(
            "adapter_dtype",
            [](const modules::QLoRAConfig* cfg) { return dtype_to_str(cfg->adapter_dtype); },
            [](modules::QLoRAConfig* cfg, const std::string& dtype_str) {
                cfg->adapter_dtype = dtype_from_str(dtype_str);
            },
            "Dtype for LoRA adapter weights.")
        .def_rw("enable_four_over_six",
                &modules::QLoRAConfig::enable_four_over_six,
                "Enable Four Over Six (4/6) adaptive block scaling for NVFP4 quantization.")
        .def_prop_ro("is_quantized",
                     &modules::QLoRAConfig::is_quantized,
                     "Whether quantization is active (enabled and strategy != None).")
        .def_prop_ro("is_fp4", &modules::QLoRAConfig::is_fp4, "Whether using FP4 quantization.")
        .def_prop_ro("is_fp8", &modules::QLoRAConfig::is_fp8, "Whether using FP8 quantization.")
        .def_prop_ro("is_bnb", &modules::QLoRAConfig::is_bnb, "Whether using BitsAndBytes NF4 quantization.")
        .def_static(
            "fp8",
            [](int block_size) { return modules::QLoRAConfig::fp8(block_size); },
            nb::arg("block_size") = 128,
            "Create FP8 QLoRA configuration.\n\n"
            "Parameters:\n- block_size: Block size for per-block quantization (64, 128, or 256).\n\n"
            "Returns: QLoRAConfig with FP8 E4M3 base weights.")
        .def_static(
            "nvfp4",
            []() { return modules::QLoRAConfig::nvfp4(); },
            "Create NVFP4 QLoRA configuration.\n\n"
            "Requires Blackwell GPU (SM100+) for native FP4 instructions.\n"
            "Uses two-level block scaling: FP8 E4M3 per 16 values, FP32 global scale.\n\n"
            "Returns: QLoRAConfig with FP4 E2M1 base weights.")
        .def_static(
            "none",
            []() { return modules::QLoRAConfig::none(); },
            "Create disabled QLoRA configuration (regular LoRA).\n\n"
            "Returns: QLoRAConfig with quantization disabled.")
        .def_static(
            "bnb",
            [](int block_size, bool double_quant) { return modules::QLoRAConfig::bnb(block_size, double_quant); },
            nb::arg("block_size") = 64,
            nb::arg("double_quant") = true,
            "Create BitsAndBytes NF4 QLoRA configuration.\n\n"
            "Works on any CUDA GPU (no SM89+ or SM100+ requirement).\n"
            "Uses NF4 (Normal Float 4-bit) quantization with per-block absmax scaling.\n\n"
            "Parameters:\n"
            "- block_size: Number of consecutive elements per quantization block (64, 128, 256, 512).\n"
            "- double_quant: Enable double quantization (quantize absmax to INT8) for extra memory savings.\n\n"
            "Returns: QLoRAConfig with NF4 base weights.")
        .def_static(
            "prequant_fp8",
            []() { return modules::QLoRAConfig::prequant_fp8(); },
            "Create pre-quantized FP8 QLoRA configuration.\n\n"
            "For loading HF models with fine-grained FP8 quantization (e.g., DeepSeek-V3/R1).\n"
            "No online quantization — weights are loaded as-is from safetensors.\n\n"
            "Returns: QLoRAConfig for pre-quantized FP8 loading.")
        .def_static(
            "prequant_nvfp4",
            []() { return modules::QLoRAConfig::prequant_nvfp4(); },
            "Create pre-quantized NVFP4 QLoRA configuration.\n\n"
            "For loading HF models quantized with NVIDIA ModelOpt NVFP4.\n"
            "Uses two-level scaling: FP8 E4M3 block scales + FP32 global scale.\n\n"
            "Returns: QLoRAConfig for pre-quantized NVFP4 loading.")
        .def_static(
            "prequant_mxfp4",
            []() { return modules::QLoRAConfig::prequant_mxfp4(); },
            "Create pre-quantized MXFP4 QLoRA configuration.\n\n"
            "For loading HF models with microscaling FP4 quantization.\n"
            "Uses E8M0 shared exponents per 32-element block.\n\n"
            "Returns: QLoRAConfig for pre-quantized MXFP4 loading.")
        .def_static(
            "prequant_bnb",
            [](bool double_quant) { return modules::QLoRAConfig::prequant_bnb(double_quant); },
            nb::arg("double_quant") = false,
            "Create pre-quantized BitsAndBytes NF4 QLoRA configuration.\n\n"
            "For loading HF models saved with bitsandbytes 4-bit quantization.\n"
            "Packed NF4 data with per-block absmax scaling. Works on any CUDA GPU.\n\n"
            "Parameters:\n"
            "- double_quant: Whether the HF source uses double quantization (INT8 absmax).\n"
            "  When true, the loader recovers FP32 absmax from nested quantization state.\n\n"
            "Returns: QLoRAConfig for pre-quantized BnB NF4 loading.")
        .def_rw("bnb_double_quant",
                &modules::QLoRAConfig::bnb_double_quant,
                "Enable double quantization for BnB (quantize absmax values to INT8).")
        .def_rw("prequant_compressed_tensors",
                &modules::QLoRAConfig::prequant_compressed_tensors,
                "Pre-quantized NVFP4 from a compressed-tensors export (weight_packed / weight_scale / "
                "weight_global_scale, encode convention) instead of ModelOpt.")
        .def_rw("bnb_double_quant_group_size",
                &modules::QLoRAConfig::bnb_double_quant_group_size,
                "Group size for double quantization (number of absmax values per group).")
        .def_rw("num_experts",
                &modules::QLoRAConfig::num_experts,
                "Number of experts for MoE models (0 = dense model, >0 = MoE model).")
        .def_rw("num_experts_per_tok",
                &modules::QLoRAConfig::num_experts_per_tok,
                "Number of experts selected per token (top-k routing).")
        .def_rw("moe_intermediate_size",
                &modules::QLoRAConfig::moe_intermediate_size,
                "Per-expert MLP intermediate size (0 = use regular intermediate_size).")
        .def_prop_ro("is_moe", &modules::QLoRAConfig::is_moe, "Whether this is an MoE model (num_experts > 0).")
        .def_prop_ro("is_prequantized",
                     &modules::QLoRAConfig::is_prequantized,
                     "Whether loading a pre-quantized HF model (no online quantization).")
        .def_prop_rw(
            "modules_to_not_convert",
            [](const modules::QLoRAConfig* cfg) {
                nb::list result;
                for (const auto& m : cfg->modules_to_not_convert) {
                    result.append(nb::cast(m));
                }
                return result;
            },
            [](modules::QLoRAConfig* cfg, const nb::list& modules) {
                cfg->modules_to_not_convert.clear();
                for (auto item : modules) {
                    cfg->modules_to_not_convert.push_back(nb::cast<std::string>(item));
                }
            },
            "HF module paths that should NOT be quantized (loaded as full-precision).")
        .def(
            "__repr__",
            [](const modules::QLoRAConfig& cfg) {
                if (cfg.is_bnb()) {
                    return fmt::format("QLoRAConfig(enabled={}, strategy='{}', block_size={}, bnb_double_quant={}, "
                                       "adapter_dtype='{}')",
                                       cfg.enabled,
                                       modules::to_string(cfg.strategy),
                                       cfg.scale_config.block_size,
                                       cfg.bnb_double_quant,
                                       dtype_to_str(cfg.adapter_dtype));
                }
                return fmt::format(
                    "QLoRAConfig(enabled={}, strategy='{}', block_size={}, base_dtype='{}', adapter_dtype='{}')",
                    cfg.enabled,
                    modules::to_string(cfg.strategy),
                    cfg.scale_config.block_size,
                    dtype_to_str(cfg.base_dtype),
                    dtype_to_str(cfg.adapter_dtype));
            },
            "Return a debug string representation.");

    // Optimizer type enum
    nb::enum_<optimizers::OptimizerType>(
        m,
        "OptimizerType",
        "Optimizer algorithm types.\n\n"
        "Values:\n"
        "- ADAMW: Full-precision AdamW.\n"
        "- ADAMW_8BIT: 8-bit AdamW with blockwise quantization.\n"
        "- NORMUON: NorMuon hybrid optimizer (orthogonalized momentum for 2D weights, AdamW for others).")
        .value("ADAMW", optimizers::OptimizerType::ADAMW, "Full-precision AdamW")
        .value("ADAMW_8BIT", optimizers::OptimizerType::ADAMW_8BIT, "8-bit AdamW with blockwise quantization")
        .value("NORMUON", optimizers::OptimizerType::NORMUON, "NorMuon hybrid optimizer");

    nb::class_<optimizers::OptimizerConfig>(m,
                                            "OptimizerConfig",
                                            "Optimizer configuration.\n\n"
                                            "Contains all hyperparameters for supported optimizers.\n"
                                            "Parameters for unused optimizers are ignored.")
        .def(
            "__init__",
            [](optimizers::OptimizerConfig* t,
               const std::string& optimizer,
               float learning_rate,
               float weight_decay,
               float grad_clip,
               float adamw_beta1,
               float adamw_beta2,
               float adamw_epsilon,
               float normuon_momentum,
               float normuon_beta2,
               float normuon_lr,
               bool normuon_cautious_wd) {
                auto cfg = optimizers::OptimizerConfig{};
                if (optimizer == "adamw") {
                    cfg.type = optimizers::OptimizerType::ADAMW;
                } else if (optimizer == "adamw_8bit") {
                    cfg.type = optimizers::OptimizerType::ADAMW_8BIT;
                } else if (optimizer == "normuon") {
                    cfg.type = optimizers::OptimizerType::NORMUON;
                } else {
                    throw std::runtime_error("Unknown optimizer type: " + optimizer +
                                             " (valid: adamw, adamw_8bit, normuon)");
                }
                cfg.learning_rate = learning_rate;
                cfg.weight_decay = weight_decay;
                cfg.grad_clip = grad_clip;
                cfg.adamw_beta1 = adamw_beta1;
                cfg.adamw_beta2 = adamw_beta2;
                cfg.adamw_epsilon = adamw_epsilon;
                cfg.normuon_momentum = normuon_momentum;
                cfg.normuon_beta2 = normuon_beta2;
                cfg.normuon_lr = normuon_lr;
                cfg.normuon_cautious_wd = normuon_cautious_wd;
                new (t) optimizers::OptimizerConfig(cfg);
            },
            nb::kw_only(),
            nb::arg("optimizer") = "adamw_8bit",
            nb::arg("learning_rate") = 2e-4f,
            nb::arg("weight_decay") = 0.1f,
            nb::arg("grad_clip") = 0.0f,
            nb::arg("adamw_beta1") = 0.9f,
            nb::arg("adamw_beta2") = 0.999f,
            nb::arg("adamw_epsilon") = 1e-8f,
            nb::arg("normuon_momentum") = 0.95f,
            nb::arg("normuon_beta2") = 0.95f,
            nb::arg("normuon_lr") = 0.02f,
            nb::arg("normuon_cautious_wd") = true,
            "Create an optimizer configuration.\n\n"
            "Parameters:\n"
            "- optimizer: Type of optimizer ('adamw', 'adamw_8bit' or 'normuon').\n"
            "- learning_rate: Base learning rate.\n"
            "- weight_decay: Weight decay coefficient.\n"
            "- grad_clip: Gradient clipping threshold (0 = disabled).\n"
            "- adamw_beta1/beta2/epsilon: AdamW hyperparameters.\n"
            "- normuon_momentum/beta2/lr/cautious_wd: NorMuon hyperparameters.\n")
        .def_rw("learning_rate", &optimizers::OptimizerConfig::learning_rate, "Base learning rate.")
        .def_rw("weight_decay", &optimizers::OptimizerConfig::weight_decay, "Weight decay coefficient.")
        .def_rw("grad_clip", &optimizers::OptimizerConfig::grad_clip, "Gradient clipping threshold.")
        .def_rw("adamw_beta1", &optimizers::OptimizerConfig::adamw_beta1, "AdamW beta1.")
        .def_rw("adamw_beta2", &optimizers::OptimizerConfig::adamw_beta2, "AdamW beta2.")
        .def_rw("adamw_epsilon", &optimizers::OptimizerConfig::adamw_epsilon, "AdamW epsilon.")
        .def_rw("normuon_momentum", &optimizers::OptimizerConfig::normuon_momentum, "NorMuon momentum (beta1).")
        .def_rw("normuon_beta2", &optimizers::OptimizerConfig::normuon_beta2, "NorMuon variance EMA (beta2).")
        .def_rw("normuon_lr", &optimizers::OptimizerConfig::normuon_lr, "NorMuon learning rate.")
        .def_rw("normuon_cautious_wd", &optimizers::OptimizerConfig::normuon_cautious_wd, "Use cautious weight decay.")
        .def_prop_rw(
            "type",
            [](const optimizers::OptimizerConfig* cfg) { return optimizers::to_string(cfg->type); },
            [](optimizers::OptimizerConfig* cfg, const std::string& type) {
                if (type == "adamw") {
                    cfg->type = optimizers::OptimizerType::ADAMW;
                } else if (type == "adamw_8bit") {
                    cfg->type = optimizers::OptimizerType::ADAMW_8BIT;
                } else if (type == "normuon") {
                    cfg->type = optimizers::OptimizerType::NORMUON;
                }
            },
            "Optimizer type as string.")
        .def_static("adamw",
                    &optimizers::OptimizerConfig::adamw,
                    nb::arg("lr") = 2e-4f,
                    nb::arg("beta1") = 0.9f,
                    nb::arg("beta2") = 0.999f,
                    nb::arg("epsilon") = 1e-8f,
                    nb::arg("weight_decay") = 0.1f,
                    nb::arg("grad_clip") = 0.0f,
                    "Create AdamW (full-precision) configuration.")
        .def_static("adamw_8bit",
                    &optimizers::OptimizerConfig::adamw_8bit,
                    nb::arg("lr") = 2e-4f,
                    nb::arg("beta1") = 0.9f,
                    nb::arg("beta2") = 0.999f,
                    nb::arg("epsilon") = 1e-8f,
                    nb::arg("weight_decay") = 0.1f,
                    nb::arg("grad_clip") = 0.0f,
                    "Create AdamW 8-bit configuration.")
        .def_static("normuon",
                    &optimizers::OptimizerConfig::normuon,
                    nb::arg("lr") = 0.02f,
                    nb::arg("momentum") = 0.95f,
                    nb::arg("beta2") = 0.95f,
                    nb::arg("weight_decay") = 0.01f,
                    nb::arg("grad_clip") = 0.0f,
                    nb::arg("cautious_wd") = true,
                    "Create NorMuon configuration.\n\n"
                    "NorMuon uses orthogonalized momentum for 2D weight matrices and AdamW for other parameters.")
        .def(
            "__repr__",
            [](const optimizers::OptimizerConfig& cfg) {
                return fmt::format("OptimizerConfig(type='{}', lr={}, weight_decay={}, grad_clip={})",
                                   optimizers::to_string(cfg.type),
                                   cfg.learning_rate,
                                   cfg.weight_decay,
                                   cfg.grad_clip);
            },
            "Return a debug string representation.");

    nb::class_<optimizers::AsyncStaleAdamW>(
        m,
        "AsyncStaleAdamW",
        "Dispatch-PP async 1-step-stale AdamW over FP32 CPU master params. A worker "
        "thread drains a depth-1 queue of cpu_adamw_step updates, overlapping the "
        "optimizer with the caller. overlap=False runs updates inline (the determinism "
        "gate). Debug/validation surface for the Phase-3 async optimizer.")
        .def(nb::init<std::vector<float>, float, float, float, float, float, bool>(),
             nb::arg("master"),
             nb::arg("lr"),
             nb::arg("beta1"),
             nb::arg("beta2"),
             nb::arg("eps"),
             nb::arg("weight_decay"),
             nb::arg("overlap"))
        .def(
            "step",
            [](optimizers::AsyncStaleAdamW* opt, std::vector<float> grad, int delay_us) {
                opt->step(std::move(grad), delay_us);
            },
            nb::arg("grad"),
            nb::arg("delay_us") = 0,
            "Queue one AdamW update (FP32 grad). delay_us stalls the worker so the "
            "caller can observe the in-flight stale state.")
        .def("applied_count",
             &optimizers::AsyncStaleAdamW::applied_count,
             "Number of updates the worker has finished applying (lock-free probe).")
        .def("drain", &optimizers::AsyncStaleAdamW::drain, "Block until all queued updates complete.")
        .def("master", &optimizers::AsyncStaleAdamW::master, "Drain, then return the FP32 master params.")
        .def("overlap_enabled", &optimizers::AsyncStaleAdamW::overlap_enabled);

    nb::class_<MultiGPUPyTrainer>(m,
                                  "SurogateTrainer",
                                  "Multi-GPU trainer wrapper.\n\n"
                                  "Provides training/evaluation steps and checkpoint/weight import/export.\n"
                                  "Some operations may run asynchronously (see method docs).")
        .def(
            "__init__",
            [](MultiGPUPyTrainer* t,
               int ngpu,
               const PretrainedConfig& config,
               RuntimeOptions options,
               int batch_size,
               int seq_len,
               int grad_accum,
               bool memcpy_all_gather,
               bool memcpy_send_recv,
               std::optional<LoRAAdapterConfig> lora_config,
               std::optional<modules::QLoRAConfig> qlora_config) {
                options.ModelType = config.DType;
                new (t) MultiGPUPyTrainer(ngpu,
                                          config,
                                          options,
                                          batch_size,
                                          seq_len,
                                          grad_accum,
                                          memcpy_all_gather,
                                          memcpy_send_recv,
                                          lora_config,
                                          qlora_config);
            },
            nb::arg("ngpu"),
            nb::arg("config"),
            nb::arg("options"),
            nb::arg("batch_size"),
            nb::arg("seq_len"),
            nb::arg("grad_accum"),
            nb::arg("memcpy_all_gather") = true,
            nb::arg("memcpy_send_recv") = true,
            nb::arg("lora_config") = std::nullopt,
            nb::arg("qlora_config") = std::nullopt,
            "Create a trainer instance.\n\n"
            "Parameters:\n"
            "- ngpu: Number of GPUs to use.\n"
            "- config: Model configuration.\n"
            "- options: Runtime/training options.\n"
            "- batch_size: Per-GPU batch size (effective batch is batch_size * world_size).\n"
            "- seq_len: Sequence length.\n"
            "- grad_accum: Gradient accumulation steps.\n"
            "- memcpy_all_gather/memcpy_send_recv: Enable memcpy-based collectives where supported.\n"
            "- lora_config: Optional LoRA configuration for adapter training (freezes base model).\n"
            "- qlora_config: Optional QLoRA configuration for quantized base weights (FP8/FP4).")
        .def("set_adapter_path",
             &MultiGPUPyTrainer::set_adapter_path,
             nb::arg("path"),
             "Set path to a PEFT adapter to merge into base weights during import.\n\n"
             "Must be called before import_weights(). The adapter's LoRA deltas\n"
             "are applied to BF16 base weights before quantization or storage.\n\n"
             "Parameters:\n- path: Path to PEFT adapter directory (with adapter_config.json).")
        .def("import_weights",
             &MultiGPUPyTrainer::import_weights,
             nb::arg("path"),
             "Import weights from a HuggingFace model file.\n\n"
             "Parameters:\n- path: Path to model.safetensors or model.safetensors.index.json.")
        .def(
            "import_weights_from_external",
            [](MultiGPUPyTrainer& self, const std::string& safetensors_path, nb::list per_gpu_list) {
                // per_gpu_list: list of list[dict] — one per GPU.
                // Each dict describes an externally-owned quantized weight:
                //   name: str, format: int, M: int, K: int, block_size: int,
                //   double_quant: bool, double_quant_group_size: int, global_scale: float,
                //   data_ptr: int, data_shape: list[int], data_dtype: str,
                //   scales_ptr: int, scales_shape: list[int], scales_dtype: str,
                //   meta_ptr: int (optional), meta_shape: list[int], meta_dtype: str,
                //   meta2_ptr: int (optional), meta2_shape: list[int], meta2_dtype: str,
                //   device: int

                std::vector<std::vector<qlora::ExternalWeight>> per_gpu;
                per_gpu.reserve(nb::len(per_gpu_list));

                for (size_t g = 0; g < nb::len(per_gpu_list); ++g) {
                    nb::list gpu_weights = nb::cast<nb::list>(per_gpu_list[g]);
                    std::vector<qlora::ExternalWeight> weights;
                    weights.reserve(nb::len(gpu_weights));

                    for (size_t w = 0; w < nb::len(gpu_weights); ++w) {
                        nb::dict d = nb::cast<nb::dict>(gpu_weights[w]);
                        qlora::ExternalWeight ew;
                        ew.name = nb::cast<std::string>(d["name"]);
                        ew.format = static_cast<qlora::QuantFormat>(nb::cast<int>(d["format"]));
                        ew.M = nb::cast<int>(d["M"]);
                        ew.K = nb::cast<int>(d["K"]);
                        ew.block_size = nb::cast<int>(d["block_size"]);
                        ew.double_quant = nb::cast<bool>(d["double_quant"]);
                        ew.double_quant_group_size = nb::cast<int>(d["double_quant_group_size"]);
                        ew.global_scale = nb::cast<float>(d["global_scale"]);
                        ew.device = nb::cast<int>(d["device"]);

                        // GPU pointers as Python ints (from tensor.data_ptr())
                        ew.data_ptr = reinterpret_cast<std::byte*>(nb::cast<uintptr_t>(d["data_ptr"]));
                        nb::list ds = nb::cast<nb::list>(d["data_shape"]);
                        for (size_t i = 0; i < nb::len(ds); ++i)
                            ew.data_shape.push_back(nb::cast<long>(ds[i]));
                        ew.data_dtype = dtype_from_str(nb::cast<std::string>(d["data_dtype"]));

                        ew.scales_ptr = reinterpret_cast<std::byte*>(nb::cast<uintptr_t>(d["scales_ptr"]));
                        nb::list ss = nb::cast<nb::list>(d["scales_shape"]);
                        for (size_t i = 0; i < nb::len(ss); ++i)
                            ew.scales_shape.push_back(nb::cast<long>(ss[i]));
                        ew.scales_dtype = dtype_from_str(nb::cast<std::string>(d["scales_dtype"]));

                        // Optional meta pointers
                        if (d.contains("meta_ptr") && nb::cast<uintptr_t>(d["meta_ptr"]) != 0) {
                            ew.meta_ptr = reinterpret_cast<std::byte*>(nb::cast<uintptr_t>(d["meta_ptr"]));
                            nb::list ms = nb::cast<nb::list>(d["meta_shape"]);
                            for (size_t i = 0; i < nb::len(ms); ++i)
                                ew.meta_shape.push_back(nb::cast<long>(ms[i]));
                            ew.meta_dtype = dtype_from_str(nb::cast<std::string>(d["meta_dtype"]));
                        }
                        if (d.contains("meta2_ptr") && nb::cast<uintptr_t>(d["meta2_ptr"]) != 0) {
                            ew.meta2_ptr = reinterpret_cast<std::byte*>(nb::cast<uintptr_t>(d["meta2_ptr"]));
                            nb::list m2s = nb::cast<nb::list>(d["meta2_shape"]);
                            for (size_t i = 0; i < nb::len(m2s); ++i)
                                ew.meta2_shape.push_back(nb::cast<long>(m2s[i]));
                            ew.meta2_dtype = dtype_from_str(nb::cast<std::string>(d["meta2_dtype"]));
                        }

                        // Fuse swap flag: when true, swap equal halves after dequant
                        if (d.contains("fuse_swap")) {
                            ew.fuse_swap = nb::cast<bool>(d["fuse_swap"]);
                        }

                        weights.push_back(std::move(ew));
                    }
                    per_gpu.push_back(std::move(weights));
                }

                self.import_weights_from_external(safetensors_path, std::move(per_gpu));
            },
            nb::arg("safetensors_path"),
            nb::arg("per_gpu_weights"),
            "Import weights from external GPU pointers (zero-copy from vLLM).\n\n"
            "Quantized weights are borrowed from external GPU memory.\n"
            "Non-quantized weights are loaded from SafeTensors on disk.\n\n"
            "Parameters:\n"
            "- safetensors_path: Path to model.safetensors (for norms, biases, etc.)\n"
            "- per_gpu_weights: list[list[dict]], one inner list per GPU.")
        .def("export_model",
             &MultiGPUPyTrainer::export_model,
             nb::arg("path"),
             "Export model weights and config to a directory.\n\n"
             "Parameters:\n- path: Output directory path.")
        .def("import_adapter",
             &MultiGPUPyTrainer::import_adapter,
             nb::arg("path"),
             "Load adapter_model.safetensors into a trainer configured with matching LoRA targets and rank.")
        .def("export_adapter",
             &MultiGPUPyTrainer::export_adapter,
             nb::arg("path"),
             nb::arg("base_model_path") = "",
             nb::arg("dtype") = "",
             "Export LoRA adapter weights to a directory (PEFT-compatible format).\n\n"
             "Only works if the model was created with a LoRA configuration.\n"
             "Creates adapter_model.safetensors and adapter_config.json.\n\n"
             "Parameters:\n- path: Output directory path.\n"
             "- base_model_path: Optional path/name of base model for adapter_config.json.\n"
             "- dtype: \"\" writes the adapter's master dtype (what a checkpoint resumes from); \"bf16\" rounds "
             "FP32 masters to BF16 (round to nearest even), the copy a BF16 serving engine loads.")
        .def_static(
            "from_pretrained",
            [](const std::string& name,
               int ngpu,
               std::string dtype,
               RuntimeOptions options,
               int batch_size,
               int seq_len,
               int grad_accum,
               bool memcpy_all_gather,
               bool memcpy_send_recv,
               std::optional<LoRAAdapterConfig> lora_config,
               std::optional<modules::QLoRAConfig> qlora_config) {
                std::string hf_path = get_hf_model_files(name);
                if (hf_path.empty()) {
                    throw std::runtime_error("Could not find model files for " + name);
                }
                std::string config_path = hf_path + "/config.json";
                std::string model_path = hf_path + "/model.safetensors";
                if (!std::filesystem::exists(model_path)) {
                    model_path = hf_path + "/model.safetensors.index.json";
                }
                auto config_ptr = load_pretrained_config(config_path.c_str(), dtype_from_str(dtype));
                const PretrainedConfig& config = *config_ptr;
                options.ModelType = config.DType;
                auto trainer = new MultiGPUPyTrainer(ngpu,
                                                     config,
                                                     options,
                                                     batch_size,
                                                     seq_len,
                                                     grad_accum,
                                                     memcpy_all_gather,
                                                     memcpy_send_recv,
                                                     lora_config,
                                                     qlora_config);
                trainer->import_weights(model_path);
                return trainer;
            },
            nb::arg("name"),
            nb::arg("ngpu"),
            nb::arg("dtype"),
            nb::arg("options"),
            nb::arg("batch_size"),
            nb::arg("seq_len"),
            nb::arg("grad_accum"),
            nb::arg("memcpy_all_gather") = true,
            nb::arg("memcpy_send_recv") = true,
            nb::arg("lora_config") = std::nullopt,
            nb::arg("qlora_config") = std::nullopt,
            "Create a trainer and import weights from a HuggingFace model name.\n\n"
            "Parameters:\n"
            "- name: HuggingFace model name.\n"
            "- ngpu: Number of GPUs.\n"
            "- dtype: Desired dtype for the loaded config.\n"
            "- options: Runtime/training options.\n"
            "- batch_size/seq_len/grad_accum: Training shape parameters.\n"
            "- memcpy_all_gather/memcpy_send_recv: Enable memcpy-based collectives.\n"
            "- lora_config: Optional LoRA configuration for adapter training.\n"
            "- qlora_config: Optional QLoRA configuration for quantized base weights (FP8/FP4).\n\n"
            "Returns: SurogateTrainer")
        .def("init_weights", &MultiGPUPyTrainer::init_weights, "Initialize weights from scratch (random init).")
        .def("load_checkpoint",
             &MultiGPUPyTrainer::load_checkpoint,
             nb::arg("path"),
             nb::arg("step"),
             nb::arg("loader").none() = nb::none(),
             "Load a checkpoint.\n\n"
             "Parameters:\n- path: Checkpoint directory.\n- step: Step number to load.\n"
             "- loader: optional DataLoader whose position is restored from the checkpoint\n"
             "  (checkpoints written without a loader leave it untouched).")
        .def("save_checkpoint",
             &MultiGPUPyTrainer::save_checkpoint,
             nb::arg("path"),
             nb::arg("step"),
             nb::arg("loader").none() = nb::none(),
             "Save a checkpoint.\n\n"
             "Parameters:\n- path: Checkpoint directory.\n- step: Step number to save.\n"
             "- loader: optional DataLoader whose position (seed, epoch, file_index, chunk_index)\n"
             "  is written to checkpoint.json so a resume continues from the same rows.")
        .def(
            "step",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, TokenArray targets) {
                // Use local_world_size (GPUs on this node) not global world_size
                CHECK_SHAPE(inputs, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());
                CHECK_SHAPE(targets, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());

                trainer->step(inputs.data(), targets.data());
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            "Perform one training step (forward + backward).\n\n"
            "This call is asynchronous; the loss becomes available on the next `update()`.\n\n"
            "Parameters:\n"
            "- inputs: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- targets: int32 token ids shaped [batch_size * local_gpus, seq_length].")
        .def(
            "step",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, TokenArray targets, TokenArray position_ids) {
                // Use local_world_size (GPUs on this node) not global world_size
                CHECK_SHAPE(inputs, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());
                CHECK_SHAPE(targets, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());
                CHECK_SHAPE(position_ids, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());

                trainer->step(inputs.data(), targets.data(), position_ids.data());
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("position_ids"),
            "Perform one training step (forward + backward) with explicit position ids.\n\n"
            "Parameters:\n"
            "- inputs: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- targets: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- position_ids: int32 position ids shaped [batch_size * local_gpus, seq_length].")
        .def(
            "dispatch_pp_forward_hidden",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs) {
                CHECK_SHAPE(inputs, trainer->batch_size(), trainer->seq_length());
                return dsl::dispatch_pp_phase0::forward_hidden_whole(*trainer, inputs.data());
            },
            nb::arg("inputs"),
            "Debug-only dispatch-PP: whole-graph forward; returns the final hidden state as a flat f32 list.")
        .def(
            "dispatch_pp_forward_subranges",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, int split_after_block) {
                CHECK_SHAPE(inputs, trainer->batch_size(), trainer->seq_length());
                return dsl::dispatch_pp_phase0::forward_hidden_subranges(*trainer, inputs.data(), split_after_block);
            },
            nb::arg("inputs"),
            nb::arg("split_after_block"),
            "Debug-only dispatch-PP: forward as two contiguous block sub-ranges with a CPU-boundary "
            "handoff; returns the final hidden state as a flat f32 list.")
        .def(
            "dispatch_pp_grad_norms_whole",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, TokenArray targets) {
                CHECK_SHAPE(inputs, trainer->batch_size(), trainer->seq_length());
                CHECK_SHAPE(targets, trainer->batch_size(), trainer->seq_length());
                return dsl::dispatch_pp_phase0::grad_norms_whole(*trainer, inputs.data(), targets.data());
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            "Debug-only dispatch-PP: whole-graph backward; returns per-block weight-grad L2 norms.")
        .def(
            "dispatch_pp_grad_norms_subranges",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, TokenArray targets, int split_after_block) {
                CHECK_SHAPE(inputs, trainer->batch_size(), trainer->seq_length());
                CHECK_SHAPE(targets, trainer->batch_size(), trainer->seq_length());
                return dsl::dispatch_pp_phase0::grad_norms_subranges(*trainer,
                                                                     inputs.data(),
                                                                     targets.data(),
                                                                     split_after_block);
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("split_after_block"),
            "Debug-only dispatch-PP: backward as two contiguous block sub-ranges with a CPU-boundary "
            "grad handoff; returns per-block weight-grad L2 norms.")
        .def(
            "dispatch_pp_forward_hidden_multigpu",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, std::vector<int> los, std::vector<int> his) {
                CHECK_SHAPE(inputs, trainer->batch_size(), trainer->seq_length());
                return trainer->dispatch_pp_forward_hidden_multigpu(inputs.data(), los, his);
            },
            nb::arg("inputs"),
            nb::arg("los"),
            nb::arg("his"),
            "Debug-only dispatch-PP: round-robin forward dispatch of contiguous block stages "
            "[los[i]..his[i]] across the GPU pool with a CPU-boundary residual handoff between stages; "
            "returns the final hidden state as a flat f32 list.")
        .def(
            "dispatch_pp_grad_norms_multigpu",
            [](MultiGPUPyTrainer* trainer,
               TokenArray inputs,
               TokenArray targets,
               std::vector<int> los,
               std::vector<int> his) {
                CHECK_SHAPE(inputs, trainer->batch_size(), trainer->seq_length());
                CHECK_SHAPE(targets, trainer->batch_size(), trainer->seq_length());
                return trainer->dispatch_pp_grad_norms_multigpu(inputs.data(), targets.data(), los, his);
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("los"),
            nb::arg("his"),
            "Debug-only dispatch-PP: round-robin backward dispatch of contiguous block stages across "
            "the GPU pool with a CPU-boundary gradient handoff; returns per-block weight-grad L2 norms.")
        .def(
            "set_routing_freeze",
            [](MultiGPUPyTrainer* trainer, int mode) {
                nb::list out;
                for (const auto& [records, misses] : trainer->set_routing_freeze(mode)) {
                    out.append(nb::make_tuple(records, misses));
                }
                return out;
            },
            nb::arg("mode"),
            "Routing freeze for finite-difference checks on the dispatch-PP pipeline: 1 records each MoE layer's "
            "selected experts per window, 2 replays the records, 0 frees them. Returns per GPU (records, replay "
            "misses) before the switch.")
        .def(
            "memory_report",
            [](MultiGPUPyTrainer* trainer, int gpu) { return trainer->memory_report(gpu); },
            nb::arg("gpu"),
            "Device memory of one GPU by owner (bytes): quantized-base weight manager (wm.*), the parameter "
            "store's own parameters (params.*), phase arenas (arena.*), run-state stack, LoRA weights, "
            "cudaMemGetInfo used / total.")
        .def(
            "dispatch_pp_weight_residency",
            [](MultiGPUPyTrainer* trainer) { return trainer->dispatch_pp_weight_residency(); },
            "Debug-only dispatch-PP: per-GPU weight-residency snapshot (total device-resident weight "
            "bytes, streaming block double-buffer footprint, slot count). Proves GPU weight residency is "
            "bounded by the streaming slot count, not the layer count.")
        .def(
            "dispatch_pp_train_step",
            [](MultiGPUPyTrainer* trainer,
               TokenArray inputs,
               TokenArray targets,
               const optimizers::OptimizerConfig& opt_config,
               int step_idx) {
                CHECK_SHAPE(inputs, trainer->batch_size(), trainer->seq_length());
                CHECK_SHAPE(targets, trainer->batch_size(), trainer->seq_length());
                return trainer->dispatch_pp_train_step(inputs.data(), targets.data(), opt_config, step_idx);
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("opt_config"),
            nb::arg("step_idx"),
            "Debug-only dispatch-PP: one full single-GPU training step (forward -> loss, backward -> "
            "grads, optimizer update) through the sub-range executor; returns the step loss.")
        .def(
            "dispatch_pp_forward_logprobs_multigpu",
            [](MultiGPUPyTrainer* trainer,
               TokenArray inputs,
               TokenArray targets,
               std::vector<int> los,
               std::vector<int> his,
               int num_microbatches,
               bool keep_boundaries,
               bool base_model,
               nb::object position_ids_obj) {
                TokenArray positions;  // held for the whole call
                const std::int32_t* positions_ptr = nullptr;
                dpp_dp_checked(trainer, [&] {
                    CHECK_SHAPE(inputs, num_microbatches * trainer->batch_size(), trainer->step_seq_length());
                    CHECK_SHAPE(targets, num_microbatches * trainer->batch_size(), trainer->step_seq_length());
                    if (!position_ids_obj.is_none()) {
                        positions = nb::cast<TokenArray>(position_ids_obj);
                        CHECK_SHAPE(positions, num_microbatches * trainer->batch_size(), trainer->step_seq_length());
                        positions_ptr = positions.data();
                    }
                });
                auto lp = trainer->dispatch_pp_forward_logprobs_multigpu(inputs.data(),
                                                                        targets.data(),
                                                                        los,
                                                                        his,
                                                                        num_microbatches,
                                                                        keep_boundaries,
                                                                        base_model,
                                                                        positions_ptr);
                const std::size_t n = lp.size();
                float* data = new float[n];
                std::copy(lp.begin(), lp.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                const std::size_t rows = static_cast<std::size_t>(num_microbatches) *
                                         static_cast<std::size_t>(trainer->batch_size());
                return nb::ndarray<nb::numpy, float, nb::ndim<2>>(
                    data, {rows, static_cast<std::size_t>(trainer->step_seq_length())}, owner);
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("los"),
            nb::arg("his"),
            nb::arg("num_microbatches") = 1,
            nb::arg("keep_boundaries") = false,
            nb::arg("base_model") = false,
            nb::arg("position_ids") = nb::none(),
            "dispatch-PP staged forward through the loss stage; returns per-token logprobs "
            "[num_microbatches*batch_size, seq]. Pair with dispatch_pp_train_step_multigpu(custom_dloss=...) "
            "to run GRPO-style objectives under dispatch-PP. keep_boundaries=True keeps every stage's "
            "output for the next train step over the same rows (reuse_forward=True skips its forward). "
            "base_model=True returns the base model's logprobs instead (the LoRA delta off, same kernels), "
            "leaving a policy pass's kept boundaries alone. position_ids (optional, the shape of inputs): rows of "
            "packed documents, where a position reset starts a document; unchunked rows keep them apart in every "
            "layer (sequence_chunks > 1 refuses supervised packed rows on models with recurrent layers).")
        .def(
            "dispatch_pp_train_step_multigpu",
            [](MultiGPUPyTrainer* trainer,
               TokenArray inputs,
               TokenArray targets,
               std::vector<int> los,
               std::vector<int> his,
               const optimizers::OptimizerConfig& opt_config,
               int step_idx,
               bool stale,
               int num_microbatches,
               nb::object custom_dloss_obj,
               bool reuse_forward,
               bool zero_grads,
               bool apply_update,
               nb::object position_ids_obj) {
                // inputs/targets carry num_microbatches microbatches of [batch_size, seq] each.
                const float* custom_dloss_ptr = nullptr;
                nb::ndarray<float, nb::ndim<2>, nb::c_contig> custom_dloss;  // held for the whole call
                TokenArray positions;
                const std::int32_t* positions_ptr = nullptr;
                dpp_dp_checked(trainer, [&] {
                    CHECK_SHAPE(inputs, num_microbatches * trainer->batch_size(), trainer->step_seq_length());
                    CHECK_SHAPE(targets, num_microbatches * trainer->batch_size(), trainer->step_seq_length());
                    if (!custom_dloss_obj.is_none()) {
                        custom_dloss = nb::cast<nb::ndarray<float, nb::ndim<2>, nb::c_contig>>(custom_dloss_obj);
                        CHECK_SHAPE(custom_dloss, num_microbatches * trainer->batch_size(), trainer->step_seq_length());
                        custom_dloss_ptr = custom_dloss.data();
                    }
                    if (!position_ids_obj.is_none()) {
                        positions = nb::cast<TokenArray>(position_ids_obj);
                        CHECK_SHAPE(positions, num_microbatches * trainer->batch_size(), trainer->step_seq_length());
                        positions_ptr = positions.data();
                    }
                });
                return trainer->dispatch_pp_train_step_multigpu(inputs.data(),
                                                                targets.data(),
                                                                los,
                                                                his,
                                                                opt_config,
                                                                step_idx,
                                                                stale,
                                                                num_microbatches,
                                                                custom_dloss_ptr,
                                                                reuse_forward,
                                                                zero_grads,
                                                                apply_update,
                                                                positions_ptr);
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("los"),
            nb::arg("his"),
            nb::arg("opt_config"),
            nb::arg("step_idx"),
            nb::arg("stale") = false,
            nb::arg("num_microbatches") = 1,
            nb::arg("custom_dloss") = nb::none(),
            nb::arg("reuse_forward") = false,
            nb::arg("zero_grads") = true,
            nb::arg("apply_update") = true,
            nb::arg("position_ids") = nb::none(),
            "Debug-only dispatch-PP: one full multi-GPU training step (round-robin backward dispatch + "
            "cross-GPU grad handoff -> collect grads -> optimizer on the master -> broadcast weights to "
            "all GPUs); returns the (raw) step loss. stale=true defers the optimizer update by one step "
            "(RoundPipe one-step staleness); call dispatch_pp_flush_pending at the end. One optimizer step "
            "can span several calls (gradient accumulation): zero_grads=False adds to the gradients the "
            "previous calls left, apply_update=False leaves them for the next call; the call that applies "
            "normalizes over the valid tokens of all of them. position_ids: as for "
            "dispatch_pp_forward_logprobs_multigpu.")
        .def(
            "dispatch_pp_flush_pending",
            [](MultiGPUPyTrainer* trainer, const optimizers::OptimizerConfig& opt_config) {
                trainer->dispatch_pp_flush_pending(opt_config);
            },
            nb::arg("opt_config"),
            "Apply the last deferred (stale) dispatch-PP gradients, if any.")
        .def(
            "last_logprob_argmax",
            [](MultiGPUPyTrainer* trainer) {
                const auto& am = trainer->last_logprob_argmax();
                const std::size_t n = am.size();
                auto* data = new std::int32_t[n];
                std::copy(am.begin(), am.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<std::int32_t*>(p); });
                return nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>>(data, {n}, owner);
            },
            "Top-1 token per position of the last scoring pass, flat in the same layout as its log-probs; -1 "
            "where the target was masked. compute_logprobs fills it only with SUROGATE_LOGPROB_ARGMAX=1 and "
            "leaves it empty otherwise. dispatch_pp_forward_logprobs_multigpu fills it only with "
            "SUROGATE_LOGPROB_NO_GRAD=1 (-1 also for the windows the pass did not run) and leaves all -1 "
            "otherwise.")
        .def(
            "set_moe_act_input_scales",
            [](MultiGPUPyTrainer* trainer, nb::ndarray<float, nb::ndim<3>, nb::c_contig> scales) {
                if (scales.shape(1) != 2) {
                    throw std::invalid_argument("set_moe_act_input_scales: expected [layers][2][experts]");
                }
                trainer->set_moe_act_input_scales(scales.data(),
                                                  static_cast<int>(scales.shape(0)),
                                                  static_cast<int>(scales.shape(2)));
            },
            nb::arg("scales"),
            "W4A4 emulation of routed NVFP4 experts (SUROGATE_TRAIN_W4A4_EMULATION=1): the checkpoint's per-expert "
            "ModelOpt input_scale as float32 [layers][2][experts] (0 = gate/up input, 1 = down input).")
        .def(
            "set_value_head",
            [](MultiGPUPyTrainer* trainer, nb::object weights) {
                if (weights.is_none()) {
                    trainer->set_value_head(nullptr, 0);
                    return;
                }
                auto w = nb::cast<nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(weights);
                trainer->set_value_head(w.data(), static_cast<long>(w.shape(0)));
            },
            nb::arg("weights").none(),
            "Value-head mode (PPO critic): float32 [hidden_size] weights of a scalar head on the final-norm hidden "
            "state; None turns it off. While on, the lm-head op returns v[t] = x_final[t] . w in the log-prob slots of "
            "the scoring calls, and a train step needs custom_dloss = dL/dv per token; the LM head gets no gradient. "
            "The bias is the caller's (it adds to every v and its gradient is sum(dL/dv)). Every set zeroes the "
            "weight-gradient accumulator. Train calls without custom_dloss are refused while it is on; "
            "data-parallel (non dispatch-PP) training is refused too.")
        .def(
            "reset_lora_optimizer",
            [](MultiGPUPyTrainer* trainer) { trainer->reset_lora_optimizer(); },
            "Restart the LoRA optimizer on every GPU: zero Adam moments, and the next update runs at step 1 (bias "
            "correction from the start) whatever step the caller passes. For one process that trains several "
            "adapters in turn (PPO actor / critic): after import_adapter of an adapter that starts a fresh "
            "optimizer. AdamW and 8-bit AdamW only.")
        .def(
            "take_value_head_grad",
            [](MultiGPUPyTrainer* trainer, long columns) { return trainer->take_value_head_grad(columns); },
            nb::arg("columns"),
            "dL/dw of the value head (summed over GPUs, float32 list), accumulated like the LoRA gradients since "
            "they were last zeroed (micro-step 0 / zero_grads) or since the last set_value_head / take; zeroes the "
            "accumulators.")
        .def(
            "dispatch_pp_last_grad_norm",
            [](MultiGPUPyTrainer* trainer) { return trainer->dispatch_pp_last_grad_norm(); },
            "Grad norm from the last dispatch-PP optimizer apply (for the loss display).")
        .def(
            "dispatch_pp_last_step_loss",
            [](MultiGPUPyTrainer* trainer) { return trainer->dispatch_pp_last_step_loss(); },
            "Loss of the last applied dispatch-PP optimizer step: summed over all its calls (and, under "
            "cross-pipeline data parallelism, over every pipeline), per valid token of the whole step.")
        .def(
            "dispatch_pp_dp_init",
            [](MultiGPUPyTrainer* trainer,
               std::vector<nb::bytes> nccl_ids,
               int rank,
               int size,
               double timeout_s,
               double barrier_timeout_s,
               std::vector<int> link_fds) {
                std::vector<std::string> ids;
                ids.reserve(nccl_ids.size());
                for (const auto& b : nccl_ids)
                    ids.emplace_back(static_cast<const char*>(b.data()), b.size());
                trainer->dispatch_pp_dp_init(ids, rank, size, timeout_s, barrier_timeout_s, link_fds);
            },
            nb::arg("nccl_ids"),
            nb::arg("rank"),
            nb::arg("size"),
            nb::arg("timeout_s") = 3600.0,
            nb::arg("barrier_timeout_s") = -1.0,
            nb::arg("link_fds") = std::vector<int>{},
            "dispatch-PP cross-pipeline data parallelism (collective over the pipelines). Every pipeline runs the "
            "same stage plan on its own rows; local GPU g is paired with GPU g of every other pipeline through "
            "nccl_ids[g] (128 bytes each, from generate_nccl_id in pipeline 0's process). From then on every "
            "dispatch_pp_train_step_multigpu apply sums the LoRA gradients and the step's valid tokens / loss over "
            "the pipelines before the optimizer, so all pipelines apply the same update. Callers normalize "
            "custom_dloss with GLOBAL counts. Waits on a peer end with an error after timeout_s (0 = never); the "
            "first exchange of an apply, which also waits for the slowest pipeline's rows, after barrier_timeout_s "
            "(< 0 = 4 x timeout_s). link_fds: connected sockets to the other pipelines, kept open from the "
            "rendezvous (this call takes ownership): every wait also ends as soon as a peer's socket closes, whatever "
            "NCCL transport is in use, and closing them tells the peers. Checks that the pipelines run the same "
            "NCCL, GPU model, GPU count, LoRA gradient layout and configuration. LoRA only; one-step-stale updates "
            "and the non-dispatch update paths are refused while it is on. A failed exchange, or any error out of a "
            "dispatch-PP train / scoring call, tears it down on this pipeline (dispatch_pp_dp_abort) and raises; the "
            "trainer stays usable.")
        .def(
            "dispatch_pp_dp_close",
            [](MultiGPUPyTrainer* trainer) { trainer->dispatch_pp_dp_close(); },
            "Collective teardown of the cross-pipeline pair communicators. Mid-step (an apply_update=False call "
            "left a step open) it acts as dispatch_pp_dp_abort.")
        .def(
            "dispatch_pp_dp_abort",
            [](MultiGPUPyTrainer* trainer) { trainer->dispatch_pp_dp_abort(); },
            "Local teardown of the cross-pipeline pair communicators (not collective): the other pipelines' next "
            "or pending exchange fails promptly instead of waiting for their timeout. For a caller that cannot "
            "finish a step the other pipelines expect (e.g. its own error between calls).")
        .def_prop_ro(
            "dispatch_pp_dp_active", [](MultiGPUPyTrainer* trainer) { return trainer->dispatch_pp_dp_active(); })
        .def_prop_ro("dispatch_pp_dp_rank", [](MultiGPUPyTrainer* trainer) { return trainer->dispatch_pp_dp_rank(); })
        .def_prop_ro("dispatch_pp_dp_size", [](MultiGPUPyTrainer* trainer) { return trainer->dispatch_pp_dp_size(); })
        .def(
            "dispatch_pp_dp_allreduce",
            [](MultiGPUPyTrainer* trainer, std::vector<double> values) {
                return trainer->dispatch_pp_dp_allreduce(values);
            },
            nb::arg("values"),
            "Host values summed over the pipelines (collective), as a list of floats: e.g. the gradients of "
            "parameters kept outside the trainer, so every pipeline steps them identically.")
        .def(
            "dispatch_pp_dp_check_sync",
            [](MultiGPUPyTrainer* trainer, std::uint64_t extra_digest) {
                return trainer->dispatch_pp_dp_check_sync(extra_digest);
            },
            nb::arg("extra_digest") = 0,
            "Collective: a 64-bit digest of every local GPU's LoRA state (master adapters of its layers, LoRA "
            "optimizer moments, optimizer step), compared with the other pipelines; raises if any differs. "
            "extra_digest (an unsigned 64-bit int) is the caller's digest of state kept outside the trainer (e.g. a "
            "value head and its optimizer), compared in the same call. Returns this pipeline's digests (one per "
            "local GPU).")
        .def(
            "dispatch_pp_dp_last_timing",
            [](MultiGPUPyTrainer* trainer) { return trainer->dispatch_pp_dp_last_timing(); },
            "Timing of the last apply's cross-pipeline exchange: wait_s (the step totals, i.e. waiting for the "
            "slowest pipeline), reduce_s (the gradient sums), bytes (gradient bytes summed per pipeline).")
        .def(
            "step",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, TokenArray targets, TokenArray3 position_ids) {
                const int local_gpus = trainer->local_world_size();
                const int batch_size = trainer->batch_size();
                const int seq_len = trainer->seq_length();
                CHECK_SHAPE(inputs, batch_size * local_gpus, seq_len);
                CHECK_SHAPE(targets, batch_size * local_gpus, seq_len);
                if (position_ids.shape(0) < 1) {
                    throw std::runtime_error("position_ids must have at least 1 plane");
                }
                if (position_ids.shape(1) != batch_size * local_gpus || position_ids.shape(2) != seq_len) {
                    throw std::runtime_error(
                        "position_ids must have shape [planes, batch_size * local_gpus, seq_length]");
                }

                // [planes, rows, T] goes through as is: each GPU reads its rows out of every plane, one
                // plane per MRoPE axis (an image's tokens differ in height and width, not in time).
                const std::size_t plane_stride =
                    static_cast<std::size_t>(batch_size) * local_gpus * static_cast<std::size_t>(seq_len);
                trainer->step(inputs.data(),
                              targets.data(),
                              position_ids.data(),
                              static_cast<int>(position_ids.shape(0)),
                              plane_stride);
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("position_ids"),
            "Perform one training step (forward + backward) with 3D position ids.\n\n"
            "Parameters:\n"
            "- inputs: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- targets: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- position_ids: int32 position ids shaped [planes, batch_size * local_gpus, seq_length], one plane per\n"
            "  MRoPE axis (the model must take that many; one plane is repeated into all).")
        .def(
            "set_visual_inputs",
            [](MultiGPUPyTrainer* trainer,
               TokenArray visual_pos_masks,
               FloatArray visual_embeds,
               std::vector<FloatArray> deepstack_visual_embeds) {
                const int local_gpus = trainer->local_world_size();
                const int batch_size = trainer->batch_size();
                const int seq_len = trainer->seq_length();
                const int hidden = trainer->config().HiddenSize;
                CHECK_SHAPE(visual_pos_masks, batch_size * local_gpus, seq_len);
                if (visual_embeds.shape(0) != static_cast<std::size_t>(batch_size * local_gpus * seq_len) ||
                    visual_embeds.shape(1) != hidden) {
                    throw std::runtime_error(
                        "visual_embeds must have shape [batch_size * local_gpus * seq_length, hidden]");
                }
                for (const auto& arr : deepstack_visual_embeds) {
                    if (arr.shape(0) != visual_embeds.shape(0) || arr.shape(1) != visual_embeds.shape(1)) {
                        throw std::runtime_error("deepstack_visual_embeds entries must match visual_embeds shape");
                    }
                }
                std::vector<const float*> deepstack_ptrs;
                deepstack_ptrs.reserve(deepstack_visual_embeds.size());
                for (const auto& arr : deepstack_visual_embeds) {
                    deepstack_ptrs.push_back(arr.data());
                }
                trainer->set_visual_inputs(visual_pos_masks.data(), visual_embeds.data(), deepstack_ptrs);
            },
            nb::arg("visual_pos_masks"),
            nb::arg("visual_embeds"),
            nb::arg("deepstack_visual_embeds") = std::vector<FloatArray>{},
            "Set visual inputs for multimodal models.\n\n"
            "Parameters:\n"
            "- visual_pos_masks: int32 mask shaped [batch_size * local_gpus, seq_length] (non-zero = visual).\n"
            "- visual_embeds: float32 packed embeds shaped [batch_size * local_gpus * seq_length, hidden].\n"
            "- deepstack_visual_embeds: optional list of float32 packed embeds, same shape as visual_embeds.\n"
            "  List length should match config.DeepstackVisualLayers.")
        .def(
            "set_routing_replay",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<std::int16_t, nb::ndim<4>, nb::c_contig, nb::device::cpu> rows) {
                const std::size_t local_gpus = static_cast<std::size_t>(trainer->local_world_size());
                // Rows cover the whole step sequence: under chunked-sequence training each chunk's forward reads
                // its slice (step and step_grpo_native set the token offset per chunk).
                const std::size_t tokens = static_cast<std::size_t>(trainer->batch_size()) *
                                           static_cast<std::size_t>(trainer->step_seq_length());
                if (rows.shape(0) != local_gpus || rows.shape(2) != tokens) {
                    throw std::runtime_error(
                        "routing replay rows must have shape [local_gpus, num_layers, batch_size * step_seq_length, top_k]");
                }
                trainer->set_routing_replay(rows.data(),
                                            static_cast<int>(rows.shape(1)),
                                            static_cast<long>(rows.shape(2)),
                                            static_cast<int>(rows.shape(3)));
            },
            nb::arg("rows"),
            "Rollout Routing Replay: use the rollout engine's expert choices in the MoE top-k op until cleared.\n\n"
            "- rows: int16 [local_gpus, num_layers, batch_size * step_seq_length, top_k] (the full step sequence;\n"
            "  under chunked-sequence training `step`, `step_grpo_native` and `validate` read each chunk's slice,\n"
            "  with batch_size 1; the graphed and dispatch-PP steps refuse replay); a row starting with -1 is\n"
            "  not replayed (the computed selection is kept). Weights are recomputed from the current router.")
        .def("clear_routing_replay",
             &MultiGPUPyTrainer::clear_routing_replay,
             "Stop replaying rollout routing; the MoE top-k op selects experts itself again.")
        .def(
            "routing_replay_diagnostics",
            [](MultiGPUPyTrainer* trainer) {
                nb::list out;
                for (const auto& [bad_rows, mismatches] : trainer->routing_replay_diagnostics()) {
                    out.append(nb::make_tuple(bad_rows, mismatches));
                }
                return out;
            },
            "Per GPU: (rows with an out-of-range expert id since the last set, forwards whose token count or top_k\n"
            "did not match the replay rows - those forwards ran without replay).")
        .def("set_routing_capture",
             &MultiGPUPyTrainer::set_routing_capture,
             nb::arg("enabled"),
             nb::call_guard<nb::gil_scoped_release>(),
             "Colocate Rollout Routing Replay: record the experts each serving forward selects (decode sessions,\n"
             "persistent decode, next_token_logits). Training and replayed forwards are never captured; outputs are\n"
             "unchanged.")
        .def(
            "decode_session_routing",
            [](MultiGPUPyTrainer* trainer, std::int64_t session) -> nb::object {
                RoutingCaptureRows rows;
                {
                    nb::gil_scoped_release release;
                    rows = trainer->decode_session_routing(session);
                }
                if (rows.start < 0 || rows.layers <= 0 || rows.top_k <= 0) return nb::none();
                const std::size_t n = rows.rows.size() / (static_cast<std::size_t>(rows.layers) * rows.top_k);
                auto* data = new std::int16_t[rows.rows.size()];
                std::copy(rows.rows.begin(), rows.rows.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<std::int16_t*>(p); });
                auto array = nb::ndarray<nb::numpy, std::int16_t, nb::ndim<3>>(
                    data, {n, static_cast<std::size_t>(rows.layers), static_cast<std::size_t>(rows.top_k)}, owner);
                return nb::make_tuple(rows.start, array);
            },
            nb::arg("session"),
            "A decode session's captured routing (session -1: the persistent decode state) as (start, rows) with\n"
            "rows int16 [n, num_layers, top_k] for positions [start, start + n), or None when nothing was captured.\n"
            "Read before release_decode_sessions / reset_decode_state.")
        .def(
            "last_routing_capture",
            [](MultiGPUPyTrainer* trainer) -> nb::object {
                RoutingCaptureRows rows;
                {
                    nb::gil_scoped_release release;
                    rows = trainer->last_routing_capture();
                }
                if (rows.start < 0 || rows.batch <= 0 || rows.layers <= 0 || rows.top_k <= 0) return nb::none();
                const std::size_t per_row = rows.rows.size() / rows.batch;
                const std::size_t tokens = per_row / (static_cast<std::size_t>(rows.layers) * rows.top_k);
                auto* data = new std::int16_t[rows.rows.size()];
                std::copy(rows.rows.begin(), rows.rows.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<std::int16_t*>(p); });
                return nb::cast(nb::ndarray<nb::numpy, std::int16_t, nb::ndim<4>>(
                    data,
                    {static_cast<std::size_t>(rows.batch), tokens, static_cast<std::size_t>(rows.layers),
                     static_cast<std::size_t>(rows.top_k)},
                    owner));
            },
            "The last next_token_logits forward's captured routing, int16 [B, T, num_layers, top_k], or None.")
        .def(
            "validate",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, TokenArray targets) {
                // Use local_world_size (GPUs on this node) not global world_size
                CHECK_SHAPE(inputs, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());
                CHECK_SHAPE(targets, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());

                return trainer->validate(inputs.data(), targets.data());
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            "Compute validation loss for one batch (forward only).\n\n"
            "Parameters:\n"
            "- inputs: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- targets: int32 token ids shaped [batch_size * local_gpus, seq_length].\n\n"
            "Returns: loss (float).")
        .def(
            "validate",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, TokenArray targets, TokenArray position_ids) {
                // Use local_world_size (GPUs on this node) not global world_size
                CHECK_SHAPE(inputs, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());
                CHECK_SHAPE(targets, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());
                CHECK_SHAPE(position_ids, trainer->batch_size() * trainer->local_world_size(), trainer->step_seq_length());

                return trainer->validate(inputs.data(), targets.data(), position_ids.data());
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("position_ids"),
            "Compute validation loss for one batch (forward only) with explicit position ids.\n\n"
            "Parameters:\n"
            "- inputs: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- targets: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- position_ids: int32 position ids shaped [batch_size * local_gpus, seq_length].\n\n"
            "Returns: loss (float).")
        .def(
            "validate",
            [](MultiGPUPyTrainer* trainer, TokenArray inputs, TokenArray targets, TokenArray3 position_ids) {
                const int local_gpus = trainer->local_world_size();
                const int batch_size = trainer->batch_size();
                const int seq_len = trainer->seq_length();
                CHECK_SHAPE(inputs, batch_size * local_gpus, seq_len);
                CHECK_SHAPE(targets, batch_size * local_gpus, seq_len);
                if (position_ids.shape(0) < 1) {
                    throw std::runtime_error("position_ids must have at least 1 plane");
                }
                if (position_ids.shape(1) != batch_size * local_gpus || position_ids.shape(2) != seq_len) {
                    throw std::runtime_error(
                        "position_ids must have shape [planes, batch_size * local_gpus, seq_length]");
                }

                // [planes, rows, T] goes through as is: each GPU reads its rows out of every plane, one
                // plane per MRoPE axis (an image's tokens differ in height and width, not in time).
                const std::size_t plane_stride =
                    static_cast<std::size_t>(batch_size) * local_gpus * static_cast<std::size_t>(seq_len);
                return trainer->validate(inputs.data(),
                                         targets.data(),
                                         position_ids.data(),
                                         static_cast<int>(position_ids.shape(0)),
                                         plane_stride);
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("position_ids"),
            "Compute validation loss for one batch (forward only) with 3D position ids.\n\n"
            "Parameters:\n"
            "- inputs: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- targets: int32 token ids shaped [batch_size * local_gpus, seq_length].\n"
            "- position_ids: int32 position ids shaped [planes, batch_size * local_gpus, seq_length], one plane per\n"
            "  MRoPE axis (the model must take that many; one plane is repeated into all).\n\n"
            "Returns: loss (float).")
        .def(
            "update_with_config",
            [](MultiGPUPyTrainer* trainer, const optimizers::OptimizerConfig& config, int step) {
                auto [loss, norm] = trainer->update_with_config(config, step);
                nb::dict ret;
                ret["loss"] = loss;
                ret["norm"] = norm;
                return ret;
            },
            nb::arg("config"),
            nb::arg("step"),
            "Run the optimizer step with full configuration.\n\n"
            "Supports AdamW 8-bit and NorMuon optimizers based on config.type.\n\n"
            "Parameters:\n"
            "- config: OptimizerConfig with all hyperparameters.\n"
            "- step: Global step index.\n\n"
            "Returns: dict with keys {loss: float, norm: float}.")
        .def(
            "train_step_graphed",
            [](MultiGPUPyTrainer* trainer,
               TokenArray inputs,
               TokenArray targets,
               const optimizers::OptimizerConfig& config,
               int step) {
                const int rows = trainer->batch_size() * trainer->local_world_size() * trainer->grad_accumulation();
                CHECK_SHAPE(inputs, rows, trainer->step_seq_length());
                CHECK_SHAPE(targets, rows, trainer->step_seq_length());

                auto [loss, norm] = trainer->train_step_graphed(inputs.data(), targets.data(), nullptr, config, step);
                nb::dict ret;
                ret["loss"] = loss;
                ret["norm"] = norm;
                return ret;
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("config"),
            nb::arg("step"),
            "Run a full training step with CUDA graph capture (forward+backward+optimizer).\n\n"
            "Parameters:\n"
            "- inputs: int32 token ids shaped [grad_accum * local_gpus * batch_size, seq_length].\n"
            "- targets: int32 token ids shaped [grad_accum * local_gpus * batch_size, seq_length].\n"
            "- config: OptimizerConfig with all hyperparameters.\n"
            "- step: Global step index.\n\n"
            "Returns: dict with keys {loss: float, norm: float}.")
        .def(
            "train_step_graphed",
            [](MultiGPUPyTrainer* trainer,
               TokenArray inputs,
               TokenArray targets,
               TokenArray position_ids,
               const optimizers::OptimizerConfig& config,
               int step) {
                const int rows = trainer->batch_size() * trainer->local_world_size() * trainer->grad_accumulation();
                CHECK_SHAPE(inputs, rows, trainer->step_seq_length());
                CHECK_SHAPE(targets, rows, trainer->step_seq_length());
                CHECK_SHAPE(position_ids, rows, trainer->step_seq_length());

                auto [loss, norm] =
                    trainer->train_step_graphed(inputs.data(), targets.data(), position_ids.data(), config, step);
                nb::dict ret;
                ret["loss"] = loss;
                ret["norm"] = norm;
                return ret;
            },
            nb::arg("inputs"),
            nb::arg("targets"),
            nb::arg("position_ids"),
            nb::arg("config"),
            nb::arg("step"),
            "Run a full training step with CUDA graph capture and explicit position ids.\n\n"
            "Parameters:\n"
            "- inputs: int32 token ids shaped [grad_accum * local_gpus * batch_size, seq_length].\n"
            "- targets: int32 token ids shaped [grad_accum * local_gpus * batch_size, seq_length].\n"
            "- position_ids: int32 position ids shaped [grad_accum * local_gpus * batch_size, seq_length].\n"
            "- config: OptimizerConfig with all hyperparameters.\n"
            "- step: Global step index.\n\n"
            "Returns: dict with keys {loss: float, norm: float}.")
        .def(
            "get_gradients",
            [](MultiGPUPyTrainer* trainer, int gpu_id) {
                auto raw = trainer->get_gradients(gpu_id);
                nb::dict ret;
                for (const auto& [name, value] : raw) {
                    std::array<std::size_t, 6> shape;
                    std::copy_n(value.Sizes.begin(), value.Rank, shape.begin());
                    nb::ndarray<> view{value.Data,
                                       (size_t)value.Rank,
                                       shape.data(),
                                       ret,
                                       nullptr,
                                       to_dlpack_dtype(value.DType),
                                       nb::device::cuda::value,
                                       value.Device};
                    ret[nb::cast(name)] = view;
                }
                return ret;
            },
            nb::arg("gpu_id"),
            "Return gradient shards for debugging.\n\n"
            "Parameters:\n- gpu_id: Which GPU's shard to return.\n\n"
            "Returns: dict[str, ndarray] mapping parameter name -> gradient view.\n"
            "Note: blocking; intended for debugging only.")
        .def(
            "get_lora_gradients",
            [](MultiGPUPyTrainer* trainer, int gpu_id) {
                auto raw = trainer->get_lora_gradients(gpu_id);
                nb::dict ret;
                for (const auto& [name, value] : raw) {
                    std::array<std::size_t, 6> shape;
                    std::copy_n(value.Sizes.begin(), value.Rank, shape.begin());
                    nb::ndarray<> view{value.Data,
                                       (size_t)value.Rank,
                                       shape.data(),
                                       ret,
                                       nullptr,
                                       to_dlpack_dtype(value.DType),
                                       nb::device::cuda::value,
                                       value.Device};
                    ret[nb::cast(name)] = view;
                }
                return ret;
            },
            nb::arg("gpu_id"),
            "Return LoRA adapter gradients for debugging.\n\n"
            "Only works if the trainer was constructed with a LoRA configuration.\n\n"
            "Parameters:\n- gpu_id: Which GPU's gradients to return.\n\n"
            "Returns: dict[str, ndarray] mapping adapter parameter name -> gradient view.\n"
            "Note: blocking; intended for debugging only.")
        .def(
            "get_lora_weights",
            [](nb::object owner, int gpu_id) {
                auto* trainer = nb::cast<MultiGPUPyTrainer*>(owner);
                auto raw = trainer->get_lora_weights(gpu_id);
                nb::dict ret;
                for (const auto& [name, value] : raw) {
                    std::array<std::size_t, 6> shape;
                    std::copy_n(value.Sizes.begin(), value.Rank, shape.begin());
                    nb::ndarray<> view{value.Data,
                                       (size_t)value.Rank,
                                       shape.data(),
                                       owner,
                                       nullptr,
                                       to_dlpack_dtype(value.DType),
                                       nb::device::cuda::value,
                                       value.Device};
                    ret[nb::cast(name)] = view;
                }
                return ret;
            },
            nb::arg("gpu_id"),
            "Return LoRA adapter weight tensors as zero-copy GPU views.\n\n"
            "Only works if the trainer was constructed with a LoRA configuration.\n\n"
            "Parameters:\n- gpu_id: Which GPU's LoRA weights to return.\n\n"
            "Returns: dict[str, ndarray] mapping PEFT parameter name -> GPU tensor view.\n"
            "Tensors are live views into surogate's GPU memory (zero-copy via DLPack).")
        .def(
            "get_shared_base_weights",
            [](nb::object owner) {
                auto* trainer = nb::cast<MultiGPUPyTrainer*>(owner);
                auto raw = trainer->get_shared_base_weights();
                nb::dict result;
                for (const auto& [name, tensor] : raw) {
                    std::array<std::size_t, 6> shape{};
                    std::copy_n(tensor.Sizes.begin(), tensor.Rank, shape.begin());
                    result[nb::cast(name)] = nb::ndarray<>(tensor.Data,
                                                           tensor.Rank,
                                                           shape.data(),
                                                           owner,
                                                           nullptr,
                                                           to_dlpack_dtype(tensor.DType),
                                                           nb::device::cuda::value,
                                                           tensor.Device);
                }
                return result;
            },
            "Borrow frozen resident BF16 base weights. Views retain the trainer's lifetime.")
        .def("get_valid_token_count",
             &MultiGPUPyTrainer::get_valid_token_count,
             nb::arg("gpu_id"),
             "Return the accumulated valid-token count for the last training step.\n\n"
             "Parameters:\n- gpu_id: Which GPU's count to return.\n\n"
             "Returns: int (valid tokens accumulated across micro-steps, after all-reduce).")
        .def(
            "get_token_losses",
            [](MultiGPUPyTrainer* trainer, int gpu_id) {
                auto values = trainer->get_token_losses(gpu_id);
                float* data = new float[values.size()];
                std::copy(values.begin(), values.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                return nb::ndarray<nb::numpy, float, nb::ndim<1>>(data, {values.size()}, owner);
            },
            nb::arg("gpu_id") = 0,
            "Return one GPU's per-position training losses for the current optimizer step.\n\n"
            "Each training forward adds its per-token losses into a [B*T] buffer that is zeroed\n"
            "at micro-step 0, so a position holds the sum over this step's micro-steps. After the\n"
            "last micro-step, element 0 holds the reduced step total; every other element is\n"
            "intact. With one supervised position per packed row this is the per-row loss.")
        .def("get_gpu_info",
             &MultiGPUPyTrainer::get_gpu_info,
             "Return current GPU utilization info for all GPUs (implementation-defined structure).")
        .def(
            "get_moe_stats",
            [](MultiGPUPyTrainer* trainer) {
                auto [aux_loss,
                      z_loss,
                      utilization,
                      imbalance,
                      active_experts,
                      max_expert_fraction,
                      min_active_expert_fraction,
                      load_cv,
                      router_entropy,
                      router_confidence,
                      valid] = trainer->get_moe_stats();
                nb::dict ret;
                ret["aux_loss"] = aux_loss;
                ret["z_loss"] = z_loss;
                ret["expert_utilization"] = utilization;
                ret["load_imbalance"] = imbalance;
                ret["active_experts"] = active_experts;
                ret["max_expert_fraction"] = max_expert_fraction;
                ret["min_active_expert_fraction"] = min_active_expert_fraction;
                ret["load_cv"] = load_cv;
                ret["router_entropy"] = router_entropy;
                ret["router_confidence"] = router_confidence;
                ret["valid"] = valid;
                return ret;
            },
            "Get MoE training statistics from the last forward pass.\n\n"
            "Returns: dict with keys {aux_loss, z_loss, expert_utilization, load_imbalance, "
            "active_experts, max_expert_fraction, min_active_expert_fraction, load_cv, "
            "router_entropy, router_confidence, valid}.\n"
            "For non-MoE models, valid=False and other values are zero.")
        .def(
            "step_with_custom_loss",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> input_ids,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> targets,
               nb::ndarray<float, nb::ndim<2>, nb::c_contig> per_token_grads,
               nb::object position_ids_obj,
               nb::object temperatures_obj) {
                const std::int32_t* position_ids_ptr = nullptr;
                if (!position_ids_obj.is_none()) {
                    auto position_ids = nb::cast<nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig>>(position_ids_obj);
                    position_ids_ptr = position_ids.data();
                }
                const float* temperatures_ptr = nullptr;
                if (!temperatures_obj.is_none()) {
                    auto temperatures = nb::cast<nb::ndarray<float, nb::ndim<2>, nb::c_contig>>(temperatures_obj);
                    temperatures_ptr = temperatures.data();
                }
                trainer->step_with_custom_loss(input_ids.data(),
                                               targets.data(),
                                               per_token_grads.data(),
                                               position_ids_ptr,
                                               temperatures_ptr);
            },
            nb::arg("input_ids"),
            nb::arg("targets"),
            nb::arg("per_token_grads"),
            nb::arg("position_ids") = nb::none(),
            nb::arg("temperatures") = nb::none(),
            "Run one training micro-step with externally-computed per-token gradient multipliers.\n\n"
            "Parameters:\n"
            "- input_ids:       int32 token IDs shaped [B, T] (or [ngpu*B, T] for multi-GPU).\n"
            "- targets:         int32 target IDs shaped [B, T]; -100 for masked positions.\n"
            "- per_token_grads: float32 per-token gradient multipliers shaped [B, T]: the gradient of the loss with\n"
            "                   respect to each token's cross-entropy loss -log p, i.e. per_token_grads[b, t] =\n"
            "                   -dL/d(log_prob_policy)[b, t] (a positive value raises that token's log-prob; see\n"
            "                   surogate/grpo/loss.py). In value-head mode (set_value_head) it is dL/dv.\n"
            "                   Masked positions should be 0.\n"
            "- position_ids:    Optional int32 position IDs shaped [B, T]. If None, uses [0..T-1].\n"
            "- temperatures:    Optional float32 per-token temperatures shaped [B, T].\n\n"
            "Equivalent to step() but uses provided per-token gradients instead of d_loss=1.0.\n"
            "Call update_with_config() after grad_accum steps to apply gradients.")
        .def(
            "forward_for_grpo",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> input_ids,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> targets,
               nb::object position_ids_obj,
               nb::object temperatures_obj) {
                const auto positions = grpo_positions(position_ids_obj, input_ids.shape(0), input_ids.shape(1));
                const float* temperatures_ptr = nullptr;
                if (!temperatures_obj.is_none()) {
                    auto temperatures = nb::cast<nb::ndarray<float, nb::ndim<2>, nb::c_contig>>(temperatures_obj);
                    temperatures_ptr = temperatures.data();
                }
                auto logprobs = trainer->forward_for_grpo(input_ids.data(), targets.data(), positions.data,
                                                          temperatures_ptr, positions.planes, positions.plane_stride);
                const std::size_t n = logprobs.size();
                float* data = new float[n];
                std::copy(logprobs.begin(), logprobs.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                const std::size_t B = input_ids.shape(0), T = input_ids.shape(1);
                return nb::ndarray<nb::numpy, float, nb::ndim<2>>(data, {B, T}, owner);
            },
            nb::arg("input_ids"),
            nb::arg("targets"),
            nb::arg("position_ids") = nb::none(),
            nb::arg("temperatures") = nb::none(),
            "GRPO single-pass forward: saves activations AND returns per-token logprobs.\n\n"
            "position_ids: int32 [B, T], or [planes, B, T] with one plane per MRoPE axis.\n"
            "Call backward_grpo() after computing per-token gradient multipliers.\n"
            "Returns: float32 logprobs shaped [B, T].")
        .def(
            "step_grpo_native",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> input_ids,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> targets,
               nb::ndarray<float, nb::ndim<1>, nb::c_contig> inference_logprobs,
               nb::ndarray<float, nb::ndim<1>, nb::c_contig> advantages,
               nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig> loss_mask,
               nb::ndarray<std::int32_t, nb::ndim<1>, nb::c_contig> sample_starts,
               nb::ndarray<std::int32_t, nb::ndim<1>, nb::c_contig> sample_ends,
               nb::object position_ids_obj,
               nb::object temperatures_obj,
               nb::object teacher_logprobs_obj,
               float loss_scale,
               float ipo_mask_low,
               float ipo_mask_high,
               float adv_tau,
               float teacher_tau,
               float kl_tau,
               float ratio_clip) {
                if (sample_starts.shape(0) != sample_ends.shape(0)) {
                    throw std::invalid_argument("sample_starts and sample_ends must have the same length");
                }
                const auto positions = grpo_positions(position_ids_obj, input_ids.shape(0), input_ids.shape(1));
                const float* temperatures_ptr = nullptr;
                if (!temperatures_obj.is_none()) {
                    auto temperatures = nb::cast<nb::ndarray<float, nb::ndim<2>, nb::c_contig>>(temperatures_obj);
                    temperatures_ptr = temperatures.data();
                }
                const float* teacher_logprobs_ptr = nullptr;
                if (!teacher_logprobs_obj.is_none()) {
                    auto teacher_logprobs =
                        nb::cast<nb::ndarray<float, nb::ndim<1>, nb::c_contig>>(teacher_logprobs_obj);
                    teacher_logprobs_ptr = teacher_logprobs.data();
                }
                trainer->step_grpo_native(input_ids.data(),
                                          targets.data(),
                                          inference_logprobs.data(),
                                          advantages.data(),
                                          loss_mask.data(),
                                          sample_starts.data(),
                                          sample_ends.data(),
                                          static_cast<int>(sample_starts.shape(0)),
                                          positions.data,
                                          temperatures_ptr,
                                          teacher_logprobs_ptr,
                                          loss_scale,
                                          ipo_mask_low,
                                          ipo_mask_high,
                                          adv_tau,
                                          teacher_tau,
                                          kl_tau,
                                          ratio_clip,
                                          positions.planes,
                                          positions.plane_stride);
            },
            nb::arg("input_ids"),
            nb::arg("targets"),
            nb::arg("inference_logprobs"),
            nb::arg("advantages"),
            nb::arg("loss_mask"),
            nb::arg("sample_starts"),
            nb::arg("sample_ends"),
            nb::arg("position_ids") = nb::none(),
            nb::arg("temperatures") = nb::none(),
            nb::arg("teacher_logprobs") = nb::none(),
            nb::arg("loss_scale") = 1.0f,
            nb::arg("ipo_mask_low") = 0.2f,
            nb::arg("ipo_mask_high") = 0.2f,
            nb::arg("adv_tau") = 1.0f,
            nb::arg("teacher_tau") = 0.0f,
            nb::arg("kl_tau") = 1.0e-3f,
            nb::arg("ratio_clip") = 7.389056f,
            "Run one GRPO training micro-step with native CUDA per-token gradient generation.\n\n"
            "position_ids: int32 [B, T], or [planes, B, T] with one plane per MRoPE axis (image prompts).")
        .def(
            "backward_grpo",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<float, nb::ndim<2>, nb::c_contig> per_token_grads,
               nb::object position_ids_obj) {
                (void)position_ids_obj;
                trainer->backward_grpo(per_token_grads.data());
            },
            nb::arg("per_token_grads"),
            nb::arg("position_ids") = nb::none(),
            "GRPO backward pass using activations saved by forward_for_grpo().")
        .def(
            "get_grpo_native_metrics",
            [](MultiGPUPyTrainer* trainer) {
                nb::dict out;
                for (const auto& [key, value] : trainer->get_grpo_native_metrics()) {
                    out[key.c_str()] = value;
                }
                return out;
            },
            "Return native GRPO metrics accumulated since the current grad-accum step started.")
        .def(
            "step_with_kd",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> input_ids,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> targets,
               nb::ndarray<int32_t, nb::ndim<3>, nb::c_contig> kd_ids,
               nb::ndarray<float, nb::ndim<3>, nb::c_contig> kd_logprobs,
               nb::object position_ids_obj,
               int top_k,
               float temperature,
               float kd_weight,
               float ce_weight,
               bool candidate_only,
               const std::string& candidate_objective) {
                // Pin the arrays to the trainer's geometry: py_train slices per
                // GPU with the trainer's B/T, so self-consistent-but-wrong
                // shapes would read out of bounds on the host.
                CHECK_SHAPE(input_ids, trainer->batch_size() * trainer->local_world_size(), trainer->seq_length());
                const std::size_t rows = input_ids.shape(0);
                const std::size_t seq = input_ids.shape(1);
                if (targets.shape(0) != rows || targets.shape(1) != seq) {
                    throw std::invalid_argument("step_with_kd: targets shape must match input_ids");
                }
                if (top_k <= 0) {
                    throw std::invalid_argument("step_with_kd: top_k must be positive");
                }
                if (kd_ids.shape(0) != rows || kd_ids.shape(1) != seq ||
                    kd_ids.shape(2) != static_cast<std::size_t>(top_k)) {
                    throw std::invalid_argument("step_with_kd: kd_ids must have shape [rows, seq_len, top_k]");
                }
                if (kd_logprobs.shape(0) != rows || kd_logprobs.shape(1) != seq ||
                    kd_logprobs.shape(2) != static_cast<std::size_t>(top_k)) {
                    throw std::invalid_argument("step_with_kd: kd_logprobs must have shape [rows, seq_len, top_k]");
                }
                const std::int32_t* pos_ptr = nullptr;
                if (!position_ids_obj.is_none()) {
                    auto pos = nb::cast<nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig>>(position_ids_obj);
                    if (pos.shape(0) != rows || pos.shape(1) != seq) {
                        throw std::invalid_argument("step_with_kd: position_ids shape must match input_ids");
                    }
                    pos_ptr = pos.data();
                }
                trainer->step_with_kd(input_ids.data(),
                                      targets.data(),
                                      kd_ids.data(),
                                      kd_logprobs.data(),
                                      pos_ptr,
                                      top_k,
                                      temperature,
                                      kd_weight,
                                      ce_weight,
                                      candidate_only, candidate_objective);
            },
            nb::arg("input_ids"),
            nb::arg("targets"),
            nb::arg("kd_ids"),
            nb::arg("kd_logprobs"),
            nb::arg("position_ids") = nb::none(),
            nb::arg("top_k") = 32,
            nb::arg("temperature") = 1.0f,
            nb::arg("kd_weight") = 0.5f,
            nb::arg("ce_weight") = 0.5f,
            nb::arg("candidate_only") = false,
            nb::arg("candidate_objective") = "cross_entropy",
            "Run one knowledge-distillation training micro-step.\n\n"
            "Standard SFT forward/backward with a top-K teacher signal injected into the\n"
            "fused LM-head loss: total = ce_weight*CE + kd_weight*tau^2*KL(teacher||student).\n"
            "kd_ids/kd_logprobs are [rows, seq_len, top_k] arrays with row i aligned with\n"
            "targets[i] (the teacher's next-token distribution at input position i).\n"
            "candidate_only uses gold-token targets; candidate_objective is cross_entropy (default), brier, or rps.\n"
            "RPS follows non-padding candidate order. Brier/RPS require LoRA fp8_hybrid.\n"
            "Call update_with_config() after grad_accum micro-steps, then get_kd_loss().")
        .def(
            "get_kd_loss",
            [](MultiGPUPyTrainer* trainer) { return trainer->get_kd_loss(); },
            "Mean KD loss per valid token accumulated since the last call (rank-0 local).")
        .def(
            "step_dpo_native",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> input_ids,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> targets,
               nb::ndarray<float, nb::c_contig> ref_logprobs,
               nb::ndarray<std::uint8_t, nb::c_contig> loss_mask,
               nb::ndarray<std::int32_t, nb::c_contig> sample_starts,
               nb::ndarray<std::int32_t, nb::c_contig> sample_ends,
               nb::ndarray<std::int32_t, nb::c_contig> pair_chosen,
               nb::ndarray<std::int32_t, nb::c_contig> pair_rejected,
               nb::object position_ids_obj,
               float loss_scale,
               float beta,
               int length_norm) {
                // Per-token (ref_logprobs/loss_mask) and sample/pair arrays are
                // either 1-D (shared by every GPU) or 2-D (one row per host batch
                // row; sample/pair rows padded with -1). Pairs shard with samples.
                auto check_ndim = [](const char* name, std::size_t ndim) {
                    if (ndim != 1 && ndim != 2) {
                        throw std::invalid_argument(std::string(name) +
                                                    " must be 1-D (shared) or 2-D (one row per GPU)");
                    }
                };
                auto rows_of = [](const auto& arr) {
                    return arr.ndim() == 2 ? static_cast<int>(arr.shape(0)) : 1;
                };
                auto len_of = [](const auto& arr) {
                    return static_cast<std::size_t>(arr.ndim() == 2 ? arr.shape(1) : arr.shape(0));
                };
                check_ndim("ref_logprobs", ref_logprobs.ndim());
                check_ndim("loss_mask", loss_mask.ndim());
                check_ndim("sample_starts", sample_starts.ndim());
                check_ndim("sample_ends", sample_ends.ndim());
                check_ndim("pair_chosen", pair_chosen.ndim());
                check_ndim("pair_rejected", pair_rejected.ndim());

                MultiGPUPyTrainer::DpoHostLayout layout;
                layout.token_rows = rows_of(ref_logprobs);
                layout.sample_rows = rows_of(sample_starts);
                layout.token_len = static_cast<long>(len_of(ref_logprobs));
                layout.input_rows = static_cast<long>(input_ids.shape(0));
                layout.input_cols = static_cast<long>(input_ids.shape(1));
                if (rows_of(loss_mask) != layout.token_rows || len_of(loss_mask) != len_of(ref_logprobs)) {
                    throw std::invalid_argument("ref_logprobs and loss_mask must share the same shape");
                }
                if (rows_of(sample_ends) != layout.sample_rows || len_of(sample_ends) != len_of(sample_starts)) {
                    throw std::invalid_argument("sample_starts and sample_ends must have the same shape");
                }
                if (rows_of(pair_chosen) != layout.sample_rows || rows_of(pair_rejected) != layout.sample_rows ||
                    len_of(pair_rejected) != len_of(pair_chosen)) {
                    throw std::invalid_argument(
                        "pair_chosen/pair_rejected must share a shape and row count with the sample arrays");
                }
                if (targets.shape(0) != input_ids.shape(0) || targets.shape(1) != input_ids.shape(1)) {
                    throw std::invalid_argument("targets must match input_ids' shape");
                }
                const std::int32_t* position_ids_ptr = nullptr;
                if (!position_ids_obj.is_none()) {
                    auto position_ids = nb::cast<nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig>>(position_ids_obj);
                    if (position_ids.shape(0) != input_ids.shape(0) || position_ids.shape(1) != input_ids.shape(1)) {
                        throw std::invalid_argument("position_ids must match input_ids' shape");
                    }
                    position_ids_ptr = position_ids.data();
                }
                trainer->step_dpo_native(input_ids.data(),
                                         targets.data(),
                                         ref_logprobs.data(),
                                         loss_mask.data(),
                                         sample_starts.data(),
                                         sample_ends.data(),
                                         static_cast<int>(len_of(sample_starts)),
                                         pair_chosen.data(),
                                         pair_rejected.data(),
                                         static_cast<int>(len_of(pair_chosen)),
                                         position_ids_ptr,
                                         loss_scale,
                                         beta,
                                         length_norm,
                                         layout);
            },
            nb::arg("input_ids"),
            nb::arg("targets"),
            nb::arg("ref_logprobs"),
            nb::arg("loss_mask"),
            nb::arg("sample_starts"),
            nb::arg("sample_ends"),
            nb::arg("pair_chosen"),
            nb::arg("pair_rejected"),
            nb::arg("position_ids") = nb::none(),
            nb::arg("loss_scale") = 1.0f,
            nb::arg("beta") = 0.1f,
            nb::arg("length_norm") = 0,
            "Run one offline DPO training micro-step with native CUDA per-pair gradient generation.\n"
            "position_ids count through the whole row, padding included: a restart is read as a new document.")
        .def(
            "get_dpo_native_metrics",
            [](MultiGPUPyTrainer* trainer) {
                nb::dict out;
                for (const auto& [key, value] : trainer->get_dpo_native_metrics()) {
                    out[key.c_str()] = value;
                }
                return out;
            },
            "Return native DPO metrics accumulated since the current grad-accum step started.")
        .def(
            "compute_ref_logprobs_dpo",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> input_ids,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> targets,
               nb::object position_ids_obj) {
                if (targets.shape(0) != input_ids.shape(0) || targets.shape(1) != input_ids.shape(1)) {
                    throw std::invalid_argument("targets must match input_ids' shape");
                }
                const std::int32_t* position_ids_ptr = nullptr;
                if (!position_ids_obj.is_none()) {
                    auto position_ids = nb::cast<nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig>>(position_ids_obj);
                    if (position_ids.shape(0) != input_ids.shape(0) || position_ids.shape(1) != input_ids.shape(1)) {
                        throw std::invalid_argument("position_ids must match input_ids' shape");
                    }
                    position_ids_ptr = position_ids.data();
                }
                const int input_rows = static_cast<int>(input_ids.shape(0));
                auto logprobs =
                    trainer->compute_ref_logprobs_dpo(input_ids.data(), targets.data(), position_ids_ptr, input_rows);
                const std::size_t n = logprobs.size();
                float* data = new float[n];
                std::copy(logprobs.begin(), logprobs.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                return nb::ndarray<nb::numpy, float, nb::ndim<2>>(
                    data,
                    {static_cast<std::size_t>(input_ids.shape(0)), static_cast<std::size_t>(input_ids.shape(1))},
                    owner);
            },
            nb::arg("input_ids"),
            nb::arg("targets"),
            nb::arg("position_ids") = nb::none(),
            "DPO reference per-token log-probs via the fused-loss forward (fp8/multi-GPU-safe).\n"
            "position_ids count through the whole row, padding included, as in step_dpo_native.")
        .def("set_grad_accumulation",
             &MultiGPUPyTrainer::set_grad_accumulation,
             nb::arg("n"),
             "Set the gradient accumulation step count for the next training step.\n\n"
             "Call this before the first step_with_custom_loss() of each optimizer step\n"
             "to dynamically adjust the number of micro-batches per step.\n"
             "Also resets the internal micro-step counter to 0.\n\n"
             "Parameters:\n- n: Number of micro-batches for the next optimizer step.")
        .def(
            "compute_logprobs",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> input_ids,
               nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig> targets,
               bool use_lora,
               nb::object position_ids_obj,
               nb::object temperatures_obj) {
                const int B = static_cast<int>(input_ids.shape(0));
                const int T = static_cast<int>(input_ids.shape(1));
                const std::int32_t* position_ids_ptr = nullptr;
                if (!position_ids_obj.is_none()) {
                    auto position_ids = nb::cast<nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig>>(position_ids_obj);
                    position_ids_ptr = position_ids.data();
                }
                const float* temperatures_ptr = nullptr;
                if (!temperatures_obj.is_none()) {
                    auto temperatures = nb::cast<nb::ndarray<float, nb::ndim<2>, nb::c_contig>>(temperatures_obj);
                    temperatures_ptr = temperatures.data();
                }
                auto logprobs = trainer->compute_logprobs(input_ids.data(),
                                                          targets.data(),
                                                          B,
                                                          T,
                                                          use_lora,
                                                          position_ids_ptr,
                                                          temperatures_ptr);
                const std::size_t n = logprobs.size();
                float* data = new float[n];
                std::copy(logprobs.begin(), logprobs.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                return nb::ndarray<nb::numpy, float, nb::ndim<2>>(
                    data,
                    {static_cast<std::size_t>(B), static_cast<std::size_t>(T)},
                    owner);
            },
            nb::arg("input_ids"),
            nb::arg("targets"),
            nb::arg("use_lora") = true,
            nb::arg("position_ids") = nb::none(),
            nb::arg("temperatures") = nb::none(),
            "Compute per-token log-probabilities for a batch.\n\n"
            "Parameters:\n"
            "- input_ids:    int32 token IDs shaped [B, T].\n"
            "- targets:      int32 target IDs shaped [B, T]; -100 for masked positions.\n"
            "- use_lora:     If True (default), apply LoRA adapters (policy model).\n"
            "                If False, skip LoRA (reference model).\n"
            "- position_ids: Optional int32 position IDs shaped [B, T].\n"
            "                If None (default), uses sequential [0..T-1] per row.\n"
            "- temperatures: Optional float32 per-token temperatures shaped [B, T].\n"
            "                Provide position_ids for packed sequences where positions reset.\n\n"
            "Returns: float32 log-probabilities shaped [B, T].\n"
            "         Masked positions (target==-100) receive 0.")
        .def("reset_decode_state", &MultiGPUPyTrainer::reset_decode_state, nb::call_guard<nb::gil_scoped_release>())
        .def("release_decode_sessions",
             &MultiGPUPyTrainer::release_decode_sessions,
             nb::call_guard<nb::gil_scoped_release>(),
             nb::arg("session_ids"))
        .def("set_decode_cache_budget",
             &MultiGPUPyTrainer::set_decode_cache_budget,
             nb::arg("bytes") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("cache_decode_prefix",
             &MultiGPUPyTrainer::cache_decode_prefix,
             nb::arg("session_id"),
             nb::arg("prefix_id"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("restore_decode_prefix",
             &MultiGPUPyTrainer::restore_decode_prefix,
             nb::arg("prefix_id"),
             nb::arg("session_id"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("release_decode_prefixes",
             &MultiGPUPyTrainer::release_decode_prefixes,
             nb::arg("prefix_ids"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("set_decode_memory_budget",
             &MultiGPUPyTrainer::set_decode_memory_budget,
             nb::arg("bytes") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def(
            "admit_decode_sessions",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<std::int64_t, nb::ndim<1>, nb::device::cpu, nb::c_contig> sessions,
               nb::ndarray<std::int32_t, nb::ndim<1>, nb::device::cpu, nb::c_contig> counts,
               nb::ndarray<std::int32_t, nb::ndim<1>, nb::device::cpu, nb::c_contig> resets,
               nb::object sampling) {
                if (sessions.size() == 0 || sessions.size() != counts.size() || sessions.size() != resets.size())
                    throw std::invalid_argument("Decode admission arrays must have the same nonzero length");
                std::vector<DecodeSamplingRequest> requests;
                if (!sampling.is_none()) {
                    auto values = nb::cast<nb::list>(sampling);
                    if (nb::len(values) != sessions.size())
                        throw std::invalid_argument("Decode admission sampling length mismatch");
                    requests = decode_sampling_requests(values);
                }
                nb::gil_scoped_release release;
                return trainer->admit_decode_sessions(sessions.data(),
                                                      counts.data(),
                                                      resets.data(),
                                                      sessions.size(),
                                                      requests.empty() ? nullptr : requests.data());
            },
            nb::arg("session_ids"),
            nb::arg("counts"),
            nb::arg("reset"),
            nb::arg("sampling") = nb::none())
        .def("get_decode_batch_stats",
             &MultiGPUPyTrainer::get_decode_batch_stats,
             nb::call_guard<nb::gil_scoped_release>())
        .def(
            "decode_batch_sample",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<const int64_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> sessions,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> ids,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> offsets,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> resets,
               const nb::list& sampling) {
                const auto B = sessions.size();
                if (!B || offsets.size() != B + 1 || resets.size() != B || offsets(0) != 0 ||
                    offsets(B) != ids.size() || nb::len(sampling) != B)
                    throw std::invalid_argument("Invalid decode sampling arrays");
                for (std::size_t i = 0; i < B; ++i)
                    if (offsets(i) < 0 || offsets(i + 1) <= offsets(i))
                        throw std::invalid_argument("Decode offsets must increase strictly");
                auto requests = decode_sampling_requests(sampling);
                std::vector<DecodeSampleResult> samples;
                {
                    nb::gil_scoped_release release;
                    samples = trainer->decode_batch_sample(sessions.data(),
                                                           ids.data(),
                                                           offsets.data(),
                                                           resets.data(),
                                                           B,
                                                           requests.data());
                }
                return decode_sampling_results(samples, requests, trainer->config().VocabSize);
            },
            nb::arg("session_ids"),
            nb::arg("input_ids"),
            nb::arg("offsets"),
            nb::arg("reset"),
            nb::arg("sampling"),
            "Append ragged chunks and sample on GPU. Returns compact per-request results; logprobs precede sampling "
            "penalties.")
        .def(
            "decode_batch_logits",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<const int64_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> sessions,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> ids,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> offsets,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> resets) {
                const auto B = sessions.size();
                if (!B || offsets.size() != B + 1 || resets.size() != B || offsets(0) != 0 || offsets(B) != ids.size())
                    throw std::invalid_argument("Invalid decode batch arrays");
                for (std::size_t i = 0; i < B; ++i)
                    if (offsets(i) < 0 || offsets(i + 1) <= offsets(i))
                        throw std::invalid_argument("Decode offsets must increase strictly");
                std::vector<float> logits;
                {
                    nb::gil_scoped_release release;
                    logits =
                        trainer->decode_batch_logits(sessions.data(), ids.data(), offsets.data(), resets.data(), B);
                }
                auto* data = new float[logits.size()];
                std::copy(logits.begin(), logits.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                return nb::ndarray<nb::numpy, float, nb::ndim<2>>(data, {B, logits.size() / B}, owner);
            },
            nb::arg("session_ids"),
            nb::arg("input_ids"),
            nb::arg("offsets"),
            nb::arg("reset"),
            "Append ragged token chunks to independent sessions and return one logits vector per session.")
        .def("get_decode_cache_stats",
             &MultiGPUPyTrainer::get_decode_cache_stats,
             nb::call_guard<nb::gil_scoped_release>(),
             "Current GLM decode length, capacity, limit and allocated bytes by cache type.")
        .def(
            "decode_logits",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> ids,
               bool reset) {
                std::vector<float> logits;
                {
                    nb::gil_scoped_release release;
                    logits = trainer->decode_logits(ids.data(), static_cast<int>(ids.size()), reset);
                }
                auto* data = new float[logits.size()];
                std::copy(logits.begin(), logits.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                return nb::ndarray<nb::numpy, float, nb::ndim<1>>(data, {logits.size()}, owner);
            },
            nb::arg("input_ids"),
            nb::arg("reset") = false,
            "Prefill with reset=true, then append tokens using persistent GLM state; return the last next-token "
            "logits.")
        .def(
            "next_token_logits",
            [](MultiGPUPyTrainer* trainer,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<2>, nb::c_contig, nb::device::cpu> ids,
               nb::ndarray<const int32_t, nb::numpy, nb::ndim<1>, nb::c_contig, nb::device::cpu> positions) {
                if (positions.shape(0) != ids.shape(0)) {
                    throw std::invalid_argument("last_positions must contain one index per input row");
                }
                std::vector<float> logits;
                {
                    nb::gil_scoped_release release;
                    logits = trainer->next_token_logits(ids.data(),
                                                        positions.data(),
                                                        static_cast<int>(ids.shape(0)),
                                                        static_cast<int>(ids.shape(1)));
                }
                const auto B = ids.shape(0), V = logits.size() / B;
                auto* data = new float[logits.size()];
                std::copy(logits.begin(), logits.end(), data);
                nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                return nb::ndarray<nb::numpy, float, nb::ndim<2>>(data, {B, V}, owner);
            },
            nb::arg("input_ids"),
            nb::arg("last_positions"),
            "Return float32 next-token logits from the resident policy, one selected position per batch row.")
        .def_prop_ro("world_size", &MultiGPUPyTrainer::world_size, "Number of participating GPUs.")
        .def_prop_ro("local_world_size", &MultiGPUPyTrainer::local_world_size, "Number of GPUs of this process.")
        .def_prop_ro("batch_size", &MultiGPUPyTrainer::batch_size, "Per-GPU batch size configured for this trainer.")
        .def_prop_ro("seq_length", &MultiGPUPyTrainer::seq_length, "Sequence length configured for this trainer.")
        .def(
            "get_allocator_info",
            [](MultiGPUPyTrainer* trainer, int gpu_id) {
                auto alloc = trainer->get_allocations(gpu_id);
                nb::dict ret;
                for (const auto& [name, size] : alloc) {
                    nb::dict res;
                    res["device"] = size.OnDevice;
                    res["managed"] = size.Managed;
                    res["pinned"] = size.PinnedHost;
                    res["pageable"] = size.PageableHost;
                    ret[nb::cast(name)] = res;
                }

                auto stack = trainer->get_stack_info(gpu_id);
                for (const auto& [name, size] : stack) {
                    nb::dict res;
                    res["stack"] = size;
                    ret[nb::cast(name)] = res;
                }
                return ret;
            },
            nb::arg("gpu_id") = 0,
            "Get current memory allocator statistics.\n\n"
            "Parameters:\n- gpu_id: Which GPU to query.\n\n"
            "Returns: dict[str, dict] with per-segment counters; stack entries include {'stack': bytes}.")
        .def(
            "shrink_stack_after_warmup",
            [](MultiGPUPyTrainer* trainer, long safety_mb, long min_savings_mb) {
                // Convert MiB inputs to bytes at the binding boundary.
                const long safety = safety_mb * 1024 * 1024;
                const long min_savings = min_savings_mb * 1024 * 1024;
                auto results = trainer->shrink_stack_after_warmup(safety, min_savings);
                // Hand-marshal to Python tuples — std::pair requires
                // nanobind/stl/pair.h which isn't included here.
                nb::list out;
                for (const auto& [new_size, old_size] : results) {
                    out.append(nb::make_tuple(new_size, old_size));
                }
                return out;
            },
            nb::arg("safety_mb") = 64,
            nb::arg("min_savings_mb") = 128,
            "Shrink the DSL stack on every rank to the measured high-water mark\n"
            "plus `safety_mb`, provided the savings exceed `min_savings_mb`.\n"
            "Call this exactly once after the first full training step — the\n"
            "stack is empty at that point and `max_utilization` reflects the\n"
            "true runtime peak.\n\n"
            "Parameters:\n"
            "- safety_mb: headroom above the observed peak (default 64).\n"
            "- min_savings_mb: skip resize if savings are below this (default 128).\n\n"
            "Returns: list of (new_size_bytes, old_size_bytes) per rank;\n"
            "new_size_bytes == 0 means the rank kept its existing stack.")
        // ============================================================================
        // Phase-tree / region / layout debug surface
        //   (design/buffer-runtime-v4.md Phase 4; exposed via `surogate debug tensor-*`)
        // ============================================================================
        .def(
            "get_debug_tensor_layout",
            [](MultiGPUPyTrainer* trainer) {
                auto entries = trainer->get_debug_tensor_layout();
                nb::list out;
                for (const auto& e : entries) {
                    nb::dict r;
                    r["graph"] = dsl::debug_graph_kind_name(e.graph);
                    r["tid"] = e.tid;
                    r["name"] = e.name;
                    r["kind"] = e.kind;
                    r["region"] = e.region;
                    r["block_layer_idx"] = e.block_layer_idx;
                    r["offset"] = e.offset;
                    r["bytes"] = e.bytes;
                    r["offset_assigned"] = e.offset_assigned;
                    r["retain_through_forward"] = e.retain_through_forward;
                    r["base_param_tid"] = e.base_param_tid;
                    r["base_producer_tid"] = e.base_producer_tid;
                    r["base_grad_tid"] = e.base_grad_tid;
                    r["is_blocks"] = e.is_blocks;
                    r["is_d_blocks"] = e.is_d_blocks;
                    r["is_cross_layer"] = e.is_cross_layer;
                    r["is_moe_offsets"] = e.is_moe_offsets;
                    r["is_moe_gather"] = e.is_moe_gather;
                    out.append(std::move(r));
                }
                return out;
            },
            "Per-tid layout across forward + backward compiled graphs.\n\n"
            "Each entry is a dict with fields:\n"
            "  graph, tid, name, kind, region, block_layer_idx, offset, bytes,\n"
            "  offset_assigned, retain_through_forward, base_param_tid,\n"
            "  base_producer_tid, base_grad_tid, is_blocks, is_d_blocks,\n"
            "  is_cross_layer, is_moe_offsets, is_moe_gather.")
        .def(
            "get_debug_arena_summary",
            [](MultiGPUPyTrainer* trainer) {
                auto s = trainer->get_debug_arena_summary();
                auto graph_arena_to_dict = [](const dsl::DebugGraphArena& g) {
                    nb::dict d;
                    d["graph"] = dsl::debug_graph_kind_name(g.graph);
                    d["name"] = g.name;
                    d["num_tensors"] = g.num_tensors;
                    d["num_ops"] = g.num_ops;
                    d["persistent_bytes"] = g.persistent_bytes;
                    d["accumulator_bytes"] = g.accumulator_bytes;
                    d["fwd_stack_peak"] = g.fwd_stack_peak;
                    d["bwd_stack_peak"] = g.bwd_stack_peak;
                    d["save_for_bwd_bytes"] = g.save_for_bwd_bytes;
                    nb::list block_bytes;
                    for (auto b : g.save_for_bwd_block_bytes) {
                        block_bytes.append(b);
                    }
                    d["save_for_bwd_block_bytes"] = block_bytes;
                    d["layout_hash"] = g.layout_hash;
                    d["tids_covered"] = g.tids_covered;
                    d["tids_total"] = g.tids_total;
                    d["tids_size_exceeded"] = g.tids_size_exceeded;
                    d["covered_inputs"] = g.covered_inputs;
                    d["covered_outputs"] = g.covered_outputs;
                    d["total_inputs"] = g.total_inputs;
                    d["total_outputs"] = g.total_outputs;
                    nb::list regions;
                    for (const auto& rc : g.regions) {
                        nb::dict rd;
                        rd["region"] = rc.region;
                        rd["tid_count"] = rc.tid_count;
                        rd["tid_bytes"] = rc.tid_bytes;
                        regions.append(std::move(rd));
                    }
                    d["regions"] = regions;
                    return d;
                };
                nb::dict r;
                r["arenas_allocated"] = s.arenas_allocated;
                r["arena_persistent_bytes"] = s.arena_persistent_bytes;
                r["arena_persistent_activation_bytes"] = s.arena_persistent_activation_bytes;
                r["arena_model_scope_persistent_bytes"] = s.arena_model_scope_persistent_bytes;
                r["arena_accumulator_bytes"] = s.arena_accumulator_bytes;
                r["arena_fwd_stack_bytes"] = s.arena_fwd_stack_bytes;
                r["arena_bwd_stack_bytes"] = s.arena_bwd_stack_bytes;
                r["arena_save_for_bwd_bytes"] = s.arena_save_for_bwd_bytes;
                r["arena_unified_stack_bytes"] = s.arena_unified_stack_bytes;
                r["arena_bwd_cross_layer_bytes"] = s.arena_bwd_cross_layer_bytes;
                r["arena_moe_saved_bytes"] = s.arena_moe_saved_bytes;
                r["arena_schema_allocation_authoritative"] = s.arena_schema_allocation_authoritative;
                r["arena_compiled_fwd_stack_bytes"] = s.arena_compiled_fwd_stack_bytes;
                r["arena_compiled_save_for_bwd_bytes"] = s.arena_compiled_save_for_bwd_bytes;
                r["arena_schema_frame_arena_bytes"] = s.arena_schema_frame_arena_bytes;
                r["arena_schema_save_for_bwd_arena_bytes"] = s.arena_schema_save_for_bwd_arena_bytes;
                r["arena_schema_persistent_activation_bytes"] = s.arena_schema_persistent_activation_bytes;
                r["arena_schema_host_stream_activation_bytes"] = s.arena_schema_host_stream_activation_bytes;
                r["arena_schema_total_activation_arena_bytes"] = s.arena_schema_total_activation_arena_bytes;
                r["arena_schema_frame_arena_safety_bytes"] = s.arena_schema_frame_arena_safety_bytes;
                r["arena_schema_save_for_bwd_safety_bytes"] = s.arena_schema_save_for_bwd_safety_bytes;
                r["arena_schema_frame_arena_extra_bytes"] = s.arena_schema_frame_arena_extra_bytes;
                r["arena_schema_save_for_bwd_extra_bytes"] = s.arena_schema_save_for_bwd_extra_bytes;
                nb::list bases;
                for (auto b : s.arena_save_for_bwd_block_bases) {
                    bases.append(b);
                }
                r["arena_save_for_bwd_block_bases"] = bases;
                r["forward"] = graph_arena_to_dict(s.forward);
                r["backward"] = graph_arena_to_dict(s.backward);
                return r;
            },
            "Aggregate arena sizes + per-graph coverage + per-region tid counts.\n"
            "Returns dict with `arena_*_bytes` (what was cudaMalloc'd) plus `forward`\n"
            "and `backward` sub-dicts containing per-graph stats.")
        .def(
            "get_debug_descriptor_summary",
            [](MultiGPUPyTrainer* trainer) {
                auto s = trainer->get_debug_descriptor_summary();
                auto graph_descriptor_to_dict = [](const dsl::DebugGraphDescriptorSummary& g) {
                    nb::dict d;
                    d["graph"] = dsl::debug_graph_kind_name(g.graph);
                    d["name"] = g.name;
                    d["num_tensors"] = g.num_tensors;
                    d["num_ops"] = g.num_ops;
                    d["no_comm_ops"] = g.no_comm_ops;
                    d["all_reduce_after_ops"] = g.all_reduce_after_ops;
                    d["reduce_scatter_after_ops"] = g.reduce_scatter_after_ops;
                    d["all_to_all_in_ops"] = g.all_to_all_in_ops;
                    d["all_to_all_out_ops"] = g.all_to_all_out_ops;
                    d["expert_parallel_routed_ops"] = g.expert_parallel_routed_ops;
                    d["grouped_ops"] = g.grouped_ops;
                    d["dense_matmul_ops"] = g.dense_matmul_ops;
                    d["grouped_matmul_ops"] = g.grouped_matmul_ops;
                    d["moe_routed_ops"] = g.moe_routed_ops;
                    d["fp8_eligible_ops"] = g.fp8_eligible_ops;
                    d["fp4_eligible_ops"] = g.fp4_eligible_ops;
                    d["matmul_fp8_forward_eligible_ops"] = g.matmul_fp8_forward_eligible_ops;
                    d["matmul_fp8_backward_eligible_ops"] = g.matmul_fp8_backward_eligible_ops;
                    d["matmul_fp4_forward_eligible_ops"] = g.matmul_fp4_forward_eligible_ops;
                    d["matmul_fp4_backward_eligible_ops"] = g.matmul_fp4_backward_eligible_ops;
                    d["moe_fp8_grouped_eligible_ops"] = g.moe_fp8_grouped_eligible_ops;
                    d["moe_fp4_grouped_eligible_ops"] = g.moe_fp4_grouped_eligible_ops;
                    d["moe_fp8_backward_implemented_ops"] = g.moe_fp8_backward_implemented_ops;
                    d["moe_nvfp4_no_fallback_ops"] = g.moe_nvfp4_no_fallback_ops;
                    d["lora_compatible_ops"] = g.lora_compatible_ops;
                    d["weight_cache_eligible_ops"] = g.weight_cache_eligible_ops;
                    d["activation_epilogue_ops"] = g.activation_epilogue_ops;
                    d["cpu_pinned_stream_ops"] = g.cpu_pinned_stream_ops;
                    d["fusion_candidate_starts"] = g.fusion_candidate_starts;
                    d["fp8_pending_tensors"] = g.fp8_pending_tensors;
                    d["fp8_ready_tensors"] = g.fp8_ready_tensors;
                    d["fp4_ready_tensors"] = g.fp4_ready_tensors;
                    d["lora_slices"] = g.lora_slices;
                    d["lora_schema_slot_slices"] = g.lora_schema_slot_slices;
                    d["lora_schema_target_slices"] = g.lora_schema_target_slices;
                    d["grouped_lora_schema_slot_slices"] = g.grouped_lora_schema_slot_slices;
                    d["grouped_lora_schema_target_slices"] = g.grouped_lora_schema_target_slices;
                    d["forward_hook_points"] = g.forward_hook_points;
                    d["forward_hook_schema_slot_points"] = g.forward_hook_schema_slot_points;
                    d["forward_hook_schema_target_points"] = g.forward_hook_schema_target_points;
                    return d;
                };
                nb::dict r;
                r["forward"] = graph_descriptor_to_dict(s.forward);
                r["backward"] = graph_descriptor_to_dict(s.backward);
                return r;
            },
            "Descriptor/capability counts for forward + backward compiled graphs.\n"
            "Returns count-only sub-dicts suitable for regression artifacts.")
        .def(
            "get_debug_fusion_preview",
            [](MultiGPUPyTrainer* trainer) {
                auto preview = trainer->get_debug_fusion_preview();
                nb::list out;
                for (const auto& candidate : preview.candidates) {
                    nb::dict d;
                    d["graph"] = dsl::debug_graph_kind_name(candidate.graph);
                    d["rule_name"] = candidate.rule_name;
                    d["replacement_op"] = candidate.replacement_op;
                    d["start"] = candidate.start;
                    d["length"] = candidate.length;
                    nb::list op_ids;
                    for (const auto& op_id : candidate.op_ids) {
                        op_ids.append(op_id);
                    }
                    d["op_ids"] = op_ids;
                    nb::list op_names;
                    for (const auto& op_name : candidate.op_names) {
                        op_names.append(op_name);
                    }
                    d["op_names"] = op_names;
                    d["applied"] = candidate.applied;
                    d["reason"] = candidate.reason;
                    out.append(std::move(d));
                }
                return out;
            },
            "Deterministic descriptor fusion rewrite preview.\n"
            "Each entry records the rule, candidate op ids/names, replacement op,\n"
            "whether the rewrite was applied, and the rollout reason.")
        .def(
            "get_debug_buffer_plan_summary",
            [](MultiGPUPyTrainer* trainer) {
                auto s = trainer->get_debug_buffer_plan_summary();
                nb::dict d;
                d["schema_record_count"] = s.schema_record_count;
                d["schema_routing_layers"] = s.schema_routing_layers;
                d["schema_ep_layers"] = s.schema_ep_layers;
                d["schema_dense_layers"] = s.schema_dense_layers;
                d["schema_moe_layers"] = s.schema_moe_layers;
                d["schema_mamba_layers"] = s.schema_mamba_layers;
                d["schema_linear_mixer_layers"] = s.schema_linear_mixer_layers;
                d["schema_slot_count"] = s.schema_slot_count;
                d["schema_param_slots"] = s.schema_param_slots;
                d["schema_activation_slots"] = s.schema_activation_slots;
                d["schema_op_lifetime_slots"] = s.schema_op_lifetime_slots;
                d["schema_layer_lifetime_slots"] = s.schema_layer_lifetime_slots;
                d["schema_block_lifetime_slots"] = s.schema_block_lifetime_slots;
                d["schema_model_lifetime_slots"] = s.schema_model_lifetime_slots;
                d["schema_persistent_lifetime_slots"] = s.schema_persistent_lifetime_slots;
                d["schema_registry_registered_activation_slots"] = s.schema_registry_registered_activation_slots;
                d["schema_registry_missing_activation_slots"] = s.schema_registry_missing_activation_slots;
                d["schema_registry_save_for_backward_activation_slots"] =
                    s.schema_registry_save_for_backward_activation_slots;
                d["schema_registry_save_for_backward_mismatch_slots"] =
                    s.schema_registry_save_for_backward_mismatch_slots;
                d["schema_resolved_activation_shape_slots"] = s.schema_resolved_activation_shape_slots;
                d["schema_unresolved_activation_shape_slots"] = s.schema_unresolved_activation_shape_slots;
                d["schema_dynamic_activation_shape_slots"] = s.schema_dynamic_activation_shape_slots;
                d["schema_resolved_activation_shape_bytes"] = s.schema_resolved_activation_shape_bytes;
                d["schema_save_for_backward_activation_slots"] = s.schema_save_for_backward_activation_slots;
                d["schema_frame_activation_slots"] = s.schema_frame_activation_slots;
                d["schema_save_for_backward_activation_bytes"] = s.schema_save_for_backward_activation_bytes;
                d["schema_frame_activation_bytes"] = s.schema_frame_activation_bytes;
                d["schema_allocation_authoritative"] = s.schema_allocation_authoritative;
                d["schema_allocation_authoritative_layers"] = s.schema_allocation_authoritative_layers;
                d["schema_allocation_unresolved_slots"] = s.schema_allocation_unresolved_slots;
                d["schema_authoritative_frame_arena_bytes"] = s.schema_authoritative_frame_arena_bytes;
                d["schema_authoritative_save_for_backward_arena_bytes"] =
                    s.schema_authoritative_save_for_backward_arena_bytes;
                d["schema_authoritative_persistent_activation_bytes"] =
                    s.schema_authoritative_persistent_activation_bytes;
                d["schema_authoritative_host_stream_activation_bytes"] =
                    s.schema_authoritative_host_stream_activation_bytes;
                d["schema_authoritative_total_activation_arena_bytes"] =
                    s.schema_authoritative_total_activation_arena_bytes;
                d["schema_max_layer_activation_shape_bytes"] = s.schema_max_layer_activation_shape_bytes;
                d["schema_baseline_max_activation_shape_bytes"] = s.schema_baseline_max_activation_shape_bytes;
                d["schema_activation_shape_savings_bytes"] = s.schema_activation_shape_savings_bytes;
                d["schema_resolved_param_shape_slots"] = s.schema_resolved_param_shape_slots;
                d["schema_unresolved_param_shape_slots"] = s.schema_unresolved_param_shape_slots;
                d["schema_expert_parallel_param_slots"] = s.schema_expert_parallel_param_slots;
                d["schema_resolved_param_shape_bytes"] = s.schema_resolved_param_shape_bytes;
                d["schema_resolved_param_shape_local_bytes"] = s.schema_resolved_param_shape_local_bytes;
                d["schema_expert_parallel_param_shape_bytes"] = s.schema_expert_parallel_param_shape_bytes;
                d["schema_expert_parallel_param_shape_local_bytes"] = s.schema_expert_parallel_param_shape_local_bytes;
                d["schema_expert_parallel_param_shape_savings_bytes"] =
                    s.schema_expert_parallel_param_shape_savings_bytes;
                d["hook_after_produce_targets"] = s.hook_after_produce_targets;
                d["hook_before_consume_targets"] = s.hook_before_consume_targets;
                d["hook_after_consume_targets"] = s.hook_after_consume_targets;
                d["hook_after_communication_targets"] = s.hook_after_communication_targets;
                d["hook_after_all_to_all_targets"] = s.hook_after_all_to_all_targets;
                d["hook_after_all_reduce_targets"] = s.hook_after_all_reduce_targets;
                d["hook_after_reduce_scatter_targets"] = s.hook_after_reduce_scatter_targets;
                d["schema_hook_dispatch_enabled"] = s.schema_hook_dispatch_enabled;
                d["hook_registry_registrations"] = s.hook_registry_registrations;
                d["hook_registry_distribution_aware_registrations"] = s.hook_registry_distribution_aware_registrations;
                d["hook_registry_after_produce_registrations"] = s.hook_registry_after_produce_registrations;
                d["hook_registry_before_consume_registrations"] = s.hook_registry_before_consume_registrations;
                d["hook_registry_after_consume_registrations"] = s.hook_registry_after_consume_registrations;
                d["hook_registry_after_communication_registrations"] =
                    s.hook_registry_after_communication_registrations;
                d["hook_registry_after_all_reduce_registrations"] = s.hook_registry_after_all_reduce_registrations;
                d["hook_registry_after_all_to_all_registrations"] = s.hook_registry_after_all_to_all_registrations;
                d["hook_registry_after_reduce_scatter_registrations"] =
                    s.hook_registry_after_reduce_scatter_registrations;
                return d;
            },
            "BufferPlan schema/allocation diagnostics suitable for regression artifacts.")
        .def(
            "get_debug_phase_tree",
            [](MultiGPUPyTrainer* trainer, bool is_backward) {
                auto t = trainer->get_debug_phase_tree(is_backward);
                std::function<nb::dict(const dsl::DebugPhaseNode&)> node_to_dict =
                    [&node_to_dict](const dsl::DebugPhaseNode& n) {
                        nb::dict d;
                        d["kind"] = n.kind;
                        d["label"] = n.label;
                        d["op_start"] = n.op_start;
                        d["op_end"] = n.op_end;
                        d["block_index"] = n.block_index;
                        nb::list children;
                        for (const auto& c : n.children) {
                            children.append(node_to_dict(c));
                        }
                        d["children"] = children;
                        return d;
                    };
                nb::dict r;
                r["graph"] = dsl::debug_graph_kind_name(t.graph);
                r["present"] = t.present;
                r["root"] = t.present ? node_to_dict(t.root) : nb::dict();
                nb::list insts;
                for (const auto& inst : t.instruction_stream) {
                    nb::dict id;
                    id["kind"] = inst.kind;
                    id["phase_kind"] = inst.phase_kind;
                    id["block_index"] = inst.block_index;
                    id["op_start"] = inst.op_start;
                    id["op_end"] = inst.op_end;
                    id["eager"] = inst.eager;
                    insts.append(std::move(id));
                }
                r["instruction_stream"] = insts;
                return r;
            },
            nb::arg("is_backward") = false,
            "Phase tree + flattened instruction stream for one graph.\n"
            "Returns dict with keys {graph, present, root, instruction_stream}.\n"
            "`present` is False when the graph has no phase tree (non-block-stacked compiles).")
        .def(
            "get_debug_static_aliasing",
            [](MultiGPUPyTrainer* trainer) {
                auto pairs = trainer->get_debug_static_aliasing();
                nb::list out;
                for (const auto& p : pairs) {
                    nb::dict r;
                    r["graph"] = dsl::debug_graph_kind_name(p.graph);
                    r["region"] = p.region;
                    r["block_layer_idx"] = p.block_layer_idx;
                    r["tid_a"] = p.tid_a;
                    r["name_a"] = p.name_a;
                    r["offset_a"] = p.offset_a;
                    r["bytes_a"] = p.bytes_a;
                    r["tid_b"] = p.tid_b;
                    r["name_b"] = p.name_b;
                    r["offset_b"] = p.offset_b;
                    r["bytes_b"] = p.bytes_b;
                    r["overlap_bytes"] = p.overlap_bytes;
                    out.append(std::move(r));
                }
                return out;
            },
            "Tid pairs whose arena byte ranges overlap within the same coloring bucket.\n"
            "Under correct compilation this is empty (modulo intentional `alias_of`).")
        .def(
            "get_debug_shape_fallbacks",
            [](MultiGPUPyTrainer* trainer) {
                auto fallbacks = trainer->get_debug_shape_fallbacks();
                nb::list out;
                for (const auto& f : fallbacks) {
                    nb::dict r;
                    r["graph"] = dsl::debug_graph_kind_name(f.graph);
                    r["op_id"] = f.op_id;
                    r["op_type"] = f.op_type;
                    r["output_index"] = f.output_index;
                    r["output"] = f.output;
                    r["consumed"] = f.consumed;
                    out.append(std::move(r));
                }
                return out;
            },
            "Mapped-slot outputs of the forward + backward graphs that have no shape rule and took\n"
            "the {B,T,C} default. Each entry is a dict {graph, op_id, op_type, output_index, output,\n"
            "consumed}; the compile fails on a consumed one or a named backward output unless\n"
            "SUROGATE_ALLOW_SHAPE_FALLBACK=1.")
        .def(
            "get_debug_tensor_resolution",
            [](MultiGPUPyTrainer* trainer, const std::string& name, int tid, bool is_backward) {
                auto res = trainer->get_debug_tensor_resolution(name, tid, is_backward);
                nb::dict r;
                r["found"] = res.found;
                r["graph"] = dsl::debug_graph_kind_name(res.graph);
                r["description"] = res.description;
                r["first_write_op"] = res.first_write_op;
                r["last_use_op"] = res.last_use_op;
                nb::list path;
                for (const auto& p : res.phase_path) {
                    path.append(p);
                }
                r["phase_path"] = path;
                nb::dict entry;
                entry["graph"] = dsl::debug_graph_kind_name(res.entry.graph);
                entry["tid"] = res.entry.tid;
                entry["name"] = res.entry.name;
                entry["kind"] = res.entry.kind;
                entry["region"] = res.entry.region;
                entry["block_layer_idx"] = res.entry.block_layer_idx;
                entry["offset"] = res.entry.offset;
                entry["bytes"] = res.entry.bytes;
                entry["offset_assigned"] = res.entry.offset_assigned;
                entry["retain_through_forward"] = res.entry.retain_through_forward;
                entry["base_param_tid"] = res.entry.base_param_tid;
                entry["base_producer_tid"] = res.entry.base_producer_tid;
                entry["base_grad_tid"] = res.entry.base_grad_tid;
                r["entry"] = entry;
                return r;
            },
            nb::arg("name") = std::string{},
            nb::arg("tid") = -1,
            nb::arg("is_backward") = false,
            "Single-tensor provenance lookup.\n\n"
            "If `name` is non-empty, resolves via the graph's name->tid map; otherwise\n"
            "uses `tid` directly. Returns dict with keys {found, graph, entry,\n"
            "description, first_write_op, last_use_op, phase_path}.")
        .def_static(
            "create_multinode",
            [](int ngpu,
               int node_rank,
               int num_nodes,
               nb::bytes nccl_id,
               PretrainedConfig config,
               RuntimeOptions options,
               int batch_size,
               int seq_len,
               int grad_accum,
               bool memcpy_all_gather,
               bool memcpy_send_recv,
               std::optional<LoRAAdapterConfig> lora_config,
               std::optional<modules::QLoRAConfig> qlora_config) {
                if (nccl_id.size() != 128) {
                    throw std::runtime_error(fmt::format("nccl_id must be exactly 128 bytes, got {}", nccl_id.size()));
                }
                options.ModelType = config.DType;
                return new MultiGPUPyTrainer(ngpu,
                                             node_rank,
                                             num_nodes,
                                             nccl_id.c_str(),
                                             config,
                                             options,
                                             batch_size,
                                             seq_len,
                                             grad_accum,
                                             memcpy_all_gather,
                                             memcpy_send_recv,
                                             lora_config,
                                             qlora_config);
            },
            nb::arg("ngpu"),
            nb::arg("node_rank"),
            nb::arg("num_nodes"),
            nb::arg("nccl_id"),
            nb::arg("config"),
            nb::arg("options"),
            nb::arg("batch_size"),
            nb::arg("seq_len"),
            nb::arg("grad_accum"),
            nb::arg("memcpy_all_gather") = true,
            nb::arg("memcpy_send_recv") = true,
            nb::arg("lora_config") = std::nullopt,
            nb::arg("qlora_config") = std::nullopt,
            "Create a trainer instance for multi-node distributed training.\n\n"
            "Used with Ray for coordinating training across multiple machines.\n"
            "The NCCL ID must be generated on the master node using generate_nccl_id()\n"
            "and shared with all worker nodes before calling this method.\n"
            "The node-master communicator is derived via ncclCommSplit internally.\n\n"
            "Parameters:\n"
            "- ngpu: Number of local GPUs on this node.\n"
            "- node_rank: This node's rank (0 to num_nodes-1).\n"
            "- num_nodes: Total number of nodes in the cluster.\n"
            "- nccl_id: 128-byte NCCL unique ID for the global communicator.\n"
            "- config: Model configuration.\n"
            "- options: Runtime/training options.\n"
            "- batch_size: Per-GPU batch size.\n"
            "- seq_len: Sequence length.\n"
            "- grad_accum: Gradient accumulation steps.\n"
            "- memcpy_all_gather/memcpy_send_recv: Enable memcpy-based collectives.\n"
            "- lora_config: Optional LoRA configuration.\n"
            "- qlora_config: Optional QLoRA configuration.\n\n"
            "Returns: SurogateTrainer");

    nb::class_<DataLoader>(m,
                           "DataLoader",
                           "Streaming token dataset loader.\n\n"
                           "Loads fixed-size chunks from a list of token files and fills preallocated arrays.\n"
                           "Supports distributed sharding via rank/world_size for multi-node training.")
        .def(
            "__init__",
            [](DataLoader* d,
               const std::vector<std::string>& file_list,
               int chunk_size,
               int rank = 0,
               int world_size = 1,
               unsigned long seed = 42) { new (d) DataLoader(file_list, chunk_size, rank, world_size, seed); },
            nb::arg("file_list"),
            nb::arg("chunk_size"),
            nb::arg("rank") = 0,
            nb::arg("world_size") = 1,
            nb::arg("seed") = 42,
            "Create a DataLoader.\n\n"
            "Parameters:\n"
            "- file_list: List of dataset file paths.\n"
            "- chunk_size: Chunk size in tokens.\n"
            "- rank: Global rank of this worker (0 to world_size-1). Default: 0.\n"
            "- world_size: Total number of workers. Default: 1.\n"
            "- seed: RNG seed controlling shuffling/order.\n\n"
            "For distributed training, each worker should use different rank with the same world_size.\n"
            "Data is sharded via strided access: rank i reads chunks i, i+world_size, i+2*world_size, etc.")
        .def(
            "load_batch",
            [](DataLoader* d, TokenArray inputs, TokenArray targets) {
                Tensor inp_t{ETensorDType::INT32,
                             {static_cast<long>(inputs.shape(0)), static_cast<long>(inputs.shape(1))},
                             reinterpret_cast<std::byte*>(inputs.data()),
                             nullptr,
                             2,
                             inputs.device_id()};
                Tensor tgt_t{ETensorDType::INT32,
                             {static_cast<long>(targets.shape(0)), static_cast<long>(targets.shape(1))},
                             reinterpret_cast<std::byte*>(targets.data()),
                             nullptr,
                             2,
                             inputs.device_id()};
                d->load_batch(inp_t, tgt_t);
            },
            nb::arg("inputs").noconvert(),
            nb::arg("targets").noconvert(),
            "Fill `inputs` and `targets` with the next batch.\n\n"
            "Parameters:\n"
            "- inputs: Preallocated int32 array [batch, seq_len].\n"
            "- targets: Preallocated int32 array [batch, seq_len].")
        .def(
            "load_batch",
            [](DataLoader* d, TokenArray inputs, TokenArray targets, TokenArray position_ids) {
                CHECK_SHAPE(position_ids, static_cast<int>(inputs.shape(0)), static_cast<int>(inputs.shape(1)));
                Tensor inp_t{ETensorDType::INT32,
                             {static_cast<long>(inputs.shape(0)), static_cast<long>(inputs.shape(1))},
                             reinterpret_cast<std::byte*>(inputs.data()),
                             nullptr,
                             2,
                             inputs.device_id()};
                Tensor tgt_t{ETensorDType::INT32,
                             {static_cast<long>(targets.shape(0)), static_cast<long>(targets.shape(1))},
                             reinterpret_cast<std::byte*>(targets.data()),
                             nullptr,
                             2,
                             inputs.device_id()};
                Tensor pos_t{ETensorDType::INT32,
                             {static_cast<long>(position_ids.shape(0)), static_cast<long>(position_ids.shape(1))},
                             reinterpret_cast<std::byte*>(position_ids.data()),
                             nullptr,
                             2,
                             position_ids.device_id()};
                d->load_batch(inp_t, tgt_t, &pos_t);
            },
            nb::arg("inputs").noconvert(),
            nb::arg("targets").noconvert(),
            nb::arg("position_ids").noconvert(),
            "Fill `inputs`, `targets`, and `position_ids` with the next batch.\n\n"
            "Parameters:\n"
            "- inputs: Preallocated int32 array [batch, seq_len].\n"
            "- targets: Preallocated int32 array [batch, seq_len].\n"
            "- position_ids: Preallocated int32 array [batch, seq_len].")
        .def(
            "load_batch",
            [](DataLoader* d,
               TokenArray inputs,
               TokenArray targets,
               TokenArray position_ids,
               TokenArray3 kd_ids,
               nb::ndarray<float, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> kd_logprobs) {
                CHECK_SHAPE(position_ids, static_cast<int>(inputs.shape(0)), static_cast<int>(inputs.shape(1)));
                const int k = d->kd_top_k();
                if (k <= 0) {
                    throw std::runtime_error("load_batch: KD arrays passed but enable_kd() was not called");
                }
                CHECK_SHAPE(kd_ids, static_cast<int>(inputs.shape(0)), static_cast<int>(inputs.shape(1)), k);
                CHECK_SHAPE(kd_logprobs, static_cast<int>(inputs.shape(0)), static_cast<int>(inputs.shape(1)), k);
                Tensor inp_t{ETensorDType::INT32,
                             {static_cast<long>(inputs.shape(0)), static_cast<long>(inputs.shape(1))},
                             reinterpret_cast<std::byte*>(inputs.data()),
                             nullptr,
                             2,
                             inputs.device_id()};
                Tensor tgt_t{ETensorDType::INT32,
                             {static_cast<long>(targets.shape(0)), static_cast<long>(targets.shape(1))},
                             reinterpret_cast<std::byte*>(targets.data()),
                             nullptr,
                             2,
                             targets.device_id()};
                Tensor pos_t{ETensorDType::INT32,
                             {static_cast<long>(position_ids.shape(0)), static_cast<long>(position_ids.shape(1))},
                             reinterpret_cast<std::byte*>(position_ids.data()),
                             nullptr,
                             2,
                             position_ids.device_id()};
                Tensor kd_ids_t{ETensorDType::INT32,
                                {static_cast<long>(kd_ids.shape(0)),
                                 static_cast<long>(kd_ids.shape(1)),
                                 static_cast<long>(kd_ids.shape(2))},
                                reinterpret_cast<std::byte*>(kd_ids.data()),
                                nullptr,
                                3,
                                kd_ids.device_id()};
                Tensor kd_lp_t{ETensorDType::FP32,
                               {static_cast<long>(kd_logprobs.shape(0)),
                                static_cast<long>(kd_logprobs.shape(1)),
                                static_cast<long>(kd_logprobs.shape(2))},
                               reinterpret_cast<std::byte*>(kd_logprobs.data()),
                               nullptr,
                               3,
                               kd_logprobs.device_id()};
                d->load_batch(inp_t, tgt_t, &pos_t, &kd_ids_t, &kd_lp_t);
            },
            nb::arg("inputs").noconvert(),
            nb::arg("targets").noconvert(),
            nb::arg("position_ids").noconvert(),
            nb::arg("kd_ids").noconvert(),
            nb::arg("kd_logprobs").noconvert(),
            "Fill token buffers plus the KD teacher top-K arrays with the next batch.\n\n"
            "Requires enable_kd(). Parameters:\n"
            "- inputs/targets/position_ids: Preallocated int32 arrays [batch, seq_len].\n"
            "- kd_ids: Preallocated int32 array [batch, seq_len, top_k].\n"
            "- kd_logprobs: Preallocated float32 array [batch, seq_len, top_k].")
        .def("enable_kd",
             &DataLoader::enable_kd,
             nb::arg("expected_k"),
             "Enable knowledge-distillation sidecar loading. Validates a `<shard>.kd` sidecar for\n"
             "every token file (matching token count and `expected_k`) and raises otherwise.")
        .def_prop_ro("has_kd", &DataLoader::has_kd, "True if KD sidecar loading is enabled.")
        .def("epoch", &DataLoader::epoch, "Return the current epoch number (0-based).")
        .def("file_index", &DataLoader::file_index, "Return the index into the shuffled file list.")
        .def("chunk_index", &DataLoader::chunk_index, "Return the rank-local next chunk index within the current file.")
        .def("progress", &DataLoader::progress, "Return progress within the current epoch (percent).")
        .def("advance_epoch", &DataLoader::advance_epoch, "Advance to the next epoch and reshuffle chunk order.")
        .def("has_next",
             &DataLoader::has_next,
             nb::arg("chunks") = 1,
             "Return True if at least `chunks` more chunks are available in the current epoch.")
        .def("set_state",
             &DataLoader::set_state,
             nb::arg("seed"),
             nb::arg("epoch"),
             nb::arg("file_index"),
             nb::arg("chunk_index"),
             "Set the internal iteration state.\n\n"
             "Parameters:\n- seed: RNG seed.\n- epoch: Epoch number.\n- file_index: Current file index.\n- "
             "chunk_index: Current chunk index within the file.")
        .def_prop_ro("seq_len", &DataLoader::seq_len, "Sequence length produced by this loader.")
        .def_prop_ro("vocab_size", &DataLoader::vocab_size, "Vocabulary size declared by the dataset.")
        .def_prop_ro("num_files", &DataLoader::num_files, "Number of files in `file_list`.")
        .def_prop_ro("num_chunks", &DataLoader::num_chunks, "Total number of chunks across all files.")
        .def_prop_ro("num_tokens", &DataLoader::num_tokens, "Total number of tokens across all files.")
        .def_prop_ro("seed", &DataLoader::seed, "Current RNG seed.");

    m.def("find_latest_checkpoint",
          find_latest_checkpoint,
          "Find the latest checkpoint step in a checkpoint directory.\n\n"
          "Returns: implementation-defined (typically an integer step or optional).");
    m.def("get_all_checkpoints",
          get_all_checkpoints,
          "List all checkpoints in a checkpoint directory.\n\n"
          "Returns: implementation-defined (typically a list of step numbers).");
    m.def("get_checkpoint_path",
          get_checkpoint_path,
          "Build the filesystem path for a given checkpoint.\n\n"
          "Returns: checkpoint path string.");
    m.def("clean_old_checkpoints",
          clean_old_checkpoints,
          "Delete old checkpoints according to the library's retention policy.\n\n"
          "Use with care: this removes files from disk.");
    m.def(
        "get_num_gpus",
        []() {
            int count;
            CUDA_CHECK(cudaGetDeviceCount(&count));
            return count;
        },
        "Return the number of CUDA devices visible to this process.");

    m.def(
        "generate_nccl_id",
        []() -> nb::bytes {
            auto id = NCCLCommunicator::generate_nccl_id();
            return nb::bytes(reinterpret_cast<const char*>(id.data()), 128);
        },
        "Generate a new NCCL unique ID (128 bytes) for multi-node coordination.\n\n"
        "This ID must be shared across all nodes before launching distributed training.\n"
        "Typically, the master node generates the ID and broadcasts it to all workers.");

    nb::enum_<TrainingRunLogger::EVerbosity>(m, "LogVerbosity", "Logger verbosity level.")
        .value("SILENT", TrainingRunLogger::EVerbosity::SILENT, "No output.")
        .value("QUIET", TrainingRunLogger::EVerbosity::QUIET, "Minimal output.")
        .value("DEFAULT", TrainingRunLogger::EVerbosity::DEFAULT, "Default output.")
        .value("VERBOSE", TrainingRunLogger::EVerbosity::VERBOSE, "Verbose output.");

    nb::class_<TrainingRunLogger>(
        m,
        "TrainingRunLogger",
        nb::dynamic_attr(),
        "Training run logger.\n\n"
        "Writes a structured log to `file_name` and optionally forwards messages to a Python callback.")
        .def(
            "__init__",
            [](TrainingRunLogger* t,
               const std::string& file_name,
               nb::object callback_obj,
               TrainingRunLogger::EVerbosity verbosity) {
                new (t) TrainingRunLogger(file_name, 0, verbosity);
                if (!callback_obj.is_none()) {
                    auto cb = nb::cast<nb::callable>(callback_obj);
                    // set as an attribute on the python object to keep all ownership with python
                    nb::setattr(nb::cast(t), "_callback", cb);
                    t->set_callback([t](const std::string_view& msg) {
                        nb::gil_scoped_acquire gil;
                        auto cb = nb::cast<nb::callable>(nb::getattr(nb::cast(t), "_callback"));
                        cb(nb::cast(std::string(msg)));
                    });
                }
            },
            nb::arg("file_name"),
            nb::arg("callback") = nb::none(),
            nb::arg("verbosity") = TrainingRunLogger::EVerbosity::DEFAULT,
            "Create a logger.\n\n"
            "Parameters:\n"
            "- file_name: Output log file path.\n"
            "- callback: Optional Python callable that receives log strings.\n"
            "- verbosity: LogVerbosity level.")
        .def(
            "log_cmd",
            [](TrainingRunLogger* logger, const std::vector<std::string>& args) {
                std::vector<const char*> argv;
                argv.reserve(args.size());
                for (const auto& arg : args) {
                    argv.push_back(arg.c_str());
                }
                logger->log_cmd(args.size(), argv.data());
            },
            nb::arg("args"),
            "Log command line arguments.\n\n"
            "Parameters:\n- args: List of argv-style strings.")
        .def(
            "log_options",
            [](TrainingRunLogger* logger, const nb::dict& options) {
                std::vector<std::pair<std::string_view, std::variant<bool, long, float, std::string>>> cpp_options;
                std::vector<std::string> keys;
                keys.reserve(options.size());
                cpp_options.reserve(options.size());
                for (auto item : options) {
                    nb::object value = nb::cast<nb::object>(item.second);
                    keys.push_back(nb::cast<std::string>(item.first));
                    std::string& key = keys.back();  // ensure key has sufficient lifetime
                    if (nb::isinstance<nb::bool_>(value)) {
                        cpp_options.emplace_back(key, nb::cast<bool>(value));
                    } else if (nb::isinstance<nb::int_>(value)) {
                        cpp_options.emplace_back(key, nb::cast<long>(value));
                    } else if (nb::isinstance<nb::float_>(value)) {
                        cpp_options.emplace_back(key, nb::cast<float>(value));
                    } else if (nb::isinstance<nb::str>(value)) {
                        cpp_options.emplace_back(key, nb::cast<std::string>(value));
                    } else {
                        throw std::runtime_error("Unsupported option type for key: " + key);
                    }
                }
                logger->log_options(cpp_options);
            },
            nb::arg("options"),
            "Log training options.\n\n"
            "Parameters:\n- options: dict[str, (bool|int|float|str)]. Unsupported value types raise.")
        .def("log_dataset",
             &TrainingRunLogger::log_dataset,
             nb::arg("train_loader"),
             nb::arg("eval_loader"),
             "Log dataset information.\n\n"
             "Parameters:\n- train_loader: Training DataLoader.\n- eval_loader: Evaluation DataLoader.")
        .def("log_step",
             nb::overload_cast<int, float, int, int, float, float, float>(&TrainingRunLogger::log_step),
             nb::arg("step"),
             nb::arg("epoch"),
             nb::arg("step_tokens"),
             nb::arg("duration_ms"),
             nb::arg("norm"),
             nb::arg("loss"),
             nb::arg("lr"),
             "Log a training step.\n\n"
             "Parameters:\n"
             "- step: Global step index.\n"
             "- epoch: Current epoch.\n"
             "- step_tokens: Tokens processed in this step.\n"
             "- duration_ms: Step wall time.\n"
             "- norm: Gradient norm.\n"
             "- loss: Training loss.\n"
             "- lr: Learning rate.")
        .def("log_step_kd",
             &TrainingRunLogger::log_step_kd,
             nb::arg("step"),
             nb::arg("epoch"),
             nb::arg("step_tokens"),
             nb::arg("duration_ms"),
             nb::arg("norm"),
             nb::arg("loss"),
             nb::arg("lr"),
             nb::arg("kd_loss"),
             "Log a knowledge-distillation training step (adds kd_loss to the step record).")
        .def("log_step_moe",
             nb::overload_cast<int,
                               float,
                               int,
                               int,
                               float,
                               float,
                               float,
                               float,
                               float,
                               float,
                               float,
                               float,
                               float,
                               float,
                               float,
                               float,
                               float>(&TrainingRunLogger::log_step),
             nb::arg("step"),
             nb::arg("epoch"),
             nb::arg("step_tokens"),
             nb::arg("duration_ms"),
             nb::arg("norm"),
             nb::arg("loss"),
             nb::arg("lr"),
             nb::arg("moe_aux_loss"),
             nb::arg("moe_z_loss"),
             nb::arg("moe_load_imbalance"),
             nb::arg("moe_expert_utilization"),
             nb::arg("moe_active_experts"),
             nb::arg("moe_max_expert_fraction"),
             nb::arg("moe_min_active_expert_fraction"),
             nb::arg("moe_load_cv"),
             nb::arg("moe_router_entropy"),
             nb::arg("moe_router_confidence"),
             "Log a training step with MoE metrics inline.\n\n"
             "Parameters:\n"
             "- step: Global step index.\n"
             "- epoch: Current epoch.\n"
             "- step_tokens: Tokens processed in this step.\n"
             "- duration_ms: Step wall time.\n"
             "- norm: Gradient norm.\n"
             "- loss: Training loss.\n"
             "- lr: Learning rate.\n"
             "- moe_aux_loss: MoE auxiliary load balancing loss.\n"
             "- moe_z_loss: MoE router z-loss.\n"
             "- moe_load_imbalance: MoE load imbalance ratio.\n"
             "- moe_expert_utilization: Fraction of experts receiving tokens.\n"
             "- moe_active_experts: Average active experts per layer.\n"
             "- moe_max_expert_fraction: Fraction of assignments sent to busiest expert.\n"
             "- moe_min_active_expert_fraction: Fraction of assignments sent to least-used active expert.\n"
             "- moe_load_cv: Expert load coefficient of variation.\n"
             "- moe_router_entropy: Average normalized router entropy.\n"
             "- moe_router_confidence: Average max normalized routing probability.")
        .def("set_phase",
             &TrainingRunLogger::set_phase,
             nb::arg("phase"),
             "Set the current training phase label shown in step logs.\n\n"
             "Parameters:\n- phase: Phase name (e.g. 'warmup', 'converging', 'plateau').")
        .def("log_eval",
             &TrainingRunLogger::log_eval,
             nb::arg("step"),
             nb::arg("epoch"),
             nb::arg("eval_tokens"),
             nb::arg("duration_ms"),
             nb::arg("loss"),
             "Log an evaluation step.\n\n"
             "Parameters:\n"
             "- step: Global step index.\n"
             "- epoch: Current epoch.\n"
             "- eval_tokens: Tokens processed.\n"
             "- duration_ms: Eval wall time.\n"
             "- loss: Eval loss.")
        .def("log_moe_stats",
             &TrainingRunLogger::log_moe_stats,
             nb::arg("step"),
             nb::arg("aux_loss"),
             nb::arg("z_loss"),
             nb::arg("expert_utilization"),
             nb::arg("load_imbalance"),
             nb::arg("active_experts"),
             nb::arg("max_expert_fraction"),
             nb::arg("min_active_expert_fraction"),
             nb::arg("load_cv"),
             nb::arg("router_entropy"),
             nb::arg("router_confidence"),
             "Log MoE training statistics.\n\n"
             "Parameters:\n"
             "- step: Global step index.\n"
             "- aux_loss: Load balancing auxiliary loss.\n"
             "- z_loss: Router z-loss.\n"
             "- expert_utilization: Fraction of experts receiving tokens (0-1).\n"
             "- load_imbalance: Ratio of max to mean token counts (1.0 = balanced).\n"
             "- active_experts: Average active experts per layer.\n"
             "- max_expert_fraction: Fraction of assignments sent to busiest expert.\n"
             "- min_active_expert_fraction: Fraction of assignments sent to least-used active expert.\n"
             "- load_cv: Expert load coefficient of variation.\n"
             "- router_entropy: Average normalized router entropy.\n"
             "- router_confidence: Average max normalized routing probability.")
        .def("log_gpu_state",
             &TrainingRunLogger::log_gpu_state,
             nb::arg("step"),
             nb::arg("gpu_id"),
             nb::arg("gpu_util"),
             "Log GPU utilization state.\n\n"
             "Parameters:\n- step: Global step.\n- gpu_id: GPU index.\n- gpu_util: GPUUtilInfo snapshot.")
        .def("log_message",
             &TrainingRunLogger::log_message,
             nb::arg("step"),
             nb::arg("msg"),
             "Log a free-form message.\n\n"
             "Parameters:\n- step: Global step.\n- msg: Message string.")
        .def(
            "log_allocator",
            [](TrainingRunLogger* logger, const nb::dict& stats) {
                std::vector<std::pair<std::string, sSegmentMemory>> cpp_stats;
                std::vector<std::pair<std::string, long>> cpp_stack;
                cpp_stats.reserve(stats.size());
                for (auto item : stats) {
                    std::string key = nb::cast<std::string>(item.first);
                    nb::dict value = nb::cast<nb::dict>(item.second);
                    if (value.contains("stack")) {
                        cpp_stack.emplace_back(key, nb::cast<long>(value["stack"]));
                    } else {
                        long device = nb::cast<long>(value["device"]);
                        long managed = nb::cast<long>(value["managed"]);
                        long pinned = nb::cast<long>(value["pinned"]);
                        long pageable = nb::cast<long>(value["pageable"]);
                        cpp_stats.emplace_back(key, sSegmentMemory{device, managed, pinned, pageable});
                    }
                }
                logger->log_allocator(cpp_stats, cpp_stack);
            },
            nb::arg("stats"),
            "Log memory allocator statistics.\n\n"
            "Parameters:\n"
            "- stats: dict[str, dict]. For segments: keys {device, managed, pinned, pageable}. "
            "For stacks: key {'stack': bytes}.")
        .def(
            "set_expected_time_per_token",
            [](TrainingRunLogger* logger, const MultiGPUPyTrainer* trainer) {
                auto& config = trainer->config();
                auto& options = trainer->options();
                // Use sol_compute_dtype() for accurate SOL estimation:
                // - QLoRA FP4/FP8: dequantizes to BF16, so actual compute is BF16
                // - Non-QLoRA FP8/FP4 recipes: actual compute in FP8/FP4
                const bool is_qlora = trainer->is_qlora();
                ETensorDType lm_head_dtype = config.DType;
                if (!is_qlora && options.TrainingRecipe && options.TrainingRecipe->is_fp8_hybrid() &&
                    std::getenv("SUROGATE_DISABLE_FP8_LMHEAD") == nullptr) {
                    lm_head_dtype = ETensorDType::FP8_E4M3;
                }
                auto ops = get_transformer_ops(
                    config.NumLayers * ((long)config.HiddenSize *
                                        (config.IntermediateSize * 3 + config.HiddenSize * 1 + config.qkv_channels())),
                    options.sol_compute_dtype(is_qlora),
                    (long)config.VocabSize * config.HiddenSize,
                    config.DType,
                    config.NumQueryHeads * config.head_size(),
                    config.NumLayers,
                    trainer->seq_length());
                if (ops.size() > 1) {
                    ops[1].first = lm_head_dtype;
                }
                logger->log_sol_estimate(ops, trainer->world_size());
            },
            nb::arg("trainer"),
            "Log a compute/throughput estimate based on the current model/trainer configuration.\n\n"
            "Parameters:\n- trainer: SurogateTrainer instance to read config/options/shape from.");

    // ---- Native Tokenizer ----
    nb::class_<tokenizer::Tokenizer>(m,
                                     "Tokenizer",
                                     "High-performance BPE tokenizer that loads from HuggingFace tokenizer.json.\n\n"
                                     "Uses tiktoken-speed BPE algorithm with llama.cpp Unicode support.\n"
                                     "Zero external dependencies (no PCRE2, no Rust).")
        .def_static("from_pretrained",
                    &tokenizer::Tokenizer::from_pretrained,
                    nb::arg("model_dir"),
                    "Load tokenizer from a HuggingFace model directory.\n\n"
                    "The directory must contain tokenizer.json. Optionally reads\n"
                    "tokenizer_config.json for BOS/EOS/PAD token metadata.\n\n"
                    "Parameters:\n- model_dir: Path to model directory.")
        .def_static(
            "profile_report",
            [](bool reset) { return tokenizer::tok_profile_report(reset); },
            nb::arg("reset") = false,
            "Return the encode_for_training phase breakdown (render vs pretokenize\n"
            "vs BPE merge) accumulated since load/last reset. Empty string unless\n"
            "SUROGATE_TOK_PROFILE=1 and at least one training encode ran. If reset\n"
            "is True, the counters are zeroed after reading.")
        .def_static(
            "profile_reset", [] { tokenizer::tok_profile_report(true); }, "Zero the encode_for_training profile counters.")
        .def("encode",
             &tokenizer::Tokenizer::encode,
             nb::arg("text"),
             nb::arg("add_special_tokens") = false,
             "Encode text to token IDs.\n\n"
             "Parameters:\n- text: Input text.\n"
             "- add_special_tokens: If True, prepend BOS / append EOS as configured.")
        .def("encode_with_special_tokens",
             &tokenizer::Tokenizer::encode_with_special_tokens,
             nb::arg("text"),
             "Encode text, treating all known special tokens found in the text as special.")
        .def("encode_ordinary",
             &tokenizer::Tokenizer::encode_ordinary,
             nb::arg("text"),
             "Encode text without any special token handling (pure BPE).")
        .def("encode_batch",
             &tokenizer::Tokenizer::encode_batch,
             nb::arg("texts"),
             nb::arg("add_special_tokens") = false,
             "Batch-encode multiple texts in parallel.\n\n"
             "Parameters:\n- texts: List of input texts.\n"
             "- add_special_tokens: If True, prepend BOS / append EOS as configured.")
        .def("decode",
             &tokenizer::Tokenizer::decode,
             nb::arg("ids"),
             nb::arg("strip_leading_space") = true,
             "Decode token IDs back to text.\n\n"
             "Parameters:\n- ids: Token IDs to decode.\n"
             "- strip_leading_space: Undo the word mark the normalizer prepends. Correct for a\n"
             "  whole sequence; a caller decoding one token at a time must pass False.")
        .def("encode_single_token",
             &tokenizer::Tokenizer::encode_single_token,
             nb::arg("token_bytes"),
             "Encode a single known token string to its ID. Raises on unknown token.")
        .def("decode_single_token",
             &tokenizer::Tokenizer::decode_single_token,
             nb::arg("id"),
             "Decode a single token ID to its string. Raises on unknown ID.")
        .def_prop_ro("vocab_size", &tokenizer::Tokenizer::vocab_size, "Total vocabulary size.")
        .def_prop_ro("bos_token_id", &tokenizer::Tokenizer::bos_token_id, "BOS token ID (-1 if unset).")
        .def_prop_ro("eos_token_id", &tokenizer::Tokenizer::eos_token_id, "EOS token ID (-1 if unset).")
        .def_prop_ro("pad_token_id", &tokenizer::Tokenizer::pad_token_id, "PAD token ID (-1 if unset).")
        .def("is_special_token",
             &tokenizer::Tokenizer::is_special_token,
             nb::arg("id"),
             "Check if a token ID is a special token.")
        .def("special_token",
             &tokenizer::Tokenizer::special_token,
             nb::arg("name"),
             "Get special token string by name (e.g. 'eos_token'). Returns '' if not found.")
        .def(
            "apply_chat_template",
            [](const tokenizer::Tokenizer& self, nb::list messages, bool add_generation_prompt) {
                std::vector<tokenizer::ChatMessage> msgs;
                msgs.reserve(nb::len(messages));
                for (auto item : messages) {
                    nb::dict d = nb::cast<nb::dict>(item);
                    msgs.push_back({nb::cast<std::string>(d["role"]), nb::cast<std::string>(d["content"])});
                }
                return self.apply_chat_template(msgs, add_generation_prompt);
            },
            nb::arg("messages"),
            nb::arg("add_generation_prompt") = false,
            "Apply the model's chat template to format messages.\n\n"
            "Parameters:\n"
            "- messages: List of dicts with 'role' and 'content' keys.\n"
            "- add_generation_prompt: If True, append assistant header for generation.\n\n"
            "Returns the formatted string ready for encode().")
        .def(
            "apply_chat_template_and_encode",
            [](const tokenizer::Tokenizer& self, nb::list messages, bool add_generation_prompt) {
                std::vector<tokenizer::ChatMessage> msgs;
                msgs.reserve(nb::len(messages));
                for (auto item : messages) {
                    nb::dict d = nb::cast<nb::dict>(item);
                    msgs.push_back({nb::cast<std::string>(d["role"]), nb::cast<std::string>(d["content"])});
                }
                return self.apply_chat_template_and_encode(msgs, add_generation_prompt);
            },
            nb::arg("messages"),
            nb::arg("add_generation_prompt") = false,
            "Apply chat template and encode in one call.\n\n"
            "Returns token IDs.")
        .def(
            "encode_for_training",
            [](const tokenizer::Tokenizer& self, nb::list messages, const std::string& strategy_str) {
                // Parse strategy
                tokenizer::LossStrategy strategy;
                if (strategy_str == "default")
                    strategy = tokenizer::LossStrategy::DEFAULT;
                else if (strategy_str == "last_round")
                    strategy = tokenizer::LossStrategy::LAST_ROUND;
                else if (strategy_str == "thinking_only")
                    strategy = tokenizer::LossStrategy::THINKING_ONLY;
                else if (strategy_str == "final_only")
                    strategy = tokenizer::LossStrategy::FINAL_ONLY;
                else if (strategy_str == "all")
                    strategy = tokenizer::LossStrategy::ALL;
                else
                    throw std::invalid_argument(
                        "strategy must be 'default', 'last_round', 'thinking_only', 'final_only', or 'all', got: " +
                        strategy_str);

                // Convert messages, skipping entries with null content
                std::vector<tokenizer::ChatMessage> msgs;
                msgs.reserve(nb::len(messages));
                for (auto item : messages) {
                    nb::dict d = nb::cast<nb::dict>(item);
                    auto content_obj = d["content"];
                    if (content_obj.is_none()) continue;
                    msgs.push_back({nb::cast<std::string>(d["role"]), nb::cast<std::string>(content_obj)});
                }

                auto result = self.encode_for_training(msgs, strategy);
                nb::dict out;
                out["input_ids"] = nb::cast(result.input_ids);
                out["labels"] = nb::cast(result.labels);
                return out;
            },
            nb::arg("messages"),
            nb::arg("strategy") = "default",
            "Encode a conversation for training with loss masking.\n\n"
            "Uses incremental chat template rendering to identify assistant response\n"
            "tokens. Returns a dict with 'input_ids' and 'labels' where labels[i]=-100\n"
            "for masked tokens (no loss) and labels[i]=token_id for trainable tokens.\n\n"
            "Parameters:\n"
            "- messages: List of dicts with 'role' and 'content' keys.\n"
            "- strategy: 'default' (train on all assistant turns), 'last_round'\n"
            "            (train only on last assistant turn), 'thinking_only'\n"
            "            (train reasoning through </think>), 'final_only'\n"
            "            (train only after </think>), or 'all' (train on everything).")
        .def(
            "encode_for_training_batch",
            [](const tokenizer::Tokenizer& self, nb::list batch, const std::string& strategy_str) {
                tokenizer::LossStrategy strategy;
                if (strategy_str == "default")
                    strategy = tokenizer::LossStrategy::DEFAULT;
                else if (strategy_str == "last_round")
                    strategy = tokenizer::LossStrategy::LAST_ROUND;
                else if (strategy_str == "thinking_only")
                    strategy = tokenizer::LossStrategy::THINKING_ONLY;
                else if (strategy_str == "final_only")
                    strategy = tokenizer::LossStrategy::FINAL_ONLY;
                else if (strategy_str == "all")
                    strategy = tokenizer::LossStrategy::ALL;
                else
                    throw std::invalid_argument(
                        "strategy must be 'default', 'last_round', 'thinking_only', 'final_only', or 'all', got: " +
                        strategy_str);

                // Convert batch of conversations, skipping entries with null content
                std::vector<std::vector<tokenizer::ChatMessage>> cpp_batch;
                cpp_batch.reserve(nb::len(batch));
                for (auto conv_item : batch) {
                    nb::list conv = nb::cast<nb::list>(conv_item);
                    std::vector<tokenizer::ChatMessage> msgs;
                    msgs.reserve(nb::len(conv));
                    for (auto msg_item : conv) {
                        nb::dict d = nb::cast<nb::dict>(msg_item);
                        auto content_obj = d["content"];
                        if (content_obj.is_none()) continue;
                        msgs.push_back({nb::cast<std::string>(d["role"]), nb::cast<std::string>(content_obj)});
                    }
                    cpp_batch.push_back(std::move(msgs));
                }

                std::vector<tokenizer::TrainingEncoded> results;
                {
                    nb::gil_scoped_release release;
                    results = self.encode_for_training_batch(cpp_batch, strategy);
                }
                nb::list out;
                for (auto& r : results) {
                    nb::dict d;
                    d["input_ids"] = nb::cast(r.input_ids);
                    d["labels"] = nb::cast(r.labels);
                    out.append(d);
                }
                return out;
            },
            nb::arg("batch"),
            nb::arg("strategy") = "default",
            "Batch encode conversations for training (multi-threaded).\n\n"
            "Parameters:\n"
            "- batch: List of conversations, each a list of message dicts.\n"
            "- strategy: 'default', 'last_round', 'thinking_only', 'final_only', or 'all'.")
        .def(
            "encode_for_training_json_batch",
            [](const tokenizer::Tokenizer& self,
               std::vector<std::string> conversations,
               std::optional<std::vector<std::optional<std::vector<std::string>>>> tools,
               const std::string& strategy_str,
               std::optional<bool> enable_thinking,
               std::optional<std::string> reasoning_effort,
               std::optional<bool> preserve_thinking) {
                tokenizer::LossStrategy strategy;
                if (strategy_str == "default")
                    strategy = tokenizer::LossStrategy::DEFAULT;
                else if (strategy_str == "last_round")
                    strategy = tokenizer::LossStrategy::LAST_ROUND;
                else if (strategy_str == "thinking_only")
                    strategy = tokenizer::LossStrategy::THINKING_ONLY;
                else if (strategy_str == "final_only")
                    strategy = tokenizer::LossStrategy::FINAL_ONLY;
                else if (strategy_str == "all")
                    strategy = tokenizer::LossStrategy::ALL;
                else
                    throw std::invalid_argument(
                        "strategy must be 'default', 'last_round', 'thinking_only', 'final_only', or 'all', got: " +
                        strategy_str);
                if (tools && tools->size() != conversations.size()) {
                    throw std::invalid_argument("tools must hold one entry (or None) per conversation");
                }
                std::vector<tokenizer::Tokenizer::TrainingConversation> batch(conversations.size());
                for (std::size_t i = 0; i < conversations.size(); ++i) {
                    batch[i].messages_json = std::move(conversations[i]);
                    if (tools && (*tools)[i]) batch[i].tool_jsons = std::move(*(*tools)[i]);
                }
                const tokenizer::ChatTemplateVariables variables{.enable_thinking = enable_thinking,
                                                                 .reasoning_effort = reasoning_effort,
                                                                 .preserve_thinking = preserve_thinking};
                std::vector<tokenizer::TrainingEncoded> results;
                {
                    nb::gil_scoped_release release;
                    // Mistral tekken v15 (NemoChonk-Nano) ships no template: the serving engine's own renderer.
                    results = tokenizer::is_mistral_v15(self)
                                  ? tokenizer::mistral_encode_for_training_batch(self, batch, strategy, variables)
                                  : self.encode_for_training_json_batch(batch, strategy, variables);
                }
                nb::list out;
                for (auto& r : results) {
                    nb::dict d;
                    d["input_ids"] = nb::cast(r.input_ids);
                    d["labels"] = nb::cast(r.labels);
                    out.append(d);
                }
                return out;
            },
            nb::arg("conversations"),
            nb::arg("tools") = nb::none(),
            nb::arg("strategy") = "default",
            nb::arg("enable_thinking") = nb::none(),
            nb::arg("reasoning_effort") = nb::none(),
            nb::arg("preserve_thinking") = nb::none(),
            "Encode conversations for training, byte-exact with the model's chat template.\n\n"
            "Parameters:\n"
            "- conversations: one JSON string per conversation, a list of message objects with every key the\n"
            "  template reads (role, content, reasoning_content, tool_calls, name, tool_call_id, ...).\n"
            "- tools: per conversation, None or a list of JSON tool schemas.\n"
            "- strategy: 'default', 'last_round', 'thinking_only', 'final_only', or 'all'.\n"
            "- enable_thinking / reasoning_effort / preserve_thinking: template variables; None leaves\n"
            "  the template's own default, as apply_chat_template does.\n\n"
            "A conversation the template cannot split into turns comes back with empty input_ids.");

    m.def("_decode_attention",
          [](nb::ndarray<nb::device::cuda, nb::c_contig> input,
             nb::ndarray<nb::device::cuda, nb::c_contig> output,
             nb::ndarray<nb::device::cuda, nb::c_contig> logsumexp,
             int position,
             int heads,
             int kv_heads,
             int window,
             std::uintptr_t stream_ptr) {
              auto qkv = glm_kernel_tensor(input), out = glm_kernel_tensor(output), lse = glm_kernel_tensor(logsumexp);
              if (qkv.DType != ETensorDType::BF16 || out.DType != ETensorDType::BF16 ||
                  lse.DType != ETensorDType::FP32 || qkv.Rank != 4 || qkv.Sizes[0] != 1 || position < 0 ||
                  position >= qkv.Sizes[1] || qkv.Sizes[2] != heads + 2 * kv_heads || heads <= 0 || kv_heads <= 0)
                  throw std::invalid_argument("Invalid paged attention test dimensions");
              const int D = qkv.Sizes[3], T = qkv.Sizes[1] - position;
              if (out.nelem() != T * heads * D || lse.nelem() != T * heads)
                  throw std::invalid_argument("Invalid paged attention outputs");
              auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
              auto pool = std::make_shared<dsl::DecodePagePool>();
              dsl::PagedDecodeBuffer cache(pool, qkv.DType, 2L * kv_heads * D, qkv.Sizes[1]);
              cache.append(qkv.Data + heads * D * 2L, 0, qkv.Sizes[1], stream, (heads + 2L * kv_heads) * D * 2);
              TensorAllocator allocator;
              auto scratch = allocator.allocate(ETensorDType::FP32,
                                                "decode_test_scratch",
                                                EAllocationType::ON_DEVICE,
                                                {T, heads, static_cast<long>(cache.pages()), D + 2L});
              qkv.Data += position * (heads + 2L * kv_heads) * D * 2;
              qkv.Sizes[1] = T;
              decode_paged_attention(qkv,
                                     out,
                                     lse,
                                     cache.table(),
                                     scratch,
                                     position,
                                     T,
                                     heads,
                                     kv_heads,
                                     D,
                                     window,
                                     0,
                                     stream);
              CUDA_CHECK(cudaStreamSynchronize(stream));
          });

    nb::class_<dsl::GlmDecodeState>(m, "_GlmDecodeState")
        .def(nb::init<>())
        .def_rw("length", &dsl::GlmDecodeState::length)
        .def_rw("capacity", &dsl::GlmDecodeState::capacity)
        .def_prop_ro("bytes", [](const dsl::GlmDecodeState& state) { return state.allocator.total_allocation(); });

    m.def("_rollout_delta_rule",
          [](const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& arrays,
             const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& results,
             nb::ndarray<int, nb::ndim<1>, nb::device::cuda, nb::c_contig> cu,
             std::uintptr_t stream_ptr) {
              if (arrays.size() != 6 || results.size() != 6 || cu.size() < 2)
                  throw std::invalid_argument(
                      "Delta rule fixture expects q,k,v,g,beta,dout and output plus five gradients");
              std::vector<Tensor> in, out;
              for (const auto& a : arrays)
                  in.push_back(glm_kernel_tensor(a));
              for (const auto& a : results)
                  out.push_back(glm_kernel_tensor(a));
              const auto& q = in[0];
              const long B = q.Sizes[0], T = q.Sizes[1], H = q.Sizes[2], K = q.Sizes[3], V = in[2].Sizes[3];
              TensorAllocator allocator;
              auto state = allocator.allocate(ETensorDType::FP32, "delta_fixture_state", {B, H, K, V});
              auto checkpoints =
                  allocator.allocate(ETensorDType::FP32,
                                     "delta_fixture_checkpoints",
                                     {B, (T + DELTA_RULE_CHECKPOINT - 1) / DELTA_RULE_CHECKPOINT, H, K, V});
              const auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
              const float scale = 1.f / std::sqrt(static_cast<float>(K));
              rollout_delta_rule(q,
                                 in[1],
                                 in[2],
                                 in[3],
                                 in[4],
                                 out[0],
                                 state,
                                 checkpoints,
                                 cu.data(),
                                 cu.size() - 1,
                                 scale,
                                 stream);
              rollout_delta_rule_backward(q,
                                          in[1],
                                          in[2],
                                          in[3],
                                          in[4],
                                          in[5],
                                          out[1],
                                          out[2],
                                          out[3],
                                          out[4],
                                          out[5],
                                          checkpoints,
                                          cu.data(),
                                          cu.size() - 1,
                                          scale,
                                          stream);
              CUDA_CHECK(cudaStreamSynchronize(stream));
          });
    nb::class_<GlmDsaKernels>(m, "_DsaKernels")
        .def(nb::init<>())
        .def("load", &GlmDsaKernels::load)
        .def("workspace_bytes", &GlmDsaKernels::workspace_bytes, nb::arg("batch"), nb::arg("length"), nb::arg("offset") = 0)
        .def("run", [](const GlmDsaKernels& kernels, int kind,
                       const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& arrays,
                       const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& results,
                       nb::ndarray<nb::device::cuda, nb::c_contig> workspace, std::uintptr_t stream,
                       dsl::GlmDecodeState* cache) {
            std::vector<Tensor> in, out;
            for (const auto& a : arrays) in.push_back(glm_kernel_tensor(a));
            for (const auto& a : results) out.push_back(glm_kernel_tensor(a));
            auto s = reinterpret_cast<cudaStream_t>(stream);
            if (kind == 0) kernels.indexer(in, out.at(0), glm_kernel_tensor(workspace), s, cache);
            else if (kind == 1) kernels.attention(in.at(0), in.at(1), out.at(0), out.at(1), s, cache);
            else if (kind == 2) kernels.backward(in.at(0), in.at(1), in.at(2), in.at(3), in.at(4), out.at(0), s);
            else throw std::invalid_argument("Invalid DSA operation");
        }, nb::arg("kind"), nb::arg("inputs"), nb::arg("outputs"), nb::arg("workspace"), nb::arg("stream"),
           nb::arg("cache").none() = nullptr);

    // Qwen4 QSA selection and sparse attention over raw device addresses (tensor.data_ptr()), for the kernel tests.
    {
        using P = std::uintptr_t;
        const auto rope = [](P positions, int axes, long axis_stride, int rotary_dim, float theta, int height,
                             int width) {
            Qwen4QsaRope r;
            r.positions = reinterpret_cast<const int*>(positions);
            r.axes = axes;
            r.axis_stride = axis_stride;
            r.rotary_dim = rotary_dim;
            r.theta = theta;
            r.height_pairs = height;
            r.width_pairs = width;
            return r;
        };
        m.def("_qwen4_qsa_fold",
              [rope](P block_keys, P raw_keys, int tokens, P key_gain, float eps, P positions, int axes,
                     long axis_stride, int rotary_dim, float theta, int height, int width, P stream) {
                  qwen4_qsa_fold_blocks(reinterpret_cast<nv_bfloat16*>(block_keys),
                                        reinterpret_cast<const nv_bfloat16*>(raw_keys), tokens,
                                        reinterpret_cast<const float*>(key_gain), eps,
                                        rope(positions, axes, axis_stride, rotary_dim, theta, height, width),
                                        reinterpret_cast<cudaStream_t>(stream));
              });
        m.def("_qwen4_qsa_project", [](P weight, int rows, int k, P x, int tokens, P out, P stream) {
            static cublasLtHandle_t handle = [] {
                cublasLtHandle_t h = nullptr;
                if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasLtCreate failed");
                return h;
            }();
            dsl::qsa::project(handle, reinterpret_cast<const nv_bfloat16*>(weight), rows, k,
                              reinterpret_cast<const void*>(x), tokens, reinterpret_cast<void*>(out),
                              reinterpret_cast<cudaStream_t>(stream));
        });
        m.def("_qwen4_qsa_queries",
              [rope](P queries, P raw_queries, int tokens, int heads, P q_gain, float eps, P positions, int axes,
                     long axis_stride, int rotary_dim, float theta, int height, int width, P stream) {
                  qwen4_qsa_queries(reinterpret_cast<nv_bfloat16*>(queries),
                                    reinterpret_cast<const nv_bfloat16*>(raw_queries), tokens, heads,
                                    reinterpret_cast<const float*>(q_gain), eps,
                                    rope(positions, axes, axis_stride, rotary_dim, theta, height, width),
                                    reinterpret_cast<cudaStream_t>(stream));
              });
        m.def("_qwen4_qsa_select",
              [rope](P queries, bool raw, P q_gain, float eps, P positions, int axes, long axis_stride, int rotary_dim,
                     float theta, int height, int width, P block_keys, int rows, int p0, int kv_len, int heads,
                     int top_k, int block, P selected, P stream) {
                  dsl::qsa::SelectArgs a;
                  a.queries = reinterpret_cast<const nv_bfloat16*>(queries);
                  a.raw_queries = raw;
                  a.q_gain = reinterpret_cast<const float*>(q_gain);
                  a.eps = eps;
                  a.rope = rope(positions, axes, axis_stride, rotary_dim, theta, height, width);
                  a.block_keys = reinterpret_cast<const nv_bfloat16*>(block_keys);
                  a.rows = rows;
                  a.p0 = p0;
                  a.kv_len = kv_len;
                  a.heads = heads;
                  a.top_k = top_k;
                  a.block = block;
                  auto s = reinterpret_cast<cudaStream_t>(stream);
                  void* ws = nullptr;
                  CUDA_CHECK(cudaMallocAsync(&ws, dsl::qsa::select_workspace_bytes(a), s));
                  dsl::qsa::select(a, reinterpret_cast<int*>(selected), static_cast<std::byte*>(ws), s);
                  CUDA_CHECK(cudaFreeAsync(ws, s));
              });
        const auto attention_args = [](P qkv, P k, P v, int kv_stride, P selected, int T, int p0, int kv_len, int Hq,
                                       int Hkv, int Hs, int top_k, int block, float scale) {
            dsl::qsa::AttentionArgs a;
            a.qkv = reinterpret_cast<const void*>(qkv);
            a.k = reinterpret_cast<const void*>(k);
            a.v = reinterpret_cast<const void*>(v);
            a.kv_stride = kv_stride;
            a.selected = reinterpret_cast<const int*>(selected);
            a.T = T;
            a.p0 = p0;
            a.kv_len = kv_len;
            a.Hq = Hq;
            a.Hkv = Hkv;
            a.Hs = Hs;
            a.top_k = top_k;
            a.block = block;
            a.scale = scale;
            return a;
        };
        nb::class_<Qwen4QsaKernels>(m, "_QsaKernels")
            .def(nb::init<>())
            .def("load", &Qwen4QsaKernels::load)
            .def("tile_rows", &Qwen4QsaKernels::tile_rows)
            .def("key_tile", &Qwen4QsaKernels::key_tile)
            .def("forward",
                 [attention_args](const Qwen4QsaKernels& kernels, P qkv, P k, P v, int kv_stride, P selected, int T,
                                  int p0, int kv_len, int Hq, int Hkv, int Hs, int top_k, int block, float scale,
                                  P out, P lse, P stream) {
                     const auto a =
                         attention_args(qkv, k, v, kv_stride, selected, T, p0, kv_len, Hq, Hkv, Hs, top_k, block, scale);
                     auto s = reinterpret_cast<cudaStream_t>(stream);
                     void* ws = nullptr;
                     CUDA_CHECK(cudaMallocAsync(&ws, dsl::qsa::attention_workspace_bytes(kernels, a, false), s));
                     dsl::qsa::attention_forward(kernels, a, reinterpret_cast<void*>(out), reinterpret_cast<void*>(lse),
                                                 static_cast<std::byte*>(ws), s);
                     CUDA_CHECK(cudaFreeAsync(ws, s));
                 })
            .def("backward",
                 [attention_args](const Qwen4QsaKernels& kernels, P qkv, P k, P v, int kv_stride, P selected, int T,
                                  int p0, int kv_len, int Hq, int Hkv, int Hs, int top_k, int block, float scale,
                                  P out, P d_out, P lse, P dqkv, P dk_accum, P dv_accum, P stream) {
                     const auto a =
                         attention_args(qkv, k, v, kv_stride, selected, T, p0, kv_len, Hq, Hkv, Hs, top_k, block, scale);
                     auto s = reinterpret_cast<cudaStream_t>(stream);
                     void* ws = nullptr;
                     CUDA_CHECK(cudaMallocAsync(&ws, dsl::qsa::attention_workspace_bytes(kernels, a, true), s));
                     dsl::qsa::attention_backward(kernels, a, reinterpret_cast<const void*>(out),
                                                  reinterpret_cast<const void*>(d_out),
                                                  reinterpret_cast<const void*>(lse), reinterpret_cast<void*>(dqkv),
                                                  reinterpret_cast<float*>(dk_accum), reinterpret_cast<float*>(dv_accum),
                                                  static_cast<std::byte*>(ws), s);
                     CUDA_CHECK(cudaFreeAsync(ws, s));
                 });
    }

    // NemoChonk-Nano's DSA indexer kernels (kernels/nemochonk_dsa.cu) over raw device addresses, for the op tests
    // (tests/train/test_nemochonk_dsa.py).
    {
        using P = std::uintptr_t;
        using BF = nv_bfloat16;
        const auto bf = [](P p) { return reinterpret_cast<BF*>(p); };
        const auto cs = [](P p) { return reinterpret_cast<cudaStream_t>(p); };
        m.def("_nemochonk_dsa_layernorm", [bf, cs](P out, P x, P w, P b, int D, long T, float eps, P stream) {
            nemochonk_dsa_layernorm(bf(out), bf(x), bf(w), bf(b), D, T, eps, cs(stream));
        });
        m.def("_nemochonk_dsa_head_weights", [bf, cs](P out, P x, P W, int D, long T, P stream) {
            nemochonk_dsa_head_weights(bf(out), bf(x), bf(W), D, T, cs(stream));
        });
        m.def("_nemochonk_dsa_append_keys", [bf, cs](P keys, P raw, P norm, P bias, float eps, long T, P stream) {
            nemochonk_dsa_append_keys(reinterpret_cast<std::uint8_t*>(keys), bf(raw), bf(norm), bf(bias), eps, T,
                                      cs(stream));
        });
        m.def("_nemochonk_dsa_select",
              [bf, cs](P lists, int width, P queries, P weights, P keys, int rows, int p0, int kv_len, P stream) {
                  auto s = cs(stream);
                  const std::size_t bytes = nemochonk_dsa_select_workspace_bytes(rows, kv_len);
                  void* ws = nullptr;
                  CUDA_CHECK(cudaMallocAsync(&ws, bytes, s));
                  nemochonk_dsa_select(reinterpret_cast<int*>(lists), width, bf(queries), bf(weights),
                                       reinterpret_cast<const std::uint8_t*>(keys), rows, p0, kv_len,
                                       static_cast<std::byte*>(ws), bytes, s);
                  CUDA_CHECK(cudaFreeAsync(ws, s));
              });
    }

    // NemoChonk-Nano wide residual and clamped ReLU² kernels (kernels/nemochonk_ops.cu) over raw device addresses
    // (tensor.data_ptr()), BF16 tensors and BF16 logits, for the op tests (tests/dsl/test_nemochonk_ops_reference.py).
    {
        using P = std::uintptr_t;
        using BF = nv_bfloat16;
        const auto bf = [](P p) { return reinterpret_cast<BF*>(p); };
        const auto cs = [](P p) { return reinterpret_cast<cudaStream_t>(p); };
        m.def("_nemochonk_wide_read", [bf, cs](P y, P x, P read_logit, long N, int D, int streams, P stream) {
            nemochonk_wide_read(bf(y), bf(x), bf(read_logit), N, D, streams, cs(stream));
        });
        m.def("_nemochonk_wide_read_backward",
              [bf, cs](P dx, P dy, P read_logit, long N, int D, int streams, P stream) {
                  nemochonk_wide_read_backward(bf(dx), bf(dy), bf(read_logit), N, D, streams, cs(stream));
              });
        m.def("_nemochonk_wide_write",
              [bf, cs](P out, P x, P u, P write_logit, P retention_logit, float max_forget, long N, int D, int streams,
                       P stream) {
                  nemochonk_wide_write(bf(out), bf(x), bf(u), bf(write_logit), bf(retention_logit), max_forget, N, D,
                                       streams, cs(stream));
              });
        m.def("_nemochonk_wide_write_backward",
              [bf, cs](P dx, P du, P dout, P write_logit, P retention_logit, float max_forget, long N, int D,
                       int streams, P stream) {
                  nemochonk_wide_write_backward(bf(dx), bf(du), bf(dout), bf(write_logit), bf(retention_logit),
                                                max_forget, N, D, streams, cs(stream));
              });
        m.def("_nemochonk_clamped_relu2", [bf, cs](P y, P x, long n, float clamp, P stream) {
            nemochonk_clamped_relu2(bf(y), bf(x), n, clamp, cs(stream));
        });
        m.def("_nemochonk_clamped_relu2_backward", [bf, cs](P dx, P x, P dy, long n, float clamp, P stream) {
            nemochonk_clamped_relu2_backward(bf(dx), bf(x), bf(dy), n, clamp, cs(stream));
        });
        // MoE routing kernels at top_k > 8 (NemoChonk routes 10 of 512): FP32 scores / weights, BF16 combine.
        const auto f32 = [](P p) { return reinterpret_cast<float*>(p); };
        const auto i32 = [](P p) { return reinterpret_cast<int*>(p); };
        m.def("_moe_topk_forward_f32",
              [f32, i32, cs](P indices, P weights, P scores, P bias, int tokens, int experts, int top_k, bool normalize,
                             P stream) {
                  moe_topk_forward(i32(indices), f32(weights), f32(scores), bias ? f32(bias) : nullptr, tokens, experts,
                                   top_k, normalize, false, false, false, 0.0f, cs(stream));
              });
        m.def("_moe_topk_backward_f32",
              [f32, i32, cs](P d_probs, P d_weights, P probs, P indices, int tokens, int experts, int top_k,
                             bool normalize, P stream) {
                  moe_topk_backward(f32(d_probs), f32(d_weights), f32(probs), i32(indices), tokens, experts, top_k,
                                    normalize, false, false, cs(stream));
              });
        m.def("_moe_unpermute_and_combine_bf16",
              [bf, f32, i32, cs](P out, P expert_out, P weights, P scatter, int tokens, int total, int hidden, int top_k,
                                 P stream) {
                  moe_unpermute_and_combine(bf(out), bf(expert_out), f32(weights), i32(scatter), tokens, total, hidden,
                                            top_k, cs(stream));
              });
    }

    nb::class_<KimiDeltaRuleKernels>(m, "_KdaKernels")
        .def(nb::init<>())
        .def("load", &KimiDeltaRuleKernels::load)
        .def_static("workspace_bytes", &KimiDeltaRuleKernels::workspace_bytes)
        .def("recurrent", [](const KimiDeltaRuleKernels& kernels,
                             const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& arrays,
                             nb::ndarray<nb::device::cuda, nb::c_contig> output,
                             nb::ndarray<nb::device::cuda, nb::c_contig> state, bool initial, std::uintptr_t stream) {
            std::vector<Tensor> inputs;
            for (const auto& a : arrays) inputs.push_back(glm_kernel_tensor(a));
            kernels.recurrent(inputs, glm_kernel_tensor(output), glm_kernel_tensor(state), initial,
                               reinterpret_cast<cudaStream_t>(stream));
        }, nb::arg("inputs"), nb::arg("output"), nb::arg("state"), nb::arg("initial"), nb::arg("stream"))
        .def("run", [](const KimiDeltaRuleKernels& kernels, bool backward,
                       const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& arrays,
                       const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& results,
                       std::optional<nb::ndarray<std::int32_t, nb::ndim<1>, nb::device::cuda, nb::c_contig>> cu,
                       nb::ndarray<nb::device::cuda, nb::c_contig> workspace,
                       std::uintptr_t stream, bool recurrent_forward) {
            std::vector<Tensor> in, out;
            for (const auto& a : arrays) in.push_back(glm_kernel_tensor(a));
            for (const auto& a : results) out.push_back(glm_kernel_tensor(a));
            if (cu && cu->size() < 2) throw std::runtime_error("KDA cu_seqlens needs at least two entries");
            kernels.run(backward, in, out, cu ? cu->data() : nullptr, cu ? cu->size() - 1 : 0,
                        glm_kernel_tensor(workspace), reinterpret_cast<cudaStream_t>(stream), recurrent_forward);
        }, nb::arg("backward"), nb::arg("inputs"), nb::arg("outputs"),
           nb::arg("cu_seqlens").none(), nb::arg("workspace"), nb::arg("stream"),
           nb::arg("recurrent_forward") = false);

    // Standalone native kernels for numerical forward/backward regression tests.
    m.def(
        "_glm5_kernel",
        [](int kind,
           bool backward,
           const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& arrays,
           const std::vector<nb::ndarray<nb::device::cuda, nb::c_contig>>& results,
           nb::dict kwargs,
           std::uintptr_t stream_ptr,
           std::optional<nb::ndarray<float, nb::device::cuda, nb::c_contig>> checkpoints) {
            std::vector<Tensor> in, out;
            for (const auto& a : arrays)
                in.push_back(glm_kernel_tensor(a));
            for (const auto& a : results)
                out.push_back(glm_kernel_tensor(a));
            Glm5Options opts;
            if (kwargs.contains("streams")) opts.streams = nb::cast<int>(kwargs["streams"]);
            if (kwargs.contains("sinkhorn_iters")) opts.sinkhorn_iters = nb::cast<int>(kwargs["sinkhorn_iters"]);
            if (kwargs.contains("hc_eps")) opts.hc_eps = nb::cast<float>(kwargs["hc_eps"]);
            if (kwargs.contains("norm_eps")) opts.norm_eps = nb::cast<float>(kwargs["norm_eps"]);
            if (kwargs.contains("lower_bound")) opts.lower_bound = nb::cast<float>(kwargs["lower_bound"]);
            if (kwargs.contains("min")) opts.clamp_min = nb::cast<float>(kwargs["min"]);
            if (kwargs.contains("max")) opts.clamp_max = nb::cast<float>(kwargs["max"]);
            if (kwargs.contains("fused_gate_up")) opts.fused_gate_up = nb::cast<bool>(kwargs["fused_gate_up"]);
            auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
            if (kind < 0 || kind > 5) throw std::runtime_error("invalid GLM kernel kind");
            if (backward) {
                if (kind == 3 && !checkpoints) throw std::runtime_error("KDA backward requires checkpoints");
                glm5_backward(static_cast<Glm5Kernel>(kind),
                              in,
                              out,
                              opts,
                              checkpoints ? glm_kernel_tensor(*checkpoints) : Tensor{},
                              stream);
            } else
                glm5_forward(static_cast<Glm5Kernel>(kind), in, out, opts, stream);
        },
        nb::arg("kind"),
        nb::arg("backward"),
        nb::arg("inputs"),
        nb::arg("outputs"),
        nb::arg("options"),
        nb::arg("stream"),
        nb::arg("checkpoints") = nb::none());

    // ----------------------------------------------------------------------
    // mem-efficient attention (Phase 4 attempt 1 port, see
    // design/capture-safe-runtime-plan.md). Exposed as a standalone binding
    // for the bit-compat test against PyTorch's scaled_dot_product_attention.
    // Production integration is via the backend registry (coming next).
    // ----------------------------------------------------------------------
    m.def(
        "mem_eff_attention_forward",
        [](nb::ndarray<nb::device::cuda> q,
           nb::ndarray<nb::device::cuda> k,
           nb::ndarray<nb::device::cuda> v,
           nb::ndarray<nb::device::cuda> out,
           bool causal,
           float softmax_scale,
           int window_size,
           std::optional<nb::ndarray<std::int32_t, nb::device::cuda>> cu_seqlens_q,
           std::optional<nb::ndarray<std::int32_t, nb::device::cuda>> cu_seqlens_k,
           int max_seqlen_q,
           int max_seqlen_k) {
            // Dense: q/k/v shape [B, M, H, Hs]. Packed: [total, H, Hs]
            // plus cu_seqlens. Strides are read from the ndarray so
            // non-contiguous views work.
            const int rank = static_cast<int>(q.ndim());
            if (rank != 3 && rank != 4) {
                throw std::runtime_error("mem_eff_attention_forward: Q must be rank-3 (packed) or rank-4 (dense)");
            }
            const bool is_packed = cu_seqlens_q.has_value();

            surogate::mem_eff::ForwardArgs args;
            args.q_ptr = q.data();
            args.k_ptr = k.data();
            args.v_ptr = v.data();
            args.out_ptr = out.data();
            args.causal = causal;
            args.softmax_scale = softmax_scale;
            args.window_size = window_size;

            if (rank == 4) {
                const int B = static_cast<int>(q.shape(0));
                const int M = static_cast<int>(q.shape(1));
                const int H = static_cast<int>(q.shape(2));
                const int Hs = static_cast<int>(q.shape(3));
                args.num_heads = H;
                args.head_dim_qk = Hs;
                args.head_dim_v = static_cast<int>(v.shape(3));
                args.num_queries = is_packed ? max_seqlen_q : M;
                args.num_keys = is_packed ? max_seqlen_k : static_cast<int>(k.shape(1));
                args.num_batches = is_packed ? (cu_seqlens_q->shape(0) - 1) : B;
                args.q_strideB = static_cast<int64_t>(q.stride(0));
                args.q_strideM = static_cast<int32_t>(q.stride(1));
                args.q_strideH = static_cast<int32_t>(q.stride(2));
                args.k_strideB = static_cast<int64_t>(k.stride(0));
                args.k_strideM = static_cast<int32_t>(k.stride(1));
                args.k_strideH = static_cast<int32_t>(k.stride(2));
                args.v_strideB = static_cast<int64_t>(v.stride(0));
                args.v_strideM = static_cast<int32_t>(v.stride(1));
                args.v_strideH = static_cast<int32_t>(v.stride(2));
                args.o_strideM = static_cast<int32_t>(out.stride(1));
            } else {
                // [total, H, Hs] packed. strideB ignored (varlen path).
                const int H = static_cast<int>(q.shape(1));
                const int Hs = static_cast<int>(q.shape(2));
                args.num_heads = H;
                args.head_dim_qk = Hs;
                args.head_dim_v = static_cast<int>(v.shape(2));
                args.num_queries = max_seqlen_q;
                args.num_keys = max_seqlen_k;
                args.num_batches = is_packed ? (cu_seqlens_q->shape(0) - 1) : 1;
                args.q_strideM = static_cast<int32_t>(q.stride(0));
                args.q_strideH = static_cast<int32_t>(q.stride(1));
                args.k_strideM = static_cast<int32_t>(k.stride(0));
                args.k_strideH = static_cast<int32_t>(k.stride(1));
                args.v_strideM = static_cast<int32_t>(v.stride(0));
                args.v_strideH = static_cast<int32_t>(v.stride(1));
                args.o_strideM = static_cast<int32_t>(out.stride(0));
            }

            if (cu_seqlens_q.has_value()) {
                args.seqstart_q_ptr = static_cast<const int32_t*>(cu_seqlens_q->data());
            }
            if (cu_seqlens_k.has_value()) {
                args.seqstart_k_ptr = static_cast<const int32_t*>(cu_seqlens_k->data());
            }

            args.stream = nullptr;

            // GMEM variant needs FP32 output accumulator:
            // [num_batches, num_queries, num_heads, head_dim_v]
            const size_t accum_elems =
                static_cast<size_t>(args.num_batches) * args.num_queries * args.num_heads * args.head_dim_v;
            float* accum = nullptr;
            if (cudaMalloc(&accum, accum_elems * sizeof(float)) != cudaSuccess) {
                throw std::runtime_error("mem_eff_attention_forward: cudaMalloc for accum buffer failed");
            }
            args.output_accum_ptr = accum;
            try {
                surogate::mem_eff::forward_bf16_sm80(args);
                cudaStreamSynchronize(nullptr);
            } catch (...) {
                cudaFree(accum);
                throw;
            }
            cudaFree(accum);
        },
        nb::arg("q"),
        nb::arg("k"),
        nb::arg("v"),
        nb::arg("out"),
        nb::arg("causal") = true,
        nb::arg("softmax_scale") = 0.0f,
        nb::arg("window_size") = 0,
        nb::arg("cu_seqlens_q") = nb::none(),
        nb::arg("cu_seqlens_k") = nb::none(),
        nb::arg("max_seqlen_q") = 0,
        nb::arg("max_seqlen_k") = 0,
        "Bit-compat hook: invoke the ported mem-efficient attention "
        "forward kernel (cutlass, BF16, SM80 ABI, unbounded head_dim) "
        "on the caller-provided output tensor. For validation against "
        "PyTorch's scaled_dot_product_attention with "
        "SDPBackend.EFFICIENT_ATTENTION forced.");

    // Disable leak warnings during interpreter shutdown - these are false positives
    // caused by Python's non-deterministic cleanup order, not actual memory leaks.
    // See: https://nanobind.readthedocs.io/en/latest/refleaks.html
    nb::set_leak_warnings(false);
}
