// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// qwen4_ple: Qwen4's PLE n-gram layer, the prologue of its PLE layer (layers.1 of Qwen4-35B-A3B), on the 4-stream
// residual. Kernels and arithmetic: kernels/qwen4_ple.cu (the serving engine's ngram_ple, value for value).
//
//   inputs : residual [B, T, streams*hidden] BF16; key_w [streams*hidden, E], value_w [hidden, E] BF16;
//            norm_key / norm_query / norm_conv [streams*hidden] BF16 (zero-centred, as the checkpoint stores them);
//            conv_w [streams*hidden, 1, kernel] BF16
//   outputs: residual' [B, T, streams*hidden] BF16; rows [B, T, heads] INT32 (kept for the backward)
//
// The n-gram table (FP8 E4M3 codes, 128 shards, one scalar scale) and the hash constants are read once per process
// from the checkpoint named by SUROGATE_PLE_MODEL_DIR into one pinned, mapped host buffer (20.5 GB for
// Qwen4-35B-A3B); the kernels gather 16 rows of 128 bytes per token from it. The window's token ids are the
// micro-batch's input ids (DslRunState::Inputs).
//
// Everything in the layer is frozen. The backward recomputes the layer from the saved residual and rows and returns
// d_residual = d_out + the gradient through the gate's query (the only path from the residual into the update).
// Chunked rows (sequence_chunks): the token history and the convolution tail carry forward per chunk, and the tail
// gradient carries backward (ChunkPleState, saved and restored with the other chunk states).
#include "runtime/executor/compiled_ops.h"

#include <cuda_runtime.h>
#include <fmt/format.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/executor/op_registry.h"
#include "utilities/dtype.h"
#include "utilities/safetensors.h"
#include "utilities/utils.h"

namespace dsl {

namespace {

struct PleTable {
    std::uint8_t* host = nullptr;          ///< pinned, mapped, portable
    const std::uint8_t* device = nullptr;  ///< device address of `host`
    std::int64_t row_count = 0;
    int head_dim = 0;
    float multiplier = 0.0F;               ///< bf16(weight_scale), as the engine stores the row multipliers
    Qwen4PleHash hash;
};

std::int64_t read_i64_scalar_bytes(const SafeTensorEntry& e, std::vector<std::int64_t>& out) {
    // Entries of a dtype the trainer has no type for (I64) are read as raw bytes (utilities/safetensors.cpp).
    const std::int64_t bytes = static_cast<std::int64_t>(e.shape().empty() ? 0 : e.shape().back());
    std::vector<std::byte> raw(static_cast<std::size_t>(bytes));
    Tensor host = Tensor::from_pointer(raw.data(), -1, ETensorDType::BYTE, std::vector<long>{static_cast<long>(bytes)});
    e.read_raw(host, 0, bytes, false);
    out.resize(static_cast<std::size_t>(bytes / 8));
    std::memcpy(out.data(), raw.data(), out.size() * 8);
    return static_cast<std::int64_t>(out.size());
}

// Loads the table of `layer` (0-based, the checkpoint's `layers.{layer}.ple`) once per process.
const PleTable& acquire_table(int layer, int heads, int ngram, int head_dim, int parts, int eos) {
    static std::mutex mutex;
    static std::unique_ptr<PleTable> table;
    std::lock_guard<std::mutex> lock(mutex);
    if (table) return *table;
    const char* dir = std::getenv("SUROGATE_PLE_MODEL_DIR");
    if (dir == nullptr || *dir == '\0') {
        throw std::runtime_error("qwen4_ple: SUROGATE_PLE_MODEL_DIR must name the checkpoint holding the n-gram table");
    }
    const std::filesystem::path root(dir);
    const auto index = root / "model.safetensors.index.json";
    SafeTensorsReader reader(std::filesystem::exists(index) ? index.string() : (root / "model.safetensors").string());
    const std::string prefix = fmt::format("model.language_model.layers.{}.ple.ple_embedding.", layer);

    auto t = std::make_unique<PleTable>();
    t->head_dim = head_dim;
    // Hash constants.
    std::vector<std::int64_t> mult, offsets, sizes;
    read_i64_scalar_bytes(reader.find_entry(prefix + "layer_multipliers"), mult);
    read_i64_scalar_bytes(reader.find_entry(prefix + "ngram_heads_offsets"), offsets);
    read_i64_scalar_bytes(reader.find_entry(prefix + "ngram_heads_vocab_sizes"), sizes);
    if (static_cast<int>(mult.size()) < ngram || static_cast<int>(offsets.size()) != heads ||
        static_cast<int>(sizes.size()) != heads || heads > 32) {
        throw std::runtime_error(fmt::format("qwen4_ple: hash constants of {} do not match ngram {} / heads {}",
                                             prefix, ngram, heads));
    }
    for (int i = 0; i < ngram; ++i) t->hash.multipliers[i] = static_cast<std::uint64_t>(mult[i]);
    for (int h = 0; h < heads; ++h) {
        t->hash.head_offsets[h] = static_cast<std::int32_t>(offsets[h]);
        t->hash.head_vocab_sizes[h] = static_cast<std::int32_t>(sizes[h]);
    }
    t->hash.ngram = ngram;
    t->hash.heads = heads;
    t->hash.eos_token = eos;
    // Scale: one FP32 scalar; the engine's rows carry bf16(scale).
    {
        float scale = 0.0F;
        Tensor host = Tensor::from_pointer(reinterpret_cast<std::byte*>(&scale), -1, ETensorDType::FP32,
                                           std::vector<long>{1});
        reader.find_entry(prefix + "ngram_embedding.weight_scale").read_raw(host, 0, 1, false);
        t->multiplier = __bfloat162float(__float2bfloat16_rn(scale));
    }
    // Shards, concatenated in index order.
    std::vector<const SafeTensorEntry*> shards;
    std::int64_t rows = 0;
    for (int i = 0; i < parts; ++i) {
        const auto& e = reader.find_entry(fmt::format("{}ngram_embedding.shard_{}.weight", prefix, i));
        if (e.dtype() != ETensorDType::FP8_E4M3 || e.shape().size() != 2 || e.shape()[1] != head_dim) {
            throw std::runtime_error(fmt::format("qwen4_ple: shard {} is not FP8 [rows, {}]", i, head_dim));
        }
        shards.push_back(&e);
        rows += e.shape()[0];
    }
    std::int64_t needed = 0;
    for (int h = 0; h < heads; ++h) needed = std::max<std::int64_t>(needed, offsets[h] + sizes[h]);
    if (needed > rows) {
        throw std::runtime_error(fmt::format("qwen4_ple: hash reaches row {} of a {}-row table", needed, rows));
    }
    t->row_count = rows;
    const std::size_t bytes = static_cast<std::size_t>(rows) * head_dim;
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&t->host), bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    std::size_t at = 0;
    for (const auto* e : shards) {
        const long n = e->shape()[0] * head_dim;
        Tensor host = Tensor::from_pointer(reinterpret_cast<std::byte*>(t->host + at), -1, ETensorDType::FP8_E4M3,
                                           std::vector<long>{n});
        e->read_raw(host, 0, n, false);
        at += static_cast<std::size_t>(n);
    }
    void* device = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&device, t->host, 0));
    t->device = static_cast<const std::uint8_t*>(device);
    table = std::move(t);
    return *table;
}

struct Geometry {
    int B = 0, T = 0, width = 0, hidden = 0, streams = 0, heads = 0, head_dim = 0, embed = 0;
    int ngram = 0, kernel = 0, dilation = 0, parts = 0, eos = 0, ple_layer = 0;
    float eps = 1e-6F;
};

// int_params (surogate/dsl/blocks/qwen4_exp.py): streams, ngram, heads_per_ngram, embed_dim, conv_kernel,
// table_parts, eos_token, ple_layer.
enum ParamIndex { kStreams, kNgram, kHeadsPerNgram, kEmbedDim, kConvKernel, kTableParts, kEosToken, kPleLayer, kCount };

Geometry geometry(const CompiledOp& op, const Tensor& residual) {
    const auto& p = op.attrs.int_params;
    if (p.size() != kCount) throw std::runtime_error("qwen4_ple: int_params must hold 8 values");
    auto get = [&](ParamIndex i) -> long { return p[static_cast<std::size_t>(i)]; };
    Geometry g;
    if (residual.Rank != 3) throw std::runtime_error("qwen4_ple: residual must be [B, T, streams*hidden]");
    g.B = static_cast<int>(residual.Sizes[0]);
    g.T = static_cast<int>(residual.Sizes[1]);
    g.width = static_cast<int>(residual.Sizes[2]);
    g.streams = static_cast<int>(get(kStreams));
    g.hidden = g.width / g.streams;
    g.ngram = static_cast<int>(get(kNgram));
    g.heads = (g.ngram - 1) * static_cast<int>(get(kHeadsPerNgram));
    g.embed = static_cast<int>(get(kEmbedDim));
    g.head_dim = g.embed / g.heads;
    g.kernel = static_cast<int>(get(kConvKernel));
    g.dilation = g.ngram;  // the n-gram order is the convolution's dilation (vLLM short_conv_dilation, our engine)
    g.parts = static_cast<int>(get(kTableParts));
    g.eos = static_cast<int>(get(kEosToken));
    g.ple_layer = static_cast<int>(get(kPleLayer));
    g.eps = op.attrs.eps;
    if (g.hidden * g.streams != g.width || g.head_dim * g.heads != g.embed) {
        throw std::runtime_error("qwen4_ple: inconsistent geometry");
    }
    return g;
}

void fwd_qwen4_ple(CompiledExecutor& exec, const CompiledOp& op, const void* /*hook*/) { exec.dispatch_qwen4_ple(op); }
void bwd_qwen4_ple(CompiledExecutor& exec, const CompiledOp& op, const void* /*hook*/) {
    exec.dispatch_qwen4_ple_backward(op);
}

// d_residual = qwen4_ple_backward(d_out, residual, rows, params...)
std::vector<Operation> qwen4_ple_backward_rule(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;
    if (!ctx.needs_grad(0)) return ops;
    const auto& f = ctx.fwd_op;
    std::vector<std::string> inputs = {ctx.d_output, saved_ref(f.inputs[0]), saved_ref(f.outputs[1])};
    for (std::size_t i = 1; i < f.inputs.size(); ++i) inputs.push_back(f.inputs[i]);
    ops.push_back(make_operation("qwen4_ple_backward_" + std::to_string(ctx.op_counter++),
                                 "qwen4_ple_backward",
                                 "qwen4_ple_backward",
                                 inputs,
                                 {ctx.d_inputs[0]},
                                 f.attrs));
    return ops;
}

}  // namespace

void CompiledExecutor::dispatch_qwen4_ple(const CompiledOp& op) {
    Tensor& residual = resolve_tensor(op.inputs[0]);
    Tensor& key_w = resolve_tensor(op.inputs[1]);
    Tensor& value_w = resolve_tensor(op.inputs[2]);
    Tensor& norm_key = resolve_tensor(op.inputs[3]);
    Tensor& norm_query = resolve_tensor(op.inputs[4]);
    Tensor& norm_conv = resolve_tensor(op.inputs[5]);
    Tensor& conv_w = resolve_tensor(op.inputs[6]);
    const Geometry g = geometry(op, residual);
    const long N = static_cast<long>(g.B) * g.T;
    if (residual.DType != ETensorDType::BF16 || key_w.DType != ETensorDType::BF16 ||
        value_w.DType != ETensorDType::BF16) {
        throw std::runtime_error("qwen4_ple: residual and projections must be BF16");
    }
    if (mCuSeqlensGpu != nullptr && mNumDocs > 1) {
        throw std::runtime_error("qwen4_ple: packed documents are not supported (the n-gram context would cross them)");
    }
    const Tensor& ids = mRunState.Inputs;
    if (ids.Data == nullptr || static_cast<long>(ids.nelem()) != N) {
        throw std::runtime_error("qwen4_ple: the micro-batch's input ids are not available on this stage");
    }
    const PleTable& table = acquire_table(g.ple_layer, g.heads, g.ngram, g.head_dim, g.parts, g.eos);
    cudaStream_t stream = mRunState.MainStream;

    Tensor out = ensure_output_tensor(op.outputs[0]);
    Tensor rows = ensure_output_tensor(op.outputs[1]);
    if (out.nelem() != residual.nelem()) {
        out = mRunState.temp_alloc(ETensorDType::BF16, {g.B, g.T, g.width}, "qwen4_ple_out");
        mTemps.push_back(out);
    }
    if (rows.nelem() != static_cast<std::size_t>(N) * g.heads || rows.DType != ETensorDType::INT32) {
        rows = mRunState.temp_alloc(ETensorDType::INT32, {g.B, g.T, g.heads}, "qwen4_ple_rows");
        mTemps.push_back(rows);
    }
    const int hist = (g.kernel - 1) * g.dilation;
    const int* history_in = nullptr;
    int* history_out = nullptr;
    const nv_bfloat16* tail_in = nullptr;
    nv_bfloat16* tail_out = nullptr;
    if (sequence_chunk_active()) {
        auto& st = chunk_ple_state(static_cast<long>(g.B) * (g.ngram - 1), static_cast<long>(g.B) * g.width * hist,
                                   op_layer_idx(op));
        const int c = sequence_chunk_idx();
        history_in = st.ids + static_cast<std::size_t>(c) * st.id_elems;
        history_out = st.ids + static_cast<std::size_t>(c + 1) * st.id_elems;
        tail_in = st.tails + static_cast<std::size_t>(c) * st.tail_elems;
        tail_out = st.tails + static_cast<std::size_t>(c + 1) * st.tail_elems;
    }
    qwen4_ple_rows(rows.get<int>(), ids.get<int>(), history_in, history_out, g.B, g.T, table.hash, stream);

    Tensor emb = mRunState.temp_alloc(ETensorDType::BF16, {N, g.embed}, "qwen4_ple_emb");
    Tensor key = mRunState.temp_alloc(ETensorDType::BF16, {N, g.width}, "qwen4_ple_key");
    Tensor value = mRunState.temp_alloc(ETensorDType::BF16, {N, g.hidden}, "qwen4_ple_value");
    Tensor gated = mRunState.temp_alloc(ETensorDType::BF16, {N, g.width}, "qwen4_ple_gated");
    Tensor normalized = mRunState.temp_alloc(ETensorDType::BF16, {N, g.width}, "qwen4_ple_normalized");
    qwen4_ple_gather_fp8(emb.get<nv_bfloat16>(), rows.get<int>(), table.device, table.multiplier, N, g.heads,
                         g.head_dim, stream);
    matmul(key, key_w, emb, std::nullopt, nullptr, nullptr, mRunState.CublasLtHandle, mRunState.CuBlasWorkspace,
           g.width, static_cast<int>(N), g.embed, EMMTranspose::TN, false, stream);
    matmul(value, value_w, emb, std::nullopt, nullptr, nullptr, mRunState.CublasLtHandle, mRunState.CuBlasWorkspace,
           g.hidden, static_cast<int>(N), g.embed, EMMTranspose::TN, false, stream);
    qwen4_ple_gate_forward(gated.get<nv_bfloat16>(), normalized.get<nv_bfloat16>(), nullptr,
                           residual.get<nv_bfloat16>(), key.get<nv_bfloat16>(), value.get<nv_bfloat16>(),
                           norm_key.get<nv_bfloat16>(), norm_query.get<nv_bfloat16>(), norm_conv.get<nv_bfloat16>(),
                           N, g.hidden, g.streams, g.eps, stream);
    qwen4_ple_conv_forward(out.get<nv_bfloat16>(), nullptr, tail_out, residual.get<nv_bfloat16>(),
                           gated.get<nv_bfloat16>(), normalized.get<nv_bfloat16>(), tail_in,
                           conv_w.get<nv_bfloat16>(), g.B, g.T, g.width, g.kernel, g.dilation, stream);
    mRunState.temp_free(normalized);
    mRunState.temp_free(gated);
    mRunState.temp_free(value);
    mRunState.temp_free(key);
    mRunState.temp_free(emb);
    store_tensor(op.outputs[0], out);
    store_tensor(op.outputs[1], rows);
}

void CompiledExecutor::dispatch_qwen4_ple_backward(const CompiledOp& op) {
    Tensor& d_out = resolve_tensor(op.inputs[0]);
    Tensor& residual = resolve_tensor(op.inputs[1]);
    Tensor& rows = resolve_tensor(op.inputs[2]);
    Tensor& key_w = resolve_tensor(op.inputs[3]);
    Tensor& value_w = resolve_tensor(op.inputs[4]);
    Tensor& norm_key = resolve_tensor(op.inputs[5]);
    Tensor& norm_query = resolve_tensor(op.inputs[6]);
    Tensor& norm_conv = resolve_tensor(op.inputs[7]);
    Tensor& conv_w = resolve_tensor(op.inputs[8]);
    const Geometry g = geometry(op, residual);
    const long N = static_cast<long>(g.B) * g.T;
    const PleTable& table = acquire_table(g.ple_layer, g.heads, g.ngram, g.head_dim, g.parts, g.eos);
    cudaStream_t stream = mRunState.MainStream;
    const int hist = (g.kernel - 1) * g.dilation;

    const nv_bfloat16* tail_in = nullptr;
    float* d_tail_carry = nullptr;
    if (sequence_chunk_active()) {
        auto& st = chunk_ple_state(static_cast<long>(g.B) * (g.ngram - 1), static_cast<long>(g.B) * g.width * hist,
                                   op_layer_idx(op));
        tail_in = st.tails + static_cast<std::size_t>(sequence_chunk_idx()) * st.tail_elems;
        d_tail_carry = st.d_tail;
    }

    Tensor d_res = ensure_output_tensor(op.outputs[0]);
    if (d_res.nelem() != residual.nelem() || d_res.DType != ETensorDType::BF16) {
        d_res = mRunState.temp_alloc(ETensorDType::BF16, {g.B, g.T, g.width}, "qwen4_ple_d_residual");
        mTemps.push_back(d_res);
    }
    // Recompute the layer's intermediates.
    Tensor emb = mRunState.temp_alloc(ETensorDType::BF16, {N, g.embed}, "qwen4_ple_emb");
    Tensor key = mRunState.temp_alloc(ETensorDType::BF16, {N, g.width}, "qwen4_ple_key");
    Tensor value = mRunState.temp_alloc(ETensorDType::BF16, {N, g.hidden}, "qwen4_ple_value");
    Tensor gated = mRunState.temp_alloc(ETensorDType::BF16, {N, g.width}, "qwen4_ple_gated");
    Tensor normalized = mRunState.temp_alloc(ETensorDType::BF16, {N, g.width}, "qwen4_ple_normalized");
    Tensor stats = mRunState.temp_alloc(ETensorDType::FP32, {N, 2L * g.streams + 2}, "qwen4_ple_stats");
    Tensor pre = mRunState.temp_alloc(ETensorDType::FP32, {N, g.width}, "qwen4_ple_pre");
    Tensor scratch_out = mRunState.temp_alloc(ETensorDType::BF16, {N, g.width}, "qwen4_ple_scratch");
    qwen4_ple_gather_fp8(emb.get<nv_bfloat16>(), rows.get<int>(), table.device, table.multiplier, N, g.heads,
                         g.head_dim, stream);
    matmul(key, key_w, emb, std::nullopt, nullptr, nullptr, mRunState.CublasLtHandle, mRunState.CuBlasWorkspace,
           g.width, static_cast<int>(N), g.embed, EMMTranspose::TN, false, stream);
    matmul(value, value_w, emb, std::nullopt, nullptr, nullptr, mRunState.CublasLtHandle, mRunState.CuBlasWorkspace,
           g.hidden, static_cast<int>(N), g.embed, EMMTranspose::TN, false, stream);
    qwen4_ple_gate_forward(gated.get<nv_bfloat16>(), normalized.get<nv_bfloat16>(), stats.get<float>(),
                           residual.get<nv_bfloat16>(), key.get<nv_bfloat16>(), value.get<nv_bfloat16>(),
                           norm_key.get<nv_bfloat16>(), norm_query.get<nv_bfloat16>(), norm_conv.get<nv_bfloat16>(),
                           N, g.hidden, g.streams, g.eps, stream);
    qwen4_ple_conv_forward(scratch_out.get<nv_bfloat16>(), pre.get<float>(), nullptr, residual.get<nv_bfloat16>(),
                           gated.get<nv_bfloat16>(), normalized.get<nv_bfloat16>(), tail_in,
                           conv_w.get<nv_bfloat16>(), g.B, g.T, g.width, g.kernel, g.dilation, stream);

    Tensor d_n = mRunState.temp_alloc(ETensorDType::FP32, {N, g.width}, "qwen4_ple_d_n");
    Tensor d_tail_new;
    if (d_tail_carry != nullptr) {
        d_tail_new = mRunState.temp_alloc(ETensorDType::FP32, {g.B, g.width, hist}, "qwen4_ple_d_tail");
    }
    qwen4_ple_backward(d_res.get<nv_bfloat16>(), d_n.get<float>(), d_tail_carry ? d_tail_new.get<float>() : nullptr,
                       d_out.get<nv_bfloat16>(), pre.get<float>(), d_tail_carry, residual.get<nv_bfloat16>(),
                       key.get<nv_bfloat16>(), value.get<nv_bfloat16>(), stats.get<float>(),
                       norm_key.get<nv_bfloat16>(), norm_query.get<nv_bfloat16>(), norm_conv.get<nv_bfloat16>(),
                       conv_w.get<nv_bfloat16>(), g.B, g.T, g.hidden, g.streams, g.kernel, g.dilation, g.eps, stream);
    if (d_tail_carry != nullptr) {
        // Emit the new carry after consuming the old one (same stream).
        CUDA_CHECK(cudaMemcpyAsync(d_tail_carry, d_tail_new.Data, d_tail_new.bytes(), cudaMemcpyDeviceToDevice,
                                   stream));
        mRunState.temp_free(d_tail_new);
    }
    mRunState.temp_free(d_n);
    mRunState.temp_free(scratch_out);
    mRunState.temp_free(pre);
    mRunState.temp_free(stats);
    mRunState.temp_free(normalized);
    mRunState.temp_free(gated);
    mRunState.temp_free(value);
    mRunState.temp_free(key);
    mRunState.temp_free(emb);
    store_tensor(op.outputs[0], d_res);
}

namespace shape_checker {
namespace {
const int _qwen4_ple_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "qwen4_ple";
    sig.min_inputs = 7;
    sig.max_inputs = 7;
    sig.min_outputs = 2;
    sig.max_outputs = 2;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap&,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        return validators::check_same_numel(outputs[0], inputs[0], "out", "residual", "qwen4_ple");
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();
}  // namespace
}  // namespace shape_checker

}  // namespace dsl

REGISTER_COMPILED_OP_NO_COMM("qwen4_ple", Qwen4Ple, ::dsl::fwd_qwen4_ple, nullptr, Sequence);
REGISTER_COMPILED_OP_NO_COMM("qwen4_ple_backward", Qwen4PleBackward, nullptr, ::dsl::bwd_qwen4_ple, Sequence);
REGISTER_AUTODIFF("qwen4_ple", ::dsl::qwen4_ple_backward_rule);
