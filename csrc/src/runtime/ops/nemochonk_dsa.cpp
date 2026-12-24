// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// NemoChonk-Nano's DSA in training: the MQA layers attend, as the serving engine does, only to the 2,048 positions
// their frozen indexer selects once a query sees more than 2,048 positions (serve targets/nemochonk/impl/dsa.h).
//
// nemochonk_dsa_select (no gradient; the indexer is frozen and the selection is discrete)
//   inputs : x [B, T, C] (the attention input, after the attention norm), wq [heads * head_dim, C] (wq_b),
//            wk [head_dim, C], weights [heads, C] (weights_proj), q_norm / q_norm_bias [C] (q_input_norm),
//            k_norm / k_norm_bias [head_dim], all BF16
//   outputs: selection [B, T, top_k + 1] INT32, the positions each row attends to, ascending, -1 padded
//   int_params: heads (4), head_dim (128), top_k (2,048); attr eps (the indexer's LayerNorm epsilon)
// The scores, the quantization and the top-k cut are the engine's kernels (kernels/nemochonk_dsa.cu); the projections
// run through cuBLASLt (FP32 accumulation, BF16 out) where the engine runs its batch-invariant GEMM, so a key or query
// may differ from the engine's in a last BF16 bit. The keys of earlier windows of a chunked row are carried in
// ChunkQsaState (one 256-byte cell per position; saved / restored with the other chunk states).
//
// The attention follows the selection through flash_attention's sparse route with int_params = [top_k, 1]
// (ops/qwen4_qsa.cpp): windows whose rows see at most top_k positions run the dense kernels unchanged.
#include "runtime/executor/compiled_ops.h"

#include <cuda_runtime.h>
#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "kernels/kernels.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/buffer_plan.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/executor/op_registry.h"
#include "runtime/ops/qwen4_qsa.h"
#include "utilities/dtype.h"
#include "utilities/utils.h"

namespace dsl {

namespace {

constexpr int kHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kTopK = 2048;
constexpr long kCellBytes = 256;                        // one position's indexer key: 128 e4m3 codes + FP32 scale
constexpr long kCellElems = kCellBytes / 2;             // the same cell counted in BF16 elements (ChunkQsaState)
constexpr long kMaxHistory = 262144;                    // as the QSA route

struct Geometry {
    int heads = 0, head_dim = 0, top_k = 0;
    float eps = 1e-6F;
};

Geometry geometry(const CompiledOp& op) {
    const auto& p = op.attrs.int_params;
    if (p.size() != 3) throw std::runtime_error("nemochonk_dsa_select: int_params must be [heads, head_dim, top_k]");
    Geometry g;
    g.heads = static_cast<int>(p[0]);
    g.head_dim = static_cast<int>(p[1]);
    g.top_k = static_cast<int>(p[2]);
    g.eps = op.attrs.eps;
    if (g.heads != kHeads || g.head_dim != kHeadDim || g.top_k != kTopK) {
        throw std::runtime_error(fmt::format("nemochonk_dsa_select: the kernels cover an indexer of {} heads of {} "
                                             "selecting {} positions, not {} x {} / {}",
                                             kHeads, kHeadDim, kTopK, g.heads, g.head_dim, g.top_k));
    }
    return g;
}

void require_bf16(const Tensor& t, long elems, const char* what) {
    if (t.DType != ETensorDType::BF16 || static_cast<long>(t.nelem()) != elems) {
        throw std::runtime_error(fmt::format("nemochonk_dsa_select: {} must be BF16 with {} elements", what, elems));
    }
}

}  // namespace

void CompiledExecutor::dispatch_nemochonk_dsa_select(const CompiledOp& op) {
    Tensor& x = resolve_tensor(op.inputs[0]);
    Tensor& wq = resolve_tensor(op.inputs[1]);
    Tensor& wk = resolve_tensor(op.inputs[2]);
    Tensor& weights = resolve_tensor(op.inputs[3]);
    Tensor& q_norm = resolve_tensor(op.inputs[4]);
    Tensor& q_norm_bias = resolve_tensor(op.inputs[5]);
    Tensor& k_norm = resolve_tensor(op.inputs[6]);
    Tensor& k_norm_bias = resolve_tensor(op.inputs[7]);
    const Geometry g = geometry(op);
    const long B = mB, T = mT;
    const long C = static_cast<long>(x.nelem()) / (B * T);
    cudaStream_t stream = mRunState.MainStream;
    // The selection [B, T, top_k + 1] (INT32). A custom op's output slot may come without its shape or dtype: then it
    // is a stack temporary (the saves keep what the backward needs), as qsa_select's.
    const int width = g.top_k + 1;
    Tensor selected = ensure_output_tensor(op.outputs[0]);
    if (selected.DType != ETensorDType::INT32 || static_cast<long>(selected.nelem()) != B * T * width) {
        selected = mRunState.temp_alloc(ETensorDType::INT32, {B, T, static_cast<long>(width)}, "dsa_selection");
        mTemps.push_back(selected);
    }
    store_tensor(op.outputs[0], selected);

    const QsaRoute route = qsa_route(g.top_k, 1);
    if (!route.fold) return;  // dense attention: the selection is not read
    if (x.DType != ETensorDType::BF16) throw std::runtime_error("nemochonk_dsa_select: x must be BF16");
    require_bf16(wq, static_cast<long>(g.heads) * g.head_dim * C, "wq [heads * head_dim, C]");
    require_bf16(wk, static_cast<long>(g.head_dim) * C, "wk [head_dim, C]");
    require_bf16(weights, static_cast<long>(g.heads) * C, "weights [heads, C]");
    require_bf16(q_norm, C, "q_norm [C]");
    require_bf16(q_norm_bias, C, "q_norm_bias [C]");
    require_bf16(k_norm, g.head_dim, "k_norm [head_dim]");
    require_bf16(k_norm_bias, g.head_dim, "k_norm_bias [head_dim]");
    if (C % 8 != 0) throw std::runtime_error("nemochonk_dsa_select: the hidden size must be a multiple of 8");
    const bool chunk = sequence_chunk_active();
    const long p0 = route.p0;
    const long kv_len = route.kv_len;

    // This window's keys, into the row's key plane (every position from 0; earlier windows' cells are in place).
    Tensor raw_keys = mRunState.temp_alloc(ETensorDType::BF16, {T, static_cast<long>(g.head_dim)}, "dsa_raw_keys");
    qsa::project(mRunState.CublasLtHandle, wk.get<nv_bfloat16>(), g.head_dim, static_cast<int>(C), x.Data,
                 static_cast<int>(T), raw_keys.Data, stream);
    Tensor local_keys;
    std::uint8_t* keys = nullptr;
    if (chunk) {
        auto& st = chunk_qsa_state(op_layer_idx(op), static_cast<std::size_t>(T) * kCellElems);
        keys = reinterpret_cast<std::uint8_t*>(st.keys);
    } else {
        local_keys = mRunState.temp_alloc(ETensorDType::BYTE, {T * kCellBytes}, "dsa_keys");
        keys = reinterpret_cast<std::uint8_t*>(local_keys.Data);
    }
    nemochonk_dsa_append_keys(keys + p0 * kCellBytes, raw_keys.get<nv_bfloat16>(), k_norm.get<nv_bfloat16>(),
                              k_norm_bias.get<nv_bfloat16>(), g.eps, T, stream);

    if (route.sparse) {
        Tensor normed = mRunState.temp_alloc(ETensorDType::BF16, {T, C}, "dsa_query_input");
        nemochonk_dsa_layernorm(normed.get<nv_bfloat16>(), x.get<nv_bfloat16>(), q_norm.get<nv_bfloat16>(),
                                q_norm_bias.get<nv_bfloat16>(), static_cast<int>(C), T, g.eps, stream);
        Tensor queries =
            mRunState.temp_alloc(ETensorDType::BF16, {T, static_cast<long>(g.heads) * g.head_dim}, "dsa_queries");
        qsa::project(mRunState.CublasLtHandle, wq.get<nv_bfloat16>(), g.heads * g.head_dim, static_cast<int>(C),
                     normed.Data, static_cast<int>(T), queries.Data, stream);
        Tensor head_weights = mRunState.temp_alloc(ETensorDType::BF16, {T, static_cast<long>(g.heads)}, "dsa_weights");
        nemochonk_dsa_head_weights(head_weights.get<nv_bfloat16>(), x.get<nv_bfloat16>(), weights.get<nv_bfloat16>(),
                                   static_cast<int>(C), T, stream);
        const std::size_t ws_bytes =
            nemochonk_dsa_select_workspace_bytes(static_cast<int>(T), static_cast<int>(kv_len));
        Tensor ws = mRunState.temp_alloc(ETensorDType::BYTE, {static_cast<long>(ws_bytes)}, "dsa_select_workspace");
        nemochonk_dsa_select(selected.get<int>(), width, queries.get<nv_bfloat16>(), head_weights.get<nv_bfloat16>(),
                             keys, static_cast<int>(T), static_cast<int>(p0), static_cast<int>(kv_len), ws.Data,
                             ws_bytes, stream);
        mRunState.temp_free(ws);
        mRunState.temp_free(head_weights);
        mRunState.temp_free(queries);
        mRunState.temp_free(normed);
    }
    if (local_keys.Data) mRunState.temp_free(local_keys);
    mRunState.temp_free(raw_keys);
}

namespace {

void fwd_nemochonk_dsa_select(CompiledExecutor& exec, const CompiledOp& op, const void* /*hook*/) {
    exec.dispatch_nemochonk_dsa_select(op);
}

// The selection is discrete and the indexer frozen: nothing to differentiate.
std::vector<Operation> nemochonk_dsa_select_backward(const BackwardRuleContext&) {
    return {};
}

// Stack the forward needs at a window of plan.T rows: raw keys, the key plane (unchunked rows), the LayerNorm'd
// input, queries, head weights, the select workspace over a 262,144-position history (32 MiB of scores at most),
// and the selection when its slot has no shape.
long nemochonk_dsa_select_stack_bound(const CompiledOp& op, const BufferPlan& plan) {
    const auto& p = op.attrs.int_params;
    if (p.size() != 3 || p[0] <= 0 || p[1] <= 0 || p[2] <= 0) return 0;
    const long T = plan.B * plan.T;
    const long heads = p[0], head_dim = p[1], top_k = p[2];
    long bytes = align_stack_bytes(T * head_dim * 2) + align_stack_bytes(T * kCellBytes) +
                 align_stack_bytes(T * plan.C * 2) + align_stack_bytes(T * heads * head_dim * 2) +
                 align_stack_bytes(T * heads * 2);
    bytes += align_stack_bytes(static_cast<long>(
        nemochonk_dsa_select_workspace_bytes(static_cast<int>(T), static_cast<int>(std::max(T, kMaxHistory)))));
    bytes += align_stack_bytes(T * (top_k + 1) * 4);
    return bytes;
}

}  // namespace

namespace shape_checker {
namespace {
const int _nemochonk_dsa_select_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "nemochonk_dsa_select";
    sig.min_inputs = 8;
    sig.max_inputs = 8;
    sig.min_outputs = 1;
    sig.max_outputs = 1;
    sig.validator = [](const std::vector<std::vector<long>>&,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap&,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        if (!outputs[0].empty() && outputs[0].size() != 3) {
            ShapeValidationError err;
            err.message = "nemochonk_dsa_select: the selection must be [B, T, top_k + 1]";
            return std::make_optional(err);
        }
        return std::optional<ShapeValidationError>();
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();
}  // namespace
}  // namespace shape_checker

}  // namespace dsl

REGISTER_COMPILED_OP_NO_COMM("nemochonk_dsa_select", NemochonkDsaSelect, ::dsl::fwd_nemochonk_dsa_select, nullptr,
                             Sequence);
REGISTER_AUTODIFF("nemochonk_dsa_select", ::dsl::nemochonk_dsa_select_backward);
REGISTER_STACK_BOUND("nemochonk_dsa_select", NemochonkDsaSelect, ::dsl::nemochonk_dsa_select_stack_bound);
