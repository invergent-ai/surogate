// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// NemoChonk-Nano: the read and the write of its wide residual, and its clamped ReLU². The residual holds S parallel
// streams of width D per token: x [B, T, S*D] (or [N, S*D]), stream s at columns [s*D, (s+1)*D). Kernels:
// kernels/nemochonk_ops.cu, the forward arithmetic of the serving engine's NemoChonk kernels value for value.
//
//   nemochonk_wide_read(x, read_logit; streams)                                   -> y [..., D]
//       y = bf16(sum_s x_s * sigmoid(read_logit_s)), FP32 products and sums rounded one by one, stream order.
//       (The engine fuses an RMSNorm after the read; the graph applies the rmsnorm op to y.)
//   nemochonk_wide_write(x, u, write_logit, retention_logit; streams, max_forget) -> x' [..., S*D]
//       x'_s = bf16(x_s * ret_s + u * wr_s), wr_s = 2 sigmoid(write_logit_s),
//       ret_s = 1 - max_forget * sigmoid(-retention_logit_s).
//   nemochonk_clamped_relu2(x; clamp)                                              -> y (x's shape)
//       y = bf16(r * r), r = max(bf16(clamp * tanh(x / clamp)), 0).
//
// The logits are frozen base parameters (BF16 as the checkpoint stores them, or FP32 holding those values): the
// backward rules return gradients for the activations only -- x of the read, x and u of the write, x of the clamped
// ReLU² -- and none for the logits.
#include "runtime/executor/compiled_ops.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/executor/graph_executor_utils.h"
#include "runtime/executor/op_registry.h"
#include "utilities/dtype.h"

namespace dsl {

namespace {

struct WideRows {
    long N = 0;  ///< token rows
    int D = 0;   ///< stream width
};

std::vector<long> shape_of(const Tensor& t) { return std::vector<long>(t.Sizes.begin(), t.Sizes.begin() + t.Rank); }

void require_bf16(const Tensor& t, const char* op, const char* what) {
    if (t.DType != ETensorDType::BF16) {
        throw std::runtime_error(std::string(op) + ": " + what + " must be BF16");
    }
}

void require_streams(int streams, const char* op) {
    if (streams < 1 || streams > 4) {
        throw std::runtime_error(std::string(op) + ": streams must be 1..4, got " + std::to_string(streams));
    }
}

// Rows and stream width of a tensor whose last dimension is `last_per_stream` streams wide: the residual
// (last = streams * D, last_per_stream = streams) or a stream-wide tensor (last = D, last_per_stream = 1).
WideRows wide_rows(const Tensor& t, int last_per_stream, const char* op, const char* what) {
    if (t.Rank < 2 || t.Rank > 3) {
        throw std::runtime_error(std::string(op) + ": " + what + " must be rank 2 or 3");
    }
    const long last = t.Sizes[t.Rank - 1];
    if (last <= 0 || last % last_per_stream != 0) {
        throw std::runtime_error(std::string(op) + ": the last dimension of " + what + " (" + std::to_string(last) +
                                 ") is not a multiple of " + std::to_string(last_per_stream));
    }
    WideRows r;
    r.N = static_cast<long>(t.nelem()) / last;
    r.D = static_cast<int>(last / last_per_stream);
    return r;
}

void require_logits(const Tensor& logit, int streams, const char* op, const char* what) {
    if (static_cast<long>(logit.nelem()) != streams) {
        throw std::runtime_error(std::string(op) + ": " + what + " must hold " + std::to_string(streams) +
                                 " values, has " + std::to_string(logit.nelem()));
    }
    if (logit.DType != ETensorDType::BF16 && logit.DType != ETensorDType::FP32) {
        throw std::runtime_error(std::string(op) + ": " + what + " must be BF16 or FP32");
    }
}

// The op's output `idx` as a BF16 tensor of `shape`: the compiled buffer when it fits, else a temporary.
Tensor bf16_output(Tensor compiled, const std::vector<long>& shape, DslRunState& run_state,
                   std::vector<Tensor>& temps, const char* name) {
    long n = 1;
    for (long d : shape) n *= d;
    if (compiled.Data == nullptr || static_cast<long>(compiled.nelem()) != n || compiled.DType != ETensorDType::BF16) {
        compiled = run_state.temp_alloc(ETensorDType::BF16, shape, name);
        temps.push_back(compiled);
    }
    return compiled;
}

std::string param_or_saved(const BackwardRuleContext& ctx, const std::string& name) {
    return ctx.is_param(name) ? name : saved_ref(name);
}

// d_x = nemochonk_wide_read_backward(d_y, read_logit). Input 1 (read_logit) gets no gradient.
std::vector<Operation> nemochonk_wide_read_backward_rule(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;
    const auto& f = ctx.fwd_op;
    if (!ctx.needs_grad(0) || f.inputs.size() < 2) return ops;
    ops.push_back(make_operation("nemochonk_wide_read_backward_" + std::to_string(ctx.op_counter++),
                                 "nemochonk_wide_read_backward",
                                 "nemochonk_wide_read_backward",
                                 {ctx.d_output, param_or_saved(ctx, f.inputs[1])},
                                 {ctx.d_inputs[0]},
                                 f.attrs));
    return ops;
}

// d_x, d_u = nemochonk_wide_write_backward(d_x', write_logit, retention_logit). Inputs 2 and 3 (the logits) get no
// gradient; an unwanted d_x or d_u is left out (empty output name).
std::vector<Operation> nemochonk_wide_write_backward_rule(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;
    const auto& f = ctx.fwd_op;
    if (!(ctx.needs_grad(0) || ctx.needs_grad(1)) || f.inputs.size() < 4) return ops;
    ops.push_back(make_operation("nemochonk_wide_write_backward_" + std::to_string(ctx.op_counter++),
                                 "nemochonk_wide_write_backward",
                                 "nemochonk_wide_write_backward",
                                 {ctx.d_output, param_or_saved(ctx, f.inputs[2]), param_or_saved(ctx, f.inputs[3])},
                                 {ctx.needs_grad(0) ? ctx.d_inputs[0] : "", ctx.needs_grad(1) ? ctx.d_inputs[1] : ""},
                                 f.attrs));
    return ops;
}

// d_x = nemochonk_clamped_relu2_backward(d_y, x).
std::vector<Operation> nemochonk_clamped_relu2_backward_rule(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;
    if (!ctx.needs_grad(0)) return ops;
    const auto& f = ctx.fwd_op;
    ops.push_back(make_operation("nemochonk_clamped_relu2_backward_" + std::to_string(ctx.op_counter++),
                                 "nemochonk_clamped_relu2_backward",
                                 "nemochonk_clamped_relu2_backward",
                                 {ctx.d_output, saved_ref(f.inputs[0])},
                                 {ctx.d_inputs[0]},
                                 f.attrs));
    return ops;
}

}  // namespace

void CompiledExecutor::dispatch_nemochonk_wide_read(const CompiledOp& op) {
    constexpr const char* kOp = "nemochonk_wide_read";
    if (op.inputs.size() < 2) throw std::runtime_error("nemochonk_wide_read: expected inputs (x, read_logit)");
    Tensor& x = resolve_tensor(op.inputs[0]);
    Tensor& logit = resolve_tensor(op.inputs[1]);
    const int streams = op.attrs.nemochonk_streams;
    require_streams(streams, kOp);
    require_bf16(x, kOp, "x");
    require_logits(logit, streams, kOp, "read_logit");
    const WideRows r = wide_rows(x, streams, kOp, "x");

    auto shape = shape_of(x);
    shape.back() = r.D;
    Tensor y = bf16_output(ensure_output_tensor(op.outputs[0]), shape, mRunState, mTemps, "nemochonk_wide_read_out");
    if (logit.DType == ETensorDType::BF16) {
        nemochonk_wide_read(y.get<nv_bfloat16>(), x.get<nv_bfloat16>(), logit.get<nv_bfloat16>(), r.N, r.D, streams,
                            mRunState.MainStream);
    } else {
        nemochonk_wide_read(y.get<nv_bfloat16>(), x.get<nv_bfloat16>(), logit.get<float>(), r.N, r.D, streams,
                            mRunState.MainStream);
    }
    store_tensor(op.outputs[0], y);
}

void CompiledExecutor::dispatch_nemochonk_wide_read_backward(const CompiledOp& op) {
    constexpr const char* kOp = "nemochonk_wide_read_backward";
    if (op.inputs.size() < 2) throw std::runtime_error("nemochonk_wide_read_backward: expected inputs (d_y, read_logit)");
    Tensor& dy = resolve_tensor(op.inputs[0]);
    Tensor& logit = resolve_tensor(op.inputs[1]);
    const int streams = op.attrs.nemochonk_streams;
    require_streams(streams, kOp);
    require_bf16(dy, kOp, "d_y");
    require_logits(logit, streams, kOp, "read_logit");
    const WideRows r = wide_rows(dy, 1, kOp, "d_y");

    auto shape = shape_of(dy);
    shape.back() = static_cast<long>(r.D) * streams;
    Tensor dx = bf16_output(ensure_output_tensor(op.outputs[0]), shape, mRunState, mTemps, "nemochonk_wide_read_d_x");
    if (logit.DType == ETensorDType::BF16) {
        nemochonk_wide_read_backward(dx.get<nv_bfloat16>(), dy.get<nv_bfloat16>(), logit.get<nv_bfloat16>(), r.N, r.D,
                                     streams, mRunState.MainStream);
    } else {
        nemochonk_wide_read_backward(dx.get<nv_bfloat16>(), dy.get<nv_bfloat16>(), logit.get<float>(), r.N, r.D,
                                     streams, mRunState.MainStream);
    }
    store_tensor(op.outputs[0], dx);
}

void CompiledExecutor::dispatch_nemochonk_wide_write(const CompiledOp& op) {
    constexpr const char* kOp = "nemochonk_wide_write";
    if (op.inputs.size() < 4) {
        throw std::runtime_error("nemochonk_wide_write: expected inputs (x, u, write_logit, retention_logit)");
    }
    Tensor& x = resolve_tensor(op.inputs[0]);
    Tensor& u = resolve_tensor(op.inputs[1]);
    Tensor& wl = resolve_tensor(op.inputs[2]);
    Tensor& rl = resolve_tensor(op.inputs[3]);
    const int streams = op.attrs.nemochonk_streams;
    require_streams(streams, kOp);
    require_bf16(x, kOp, "x");
    require_bf16(u, kOp, "u");
    require_logits(wl, streams, kOp, "write_logit");
    require_logits(rl, streams, kOp, "retention_logit");
    if (wl.DType != rl.DType) throw std::runtime_error("nemochonk_wide_write: the two logits must share a dtype");
    const WideRows r = wide_rows(x, streams, kOp, "x");
    if (static_cast<long>(u.nelem()) != r.N * r.D) {
        throw std::runtime_error("nemochonk_wide_write: u must hold one stream-wide row per row of x");
    }

    Tensor out = bf16_output(ensure_output_tensor(op.outputs[0]), shape_of(x), mRunState, mTemps,
                             "nemochonk_wide_write_out");
    const float max_forget = op.attrs.nemochonk_max_forget;
    if (wl.DType == ETensorDType::BF16) {
        nemochonk_wide_write(out.get<nv_bfloat16>(), x.get<nv_bfloat16>(), u.get<nv_bfloat16>(), wl.get<nv_bfloat16>(),
                             rl.get<nv_bfloat16>(), max_forget, r.N, r.D, streams, mRunState.MainStream);
    } else {
        nemochonk_wide_write(out.get<nv_bfloat16>(), x.get<nv_bfloat16>(), u.get<nv_bfloat16>(), wl.get<float>(),
                             rl.get<float>(), max_forget, r.N, r.D, streams, mRunState.MainStream);
    }
    store_tensor(op.outputs[0], out);
}

void CompiledExecutor::dispatch_nemochonk_wide_write_backward(const CompiledOp& op) {
    constexpr const char* kOp = "nemochonk_wide_write_backward";
    if (op.inputs.size() < 3) {
        throw std::runtime_error(
            "nemochonk_wide_write_backward: expected inputs (d_out, write_logit, retention_logit)");
    }
    Tensor& dout = resolve_tensor(op.inputs[0]);
    Tensor& wl = resolve_tensor(op.inputs[1]);
    Tensor& rl = resolve_tensor(op.inputs[2]);
    const int streams = op.attrs.nemochonk_streams;
    require_streams(streams, kOp);
    require_bf16(dout, kOp, "d_out");
    require_logits(wl, streams, kOp, "write_logit");
    require_logits(rl, streams, kOp, "retention_logit");
    if (wl.DType != rl.DType) throw std::runtime_error("nemochonk_wide_write_backward: the logits must share a dtype");
    const WideRows r = wide_rows(dout, streams, kOp, "d_out");

    const bool want_dx = op.outputs.size() > 0 && !op.outputs[0].name.empty();
    const bool want_du = op.outputs.size() > 1 && !op.outputs[1].name.empty();
    if (!want_dx && !want_du) return;
    Tensor dx, du;
    if (want_dx) {
        dx = bf16_output(ensure_output_tensor(op.outputs[0]), shape_of(dout), mRunState, mTemps,
                         "nemochonk_wide_write_d_x");
    }
    if (want_du) {
        auto shape = shape_of(dout);
        shape.back() = r.D;
        du = bf16_output(ensure_output_tensor(op.outputs[1]), shape, mRunState, mTemps, "nemochonk_wide_write_d_u");
    }
    nv_bfloat16* dx_ptr = want_dx ? dx.get<nv_bfloat16>() : nullptr;
    nv_bfloat16* du_ptr = want_du ? du.get<nv_bfloat16>() : nullptr;
    const float max_forget = op.attrs.nemochonk_max_forget;
    if (wl.DType == ETensorDType::BF16) {
        nemochonk_wide_write_backward(dx_ptr, du_ptr, dout.get<nv_bfloat16>(), wl.get<nv_bfloat16>(),
                                      rl.get<nv_bfloat16>(), max_forget, r.N, r.D, streams, mRunState.MainStream);
    } else {
        nemochonk_wide_write_backward(dx_ptr, du_ptr, dout.get<nv_bfloat16>(), wl.get<float>(), rl.get<float>(),
                                      max_forget, r.N, r.D, streams, mRunState.MainStream);
    }
    if (want_dx) store_tensor(op.outputs[0], dx);
    if (want_du) store_tensor(op.outputs[1], du);
}

void CompiledExecutor::dispatch_nemochonk_clamped_relu2(const CompiledOp& op) {
    Tensor& inp = resolve_tensor(op.inputs[0]);
    require_bf16(inp, "nemochonk_clamped_relu2", "x");

    // Element-wise, as relu2: output shape = input shape. EP-routed MoE intermediates can have dynamic row counts,
    // so the compiled output buffer may be empty or the wrong shape for this step.
    Tensor out;
    auto needs_dynamic = [&](const TensorRef& out_ref, const Tensor& in) -> bool {
        if (out_ref.shape.empty()) return true;
        if (in.Rank <= 0) return false;
        if (static_cast<int>(out_ref.shape.size()) != in.Rank) return true;
        for (int i = 0; i < in.Rank; ++i) {
            if (out_ref.shape[i] != in.Sizes[i]) return true;
        }
        return false;
    };
    if (needs_dynamic(op.outputs[0], inp)) {
        out = mRunState.temp_alloc(inp.DType, shape_of(inp), "nemochonk_clamped_relu2_out");
        mTemps.push_back(out);
    } else {
        out = bf16_output(ensure_output_tensor(op.outputs[0]), shape_of(inp), mRunState, mTemps,
                          "nemochonk_clamped_relu2_out");
    }
    nemochonk_clamped_relu2(out.get<nv_bfloat16>(), inp.get<nv_bfloat16>(), static_cast<long>(inp.nelem()),
                            op.attrs.nemochonk_clamp, mRunState.MainStream);
    store_tensor(op.outputs[0], out);
}

void CompiledExecutor::dispatch_nemochonk_clamped_relu2_backward(const CompiledOp& op) {
    Tensor& d_out = resolve_tensor(op.inputs[0]);
    Tensor& inp = resolve_tensor(op.inputs[1]);
    require_bf16(d_out, "nemochonk_clamped_relu2_backward", "d_y");
    require_bf16(inp, "nemochonk_clamped_relu2_backward", "x");
    if (d_out.nelem() != inp.nelem()) {
        throw std::runtime_error("nemochonk_clamped_relu2_backward: d_y and x differ in size");
    }
    // As relu2_backward: EP changes the token count per step, so the planned buffer may be the wrong size.
    Tensor d_inp = bf16_output(ensure_output_tensor(op.outputs[0]), shape_of(inp), mRunState, mTemps,
                               "nemochonk_clamped_relu2_d_x");
    nemochonk_clamped_relu2_backward(d_inp.get<nv_bfloat16>(), inp.get<nv_bfloat16>(), d_out.get<nv_bfloat16>(),
                                     static_cast<long>(inp.nelem()), op.attrs.nemochonk_clamp, mRunState.MainStream);
    store_tensor(op.outputs[0], d_inp);
}

namespace shape_checker {
namespace {

long streams_attr(const AttrMap& attrs) {
    if (auto* v = find_attr(attrs, "streams")) {
        if (auto s = attr_int(*v)) return *s;
    }
    return 3;
}

std::optional<ShapeValidationError> wide_error(const std::string& message) {
    ShapeValidationError err;
    err.message = message;
    return err;
}

const int _nemochonk_wide_read_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "nemochonk_wide_read";
    sig.min_inputs = 2;
    sig.max_inputs = 2;
    sig.min_outputs = 1;
    sig.max_outputs = 1;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap& attrs,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        const long streams = streams_attr(attrs);
        if (streams < 1 || streams > 4) return wide_error("nemochonk_wide_read: streams must be 1..4");
        const auto& x = inputs[0];
        if (!x.empty() && x.back() % streams != 0) {
            return wide_error("nemochonk_wide_read: the last dimension of x is not a multiple of streams");
        }
        if (!outputs.empty() && !x.empty() && !outputs[0].empty()) {
            long nx = 1, ny = 1;
            for (long d : x) nx *= d;
            for (long d : outputs[0]) ny *= d;
            if (ny * streams != nx) return wide_error("nemochonk_wide_read: y must hold x's elements / streams");
        }
        return std::nullopt;
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();

const int _nemochonk_wide_write_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "nemochonk_wide_write";
    sig.min_inputs = 4;
    sig.max_inputs = 4;
    sig.min_outputs = 1;
    sig.max_outputs = 1;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap& attrs,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        const long streams = streams_attr(attrs);
        if (streams < 1 || streams > 4) return wide_error("nemochonk_wide_write: streams must be 1..4");
        const auto& x = inputs[0];
        const auto& u = inputs[1];
        if (!x.empty() && x.back() % streams != 0) {
            return wide_error("nemochonk_wide_write: the last dimension of x is not a multiple of streams");
        }
        if (!x.empty() && !u.empty()) {
            long nx = 1, nu = 1;
            for (long d : x) nx *= d;
            for (long d : u) nu *= d;
            if (nu * streams != nx) return wide_error("nemochonk_wide_write: u must hold x's elements / streams");
        }
        if (!outputs.empty()) {
            return validators::check_same_numel(outputs[0], x, "out", "x", "nemochonk_wide_write");
        }
        return std::nullopt;
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();

const int _nemochonk_clamped_relu2_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "nemochonk_clamped_relu2";
    sig.min_inputs = 1;
    sig.max_inputs = 1;
    sig.min_outputs = 1;
    sig.max_outputs = 1;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap&,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        if (outputs.empty()) return std::nullopt;
        return validators::check_same_numel(outputs[0], inputs[0], "y", "x", "nemochonk_clamped_relu2");
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();

}  // namespace
}  // namespace shape_checker

}  // namespace dsl

REGISTER_AUTODIFF("nemochonk_wide_read", ::dsl::nemochonk_wide_read_backward_rule);
REGISTER_AUTODIFF("nemochonk_wide_write", ::dsl::nemochonk_wide_write_backward_rule);
REGISTER_AUTODIFF("nemochonk_clamped_relu2", ::dsl::nemochonk_clamped_relu2_backward_rule);
