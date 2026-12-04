// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// kv_fp4_round_trip: the K/V FP4 round trip of Qwen4 checkpoints, applied to a fused QKV tensor after the
// key norm and RoPE (inputs[0], [B, T, Hq + 2 Hkv, D] or [B, T, (Hq + 2 Hkv) D], BF16). The query heads pass
// unchanged; every block of 16 values of the K and V heads becomes FP4 E2M1 times its E4M3 block scale, the
// arithmetic of the serving engine (kernels/kv_fp4_round_trip.cu). Attention, and the K/V a chunked row
// carries to its later windows, read the rounded values -- as the served model does.
//
// Backward: straight through (d_input = d_output). The rounding is piecewise constant; its derivative is zero
// almost everywhere, so the trainer passes K/V gradients through it as quantisation-aware training does.
//
// SUROGATE_TRAIN_KV_FP4_ROUND_TRIP=0 turns the rounding off at run time (the op then copies), for the
// round-trip-on / -off comparison of the trainer's forward.
#include "runtime/executor/compiled_ops.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/executor/op_registry.h"
#include "utilities/dtype.h"
#include "utilities/utils.h"

namespace dsl {

namespace {

bool round_trip_enabled() {
    const char* v = std::getenv("SUROGATE_TRAIN_KV_FP4_ROUND_TRIP");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

void fwd_kv_fp4_round_trip(CompiledExecutor& exec, const CompiledOp& op, const void* /*hook*/) {
    exec.dispatch_kv_fp4_round_trip(op);
}

// d_qkv = d_out: the existing scale_backward with factor 1 (a copy).
std::vector<Operation> kv_fp4_round_trip_backward(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;
    if (ctx.needs_grad(0)) {
        AttrMap attrs;
        attrs["factor"] = AttrValue{1.0};
        ops.push_back(make_operation("kv_fp4_round_trip_backward_" + std::to_string(ctx.op_counter++),
                                     "scale_backward",
                                     "scale_backward",
                                     {ctx.d_output},
                                     {ctx.d_inputs[0]},
                                     attrs));
    }
    return ops;
}

}  // namespace

void CompiledExecutor::dispatch_kv_fp4_round_trip(const CompiledOp& op) {
    Tensor& qkv_in = resolve_tensor(op.inputs[0]);
    if (qkv_in.DType != ETensorDType::BF16) {
        throw std::runtime_error("kv_fp4_round_trip: qkv must be BF16");
    }
    const std::vector<long> shape(qkv_in.Sizes.begin(), qkv_in.Sizes.begin() + qkv_in.Rank);
    Tensor out = ensure_output_tensor_or_persistent(ensure_output_tensor(op.outputs[0]),
                                                    mRunState,
                                                    mSavedCache,
                                                    op.op_id + "." + op.outputs[0].name + ".kv_fp4",
                                                    qkv_in.DType,
                                                    shape,
                                                    "kv_fp4_round_trip");
    if (qkv_in.Data != out.Data) {
        CUDA_CHECK(cudaMemcpyAsync(out.Data, qkv_in.Data, qkv_in.bytes(), cudaMemcpyDeviceToDevice,
                                   mRunState.MainStream));
    }
    const int Hq = static_cast<int>(mConfig.NumQueryHeads);
    const int Hkv = static_cast<int>(mConfig.NumKeyValHeads);
    const int Hs = derive_head_size(qkv_in, Hq, Hkv, static_cast<int>(mConfig.head_size()));
    const int row_channels = Hs * (Hq + 2 * Hkv);
    if (row_channels <= 0 || static_cast<long>(qkv_in.nelem()) % row_channels != 0) {
        throw std::runtime_error("kv_fp4_round_trip: qkv is not a whole number of [Hq + 2 Hkv, D] rows");
    }
    if (round_trip_enabled()) {
        const long rows = static_cast<long>(qkv_in.nelem()) / row_channels;
        kv_fp4_round_trip(out.get<nv_bfloat16>(), rows, row_channels, Hq * Hs, 2 * Hkv * Hs, mRunState.MainStream);
    }
    store_tensor(op.outputs[0], out);
}

namespace shape_checker {
namespace {
const int _kv_fp4_round_trip_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "kv_fp4_round_trip";
    sig.min_inputs = 1;
    sig.max_inputs = 1;
    sig.min_outputs = 1;
    sig.max_outputs = 1;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap&,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        return validators::check_same_numel(outputs[0], inputs[0], "out", "qkv", "kv_fp4_round_trip");
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();
}  // namespace
}  // namespace shape_checker

}  // namespace dsl

REGISTER_COMPILED_OP_NO_COMM("kv_fp4_round_trip", KvFp4RoundTrip, ::dsl::fwd_kv_fp4_round_trip, nullptr, Elementwise);
REGISTER_AUTODIFF("kv_fp4_round_trip", ::dsl::kv_fp4_round_trip_backward);
