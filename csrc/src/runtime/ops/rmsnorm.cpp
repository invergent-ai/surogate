#include "runtime/executor/compiled_ops.h"
#include "runtime/ops/jev_boundary_diagnostic.h"

#include <stdexcept>
#include <vector>

#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/executor/op_registry.h"
#include "kernels/kernels.h"
#include "utilities/dtype.h"

namespace dsl {

// Forward: y = rmsnorm(x, weight)
// Inputs: [0] x, [1] weight
// Outputs: [0] y, [1] rstd
void CompiledExecutor::dispatch_rmsnorm(const CompiledOp& op) {
    Tensor& x = resolve_tensor(op.inputs[0]);
    Tensor& weight = resolve_tensor(op.inputs[1]);

    // Infer shape from input x: y has same shape, rstd covers all rows.
    // C = last dimension (normalization axis).
    // rows = product of all other dimensions.
    // For 2D [rows, C]: total_rows = rows.
    // For 3D [B, T, C]: total_rows = B*T.
    const int C = static_cast<int>(x.Sizes[x.Rank - 1]);
    const int total_rows = static_cast<int>(x.nelem() / C);
    const float eps = op.attrs.eps;

    Tensor y = ensure_output_tensor(op.outputs[0]);
    // rstd must be FP32; allocate temp if the slot is wrong dtype
    Tensor& rstd_ref = ensure_output_tensor(op.outputs[1]);
    Tensor rstd = rstd_ref;
    if (rstd.DType != ETensorDType::FP32 || rstd.nelem() != static_cast<std::size_t>(total_rows)) {
        rstd = mRunState.temp_alloc(ETensorDType::FP32, {total_rows}, "rmsnorm_rstd");
        mTemps.push_back(rstd);
    }

    // The pre-allocated slot may be larger than the input (e.g., V-norm
    // [B*T*Hkv, D] mapped to [B, T, C]).  The kernel only writes total_rows*C
    // elements, so an oversized buffer is safe.  If the buffer is too small
    // (shared-KV Q-norm), allocate a temp.
    if (y.nelem() < x.nelem()) {
        const std::vector<long> x_shape(x.Sizes.begin(), x.Sizes.begin() + x.Rank);
        y = mRunState.temp_alloc(x.DType, x_shape, "rmsnorm_y");
        mTemps.push_back(y);
    }

    y = view_tensor(y, std::vector<long>(x.Sizes.begin(), x.Sizes.begin() + x.Rank));
    std::vector<double> diagnostic_forward_x;
    if (jev_diagnostic::enabled() && jev_diagnostic::layer_from_name(op.inputs[1].name,op.attrs.layer_idx) >= 26) diagnostic_forward_x=jev_diagnostic::read(x,mRunState.MainStream);
    rmsnorm_forward(y, rstd, x, weight, /*abs_max_ptr=*/nullptr, eps, total_rows, 1, C, mRunState.MainStream);
    store_tensor(op.outputs[0], y);
    store_tensor(op.outputs[1], rstd);
    if (!diagnostic_forward_x.empty()) jev_diagnostic::rms_before(x,weight,rstd,nullptr,nullptr,jev_diagnostic::layer_from_name(op.inputs[1].name,op.attrs.layer_idx),op.outputs[1].name,op.inputs[1].name,mRunState.DeviceId,mRunState.MainStream,eps,mInBackwardPass,&diagnostic_forward_x);
}

// Backward: d_x = rmsnorm_backward(d_out, x, weight, rstd)
// Inputs: [0] d_out, [1] saved_x, [2] weight, [3] saved_rstd
// Outputs: [0] d_x, [1] d_weight (may be empty)
void CompiledExecutor::dispatch_rmsnorm_backward(const CompiledOp& op) {
    Tensor& d_out = resolve_tensor(op.inputs[0]);
    Tensor& x = resolve_tensor(op.inputs[1]);

    // Weight may be a forward-only "ones" tensor (V-norm uses ones as weight).
    // If it's not available, recreate it on the fly — it's just a tensor of 1.0s.
    Tensor weight_local{};
    Tensor* weight_ptr = nullptr;
    const std::string& weight_name = op.inputs[2].name;
    if (weight_name.find("ones") != std::string::npos) {
        // Allocate and fill with ones on demand
        const long C_ = static_cast<long>(x.Sizes[x.Rank - 1]);
        weight_local = mRunState.temp_alloc(x.DType, {C_}, "rmsnorm_bwd_ones");
        mTemps.push_back(weight_local);
        fill_constant(weight_local, 1.0f, static_cast<std::size_t>(C_), mRunState.MainStream);
        weight_ptr = &weight_local;
    } else {
        weight_ptr = &resolve_tensor(op.inputs[2]);
    }
    Tensor& weight = *weight_ptr;
    Tensor& rstd = resolve_tensor(op.inputs[3]);

    Tensor d_x = ensure_output_tensor(op.outputs[0]);
    const std::vector<long> x_shape(x.Sizes.begin(), x.Sizes.begin() + x.Rank);
    if (d_x.nelem() < x.nelem() || d_x.DType != x.DType) {
        d_x = mRunState.temp_alloc(x.DType, x_shape, "rmsnorm_dx");
        mTemps.push_back(d_x);
    } else {
        d_x = view_tensor(d_x, x_shape);
    }

    // d_weight accumulation
    Tensor d_weight_buf;
    if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) {
        d_weight_buf = ensure_output_tensor(op.outputs[1]);
    }

    // Gradient slots can flatten heads into the hidden dimension. The
    // normalization width belongs to the weight, not that storage view.
    const int C = static_cast<int>(weight.nelem());
    const int total_rows = static_cast<int>(x.nelem() / C);
    if (x.nelem() % C || d_out.nelem() < x.nelem() || rstd.nelem() < total_rows) {
        throw std::runtime_error("rmsnorm_backward: input, gradient and row statistics dimensions disagree");
    }

    // Reuse the pre-sized global RMSNorm scratch buffer. The kernel requires
    // get_rmsnorm_backward_scratch_size(C, device) bytes; a tiny ad-hoc temp
    // scribbles adjacent memory and corrupts standalone sandwich norms.
    Tensor& scratch = mRunState.scratch().rmsnorm_scratch;
    const std::size_t required_scratch =
        static_cast<std::size_t>(get_rmsnorm_backward_scratch_size(C, mRunState.DeviceProp));
    if (scratch.bytes() < required_scratch) {
        throw std::runtime_error("rmsnorm_backward: scratch buffer too small for C=" + std::to_string(C) + " (have " +
                                 std::to_string(scratch.bytes()) + " bytes, need " + std::to_string(required_scratch) +
                                 ")");
    }

    // A frozen norm weight (LoRA training, NemoChonk's final norm) has no weight-gradient output: skip the dweight
    // reduction and hand the kernel a typed null view (an untyped default tensor fails its dtype dispatch).
    const bool has_dweight = op.outputs.size() > 1 && !op.outputs[1].name.empty();
    if (has_dweight && d_weight_buf.Data == nullptr) {
        throw std::runtime_error("rmsnorm_backward: weight gradient " + op.outputs[1].name + " has no storage");
    }
    if (!has_dweight) {
        d_weight_buf = Tensor::from_pointer(nullptr, mRunState.DeviceId, x.DType, std::vector<long>{C});
    }

    Tensor zero_dresidual = mRunState.temp_alloc(d_out.DType, {total_rows, C}, "rmsnorm_bwd_zero_dres");
    mTemps.push_back(zero_dresidual);
    cudaMemsetAsync(zero_dresidual.Data, 0, zero_dresidual.bytes(), mRunState.MainStream);

    auto diagnostic=jev_diagnostic::rms_before(x,weight,rstd,&d_out,nullptr,jev_diagnostic::layer_from_name(op.inputs[3].name,op.attrs.layer_idx),op.inputs[3].name,weight_name,mRunState.DeviceId,mRunState.MainStream,op.attrs.eps,mInBackwardPass);
    rmsnorm_backward(d_x,
                     d_weight_buf,
                     scratch,
                     zero_dresidual,
                     d_out,
                     x,
                     weight,
                     rstd,
                     /*abs_max_ptr=*/nullptr,
                     total_rows,
                     1,
                     C,
                     mRunState.DeviceProp,
                     mRunState.MainStream,
                     /*skip_weight_grad=*/!has_dweight);
    jev_diagnostic::rms_after(diagnostic,d_x,mRunState.DeviceId,mRunState.MainStream);
    store_tensor(op.outputs[0], d_x);
}

namespace {

// -----------------------------------------------------------------------------
// RMSNorm backward rule
// Forward: y, rstd = rmsnorm(x, weight, eps)
// Backward: dx, dweight = rmsnorm_backward(dy, x, weight, rstd, ...)
// -----------------------------------------------------------------------------
std::vector<Operation> rmsnorm_backward(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;

    const auto& fwd = ctx.fwd_op;

    // Forward inputs: x, weight
    // Forward outputs: y, rstd
    std::string x = fwd.inputs[0];
    std::string weight = fwd.inputs[1];
    std::string rstd = fwd.outputs.size() > 1 ? fwd.outputs[1] : fwd.outputs[0] + "_rstd";

    // Carry forward eps attribute
    AttrMap attrs = copy_attrs(fwd.attrs, {"eps"});

    // Outputs: dx, dweight
    std::vector<std::string> outputs;
    if (ctx.needs_grad(0)) {
        outputs.push_back(ctx.d_inputs[0]);
    } else {
        outputs.push_back("");  // placeholder
    }
    if (ctx.needs_grad(1)) {
        outputs.push_back(ctx.d_inputs[1]);
    }

    ops.push_back(make_operation("rmsnorm_backward_" + std::to_string(ctx.op_counter++),
                                 "rmsnorm_backward",
                                 "rmsnorm_backward",
                                 {ctx.d_output, saved_ref(x), weight, saved_ref(rstd)},
                                 outputs,
                                 attrs));

    return ops;
}

}  // namespace

}  // namespace dsl

REGISTER_AUTODIFF("rmsnorm", ::dsl::rmsnorm_backward);
