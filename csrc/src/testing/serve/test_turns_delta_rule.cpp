// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The recurrent delta rule kernel (serve/turns/delta_rule.h) against the chunked form it replaces
// in steps of several calls (chunk_gated_delta_rule, lm.h): random convolution outputs in the
// server's strided layout, decays and betas, calls in shuffled pool slots with random states, one
// of them fresh (and steps where every call or none is fresh). Gated per call: the outputs' rel L2
// error and largest error, the states' rel L2 error; the slots of other calls stay untouched; two
// runs are bit-identical. Then 48 steps of 4 calls, each step through either form in a fixed
// irregular pattern, as a call's state passes between steps of one call and steps of several,
// held to 48 steps of the chunked form. Needs a CUDA GPU; skipped (77) without one.
#include "delta_rule.h"
#include "lm.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using namespace sinfer::turns;

namespace {

constexpr int64_t kSeq = 8, kKeyHeads = 16, kValueHeads = 32, kDim = 128, kChannels = 8192, kSlots = 8;
int failures = 0;

void gate(bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
    if (!ok) ++failures;
}

std::string fmt(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3g", v);
    return b;
}

struct Step {
    at::Tensor conv;   // [B, 8192, 11] bf16: the convolution's outputs, of which the last 8 columns are the step's
    at::Tensor mixed;  // [B, 8, 8192] the server's view of them
    at::Tensor g;      // [B, 8, 32] fp32
    at::Tensor beta;   // [B, 8, 32] bf16
};

Step random_step(int64_t batch, const at::Device& device) {
    Step s;
    s.conv = at::randn({batch, kChannels, 11}, at::TensorOptions().device(device).dtype(at::kBFloat16));
    s.mixed = s.conv.slice(-1, 3).transpose(1, 2);
    const auto floats = at::TensorOptions().device(device).dtype(at::kFloat);
    // Decays from about 0 to -4, as -exp(A) * softplus(.) gives them.
    s.g = at::mul(at::rand({batch, kSeq, kValueHeads}, floats), -4.0);
    s.beta = at::sigmoid(at::randn({batch, kSeq, kValueHeads}, floats)).to(at::kBFloat16);
    return s;
}

// The chunked form, as lm.cpp's gdn runs it: the states of `slots` gathered (fresh rows zero), the
// final states scattered back.
at::Tensor chunked(const Step& s, at::Tensor& state, const at::Tensor& slots, const std::vector<int64_t>& fresh) {
    const int64_t batch = s.mixed.size(0), key = kKeyHeads * kDim;
    const at::Tensor q = s.mixed.slice(-1, 0, key).reshape({batch, kSeq, -1, kDim}).repeat_interleave(2, 2);
    const at::Tensor k = s.mixed.slice(-1, key, 2 * key).reshape({batch, kSeq, -1, kDim}).repeat_interleave(2, 2);
    const at::Tensor v = s.mixed.slice(-1, 2 * key).reshape({batch, kSeq, -1, kDim});
    at::Tensor initial = state.index_select(0, slots);
    for (int64_t r : fresh) initial.select(0, r).zero_();
    auto [out, last] = chunk_gated_delta_rule(q, k, v, s.g, s.beta, initial);
    state.index_copy_(0, slots, last);
    return out;
}

at::Tensor recurrent(const Step& s, at::Tensor& state, const at::Tensor& slots, const std::vector<int64_t>& fresh) {
    const int64_t batch = s.mixed.size(0);
    at::Tensor out = at::empty({batch, kSeq, kValueHeads, kDim}, s.mixed.options());
    const at::Tensor fresh_rows = at::tensor(fresh, at::TensorOptions().dtype(at::kLong)).to(s.mixed.device());
    DeltaRule d;
    d.mixed = s.mixed.data_ptr();
    d.mixed_stride_b = s.mixed.stride(0);
    d.mixed_stride_t = s.mixed.stride(1);
    d.mixed_stride_c = s.mixed.stride(2);
    d.g = s.g.data_ptr<float>();
    d.beta = s.beta.data_ptr();
    d.state = state.data_ptr<float>();
    d.slots = slots.data_ptr<int64_t>();
    d.all_fresh = int64_t(fresh.size()) == batch;
    if (!fresh.empty() && !d.all_fresh) {
        d.fresh_rows = fresh_rows.data_ptr<int64_t>();
        d.fresh = int(fresh.size());
    }
    d.out = out.data_ptr();
    d.batch = int(batch);
    delta_rule(d, at::cuda::getCurrentCUDAStream(s.mixed.device().index()).stream());
    return out;
}

struct Errors {
    double out_rel = 0, out_peak = 0, state_rel = 0, differ = 0;
};

// Per call: the outputs' rel L2 error and largest error relative to the call's largest output, the
// states' rel L2 error; and the share of BF16 outputs that differ at all.
Errors compare(const at::Tensor& got, const at::Tensor& want, const at::Tensor& got_state, const at::Tensor& want_state,
               const at::Tensor& slots) {
    Errors e;
    for (int64_t r = 0; r < got.size(0); ++r) {
        const at::Tensor w = want.select(0, r).to(at::kFloat), d = at::sub(got.select(0, r).to(at::kFloat), w);
        e.out_rel = std::max(e.out_rel, (d.norm() / w.norm()).item<double>());
        e.out_peak = std::max(e.out_peak, (d.abs().max() / w.abs().max()).item<double>());
        const int64_t slot = slots[r].item<int64_t>();
        const at::Tensor ws = want_state.select(0, slot);
        e.state_rel = std::max(e.state_rel, (at::sub(got_state.select(0, slot), ws).norm() / ws.norm()).item<double>());
    }
    e.differ = at::ne(got, want).to(at::kFloat).mean().item<double>();
    return e;
}

}  // namespace

int main() {
    if (!at::hasCUDA()) {
        std::cout << "no CUDA: skipped\n";
        return 77;
    }
    if (!delta_rule_supported()) {
        // Below sm_80 the server uses the chunked form, by design; on a newer GPU it is a build fault.
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
        if (major < 8) {
            std::cout << "the kernel is not built for GPUs below sm_80: skipped\n";
            return 77;
        }
        std::cout << "FAIL the kernel has no image for this GPU's architecture" << std::endl;
        return 1;
    }
    const at::Device device(at::kCUDA, 0);
    at::manual_seed(20261219);
    const auto floats = at::TensorOptions().device(device).dtype(at::kFloat);
    const auto longs = at::TensorOptions().device(device).dtype(at::kLong);

    // One step of 5 calls in slots 3, 0, 7, 5, 1: none fresh, row 2 fresh, every row fresh.
    const at::Tensor slots = at::tensor(std::vector<int64_t>{3, 0, 7, 5, 1}, longs.device(at::kCPU)).to(device);
    for (const std::vector<int64_t>& fresh : {std::vector<int64_t>{}, std::vector<int64_t>{2},
                                              std::vector<int64_t>{0, 1, 2, 3, 4}}) {
        for (const double magnitude : {0.1, 1.0}) {
            const Step s = random_step(5, device);
            const at::Tensor initial = at::mul(at::randn({kSlots, kValueHeads, kDim, kDim}, floats), magnitude);
            at::Tensor want_state = initial.clone(), got_state = initial.clone(), again_state = initial.clone();
            const at::Tensor want = chunked(s, want_state, slots, fresh);
            const at::Tensor got = recurrent(s, got_state, slots, fresh);
            const at::Tensor again = recurrent(s, again_state, slots, fresh);
            const Errors e = compare(got, want, got_state, want_state, slots);
            bool others = true;  // slots 2, 4 and 6 hold no call of the step
            for (int64_t slot : {2, 4, 6}) others = others && at::equal(got_state.select(0, slot), initial.select(0, slot));
            const bool same = at::equal(got, again) && at::equal(got_state, again_state);
            const bool finite = at::isfinite(got).all().item<bool>() && at::isfinite(got_state).all().item<bool>();
            gate(finite && others && same && e.out_rel <= 2e-3 && e.out_peak <= 1e-2 && e.state_rel <= 1e-5,
                 "5 calls, " + std::to_string(fresh.size()) + " fresh, states of scale " + fmt(magnitude) +
                     ": per call, outputs rel L2 at most " + fmt(e.out_rel) + " (gate 2e-3), largest error " +
                     fmt(e.out_peak) + " of the call's largest output (gate 1e-2), states rel L2 " + fmt(e.state_rel) +
                     " (gate 1e-5); " + fmt(100.0 * e.differ) + " % of the BF16 outputs differ; other slots " +
                     (others ? "untouched" : "CHANGED") + ", a second run " + (same ? "bit-identical" : "DIFFERS"));
        }
    }

    // 48 steps of 4 calls in slots 6, 2, 0, 5 (fresh at the first), each step through the kernel or
    // the chunked form in a fixed irregular pattern, against 48 steps of the chunked form.
    {
        const at::Tensor chain_slots = at::tensor(std::vector<int64_t>{6, 2, 0, 5}, longs.device(at::kCPU)).to(device);
        at::Tensor want_state = at::zeros({kSlots, kValueHeads, kDim, kDim}, floats), got_state = want_state.clone();
        Errors worst;
        int kernel_steps = 0, switches = 0;
        bool last_kernel = false;
        for (int step = 0; step < 48; ++step) {
            const Step s = random_step(4, device);
            const std::vector<int64_t> fresh = step == 0 ? std::vector<int64_t>{0, 1, 2, 3} : std::vector<int64_t>{};
            const bool kernel = (step * 7 + step / 5) % 3 != 0;
            kernel_steps += kernel;
            switches += step > 0 && kernel != last_kernel;
            last_kernel = kernel;
            const at::Tensor want = chunked(s, want_state, chain_slots, fresh);
            const at::Tensor got =
                kernel ? recurrent(s, got_state, chain_slots, fresh) : chunked(s, got_state, chain_slots, fresh);
            const Errors e = compare(got, want, got_state, want_state, chain_slots);
            worst.out_rel = std::max(worst.out_rel, e.out_rel);
            worst.out_peak = std::max(worst.out_peak, e.out_peak);
            worst.state_rel = std::max(worst.state_rel, e.state_rel);
        }
        gate(switches >= 16 && worst.out_rel <= 2e-3 && worst.out_peak <= 1e-2 && worst.state_rel <= 1e-4,
             "48 steps of 4 calls, " + std::to_string(kernel_steps) + " through the kernel, " + std::to_string(switches) +
                 " switches between the forms: per step and call, outputs rel L2 at most " + fmt(worst.out_rel) +
                 " (gate 2e-3), largest error " + fmt(worst.out_peak) + " (gate 1e-2), states rel L2 " +
                 fmt(worst.state_rel) + " (gate 1e-4)");
    }
    std::cout << (failures == 0 ? "turns delta rule: ok" : "turns delta rule: FAILED") << std::endl;
    return failures == 0 ? 0 : 1;
}
