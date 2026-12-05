// The NextN draft head's fold (qwen4exp Variant::mtp_fold) against an FP64 reference.
//
// `pre_fc_norm_hidden` is a [streams * hidden] gain over the trunk's wide residual, and the
// references take ONE mean square over all of it (SGLang qwen4_exp_mtp.py
// `_fuse_residual_linear_shared`, vLLM qwen4_exp mtp.py `pre_fc_norm_hidden(...flatten(-2))`),
// not one per stream as the layer mixers do. The inputs give the four streams very different
// RMS (x1, x4, x0.25, x2), so the joint and the per-stream forms are far apart: the fold must
// match the joint reference to BF16 rounding and miss the per-stream one by a wide margin.
// The embedding norm (an FP32 folded gain, as artifacts store it) and the per-stream matmul
// over [e; h_s] are checked on the way.

#include "targets/qwen4exp/impl/variant.h"
#include "core/device.h"
#include "core/engine_context.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;
using V = targets::qwen4exp::detail::Variant;

namespace {

constexpr int kHidden  = 2048;
constexpr int kStreams = 4;
constexpr int kWide    = kHidden * kStreams;
constexpr int kTokens  = 3;
constexpr float kEps   = 1e-6F;

std::vector<float> normal(std::size_t count, std::uint32_t seed, float sigma) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, sigma);
    std::vector<float> out(count);
    for (auto& v : out) { v = dist(rng); }
    return out;
}

double bf16_round(double v) { return bf16_to_f32(f32_to_bf16(static_cast<float>(v))); }

// rmsnorm of `x[begin, begin + width)` by its own mean square, times `gain[gain_offset + i]`,
// rounded to BF16 as the kernel stores it.
void norm_into(const std::vector<float>& x, std::size_t begin, int width, const std::vector<float>& gain,
               std::size_t gain_offset, std::vector<double>& out, std::size_t out_offset) {
    double ms = 0.0;
    for (int i = 0; i < width; ++i) { ms += static_cast<double>(x[begin + i]) * x[begin + i]; }
    const double scale = 1.0 / std::sqrt(ms / width + kEps);
    for (int i = 0; i < width; ++i) {
        out[out_offset + i] = bf16_round(x[begin + i] * scale * gain[gain_offset + i]);
    }
}

// The fold's output [wide, tokens] for a hidden norm taken jointly or per stream.
std::vector<double> reference(const std::vector<float>& embedding, const std::vector<float>& hidden,
                              const std::vector<float>& embedding_gain, const std::vector<float>& hidden_gain,
                              const std::vector<float>& projection, bool joint) {
    std::vector<double> out(static_cast<std::size_t>(kWide) * kTokens, 0.0);
    std::vector<double> e(kHidden), h(kWide);
    for (int t = 0; t < kTokens; ++t) {
        norm_into(embedding, static_cast<std::size_t>(t) * kHidden, kHidden, embedding_gain, 0, e, 0);
        if (joint) {
            norm_into(hidden, static_cast<std::size_t>(t) * kWide, kWide, hidden_gain, 0, h, 0);
        } else {
            for (int s = 0; s < kStreams; ++s) {
                norm_into(hidden, static_cast<std::size_t>(t) * kWide + s * kHidden, kHidden, hidden_gain,
                          static_cast<std::size_t>(s) * kHidden, h, static_cast<std::size_t>(s) * kHidden);
            }
        }
        for (int s = 0; s < kStreams; ++s) {
            for (int r = 0; r < kHidden; ++r) {
                const float* w = projection.data() + static_cast<std::size_t>(r) * 2 * kHidden;
                double sum     = 0.0;
                for (int i = 0; i < kHidden; ++i) { sum += w[i] * e[i]; }
                for (int i = 0; i < kHidden; ++i) { sum += w[kHidden + i] * h[static_cast<std::size_t>(s) * kHidden + i]; }
                out[static_cast<std::size_t>(t) * kWide + static_cast<std::size_t>(s) * kHidden + r] = sum;
            }
        }
    }
    return out;
}

double rel_l2(const std::vector<double>& got, const std::vector<double>& want) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        num += (got[i] - want[i]) * (got[i] - want[i]);
        den += want[i] * want[i];
    }
    return std::sqrt(num / den);
}

} // namespace

int main() {
    if (cuda_unavailable()) { return 77; }
    int failures = 0;
    try {
        // Inputs, BF16-exact so the reference sees what the kernels read.
        std::vector<float> embedding = normal(static_cast<std::size_t>(kHidden) * kTokens, 3, 0.5F);
        std::vector<float> hidden    = normal(static_cast<std::size_t>(kWide) * kTokens, 5, 1.0F);
        const float stream_scale[kStreams] = {1.0F, 4.0F, 0.25F, 2.0F};
        for (int t = 0; t < kTokens; ++t) {
            for (int s = 0; s < kStreams; ++s) {
                for (int i = 0; i < kHidden; ++i) {
                    hidden[static_cast<std::size_t>(t) * kWide + s * kHidden + i] *= stream_scale[s];
                }
            }
        }
        round_to_bf16(embedding);
        round_to_bf16(hidden);
        std::vector<float> embedding_gain = normal(kHidden, 7, 0.1F);
        for (auto& g : embedding_gain) { g += 1.0F; } // folded 1 + w, stored FP32
        std::vector<float> hidden_gain = normal(kWide, 11, 0.1F);
        for (auto& g : hidden_gain) { g += 1.0F; }
        round_to_bf16(hidden_gain); // stored BF16
        std::vector<float> projection = normal(static_cast<std::size_t>(kHidden) * 2 * kHidden, 13, 0.02F);
        round_to_bf16(projection);

        ops::EngineOpsContext context;
        ops::bind_ops_context(&context);
        DeviceBuffer d_embedding  = to_device_bf16(embedding);
        DeviceBuffer d_hidden     = to_device_bf16(hidden);
        DeviceBuffer d_e_gain     = to_device_f32(embedding_gain);
        DeviceBuffer d_h_gain     = to_device_bf16(hidden_gain);
        DeviceBuffer d_projection = to_device_bf16(projection);
        DeviceBuffer d_residual(static_cast<std::size_t>(kWide) * kTokens * 2);

        V::ModelView model{};
        auto& g      = model.geometry;
        g.hidden     = kHidden;
        g.residual   = kWide;
        g.hc_streams = kStreams;
        g.rms_epsilon = kEps;
        auto& head   = model.mtp_head;
        head.present = true;
        head.embedding_norm = Tensor(d_e_gain.p, DType::FP32, {kHidden});
        head.hidden_norm    = Tensor(d_h_gain.p, DType::BF16, {kWide});
        Weight w{};
        w.payload = w.qdata = d_projection.p;
        w.payload_bytes     = static_cast<std::uint64_t>(kHidden) * 2 * kHidden * 2;
        w.qtype             = QType::BF16_CTRL;
        w.layout            = QuantLayout::Contiguous;
        w.ndim              = 2;
        w.n = w.shape[0] = w.padded_shape[0] = kHidden;
        w.k = w.shape[1] = w.padded_shape[1] = 2 * kHidden;
        w.shape[2] = w.shape[3] = w.padded_shape[2] = w.padded_shape[3] = 1;
        head.input_projection = w;

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        WorkspaceArena workspace(std::size_t{256} << 20);
        const Tensor embedding_tensor(d_embedding.p, DType::BF16, {kHidden, kTokens});
        const Tensor hidden_tensor(d_hidden.p, DType::BF16, {kWide, kTokens});
        Tensor residual(d_residual.p, DType::BF16, {kWide, kTokens});
        V::mtp_fold(model, embedding_tensor, hidden_tensor, residual, workspace, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const std::vector<double> got = from_device_bf16(d_residual, static_cast<std::size_t>(kWide) * kTokens);

        const auto joint      = reference(embedding, hidden, embedding_gain, hidden_gain, projection, true);
        const auto per_stream = reference(embedding, hidden, embedding_gain, hidden_gain, projection, false);
        const double to_joint      = rel_l2(got, joint);
        const double to_per_stream = rel_l2(got, per_stream);
        const double forms_apart   = rel_l2(per_stream, joint);
        std::printf("mtp_fold: rel-L2 to the joint-norm reference %.3e, to the per-stream one %.3e "
                    "(the two references %.3e apart)\n", to_joint, to_per_stream, forms_apart);
        const bool ok = to_joint < 1e-2 && forms_apart > 0.1 && to_per_stream > 10.0 * to_joint;
        std::cout << (ok ? "PASS" : "FAIL") << " the fold normalises the wide residual with one mean square\n";
        failures += ok ? 0 : 1;
        CUDA_CHECK(cudaStreamDestroy(stream));
        ops::bind_ops_context(nullptr);
    } catch (const std::exception& error) {
        std::cout << "FAIL exception: " << error.what() << "\n";
        return 1;
    }
    std::cout << (failures == 0 ? "ALL PASS" : "FAILURES") << "\n";
    return failures == 0 ? 0 : 1;
}
