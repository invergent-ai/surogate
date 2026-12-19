// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The paged attention kernel (serve/turns/attention.h) against the matrix-product attention it
// replaces (lm.cpp, LanguageModel::core): random queries, keys and values in a pool of blocks
// stored as BF16 or as e4m3 with a power-of-two scale per token and head, calls whose contexts
// end inside, at and just past block boundaries, each split as the server splits it and over
// one and over every block. Each call's output is gated on its own, so a long call's error is
// not hidden by the short calls' larger outputs. Needs a CUDA GPU; skipped (77) without one.
#include "attention.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace sinfer::turns;

namespace {

constexpr int64_t kKv = 4, kQ = 16, kSeq = 8, kDim = 256, kBlock = 512;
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

struct Pool {
    at::Tensor k, v, k_scale, v_scale;  // [4, rows, 256]; scales [4, rows] (e4m3)
};

// x [4, rows, 256] bf16 stored as the server stores it (lm.cpp, store).
void quantize(const at::Tensor& x, at::Tensor& q, at::Tensor& scale) {
    const at::Tensor amax = x.abs().amax(-1).to(at::kFloat);
    at::Tensor s = at::exp2(at::ceil(at::log2(at::clamp_min(at::div(amax, 448.0), std::ldexp(1.0, -126)))));
    s = at::where(at::gt(amax, at::mul(s, 448.0)), at::mul(s, 2.0), s);
    q = at::div(x.to(at::kFloat), s.unsqueeze(-1)).to(at::kFloat8_e4m3fn);
    scale = s.to(at::kBFloat16);
}

// A call's cache as values: [4, tokens, 256] bf16.
at::Tensor cache(const at::Tensor& store, const at::Tensor& scale, const std::vector<int32_t>& blocks, int64_t tokens) {
    std::vector<at::Tensor> parts;
    for (int32_t b : blocks) {
        at::Tensor x = store.slice(1, int64_t(b) * kBlock, (int64_t(b) + 1) * kBlock);
        if (scale.defined())
            x = at::mul(x.to(at::kBFloat16), scale.slice(1, int64_t(b) * kBlock, (int64_t(b) + 1) * kBlock).unsqueeze(-1));
        parts.push_back(x);
    }
    return at::cat(parts, 1).slice(1, 0, tokens);
}

}  // namespace

int main() {
    if (!at::hasCUDA()) {
        std::cout << "no CUDA: skipped\n";
        return 77;
    }
    const at::Device device(at::kCUDA, 0);
    at::manual_seed(20261219);
    const int64_t pool_blocks = 48, rows = pool_blocks * kBlock;
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    // Cached tokens before the step: within a block, ending at a block's end, past it, long; and one
    // that is not a multiple of 8 (the server's never is), so a tile holds rows with nothing visible.
    const std::vector<int64_t> pasts = {8, 496, 504, 512, 1000, 4096 - 8, 7992, 12000, 505};
    const int64_t calls = int64_t(pasts.size());
    std::vector<std::vector<int32_t>> blocks(calls);
    // Blocks in a shuffled order, so a call's blocks are not contiguous in the pool.
    const at::Tensor order = at::randperm(pool_blocks, at::TensorOptions().dtype(at::kLong));
    int64_t next = 0;
    for (int64_t c = 0; c < calls; ++c) {
        const int64_t n = (pasts[std::size_t(c)] + kSeq + kBlock - 1) / kBlock;
        for (int64_t i = 0; i < n; ++i) blocks[std::size_t(c)].push_back(int32_t(order[next++ % pool_blocks].item<int64_t>()));
    }
    if (!paged_attention_supported()) {
        // Below sm_80 the server uses the matrix products, by design; on a newer GPU it is a build fault.
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
        if (major < 8) {
            std::cout << "the kernel is not built for GPUs below sm_80: skipped\n";
            return 77;
        }
        std::cout << "FAIL the kernel has no image for this GPU's architecture" << std::endl;
        return 1;
    }
    const int sms = paged_attention_sms();
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(0).stream();
    for (const bool fp8 : {false, true}) {
        for (const double sharpness : {1.0, 6.0}) {
            Pool pool;
            const at::Tensor k = at::randn({kKv, rows, kDim}, bf16), v = at::randn({kKv, rows, kDim}, bf16);
            if (fp8) {
                quantize(k, pool.k, pool.k_scale);
                quantize(v, pool.v, pool.v_scale);
            } else {
                pool.k = k;
                pool.v = v;
            }
            // The step's queries over 16; one row of the batch (row 3) is a fresh call the kernel skips.
            const at::Tensor q = at::mul(at::randn({calls + 1, kQ, kSeq, kDim}, bf16), sharpness / 16.0);
            std::vector<int32_t> meta, flat;
            int max_blocks = 0;
            for (int64_t c = 0; c < calls; ++c) {
                const auto& b = blocks[std::size_t(c)];
                meta.insert(meta.end(), {int32_t(c < 3 ? c : c + 1), int32_t(pasts[std::size_t(c)]), int32_t(flat.size()),
                                         int32_t(b.size())});
                flat.insert(flat.end(), b.begin(), b.end());
                max_blocks = std::max(max_blocks, int(b.size()));
            }
            meta.insert(meta.end(), flat.begin(), flat.end());
            const at::Tensor meta_t = at::tensor(meta, at::TensorOptions().dtype(at::kInt)).to(device);
            // The reference: lm.cpp's matrix products, call by call.
            const at::Tensor tail = at::full({kSeq, kSeq}, -std::numeric_limits<float>::infinity(),
                                             at::TensorOptions().device(device).dtype(at::kFloat)).triu(1);
            at::Tensor want = at::zeros({calls + 1, kQ, kSeq, kDim}, bf16);
            for (int64_t c = 0; c < calls; ++c) {
                const int64_t past = pasts[std::size_t(c)], len = past + kSeq, row = c < 3 ? c : c + 1;
                const at::Tensor kc = cache(pool.k, pool.k_scale, blocks[std::size_t(c)], len);
                const at::Tensor vc = cache(pool.v, pool.v_scale, blocks[std::size_t(c)], len);
                const at::Tensor qg = q.select(0, row).reshape({kKv, 4 * kSeq, kDim});
                const at::Tensor scores = at::bmm(qg, kc.transpose(1, 2), at::kFloat);
                scores.view({kKv, 4, kSeq, len}).slice(-1, past).add_(tail);
                const at::Tensor probs = at::softmax(scores, -1).to(at::kBFloat16);
                want.select(0, row).copy_(at::bmm(probs, vc, at::kFloat).to(at::kBFloat16).view({kQ, kSeq, kDim}));
            }
            const int server_splits = paged_attention_splits(int(calls), max_blocks, sms);
            for (const int splits : {server_splits, 1, max_blocks}) {
                at::Tensor got = at::zeros({calls + 1, kQ, kSeq, kDim}, bf16);
                const auto floats = at::TensorOptions().device(device).dtype(at::kFloat);
                const at::Tensor pm = at::full({calls * kKv * splits * 2 * 32}, std::nan(""), floats);
                const at::Tensor po = at::full({calls * kKv * splits * 32 * kDim}, std::nan(""), floats);
                PagedAttention a;
                a.q = q.data_ptr();
                a.k = pool.k.data_ptr();
                a.v = pool.v.data_ptr();
                a.fp8 = fp8;
                a.k_scale = fp8 ? pool.k_scale.data_ptr() : nullptr;
                a.v_scale = fp8 ? pool.v_scale.data_ptr() : nullptr;
                a.total_rows = rows;
                a.meta = meta_t.data_ptr<int32_t>();
                a.blocks = a.meta + 4 * calls;
                a.calls = int(calls);
                a.max_blocks = max_blocks;
                a.splits = splits;
                a.partial_max = pm.data_ptr<float>();
                a.partial_out = po.data_ptr<float>();
                a.out = got.data_ptr();
                paged_attention(a, stream);
                // Per call: the relative L2 error and the largest error relative to the call's largest output.
                double rel = 0.0, peak = 0.0;
                for (int64_t c = 0; c < calls; ++c) {
                    const int64_t row = c < 3 ? c : c + 1;
                    const at::Tensor w = want.select(0, row).to(at::kFloat), d = at::sub(got.select(0, row).to(at::kFloat), w);
                    rel = std::max(rel, (d.norm() / w.norm()).item<double>());
                    peak = std::max(peak, (d.abs().max() / w.abs().max()).item<double>());
                }
                const bool fresh_untouched = got.select(0, 3).abs().max().item<double>() == 0.0;
                const bool finite = at::isfinite(got).all().item<bool>();
                gate(finite && fresh_untouched && rel <= 1e-3 && peak <= 1e-2,
                     std::string(fp8 ? "e4m3" : "bf16") + " cache, query scale " + fmt(sharpness) + "/16, " +
                         std::to_string(calls) + " calls, " + std::to_string(splits) + " splits" +
                         (splits == server_splits ? " (the server's)" : "") + ": per call, rel L2 at most " + fmt(rel) +
                         " (gate 1e-3), largest error at most " + fmt(peak) + " of the call's largest output (gate 1e-2)");
            }
        }
    }
    std::cout << (failures == 0 ? "turns attention: ok" : "turns attention: FAILED") << std::endl;
    return failures == 0 ? 0 : 1;
}
