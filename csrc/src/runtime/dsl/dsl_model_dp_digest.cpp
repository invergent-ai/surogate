// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// Digest of a GPU's LoRA training state, for cross-pipeline data parallelism: two trainers that must hold the same
// adapters compare it (MultiGPUPyTrainer::dispatch_pp_dp_check_sync).

#include "runtime/dsl/dsl_model.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "runtime/dsl/dsl_run_state.h"
#include "runtime/lora/lora_grads_manager.h"
#include "runtime/lora/lora_optimizer_state.h"
#include "runtime/lora/lora_weights_manager.h"
#include "utilities/utils.h"

namespace dsl {
namespace {

/// 64-bit digest over 8-byte words (a multiply-xorshift mix per word, chained). Not cryptographic: it only has to
/// tell two copies of the same state apart from copies that differ anywhere.
class Digest64 {
public:
    void add_word(std::uint64_t w) {
        w ^= w >> 33;
        w *= 0xff51afd7ed558ccdULL;
        w ^= w >> 33;
        w *= 0xc4ceb9fe1a85ec53ULL;
        w ^= w >> 33;
        mH = (mH ^ w) * 0x100000001b3ULL + 0x9e3779b97f4a7c15ULL;
    }
    void add_bytes(const std::byte* p, std::size_t n) {
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            std::uint64_t w;
            std::memcpy(&w, p + i, 8);
            add_word(w);
        }
        if (i < n) {
            std::uint64_t w = 0;
            std::memcpy(&w, p + i, n - i);
            add_word(w ^ (static_cast<std::uint64_t>(n - i) << 56));
        }
    }
    [[nodiscard]] std::uint64_t value() const { return mH; }

private:
    std::uint64_t mH = 0xcbf29ce484222325ULL;
};

}  // namespace

std::uint64_t DslModel::lora_state_digest() {
    if (!lora_enabled() || !mLoRAWeights) {
        throw std::runtime_error("lora_state_digest: no LoRA adapters on this trainer");
    }
    cudaStream_t stream = mRunState->MainStream;
    CUDA_CHECK(cudaDeviceSynchronize());  // no update still in flight on any stream
    Digest64 d;
    constexpr std::size_t kChunk = std::size_t{64} << 20;
    std::vector<std::byte> staging;
    // Device, pinned or pageable host memory alike (cudaMemcpyDefault under unified addressing).
    auto add_tensor = [&](const Tensor& t) {
        const std::size_t bytes = t.Data ? t.bytes() : 0;
        d.add_word(bytes);
        d.add_word(static_cast<std::uint64_t>(t.DType));
        for (std::size_t off = 0; off < bytes; off += kChunk) {
            const std::size_t n = std::min(kChunk, bytes - off);
            if (staging.size() < n) staging.resize(n);
            CUDA_CHECK(cudaMemcpy(staging.data(), t.Data + off, n, cudaMemcpyDefault));
            d.add_bytes(staging.data(), n);
        }
    };
    const int layers = static_cast<int>(mModelConfig.NumLayers);
    for (int l = 0; l < layers; ++l) {
        if (!mLoRAWeights->layer_is_local(l)) continue;
        d.add_word(0x4c00000000000000ULL | static_cast<std::uint64_t>(l));
        modules::for_each_lora_layer_weight(mLoRAWeights->get_master_block(l, stream), [&](modules::LoRATargetId id,
                                                                                         auto& layer) {
            d.add_word(static_cast<std::uint64_t>(id));
            add_tensor(layer.A);
            add_tensor(layer.B);
        });
    }
    if (mLoRAAdamWState && mLoRAAdamWState->initialized) {
        d.add_word(0x4157000000000001ULL);
        add_tensor(mLoRAAdamWState->state1);
        add_tensor(mLoRAAdamWState->state2);
    }
    if (mLoRAAdamW8BitState && mLoRAAdamW8BitState->initialized) {
        d.add_word(0x4157000000000008ULL);
        add_tensor(mLoRAAdamW8BitState->state1);
        add_tensor(mLoRAAdamW8BitState->state2);
        add_tensor(mLoRAAdamW8BitState->scales1);
        add_tensor(mLoRAAdamW8BitState->scales2);
    }
    if (mLoRANorMuonState && mLoRANorMuonState->initialized) {
        d.add_word(0x4e4d000000000001ULL);
        add_tensor(mLoRANorMuonState->momentum_state);
        add_tensor(mLoRANorMuonState->momentum_absmax);
        for (const Tensor& v : mLoRANorMuonState->variance_buffers)
            add_tensor(v);
    }
    d.add_word(static_cast<std::uint64_t>(static_cast<std::uint32_t>(mOptStepNext)));
    d.add_word(static_cast<std::uint64_t>(static_cast<std::uint32_t>(mOptStepOffset)));
    d.add_word(static_cast<std::uint64_t>(static_cast<std::uint32_t>(mOptStepLast)));
    return d.value();
}

}  // namespace dsl
