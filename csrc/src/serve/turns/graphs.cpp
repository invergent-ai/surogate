// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// A replayed step computes what the eager step computes: the same functions (Encoder::
// forward_features, LanguageModel::segment and core) on the same shapes. Its inputs come from
// buffers the graphs read (window, embedding rows, slots, lengths), and each segment hands its
// outputs on through buffers with the eager tensors' layouts, so the cores and the next segment
// see the same values in the same layout. Two differences, both exact copies: one call gathers
// and scatters its GDN states by slot index (a graph cannot follow a slot's views), and its
// positions come from a length tensor instead of a host integer.
//
// Memory: the graphs' intermediates live in one private pool, which is free between replays. The
// eager work of the thread's steps (the attention cores, and the steps the graphs don't cover)
// allocates from the same pool (with_memory), so the graphs add little to the eager steps'
// working memory instead of holding their own copy of it.
#include "graphs.h"

#include <ATen/DeviceAccelerator.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>

#include <functional>
#include <stdexcept>

namespace sinfer::turns {

struct StepGraphs::Impl {
    const Model& model;
    const LmPool& pool;
    int max_batch = 0;
    decltype(at::cuda::graph_pool_handle()) memory;  // shared by every graph: replayed one at a time
    // Inputs, max_batch rows: windows [B, 128, 300] bf16, embedding rows [B x 8], slots [B],
    // context lengths [B].
    at::Tensor windows, rows, slots, lengths;
    // The parts' hand-offs, max_batch rows, made by the first pass in the eager tensors' layouts.
    at::Tensor encoded, cos, sin, residual, q, k, v, gate, scaled, attn, out;
    struct Size {
        std::unique_ptr<at::cuda::CUDAGraph> encoder;
        std::vector<std::unique_ptr<at::cuda::CUDAGraph>> segments;  // kAttentionLayers + 1
    };
    std::vector<Size> sizes;  // [B - 1]

    // `value` into rows 0 .. B - 1 of `buffer` (made on first use, in value's layout); `value`
    // becomes that view.
    void hand_off(at::Tensor& buffer, at::Tensor& value) {
        const int64_t batch = value.size(0);
        if (!buffer.defined()) {
            if (batch != max_batch) throw std::logic_error("StepGraphs: the largest step must run first");
            buffer = at::empty_strided(value.sizes(), value.strides(), value.options());
        }
        at::Tensor view = buffer.slice(0, 0, batch);
        // The layout must not depend on the batch size (a size-1 dimension's stride is free).
        for (int64_t d = 0; d < value.dim(); ++d) {
            if (value.size(d) > 1 && value.stride(d) != view.stride(d))
                throw std::logic_error("StepGraphs: a step's tensor layout depends on its batch size");
        }
        view.copy_(value);
        value = view;
    }

    // The step's host inputs into the input buffers.
    std::vector<LmState*> upload(const std::vector<StepInput>& inputs, bool with_lm) {
        const int64_t batch = int64_t(inputs.size());
        std::vector<at::Tensor> w;
        std::vector<std::array<int64_t, kTokensPerChunk>> ids;
        std::vector<LmState*> states;
        std::vector<int64_t> slot, length;
        for (const StepInput& in : inputs) {
            w.push_back(in.window);
            ids.push_back(in.ids);
            states.push_back(in.state);
            slot.push_back(in.state->slot);
            length.push_back(in.state->length);
        }
        const at::Tensor stacked = batch == 1 ? w[0].unsqueeze(0) : at::stack(w);
        upload_windows(stacked);
        if (with_lm) {
            const auto longs = at::TensorOptions().dtype(at::kLong);
            rows.slice(0, 0, batch * kTokensPerChunk).copy_(model.lm().embed_rows(ids));
            slots.slice(0, 0, batch).copy_(at::tensor(slot, longs));
            lengths.slice(0, 0, batch).copy_(at::tensor(length, longs));
        }
        return states;
    }
    void upload_windows(const at::Tensor& stacked) {
        // As Encoder::forward_batch: rounded to bf16 on the host, then copied.
        windows.slice(0, 0, stacked.size(0)).copy_(stacked.to(at::kBFloat16));
    }
};

StepGraphs::StepGraphs(const Model& model, const LmPool& pool, int max_batch)
    : impl_(std::make_unique<Impl>(Impl{model, pool})) {
    c10::InferenceMode guard;
    Impl& g = *impl_;
    // A step's first chunk is a fresh context's, so contexts of one chunk never continue.
    if (max_batch < 1 || pool.capacity < 2 * kTokensPerChunk) return;
    if (!pool.shared_rows) max_batch = int(std::min<int64_t>(max_batch, pool.slots));
    g.max_batch = max_batch;
    g.memory = at::cuda::graph_pool_handle();
    const auto device = model.device();
    const auto longs = at::TensorOptions().device(device).dtype(at::kLong);
    g.windows = at::zeros({max_batch, kMels, kWindowFrames}, at::TensorOptions().device(device).dtype(at::kBFloat16));
    g.rows = at::zeros({max_batch * kTokensPerChunk}, longs);
    g.slots = at::zeros({max_batch}, longs);
    g.lengths = at::zeros({max_batch}, longs);
    g.attn = at::empty({max_batch, kHeads, kTokensPerChunk, kHeadDim}, at::TensorOptions().device(device).dtype(at::kBFloat16));
    g.sizes.resize(std::size_t(max_batch));

    // The warm-up contexts: one chunk in each, so every step continues.
    const ModelConfig& c = model.config();
    const at::Tensor window = at::zeros({kMels, kWindowFrames});
    const std::array<int64_t, kTokensPerChunk> ids = {c.turn_slot, c.audio_start, c.audio_pad, c.audio_pad,
                                                      c.audio_pad, c.audio_pad, c.audio_end, c.idle};
    std::vector<LmState> warm;
    for (int r = 0; r < max_batch; ++r) warm.push_back(pool_state(pool, pool.shared_rows ? 0 : r));
    // The K/V blocks the warm-up contexts take go back at the end, also if a capture throws.
    const OnExit release([&] {
        for (LmState& state : warm) release_kv(state);
    });
    const auto step = [&](int64_t batch, std::vector<StepInput>& inputs, std::vector<LmState*>& states) {
        inputs.clear();
        states.clear();
        for (int64_t r = 0; r < batch; ++r) {
            warm[std::size_t(r)].length = kTokensPerChunk;
            inputs.push_back(StepInput{window, ids, &warm[std::size_t(r)]});
            states.push_back(&warm[std::size_t(r)]);
        }
    };
    std::vector<StepInput> inputs;
    std::vector<LmState*> states;
    // Every size once without graphs, largest first: every kernel loaded and every library
    // workspace made before the captures, and the hand-off buffers made in the eager layouts.
    for (int64_t batch = max_batch; batch >= 1; --batch) {
        step(batch, inputs, states);
        (void)g.upload(inputs, true);
        pass(batch, states, false);
    }
    // Their cached memory goes now: while a capture runs, the allocator cannot release it.
    at::accelerator::emptyCache();
    // Largest first: the smaller sizes' captures reuse the memory the larger ones freed.
    for (int64_t batch = max_batch; batch >= 1; --batch) {
        step(batch, inputs, states);
        pass(batch, states, true);
        // Once replayed (a graph's first launch uploads it).
        (void)run(inputs);
    }
}

StepGraphs::~StepGraphs() = default;

int StepGraphs::max_batch() const { return impl_->max_batch; }

bool StepGraphs::has_encoder(int64_t batch) const {
    return batch >= 1 && batch <= impl_->max_batch && impl_->sizes[std::size_t(batch - 1)].encoder != nullptr;
}

bool StepGraphs::covers(const std::vector<StepInput>& inputs) const {
    const int64_t batch = int64_t(inputs.size());
    if (batch < 1 || batch > impl_->max_batch || impl_->sizes[std::size_t(batch - 1)].segments.empty()) return false;
    for (const StepInput& in : inputs) {
        if (in.state == nullptr || in.state->pool != &impl_->pool || in.state->length == 0) return false;
    }
    return true;
}

void StepGraphs::pass(int64_t batch, const std::vector<LmState*>& states, bool capture) {
    Impl& g = *impl_;
    const LanguageModel& lm = g.model.lm();
    Impl::Size& size = g.sizes[std::size_t(batch - 1)];
    const auto part = [&](const std::function<void()>& body) -> std::unique_ptr<at::cuda::CUDAGraph> {
        if (!capture) {
            body();
            return nullptr;
        }
        auto graph = std::make_unique<at::cuda::CUDAGraph>();
        // Thread-local: other step threads' work does not end this capture.
        graph->capture_begin(g.memory, cudaStreamCaptureModeThreadLocal);
        try {
            body();
        } catch (...) {
            try {
                graph->capture_end();
            } catch (...) {
            }
            throw;
        }
        graph->capture_end();
        return graph;
    };
    LanguageModel::Batch calls = lm.batch(states, kTokensPerChunk, g.slots.slice(0, 0, batch));
    LanguageModel::Flow f;
    auto encoder = part([&] {
        at::Tensor out = g.model.encoder().forward_features(g.windows.slice(0, 0, batch));
        g.hand_off(g.encoded, out);
    });
    std::vector<std::unique_ptr<at::cuda::CUDAGraph>> segments;
    for (int s = 0; s <= kAttentionLayers; ++s) {
        auto graph = part([&] {
            if (s == 0) {
                f.h = lm.embed_from_rows(g.rows.slice(0, 0, batch * kTokensPerChunk),
                                         g.encoded.slice(0, 0, batch).slice(1, kEncFirstRow, kEncFirstRow + kAudioSlots));
                lm.rotary(f, batch, kTokensPerChunk, 0, g.lengths.slice(0, 0, batch));
                g.hand_off(g.cos, f.cos);
                g.hand_off(g.sin, f.sin);
            } else {
                f.attn = g.attn.slice(0, 0, batch);
            }
            lm.segment(s, f, calls, nullptr);
            if (s < kAttentionLayers) {
                g.hand_off(g.residual, f.residual);
                g.hand_off(g.q, f.q);
                g.hand_off(g.k, f.k);
                g.hand_off(g.v, f.v);
                g.hand_off(g.gate, f.gate);
                if (f.scaled.defined()) g.hand_off(g.scaled, f.scaled);
            } else {
                at::Tensor out = at::cat({f.logits, at::softmax(f.logits, 1)}, 1);
                g.hand_off(g.out, out);
            }
        });
        if (capture) {
            segments.push_back(std::move(graph));
        } else if (s < kAttentionLayers) {
            lm.core(s, f, calls);
            g.attn.slice(0, 0, batch).copy_(f.attn);
        }
    }
    if (capture) {
        size.encoder = std::move(encoder);
        size.segments = std::move(segments);
    } else {
        for (LmState* state : states) state->length += kTokensPerChunk;
    }
}

at::Tensor StepGraphs::run(const std::vector<StepInput>& inputs) {
    c10::InferenceMode guard;
    Impl& g = *impl_;
    const int64_t batch = int64_t(inputs.size());
    if (!covers(inputs)) throw std::logic_error("StepGraphs::run: the step is not covered");
    const LanguageModel& lm = g.model.lm();
    const std::vector<LmState*> states = g.upload(inputs, true);
    // The checks and the cores' masks, as the eager step makes them.
    LanguageModel::Batch calls = lm.batch(states, kTokensPerChunk, g.slots.slice(0, 0, batch));
    Impl::Size& size = g.sizes[std::size_t(batch - 1)];
    size.encoder->replay();
    size.segments[0]->replay();
    LanguageModel::Flow f;
    f.q = g.q.slice(0, 0, batch);
    f.k = g.k.slice(0, 0, batch);
    f.v = g.v.slice(0, 0, batch);
    if (batch > 1) f.scaled = g.scaled.slice(0, 0, batch);
    for (int s = 0; s < kAttentionLayers; ++s) {
        // The core's tensors are released before the next replay, which may write over them.
        with_memory([&] {
            lm.core(s, f, calls);
            g.attn.slice(0, 0, batch).copy_(f.attn);
            f.attn = at::Tensor();
        });
        size.segments[std::size_t(s + 1)]->replay();
    }
    for (LmState* state : states) state->length += kTokensPerChunk;
    return g.out.slice(0, 0, batch).to(at::kCPU);  // waits for the step
}

void StepGraphs::with_memory(const std::function<void()>& body) {
    Impl& g = *impl_;
    if (g.max_batch == 0) {
        body();
        return;
    }
    const c10::DeviceIndex device = g.model.device().index();
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
    // As torch.cuda.use_mem_pool: begin takes a reference on the pool, release returns it.
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(device, g.memory,
                                                         [stream](cudaStream_t s) { return s == stream; });
    const auto end = [&] {
        c10::cuda::CUDACachingAllocator::endAllocateToPool(device, g.memory);
        c10::cuda::CUDACachingAllocator::releasePool(device, g.memory);
    };
    try {
        body();
    } catch (...) {
        end();
        throw;
    }
    end();
}

at::Tensor StepGraphs::encode(const at::Tensor& windows) {
    c10::InferenceMode guard;
    Impl& g = *impl_;
    const int64_t batch = windows.size(0);
    if (!has_encoder(batch)) throw std::logic_error("StepGraphs::encode: no graph for this batch size");
    g.upload_windows(windows);
    g.sizes[std::size_t(batch - 1)].encoder->replay();
    return g.encoded.slice(0, 0, batch);
}

}  // namespace sinfer::turns
