// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// CUDA graphs of a step's fixed-shape parts, one set per batch size: the encoder, and the LM's
// segments between its attention layers (embeddings, GDN layers, MLPs, projections, head). The
// attention cores, whose shapes follow the calls' context lengths, run eagerly between the
// segments. Replaying a step launches 10 graphs and the cores instead of some 2,000 kernels.
#pragma once
#include "session.h"

#include <ATen/ATen.h>

#include <functional>
#include <memory>
#include <vector>

namespace sinfer::turns {

class StepGraphs {
public:
    /// Captures the steps of `max_batch` down to 1 calls whose contexts are slots of `pool`, on
    /// the current CUDA stream (not the default stream). Every size first runs once without a
    /// graph; the device's cached memory is then released (at::accelerator::emptyCache), and each
    /// size is captured and replayed once. The slots it runs on (the first `max_batch`, or slot 0
    /// of a warm-up pool) are left with unspecified contents; the K/V blocks they take are given
    /// back. No other thread may run CUDA work on the device meanwhile: the release would stall
    /// it, or be skipped while another thread captures or allocates to a graph pool. A pool whose
    /// contexts hold fewer than two chunks gets no graphs. The graphs share one memory pool:
    /// replay them only on this stream, from one thread at a time.
    StepGraphs(const Model& model, const LmPool& pool, int max_batch);
    ~StepGraphs();
    StepGraphs(const StepGraphs&) = delete;
    StepGraphs& operator=(const StepGraphs&) = delete;

    int max_batch() const;
    /// The step replays the graphs: 1 .. max_batch calls, all in this pool, every context
    /// continuing (a fresh context's first step is another shape).
    bool covers(const std::vector<StepInput>& inputs) const;
    /// Runs a covered step: what Model::run_batch computes, bit for bit. Returns [B, 16] fp32 on
    /// the host: the 8 logits, then their softmax.
    at::Tensor run(const std::vector<StepInput>& inputs);
    /// The encoder of a step of `batch` calls replays its graph (any contexts).
    bool has_encoder(int64_t batch) const;
    /// Encoder::forward_batch from its graph: `windows` [B, 128, 300] fp32 on the host. The
    /// result [B, 39, 2560] stays valid until the next replay.
    at::Tensor encode(const at::Tensor& windows);
    /// Runs `body` with this thread's allocations on the current stream taken from the graphs'
    /// memory pool, which is free between replays. Nothing `body` allocates may be read after the
    /// next replay (a replay writes over the pool's free memory); the step's output must reach
    /// the host or a buffer outside the pool before then.
    void with_memory(const std::function<void()>& body);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    // The step's tensors through the graphs: without `capture`, its segments eagerly and its
    // cores between them; with it, each part into a new graph of `batch` calls.
    void pass(int64_t batch, const std::vector<LmState*>& states, bool capture);
};

}  // namespace sinfer::turns
