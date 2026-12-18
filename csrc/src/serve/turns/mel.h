// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Streaming log-mel front end of Realtime1-Mini-ATD, on CPU in fp32: one continuous
// center=False STFT over the 16 kHz clock (Hann 400, hop 160), 128 Slaney mel bins
// (0-8 kHz, area-normalised), log10 power with a fixed floor, then (x + offset) / scale.
// Chunk k is frames [32k, 32k + 32); it is final at 5120 (k + 1) + 240 samples.
#pragma once
#include "config.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <deque>
#include <vector>

namespace sinfer::turns {

struct MelTables {
    at::Tensor fb;      // [201, 128] fp32, torchaudio melscale_fbanks(norm="slaney", mel_scale="slaney")
    at::Tensor window;  // [400] fp32, periodic Hann

    static MelTables build();
};

/// The 300-frame encoder windows of one call, chunk by chunk.
class StreamingMel {
public:
    StreamingMel(const MelTables& tables, const ModelConfig& config);

    /// Appends float samples (PCM16 / 32768) to the clock.
    void append(const float* samples, std::size_t count);
    int64_t samples_seen() const { return samples_seen_; }
    /// The next chunk's frames are final and its window not yet taken.
    bool chunk_ready() const { return samples_seen_ >= chunk_available_at_samples(chunks_done_); }
    int64_t chunks_done() const { return chunks_done_; }

    /// Computes the 32 frames of the next chunk (chunk_ready() must hold) and returns the
    /// normalised [128, 300] window ending at it. Frames before `start_frame` (a context reset)
    /// and before the start of the clock read as 0.
    at::Tensor next_window(int64_t start_frame);

private:
    const MelTables& tables_;
    double floor_, offset_, scale_;
    std::vector<float> pcm_;  // samples from sample `pcm_offset_` on
    int64_t pcm_offset_ = 0;
    int64_t samples_seen_ = 0;
    int64_t chunks_done_ = 0;
    std::deque<at::Tensor> recent_;  // normalised [128, 32] of the last kWindowChunks chunks
};

}  // namespace sinfer::turns
