// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The operations and their order follow the reference front end (torchaudio melscale_fbanks,
// torch.stft, then the floor and affine normalisation), so ATen computes the same values.
#include "mel.h"

#include <cmath>
#include <stdexcept>

namespace sinfer::turns {

MelTables MelTables::build() {
    // torchaudio.functional.melscale_fbanks(201, 0, 8000, 128, 16000, norm="slaney", mel_scale="slaney")
    const double f_min = 0.0, f_max = kSampleRate / 2.0;
    const double f_sp = 200.0 / 3;
    const double min_log_hz = 1000.0;
    const double min_log_mel = (min_log_hz - f_min) / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    auto hz_to_mel = [&](double freq) {
        double mels = (freq - f_min) / f_sp;
        if (freq >= min_log_hz) mels = min_log_mel + std::log(freq / min_log_hz) / logstep;
        return mels;
    };
    const auto f32 = at::TensorOptions().dtype(at::kFloat);
    const at::Tensor all_freqs = at::linspace(0, kSampleRate / 2, kFreqs, f32);
    const at::Tensor m_pts = at::linspace(hz_to_mel(f_min), hz_to_mel(f_max), kMels + 2, f32);
    // _mel_to_hz(m_pts, "slaney")
    at::Tensor f_pts = at::add(at::mul(m_pts, f_sp), f_min);
    const at::Tensor log_t = at::ge(m_pts, min_log_mel);
    f_pts.index_put_({log_t},
                     at::mul(at::exp(at::mul(at::sub(m_pts.index({log_t}), min_log_mel), logstep)), min_log_hz));
    // _create_triangular_filterbank(all_freqs, f_pts)
    const at::Tensor f_diff = at::sub(f_pts.slice(0, 1), f_pts.slice(0, 0, -1));
    const at::Tensor slopes = at::sub(f_pts.unsqueeze(0), all_freqs.unsqueeze(1));
    const at::Tensor zero = at::zeros({1}, f32);
    const at::Tensor down = at::div(at::mul(slopes.slice(1, 0, -2), -1.0), f_diff.slice(0, 0, -1));
    const at::Tensor up = at::div(slopes.slice(1, 2), f_diff.slice(0, 1));
    at::Tensor fb = at::maximum(zero, at::minimum(down, up));
    // Slaney area normalisation; `2.0 / x` in Python is `x.reciprocal() * 2.0`.
    const at::Tensor enorm = at::mul(at::reciprocal(at::sub(f_pts.slice(0, 2, kMels + 2), f_pts.slice(0, 0, kMels))), 2.0);
    fb.mul_(enorm.unsqueeze(0));
    MelTables t;
    t.fb = fb.contiguous();
    t.window = at::hann_window(kFft, f32);
    return t;
}

StreamingMel::StreamingMel(const MelTables& tables, const ModelConfig& config)
    : tables_(tables), floor_(config.mel_floor), offset_(config.mel_offset), scale_(config.mel_scale) {}

void StreamingMel::append(const float* samples, std::size_t count) {
    pcm_.insert(pcm_.end(), samples, samples + count);
    samples_seen_ += int64_t(count);
}

at::Tensor StreamingMel::next_window(int64_t start_frame) {
    if (!chunk_ready()) throw std::logic_error("next_window: chunk not final yet");
    const int64_t chunk = chunks_done_;
    if (start_frame < 0 || start_frame > chunk * kChunkFrames) throw std::logic_error("next_window: bad start_frame");

    // The 32 frames of this chunk: samples [5120 k, 5120 k + 5360) of the clock.
    const int64_t lo = chunk * kChunkSamples - pcm_offset_;
    at::Tensor pcm = at::from_blob(pcm_.data() + lo, {kChunkWindowSamples}, at::TensorOptions().dtype(at::kFloat)).clone();
    const at::Tensor spec = at::stft(pcm, kFft, kHop, kFft, tables_.window, /*normalized=*/false,
                                     /*onesided=*/true, /*return_complex=*/true);
    const at::Tensor power = at::pow(at::abs(spec), 2);
    const at::Tensor mel = at::matmul(tables_.fb.t(), power);
    const at::Tensor log_spec = at::log10(at::clamp(mel, 1e-10));
    if (log_spec.size(1) != kChunkFrames) throw std::logic_error("next_window: STFT frame count");
    const at::Tensor norm = at::div(at::add(at::clamp(log_spec, floor_), offset_), scale_);

    recent_.push_back(norm);
    while (int64_t(recent_.size()) > kWindowChunks) recent_.pop_front();
    // Keep the samples of the next chunk's window only.
    const int64_t keep_from = (chunk + 1) * kChunkSamples - pcm_offset_;
    pcm_.erase(pcm_.begin(), pcm_.begin() + keep_from);
    pcm_offset_ += keep_from;
    chunks_done_ = chunk + 1;

    // history_window(chunk, 300, start_frame): frames [max(lo, start), hi), left padded with 0.
    const int64_t hi = (chunk + 1) * kChunkFrames;
    const int64_t first = std::max<int64_t>(hi - kWindowFrames, start_frame);  // start_frame >= 0
    const int64_t base = (chunk + 1 - int64_t(recent_.size())) * kChunkFrames;
    if (first < base) throw std::logic_error("next_window: history too short");
    at::Tensor out = at::zeros({kMels, kWindowFrames}, at::TensorOptions().dtype(at::kFloat));
    if (first < hi) {
        std::vector<at::Tensor> blocks(recent_.begin(), recent_.end());
        const at::Tensor frames = at::cat(blocks, 1);
        out.slice(1, kWindowFrames - (hi - first)).copy_(frames.slice(1, first - base, hi - base));
    }
    return out;
}

}  // namespace sinfer::turns
