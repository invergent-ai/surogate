// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
#include "session.h"

#include "graphs.h"

#include <ATen/Context.h>
#include <c10/core/InferenceMode.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace sinfer::turns {

double chunk_end_seconds(int64_t chunk) {
    char text[64];
    std::snprintf(text, sizeof text, "%.3f", double(chunk_available_at_samples(chunk)) / kSampleRate);
    return std::strtod(text, nullptr);
}

at::Device select_device(const std::string& spec) {
    // The reference computes in BF16 on CUDA and in FP32 on a CPU; the engine has the CUDA
    // arithmetic only.
    if (spec == "cpu") throw std::invalid_argument("turn detection needs a CUDA device; --device cpu is not supported");
    if (spec.empty()) throw std::invalid_argument("--device takes a CUDA ordinal");
    for (char ch : spec) {
        if (ch < '0' || ch > '9') throw std::invalid_argument("--device takes a CUDA ordinal, not " + spec);
    }
    // Kept for the process lifetime: its registered kernels must stay resident.
    static void* cuda = dlopen("libtorch_cuda.so", RTLD_NOW | RTLD_GLOBAL);
    if (cuda == nullptr) throw std::runtime_error("a CUDA device needs a CUDA-enabled PyTorch installation");
    return at::Device("cuda:" + spec);
}

void pin_numerics() {
    at::globalContext().setAllowTF32CuBLAS(false);
    at::globalContext().setAllowTF32CuDNN(false);
    at::globalContext().setFloat32MatmulPrecision("highest");
    // cuDNN picks convolution algorithms by its heuristics, not by timing: the choice is then the
    // same in every process (the autotuner's is not), and the PyTorch the reference ran on picks
    // the same ones. Another PyTorch release may pick others; their last-bit differences grow
    // through the 32 encoder layers (docs/inference/turns.md, "Parity with the reference").
    at::globalContext().setBenchmarkCuDNN(false);
}

Model::Model(const std::string& dir, const at::Device& device)
    : device_(device), config_(ModelConfig::load(dir)), mel_(MelTables::build()) {
    pin_numerics();
    c10::InferenceMode guard;
    Checkpoint checkpoint(dir);
    encoder_ = std::make_unique<Encoder>(checkpoint, device);
    lm_ = std::make_unique<LanguageModel>(checkpoint, config_, device);
    weight_bytes_ = checkpoint.loaded_bytes();
}

StepOutput Model::run(const at::Tensor& window, const std::array<int64_t, kTokensPerChunk>& ids, LmState& state,
                      StepTrace* trace) const {
    StepOutput out = run_batch({StepInput{window, ids, &state}}, trace).front();
    if (!out.finite) throw std::runtime_error("turns: non-finite logits");
    return out;
}

namespace {

// A step's outputs from its [B, 16] host tensor: the logits, then the probabilities.
std::vector<StepOutput> step_outputs(const at::Tensor& host, int64_t batch) {
    const float* all = host.data_ptr<float>();
    std::vector<StepOutput> outs(static_cast<std::size_t>(batch));
    for (int64_t r = 0; r < batch; ++r) {
        const float* v = all + r * 2 * kTurnClasses;
        StepOutput& out = outs[std::size_t(r)];
        for (int i = 0; i < kTurnClasses; ++i) {
            out.finite = out.finite && std::isfinite(v[i]);
            out.logits[i] = v[i];
            out.probs[i] = round5(double(v[kTurnClasses + i]));
            if (v[i] > v[out.raw]) out.raw = i;  // the first maximum, as torch.argmax
        }
    }
    return outs;
}

}  // namespace

std::vector<StepOutput> Model::run_batch(const std::vector<StepInput>& inputs, StepTrace* trace,
                                         StepGraphs* graphs) const {
    c10::InferenceMode guard;
    const int64_t batch = int64_t(inputs.size());
    if (batch == 0) return {};
    if (trace != nullptr) graphs = nullptr;
    if (graphs != nullptr && graphs->covers(inputs)) return step_outputs(graphs->run(inputs), batch);
    at::Tensor host;  // [B, 16]: the logits, then the probabilities
    const auto eager = [&] {
        std::vector<at::Tensor> windows;
        std::vector<std::array<int64_t, kTokensPerChunk>> ids;
        std::vector<LmState*> states;
        for (const StepInput& in : inputs) {
            windows.push_back(in.window);
            ids.push_back(in.ids);
            states.push_back(in.state);
        }
        const at::Tensor stacked = batch == 1 ? windows[0].unsqueeze(0) : at::stack(windows);
        // A fresh context's step runs the LM eagerly; its encoder can still replay.
        const at::Tensor rows = graphs != nullptr && graphs->has_encoder(batch)
                                    ? graphs->encode(stacked)
                                    : encoder_->forward_batch(stacked, trace != nullptr ? &trace->encoder : nullptr);
        const at::Tensor embeds = lm_->embed(ids, rows.slice(1, kEncFirstRow, kEncFirstRow + kAudioSlots));
        if (trace != nullptr) {
            trace->window = windows[0].clone();
            trace->embeds = embeds.select(0, 0).clone();
            trace->ids = ids[0];
        }
        const at::Tensor logits = lm_->step(embeds, states, trace != nullptr ? &trace->lm : nullptr);  // [B, 8]
        const at::Tensor probs = at::softmax(logits, 1);
        host = at::cat({logits, probs}, 1).to(at::kCPU);  // waits for the step
    };
    // With graphs, the eager step works in their memory, which is free between their replays: the
    // encoder's replay comes before anything the step allocates, and the step ends on the host.
    if (graphs != nullptr) graphs->with_memory(eager);
    else eager();
    return step_outputs(host, batch);
}

namespace {

// The start was made for this model and these settings' preroll.
bool start_fits(const PrerollStart* start, const Model& model, const SessionSettings& settings) {
    return start != nullptr && start->model == &model && start->preroll_chunks == settings.preroll_chunks &&
           start->first_token == model.config().turn_ids[settings.chain.initial_state] && start->chunks > 0 &&
           start->chunks < settings.preroll_chunks;
}

bool start_fits(const PrerollStart* start, const Model& model, const SessionSettings& settings, const LmState& state) {
    return start_fits(start, model, settings) && state.pool != nullptr &&
           start->state.pool->kv_dtype == state.pool->kv_dtype;
}

}  // namespace

Session::Session(const Model& model, const SessionSettings& settings, LmState& state, const PrerollStart* start)
    : Session(model, settings, state, start, NoCapacityCheck{}) {
    if (state_.capacity < int64_t(settings_.chain.hard_reset_chunks) * kTokensPerChunk) {
        throw std::invalid_argument("session state is smaller than the hard reset limit");
    }
}

Session::Session(const Model& model, const SessionSettings& settings, LmState& state, const PrerollStart* start,
                 NoCapacityCheck)
    : model_(model), settings_(settings), state_(state),
      mel_(start_fits(start, model, settings, state) ? start->mel : StreamingMel(model.mel_tables(), model.config())),
      chain_(settings.chain), next_token_(model.config().turn_ids[settings.chain.initial_state]) {
    if (settings_.preroll_chunks < 0) throw std::invalid_argument("preroll chunks must be >= 0");
    if (settings_.preroll_chunks >= settings_.chain.hard_reset_chunks) {
        throw std::invalid_argument("the preroll must be shorter than the hard reset limit");
    }
    state_.length = 0;
    if (!start_fits(start, model, settings, state_)) {
        // The preroll: engine chunks 0 .. p-1 hear digital silence, then the caller's audio follows.
        const std::vector<float> zeros(std::size_t(settings_.preroll_chunks) * kChunkSamples, 0.0f);
        mel_.append(zeros.data(), zeros.size());
        return;
    }
    // The preroll's silent chunks from the start state: their context into this slot (the GDN
    // states whole, the K/V of their positions), the clock and the counters after them.
    const int64_t tokens = start->chunks * kTokensPerChunk;
    if (state_.capacity < tokens) throw std::invalid_argument("session state is smaller than the preroll");
    if (!reserve_kv(state_, tokens)) throw KvPoolEmpty();
    for (std::size_t i = 0; i < state_.conv.size(); ++i) {
        state_.conv[i].copy_(start->state.conv[i]);
        state_.rec[i].copy_(start->state.rec[i]);
    }
    copy_kv(start->state, state_, tokens);
    state_.length = tokens;
    engine_chunk_ = ctx_chunk_ = start->chunks;
    preroll_tokens_ = start->tokens;
    next_token_ = start->next_token;
}

std::shared_ptr<const PrerollStart> Session::preroll_start(const Model& model, const SessionSettings& settings,
                                                          KvDtype kv_dtype) {
    c10::InferenceMode guard;
    // The last preroll chunk's window ends 240 samples into the caller's audio (its last two STFT
    // frames reach past the preroll), so the start holds the chunks before it.
    const int64_t chunks = int64_t(settings.preroll_chunks) - 1;
    if (chunks < 1) return nullptr;
    LmState state = model.lm().new_state(chunks * kTokensPerChunk, kv_dtype);
    Session session(model, settings, state, nullptr, NoCapacityCheck{});
    while (session.due()) (void)session.step();
    if (session.engine_chunk_ != chunks || session.state_.length != chunks * kTokensPerChunk)
        throw std::logic_error("preroll start: " + std::to_string(session.engine_chunk_) + " chunks ran, not " +
                               std::to_string(chunks));
    return std::make_shared<const PrerollStart>(
        PrerollStart{&model, settings.preroll_chunks, model.config().turn_ids[settings.chain.initial_state], chunks,
                     std::move(state), session.mel_, session.preroll_tokens_, session.next_token_});
}

void Session::append_pcm16(const int16_t* samples, std::size_t count) {
    std::vector<float> f(count);
    for (std::size_t i = 0; i < count; ++i) f[i] = float(samples[i]) / 32768.0f;
    mel_.append(f.data(), count);
    caller_samples_ += int64_t(count);
    // Session chunk k is final at chunk_available_at_samples(k) caller samples; it keeps the
    // `playing` state in force now.
    while (chunk_available_at_samples(chunks_final_) <= caller_samples_) {
        due_playing_.push_back(playing_);
        ++chunks_final_;
    }
}

bool Session::due() const {
    if (engine_chunk_ < settings_.preroll_chunks) {
        return mel_.samples_seen() >= chunk_available_at_samples(engine_chunk_);
    }
    return !due_playing_.empty();
}

std::optional<ChunkOutput> Session::step(StepTrace* trace) {
    const StepInput input = begin();
    std::vector<StepOutput> out;
    try {
        out = model_.run_batch({input}, trace);
    } catch (...) {
        abort();
        throw;
    }
    return finish(out.front());
}

StepInput Session::begin() {
    if (failed_) throw std::logic_error("turns: the session failed in an earlier step");
    if (in_step_) throw std::logic_error("turns: the session's previous step has not finished");
    if (!due()) throw std::logic_error("turns: step() without a due chunk");
    try {
        const ModelConfig& c = model_.config();
        const bool preroll = engine_chunk_ < settings_.preroll_chunks;
        const bool playing = preroll ? false : due_playing_.front();
        if (ctx_chunk_ >= settings_.chain.hard_reset_chunks) {
            throw std::logic_error("turns: context reached the hard reset limit");
        }
        if (!reserve_kv(state_, state_.length + kTokensPerChunk)) throw KvPoolEmpty();
        StepInput in{mel_.next_window(ctx_start_chunk_ * kChunkFrames),
                     {next_token_, c.audio_start, c.audio_pad, c.audio_pad, c.audio_pad, c.audio_pad, c.audio_end,
                      playing ? c.playing : c.idle},
                     &state_};
        in_step_ = true;
        return in;
    } catch (...) {
        failed_ = true;
        throw;
    }
}

void Session::abort() {
    in_step_ = false;
    failed_ = true;
}

std::optional<ChunkOutput> Session::finish(const StepOutput& out) {
    if (!in_step_) throw std::logic_error("turns: finish() without begin()");
    in_step_ = false;
    try {
        if (!out.finite) throw std::runtime_error("turns: non-finite logits");
        return complete(out);
    } catch (...) {
        failed_ = true;
        throw;
    }
}

std::optional<ChunkOutput> Session::complete(const StepOutput& out) {
    const ModelConfig& c = model_.config();
    const bool preroll = engine_chunk_ < settings_.preroll_chunks;
    const bool playing = preroll ? false : due_playing_.front();
    next_token_ = c.turn_slot;
    const int64_t engine_chunk = engine_chunk_++;
    const int64_t ctx_chunk = ctx_chunk_++;
    if (preroll) {
        preroll_tokens_.push_back(out.raw);
        if (engine_chunk_ == settings_.preroll_chunks) chain_.reset_policy().ctx_chunks = int(ctx_chunk_);
        return std::nullopt;
    }
    due_playing_.pop_front();

    ChunkOutput r;
    r.chunk = session_chunk_++;
    r.engine_chunk = engine_chunk;
    r.ctx_chunk = ctx_chunk;
    r.at = chunk_end_seconds(r.chunk);
    r.playing = playing;
    r.step = out;
    r.chain = chain_.step(out.raw, out.probs);
    if (r.chain.reset) {
        // reset_context: a new context starts with the last background token; the audio clock
        // goes on, and the mel window blanks what came before.
        state_.length = 0;
        release_kv(state_, 1);  // the first block stays: the new context starts in it
        next_token_ = c.turn_ids[r.chain.reset->prefix];
        ctx_start_chunk_ = engine_chunk_;
        ctx_chunk_ = 0;
        chain_.on_context_reset(r.chain.reset->prefix);
    }
    return r;
}

}  // namespace sinfer::turns
