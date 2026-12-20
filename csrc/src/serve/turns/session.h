// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The shared model (weights on one device) and one call's streaming session: the audio clock
// with its preroll, the 320 ms chunk schedule, the per-chunk `playing` state, the model step,
// the decode chain and context resets, as the reference streaming engine runs them.
#pragma once
#include "config.h"
#include "decode_chain.h"
#include "encoder.h"
#include "lm.h"
#include "mel.h"
#include "weights.h"

#include <ATen/ATen.h>

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>

namespace sinfer::turns {

class StepGraphs;

struct StepTrace {
    EncoderTrace encoder;
    LmTrace lm;
    at::Tensor window, embeds;  // [128, 300] fp32 CPU; [8, 2560] bf16
    std::array<int64_t, kTokensPerChunk> ids{};
};

struct StepOutput {
    std::array<double, kTurnClasses> logits{};  // bf16 values
    Probs probs{};                              // softmax in fp32, rounded to 5 decimals
    int raw = 0;                                // argmax (first maximum)
    bool finite = true;                         // every logit is finite
};

/// One call's chunk for a step: its normalised window [128, 300] fp32 on the CPU, its 8 input
/// ids and its context.
struct StepInput {
    at::Tensor window;
    std::array<int64_t, kTokensPerChunk> ids{};
    LmState* state = nullptr;
};

class Model {
public:
    /// Loads `dir` (config.json + safetensors) onto `device`.
    Model(const std::string& dir, const at::Device& device);
    // Sessions hold references into the model.
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const ModelConfig& config() const { return config_; }
    const MelTables& mel_tables() const { return mel_; }
    const Encoder& encoder() const { return *encoder_; }
    const LanguageModel& lm() const { return *lm_; }
    const at::Device& device() const { return device_; }
    std::size_t weight_bytes() const { return weight_bytes_; }

    /// One engine chunk: the normalised window and the 8 input ids through the encoder and the LM.
    StepOutput run(const at::Tensor& window, const std::array<int64_t, kTokensPerChunk>& ids, LmState& state,
                   StepTrace* trace = nullptr) const;

    /// One engine chunk for each of several calls in one step (LanguageModel::step's batch
    /// rules). A row whose logits are not finite has `finite` false. `trace` receives row 0's
    /// tensors (the encoder's: every row's). With `graphs` (captured on the current stream), the
    /// step replays them where they cover it, with the same arithmetic; never with a trace.
    std::vector<StepOutput> run_batch(const std::vector<StepInput>& inputs, StepTrace* trace = nullptr,
                                      StepGraphs* graphs = nullptr) const;

private:
    at::Device device_;
    ModelConfig config_;
    MelTables mel_;
    std::unique_ptr<Encoder> encoder_;
    std::unique_ptr<LanguageModel> lm_;
    std::size_t weight_bytes_ = 0;
};

struct SessionSettings {
    ChainSettings chain;
    int preroll_chunks = 4;
};

/// A call's state after the preroll chunks whose windows hold the preroll's silence only: all
/// but the last, whose window reaches 15 ms into the caller's audio. Computed once (one call a
/// step) and copied into each new call's context slot in place of those chunks: bit for bit the
/// state the call computes alone. Valid for the model and the settings' preroll and initial
/// state it was made with; a session with others computes its preroll.
struct PrerollStart {
    const Model* model = nullptr;
    int preroll_chunks = 0;
    int64_t first_token = 0;  // the first chunk's leading id (the chain's initial state)
    int64_t chunks = 0;       // the engine chunks it holds
    LmState state;            // their context, in a pool of its own (chunks x 8 tokens) of the calls' K/V dtype
    StreamingMel mel;         // the audio clock after them, the preroll's silence appended
    std::deque<int> tokens;   // their raw tokens
    int64_t next_token = 0;
};

/// What one session chunk produced.
struct ChunkOutput {
    int64_t chunk = 0;         // session chunk (the caller's clock)
    int64_t engine_chunk = 0;  // including the preroll
    int64_t ctx_chunk = 0;     // chunk index inside the current context
    double at = 0.0;           // seconds of caller audio at which the chunk was final (3 decimals)
    bool playing = false;
    StepOutput step;
    ChainResult chain{};
};

class Session {
public:
    /// `state` must hold the context of `settings.chain.hard_reset_chunks` chunks. With `start`
    /// made for the model, the settings and the state's K/V dtype (see PrerollStart), the session
    /// begins after its chunks. The state takes K/V blocks from its pool as its context grows,
    /// and gives back all but the first when the context resets (KvPoolEmpty when none is free).
    Session(const Model& model, const SessionSettings& settings, LmState& state, const PrerollStart* start = nullptr);

    /// The preroll start for `settings` and K/V stored as `kv_dtype` (one call a step, on the
    /// current stream); none when the preroll has fewer than two chunks. `kv_dtype` must be the
    /// pool's: a start of another dtype does not fit, and every call then runs its own preroll. Its
    /// default is the reference's storage, not the server's (kDefaultKvDtype).
    static std::shared_ptr<const PrerollStart> preroll_start(const Model& model, const SessionSettings& settings,
                                                             KvDtype kv_dtype = KvDtype::BFloat16);
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    /// Caller audio: 16 kHz mono PCM16.
    void append_pcm16(const int16_t* samples, std::size_t count);
    /// The assistant's audio is heard from now on (true) or not (false). A chunk takes the state
    /// in force when its last sample arrived.
    void set_playing(bool playing) { playing_ = playing; }

    /// An engine chunk (preroll or a session chunk) is ready to run.
    bool due() const;
    /// Session chunks ready to run.
    int64_t chunks_due() const { return int64_t(due_playing_.size()); }
    /// Runs the next engine chunk. Returns the session chunk's output, or nothing for a preroll
    /// chunk. `trace` (tests) receives the step's intermediate tensors. After a step has thrown,
    /// the session's clock and context are inconsistent, and every later step throws.
    std::optional<ChunkOutput> step(StepTrace* trace = nullptr);

    /// step() in two halves, for a step shared with other calls: begin() gives the chunk's
    /// input, with the K/V blocks it needs taken (KvPoolEmpty if the pool has none free), finish()
    /// takes its output. Between them the session takes no other step; abort() marks it failed
    /// when the shared step threw.
    StepInput begin();
    std::optional<ChunkOutput> finish(const StepOutput& out);
    void abort();

    int64_t caller_samples() const { return caller_samples_; }
    int64_t engine_chunk() const { return engine_chunk_; }
    const std::deque<int>& preroll_tokens() const { return preroll_tokens_; }

private:
    struct NoCapacityCheck {};
    Session(const Model& model, const SessionSettings& settings, LmState& state, const PrerollStart* start,
            NoCapacityCheck);
    std::optional<ChunkOutput> complete(const StepOutput& out);
    const Model& model_;
    SessionSettings settings_;
    LmState& state_;
    StreamingMel mel_;
    DecodeChain chain_;
    int64_t caller_samples_ = 0;
    int64_t engine_chunk_ = 0, ctx_chunk_ = 0, ctx_start_chunk_ = 0, session_chunk_ = 0, chunks_final_ = 0;
    int64_t next_token_;
    bool playing_ = false;
    bool failed_ = false;
    bool in_step_ = false;
    std::deque<bool> due_playing_;  // `playing` of each session chunk that became final
    std::deque<int> preroll_tokens_;
};

/// Seconds of caller audio at which session chunk `chunk` is final, rounded to 3 decimals.
double chunk_end_seconds(int64_t chunk);

/// A CUDA ordinal ("0", "7"); loads the installed PyTorch's libtorch_cuda.so first. "cpu" is
/// refused: the reference computes in FP32 there, the engine in BF16.
at::Device select_device(const std::string& spec);

/// The reference's numerics: no TF32 in cuBLAS or cuDNN, fp32 matmul at full precision.
void pin_numerics();

}  // namespace sinfer::turns
