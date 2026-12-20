// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Realtime1-Mini-ATD (Fish Audio) turn detection: fixed geometry and the values read from the
// checkpoint's config.json. The port is written for exactly this architecture; load() refuses a
// config.json that describes anything else.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace sinfer::turns {

// Audio clock and log-mel front end.
inline constexpr int kSampleRate = 16000;
inline constexpr int kFft = 400;
inline constexpr int kHop = 160;
inline constexpr int kFreqs = kFft / 2 + 1;  // 201
inline constexpr int kMels = 128;
inline constexpr int kChunkFrames = 32;
inline constexpr int kChunkSamples = kChunkFrames * kHop;  // 5120 = 320 ms
inline constexpr int kOverhang = kFft - kHop;              // 240
inline constexpr int kChunkWindowSamples = kChunkSamples + kOverhang;  // 5360: one chunk's 32 frames
inline constexpr int kWindowFrames = 300;                  // encoder input per chunk
inline constexpr int kWindowChunks = (kWindowFrames + kChunkFrames - 1) / kChunkFrames + 1;  // 11

// Audio encoder.
inline constexpr int kEncBlocks = 3;        // 300 frames = 3 blocks of 100
inline constexpr int kEncBlockFrames = 100;
inline constexpr int kEncConv = 480;
inline constexpr int kEncRowsPerBlock = 13;
inline constexpr int kEncRows = kEncBlocks * kEncRowsPerBlock;  // 39
inline constexpr int kEncFirstRow = 35;     // rows 35..38 are the chunk's 4 audio slots
inline constexpr int kAudioSlots = 4;
inline constexpr int kEncDim = 1280;
inline constexpr int kEncHeads = 20;
inline constexpr int kEncHeadDim = 64;
inline constexpr int kEncFfn = 5120;
inline constexpr int kEncLayers = 32;
inline constexpr int kEncRopePositions = 32000;  // max_source_positions: the RoPE table size
inline constexpr double kEncRopeBase = 10000.0;

// Language model (Qwen3.5-style hybrid: Gated DeltaNet x3, gated GQA attention x1).
inline constexpr int kHidden = 2560;
inline constexpr int kLayers = 32;
inline constexpr int kFullAttentionInterval = 4;  // layers 3, 7, ..., 31
inline constexpr int kAttentionLayers = kLayers / kFullAttentionInterval;
inline constexpr int kLinearLayers = kLayers - kAttentionLayers;
inline constexpr int kIntermediate = 9216;
inline constexpr int kHeads = 16;
inline constexpr int kKvHeads = 4;
inline constexpr int kHeadDim = 256;
inline constexpr int kRotaryDim = 64;  // partial_rotary_factor 0.25
inline constexpr double kRopeTheta = 10000000.0;
inline constexpr int kLinKeyHeads = 16;
inline constexpr int kLinValueHeads = 32;
inline constexpr int kLinKeyDim = 128;
inline constexpr int kLinValueDim = 128;
/// The tied embedding table: only the rows embed() can see are loaded.
inline constexpr const char* kEmbedTable = "model.language_model.embed_tokens.weight";
inline constexpr int kConvKernel = 4;
inline constexpr int kConvDim = 2 * kLinKeyHeads * kLinKeyDim + kLinValueHeads * kLinValueDim;  // 8192
inline constexpr double kRmsEps = 1e-6;
inline constexpr int64_t kVocab = 252288;
inline constexpr int kTokensPerChunk = 8;  // [next, audio_start, pad x4, audio_end, state]
inline constexpr int kMaxChunks = 2000;    // turn_detection.max_chunks: the context ceiling

/// How the attention layers' keys and values are stored. Fp8E4M3: e4m3 values, each (token, KV
/// head) row of 256 with a power-of-two scale (bf16) that puts its largest magnitude in (224, 448];
/// reading them back multiplies exactly, so e4m3's rounding is the only change.
enum class KvDtype { BFloat16, Fp8E4M3 };

/// K/V is held in blocks of 64 chunks (512 tokens) for every attention layer, handed to the calls
/// on demand.
inline constexpr int64_t kKvBlockChunks = 64;
inline constexpr int64_t kKvBlockTokens = kKvBlockChunks * kTokensPerChunk;
/// The K/V storage of `--kv-cache-dtype auto`. FP8: it holds about twice the calls of BF16 in the
/// same memory, and its steps take about as long (2 % longer at 53 calls on an RTX 5090). It changes
/// the top token of about 0.1 % of the chunks, all at logit near-ties, and no event outside the
/// tests' near-tie classes (test_turns_model's kv_fp8_fidelity). BF16 is the reference's storage:
/// with it, a call in steps of its own gives the reference's results bit for bit.
inline constexpr KvDtype kDefaultKvDtype = KvDtype::Fp8E4M3;
/// K/V blocks a context of `tokens` tokens holds.
inline constexpr int64_t kv_blocks_for(int64_t tokens) { return (tokens + kKvBlockTokens - 1) / kKvBlockTokens; }

inline constexpr bool is_attention_layer(int layer) {
    return layer % kFullAttentionInterval == kFullAttentionInterval - 1;
}

/// Samples of the continuous audio clock at which 0-based chunk `chunk` has all 32 frames final.
inline constexpr int64_t chunk_available_at_samples(int64_t chunk) {
    return (int64_t(kChunkFrames) * (chunk + 1) - 1) * kHop + kFft;
}

/// Turn token classes, in the order of turn_detection.turn_token_names.
enum Turn : int {
    kSilent = 0,      // <|background_user_silent|>
    kSpeak = 1,       // <|background_user_speak|>
    kThirdParty = 2,  // <|background_third_party|>
    kTaken = 3,       // <|user_turn_taken|>
    kBackchannel = 4, // <|user_backchannel|>
    kEager = 5,       // <|user_turn_end_eager|>
    kResumed = 6,     // <|user_turn_resumed|>
    kEnd = 7,         // <|user_turn_end|>
};
inline constexpr int kTurnClasses = 8;
inline constexpr std::array<const char*, kTurnClasses> kTurnNames = {
    "<|background_user_silent|>", "<|background_user_speak|>", "<|background_third_party|>",
    "<|user_turn_taken|>", "<|user_backchannel|>", "<|user_turn_end_eager|>",
    "<|user_turn_resumed|>", "<|user_turn_end|>"};

struct ModelConfig {
    std::array<int64_t, kTurnClasses> turn_ids{};
    int64_t turn_slot = 0, audio_start = 0, audio_pad = 0, audio_end = 0, playing = 0, idle = 0;
    double mel_floor = -6.558402478694916, mel_offset = 4.0, mel_scale = 4.0;
    // turn_detection.decode_defaults
    double theta = 0.6, theta_ev = 0.2;
    int tol = 2;
    std::vector<int> voice_rearm{kEager};
    int k_confirm = 2, max_silent_chunks = 6, confirm_extra_chunks = 1;
    int soft_reset_chunks = 906, hard_reset_chunks = 2000, reset_quiet_chunks = 6;
    int preroll_chunks = 4;

    /// Reads `dir`/config.json (and `dir`/mel_calibration.json when present, as the reference
    /// engine does). Throws std::runtime_error naming the first field that differs from the
    /// geometry above.
    static ModelConfig load(const std::string& dir);
};

}  // namespace sinfer::turns
