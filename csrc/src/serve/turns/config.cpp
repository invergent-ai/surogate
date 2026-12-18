// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
#include "config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace sinfer::turns {
namespace {
using json = nlohmann::json;

json read_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    try {
        return json::parse(in);
    } catch (const json::exception& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
}

const json& field(const json& doc, const char* key, const std::string& where) {
    if (!doc.is_object() || !doc.contains(key)) {
        throw std::runtime_error("config.json: missing " + where + "." + key);
    }
    return doc.at(key);
}

template <class T>
void expect(const json& doc, const char* key, const T& want, const std::string& where) {
    const json& got = field(doc, key, where);
    if (got != json(want)) {
        throw std::runtime_error("config.json: " + where + "." + key + " is " + got.dump() +
                                 ", this engine serves " + json(want).dump());
    }
}

void expect_number(const json& doc, const char* key, double want, const std::string& where) {
    const json& got = field(doc, key, where);
    if (!got.is_number() || got.get<double>() != want) {
        throw std::runtime_error("config.json: " + where + "." + key + " is " + got.dump() +
                                 ", this engine serves " + json(want).dump());
    }
}

int64_t token_id(const json& doc, const char* key) {
    const json& v = field(doc, key, "turn_detection");
    if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() >= kVocab) {
        throw std::runtime_error(std::string("config.json: turn_detection.") + key + " is not a token id");
    }
    return v.get<int64_t>();
}

int turn_index(const std::string& name) {
    for (int i = 0; i < kTurnClasses; ++i) {
        if (name == kTurnNames[i]) return i;
    }
    throw std::runtime_error("config.json: unknown turn token " + name);
}

}  // namespace

ModelConfig ModelConfig::load(const std::string& dir) {
    namespace fs = std::filesystem;
    const json root = read_json(fs::path(dir) / "config.json");
    expect(root, "model_type", "fish_atd", "");
    expect(root, "tie_word_embeddings", true, "");

    const json& enc = field(root, "audio_encoder_config", "");
    const std::string e = "audio_encoder_config";
    expect(enc, "d_model", kEncDim, e);
    expect(enc, "encoder_attention_heads", kEncHeads, e);
    expect(enc, "encoder_ffn_dim", kEncFfn, e);
    expect(enc, "encoder_layers", kEncLayers, e);
    expect(enc, "downsample_hidden_size", kEncConv, e);
    expect(enc, "num_mel_bins", kMels, e);
    expect(enc, "output_dim", kHidden, e);
    expect(enc, "n_window", kEncBlockFrames / 2, e);
    expect(enc, "pe_mode", "rope", e);
    expect(enc, "attention_segment_mode", "sample", e);
    expect(enc, "max_source_positions", kEncRopePositions, e);
    expect_number(enc, "rope_base", kEncRopeBase, e);
    expect(enc, "scale_embedding", false, e);
    expect(enc, "activation_function", "gelu", e);
    expect(enc, "first_layer_attention_window_size", nullptr, e);
    // [left, 0] with left >= 38 is plain causal attention over the 39 rows of a window.
    const json& win = field(enc, "attention_window_size", e);
    if (!win.is_array() || win.size() != 2 || !win[0].is_number_integer() || win[1] != 0 ||
        !(win[0].get<int>() < 0 || win[0].get<int>() >= kEncRows - 1)) {
        throw std::runtime_error("config.json: audio_encoder_config.attention_window_size " + win.dump() +
                                 " is not causal over a 39-row window");
    }
    if (enc.contains("proj_hidden_dim") && !enc["proj_hidden_dim"].is_null()) {
        expect(enc, "proj_hidden_dim", kEncDim, e);
    }
    expect(enc, "chunk_frames", kWindowFrames, e);
    expect(enc, "chunk_encoder_frames", std::vector<int>{kEncFirstRow, kEncFirstRow + kAudioSlots}, e);

    const json& text = field(root, "text_config", "");
    const std::string t = "text_config";
    expect(text, "hidden_size", kHidden, t);
    expect(text, "num_hidden_layers", kLayers, t);
    expect(text, "intermediate_size", kIntermediate, t);
    expect(text, "num_attention_heads", kHeads, t);
    expect(text, "num_key_value_heads", kKvHeads, t);
    expect(text, "head_dim", kHeadDim, t);
    expect(text, "hidden_act", "silu", t);
    expect(text, "attention_bias", false, t);
    expect(text, "attn_output_gate", true, t);
    expect(text, "use_qk_norm", true, t);
    expect(text, "layernorm_zero_centered_gamma", true, t);
    expect(text, "rotary_interleaved", false, t);
    expect(text, "linear_num_key_heads", kLinKeyHeads, t);
    expect(text, "linear_num_value_heads", kLinValueHeads, t);
    expect(text, "linear_key_head_dim", kLinKeyDim, t);
    expect(text, "linear_value_head_dim", kLinValueDim, t);
    expect(text, "linear_conv_kernel_dim", kConvKernel, t);
    expect(text, "vocab_size", kVocab, t);
    expect_number(text, "rms_norm_eps", kRmsEps, t);
    const json& rope = field(text, "rope_parameters", t);
    expect_number(rope, "rope_theta", kRopeTheta, t + ".rope_parameters");
    expect_number(rope, "partial_rotary_factor", double(kRotaryDim) / kHeadDim, t + ".rope_parameters");
    expect(rope, "rope_type", "default", t + ".rope_parameters");
    const json& types = field(text, "layer_types", t);
    if (!types.is_array() || types.size() != size_t(kLayers)) {
        throw std::runtime_error("config.json: text_config.layer_types must list 32 layers");
    }
    for (int i = 0; i < kLayers; ++i) {
        const char* want = is_attention_layer(i) ? "full_attention" : "linear_attention";
        if (types[i] != want) {
            throw std::runtime_error("config.json: text_config.layer_types[" + std::to_string(i) + "] is " +
                                     types[i].dump() + ", this engine serves " + want);
        }
    }

    const json& td = field(root, "turn_detection", "");
    const std::string d = "turn_detection";
    expect(td, "tokens_per_chunk", kTokensPerChunk, d);
    expect(td, "audio_slots_per_chunk", kAudioSlots, d);
    expect(td, "chunk_frames", kWindowFrames, d);
    expect(td, "chunk_encoder_frames", std::vector<int>{kEncFirstRow, kEncFirstRow + kAudioSlots}, d);
    expect(td, "max_chunks", kMaxChunks, d);

    ModelConfig c;
    const json& names = field(td, "turn_token_names", d);
    const json& ids = field(td, "turn_token_ids", d);
    if (!names.is_array() || !ids.is_array() || names.size() != kTurnClasses || ids.size() != kTurnClasses) {
        throw std::runtime_error("config.json: turn_detection needs 8 turn token names and ids");
    }
    for (int i = 0; i < kTurnClasses; ++i) {
        if (turn_index(names[i].get<std::string>()) != i) {
            throw std::runtime_error("config.json: turn_detection.turn_token_names is not in the released order");
        }
        if (!ids[i].is_number_integer() || ids[i].get<int64_t>() < 0 || ids[i].get<int64_t>() >= kVocab) {
            throw std::runtime_error("config.json: turn_detection.turn_token_ids holds a non-token");
        }
        c.turn_ids[i] = ids[i].get<int64_t>();
    }
    c.turn_slot = token_id(td, "turn_slot_token_id");
    c.audio_start = token_id(td, "audio_start_token_id");
    c.audio_pad = token_id(td, "audio_pad_token_id");
    c.audio_end = token_id(td, "audio_end_token_id");
    const json& states = field(td, "state_token_ids", d);
    for (const char* key : {"playing", "idle"}) {
        const json& v = field(states, key, d + ".state_token_ids");
        if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() >= kVocab) {
            throw std::runtime_error(std::string("config.json: turn_detection.state_token_ids.") + key);
        }
    }
    c.playing = states["playing"].get<int64_t>();
    c.idle = states["idle"].get<int64_t>();
    if (td.contains("preroll_chunks")) c.preroll_chunks = td["preroll_chunks"].get<int>();

    // The reference engine prefers mel_calibration.json, then turn_detection.mel_calibration.
    json cal;
    if (fs::is_regular_file(fs::path(dir) / "mel_calibration.json")) {
        cal = read_json(fs::path(dir) / "mel_calibration.json");
    } else if (td.contains("mel_calibration")) {
        cal = td["mel_calibration"];
    }
    if (!cal.is_null()) {
        const std::string m = "mel_calibration";
        expect(cal, "sample_rate", kSampleRate, m);
        expect(cal, "n_fft", kFft, m);
        expect(cal, "win_length", kFft, m);
        expect(cal, "hop_length", kHop, m);
        expect(cal, "n_mels", kMels, m);
        expect(cal, "center", false, m);
        expect_number(cal, "f_min", 0.0, m);
        expect_number(cal, "f_max", kSampleRate / 2.0, m);
        c.mel_floor = field(cal, "floor", m).get<double>();
        if (cal.contains("norm_offset")) c.mel_offset = cal["norm_offset"].get<double>();
        if (cal.contains("norm_scale")) c.mel_scale = cal["norm_scale"].get<double>();
        if (!std::isfinite(c.mel_floor) || !std::isfinite(c.mel_offset) || !(c.mel_scale > 0.0)) {
            throw std::runtime_error("config.json: mel_calibration holds a non-finite floor or scale");
        }
    }

    if (td.contains("decode_defaults")) {
        const json& dd = td["decode_defaults"];
        auto num = [&](const char* key, double& out) { if (dd.contains(key)) out = dd[key].get<double>(); };
        auto integer = [&](const char* key, int& out) { if (dd.contains(key)) out = dd[key].get<int>(); };
        num("theta", c.theta);
        num("theta_ev", c.theta_ev);
        integer("tol", c.tol);
        integer("k_confirm", c.k_confirm);
        integer("max_silent_chunks", c.max_silent_chunks);
        integer("confirm_extra_chunks", c.confirm_extra_chunks);
        integer("soft_reset_chunks", c.soft_reset_chunks);
        integer("hard_reset_chunks", c.hard_reset_chunks);
        integer("reset_quiet_chunks", c.reset_quiet_chunks);
        if (dd.contains("voice_rearm")) {
            c.voice_rearm.clear();
            for (const auto& name : dd["voice_rearm"]) c.voice_rearm.push_back(turn_index(name.get<std::string>()));
        }
    }
    c.hard_reset_chunks = std::min(c.hard_reset_chunks, kMaxChunks);
    return c;
}

}  // namespace sinfer::turns
