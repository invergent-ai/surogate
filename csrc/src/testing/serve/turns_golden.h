// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Reading the turn-detection golden data written by scripts/serve_turns_reference.py:
//   manifest.json, static.safetensors, inputs/<input>.s16 (PCM16 of the generated inputs),
//   <pass>/<input>__<chain>/{rows.jsonl, chunks.json, tensors.safetensors, state_ec*.safetensors}.
// Inputs taken from the model's examples/ (Fish's sample WAVs) are read from the model directory.
#pragma once
#include "config.h"
#include "weights.h"

#include <ATen/ATen.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace turns_golden {
namespace fs = std::filesystem;
using json = nlohmann::json;

inline json read_json(const fs::path& p) {
    std::ifstream in(p);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    return json::parse(in);
}

inline std::vector<json> read_jsonl(const fs::path& p) {
    std::ifstream in(p);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    std::vector<json> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) rows.push_back(json::parse(line));
    }
    return rows;
}

// 16 kHz mono PCM16 WAV (the format of the model's sample files).
inline std::vector<int16_t> read_wav_pcm16(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto u32 = [&](std::size_t at) { uint32_t v; std::memcpy(&v, bytes.data() + at, 4); return v; };
    auto u16 = [&](std::size_t at) { uint16_t v; std::memcpy(&v, bytes.data() + at, 2); return v; };
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) || std::memcmp(bytes.data() + 8, "WAVE", 4)) {
        throw std::runtime_error(p.string() + " is not a WAV file");
    }
    bool format_ok = false;
    for (std::size_t at = 12; at + 8 <= bytes.size();) {
        const uint32_t size = u32(at + 4);
        if (!std::memcmp(bytes.data() + at, "fmt ", 4)) {
            format_ok = u16(at + 8) == 1 && u16(at + 10) == 1 && u32(at + 12) == 16000 && u16(at + 22) == 16;
        } else if (!std::memcmp(bytes.data() + at, "data", 4)) {
            if (!format_ok) throw std::runtime_error(p.string() + " is not 16 kHz mono PCM16");
            std::vector<int16_t> pcm(size / 2);
            std::memcpy(pcm.data(), bytes.data() + at + 8, pcm.size() * 2);
            return pcm;
        }
        at += 8 + size + (size & 1);
    }
    throw std::runtime_error(p.string() + " has no data chunk");
}

inline std::vector<int16_t> read_s16(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<int16_t> pcm(bytes.size() / 2);
    std::memcpy(pcm.data(), bytes.data(), pcm.size() * 2);
    return pcm;
}

/// The PCM16 of a golden input, or an empty vector when it is not available.
inline std::vector<int16_t> input_pcm(const fs::path& golden, const fs::path& model, const std::string& name,
                                      const json& input) {
    const std::string source = input.value("source", "");
    if (source.rfind("examples/", 0) == 0) {
        const fs::path wav = model / source;
        return model.empty() || !fs::exists(wav) ? std::vector<int16_t>{} : read_wav_pcm16(wav);
    }
    const fs::path s16 = golden / "inputs" / (name + ".s16");
    return fs::exists(s16) ? read_s16(s16) : std::vector<int16_t>{};
}

/// `playing` per session chunk.
inline std::vector<bool> playing_chunks(const json& input) {
    std::vector<bool> playing(input.at("session_chunks").get<std::size_t>(), false);
    for (const auto& k : input.at("playing_chunks")) playing.at(k.get<std::size_t>()) = true;
    return playing;
}

struct Stat {
    double max_abs = 0.0, rel_l2 = 0.0, cosine = 1.0;
};

inline Stat compare(const at::Tensor& got_in, const at::Tensor& want_in) {
    const at::Tensor got = got_in.to(at::kCPU).to(at::kDouble).flatten();
    const at::Tensor want = want_in.to(at::kCPU).to(at::kDouble).flatten();
    if (got.numel() != want.numel()) throw std::runtime_error("compare: element counts differ");
    Stat s;
    s.max_abs = (got - want).abs().max().item<double>();
    const double norm = want.norm().item<double>();
    s.rel_l2 = (got - want).norm().item<double>() / (norm > 0 ? norm : 1.0);
    const double denom = got.norm().item<double>() * norm;
    s.cosine = denom > 0 ? (got * want).sum().item<double>() / denom : 1.0;
    return s;
}

}  // namespace turns_golden
