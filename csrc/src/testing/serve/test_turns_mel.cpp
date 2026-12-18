// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Turn-detection front end against the golden data (SUROGATE_TURNS_GOLDEN; exit 77 without):
// the static tables (filterbank, Hann window, encoder RoPE table) and every encoder window of
// every golden call, streamed in PCM pieces of 1, 997 and 5120 samples, including the blanking
// after context resets. SUROGATE_TURNS_MODEL adds the calls built from the model's examples/.
// With golden data from the PyTorch release linked here, the filterbank and every window must be
// bit-exact; the tolerances below apply to golden data from another release.
#include "encoder.h"
#include "mel.h"
#include "turns_golden.h"

#include <ATen/Parallel.h>
#include <torch/version.h>

#include <cstdlib>

using namespace sinfer::turns;
using namespace turns_golden;

namespace {

constexpr double kMelTolerance = 1e-5;
constexpr double kFilterbankTolerance = 1e-7;

int failures = 0;

void gate(bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) ++failures;
}

double check_call(const MelTables& tables, const ModelConfig& config, const std::vector<int16_t>& pcm,
                  const json& input, const json& chunks, const at::Tensor& golden_mel, std::size_t piece) {
    StreamingMel mel(tables, config);
    const int preroll = input.at("preroll_chunks").get<int>();
    const std::vector<float> zeros(std::size_t(preroll) * kChunkSamples, 0.0f);
    mel.append(zeros.data(), zeros.size());
    double worst = 0.0;
    int64_t ec = 0;
    auto drain = [&]() {
        while (ec < golden_mel.size(0) && mel.chunk_ready()) {
            const int64_t start = chunks.at(ec).at("ctx_start_chunk").get<int64_t>() * kChunkFrames;
            const at::Tensor w = mel.next_window(start);
            worst = std::max(worst, compare(w, golden_mel[ec]).max_abs);
            ++ec;
        }
    };
    drain();
    std::vector<float> f;
    for (std::size_t at = 0; at < pcm.size(); at += piece) {
        const std::size_t n = std::min(piece, pcm.size() - at);
        f.resize(n);
        for (std::size_t i = 0; i < n; ++i) f[i] = float(pcm[at + i]) / 32768.0f;
        mel.append(f.data(), n);
        drain();
    }
    if (ec != golden_mel.size(0)) {
        std::cout << "  only " << ec << " of " << golden_mel.size(0) << " windows\n";
        return std::numeric_limits<double>::infinity();
    }
    return worst;
}

}  // namespace

int main() {
    const char* golden_env = std::getenv("SUROGATE_TURNS_GOLDEN");
    if (golden_env == nullptr || !*golden_env || !fs::exists(fs::path(golden_env) / "manifest.json")) {
        std::cout << "SUROGATE_TURNS_GOLDEN not set: skipped\n";
        return 77;
    }
    const fs::path golden = golden_env;
    const char* model_env = std::getenv("SUROGATE_TURNS_MODEL");
    const fs::path model = model_env != nullptr ? model_env : "";
    try {
        at::set_num_threads(2);
        const json manifest = read_json(golden / "manifest.json");
        const std::string golden_torch = manifest.at("versions").at("torch").get<std::string>();
        const bool same_torch =
            golden_torch.rfind(std::string(TORCH_VERSION) + "+", 0) == 0 || golden_torch == TORCH_VERSION;
        std::cout << "golden data: torch " << golden_torch << "; this build: torch " << TORCH_VERSION
                  << (same_torch ? " (bit-exact gates)" : " (tolerance gates)") << "\n";
        const ModelConfig config = model.empty() ? ModelConfig{} : ModelConfig::load(model.string());
        const MelTables tables = MelTables::build();

        const Checkpoint statics((golden / "static.safetensors").string());
        const double fb = compare(tables.fb, statics.tensor("mel_fb")).max_abs;
        gate(fb <= kFilterbankTolerance && (!same_torch || fb == 0), "filterbank max abs " + std::to_string(fb));
        gate(at::equal(tables.window, statics.tensor("hann_window")), "Hann window exact");
        const at::Tensor rope = Encoder::rope_table().slice(0, 0, kEncRows).contiguous();
        const at::Tensor want_rope = statics.tensor("enc_freqs_cis_39");
        const double rope_diff = compare(rope, want_rope).max_abs;
        gate(at::equal(rope, want_rope), "encoder RoPE table exact (max abs " + std::to_string(rope_diff) + ")");

        // The windows do not depend on the pass; read the first pass that has the call.
        int calls = 0;
        for (const auto& [name, input] : manifest.at("inputs").items()) {
            fs::path dir;
            for (const char* pass : {"sdpa", "default"}) {
                const fs::path d = golden / pass / (name + "__released");
                if (fs::exists(d / "tensors.safetensors")) {
                    dir = d;
                    break;
                }
            }
            const std::vector<int16_t> pcm = input_pcm(golden, model, name, input);
            if (dir.empty() || pcm.empty()) {
                std::cout << "skip " << name << " (no golden tensors or input audio)\n";
                continue;
            }
            const Checkpoint tensors((dir / "tensors.safetensors").string());
            const at::Tensor golden_mel = tensors.tensor("mel");
            const json chunks = read_json(dir / "chunks.json");
            for (std::size_t piece : {std::size_t(1), std::size_t(997), std::size_t(5120)}) {
                const double worst = check_call(tables, config, pcm, input, chunks, golden_mel, piece);
                gate(worst <= kMelTolerance && (!same_torch || worst == 0), "mel " + name + " pieces of " + std::to_string(piece) + ": " +
                                                 std::to_string(golden_mel.size(0)) + " windows, max abs " +
                                                 std::to_string(worst));
            }
            ++calls;
        }
        gate(calls > 0, "golden calls checked: " + std::to_string(calls));
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    std::cout << (failures ? "FAILED\n" : "turns mel: ok\n");
    return failures ? 1 : 0;
}
