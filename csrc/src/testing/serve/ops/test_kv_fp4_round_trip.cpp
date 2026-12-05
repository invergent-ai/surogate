// ops::kv_fp4_round_trip against the reference arithmetic, bit for bit:
//  (1) a CPU transcription of the formula in api/ops/kv_fp4_round_trip.h on edge cases (zero
//      blocks, ties of the E2M1 grid, scales at the 2^-9 floor and the 448 cap, signed values)
//      and on random K/V-like rows;
//  (2) when SUROGATE_KV_FP4_GOLDEN names a file, golden vectors written by the reference runtime's own
//      function (u64 count, count BF16 inputs, count BF16 outputs, little-endian).
#include "api/ops/kv_fp4_round_trip.h"
#include "core/device.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

namespace {

// E4M3FN round to nearest, ties to even, for 2^-9 <= x <= 448 (the only range the op sees).
float e4m3_rne(float x) {
    float best = 0.0F;
    double best_err = 1e30;
    int best_code = 0;
    for (int code = 0; code < 0x7F; ++code) { // positive finite codes; 0x7F is NaN
        const int e = code >> 3, m = code & 7;
        const double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
        const double err = std::fabs(v - static_cast<double>(x));
        if (err < best_err || (err == best_err && (code & 1) == 0)) {
            best_err = err; best = static_cast<float>(v); best_code = code;
        }
    }
    (void)best_code;
    return best;
}

std::vector<std::uint16_t> reference(const std::vector<std::uint16_t>& in) {
    std::vector<std::uint16_t> out(in.size());
    const float sixth = static_cast<float>(1.0 / 6.0);
    for (std::size_t b = 0; b < in.size(); b += 16) {
        float v[16];
        float amax = 0.0F;
        bool nan = false;
        for (int i = 0; i < 16; ++i) {
            v[i] = bf16_to_f32(in[b + i]);
            amax = std::fmax(amax, std::fabs(v[i]));
            nan = nan || std::isnan(v[i]);
        }
        if (nan) { // the reference's amax propagates a NaN to the whole block
            for (int i = 0; i < 16; ++i) { out[b + i] = 0x7FC0; }
            continue;
        }
        volatile float product = amax * sixth;
        float scale = std::fmin(std::fmax(static_cast<float>(product), std::ldexp(1.0F, -9)), 448.0F);
        scale = e4m3_rne(scale);
        for (int i = 0; i < 16; ++i) {
            volatile float quotient = v[i] / scale;
            float s = std::fmin(std::fmax(static_cast<float>(quotient), -6.0F), 6.0F);
            const float mag = std::fabs(s);
            const float step = mag < 2.0F ? 0.5F : (mag < 4.0F ? 1.0F : 2.0F);
            const float sgn = s > 0.0F ? 1.0F : (s < 0.0F ? -1.0F : 0.0F);
            const float q = std::nearbyint(mag / step) * step * sgn;
            out[b + i] = f32_to_bf16(q * scale);
        }
    }
    return out;
}

std::vector<std::uint16_t> run(const std::vector<std::uint16_t>& in, int head_dim) {
    DeviceBuffer d = to_device(in);
    Tensor x(d.p, DType::BF16, {head_dim, static_cast<std::int32_t>(in.size() / head_dim)});
    ops::kv_fp4_round_trip(x, nullptr);
    cuda_synchronize();
    return from_device<std::uint16_t>(d, in.size());
}

int compare(const char* label, const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& want,
            const std::vector<std::uint16_t>& in) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const bool both_nan = (got[i] & 0x7FFF) > 0x7F80 && (want[i] & 0x7FFF) > 0x7F80;
        if (got[i] != want[i] && !(((got[i] | want[i]) & 0x7FFF) == 0) && !both_nan) { // +0 / -0 equal
            if (bad < 8) {
                std::printf("  %s[%zu]: in %g got %g want %g\n", label, i, bf16_to_f32(in[i]),
                            bf16_to_f32(got[i]), bf16_to_f32(want[i]));
            }
            ++bad;
        }
    }
    std::printf("%s: %zu values, %zu differ -> %s\n", label, got.size(), bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

} // namespace

int main() {
    if (cuda_unavailable()) { std::puts("SKIP: no CUDA device"); return 77; }
    int failures = 0;
    // (1a) edge cases, one block each, head width 32 so blocks never cross a row.
    std::vector<float> edge;
    auto block = [&](std::initializer_list<float> v) {
        std::vector<float> b(v); b.resize(16, 0.0F); edge.insert(edge.end(), b.begin(), b.end());
    };
    block({});                                               // zero block stays zero
    block({6.0F, 5.0F, 3.5F, 2.5F, 1.75F, 1.25F, 0.75F, 0.25F, -5.0F, -3.5F, -1.75F, -0.25F}); // grid ties
    block({1e-6F, -1e-6F, 3e-5F});                           // scale at the 2^-9 floor
    block({4000.0F, -3000.0F, 2700.0F, 1.0F});               // scale capped at 448
    block({0.1F, 0.2F, 0.3F, 0.7F, -0.9F, 1.1F, 13.0F});
    block({-0.0F, 0.0F, -2.0F, 2.0F});
    block({1.0F, std::nanf(""), 3.0F});                     // a NaN poisons its block
    while (edge.size() % 32) { edge.push_back(0.0F); }
    std::vector<std::uint16_t> edge_bits(edge.size());
    for (std::size_t i = 0; i < edge.size(); ++i) { edge_bits[i] = f32_to_bf16(edge[i]); }
    failures += compare("edge", run(edge_bits, 32), reference(edge_bits), edge_bits);

    // (1b) random rows shaped like Qwen4's K/V: head 256, 2 heads, 300 columns; scales spread.
    std::mt19937 rng(20261204);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> spread(-12.0F, 6.0F);
    std::vector<std::uint16_t> rows(256 * 2 * 300);
    for (std::size_t i = 0; i < rows.size(); i += 16) {
        const float scale = std::exp2(spread(rng));
        for (int j = 0; j < 16; ++j) { rows[i + j] = f32_to_bf16(normal(rng) * scale); }
    }
    failures += compare("random 256x2x300", run(rows, 256), reference(rows), rows);

    // (2) golden vectors from the reference runtime's function.
    // SUROGATE_KV_FP4_GOLDEN, the trainer test's name for the same file (KV_FP4_GOLDEN also accepted).
    const char* golden = std::getenv("SUROGATE_KV_FP4_GOLDEN");
    if (golden == nullptr) { golden = std::getenv("KV_FP4_GOLDEN"); }
    if (const char* path = golden) {
        std::ifstream file(path, std::ios::binary);
        std::uint64_t count = 0;
        file.read(reinterpret_cast<char*>(&count), sizeof(count));
        std::vector<std::uint16_t> in(count), want(count);
        file.read(reinterpret_cast<char*>(in.data()), static_cast<std::streamsize>(count * 2));
        file.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(count * 2));
        if (!file || count == 0 || count % 256) {
            std::printf("golden: cannot read %s\n", path);
            ++failures;
        } else {
            failures += compare("golden (reference runtime)", run(in, 256), want, in);
            failures += compare("cpu transcription vs golden", reference(in), want, in);
        }
    } else {
        std::puts("golden: SUROGATE_KV_FP4_GOLDEN not set (reference-runtime vectors not checked)");
    }
    std::puts(failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
