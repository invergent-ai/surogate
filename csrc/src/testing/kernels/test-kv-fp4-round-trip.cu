// The trainer's K/V FP4 round trip (kernels/kv_fp4_round_trip.cu) against the reference runtime's own output:
// golden vectors written by SGLang's rope_tail_fake_quant_fp4(compressed_kv=True) (file layout: u64 count, count BF16
// inputs, count BF16 outputs; generated for 4,096 tokens x 2 heads x 256), the same file the serving engine's kernel
// matches bit for bit. Set SUROGATE_KV_FP4_GOLDEN to its path; without it only
// the hand-made cases run. The query heads of a fused QKV row must pass unchanged.
#include <catch2/catch_test_macros.hpp>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#include "kernels/kernels.h"

namespace {

std::uint16_t bits(nv_bfloat16 v) {
    std::uint16_t b;
    std::memcpy(&b, &v, 2);
    return b;
}

nv_bfloat16 from_bits(std::uint16_t b) {
    nv_bfloat16 v;
    std::memcpy(&v, &b, 2);
    return v;
}

// Runs the kernel on rows of [q_channels query values | kv values] and returns the rows.
std::vector<std::uint16_t> run(const std::vector<std::uint16_t>& rows, long n_rows, int q_channels, int kv_channels) {
    const int row_channels = q_channels + kv_channels;
    nv_bfloat16* d = nullptr;
    REQUIRE(cudaMalloc(&d, rows.size() * 2) == cudaSuccess);
    REQUIRE(cudaMemcpy(d, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    kv_fp4_round_trip(d, n_rows, row_channels, q_channels, kv_channels, nullptr);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<std::uint16_t> out(rows.size());
    REQUIRE(cudaMemcpy(out.data(), d, rows.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    cudaFree(d);
    return out;
}

}  // namespace

TEST_CASE("kv_fp4_round_trip: hand-made blocks", "[kv_fp4]") {
    // amax 6 -> scale 1: FP4 values stay, ties round half to even.
    const float in[16] = {6, 5, 3.5f, 2.5f, 1.75f, 1.25f, .75f, .25f, -5, -3.5f, -1.75f, -.25f, 0, 0, 0, 0};
    const float want[16] = {6, 4, 4, 2, 2, 1, 1, 0, -4, -4, -2, 0, 0, 0, 0, 0};
    std::vector<std::uint16_t> row(32);
    for (int i = 0; i < 16; ++i) row[i] = bits(__float2bfloat16(100.0f + i));  // query values
    for (int i = 0; i < 16; ++i) row[16 + i] = bits(__float2bfloat16(in[i]));
    const auto out = run(row, 1, 16, 16);
    for (int i = 0; i < 16; ++i) CHECK(out[i] == row[i]);
    for (int i = 0; i < 16; ++i) CHECK(__bfloat162float(from_bits(out[16 + i])) == want[i]);
    // A zero block stays zero.
    std::vector<std::uint16_t> zero(32, 0);
    const auto z = run(zero, 1, 16, 16);
    for (auto v : z) CHECK(v == 0);
}

TEST_CASE("kv_fp4_round_trip: SGLang golden vectors, bit for bit", "[kv_fp4]") {
    const char* path = std::getenv("SUROGATE_KV_FP4_GOLDEN");
    if (path == nullptr) {
        SKIP("SUROGATE_KV_FP4_GOLDEN not set");
    }
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    std::uint64_t count = 0;
    f.read(reinterpret_cast<char*>(&count), 8);
    REQUIRE(count == 4096ull * 512ull);
    std::vector<std::uint16_t> x(count), want(count);
    f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(count * 2));
    f.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(count * 2));
    REQUIRE(f.good());
    // Fused rows: 3 query heads x 256 (random), then the golden 2 x 256 K/V values of the token.
    const long tokens = 4096;
    const int q_channels = 3 * 256, kv_channels = 512;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> any(0, 0x7f7f);
    std::vector<std::uint16_t> rows(static_cast<std::size_t>(tokens) * (q_channels + kv_channels));
    for (long t = 0; t < tokens; ++t) {
        std::uint16_t* r = rows.data() + t * (q_channels + kv_channels);
        for (int i = 0; i < q_channels; ++i) r[i] = static_cast<std::uint16_t>(any(rng));
        std::memcpy(r + q_channels, x.data() + t * kv_channels, kv_channels * 2);
    }
    const auto out = run(rows, tokens, q_channels, kv_channels);
    long q_diff = 0, kv_diff = 0;
    for (long t = 0; t < tokens; ++t) {
        const std::uint16_t* r = rows.data() + t * (q_channels + kv_channels);
        const std::uint16_t* o = out.data() + t * (q_channels + kv_channels);
        for (int i = 0; i < q_channels; ++i) q_diff += o[i] != r[i];
        for (int i = 0; i < kv_channels; ++i) kv_diff += o[q_channels + i] != want[t * kv_channels + i];
    }
    CHECK(q_diff == 0);
    CHECK(kv_diff == 0);
}
