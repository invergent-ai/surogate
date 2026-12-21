// NemoChonk-Nano routed-expert adapters (targets/nemochonk/impl/kernels.cu), on a GPU (skipped without one).
//
// 1. experts_up_raw then clamped_relu2 equals experts_up bit for bit, at the GEMV tile (decode / verify widths) and the
//    tensor-core tile (prompt widths): an adapter round with a zero delta computes the base model's h.
// 2. experts_lora adds B_e (A_e x) for every sorted pair against a host reference: the up part (gather: x = z of the
//    pair's token, BF16 output rounded once after the add) and the down part (x = the pair's own column, FP32 output),
//    per-token slots with base tokens (slot -1) untouched, and a uniform slot; each bank's own rank (8 < max 16) honoured.
// Shapes are the model's (up 4096 x 768, down 768 x 4096, top 10) over 16 experts. NVFP4 codes are random and every
// block scale is 1.0 (E4M3 0x38), so the scale tiling does not matter here.

#include "api/ops/lora.h"
#include "targets/nemochonk/impl/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace K = sinfer::targets::nemochonk::kernels;
using sinfer::ops::LoraBank;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
#define CK(x)                                                                                                         \
    do {                                                                                                              \
        const cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                      \
            std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                   \
            std::exit(1);                                                                                             \
        }                                                                                                             \
    } while (0)

float bf(std::uint16_t v) {
    std::uint32_t u = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::uint16_t to_bf(float f) {
    const __nv_bfloat16 b = __float2bfloat16(f);
    std::uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}
template <class T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    CK(cudaMalloc(&d, v.size() * sizeof(T) + 256));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> download(const T* d, std::size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

constexpr int E = 16, Ktop = 10, L = 768, H = 4096, MaxRank = 16, Slots = 2;

struct Bank {
    K::Nvfp4Bank bank;
};
Bank make_bank(int rows, int cols, std::mt19937& g) {
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(E) * rows * cols / 2);
    for (auto& c : codes) { c = static_cast<std::uint8_t>(g() & 0xFF); }
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(E) * rows * cols / 16, 0x38); // E4M3 1.0
    std::vector<float> second(E);
    for (int e = 0; e < E; ++e) { second[e] = 0.01F * static_cast<float>(1 + e % 5); }
    Bank b;
    b.bank.codes   = upload(codes);
    b.bank.scales  = upload(scales);
    b.bank.second  = upload(second);
    b.bank.rows    = rows;
    b.bank.columns = cols;
    return b;
}

struct Plan {
    K::ExpertPlan plan;
    void* bytes = nullptr;
};
Plan make_plan(const std::int32_t* ids_d, int P, int tile) {
    Plan p;
    CK(cudaMalloc(&p.bytes, K::expert_plan_bytes(P, E)));
    p.plan      = K::carve_expert_plan(p.bytes, P, E);
    p.plan.tile = tile;
    K::plan_experts(ids_d, P, E, p.plan, nullptr);
    CK(cudaDeviceSynchronize());
    return p;
}

void run(int T, int tile, bool uniform, std::mt19937& g) {
    const int P = T * Ktop;
    std::vector<std::int32_t> ids(P);
    for (int t = 0; t < T; ++t) { // distinct experts per token
        std::vector<int> all(E);
        for (int e = 0; e < E; ++e) { all[e] = e; }
        std::shuffle(all.begin(), all.end(), g);
        for (int s = 0; s < Ktop; ++s) { ids[t * Ktop + s] = all[s]; }
    }
    std::normal_distribution<float> n01(0.0F, 1.0F);
    std::vector<std::uint16_t> z(static_cast<std::size_t>(L) * T);
    for (auto& v : z) { v = to_bf(n01(g)); }
    std::int32_t* ids_d = upload(ids);
    std::uint16_t* z_d  = upload(z);
    Plan pl             = make_plan(ids_d, P, tile);
    static Bank w1      = make_bank(H, L, g);
    static Bank w2      = make_bank(L, H, g);

    // 1. raw + activation == fused
    std::uint16_t *h_fused = nullptr, *h_raw = nullptr;
    CK(cudaMalloc(&h_fused, static_cast<std::size_t>(H) * P * 2));
    CK(cudaMalloc(&h_raw, static_cast<std::size_t>(H) * P * 2));
    K::experts_up(w1.bank, pl.plan, ids_d, Ktop, z_d, 16.0F, h_fused, nullptr);
    K::experts_up_raw(w1.bank, pl.plan, ids_d, Ktop, z_d, h_raw, nullptr);
    std::vector<std::uint16_t> raw = download(h_raw, static_cast<std::size_t>(H) * P);
    K::clamped_relu2(h_raw, static_cast<std::int64_t>(H) * P, 16.0F, nullptr);
    CK(cudaDeviceSynchronize());
    const auto a = download(h_fused, static_cast<std::size_t>(H) * P);
    const auto b = download(h_raw, static_cast<std::size_t>(H) * P);
    expect(std::memcmp(a.data(), b.data(), a.size() * 2) == 0, "experts_up_raw + clamped_relu2 == experts_up");

    // 2. the adapter deltas: banks [2E] = (w1, w2) per expert, Slots slots each; expert e's rank 8 when e is odd
    std::vector<LoraBank> table(2 * E);
    std::vector<std::vector<std::uint16_t>> A(2 * E), B(2 * E);
    std::vector<int> rank(2 * E), kin(2 * E), nout(2 * E);
    for (int j = 0; j < 2 * E; ++j) {
        const int e = j / 2;
        rank[j] = e % 2 ? 8 : MaxRank;
        kin[j]  = j % 2 ? H : L;
        nout[j] = j % 2 ? L : H;
        A[j].resize(static_cast<std::size_t>(Slots) * rank[j] * kin[j]);
        B[j].resize(static_cast<std::size_t>(Slots) * nout[j] * rank[j]);
        for (auto& v : A[j]) { v = to_bf(n01(g) / std::sqrt(static_cast<float>(kin[j]))); }
        for (auto& v : B[j]) { v = to_bf(n01(g) * 0.05F); }
        table[j].a        = upload(A[j]);
        table[j].b        = upload(B[j]);
        table[j].a_stride = static_cast<std::int64_t>(rank[j]) * kin[j];
        table[j].b_stride = static_cast<std::int64_t>(nout[j]) * rank[j];
        table[j].rank     = rank[j];
        table[j].n        = nout[j];
        table[j].k        = kin[j];
    }
    std::vector<std::int32_t> slot(T);
    for (int t = 0; t < T; ++t) { slot[t] = uniform ? 1 : static_cast<int>(g() % 3) - 1; } // -1: a base token
    K::ExpertLora lora;
    lora.table    = upload(table);
    lora.max_rank = MaxRank;
    std::int32_t* cell = nullptr;
    if (uniform) {
        cell              = upload(std::vector<std::int32_t>{1});
        lora.uniform_slot = cell;
    } else {
        lora.token_slot = upload(slot);
    }
    const std::vector<std::int32_t> order = download(pl.plan.order, P);

    // up part: BF16 raw h of the sorted pairs + delta, rounded once
    std::uint16_t* h_up = upload(raw);
    K::experts_lora(lora, 0, pl.plan, ids_d, Ktop, z_d, L, true, h_up, false, H, nullptr);
    // down part: an FP32 y [L, P] (zeros + delta) from the up output as x
    std::vector<float> y0(static_cast<std::size_t>(L) * P, 0.0F);
    float* y_d = upload(y0);
    K::experts_lora(lora, 1, pl.plan, ids_d, Ktop, h_up, H, false, y_d, true, L, nullptr);
    CK(cudaDeviceSynchronize());
    const auto hu = download(h_up, static_cast<std::size_t>(H) * P);
    const auto yd = download(y_d, static_cast<std::size_t>(L) * P);

    double worst_up = 0.0, worst_down = 0.0;
    int base_changed = 0;
    for (int i = 0; i < P; ++i) {
        const int p = order[i], e = ids[p], t = p / Ktop, s = slot[t];
        for (int part = 0; part < 2; ++part) {
            const int j = 2 * e + part, R = rank[j], Kd = kin[j], N = nout[j];
            std::vector<float> u(R, 0.0F);
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int c = 0; c < Kd; ++c) {
                    const float x = part == 0 ? bf(z[static_cast<std::size_t>(t) * L + c])
                                              : bf(hu[static_cast<std::size_t>(i) * H + c]);
                    acc += static_cast<double>(bf(A[j][static_cast<std::size_t>(s < 0 ? 0 : s) * R * Kd + r * Kd + c])) * x;
                }
                u[r] = static_cast<float>(acc);
            }
            for (int nn = 0; nn < N; ++nn) {
                double d = 0.0;
                for (int r = 0; r < R; ++r) {
                    d += static_cast<double>(bf(B[j][static_cast<std::size_t>(s < 0 ? 0 : s) * N * R + nn * R + r])) * u[r];
                }
                if (s < 0) { d = 0.0; }
                const std::size_t at = static_cast<std::size_t>(i) * N + nn;
                if (part == 0) {
                    const double want = bf(raw[at]) + d, got = bf(hu[at]);
                    if (s < 0 && hu[at] != raw[at]) { ++base_changed; }
                    worst_up = std::max(worst_up, std::abs(got - want) / (std::abs(want) + 1e-3));
                } else {
                    worst_down = std::max(worst_down, std::abs(yd[at] - d) / (std::abs(d) + 1e-4));
                }
            }
        }
    }
    std::printf("T=%d tile=%d %s: raw==fused %s, up rel err %.2e, down rel err %.2e, base tokens changed %d\n", T,
                tile, uniform ? "uniform slot" : "per-token slots", failures ? "?" : "yes", worst_up, worst_down,
                base_changed);
    expect(worst_up < 1.6e-2, "up delta matches the host reference (BF16 output, rounded once after the add)");
    expect(worst_down < 2e-3, "down delta matches the host reference (FP32)");
    expect(base_changed == 0, "a base token (slot -1) is left untouched");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }
    std::mt19937 g(1234);
    run(5, K::kExpertTile, false, g);
    run(200, K::kExpertMmaTile, false, g);
    run(7, K::kExpertTile, true, g);
    std::printf(failures ? "FAILED (%d)\n" : "OK\n", failures);
    return failures ? 1 : 0;
}
