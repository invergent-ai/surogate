// Qwen4 PLE kernels (kernels/qwen4_ple.cu) on a small geometry against a double-precision CPU reference:
// (1) rows: the engine's hash, exact; (2) forward: residual' within BF16 rounding of the reference; (3) a row split
// into two, four or eight windows (the last two shorter than the convolution history) with the history / tail carry
// gives the one-window values bit for bit; (4) backward: d_residual equals central finite differences of the
// reference's sum(d_out * residual'), and the split backward with the tail-gradient carry equals the one-window
// backward. A second case runs the convolution kernels on one window of more than 65,535 tokens.
#include <catch2/catch_test_macros.hpp>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/kernels.h"

namespace {

constexpr int B = 2, T = 24, S = 4, H = 16, W = S * H, NG = 3, HPN = 2, HEADS = (NG - 1) * HPN, HD = 8,
              E = HEADS * HD, K = 4, DIL = NG, HIST = (K - 1) * DIL, ROWS = 997;
constexpr float EPS = 1e-6F;

template <class Tp>
struct Dev {
    Tp* p = nullptr;
    std::size_t n = 0;
    explicit Dev(std::size_t count) : n(count) {
        REQUIRE(cudaMalloc(&p, std::max<std::size_t>(count, 1) * sizeof(Tp)) == cudaSuccess);
        REQUIRE(cudaMemset(p, 0, std::max<std::size_t>(count, 1) * sizeof(Tp)) == cudaSuccess);
    }
    Dev(const std::vector<Tp>& v) : Dev(v.size()) {
        REQUIRE(cudaMemcpy(p, v.data(), v.size() * sizeof(Tp), cudaMemcpyHostToDevice) == cudaSuccess);
    }
    ~Dev() { cudaFree(p); }
    std::vector<Tp> get() const {
        std::vector<Tp> v(n);
        REQUIRE(cudaMemcpy(v.data(), p, n * sizeof(Tp), cudaMemcpyDeviceToHost) == cudaSuccess);
        return v;
    }
};

float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

struct Fixture {
    Qwen4PleHash hash{};
    std::vector<int> ids;
    std::vector<std::uint8_t> table;
    float mult = 0.0F;
    std::vector<nv_bfloat16> nk, nq, nc, conv;  // zero-centred gammas, conv [W, 1, K]
    std::vector<float> key_w, value_w;           // [W, E], [H, E] (bf16 values)
    std::vector<nv_bfloat16> residual;           // [B, T, W]
    std::vector<nv_bfloat16> d_out;
    Fixture() {
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> tok(0, 50);
        std::normal_distribution<float> n01(0.0F, 1.0F);
        hash.ngram = NG;
        hash.heads = HEADS;
        hash.eos_token = 3;
        hash.multipliers[0] = 23703573157769ull;
        hash.multipliers[1] = 20109073645365ull;
        hash.multipliers[2] = 8052911324071ull;
        int off = 0;
        const int sizes[HEADS] = {241, 239, 233, 229};
        for (int h = 0; h < HEADS; ++h) {
            hash.head_offsets[h] = off;
            hash.head_vocab_sizes[h] = sizes[h];
            off += sizes[h];
        }
        REQUIRE(off <= ROWS);
        ids.resize(B * T);
        for (auto& v : ids) v = tok(rng);
        ids[5] = hash.eos_token;  // a cut inside row 0
        table.resize(static_cast<std::size_t>(ROWS) * HD);
        for (auto& c : table) {
            __nv_fp8_e4m3 v(n01(rng) * 4.0F);
            c = v.__x;
        }
        mult = bf(0.005126953125F * 40.0F);
        auto gam = [&](std::vector<nv_bfloat16>& g, int n, float s) {
            g.resize(n);
            for (auto& v : g) v = __float2bfloat16_rn(n01(rng) * s);
        };
        gam(nk, W, 0.2F);
        gam(nq, W, 0.2F);
        gam(nc, W, 0.2F);
        gam(conv, W * K, 0.5F);
        key_w.resize(static_cast<std::size_t>(W) * E);
        value_w.resize(static_cast<std::size_t>(H) * E);
        for (auto& v : key_w) v = bf(n01(rng) * 0.3F);
        for (auto& v : value_w) v = bf(n01(rng) * 0.3F);
        residual.resize(static_cast<std::size_t>(B) * T * W);
        d_out.resize(residual.size());
        for (auto& v : residual) v = __float2bfloat16_rn(n01(rng));
        for (auto& v : d_out) v = __float2bfloat16_rn(n01(rng));
    }
    // CPU rows (the engine's hash), whole rows.
    std::vector<int> rows_ref() const {
        std::vector<int> rows(static_cast<std::size_t>(B) * T * HEADS);
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t) {
                std::int64_t ctx[3] = {ids[b * T + t], 0, 0};
                bool cut = false;
                for (int k = 1; k < NG; ++k) {
                    const int token = cut || t - k < 0 ? -1 : ids[b * T + t - k];
                    cut = cut || token < 0 || token == hash.eos_token;
                    ctx[k] = cut ? hash.eos_token : token;
                }
                for (int h = 0; h < HEADS; ++h) {
                    const int order = 2 + h / HPN;
                    std::uint64_t m = static_cast<std::uint64_t>(ctx[0]) * hash.multipliers[0];
                    for (int j = 1; j < order; ++j) m ^= static_cast<std::uint64_t>(ctx[j]) * hash.multipliers[j];
                    rows[(static_cast<std::size_t>(b) * T + t) * HEADS + h] =
                        static_cast<int>(m % static_cast<std::uint64_t>(hash.head_vocab_sizes[h]) + hash.head_offsets[h]);
                }
            }
        return rows;
    }
    // key / value of every token in BF16, from the rows (the op's GEMMs, here on the CPU).
    void key_value(const std::vector<int>& rows, std::vector<nv_bfloat16>& key, std::vector<nv_bfloat16>& value) const {
        key.resize(static_cast<std::size_t>(B) * T * W);
        value.resize(static_cast<std::size_t>(B) * T * H);
        for (int i = 0; i < B * T; ++i) {
            float emb[E];
            for (int h = 0; h < HEADS; ++h)
                for (int d = 0; d < HD; ++d) {
                    __nv_fp8_e4m3 c;
                    c.__x = table[static_cast<std::size_t>(rows[i * HEADS + h]) * HD + d];
                    emb[h * HD + d] = bf(static_cast<float>(c) * mult);
                }
            for (int o = 0; o < W; ++o) {
                double a = 0;
                for (int e = 0; e < E; ++e) a += static_cast<double>(key_w[o * E + e]) * emb[e];
                key[static_cast<std::size_t>(i) * W + o] = __float2bfloat16_rn(static_cast<float>(a));
            }
            for (int o = 0; o < H; ++o) {
                double a = 0;
                for (int e = 0; e < E; ++e) a += static_cast<double>(value_w[o * E + e]) * emb[e];
                value[static_cast<std::size_t>(i) * H + o] = __float2bfloat16_rn(static_cast<float>(a));
            }
        }
    }
};

// Double-precision reference of residual' for a residual (key / value fixed). `scale` (optional) gets, per value,
// |r| + 2 |gv| + |silu(a)| + 1.1 sum_k |w_k n_k|: the magnitudes the kernels' BF16 roundings scale with (see the
// forward check).
std::vector<double> reference(const Fixture& f, const std::vector<double>& r, const std::vector<nv_bfloat16>& key,
                              const std::vector<nv_bfloat16>& value, std::vector<double>* scale = nullptr) {
    auto F = [](nv_bfloat16 v) { return static_cast<double>(__bfloat162float(v)); };
    std::vector<double> gv(r.size()), n(r.size()), out(r.size());
    for (int i = 0; i < B * T; ++i) {
        double m = 0;
        for (int d = 0; d < H; ++d) m += F(value[i * H + d]) * F(value[i * H + d]);
        m /= H;
        for (int s = 0; s < S; ++s) {
            double sk = 0, sx = 0;
            for (int d = 0; d < H; ++d) {
                const std::size_t j = static_cast<std::size_t>(i) * W + s * H + d;
                sk += F(key[j]) * F(key[j]);
                sx += r[j] * r[j];
            }
            const double ik = 1 / std::sqrt(sk / H + EPS), iq = 1 / std::sqrt(sx / H + EPS);
            double dot = 0;
            for (int d = 0; d < H; ++d) {
                const std::size_t j = static_cast<std::size_t>(i) * W + s * H + d;
                dot += F(key[j]) * ik * (1 + F(f.nk[s * H + d])) * r[j] * iq * (1 + F(f.nq[s * H + d]));
            }
            const double y = dot / std::sqrt(static_cast<double>(H));
            const double z = std::copysign(std::sqrt(std::max(std::fabs(y), 1e-6)), y);
            const double g = 1 / (1 + std::exp(-z));
            const double inv = 1 / std::sqrt(m * g * g + EPS);
            for (int d = 0; d < H; ++d) {
                const std::size_t j = static_cast<std::size_t>(i) * W + s * H + d;
                gv[j] = g * F(value[i * H + d]);
                n[j] = gv[j] * inv * (1 + F(f.nc[s * H + d]));
            }
        }
    }
    if (scale) scale->assign(r.size(), 0.0);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < W; ++c) {
                double a = 0, taps = 0;
                for (int k = 0; k < K; ++k) {
                    const int p = t - (K - 1 - k) * DIL;
                    if (p >= 0) {
                        const double wn = F(f.conv[c * K + k]) * n[(static_cast<std::size_t>(b) * T + p) * W + c];
                        a += wn;
                        taps += std::fabs(wn);
                    }
                }
                const std::size_t j = (static_cast<std::size_t>(b) * T + t) * W + c;
                const double silu = a / (1 + std::exp(-a));
                out[j] = r[j] + gv[j] + silu;
                if (scale) (*scale)[j] = std::fabs(r[j]) + 2 * std::fabs(gv[j]) + std::fabs(silu) + 1.1 * taps;
            }
    return out;
}

struct GpuRun {
    std::vector<nv_bfloat16> out, d_res;
};

// Runs forward + backward over `windows` equal windows of each row with the carries, like a chunked row.
GpuRun run_gpu(const Fixture& f, const std::vector<nv_bfloat16>& key, const std::vector<nv_bfloat16>& value,
               int windows, std::vector<int>* rows_out) {
    const int Tw = T / windows;
    Dev<nv_bfloat16> nk(f.nk), nq(f.nq), nc(f.nc), conv(f.conv);
    Dev<std::uint8_t> table(f.table);
    Dev<int> history(static_cast<std::size_t>(windows + 1) * B * (NG - 1));
    REQUIRE(cudaMemset(history.p, 0xFF, history.n * sizeof(int)) == cudaSuccess);
    Dev<nv_bfloat16> tails(static_cast<std::size_t>(windows + 1) * B * W * HIST);
    Dev<float> d_tail(static_cast<std::size_t>(B) * W * HIST), d_tail_new(static_cast<std::size_t>(B) * W * HIST);
    GpuRun result;
    result.out.resize(f.residual.size());
    result.d_res.resize(f.residual.size());
    if (rows_out) rows_out->resize(static_cast<std::size_t>(B) * T * HEADS);
    auto window = [&](const auto& full, int w, int width) {
        std::vector<typename std::decay_t<decltype(full)>::value_type> part(static_cast<std::size_t>(B) * Tw * width);
        for (int b = 0; b < B; ++b)
            std::memcpy(&part[static_cast<std::size_t>(b) * Tw * width],
                        &full[(static_cast<std::size_t>(b) * T + w * Tw) * width],
                        static_cast<std::size_t>(Tw) * width * sizeof(part[0]));
        return part;
    };
    auto put = [&](auto& full, const auto& part, int w, int width) {
        for (int b = 0; b < B; ++b)
            std::memcpy(&full[(static_cast<std::size_t>(b) * T + w * Tw) * width],
                        &part[static_cast<std::size_t>(b) * Tw * width],
                        static_cast<std::size_t>(Tw) * width * sizeof(part[0]));
    };
    const long N = static_cast<long>(B) * Tw;
    std::vector<std::vector<int>> window_rows(windows);
    for (int w = 0; w < windows; ++w) {  // forward, first to last
        Dev<int> ids(window(f.ids, w, 1)), rows(static_cast<std::size_t>(N) * HEADS);
        qwen4_ple_rows(rows.p, ids.p, windows > 1 ? history.p + w * B * (NG - 1) : nullptr,
                       windows > 1 ? history.p + (w + 1) * B * (NG - 1) : nullptr, B, Tw, f.hash, nullptr);
        Dev<nv_bfloat16> res(window(f.residual, w, W)), k(window(key, w, W)), v(window(value, w, H));
        Dev<nv_bfloat16> gated(N * W), normalized(N * W), out(N * W);
        qwen4_ple_gate_forward(gated.p, normalized.p, nullptr, res.p, k.p, v.p, nk.p, nq.p, nc.p, N, H, S, EPS, nullptr);
        qwen4_ple_conv_forward(out.p, nullptr, windows > 1 ? tails.p + static_cast<std::size_t>(w + 1) * B * W * HIST : nullptr,
                               res.p, gated.p, normalized.p,
                               windows > 1 ? tails.p + static_cast<std::size_t>(w) * B * W * HIST : nullptr, conv.p, B,
                               Tw, W, K, DIL, nullptr);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        put(result.out, out.get(), w, W);
        window_rows[w] = rows.get();
        if (rows_out) put(*rows_out, window_rows[w], w, HEADS);
    }
    for (int w = windows - 1; w >= 0; --w) {  // backward, last to first
        Dev<nv_bfloat16> res(window(f.residual, w, W)), k(window(key, w, W)), v(window(value, w, H));
        Dev<nv_bfloat16> dout(window(f.d_out, w, W)), gated(N * W), normalized(N * W), scratch(N * W), dres(N * W);
        Dev<float> stats(N * (2 * S + 2)), pre(N * W), dn(N * W);
        const nv_bfloat16* tail_in = windows > 1 ? tails.p + static_cast<std::size_t>(w) * B * W * HIST : nullptr;
        qwen4_ple_gate_forward(gated.p, normalized.p, stats.p, res.p, k.p, v.p, nk.p, nq.p, nc.p, N, H, S, EPS, nullptr);
        qwen4_ple_conv_forward(scratch.p, pre.p, nullptr, res.p, gated.p, normalized.p, tail_in, conv.p, B, Tw, W, K,
                               DIL, nullptr);
        qwen4_ple_backward(dres.p, dn.p, windows > 1 ? d_tail_new.p : nullptr, dout.p, pre.p,
                           windows > 1 ? d_tail.p : nullptr, res.p, k.p, v.p, stats.p, nk.p, nq.p, nc.p, conv.p, B, Tw,
                           H, S, K, DIL, EPS, nullptr);
        if (windows > 1)
            REQUIRE(cudaMemcpy(d_tail.p, d_tail_new.p, d_tail.n * sizeof(float), cudaMemcpyDeviceToDevice) ==
                    cudaSuccess);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        put(result.d_res, dres.get(), w, W);
    }
    return result;
}

}  // namespace

TEST_CASE("qwen4_ple: rows, forward, window carry and backward", "[qwen4_ple]") {
    Fixture f;
    const auto rows_cpu = f.rows_ref();
    std::vector<nv_bfloat16> key, value;
    f.key_value(rows_cpu, key, value);
    std::vector<int> rows_gpu;
    const GpuRun one = run_gpu(f, key, value, 1, &rows_gpu);
    CHECK(rows_gpu == rows_cpu);

    // Gather: the GPU's embedding of the rows equals the CPU decode.
    {
        Dev<int> rows(rows_cpu);
        Dev<std::uint8_t> table(f.table);
        Dev<nv_bfloat16> emb(static_cast<std::size_t>(B) * T * E);
        qwen4_ple_gather_fp8(emb.p, rows.p, table.p, f.mult, static_cast<long>(B) * T, HEADS, HD, nullptr);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        const auto e = emb.get();
        long diff = 0;
        for (int i = 0; i < B * T; ++i)
            for (int h = 0; h < HEADS; ++h)
                for (int d = 0; d < HD; ++d) {
                    __nv_fp8_e4m3 c;
                    c.__x = f.table[static_cast<std::size_t>(rows_cpu[i * HEADS + h]) * HD + d];
                    diff += __bfloat162float(e[static_cast<std::size_t>(i) * E + h * HD + d]) != bf(static_cast<float>(c) * f.mult);
                }
        CHECK(diff == 0);
    }

    // Forward within BF16 rounding of the double reference.
    std::vector<double> r(f.residual.size());
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = __bfloat162float(f.residual[i]);
    std::vector<double> scale;
    const auto ref = reference(f, r, key, value, &scale);
    // residual' = bf16(r + gv + silu(a)), with gv and n stored in BF16 before the sum and the convolution. A BF16
    // rounding is within 2^-8 of its value's magnitude and |silu'| <= 1.1, so per value
    //   |error| <= 2^-8 (|r| + |gv| + |silu(a)|)   the output's rounding
    //            + 2^-8 |gv|                        gv stored in BF16
    //            + 1.1 * 2^-8 sum_k |w_k n_k|       n stored in BF16, through the convolution
    // = 2^-8 * scale (reference). 1 % and 1e-3 cover the FP32 gate (fast math) and sums; a wrong gate, row or scale
    // moves values by O(|gv|) or more, far above this.
    double worst = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs(__bfloat162float(one.out[i]) - ref[i]);
        worst = std::max(worst, err / (1.01 * std::ldexp(scale[i], -8) + 1e-3));
    }
    CHECK(worst < 1.0);

    // Two, four and eight windows with the carries == one window: forward bit for bit, backward within float
    // rounding. Four and eight windows (6 and 3 tokens) are shorter than the convolution history (9), so the tail
    // and its gradient reach back across several windows.
    for (const int windows : {2, 4, 8}) {
        CAPTURE(windows);
        std::vector<int> rows_split;
        const GpuRun split = run_gpu(f, key, value, windows, &rows_split);
        CHECK(rows_split == rows_cpu);
        long fdiff = 0;
        for (std::size_t i = 0; i < one.out.size(); ++i) {
            std::uint16_t a, b;
            std::memcpy(&a, &one.out[i], 2);
            std::memcpy(&b, &split.out[i], 2);
            fdiff += a != b;
        }
        CHECK(fdiff == 0);
        double bworst = 0;
        for (std::size_t i = 0; i < one.d_res.size(); ++i) {
            const double a = __bfloat162float(one.d_res[i]), b = __bfloat162float(split.d_res[i]);
            bworst = std::max(bworst, std::fabs(a - b) / (1e-2 + std::fabs(a)));
        }
        CHECK(bworst < 1e-2);
    }

    // Backward vs central finite differences of L = sum(d_out * residual') on the double reference, at entries of
    // both rows and every stream (the d_out identity path removed, the query path compared).
    std::mt19937 rng(9);
    std::uniform_int_distribution<std::size_t> pick(0, r.size() - 1);
    int checked = 0, close = 0;
    for (int trial = 0; trial < 64; ++trial) {
        const std::size_t j = pick(rng);
        const double h = 1e-3 * std::max(1.0, std::fabs(r[j]));
        auto L = [&](double x) {
            auto rr = r;
            rr[j] = x;
            const auto o = reference(f, rr, key, value);
            double s = 0;
            for (std::size_t i = 0; i < o.size(); ++i) s += __bfloat162float(f.d_out[i]) * o[i];
            return s;
        };
        const double fd = (L(r[j] + h) - L(r[j] - h)) / (2 * h);
        const double got = __bfloat162float(one.d_res[j]);
        ++checked;
        if (std::fabs(got - fd) <= 2e-2 * (std::fabs(fd) + 0.05)) ++close;
    }
    CHECK(close == checked);
}

// The convolution kernels on one window of more than 65,535 tokens (beyond a CUDA grid's y limit; e.g.
// sequence_chunks = 2 at 131,072 tokens, or an unchunked log-prob pass): r' and the convolution's d_n against a
// double-precision recomputation from the kernels' own BF16 gv / n, and r', d_n, d_residual bit for bit against
// the same rows run one at a time. Width 8 keeps it to about 12 MB.
TEST_CASE("qwen4_ple: conv forward and backward past 65,535 tokens", "[qwen4_ple]") {
    constexpr int LB = 2, LT = 32800, LS = 2, LH = 4, LW = LS * LH, LST = 2 * LS + 2;
    constexpr long LN = static_cast<long>(LB) * LT;
    static_assert(LN > 65535, "the window must exceed the old grid limit");
    std::mt19937 rng(7);
    std::normal_distribution<float> n01(0.0F, 1.0F);
    auto random_bf16 = [&](long n, float s) {
        std::vector<nv_bfloat16> v(static_cast<std::size_t>(n));
        for (auto& x : v) x = __float2bfloat16_rn(n01(rng) * s);
        return v;
    };
    const auto res_h = random_bf16(LN * LW, 1.0F);
    const auto key_h = random_bf16(LN * LW, 1.0F);
    const auto value_h = random_bf16(LN * LH, 1.0F);
    const auto dout_h = random_bf16(LN * LW, 1.0F);
    const auto conv_h = random_bf16(LW * K, 0.5F);
    Dev<nv_bfloat16> res(res_h), key(key_h), value(value_h), dout(dout_h), conv(conv_h);
    Dev<nv_bfloat16> nk(random_bf16(LW, 0.2F)), nq(random_bf16(LW, 0.2F)), nc(random_bf16(LW, 0.2F));
    Dev<nv_bfloat16> gated(LN * LW), normalized(LN * LW), out(LN * LW), dres(LN * LW);
    Dev<float> stats(LN * LST), pre(LN * LW), dn(LN * LW);
    qwen4_ple_gate_forward(gated.p, normalized.p, stats.p, res.p, key.p, value.p, nk.p, nq.p, nc.p, LN, LH, LS, EPS,
                           nullptr);
    qwen4_ple_conv_forward(out.p, pre.p, nullptr, res.p, gated.p, normalized.p, nullptr, conv.p, LB, LT, LW, K, DIL,
                           nullptr);
    qwen4_ple_backward(dres.p, dn.p, nullptr, dout.p, pre.p, nullptr, res.p, key.p, value.p, stats.p, nk.p, nq.p, nc.p,
                       conv.p, LB, LT, LH, LS, K, DIL, EPS, nullptr);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const auto g_h = gated.get(), n_h = normalized.get(), out_h = out.get(), dres_h = dres.get();
    const auto pre_h = pre.get(), dn_h = dn.get();

    // a = sum_k w_k n[t - back_k] (zero before the row), r' = bf16(r + gv + silu(a)) from the stored gv / n;
    // d_n = sum_k w_k d_a[t + back_k] (within the row), d_a = d_out silu'(a) at the kernel's own a.
    auto F = [](nv_bfloat16 v) { return static_cast<double>(__bfloat162float(v)); };
    double worst_out = 0, worst_pre = 0, worst_dn = 0;
    for (int b = 0; b < LB; ++b)
        for (int t = 0; t < LT; ++t)
            for (int c = 0; c < LW; ++c) {
                const std::size_t i = (static_cast<std::size_t>(b) * LT + t) * LW + c;
                double a = 0, a_mag = 0, d = 0, d_mag = 0;
                for (int k = 0; k < K; ++k) {
                    const int back = (K - 1 - k) * DIL;
                    const double w = F(conv_h[static_cast<std::size_t>(c) * K + k]);
                    if (t - back >= 0) {
                        const double wn = w * F(n_h[i - static_cast<std::size_t>(back) * LW]);
                        a += wn;
                        a_mag += std::fabs(wn);
                    }
                    if (t + back < LT) {
                        const std::size_t j = i + static_cast<std::size_t>(back) * LW;
                        const double pa = pre_h[j];
                        const double s = 1 / (1 + std::exp(-pa));
                        const double wd = w * F(dout_h[j]) * s * (1 + pa * (1 - s));
                        d += wd;
                        d_mag += std::fabs(wd);
                    }
                }
                const double expect = F(res_h[i]) + F(g_h[i]) + a / (1 + std::exp(-a));
                worst_out = std::max(worst_out, std::fabs(F(out_h[i]) - expect) /
                                                    (1.01 * std::ldexp(std::fabs(expect), -8) + 1e-5 * (1 + a_mag)));
                worst_pre = std::max(worst_pre, std::fabs(pre_h[i] - a) / (1e-5 * (1 + a_mag)));
                worst_dn = std::max(worst_dn, std::fabs(dn_h[i] - d) / (1e-5 * (1 + d_mag)));
            }
    CHECK(worst_out < 1.0);
    CHECK(worst_pre < 1.0);
    CHECK(worst_dn < 1.0);

    // The same rows one at a time (B = 1): bit for bit.
    Dev<nv_bfloat16> out1(LN * LW), dres1(LN * LW);
    Dev<float> pre1(LN * LW), dn1(LN * LW);
    for (int b = 0; b < LB; ++b) {
        const std::size_t o = static_cast<std::size_t>(b) * LT * LW;
        const std::size_t ov = static_cast<std::size_t>(b) * LT * LH;
        const std::size_t os = static_cast<std::size_t>(b) * LT * LST;
        qwen4_ple_conv_forward(out1.p + o, pre1.p + o, nullptr, res.p + o, gated.p + o, normalized.p + o, nullptr,
                               conv.p, 1, LT, LW, K, DIL, nullptr);
        qwen4_ple_backward(dres1.p + o, dn1.p + o, nullptr, dout.p + o, pre1.p + o, nullptr, res.p + o, key.p + o,
                           value.p + ov, stats.p + os, nk.p, nq.p, nc.p, conv.p, 1, LT, LH, LS, K, DIL, EPS, nullptr);
    }
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(std::memcmp(out1.get().data(), out_h.data(), out_h.size() * sizeof(nv_bfloat16)) == 0);
    CHECK(std::memcmp(dn1.get().data(), dn_h.data(), dn_h.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(dres1.get().data(), dres_h.data(), dres_h.size() * sizeof(nv_bfloat16)) == 0);
}
