// Speculative verify sampling, checked as a distribution: for fixed logits, the token a verify round emits at each
// column, over ~10^5 rounds with different seeds, against the exact target distribution of that column (CPU, double,
// the served sampler's support rule). The drafts are greedy (one-hot q), so the rule is: accept draft d with
// probability p(d), else draw from p with d removed; column i + 1 is only reached when draft i was accepted, and its
// emitted token must again follow p_{i+1}; the bonus column follows p_k. The MTP-off sampler (ops::sample, decode
// purpose) is checked on the same column-0 logits. Cases: Qwen4's vocabulary (multi-block partial / group route) and
// a 257-token one (single-block route); T 1.0 and 0.7; the served sampler (top-k 20, top-p 0.95), untruncated rows
// (wide kernel and split route), top-p-only and top-k 50 rows (sorted wide route); drafts at p's top, at a
// near-one-hot column's top, far from p (rank 3) and outside the support; the reply-phase cut (close drafted at index
// 1: the round stops at column 1, whose token still follows p_1).
// Line (ENGINE-FINISH E.2): per (case, column) Pearson chi-square p >= 1e-4 (cells with expected < 5 pooled), the
// top token's |z| < 3.89, no emitted token outside the support.

#include "api/ops/sampling.h"
#include "api/ops/speculative_round.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

namespace {

constexpr int kDrafts  = 2;
constexpr int kColumns = kDrafts + 1;

// Regularized upper incomplete gamma Q(a, x) (chi-square survival = Q(df / 2, x / 2)); Numerical Recipes forms.
double gamma_q(double a, double x) {
    if (x <= 0) { return 1.0; }
    const double gln = std::lgamma(a);
    if (x < a + 1) {
        double sum = 1.0 / a, del = sum, ap = a;
        for (int n = 0; n < 100000; ++n) {
            ap += 1;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-15) { break; }
        }
        return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
    }
    double b = x + 1 - a, c = 1.0 / 1e-300, d = 1.0 / b, h = d;
    for (int i = 1; i < 100000; ++i) {
        const double an = -i * (i - a);
        b += 2;
        d = an * d + b;
        if (std::fabs(d) < 1e-300) { d = 1e-300; }
        c = b + an / c;
        if (std::fabs(c) < 1e-300) { c = 1e-300; }
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-15) { break; }
    }
    return std::exp(-x + a * std::log(x) - gln) * h;
}

struct Sampler {
    const char* name;
    int top_k;
    float top_p;
    bool split_routes;
};

// The exact distribution of one column under `cfg` (penalties off): candidates sorted by value descending, lower id
// first on ties; top-k keeps the first top_k; weights exp((x - x0) / T); top-p keeps the shortest prefix whose
// weight reaches top_p x the candidates' total; renormalized. top_k <= 0 and top_p >= 1: softmax over everything.
std::map<int, double> exact_distribution(const std::vector<float>& x, float temperature, int top_k, float top_p) {
    std::vector<int> order(x.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return x[a] > x[b]; });
    if (top_k > 0 && static_cast<std::size_t>(top_k) < order.size()) { order.resize(static_cast<std::size_t>(top_k)); }
    const double x0 = x[static_cast<std::size_t>(order[0])];
    std::vector<double> w(order.size());
    double total = 0;
    for (std::size_t j = 0; j < order.size(); ++j) {
        w[j] = std::exp((double(x[static_cast<std::size_t>(order[j])]) - x0) / temperature);
        total += w[j];
    }
    std::size_t support = order.size();
    if (top_p < 1.0f) {
        double cum = 0;
        for (std::size_t j = 0; j < order.size(); ++j) {
            cum += w[j];
            if (cum >= double(top_p) * total) {
                support = j + 1;
                break;
            }
        }
    }
    double kept = 0;
    for (std::size_t j = 0; j < support; ++j) { kept += w[j]; }
    std::map<int, double> p;
    for (std::size_t j = 0; j < support; ++j) { p[order[j]] = w[j] / kept; }
    return p;
}

struct Verdict {
    double chi2_p = 1;
    double top_z  = 0;
    long outside  = 0;
    long n        = 0;
};

Verdict judge(const std::map<int, long>& counts, const std::map<int, double>& p) {
    Verdict v;
    for (const auto& [t, c] : counts) {
        v.n += c;
        if (!p.count(t)) { v.outside += c; }
    }
    if (v.n == 0) { return v; }
    double chi2 = 0, pooled_e = 0, pooled_o = 0;
    int cells   = 0;
    int top     = -1;
    double ptop = -1;
    for (const auto& [t, q] : p) {
        if (q > ptop) {
            ptop = q;
            top  = t;
        }
        const double e = q * double(v.n);
        const auto it  = counts.find(t);
        const double o = it == counts.end() ? 0.0 : double(it->second);
        if (e < 5) {
            pooled_e += e;
            pooled_o += o;
            continue;
        }
        chi2 += (o - e) * (o - e) / e;
        ++cells;
    }
    pooled_o += double(v.outside);
    if (pooled_e >= 5) {
        chi2 += (pooled_o - pooled_e) * (pooled_o - pooled_e) / pooled_e;
        ++cells;
    } else if (pooled_o > pooled_e + 10 + 5 * std::sqrt(pooled_e + 1)) {
        chi2 += 1e6; // mass where (almost) none is expected
        ++cells;
    }
    v.chi2_p      = cells > 1 ? gamma_q(0.5 * (cells - 1), 0.5 * chi2) : 1.0;
    const auto it = counts.find(top);
    const double o = it == counts.end() ? 0.0 : double(it->second);
    v.top_z        = (o - ptop * double(v.n)) / std::sqrt(std::max(1e-12, double(v.n) * ptop * (1 - ptop)));
    return v;
}

// A column: background logits for every token (uniform in [lo, hi], BF16) and a head of designed values.
std::vector<float> make_column(int domain, std::mt19937& rng, const std::vector<std::pair<int, float>>& head, float lo,
                               float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> x(static_cast<std::size_t>(domain));
    for (auto& v : x) { v = bf16_to_f32(f32_to_bf16(u(rng))); }
    for (const auto& [t, v] : head) { x[static_cast<std::size_t>(t)] = bf16_to_f32(f32_to_bf16(v)); }
    return x;
}

// Head logits from target probabilities at T = 1 (log p + offset), ids spread over the vocabulary.
std::vector<std::pair<int, float>> head_from(const std::vector<double>& probs, int domain, int salt, float offset) {
    std::vector<std::pair<int, float>> head;
    for (std::size_t j = 0; j < probs.size(); ++j) {
        const int id = static_cast<int>((1009LL * (j + 1) + 7919LL * salt) % domain);
        head.emplace_back(id, static_cast<float>(std::log(probs[j]) + offset));
    }
    return head;
}

int top_of(const std::map<int, double>& p) {
    int t = -1;
    double best = -1;
    for (const auto& [k, q] : p) {
        if (q > best) {
            best = q;
            t    = k;
        }
    }
    return t;
}

int rank_of(const std::vector<float>& x, int rank) {
    std::vector<int> order(x.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + rank + 1, order.end(),
                      [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
    return order[static_cast<std::size_t>(rank)];
}

struct Report {
    int failures = 0;
    void line(const std::string& label, const Verdict& v) {
        const bool ok = v.n == 0 || (v.chi2_p >= 1e-4 && std::fabs(v.top_z) < 3.89 && v.outside == 0);
        std::printf("%s %-78s n %7ld chi2-p %.4g top-z %+.2f outside %ld\n", ok ? "PASS" : "FAIL", label.c_str(), v.n,
                    v.chi2_p, v.top_z, v.outside);
        if (!ok) { ++failures; }
    }
};

struct DraftCase {
    const char* name;
    int column0_design; // 0: p0 top ~0.6; 1: near one-hot (top ~0.98)
    int d0_rank;        // rank of draft 0 in column 0 (0 = top); -1 = a token outside every support
    int d1_rank;        // rank of draft 1 in column 1
    bool phase_cut;     // reply-phase sampler armed with the close = draft 1
};

int run_case(Report& report, int domain, float temperature, const Sampler& s, const DraftCase& dc, int batch,
             int iterations, bool with_mtp_off) {
    std::mt19937 rng(static_cast<unsigned>(domain * 31 + dc.column0_design * 7 + dc.d0_rank + 1000));
    const float lo = -14.0f, hi = -6.0f; // background: in the untruncated rows' support, far below the heads
    const std::vector<double> head_mid{0.60, 0.15, 0.10, 0.05, 0.03, 0.02, 0.015, 0.01, 0.008, 0.006, 0.005, 0.004,
                                       0.003, 0.003, 0.002, 0.002, 0.002, 0.001, 0.001, 0.001, 0.001, 0.0008,
                                       0.0006, 0.0005};
    const std::vector<double> head_sharp{0.98, 0.008, 0.004, 0.003, 0.002, 0.001, 0.001, 0.0005, 0.0005};
    const std::vector<double> head_flat{0.30, 0.25, 0.15, 0.10, 0.08, 0.05, 0.03, 0.02, 0.01, 0.005, 0.005};
    std::vector<std::vector<float>> cols(kColumns);
    cols[0] = make_column(domain, rng, head_from(dc.column0_design == 1 ? head_sharp : head_mid, domain, 1, 8.0f), lo,
                          hi);
    cols[1] = make_column(domain, rng, head_from(head_flat, domain, 2, 8.0f), lo, hi);
    cols[2] = make_column(domain, rng, head_from(head_mid, domain, 3, 8.0f), lo, hi);
    std::vector<std::map<int, double>> p(kColumns);
    for (int c = 0; c < kColumns; ++c) { p[c] = exact_distribution(cols[c], temperature, s.top_k, s.top_p); }
    int d0 = dc.d0_rank >= 0 ? rank_of(cols[0], dc.d0_rank) : -1;
    if (d0 < 0) { // outside every support: the lowest background token
        d0 = static_cast<int>(std::min_element(cols[0].begin(), cols[0].end()) - cols[0].begin());
    }
    const int d1 = rank_of(cols[1], dc.d1_rank);

    std::vector<std::uint16_t> logits(static_cast<std::size_t>(domain) * kColumns * batch);
    for (int b = 0; b < batch; ++b) {
        for (int c = 0; c < kColumns; ++c) {
            const std::size_t base = (static_cast<std::size_t>(b) * kColumns + c) * domain;
            for (int v = 0; v < domain; ++v) { logits[base + v] = f32_to_bf16(cols[c][static_cast<std::size_t>(v)]); }
        }
    }
    DeviceBuffer d_logits = to_device(logits);
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(kDrafts) * batch);
    for (int b = 0; b < batch; ++b) {
        drafts[static_cast<std::size_t>(b) * kDrafts]     = d0;
        drafts[static_cast<std::size_t>(b) * kDrafts + 1] = d1;
    }
    DeviceBuffer d_drafts  = to_device(drafts);
    DeviceBuffer d_targets = to_device(std::vector<std::int32_t>(static_cast<std::size_t>(kColumns) * batch, 0));
    DeviceBuffer d_extents(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_lengths(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_anchors(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_licensed(static_cast<std::size_t>(kColumns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_counts(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_accepted(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_verify(static_cast<std::size_t>(kColumns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_positions(static_cast<std::size_t>(kColumns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_base(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_out(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_logical(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    const std::size_t spec_bytes = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
        domain, kDrafts, kDrafts, batch, batch, s.split_routes);
    WorkspaceArena spec_ws(std::max<std::size_t>(256, spec_bytes));
    const std::size_t sample_bytes = ops::sampling_workspace_capacity_bytes(domain, batch, batch);
    WorkspaceArena sample_ws(std::max<std::size_t>(256, sample_bytes));

    Tensor targets(d_targets.p, DType::I32, {kColumns, batch});
    Tensor logits_tensor(d_logits.p, DType::BF16, {domain, kColumns, batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {kDrafts, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor licensed(d_licensed.p, DType::I32, {kColumns, batch});
    Tensor counts(d_counts.p, DType::I32, {batch});
    Tensor accepted(d_accepted.p, DType::I32, {batch});
    Tensor verify(d_verify.p, DType::I32, {kColumns, batch});
    Tensor positions(d_positions.p, DType::I32, {kColumns, batch});
    Tensor base_positions(d_base.p, DType::I32, {batch});
    // ops::sample reads column 0 of each row: a [domain, B] view with stride kColumns * domain is not expressible,
    // so the MTP-off check uses its own contiguous copy of column 0.
    std::vector<std::uint16_t> col0(static_cast<std::size_t>(domain) * batch);
    for (int b = 0; b < batch; ++b) {
        for (int v = 0; v < domain; ++v) {
            col0[static_cast<std::size_t>(b) * domain + v] = f32_to_bf16(cols[0][static_cast<std::size_t>(v)]);
        }
    }
    DeviceBuffer d_col0 = to_device(col0);
    Tensor col0_tensor(d_col0.p, DType::BF16, {domain, batch});
    Tensor out(d_out.p, DType::I32, {batch});
    Tensor logical(d_logical.p, DType::I32, {batch});

    std::vector<std::map<int, long>> emitted(kColumns);
    std::map<int, long> off_counts;
    long rounds = 0, three = 0;
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch));
    for (int it = 0; it < iterations; ++it) {
        for (int b = 0; b < batch; ++b) {
            ops::SamplingConfig& c = configs[static_cast<std::size_t>(b)];
            c                      = ops::SamplingConfig{};
            c.temperature          = temperature;
            c.top_k                = s.top_k;
            c.top_p                = s.top_p;
            c.seed                 = 0x9e3779b97f4a7c15ull * static_cast<unsigned long long>(it * batch + b + 1) +
                     static_cast<unsigned long long>(domain);
            if (dc.phase_cut) {
                c.phase_switch_armed = 1;
                c.phase_switch_token = d1;
            }
        }
        DeviceBuffer d_configs = to_device(configs);
        const auto* cfg        = static_cast<const ops::SamplingConfig*>(d_configs.p);
        const std::vector<std::int32_t> len0(static_cast<std::size_t>(batch), 1000 + (it % 7));
        d_lengths.copy_from_host(len0.data(), len0.size() * sizeof(std::int32_t));
        d_base.copy_from_host(len0.data(), len0.size() * sizeof(std::int32_t));
        const std::vector<std::int32_t> ext(static_cast<std::size_t>(batch), kDrafts);
        d_extents.copy_from_host(ext.data(), ext.size() * sizeof(std::int32_t));
        const std::vector<std::int32_t> anc(static_cast<std::size_t>(batch), 5);
        d_anchors.copy_from_host(anc.data(), anc.size() * sizeof(std::int32_t));
        // The served round: prepare (reply-phase cut writes the extent back) then accept.
        ops::speculative_prepare_verify_inputs(anchors, draft_tensor, base_positions, extents, verify, positions,
                                               nullptr, cfg);
        ops::speculative_accept_greedy_drafts(targets, logits_tensor, draft_tensor, extents, lengths, anchors,
                                              licensed, counts, accepted, domain, cfg, spec_ws, nullptr, false,
                                              s.split_routes);
        cuda_synchronize();
        const auto tok = from_device<std::int32_t>(d_licensed, static_cast<std::size_t>(kColumns) * batch);
        const auto cnt = from_device<std::int32_t>(d_counts, static_cast<std::size_t>(batch));
        for (int b = 0; b < batch; ++b) {
            const int n = cnt[static_cast<std::size_t>(b)];
            const int* t = tok.data() + static_cast<std::size_t>(b) * kColumns;
            ++rounds;
            if (n == 3) { ++three; }
            emitted[0][t[0]] += 1;
            if (n >= 2) { emitted[1][t[1]] += 1; }
            if (n >= 3) { emitted[2][t[2]] += 1; }
            // consistency: a round continues past column i only if column i emitted the draft
            if (n >= 2 && t[0] != d0) { ++report.failures, std::printf("FAIL continued past a rejected draft\n"); }
            if (n >= 3 && t[1] != d1) { ++report.failures, std::printf("FAIL continued past a rejected draft 1\n"); }
        }
        if (with_mtp_off) {
            const std::vector<std::int32_t> pos(static_cast<std::size_t>(batch), 1000 + (it % 7));
            d_logical.copy_from_host(pos.data(), pos.size() * sizeof(std::int32_t));
            ops::sample(col0_tensor, out, domain, cfg, logical, ops::kSamplePurposeDecode, sample_ws, nullptr);
            cuda_synchronize();
            const auto o = from_device<std::int32_t>(d_out, static_cast<std::size_t>(batch));
            for (int b = 0; b < batch; ++b) { off_counts[o[static_cast<std::size_t>(b)]] += 1; }
        }
    }
    char label[256];
    std::snprintf(label, sizeof(label), "V=%d T=%.1f %s %s", domain, temperature, s.name, dc.name);
    std::printf("-- %s: p0(d0)=%.4f p1(d1)=%.4f, support %zu/%zu/%zu\n", label, p[0].count(d0) ? p[0][d0] : 0.0,
                p[1].count(d1) ? p[1][d1] : 0.0, p[0].size(), p[1].size(), p[2].size());
    report.line(std::string(label) + " column 0", judge(emitted[0], p[0]));
    report.line(std::string(label) + " column 1 | d0 accepted", judge(emitted[1], p[1]));
    if (dc.phase_cut) {
        if (three != 0) {
            std::printf("FAIL %s: %ld rounds committed 3 tokens with the close drafted at index 1\n", label, three);
            ++report.failures;
        } else {
            std::printf("PASS %s: no round past the drafted close (%ld rounds)\n", label, rounds);
        }
    } else {
        report.line(std::string(label) + " bonus | both accepted", judge(emitted[2], p[2]));
    }
    if (with_mtp_off) { report.line(std::string(label) + " MTP-off sampler", judge(off_counts, p[0])); }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "speculative_sampling_exact: SKIP (CUDA unavailable)\n";
        return 77;
    }
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 400;
    Report report;
    const Sampler samplers[] = {
        {"served(top-k 20, top-p 0.95)", 20, 0.95f, false},
        {"untruncated(wide)", 0, 1.0f, false},
        {"untruncated(split)", 0, 1.0f, true},
        {"top-p 0.95 only", 0, 0.95f, false},
        {"top-k 50, top-p 0.95", 50, 0.95f, false},
    };
    const DraftCase drafts[] = {
        {"d0 = top (p~0.6), d1 = top", 0, 0, 0, false},
        {"near one-hot column, d0 = top", 1, 0, 0, false},
        {"d0 far from p (rank 3), d1 rank 1", 0, 3, 1, false},
        {"d0 outside the support", 0, -1, 0, false},
        {"reply-phase cut (close = draft 1)", 0, 0, 0, true},
    };
    for (const int domain : {248320, 257}) {
        const int batch = domain > 4096 ? 256 : 512;
        for (const float temperature : {1.0f, 0.7f}) {
            for (const auto& s : samplers) {
                for (const auto& dc : drafts) {
                    // untruncated rows of the 248k vocabulary on the one-CTA wide kernel are slow: fewer rounds
                    const int iters = (s.top_k <= 0 && s.top_p >= 1.0f && !s.split_routes && domain > 4096)
                                          ? std::max(1, iterations / 4)
                                          : (domain > 4096 ? iterations : iterations / 2);
                    run_case(report, domain, temperature, s, dc, batch, iters, &dc == &drafts[0]);
                }
            }
        }
    }
    if (report.failures != 0) {
        std::printf("speculative_sampling_exact: FAIL (%d)\n", report.failures);
        return 1;
    }
    std::printf("speculative_sampling_exact: PASS\n");
    return 0;
}
