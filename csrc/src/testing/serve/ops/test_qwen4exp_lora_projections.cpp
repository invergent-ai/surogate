// Random adapters on the attention and linear-attention projections of qwen4exp (Qwen4-35B-A3B),
// against an FP64 CPU reference of the PEFT modules, at the model's own shapes: hidden 2048; full
// attention 16 query heads over 2 KV heads of 256 (q_proj 8192 rows = query and gate interleaved
// by head, k_proj / v_proj 512, o_proj 4096 -> 2048); gated delta net 16 key heads and 32 value
// heads of 128 (in_proj_qkv 8192, in_proj_z 4096, in_proj_a / in_proj_b 32, out_proj 4096 -> 2048).
//
// The adapters are bound by the serving binders (family::bind_lora_gated_attention + o_proj as
// bind_lora_moe_hybrid registers it, family::bind_lora_gdn) and set by their PEFT module names, so
// the check covers the binders' row mapping (q_proj's per-head interleave onto the converter's
// query and gate rows) as well as the arithmetic. The projections run through:
//   - Variant::attention_projection (q, k, v and gate, apply_lora_qkv + the gate port),
//   - Variant::gdn_input_projection (in_proj_qkv, in_proj_z: apply_lora_gdn_input),
//   - the calls Variant::attention_output_projection, gdn_output_projection and
//     gdn_norm_control_projection make before their hyper-connection combine / gating: the base
//     projection, then family::apply_lora on the same weight and port (o_proj, out_proj, a, b).
// Lines, per projection output and round width T in {1, 5, 64, 300}:
//   1. a zero adapter (B = 0) gives the base output bit for bit;
//   2. the adapter's effect (adapted - base) matches scale * B (A x) in FP64 (relative L2 < 0.03),
//      and the adapted output matches (W + scale * B A) x in FP64 (relative L2 < 1.2e-2);
//   3. a mixed round (tokens on the random adapter, the zero one and none) gives each token the
//      bits it has in the uniform round of its kind (reported; checked against FP64 too).
// With --artifact PATH the weights are full-attention layer 3 and linear-attention layer 0 of a
// converted artifact (BF16 projections as served); otherwise synthetic BF16 weights.
// Usage: sinfer_qwen4exp_lora_projection_test [--artifact PATH] [--full-layer N] [--gdn-layer N]

#include "targets/qwen4exp/impl/variant.h"

#include "api/ops/linear.h"
#include "api/ops/lora_store.h"
#include "api/ops/scatter.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/engine_context.h"
#include "family/impl/lora_bind.h"
#include "family/impl/lora_gdn.h"
#include "family/impl/lora_hook.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;
using V = targets::qwen4exp::detail::Variant;

namespace {

constexpr int kHidden = 2048;
constexpr int kRank   = 16;
constexpr float kScale = 2.0F; // alpha 32 / r 16, folded into A by the store (exact)
constexpr int kMaxTokens = 300;

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) { ++g_failures; }
}

struct Context {
    ops::EngineOpsContext context;
    Context() { ops::bind_ops_context(&context); }
    ~Context() {
        ops::lora_clear_round();
        ops::bind_ops_context(nullptr);
    }
};

std::vector<std::uint16_t> normal_bits(std::size_t count, std::uint32_t seed, float sigma) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, sigma);
    std::vector<std::uint16_t> out(count);
    for (auto& v : out) { v = f32_to_bf16(dist(rng)); }
    return out;
}

/// A BF16 [n, k] projection as the engine serves it, with its values on the host.
struct Bf16Weight {
    int n = 0, k = 0;
    std::vector<std::uint16_t> bits;
    DeviceBuffer device;
    Weight weight{};
    void finish() {
        device = to_device(bits);
        weight = {};
        weight.qtype   = QType::BF16_CTRL;
        weight.layout  = QuantLayout::Contiguous;
        weight.payload = weight.qdata = device.p;
        weight.payload_bytes = bits.size() * 2;
        weight.n = weight.shape[0] = weight.padded_shape[0] = n;
        weight.k = weight.shape[1] = weight.padded_shape[1] = k;
        weight.shape[2] = weight.shape[3] = weight.padded_shape[2] = weight.padded_shape[3] = 1;
        weight.ndim = 2;
    }
    double at(int row, int col) const { return bf16_to_f32(bits[static_cast<std::size_t>(row) * k + col]); }
};

void synthetic(Bf16Weight& w, int n, int k, std::uint32_t seed) {
    w.n = n;
    w.k = k;
    w.bits = normal_bits(static_cast<std::size_t>(n) * k, seed, 1.0F / std::sqrt(static_cast<float>(k)));
    w.finish();
}

void from_artifact(Bf16Weight& w, const artifact::Reader& reader, const std::string& name, int n, int k) {
    const auto span = reader.payload(name).data;
    const std::size_t count = static_cast<std::size_t>(n) * k;
    if (span.size() != count * 2) {
        throw std::runtime_error(name + ": " + std::to_string(span.size()) + " bytes, expected BF16 [" +
                                 std::to_string(n) + ", " + std::to_string(k) + "]");
    }
    w.n = n;
    w.k = k;
    w.bits.resize(count);
    std::memcpy(w.bits.data(), span.data(), span.size());
    w.finish();
}

/// One PEFT module's adapter: A [rank, in], B [out, rank], host BF16 bits and values.
struct Module {
    std::string name;
    int layer = 0, in = 0, out = 0;
    std::vector<std::uint16_t> a, b;
    /// scale * B (A x) for x [in, T] (column t at x[t * in]), FP64 with A and B as stored
    /// (the store folds the scale into A; 2 is exact).
    std::vector<double> delta(const std::vector<double>& x, int tokens) const {
        std::vector<double> ax(static_cast<std::size_t>(kRank) * tokens, 0.0), y(static_cast<std::size_t>(out) * tokens, 0.0);
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < kRank; ++r) {
                double s = 0.0;
                for (int i = 0; i < in; ++i) { s += bf16_to_f32(a[static_cast<std::size_t>(r) * in + i]) * x[static_cast<std::size_t>(t) * in + i]; }
                ax[static_cast<std::size_t>(t) * kRank + r] = s * kScale;
            }
            for (int o = 0; o < out; ++o) {
                double s = 0.0;
                for (int r = 0; r < kRank; ++r) { s += bf16_to_f32(b[static_cast<std::size_t>(o) * kRank + r]) * ax[static_cast<std::size_t>(t) * kRank + r]; }
                y[static_cast<std::size_t>(t) * out + o] = s;
            }
        }
        return y;
    }
};

Module make_module(const std::string& name, int layer, int in, int out, std::uint32_t seed, float b_sigma) {
    Module m;
    m.name  = name;
    m.layer = layer;
    m.in    = in;
    m.out   = out;
    m.a     = normal_bits(static_cast<std::size_t>(kRank) * in, seed, 1.0F / std::sqrt(static_cast<float>(in)));
    m.b     = normal_bits(static_cast<std::size_t>(out) * kRank, seed + 1, b_sigma);
    return m;
}

/// FP64 rows [row0, row0 + rows) of W x, x [k, T].
std::vector<double> base_rows(const Bf16Weight& w, int row0, int rows, const std::vector<double>& x, int tokens) {
    std::vector<double> y(static_cast<std::size_t>(rows) * tokens, 0.0);
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int i = 0; i < w.k; ++i) { s += w.at(row0 + r, i) * x[static_cast<std::size_t>(t) * w.k + i]; }
            y[static_cast<std::size_t>(t) * rows + r] = s;
        }
    }
    return y;
}

double rel_l2(const std::vector<double>& got, const std::vector<double>& want) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) { return INFINITY; }
        num += (got[i] - want[i]) * (got[i] - want[i]);
        den += want[i] * want[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

std::vector<std::uint16_t> bits_of(const Tensor& t) {
    test::cuda_synchronize();
    return from_device<std::uint16_t>(t.data, t.numel());
}

std::vector<double> values_of(const std::vector<std::uint16_t>& bits) {
    std::vector<double> v(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) { v[i] = bf16_to_f32(bits[i]); }
    return v;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) { return 77; }
    std::string artifact_path;
    int full_layer = 3, gdn_layer = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--artifact" && i + 1 < argc) { artifact_path = argv[++i]; }
        else if (arg == "--full-layer" && i + 1 < argc) { full_layer = std::atoi(argv[++i]); }
        else if (arg == "--gdn-layer" && i + 1 < argc) { gdn_layer = std::atoi(argv[++i]); }
    }
    try {
        Context context;
        family::TextGeometry g;
        g.hidden             = kHidden;
        g.query_heads        = 16;
        g.kv_heads           = 2;
        g.head_dim           = 256;
        g.gdn_conv_kernel    = 4;
        g.gdn_key_heads      = 16;
        g.gdn_key_head_dim   = 128;
        g.gdn_value_heads    = 32;
        g.gdn_value_head_dim = 128;
        const int q = g.query_size(), kv = g.kv_size(), fused_rows = 2 * q + 2 * kv;
        const int conv = g.convolution_dim(), vd = g.value_dim(), heads = g.gdn_value_heads;

        Bf16Weight qkgv, wo, qkvz, ab, gdn_out;
        if (artifact_path.empty()) {
            std::cout << "weights: synthetic BF16\n";
            synthetic(qkgv, fused_rows, kHidden, 11);
            synthetic(wo, kHidden, q, 12);
            synthetic(qkvz, conv + vd, kHidden, 13);
            synthetic(ab, 2 * heads, kHidden, 14);
            synthetic(gdn_out, kHidden, vd, 15);
        } else {
            std::cout << "weights: " << artifact_path << " full-attention layer " << full_layer
                      << ", linear-attention layer " << gdn_layer << "\n";
            const artifact::Reader reader(artifact_path);
            const std::string fa = "text/layers/" + std::to_string(full_layer) + "/attention/";
            const std::string la = "text/layers/" + std::to_string(gdn_layer) + "/gdn/";
            from_artifact(qkgv, reader, fa + "query_key_gate_value", fused_rows, kHidden);
            from_artifact(wo, reader, fa + "output", kHidden, q);
            from_artifact(qkvz, reader, la + "query_key_value_z", conv + vd, kHidden);
            from_artifact(ab, reader, la + "a_b_projection", 2 * heads, kHidden);
            from_artifact(gdn_out, reader, la + "output", kHidden, vd);
        }

        V::FullAttentionProjectionWeights attention{};
        attention.geometry             = g;
        attention.query_key_gate_value = qkgv.weight;
        V::GdnProjectionWeights gdn{};
        gdn.geometry          = g;
        gdn.query_key_value_z = qkvz.weight;
        gdn.a_b_projection    = ab.weight;
        DeviceBuffer dt_bias(static_cast<std::size_t>(heads) * 4);
        dt_bias.fill(0);
        gdn.dt_bias = Tensor(dt_bias.p, DType::FP32, {heads});
        struct LinearLayer {
            const V::GdnProjectionWeights& projection;
            const Weight& output;
        } linear{gdn, gdn_out.weight};

        auto& store = ops::lora_store_for_current_device();
        store.configure(2, kRank, kMaxTokens);
        family::bind_lora_gated_attention(store, full_layer, attention, g);
        store.register_module(full_layer, "o_proj", {wo.weight.qdata, family::kOutputPort, q, kHidden});
        family::bind_lora_gdn(store, gdn_layer, linear, g);
        store.ensure_banks();
        store.set_active(true);

        // Slot 0: random adapter on every module; slot 1: the same modules with B = 0.
        // B large enough that the effect is of the base's size: the BF16 rounding of the adapted
        // output (half an ulp of a value near 1) then stays well inside the effect's 3 % line.
        const float b_sigma = 1.0F / 8.0F;
        std::vector<Module> modules = {
            make_module("self_attn.q_proj", full_layer, kHidden, 2 * q, 100, b_sigma),
            make_module("self_attn.k_proj", full_layer, kHidden, kv, 110, b_sigma),
            make_module("self_attn.v_proj", full_layer, kHidden, kv, 120, b_sigma),
            make_module("self_attn.o_proj", full_layer, q, kHidden, 130, b_sigma),
            make_module("linear_attn.in_proj_qkv", gdn_layer, kHidden, conv, 140, b_sigma),
            make_module("linear_attn.in_proj_z", gdn_layer, kHidden, vd, 150, b_sigma),
            make_module("linear_attn.in_proj_a", gdn_layer, kHidden, heads, 160, b_sigma),
            make_module("linear_attn.in_proj_b", gdn_layer, kHidden, heads, 170, b_sigma),
            make_module("linear_attn.out_proj", gdn_layer, vd, kHidden, 180, b_sigma),
        };
        std::map<std::string, const Module*> by_name;
        for (const auto& m : modules) {
            store.set_module_slot(m.layer, m.name, 0, m.a, m.b, kRank, m.in, m.out, kScale);
            store.set_module_slot(m.layer, m.name, 1, m.a, std::vector<std::uint16_t>(m.b.size(), 0), kRank,
                                  m.in, m.out, kScale);
            by_name[m.name] = &m;
        }

        DeviceArena arena(std::size_t{512} << 20);
        WorkspaceArena workspace(std::size_t{256} << 20);
        for (const int tokens : {1, 5, 64, 300}) {
            auto arena_scope = arena.scope();
            const auto x_bits   = normal_bits(static_cast<std::size_t>(kHidden) * tokens, 1000 + tokens, 1.0F);
            const auto xo_bits  = normal_bits(static_cast<std::size_t>(q) * tokens, 2000 + tokens, 1.0F);
            const auto xg_bits  = normal_bits(static_cast<std::size_t>(vd) * tokens, 3000 + tokens, 1.0F);
            const auto x  = values_of(x_bits);
            const auto xo = values_of(xo_bits);
            const auto xg = values_of(xg_bits);
            DeviceBuffer dx = to_device(x_bits), dxo = to_device(xo_bits), dxg = to_device(xg_bits);
            const Tensor hidden(dx.p, DType::BF16, {kHidden, tokens});
            const Tensor attn_in(dxo.p, DType::BF16, {q, tokens});
            const Tensor gdn_in(dxg.p, DType::BF16, {vd, tokens});
            Tensor slots_t = arena.alloc(DType::I32, {tokens});

            // Every output of one round, in a fixed order.
            const std::vector<std::pair<std::string, int>> outputs = {
                {"query", q}, {"gate", q}, {"key", kv}, {"value", kv}, {"o_proj", kHidden},
                {"gdn qkv", conv}, {"gdn z", vd}, {"gdn a", heads}, {"gdn b", heads}, {"out_proj", kHidden}};
            const auto round = [&](const std::vector<int>& slots) {
                CUDA_CHECK(cudaMemcpy(slots_t.data, slots.data(), slots.size() * 4, cudaMemcpyHostToDevice));
                ops::lora_set_round({.slots = &slots_t, .scratch = store.scratch(tokens)});
                auto scope = arena.scope();
                std::map<std::string, Tensor> t;
                for (const auto& [name, rows] : outputs) { t[name] = arena.alloc(DType::BF16, {rows, tokens}); }
                V::attention_projection(hidden, attention, t["query"], t["gate"], t["key"], t["value"],
                                        family::TextPhase::Prefill, workspace, nullptr);
                ops::linear(attn_in, wo.weight, t["o_proj"], ops::LinearPolicy::A16Only, workspace, nullptr);
                family::apply_lora(wo.weight, family::kOutputPort, attn_in, t["o_proj"], nullptr);
                V::gdn_input_projection(hidden, gdn, t["gdn qkv"], t["gdn z"], family::TextPhase::Prefill,
                                        workspace, nullptr);
                {
                    auto ws = workspace.scope();
                    Tensor both = workspace.alloc(DType::BF16, {2 * heads, tokens});
                    ops::linear(hidden, ab.weight, both, ops::LinearPolicy::A16Only, workspace, nullptr);
                    ops::extract_bf16_columns(both, 0, t["gdn a"], nullptr);
                    ops::extract_bf16_columns(both, heads, t["gdn b"], nullptr);
                }
                family::apply_lora(ab.weight, family::kGdnAPort, hidden, t["gdn a"], nullptr);
                family::apply_lora(ab.weight, family::kGdnBPort, hidden, t["gdn b"], nullptr);
                ops::linear(gdn_in, gdn_out.weight, t["out_proj"], ops::LinearPolicy::A16Only, workspace, nullptr);
                family::apply_lora(gdn_out.weight, family::kGdnOutputPort, gdn_in, t["out_proj"], nullptr);
                std::map<std::string, std::vector<std::uint16_t>> bits;
                for (const auto& [name, rows] : outputs) { bits[name] = bits_of(t[name]); }
                return bits;
            };
            const auto base  = round(std::vector<int>(tokens, -1));
            const auto zero  = round(std::vector<int>(tokens, 1));
            const auto rand  = round(std::vector<int>(tokens, 0));
            std::vector<int> mixed(tokens);
            for (int i = 0; i < tokens; ++i) { mixed[i] = i % 3 == 0 ? 0 : (i % 3 == 1 ? -1 : 1); }
            const auto mix = round(mixed);

            // FP64 references: the base rows and the PEFT deltas, mapped onto the serving outputs.
            const auto dq   = by_name["self_attn.q_proj"]->delta(x, tokens); // [2q] per token, interleaved
            std::map<std::string, std::vector<double>> want_base, want_delta;
            want_base["query"] = base_rows(qkgv, 0, q, x, tokens);
            want_base["key"]   = base_rows(qkgv, q, kv, x, tokens);
            want_base["gate"]  = base_rows(qkgv, q + kv, q, x, tokens);
            want_base["value"] = base_rows(qkgv, 2 * q + kv, kv, x, tokens);
            want_delta["query"].assign(static_cast<std::size_t>(q) * tokens, 0.0);
            want_delta["gate"].assign(static_cast<std::size_t>(q) * tokens, 0.0);
            for (int t = 0; t < tokens; ++t) {
                for (int i = 0; i < q; ++i) {
                    const int head = i / g.head_dim, d = i % g.head_dim;
                    const std::size_t src = static_cast<std::size_t>(t) * 2 * q + head * 2 * g.head_dim + d;
                    want_delta["query"][static_cast<std::size_t>(t) * q + i] = dq[src];
                    want_delta["gate"][static_cast<std::size_t>(t) * q + i]  = dq[src + g.head_dim];
                }
            }
            want_delta["key"]      = by_name["self_attn.k_proj"]->delta(x, tokens);
            want_delta["value"]    = by_name["self_attn.v_proj"]->delta(x, tokens);
            want_base["o_proj"]    = base_rows(wo, 0, kHidden, xo, tokens);
            want_delta["o_proj"]   = by_name["self_attn.o_proj"]->delta(xo, tokens);
            want_base["gdn qkv"]   = base_rows(qkvz, 0, conv, x, tokens);
            want_delta["gdn qkv"]  = by_name["linear_attn.in_proj_qkv"]->delta(x, tokens);
            want_base["gdn z"]     = base_rows(qkvz, conv, vd, x, tokens);
            want_delta["gdn z"]    = by_name["linear_attn.in_proj_z"]->delta(x, tokens);
            want_base["gdn a"]     = base_rows(ab, 0, heads, x, tokens);
            want_delta["gdn a"]    = by_name["linear_attn.in_proj_a"]->delta(x, tokens);
            want_base["gdn b"]     = base_rows(ab, heads, heads, x, tokens);
            want_delta["gdn b"]    = by_name["linear_attn.in_proj_b"]->delta(x, tokens);
            want_base["out_proj"]  = base_rows(gdn_out, 0, kHidden, xg, tokens);
            want_delta["out_proj"] = by_name["linear_attn.out_proj"]->delta(xg, tokens);

            for (const auto& [name, rows] : outputs) {
                const std::string at = name + " T=" + std::to_string(tokens);
                check(zero.at(name) == base.at(name), at + ": zero adapter == base bit for bit");
                const auto b = values_of(base.at(name));
                const auto r = values_of(rand.at(name));
                std::vector<double> effect(r.size()), whole(r.size());
                for (std::size_t i = 0; i < r.size(); ++i) {
                    effect[i] = r[i] - b[i];
                    whole[i]  = want_base[name][i] + want_delta[name][i];
                }
                const double e_err = rel_l2(effect, want_delta[name]);
                const double w_err = rel_l2(r, whole);
                const double b_err = rel_l2(b, want_base[name]);
                double share = 0.0, base_norm = 0.0;
                for (std::size_t i = 0; i < r.size(); ++i) {
                    share += want_delta[name][i] * want_delta[name][i];
                    base_norm += want_base[name][i] * want_base[name][i];
                }
                share = std::sqrt(share / std::max(base_norm, 1e-300));
                check(e_err < 0.03 && w_err < 1.2e-2,
                      at + ": random adapter effect rel-L2 " + std::to_string(e_err) + " (< 0.03), output " +
                          std::to_string(w_err) + " (< 1.2e-2), base " + std::to_string(b_err) +
                          ", |effect| / |base| " + std::to_string(share));
                // Mixed round: each token against its uniform round's bits, and against FP64.
                std::int64_t differ = 0;
                std::vector<double> mixed_want, mixed_got;
                const auto m = values_of(mix.at(name));
                for (int t = 0; t < tokens; ++t) {
                    const auto& uniform = mixed[t] == 0 ? rand.at(name) : (mixed[t] == 1 ? zero.at(name) : base.at(name));
                    for (int i = 0; i < rows; ++i) {
                        const std::size_t k = static_cast<std::size_t>(t) * rows + i;
                        differ += mix.at(name)[k] != uniform[k];
                        mixed_got.push_back(m[k]);
                        mixed_want.push_back(want_base[name][k] + (mixed[t] == 0 ? want_delta[name][k] : 0.0));
                    }
                }
                const double m_err = rel_l2(mixed_got, mixed_want);
                std::cout << "info " << at << ": mixed round " << differ << " values differ from the uniform rounds\n";
                check(m_err < 1.2e-2, at + ": mixed round vs FP64 rel-L2 " + std::to_string(m_err) + " (< 1.2e-2)");
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL exception: " << e.what() << "\n";
        return 1;
    }
    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << " (" << g_failures << " failed)\n";
    return g_failures == 0 ? 0 : 1;
}
