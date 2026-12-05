// Routed-expert LoRA on a mixture whose shared expert runs on the native route (Qwen4-35B-A3B:
// NVFP4 W4A4 routed experts, a BF16 shared expert, 256 experts, top-8, FFN 512,
// hidden 2048 -- the registered qwen3.6 geometry).
//
// What it checks, through the public sparse_moe op, on the routes the engine serves:
//   1. An all-zero adapter (B = 0, the trainer's initial state) gives a round BIT-IDENTICAL to a
//      base round, on the default route (W4A4 runner for rounds of two or more tokens, the decode
//      kernels for one) and on --moe-route w4a16, at every width. Below the runner's crossover
//      (w4a16, or SUROGATE_SERVE_MOE_TRTLLM_MIN set in the environment: the hybrid route) rounds of
//      two or more tokens run the small-T kernels, adapter rounds included.
//   2. A random adapter matches an FP64 CPU reference of W + scale * B A on the routed experts:
//      the base GEMMs read the route's inputs (FP4-rounded on the W4A4 route), the adapter's deltas
//      the BF16 ones. Whole-output error against the reference and the error of the adapter's own
//      effect (adapted - base), both routes.
//   3. Mixed rounds (some tokens with the adapter, some without) give each token the bits it has
//      in a uniform round of its kind; a captured graph replays an adapter round bit for bit.
//   4. The binder refuses router modules for such a mixture; its BF16 shared expert takes adapters
//      (gate_proj / up_proj / down_proj, applied where the native route computes it), which every
//      check above carries too: the adapter adapts the routed experts AND the shared expert.
// With --artifact PATH --layer N the mixture is that layer of a converted artifact (real weights,
// scales and activation calibration); otherwise synthetic weights at the same dimensions.

#include "ops/op_tester.h"
#include "ops/parallel_rows.h"

#include "api/ops/lora_store.h"
#include "api/ops/sparse_moe.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/engine_context.h"
#include "family/impl/lora_bind.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

namespace {

constexpr ops::SparseMoeGeometry kGeometry = ops::kSparseMoeQwen36Geometry;
constexpr int kHidden       = kGeometry.hidden;        // 2048
constexpr int kExperts      = kGeometry.experts;       // 256
constexpr int kTopK         = kGeometry.experts_per_token;
constexpr int kInter        = kGeometry.intermediate;  // 512
constexpr int kShared       = kGeometry.shared_intermediate;
constexpr int kRank         = 16;
constexpr float kLoraScale  = 2.0F; // alpha 32 / r 16, folded into A by the store
constexpr int kPool         = 1024; // tokens in the input pool; the widest round
constexpr int kOracleTokens = 48;   // tokens per round the FP64 reference evaluates

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) { ++g_failures; }
}

// --- NVFP4 ---------------------------------------------------------------------------------------

constexpr float kE2m1[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};

/// Byte offset of the e4m3 scale of (row, 16-group) in the BlockScaleK16M128x4 plane.
std::size_t scale_offset(std::int64_t row, std::int64_t group, std::int64_t k_tiles) {
    const std::int64_t inner = row % 128;
    return static_cast<std::size_t>(((row / 128) * k_tiles + group / 4) * 512 + (inner % 32) * 16 + (inner / 32) * 4 +
                                    group % 4);
}

float e4m3_value(std::uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

/// One stacked NVFP4 matrix: codes then (256-aligned) swizzled scales in one device buffer, and the
/// values they stand for (times the per-row-block second level) on the host.
struct Nvfp4Matrix {
    std::int64_t n = 0, k = 0;
    std::vector<std::uint8_t> payload;
    std::size_t scale_offset_bytes = 0;
    std::vector<float> dequant; // [n][k]
    DeviceBuffer device;
    Weight weight{};

    void finish() {
        device = to_device(payload);
        weight = {};
        weight.qtype         = QType::NVFP4;
        weight.layout        = QuantLayout::BlockScaleK16M128x4;
        weight.scale_dtype   = DType::FP8_E4M3FN;
        weight.payload       = device.p;
        weight.payload_bytes = payload.size();
        weight.qdata         = device.p;
        weight.scales        = static_cast<std::uint8_t*>(device.p) + scale_offset_bytes;
        weight.group_size    = 16;
        weight.group         = 16;
        weight.ndim          = 2;
        weight.shape[0] = weight.padded_shape[0] = static_cast<std::int32_t>(n);
        weight.shape[1] = weight.padded_shape[1] = static_cast<std::int32_t>(k);
        weight.shape[2] = weight.shape[3] = weight.padded_shape[2] = weight.padded_shape[3] = 1;
        weight.n = static_cast<std::int32_t>(n);
        weight.k = static_cast<std::int32_t>(k);
        weight.weight_scale_divisor = 1.0F;
        weight.input_scale_divisor  = 1.0F;
    }
    void layout(std::int64_t rows, std::int64_t columns) {
        n = rows;
        k = columns;
        const std::size_t codes = static_cast<std::size_t>(n * k / 2);
        scale_offset_bytes      = (codes + 255) / 256 * 256;
        payload.assign(scale_offset_bytes + static_cast<std::size_t>(n * k / 16) + 4, 0);
        dequant.assign(static_cast<std::size_t>(n * k), 0.0F);
    }
    /// Values of the stored codes, times `second(row)`.
    template <class Second>
    void decode(Second&& second) {
        const std::int64_t k_tiles = k / 64;
        parallel_rows(static_cast<std::int32_t>(n), [&](std::int32_t row) {
            const float s2 = second(row);
            for (std::int64_t group = 0; group < k / 16; ++group) {
                const float sf = e4m3_value(payload[scale_offset_bytes + scale_offset(row, group, k_tiles)]);
                for (int i = 0; i < 16; ++i) {
                    const std::size_t element = static_cast<std::size_t>(row * k + group * 16 + i);
                    const std::uint8_t byte   = payload[element / 2];
                    const std::uint8_t code   = (i & 1) == 0 ? (byte & 0x0F) : (byte >> 4);
                    const float magnitude     = kE2m1[code & 7] * sf * s2;
                    dequant[element]          = (code & 8) != 0 ? -magnitude : magnitude;
                }
            }
        });
    }
    /// Quantises `source(row, column) / second(row)` (rows in parallel), keeping the decoded values.
    template <class Source, class Second>
    void encode(Source&& source, Second&& second) {
        const std::int64_t k_tiles = k / 64;
        parallel_rows(static_cast<std::int32_t>(n), [&](std::int32_t row) {
            const float s2 = second(row);
            std::vector<float> values(static_cast<std::size_t>(k));
            for (std::int64_t c = 0; c < k; ++c) { values[c] = source(row, c) / s2; }
            for (std::int64_t group = 0; group < k / 16; ++group) {
                float amax = 0.0F;
                for (int i = 0; i < 16; ++i) { amax = std::max(amax, std::fabs(values[group * 16 + i])); }
                const __nv_fp8_e4m3 stored(amax > 0.0F ? amax / 6.0F : 1.0F);
                const float sf      = static_cast<float>(stored);
                const float inverse = sf > 0.0F ? 1.0F / sf : 0.0F;
                payload[scale_offset_bytes + scale_offset(row, group, k_tiles)] = stored.__x;
                for (int i = 0; i < 16; ++i) {
                    const float value = values[group * 16 + i];
                    const float norm  = std::fabs(value) * inverse;
                    int best          = 0;
                    for (int c = 1; c < 8; ++c) {
                        if (std::fabs(norm - kE2m1[c]) < std::fabs(norm - kE2m1[best])) { best = c; }
                    }
                    const std::uint8_t code = static_cast<std::uint8_t>((std::signbit(value) ? 8 : 0) | best);
                    const std::size_t element = static_cast<std::size_t>(row * k + group * 16 + i);
                    std::uint8_t& byte = payload[element / 2];
                    byte = (i & 1) == 0 ? static_cast<std::uint8_t>((byte & 0xF0) | code)
                                        : static_cast<std::uint8_t>((byte & 0x0F) | (code << 4));
                    dequant[element] = (std::signbit(value) ? -1.0F : 1.0F) * kE2m1[best] * sf * s2;
                }
            }
        });
    }
};

/// The W4A4 runner's activation rounding: blocks of 16 share e4m3(blockmax * scale / 6).
void round_to_nvfp4(std::vector<double>& values, float activation_scale) {
    for (std::size_t base = 0; base < values.size(); base += 16) {
        double block_max = 0.0;
        for (std::size_t i = base; i < base + 16; ++i) { block_max = std::max(block_max, std::fabs(values[i])); }
        const __nv_fp8_e4m3 stored(static_cast<float>(block_max * activation_scale / 6.0));
        const double sf = static_cast<double>(static_cast<float>(stored));
        if (!(sf > 0.0)) {
            for (std::size_t i = base; i < base + 16; ++i) { values[i] = 0.0; }
            continue;
        }
        const double step = sf / static_cast<double>(activation_scale);
        for (std::size_t i = base; i < base + 16; ++i) {
            const double norm = std::fabs(values[i]) / step;
            int best          = 0;
            for (int c = 1; c < 8; ++c) {
                if (std::fabs(norm - kE2m1[c]) < std::fabs(norm - kE2m1[best])) { best = c; }
            }
            values[i] = std::copysign(kE2m1[best] * step, values[i]);
        }
    }
}

double bf16_round(double value) { return bf16_to_f32(f32_to_bf16(static_cast<float>(value))); }
double silu(double v) { return v / (1.0 + std::exp(-v)); }

// --- the mixture ---------------------------------------------------------------------------------

struct Mixture {
    std::vector<std::uint16_t> router_bits;   // [experts + 1][hidden]
    std::vector<float> router;
    Nvfp4Matrix gate_up;                      // [experts][up; gate][hidden]
    Nvfp4Matrix down;                         // [experts][hidden][inter]
    std::vector<float> gate_up_scale, down_scale, gate_up_act, down_act, gate_up_alpha, down_alpha;
    std::vector<std::uint16_t> shared_gate_up_bits, shared_down_bits; // [gate; up][hidden], [hidden][shared]
    std::vector<float> shared_gate_up, shared_down;
    DeviceBuffer d_router, d_shared_gate_up, d_shared_down, d_gate_up_scale, d_down_scale, d_gate_up_act,
        d_down_act, d_gate_up_alpha, d_down_alpha;
    ops::SparseMoeWeights weights{};

    void upload() {
        gate_up.finish();
        down.finish();
        d_router         = to_device(router_bits);
        d_shared_gate_up = to_device(shared_gate_up_bits);
        d_shared_down    = to_device(shared_down_bits);
        d_gate_up_scale  = to_device(gate_up_scale);
        d_down_scale     = to_device(down_scale);
        d_gate_up_act    = to_device(gate_up_act);
        d_down_act       = to_device(down_act);
        d_gate_up_alpha  = to_device(gate_up_alpha);
        d_down_alpha     = to_device(down_alpha);
        const auto bf16_weight = [](void* data, int rows, int columns) {
            Weight w{};
            w.payload = w.qdata = data;
            w.payload_bytes     = static_cast<std::uint64_t>(rows) * columns * 2;
            w.qtype             = QType::BF16_CTRL;
            w.layout            = QuantLayout::Contiguous;
            w.ndim              = 2;
            w.n = w.shape[0] = w.padded_shape[0] = rows;
            w.k = w.shape[1] = w.padded_shape[1] = columns;
            w.shape[2] = w.shape[3] = w.padded_shape[2] = w.padded_shape[3] = 1;
            return w;
        };
        weights                          = {};
        weights.router_shared_gate       = bf16_weight(d_router.p, kExperts + 1, kHidden);
        weights.routed_gate_up           = gate_up.weight;
        weights.routed_down              = down.weight;
        weights.shared_gate_up           = bf16_weight(d_shared_gate_up.p, 2 * kShared, kHidden);
        weights.shared_down              = bf16_weight(d_shared_down.p, kHidden, kShared);
        weights.experts_per_token        = kTopK;
        weights.routed_gate_up_scale     = static_cast<const float*>(d_gate_up_scale.p);
        weights.routed_down_scale        = static_cast<const float*>(d_down_scale.p);
        weights.routed_gate_up_act_scale = static_cast<const float*>(d_gate_up_act.p);
        weights.routed_gate_up_alpha     = static_cast<const float*>(d_gate_up_alpha.p);
        weights.routed_down_act_scale    = static_cast<const float*>(d_down_act.p);
        weights.routed_down_alpha        = static_cast<const float*>(d_down_alpha.p);
    }
};

std::vector<float> normal(std::size_t count, std::uint32_t seed, float sigma) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0F, sigma);
    std::vector<float> out(count);
    for (auto& v : out) { v = d(rng); }
    return out;
}

void bf16_pair(const std::vector<float>& source, std::vector<std::uint16_t>& bits, std::vector<float>& values) {
    bits.resize(source.size());
    values.resize(source.size());
    for (std::size_t i = 0; i < source.size(); ++i) {
        bits[i]   = f32_to_bf16(source[i]);
        values[i] = bf16_to_f32(bits[i]);
    }
}

/// Synthetic weights: N(0, 1/sqrt(k)) per row, a per-expert second level far from one, gate/up
/// halves stored [up; gate] as the runner reads them. Activation scales are set later (calibrate).
void synthesize(Mixture& m) {
    bf16_pair(normal(static_cast<std::size_t>(kExperts + 1) * kHidden, 11, 0.03F), m.router_bits, m.router);
    m.gate_up_scale.resize(2 * kExperts);
    m.down_scale.resize(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        m.gate_up_scale[2 * e] = m.gate_up_scale[2 * e + 1] = 0.5F + 0.25F * static_cast<float>(e % 7);
        m.down_scale[e] = 0.75F + 0.2F * static_cast<float>(e % 5);
    }
    const auto row_source = [](std::uint64_t seed, float sigma) {
        return [=](std::int64_t row, std::int64_t column) {
            // A cheap deterministic normal per (row, column): Box-Muller on two hashed uniforms.
            std::uint64_t h = (seed * 0x9E3779B97F4A7C15ULL) ^ (static_cast<std::uint64_t>(row) * 0xBF58476D1CE4E5B9ULL) ^
                              (static_cast<std::uint64_t>(column) * 0x94D049BB133111EBULL);
            h ^= h >> 31; h *= 0x7FB5D329728EA185ULL; h ^= h >> 27; h *= 0x81DADEF4BC2EB9DDULL; h ^= h >> 33;
            const double u1 = (static_cast<double>(h & 0xFFFFFFFFULL) + 0.5) / 4294967296.0;
            const double u2 = (static_cast<double>(h >> 32) + 0.5) / 4294967296.0;
            return static_cast<float>(sigma * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        };
    };
    m.gate_up.layout(static_cast<std::int64_t>(kExperts) * 2 * kInter, kHidden);
    m.gate_up.encode(row_source(21, 1.0F / std::sqrt(static_cast<float>(kHidden))),
                     [&](std::int64_t row) { return m.gate_up_scale[2 * (row / (2 * kInter)) + (row % (2 * kInter)) / kInter]; });
    m.down.layout(static_cast<std::int64_t>(kExperts) * kHidden, kInter);
    m.down.encode(row_source(22, 1.0F / std::sqrt(static_cast<float>(kInter))),
                  [&](std::int64_t row) { return m.down_scale[row / kHidden]; });
    bf16_pair(normal(static_cast<std::size_t>(2 * kShared) * kHidden, 23, 1.0F / std::sqrt(static_cast<float>(kHidden))),
              m.shared_gate_up_bits, m.shared_gate_up);
    bf16_pair(normal(static_cast<std::size_t>(kHidden) * kShared, 24, 1.0F / std::sqrt(static_cast<float>(kShared))),
              m.shared_down_bits, m.shared_down);
}

template <class T>
std::vector<T> read_array(const artifact::Reader& reader, const std::string& name, std::size_t count) {
    const auto span = reader.payload(name).data;
    if (span.size() < count * sizeof(T)) { throw std::runtime_error(name + ": too short"); }
    std::vector<T> out(count);
    std::memcpy(out.data(), span.data(), count * sizeof(T));
    return out;
}

/// One layer of a converted Qwen4 artifact, in the engine's own layout.
void load_layer(Mixture& m, const std::string& path, int layer) {
    const artifact::Reader reader(path);
    const std::string prefix = "text/layers/" + std::to_string(layer) + "/mlp/";
    m.router_bits = read_array<std::uint16_t>(reader, prefix + "router_shared_gate",
                                               static_cast<std::size_t>(kExperts + 1) * kHidden);
    m.router.resize(m.router_bits.size());
    for (std::size_t i = 0; i < m.router.size(); ++i) { m.router[i] = bf16_to_f32(m.router_bits[i]); }
    m.shared_gate_up_bits = read_array<std::uint16_t>(reader, prefix + "shared_gate_up",
                                                      static_cast<std::size_t>(2 * kShared) * kHidden);
    m.shared_down_bits = read_array<std::uint16_t>(reader, prefix + "shared_down",
                                                   static_cast<std::size_t>(kHidden) * kShared);
    m.shared_gate_up.resize(m.shared_gate_up_bits.size());
    m.shared_down.resize(m.shared_down_bits.size());
    for (std::size_t i = 0; i < m.shared_gate_up.size(); ++i) { m.shared_gate_up[i] = bf16_to_f32(m.shared_gate_up_bits[i]); }
    for (std::size_t i = 0; i < m.shared_down.size(); ++i) { m.shared_down[i] = bf16_to_f32(m.shared_down_bits[i]); }
    m.gate_up_scale = read_array<float>(reader, prefix + "routed_gate_up_scale", 2 * kExperts);
    m.down_scale    = read_array<float>(reader, prefix + "routed_down_scale", kExperts);
    m.gate_up_act   = read_array<float>(reader, prefix + "routed_gate_up_act_scale", kExperts);
    m.gate_up_alpha = read_array<float>(reader, prefix + "routed_gate_up_alpha", kExperts);
    m.down_act      = read_array<float>(reader, prefix + "routed_down_act_scale", kExperts);
    m.down_alpha    = read_array<float>(reader, prefix + "routed_down_alpha", kExperts);
    const auto matrix = [&](Nvfp4Matrix& out, const std::string& name, std::int64_t rows, std::int64_t columns) {
        const auto* descriptor = std::get_if<artifact::TensorDescriptor>(reader.find(name));
        if (descriptor == nullptr || descriptor->format != artifact::NumericFormat::NVFP4) {
            throw std::runtime_error(name + ": not an NVFP4 tensor");
        }
        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(columns)};
        const artifact::BlockScaleGeometry g = artifact::block_scale_geometry(artifact::NumericFormat::NVFP4, shape);
        out.n = rows;
        out.k = columns;
        const auto span = reader.payload(name).data;
        out.payload.assign(reinterpret_cast<const std::uint8_t*>(span.data()),
                           reinterpret_cast<const std::uint8_t*>(span.data()) + span.size());
        out.scale_offset_bytes = g.scale_plane_offset;
        out.dequant.assign(static_cast<std::size_t>(rows * columns), 0.0F);
    };
    matrix(m.gate_up, prefix + "routed_gate_up", static_cast<std::int64_t>(kExperts) * 2 * kInter, kHidden);
    matrix(m.down, prefix + "routed_down", static_cast<std::int64_t>(kExperts) * kHidden, kInter);
    m.gate_up.decode([&](std::int64_t row) { return m.gate_up_scale[2 * (row / (2 * kInter)) + (row % (2 * kInter)) / kInter]; });
    m.down.decode([&](std::int64_t row) { return m.down_scale[row / kHidden]; });
}

// --- the adapter ---------------------------------------------------------------------------------

/// Host A and B per expert and part (gate, up, down), BF16 values; the store folds alpha/r (2, exact) into A.
struct Adapter {
    std::array<std::vector<float>, 3> a, b;          // [experts][rank][k], [experts][n][rank]
    std::array<std::vector<std::uint16_t>, 3> a_bits, b_bits;
    std::array<std::vector<float>, 3> sa, sb;        // the shared expert's: [rank][k], [n][rank]
    std::array<std::vector<std::uint16_t>, 3> sa_bits, sb_bits;
    static int in_of(int part) { return part == 2 ? kInter : kHidden; }
    static int out_of(int part) { return part == 2 ? kHidden : kInter; }
    static int shared_in_of(int part) { return part == 2 ? kShared : kHidden; }
    static int shared_out_of(int part) { return part == 2 ? kHidden : kShared; }
};

Adapter make_adapter(std::uint32_t seed, float b_sigma) {
    Adapter out;
    for (int part = 0; part < 3; ++part) {
        const int in = Adapter::in_of(part), n = Adapter::out_of(part);
        bf16_pair(normal(static_cast<std::size_t>(kExperts) * kRank * in, seed + 10 * part,
                         1.0F / std::sqrt(static_cast<float>(in))),
                  out.a_bits[part], out.a[part]);
        if (b_sigma > 0.0F) {
            bf16_pair(normal(static_cast<std::size_t>(kExperts) * n * kRank, seed + 10 * part + 5, b_sigma),
                      out.b_bits[part], out.b[part]);
        } else {
            out.b_bits[part].assign(static_cast<std::size_t>(kExperts) * n * kRank, 0);
            out.b[part].assign(out.b_bits[part].size(), 0.0F);
        }
        const int sin = Adapter::shared_in_of(part), sn = Adapter::shared_out_of(part);
        bf16_pair(normal(static_cast<std::size_t>(kRank) * sin, seed + 100 + 10 * part,
                         1.0F / std::sqrt(static_cast<float>(sin))),
                  out.sa_bits[part], out.sa[part]);
        if (b_sigma > 0.0F) {
            bf16_pair(normal(static_cast<std::size_t>(sn) * kRank, seed + 100 + 10 * part + 5, b_sigma),
                      out.sb_bits[part], out.sb[part]);
        } else {
            out.sb_bits[part].assign(static_cast<std::size_t>(sn) * kRank, 0);
            out.sb[part].assign(out.sb_bits[part].size(), 0.0F);
        }
    }
    return out;
}

void load_adapter(ops::LoraStore& store, const Adapter& adapter) {
    static constexpr const char* kNames[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int e = 0; e < kExperts; ++e) {
        for (int part = 0; part < 3; ++part) {
            const int in = Adapter::in_of(part), n = Adapter::out_of(part);
            const auto a0 = adapter.a_bits[part].begin() + static_cast<std::ptrdiff_t>(e) * kRank * in;
            const auto b0 = adapter.b_bits[part].begin() + static_cast<std::ptrdiff_t>(e) * n * kRank;
            store.set_module_slot(0, "mlp.experts." + std::to_string(e) + "." + kNames[part], 0,
                                  std::vector<std::uint16_t>(a0, a0 + kRank * in),
                                  std::vector<std::uint16_t>(b0, b0 + static_cast<std::ptrdiff_t>(n) * kRank),
                                  kRank, in, n, kLoraScale);
        }
    }
    for (int part = 0; part < 3; ++part) {
        store.set_module_slot(0, std::string("mlp.shared_expert.") + kNames[part], 0, adapter.sa_bits[part],
                              adapter.sb_bits[part], kRank, Adapter::shared_in_of(part), Adapter::shared_out_of(part),
                              kLoraScale);
    }
}

// --- the FP64 reference --------------------------------------------------------------------------

/// out = sum_k w_k y_{e_k}(x) + sigmoid(g . x) shared(x) for the engine's selected experts `ids`.
/// a4: the W4A4 runner's arithmetic (FP4-rounded inputs to both base GEMMs, BF16 gated product);
/// otherwise the BF16-activation kernels'. The adapter's deltas read the BF16 input and, on the
/// down side, bf16(act) on the W4A4 route, act itself otherwise.
std::vector<double> reference(const Mixture& m, const std::vector<float>& x, const int* ids, bool a4,
                              const Adapter* adapter) {
    std::vector<double> xd(x.begin(), x.end());
    const auto dot = [](const float* w, const double* v, int k) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) { s += static_cast<double>(w[i]) * v[i]; }
        return s;
    };
    std::vector<double> scores(kExperts + 1);
    for (int r = 0; r <= kExperts; ++r) { scores[r] = dot(&m.router[static_cast<std::size_t>(r) * kHidden], xd.data(), kHidden); }
    double top = -1e300;
    for (int k = 0; k < kTopK; ++k) { top = std::max(top, scores[ids[k]]); }
    std::array<double, kTopK> weight{};
    double sum = 0.0;
    for (int k = 0; k < kTopK; ++k) { sum += weight[k] = std::exp(scores[ids[k]] - top); }
    std::vector<double> out(kHidden, 0.0);
    for (int k = 0; k < kTopK; ++k) {
        const int e = ids[k];
        std::vector<double> xq = xd;
        if (a4) { round_to_nvfp4(xq, m.gate_up_act[e]); }
        std::array<std::vector<double>, 2> low;
        if (adapter != nullptr) {
            for (int part = 0; part < 2; ++part) {
                low[part].resize(kRank);
                for (int r = 0; r < kRank; ++r) {
                    low[part][r] = kLoraScale * dot(&adapter->a[part][(static_cast<std::size_t>(e) * kRank + r) * kHidden], xd.data(), kHidden);
                }
            }
        }
        std::vector<double> act(kInter);
        for (int j = 0; j < kInter; ++j) {
            const std::size_t up_row   = static_cast<std::size_t>(e) * 2 * kInter + j;
            const std::size_t gate_row = up_row + kInter;
            double up   = dot(&m.gate_up.dequant[up_row * kHidden], xq.data(), kHidden);
            double gate = dot(&m.gate_up.dequant[gate_row * kHidden], xq.data(), kHidden);
            if (a4) {
                up   = bf16_round(up);
                gate = bf16_round(gate);
            }
            if (adapter != nullptr) {
                double dg = 0.0, du = 0.0;
                for (int r = 0; r < kRank; ++r) {
                    dg += adapter->b[0][(static_cast<std::size_t>(e) * kInter + j) * kRank + r] * low[0][r];
                    du += adapter->b[1][(static_cast<std::size_t>(e) * kInter + j) * kRank + r] * low[1][r];
                }
                gate += dg;
                up += du;
                if (a4) {
                    gate = bf16_round(gate);
                    up   = bf16_round(up);
                }
            }
            act[j] = silu(gate) * up;
        }
        std::vector<double> act_q = act;
        if (a4) { round_to_nvfp4(act_q, m.down_act[e]); }
        std::vector<double> low_down;
        if (adapter != nullptr) {
            std::vector<double> act_l = act;
            if (a4) { for (auto& v : act_l) { v = bf16_round(v); } }
            low_down.resize(kRank);
            for (int r = 0; r < kRank; ++r) {
                low_down[r] = kLoraScale * dot(&adapter->a[2][(static_cast<std::size_t>(e) * kRank + r) * kInter], act_l.data(), kInter);
            }
        }
        const double w = weight[k] / sum;
        for (int h = 0; h < kHidden; ++h) {
            double y = dot(&m.down.dequant[(static_cast<std::size_t>(e) * kHidden + h) * kInter], act_q.data(), kInter);
            if (adapter != nullptr) {
                for (int r = 0; r < kRank; ++r) {
                    y += adapter->b[2][(static_cast<std::size_t>(e) * kHidden + h) * kRank + r] * low_down[r];
                }
            }
            out[h] += w * y;
        }
    }
    // The shared expert (BF16, the native route) and its own adapter deltas: gate / up before the SwiGLU, down onto
    // its output, all reading BF16 inputs (the act the down projection reads is BF16 in the engine).
    std::array<std::vector<double>, 2> shared_low;
    if (adapter != nullptr) {
        for (int part = 0; part < 2; ++part) {
            shared_low[part].resize(kRank);
            for (int r = 0; r < kRank; ++r) {
                shared_low[part][r] = kLoraScale * dot(&adapter->sa[part][static_cast<std::size_t>(r) * kHidden], xd.data(), kHidden);
            }
        }
    }
    std::vector<double> shared_act(kShared);
    for (int j = 0; j < kShared; ++j) {
        double gate = dot(&m.shared_gate_up[static_cast<std::size_t>(j) * kHidden], xd.data(), kHidden);
        double up   = dot(&m.shared_gate_up[static_cast<std::size_t>(kShared + j) * kHidden], xd.data(), kHidden);
        if (adapter != nullptr) {
            for (int r = 0; r < kRank; ++r) {
                gate += adapter->sb[0][static_cast<std::size_t>(j) * kRank + r] * shared_low[0][r];
                up += adapter->sb[1][static_cast<std::size_t>(j) * kRank + r] * shared_low[1][r];
            }
        }
        shared_act[j] = silu(gate) * up;
    }
    std::vector<double> shared_low_down;
    if (adapter != nullptr) {
        std::vector<double> act_l = shared_act;
        for (auto& v : act_l) { v = bf16_round(v); }
        shared_low_down.resize(kRank);
        for (int r = 0; r < kRank; ++r) {
            shared_low_down[r] = kLoraScale * dot(&adapter->sa[2][static_cast<std::size_t>(r) * kShared], act_l.data(), kShared);
        }
    }
    const double shared_gate = 1.0 / (1.0 + std::exp(-scores[kExperts]));
    for (int h = 0; h < kHidden; ++h) {
        double y = dot(&m.shared_down[static_cast<std::size_t>(h) * kShared], shared_act.data(), kShared);
        if (adapter != nullptr) {
            for (int r = 0; r < kRank; ++r) { y += adapter->sb[2][static_cast<std::size_t>(h) * kRank + r] * shared_low_down[r]; }
        }
        out[h] += shared_gate * y;
    }
    return out;
}

/// The reference's own top-8, to count rounds whose selection the engine resolved differently.
bool same_selection(const Mixture& m, const std::vector<float>& x, const int* ids) {
    std::vector<std::pair<double, int>> scores(kExperts);
    for (int r = 0; r < kExperts; ++r) {
        double s = 0.0;
        for (int i = 0; i < kHidden; ++i) {
            s += static_cast<double>(m.router[static_cast<std::size_t>(r) * kHidden + i]) * x[i];
        }
        scores[r] = {-s, r};
    }
    std::partial_sort(scores.begin(), scores.begin() + kTopK, scores.end());
    std::array<int, kTopK> mine{}, theirs{};
    for (int k = 0; k < kTopK; ++k) { mine[k] = scores[k].second; theirs[k] = ids[k]; }
    std::sort(mine.begin(), mine.end());
    std::sort(theirs.begin(), theirs.end());
    return mine == theirs;
}

// --- engine rounds -------------------------------------------------------------------------------

struct Round {
    std::vector<std::uint16_t> bits; // [tokens][hidden]
    std::vector<std::int32_t> ids;   // [tokens][top-k]
};

enum class Mode { Base, Uniform, PerToken };

struct Engine {
    ops::LoraStore* store = nullptr;
    const ops::SparseMoeWeights* weights = nullptr;
    DeviceBuffer input; // [pool][hidden] BF16
    cudaStream_t stream = nullptr;

    Round run(ops::SparseMoeRoute route, int tokens, Mode mode, const std::vector<std::int32_t>& slots = {},
              bool graph = false) {
        ops::set_sparse_moe_route(route);
        const std::size_t count = static_cast<std::size_t>(kHidden) * tokens;
        DeviceBuffer out(count * 2);
        DeviceBuffer captured(static_cast<std::size_t>(tokens) * kTopK * 4);
        DeviceBuffer slot_buffer(std::max<std::size_t>(1, slots.size()) * 4);
        if (!slots.empty()) { slot_buffer.copy_from_host(slots.data(), slots.size() * 4); }
        Tensor slot_tensor(slot_buffer.p, DType::I32, {tokens});
        Tensor x(input.p, DType::BF16, {kHidden, tokens});
        Tensor destination(out.p, DType::BF16, {kHidden, tokens});
        WorkspaceArena workspace(ops::sparse_moe_workspace_capacity_bytes(
            kGeometry, QType::NVFP4, QType::NVFP4, tokens, tokens, ops::SparseMoeRouting::ByWidth, true));
        const ops::SparseMoeCaptureTarget target{static_cast<std::int32_t*>(captured.p), tokens, kTopK};
        const auto launch = [&]() {
            CUDA_CHECK(cudaMemsetAsync(out.p, 0, count * 2, stream));
            ops::sparse_moe(x, *weights, ops::SparseMoeEpilogue::AddResidual, destination, workspace, stream,
                            ops::SparseMoeRoundHook{}, ops::SparseMoeRouting::ByWidth);
        };
        const auto body = [&]() {
            ops::ScopedSparseMoeCapture scope(graph ? nullptr : &target);
            if (!graph) {
                launch();
                return;
            }
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaMemsetAsync(out.p, 0xFF, count * 2, stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(g));
        };
        if (mode == Mode::Base) {
            ops::ScopedLoraBaseRound base(true);
            body();
        } else {
            ops::LoraRound round;
            round.scratch      = store->scratch(tokens);
            round.uniform_cell = store->uniform_cell();
            if (mode == Mode::Uniform) {
                round.uniform = true;
                store->write_uniform_slot(0, stream);
            } else {
                round.slots = &slot_tensor;
            }
            ops::lora_set_round(round);
            body();
            ops::lora_clear_round();
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        Round result;
        result.bits.resize(count);
        out.copy_to_host(result.bits.data(), count * 2);
        result.ids.resize(static_cast<std::size_t>(tokens) * kTopK);
        if (!graph) { captured.copy_to_host(result.ids.data(), result.ids.size() * 4); }
        return result;
    }
};

std::vector<int> sample_tokens(int tokens) {
    std::vector<int> out;
    if (tokens <= kOracleTokens) {
        out.resize(tokens);
        std::iota(out.begin(), out.end(), 0);
        return out;
    }
    for (int i = 0; i < kOracleTokens; ++i) { out.push_back(static_cast<int>(static_cast<std::int64_t>(i) * tokens / kOracleTokens)); }
    return out;
}

struct Errors {
    double rel_l2 = 0.0, max_abs = 0.0, max_ref = 0.0;
    int flips = 0, compared = 0;
};

/// Engine round vs the reference on sampled tokens (tokens whose selection the reference resolves
/// differently are counted and left out).
Errors versus_reference(const Mixture& m, const std::vector<std::vector<float>>& pool, const Round& round, int tokens,
                        bool a4, const Adapter* adapter) {
    const std::vector<int> picks = sample_tokens(tokens);
    std::vector<std::vector<double>> refs(picks.size());
    std::vector<char> flipped(picks.size(), 0);
    parallel_rows(static_cast<std::int32_t>(picks.size()), [&](std::int32_t i) {
        const int t = picks[i];
        const int* ids = &round.ids[static_cast<std::size_t>(t) * kTopK];
        flipped[i] = same_selection(m, pool[t], ids) ? 0 : 1;
        refs[i] = reference(m, pool[t], ids, a4, adapter);
    });
    Errors e;
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < picks.size(); ++i) {
        if (flipped[i]) { ++e.flips; continue; }
        ++e.compared;
        for (int h = 0; h < kHidden; ++h) {
            const double got = bf16_to_f32(round.bits[static_cast<std::size_t>(picks[i]) * kHidden + h]);
            const double ref = refs[i][h];
            num += (got - ref) * (got - ref);
            den += ref * ref;
            e.max_abs = std::max(e.max_abs, std::fabs(got - ref));
            e.max_ref = std::max(e.max_ref, std::fabs(ref));
        }
    }
    e.rel_l2 = std::sqrt(num / std::max(den, 1e-300));
    return e;
}

/// The adapter's effect: (adapted - base) of the engine against the same of the reference.
double delta_error(const Mixture& m, const std::vector<std::vector<float>>& pool, const Round& base, const Round& adapted,
                   int tokens, bool a4, const Adapter& adapter, double& delta_share) {
    const std::vector<int> picks = sample_tokens(tokens);
    std::vector<std::vector<double>> ref_base(picks.size()), ref_adapted(picks.size());
    std::vector<char> usable(picks.size(), 0);
    parallel_rows(static_cast<std::int32_t>(picks.size()), [&](std::int32_t i) {
        const int t = picks[i];
        const int* ids_base    = &base.ids[static_cast<std::size_t>(t) * kTopK];
        const int* ids_adapted = &adapted.ids[static_cast<std::size_t>(t) * kTopK];
        usable[i] = std::equal(ids_base, ids_base + kTopK, ids_adapted) && same_selection(m, pool[t], ids_base);
        if (!usable[i]) { return; }
        ref_base[i]    = reference(m, pool[t], ids_base, a4, nullptr);
        ref_adapted[i] = reference(m, pool[t], ids_base, a4, &adapter);
    });
    double num = 0.0, den = 0.0, out = 0.0;
    for (std::size_t i = 0; i < picks.size(); ++i) {
        if (!usable[i]) { continue; }
        for (int h = 0; h < kHidden; ++h) {
            const std::size_t at = static_cast<std::size_t>(picks[i]) * kHidden + h;
            const double got = bf16_to_f32(adapted.bits[at]) - bf16_to_f32(base.bits[at]);
            const double ref = ref_adapted[i][h] - ref_base[i][h];
            num += (got - ref) * (got - ref);
            den += ref * ref;
            out += ref_base[i][h] * ref_base[i][h];
        }
    }
    delta_share = std::sqrt(den / std::max(out, 1e-300));
    return std::sqrt(num / std::max(den, 1e-300));
}

bool same_bits(const Round& a, const Round& b) { return a.bits == b.bits; }

int differing_tokens(const Round& a, const Round& b, int tokens) {
    int count = 0;
    for (int t = 0; t < tokens; ++t) {
        if (!std::equal(a.bits.begin() + static_cast<std::ptrdiff_t>(t) * kHidden,
                        a.bits.begin() + static_cast<std::ptrdiff_t>(t + 1) * kHidden,
                        b.bits.begin() + static_cast<std::ptrdiff_t>(t) * kHidden)) {
            ++count;
        }
    }
    return count;
}

const char* route_name(ops::SparseMoeRoute route) {
    return route == ops::SparseMoeRoute::W4A16 ? "w4a16" : "auto";
}

/// The auto route's first runner width: the engine's crossover, SUROGATE_SERVE_MOE_TRTLLM_MIN when
/// set (read the way the op reads it).
int auto_runner_min() {
    const char* raw = std::getenv("SUROGATE_SERVE_MOE_TRTLLM_MIN");
    if (raw == nullptr || *raw == '\0') { return ops::kSparseMoeTrtllmMinTokens; }
    const long parsed = std::strtol(raw, nullptr, 10);
    return parsed > 0 ? static_cast<int>(parsed) : ops::kSparseMoeTrtllmMinTokens;
}

/// Whether a round of `tokens` runs the W4A4 runner on `route`.
bool runs_w4a4(ops::SparseMoeRoute route, int tokens) {
    return route == ops::SparseMoeRoute::Auto && tokens >= auto_runner_min();
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) { return 77; }
    std::string artifact_path;
    int layer = 0;
    bool quick = false;
    float sigma_divisor = 8.0F;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--artifact" && i + 1 < argc) { artifact_path = argv[++i]; }
        else if (arg == "--layer" && i + 1 < argc) { layer = std::atoi(argv[++i]); }
        else if (arg == "--quick") { quick = true; }
        else if (arg == "--sigma-divisor" && i + 1 < argc) { sigma_divisor = static_cast<float>(std::atof(argv[++i])); }
    }
    try {
        Mixture m;
        std::vector<std::vector<float>> pool(kPool);
        if (artifact_path.empty()) {
            std::cout << "mixture: synthetic (qwen4 dimensions)\n";
            synthesize(m);
        } else {
            std::cout << "mixture: " << artifact_path << " layer " << layer << "\n";
            load_layer(m, artifact_path, layer);
            // The runner's alpha should be the decode route's second level over the activation scale.
            double worst_up = 0.0, worst_down = 0.0, worst_halves = 0.0;
            for (int e = 0; e < kExperts; ++e) {
                worst_up = std::max(worst_up, std::fabs(double(m.gate_up_alpha[e]) * m.gate_up_act[e] / m.gate_up_scale[2 * e] - 1.0));
                worst_down = std::max(worst_down, std::fabs(double(m.down_alpha[e]) * m.down_act[e] / m.down_scale[e] - 1.0));
                worst_halves = std::max(worst_halves, std::fabs(double(m.gate_up_scale[2 * e + 1]) / m.gate_up_scale[2 * e] - 1.0));
            }
            std::printf("  layer scales: |alpha * act / scale2 - 1| max gate_up %.3e, down %.3e; gate/up halves differ by %.3e; "
                        "act scale gate_up [%.4g, %.4g], down [%.4g, %.4g]\n",
                        worst_up, worst_down, worst_halves,
                        *std::min_element(m.gate_up_act.begin(), m.gate_up_act.end()),
                        *std::max_element(m.gate_up_act.begin(), m.gate_up_act.end()),
                        *std::min_element(m.down_act.begin(), m.down_act.end()),
                        *std::max_element(m.down_act.begin(), m.down_act.end()));
        }
        // Inputs: N(0, sigma) in BF16. A real layer's activation scales fix the range its FP4
        // blocks were calibrated for; the inputs stay well inside it.
        float sigma = 1.0F;
        if (!artifact_path.empty()) {
            const float amax = 2688.0F / *std::max_element(m.gate_up_act.begin(), m.gate_up_act.end());
            sigma = amax / sigma_divisor;
            std::printf("  input sigma %.4g (calibrated gate/up range %.4g / %.3g)\n", sigma, amax, sigma_divisor);
        }
        std::vector<std::uint16_t> pool_bits(static_cast<std::size_t>(kPool) * kHidden);
        {
            const std::vector<float> values = normal(pool_bits.size(), 31, sigma);
            for (std::size_t i = 0; i < values.size(); ++i) { pool_bits[i] = f32_to_bf16(values[i]); }
            for (int t = 0; t < kPool; ++t) {
                pool[t].resize(kHidden);
                for (int h = 0; h < kHidden; ++h) { pool[t][h] = bf16_to_f32(pool_bits[static_cast<std::size_t>(t) * kHidden + h]); }
            }
        }
        const Adapter zero    = make_adapter(101, 0.0F);
        const Adapter adapter = make_adapter(201, 0.05F);
        if (artifact_path.empty()) {
            // Synthetic activation calibration: the input's range, and the adapted SwiGLU's.
            float amax_x = 0.0F;
            for (const auto& token : pool) { for (float v : token) { amax_x = std::max(amax_x, std::fabs(v)); } }
            m.gate_up_act.assign(kExperts, 2688.0F / (1.25F * amax_x));
            double amax_act = 0.0;
            for (int t = 0; t < 32; ++t) {
                std::vector<std::pair<double, int>> scores(kExperts);
                for (int r = 0; r < kExperts; ++r) {
                    double s = 0.0;
                    for (int i = 0; i < kHidden; ++i) { s += static_cast<double>(m.router[static_cast<std::size_t>(r) * kHidden + i]) * pool[t][i]; }
                    scores[r] = {-s, r};
                }
                std::partial_sort(scores.begin(), scores.begin() + kTopK, scores.end());
                for (int k = 0; k < kTopK; ++k) {
                    const int e = scores[k].second;
                    for (int j = 0; j < kInter; ++j) {
                        double up = 0.0, gate = 0.0;
                        for (int i = 0; i < kHidden; ++i) {
                            up += m.gate_up.dequant[(static_cast<std::size_t>(e) * 2 * kInter + j) * kHidden + i] * pool[t][i];
                            gate += m.gate_up.dequant[(static_cast<std::size_t>(e) * 2 * kInter + kInter + j) * kHidden + i] * pool[t][i];
                        }
                        amax_act = std::max(amax_act, std::fabs(silu(gate) * up));
                    }
                }
            }
            m.down_act.assign(kExperts, static_cast<float>(2688.0 / (3.0 * amax_act)));
            m.gate_up_alpha.resize(kExperts);
            m.down_alpha.resize(kExperts);
            for (int e = 0; e < kExperts; ++e) {
                m.gate_up_alpha[e] = m.gate_up_scale[2 * e] / m.gate_up_act[e];
                m.down_alpha[e]    = m.down_scale[e] / m.down_act[e];
            }
        }
        m.upload();

        ops::EngineOpsContext context;
        ops::bind_ops_context(&context);
        ops::LoraStore& store = ops::lora_store_for_current_device();
        store.configure(/*slots=*/1, /*max_rank=*/kRank, /*max_tokens=*/kPool);
        family::bind_lora_moe(store, 0, m.weights);
        store.ensure_banks();
        ops::lora_set_active(true);
        check(store.moe_scratch() != nullptr, "binder: the W4A4 adapter scratch was allocated");
        {
            bool accepted = true;
            try {
                store.set_module_slot(0, "mlp.shared_expert.gate_proj", 0, std::vector<std::uint16_t>(kRank * kHidden),
                                      std::vector<std::uint16_t>(kShared * kRank), kRank, kHidden, kShared, 1.0F);
            } catch (const std::invalid_argument& error) {
                accepted = false;
                std::cout << "  (refusal: " << error.what() << ")\n";
            }
            check(accepted, "binder: a BF16 shared expert's gate_proj takes an adapter");
            bool refused = false;
            try {
                store.set_module_slot(0, "mlp.shared_expert.gate_up_proj", 0, std::vector<std::uint16_t>(kRank * kHidden),
                                      std::vector<std::uint16_t>(2 * kShared * kRank), kRank, kHidden, 2 * kShared, 1.0F);
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, "binder: a fused shared gate_up_proj (no such checkpoint tensor) is refused");
            refused = false;
            try {
                store.set_module_slot(0, "mlp.gate", 0, std::vector<std::uint16_t>(kRank * kHidden),
                                      std::vector<std::uint16_t>(kExperts * kRank), kRank, kHidden, kExperts, 1.0F);
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, "binder: a router module is refused");
        }

        Engine engine;
        engine.store   = &store;
        engine.weights = &m.weights;
        engine.input   = to_device(pool_bits);
        CUDA_CHECK(cudaStreamCreateWithFlags(&engine.stream, cudaStreamNonBlocking));
        ops::sparse_moe_prepare(m.weights, kPool, engine.stream);

        const std::vector<int> widths = quick ? std::vector<int>{1, 2, 17, 64} : std::vector<int>{1, 2, 3, 8, 17, 46, 47, 64, 257, 1024};
        std::cout << "auto route: W4A4 runner from " << auto_runner_min() << " tokens\n";
        const std::vector<ops::SparseMoeRoute> routes{ops::SparseMoeRoute::Auto, ops::SparseMoeRoute::W4A16};

        // 1. Zero adapter == base, bit for bit.
        load_adapter(store, zero);
        std::vector<std::vector<Round>> base(routes.size());
        for (std::size_t r = 0; r < routes.size(); ++r) {
            for (int tokens : widths) {
                if (routes[r] == ops::SparseMoeRoute::W4A16 && tokens > 257) { base[r].push_back({}); continue; }
                const Round b = engine.run(routes[r], tokens, Mode::Base);
                const Round z = engine.run(routes[r], tokens, Mode::Uniform);
                const std::string what = std::string("zero adapter == base bit for bit, route ") + route_name(routes[r]) +
                                         ", T=" + std::to_string(tokens) + " (" +
                                         std::to_string(differing_tokens(b, z, tokens)) + " tokens differ)";
                check(same_bits(b, z) && b.ids == z.ids, what);
                base[r].push_back(b);
            }
        }

        // 2. Random adapter against the FP64 reference.
        load_adapter(store, adapter);
        for (std::size_t r = 0; r < routes.size(); ++r) {
            for (std::size_t w = 0; w < widths.size(); ++w) {
                const int tokens = widths[w];
                if (base[r][w].bits.empty()) { continue; }
                if (tokens != 1 && tokens != 2 && tokens != 17 && tokens != 46 && tokens != 64 && tokens != 1024) { continue; }
                const bool a4 = runs_w4a4(routes[r], tokens);
                const Round lora = engine.run(routes[r], tokens, Mode::Uniform);
                const Errors eb = versus_reference(m, pool, base[r][w], tokens, a4, nullptr);
                const Errors el = versus_reference(m, pool, lora, tokens, a4, &adapter);
                double share = 0.0;
                const double de = delta_error(m, pool, base[r][w], lora, tokens, a4, adapter, share);
                // A real layer's W4A4 base round sits further from this reference than the synthetic
                // one does (the activation-rounding model, not the adapter): the adapted round is held
                // to the base round's own distance there.
                const double limit = a4 ? std::max(2.5e-2, artifact_path.empty() ? 0.0 : 1.25 * eb.rel_l2) : 1.2e-2;
                char line[512];
                std::snprintf(line, sizeof line,
                              "reference, route %s (%s), T=%d: base rel-L2 %.3e, adapter rel-L2 %.3e (limit %.1e; "
                              "max |err| %.3e of max |ref| %.3e; %d/%d tokens, %d selection flips); adapter effect "
                              "%.1f %% of the output, its error rel-L2 %.3e (limit %.2f)",
                              route_name(routes[r]), a4 ? "W4A4" : "W4A16", tokens, eb.rel_l2, el.rel_l2, limit,
                              el.max_abs, el.max_ref, el.compared, el.compared + el.flips, el.flips, 100.0 * share, de,
                              a4 ? 0.15 : 0.03);
                check((eb.rel_l2 < limit || (a4 && !artifact_path.empty())) && el.rel_l2 < limit && de < (a4 ? 0.15 : 0.03) && share > 0.05 &&
                          el.compared >= (el.compared + el.flips) * 3 / 4,
                      line);
            }
        }

        // 3. Mixed rounds: each token carries the bits of a uniform round of its own kind.
        for (const ops::SparseMoeRoute route : routes) {
            for (int tokens : quick ? std::vector<int>{2, 64} : std::vector<int>{2, 17, 46, 64, 1024}) {
                if (route == ops::SparseMoeRoute::W4A16 && tokens > 257) { continue; }
                std::vector<std::int32_t> slots(tokens);
                for (int t = 0; t < tokens; ++t) { slots[t] = (t % 3 == 1) ? -1 : 0; }
                const Round base_round = engine.run(route, tokens, Mode::Base);
                const Round lora_round = engine.run(route, tokens, Mode::Uniform);
                const Round mixed      = engine.run(route, tokens, Mode::PerToken, slots);
                int wrong = 0;
                for (int t = 0; t < tokens; ++t) {
                    const Round& expected = slots[t] < 0 ? base_round : lora_round;
                    wrong += std::equal(mixed.bits.begin() + static_cast<std::ptrdiff_t>(t) * kHidden,
                                        mixed.bits.begin() + static_cast<std::ptrdiff_t>(t + 1) * kHidden,
                                        expected.bits.begin() + static_cast<std::ptrdiff_t>(t) * kHidden) ? 0 : 1;
                }
                check(wrong == 0, std::string("mixed round, route ") + route_name(route) + ", T=" + std::to_string(tokens) +
                                  ": every token has its uniform round's bits (" + std::to_string(wrong) + " differ)");
            }
            for (int tokens : {2, 17, 64}) {
                const Round eager = engine.run(route, tokens, Mode::Uniform);
                const Round replay = engine.run(route, tokens, Mode::Uniform, {}, /*graph=*/true);
                check(same_bits(eager, replay), std::string("captured adapter round replays bit for bit, route ") +
                                                route_name(route) + ", T=" + std::to_string(tokens));
            }
        }
        CUDA_CHECK(cudaStreamDestroy(engine.stream));
        ops::bind_ops_context(nullptr);
    } catch (const std::exception& error) {
        std::cout << "FAIL exception: " << error.what() << "\n";
        return 1;
    }
    std::cout << (g_failures == 0 ? "ALL PASS" : "FAILURES: " + std::to_string(g_failures)) << "\n";
    return g_failures == 0 ? 0 : 1;
}
