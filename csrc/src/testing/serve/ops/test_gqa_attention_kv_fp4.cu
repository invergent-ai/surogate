// The packed FP4 K/V cache (--kv-cache-dtype fp4, ops/kernel/gqa_attention_kv_fp4.cuh) against BF16
// storage of the same values, bit for bit:
//  (1) codec: blocks of 16 made by ops::kv_fp4_round_trip from random inputs whose block maxima
//      span 1e-5 .. 3e3 (E4M3 subnormal and clamped scales included), all-zero and one-nonzero
//      blocks: the GPU encoder's rows decode to the round trip's BF16 bits, the CPU encoder writes
//      the same bytes, and the CPU decoder gives the same bits;
//  (2) attention: one call sequence -- prompt chunks dense and QSA-sparse through every prompt
//      route, batched decode / verify rounds (fused append, masked lanes, sparse and dense), the
//      cached forms, the single-sequence append + cached read the draft head uses, and packed
//      prompts -- run over a BF16 cache and over an FP4 cache, every output compared bit for bit,
//      then every cache row of the FP4 planes decoded against the BF16 planes.
// Usage: sinfer_gqa_attention_kv_fp4_test [codec blocks, default 10485760]
#include "api/ops/gqa_attention.h"
#include "api/ops/kv_fp4_round_trip.h"
#include "core/arena.h"
#include "core/device.h"
#include "ops/kernel/gqa_attention_kv_fp4.cuh"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

namespace {

constexpr int kDim     = 256;
constexpr int kHeads   = 16;
constexpr int kKvHeads = 2;
constexpr int kRow     = ops::kGqaKvFp4RowBytes<kDim>;

__global__ void encode_kernel(const __nv_bfloat16* x, std::int64_t blocks, ops::GqaKvFp4* plane) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= blocks) { return; }
    ops::gqa_kv_fp4_store16<kDim>(plane, b * ops::kGqaKvFp4Block, x + b * ops::kGqaKvFp4Block);
}

__global__ void decode_kernel(const ops::GqaKvFp4* plane, std::int64_t chunks, __nv_bfloat16* out) {
    const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= chunks) { return; }
    *reinterpret_cast<int4*>(out + c * 8) = ops::gqa_kv_fp4_dequant8<kDim>(plane, c * 8);
}

std::uint16_t host_decode(const std::uint8_t* row, int d) {
    const float scale = ops::fp4kv::e4m3(row[kDim / 2 + d / 16]);
    const std::uint8_t* block_codes = row + (d / 16) * 8;
    return f32_to_bf16(ops::gqa_kv_fp4_value(block_codes, d % 16, scale));
}

// Part 1: the codec.
int codec_test(std::int64_t total_blocks) {
    constexpr std::int64_t kBatchBlocks = std::int64_t{1} << 20; // 16 Mi values a batch
    std::mt19937_64 rng(20261205);
    std::uniform_real_distribution<double> log_amax(-5.0, std::log10(3000.0));
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    std::int64_t gpu_mismatch = 0, cpu_mismatch = 0, byte_mismatch = 0, done = 0;
    std::int64_t zero_blocks = 0, subnormal_scales = 0, non_six = 0, nan_values = 0;
    while (done < total_blocks) {
        const std::int64_t blocks = std::min(kBatchBlocks, total_blocks - done);
        const std::int64_t values = blocks * ops::kGqaKvFp4Block;
        std::vector<std::uint16_t> host(static_cast<std::size_t>(values));
        for (std::int64_t b = 0; b < blocks; ++b) {
            const std::int64_t index = done + b;
            std::uint16_t* x = host.data() + b * ops::kGqaKvFp4Block;
            const double amax = std::pow(10.0, log_amax(rng));
            if (index % 97 == 0) {
                std::fill_n(x, ops::kGqaKvFp4Block, std::uint16_t{0});
            } else if (index % 89 == 0) {
                std::fill_n(x, ops::kGqaKvFp4Block, std::uint16_t{0});
                x[index % 16] = f32_to_bf16(static_cast<float>(index % 2 ? amax : -amax));
            } else {
                for (int i = 0; i < ops::kGqaKvFp4Block; ++i) {
                    // Mixed magnitudes inside a block: some values far below its maximum.
                    const float shrink = (index + i) % 5 == 0 ? 1e-3F : 1.0F;
                    x[i] = f32_to_bf16(static_cast<float>(amax) * unit(rng) * shrink);
                }
                x[index % 16] = f32_to_bf16(static_cast<float>(index % 3 ? amax : -amax));
                // A NaN poisons its block in the round trip; the cache must keep it NaN.
                if (index % 101 == 0) { x[(index / 101) % 16] = 0x7FC0; }
            }
        }
        DeviceArena arena(static_cast<std::size_t>(values) * 6 + (8U << 20));
        Tensor x = arena.alloc(DType::BF16, {kDim, static_cast<std::int32_t>(values / kDim)});
        Tensor plane = arena.alloc(DType::U8, {kRow, static_cast<std::int32_t>(values / kDim)});
        Tensor back = arena.alloc(DType::BF16, {kDim, static_cast<std::int32_t>(values / kDim)});
        CUDA_CHECK(cudaMemcpy(x.data, host.data(), x.bytes(), cudaMemcpyHostToDevice));
        ops::kv_fp4_round_trip(x, nullptr);
        encode_kernel<<<static_cast<unsigned>((blocks + 255) / 256), 256>>>(
            static_cast<const __nv_bfloat16*>(x.data), blocks, static_cast<ops::GqaKvFp4*>(plane.data));
        CUDA_CHECK(cudaGetLastError());
        decode_kernel<<<static_cast<unsigned>((values / 8 + 255) / 256), 256>>>(
            static_cast<const ops::GqaKvFp4*>(plane.data), values / 8,
            static_cast<__nv_bfloat16*>(back.data));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto rt    = from_device<std::uint16_t>(x.data, static_cast<std::size_t>(values));
        const auto gpu   = from_device<std::uint16_t>(back.data, static_cast<std::size_t>(values));
        const auto bytes = from_device<std::uint8_t>(plane.data, plane.numel());
        const auto is_nan = [](std::uint16_t h) { return (h & 0x7F80U) == 0x7F80U && (h & 0x7FU) != 0U; };
        // NaN payloads are not values: a NaN decoded where the round trip wrote one counts as equal.
        const auto same = [&](std::uint16_t a, std::uint16_t b) { return a == b || (is_nan(a) && is_nan(b)); };
        for (std::int64_t i = 0; i < values; ++i) {
            gpu_mismatch += !same(gpu[i], rt[i]);
            nan_values += is_nan(rt[i]);
        }
        for (std::int64_t b = 0; b < blocks; ++b) {
            float v[ops::kGqaKvFp4Block];
            float amax = 0.0F;
            for (int i = 0; i < ops::kGqaKvFp4Block; ++i) {
                v[i] = bf16_to_f32(rt[b * ops::kGqaKvFp4Block + i]);
                amax = std::max(amax, std::fabs(v[i]));
            }
            std::uint8_t codes[8];
            std::uint8_t scale = 0;
            ops::gqa_kv_fp4_encode16(v, codes, scale);
            const bool nan_block = v[0] != v[0];
            zero_blocks += amax == 0.0F && !nan_block;
            subnormal_scales += amax != 0.0F && !nan_block && (scale & 0x78) == 0;
            non_six += amax != 0.0F && amax == amax && amax != 6.0F * ops::fp4kv::e4m3(scale);
            const std::int64_t row = b / (kDim / 16);
            const int d            = static_cast<int>(b % (kDim / 16)) * 16;
            const std::uint8_t* gpu_row = bytes.data() + row * kRow;
            for (int i = 0; i < 8; ++i) { byte_mismatch += gpu_row[d / 2 + i] != codes[i]; }
            byte_mismatch += gpu_row[kDim / 2 + d / 16] != scale;
            for (int i = 0; i < ops::kGqaKvFp4Block; ++i) {
                cpu_mismatch += !same(f32_to_bf16(ops::gqa_kv_fp4_value(codes, i, ops::fp4kv::e4m3(scale))),
                                      rt[b * ops::kGqaKvFp4Block + i]);
            }
        }
        done += blocks;
    }
    std::cout << "codec: " << done << " blocks (" << zero_blocks << " zero, " << subnormal_scales
              << " with a subnormal scale, " << nan_values << " NaN values, " << non_six << " whose maximum is not 6 x scale): GPU "
              << gpu_mismatch << " values differ, CPU " << cpu_mismatch << " values differ, bytes "
              << byte_mismatch << " differ\n";
    return gpu_mismatch + cpu_mismatch + byte_mismatch == 0 ? 0 : 1;
}

// Part 2: attention over both caches.
struct Cache {
    PagedKVBatchLayerView view;
};

Cache make_cache(DeviceArena& arena, DType dtype, int logical_pages, int rows, int physical_pages,
                 const Tensor& tables) {
    Cache c;
    c.view.head_dim     = kDim;
    c.view.num_kv_heads = kKvHeads;
    c.view.dtype        = dtype;
    const int extent    = paged_kv_row_extent(dtype, kDim);
    c.view.k_pages      = arena.alloc(dtype, {extent, kPagedKVPageSize, kKvHeads, physical_pages});
    c.view.v_pages      = arena.alloc(dtype, {extent, kPagedKVPageSize, kKvHeads, physical_pages});
    CUDA_CHECK(cudaMemset(c.view.k_pages.data, 0, c.view.k_pages.bytes()));
    CUDA_CHECK(cudaMemset(c.view.v_pages.data, 0, c.view.v_pages.bytes()));
    c.view.block_tables = tables;
    (void)logical_pages;
    (void)rows;
    return c;
}

struct Harness {
    std::mt19937 rng{7};
    int failures = 0;
    int compared = 0;

    void fill_bf16(const Tensor& t, float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        std::vector<std::uint16_t> host(t.numel());
        for (auto& h : host) { h = f32_to_bf16(dist(rng)); }
        CUDA_CHECK(cudaMemcpy(t.data, host.data(), t.bytes(), cudaMemcpyHostToDevice));
    }

    void compare(const std::string& label, const Tensor& a, const Tensor& b) {
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto x = from_device<std::uint16_t>(a.data, a.numel());
        const auto y = from_device<std::uint16_t>(b.data, b.numel());
        std::int64_t diff = 0, nonfinite = 0, nonzero = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            diff += x[i] != y[i];
            nonfinite += (x[i] & 0x7F80U) == 0x7F80U;
            nonzero += (x[i] & 0x7FFFU) != 0;
        }
        ++compared;
        if (diff != 0 || nonfinite != 0 || nonzero == 0) {
            ++failures;
            std::cerr << "FAIL " << label << ": " << diff << " of " << x.size() << " values differ, "
                      << nonfinite << " non-finite, " << nonzero << " nonzero\n";
        } else {
            std::cout << "ok   " << label << " (" << x.size() << " values)\n";
        }
    }
};

// A selection for `rows` query rows at `positions` (host): about a quarter of the history's blocks
// plus the query's own block and the eight before it.
std::vector<std::uint32_t> make_selection(std::mt19937& rng, const std::vector<int>& positions,
                                          int stride) {
    std::vector<std::uint32_t> words(positions.size() * static_cast<std::size_t>(stride), 0U);
    std::bernoulli_distribution pick(0.25);
    for (std::size_t r = 0; r < positions.size(); ++r) {
        if (positions[r] < 0) { continue; }
        const int own = positions[r] / 4;
        for (int block = 0; block <= own; ++block) {
            if (block >= own - 8 || pick(rng)) {
                words[r * stride + block / 32] |= 1U << (block % 32);
            }
        }
    }
    return words;
}

int attention_test() {
    constexpr int kSequences    = 3;
    constexpr int kLogicalPages = 80; // 5,120 tokens a sequence
    constexpr int kCapacity     = kLogicalPages * kPagedKVPageSize;
    constexpr int kPhysical     = kSequences * kLogicalPages + 7;
    constexpr int kStride       = (kCapacity / 4 + 31) / 32;
    constexpr float kScale      = 0.0625F;
    DeviceArena arena(std::size_t{768} << 20);
    Harness h;

    // Block tables: sequence s on table row (s + 1) % 3, its pages scattered over the pool.
    Tensor tables = arena.alloc(DType::I32, {kLogicalPages, kSequences});
    std::vector<int> table(kLogicalPages * kSequences);
    std::vector<int> physical(kPhysical);
    std::iota(physical.begin(), physical.end(), 0);
    std::shuffle(physical.begin(), physical.end(), h.rng);
    for (int i = 0; i < kLogicalPages * kSequences; ++i) { table[i] = physical[i]; }
    CUDA_CHECK(cudaMemcpy(tables.data, table.data(), tables.bytes(), cudaMemcpyHostToDevice));
    const auto row_of = [](int sequence) { return (sequence + 1) % kSequences; };

    Cache bf16 = make_cache(arena, DType::BF16, kLogicalPages, kSequences, kPhysical, tables);
    Cache fp4  = make_cache(arena, kPagedKVFp4Dtype, kLogicalPages, kSequences, kPhysical, tables);
    const ops::GqaExecutionEnvelope envelope{1, kCapacity};

    std::size_t workspace = 0;
    for (const auto& [batch, lo, hi] : std::vector<std::tuple<int, int, int>>{{1, 1, 2048}, {3, 1, 6}}) {
        const std::size_t a = ops::gqa_attention_workspace_capacity_bytes(
            kDim, kHeads, kKvHeads, DType::BF16, envelope, batch, lo, hi);
        const std::size_t b = ops::gqa_attention_workspace_capacity_bytes(
            kDim, kHeads, kKvHeads, kPagedKVFp4Dtype, envelope, batch, lo, hi);
        if (a != b) {
            ++h.failures;
            std::cerr << "FAIL workspace B=" << batch << ": BF16 " << a << " vs FP4 " << b << "\n";
        }
        workspace = std::max(workspace, a);
    }
    WorkspaceArena scratch(std::max<std::size_t>(workspace, std::size_t{64} << 20));
    DeviceBuffer mask(static_cast<std::size_t>(kSequences) * 2048 * kStride * sizeof(std::uint32_t));

    std::vector<int> length(kSequences, 0);
    // One call on both caches: q, k, v random, k and v through the model's round trip.
    const auto prompt = [&](int sequence, int width, bool sparse) {
        auto scope    = scratch.scope();
        Tensor q      = arena.alloc(DType::BF16, {kDim, kHeads, width, 1});
        Tensor k      = arena.alloc(DType::BF16, {kDim, kKvHeads, width, 1});
        Tensor v      = arena.alloc(DType::BF16, {kDim, kKvHeads, width, 1});
        Tensor pos    = arena.alloc(DType::I32, {width, 1});
        Tensor rows   = arena.alloc(DType::I32, {1});
        Tensor out_a  = arena.alloc(DType::BF16, {kDim, kHeads, width, 1});
        Tensor out_b  = arena.alloc(DType::BF16, {kDim, kHeads, width, 1});
        h.fill_bf16(q, -2.0F, 2.0F);
        h.fill_bf16(k, -3.0F, 3.0F);
        h.fill_bf16(v, -1.5F, 1.5F);
        Tensor k_flat = k.view({kDim, kKvHeads * width});
        Tensor v_flat = v.view({kDim, kKvHeads * width});
        ops::kv_fp4_round_trip(k_flat, nullptr);
        ops::kv_fp4_round_trip(v_flat, nullptr);
        std::vector<int> positions(width);
        std::iota(positions.begin(), positions.end(), length[sequence]);
        const int row = row_of(sequence);
        CUDA_CHECK(cudaMemcpy(pos.data, positions.data(), pos.bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rows.data, &row, sizeof(int), cudaMemcpyHostToDevice));
        ops::GqaBlockMask selection{};
        if (sparse) {
            const auto words = make_selection(h.rng, positions, kStride);
            CUDA_CHECK(cudaMemcpy(mask.p, words.data(), words.size() * sizeof(std::uint32_t),
                                  cudaMemcpyHostToDevice));
            selection = ops::GqaBlockMask{static_cast<const std::uint32_t*>(mask.p), kStride, 4};
        }
        ops::gqa_attention(q, k, v, pos, Tensor{}, rows, kScale, bf16.view, envelope, scratch, out_a,
                           nullptr, selection);
        ops::gqa_attention(q, k, v, pos, Tensor{}, rows, kScale, fp4.view, envelope, scratch, out_b,
                           nullptr, selection);
        h.compare("prompt seq " + std::to_string(sequence) + " at " + std::to_string(length[sequence]) +
                      " width " + std::to_string(width) + (sparse ? " sparse" : " dense"),
                  out_a, out_b);
        length[sequence] += width;
    };

    // A batched round over every sequence: `valid[s]` of `width` columns real, appended unless
    // `cached` (then the columns re-read keys already in the cache).
    const auto round = [&](int width, const std::vector<int>& valid, bool sparse, bool cached) {
        auto scope      = scratch.scope();
        const int batch = kSequences;
        Tensor q        = arena.alloc(DType::BF16, {kDim, kHeads, width, batch});
        Tensor k        = arena.alloc(DType::BF16, {kDim, kKvHeads, width, batch});
        Tensor v        = arena.alloc(DType::BF16, {kDim, kKvHeads, width, batch});
        Tensor pos      = arena.alloc(DType::I32, {width, batch});
        Tensor rows     = arena.alloc(DType::I32, {batch});
        Tensor valid_t  = arena.alloc(DType::I32, {batch});
        Tensor out_a    = arena.alloc(DType::BF16, {kDim, kHeads, width, batch});
        Tensor out_b    = arena.alloc(DType::BF16, {kDim, kHeads, width, batch});
        h.fill_bf16(q, -2.0F, 2.0F);
        h.fill_bf16(k, -3.0F, 3.0F);
        h.fill_bf16(v, -1.5F, 1.5F);
        Tensor k_flat = k.view({kDim, kKvHeads * width * batch});
        Tensor v_flat = v.view({kDim, kKvHeads * width * batch});
        ops::kv_fp4_round_trip(k_flat, nullptr);
        ops::kv_fp4_round_trip(v_flat, nullptr);
        std::vector<int> positions(width * batch), row_ids(batch);
        for (int s = 0; s < batch; ++s) {
            row_ids[s]  = row_of(s);
            const int base = cached ? length[s] - width : length[s];
            for (int c = 0; c < width; ++c) { positions[s * width + c] = base + c; }
        }
        CUDA_CHECK(cudaMemcpy(pos.data, positions.data(), pos.bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rows.data, row_ids.data(), rows.bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(valid_t.data, valid.data(), valid_t.bytes(), cudaMemcpyHostToDevice));
        ops::GqaBlockMask selection{};
        if (sparse) {
            const auto words = make_selection(h.rng, positions, kStride);
            CUDA_CHECK(cudaMemcpy(mask.p, words.data(), words.size() * sizeof(std::uint32_t),
                                  cudaMemcpyHostToDevice));
            selection = ops::GqaBlockMask{static_cast<const std::uint32_t*>(mask.p), kStride, 4};
        }
        if (cached) {
            ops::gqa_attention_cached(q, pos, valid_t, rows, kScale, bf16.view, envelope, scratch,
                                      out_a, nullptr, selection);
            ops::gqa_attention_cached(q, pos, valid_t, rows, kScale, fp4.view, envelope, scratch,
                                      out_b, nullptr, selection);
        } else {
            ops::gqa_attention(q, k, v, pos, valid_t, rows, kScale, bf16.view, envelope, scratch,
                               out_a, nullptr, selection);
            ops::gqa_attention(q, k, v, pos, valid_t, rows, kScale, fp4.view, envelope, scratch,
                               out_b, nullptr, selection);
        }
        // Columns past a lane's valid count are unspecified on some routes: zero them on both.
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int s = 0; s < batch; ++s) {
            for (int c = valid[s]; c < width; ++c) {
                const std::size_t off = (static_cast<std::size_t>(s) * width + c) * kHeads * kDim;
                CUDA_CHECK(cudaMemset(static_cast<std::uint16_t*>(out_a.data) + off, 0, kHeads * kDim * 2));
                CUDA_CHECK(cudaMemset(static_cast<std::uint16_t*>(out_b.data) + off, 0, kHeads * kDim * 2));
            }
        }
        h.compare(std::string(cached ? "cached" : "round") + " width " + std::to_string(width) +
                      " valid " + std::to_string(valid[0]) + "/" + std::to_string(valid[1]) + "/" +
                      std::to_string(valid[2]) + (sparse ? " sparse" : " dense"),
                  out_a, out_b);
        if (!cached) {
            // A masked lane's later columns were not appended; the next round starts after its
            // valid ones, as the engine's rounds do.
            for (int s = 0; s < batch; ++s) { length[s] += valid[s]; }
        }
    };

    // Prompts: every prompt route of one sequence (prompt kernel >= 64 columns dense and sparse,
    // prompt tiles below 64, the small-T route at a few columns).
    const std::vector<std::pair<int, bool>> chunks = {
        {1024, false}, {1000, true}, {2000, true}, {37, true}, {64, false}, {5, false}, {3, true}, {100, true}};
    for (int s = 0; s < kSequences; ++s) {
        for (const auto& [width, sparse] : chunks) {
            if (s == 1 && width == 2000) { continue; } // sequences at different lengths
            prompt(s, width, sparse);
        }
    }
    // Decode and verify rounds, then the cached forms over what they appended.
    round(1, {1, 1, 1}, true, false);
    round(3, {3, 1, 2}, true, false);
    round(2, {2, 2, 2}, false, false);
    round(1, {1, 1, 1}, false, false);
    round(6, {6, 4, 5}, true, false);
    round(4, {4, 4, 4}, false, false);
    round(1, {1, 1, 1}, true, true);
    round(3, {3, 3, 3}, false, true);
    round(3, {3, 3, 3}, true, true);

    // The draft head's single-sequence forms: append through the layer view, then attend.
    for (const int width : {1, 3}) {
        auto scope = scratch.scope();
        const int sequence = 0;
        Tensor q     = arena.alloc(DType::BF16, {kDim, kHeads, width, 1});
        Tensor k     = arena.alloc(DType::BF16, {kDim, kKvHeads, width, 1});
        Tensor v     = arena.alloc(DType::BF16, {kDim, kKvHeads, width, 1});
        Tensor pos   = arena.alloc(DType::I32, {width});
        Tensor out_a = arena.alloc(DType::BF16, {kDim, kHeads, width, 1});
        Tensor out_b = arena.alloc(DType::BF16, {kDim, kHeads, width, 1});
        h.fill_bf16(q, -2.0F, 2.0F);
        h.fill_bf16(k, -3.0F, 3.0F);
        h.fill_bf16(v, -1.5F, 1.5F);
        Tensor k_flat = k.view({kDim, kKvHeads * width});
        Tensor v_flat = v.view({kDim, kKvHeads * width});
        ops::kv_fp4_round_trip(k_flat, nullptr);
        ops::kv_fp4_round_trip(v_flat, nullptr);
        std::vector<int> positions(width);
        std::iota(positions.begin(), positions.end(), length[sequence]);
        CUDA_CHECK(cudaMemcpy(pos.data, positions.data(), pos.bytes(), cudaMemcpyHostToDevice));
        const Tensor table_row(static_cast<std::byte*>(tables.data) +
                                   static_cast<std::size_t>(row_of(sequence)) * kLogicalPages * 4,
                               DType::I32, {kLogicalPages});
        Tensor k3 = k.view({kDim, kKvHeads, width});
        Tensor v3 = v.view({kDim, kKvHeads, width});
        Tensor q3 = q.view({kDim, kHeads, width});
        Tensor a3 = out_a.view({kDim, kHeads, width});
        Tensor b3 = out_b.view({kDim, kHeads, width});
        for (Cache* c : {&bf16, &fp4}) {
            PagedKVLayerView layer{};
            layer.k_pages      = c->view.k_pages;
            layer.v_pages      = c->view.v_pages;
            layer.block_table  = table_row;
            layer.head_dim     = kDim;
            layer.num_kv_heads = kKvHeads;
            layer.dtype        = c->view.dtype;
            ops::gqa_kv_append(k3, v3, pos, layer, nullptr);
            ops::gqa_attention_cached(q3, pos, kScale, layer, envelope, scratch,
                                      c == &bf16 ? a3 : b3, nullptr);
        }
        h.compare("layer-view append + cached width " + std::to_string(width), out_a, out_b);
        length[sequence] += width;
    }

    // Packed prompts: two sequences' prompt segments in one call.
    if (ops::gqa_attention_packs_prompt(kDim, kHeads, kKvHeads, DType::BF16, 50, envelope) !=
        ops::gqa_attention_packs_prompt(kDim, kHeads, kKvHeads, kPagedKVFp4Dtype, 50, envelope)) {
        ++h.failures;
        std::cerr << "FAIL packs_prompt differs between BF16 and FP4\n";
    } else if (ops::gqa_attention_packs_prompt(kDim, kHeads, kKvHeads, DType::BF16, 50, envelope) &&
               ops::gqa_attention_packs_prompt(kDim, kHeads, kKvHeads, DType::BF16, 40, envelope)) {
        auto scope = scratch.scope();
        constexpr int kColumns = 90;
        Tensor q     = arena.alloc(DType::BF16, {kDim, kHeads, kColumns, 1});
        Tensor k     = arena.alloc(DType::BF16, {kDim, kKvHeads, kColumns, 1});
        Tensor v     = arena.alloc(DType::BF16, {kDim, kKvHeads, kColumns, 1});
        Tensor pos   = arena.alloc(DType::I32, {kColumns});
        Tensor out_a = arena.alloc(DType::BF16, {kDim, kHeads, kColumns, 1});
        Tensor out_b = arena.alloc(DType::BF16, {kDim, kHeads, kColumns, 1});
        h.fill_bf16(q, -2.0F, 2.0F);
        h.fill_bf16(k, -3.0F, 3.0F);
        h.fill_bf16(v, -1.5F, 1.5F);
        Tensor k_flat = k.view({kDim, kKvHeads * kColumns});
        Tensor v_flat = v.view({kDim, kKvHeads * kColumns});
        ops::kv_fp4_round_trip(k_flat, nullptr);
        ops::kv_fp4_round_trip(v_flat, nullptr);
        std::vector<int> positions(kColumns);
        std::iota(positions.begin(), positions.begin() + 50, length[1]);
        std::iota(positions.begin() + 50, positions.end(), length[2]);
        CUDA_CHECK(cudaMemcpy(pos.data, positions.data(), pos.bytes(), cudaMemcpyHostToDevice));
        const std::vector<ops::GqaPackedSegment> segments = {
            {.column = 0, .width = 50, .table_row = row_of(1), .envelope = envelope},
            {.column = 50, .width = 40, .table_row = row_of(2), .envelope = envelope},
        };
        ops::gqa_attention_packed_prompts(q, k, v, pos, segments, kScale, bf16.view, scratch, out_a,
                                          nullptr);
        ops::gqa_attention_packed_prompts(q, k, v, pos, segments, kScale, fp4.view, scratch, out_b,
                                          nullptr);
        h.compare("packed prompts 50 + 40", out_a, out_b);
        length[1] += 50;
        length[2] += 40;
    } else {
        std::cout << "packed prompts: not served at these widths (skipped on both)\n";
    }

    // Every cache row: the FP4 planes decode to the BF16 planes.
    CUDA_CHECK(cudaDeviceSynchronize());
    std::int64_t row_mismatch = 0, rows_written = 0;
    for (const bool keys : {true, false}) {
        const Tensor& a = keys ? bf16.view.k_pages : bf16.view.v_pages;
        const Tensor& b = keys ? fp4.view.k_pages : fp4.view.v_pages;
        const auto planes_a = from_device<std::uint16_t>(a.data, a.numel());
        const auto planes_b = from_device<std::uint8_t>(b.data, b.numel());
        const std::int64_t rows = a.numel() / kDim;
        for (std::int64_t r = 0; r < rows; ++r) {
            bool any = false;
            for (int d = 0; d < kDim; ++d) {
                const std::uint16_t expected = planes_a[r * kDim + d];
                any = any || expected != 0;
                row_mismatch += host_decode(planes_b.data() + r * kRow, d) != expected;
            }
            rows_written += any;
        }
    }
    ++h.compared;
    if (row_mismatch != 0) {
        ++h.failures;
        std::cerr << "FAIL cache rows: " << row_mismatch << " values of the FP4 planes decode "
                  << "differently from the BF16 planes\n";
    } else {
        std::cout << "ok   cache rows (" << rows_written << " written K/V rows decode to the BF16 planes)\n";
    }
    std::cout << "attention: " << h.compared << " comparisons, " << h.failures << " failed\n";
    return h.failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) { return 77; }
    const std::int64_t blocks = argc > 1 ? std::atoll(argv[1]) : std::int64_t{10485760};
    int failures = 0;
    try {
        failures += codec_test(blocks);
        failures += attention_test();
    } catch (const std::exception& e) {
        std::cerr << "FAIL exception: " << e.what() << "\n";
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << "\n";
    return failures == 0 ? 0 : 1;
}
