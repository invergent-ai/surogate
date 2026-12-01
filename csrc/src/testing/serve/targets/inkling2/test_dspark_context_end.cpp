// DSpark draft attention at the end of the context (regression test for a cudaErrorIllegalAddress at the context end).
//
// The drafter's 8 query rows sit at the block's last position, anchor + 7 (ops::dspark_block_query_positions). For a
// lane whose frontier (the anchor) is within 8 tokens of the sequence capacity, that position is past the capacity:
// the attention then reads the key block of logical page `capacity / 64`, i.e. index `capacity / 64` (0-based), one
// past the lane's block-table row -- the NEXT row's first page id, or memory past the table. On an elastic KV pool that
// id often names an unmapped page, and the engine died with cudaErrorIllegalAddress (FAULT_PDE, VIRT_READ).
//
// The fix clamps the query position to limit - 1 (dspark_block_attention's hi = min(anchor + 8, limit)). This test
// builds a 2-row plane whose second row holds only an out-of-range page id, then checks, for a local (1,032) and a
// global layer:
//   1. positions: anchor + 7 when the block fits, limit - 1 when it does not;
//   2. a block that ends past the limit (anchor = limit - 3) runs without a fault and gives bit for bit the output of
//      the block whose last position is limit - 1 (anchor = limit - 8): same keys, same query position;
//   3. that output matches the naive route (ops::dspark_block_attention, an independent kernel that bounds its keys
//      by `limit` itself) over the same key set, [limit - 1032, limit) (local; the naive block at anchor limit - 8)
//      or [0, limit) (global; the naive block at anchor limit - 3), within the attention tolerance of
//      sinfer_dspark_test (<= 2 bf16 ulp on <= 2 % of the elements).
// With DSPARK_CONTEXT_END_UNCLAMPED=1 it runs step 2 with the old positions (anchor + 7) instead: that read faults
// (cudaErrorIllegalAddress) or reads the poisoned row -- the failure the fix removes.
// The engine's call site (dspark_propose passes the planes' limit) is not exercised here.
//
// Usage: sinfer_dspark_context_end_test   (needs a CUDA device; exit 77 = skipped without one)

#include "api/ops/dspark.h"
#include "api/ops/inkling_attention.h"
#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace sinfer;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%-72s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) { ++g_failures; }
}

void cuda_ok(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

template <class T>
T* upload(const std::vector<T>& host) {
    void* p = nullptr;
    cuda_ok(cudaMalloc(&p, host.size() * sizeof(T)), "cudaMalloc");
    cuda_ok(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return static_cast<T*>(p);
}

template <class T>
std::vector<T> download(const void* p, std::size_t n) {
    std::vector<T> host(n);
    cuda_ok(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
}

std::uint16_t to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

constexpr int kLogical = 40;            // pages per row: the plane's capacity is 2,560 tokens
constexpr int kLimit   = kLogical * 64; // DSparkPagedPlane::limit (the sequence capacity)
constexpr int kRows    = 2;
constexpr std::int32_t kPoison = 0x7FFFFFF0; // a page id no plane holds: any read through it faults

struct Fixture {
    int physical = kLogical + 1;
    std::uint8_t* k = nullptr;
    std::uint8_t* v = nullptr;
    std::int32_t* tables = nullptr;
    std::uint16_t* q = nullptr;

    Fixture() {
        std::mt19937 g(20261130);
        // Finite e4m3 codes (exponent field 1..8, any sign / mantissa) for every key of every physical page.
        const std::size_t bytes = static_cast<std::size_t>(physical) * 8 * 64 * 128;
        std::vector<std::uint8_t> hk(bytes), hv(bytes);
        for (std::size_t i = 0; i < bytes; ++i) {
            const std::uint32_t r = g(), s = g();
            hk[i] = static_cast<std::uint8_t>(((r & 1U) << 7) | ((1U + ((r >> 1) & 7U)) << 3) | ((r >> 4) & 7U));
            hv[i] = static_cast<std::uint8_t>(((s & 1U) << 7) | ((1U + ((s >> 1) & 7U)) << 3) | ((s >> 4) & 7U));
        }
        k = upload(hk);
        v = upload(hv);
        // Row 0 = the lane, pages 1..kLogical shuffled; row 1 = the next row, all poison (the engine's next lane, or
        // memory past the table).
        std::vector<std::int32_t> table(static_cast<std::size_t>(kRows) * kLogical, kPoison);
        std::vector<std::int32_t> ids(kLogical);
        for (int i = 0; i < kLogical; ++i) { ids[i] = i + 1; }
        std::shuffle(ids.begin(), ids.end(), g);
        for (int i = 0; i < kLogical; ++i) { table[i] = ids[i]; }
        tables = upload(table);
        // One lane's 8 query rows [128, 24, 8], bf16 in [-2, 2].
        std::uniform_real_distribution<float> u(-2.0F, 2.0F);
        std::vector<std::uint16_t> hq(static_cast<std::size_t>(128) * 24 * 8);
        for (auto& x : hq) { x = to_bf16(u(g)); }
        q = upload(hq);
    }
    ~Fixture() {
        cudaFree(k);
        cudaFree(v);
        cudaFree(tables);
        cudaFree(q);
    }
    [[nodiscard]] PagedKVBatchLayerView view() const {
        PagedKVBatchLayerView out;
        out.k_pages      = Tensor(k, DType::FP8_E4M3FN, {128, 64, 8, physical});
        out.v_pages      = Tensor(v, DType::FP8_E4M3FN, {128, 64, 8, physical});
        out.block_tables = Tensor(tables, DType::I32, {kLogical, kRows});
        out.head_dim     = 128;
        out.num_kv_heads = 8;
        out.dtype        = DType::FP8_E4M3FN;
        return out;
    }
};

/// The draft attention as targets/inkling2/impl/dspark.cpp runs it for one lane (row 0): query positions from
/// ops::dspark_block_query_positions (or, `unclamped`, the old anchor + 7), keys from the plane only.
std::vector<std::uint16_t> draft_attention(const Fixture& f, int window, std::int32_t anchor, bool unclamped,
                                           std::vector<std::int32_t>* positions_out = nullptr) {
    std::int32_t* anchors = upload(std::vector<std::int32_t>{anchor});
    std::int32_t* rows    = upload(std::vector<std::int32_t>{0});
    std::int32_t* qpos    = nullptr;
    cuda_ok(cudaMalloc(&qpos, 8 * sizeof(std::int32_t)), "cudaMalloc qpos");
    if (unclamped) {
        const std::vector<std::int32_t> old(8, anchor + 7);
        cuda_ok(cudaMemcpy(qpos, old.data(), sizeof(std::int32_t) * 8, cudaMemcpyHostToDevice), "old positions");
    } else {
        ops::dspark_block_query_positions(anchors, 1, kLimit, qpos, nullptr);
    }
    if (positions_out != nullptr) {
        cuda_ok(cudaDeviceSynchronize(), "positions");
        *positions_out = download<std::int32_t>(qpos, 8);
    }
    ops::InklingAttentionRows r;
    r.positions     = Tensor(qpos, DType::I32, {8, 1});
    r.kv_table_rows = Tensor(rows, DType::I32, {1});
    r.envelope      = ops::GqaExecutionEnvelope{0, static_cast<std::uint32_t>(kLimit)};
    WorkspaceArena work(ops::inkling_draft_attention_workspace_bytes(window, 8, 1, r.envelope) + 4096);
    void* out = nullptr;
    cuda_ok(cudaMalloc(&out, static_cast<std::size_t>(128) * 24 * 8 * 2), "cudaMalloc out");
    const Tensor tq(f.q, DType::BF16, {128, 24, 8});
    Tensor to(out, DType::BF16, {128, 24, 8});
    ops::inkling_draft_attention(tq, window, r, f.view(), work, to, nullptr);
    cuda_ok(cudaDeviceSynchronize(), unclamped ? "draft attention (unclamped positions)" : "draft attention");
    auto result = download<std::uint16_t>(out, static_cast<std::size_t>(128) * 24 * 8);
    cudaFree(out);
    cudaFree(qpos);
    cudaFree(rows);
    cudaFree(anchors);
    return result;
}

/// The naive route (ops::dspark_block_attention) for one lane at `anchor`, same q and plane, limit = kLimit.
std::vector<std::uint16_t> naive_attention(const Fixture& f, int window, std::int32_t anchor) {
    std::int32_t* anchors = upload(std::vector<std::int32_t>{anchor});
    std::int32_t* rows    = upload(std::vector<std::int32_t>{0});
    void* out             = nullptr;
    cuda_ok(cudaMalloc(&out, static_cast<std::size_t>(128) * 24 * 8 * 2), "cudaMalloc out");
    ops::DSparkPagedPlane plane;
    plane.k_pages      = f.k;
    plane.v_pages      = f.v;
    plane.block_tables = f.tables;
    plane.table_stride = kLogical;
    plane.fp8          = true;
    plane.limit        = kLimit;
    ops::dspark_block_attention(f.q, 128 * 24, anchors, rows, 1, window, 0.08838834764831845F, plane, out, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "naive draft attention");
    auto result = download<std::uint16_t>(out, static_cast<std::size_t>(128) * 24 * 8);
    cudaFree(out);
    cudaFree(rows);
    cudaFree(anchors);
    return result;
}

float from_bf16(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

/// sinfer_dspark_test's attention tolerance: an element is over when |got - ref| > 2 * 2^-7 * max(|ref|, rms(ref) / 4);
/// at most 2 % of the elements may be over, none by more than 16 ulp.
bool close(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& ref, std::string& stats) {
    double ss = 0.0;
    for (const auto r : ref) { ss += static_cast<double>(from_bf16(r)) * from_bf16(r); }
    const float floor = static_cast<float>(std::sqrt(ss / static_cast<double>(ref.size()))) / 4.0F;
    std::size_t over = 0;
    float worst      = 0.0F;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const float r = from_bf16(ref[i]), g = from_bf16(got[i]);
        const float ulps = std::fabs(g - r) / (std::ldexp(1.0F, -7) * std::max(std::fabs(r), floor));
        worst            = std::max(worst, ulps);
        if (!(ulps <= 2.0F)) { ++over; }
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, "over 2 ulp %zu of %zu, max %.2f ulp", over, ref.size(), worst);
    stats = buf;
    return over * 50 <= ref.size() && worst <= 16.0F;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const bool unclamped = [] {
        const char* raw = std::getenv("DSPARK_CONTEXT_END_UNCLAMPED");
        return raw != nullptr && raw[0] == '1';
    }();
    Fixture f;

    // 1. The positions: unchanged inside the context, clamped at its end.
    {
        std::vector<std::int32_t> p;
        (void)draft_attention(f, 1032, 1000, false, &p);
        bool ok = true;
        for (const auto x : p) { ok = ok && x == 1007; }
        check(ok, "query positions inside the context = anchor + 7");
        for (const std::int32_t anchor : {kLimit - 8, kLimit - 3, kLimit - 1}) {
            (void)draft_attention(f, 1032, anchor, false, &p);
            ok = true;
            for (const auto x : p) { ok = ok && x == std::min(anchor + 7, kLimit - 1); }
            check(ok, "query positions at anchor limit - " + std::to_string(kLimit - anchor) + " = min(anchor + 7, limit - 1)");
        }
    }
    // 2. A block that ends past the limit reads the keys below it only: bit for bit the block whose last position is
    //    limit - 1 (same keys, same query position). The poisoned next row is never read.
    // 3. The same output from the naive route over the same key set.
    for (const int window : {1032, 0}) {
        const std::string layer = window > 0 ? "local 1032" : "global";
        const auto reference = draft_attention(f, window, kLimit - 8, false);
        const auto end       = draft_attention(f, window, kLimit - 3, unclamped);
        check(reference == end, "draft attention (" + layer + ") at anchor limit - 3 == at limit - 8, bitwise");
        const auto naive = naive_attention(f, window, window > 0 ? kLimit - 8 : kLimit - 3);
        std::string stats;
        const bool ok = close(end, naive, stats);
        std::printf("  %s vs naive: %s\n", layer.c_str(), stats.c_str());
        check(ok, "draft attention (" + layer + ") at anchor limit - 3 ~= naive route, same keys");
    }
    std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILURES");
    return g_failures == 0 ? 0 : 1;
}
