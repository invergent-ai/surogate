// NemoChonk decode kernels: a column's results must not depend on the round it shares. MTP verification compares the
// verify round's logits with what plain decode would compute, so each of these must give the same bits for a column
// whether it runs alone or with others:
//   - w8_head_fp32: any T (one or several weight passes, one or two rows a warp) against T = 1;
//   - gdp_recurrent: one call over a lane's columns (the verify / fold shape) against one call per column, outputs and
//     state; a non-persisting call leaves the state as it was;
//   - dsa::attend: a 16-column round (4 lanes of 4) against each column alone.
#include "targets/nemochonk/impl/dsa.h"
#include "targets/nemochonk/impl/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

namespace k   = sinfer::targets::nemochonk::kernels;
namespace dsa = sinfer::targets::nemochonk::dsa;

bool cuda_unavailable() {
    int n = 0;
    return cudaGetDeviceCount(&n) != cudaSuccess || n == 0;
}

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::cerr << what << ": " << cudaGetErrorString(e) << "\n";
        std::exit(1);
    }
}

std::uint16_t bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

std::uint16_t half_bits(float f) { // finite, normal-range values only
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000U;
    const int exp            = static_cast<int>((u >> 23) & 0xFFU) - 127 + 15;
    const std::uint32_t man  = (u >> 13) & 0x3FFU;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(std::clamp(exp, 1, 30)) << 10) | man);
}

template <class T>
struct Device {
    T* p = nullptr;
    std::size_t n = 0;
    explicit Device(std::size_t count) : n(count) { check_cuda(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc"); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) { upload(v); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& v) {
        check_cuda(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    std::vector<T> download() const {
        std::vector<T> v(n);
        check_cuda(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return v;
    }
};

std::mt19937 rng(20261223);

std::vector<std::uint16_t> random_bf16(std::size_t n, float sd, float mean = 0.0F) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<std::uint16_t> v(n);
    for (auto& x : v) { x = bf16(d(rng)); }
    return v;
}

int head_case() {
    const int N = 4096 + 48, K = 3072, kMax = 40; // N: a last two-row warp with one row
    std::vector<std::int8_t> codes(static_cast<std::size_t>(N) * K);
    for (auto& c : codes) { c = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127); }
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(N) * K / 32);
    std::uniform_real_distribution<float> sd(0.001F, 0.004F);
    for (auto& s : scales) { s = half_bits(sd(rng)); }
    Device<std::int8_t> dc(codes);
    Device<std::uint16_t> ds(scales), dx(random_bf16(static_cast<std::size_t>(K) * kMax, 1.0F));
    Device<float> one(static_cast<std::size_t>(N) * kMax), wide(static_cast<std::size_t>(N) * kMax);
    for (int c = 0; c < kMax; ++c) { // the reference: every column alone
        k::w8_head_fp32(dx.p + static_cast<std::size_t>(c) * K, K, 1, dc.p, ds.p, N, K, one.p + static_cast<std::size_t>(c) * N,
                        N, nullptr);
    }
    const std::vector<float> ref = one.download();
    int failures = 0;
    for (const int T : {2, 4, 5, 8, 9, 12, 13, 16, 17, 20, 24, 32, 33, 40}) {
        check_cuda(cudaMemset(wide.p, 0, wide.n * sizeof(float)), "memset");
        k::w8_head_fp32(dx.p, K, T, dc.p, ds.p, N, K, wide.p, N, nullptr);
        const std::vector<float> got = wide.download();
        if (std::memcmp(got.data(), ref.data(), static_cast<std::size_t>(N) * T * sizeof(float)) != 0) {
            std::cerr << "FAIL w8_head_fp32 T=" << T << ": logits differ from one column at a time\n";
            ++failures;
        }
    }
    return failures;
}

int gdp_case() {
    const int heads = 24, H = 3, ld = 18560;
    const int qkv_rows = heads * 128 + heads * H * 128 + heads * H * 64;
    const int gate_row = qkv_rows, decay_row = gate_row + heads * 64, beta_row = decay_row + heads;
    const int lanes_n = 4, width = 11; // 11: a lane's columns over two kGdpChunk chunks
    const int cols = lanes_n * width;
    Device<std::uint16_t> qkv(random_bf16(static_cast<std::size_t>(cols) * qkv_rows, 1.0F));
    Device<std::uint16_t> proj(random_bf16(static_cast<std::size_t>(cols) * ld, 1.5F));
    std::vector<std::uint16_t> al(heads), dt(heads);
    std::uniform_real_distribution<float> u(0.0F, 2.7F);
    for (int i = 0; i < heads; ++i) { al[i] = bf16(u(rng)); dt[i] = bf16(u(rng) - 1.5F); }
    Device<std::uint16_t> a_log(al), dt_bias(dt), o_norm(random_bf16(heads * 64, 0.3F, 1.0F));
    const std::int64_t stride = static_cast<std::int64_t>(heads) * 128 * 64;
    std::vector<float> st0(static_cast<std::size_t>(stride) * lanes_n);
    std::normal_distribution<float> sd(0.0F, 0.05F);
    for (auto& x : st0) { x = sd(rng); }
    std::vector<std::int32_t> slots = {2, 0, 3, 1}, valid = {11, 4, 1, 7};
    Device<std::int32_t> dslots(slots), dvalid(valid);
    const k::GdpShape shape{heads, 128, 64, H};
    const std::size_t out_n = static_cast<std::size_t>(cols) * heads * 64;
    const auto run = [&](Device<float>& state, Device<std::uint16_t>& out, const k::Lanes& lanes) {
        k::gdp_recurrent(shape, qkv.p, proj.p, ld, gate_row, decay_row, beta_row, a_log.p, dt_bias.p, o_norm.p, 1e-5F,
                         state.p, stride, lanes, out.p, nullptr);
    };
    int failures = 0;
    // one call per column, lane by lane, persisting: plain decode
    Device<float> s1(st0), s2(st0), s3(st0);
    Device<std::uint16_t> o1(out_n), o2(out_n), o3(out_n);
    check_cuda(cudaMemset(o1.p, 0, out_n * 2), "memset");
    check_cuda(cudaMemset(o2.p, 0, out_n * 2), "memset");
    for (int b = 0; b < lanes_n; ++b) {
        for (int c = 0; c < valid[b]; ++c) {
            run(s1, o1, k::Lanes{.count = 1, .column = b * width + c, .width = 1, .slots = nullptr, .slot = slots[b],
                                 .valid = nullptr, .persist = true});
        }
    }
    // one call over every lane's columns: a verify round's / a commit fold's shape
    run(s2, o2, k::Lanes{.count = lanes_n, .column = 0, .width = width, .slots = dslots.p, .slot = 0,
                         .valid = dvalid.p, .persist = true});
    if (o1.download() != o2.download()) {
        std::cerr << "FAIL gdp_recurrent: a round's outputs differ from one column at a time\n";
        ++failures;
    }
    if (std::memcmp(s1.download().data(), s2.download().data(), st0.size() * sizeof(float)) != 0) {
        std::cerr << "FAIL gdp_recurrent: a round's state differs from one column at a time\n";
        ++failures;
    }
    run(s3, o3, k::Lanes{.count = lanes_n, .column = 0, .width = width, .slots = dslots.p, .slot = 0,
                         .valid = dvalid.p, .persist = false});
    if (o3.download() != o2.download() ||
        std::memcmp(s3.download().data(), st0.data(), st0.size() * sizeof(float)) != 0) {
        std::cerr << "FAIL gdp_recurrent: a speculative round changed the state or its outputs\n";
        ++failures;
    }
    return failures;
}

int attend_case() {
    const int pages = 2048, cells = pages * 64, stride = 1024, lanes_n = 4, width = 4, count = lanes_n * width;
    Device<std::uint16_t> kc(random_bf16(static_cast<std::size_t>(cells) * 256, 1.0F));
    Device<std::uint16_t> vc(random_bf16(static_cast<std::size_t>(cells) * 256, 1.0F));
    std::vector<std::int32_t> tables(static_cast<std::size_t>(lanes_n) * stride);
    for (int b = 0; b < lanes_n; ++b) {
        std::vector<int> perm(pages);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::copy(perm.begin(), perm.begin() + stride, tables.begin() + static_cast<std::ptrdiff_t>(b) * stride);
    }
    Device<std::int32_t> dtables(tables);
    std::vector<std::int32_t> pos(count), rows(lanes_n), idx(static_cast<std::size_t>(count) * 2048), cnt(count);
    std::iota(rows.begin(), rows.end(), 0);
    for (int c = 0; c < count; ++c) {
        pos[c] = 40000 + c % width;
        const int n = 2048 - (c * 53) % 400; // ragged
        std::vector<int> all(pos[c] + 1);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + n);
        std::copy(all.begin(), all.begin() + n, idx.begin() + static_cast<std::ptrdiff_t>(c) * 2048);
        cnt[c] = n;
    }
    Device<std::int32_t> dpos(pos), drows(rows), didx(idx), dcnt(cnt);
    Device<std::uint16_t> q(random_bf16(static_cast<std::size_t>(count) * 16 * 256, 1.0F));
    const dsa::Cache cache{.k = kc.p, .v = vc.p, .fp8 = false, .keys = nullptr, .tables = dtables.p, .table_stride = stride};
    Device<unsigned char> ws(std::max<std::size_t>(dsa::attend_workspace_bytes(count), 256));
    const std::size_t per = 16 * 256;
    Device<std::uint16_t> round(per * count), alone(per * count);
    dsa::attend(q.p, didx.p, dcnt.p,
                dsa::Columns{.count = count, .width = width, .batch = lanes_n, .positions = dpos.p, .table_rows = drows.p,
                             .valid = nullptr},
                cache, 0.0625F, ws.p, round.p, nullptr);
    for (int c = 0; c < count; ++c) {
        dsa::attend(q.p + c * per, didx.p + static_cast<std::size_t>(c) * 2048, dcnt.p + c,
                    dsa::Columns{.count = 1, .width = 1, .batch = 1, .positions = dpos.p + c, .table_rows = drows.p + c / width,
                                 .valid = nullptr},
                    cache, 0.0625F, ws.p, alone.p + c * per, nullptr);
    }
    if (round.download() != alone.download()) {
        std::cerr << "FAIL dsa::attend: a 16-column round differs from each column alone\n";
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const int failures = head_case() + gdp_case() + attend_case();
    check_cuda(cudaDeviceSynchronize(), "sync");
    if (failures != 0) {
        std::cerr << failures << " NemoChonk decode invariance case(s) failed\n";
        return 1;
    }
    std::cout << "NemoChonk decode kernels: every column's bits are independent of its round\n";
    return 0;
}
