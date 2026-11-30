#include "ops/inkling_mix/inkling_pack12.h"

#include "core/device.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace sinfer::ops {
namespace {

struct Packed {
    void* storage     = nullptr;
    std::size_t bytes = 0;
    Pack12View view;
};

using Key = std::tuple<std::uintptr_t, std::int32_t, std::int32_t>;

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}
std::map<Key, Packed>& registry() {
    static std::map<Key, Packed> r;
    return r;
}

constexpr std::size_t kAlign     = 256;
constexpr int kTileBytes         = 1536;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

__device__ __forceinline__ int exponent_of(std::uint16_t bits) { return (bits >> 7) & 0xff; }

/// One warp per row: the row's largest exponent.
__global__ void pack12_base_kernel(const std::uint16_t* __restrict__ w, std::int32_t n, std::int32_t k,
                                   std::uint8_t* __restrict__ base) {
    const int row  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= n) { return; }
    const std::uint16_t* r = w + static_cast<std::int64_t>(row) * k;
    int top = 0;
    for (int c = lane; c < k; c += 32) { top = max(top, exponent_of(r[c])); }
    for (int o = 16; o > 0; o >>= 1) { top = max(top, __shfl_xor_sync(0xffffffffU, top, o)); }
    if (lane == 0) { base[row] = static_cast<std::uint8_t>(top); }
}

/// Where (row, column) lands: its tile, and in the tile the fragment slot of the A operand.
struct Slot {
    std::int64_t tile;
    int lane, s, r, e;
};
__device__ __forceinline__ Slot slot_of(int row, int col, int k_tiles) {
    const int rb = row >> 4, ri = row & 15, t = col >> 6, ci = col & 63;
    const int s = ci >> 4, kk = ci & 15;
    Slot out;
    out.tile = static_cast<std::int64_t>(rb) * k_tiles + t;
    out.r    = (ri >= 8 ? 1 : 0) + (kk >= 8 ? 2 : 0);
    out.lane = (ri & 7) * 4 + ((kk & 7) >> 1);
    out.s    = s;
    out.e    = kk & 1;
    return out;
}

/// One thread per (row, even column): both values' codes and nibble byte; outliers counted (pass 0) or
/// written (pass 1) to their tile's list.
__global__ void pack12_write_kernel(const std::uint16_t* __restrict__ w, std::int32_t n, std::int32_t k,
                                    const std::uint8_t* __restrict__ base, std::uint8_t* __restrict__ tiles,
                                    std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ tile_ptr,
                                    std::int32_t* __restrict__ cursors, std::uint32_t* __restrict__ outliers,
                                    int pass) {
    const std::int64_t i     = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t pairs = static_cast<std::int64_t>(n) * (k / 2);
    if (i >= pairs) { return; }
    const int row = static_cast<int>(i / (k / 2)), col = static_cast<int>(i % (k / 2)) * 2;
    const int k_tiles = k / 64;
    const int top     = base[row];
    const Slot slot   = slot_of(row, col, k_tiles);
    int nibble        = 0;
    for (int e = 0; e < 2; ++e) {
        const std::uint16_t bits = w[static_cast<std::int64_t>(row) * k + col + e];
        const int x              = exponent_of(bits);
        const bool outlier       = x != 0 && x < top - 14;
        const int code           = (x == 0 || outlier) ? 0 : x - top + 15;
        if (pass == 1) {
            std::uint8_t* tile = tiles + slot.tile * kTileBytes;
            tile[slot.lane * 32 + slot.s * 8 + slot.r * 2 + e] =
                static_cast<std::uint8_t>(((bits >> 8) & 0x80) | (bits & 0x7f));
        }
        nibble |= code << (4 * e);
        if (outlier) {
            if (pass == 0) {
                atomicAdd(&counts[slot.tile], 1);
            } else {
                const int at = tile_ptr[slot.tile] + atomicAdd(&cursors[slot.tile], 1);
                outliers[at] = (static_cast<std::uint32_t>(bits) << 16) |
                               static_cast<std::uint32_t>((slot.lane << 5) | (slot.s << 3) | (slot.r << 1) | e);
            }
        }
    }
    if (pass == 1) {
        tiles[slot.tile * kTileBytes + 1024 + slot.lane * 16 + slot.s * 4 + slot.r] = static_cast<std::uint8_t>(nibble);
    }
}

bool pack(const void* weight, std::int32_t n, std::int32_t k, cudaStream_t stream, Packed& p) {
    const auto* w          = static_cast<const std::uint16_t*>(weight);
    const std::int32_t nrb = (n + 15) / 16, k_tiles = k / 64;
    const std::int64_t tiles = static_cast<std::int64_t>(nrb) * k_tiles;
    const std::size_t tile_bytes = align_up(static_cast<std::size_t>(tiles) * kTileBytes);
    const std::size_t base_bytes = align_up(static_cast<std::size_t>(nrb) * 16);
    const std::size_t ptr_bytes  = align_up((static_cast<std::size_t>(tiles) + 1) * sizeof(std::int32_t));
    std::int32_t* counts = nullptr;
    CUDA_CHECK(cudaMalloc(&counts, 2 * ptr_bytes));
    std::int32_t* cursors = counts + ptr_bytes / sizeof(std::int32_t);
    CUDA_CHECK(cudaMemsetAsync(counts, 0, 2 * ptr_bytes, stream));
    std::uint8_t* scratch_base = nullptr;
    CUDA_CHECK(cudaMalloc(&scratch_base, base_bytes));
    CUDA_CHECK(cudaMemsetAsync(scratch_base, 0, base_bytes, stream));
    pack12_base_kernel<<<static_cast<unsigned>((n + 7) / 8), 256, 0, stream>>>(w, n, k, scratch_base);
    const std::int64_t pairs = static_cast<std::int64_t>(n) * (k / 2);
    const unsigned blocks    = static_cast<unsigned>((pairs + 255) / 256);
    pack12_write_kernel<<<blocks, 256, 0, stream>>>(w, n, k, scratch_base, nullptr, counts, nullptr, nullptr, nullptr, 0);
    CUDA_CHECK(cudaGetLastError());
    std::vector<std::int32_t> host(static_cast<std::size_t>(tiles));
    CUDA_CHECK(cudaMemcpyAsync(host.data(), counts, host.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::int32_t> tile_ptr(static_cast<std::size_t>(tiles) + 1, 0);
    for (std::int64_t i = 0; i < tiles; ++i) { tile_ptr[i + 1] = tile_ptr[i] + host[i]; }
    const std::size_t outlier_count = static_cast<std::size_t>(tile_ptr[tiles]);
    const std::size_t outlier_bytes = align_up(std::max<std::size_t>(1, outlier_count) * sizeof(std::uint32_t));

    p.bytes = tile_bytes + base_bytes + ptr_bytes + outlier_bytes;
    if (cudaMalloc(&p.storage, p.bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        CUDA_CHECK(cudaFree(counts));
        CUDA_CHECK(cudaFree(scratch_base));
        return false;
    }
    auto* cursor = static_cast<std::uint8_t*>(p.storage);
    auto* t      = cursor;                                   cursor += tile_bytes;
    auto* b      = cursor;                                   cursor += base_bytes;
    auto* tp     = reinterpret_cast<std::int32_t*>(cursor);  cursor += ptr_bytes;
    auto* o      = reinterpret_cast<std::uint32_t*>(cursor);
    CUDA_CHECK(cudaMemsetAsync(t, 0, tile_bytes, stream)); // padding rows: code 0 and nibble 0 decode to +0
    CUDA_CHECK(cudaMemcpyAsync(b, scratch_base, base_bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(tp, tile_ptr.data(), tile_ptr.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               stream));
    pack12_write_kernel<<<blocks, 256, 0, stream>>>(w, n, k, scratch_base, t, nullptr, tp, cursors, o, 1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(counts));
    CUDA_CHECK(cudaFree(scratch_base));
    p.view = Pack12View{t, b, tp, o};
    return true;
}

} // namespace

bool inkling_pack12_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("SUROGATE_SERVE_INKLING_PACK12");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

bool inkling_pack12_get(const void* weight, std::int32_t rows, std::int32_t k, cudaStream_t stream, Pack12View& out) {
    if (weight == nullptr || rows <= 0 || k <= 0 || k % 64 != 0) { return false; }
    const Key key{reinterpret_cast<std::uintptr_t>(weight), rows, k};
    const std::lock_guard<std::mutex> lock(registry_mutex());
    auto& r = registry();
    if (const auto it = r.find(key); it != r.end()) {
        out = it->second.view;
        return out.tiles != nullptr;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return false;
    }
    Packed p;
    if (!pack(weight, rows, k, stream, p)) {
        r[key] = Packed{}; // remembered: no copy, the BF16 kernel
        return false;
    }
    r[key] = p;
    out    = p.view;
    return true;
}

std::size_t inkling_pack12_bytes() noexcept {
    const std::lock_guard<std::mutex> lock(registry_mutex());
    std::size_t total = 0;
    for (const auto& [key, p] : registry()) { total += p.bytes; }
    return total;
}

} // namespace sinfer::ops
