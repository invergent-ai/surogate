// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// libcuda and NVML are loaded at run time, as the LLM server loads NVML, so this LibTorch-only
// build needs no CUDA toolkit headers. Only the few entry points used here are declared.

#include "placement.h"

#include "config.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace sinfer::turns {

std::size_t slot_state_bytes() {
    return std::size_t(kLinearLayers) *
           (std::size_t(kConvDim) * kConvKernel * 2 + std::size_t(kLinValueHeads) * kLinKeyDim * kLinValueDim * 4);
}

std::size_t kv_block_bytes(KvDtype dtype) {
    const std::size_t rows = std::size_t(kKvHeads) * kKvBlockTokens;
    const std::size_t per_kind = dtype == KvDtype::Fp8E4M3 ? rows * kHeadDim + rows * 2 : rows * kHeadDim * 2;
    return std::size_t(kAttentionLayers) * 2 * per_kind;
}

std::size_t pool_bytes(std::int64_t slots, std::int64_t blocks, KvDtype dtype) {
    constexpr std::size_t kMinBlock = 512, kSmallSize = kMiB, kSmallBuffer = 2 * kMiB, kLargeBuffer = 20 * kMiB,
                          kMinLargeAlloc = 10 * kMiB, kRoundLarge = 2 * kMiB;
    const std::size_t n = std::size_t(slots), rows = std::size_t(kKvHeads) * std::size_t(blocks) * kKvBlockTokens;
    const bool fp8 = dtype == KvDtype::Fp8E4M3;
    const std::size_t conv = n * kConvDim * kConvKernel * 2;                     // bf16
    const std::size_t rec = n * kLinValueHeads * kLinKeyDim * kLinValueDim * 4;  // fp32
    const std::size_t kv = rows * kHeadDim * (fp8 ? 1 : 2);                     // e4m3 or bf16
    const std::size_t scale = rows * 2;                                          // bf16
    std::vector<std::size_t> order;
    for (int i = 0; i < kLinearLayers; ++i) {
        order.push_back(conv);
        order.push_back(rec);
    }
    for (int i = 0; i < kAttentionLayers; ++i) {
        order.push_back(kv);
        order.push_back(kv);
        if (fp8) {
            order.push_back(scale);
            order.push_back(scale);
        }
    }
    // Free remainders of the small and the large pool's segments; best fit, as the allocator.
    std::vector<std::size_t> small_free, large_free;
    std::size_t total = 0;
    for (const std::size_t bytes : order) {
        const std::size_t block = (bytes + kMinBlock - 1) / kMinBlock * kMinBlock;
        auto& pool = block <= kSmallSize ? small_free : large_free;
        auto best = pool.end();
        for (auto it = pool.begin(); it != pool.end(); ++it)
            if (*it >= block && (best == pool.end() || *it < *best)) best = it;
        if (best == pool.end()) {
            const std::size_t segment = block <= kSmallSize        ? kSmallBuffer
                                        : block < kMinLargeAlloc ? kLargeBuffer
                                                                 : (block + kRoundLarge - 1) / kRoundLarge * kRoundLarge;
            total += segment;
            best = pool.insert(pool.end(), segment);
        }
        // The rest of the free block stays free, unless too small to split off (large pool: 1 MiB).
        const std::size_t rest = *best - block;
        if (block <= kSmallSize ? rest >= kMinBlock : rest > kSmallSize) *best = rest;
        else pool.erase(best);
    }
    return total;
}

BlockUse block_use(int cap_chunks) {
    double sum = 0, squares = 0;
    for (int age = 0; age < cap_chunks; ++age) {
        const double blocks = double(kv_blocks_for(int64_t(age + 1) * kTokensPerChunk));
        sum += blocks;
        squares += blocks * blocks;
    }
    const double mean = sum / cap_chunks;
    return {mean, std::sqrt(std::max(0.0, squares / cap_chunks - mean * mean))};
}

namespace {

// The most blocks that fit `budget` beside `slots` slots; 0 if not even one. Up to kScan blocks
// the allocator packs the small K/V tensors unevenly (a few blocks can take more than a few
// more), so they are counted one by one; above, the bytes grow with the blocks.
std::int64_t most_blocks(std::size_t budget, std::int64_t slots, KvDtype dtype) {
    constexpr std::int64_t kScan = 512;
    if (pool_bytes(slots, kScan, dtype) > budget) {
        std::int64_t fits = 0;
        for (std::int64_t b = 1; b < kScan; ++b)
            if (pool_bytes(slots, b, dtype) <= budget) fits = b;
        return fits;
    }
    std::int64_t fits = kScan, over = 2 * kScan;
    while (pool_bytes(slots, over, dtype) <= budget) {
        fits = over;
        over *= 2;
    }
    while (over - fits > 1) {
        const std::int64_t mid = fits + (over - fits) / 2;
        (pool_bytes(slots, mid, dtype) <= budget ? fits : over) = mid;
    }
    return fits;
}

}  // namespace

std::int64_t auto_blocks_needed(int calls, int cap_chunks) {
    const BlockUse use = block_use(cap_chunks);
    const std::int64_t whole = kv_blocks_for(std::int64_t(cap_chunks) * kTokensPerChunk);  // a call at the cap
    const double margin = std::ceil(calls * use.mean + kAutoMarginSd * use.sd * std::sqrt(double(calls)));
    // Never more than every call at the cap: a few calls' margin would exceed it.
    return std::max(std::int64_t(calls), std::min(calls * whole, std::int64_t(margin)));
}

PoolPlan plan_pool(std::size_t room, int cap_chunks, KvDtype dtype, int slots, std::int64_t blocks, int most) {
    if (room <= kPlacementMargin) return {};
    const std::size_t budget = room - kPlacementMargin;
    const std::int64_t whole = kv_blocks_for(std::int64_t(cap_chunks) * kTokensPerChunk);
    const auto blocks_with = [&](int n) -> std::int64_t {
        if (blocks > 0) return pool_bytes(n, blocks, dtype) <= budget ? blocks : 0;
        return std::min(most_blocks(budget, n, dtype), n * whole);
    };
    if (slots > 0) {
        const std::int64_t fit = blocks_with(slots);
        return fit >= slots ? PoolPlan{slots, fit} : PoolPlan{};
    }
    PoolPlan plan;
    for (int n = 1; n <= most; ++n) {
        const std::int64_t fit = blocks_with(n);
        if (fit < auto_blocks_needed(n, cap_chunks)) break;  // fewer blocks fit with more slots, and more are needed
        plan = {n, fit};
    }
    return plan;
}

namespace {

using CuResult = int;
struct Cuda {
    CuResult (*init)(unsigned) = nullptr;
    CuResult (*device_get)(int*, int) = nullptr;
    CuResult (*pci_bus_id)(char*, int, int) = nullptr;
    CuResult (*mem_get_info)(std::size_t*, std::size_t*) = nullptr;
    CuResult (*attribute)(int*, int, int) = nullptr;
    bool ready = false;
    Cuda() {
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) return;
        init = reinterpret_cast<decltype(init)>(dlsym(lib, "cuInit"));
        device_get = reinterpret_cast<decltype(device_get)>(dlsym(lib, "cuDeviceGet"));
        pci_bus_id = reinterpret_cast<decltype(pci_bus_id)>(dlsym(lib, "cuDeviceGetPCIBusId"));
        mem_get_info = reinterpret_cast<decltype(mem_get_info)>(dlsym(lib, "cuMemGetInfo_v2"));
        attribute = reinterpret_cast<decltype(attribute)>(dlsym(lib, "cuDeviceGetAttribute"));
        ready = init && device_get && pci_bus_id && mem_get_info && attribute && init(0) == 0;
    }
};

Cuda& cuda() {
    static Cuda instance;
    return instance;
}

constexpr int kCuAttributeIntegrated = 18;  // CU_DEVICE_ATTRIBUTE_INTEGRATED

// MemAvailable from /proc/meminfo in bytes; 0 when it cannot be read.
std::size_t host_available_bytes() {
    std::FILE* meminfo = std::fopen("/proc/meminfo", "r");
    if (meminfo == nullptr) return 0;
    char line[256];
    unsigned long long kib = 0;
    bool found = false;
    while (std::fgets(line, sizeof line, meminfo) != nullptr) {
        if (std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
            found = true;
            break;
        }
    }
    std::fclose(meminfo);
    return found ? std::size_t(kib) << 10 : 0;
}

// The system memory an integrated GPU leaves to the host, as the LLM server reserves it: 8 GiB
// unless SUROGATE_UNIFIED_MEMORY_RESERVE_MIB says otherwise.
std::size_t host_reserve_bytes() {
    if (const char* raw = std::getenv("SUROGATE_UNIFIED_MEMORY_RESERVE_MIB"); raw != nullptr && *raw != '\0') {
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(raw, &end, 10);
        if (end != raw && *end == '\0') return std::size_t(mib) << 20;
    }
    return std::size_t(8) << 30;
}

// NVML's process record (nvmlProcessInfo_t of the _v2 and _v3 process lists).
struct NvmlProcess {
    unsigned int pid;
    unsigned long long used;
    unsigned int gpu_instance, compute_instance;
};
constexpr int kNvmlSuccess = 0, kNvmlInsufficientSize = 7;

struct Nvml {
    int (*device_by_pci)(const char*, void**) = nullptr;
    int (*processes)(void*, unsigned int*, NvmlProcess*) = nullptr;
    const char* note = "";
    Nvml() {
        void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) {
            note = "libnvidia-ml.so.1 is not loadable";
            return;
        }
        auto init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
        device_by_pci = reinterpret_cast<decltype(device_by_pci)>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        processes = reinterpret_cast<decltype(processes)>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
        if (processes == nullptr)
            processes = reinterpret_cast<decltype(processes)>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v2"));
        if (init == nullptr || device_by_pci == nullptr || processes == nullptr) {
            note = "NVML lacks the functions this needs";
            device_by_pci = nullptr;
        } else if (init() != kNvmlSuccess) {
            note = "nvmlInit failed";
            device_by_pci = nullptr;
        }
    }
};

Nvml& nvml() {
    static Nvml instance;
    return instance;
}

/// This process's usage on the device with this PCI bus id, from NVML; false with a reason.
bool process_used(const std::string& bus_id, std::size_t& used, std::string& note) {
    Nvml& lib = nvml();
    if (lib.device_by_pci == nullptr) {
        note = lib.note;
        return false;
    }
    void* device = nullptr;
    if (lib.device_by_pci(bus_id.c_str(), &device) != kNvmlSuccess) {
        note = "no NVML device for PCI bus " + bus_id;
        return false;
    }
    unsigned int count = 0;
    int listed = lib.processes(device, &count, nullptr);
    std::vector<NvmlProcess> list;
    for (int attempt = 0; attempt < 4 && (listed == kNvmlInsufficientSize || (listed == kNvmlSuccess && attempt == 0));
         ++attempt) {
        count += 8;  // room for processes that start between the calls
        list.assign(count, NvmlProcess{});
        listed = lib.processes(device, &count, list.data());
    }
    if (listed != kNvmlSuccess) {
        note = "the device's process list is unavailable (permission or PID namespace)";
        return false;
    }
    const auto self = static_cast<unsigned int>(getpid());
    for (unsigned int i = 0; i < count; ++i) {
        if (list[i].pid != self) continue;
        if (list[i].used == 0 || list[i].used == static_cast<unsigned long long>(-1)) {
            note = "this process is listed without a usage figure";
            return false;
        }
        used = std::size_t(list[i].used);
        note.clear();
        return true;
    }
    note = "this process is not in the device's process list (PID namespace?)";
    return false;
}

}  // namespace

GpuMemory::GpuMemory(int cuda_device) {
    Cuda& lib = cuda();
    int handle = 0;
    char bus[64] = {};
    if (!lib.ready || lib.device_get(&handle, cuda_device) != 0 || lib.pci_bus_id(bus, sizeof bus, handle) != 0)
        throw std::runtime_error("cannot query CUDA device " + std::to_string(cuda_device) + " through libcuda");
    bus_id_ = bus;
    int integrated = 0;
    integrated_ = lib.attribute(&integrated, kCuAttributeIntegrated, handle) == 0 && integrated != 0;
    std::size_t total = 0;
    if (!device_free(baseline_free_, total))
        throw std::runtime_error("cuMemGetInfo failed: no current CUDA context on this thread");
}

bool GpuMemory::device_free(std::size_t& free, std::size_t& total) const {
    if (cuda().mem_get_info(&free, &total) != 0) return false;
    if (!integrated_) return true;
    // An integrated GPU (GB10, Jetson) allocates from system memory, and the driver's free figure
    // leaves out the page cache it reclaims: as the LLM server does, count MemAvailable less a
    // reserve for the host.
    const std::size_t available = host_available_bytes();
    if (available == 0) return true;
    const std::size_t reserve = host_reserve_bytes();
    free = std::min(available > reserve ? available - reserve : 0, total);
    return true;
}

GpuMemory::Sample GpuMemory::sample() {
    Sample s;
    if (!device_free(s.free, s.total)) throw std::runtime_error("cuMemGetInfo failed");
    std::size_t used = 0;
    if (process_used(bus_id_, used, note_)) {
        s.held = used;
        s.attributed = true;
        attributed_used_ = used;
        attributed_free_ = s.free;
        ever_attributed_ = true;
        return s;
    }
    if (ever_attributed_) {
        // NVML attributed usage before: a failed sample keeps that figure, plus what left the
        // device's free memory since (never crediting frees), rather than switching to the
        // fallback's very different figure.
        s.held = attributed_used_ + (attributed_free_ > s.free ? attributed_free_ - s.free : 0);
        s.attributed = true;
        return s;
    }
    // Memory other processes free later must not be credited to this one: the baseline rises
    // with free memory, so the figure never falls.
    baseline_free_ = std::max(baseline_free_, s.free + fallback_used_);
    fallback_used_ = baseline_free_ - s.free;
    s.held = fallback_used_ + kFallbackContext;
    return s;
}

}  // namespace sinfer::turns
