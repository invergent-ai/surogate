// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// libcuda and NVML are loaded at run time, as the LLM server loads NVML, so this LibTorch-only
// build needs no CUDA toolkit headers. Only the few entry points used here are declared.

#include "placement.h"

#include "config.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace sinfer::turns {

std::size_t slot_bytes(std::int64_t capacity_tokens) {
    const std::size_t conv = std::size_t(kConvDim) * kConvKernel * 2;                     // bf16
    const std::size_t rec = std::size_t(kLinValueHeads) * kLinKeyDim * kLinValueDim * 4;  // fp32
    const std::size_t kv = std::size_t(kKvHeads) * std::size_t(capacity_tokens) * kHeadDim * 2;
    return kLinearLayers * (allocator_bytes(conv) + allocator_bytes(rec)) + 2 * kAttentionLayers * allocator_bytes(kv);
}

namespace {

using CuResult = int;
struct Cuda {
    CuResult (*init)(unsigned) = nullptr;
    CuResult (*device_get)(int*, int) = nullptr;
    CuResult (*pci_bus_id)(char*, int, int) = nullptr;
    CuResult (*mem_get_info)(std::size_t*, std::size_t*) = nullptr;
    bool ready = false;
    Cuda() {
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) return;
        init = reinterpret_cast<decltype(init)>(dlsym(lib, "cuInit"));
        device_get = reinterpret_cast<decltype(device_get)>(dlsym(lib, "cuDeviceGet"));
        pci_bus_id = reinterpret_cast<decltype(pci_bus_id)>(dlsym(lib, "cuDeviceGetPCIBusId"));
        mem_get_info = reinterpret_cast<decltype(mem_get_info)>(dlsym(lib, "cuMemGetInfo_v2"));
        ready = init && device_get && pci_bus_id && mem_get_info && init(0) == 0;
    }
};

Cuda& cuda() {
    static Cuda instance;
    return instance;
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
    std::size_t total = 0;
    if (lib.mem_get_info(&baseline_free_, &total) != 0)
        throw std::runtime_error("cuMemGetInfo failed: no current CUDA context on this thread");
}

GpuMemory::Sample GpuMemory::sample() {
    Sample s;
    if (cuda().mem_get_info(&s.free, &s.total) != 0) throw std::runtime_error("cuMemGetInfo failed");
    std::size_t used = 0;
    if (process_used(bus_id_, used, note_)) {
        s.held = used;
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
