// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// GPU memory placement of the turn-detection server: what it holds on its device, counted as the
// LLM server counts it for --gpu-memory-limit-mib, and how many call slots fit.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace sinfer::turns {

inline constexpr std::size_t kMiB = std::size_t{1} << 20;

/// Memory the server keeps free within its budget, as the LLM server does: room for working
/// buffers that grow after startup.
inline constexpr std::size_t kPlacementMargin = 1024 * kMiB;

/// Without NVML attribution, the CUDA context created before the first measurement is not seen;
/// this much is counted for it, as the LLM server counts it.
inline constexpr std::size_t kFallbackContext = 512 * kMiB;

/// What a context pool of `slots` call slots of `capacity_tokens` each takes from PyTorch's CUDA
/// caching allocator, allocated in LanguageModel::new_pool's order on a stream with no cached
/// blocks: per DeltaNet layer a convolution and a recurrent state tensor, per attention layer a
/// key and a value tensor, each holding every slot. Blocks round up to 512 bytes; blocks up to
/// 1 MiB share 2 MiB segments, blocks under 10 MiB share 20 MiB segments (best fit into what
/// earlier blocks left), larger ones get a segment of their own rounded up to 2 MiB.
std::size_t pool_bytes(std::int64_t slots, std::int64_t capacity_tokens);

/// The most call slots, at most `most`, whose pool fits in `room` bytes with kPlacementMargin
/// left over; 0 when not even one fits.
int pool_slots_that_fit(std::size_t room, std::int64_t capacity_tokens, int most);

/// What the server may still allocate: the device's free memory, and under a limit (non-zero) no
/// more than the limit less what the server holds.
inline std::size_t budget_free(std::size_t device_free, std::size_t held, std::size_t limit) {
    if (limit == 0) return device_free;
    const std::size_t room = limit > held ? limit - held : 0;
    return room < device_free ? room : device_free;
}

/// The device memory this process holds, counted as the LLM server counts it: NVML's figure for
/// this process (what nvidia-smi shows: weights, caches, working buffers, CUDA context). Where
/// NVML cannot attribute it (no driver library, or a PID namespace that hides this process), the
/// device memory allocated since construction plus kFallbackContext; that figure also counts
/// other processes' growth, never their frees (the safe direction). Free memory is the driver's
/// figure, or on an integrated GPU what the host can still give, as for the LLM server.
///
/// Construct and sample on a thread whose CUDA context is current (one that has run a CUDA
/// operation). Loads libcuda and NVML at run time, so the build needs no CUDA toolkit.
class GpuMemory {
public:
    explicit GpuMemory(int cuda_device);
    struct Sample {
        std::size_t free = 0, total = 0, held = 0;
        bool attributed = false;
    };
    Sample sample();
    /// Why NVML could not attribute this process's usage; empty when it could.
    const std::string& note() const { return note_; }

private:
    std::string bus_id_, note_;
    bool integrated_ = false, ever_attributed_ = false;
    std::size_t baseline_free_ = 0, fallback_used_ = 0, attributed_used_ = 0, attributed_free_ = 0;
    /// cuMemGetInfo; on an integrated GPU, free = MemAvailable less the host reserve.
    bool device_free(std::size_t& free, std::size_t& total) const;
};

}  // namespace sinfer::turns
