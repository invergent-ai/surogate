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

/// Bytes one PyTorch tensor of `bytes` takes from the CUDA caching allocator, amortized over many
/// slots: blocks round up to 512 bytes; blocks of 10 MiB or more get their own segment, rounded up
/// to 2 MiB; smaller blocks share segments.
inline std::size_t allocator_bytes(std::size_t bytes) {
    constexpr std::size_t kMinBlock = 512, kRoundLarge = 2 * kMiB, kMinLargeAlloc = 10 * kMiB;
    const std::size_t block = (bytes + kMinBlock - 1) / kMinBlock * kMinBlock;
    return block >= kMinLargeAlloc ? (block + kRoundLarge - 1) / kRoundLarge * kRoundLarge : block;
}

/// What one call slot holds on the GPU for `capacity_tokens` of context, with the allocator's
/// rounding: per DeltaNet layer its convolution and recurrent states, per attention layer its
/// keys and values. The same shapes as LanguageModel::new_state.
std::size_t slot_bytes(std::int64_t capacity_tokens);

/// The most one more slot can add to the server's memory: slot_bytes plus a fresh segment for
/// each kind of shared segment its smaller tensors may start (20 MiB and 2 MiB).
inline std::size_t slot_bytes_bound(std::int64_t capacity_tokens) {
    return slot_bytes(capacity_tokens) + 20 * kMiB + 2 * kMiB;
}

/// What the server may still allocate: the device's free memory, and under a limit (non-zero) no
/// more than the limit less what the server holds.
inline std::size_t budget_free(std::size_t device_free, std::size_t held, std::size_t limit) {
    if (limit == 0) return device_free;
    const std::size_t room = limit > held ? limit - held : 0;
    return room < device_free ? room : device_free;
}

/// Call slots of `slot` bytes that fit in `free` bytes with kPlacementMargin left over.
inline int slots_that_fit(std::size_t free, std::size_t slot) {
    if (slot == 0 || free <= kPlacementMargin) return 0;
    const std::size_t n = (free - kPlacementMargin) / slot;
    return n > 100000 ? 100000 : int(n);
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
