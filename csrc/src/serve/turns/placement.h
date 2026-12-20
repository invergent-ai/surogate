// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// GPU memory placement of the turn-detection server: what it holds on its device, counted as the
// LLM server counts it for --gpu-memory-limit-mib, and how many call slots fit.

#pragma once
#include "config.h"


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

/// Device bytes of one call slot's GDN state (convolution inputs and recurrent states of every
/// linear layer), and of one K/V block (keys, values and, for fp8, scales of every attention layer).
std::size_t slot_state_bytes();
std::size_t kv_block_bytes(KvDtype dtype);
/// What a context pool of `slots` call slots and `blocks` K/V blocks takes from PyTorch's CUDA
/// caching allocator, allocated in LanguageModel::new_pool's order on a stream with no cached
/// blocks: per DeltaNet layer a convolution and a recurrent state tensor holding every slot, per
/// attention layer a key and a value tensor holding every block (and their scales, for fp8).
/// Blocks round up to 512 bytes; blocks up to 1 MiB share 2 MiB segments, blocks under 10 MiB
/// share 20 MiB segments (best fit into what earlier blocks left), larger ones get a segment of
/// their own rounded up to 2 MiB.
std::size_t pool_bytes(std::int64_t slots, std::int64_t blocks, KvDtype dtype);
/// The K/V blocks a call holds while its step runs, over a context's ages 0 .. cap_chunks - 1
/// taken uniformly: their mean and standard deviation (64-chunk blocks, a 2000-chunk cap: 16.1
/// and 9.0).
struct BlockUse {
    double mean = 0, sd = 0;
};
BlockUse block_use(int cap_chunks);
/// --max-num-seqs auto admits the calls whose summed block use, at ages uniform up to the hard
/// reset limit, stays within the pool at its mean plus this many standard deviations. Calls that
/// close and reopen (or reset) at the limit hold a sum that rises and falls over a cycle of the
/// limit; simulated with random ages for 50 to 150 calls, its peak over the cycle is 2.0
/// standard deviations above the mean in the median, 3.4 to 3.5 at the 99th percentile and at
/// most 4.3 in 600 cycles.
inline constexpr double kAutoMarginSd = 4.0;
/// The K/V blocks `calls` calls need by that rule: at least one each, the mean plus kAutoMarginSd
/// standard deviations of their summed use at ages uniform up to `cap_chunks`, and never more than
/// every call at the cap.
std::int64_t auto_blocks_needed(int calls, int cap_chunks);
struct PoolPlan {
    int slots = 0;
    std::int64_t blocks = 0;
};
/// The context pool for `room` bytes with kPlacementMargin left over. The K/V blocks: `blocks` if
/// positive and they fit, else the most that fit, up to every call's whole context at
/// `cap_chunks` (more could never be used). `slots` > 0: that many call slots, no plan ({0, 0}) if
/// fewer blocks than slots fit. `slots` == 0 (auto): the most slots, at most `most`, that the
/// blocks fitting with them hold at auto_blocks_needed.
PoolPlan plan_pool(std::size_t room, int cap_chunks, KvDtype dtype, int slots, std::int64_t blocks, int most);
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
