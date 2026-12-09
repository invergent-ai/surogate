// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// How the GPUs of one process write a LoRA checkpoint's optimizer state, decided together from which of them hold
// any (save_lora_checkpoint).

#ifndef SUROGATE_SRC_RUNTIME_LORA_LORA_CHECKPOINT_PLAN_H
#define SUROGATE_SRC_RUNTIME_LORA_LORA_CHECKPOINT_PLAN_H

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace modules {

enum class LoRAOptimizerWrite {
    Skip,        ///< this GPU writes nothing
    OwnFile,     ///< this GPU writes its own file alone (per-rank files: stage-local dispatch-PP adapters)
    Collective,  ///< every GPU takes part in one shared file (each writes its shards; replicated: rank 0)
    RootAlone,   ///< only GPU 0 holds the state and writes the shared file alone (replicated dispatch-PP adapters,
                 ///< where only GPU 0 runs the optimizer)
};

/// `live`: per GPU (in rank order), whether it holds optimizer state; `rank`: this GPU. The shared-file writer is a
/// collective over every GPU, so it is used only when every GPU holds state; when only GPU 0 does, GPU 0 writes
/// alone. Any other split has no consistent writer and is refused on every GPU.
inline LoRAOptimizerWrite lora_optimizer_write(bool per_rank, const std::vector<int>& live, int rank) {
    const auto me = static_cast<std::size_t>(rank);
    if (me >= live.size()) throw std::invalid_argument("lora_optimizer_write: rank out of range");
    if (per_rank) return live[me] ? LoRAOptimizerWrite::OwnFile : LoRAOptimizerWrite::Skip;
    std::size_t n = 0;
    for (int l : live)
        n += l ? 1 : 0;
    if (n == 0) return LoRAOptimizerWrite::Skip;
    if (n == live.size()) return LoRAOptimizerWrite::Collective;
    if (n == 1 && live[0]) return rank == 0 ? LoRAOptimizerWrite::RootAlone : LoRAOptimizerWrite::Skip;
    std::string which;
    for (std::size_t i = 0; i < live.size(); ++i)
        if (live[i]) which += (which.empty() ? "" : ",") + std::to_string(i);
    throw std::runtime_error("LoRA checkpoint: the optimizer state is held by GPUs " + which + " of " +
                             std::to_string(live.size()) + " (expected all of them, or GPU 0 alone)");
}

}  // namespace modules

#endif  // SUROGATE_SRC_RUNTIME_LORA_LORA_CHECKPOINT_PLAN_H
