// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// How the GPUs of one process write a LoRA checkpoint's optimizer state (save_lora_checkpoint), CPU only.

#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <vector>

#include "runtime/lora/lora_checkpoint_plan.h"

using modules::LoRAOptimizerWrite;
using modules::lora_optimizer_write;

TEST_CASE("Every GPU holds optimizer state: one shared file, written together", "[lora][checkpoint]") {
    const std::vector<int> live{1, 1, 1, 1};
    for (int r = 0; r < 4; ++r)
        CHECK(lora_optimizer_write(false, live, r) == LoRAOptimizerWrite::Collective);
}

TEST_CASE("Replicated dispatch-PP adapters: GPU 0 alone holds the state and writes alone", "[lora][checkpoint]") {
    // Only GPU 0 runs the optimizer; a collective write entered by GPU 0 alone crashed the save.
    const std::vector<int> live{1, 0};
    CHECK(lora_optimizer_write(false, live, 0) == LoRAOptimizerWrite::RootAlone);
    CHECK(lora_optimizer_write(false, live, 1) == LoRAOptimizerWrite::Skip);
}

TEST_CASE("No optimizer state anywhere: nothing written", "[lora][checkpoint]") {
    const std::vector<int> live{0, 0, 0};
    for (int r = 0; r < 3; ++r)
        CHECK(lora_optimizer_write(false, live, r) == LoRAOptimizerWrite::Skip);
}

TEST_CASE("Stage-local adapters: per-rank files, each GPU alone", "[lora][checkpoint]") {
    const std::vector<int> live{1, 0, 1};
    CHECK(lora_optimizer_write(true, live, 0) == LoRAOptimizerWrite::OwnFile);
    CHECK(lora_optimizer_write(true, live, 1) == LoRAOptimizerWrite::Skip);
    CHECK(lora_optimizer_write(true, live, 2) == LoRAOptimizerWrite::OwnFile);
}

TEST_CASE("One GPU: its state is the whole state", "[lora][checkpoint]") {
    CHECK(lora_optimizer_write(false, std::vector<int>{1}, 0) == LoRAOptimizerWrite::Collective);
    CHECK(lora_optimizer_write(false, std::vector<int>{0}, 0) == LoRAOptimizerWrite::Skip);
}

TEST_CASE("A split with no consistent writer is refused on every GPU", "[lora][checkpoint]") {
    CHECK_THROWS_AS(lora_optimizer_write(false, std::vector<int>{0, 1}, 0), std::runtime_error);
    CHECK_THROWS_AS(lora_optimizer_write(false, std::vector<int>{0, 1}, 1), std::runtime_error);
    const std::vector<int> live{0, 1, 1};
    for (int r = 0; r < 3; ++r)
        CHECK_THROWS_AS(lora_optimizer_write(false, live, r), std::runtime_error);
    CHECK_THROWS_AS(lora_optimizer_write(false, std::vector<int>{1, 1, 0}, 0), std::runtime_error);
    CHECK_THROWS_AS(lora_optimizer_write(false, live, 3), std::invalid_argument);
}
