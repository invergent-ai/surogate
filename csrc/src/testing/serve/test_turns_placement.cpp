// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The turn-detection server's pool sizing (serve/turns/placement.h): the bytes a pool of call
// slots and K/V blocks takes from PyTorch's caching allocator, the budget under
// --gpu-memory-limit-mib, and how many calls and blocks fit with the 1024 MiB margin. CPU only.
#include "placement.h"

#include <cmath>
#include <iostream>

using namespace sinfer::turns;

namespace {

int failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n"; \
            ++failures;                                                                  \
        }                                                                                \
    } while (0)

void test_pool_bytes() {
    // One call: 49.5 MiB of GDN state; a block: 8 layers' keys and values of 4 x 512 x 256, at one
    // byte and a two-byte scale per row (fp8) or two bytes (bf16).
    CHECK(slot_state_bytes() == 51904512);
    CHECK(kv_block_bytes(KvDtype::Fp8E4M3) == 16 * (524288 + 4096));
    CHECK(kv_block_bytes(KvDtype::BFloat16) == 16 * kMiB);
    // One slot and the 32 blocks of a 2,000-chunk context: 24 convolution states [8192, 4] bf16
    // (64 KiB) in one 2 MiB small segment, 24 recurrent states [32, 128, 128] fp32 (2 MiB) ten
    // to a 20 MiB segment; bf16 keys and values [4, 32, 512, 256] (32 MiB) in segments of their
    // own; fp8 ones of 16 MiB, and 16 scales [4, 32, 512] bf16 (128 KiB), four in what the
    // convolution states left of their segment, twelve in another.
    CHECK(pool_bytes(1, 32, KvDtype::BFloat16) == 2 * kMiB + 3 * 20 * kMiB + 16 * 32 * kMiB);
    CHECK(pool_bytes(1, 32, KvDtype::Fp8E4M3) == 2 * 2 * kMiB + 3 * 20 * kMiB + 16 * 16 * kMiB);
    for (int slots = 1; slots < 64; ++slots)
        CHECK(pool_bytes(slots, 100, KvDtype::Fp8E4M3) < pool_bytes(slots + 1, 100, KvDtype::Fp8E4M3));
    // Tensors over 10 MiB take segments rounded to 2 MiB: 4 more blocks always take more.
    for (int blocks = 100; blocks < 140; ++blocks) {
        CHECK(pool_bytes(8, blocks, KvDtype::Fp8E4M3) <= pool_bytes(8, blocks + 1, KvDtype::Fp8E4M3));
        CHECK(pool_bytes(8, blocks, KvDtype::Fp8E4M3) < pool_bytes(8, blocks + 4, KvDtype::Fp8E4M3));
    }
    // Fewer: the small tensors pack unevenly. One block a layer (512 KiB tensors, small segments)
    // takes more than four (2 MiB tensors in what the recurrent states left of their segments).
    CHECK(pool_bytes(4, 1, KvDtype::Fp8E4M3) > pool_bytes(4, 4, KvDtype::Fp8E4M3));
    CHECK(pool_bytes(8, 100, KvDtype::Fp8E4M3) < pool_bytes(8, 100, KvDtype::BFloat16));
}

void test_block_use() {
    // Ages 0 .. 1999 hold ceil((age + 1) / 64) blocks: 1 to 32.
    const BlockUse use = block_use(2000);
    CHECK(use.mean > 16.1 && use.mean < 16.2);
    CHECK(use.sd > 9.0 && use.sd < 9.1);
    const BlockUse one = block_use(30);  // a context that never leaves its first block
    CHECK(one.mean == 1.0 && one.sd == 0.0);
}

void test_budget() {
    // No limit: the device's free memory.
    CHECK(budget_free(5000 * kMiB, 20000 * kMiB, 0) == 5000 * kMiB);
    // A limit: what is left of it, and never more than the device has free.
    CHECK(budget_free(20000 * kMiB, 9000 * kMiB, 12000 * kMiB) == 3000 * kMiB);
    CHECK(budget_free(1000 * kMiB, 9000 * kMiB, 12000 * kMiB) == 1000 * kMiB);
    CHECK(budget_free(20000 * kMiB, 13000 * kMiB, 12000 * kMiB) == 0);
}

void test_plan_pool() {
    const auto fp8 = KvDtype::Fp8E4M3;
    CHECK(plan_pool(0, 2000, fp8, 4, -1, 1024).slots == 0);
    CHECK(plan_pool(kPlacementMargin, 2000, fp8, 0, -1, 1024).slots == 0);
    // A number of calls: that many slots and every block that fits, at least one per call.
    const std::size_t room = kPlacementMargin + pool_bytes(4, 100, fp8);
    const PoolPlan four = plan_pool(room, 2000, fp8, 4, -1, 1024);
    CHECK(four.slots == 4 && four.blocks >= 100);
    CHECK(pool_bytes(4, four.blocks, fp8) <= room - kPlacementMargin);
    CHECK(pool_bytes(4, four.blocks + 1, fp8) > room - kPlacementMargin);
    CHECK(plan_pool(kPlacementMargin + pool_bytes(4, 4, fp8), 2000, fp8, 4, -1, 1024).slots == 4);
    CHECK(plan_pool(kPlacementMargin + pool_bytes(4, 4, fp8) - 1, 2000, fp8, 4, -1, 1024).slots == 0);
    // At most a number of blocks: those, if more fit.
    CHECK(plan_pool(room, 2000, fp8, 4, -1, 1024, 60).blocks == 60);
    CHECK(plan_pool(room, 2000, fp8, 4, -1, 1024, four.blocks + 10).blocks == four.blocks);
    CHECK(plan_pool(room, 2000, fp8, 4, -1, 1024, 3).slots == 0);
    // A given number of blocks: those, if they fit.
    CHECK(plan_pool(room, 2000, fp8, 4, 50, 1024).blocks == 50);
    CHECK(plan_pool(room, 2000, fp8, 4, four.blocks + 1, 1024).slots == 0);
    // auto: the most calls whose blocks at contexts of ages spread evenly up to the limit fit, with
    // kAutoMarginSd standard deviations of their sum.
    const BlockUse use = block_use(2000);
    const auto need = [&](int n) { return std::ceil(n * use.mean + kAutoMarginSd * use.sd * std::sqrt(double(n))); };
    const std::size_t card = 22000 * kMiB;
    const PoolPlan a = plan_pool(card, 2000, fp8, 0, -1, 1024);
    CHECK(a.slots > 80 && a.slots < 140);
    CHECK(double(a.blocks) >= need(a.slots));
    CHECK(double(plan_pool(card, 2000, fp8, a.slots + 1, -1, 1024).blocks) < need(a.slots + 1));
    CHECK(plan_pool(card, 2000, fp8, 0, -1, 50).slots == 50);  // at most `most`
    // A few calls need no more than their whole contexts: one call with 32 blocks.
    const std::size_t one_call = kPlacementMargin + pool_bytes(1, 32, fp8);
    const PoolPlan one = plan_pool(one_call, 2000, fp8, 0, -1, 1024);
    CHECK(one.slots == 1 && one.blocks >= 32);
    CHECK(plan_pool(one_call, 2000, fp8, 0, 31, 1024).slots == 0);  // 31 blocks: short of one whole context
    // Short contexts never leave their first block: one block a call, and the margin.
    const PoolPlan short_calls = plan_pool(card, 30, fp8, 0, -1, 1024);
    CHECK(short_calls.slots > a.slots && double(short_calls.blocks) >= short_calls.slots);
    // bf16 blocks are twice the size: fewer calls.
    CHECK(plan_pool(card, 2000, KvDtype::BFloat16, 0, -1, 1024).slots < a.slots);
    // A given number of blocks.
    const PoolPlan given = plan_pool(card, 2000, fp8, 0, 200, 1024);
    CHECK(given.blocks == 200 && double(200) >= need(given.slots) && double(200) < need(given.slots + 1));
}

}  // namespace

int main() {
    test_pool_bytes();
    test_block_use();
    test_budget();
    test_plan_pool();
    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "PASS turn-detection placement\n";
    return 0;
}
