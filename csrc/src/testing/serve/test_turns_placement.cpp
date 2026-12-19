// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The turn-detection server's pool sizing (serve/turns/placement.h): the bytes a pool of call
// slots and K/V blocks takes from PyTorch's caching allocator, the budget under
// --gpu-memory-limit-mib, and how many calls and blocks fit with the 1024 MiB margin; and the
// accounting of the K/V blocks the calls take and give back (serve/turns/lm.h). CPU only.
#include "lm.h"
#include "placement.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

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
    // A number of calls: that many slots and every block that fits, at least one per call, at
    // most every call's whole context.
    const std::size_t room = kPlacementMargin + pool_bytes(4, 100, fp8);
    const PoolPlan four = plan_pool(room, 2000, fp8, 4, -1, 1024);
    CHECK(four.slots == 4 && four.blocks >= 100);
    CHECK(pool_bytes(4, four.blocks, fp8) <= room - kPlacementMargin);
    CHECK(pool_bytes(4, four.blocks + 1, fp8) > room - kPlacementMargin);
    CHECK(plan_pool(kPlacementMargin + pool_bytes(4, 4, fp8), 2000, fp8, 4, -1, 1024).slots == 4);
    CHECK(plan_pool(kPlacementMargin + pool_bytes(4, 4, fp8) - 1, 2000, fp8, 4, -1, 1024).slots == 0);
    // More room than whole contexts take: the whole contexts (4 x 32 blocks at 2,000 chunks; 4 x 2
    // at 100).
    const std::size_t big = kPlacementMargin + pool_bytes(4, 400, fp8);
    CHECK(plan_pool(big, 2000, fp8, 4, -1, 1024).blocks == 128);
    CHECK(plan_pool(big, 100, fp8, 4, -1, 1024).blocks == 8);
    CHECK(plan_pool(big, 2000, fp8, 0, -1, 2).blocks == 64);  // auto, at most 2 calls
    // A given number of blocks: those, if they fit.
    CHECK(plan_pool(room, 2000, fp8, 4, 50, 1024).blocks == 50);
    CHECK(plan_pool(room, 2000, fp8, 4, four.blocks + 1, 1024).slots == 0);
    // auto: the most calls whose blocks at contexts of ages spread evenly up to the limit fit, with
    // kAutoMarginSd standard deviations of their sum, never more than their whole contexts.
    const BlockUse use = block_use(2000);
    const auto need = [&](int n) { return std::ceil(n * use.mean + kAutoMarginSd * use.sd * std::sqrt(double(n))); };
    CHECK(auto_blocks_needed(100, 2000) == std::int64_t(need(100)));
    CHECK(auto_blocks_needed(6, 2000) == std::int64_t(need(6)) && need(6) < 6 * 32);
    CHECK(auto_blocks_needed(1, 2000) == 32 && need(1) > 32);  // one call: its whole context
    CHECK(auto_blocks_needed(3, 30) == 3);                     // one block a call, whatever the margin
    const std::size_t card = 22000 * kMiB;
    const PoolPlan a = plan_pool(card, 2000, fp8, 0, -1, 1024);
    CHECK(a.slots > 80 && a.slots < 140);
    CHECK(double(a.blocks) >= need(a.slots));
    CHECK(double(plan_pool(card, 2000, fp8, a.slots + 1, -1, 1024).blocks) < need(a.slots + 1));
    CHECK(plan_pool(card, 2000, fp8, 0, -1, 50).slots == 50);  // at most `most`
    // A few calls need no more than their whole contexts: one call with 32 blocks.
    const std::size_t one_call = kPlacementMargin + pool_bytes(1, 32, fp8);
    const PoolPlan one = plan_pool(one_call, 2000, fp8, 0, -1, 1024);
    CHECK(one.slots == 1 && one.blocks == 32);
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

// The free list: all or nothing, and a context's blocks go back in the order it took them.
void test_block_list() {
    KvBlockList list(4);
    CHECK(list.total() == 4 && list.free() == 4);
    std::vector<int32_t> a, b;
    CHECK(list.take(3, a) && a.size() == 3 && list.free() == 1);
    CHECK(!list.take(2, b) && b.empty() && list.free() == 1);
    CHECK(list.take(1, b) && b.size() == 1 && list.free() == 0);
    std::vector<int32_t> all = a;
    all.insert(all.end(), b.begin(), b.end());
    std::sort(all.begin(), all.end());
    CHECK(all == (std::vector<int32_t>{0, 1, 2, 3}));
    list.give(a.data(), a.size());
    CHECK(list.free() == 3);
    std::vector<int32_t> again;
    CHECK(list.take(3, again) && again == a);
}

// A call's blocks as its context grows, resets and ends, in a pool of two slots and four blocks.
void test_reserve_release() {
    LmPool pool;
    pool.slots = 2;
    pool.capacity = 3 * kKvBlockTokens;
    pool.blocks = 4;
    pool.free_blocks = std::make_shared<KvBlockList>(4);
    const KvBlockList& list = *pool.free_blocks;
    LmState a = pool_state(pool, 0), b = pool_state(pool, 1);
    CHECK(a.blocks.empty() && b.blocks.empty());
    CHECK(reserve_kv(a, 1) && a.blocks.size() == 1);
    CHECK(reserve_kv(a, kKvBlockTokens) && a.blocks.size() == 1);  // still the first block
    CHECK(reserve_kv(a, kKvBlockTokens + 1) && a.blocks.size() == 2 && list.free() == 2);
    CHECK(reserve_kv(b, 2 * kKvBlockTokens) && b.blocks.size() == 2 && list.free() == 0);
    CHECK(!reserve_kv(a, 2 * kKvBlockTokens + 1) && a.blocks.size() == 2);  // none free: none taken
    const int32_t first = a.blocks[0];
    release_kv(a, 1);  // a context reset: the new context starts in the first block
    CHECK(a.blocks.size() == 1 && a.blocks[0] == first && list.free() == 1);
    CHECK(reserve_kv(b, 3 * kKvBlockTokens) && b.blocks.size() == 3 && list.free() == 0);
    release_kv(a);  // the call ends
    release_kv(b);
    CHECK(a.blocks.empty() && b.blocks.empty() && list.free() == 4);
    release_kv(a);
    CHECK(list.free() == 4);
    bool threw = false;
    try {
        (void)reserve_kv(a, pool.capacity + 1);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw && list.free() == 4);
    // A moved state takes its blocks along; the one moved from gives back none.
    CHECK(reserve_kv(a, 1) && list.free() == 3);
    LmState moved = std::move(a);
    release_kv(a);
    CHECK(list.free() == 3 && moved.blocks.size() == 1);
    release_kv(moved);
    CHECK(list.free() == 4);
    // A warm-up pool's state holds every block, takes none and gives none back.
    LmPool warm;
    warm.slots = 1;
    warm.capacity = 3 * kKvBlockTokens;
    warm.blocks = 3;
    warm.shared_rows = true;
    warm.free_blocks = std::make_shared<KvBlockList>(3);
    LmState w = pool_state(warm, 0);
    CHECK(w.blocks.size() == 3 && reserve_kv(w, warm.capacity));
    release_kv(w);
    CHECK(w.blocks.empty() && warm.free_blocks->free() == 3);
}

}  // namespace

int main() {
    test_pool_bytes();
    test_block_use();
    test_budget();
    test_plan_pool();
    test_block_list();
    test_reserve_release();
    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "PASS turn-detection placement\n";
    return 0;
}
