// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OneFigma contributors

#include "family/impl/runtime/prefix_identity.h"
#include "family/impl/radix_prefix_cache.h"
#include "family/impl/frontend/media_cache.h"
#include "family/impl/kv_tier/keys.h"
#include "serve/prefix_cache_scope.h"

#include <array>
#include <cassert>
#include <future>
#include <string>
#include <vector>

using namespace sinfer::family;
using namespace sinfer::family::detail;

int main() {
    const std::string tenant_a(64, 'a'), tenant_b(64, 'b');
    assert(sinfer::serve::valid_prefix_cache_scope(1, tenant_a));
    assert(!sinfer::serve::valid_prefix_cache_scope(2, tenant_a));
    assert(!sinfer::serve::valid_prefix_cache_scope(0, {}));
    assert(!sinfer::serve::valid_prefix_cache_scope(1, "not a scope"));

    PreparedPromptData first;
    first.token_ids = {1, 2};
    first.token_types = {0, 0};
    first.positions = {0, 1, 0, 1, 0, 1};
    first.identity.prefix_cache_scope = tenant_a;
    auto second = first;
    second.identity.prefix_cache_scope = tenant_b;
    ResidentPrefixIdentity a, b;
    a.assign(first, -1, 0);
    b.assign(second, -1, 0);
    std::vector<std::future<void>> readers;
    for (int i = 0; i < 8; ++i) {
        readers.push_back(std::async(std::launch::async, [&, i] {
            const auto& prompt = i % 2 ? first : second;
            const auto& own = i % 2 ? a : b;
            const auto& other = i % 2 ? b : a;
            for (int j = 0; j < 256; ++j) {
                assert(prefix_matches(prompt, prompt.token_ids, own, 2, -1, 0));
                assert(!prefix_matches(prompt, prompt.token_ids, other, 2, -1, 0));
                assert(own.is_prefix_of(own) && !own.is_prefix_of(other));
            }
        }));
    }
    for (auto& reader : readers) {
        reader.get();
    }
    const std::array<std::uint8_t, 2> model{1, 2};
    assert(kvkeys::namespace_root(model, {}, a.prefix_cache_scope()) !=
           kvkeys::namespace_root(model, {}, b.prefix_cache_scope()));
    RadixPrefixCache<int> archive(128);
    const std::array<std::uint32_t, 1> end{2};
    assert(archive.insert(first.token_ids, end, std::make_shared<int>(7), 32, tenant_a));
    assert(archive.insert(first.token_ids, end, std::make_shared<int>(8), 32, tenant_b));
    int visited = 0;
    const auto count = [&](int expected) {
        return [&, expected](int value) {
            ++visited;
            assert(value == expected);
            return 2U;
        };
    };
    assert(*archive.match(first.token_ids, count(7), false, tenant_a) == 7);
    assert(*archive.match(first.token_ids, count(8), true, tenant_b) == 8);
    assert(!archive.match(first.token_ids, count(0), false, "unused") && visited == 2);
    assert(archive.erase_if([](int value) { return value == 7; }) == 1);
    assert(!archive.match(first.token_ids, count(7), true, tenant_a));
    assert(*archive.match(first.token_ids, count(8), false, tenant_b) == 8);

    // The same image may share a worker and its resulting payload within a scope.
    // Keep both producers in flight until their dispositions have been recorded.
    namespace fi = sinfer::family::frontend_internal;
    fi::MediaPreprocessCache media(1U << 20, 2U << 20, 2);
    fi::MediaCacheKey image;
    image.digest.front() = 123;
    std::promise<void> release;
    auto wait = release.get_future().share();
    const auto build = [&] {
        wait.wait();
        return fi::PreparedMedia{{}, media.allocate_payload(16, {})};
    };
    const sinfer::PreparationControl one{.prefix_cache_scope = tenant_a}, two{.prefix_cache_scope = tenant_b};
    auto first_image = media.begin_prepare(image, one, build);
    auto repeat = media.begin_prepare(image, one, build);
    auto other = media.begin_prepare(image, two, build);
    release.set_value();
    fi::MediaCacheRequestStats stats;
    const auto first_payload = media.await(first_image, one, stats).payload;
    assert(first_payload == media.await(repeat, one, stats).payload);
    assert(first_payload != media.await(other, two, stats).payload);
    assert(media.begin_prepare(image, one, build).disposition == fi::MediaCacheDisposition::Hit);
    assert(media.stats().singleflight_waits == 1);

    a.append_generated(1, 0);
    a.truncate(2);
    assert(a.matches(first, 2, -1, 0));
    a.clear();
    assert(a.prefix_cache_scope().empty());
    a.assign(second, -1, 0);
    assert(a.is_prefix_of(b) && !a.matches(first, 2, -1, 0));
}
