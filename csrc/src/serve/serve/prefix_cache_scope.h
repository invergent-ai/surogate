// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OneFigma contributors

#pragma once

#include <cstddef>
#include <string_view>

namespace sinfer::serve {

// Wire representation of an opaque 256-bit namespace issued by the gateway.
inline bool valid_prefix_cache_scope(std::size_t header_count, std::string_view value) noexcept {
    return header_count == 1 && value.size() == 64 &&
           value.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

} // namespace sinfer::serve
