#include <api/family/vision_control.h>

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::family {
namespace {


std::int32_t checked_i32(std::size_t value, const char* label) {
    if (value > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string("vision control ") + label + " exceeds int32");
    }
    return static_cast<std::int32_t>(value);
}

float coordinate(std::int32_t index, std::int32_t size, std::int32_t position_side) {
    return size <= 1 ? 0.0F
                     : static_cast<float>(index) * static_cast<float>(position_side - 1) /
                           static_cast<float>(size - 1);
}

} // namespace

// Everything the tower reads about an item, derived from its grid and the encoder's position table.
//
// `encode` never looks at `scatter_indices`: that field says where the merged tokens
// land in the text stream, which is the caller's business, not the tower's. Splitting
// it out is what lets a caller that has only a grid -- the trainer, feeding image
// features into a sequence it is building itself -- run the same tower as serving,
// against the same control arithmetic, rather than a second implementation of it.
VisionItemControl build_vision_item_control(const VisionGrid& grid, PromptModality modality,
                                            std::int32_t position_embeddings, std::int32_t merge, bool factorized,
                                            std::int32_t video_pool) {
    const auto position_side = factorized ? position_embeddings : position_embeddings > 0
        ? static_cast<std::int32_t>(std::sqrt(static_cast<double>(position_embeddings))) : 0;
    if (position_side <= 0 || (!factorized && static_cast<std::int64_t>(position_side) * position_side != position_embeddings)) {
        throw std::invalid_argument("vision position table must have a positive square row count");
    }
    const std::int32_t t = grid.temporal;
    const std::int32_t h = grid.height;
    const std::int32_t w = grid.width;
    if (merge <= 0 || merge > 8 || t <= 0 || h <= 0 || w <= 0 || (factorized && (h > position_embeddings || w > position_embeddings)) || h % merge != 0 || w % merge != 0) {
        throw std::invalid_argument(
            "vision control grid must be positive and merge-aligned: " + std::to_string(t) + "x" +
            std::to_string(h) + "x" + std::to_string(w));
    }
    const std::size_t item_patches =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(h) * static_cast<std::size_t>(w);

    VisionItemControl control;
    control.modality       = modality;
    control.grid           = grid;
    control.patch_count    = item_patches;
    const std::int32_t pool = modality == PromptModality::Video && video_pool > 1 ? video_pool : 1;
    if (pool > 4 || h % (merge * pool) != 0 || w % (merge * pool) != 0) {
        throw std::invalid_argument("vision control grid must divide by the merge times the video pool");
    }
    control.merged_count   = item_patches / static_cast<std::size_t>(merge * merge * pool * pool);
    control.segment_length = h * w;
    control.segment_count  = t;
    control.position_ids.resize(item_patches * 2);
    control.position_table_indices.reserve(item_patches * 4);
    control.position_table_weights.reserve(item_patches * 4);
    control.cu_seqlens.push_back(0);

    std::size_t position_cursor = 0;
    for (std::int32_t temporal = 0; temporal < t; ++temporal) {
        const std::int64_t next = static_cast<std::int64_t>(control.cu_seqlens.back()) +
                                  static_cast<std::int64_t>(h) * w;
        if (next > std::numeric_limits<std::int32_t>::max()) {
            throw std::overflow_error("vision control cu_seqlens exceeds int32");
        }
        control.cu_seqlens.push_back(static_cast<std::int32_t>(next));
        for (std::int32_t block_y = 0; block_y < h / merge; ++block_y) {
            for (std::int32_t block_x = 0; block_x < w / merge; ++block_x) {
                for (std::int32_t inner_y = 0; inner_y < merge; ++inner_y) {
                    for (std::int32_t inner_x = 0; inner_x < merge; ++inner_x) {
                        const std::int32_t y                  = block_y * merge + inner_y;
                        const std::int32_t x                  = block_x * merge + inner_x;
                        control.position_ids[position_cursor] = y;
                        control.position_ids[item_patches + position_cursor] = x;
                        ++position_cursor;

                        const float yf        = factorized ? 0.0F : coordinate(y, h, position_side);
                        const float xf        = factorized ? 0.0F : coordinate(x, w, position_side);
                        const auto y0         = static_cast<std::int32_t>(yf);
                        const auto x0         = static_cast<std::int32_t>(xf);
                        const std::int32_t y1 = std::min(y0 + 1, position_side - 1);
                        const std::int32_t x1 = std::min(x0 + 1, position_side - 1);
                        const float wy        = yf - static_cast<float>(y0);
                        const float wx        = xf - static_cast<float>(x0);
                        control.position_table_indices.insert(
                            control.position_table_indices.end(),
                            {y0 * position_side + x0, y0 * position_side + x1,
                             y1 * position_side + x0, y1 * position_side + x1});
                        control.position_table_weights.insert(
                            control.position_table_weights.end(),
                            {(1.0F - wy) * (1.0F - wx), (1.0F - wy) * wx, wy * (1.0F - wx),
                             wy * wx});
                    }
                }
            }
        }
    }

    if (position_cursor != item_patches || control.position_ids.size() != item_patches * 2 ||
        control.position_table_indices.size() != item_patches * 4 ||
        control.position_table_weights.size() != item_patches * 4 ||
        control.cu_seqlens.back() != checked_i32(item_patches, "item patch count")) {
        throw std::invalid_argument("vision item control metadata is incomplete");
    }
    return control;
}

VisionControl build_vision_control(const PreparedPromptData& prompt, std::int32_t position_embeddings, std::int32_t merge, bool factorized,
                                   std::int32_t video_pool) {
    if (prompt.token_ids.size() != prompt.token_types.size()) {
        throw std::invalid_argument("vision control token types must cover the prompt");
    }
    VisionControl out;
    out.items.reserve(prompt.vision_items.size());

    std::size_t patch_cursor = 0;
    std::size_t token_cursor = 0;
    for (const VisionItem& item : prompt.vision_items) {
        const std::size_t item_patches = static_cast<std::size_t>(item.grid.temporal) *
                                         static_cast<std::size_t>(item.grid.height) *
                                         static_cast<std::size_t>(item.grid.width);
        if (item.patch_begin != patch_cursor || item.patch_count != item_patches) {
            throw std::invalid_argument("vision control patch ranges are not canonical");
        }
        // A video: one span per frame. An image: one span, or one per row of merged tokens where the prompt breaks
        // its rows with a marker token between them (Pixtral's [IMG_BREAK]).
        const std::size_t expected_spans =
            item.modality == PromptModality::Video ? static_cast<std::size_t>(item.grid.temporal)
            : item.token_spans.size() > 1 && merge > 0 &&
                    item.token_spans.size() == static_cast<std::size_t>(item.grid.height / merge)
                ? item.token_spans.size()
                : 1;
        if (item.token_spans.size() != expected_spans) {
            throw std::invalid_argument("vision control token spans do not match modality grid");
        }

        VisionItemControl control = build_vision_item_control(item.grid, item.modality, position_embeddings, merge, factorized,
                                                                     video_pool);
        control.patch_begin       = item.patch_begin;

        std::size_t item_tokens = 0;
        std::size_t next_span_begin =
            token_cursor == 0
                ? 0
                : static_cast<std::size_t>(out.items.back().scatter_indices.back()) + 1;
        for (const TokenSpan& span : item.token_spans) {
            if (span.count == 0 || span.begin > prompt.token_types.size() ||
                span.count > prompt.token_types.size() - span.begin) {
                throw std::invalid_argument("vision control token span exceeds prompt");
            }
            if (span.begin < next_span_begin) {
                throw std::invalid_argument("vision control token spans are not ordered");
            }
            const auto expected = static_cast<std::uint8_t>(item.modality);
            if (!std::all_of(prompt.token_types.begin() + static_cast<std::ptrdiff_t>(span.begin),
                             prompt.token_types.begin() +
                                 static_cast<std::ptrdiff_t>(span.begin + span.count),
                             [expected](std::uint8_t value) { return value == expected; })) {
                throw std::invalid_argument("vision control token span modality mismatch");
            }
            for (std::size_t i = 0; i < span.count; ++i) {
                control.scatter_indices.push_back(checked_i32(span.begin + i, "scatter index"));
            }
            item_tokens += span.count;
            next_span_begin = span.begin + span.count;
        }
        if (item_tokens != control.merged_count ||
            control.scatter_indices.size() != item_tokens) {
            throw std::invalid_argument("vision control token spans do not cover merged patches");
        }

        token_cursor += item_tokens;
        out.items.push_back(std::move(control));
        patch_cursor += item_patches;
    }

    if (patch_cursor != static_cast<std::size_t>(prompt.prepare.raw_patches) ||
        token_cursor != static_cast<std::size_t>(prompt.prepare.vision_tokens) ||
        out.items.size() != prompt.vision_items.size()) {
        throw std::invalid_argument("vision control metadata does not cover prepared prompt");
    }
    return out;
}

} // namespace sinfer::family
