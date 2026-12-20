#include "family/impl/frontend/processor.h"
#include "family/impl/frontend/media_cache.h"
#include "family/impl/frontend/digest.h"
#include "family/impl/frontend/inkling_vision.h"
#include "media/decode/decode.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <limits>
#include <sstream>

namespace sinfer::family::frontend_internal {
media::decode::Image resize_processor_image(const media::decode::Image&, int, int, bool,
                                            const PreparationControl&);

media::decode::Image resize_muse_image(const media::decode::Image&, int, int, const PreparationControl&);

namespace {
using Image = media::decode::Image;
using Clock = std::chrono::steady_clock;

std::uint16_t bf16(float v) {
    auto b = std::bit_cast<std::uint32_t>(v);
    return (b + 0x7fffU + ((b >> 16) & 1U)) >> 16;
}

std::string role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return "developer";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("unknown chat role");
}

std::pair<int, int> image_size(const Image& image, const GemmaProcessorOptions& g, int tokens, int pool = 1) {
    if (g.muse_glimmer) {
        const int side = g.patch * g.merge * pool;
        double nh = double(image.height) / side, nw = double(image.width) / side;
        const double ratio = double(image.height) / image.width;
        if (nh * nw > tokens) { nh = std::sqrt(tokens * ratio); nw = nh / ratio; }
        int best_h = 1, best_w = 1, best_tokens = 0;
        double best_error = std::numeric_limits<double>::infinity();
        for (int h : {std::max(1,int(std::floor(nh))), std::max(1,int(std::ceil(nh)))}) {
            for (int w : {std::max(1,int(std::floor(nw))), std::max(1,int(std::ceil(nw)))}) {
                if (std::int64_t(h)*w > tokens) { continue; }
                const double error = std::abs(double(h)/w-ratio);
                if (error < best_error || (error == best_error && h*w > best_tokens)) {
                    best_h=h; best_w=w; best_error=error; best_tokens=h*w;
                }
            }
        }
        if (!best_tokens) { // Extremely narrow images still respect the image budget.
            if (ratio >= 1) { best_h=tokens; best_w=1; }
            else { best_h=1; best_w=tokens; }
        }
        return {best_h*side,best_w*side};
    }
    if (g.version == 3) { return {g.image_size, g.image_size}; }
    const int side = g.patch * g.merge;
    const double factor =
        std::sqrt(double(tokens) * side * side / (double(image.height) * image.width));
    int h = int(std::floor(factor * image.height / side)) * side;
    int w = int(std::floor(factor * image.width / side)) * side;
    if (!h) {
        h = side;
        w = std::min(image.width / image.height, tokens) * side;
    }
    if (!w) {
        w = side;
        h = std::min(image.height / image.width, tokens) * side;
    }
    return {h, w};
}

std::vector<Image> crops(const Image& image, const GemmaProcessorOptions& g) {
    std::vector<Image> result;
    const bool wide   = image.width >= image.height;
    const int longer  = wide ? image.width : image.height,
              shorter = wide ? image.height : image.width;
    if (!g.pan_and_scan || double(longer) / shorter < g.crop_ratio) { return result; }
    const int count =
        std::min(g.max_crops, std::max(2, std::min(int(std::floor(double(longer) / shorter + .5)),
                                                   longer / g.min_crop_size)));
    const int extent = (longer + count - 1) / count;
    if (std::min(extent, shorter) < g.min_crop_size) { return result; }
    for (int i = 0; i < count; ++i) {
        const int top = wide ? 0 : i * extent, left = wide ? i * extent : 0;
        Image crop;
        crop.height = std::min(wide ? image.height : extent, image.height - top);
        crop.width  = std::min(wide ? extent : image.width, image.width - left);
        crop.rgb.resize(std::size_t(crop.height) * crop.width * 3);
        for (int y = 0; y < crop.height; ++y) {
            std::copy_n(image.rgb.data() + (std::size_t(top + y) * image.width + left) * 3,
                        crop.width * 3, crop.rgb.data() + std::size_t(y) * crop.width * 3);
        }
        result.push_back(std::move(crop));
    }
    return result;
}
/// Muse-Glimmer: each media part's one placeholder in the rendered chat, in order, becomes its expansion (the
/// image's or frame pair's tokens), the prefix cache's rewrite checkpoint kept on the same text -- processor.cpp's
/// `expand_placeholders` over Muse's tokens. The template escapes special-token text in content (1.5) or would
/// let it through as text (1.0); either way a placeholder left over binds no media and is refused.
RenderedChat expand_muse_media(RenderedChat rendered,
                               const std::vector<std::pair<std::string, std::string>>& expansions,
                               std::string_view image_token, std::string_view video_token) {
    std::size_t search = 0;
    for (const auto& [needle, replacement] : expansions) {
        const std::size_t position = rendered.text.find(needle, search);
        const std::string_view other = needle == image_token ? video_token : image_token;
        const std::size_t other_position = rendered.text.find(other, search);
        if (position == std::string::npos || (other_position != std::string::npos && other_position < position)) {
            throw std::invalid_argument("chat media order does not match rendered placeholders");
        }
        if (rendered.rewrite_checkpoint) {
            const std::size_t boundary = rendered.rewrite_checkpoint->offset;
            const std::size_t end      = position + needle.size();
            if (position < boundary && boundary < end) {
                if (rendered.rewrite_checkpoint->require_exact_tokens) {
                    throw std::logic_error("rewrite checkpoint intersects a media placeholder");
                }
                rendered.rewrite_checkpoint->offset = position;
            }
            if (end <= boundary) {
                rendered.rewrite_checkpoint->offset = boundary - needle.size() + replacement.size();
            }
        }
        rendered.text.replace(position, needle.size(), replacement);
        search = position + replacement.size();
    }
    if (rendered.text.find(image_token, search) != std::string::npos ||
        rendered.text.find(video_token, search) != std::string::npos) {
        throw std::invalid_argument("rendered chat has unbound vision placeholders");
    }
    return rendered;
}

} // namespace

ProcessedInput process_gemma_vl(const Tokenizer& tokenizer, const ProcessorOptions& options,
                                MediaPreprocessCache& cache, std::vector<ChatMessage> messages,
                                ChatRenderOptions render_options,
                                const PreparationControl& control) {
    auto permit      = cache.acquire_request(control);
    const auto start = Clock::now();
    const auto& g    = options.gemma;
    ProcessedInput out;
    auto& stats = out.stats;
    MediaCacheRequestStats cache_stats;
    auto structured = nlohmann::ordered_json::array();
    // Muse-Glimmer: the template is handed each media part as a part and writes its one placeholder, which
    // `expand_muse_media` replaces after rendering, as the release's processors do. 1.5's template escapes
    // special-token text in content, so tokens spliced into it would not survive the render.
    std::vector<std::pair<std::string, std::string>> muse_expansions;
    for (auto& message : messages) {
        std::string content;
        auto parts = nlohmann::ordered_json::array();
        for (auto& part : message.parts) {
            check_preparation_control(control);
            if (part.kind == ChatPartKind::Text) {
                content += part.text;
                continue;
            }
            const bool video = part.kind == ChatPartKind::Video;
            const std::size_t media_begin = content.size();
            if (part.media.bytes.size() > options.max_encoded_media_bytes - stats.media_bytes) {
                throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                                     "request media bytes exceed processor budget");
            }
            stats.media_bytes += part.media.bytes.size();
            ++stats.media_items;
            const media::decode::Policy policy{
                .max_bytes                  = options.max_encoded_media_bytes,
                .max_decoded_pixels         = options.max_decoded_pixels,
                .max_decoded_video_pixels   = options.max_decoded_video_pixels,
                .max_video_source_frames    = options.max_video_source_frames,
                .max_video_duration_seconds = options.max_video_duration_seconds,
                .checkpoint                 = [&] { check_preparation_control(control); }};
            std::vector<Image> frames;
            std::vector<double> times;
            if (video && g.muse_glimmer && g.temporal_patch != 2) {
                throw std::invalid_argument("rebuild the Muse GGUF conversion cache to enable temporal video input");
            }
            if (video) {
                auto decoded =
                    media::decode::decode_video(part.media.bytes, policy, options.video_fps,
                                                options.video_min_frames, options.video_max_frames, g.muse_glimmer);
                for (int i : decoded.indices) { times.push_back(i / decoded.fps); }
                frames = std::move(decoded.frames);
            } else if (g.muse_glimmer) {
                // As vLLM's server loads a chat image before Muse's processor sees it: Pillow's pixels, EXIF
                // orientation applied, transparency pasted onto white (multimodal/image.py rgba_to_rgb).
                auto decoded = inkling::decode_image(part.media.bytes, policy, inkling::DecodePath::Served);
                frames.push_back(Image{decoded.width, decoded.height, std::move(decoded.rgb)});
            } else {
                frames.push_back(media::decode::decode_image(part.media.bytes, policy));
            }
            const auto source_digest = sha256(part.media.bytes);
            if (video && g.muse_glimmer) { content += "<|vid_start|>"; }
            const std::size_t step = video && g.muse_glimmer ? 2 : 1;
            for (std::size_t frame = 0; frame < frames.size(); frame += step) {
                if (video) {
                    std::ostringstream timestamp;
                    if (g.muse_glimmer) {
                        if (frame) { content += "<|vid_frame_separator|>"; }
                        timestamp << "Time: " << std::fixed << std::setprecision(1) << times[frame] << "s";
                    } else timestamp << std::setfill('0') << std::setw(2) << int(times[frame] / 60) << ":"
                              << std::setw(2) << int(times[frame]) % 60 << " ";
                    content += timestamp.str();
                }
                const bool video_marker = video && (g.version == 4 || g.muse_glimmer);
                const int budget        = video_marker ? g.video_tokens : g.image_tokens;
                const auto append       = [&](const Image& source, std::size_t crop) {
                    const int pool = video && g.muse_glimmer ? g.video_pool : 1;
                    const auto [height, width] = image_size(source, g, budget, pool);
                    const auto patches = std::uint64_t(height / g.patch) * (width / g.patch);
                    const auto tokens  = patches / (g.merge * g.merge * pool * pool);
                    if (!patches || tokens > std::uint64_t(budget) ||
                        std::uint64_t(height) * width > options.max_decoded_pixels ||
                        (g.version == 4 && (height / g.patch > g.position_embeddings ||
                                            width / g.patch > g.position_embeddings)) ||
                        patches > options.max_raw_patches - stats.raw_patches ||
                        tokens > options.max_vision_tokens - stats.vision_tokens) {
                        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                                                   "Gemma images exceed processor budget");
                    }
                    std::vector<std::uint8_t> identity(source_digest.begin(), source_digest.end());
                    const auto suffix = std::to_string(frame) + ":" + std::to_string(crop) + ":" +
                                        std::to_string(height) + ":" + std::to_string(width);
                    identity.insert(identity.end(), suffix.begin(), suffix.end());
                    const auto digest   = sha256(identity);
                    const auto modality = video_marker ? Modality::Video : Modality::Image;
                    const MediaCacheKey key{.digest = digest, .modality = modality};
                    auto media = cache.get_or_prepare(
                        key, control,
                        [&] {
                            const auto image = g.muse_glimmer ? resize_muse_image(source,height,width,control) :
                                resize_processor_image(source,height,width,g.resample == 2,control);
                            const auto next = video && g.muse_glimmer ?
                                resize_muse_image(frames[std::min(frame+1, frames.size()-1)],height,width,control) : Image{};
                            auto payload = cache.allocate_payload(patches * 3 * g.patch * g.patch * g.temporal_patch, control);
                            std::size_t cursor = 0;
                            for (int by = 0; by < height / (g.patch * g.merge); ++by) {
                                check_preparation_control(control);
                                for (int bx = 0; bx < width / (g.patch * g.merge); ++bx)
                                    for (int iy = 0; iy < g.merge; ++iy)
                                        for (int ix = 0; ix < g.merge; ++ix) {
                                            const auto emit = [&](int y, int x, int c, int t = 0) {
                                                const auto offset =
                                                    (std::size_t((by * g.merge + iy) * g.patch +
                                                                       y) *
                                                         width +
                                                     (bx * g.merge + ix) * g.patch + x) *
                                                        3 +
                                                    c;
                                                float value = ((t && video && g.muse_glimmer) ? next : image).rgb[offset] * (1.0F / 255.0F);
                                                if (!g.encoder_free) {
                                                    value = 2.0F * (value - 0.5F);
                                                }
                                                payload->patches[cursor++] = bf16(value);
                                            };
                                            if (g.version == 3 || g.muse_glimmer) {
                                                for (int t = 0; t < g.temporal_patch; ++t)
                                                    for (int c = 0; c < 3; ++c)
                                                        for (int y = 0; y < g.patch; ++y)
                                                            for (int x = 0; x < g.patch; ++x) {
                                                                emit(y, x, c, t);
                                                            }
                                            } else {
                                                for (int y = 0; y < g.patch; ++y)
                                                    for (int x = 0; x < g.patch; ++x)
                                                        for (int c = 0; c < 3; ++c) {
                                                            emit(y, x, c);
                                                        }
                                            }
                                        }
                            }
                            VisionItem item;
                            item.modality       = modality;
                            item.grid           = {1, height / g.patch, width / g.patch};
                            item.content_digest = digest;
                            item.patch_count    = patches;
                            if (video_marker) { item.timestamps = {times[frame]}; }
                            return PreparedMedia{std::move(item), std::move(payload)};
                        },
                        cache_stats);
                    media.item.patch_begin = stats.raw_patches;
                    stats.raw_patches += patches;
                    stats.vision_tokens += tokens;
                    stats.attention_pairs += patches * patches;
                    stats.patch_bytes += patches * 3 * g.patch * g.patch * 2 * g.temporal_patch;
                    out.vision_items.push_back(std::move(media.item));
                    out.media_payloads.push_back(std::move(media.payload));
                    if (g.version == 3) { content += "\n\n"; }
                    if (!(video && g.muse_glimmer)) { content += g.boi_token; }
                    for (std::uint64_t i = 0; i < tokens; ++i) {
                        content += video_marker ? g.video_token : g.image_token;
                    }
                    if (!(video && g.muse_glimmer)) { content += g.eoi_token; }
                    if (g.version == 3) { content += "\n\n"; }
                };
                auto extras = g.version == 3 ? crops(frames[frame], g) : std::vector<Image>{};
                if (!extras.empty()) { content += "Here is the original image "; }
                append(frames[frame], 0);
                if (!extras.empty()) {
                    content += " and here are some crops to help you see better ";
                    for (std::size_t i = 0; i < extras.size(); ++i) {
                        if (i) { content += " "; }
                        append(extras[i], i + 1);
                    }
                }
                if (video && !g.muse_glimmer && frame + 1 < frames.size()) { content += " "; }
            }
            if (video && g.muse_glimmer) { content += "<|vid_end|>"; }
            std::vector<std::uint8_t>().swap(part.media.bytes);
            if (g.muse_glimmer) {
                if (media_begin) { parts.push_back({{"type", "text"}, {"text", content.substr(0, media_begin)}}); }
                parts.push_back({{"type", video ? "video" : "image"}});
                muse_expansions.emplace_back(video ? g.video_token : g.image_token, content.substr(media_begin));
                content.clear();
            }
        }
        if (!parts.empty() && !content.empty()) { parts.push_back({{"type", "text"}, {"text", content}}); }
        nlohmann::ordered_json item{{"role", role_name(message.role)}};
        if (parts.empty()) { item["content"] = content; } else { item["content"] = std::move(parts); }
        if (!message.reasoning_content.empty()) {
            item["reasoning_content"] = message.reasoning_content;
        }
        if (!message.tool_call_id.empty()) { item["tool_call_id"] = message.tool_call_id; }
        for (const auto& call : message.tool_calls) {
            item["tool_calls"].push_back(
                {{"id", call.id},
                 {"type", "function"},
                 {"function",
                  {{"name", call.name},
                   {"arguments", nlohmann::ordered_json::parse(call.arguments_json)}}}});
        }
        structured.push_back(std::move(item));
    }
    stats.media_preprocess_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    permit.reset();
    const auto tokenize_start = Clock::now();
    RenderedChat rendered{tokenizer.render_chat_template_json(
        structured.dump(), render_options.tool_jsons, render_options.add_generation_prompt,
        render_options.template_variables)};
    if (g.muse_glimmer) {
        rendered = expand_muse_media(std::move(rendered), muse_expansions, g.image_token, g.video_token);
    }
    out.input_ids = encode_rendered_chat(tokenizer, rendered, control.prefix_cache_scope).input_ids;
    out.token_types.resize(out.input_ids.size(), 0);
    std::size_t cursor = 0;
    for (auto& item : out.vision_items) {
        const int id = item.modality == Modality::Video ? g.video_token_id : options.image_token_id;
        while (cursor < out.input_ids.size() && out.input_ids[cursor] != id) { ++cursor; }
        const int pool = item.modality == Modality::Video && g.muse_glimmer ? g.video_pool : 1;
        const auto count = item.patch_count / (g.merge * g.merge * pool * pool);
        if (count > out.input_ids.size() - cursor) {
            throw std::invalid_argument("Gemma prompt is missing image tokens");
        }
        item.token_spans.push_back({cursor, count});
        for (std::size_t i = 0; i < count; ++i) {
            if (out.input_ids[cursor + i] != id) {
                throw std::invalid_argument("Gemma image tokens do not match the patch grid");
            }
            out.token_types[cursor + i] = static_cast<std::uint8_t>(item.modality);
        }
        cursor += count;
    }
    for (std::size_t i = 0; i < out.input_ids.size(); ++i) {
        if ((out.input_ids[i] == options.image_token_id || out.input_ids[i] == g.video_token_id) &&
            !out.token_types[i]) {
            throw std::invalid_argument("Gemma prompt contains an image/video token without media");
        }
    }
    out.positions.resize(3 * out.input_ids.size());
    for (int axis = 0; axis < 3; ++axis) {
        std::iota(out.positions.begin() + axis * out.input_ids.size(),
                  out.positions.begin() + (axis + 1) * out.input_ids.size(), 0);
    }
    stats.tokenize_seconds   = std::chrono::duration<double>(Clock::now() - tokenize_start).count();
    stats.prompt_tokens      = out.input_ids.size();
    stats.media_cache_hits   = cache_stats.hits;
    stats.media_cache_misses = cache_stats.misses;
    stats.media_singleflight_waits      = cache_stats.singleflight_waits;
    stats.built_patch_bytes             = cache_stats.built_patch_bytes;
    stats.reused_patch_bytes            = cache_stats.reused_patch_bytes;
    stats.media_preprocess_work_seconds = cache_stats.build_seconds;
    check_preparation_control(control);
    return out;
}
} // namespace sinfer::family::frontend_internal
