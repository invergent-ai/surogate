#include <api/family/frontend.h>

#include <api/family/frontend_resources.h>
#include <api/family/prepared_prompt.h>

#include "family/impl/frontend/chat_template.h"
#include "family/impl/frontend/digest.h"
#include "family/impl/frontend/inkling_render.h"
#include "family/impl/frontend/inkling_vision.h"
#include "family/impl/frontend/media_cache.h"
#include "family/impl/frontend/mistral_render.h"
#include "family/impl/frontend/pixtral_vision.h"
#include "family/impl/frontend/processor.h"
#include "family/impl/frontend/qwen4_render.h"
#include "family/impl/frontend/test_access.h"
#include "family/impl/frontend/thinking_loop.h"
#include "family/impl/frontend/tokenizer.h"
#include "family/impl/frontend/vision_item_bound.h"
#include "text/unicode.h"
#include "runtime/contract/constraint.h"
#include <mutex>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <cstdlib>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sinfer::family {
namespace {

using Json   = nlohmann::json;
using Clock  = std::chrono::steady_clock;
namespace fi = frontend_internal;

constexpr std::size_t kPatchFeatures = 1536;
constexpr double kRescaleFactor       = 1.0 / 255.0;
constexpr double kVideoFps             = 2.0;
constexpr int kVideoMinFrames          = 4;
constexpr int kVideoMaxFrames          = 768;

constexpr std::array<std::pair<std::string_view, TokenId>, 4> kVisionSpecialTokens = {{
    {"<|vision_start|>", 248053},
    {"<|vision_end|>", 248054},
    {"<|image_pad|>", 248056},
    {"<|video_pad|>", 248057},
}};

constexpr std::array<std::pair<std::string_view, TokenId>, 7> kConfigOnlyTokens = {{
    {"<|audio_start|>", 248070},
    {"<|audio_end|>", 248071},
    {"<tts_pad>", 248072},
    {"<tts_text_bos>", 248073},
    {"<tts_text_eod>", 248074},
    {"<tts_text_bos_single>", 248075},
    {"<|audio_pad|>", 248076},
}};

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

std::int64_t require_integer(const Json& object, std::string_view field,
                             std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an integer");
    }
    return object.at(key).get<std::int64_t>();
}

double require_number(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be a number");
    }
    return object.at(key).get<double>();
}

double number_or_default(const Json& object, std::string_view field, std::string_view resource,
                         double default_value) {
    const std::string key(field);
    return object.contains(key) ? require_number(object, field, resource) : default_value;
}

std::int64_t integer_or_default(const Json& object, std::string_view field,
                                std::string_view resource, std::int64_t default_value) {
    const std::string key(field);
    return object.contains(key) ? require_integer(object, field, resource) : default_value;
}

const Json& require_object(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_object()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an object");
    }
    return object.at(key);
}

std::uint64_t positive_u64(std::int64_t value, std::string_view field) {
    if (value <= 0) { throw std::invalid_argument(std::string(field) + " must be positive"); }
    return static_cast<std::uint64_t>(value);
}

void validate_pixel_pipeline(const Json& config, std::string_view resource) {
    if (require_integer(config, "patch_size", resource) != 16 ||
        require_integer(config, "temporal_patch_size", resource) != 2 ||
        require_integer(config, "merge_size", resource) != 2) {
        throw std::invalid_argument(std::string(resource) +
                                    " does not match the compiled Vision patch geometry");
    }
    const auto require_half_triplet = [&](std::string_view field) {
        const std::string key(field);
        if (!config.contains(key) || !config.at(key).is_array() || config.at(key).size() != 3) {
            throw std::invalid_argument(std::string(resource) + "." + key +
                                        " must contain three values");
        }
        for (const Json& value : config.at(key)) {
            if (!value.is_number() || value.get<double>() != 0.5) {
                throw std::invalid_argument(std::string(resource) + "." + key +
                                            " does not match the compiled normalization");
            }
        }
    };
    require_half_triplet("image_mean");
    require_half_triplet("image_std");
    if (number_or_default(config, "rescale_factor", resource, kRescaleFactor) != kRescaleFactor) {
        throw std::invalid_argument(std::string(resource) +
                                    ".rescale_factor does not match the compiled normalization");
    }
}

fi::ProcessorOptions processor_options(const FrontendResources& resources, std::uint32_t image_tokens = 0) {
    // A text-only artifact publishes neither preprocessor config -- Qwen3-0.6B
    // ships no image or video preprocessor at all -- and the engine refuses to
    // load an artifact carrying an object no binder consumes, so the target
    // cannot fabricate them either. The processor then keeps its defaults and is
    // never asked for a pixel: such a target refuses `--vision` at load.
    if (resources.preprocessor_config_json.empty() &&
        resources.video_preprocessor_config_json.empty()) {
        return fi::ProcessorOptions{};
    }
    Json image =
        parse_resource_json(resources.preprocessor_config_json, "preprocessor_config.json");
    if (image_tokens) {
        if (image.value("gemma_version", 0) != 4 || image.value("muse_glimmer", false) ||
            (image_tokens != 280 && image_tokens != 560 && image_tokens != 1120)) {
            throw std::invalid_argument("Gemma image token override requires Gemma 4 and 280, 560 or 1120 tokens");
        }
        image["max_soft_tokens"] = image_tokens;
    }
    if (image.value("gemma_version", 0) || image.value("muse_glimmer", false)) {
        fi::ProcessorOptions options;
        auto& g = options.gemma;
        g.version = image.at("gemma_version").get<int>();
        g.muse_glimmer = image.value("muse_glimmer", false);
        g.temporal_patch = image.value("temporal_patch_size", 1);
        if (g.temporal_patch != 1 && (!g.muse_glimmer || g.temporal_patch != 2)) {
            throw std::invalid_argument("unsupported temporal patch size");
        }
        if (g.muse_glimmer) {
            // 1.0's conversion states none of these; 1.5's carries its processor's own values.
            g.video_tokens = image.value("max_video_frame_tokens", 144);
            g.video_pool = image.value("video_pool", 1);
            options.video_fps = image.value("video_fps", 2.0);
            options.video_min_frames = 1;
            options.video_max_frames = image.value("max_video_frames", 96);
            if (g.video_pool < 1 || g.video_pool > 2 || !(options.video_fps > 0) || options.video_max_frames < 2 ||
                options.video_max_frames > 1200) {
                throw std::invalid_argument("unsupported Muse-Glimmer video processor configuration");
            }
        }
        g.encoder_free = image.value("encoder_free", 0) != 0;
        options.image_token_id = image.at("image_token_id").get<int>();
        g.video_token_id = image.at("video_token_id").get<int>();
        g.patch = image.at("patch_size").get<int>();
        g.merge = image.at("spatial_merge_size").get<int>();
        g.position_embeddings = image.at("position_embeddings").get<int>();
        g.image_tokens = image.value("max_soft_tokens", image.value("image_seq_length", 280));
        g.image_token = image.at("image_token").get<std::string>();
        g.video_token = image.at("video_token").get<std::string>();
        g.boi_token = image.at("boi_token").get<std::string>();
        g.eoi_token = image.at("eoi_token").get<std::string>();
        g.resample = image.value("resample", g.version == 3 ? 2 : 3);
        g.pan_and_scan = image.value("do_pan_and_scan", false);
        g.min_crop_size = image.value("pan_and_scan_min_crop_size", 256);
        g.max_crops = image.value("pan_and_scan_max_num_crops", 4);
        g.crop_ratio = image.value("pan_and_scan_min_ratio_to_activate", 1.2);
        if (g.patch <= 0 || g.patch > 64 || g.merge <= 0 || g.merge > 8) {
            throw std::invalid_argument("invalid Gemma patch or pooling size");
        }
        if (g.version == 3) {
            const auto& size = image.at("size");
            g.image_size = size.at("height").get<int>();
            if (size.at("width").get<int>() != g.image_size ||
                g.image_size % (g.patch * g.merge) ||
                g.image_size / (g.patch * g.merge) * (g.image_size / (g.patch * g.merge)) != g.image_tokens) {
                throw std::invalid_argument("Gemma 3 processor image and pooling sizes disagree");
            }
        } else if (!resources.video_preprocessor_config_json.empty()) {
            const auto video = parse_resource_json(resources.video_preprocessor_config_json,"video_preprocessor_config.json");
            g.video_tokens = video.value("max_soft_tokens",70);
            options.video_min_frames = options.video_max_frames = video.value("num_frames",32);
        }
        if ((!g.muse_glimmer && g.version != 3 && g.version != 4) || g.patch <= 0 || g.patch > 64 ||
            g.merge <= 0 || g.merge > 8 || g.position_embeddings <= 0 ||
            g.image_tokens <= 0 || g.image_tokens > (g.muse_glimmer ? 4096 : 1120) || g.video_tokens <= 0 || g.video_tokens > 1120 ||
            g.resample < (g.muse_glimmer ? 1 : 2) || g.resample > 3 || g.min_crop_size <= 0 || g.max_crops < 2 || g.max_crops > 64 ||
            !std::isfinite(g.crop_ratio) || g.crop_ratio < 1 || g.image_size <= 0 || g.image_size > 4096 ||
            !image.value("do_rescale",true) || !image.value("do_resize",true)) {
            throw std::invalid_argument("unsupported Gemma image processor configuration");
        }
        return options;
    }
    if (image.value("image_processor_type", "").starts_with("Lfm2Vl")) {
        fi::ProcessorOptions options;
        options.lfm2_vl = true;
        options.image_token_id = image.at("image_token_id").get<int>();
        options.lfm_min_tokens = image.value("min_image_tokens", 64);
        options.lfm_max_tokens = image.value("max_image_tokens", 256);
        options.lfm_min_tiles = image.value("min_tiles", 2);
        options.lfm_max_tiles = image.value("max_tiles", 10);
        options.lfm_tile_size = image.value("tile_size", 512);
        options.lfm_resample = image.value("resample", 3);
        options.lfm_pixels_tolerance = image.value("max_pixels_tolerance", 2.0);
        options.lfm_thumbnail = image.value("use_thumbnail", true);
        options.lfm_splitting = image.value("do_image_splitting", true);
        options.lfm_special_tokens = image.value("use_image_special_tokens", true);
        if (options.image_token_id < 0 || options.lfm_min_tokens <= 0 ||
            options.lfm_max_tokens < options.lfm_min_tokens || options.lfm_max_tokens > 32768 ||
            options.lfm_min_tiles <= 0 || options.lfm_max_tiles < options.lfm_min_tiles ||
            options.lfm_max_tiles > 64 || options.lfm_tile_size <= 0 ||
            options.lfm_tile_size > 4096 || options.lfm_tile_size % 32 ||
            !std::isfinite(options.lfm_pixels_tolerance) || options.lfm_pixels_tolerance <= 0 ||
            (options.lfm_resample != 2 && options.lfm_resample != 3) ||
            image.value("encoder_patch_size", 16) != 16 || image.value("downsample_factor", 2) != 2 ||
            !image.value("do_normalize", true) || !image.value("do_rescale", true) ||
            std::abs(image.value("rescale_factor", 1.0 / 255.0) - 1.0 / 255.0) > 1.0e-12 ||
            image.value("image_mean", std::vector<double>{0.5, 0.5, 0.5}) != std::vector<double>{0.5, 0.5, 0.5} ||
            image.value("image_std", std::vector<double>{0.5, 0.5, 0.5}) != std::vector<double>{0.5, 0.5, 0.5}) {
            throw std::invalid_argument("unsupported LFM2-VL image processor configuration");
        }
        return options;
    }
    const Json video = parse_resource_json(resources.video_preprocessor_config_json,
                                           "video_preprocessor_config.json");
    validate_pixel_pipeline(image, "preprocessor_config.json");
    validate_pixel_pipeline(video, "video_preprocessor_config.json");

    const Json& image_size = require_object(image, "size", "preprocessor_config.json");
    const Json& video_size = require_object(video, "size", "video_preprocessor_config.json");

    fi::ProcessorOptions options;
    options.image_min_pixels =
        positive_u64(require_integer(image_size, "shortest_edge", "preprocessor_config.json.size"),
                     "image shortest_edge");
    options.image_max_pixels =
        positive_u64(require_integer(image_size, "longest_edge", "preprocessor_config.json.size"),
                     "image longest_edge");
    options.video_min_pixels = positive_u64(
        require_integer(video_size, "shortest_edge", "video_preprocessor_config.json.size"),
        "video shortest_edge");
    options.video_max_pixels = positive_u64(
        require_integer(video_size, "longest_edge", "video_preprocessor_config.json.size"),
        "video longest_edge");
    options.video_fps =
        number_or_default(video, "fps", "video_preprocessor_config.json", kVideoFps);
    options.video_min_frames = static_cast<int>(
        integer_or_default(video, "min_frames", "video_preprocessor_config.json", kVideoMinFrames));
    options.video_max_frames = static_cast<int>(
        integer_or_default(video, "max_frames", "video_preprocessor_config.json", kVideoMaxFrames));
    if (options.video_fps != kVideoFps || options.video_min_frames != kVideoMinFrames ||
        options.video_max_frames != kVideoMaxFrames) {
        throw std::invalid_argument(
            "video_preprocessor_config.json does not match registered sampling defaults");
    }

    return options;
}

/// The chat template a tokenizer_config.json states, in each form HF writes it,
/// or nullopt when it states none.
///
/// Three forms exist. A plain string is the common one. A list of
/// `{name, template}` objects is the multi-template form, which HF reads into a
/// dict and serves from the entry named "default" -- it raises without that
/// entry, whatever the list holds, so a list without one is refused here rather
/// than guessed at. And the key may be absent: Gemma 3 ships a real
/// chat_template.jinja and omits it, the newer convention.
///
/// Anything else -- null, a number, an object, a malformed list -- is refused.
/// Reading those as "states nothing" is what made this check fail open: the
/// artifact's template would then be served with no cross-check at all, which
/// is the failure the check exists to prevent.
std::optional<std::string> stated_chat_template(const Json& tokenizer_config) {
    if (!tokenizer_config.contains("chat_template")) { return std::nullopt; }
    const Json& stated = tokenizer_config.at("chat_template");
    if (stated.is_string()) { return stated.get<std::string>(); }
    if (!stated.is_array()) {
        throw std::invalid_argument(
            "tokenizer_config.json.chat_template must be a string or a list of {name, template} "
            "objects");
    }
    std::string names;
    for (const Json& entry : stated) {
        if (!entry.is_object() || !entry.contains("name") || !entry.at("name").is_string() ||
            !entry.contains("template") || !entry.at("template").is_string()) {
            throw std::invalid_argument("tokenizer_config.json.chat_template list holds an entry "
                                        "that is not a {name, template} object of strings");
        }
        const std::string& name = entry.at("name").get_ref<const std::string&>();
        if (name == "default") { return entry.at("template").get<std::string>(); }
        if (!names.empty()) { names += ", "; }
        names += name;
    }
    throw std::invalid_argument(
        "tokenizer_config.json.chat_template is a list with no \"default\" entry (" + names +
        "); the checkpoint does not say which template it serves");
}

/// Gemma 4's pair from the channel tokens its tokenizer config names, for a checkpoint that
/// states no `response_template` -- every quantised Gemma 4 export so far drops it, keeping
/// `soc_token` and `eoc_token` (start and end of channel). The thought is the channel named
/// `thought`, which is how the published `response_template` spells the opener.
bool channel_token_syntax(const Json& config, fi::ReasoningSyntax& syntax) {
    const auto token = [&](const char* key) -> std::string {
        if (!config.contains(key)) { return {}; }
        const Json& value = config.at(key);
        if (value.is_string()) { return value.get<std::string>(); }
        if (value.is_object() && value.contains("content") && value.at("content").is_string()) {
            return value.at("content").get<std::string>();
        }
        return {};
    };
    const std::string start = token("soc_token");
    const std::string end   = token("eoc_token");
    if (start.empty() || end.empty()) { return false; }
    syntax.open        = start + "thought\n";
    syntax.close       = end;
    syntax.model_opens = true;
    return true;
}

/// The special tokens a stated pair is spelled with; see `ReasoningSyntax::marker_tokens`.
/// A pair the model opens itself contributes both markers. A pair the prompt opens contributes
/// its closer only: the `<think>` default of every family served before Gemma 4 spells it with an
/// ordinary added token, which decodes as it always did (so nothing changes for them), while
/// Qwen4's vocabulary makes `</think>` a special token, which an answer decoded with special
/// tokens skipped would lose -- and with it the end of the thought.
std::vector<int> special_marker_tokens(const fi::Tokenizer& tokenizer,
                                       const fi::ReasoningSyntax& syntax) {
    std::vector<int> out;
    if (syntax.muse_glimmer) { return out; }
    const std::string none;
    for (const std::string* marker : {syntax.model_opens ? &syntax.open : &none, &syntax.close}) {
        if (marker->empty()) { continue; }
        std::vector<int> ids;
        try {
            ids = tokenizer.encode(*marker, {.parse_added_tokens = true, .add_bos = false});
        } catch (const std::invalid_argument&) {
            // A vocabulary that cannot spell the marker has no special token in it to keep;
            // the marker then decodes as it did before, and serving does not stop over it.
            continue;
        }
        for (const int id : ids) {
            if (tokenizer.is_special_token(id) && std::find(out.begin(), out.end(), id) == out.end()) {
                out.push_back(id);
            }
        }
    }
    return out;
}

/// Whether the vocabulary spells Gemma 4's tool-call markers, each as one special token: a call is
/// `<|tool_call>call:NAME{key:<|"|>text<|"|>}<tool_call|>`, which the default Qwen parser never
/// finds. (A request with tools decodes special tokens, so the markers reach the parser.)
bool spells_gemma4_tool_calls(const fi::Tokenizer& tokenizer) {
    for (const std::string marker : {"<|tool_call>", "<tool_call|>", "<|\"|>"}) {
        std::vector<int> ids;
        try {
            ids = tokenizer.encode(marker, {.parse_added_tokens = true, .add_bos = false});
        } catch (const std::invalid_argument&) { return false; }
        if (ids.size() != 1 || !tokenizer.is_special_token(ids.front())) { return false; }
    }
    return true;
}

/// Whether `<tool_call>` and `</tool_call>` are each one token, as in the Qwen3.5 / Qwen3.6 vocabulary.
bool spells_qwen3_coder_tool_calls(const fi::Tokenizer& tokenizer) {
    for (const std::string marker : {"<tool_call>", "</tool_call>"}) {
        std::vector<int> ids;
        try {
            ids = tokenizer.encode(marker, {.parse_added_tokens = true, .add_bos = false});
        } catch (const std::invalid_argument&) { return false; }
        if (ids.size() != 1) { return false; }
    }
    return true;
}

/// Inkling-2's framing tokens, when the vocabulary spells each of them as one special token. Such a checkpoint ships no
/// chat template: vLLM renders its prompt token by token from the request (vllm/renderers/inkling_encoding.py), and
/// so does this frontend (inkling_render.h).
std::optional<fi::inkling::SpecialTokens> inkling_tokens(const fi::Tokenizer& tokenizer) {
    for (const std::string_view marker : {"<|message_model|>", "<|content_thinking|>", "<|content_invoke_tool_json|>",
                                          "<|end_message|>", "<|content_model_end_sampling|>"}) {
        const std::optional<int> id = tokenizer.token_id(marker);
        if (!id || !tokenizer.is_special_token(*id)) { return std::nullopt; }
    }
    try {
        return fi::inkling::SpecialTokens::resolve(
            [&](std::string_view spelling) { return tokenizer.token_id(spelling); });
    } catch (const std::invalid_argument&) { return std::nullopt; }
}

/// Mistral's (tekken v11+) control tokens, when the vocabulary spells each protocol marker as one special token. Such a
/// checkpoint (NemoChonk-Nano) ships no chat template: mistral_common writes the prompt token by token from the request,
/// and so does this frontend (mistral_render.h).
std::optional<fi::mistral::SpecialTokens> mistral_tokens(const fi::Tokenizer& tokenizer) {
    for (const std::string_view marker : fi::mistral::kProtocolMarkers) {
        const std::optional<int> id = tokenizer.token_id(marker);
        if (!id || !tokenizer.is_special_token(*id)) { return std::nullopt; }
    }
    try {
        return fi::mistral::SpecialTokens::resolve([&](std::string_view spelling) -> std::optional<int> {
            const std::optional<int> id = tokenizer.token_id(spelling);
            if (!id || !tokenizer.is_special_token(*id)) { return std::nullopt; }
            return id;
        });
    } catch (const std::invalid_argument&) { return std::nullopt; }
}

/// Qwen4's chat protocol: the release ships its encoder in Python (encoding_qwen4.py) and a Jinja template "for
/// compatibility only", whose first line says so; the protocol tokens are single special tokens.
bool qwen4_protocol(std::string_view chat_template_jinja, const fi::Tokenizer& tokenizer) {
    if (chat_template_jinja.substr(0, 512).find("Qwen4 Jinja chat template for compatibility only") ==
        std::string_view::npos) {
        return false;
    }
    for (const std::string_view marker : {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
                                          "</tool_call>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"}) {
        const std::optional<int> id = tokenizer.token_id(marker);
        if (!id || !tokenizer.is_special_token(*id)) { return false; }
    }
    return true;
}

/// A Qwen4 artifact (qwen4_protocol) is rendered natively (PromptCapabilities::qwen4_native_chat) unless
/// SUROGATE_SERVE_QWEN4_NATIVE_CHAT=0.
bool qwen4_native_protocol(std::string_view chat_template_jinja, const fi::Tokenizer& tokenizer) {
    if (const char* env = std::getenv("SUROGATE_SERVE_QWEN4_NATIVE_CHAT"); env != nullptr && std::string_view(env) == "0") {
        return false;
    }
    return qwen4_protocol(chat_template_jinja, tokenizer);
}

/// The reasoning markers a checkpoint states, or the `<think>` pair when it states none.
///
/// `response_template.fields.thinking` is how the published Gemma 4 files spell it, beside
/// the regexes their own parser uses; only the two markers are read here. A checkpoint that
/// states the pair is also saying the *model* writes them -- the template leaves the span for
/// the model to open -- which is what `model_opens` records.
fi::ReasoningSyntax reasoning_syntax(const FrontendResources& resources) {
    fi::ReasoningSyntax syntax;
    if (resources.tokenizer_config_json.empty()) { return syntax; }
    Json config;
    try {
        config = Json::parse(resources.tokenizer_config_json);
    } catch (const std::exception&) {
        // Malformed is reported by `validate_tokenizer_config`, whose message says what is
        // wrong with the file; repeating a worse one from here would only obscure it.
        return syntax;
    }
    if (!config.is_object()) { return syntax; }
    if (!config.contains("response_template")) {
        (void)channel_token_syntax(config, syntax);
        return syntax;
    }
    const Json& response = config.at("response_template");
    if (response.is_object() && response.value("type", "") == "muse_glimmer") {
        syntax.muse_glimmer = true;
        syntax.model_opens = true;
        syntax.open = " to=self<|message|>";
        syntax.close = "<|eom|>";
        return syntax;
    }
    if (!response.is_object() || !response.contains("fields")) { return syntax; }
    const Json& fields = response.at("fields");
    if (!fields.is_object() || !fields.contains("thinking")) { return syntax; }
    const Json& thinking = fields.at("thinking");
    if (!thinking.is_object() || !thinking.contains("open") || !thinking.contains("close")) {
        return syntax;
    }
    const Json& open  = thinking.at("open");
    const Json& close = thinking.at("close");
    if (!open.is_string() || !close.is_string()) { return syntax; }
    const std::string opened = open.get<std::string>();
    const std::string closed = close.get<std::string>();
    // Both, or neither: half a pair would open a span nothing closes.
    if (opened.empty() || closed.empty()) { return syntax; }
    syntax.open        = opened;
    syntax.close       = closed;
    syntax.model_opens = true;
    return syntax;
}

void validate_tokenizer_config(const FrontendResources& resources) {
    const Json tokenizer_config =
        parse_resource_json(resources.tokenizer_config_json, "tokenizer_config.json");
    // These defaults encode a byte-level checkpoint's contract: it adds no BOS and
    // no prefix space, and a checkpoint that omits the keys means "false". A
    // SentencePiece checkpoint omits them too and means the opposite -- TinyLlama
    // states its BOS in the tokenizer.json post-processor and states nothing here
    // -- so the absent keys cannot be read the same way for both. The scheme is
    // settled where it is described, in the tokenizer.json.
    const Json tokenizer_json = parse_resource_json(resources.tokenizer_json, "tokenizer.json");
    const bool sentencepiece =
        tokenizer_json.contains("model") && tokenizer_json.at("model").is_object() &&
        tokenizer_json.at("model").value("byte_fallback", false);
    // Absent means false, as the comment above says and as transformers' fast tokenizers
    // behave: a transformers-5 `TokenizersBackend` config carries add_prefix_space but no
    // add_bos_token key at all, and defaulting the missing key to true rejected an export
    // whose tokenizer does exactly what this check wants.
    //
    // Only `add_prefix_space` is refused. A byte-level checkpoint that asks for a BOS gets one:
    // the tokenizer reads `add_bos_token` and prepends it, exactly as it already does for the
    // SentencePiece checkpoints that state the same thing in their post-processor instead. LFM2
    // is byte-level BPE *and* prepends <|startoftext|>, which is a combination this check
    // refused although nothing about it goes unimplemented -- and refusing a checkpoint the
    // engine tokenizes correctly is the failure this check was meant to prevent, not cause.
    // Fast-tokenizer exports may write null to leave this option unset.
    const auto prefix_space = tokenizer_config.find("add_prefix_space");
    if (!sentencepiece && prefix_space != tokenizer_config.end() && !prefix_space->is_null() &&
        prefix_space->get<bool>()) {
        throw std::invalid_argument(
            "tokenizer_config.json asks for add_prefix_space, which this frontend's byte-level "
            "path does not apply");
    }
    // A pad token must be stated, and that is all that can be asked of it. Which one it
    // is says nothing about the text a checkpoint tokenizes -- the frontend resolves it
    // to an id and no path pads with it -- and exporters of the same checkpoint disagree:
    // unsloth's Qwen exports name <|vision_pad|> where the official repositories name
    // <|endoftext|>, and TinyLlama pads with </s>. What identifies a registered
    // checkpoint is its token domain and its special-token ids, which
    // `validate_registered_tokenizer` asserts directly.
    const auto pad = tokenizer_config.find("pad_token");
    if (pad == tokenizer_config.end() ||
        !(pad->is_string() || (pad->is_object() && pad->contains("content") &&
                              pad->at("content").is_string()))) {
        throw std::invalid_argument("tokenizer_config.json declares no pad token");
    }
    // The template must be present and must be the one that was loaded. Where a
    // checkpoint *states* it is the part that is not universal: Qwen and Llama
    // carry it inside tokenizer_config.json, while Gemma 3 ships a real
    // chat_template.jinja and omits the key entirely -- the newer HF convention.
    // Demanding the key of both would refuse a checkpoint for saying the same
    // thing in the newer of two places, so what is asserted is that the two
    // agree where both exist, and that the template exists at all.
    if (resources.chat_template_jinja.empty()) {
        throw std::invalid_argument("the artifact carries no frontend/chat_template.jinja");
    }
    const std::optional<std::string> stated = stated_chat_template(tokenizer_config);
    if (stated.has_value() && *stated != resources.chat_template_jinja) {
        throw std::invalid_argument(
            "tokenizer_config.json.chat_template does not match frontend/chat_template.jinja");
    }
}

fi::CompiledChatTemplate compile_chat_template(const FrontendResources& resources,
                                               const std::string& override_template) {
    if (!override_template.empty()) {
        // The artifact's template is cross-checked against its tokenizer_config;
        // an operator-supplied one cannot be, by definition. Compile it and let a
        // malformed template fail loudly here rather than mid-request.
        return fi::CompiledChatTemplate::resolve(override_template);
    }
    // A base model publishes none, and there is nothing to validate or compile: only the
    // chat-shaped endpoints read this, and they refuse such an artifact by name.
    if (resources.chat_template_jinja.empty()) { return fi::CompiledChatTemplate::resolve({}); }
    validate_tokenizer_config(resources);
    // The artifact's own template may reference eos_token; the recognised ones
    // write their markers themselves and ignore it.
    const Json tokenizer_config =
        parse_resource_json(resources.tokenizer_config_json, "tokenizer_config.json");
    std::string eos_token;
    if (tokenizer_config.contains("eos_token")) {
        const Json& eos = tokenizer_config.at("eos_token");
        if (eos.is_string()) {
            eos_token = eos.get<std::string>();
        } else if (eos.is_object() && eos.contains("content") && eos.at("content").is_string()) {
            eos_token = eos.at("content").get<std::string>();
        }
    }
    return fi::CompiledChatTemplate::resolve(resources.chat_template_jinja, eos_token);
}

[[noreturn]] void throw_processor_error(const fi::ProcessorError& error) {
    switch (error.kind()) {
    case fi::ProcessorErrorKind::BudgetExceeded:
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, error.what());
    }
    throw std::logic_error("unknown Qwen3.6 processor error kind");
}

void validate_registered_tokenizer(const fi::Tokenizer& tokenizer) {
    if (!tokenizer.has_exact_token_domain(kTokenDomain)) {
        throw std::invalid_argument(
            "artifact tokenizer does not expose the registered 248077-token domain");
    }
    for (const auto& [text, expected] : kVisionSpecialTokens) {
        const std::vector<int> encoded = tokenizer.encode(text);
        if (encoded.size() != 1 || encoded.front() != expected) {
            throw std::invalid_argument("artifact tokenizer does not match registered Vision token "
                                        "IDs");
        }
    }
    for (const auto& [text, expected] : kConfigOnlyTokens) {
        const std::vector<int> encoded = tokenizer.encode(text);
        if (encoded.size() != 1 || encoded.front() != expected ||
            !tokenizer.is_special_token(expected)) {
            throw std::invalid_argument(
                "artifact tokenizer does not merge official tokenizer_config.json tokens");
        }
    }
}

std::vector<fi::ChatMessage> convert_messages(std::vector<ChatMessage> messages) {
    std::vector<fi::ChatMessage> result;
    result.reserve(messages.size());
    for (ChatMessage& source : messages) {
        fi::ChatMessage target;
        target.role              = source.role;
        target.has_reasoning_content = source.has_reasoning_content || !source.reasoning_content.empty();
        target.reasoning_content = std::move(source.reasoning_content);
        target.tool_call_id      = std::move(source.tool_call_id);
        target.tool_calls.reserve(source.tool_calls.size());
        for (ToolCall& call : source.tool_calls) {
            target.tool_calls.push_back(
                fi::ToolCall{.id             = std::move(call.id),
                             .name           = std::move(call.name),
                             .arguments_json = std::move(call.arguments_json)});
        }
        target.parts.reserve(source.parts.size());
        for (MessagePart& part : source.parts) {
            if (part.kind == MessagePartKind::Text) {
                target.parts.push_back(fi::ChatPart::text_part(std::move(part.text)));
                continue;
            }
            if (part.media.bytes.empty()) {
                throw std::invalid_argument("frontend media input contains no owning bytes");
            }
            fi::MediaData media;
            media.source_name = std::move(part.media.source_name);
            media.media_type  = std::move(part.media.media_type);
            media.bytes       = std::move(part.media.bytes);
            target.parts.push_back(part.media.kind == MediaKind::Image
                                       ? fi::ChatPart::image(std::move(media))
                                       : fi::ChatPart::video(std::move(media)));
        }
        result.push_back(std::move(target));
    }
    return result;
}

/// The role names an artifact's own template expects. The hand-written templates
/// write their own markers and never see these.
std::string jinja_role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
    case ChatRole::Developer:
        return "system";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("chat template: unknown role");
}

/// vLLM's handling of a developer message for a template that has no developer role
/// (renders/hf.py `_convert_developer_to_system` + `_consolidate_system_messages`): the
/// message becomes a system message, and when that leaves a system message anywhere but first,
/// or more than one, they are merged into one at the front, their texts joined by a blank line.
/// Qwen's templates refuse a system message that is not first, so without this a request that
/// vLLM serves was refused.
void consolidate_system_messages(nlohmann::ordered_json& messages) {
    std::size_t systems = 0;
    bool late_system    = false;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (messages[i]["role"] != "system") { continue; }
        late_system = late_system || i > 0;
        ++systems;
    }
    if (!late_system && systems < 2) { return; }
    std::string merged;
    nlohmann::ordered_json result = nlohmann::ordered_json::array({nullptr});
    for (auto& message : messages) {
        if (message["role"] != "system") {
            result.push_back(std::move(message));
            continue;
        }
        const std::string& text = message["content"].get_ref<const std::string&>();
        if (text.empty()) { continue; }
        if (!merged.empty()) { merged += "\n\n"; }
        merged += text;
    }
    result[0] = {{"role", "system"}, {"content", std::move(merged)}};
    messages  = std::move(result);
}

fi::ChatRenderOptions render_options(const PromptOptions& options) {
    return fi::ChatRenderOptions{.add_generation_prompt = options.add_generation_prompt,
                                 .enable_thinking       = options.enable_thinking,
                                 .reasoning_effort      = options.reasoning_effort,
                                 .preserve_thinking     = options.preserve_thinking,
                                 .add_vision_id         = options.add_vision_id,
                                 .tool_jsons            = options.tool_jsons};
}

// Python's len() of the same text: every byte that does not continue a UTF-8 sequence starts a
// code point.
std::uint64_t utf8_code_points(std::string_view text) {
    return static_cast<std::uint64_t>(std::count_if(text.begin(), text.end(), [](char byte) {
        return (static_cast<unsigned char>(byte) & 0xC0U) != 0x80U;
    }));
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("prepared prompt must contain at least one token");
    }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("prepared prompt token count exceeds the target domain");
    }
    return static_cast<std::uint32_t>(count);
}

void assign_text_positions(PreparedPromptData& prompt) {
    const std::size_t count = prompt.token_ids.size();
    prompt.token_types.assign(count, 0);
    prompt.positions.resize(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t index = 0; index < count; ++index) {
            if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("prepared prompt position exceeds int32 range");
            }
            prompt.positions[axis * count + index] = static_cast<std::int32_t>(index);
        }
    }
    prompt.rope_delta = 0;
}

VisionItem convert_vision_item(fi::VisionItem item) {
    VisionItem result;
    result.modality =
        item.modality == fi::Modality::Image ? PromptModality::Image : PromptModality::Video;
    result.grid = VisionGrid{.temporal = item.grid.t, .height = item.grid.h, .width = item.grid.w};
    result.patch_begin    = item.patch_begin;
    result.patch_count    = item.patch_count;
    result.content_digest = item.content_digest;
    result.timestamps     = std::move(item.timestamps);
    result.token_spans.reserve(item.token_spans.size());
    for (const fi::TokenSpan span : item.token_spans) {
        result.token_spans.push_back(TokenSpan{.begin = span.begin, .count = span.count});
    }
    return result;
}

StopPolicy merge_stop_policy(const fi::Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    result.thinking_guard     = caller.thinking_guard;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                          std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)sinfer::text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : channel == OutputChannel::Tool ? 2 : 1;
}

void append_delta(PublishedOutput& output, OutputChannel channel, std::string text) {
    if (text.empty()) { return; }
    if (!output.empty() && output.back().channel == channel) {
        output.back().text += text;
    } else {
        output.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

// The longest valid-UTF-8 prefix of the pending bytes, and whether what stopped
// the scan is an invalid sequence (as opposed to a clean end or an incomplete
// tail a later token may finish).
//
// Invalid is an outcome, not an exception: with a byte-fallback vocabulary the
// model is free to compose any byte sequence, so a malformed one is a property
// of sampled output, not of the engine. It used to throw here -- and the worker
// loop treats any throw as fatal, so one degenerate generation (a violent
// adapter, an unlucky high-temperature run) took the whole engine down with it,
// every later request answering 503. The caller replaces the offending byte
// with U+FFFD and continues, which is also what terminalize already did for an
// incomplete trailing sequence.
struct Utf8Scan {
    std::size_t size = 0; ///< bytes safe to emit
    bool invalid     = false; ///< bytes[size] starts an invalid sequence
};

Utf8Scan valid_utf8_prefix(std::string_view bytes) {
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const auto lead         = static_cast<unsigned char>(bytes[offset]);
        std::size_t length      = 0;
        std::uint32_t codepoint = 0;
        std::uint32_t minimum   = 0;
        if (lead <= 0x7fU) {
            length    = 1;
            codepoint = lead;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length    = 2;
            codepoint = lead & 0x1fU;
            minimum   = 0x80U;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length    = 3;
            codepoint = lead & 0x0fU;
            minimum   = 0x800U;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length    = 4;
            codepoint = lead & 0x07U;
            minimum   = 0x10000U;
        } else {
            return {offset, true};
        }
        if (offset + length > bytes.size()) { return {offset, false}; }
        for (std::size_t index = 1; index < length; ++index) {
            const auto byte = static_cast<unsigned char>(bytes[offset + index]);
            if ((byte & 0xc0U) != 0x80U) { return {offset, true}; }
            codepoint = (codepoint << 6U) | (byte & 0x3fU);
        }
        if (codepoint < minimum || (codepoint >= 0xd800U && codepoint <= 0xdfffU) ||
            codepoint > 0x10ffffU) {
            return {offset, true};
        }
        offset += length;
    }
    return {offset, false};
}

std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker,
                                  bool allow_complete = false) {
    const std::size_t maximum = std::min(text.size(), marker.size());
    for (std::size_t size = maximum; size != 0; --size) {
        if (!allow_complete && size == marker.size()) { continue; }
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

struct DecoderState {
    /// The markers this stream is being read against, from the artifact.
    fi::ReasoningSyntax reasoning;
    std::optional<std::array<TokenId, 2>> reasoning_delimiters;
    bool muse_header = true;
    bool muse_tool = false;
    std::string utf8_pending;
    std::string think_marker_pending;
    std::array<std::string, 3> stop_pending;
    std::optional<std::uint32_t> matched_stop_index;
    bool in_reasoning              = false;
    bool has_closed_reasoning      = false;
    bool strip_content_leading     = false;
    bool terminal                  = false;
    std::uint64_t decoded_bytes    = 0;
    std::uint32_t reasoning_tokens = 0;
    /// OutputSession::thought_tokens: the tokens read inside a thought that did not complete its close marker.
    std::uint32_t thought_tokens   = 0;
};

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;
};

bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                         std::uint32_t declaration_order, const StopMatch& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) {
        return committed_tokens < current.committed_tokens;
    }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

std::size_t stop_hold_size(std::string_view text, OutputChannel channel, const StopPolicy& policy) {
    std::size_t hold = 0;
    for (const StopString& stop : policy.strings) {
        if (stop.channel != channel) { continue; }
        hold = std::max(hold, longest_suffix_prefix(text, stop.text));
    }
    return hold;
}

void feed_channel(DecoderState& state, OutputChannel channel, std::string_view text,
                  const StopPolicy& policy, PublishedOutput& emitted,
                  std::uint32_t committed_tokens, StopMatch* best_match) {
    if (text.empty()) { return; }
    std::string combined          = state.stop_pending[channel_index(channel)];
    const std::size_t old_pending = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - old_pending;

    if (best_match != nullptr) {
        for (std::size_t declaration = 0; declaration < policy.strings.size(); ++declaration) {
            const StopString& stop = policy.strings[declaration];
            if (stop.channel != channel) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const std::uint64_t byte_cut = combined_start + found;
            const auto order             = static_cast<std::uint32_t>(declaration);
            if (!stop_match_precedes(committed_tokens, byte_cut, order, *best_match)) { continue; }

            PublishedOutput candidate = emitted;
            append_delta(candidate, channel, combined.substr(0, found));
            if (stop.include_in_output) { append_delta(candidate, channel, stop.text); }
            *best_match = StopMatch{.found             = true,
                                    .committed_tokens  = committed_tokens,
                                    .byte_cut          = byte_cut,
                                    .declaration_order = order,
                                    .output            = std::move(candidate)};
        }
    }

    const std::size_t hold = stop_hold_size(combined, channel, policy);
    append_delta(emitted, channel, combined.substr(0, combined.size() - hold));
    state.stop_pending[channel_index(channel)] = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
}

void close_channel(DecoderState& state, OutputChannel channel, PublishedOutput& emitted) {
    std::string& pending = state.stop_pending[channel_index(channel)];
    append_delta(emitted, channel, std::move(pending));
    pending.clear();
}

void feed_content(DecoderState& state, std::string text, const StopPolicy& policy,
                  PublishedOutput& emitted, std::uint32_t committed_tokens, StopMatch* best_match) {
    if (state.strip_content_leading) {
        std::size_t begin = 0;
        while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
            ++begin;
        }
        text.erase(0, begin);
        if (!text.empty()) { state.strip_content_leading = false; }
    }
    feed_channel(state, OutputChannel::Content, text, policy, emitted, committed_tokens,
                 best_match);
}

void feed_muse_text(DecoderState& state, std::string_view text, const StopPolicy& policy,
                    PublishedOutput& emitted, std::uint32_t committed_tokens, StopMatch* best_match) {
    state.think_marker_pending.append(text);
    auto& pending = state.think_marker_pending;
    for (;;) {
        if (state.muse_header) {
            const auto end = pending.find("<|message|>");
            if (end == std::string::npos) { return; }
            const auto header = pending.substr(0,end);
            const auto recipient = header.find("to=");
            const auto name = recipient == std::string::npos ? std::string{} : header.substr(recipient+3);
            state.in_reasoning = name == "self";
            // 1.5's "commentary" is user-visible text before or between tool calls -- the content its template
            // renders back to that recipient -- so it is content, as "user" is, not a call to a tool of that name.
            state.muse_tool = !name.empty() && name != "self" && name != "user" && name != "commentary";
            state.muse_header = false;
            pending.erase(0,end+11);
        }
        std::size_t end = std::string::npos, marker_size = 0, hold = 0;
        for (const auto marker : {std::string_view{"<|eom|>"}, std::string_view{"<|eot|>"}, std::string_view{"<|start|>"}}) {
            const auto found = pending.find(marker);
            if (found < end) { end = found; marker_size = marker == "<|start|>" ? 0 : marker.size(); }
            hold = std::max(hold, longest_suffix_prefix(pending,marker,true));
        }
        const auto safe = end == std::string::npos ? pending.size()-hold : end;
        const auto channel = state.in_reasoning ? OutputChannel::Reasoning :
            state.muse_tool ? OutputChannel::Tool : OutputChannel::Content;
        feed_channel(state,channel,std::string_view(pending).substr(0,safe),policy,emitted,committed_tokens,best_match);
        pending.erase(0,safe);
        if (end == std::string::npos) { return; }
        close_channel(state,channel,emitted);
        pending.erase(0,marker_size);
        state.muse_header = true;
        state.in_reasoning = state.muse_tool = false;
    }
}

void feed_decoded_text(DecoderState& state, std::string_view text, const StopPolicy& policy,
                       PublishedOutput& emitted, std::uint32_t committed_tokens,
                       StopMatch* best_match) {
    if (state.reasoning_delimiters) {
        if (state.in_reasoning) {
            feed_channel(state, OutputChannel::Reasoning, text, policy, emitted, committed_tokens, best_match);
        } else {
            feed_content(state, std::string(text), policy, emitted, committed_tokens, best_match);
        }
        return;
    }
    if (state.reasoning.muse_glimmer) {
        feed_muse_text(state,text,policy,emitted,committed_tokens,best_match);
        return;
    }
    // Which marker ends the span the stream is in. A model that writes its own opener is
    // watched for one while in content; a model handed an open turn by its prompt is not, and
    // its opener never reaches the output, so for every family served before Gemma 4 this is
    // empty in content and the stream reaches `feed_content` exactly as it always did.
    const std::string_view marker =
        state.in_reasoning          ? std::string_view(state.reasoning.close)
        : state.reasoning.model_opens ? std::string_view(state.reasoning.open)
                                      : std::string_view{};
    if (marker.empty()) {
        feed_content(state, std::string(text), policy, emitted, committed_tokens, best_match);
        return;
    }

    state.think_marker_pending.append(text);
    const std::size_t at = state.think_marker_pending.find(marker);
    if (at != std::string::npos) {
        const std::string_view before =
            std::string_view(state.think_marker_pending).substr(0, at);
        if (state.in_reasoning) {
            feed_channel(state, OutputChannel::Reasoning, before, policy, emitted,
                         committed_tokens, best_match);
            close_channel(state, OutputChannel::Reasoning, emitted);
            state.strip_content_leading = true;
        } else {
            feed_content(state, std::string(before), policy, emitted, committed_tokens,
                         best_match);
        }
        std::string rest = state.think_marker_pending.substr(at + marker.size());
        state.think_marker_pending.clear();
        state.in_reasoning = !state.in_reasoning;
        // The remainder may hold the marker that ends the span just entered -- an empty
        // thought channel is `open` immediately followed by `close` -- so it is fed rather
        // than published.
        feed_decoded_text(state, rest, policy, emitted, committed_tokens, best_match);
        return;
    }

    const std::size_t hold = longest_suffix_prefix(state.think_marker_pending, marker, true);
    const std::size_t safe = state.think_marker_pending.size() - hold;
    const std::string_view ready =
        std::string_view(state.think_marker_pending).substr(0, safe);
    if (state.in_reasoning) {
        feed_channel(state, OutputChannel::Reasoning, ready, policy, emitted, committed_tokens,
                     best_match);
    } else {
        feed_content(state, std::string(ready), policy, emitted, committed_tokens, best_match);
    }
    state.think_marker_pending.erase(0, safe);
}

void feed_token_bytes(DecoderState& state, std::string bytes, const StopPolicy& policy,
                      PublishedOutput& emitted, std::uint32_t committed_tokens,
                      StopMatch* best_match) {
    state.utf8_pending += bytes;
    while (true) {
        const Utf8Scan scan = valid_utf8_prefix(state.utf8_pending);
        if (scan.size != 0) {
            const std::string text = state.utf8_pending.substr(0, scan.size);
            state.utf8_pending.erase(0, scan.size);
            feed_decoded_text(state, text, policy, emitted, committed_tokens, best_match);
        }
        if (!scan.invalid) { return; }
        // One replacement character per offending byte, then rescan: the bytes
        // after it may resume as valid text.
        state.utf8_pending.erase(0, 1);
        feed_decoded_text(state, "\xef\xbf\xbd", policy, emitted, committed_tokens, best_match);
    }
}

void terminalize(DecoderState& state, const StopPolicy& policy, PublishedOutput& emitted,
                 std::uint32_t committed_tokens) {
    if (!state.utf8_pending.empty()) {
        // A token budget can end between byte-level tokens of one code point.
        // Publish the standard replacement character rather than an invalid
        // UTF-8 suffix; the logical token prefix remains exact.
        state.utf8_pending.clear();
        feed_decoded_text(state, "\xef\xbf\xbd", policy, emitted, committed_tokens, nullptr);
    }
    if (state.reasoning.muse_glimmer && state.muse_header) {
        // A budget may end inside a protocol header; headers are never user content.
        state.think_marker_pending.clear();
    }
    if (state.reasoning.muse_glimmer && state.muse_tool) {
        feed_channel(state, OutputChannel::Tool, state.think_marker_pending, policy, emitted,
                     committed_tokens, nullptr);
        state.think_marker_pending.clear();
        close_channel(state, OutputChannel::Tool, emitted);
    }
    if (state.in_reasoning) {
        // Content may still hold a stop-string prefix from before this thought.
        close_channel(state, OutputChannel::Content, emitted);
        feed_channel(state, OutputChannel::Reasoning, state.think_marker_pending, policy, emitted,
                     committed_tokens, nullptr);
        state.think_marker_pending.clear();
        close_channel(state, OutputChannel::Reasoning, emitted);
    } else {
        // Held back in case it grew into an opening marker, and it did not. Content, not
        // something to drop: watching for an opener must not cost the last few bytes of an
        // answer that never had one.
        if (!state.think_marker_pending.empty()) {
            std::string tail = std::move(state.think_marker_pending);
            state.think_marker_pending.clear();
            feed_content(state, std::move(tail), policy, emitted, committed_tokens, nullptr);
        }
        close_channel(state, OutputChannel::Content, emitted);
    }
    state.stop_pending = {};
    state.terminal     = true;
}

DecoderState terminal_state(DecoderState state) {
    state.utf8_pending.clear();
    state.think_marker_pending.clear();
    state.stop_pending = {};
    state.terminal     = true;
    return state;
}

} // namespace

std::uint64_t qwen_vl_largest_image_tokens(const std::string& preprocessor_config_json,
                                           const std::string& video_preprocessor_config_json) {
    if (preprocessor_config_json.empty() || video_preprocessor_config_json.empty()) { return 0; }
    FrontendResources resources;
    resources.preprocessor_config_json       = preprocessor_config_json;
    resources.video_preprocessor_config_json = video_preprocessor_config_json;
    // The frontend's own reading of the configs, so the bound follows the limits it will apply.
    const fi::ProcessorOptions options = processor_options(resources);
    if (options.gemma.version || options.gemma.muse_glimmer || options.lfm2_vl) { return 0; }
    return fi::max_image_merged_tokens(options.image_min_pixels, options.image_max_pixels);
}

class Frontend::Impl {
public:
    mutable std::mutex constraint_mutex;
    mutable std::unique_ptr<JsonConstraintCompiler> constraint_compiler;
    /// The JSON constraint compiler, built on first use. The caller holds constraint_mutex.
    JsonConstraintCompiler& json_constraint_compiler() const;
    mutable std::unique_ptr<ToolConstraintCompiler> tool_constraint_compiler;
    Impl(const FrontendResources& resources, bool registered_checkpoint, FrontendOptions options)
        : chat_template(compile_chat_template(resources, options.chat_template_override)),
          tokenizer(std::make_shared<const fi::Tokenizer>(
              fi::TokenizerResources{.tokenizer_json         = resources.tokenizer_json,
                                     .tokenizer_config_json  = resources.tokenizer_config_json,
                                     .generation_config_json = resources.generation_config_json,
                                     // The project tokenizer renders the SentencePiece path's
                                     // chat template, and prefers a standalone one over the
                                     // config's copy. Hand it the template this frontend serves --
                                     // the operator's override when there is one, the artifact's
                                     // jinja otherwise -- so both render paths agree on which
                                     // template is in force. Without it the delegate fell back to
                                     // tokenizer_config.json's own copy, which is why an artifact
                                     // must splice one in to render at all.
                                     .chat_template_jinja =
                                         options.chat_template_override.empty()
                                             ? resources.chat_template_jinja
                                             : std::string_view(options.chat_template_override),
                                             // The renderer is independent of the encoding scheme:
                                             // build it exactly when this frontend has no hand-written
                                             // reproduction of the template to fall back on.
                                             .render_chat_template = chat_template.rendered_by_tokenizer()})),
          processor(processor_options(resources, options.gemma_image_tokens)), reasoning(reasoning_syntax(resources)),
          vision_enabled(options.vision_enabled),
          inkling_image_limit(options.vision_enabled ? options.image_limit_per_prompt : 0),
          inkling_max_image_tokens(options.max_image_tokens),
          inkling_decode_path(options.image_decode_as_served ? fi::inkling::DecodePath::Served
                                                             : fi::inkling::DecodePath::Processor),
          has_chat_template(!resources.chat_template_jinja.empty() ||
                            !options.chat_template_override.empty()) {
        // Inkling-2 (no template, its own framing tokens): the model opens a thinking block itself,
        // `<|message_model|><|content_thinking|>`, and `<|end_message|>` closes it -- the thought the
        // output session tracks (the thinking guard among its readers). The reply as a whole is read
        // back by vLLM's Inkling parser in the serving layer, not by this split.
        if (!has_chat_template && options.chat_template_override.empty()) { inkling = inkling_tokens(*tokenizer); }
        if (inkling) {
            reasoning.muse_glimmer = false;
            reasoning.open         = "<|content_thinking|>";
            reasoning.close        = "<|end_message|>";
            reasoning.model_opens  = true;
        }
        // Mistral (no template, its own control tokens): the model opens its thought itself, `[THINK]...[/THINK]`,
        // and both markers are special tokens (kept in the decoded stream by marker_tokens below).
        if (!inkling && !has_chat_template && options.chat_template_override.empty()) {
            mistral = mistral_tokens(*tokenizer);
        }
        if (mistral) {
            reasoning.muse_glimmer = false;
            reasoning.open         = "[THINK]";
            reasoning.close        = "[/THINK]";
            reasoning.model_opens  = true;
        }
        reasoning.marker_tokens = special_marker_tokens(*tokenizer, reasoning);
        if (const char* probe = std::getenv("SUROGATE_SERVE_TRACE_REASONING"); probe != nullptr) {
            std::fprintf(stderr,
                         "[reasoning] config_bytes=%zu open=%s close=%s model_opens=%d\n",
                         resources.tokenizer_config_json.size(), reasoning.open.c_str(),
                         reasoning.close.c_str(), static_cast<int>(reasoning.model_opens));
        }
        if (options.max_context == 0) {
            throw std::invalid_argument("frontend max_context must be nonzero");
        }
        const std::uint64_t vision_tokens =
            std::min<std::uint64_t>(options.max_context, kMaximumVisionTokens);
        processor.max_vision_tokens = vision_tokens;
        processor.max_raw_patches   = vision_tokens * kRawPatchesPerVisionToken;
        if (vision_enabled) {
            const std::uint64_t minimum_live =
                processor.max_raw_patches * kPreparedVisionPatchFeatures * sizeof(std::uint16_t);
            if (minimum_live > options.media_live_bytes) {
                throw std::invalid_argument(
                    "media live-byte capacity cannot hold the maximum supported Vision prompt");
            }
            media_cache = std::make_shared<fi::MediaPreprocessCache>(
                options.media_cache_bytes, options.media_live_bytes,
                options.media_preprocess_threads, static_cast<std::size_t>(minimum_live));
        }
        // The two hand-written templates state what they support; an artifact's own
        // Jinja is asked instead of assumed, by rendering it here once. Doing it at
        // load keeps a request from paying for it, and makes a template that cannot
        // be rendered at all a startup fact rather than a per-request surprise.
        capabilities =
            chat_template.rendered_by_tokenizer()
                ? fi::probe_jinja_capabilities(chat_template.jinja_source(),
                                               [this](const fi::ChatTemplateVariables& variables) {
                                                   return tokenizer->render_chat_template(
                                                       {{"user", "hello"}},
                                                       /*add_generation_prompt=*/true, variables);
                                               },
                                               reasoning)
                : chat_template.capabilities();
        if (inkling) {
            // What the serving layer may ask of the request is vLLM's Inkling renderer's business: the request body
            // reaches it whole (PromptOptions::raw_chat_request). The switch is accepted and, as there, has no
            // effect on the prompt; the model thinks when it chooses to.
            capabilities                     = PromptCapabilities{};
            capabilities.inkling2_chat       = true;
            capabilities.enable_thinking     = true;
            capabilities.thinking_by_default = true;
        }
        if (mistral) {
            // mistral_common's request model is the renderer's business (mistral_render.h): efforts low / high / max,
            // default high (the checkpoint's model_settings_builder); there is no switch that turns thinking off, so a
            // request for thinking off is refused (reasoning_turn). The prompt never ends inside a thought: the model
            // opens it. Completed turns' reasoning renders whenever the client sends it back.
            capabilities                              = PromptCapabilities{};
            capabilities.enable_thinking              = false;
            capabilities.reasoning_turn               = true;
            capabilities.thinking_by_default          = true;
            capabilities.preserve_thinking_by_default = true;
            capabilities.mistral_tool_calls           = true;
            capabilities.reasoning_effort             = ReasoningEffortCapabilities{
                .low = true, .high = true, .max = true, .default_effort = ReasoningEffort::High};
        }
        capabilities.gemma4_tool_calls = spells_gemma4_tool_calls(*tokenizer);
        capabilities.qwen3_coder_tool_calls =
            chat_template.rendered_by_tokenizer() && spells_qwen3_coder_tool_calls(*tokenizer) &&
            chat_template.jinja_source().find("<function=") != std::string_view::npos &&
            chat_template.jinja_source().find("<parameter=") != std::string_view::npos;
        // The checkpoint's own template (not an override) says what the model writes in its calls.
        capabilities.qwen4_tool_arguments = qwen4_protocol(resources.chat_template_jinja, *tokenizer);
        // Qwen4: the checkpoint's encoder, not its compatibility template, renders the prompt (qwen4_render.h). What
        // a request may ask is what the encoder takes: efforts xhigh / high / low (and "off" = thinking disabled),
        // default high; preserve_thinking defaults to True there.
        if (options.chat_template_override.empty() && chat_template.rendered_by_tokenizer() &&
            qwen4_native_protocol(resources.chat_template_jinja, *tokenizer)) {
            qwen4_native                              = true;
            capabilities.qwen4_native_chat            = true;
            capabilities.preserve_thinking_by_default = true;
            capabilities.enable_thinking              = true;
            capabilities.reasoning_turn               = true;
            capabilities.thinking_by_default          = true;
            capabilities.reasoning_effort = ReasoningEffortCapabilities{
                .low = true, .high = true, .xhigh = true, .default_effort = ReasoningEffort::High};
        }
        // How a message's text parts reach the template. Qwen's templates -- and the hand-written
        // reproductions of them -- iterate the parts and write them back to back, which is what
        // vLLM (content format "openai") and transformers render; an artifact's own template is
        // asked. The Gemma and LFM2 processors build their own turns and keep the newline join. Mistral's renderer
        // reads the parts as written: mistral_common (V15) joins a message's text chunks with nothing.
        if (!chat_template.rendered_by_tokenizer() || mistral) {
            capabilities.concatenates_text_parts = true;
        } else if (!processor.lfm2_vl && !(processor.gemma.version || processor.gemma.muse_glimmer)) {
            constexpr auto part_a = "surogate_text_part_probe_a";
            constexpr auto part_b = "surogate_text_part_probe_b";
            const nlohmann::json probe = nlohmann::json::array({{{"role", "user"}, {"content", nlohmann::json::array({
                {{"type", "text"}, {"text", part_a}}, {{"type", "text"}, {"text", part_b}}})}}});
            try {
                capabilities.concatenates_text_parts =
                    tokenizer->render_chat_template_json(probe.dump(), {}, true, {})
                        .find(std::string(part_a) + part_b) != std::string::npos;
            } catch (const std::exception&) {
                capabilities.concatenates_text_parts = false;
            }
        }
        if (chat_template.rendered_by_tokenizer()) {
            // vLLM passes a developer message through only to a template that names the role.
            const std::string_view source = chat_template.jinja_source();
            supports_developer_role = source.find("\"developer\"") != std::string_view::npos ||
                                      source.find("'developer'") != std::string_view::npos;
        }
        if (tokenizer->renders_chat_template()) {
            // Probe a completed turn: a one-user generation prompt cannot reveal
            // whether the template drops historical assistant reasoning.
            constexpr auto marker = "surogate_retained_reasoning_probe_4927";
            const nlohmann::json probe = nlohmann::json::array({
                {{"role", "user"}, {"content", "first"}},
                {{"role", "assistant"}, {"content", "answer"}, {"reasoning_content", marker}},
                {{"role", "user"}, {"content", "next"}}});
            try {
                preserves_thinking = tokenizer->render_chat_template_json(
                    probe.dump(), {}, true, {.preserve_thinking = true}).find(marker) != std::string::npos;
            } catch (const std::exception&) {
                preserves_thinking = false;
            }
        }
        if (registered_checkpoint && options.registered_tokenizer) {
            validate_registered_tokenizer(*tokenizer);
        }
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
    }

    /// The variables this checkpoint's template is rendered with, which is a subset
    /// of what the request asked for: what the template cannot honour is not set,
    /// and an effort it does not implement is refused rather than dropped.
    [[nodiscard]] fi::ChatTemplateVariables template_variables(const PromptOptions& options) const {
        fi::ChatTemplateVariables variables;
        variables.preserve_thinking = options.preserve_thinking;
        if (options.preserve_thinking && tokenizer->renders_chat_template() && !preserves_thinking) {
            throw std::invalid_argument("loaded chat template does not support preserving completed-turn reasoning");
        }
        if (capabilities.enable_thinking) { variables.enable_thinking = options.enable_thinking; }
        if (options.reasoning_effort) {
            if (!capabilities.reasoning_effort.supports(*options.reasoning_effort)) {
                throw std::invalid_argument(
                    "loaded chat template does not support reasoning effort '" +
                    std::string(reasoning_effort_name(*options.reasoning_effort)) + "'");
            }
            variables.reasoning_effort =
                std::string(reasoning_effort_name(*options.reasoning_effort));
        }
        return variables;
    }

    /// An Inkling-2 prompt with its images: the ids vLLM's engine sees (renderer + multimodal prompt update),
    /// and per image the vision item and the tower's input payload.
    struct InklingPrompt {
        std::vector<int> ids;
        std::vector<fi::VisionItem> items;
        std::vector<std::shared_ptr<const PreparedMediaPayload>> payloads;
        fi::MediaCacheRequestStats cache;
        std::size_t media_bytes        = 0;
        std::uint64_t vision_tokens    = 0;
        std::size_t patch_bytes        = 0;
        double media_seconds           = 0.0;
        /// The token boundary this conversation's next turn still shares (see prepare_inkling); 0 = none.
        std::uint32_t turn_closure     = 0;
    };

    /// Inkling-2's prompt for the request body the serving layer handed over: vLLM's renderer, token for token, and
    /// with vision on (a load-time option) its images: decoded and preprocessed as vLLM's Inkling2ImageProcessor does
    /// (inkling_vision.h), each image part one <|content_image|> + N x <|unused_200054|>. Throws
    /// std::invalid_argument (inkling::RequestError) where vLLM refuses the request.
    [[nodiscard]] InklingPrompt prepare_inkling(const PromptInput& input, const PreparationControl& control) const {
        const PromptOptions& options = input.options;
        if (!options.raw_chat_request) {
            throw std::invalid_argument(
                "this model renders its prompt from the chat-completions request itself; "
                "ask it through /v1/chat/completions");
        }
        const fi::inkling::ChatRequest request =
            fi::inkling::parse_chat_request(*options.raw_chat_request, inkling_image_limit,
                                            options.system_prompt_append);
        InklingPrompt out;
        std::vector<std::uint64_t> image_tokens;
        if (!request.image_urls.empty()) {
            if (!media_cache) { throw std::logic_error("Inkling vision is enabled without a media cache"); }
            if (input.raw_chat_media.size() != request.image_urls.size()) {
                throw std::invalid_argument("the request's images were not acquired: " +
                                            std::to_string(input.raw_chat_media.size()) + " of " +
                                            std::to_string(request.image_urls.size()));
            }
            const auto started = Clock::now();
            const std::uint64_t cap             = inkling_max_image_tokens;
            const fi::inkling::DecodePath path  = inkling_decode_path;
            const std::size_t count             = input.raw_chat_media.size();
            // 1. Sizes from the headers, before any pixel is decoded or any payload byte is held: vLLM's per-image
            //    refusals (pixel limit, encoder-cache cap), then this engine's per-prompt Vision budget -- the bound
            //    every processor enforces and the media cache's live bytes are sized for (an Inkling token's payload,
            //    4 x 1,200 bf16 = 9,600 bytes, is below a Qwen token's 12,288).
            std::vector<fi::Sha256Digest> digests;
            digests.reserve(count);
            std::uint64_t planned = 0;
            for (const OwnedMedia& media : input.raw_chat_media) {
                fi::check_preparation_control(control);
                digests.push_back(fi::sha256(media.bytes, [&control] { fi::check_preparation_control(control); }));
                const fi::inkling::ImageProbe probe = fi::inkling::probe_image(media.bytes, path);
                const std::uint64_t tokens = fi::inkling::image_grid(probe.height, probe.width).tokens();
                if (tokens > cap) {
                    throw fi::inkling::RequestError(fi::inkling::image_too_large_message(tokens, cap));
                }
                planned += tokens;
            }
            if (planned > processor.max_vision_tokens) {
                throw fi::ProcessorError(fi::ProcessorErrorKind::BudgetExceeded, "vision tokens exceed processor budget");
            }
            // 2. Decode and payload for every image at once on the media cache's workers (single-flight by content),
            //    as the Qwen processor does: a failure stops the others and waits for them before it is thrown.
            fi::MediaPreparationPermit permit = media_cache->acquire_request(control);
            std::atomic<bool> stop{false};
            const PreparationControl worker_control{
                .deadline     = control.deadline,
                .cancellation = CancellationView([&stop] { return stop.load(std::memory_order_relaxed); }),
                .prefix_cache_scope = control.prefix_cache_scope, // the media cache and its single-flight are per scope
            };
            const media::decode::Policy policy{
                .max_bytes                = processor.max_encoded_media_bytes,
                .max_decoded_pixels       = processor.max_decoded_pixels,
                .max_decoded_video_pixels = processor.max_decoded_video_pixels,
                .checkpoint               = [&worker_control] { fi::check_preparation_control(worker_control); },
            };
            std::vector<fi::PendingMedia> pending;
            pending.reserve(count);
            std::exception_ptr failure;
            for (std::size_t k = 0; k < count; ++k) {
                const std::span<const std::uint8_t> bytes = input.raw_chat_media[k].bytes;
                const fi::Sha256Digest digest             = digests[k];
                try {
                    pending.push_back(media_cache->begin_prepare(
                        fi::MediaCacheKey{.digest = digest, .modality = fi::Modality::Image}, worker_control,
                        [this, bytes, digest, cap, path, &policy, &worker_control]() {
                            const fi::inkling::DecodedImage image = fi::inkling::decode_image(bytes, policy, path);
                            const fi::inkling::ImageGrid grid = fi::inkling::image_grid(image.height, image.width);
                            if (grid.tokens() > cap) {  // a header that understated the decoded size
                                throw fi::inkling::RequestError(fi::inkling::image_too_large_message(grid.tokens(), cap));
                            }
                            const std::size_t rows = static_cast<std::size_t>(grid.tokens()) * fi::inkling::kPatchesPerToken;
                            auto payload = media_cache->allocate_payload(rows * fi::inkling::kPatchFeatures, worker_control);
                            fi::inkling::write_patches_merge(image, payload->mutable_span());
                            fi::VisionItem item;
                            item.modality = fi::Modality::Image;
                            // In native 20 px patches, as every Vision item's grid: 2 x 2 of them per decoder token.
                            item.grid        = {1, grid.rows * fi::inkling::kMergeSize, grid.cols * fi::inkling::kMergeSize};
                            item.patch_count = rows;
                            item.content_digest = digest;
                            return fi::PreparedMedia{std::move(item), std::move(payload)};
                        }));
                } catch (...) {
                    failure = std::current_exception();
                    stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            std::size_t patch_cursor = 0;
            for (fi::PendingMedia& flight : pending) {
                fi::PreparedMedia prepared;
                try {
                    prepared = media_cache->await(flight, failure ? PreparationControl{} : control, out.cache);
                } catch (...) {
                    if (!failure) {
                        failure = std::current_exception();
                        stop.store(true, std::memory_order_relaxed);
                    }
                    // The builder borrows this frame: wait for it to stop before leaving.
                    fi::MediaCacheRequestStats discarded;
                    try {
                        (void)media_cache->await(flight, {}, discarded);
                    } catch (...) {}
                    continue;
                }
                if (failure) { continue; }
                fi::VisionItem item = prepared.item;
                item.patch_begin    = patch_cursor;
                patch_cursor += item.patch_count;
                image_tokens.push_back(item.patch_count / fi::inkling::kPatchesPerToken);
                out.vision_tokens += image_tokens.back();
                out.patch_bytes += prepared.payload->patch_elements * sizeof(std::uint16_t);
                out.media_bytes += input.raw_chat_media[out.items.size()].bytes.size();
                out.items.push_back(std::move(item));
                out.payloads.push_back(std::move(prepared.payload));
            }
            if (failure) {
                try {
                    std::rethrow_exception(failure);
                } catch (const media::decode::Error& error) {
                    // A decode budget (pixels, bytes) is the client's: the same refusal as the other processors'.
                    throw fi::ProcessorError(fi::ProcessorErrorKind::BudgetExceeded, error.what());
                }
            }
            permit.reset();
            out.media_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        }
        const auto encode_text = [this](std::string_view text) {
            return tokenizer->encode(text, {.parse_added_tokens = false, .add_bos = false});
        };
        out.ids = fi::inkling::render_chat(request, encode_text, *inkling, image_tokens);
        // Where the next turn stops sharing this prompt, as the generic chat path asks its template
        // (TurnClosure): render this conversation with one more assistant reply and user message and keep the
        // common token prefix. Inkling's conv state resumes only at the last frontier or at such a checkpoint, and
        // the rendered history of a reply is not the token stream the model wrote (its thinking is dropped), so
        // without it every turn of a conversation prefills from scratch.
        if (request.messages.is_array()) {
            try {
                fi::inkling::ChatRequest next = request;
                const auto message = [](const char* role, const char* content) {
                    fi::inkling::PyValue m = fi::inkling::PyValue::object();
                    m.set("role", fi::inkling::PyValue::from_string(role));
                    m.set("content", fi::inkling::PyValue::from_string(content));
                    return m;
                };
                fi::inkling::PyValue reply = message("assistant", "cache boundary answer");
                reply.set("reasoning", fi::inkling::PyValue::from_string("cache boundary reasoning"));
                next.messages.items.push_back(std::move(reply));
                next.messages.items.push_back(message("user", "cache boundary next question"));
                const std::vector<int> future = fi::inkling::render_chat(next, encode_text, *inkling, image_tokens);
                const auto common = static_cast<std::size_t>(
                    std::mismatch(out.ids.begin(), out.ids.end(), future.begin(), future.end()).first - out.ids.begin());
                out.turn_closure = static_cast<std::uint32_t>(common);
            } catch (const std::exception&) {
                // A request the hypothetical turn cannot extend still renders and runs; it just leaves no boundary.
            }
        }
        // Each image's pads are one run (payload text never encodes to a special token), in image order.
        std::size_t image = 0;
        for (std::size_t i = 0; i < out.ids.size();) {
            if (out.ids[i] != inkling->image_pad) {
                ++i;
                continue;
            }
            std::size_t end = i;
            while (end < out.ids.size() && out.ids[end] == inkling->image_pad) { ++end; }
            if (image >= out.items.size() || end - i != image_tokens[image]) {
                throw std::logic_error("Inkling image pads do not match the prepared images");
            }
            out.items[image++].token_spans.push_back(fi::TokenSpan{i, end - i});
            i = end;
        }
        if (image != out.items.size()) { throw std::logic_error("Inkling prompt lost an image's pads"); }
        return out;
    }

    /// The messages as a chat template is handed them (vLLM's message dicts). `developer_as_sent` keeps a developer
    /// turn's own role for a renderer that maps it itself (Qwen4's encoder); otherwise a template without the role
    /// gets it folded into the system turn (consolidate_system_messages).
    [[nodiscard]] nlohmann::ordered_json structured_chat_messages(const std::vector<fi::ChatMessage>& values,
                                                                  bool developer_as_sent) const {
        auto structured = nlohmann::ordered_json::array();
        for (const fi::ChatMessage& message : values) {
            nlohmann::ordered_json item{
                {"role", message.role == ChatRole::Developer && (supports_developer_role || developer_as_sent)
                             ? std::string("developer")
                             : jinja_role_name(message.role)},
                {"content", message.rendered_content()}};
            if (message.has_reasoning_content || !message.reasoning_content.empty()) {
                item["reasoning_content"] = message.reasoning_content;
            }
            if (!message.tool_call_id.empty()) { item["tool_call_id"] = message.tool_call_id; }
            if (!message.tool_calls.empty()) {
                item["tool_calls"] = nlohmann::ordered_json::array();
                for (const auto& call : message.tool_calls) {
                    auto arguments = nlohmann::ordered_json::parse(call.arguments_json);
                    item["tool_calls"].push_back({{"id", call.id}, {"type", "function"},
                        {"function", {{"name", call.name}, {"arguments", std::move(arguments)}}}});
                }
            }
            structured.push_back(std::move(item));
        }
        const bool has_developer = std::any_of(values.begin(), values.end(), [](const fi::ChatMessage& m) {
            return m.role == ChatRole::Developer;
        });
        if (has_developer && !supports_developer_role && !developer_as_sent) { consolidate_system_messages(structured); }
        return structured;
    }

    /// A Qwen4 prompt (PromptCapabilities::qwen4_native_chat): the checkpoint encoder's ids.
    struct Qwen4Prompt {
        std::vector<int> ids;
        /// Unicode code points of the segments' text (PromptSummary::prompt_characters).
        std::uint64_t characters = 0;
        /// The prompt ends inside an open `<think>` (a generation prompt at any effort but "off").
        bool opens_reasoning = false;
        std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
        /// With media: the prompt with every pad expanded, its positions and the prepared media (`ids` and
        /// `rewrite_checkpoint` above are the unexpanded encoder output).
        std::optional<fi::ProcessedInput> media;
    };

    /// Qwen4ChatEncoder.encode's keyword arguments for a request: what the serving layer resolved (top-level fields
    /// and chat_template_kwargs), passed explicitly. enable_thinking true with no effort is the encoder's default
    /// ("high"); false with none is "off"; a conflict was refused before (resolve_prompt_semantics).
    [[nodiscard]] static fi::qwen4::EncodeOptions qwen4_encode_options(const PromptOptions& options,
                                                                      bool add_generation_prompt) {
        fi::qwen4::EncodeOptions out;
        out.add_generation_prompt = add_generation_prompt;
        out.enable_thinking       = options.enable_thinking;
        if (options.reasoning_effort) {
            out.reasoning_effort = std::string(reasoning_effort_name(*options.reasoning_effort));
        }
        out.preserve_thinking = options.preserve_thinking;
        return out;
    }

    /// The conversation the encoder reads: the chat-completions body as sent (messages, tools; json.loads
    /// semantics, so numbers and key order are the client's) or, without one, the parsed messages and tools as a
    /// template is handed them.
    [[nodiscard]] std::pair<fi::inkling::PyValue, std::optional<fi::inkling::PyValue>>
    qwen4_conversation(const PromptInput& input) const {
        using fi::inkling::PyValue;
        const PromptOptions& options = input.options;
        if (options.raw_chat_request) {
            PyValue body = fi::inkling::py_json_loads(*options.raw_chat_request);
            if (!body.is_object()) { throw fi::inkling::RequestError("request body must be a JSON object"); }
            const PyValue* messages = body.find("messages");
            if (messages == nullptr) { throw fi::inkling::RequestError("missing required field: messages"); }
            std::optional<PyValue> tools;
            if (const PyValue* sent = body.find("tools"); sent != nullptr && !sent->is_null()) { tools = *sent; }
            PyValue conversation = *messages;
            if (!options.system_prompt_append.empty()) {
                fi::inkling::append_system_prompt(conversation, options.system_prompt_append);
            }
            return {std::move(conversation), std::move(tools)};
        }
        const std::vector<fi::ChatMessage> messages = convert_messages(input.messages);
        if (std::any_of(messages.begin(), messages.end(), [](const fi::ChatMessage& m) { return m.has_media(); })) {
            // The parsed messages carry media only as marker text inside one content string, which the encoder
            // reads as data: images and video reach this model's encoder from a chat-completions body only.
            if (!vision_enabled) { throw std::invalid_argument("Vision is disabled for this Engine"); }
            throw std::invalid_argument("images and video for this model are served on /v1/chat/completions only");
        }
        PyValue structured = fi::inkling::py_json_loads(structured_chat_messages(messages, /*developer_as_sent=*/true).dump());
        std::optional<PyValue> tools;
        if (!options.tool_jsons.empty()) {
            PyValue list = PyValue::array();
            for (const std::string& tool : options.tool_jsons) { list.items.push_back(fi::inkling::py_json_loads(tool)); }
            tools = std::move(list);
        }
        return {std::move(structured), std::move(tools)};
    }

    [[nodiscard]] std::vector<int> qwen4_ids(const std::vector<fi::qwen4::Segment>& segments) const {
        return fi::qwen4::segment_ids(segments, [this](std::string_view text, bool special) {
            return tokenizer->encode(text, {.parse_added_tokens = special, .add_bos = false});
        });
    }

    /// Qwen4's prompt, token-exact to the checkpoint's encoder (qwen4_render.h). Throws std::invalid_argument
    /// (qwen4::RequestError) where the encoder raises, and for media while this engine serves no vision. Images and
    /// videos: the encoder writes one pad per part; the Qwen-VL processor prepares the parts of the parsed messages
    /// (reading order) and expands each pad as the checkpoint's processor does (Processor::process_encoded).
    [[nodiscard]] Qwen4Prompt prepare_qwen4(const PromptInput& input, const PreparationControl& control) const {
        const PromptOptions& options = input.options;
        const auto [messages, tools] = qwen4_conversation(input);
        const fi::qwen4::EncodeOptions encode_options = qwen4_encode_options(options, options.add_generation_prompt);
        const std::vector<fi::qwen4::Segment> segments =
            fi::qwen4::encode(messages, tools ? &*tools : nullptr, encode_options);
        bool has_media = false;
        for (const fi::qwen4::Segment& segment : segments) {
            if (!segment.special) { continue; }
            if (segment.text.find("<|audio_pad|>") != std::string::npos) {
                throw std::invalid_argument("audio input is not served for this model");
            }
            if (segment.text.find("<|image_pad|>") != std::string::npos ||
                segment.text.find("<|video_pad|>") != std::string::npos) {
                // The encoder writes one placeholder per part; the processor expands it to the media's patches.
                if (!vision_enabled || !media_cache) { throw std::invalid_argument("Vision is disabled for this Engine"); }
                has_media = true;
            }
        }
        Qwen4Prompt out;
        out.ids = qwen4_ids(segments);
        for (const fi::qwen4::Segment& segment : segments) { out.characters += utf8_code_points(segment.text); }
        out.opens_reasoning = options.add_generation_prompt &&
                              fi::qwen4::effective_reasoning_effort(encode_options) != "off";
        if (options.add_generation_prompt && !out.ids.empty()) {
            // As the template path: the prompt's end is where the reply is replayed from, and without preserved
            // reasoning the next turn shares the prompt only up to where it re-renders this turn.
            std::uint32_t frontier = static_cast<std::uint32_t>(out.ids.size());
            RewriteCheckpointKind kind = RewriteCheckpointKind::ResponseReplay;
            if (!options.preserve_thinking) {
                frontier = 0;
                kind     = RewriteCheckpointKind::TurnClosure;
                try {
                    fi::inkling::PyValue next = messages;
                    const auto message = [](const char* role, const char* content) {
                        fi::inkling::PyValue m = fi::inkling::PyValue::object();
                        m.set("role", fi::inkling::PyValue::from_string(role));
                        m.set("content", fi::inkling::PyValue::from_string(content));
                        return m;
                    };
                    fi::inkling::PyValue reply = message("assistant", "cache boundary answer");
                    reply.set("reasoning_content", fi::inkling::PyValue::from_string("cache boundary reasoning"));
                    next.items.push_back(std::move(reply));
                    next.items.push_back(message("user", "cache boundary next question"));
                    const std::vector<int> future =
                        qwen4_ids(fi::qwen4::encode(next, tools ? &*tools : nullptr, encode_options));
                    frontier = static_cast<std::uint32_t>(
                        std::mismatch(out.ids.begin(), out.ids.end(), future.begin(), future.end()).first -
                        out.ids.begin());
                } catch (const std::exception&) {
                    // A conversation the hypothetical turn cannot extend still renders; it just leaves no boundary.
                }
            }
            if (frontier > 0) { out.rewrite_checkpoint = RewriteCheckpointSpec{.kind = kind, .frontier = frontier}; }
        }
        if (has_media) {
            fi::Processor media_processor(*tokenizer, chat_template, processor, media_cache);
            try {
                out.media = media_processor.process_encoded(convert_messages(input.messages), out.ids,
                                                            out.rewrite_checkpoint, control);
            } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        }
        return out;
    }

    /// A Mistral prompt (PromptCapabilities::mistral_tool_calls): mistral_common's ids.
    struct MistralPrompt {
        std::vector<int> ids;
        /// Unicode code points of the conversation's text (PromptSummary::prompt_characters), approximately: the
        /// rendered messages' content and reasoning.
        std::uint64_t characters = 0;
        std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
        /// With images (vision on): one item per image in body order, each with one token span per row of its [IMG]
        /// tokens, and its payload (pixtral_vision.h). Empty when prepared for a count.
        std::vector<fi::VisionItem> items;
        std::vector<std::shared_ptr<const PreparedMediaPayload>> payloads;
        fi::MediaCacheRequestStats cache;
        std::size_t media_bytes     = 0;
        std::uint64_t vision_tokens = 0;  // [IMG] tokens
        std::uint64_t raw_patches   = 0;  // 14 px patches: 4 per [IMG] token
        std::size_t patch_bytes     = 0;
        double media_seconds        = 0.0;
    };

    [[nodiscard]] fi::mistral::EncodeOptions mistral_encode_options(const PromptOptions& options) const {
        fi::mistral::EncodeOptions out;
        out.add_generation_prompt = options.add_generation_prompt;
        if (options.reasoning_effort) {
            out.reasoning_effort = std::string(reasoning_effort_name(*options.reasoning_effort));
        }
        return out;
    }

    [[nodiscard]] std::vector<int> mistral_ids(const fi::inkling::PyValue& messages, const fi::inkling::PyValue* tools,
                                               const fi::mistral::EncodeOptions& encode_options,
                                               std::span<const fi::mistral::ImageGrid> image_grids = {},
                                               std::vector<std::size_t>* image_order = nullptr) const {
        return fi::mistral::render_chat(
            messages, tools, encode_options,
            [this](std::string_view text) {
                return tokenizer->encode(text, {.parse_added_tokens = false, .add_bos = false});
            },
            *mistral, image_grids, image_order);
    }

    /// The parsed messages and tools of a request with images, as the chat-completions body carries them: every
    /// message as structured_chat_messages writes it, a message with media with its parts as a content list -- text
    /// parts and image_url parts in order -- so mistral_common's chunk rules (no join between a message's text parts,
    /// an image kept in place, image first after text) apply. The image parts carry no URL: the renderer numbers them
    /// in body order, the order of `input.messages`' media parts.
    [[nodiscard]] std::pair<fi::inkling::PyValue, std::optional<fi::inkling::PyValue>>
    mistral_media_conversation(const PromptInput& input) const {
        using fi::inkling::PyValue;
        std::vector<ChatMessage> text_only;
        text_only.reserve(input.messages.size());
        for (const ChatMessage& message : input.messages) {
            ChatMessage copy;
            copy.role                  = message.role;
            copy.reasoning_content     = message.reasoning_content;
            copy.tool_calls            = message.tool_calls;
            copy.tool_call_id          = message.tool_call_id;
            copy.has_reasoning_content = message.has_reasoning_content;
            for (const MessagePart& part : message.parts) {
                if (part.kind == MessagePartKind::Text) { copy.parts.push_back(part); }
            }
            text_only.push_back(std::move(copy));
        }
        // developer_as_sent: one structured message per parsed one (no system consolidation), so indices line up.
        nlohmann::ordered_json structured = structured_chat_messages(convert_messages(std::move(text_only)),
                                                                     /*developer_as_sent=*/true);
        for (std::size_t i = 0; i < input.messages.size() && i < structured.size(); ++i) {
            const ChatMessage& message = input.messages[i];
            if (std::none_of(message.parts.begin(), message.parts.end(),
                             [](const MessagePart& part) { return part.kind == MessagePartKind::Media; })) {
                continue;
            }
            nlohmann::ordered_json parts = nlohmann::ordered_json::array();
            for (const MessagePart& part : message.parts) {
                if (part.kind == MessagePartKind::Text) {
                    parts.push_back({{"type", "text"}, {"text", part.text}});
                } else {
                    parts.push_back({{"type", "image_url"}, {"image_url", {{"url", ""}}}});
                }
            }
            structured[i]["content"] = std::move(parts);
        }
        PyValue conversation = fi::inkling::py_json_loads(structured.dump());
        std::optional<PyValue> tools;
        if (!input.options.tool_jsons.empty()) {
            PyValue list = PyValue::array();
            for (const std::string& tool : input.options.tool_jsons) {
                list.items.push_back(fi::inkling::py_json_loads(tool));
            }
            tools = std::move(list);
        }
        return {std::move(conversation), std::move(tools)};
    }

    /// The Mistral prompt, token-exact to mistral_common (mistral_render.h): from the chat-completions body when the
    /// serving layer hands one over, otherwise from the parsed messages and tools. Throws std::invalid_argument
    /// (mistral::RequestError) where mistral_common or vLLM refuses the request.
    ///
    /// Images (vision on), as vLLM serves them with mistral_common: the prompt's [IMG] grid of each image comes from
    /// mistral_common's own decode of the URL (Image.open: the stored size, no EXIF rotation), the pixels and the grid
    /// vLLM looks for from vLLM's decode (ImageMediaIO: EXIF transposed, transparency on white;
    /// inkling::decode_image Served); vLLM finds image k's tokens in the prompt by its own grid
    /// (mistral::find_image_placeholders) and refuses the request when they are not all there. Each image is resized
    /// and normalised as mistral_common's ImageEncoder does (pixtral_vision.h) on the media cache's workers.
    /// `with_media` false (a count): the ids only, nothing decoded.
    [[nodiscard]] MistralPrompt prepare_mistral(const PromptInput& input, const PreparationControl& control,
                                                bool with_media = true) const {
        using fi::inkling::PyValue;
        const PromptOptions& options = input.options;
        // The images, in body order (message by message, part by part): the order vLLM's chat parser loads them in.
        std::vector<const OwnedMedia*> images;
        if (options.raw_chat_request) {
            for (const OwnedMedia& media : input.raw_chat_media) { images.push_back(&media); }
        } else {
            for (const ChatMessage& message : input.messages) {
                for (const MessagePart& part : message.parts) {
                    if (part.kind == MessagePartKind::Text) { continue; }
                    if (part.media.kind != MediaKind::Image) {
                        throw std::invalid_argument("video is not supported for this model");
                    }
                    images.push_back(&part.media);
                }
            }
        }
        if (!images.empty()) {
            if (!vision_enabled || !media_cache) { throw std::invalid_argument("Vision is disabled for this Engine"); }
            if (!mistral->has_image_tokens()) {
                throw std::invalid_argument("images are not supported for this model");
            }
            // vLLM's chat parser: --limit-mm-per-prompt.
            if (images.size() > inkling_image_limit) {
                throw fi::inkling::RequestError(fi::inkling::image_count_message(inkling_image_limit));
            }
        }
        const auto [messages, tools] =
            images.empty() || options.raw_chat_request ? qwen4_conversation(input) : mistral_media_conversation(input);
        const fi::mistral::EncodeOptions encode_options = mistral_encode_options(options);

        // 1. The sizes, from the headers: vLLM's refusals before any decode (pixel limit, unreadable image), the grid
        //    the prompt is rendered with (mistral_common: the stored size) and the one vLLM looks for (its EXIF
        //    transposed size).
        const auto started = Clock::now();
        std::vector<fi::mistral::ImageGrid> rendered_grids, served_grids;
        std::vector<fi::Sha256Digest> digests;
        rendered_grids.reserve(images.size());
        served_grids.reserve(images.size());
        digests.reserve(images.size());
        for (const OwnedMedia* media : images) {
            fi::check_preparation_control(control);
            const fi::inkling::ImageProbe probe = fi::inkling::probe_image(media->bytes, fi::inkling::DecodePath::Served);
            const media::decode::PilHeader stored =
                media::decode::probe_image_pil(media->bytes, {.append_jpeg_eoi = false, .exif_transpose = false});
            const fi::pixtral::TokenGrid rendered = fi::pixtral::image_to_num_tokens(stored.width, stored.height);
            const fi::pixtral::TokenGrid served   = fi::pixtral::image_to_num_tokens(probe.width, probe.height);
            rendered_grids.push_back({rendered.width_tokens, rendered.height_tokens});
            served_grids.push_back({served.width_tokens, served.height_tokens});
            if (with_media) {
                digests.push_back(fi::sha256(media->bytes, [&control] { fi::check_preparation_control(control); }));
            }
        }

        // 2. The prompt (mistral_common), then where vLLM finds each image in it.
        MistralPrompt out;
        out.media_seconds = images.empty() ? 0.0 : std::chrono::duration<double>(Clock::now() - started).count();
        std::vector<std::size_t> order;
        out.ids = mistral_ids(messages, tools ? &*tools : nullptr, encode_options, rendered_grids, &order);
        if (order.size() != images.size()) {
            throw std::invalid_argument("the request's images were not acquired: " + std::to_string(order.size()) +
                                        " image parts, " + std::to_string(images.size()) + " images");
        }
        const std::vector<std::size_t> starts = fi::mistral::find_image_placeholders(out.ids, served_grids, *mistral);
        if (messages.is_array()) {
            for (const PyValue& message : messages.items) {
                if (!message.is_object()) { continue; }
                for (const char* key : {"content", "reasoning_content"}) {
                    const PyValue* value = message.find(key);
                    if (value == nullptr) { continue; }
                    if (value->is_string()) { out.characters += utf8_code_points(value->text); }
                    if (!value->is_array()) { continue; }
                    for (const PyValue& part : value->items) {
                        const PyValue* text = part.is_object() ? part.find("text") : nullptr;
                        if (text != nullptr && text->is_string()) { out.characters += utf8_code_points(text->text); }
                    }
                }
            }
        }

        // 3. vLLM's per-image limit (the encoder cache: an image's [IMG] tokens), then this engine's per-prompt Vision
        //    budget, the bound every processor enforces and the media cache's live bytes are sized for (a Pixtral
        //    token's payload, 4 x 588 bf16, is below a Qwen token's).
        std::uint64_t planned = 0;
        for (const fi::mistral::ImageGrid& grid : served_grids) {
            const std::uint64_t tokens =
                static_cast<std::uint64_t>(grid.width_tokens) * static_cast<std::uint64_t>(grid.height_tokens);
            if (tokens > inkling_max_image_tokens) {
                throw fi::inkling::RequestError(fi::inkling::image_too_large_message(tokens, inkling_max_image_tokens));
            }
            planned += tokens;
        }
        if (planned > processor.max_vision_tokens) {
            throw fi::ProcessorError(fi::ProcessorErrorKind::BudgetExceeded, "vision tokens exceed processor budget");
        }
        out.vision_tokens = planned;
        out.raw_patches   = planned * fi::pixtral::kPatchesPerToken;

        // 4. Decode and payload for every image at once on the media cache's workers (single-flight by content), as
        //    the Inkling path does: a failure stops the others and waits for them before it is thrown.
        if (with_media && !images.empty()) {
            const auto decoding = Clock::now();
            fi::MediaPreparationPermit permit = media_cache->acquire_request(control);
            std::atomic<bool> stop{false};
            const PreparationControl worker_control{
                .deadline     = control.deadline,
                .cancellation = CancellationView([&stop] { return stop.load(std::memory_order_relaxed); }),
                .prefix_cache_scope = control.prefix_cache_scope,
            };
            const media::decode::Policy policy{
                .max_bytes                = processor.max_encoded_media_bytes,
                .max_decoded_pixels       = processor.max_decoded_pixels,
                .max_decoded_video_pixels = processor.max_decoded_video_pixels,
                .checkpoint               = [&worker_control] { fi::check_preparation_control(worker_control); },
            };
            std::vector<fi::PendingMedia> pending;
            pending.reserve(images.size());
            std::exception_ptr failure;
            for (std::size_t k = 0; k < images.size(); ++k) {
                const std::span<const std::uint8_t> bytes = images[k]->bytes;
                const fi::Sha256Digest digest             = digests[k];
                const fi::mistral::ImageGrid expected     = served_grids[k];
                try {
                    pending.push_back(media_cache->begin_prepare(
                        fi::MediaCacheKey{.digest = digest, .modality = fi::Modality::Image}, worker_control,
                        [this, bytes, digest, expected, &policy, &worker_control]() {
                            const fi::inkling::DecodedImage image =
                                fi::inkling::decode_image(bytes, policy, fi::inkling::DecodePath::Served);
                            const fi::pixtral::TokenGrid grid = fi::pixtral::image_to_num_tokens(image.width, image.height);
                            if (grid.width_tokens != expected.width_tokens || grid.height_tokens != expected.height_tokens) {
                                // The prompt was rendered from the header's size.
                                throw std::invalid_argument("Failed to load image: its pixels are " +
                                                            std::to_string(image.width) + "x" +
                                                            std::to_string(image.height) +
                                                            ", not the size its header states");
                            }
                            auto payload = media_cache->allocate_payload(
                                static_cast<std::size_t>(grid.patches()) * fi::pixtral::kPatchFeatures, worker_control);
                            fi::pixtral::write_patches_merge(image.rgb, image.width, image.height, grid,
                                                             payload->mutable_span());
                            fi::VisionItem item;
                            item.modality = fi::Modality::Image;
                            // In 14 px patches, as every Vision item's grid: 2 x 2 of them per [IMG] token.
                            item.grid = {1, grid.height_tokens * fi::pixtral::kMergeSize,
                                         grid.width_tokens * fi::pixtral::kMergeSize};
                            item.patch_count    = static_cast<std::size_t>(grid.patches());
                            item.content_digest = digest;
                            return fi::PreparedMedia{std::move(item), std::move(payload)};
                        }));
                } catch (...) {
                    failure = std::current_exception();
                    stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            std::size_t patch_cursor = 0;
            for (std::size_t k = 0; k < pending.size(); ++k) {
                fi::PendingMedia& flight = pending[k];
                fi::PreparedMedia prepared;
                try {
                    prepared = media_cache->await(flight, failure ? PreparationControl{} : control, out.cache);
                } catch (...) {
                    if (!failure) {
                        failure = std::current_exception();
                        stop.store(true, std::memory_order_relaxed);
                    }
                    // The builder borrows this frame: wait for it to stop before leaving.
                    fi::MediaCacheRequestStats discarded;
                    try {
                        (void)media_cache->await(flight, {}, discarded);
                    } catch (...) {}
                    continue;
                }
                if (failure) { continue; }
                fi::VisionItem item = prepared.item;
                item.patch_begin    = patch_cursor;
                patch_cursor += item.patch_count;
                // One span per row of [IMG] tokens (the row's [IMG_BREAK] / the last [IMG_END] carry no embedding),
                // where vLLM found this image.
                const fi::mistral::ImageGrid& grid = served_grids[k];
                item.token_spans.clear();
                for (int row = 0; row < grid.height_tokens; ++row) {
                    item.token_spans.push_back(fi::TokenSpan{
                        starts[k] + static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width_tokens + 1),
                        static_cast<std::size_t>(grid.width_tokens)});
                }
                out.patch_bytes += prepared.payload->patch_elements * sizeof(std::uint16_t);
                out.media_bytes += images[k]->bytes.size();
                out.items.push_back(std::move(item));
                out.payloads.push_back(std::move(prepared.payload));
            }
            if (failure) {
                try {
                    std::rethrow_exception(failure);
                } catch (const media::decode::Error& error) {
                    // A decode budget (pixels, bytes) is the client's: the same refusal as the other processors'.
                    throw fi::ProcessorError(fi::ProcessorErrorKind::BudgetExceeded, error.what());
                }
            }
            permit.reset();
            out.media_seconds += std::chrono::duration<double>(Clock::now() - decoding).count();
        }

        if (options.add_generation_prompt && !out.ids.empty()) {
            // As the Qwen4 path: the prompt's end is where the reply is replayed from (a completed turn renders as
            // the model wrote it, `[THINK]...[/THINK]answer</s>`); without preserved reasoning the next turn shares
            // the prompt up to where it re-renders this turn.
            std::uint32_t frontier = static_cast<std::uint32_t>(out.ids.size());
            RewriteCheckpointKind kind = RewriteCheckpointKind::ResponseReplay;
            if (!options.preserve_thinking) {
                frontier = 0;
                kind     = RewriteCheckpointKind::TurnClosure;
                try {
                    PyValue next = messages;
                    const auto message = [](const char* role, const char* content) {
                        PyValue m = PyValue::object();
                        m.set("role", PyValue::from_string(role));
                        m.set("content", PyValue::from_string(content));
                        return m;
                    };
                    PyValue reply = message("assistant", "cache boundary answer");
                    reply.set("reasoning_content", PyValue::from_string("cache boundary reasoning"));
                    next.items.push_back(std::move(reply));
                    next.items.push_back(message("user", "cache boundary next question"));
                    const std::vector<int> future =
                        mistral_ids(next, tools ? &*tools : nullptr, encode_options, rendered_grids);
                    frontier = static_cast<std::uint32_t>(
                        std::mismatch(out.ids.begin(), out.ids.end(), future.begin(), future.end()).first -
                        out.ids.begin());
                } catch (const std::exception&) {
                    // A conversation the hypothetical turn cannot extend still renders; it just leaves no boundary.
                }
            }
            if (frontier > 0) { out.rewrite_checkpoint = RewriteCheckpointSpec{.kind = kind, .frontier = frontier}; }
        }
        return out;
    }

    /// Renders the conversation with whichever renderer this checkpoint's template
    /// belongs to. Both prepare() and count_tokens() come through here: rendering in
    /// two places is how counting a prompt came to throw for every artifact whose
    /// template this family does not reproduce by hand.
    [[nodiscard]] fi::RenderedChat render_chat(const std::vector<fi::ChatMessage>& messages,
                                               const PromptOptions& options) const {
        if (!tokenizer->renders_chat_template()) {
            return chat_template.render(messages, render_options(options));
        }
        // A checkpoint whose template this family does not reproduce by hand is
        // rendered by the tokenizer, from the artifact's own Jinja.
        const auto structured_messages = [this](const std::vector<fi::ChatMessage>& values) {
            return structured_chat_messages(values, /*developer_as_sent=*/false);
        };
        const auto variables = template_variables(options);
        fi::RenderedChat rendered;
        rendered.text = tokenizer->render_chat_template_json(structured_messages(messages).dump(),
            options.tool_jsons, options.add_generation_prompt, variables);
        if (options.add_generation_prompt && !rendered.text.empty()) {
            rendered.rewrite_checkpoint = fi::RewriteCheckpointByteSpec{
                .kind = RewriteCheckpointKind::ResponseReplay, .offset = rendered.text.size()};
            if (!options.preserve_thinking) {
                // Ask the actual template where the current turn stops being a
                // stable prefix after a new user arrives. This also handles
                // templates outside the hand-written digest allowlist.
                std::vector<fi::ChatMessage> next_turn;
                next_turn.reserve(messages.size() + 2);
                for (const auto& message : messages) {
                    fi::ChatMessage copy{.role = message.role, .parts = {},
                        .reasoning_content = message.reasoning_content,
                        .tool_calls = message.tool_calls, .tool_call_id = message.tool_call_id,
                        .has_reasoning_content = message.has_reasoning_content};
                    // Rendering needs media placeholders, not another copy of
                    // potentially large image/video payloads.
                    for (const auto& part : message.parts) {
                        copy.parts.push_back(fi::ChatPart{.kind = part.kind, .text = part.text});
                    }
                    next_turn.push_back(std::move(copy));
                }
                next_turn.push_back(fi::ChatMessage{.role = ChatRole::Assistant,
                    .parts = {fi::ChatPart::text_part("cache boundary answer")},
                    .reasoning_content = "cache boundary reasoning"});
                next_turn.push_back(fi::ChatMessage{.role = ChatRole::User,
                    .parts = {fi::ChatPart::text_part("cache boundary next question")}});
                try {
                    const auto future = tokenizer->render_chat_template_json(
                        structured_messages(next_turn).dump(), options.tool_jsons, true, variables);
                    auto common = static_cast<std::size_t>(std::mismatch(
                        rendered.text.begin(), rendered.text.end(), future.begin(), future.end()).first -
                        rendered.text.begin());
                    while (common > 0 && common < rendered.text.size() &&
                           (static_cast<unsigned char>(rendered.text[common]) & 0xc0) == 0x80) { --common; }
                    rendered.rewrite_checkpoint = common > 0
                        ? std::optional(fi::RewriteCheckpointByteSpec{
                            .kind = RewriteCheckpointKind::TurnClosure,
                            .offset = static_cast<std::size_t>(common), .require_exact_tokens = false})
                        : std::nullopt;
                } catch (const std::exception&) {
                    // A template can reject the hypothetical turn while accepting
                    // this request. Its exact prompt can still be replayed.
                }
            }
        }
        return rendered;
    }

    fi::CompiledChatTemplate chat_template;
    std::shared_ptr<const fi::Tokenizer> tokenizer;
    fi::ProcessorOptions processor;
    std::shared_ptr<fi::MediaPreprocessCache> media_cache;
    StopPolicy defaults;
    /// What the loaded template can actually be asked for. The hand-written
    /// templates state it; an artifact's own Jinja is asked, by rendering it.
    PromptCapabilities capabilities;
    fi::ReasoningSyntax reasoning;
    bool preserves_thinking = false;
    /// The artifact's template has a developer role of its own (see consolidate_system_messages).
    bool supports_developer_role = false;
    /// Inkling-2's framing tokens when this checkpoint renders natively (PromptCapabilities::inkling2_chat).
    std::optional<fi::inkling::SpecialTokens> inkling;
    /// Qwen4: prompts come from the checkpoint encoder's port (PromptCapabilities::qwen4_native_chat).
    bool qwen4_native = false;
    /// Mistral (tekken v11+, no template): the control tokens; prompts come from mistral_render.h.
    std::optional<fi::mistral::SpecialTokens> mistral;
    bool vision_enabled = true;
    /// Inkling-2 (vision): vLLM's per-prompt image count, 0 when vision is off (vLLM at image limit 0), and the
    /// per-image token cap.
    std::uint64_t inkling_image_limit      = 0;
    std::uint64_t inkling_max_image_tokens = fi::inkling::kDefaultMaxImageTokens;
    fi::inkling::DecodePath inkling_decode_path = fi::inkling::DecodePath::Served;
    /// Whether anything was compiled above. A checkpoint with no template is a base model, and
    /// only the raw-prompt path can serve it.
    bool has_chat_template = true;
};

class OutputSession::Impl {
public:
    Impl(std::shared_ptr<const fi::Tokenizer> tokenizer_, StopPolicy policy_, OutputOptions output,
         bool starts_in_reasoning, fi::ReasoningSyntax reasoning)
        : tokenizer(std::move(tokenizer_)), policy(std::move(policy_)),
          preserve_special(output.raw || output.preserve_special_tokens),
          report_token_ids(output.report_token_ids) {
        state.reasoning_delimiters = output.reasoning_delimiters;
        state.in_reasoning = starts_in_reasoning && !output.raw && !output.structured;
        // The raw path publishes the stream as the model wrote it, markers included, so it
        // is given no pair to act on.
        if (!output.raw && !output.structured) {
            if (reasoning.muse_glimmer) { preserve_special = true; state.in_reasoning = false; }
            state.reasoning = std::move(reasoning);
        }
        // `preview_state` is assigned from `state` wholesale before it is fed, so it inherits
        // both the pair and the channel without being told.
    }

    std::shared_ptr<const fi::Tokenizer> tokenizer;
    StopPolicy policy;
    bool preserve_special = false;
    /// OutputOptions::report_token_ids: each preview also publishes the ids it accepted (stop token excluded).
    bool report_token_ids = false;
    DecoderState state;
    DecoderState preview_state;
    PublishedOutput preview_output;
    bool preview_ready = false;
    /// policy.thinking_guard.loop: fed every thought token as it is previewed (thinking_loop.h).
    ThinkingLoopDetector thinking_loop;
};

std::span<const std::int32_t> PreparedPromptData::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != token_ids.size() * 3) {
        throw std::out_of_range("invalid prepared-prompt position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * token_ids.size(), token_ids.size());
}

PreparedPrompt::PreparedPrompt() noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;

PreparedPrompt PreparedPrompt::clone() const {
    return data_ ? PreparedPrompt(std::make_unique<PreparedPromptData>(*data_)) : PreparedPrompt();
}

PreparedPrompt PreparedPrompt::with_suffix(std::span<const TokenId> suffix) const {
    if (!data_) { throw std::logic_error("prepared prompt is empty"); }
    if (suffix.empty()) { return clone(); }
    const std::size_t old_count = data_->token_ids.size();
    const std::size_t count = old_count + suffix.size();
    if (count < old_count || count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::int64_t>(count) + data_->rope_delta > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("continued prompt positions exceed int32");
    }
    if (std::any_of(suffix.begin(), suffix.end(), [](TokenId token) { return token < 0; })) {
        throw std::invalid_argument("continued prompt tokens must be nonnegative");
    }
    auto result = std::make_unique<PreparedPromptData>(*data_);
    result->token_ids.insert(result->token_ids.end(), suffix.begin(), suffix.end());
    result->token_types.resize(count, 0);
    result->positions.resize(count * 3);
    for (int axis = 0; axis < 3; ++axis) {
        const auto old_axis = data_->position_axis(axis);
        std::copy(old_axis.begin(), old_axis.end(), result->positions.begin() + axis * count);
        for (std::size_t i = old_count; i < count; ++i) {
            result->positions[axis * count + i] = static_cast<std::int32_t>(
                static_cast<std::int64_t>(i) + data_->rope_delta);
        }
    }
    // Chat rewrite checkpoints describe the original rendering, not this raw continuation.
    result->identity = {.reusable = false, .prefix_cache_scope = data_->identity.prefix_cache_scope};
    return PreparedPrompt(std::move(result));
}

PreparedPrompt PreparedPrompt::with_continuation(std::span<const TokenId> generated) const {
    PreparedPrompt out = with_suffix(generated);
    // Unlike a raw suffix, generated tokens are exactly what the request's own sequence holds
    // after its prompt (ResidentPrefixIdentity::append_generated), so its identity still holds.
    out.data_->identity = data_->identity;
    return out;
}

PreparedPrompt PreparedPrompt::with_answer_continuation(std::span<const TokenId> tokens) const {
    PreparedPrompt out              = with_continuation(tokens);
    out.data_->starts_in_reasoning = false;
    out.data_->answer_continuation = true;
    return out;
}
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    return PromptSummary{.prompt_tokens     = checked_token_count(data_->token_ids.size()),
                         .has_media         = data_->has_media(),
                         .prompt_characters = data_->prompt_characters};
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    if (data_ == nullptr) { return {}; }
    const PrepareStats& stats = data_->prepare;
    return PromptPreparationStats{
        .seconds                       = stats.seconds,
        .media_preprocess_seconds      = stats.media_preprocess_seconds,
        .media_preprocess_work_seconds = stats.media_preprocess_work_seconds,
        .tokenize_seconds              = stats.tokenize_seconds,
        .media_items                   = stats.media_items,
        .media_bytes                   = stats.media_bytes,
        .raw_patches                   = stats.raw_patches,
        .vision_tokens                 = stats.vision_tokens,
        .patch_bytes                   = stats.patch_bytes,
        .media_cache_hits              = stats.media_cache_hits,
        .media_cache_misses            = stats.media_cache_misses,
        .media_singleflight_waits      = stats.media_singleflight_waits,
        .built_patch_bytes             = stats.built_patch_bytes,
        .reused_patch_bytes            = stats.reused_patch_bytes,
    };
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

PublishedOutput::PublishedOutput(PublishedOutput&& other) noexcept
    : values_(std::move(other.values_)), overflow_(std::move(other.overflow_)),
      size_(std::exchange(other.size_, 0)) {}

PublishedOutput& PublishedOutput::operator=(PublishedOutput&& other) noexcept {
    if (this != &other) {
        values_ = std::move(other.values_);
        overflow_ = std::move(other.overflow_);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void PublishedOutput::clear() noexcept {
    for (auto& value : *this) { value = {}; }
    overflow_.clear();
    size_ = 0;
}

void PublishedOutput::push_back(OutputDelta value) {
    if (size_ < values_.size()) {
        values_[size_] = std::move(value);
    } else {
        if (size_ == values_.size()) {
            overflow_.reserve(values_.size() * 2);
            for (auto& previous : values_) { overflow_.push_back(std::move(previous)); }
        }
        overflow_.push_back(std::move(value));
    }
    ++size_;
}

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

runtime::OutputDecision OutputSession::preview(std::span<const TokenId> tokens,
                                               std::uint32_t budget_remaining,
                                               FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }

    impl_->preview_state = impl_->state;
    impl_->preview_output.clear();

    const auto complete = [&](std::uint32_t count, FinishReason reason) {
        if (impl_->report_token_ids) {
            // The ids the round accepted, as the reply's text has them: a stop token is not part of it.
            const std::size_t kept = reason == FinishReason::StopToken && count != 0 ? count - 1 : count;
            if (kept != 0) {
                impl_->preview_output.push_back(
                    OutputDelta{.token_ids = std::vector<TokenId>(tokens.begin(), tokens.begin() + kept)});
            }
        }
        impl_->preview_ready = true;
        return runtime::OutputDecision{.accepted_tokens = count, .finish_reason = reason};
    };

    const ThinkingGuard& guard = impl_->policy.thinking_guard;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::uint32_t count = static_cast<std::uint32_t>(index + 1);
        const TokenId token       = tokens[index];
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("generated token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }

        const bool was_in_reasoning = impl_->preview_state.in_reasoning;
        if (was_in_reasoning) {
            ++impl_->preview_state.reasoning_tokens;
            if (guard.loop) { (void)impl_->thinking_loop.push(token); }
        }

        const bool stop_token =
            std::find(impl_->policy.token_ids.begin(), impl_->policy.token_ids.end(), token) !=
            impl_->policy.token_ids.end();
        DecoderState before_state;
        PublishedOutput before_output;
        if (stop_token && !impl_->policy.publish_stop_token) {
            before_state  = impl_->preview_state;
            before_output = impl_->preview_output;
        }

        StopMatch match;
        // A marker's special tokens are decoded even where specials are skipped, so the stream
        // can split on the marker (and drop it) rather than publish what is left of it.
        const auto& markers = impl_->preview_state.reasoning.marker_tokens;
        const bool marker = std::find(markers.begin(), markers.end(), token) != markers.end();
        const std::string bytes =
            impl_->tokenizer->decode_token_bytes(token, !impl_->preserve_special && !marker);
        auto& state = impl_->preview_state;
        const auto& delimiters = state.reasoning_delimiters;
        const bool expected_delimiter = delimiters && token == (*delimiters)[state.in_reasoning ? 1 : 0];
        // A bounded chat can receive a second, dedicated close after the first span closed.
        // Consume it without switching channels. Ordinary pieces still publish literal markup.
        const bool repeated_close = delimiters && !state.in_reasoning && state.has_closed_reasoning &&
                                    token == (*delimiters)[1];
        if (expected_delimiter || repeated_close) {
            if (!state.utf8_pending.empty()) {
                state.utf8_pending.clear();
                feed_decoded_text(state, "\xef\xbf\xbd", impl_->policy, impl_->preview_output, count, &match);
            }
            if (expected_delimiter) {
                close_channel(state, state.in_reasoning ? OutputChannel::Reasoning : OutputChannel::Content,
                              impl_->preview_output);
                state.has_closed_reasoning |= state.in_reasoning;
                state.strip_content_leading = state.in_reasoning;
                state.in_reasoning = !state.in_reasoning;
            }
        } else {
            feed_token_bytes(state, bytes, impl_->policy, impl_->preview_output, count, &match);
        }
        // The thought's own tokens: read inside it, not the token that completed its close marker, not a stop token.
        if (was_in_reasoning && state.in_reasoning && !stop_token) { ++state.thought_tokens; }

        if (match.found) {
            impl_->preview_state  = terminal_state(std::move(impl_->preview_state));
            impl_->preview_state.matched_stop_index = match.declaration_order;
            impl_->preview_output = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }

        if (stop_token) {
            if (!impl_->policy.publish_stop_token) {
                impl_->preview_state  = std::move(before_state);
                impl_->preview_output = std::move(before_output);
            }
            terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
            return complete(count, FinishReason::StopToken);
        }
    }

    const auto count = static_cast<std::uint32_t>(tokens.size());
    // The guard takes the round whole and ends a thought that is still open at its end; one that
    // closed in this round goes on to answer by itself. A round that ends inside a code point or
    // on what may be the start of the close marker waits for the next, so the thought is cut
    // cleanly and is not cut while the model is closing it.
    const DecoderState& end = impl_->preview_state;
    const bool guard_trips  = end.in_reasoning && end.utf8_pending.empty() && end.think_marker_pending.empty() &&
                             ((guard.token_limit != 0 && end.reasoning_tokens >= guard.token_limit) ||
                              (guard.loop && impl_->thinking_loop.looping()));
    if (guard_trips) {
        terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
        return complete(count, FinishReason::ThinkingGuard);
    }
    if (tokens.size() == budget_remaining) {
        terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
        return complete(count, limit_reason);
    }
    return complete(count, FinishReason::None);
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    impl_->preview_state = impl_->state;
    impl_->preview_output.clear();
    terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, 0);
    impl_->preview_ready = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() noexcept {
    if (impl_ == nullptr || !impl_->preview_ready) { std::terminate(); }
    using std::swap;
    swap(impl_->state, impl_->preview_state);
    PublishedOutput output = std::move(impl_->preview_output);
    impl_->preview_output.clear();
    impl_->preview_ready = false;
    return output;
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.reasoning_tokens : 0;
}

std::uint32_t OutputSession::thought_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.thought_tokens : 0;
}

std::string_view OutputSession::matched_stop_string() const noexcept {
    if (impl_ == nullptr || !impl_->state.matched_stop_index) { return {}; }
    return impl_->policy.strings[*impl_->state.matched_stop_index].text;
}

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

Frontend make_frontend(const FrontendResources& resources, FrontendOptions options) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, true, options));
}

Frontend FrontendTestAccess::create_component(const FrontendResources& resources,
                                              bool vision_enabled) {
    FrontendOptions options;
    options.vision_enabled = vision_enabled;
    options.max_context    = static_cast<std::uint32_t>(kMaximumVisionTokens);
    return Frontend(std::make_shared<const Frontend::Impl>(resources, false, options));
}

Frontend FrontendTestAccess::create_component_with(const FrontendResources& resources,
                                                   const FrontendOptions& options) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, false, options));
}

const PreparedPromptData& PreparedPromptAccess::view(const PreparedPrompt& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

void PreparedPromptAccess::set_prefix_cache_scope(PreparedPrompt& prompt, std::string scope) {
    if (!prompt.data_) { throw std::invalid_argument("prepared prompt is empty"); }
    auto& prepared = prompt.data_->identity.prefix_cache_scope;
    if (!prepared.empty() && prepared != scope) {
        throw std::invalid_argument("request prefix scope differs from its prepared prompt");
    }
    prepared = std::move(scope);
}

PreparedPromptData PreparedPromptAccess::take(PreparedPrompt&& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    auto data = std::move(prompt.data_);
    return std::move(*data);
}

void FrontendTestAccess::check_tokenizer_config(const FrontendResources& resources) {
    // Qualified: unqualified lookup from a member body finds the declaration in
    // the class before the file-local function, and would recurse.
    sinfer::family::validate_tokenizer_config(resources);
}

std::vector<int> FrontendTestAccess::encode_with(const FrontendResources& resources,
                                                std::string_view text) {
    frontend_internal::TokenizerResources sources;
    sources.tokenizer_json        = resources.tokenizer_json;
    sources.tokenizer_config_json = resources.tokenizer_config_json;
    sources.generation_config_json = resources.generation_config_json;
    sources.chat_template_jinja   = resources.chat_template_jinja;
    frontend_internal::Tokenizer tokenizer(sources);
    return tokenizer.encode(text, {});
}

const PreparedPromptData& FrontendTestAccess::inspect(const PreparedPrompt& prompt) {
    return PreparedPromptAccess::view(prompt);
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const auto start                      = Clock::now();
    if (impl_->inkling) {
        auto prepared               = std::make_unique<PreparedPromptData>();
        PreparedPromptData& result  = *prepared;
        result.uses_chat_template   = true;
        Impl::InklingPrompt inkling;
        try {
            inkling = impl_->prepare_inkling(input, control);
        } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        result.prepare.tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - start).count() - inkling.media_seconds;
        fi::check_preparation_control(control, "tokenization");
        result.token_ids.assign(inkling.ids.begin(), inkling.ids.end());
        // Plain 1-D positions on all three axes (the decoder has no M-RoPE); image pads are typed as image tokens.
        assign_text_positions(result);
        (void)checked_token_count(result.token_ids.size());
        if (!inkling.items.empty()) {
            for (const fi::VisionItem& item : inkling.items) {
                for (const fi::TokenSpan& span : item.token_spans) {
                    std::fill_n(result.token_types.begin() + static_cast<std::ptrdiff_t>(span.begin), span.count,
                                static_cast<std::uint8_t>(fi::Modality::Image));
                }
            }
            result.media_payloads = std::move(inkling.payloads);
            result.vision_items.reserve(inkling.items.size());
            for (fi::VisionItem& item : inkling.items) { result.vision_items.push_back(convert_vision_item(std::move(item))); }
            result.prepare.media_items              = result.vision_items.size();
            result.prepare.media_bytes              = inkling.media_bytes;
            result.prepare.raw_patches              = inkling.vision_tokens * fi::inkling::kPatchesPerToken;
            result.prepare.vision_tokens            = inkling.vision_tokens;
            result.prepare.patch_bytes              = inkling.patch_bytes;
            result.prepare.media_cache_hits         = inkling.cache.hits;
            result.prepare.media_cache_misses       = inkling.cache.misses;
            result.prepare.media_singleflight_waits = inkling.cache.singleflight_waits;
            result.prepare.built_patch_bytes        = inkling.cache.built_patch_bytes;
            result.prepare.reused_patch_bytes       = inkling.cache.reused_patch_bytes;
            result.prepare.media_preprocess_seconds = inkling.media_seconds;
            result.prepare.media_preprocess_work_seconds = inkling.cache.build_seconds;
        }
        if (inkling.turn_closure > 0) {
            result.identity.rewrite_checkpoint =
                RewriteCheckpointSpec{.kind = RewriteCheckpointKind::TurnClosure, .frontier = inkling.turn_closure};
        }
        result.identity.prefix_cache_scope = control.prefix_cache_scope;
        result.identity.reusable   = true;
        // The model writes `<|message_model|><|content_thinking|>` itself: a prompt never ends in a thought.
        result.starts_in_reasoning = false;
        result.prepare.seconds     = std::chrono::duration<double>(Clock::now() - start).count();
        return PreparedPrompt(std::move(prepared));
    }
    if (impl_->mistral) {
        auto prepared              = std::make_unique<PreparedPromptData>();
        PreparedPromptData& result = *prepared;
        result.uses_chat_template  = true;
        Impl::MistralPrompt mistral;
        try {
            mistral = impl_->prepare_mistral(input, control);
        } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        result.prepare.tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - start).count() - mistral.media_seconds;
        fi::check_preparation_control(control, "tokenization");
        result.prompt_characters           = mistral.characters;
        result.token_ids.assign(mistral.ids.begin(), mistral.ids.end());
        result.identity.rewrite_checkpoint = mistral.rewrite_checkpoint;
        // Plain 1-D positions on all three axes (the decoder has no M-RoPE); [IMG] tokens are typed as image tokens.
        assign_text_positions(result);
        (void)checked_token_count(result.token_ids.size());
        if (!mistral.items.empty()) {
            for (const fi::VisionItem& item : mistral.items) {
                for (const fi::TokenSpan& span : item.token_spans) {
                    std::fill_n(result.token_types.begin() + static_cast<std::ptrdiff_t>(span.begin), span.count,
                                static_cast<std::uint8_t>(fi::Modality::Image));
                }
            }
            result.media_payloads = std::move(mistral.payloads);
            result.vision_items.reserve(mistral.items.size());
            for (fi::VisionItem& item : mistral.items) { result.vision_items.push_back(convert_vision_item(std::move(item))); }
            result.prepare.media_items              = result.vision_items.size();
            result.prepare.media_bytes              = mistral.media_bytes;
            result.prepare.raw_patches              = mistral.raw_patches;
            result.prepare.vision_tokens            = mistral.vision_tokens;
            result.prepare.patch_bytes              = mistral.patch_bytes;
            result.prepare.media_cache_hits         = mistral.cache.hits;
            result.prepare.media_cache_misses       = mistral.cache.misses;
            result.prepare.media_singleflight_waits = mistral.cache.singleflight_waits;
            result.prepare.built_patch_bytes        = mistral.cache.built_patch_bytes;
            result.prepare.reused_patch_bytes       = mistral.cache.reused_patch_bytes;
            result.prepare.media_preprocess_seconds = mistral.media_seconds;
            result.prepare.media_preprocess_work_seconds = mistral.cache.build_seconds;
        }
        result.identity.prefix_cache_scope = control.prefix_cache_scope;
        result.identity.reusable           = true;
        // The model writes `[THINK]` itself: a prompt never ends in a thought.
        result.starts_in_reasoning         = false;
        result.prepare.seconds             = std::chrono::duration<double>(Clock::now() - start).count();
        return PreparedPrompt(std::move(prepared));
    }
    if (impl_->qwen4_native) {
        auto prepared              = std::make_unique<PreparedPromptData>();
        PreparedPromptData& result = *prepared;
        result.uses_chat_template  = true;
        Impl::Qwen4Prompt qwen4    = impl_->prepare_qwen4(input, control);
        result.prepare.tokenize_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        fi::check_preparation_control(control, "tokenization");
        result.prompt_characters           = qwen4.characters;
        if (qwen4.media) {
            // As the template path's media prompt: the expanded ids, their (temporal, height, width) positions,
            // the prepared patches and items.
            fi::ProcessedInput& processed = *qwen4.media;
            result.token_ids.assign(processed.input_ids.begin(), processed.input_ids.end());
            result.token_types    = std::move(processed.token_types);
            result.positions      = std::move(processed.positions);
            result.rope_delta     = processed.rope_delta;
            result.media_payloads = std::move(processed.media_payloads);
            result.vision_items.reserve(processed.vision_items.size());
            for (fi::VisionItem& item : processed.vision_items) {
                result.vision_items.push_back(convert_vision_item(std::move(item)));
            }
            result.prepare.media_items              = processed.stats.media_items;
            result.prepare.media_bytes              = processed.stats.media_bytes;
            result.prepare.raw_patches              = processed.stats.raw_patches;
            result.prepare.vision_tokens            = processed.stats.vision_tokens;
            result.prepare.attention_pairs          = processed.stats.attention_pairs;
            result.prepare.patch_bytes              = processed.stats.patch_bytes;
            result.prepare.media_cache_hits         = processed.stats.media_cache_hits;
            result.prepare.media_cache_misses       = processed.stats.media_cache_misses;
            result.prepare.media_singleflight_waits = processed.stats.media_singleflight_waits;
            result.prepare.built_patch_bytes        = processed.stats.built_patch_bytes;
            result.prepare.reused_patch_bytes       = processed.stats.reused_patch_bytes;
            result.prepare.media_preprocess_seconds = processed.stats.media_preprocess_seconds;
            result.prepare.media_preprocess_work_seconds = processed.stats.media_preprocess_work_seconds;
            result.identity.rewrite_checkpoint = processed.rewrite_checkpoint;
        } else {
            result.token_ids.assign(qwen4.ids.begin(), qwen4.ids.end());
            result.identity.rewrite_checkpoint = qwen4.rewrite_checkpoint;
            assign_text_positions(result);
        }
        (void)checked_token_count(result.token_ids.size());
        result.identity.prefix_cache_scope = control.prefix_cache_scope;
        result.identity.reusable           = true;
        result.starts_in_reasoning         = qwen4.opens_reasoning;
        result.prepare.seconds             = std::chrono::duration<double>(Clock::now() - start).count();
        return PreparedPrompt(std::move(prepared));
    }
    const PromptOptions options           = input.options;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    if (impl_->tokenizer->renders_chat_template()) {
        // Rejects unsupported retention before media work. Past turns' reasoning is not
        // stripped here: the artifact's template decides what of it to render, as it does
        // under vLLM and transformers (Surogate3.7's keeps every turn's, Qwen3.5's drops the
        // turns before the last user message).
        (void)impl_->template_variables(options);
    }
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }

    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.uses_chat_template = true;
    // A template with no reasoning turn never starts in one, whatever the request
    // asked for: its capabilities are what the artifact can actually do.
    bool opens_reasoning = options.add_generation_prompt && options.enable_thinking &&
                           impl_->capabilities.enable_thinking;
    if (has_media) {
        fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                                impl_->media_cache);
        fi::ProcessedInput processed;
        try {
            std::optional<fi::RenderedChat> rendered;
            if (impl_->tokenizer->renders_chat_template() && !impl_->processor.lfm2_vl && !(impl_->processor.gemma.version || impl_->processor.gemma.muse_glimmer)) {
                rendered = impl_->render_chat(messages, options);
                opens_reasoning = options.add_generation_prompt &&
                    fi::prompt_opens_reasoning(rendered->text, impl_->reasoning.open);
                result.prompt_characters = utf8_code_points(rendered->text);
            }
            auto media_options = render_options(options);
            media_options.template_variables = impl_->template_variables(options);
            processed = processor.process(std::move(messages), media_options, control,
                                          std::move(rendered));
            if (impl_->tokenizer->renders_chat_template() && (impl_->processor.lfm2_vl || impl_->processor.gemma.version || impl_->processor.gemma.muse_glimmer)) {
                opens_reasoning = options.add_generation_prompt && fi::prompt_opens_reasoning(
                    impl_->tokenizer->decode(processed.input_ids),impl_->reasoning.open);
            }
        } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        result.token_ids.assign(processed.input_ids.begin(), processed.input_ids.end());
        result.token_types    = std::move(processed.token_types);
        result.positions      = std::move(processed.positions);
        result.rope_delta     = processed.rope_delta;
        result.media_payloads = std::move(processed.media_payloads);
        result.vision_items.reserve(processed.vision_items.size());
        for (fi::VisionItem& item : processed.vision_items) {
            result.vision_items.push_back(convert_vision_item(std::move(item)));
        }
        result.prepare.media_items              = processed.stats.media_items;
        result.prepare.media_bytes              = processed.stats.media_bytes;
        result.prepare.raw_patches              = processed.stats.raw_patches;
        result.prepare.vision_tokens            = processed.stats.vision_tokens;
        result.prepare.attention_pairs          = processed.stats.attention_pairs;
        result.prepare.patch_bytes              = processed.stats.patch_bytes;
        result.prepare.media_cache_hits         = processed.stats.media_cache_hits;
        result.prepare.media_cache_misses       = processed.stats.media_cache_misses;
        result.prepare.media_singleflight_waits = processed.stats.media_singleflight_waits;
        result.prepare.built_patch_bytes        = processed.stats.built_patch_bytes;
        result.prepare.reused_patch_bytes       = processed.stats.reused_patch_bytes;
        result.prepare.media_preprocess_seconds = processed.stats.media_preprocess_seconds;
        result.prepare.media_preprocess_work_seconds =
            processed.stats.media_preprocess_work_seconds;
        result.prepare.tokenize_seconds    = processed.stats.tokenize_seconds;
        result.identity.rewrite_checkpoint = processed.rewrite_checkpoint;
    } else {
        // `SUROGATE_SERVE_RAW_PROMPT`: a lone text-only user message is the prompt itself, no
        // template around it. Measurement only -- it is how a perplexity run scores raw text
        // the way llama-perplexity does, since a chat turn changes what the model predicts.
        //
        // Decided *before* rendering, not after. Rendering a chat is what throws "No chat
        // template loaded", and a base model -- `google/gemma-4-12B` is one -- has no template
        // by definition. Asking for the raw prompt and then failing to render the template it
        // is bypassing left exactly the checkpoints this flag exists to measure unmeasurable.
        static const bool raw_prompt = std::getenv("SUROGATE_SERVE_RAW_PROMPT") != nullptr;
        const bool raw_single =
            raw_prompt && messages.size() == 1 && messages.front().role == ChatRole::User;
        fi::RenderedChat rendered;
        if (raw_single) {
            result.uses_chat_template = false;
            rendered.text = messages.front().rendered_content();
        } else {
            rendered = impl_->render_chat(messages, options);
        }
        // The artifact's own template is not reproduced here, so what it did with the
        // request is read off the prompt it produced: a prompt that ends inside
        // `<think>` hands the model an open reasoning turn, whatever the template's
        // vocabulary for asking. GLM-5.3-Flash always opens one and was answering
        // with its reasoning in `content` because this was assumed instead.
        if (impl_->tokenizer->renders_chat_template()) {
            opens_reasoning = options.add_generation_prompt &&
                              fi::prompt_opens_reasoning(rendered.text, impl_->reasoning.open);
        }
        result.prompt_characters    = utf8_code_points(rendered.text);
        const auto tokenize_started = Clock::now();
        fi::EncodedChat encoded     = fi::encode_rendered_chat(*impl_->tokenizer, rendered, control.prefix_cache_scope);
        result.prepare.tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - tokenize_started).count();
        fi::check_preparation_control(control, "tokenization");
        result.token_ids                   = std::move(encoded.input_ids);
        result.identity.rewrite_checkpoint = encoded.rewrite_checkpoint;
        assign_text_positions(result);
    }
    (void)checked_token_count(result.token_ids.size());
    result.identity.prefix_cache_scope = control.prefix_cache_scope;
    result.identity.reusable   = true;
    result.starts_in_reasoning = opens_reasoning;
    result.prepare.seconds     = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

void Frontend::validate_sampling_tokens(const ResolvedSamplingParameters& sampling) const {
    for (const auto& [token, bias] : sampling.logit_bias) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::invalid_argument("logit_bias contains a token outside this model's vocabulary");
        }
    }
}

JsonConstraintCompiler& Frontend::Impl::json_constraint_compiler() const {
    if (!constraint_compiler) {
        std::vector<std::string> vocab(tokenizer->vocabulary_size());
        for (std::size_t i = 0; i < vocab.size(); ++i) {
            if (tokenizer->is_valid_token(static_cast<int>(i)) && !tokenizer->is_special_token(static_cast<int>(i))) {
                vocab[i] = tokenizer->decode_token_bytes(static_cast<int>(i));
            }
        }
        if (tokenizer->default_stop_token_ids().empty()) {
            throw std::invalid_argument("JSON constraints require a tokenizer with an end-of-sequence token");
        }
        std::function<std::vector<TokenId>(std::string_view)> encode =
            [tokenizer = tokenizer](std::string_view text) {
                return tokenizer->encode(text, {.parse_added_tokens=false, .add_bos=false});
            };
        // Grammar continuations must round-trip byte for byte. SentencePiece
        // tokenizers may prepend a dummy space even without BOS; pretending this
        // is a canonical continuation encoder makes llguidance's forced-prefix
        // accounting underflow. Its byte-trie tokenizer is safe for those models.
        for (std::string_view probe : {"{", "true", "\n\"x\"", " x"}) {
            std::string decoded;
            for (auto id : encode(probe)) { decoded += vocab.at(id); }
            if (decoded != probe) { encode = {}; break; }
        }
        constraint_compiler = std::make_unique<JsonConstraintCompiler>(
            std::move(vocab), tokenizer->default_stop_token_ids(), std::move(encode));
    }
    return *constraint_compiler;
}

std::shared_ptr<const CompiledTokenConstraint> Frontend::compile_json_constraint(const std::string& schema) const {
    std::lock_guard lock(impl_->constraint_mutex);
    return impl_->json_constraint_compiler().compile(schema);
}

std::shared_ptr<const CompiledTokenConstraint> Frontend::compile_json_constraint_after_reasoning(
    const std::string& schema) const {
    // Muse Glimmer's reasoning is a message of its own, which its channel headers end: not a span.
    const fi::ReasoningSyntax& reasoning = impl_->reasoning;
    if (reasoning.muse_glimmer || reasoning.close.empty()) { return nullptr; }
    const std::optional<int> close = impl_->tokenizer->token_id(reasoning.close);
    if (!close) { return nullptr; }
    std::lock_guard lock(impl_->constraint_mutex);
    return impl_->json_constraint_compiler().compile_after(schema, static_cast<TokenId>(*close));
}

ReplyPhaseVocabulary Frontend::reply_phase_vocabulary() const {
    if (!impl_) { throw std::logic_error("frontend is moved from"); }
    const fi::ReasoningSyntax& reasoning = impl_->reasoning;
    ReplyPhaseVocabulary out;
    out.model_opens = reasoning.model_opens;
    if (reasoning.muse_glimmer) { return out; } // a message channel: no single close token
    const auto single = [&](const std::string& spelling) -> std::optional<TokenId> {
        if (spelling.empty()) { return std::nullopt; }
        const std::optional<int> id = impl_->tokenizer->token_id(spelling);
        return id ? std::optional<TokenId>(static_cast<TokenId>(*id)) : std::nullopt;
    };
    out.close = single(reasoning.close);
    out.open  = single(reasoning.open);
    // Inkling-2 starts every model block with <|message_model|>; the content marker after it says what the block is.
    if (impl_->inkling) {
        if (const auto header = single("<|message_model|>")) { out.headers[0] = *header; }
    }
    return out;
}

std::shared_ptr<const CompiledTokenConstraint> Frontend::compile_tool_constraint(const std::string& tag) const {
    std::lock_guard lock(impl_->constraint_mutex);
    if (!impl_->tool_constraint_compiler) {
        const auto& tokenizer = *impl_->tokenizer;
        std::vector<std::string> vocab(tokenizer.vocabulary_size());
        for (std::size_t i = 0; i < vocab.size(); ++i) {
            if (tokenizer.is_valid_token(static_cast<int>(i))) {
                vocab[i] = tokenizer.decode_token_bytes(static_cast<int>(i));
            }
        }
        impl_->tool_constraint_compiler = std::make_unique<ToolConstraintCompiler>(
            std::move(vocab), tokenizer.default_stop_token_ids());
    }
    return impl_->tool_constraint_compiler->compile(tag);
}

std::vector<std::string> Frontend::token_texts(std::span<const TokenId> ids) const {
    std::vector<std::string> out;
    out.reserve(ids.size());
    for (const TokenId id : ids) {
        out.push_back(impl_->tokenizer->decode_token_bytes(static_cast<int>(id), false));
    }
    return out;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    if (impl_->inkling) {
        std::size_t ids = 0;
        try {
            ids = impl_->prepare_inkling(input, control).ids.size();
        } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        const std::uint32_t count = checked_token_count(ids);
        fi::check_preparation_control(control, "tokenization");
        return count;
    }
    if (impl_->mistral) {
        std::size_t ids = 0;
        try {
            // The ids do not depend on the pixels: images are sized from their headers, not decoded.
            ids = impl_->prepare_mistral(input, control, /*with_media=*/false).ids.size();
        } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        const std::uint32_t count = checked_token_count(ids);
        fi::check_preparation_control(control, "tokenization");
        return count;
    }
    if (impl_->qwen4_native) {
        const Impl::Qwen4Prompt prompt = impl_->prepare_qwen4(input, control);
        const std::uint32_t count =
            checked_token_count(prompt.media ? prompt.media->input_ids.size() : prompt.ids.size());
        fi::check_preparation_control(control, "tokenization");
        return count;
    }
    const PromptOptions options           = input.options;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    if (impl_->tokenizer->renders_chat_template()) {
        // Rejects unsupported retention before media work. Past turns' reasoning is not
        // stripped here: the artifact's template decides what of it to render, as it does
        // under vLLM and transformers (Surogate3.7's keeps every turn's, Qwen3.5's drops the
        // turns before the last user message).
        (void)impl_->template_variables(options);
    }
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (!has_media) {
        const fi::RenderedChat rendered = impl_->render_chat(messages, options);
        const std::uint32_t count =
            checked_token_count(impl_->tokenizer->encode(rendered.text).size());
        fi::check_preparation_control(control, "tokenization");
        return count;
    }

    fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                            impl_->media_cache);
    try {
        std::optional<fi::RenderedChat> rendered;
        if (impl_->tokenizer->renders_chat_template() && !impl_->processor.lfm2_vl && !(impl_->processor.gemma.version || impl_->processor.gemma.muse_glimmer)) {
            rendered = impl_->render_chat(messages, options);
        }
        return checked_token_count(
            processor.process(std::move(messages), [&] { auto r = render_options(options); r.template_variables = impl_->template_variables(options); return r; }(), control, std::move(rendered))
                .input_ids.size());
    } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
}

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    return impl_ != nullptr ? impl_->capabilities : PromptCapabilities{};
}

std::string Frontend::reasoning_close() const {
    if (!impl_) { throw std::logic_error("frontend is moved from"); }
    return impl_->reasoning.close;
}

MediaCacheSummary Frontend::media_cache_summary() const {
    if (impl_ == nullptr || !impl_->media_cache) { return {}; }
    const fi::MediaCacheStats stats = impl_->media_cache->stats();
    return MediaCacheSummary{
        .capacity_bytes      = stats.capacity_bytes,
        .live_capacity_bytes = stats.live_capacity_bytes,
        .retained_bytes      = stats.retained_bytes,
        .live_bytes          = stats.live_bytes,
        .entries             = stats.entries,
        .inflight            = stats.inflight,
        .queued_tasks        = stats.queued_tasks,
        .active_tasks        = stats.active_tasks,
        .preprocess_threads  = stats.preprocess_threads,
        .hits                = stats.hits,
        .misses              = stats.misses,
        .singleflight_waits  = stats.singleflight_waits,
        .evictions           = stats.evictions,
        .oversize_bypasses   = stats.oversize_bypasses,
    };
}

bool Frontend::supports_chat() const noexcept {
    return impl_->has_chat_template || impl_->inkling.has_value() || impl_->mistral.has_value();
}

std::vector<std::pair<TokenId, std::string>> Frontend::named_special_tokens() const {
    std::vector<std::pair<TokenId, std::string>> out;
    if (impl_ == nullptr) { return out; }
    for (const auto& [id, spelling] : impl_->tokenizer->named_special_tokens()) {
        out.emplace_back(static_cast<TokenId>(id), spelling);
    }
    return out;
}

std::optional<TokenId> Frontend::token_id(std::string_view spelling) const {
    if (impl_ == nullptr) { return std::nullopt; }
    const std::optional<int> id = impl_->tokenizer->token_id(spelling);
    return id ? std::optional<TokenId>(static_cast<TokenId>(*id)) : std::nullopt;
}

std::size_t Frontend::max_chars_per_token() const noexcept {
    return impl_ != nullptr ? impl_->tokenizer->max_chars_per_token() : 0;
}

std::vector<TokenId> Frontend::encode_fragment(std::string_view text) const {
    return impl_->tokenizer->encode(text, {.parse_added_tokens=false, .add_bos=false});
}

PreparedPrompt Frontend::prepare_text(std::string_view text, bool allow_prefix_identity) const {
    const auto start = Clock::now();
    std::vector<int> encoded = impl_->tokenizer->encode(text);
    (void)checked_token_count(encoded.size());
    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.token_ids.assign(encoded.begin(), encoded.end());
    result.prompt_characters = utf8_code_points(text);
    assign_text_positions(result);
    result.identity.reusable = allow_prefix_identity;
    result.prepare.seconds   = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    const auto start = Clock::now();
    (void)checked_token_count(token_ids.size());
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.token_ids           = std::move(token_ids);
    assign_text_positions(result);
    result.identity.reusable = allow_prefix_identity;
    result.prepare.seconds   = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output) const {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    auto reasoning = impl_->reasoning;
    if (reasoning.muse_glimmer && !prompt.data_->uses_chat_template) {
        reasoning.muse_glimmer = false;
        reasoning.model_opens = false;
        reasoning.open.clear(); reasoning.close.clear();
    }
    return OutputSession(std::make_unique<OutputSession::Impl>(
        impl_->tokenizer, std::move(policy), output, prompt.data_->starts_in_reasoning,
        std::move(reasoning)));
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

} // namespace sinfer::family
