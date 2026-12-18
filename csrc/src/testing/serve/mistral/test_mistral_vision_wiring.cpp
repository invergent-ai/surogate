// Mistral (Pixtral) image requests through the serving layer and the family Frontend.
//
// What sinfer_mistral_vision_test proves for the functions, this proves for the path a request takes: the
// chat-completions parser (the strict path: images as image_url parts of the parsed messages), the prompt semantics the
// frontend's capabilities resolve, translate's acquisition (here of the data: URLs) and Frontend::prepare with vision
// on: vLLM's prompt ids, one VisionItem per image in body order (grid in 14 px patches, one token span per row of [IMG]
// tokens where vLLM's processor finds the image, the payload bit-exact to what vLLM's server feeds the tower), image
// token types on exactly the [IMG] tokens, the prepare statistics; count_tokens agrees; a second prepare hits the media
// cache; refusals carry vLLM's words (placeholder mismatch of an EXIF-rotated image, image count, encoder-cache size)
// and a frontend with vision off refuses. Vectors: vision_wiring.json / vision_payloads.json / vision_images/ in this
// directory (gen_mistral_vision.py). CPU only. Skips (77) without MISTRAL_TOKENIZER (the artifact's frontend/tokenizer.json).

#include <api/family/frontend.h>
#include <api/family/frontend_resources.h>
#include <api/family/prepared_prompt.h>

#include "family/impl/frontend/digest.h"
#include "family/impl/frontend/inkling_vision.h"
#include "family/impl/frontend/test_access.h"
#include "serve/openai_schema.h"
#include "serve/request.h"
#include "serve/serve_options.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifndef MISTRAL_VISION_VECTORS_DIR
#define MISTRAL_VISION_VECTORS_DIR "."
#endif

namespace fs = std::filesystem;
namespace fi = sinfer::family::frontend_internal;
using Json   = nlohmann::ordered_json;
using sinfer::family::FrontendResources;
using sinfer::family::FrontendTestAccess;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << "\n";
        ++failures;
    }
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string base64(const std::string& bytes) {
    static constexpr char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    std::size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const unsigned v = static_cast<unsigned char>(bytes[i]) << 16U | static_cast<unsigned char>(bytes[i + 1]) << 8U |
                           static_cast<unsigned char>(bytes[i + 2]);
        out += {table[v >> 18U], table[(v >> 12U) & 63U], table[(v >> 6U) & 63U], table[v & 63U]};
    }
    if (i + 1 == bytes.size()) {
        const unsigned v = static_cast<unsigned char>(bytes[i]) << 16U;
        out += {table[v >> 18U], table[(v >> 12U) & 63U], '=', '='};
    } else if (i + 2 == bytes.size()) {
        const unsigned v = static_cast<unsigned char>(bytes[i]) << 16U | static_cast<unsigned char>(bytes[i + 1]) << 8U;
        out += {table[v >> 18U], table[(v >> 12U) & 63U], table[(v >> 6U) & 63U], '='};
    }
    return out;
}

// The images of the bodies, by data: URL (the product path acquires them with media_acquire).
std::map<std::string, std::string> g_urls;

sinfer::OwnedMedia acquire(const sinfer::serve::ContentPart& part) {
    const auto it = g_urls.find(part.source.value);
    if (it == g_urls.end()) { throw std::runtime_error("test acquires its own data: URLs only"); }
    sinfer::OwnedMedia media;
    media.kind        = sinfer::MediaKind::Image;
    media.source_name = "inline-data";
    media.bytes.assign(it->second.begin(), it->second.end());
    return media;
}

// The body with each "@file" image URL replaced by the file's data: URL.
Json resolve(Json body, const fs::path& images) {
    for (Json& message : body["messages"]) {
        if (!message.contains("content") || !message["content"].is_array()) { continue; }
        for (Json& part : message["content"]) {
            if (!part.contains("image_url")) { continue; }
            const std::string name = part["image_url"]["url"].get<std::string>().substr(1);
            const std::string bytes = read_file(images / name);
            const std::string url   = std::string("data:image/") + (name.ends_with(".jpg") ? "jpeg" : "png") +
                                    ";base64," + base64(bytes);
            g_urls[url]              = bytes;
            part["image_url"]["url"] = url;
        }
    }
    return body;
}

// GenerationService's order for a model that renders from the parsed messages: parse (strict), the prompt semantics
// the frontend's capabilities resolve, then translate acquires the media.
sinfer::PromptInput serve_input(const Json& body, const sinfer::PromptCapabilities& capabilities) {
    const sinfer::serve::RequestLimits limits;
    const sinfer::serve::GenerationRequest request = sinfer::serve::parse_chat_completion_request(body, limits);
    const sinfer::serve::ServeOptions server;
    const sinfer::serve::ResolvedPromptSemantics semantics =
        sinfer::serve::resolve_prompt_semantics(request, server, capabilities);
    return sinfer::serve::to_prompt_input(request, semantics, acquire);
}

std::string refusal(const sinfer::family::Frontend& frontend, const Json& body) {
    try {
        (void)frontend.prepare(serve_input(body, frontend.prompt_capabilities()));
    } catch (const std::exception& e) { return e.what(); }
    return "(accepted)";
}

} // namespace

int main() {
    const char* tokenizer_path = std::getenv("MISTRAL_TOKENIZER");
    if (tokenizer_path == nullptr) {
        std::cout << "SKIP: set MISTRAL_TOKENIZER\n";
        return 77;
    }
    const char* vectors_env = std::getenv("MISTRAL_VISION_VECTORS");
    const fs::path dir      = vectors_env != nullptr ? fs::path(vectors_env) : fs::path(MISTRAL_VISION_VECTORS_DIR);
    FrontendResources resources;
    resources.tokenizer_json = read_file(tokenizer_path);
    // The artifact's tokenizer_config.json / generation_config.json, as the converter writes them.
    resources.tokenizer_config_json =
        R"({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", "add_bos_token": true})";
    resources.generation_config_json = R"({"eos_token_id": 2})";
    sinfer::family::FrontendOptions on;
    on.vision_enabled = true;
    on.max_context    = 131'072;
    const sinfer::family::Frontend frontend = FrontendTestAccess::create_component_with(resources, on);
    const sinfer::PromptCapabilities capabilities = frontend.prompt_capabilities();
    check(capabilities.mistral_tool_calls, "the frontend renders as Mistral");
    check(capabilities.concatenates_text_parts, "a message's text parts reach the renderer as written (V15 joins them)");

    const Json payloads = Json::parse(read_file(dir / "vision_payloads.json"));
    const Json cases    = Json::parse(read_file(dir / "vision_wiring.json"));
    int ok_cases = 0;
    for (const auto& [name, c] : cases.items()) {
        const int before = failures;
        const Json body  = resolve(c.at("body"), dir / "vision_images");
        if (c.contains("error")) {
            const std::string want = c.at("error").get<std::string>();
            check(refusal(frontend, body) == want, name + ": refused as vLLM: " + refusal(frontend, body));
            std::string counted;
            try {
                (void)frontend.count_tokens(serve_input(body, capabilities));
            } catch (const std::exception& e) { counted = e.what(); }
            check(counted == want, name + ": count_tokens refuses as prepare");
            ok_cases += failures == before;
            continue;
        }
        const sinfer::family::PreparedPrompt prompt = frontend.prepare(serve_input(body, capabilities));
        const sinfer::family::PreparedPromptData& data = FrontendTestAccess::inspect(prompt);
        const auto want_ids = c.at("ids").get<std::vector<std::int64_t>>();
        check(std::equal(want_ids.begin(), want_ids.end(), data.token_ids.begin(), data.token_ids.end()),
              name + ": prompt ids as vLLM's");
        check(frontend.count_tokens(serve_input(body, capabilities)) == data.token_ids.size(), name + ": count_tokens");
        const auto images = c.at("images").get<std::vector<std::string>>();
        const auto starts = c.at("placeholders").get<std::vector<std::size_t>>();
        check(data.vision_items.size() == images.size() && data.media_payloads.size() == images.size(),
              name + ": one item and payload per image");
        std::size_t patch_begin = 0, tokens = 0;
        for (std::size_t k = 0; k < images.size() && k < data.vision_items.size(); ++k) {
            const sinfer::family::VisionItem& item = data.vision_items[k];
            const Json& golden = payloads.at(images[k]);
            const int wt = golden.at("grid")[0].get<int>(), ht = golden.at("grid")[1].get<int>();
            const std::size_t n = static_cast<std::size_t>(wt) * static_cast<std::size_t>(ht);
            const std::string what = name + ": image " + std::to_string(k) + " (" + images[k] + ")";
            check(item.modality == sinfer::family::PromptModality::Image && item.grid.temporal == 1 &&
                      item.grid.height == 2 * ht && item.grid.width == 2 * wt && item.patch_count == 4 * n &&
                      item.patch_begin == patch_begin,
                  what + ": grid / patches");
            check(item.content_digest == fi::sha256(read_file(dir / "vision_images" / images[k])),
                  what + ": content digest");
            bool spans = item.token_spans.size() == static_cast<std::size_t>(ht);
            for (std::size_t r = 0; spans && r < item.token_spans.size(); ++r) {
                const sinfer::family::TokenSpan& span = item.token_spans[r];
                spans = span.begin == starts[k] + r * static_cast<std::size_t>(wt + 1) &&
                        span.count == static_cast<std::size_t>(wt) &&
                        std::all_of(data.token_ids.begin() + static_cast<std::ptrdiff_t>(span.begin),
                                    data.token_ids.begin() + static_cast<std::ptrdiff_t>(span.begin + span.count),
                                    [](sinfer::TokenId t) { return t == 10; }) &&
                        std::all_of(data.token_types.begin() + static_cast<std::ptrdiff_t>(span.begin),
                                    data.token_types.begin() + static_cast<std::ptrdiff_t>(span.begin + span.count),
                                    [](std::uint8_t t) { return t == static_cast<std::uint8_t>(sinfer::family::PromptModality::Image); });
            }
            check(spans, what + ": one span per row of [IMG] tokens where vLLM finds the image, typed Image");
            const auto& payload = data.media_payloads[k];
            check(payload && payload->patch_elements == 4 * n * 588, what + ": payload size");
            if (payload && payload->patch_elements == 4 * n * 588) {
                const std::span<const std::uint16_t> values = payload->span();
                const std::string digest = fi::sha256_hex(fi::sha256(
                    {reinterpret_cast<const std::uint8_t*>(values.data()), values.size() * sizeof(std::uint16_t)}));
                check(digest == golden.at("bf16_sha256").get<std::string>(), what + ": payload bit-exact to vLLM's");
            }
            patch_begin += item.patch_count;
            tokens += n;
        }
        const auto image_typed = static_cast<std::size_t>(
            std::count(data.token_types.begin(), data.token_types.end(),
                       static_cast<std::uint8_t>(sinfer::family::PromptModality::Image)));
        check(image_typed == tokens, name + ": exactly the [IMG] tokens typed Image");
        check(data.prepare.vision_tokens == tokens && data.prepare.raw_patches == 4 * tokens &&
                  data.prepare.media_items == images.size(),
              name + ": prepare statistics");
        ok_cases += failures == before;
    }
    std::cout << "cases " << ok_cases << " / " << cases.size() << " as vLLM through parse -> translate -> Frontend::prepare\n";

    // The media cache: the same images again are not decoded again.
    const Json two = resolve(cases.at("two_images").at("body"), dir / "vision_images");
    const sinfer::family::PreparedPrompt again = frontend.prepare(serve_input(two, capabilities));
    check(FrontendTestAccess::inspect(again).prepare.media_cache_hits == 2, "a second prepare hits the media cache");

    // Refusals.
    sinfer::family::FrontendOptions off = on;
    off.vision_enabled = false;
    check(refusal(FrontendTestAccess::create_component_with(resources, off), two) == "Vision is disabled for this Engine",
          "vision off refuses images");
    sinfer::family::FrontendOptions one = on;
    one.image_limit_per_prompt = 1;
    check(refusal(FrontendTestAccess::create_component_with(resources, one), two) ==
              "At most 1 image(s) may be provided in one prompt.",
          "the per-prompt image count");
    sinfer::family::FrontendOptions small = on;
    small.max_image_tokens = 10;  // rgba_97x61.png is 4 x 3 = 12 [IMG] tokens
    check(refusal(FrontendTestAccess::create_component_with(resources, small), two) ==
              fi::inkling::image_too_large_message(12, 10),
          "the per-image token cap in vLLM's words");
    std::cout << (failures == 0 ? "ALL PASS" : "FAILURES: " + std::to_string(failures)) << "\n";
    return failures == 0 ? 0 : 1;
}
