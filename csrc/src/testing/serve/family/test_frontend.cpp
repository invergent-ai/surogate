#include <api/family/frontend.h>
#include <api/family/frontend_resources.h>

#include "family/impl/frontend/chat_template.h"
#include "family/impl/frontend/media_cache.h"
#include "family/impl/frontend/processor.h"
#include "family/impl/frontend/test_access.h"
#include "family/impl/frontend/tokenizer.h"
#include "runtime/contract/constraint.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using Frontend          = sinfer::family::Frontend;
using FrontendFactory   = sinfer::family::FrontendTestAccess;
using FrontendResources = sinfer::family::FrontendResources;
using PublishedOutput   = sinfer::family::PublishedOutput;
namespace fi            = sinfer::family::frontend_internal;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

float bf16_value(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::uint16_t bf16_bits(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("failed to open test resource: ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string read_template_fixture(const char* path) {
    std::string source = read_file(path);
    if (!source.empty() && source.back() == '\n') { source.pop_back(); }
    return source;
}

const std::string& thinking_toggle_template_source() {
    static const std::string source = read_template_fixture(
        SINFER_SOURCE_DIR "/fixtures/frontend/thinking_toggle_chat_template.jinja");
    return source;
}

const std::string& reasoning_effort_template_source() {
    static const std::string source = read_template_fixture(
        SINFER_SOURCE_DIR "/fixtures/frontend/reasoning_effort_chat_template.jinja");
    return source;
}

const fi::CompiledChatTemplate& thinking_toggle_template() {
    static const fi::CompiledChatTemplate value =
        fi::CompiledChatTemplate::resolve(thinking_toggle_template_source());
    return value;
}

const fi::CompiledChatTemplate& reasoning_effort_template() {
    static const fi::CompiledChatTemplate value =
        fi::CompiledChatTemplate::resolve(reasoning_effort_template_source());
    return value;
}

const std::string& official_tokenizer_dir() {
    // surogate patch: host-environmental fixture (upstream hardcoded the
    // author's checkout). SINFER_FAMILY_TOKENIZER_DIR overrides; absent
    // resources SKIP the test (ctest exit 77) instead of aborting.
    //
    // The checkout's own frontend fixture is tried before the author's path. A
    // default that exists nowhere skipped this whole file on every machine, and a
    // suite that always skips reports nothing: three checks in it had gone stale
    // against deliberate changes and no run said so.
    static const std::string base = [] {
        std::vector<std::string> candidates;
        if (const char* env = std::getenv("SINFER_FAMILY_TOKENIZER_DIR"); env != nullptr) {
            candidates.emplace_back(env);
        }
        candidates.emplace_back(SINFER_SOURCE_DIR "/../../../../models/Qwen3.8-Flash-Next-frontend");
        candidates.emplace_back("/home/densemax2/work/models/hf/qwen/Qwen3.6-27B/base-hf-bf16");
        for (const std::string& dir : candidates) {
            if (std::ifstream(dir + "/tokenizer.json").good()) {
                return dir;
            }
        }
        std::fprintf(stderr,
                     "SKIP: no artifact tokenizer resources found (set "
                     "SINFER_FAMILY_TOKENIZER_DIR)\n");
        std::exit(77);
    }();
    return base;
}

const fi::Tokenizer& official_tokenizer() {
    const std::string& base                 = official_tokenizer_dir();
    static const std::string tokenizer_json = read_file((base + "/tokenizer.json").c_str());
    static const std::string tokenizer_config_json = read_file((base + "/tokenizer_config.json").c_str());
    static const std::string generation_config_json =
        read_file((base + "/generation_config.json").c_str());
    static const fi::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                          .tokenizer_config_json  = tokenizer_config_json,
                                          .generation_config_json = generation_config_json});
    return tokenizer;
}

nlohmann::json added(int id, std::string content, bool special = false) {
    return nlohmann::json{{"id", id},
                          {"content", std::move(content)},
                          {"single_word", false},
                          {"lstrip", false},
                          {"rstrip", false},
                          {"normalized", false},
                          {"special", special}};
}

nlohmann::json decoder_added(std::string content, bool special = false) {
    nlohmann::json value = added(0, std::move(content), special);
    value.erase("id");
    return value;
}

// `special_think`: `<think>` / `</think>` are special tokens, as in Qwen4's vocabulary (ordinary added tokens otherwise,
// as in Qwen3.5's).
FrontendResources resources(const std::string& chat_template = thinking_toggle_template_source(),
                            bool special_think = false) {
    FrontendResources result;
    result.chat_template_jinja  = chat_template;
    const nlohmann::json tokens = nlohmann::json::array(
        {added(1, "helloST"), added(2, "OPtail"), added(3, "thought</thi"),
         added(4, "nk>\n\nanswer"), added(6, "<eos>", true), added(7, "<0.0 seconds>"),
         added(30, "user\n"), added(31, "assistant\n"), added(32, "\n"),
         added(248045, "<|im_start|>", true), added(248046, "<|im_end|>", true),
         added(248053, "<|vision_start|>", true), added(248054, "<|vision_end|>", true),
         added(248056, "<|image_pad|>", true), added(248057, "<|video_pad|>", true),
         added(248068, "<think>", special_think), added(248069, "</think>", special_think)});
    result.tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab", {{"x", 0}, {"ä", 10}, {"¸", 11}, {"Ń", 12}}},
          {"merges", nlohmann::json::array()}}},
        {"added_tokens",
         tokens}}.dump();

    nlohmann::json decoder = nlohmann::json::object();
    for (const nlohmann::json& token : tokens) {
        nlohmann::json value = token;
        const std::string id = std::to_string(value.at("id").get<int>());
        value.erase("id");
        decoder[id] = std::move(value);
    }
    decoder["248070"]            = decoder_added("<|audio_start|>", true);
    decoder["248071"]            = decoder_added("<|audio_end|>", true);
    decoder["248072"]            = decoder_added("<tts_pad>", true);
    decoder["248073"]            = decoder_added("<tts_text_bos>", true);
    decoder["248074"]            = decoder_added("<tts_text_eod>", true);
    decoder["248075"]            = decoder_added("<tts_text_bos_single>", true);
    decoder["248076"]            = decoder_added("<|audio_pad|>", true);
    result.tokenizer_config_json = nlohmann::json{
        {"add_bos_token", false},
        {"add_prefix_space", false},
        {"pad_token", "<|endoftext|>"},
        {"chat_template", result.chat_template_jinja},
        {"added_tokens_decoder",
         std::move(decoder)}}.dump();
    result.generation_config_json = R"({"eos_token_id":[6]})";
    result.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":16777216}})";
    result.video_preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":25165824}})";
    return result;
}

std::vector<std::uint8_t> gradient_ppm() {
    std::vector<std::uint8_t> ppm;
    const std::string header = "P6\n64 64\n255\n";
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    for (int index = 0; index < 64 * 64; ++index) {
        ppm.push_back(static_cast<std::uint8_t>(index & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 3) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 7) & 0xff));
    }
    return ppm;
}

std::vector<std::uint8_t> block_ppm(int width, int height, std::uint8_t value) {
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> ppm;
    ppm.reserve(header.size() +
                static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    ppm.insert(ppm.end(), static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3,
               value);
    return ppm;
}

sinfer::PromptInput image_text_input(std::vector<std::uint8_t> bytes, std::string text,
                                     std::string source_name) {
    sinfer::MessagePart image;
    image.kind              = sinfer::MessagePartKind::Media;
    image.media.kind        = sinfer::MediaKind::Image;
    image.media.bytes       = std::move(bytes);
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = std::move(source_name);

    sinfer::ChatMessage message;
    message.role = sinfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    if (!text.empty()) {
        message.parts.push_back(sinfer::MessagePart{
            .kind = sinfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    }
    sinfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

sinfer::PromptInput image_input() {
    sinfer::MessagePart image;
    image.kind              = sinfer::MessagePartKind::Media;
    image.media.kind        = sinfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    sinfer::ChatMessage message;
    message.role = sinfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    sinfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

bool near(float actual, float expected) { return std::abs(actual - expected) < 1.0e-6F; }

constexpr std::array<std::uint8_t, 32> kGradientDigest{
    0x1e, 0x8c, 0xd9, 0x22, 0x40, 0xfa, 0x10, 0x62, 0x7b, 0x60, 0x86, 0x8e, 0xe9, 0x66, 0x41, 0xa2,
    0x4d, 0x21, 0xff, 0xc7, 0xe9, 0xa2, 0x2b, 0x34, 0xc0, 0xec, 0x99, 0x84, 0x6c, 0xa9, 0xa4, 0x8a,
};

std::string channel_text(const PublishedOutput& output, sinfer::OutputChannel channel) {
    std::string result;
    for (const sinfer::OutputDelta& delta : output) {
        if (delta.channel == channel) { result += delta.text; }
    }
    return result;
}

fi::ChatMessage chat_message(sinfer::ChatRole role, std::string content) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back(fi::ChatPart::text_part(std::move(content)));
    return message;
}

fi::RenderedChat render_chat(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return thinking_toggle_template().render(messages, std::move(options));
}

std::string render_chat_text(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return render_chat(std::move(messages), std::move(options)).text;
}

template <class Callable>
bool throws_invalid_argument(Callable&& callable) {
    try {
        callable();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

template <class Callable>
bool throws_processor_budget(Callable&& callable) {
    try {
        callable();
    } catch (const fi::ProcessorError& error) {
        return error.kind() == fi::ProcessorErrorKind::BudgetExceeded;
    }
    return false;
}

int test_official_tokenizer_merge() {
    const fi::Tokenizer& tokenizer = official_tokenizer();

    constexpr std::array<std::pair<const char*, int>, 7> appended = {{
        {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071},
        {"<tts_pad>", 248072},
        {"<tts_text_bos>", 248073},
        {"<tts_text_eod>", 248074},
        {"<tts_text_bos_single>", 248075},
        {"<|audio_pad|>", 248076},
    }};
    int failures = check(tokenizer.has_exact_token_domain(248077),
                         "official tokenizer merge left a hole in the token domain");
    for (const auto& [text, id] : appended) {
        const std::vector<int> encoded = tokenizer.encode(text);
        failures += check(encoded == std::vector<int>{id} && tokenizer.is_special_token(id) &&
                              tokenizer.decode_token_bytes(id) == text,
                          "official tokenizer_config.json token did not merge exactly");
    }

    FrontendResources conflicting = resources();
    nlohmann::json config         = nlohmann::json::parse(conflicting.tokenizer_config_json);
    config["added_tokens_decoder"]["248045"]["special"] = false;
    conflicting.tokenizer_config_json                   = config.dump();
    failures += check(
        throws_invalid_argument([&] {
            fi::Tokenizer invalid({.tokenizer_json         = conflicting.tokenizer_json,
                                   .tokenizer_config_json  = conflicting.tokenizer_config_json,
                                   .generation_config_json = conflicting.generation_config_json});
        }),
        "conflicting tokenizer/tokenizer_config added-token definitions were accepted");
    return failures;
}

int test_transformers5_config_without_decoder() {
    // A transformers-5 `TokenizersBackend` tokenizer_config.json states add_prefix_space and
    // carries neither add_bos_token nor added_tokens_decoder: tokenizer.json's added_tokens is
    // the only place the special tokens are stated. Both keys were once required -- the first
    // defaulted to true when absent, against its own comment; the second was demanded outright
    // -- and either refused such a checkpoint outright. Strip them from the fixture's own
    // config: the tokenizer must build and encode exactly as the untouched one does, because
    // they were a cross-check of facts tokenizer.json already carries, never a second source.
    const std::string& base = official_tokenizer_dir();
    nlohmann::json config =
        nlohmann::json::parse(read_file((base + "/tokenizer_config.json").c_str()));
    config.erase("added_tokens_decoder");
    config.erase("add_bos_token");
    config["tokenizer_class"] = "TokenizersBackend";

    const std::string text = "<|im_start|>user\nhello, Donau<|im_end|>\n";
    // Encoded by the untouched configuration first, so a failure below belongs to the
    // stripped one and not to the fixture's tokenizer.json.
    const std::vector<int> expected = official_tokenizer().encode(text);
    int failures                    = 0;
    try {
        fi::Tokenizer tokenizer(
            {.tokenizer_json         = read_file((base + "/tokenizer.json").c_str()),
             .tokenizer_config_json  = config.dump(),
             .generation_config_json = read_file((base + "/generation_config.json").c_str())});
        failures += check(tokenizer.encode(text) == expected,
                          "a tokenizer_config.json without added_tokens_decoder tokenized "
                          "differently from the same config with it");
    } catch (const std::exception& error) {
        std::cerr << "transformers-5 tokenizer_config.json refused: " << error.what() << '\n';
        failures += check(false, "a transformers-5 tokenizer_config.json was refused");
    }
    return failures;
}

int test_repeated_special_tokens_scan_linearly() {
    constexpr std::string_view token = "<|image_pad|>";
    std::string text;
    text.reserve(token.size() * 5'000);
    for (int index = 0; index < 5'000; ++index) { text += token; }
    const std::vector<int> encoded = official_tokenizer().encode(text);
    return check(encoded.size() == 5'000 && std::all_of(encoded.begin(), encoded.end(),
                                                        [](int id) { return id == 248056; }),
                 "repeated special-token scan changed tokenization semantics");
}

int test_official_chat_template() {
    int failures = 0;
    failures += check(render_chat_text({chat_message(sinfer::ChatRole::User, "hello")}) ==
                          "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n",
                      "ordinary user prompt differs from the official template");

    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    failures +=
        check(render_chat_text({chat_message(sinfer::ChatRole::System, "  be concise  "),
                                chat_message(sinfer::ChatRole::User, "hello")},
                               no_generation) == "<|im_start|>system\nbe concise<|im_end|>\n"
                                                 "<|im_start|>user\nhello<|im_end|>\n",
              "leading system prompt differs from the official template");
    failures += check(render_chat_text({chat_message(sinfer::ChatRole::System, ""),
                                        chat_message(sinfer::ChatRole::User, "hello")},
                                       no_generation) ==
                          "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n",
                      "empty leading system prompt differs from the official template");

    fi::ChatMessage tool_assistant = chat_message(sinfer::ChatRole::Assistant, "");
    tool_assistant.tool_calls.push_back(
        {.id = "", .name = "f", .arguments_json = R"({"flag":true,"nested":{"x":[1,2]}})"});
    failures += check(render_chat_text({chat_message(sinfer::ChatRole::User, "hi"), tool_assistant},
                                       no_generation) ==
                          "<|im_start|>user\nhi<|im_end|>\n"
                          "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                          "<tool_call>\n<function=f>\n<parameter=flag>\ntrue\n</parameter>\n"
                          "<parameter=nested>\n{\"x\": [1, 2]}\n</parameter>\n"
                          "</function>\n</tool_call><|im_end|>\n",
                      "nested or boolean tool arguments differ from official JSON rendering");

    fi::ChatRenderOptions no_thinking;
    no_thinking.enable_thinking = false;
    failures +=
        check(render_chat_text({chat_message(sinfer::ChatRole::User, "q1"),
                                chat_message(sinfer::ChatRole::Assistant,
                                             "<think>\nold thought\n</think>\n\nold answer"),
                                chat_message(sinfer::ChatRole::User, "q2")},
                               no_thinking) == "<|im_start|>user\nq1<|im_end|>\n"
                                               "<|im_start|>assistant\nold answer<|im_end|>\n"
                                               "<|im_start|>user\nq2<|im_end|>\n"
                                               "<|im_start|>assistant\n<think>\n\n</think>\n\n",
              "thinking history differs from the official template");

    fi::ChatMessage lookup = chat_message(sinfer::ChatRole::Assistant, "");
    lookup.tool_calls.push_back(
        {.id = "", .name = "lookup", .arguments_json = R"({"city":"Paris"})"});
    failures +=
        check(render_chat_text({chat_message(sinfer::ChatRole::User, "weather?"), lookup,
                                chat_message(sinfer::ChatRole::Tool, "sunny"),
                                chat_message(sinfer::ChatRole::Tool, "20C"),
                                chat_message(sinfer::ChatRole::User, "thanks")},
                               no_generation) ==
                  "<|im_start|>user\nweather?<|im_end|>\n"
                  "<|im_start|>assistant\n<tool_call>\n<function=lookup>\n"
                  "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
                  "<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n"
                  "<tool_response>\n20C\n</tool_response><|im_end|>\n"
                  "<|im_start|>user\nthanks<|im_end|>\n",
              "tool-response grouping differs from the official template");

    fi::ChatRenderOptions tools = no_generation;
    tools.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"flag":{"type":"boolean"}}}}})");
    const std::string tools_rendered =
        render_chat_text({chat_message(sinfer::ChatRole::System, "be exact"),
                          chat_message(sinfer::ChatRole::User, "hi")},
                         tools);
    failures += check(
        tools_rendered.find("\n{\"type\": \"function\", \"function\": {\"name\": \"f\", "
                            "\"description\": \"d\", \"parameters\": {\"type\": \"object\", "
                            "\"properties\": {\"flag\": {\"type\": \"boolean\"}}}}}\n</tools>") !=
                std::string::npos &&
            tools_rendered.ends_with(
                "</IMPORTANT>\n\nbe exact<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"),
        "tools system block differs from official tojson rendering");

    // A history with no user turn is not malformed: a client that stitches turns
    // renders a lone assistant message to measure what the template puts between
    // them. Refusing it made that measurement impossible, so it renders -- and what
    // makes it usable is that the message renders as a past turn, byte for byte the
    // same as it does inside a longer history.
    failures += check(render_chat_text({chat_message(sinfer::ChatRole::System, "only")}, no_generation) ==
                          "<|im_start|>system\nonly<|im_end|>\n",
                      "a history of one instruction turn did not render as that turn");
    fi::ChatMessage stitched = chat_message(sinfer::ChatRole::Assistant, "answer");
    stitched.reasoning_content = "thought";
    const std::string alone = render_chat_text({stitched}, no_generation);
    const std::string embedded = render_chat_text(
        {chat_message(sinfer::ChatRole::User, "q1"), stitched, chat_message(sinfer::ChatRole::User, "q2")},
        no_generation);
    failures += check(alone.find("<think>") == std::string::npos && embedded.find(alone) != std::string::npos,
                      "a lone assistant turn rendered differently from the same turn inside a "
                      "history, which is the prefix property a stitching client measures");
    return failures;
}

int test_ordered_instruction_turns() {
    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;

    const std::string leading_developer =
        render_chat_text({chat_message(sinfer::ChatRole::Developer, "policy"),
                          chat_message(sinfer::ChatRole::User, "hi")},
                         no_generation);
    int failures = check(leading_developer == "<|im_start|>system\npolicy<|im_end|>\n"
                                              "<|im_start|>user\nhi<|im_end|>\n",
                         "leading developer did not use the existing Qwen system path");

    const std::string late_system =
        render_chat_text({chat_message(sinfer::ChatRole::User, "hi"),
                          chat_message(sinfer::ChatRole::System, "  current diagnostics  ")},
                         no_generation);
    failures += check(late_system == "<|im_start|>user\nhi<|im_end|>\n"
                                     "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "late system turn was not rendered at its original position");
    failures += check(
        render_chat_text({chat_message(sinfer::ChatRole::User, "hi"),
                          chat_message(sinfer::ChatRole::Developer, "  current diagnostics  ")},
                         no_generation) == late_system,
        "developer and system did not lower to the same in-place Qwen block");

    const std::string stable_history =
        render_chat_text({chat_message(sinfer::ChatRole::System, "stable policy"),
                          chat_message(sinfer::ChatRole::User, "hi")},
                         no_generation);
    const std::string appended_diagnostics =
        render_chat_text({chat_message(sinfer::ChatRole::System, "stable policy"),
                          chat_message(sinfer::ChatRole::User, "hi"),
                          chat_message(sinfer::ChatRole::System, "current diagnostics")},
                         no_generation);
    failures += check(appended_diagnostics.starts_with(stable_history) &&
                          appended_diagnostics.substr(stable_history.size()) ==
                              "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "appended diagnostics changed the stable serialized history prefix");
    const std::vector<int> stable_tokens   = official_tokenizer().encode(stable_history);
    const std::vector<int> appended_tokens = official_tokenizer().encode(appended_diagnostics);
    failures +=
        check(appended_tokens.size() > stable_tokens.size() &&
                  std::equal(stable_tokens.begin(), stable_tokens.end(), appended_tokens.begin()),
              "appended diagnostics changed the stable token prefix");

    fi::ChatRenderOptions tools = no_generation;
    tools.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    const std::string tools_with_late_system =
        render_chat_text({chat_message(sinfer::ChatRole::System, "stable policy"),
                          chat_message(sinfer::ChatRole::User, "hi"),
                          chat_message(sinfer::ChatRole::System, "current diagnostics")},
                         tools);
    const std::size_t tools_position  = tools_with_late_system.find("# Tools");
    const std::size_t policy_position = tools_with_late_system.find("stable policy");
    const std::size_t user_position   = tools_with_late_system.find("<|im_start|>user\nhi");
    const std::size_t diagnostics_position =
        tools_with_late_system.find("<|im_start|>system\ncurrent diagnostics");
    failures +=
        check(tools_position != std::string::npos && policy_position != std::string::npos &&
                  user_position != std::string::npos && diagnostics_position != std::string::npos &&
                  tools_with_late_system.find("# Tools", tools_position + 1) == std::string::npos &&
                  tools_position < policy_position && policy_position < user_position &&
                  user_position < diagnostics_position,
              "late system duplicated or moved the leading tools/instruction block");

    const fi::RenderedChat generated =
        render_chat({chat_message(sinfer::ChatRole::User, "hi"),
                     chat_message(sinfer::ChatRole::System, "current diagnostics")});
    const std::string assistant_header = "<|im_start|>assistant\n";
    const std::size_t header           = generated.text.rfind(assistant_header);
    failures +=
        check(header != std::string::npos && generated.rewrite_checkpoint &&
                  generated.rewrite_checkpoint->kind ==
                      sinfer::family::RewriteCheckpointKind::TurnClosure &&
                  generated.rewrite_checkpoint->offset == header + assistant_header.size() &&
                  generated.text.find("current diagnostics<|im_end|>\n", 0) < header,
              "late system was not included before the generation rewrite boundary");

    fi::ChatMessage invalid = chat_message(sinfer::ChatRole::System, "diagnostics");
    invalid.tool_calls.push_back({.id = "call", .name = "f", .arguments_json = "{}"});
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(sinfer::ChatRole::User, "hi"), invalid},
                                            no_generation);
                      }),
                      "system turn carrying assistant tool metadata was accepted");

    fi::ChatMessage media_instruction = chat_message(sinfer::ChatRole::Developer, "diagnostics");
    media_instruction.parts.push_back(fi::ChatPart::image({}));
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(sinfer::ChatRole::User, "hi"), media_instruction},
                                    no_generation);
              }),
              "developer turn carrying media was accepted");

    fi::ChatMessage invalid_role = chat_message(sinfer::ChatRole::User, "bad");
    invalid_role.role            = static_cast<sinfer::ChatRole>(255);
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(sinfer::ChatRole::User, "hi"), invalid_role},
                                    no_generation);
              }),
              "invalid typed chat role was accepted");
    return failures;
}

int test_reasoning_effort_chat_template() {
    constexpr std::string_view low_instructions =
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly "
        "to the conclusion without unnecessary elaboration.";
    constexpr std::string_view xhigh_instructions =
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, "
        "and clarity in the final answer.";

    const sinfer::PromptCapabilities toggle_capabilities =
        thinking_toggle_template().capabilities();
    const sinfer::PromptCapabilities effort_capabilities =
        reasoning_effort_template().capabilities();
    int failures = check(toggle_capabilities.enable_thinking &&
                             !toggle_capabilities.reasoning_effort.default_effort &&
                             !toggle_capabilities.reasoning_effort.low &&
                             !toggle_capabilities.reasoning_effort.medium &&
                             !toggle_capabilities.reasoning_effort.xhigh,
                         "thinking-toggle template advertised reasoning effort");
    failures += check(
        effort_capabilities.enable_thinking && effort_capabilities.reasoning_effort.low &&
            effort_capabilities.reasoning_effort.medium &&
            effort_capabilities.reasoning_effort.xhigh &&
            effort_capabilities.reasoning_effort.default_effort == sinfer::ReasoningEffort::XHigh,
        "reasoning-effort template did not advertise its complete capability set");

    const auto render_effort = [](sinfer::ReasoningEffort effort) {
        fi::ChatRenderOptions options;
        options.reasoning_effort = effort;
        return reasoning_effort_template()
            .render({chat_message(sinfer::ChatRole::User, "hello")}, options)
            .text;
    };
    const std::string tail = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n";
    failures += check(
        reasoning_effort_template().render({chat_message(sinfer::ChatRole::User, "hello")}).text ==
            "<|im_start|>system\n" + std::string(xhigh_instructions) + "<|im_end|>\n" + tail,
        "reasoning-effort template did not apply its xhigh default");
    failures +=
        check(render_effort(sinfer::ReasoningEffort::Low) ==
                  "<|im_start|>system\n" + std::string(low_instructions) + "<|im_end|>\n" + tail,
              "low reasoning effort did not render the official instruction");
    failures += check(render_effort(sinfer::ReasoningEffort::Medium) == tail,
                      "medium reasoning effort injected an instruction");

    fi::ChatRenderOptions disabled;
    disabled.enable_thinking = false;
    failures += check(reasoning_effort_template()
                              .render({chat_message(sinfer::ChatRole::System, ""),
                                       chat_message(sinfer::ChatRole::User, "hello")},
                                      disabled)
                              .text == "<|im_start|>user\nhello<|im_end|>\n"
                                       "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      "disabled thinking did not suppress effort and an empty system turn");
    disabled.reasoning_effort = sinfer::ReasoningEffort::Low;
    failures += check(throws_invalid_argument([&] {
                          (void)reasoning_effort_template().render(
                              {chat_message(sinfer::ChatRole::User, "hello")}, disabled);
                      }),
                      "reasoning effort and disabled thinking were accepted together");

    fi::ChatRenderOptions unsupported;
    unsupported.reasoning_effort = sinfer::ReasoningEffort::Low;
    failures += check(throws_invalid_argument([&] {
                          (void)thinking_toggle_template().render(
                              {chat_message(sinfer::ChatRole::User, "hello")}, unsupported);
                      }),
                      "thinking-toggle template accepted reasoning effort");

    fi::ChatMessage previous   = chat_message(sinfer::ChatRole::Assistant, "old answer");
    previous.reasoning_content = "old thought";
    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    no_generation.reasoning_effort      = sinfer::ReasoningEffort::Medium;
    const std::string preserved         = reasoning_effort_template()
                                      .render({chat_message(sinfer::ChatRole::User, "q1"), previous,
                                               chat_message(sinfer::ChatRole::User, "q2")},
                                              no_generation)
                                      .text;
    failures += check(
        preserved.find("<|im_start|>assistant\n<think>\nold thought\n</think>\n\nold answer") !=
            std::string::npos,
        "reasoning-effort template did not preserve prior thinking by default");
    no_generation.preserve_thinking = false;
    failures += check(reasoning_effort_template()
                              .render({chat_message(sinfer::ChatRole::User, "q1"), previous,
                                       chat_message(sinfer::ChatRole::User, "q2")},
                                      no_generation)
                              .text.find("old thought") == std::string::npos,
                      "explicit preserve_thinking=false did not remove prior thinking");

    fi::ChatMessage empty_arguments = chat_message(sinfer::ChatRole::Assistant, "");
    empty_arguments.tool_calls.push_back({.id = "", .name = "f", .arguments_json = ""});
    failures += check(
        reasoning_effort_template()
            .render({chat_message(sinfer::ChatRole::User, "call"), empty_arguments}, no_generation)
            .text.ends_with("<tool_call>\n<function=f>\n</function>\n"
                            "</tool_call><|im_end|>\n"),
        "empty tool arguments did not follow the reasoning-effort template");
    return failures;
}

/// The mechanism GLM-5.3-Flash's own template uses, in miniature: an effort
/// vocabulary of its own (low and high, everything else falling back to max), and
/// a generation prompt that always opens a reasoning turn. The engine reproduces
/// no such template by hand -- it is rendered as the artifact wrote it -- so what
/// it can be asked for has to be established by rendering it.
constexpr std::string_view kEffortJinjaTemplate =
    "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and "
    "reasoning_effort in ['low', 'high'] else 'max' -%}"
    "<|system|>Reasoning Effort: {{ effective_reasoning_effort }}\n"
    "{%- for m in messages -%}"
    "{%- if m.role == 'user' -%}<|user|>{{ m.content }}\n"
    "{%- elif m.role == 'assistant' -%}<|assistant|>{{ m.content }}\n"
    "{%- else -%}<|system|>{{ m.content }}\n"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}";

int test_jinja_capability_probe() {
    // A stand-in for the artifact's renderer: it implements the template the source
    // below describes, so the probe is tested against a template's behaviour rather
    // than against a tokenizer.
    const auto glm_like = [](const fi::ChatTemplateVariables& variables) {
        std::string effort = "max";
        if (variables.reasoning_effort &&
            (*variables.reasoning_effort == "low" || *variables.reasoning_effort == "high")) {
            effort = *variables.reasoning_effort;
        }
        return "Reasoning Effort: " + effort + "\nuser: hello\nassistant: <think>";
    };
    const sinfer::PromptCapabilities glm = fi::probe_jinja_capabilities(kEffortJinjaTemplate, glm_like, {});
    int failures = check(glm.reasoning_effort.low && glm.reasoning_effort.high && glm.reasoning_effort.max,
                         "the probe missed an effort the template names and honours");
    failures += check(!glm.reasoning_effort.medium && !glm.reasoning_effort.xhigh && !glm.reasoning_effort.minimal,
                      "the probe advertised an effort the template silently ignores");
    failures += check(glm.reasoning_effort.default_effort == sinfer::ReasoningEffort::Max,
                      "the probe did not read the template's default off the render it produces alone");
    failures += check(glm.reasoning_turn, "a generation prompt ending inside <think> was not read as a reasoning turn");
    failures += check(!glm.enable_thinking, "a template with no thinking switch was credited with one");

    // Names the values, renders the same prompt for every one of them.
    const auto decorative = [](const fi::ChatTemplateVariables&) {
        return std::string("fixed");
    };
    const sinfer::PromptCapabilities ignored = fi::probe_jinja_capabilities(kEffortJinjaTemplate, decorative, {});
    failures +=
        check(!ignored.reasoning_effort.any(), "an effort variable that changes nothing was advertised as a setting");

    // A thinking switch, driven the way the Qwen family's template drives it.
    constexpr std::string_view toggle_source = "{%- if enable_thinking %}<think>{% else %}<think></think>{% endif -%}";
    const auto toggle = [](const fi::ChatTemplateVariables& variables) {
        return std::string("assistant: ") + (variables.enable_thinking.value_or(true) ? "<think>" : "<think></think>");
    };
    const sinfer::PromptCapabilities toggled = fi::probe_jinja_capabilities(toggle_source, toggle, {});
    failures += check(toggled.enable_thinking && toggled.reasoning_turn && !toggled.reasoning_effort.any(),
                      "a thinking switch was not read off the prompts it renders");
    failures += check(toggled.thinking_by_default,
                      "a switch that thinks when nothing asks was read as off by default");
    // Gemma 4's way round: the switch exists and nothing set means no thinking.
    const auto opt_in = [](const fi::ChatTemplateVariables& variables) {
        return std::string("model: ") + (variables.enable_thinking.value_or(false) ? "<|think|>" : "");
    };
    const sinfer::PromptCapabilities opted = fi::probe_jinja_capabilities(toggle_source, opt_in, {});
    failures += check(opted.enable_thinking && !opted.thinking_by_default,
                      "a switch that stays off when nothing asks was read as on by default");

    // Nothing renders: nothing is claimed, rather than something assumed.
    const auto broken = [](const fi::ChatTemplateVariables&) -> std::string {
        throw std::runtime_error("template error");
    };
    const sinfer::PromptCapabilities none = fi::probe_jinja_capabilities(kEffortJinjaTemplate, broken, {});
    failures += check(!none.reasoning_effort.any() && !none.enable_thinking && !none.reasoning_turn,
                      "a template that cannot be rendered was credited with capabilities");

    failures += check(
        fi::prompt_opens_reasoning("<|assistant|><think>", "<think>") &&
            fi::prompt_opens_reasoning("<|assistant|><think>\n", "<think>") &&
            !fi::prompt_opens_reasoning("<|assistant|><think></think>\n\n", "<think>") &&
            !fi::prompt_opens_reasoning("", "<think>"),
        "an open reasoning turn was not told from a closed one");
    // A family whose opener is not `<think>` is read against its own, and one that carries
    // trailing whitespace is matched without it: Gemma 4's is `<|channel>thought\n`.
    failures += check(
        fi::prompt_opens_reasoning("<|turn>model\n<|channel>thought\n", "<|channel>thought\n") &&
            !fi::prompt_opens_reasoning("<|turn>model\n", "<|channel>thought\n") &&
            !fi::prompt_opens_reasoning("<|assistant|><think>", "<|channel>thought\n"),
        "an opener the artifact states was not the one the prompt was read against");
    return failures;
}

// Qwen3.5's template opens the reply `<think>` "\n" and re-renders a finished turn `<think>` "\n\n</think>...": the
// prompt's text is a prefix of the next turn's, but its last id ("\n") is not, since the next turn spells "\n\n" as one
// token. A turn checkpoint at the prompt's end then never matched and every turn re-read the whole conversation.
int test_jinja_turn_checkpoint_is_a_token_prefix() {
    const auto& base = official_tokenizer_dir();
    FrontendResources artifact;
    artifact.tokenizer_json         = read_file((base + "/tokenizer.json").c_str());
    artifact.tokenizer_config_json  = read_file((base + "/tokenizer_config.json").c_str());
    artifact.generation_config_json = read_file((base + "/generation_config.json").c_str());
    artifact.chat_template_jinja =
        "{% for m in messages %}{% if m.role == 'assistant' %}<|im_start|>assistant\n<think>\n\n</think>\n\n"
        "{{ m.content }}<|im_end|>\n{% else %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";
    auto config                    = nlohmann::json::parse(artifact.tokenizer_config_json);
    config["chat_template"]        = artifact.chat_template_jinja;
    artifact.tokenizer_config_json = config.dump();
    const Frontend frontend        = FrontendFactory::create_component(artifact, false);
    const auto message = [](sinfer::ChatRole role, std::string content) {
        sinfer::ChatMessage m;
        m.role = role;
        m.parts.push_back({.kind = sinfer::MessagePartKind::Text, .text = std::move(content)});
        return m;
    };
    sinfer::PromptInput input;
    input.messages = {message(sinfer::ChatRole::System, "You are a coding agent."),
                      message(sinfer::ChatRole::User, "What does this do?")};
    const auto prompt      = frontend.prepare(input);
    const auto& data       = FrontendFactory::inspect(prompt);
    auto next_turn         = input;
    next_turn.messages.push_back(message(sinfer::ChatRole::Assistant, "ok"));
    next_turn.messages.push_back(message(sinfer::ChatRole::User, "And the second function?"));
    const auto future      = frontend.prepare(next_turn);
    const auto& next_data  = FrontendFactory::inspect(future);
    const auto& boundary   = data.identity.rewrite_checkpoint;
    // The ids diverge at the prompt's last one; the checkpoint ends just before it, after `<think>`.
    const auto shared = static_cast<std::size_t>(std::mismatch(data.token_ids.begin(), data.token_ids.end(),
        next_data.token_ids.begin(), next_data.token_ids.end()).first - data.token_ids.begin());
    int failures = check(shared + 1 == data.token_ids.size(), "the fixture no longer diverges at the prompt's last id");
    failures += check(boundary && boundary->kind == sinfer::family::RewriteCheckpointKind::TurnClosure &&
                          boundary->frontier == shared,
                      "a Jinja turn checkpoint was not the next turn's token prefix");
    return failures;
}

int test_jinja_thinking_retention() {
    int failures = 0;
    for (const std::string gate : {"preserve_thinking", "not clear_thinking", "true", "false"}) {
        const auto& base = official_tokenizer_dir();
        FrontendResources artifact;
        artifact.tokenizer_json = read_file((base + "/tokenizer.json").c_str());
        artifact.tokenizer_config_json = read_file((base + "/tokenizer_config.json").c_str());
        artifact.generation_config_json = read_file((base + "/generation_config.json").c_str());
        artifact.chat_template_jinja =
            "{% for m in messages %}{{ m.role }}:"
            "{% if m.reasoning_content is defined and (" + gate + ") %}"
            "<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% endif %}";
        auto config = nlohmann::json::parse(artifact.tokenizer_config_json);
        config["chat_template"] = artifact.chat_template_jinja;
        artifact.tokenizer_config_json = config.dump();
        const Frontend frontend = FrontendFactory::create_component(artifact, false);
        const auto message = [](sinfer::ChatRole role, std::string content) {
            sinfer::ChatMessage m;
            m.role = role;
            m.parts.push_back({.kind=sinfer::MessagePartKind::Text, .text=std::move(content)});
            return m;
        };
        sinfer::PromptInput input;
        auto old = message(sinfer::ChatRole::Assistant, "old answer");
        old.reasoning_content = "historical reasoning";
        auto current = message(sinfer::ChatRole::Assistant, "current answer");
        current.reasoning_content = "active reasoning";
        input.messages = {message(sinfer::ChatRole::User, "first"), old,
                          message(sinfer::ChatRole::Assistant, "<think>embedded reasoning</think>embedded answer"),
                          message(sinfer::ChatRole::User, "second"), current,
                          message(sinfer::ChatRole::Tool, "tool result")};
        const auto render = [&] {
            const auto prompt = frontend.prepare(input);
            const auto& data = FrontendFactory::inspect(prompt);
            failures += check(frontend.count_tokens(input) == data.token_ids.size(),
                              "thinking retention differs between counting and preparation");
            std::string text;
            for (const auto& piece : frontend.token_texts(data.token_ids)) { text += piece; }
            return text;
        };
        // The artifact's template decides what of a completed turn's reasoning it renders, as
        // under vLLM and transformers: the frontend no longer strips it first. A template that
        // gates on the retention variables drops it by default; one that always renders it
        // (`true`) keeps it; the content is rendered as the client sent it either way.
        const auto dropped = render();
        failures += check((dropped.find("historical reasoning") == std::string::npos) == (gate != "true") &&
                          dropped.find("embedded reasoning") != std::string::npos &&
                          dropped.find("old answer") != std::string::npos &&
                          dropped.find("embedded answer") != std::string::npos,
                          "the Jinja default did not render completed turns as the template does");
        if (gate == "true") {
            failures += check(dropped.find("active reasoning") != std::string::npos,
                              "the current tool turn's reasoning was removed");
        }
        const auto cached = frontend.prepare(input);
        const auto& cached_data = FrontendFactory::inspect(cached);
        auto next_turn = input;
        next_turn.messages.push_back(message(sinfer::ChatRole::Assistant, "generated answer"));
        next_turn.messages.push_back(message(sinfer::ChatRole::User, "next question"));
        const auto future = frontend.prepare(next_turn);
        const auto& future_data = FrontendFactory::inspect(future);
        const auto boundary = cached_data.identity.rewrite_checkpoint;
        failures += check(boundary && boundary->frontier > 0 &&
            boundary->frontier <= future_data.token_ids.size() &&
            std::equal(cached_data.token_ids.begin(), cached_data.token_ids.begin() + boundary->frontier,
                       future_data.token_ids.begin()),
            "Jinja rewrite checkpoint did not preserve a stable prefix across a new user turn");
        input.options.preserve_thinking = true;
        if (gate == "false") {
            failures += check(throws_invalid_argument([&] { (void)render(); }),
                              "unsupported Jinja reasoning retention was silently accepted");
            failures += check(throws_invalid_argument([&] { (void)frontend.count_tokens(input); }),
                              "token counting ignored unsupported reasoning retention");
        } else {
            const auto retained = render();
            failures += check(retained.find("historical reasoning") != std::string::npos &&
                              retained.find("embedded reasoning") != std::string::npos,
                              "Jinja did not honor requested reasoning retention");
        }
    }
    return failures;
}

int test_closed_thinking_parts() {
    auto previous = chat_message(sinfer::ChatRole::Assistant, "<thought>secret</th");
    previous.reasoning_content = "also secret";
    previous.parts.push_back(fi::ChatPart::image({}));
    previous.parts.push_back(fi::ChatPart::text_part("ought>answer"));
    auto current = chat_message(sinfer::ChatRole::Assistant, "<thought>current</thought>answer");
    current.reasoning_content = "current field";
    std::vector<fi::ChatMessage> messages{
        chat_message(sinfer::ChatRole::User, "first"), previous,
        chat_message(sinfer::ChatRole::User, "next"), current,
        chat_message(sinfer::ChatRole::User, "<tool_response>result</tool_response>")};
    fi::discard_closed_thinking(messages, {.open="<thought>", .close="</thought>"});
    int failures = check(messages[1].reasoning_content.empty() && messages[1].parts[0].text.empty() &&
                         messages[1].parts[1].kind == fi::ChatPartKind::Image &&
                         messages[1].parts[2].text == "answer",
                         "thinking removal lost media or mishandled split custom markers");
    failures += check(messages[3].reasoning_content == "current field" &&
                      messages[3].parts[0].text == current.parts[0].text,
                      "legacy tool response was mistaken for a new user turn");
    return failures;
}

// response_format under thinking (JsonConstraintCompiler::compile_after), on the real vocabulary: the schema
// waits for the reasoning the prompt opened, the model's own close token ends it, and the output splits into
// the thought and the JSON answer as free text does.
int test_json_after_reasoning() {
    const auto& base = official_tokenizer_dir();
    FrontendResources artifact;
    artifact.tokenizer_json         = read_file((base + "/tokenizer.json").c_str());
    artifact.tokenizer_config_json  = read_file((base + "/tokenizer_config.json").c_str());
    artifact.generation_config_json = read_file((base + "/generation_config.json").c_str());
    artifact.chat_template_jinja    = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
                                      "{% if add_generation_prompt %}assistant:<think>\n{% endif %}";
    auto config                     = nlohmann::json::parse(artifact.tokenizer_config_json);
    config["chat_template"]         = artifact.chat_template_jinja;
    artifact.tokenizer_config_json  = config.dump();
    const Frontend frontend         = FrontendFactory::create_component(artifact, false);
    sinfer::ChatMessage question;
    question.role = sinfer::ChatRole::User;
    question.parts.push_back({.kind = sinfer::MessagePartKind::Text, .text = "Is the report done? Answer in JSON."});
    sinfer::PromptInput input;
    input.messages.push_back(std::move(question));
    input.options.add_generation_prompt = true;
    input.options.enable_thinking       = true;
    const auto prompt = frontend.prepare(std::move(input));
    int failures = check(FrontendFactory::inspect(prompt).starts_in_reasoning,
                         "a prompt that ends inside <think> was not marked as starting in reasoning");
    const auto constraint = frontend.compile_json_constraint_after_reasoning(
        R"({"type":"object","properties":{"done":{"type":"boolean"}},"required":["done"],"additionalProperties":false})");
    const std::optional<sinfer::TokenId> close = frontend.token_id("</think>");
    failures += check(constraint != nullptr && close.has_value(),
                      "a model whose prompt opens <think> had no JSON constraint after its reasoning");
    if (constraint == nullptr || !close) { return failures; }

    std::vector<sinfer::TokenId> tokens = frontend.encode_fragment("The report has no links, so not yet.\n");
    const std::size_t closed = tokens.size(); // the close token's index
    tokens.push_back(*close);
    for (const char* piece : {"\n\n", "{\"done\": false}"}) {
        for (const sinfer::TokenId id : frontend.encode_fragment(piece)) { tokens.push_back(id); }
    }
    const std::vector<int> stops = official_tokenizer().default_stop_token_ids();
    std::vector<std::int32_t> mask((official_tokenizer().vocabulary_size() + 31) / 32);
    const auto allowed = [&](int id) { return ((static_cast<std::uint32_t>(mask[id / 32]) >> (id % 32)) & 1U) != 0; };
    auto state  = constraint->create_state();
    bool follows = true;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        state->fill(mask);
        if (i == 0) {
            failures += check(!stops.empty() && !allowed(stops.front()) && allowed(*close),
                              "the reasoning could stop before closing, or could not close");
        }
        follows = follows && allowed(tokens[i]) && state->try_accept(tokens[i]);
    }
    failures += check(follows, "the constraint refused a thought, its close, the separator or the JSON after it");
    state->fill(mask);
    failures += check(allowed(stops.front()), "the finished JSON answer could not stop");
    auto prose = constraint->create_state();
    for (std::size_t i = 0; i <= closed; ++i) { prose->accept(tokens[i]); }
    failures += check(!prose->try_accept(frontend.encode_fragment("Sure").front()),
                      "prose was allowed once the reasoning closed");

    auto session = frontend.make_output_session(prompt, {});
    (void)session.preview(tokens, static_cast<std::uint32_t>(tokens.size()), sinfer::FinishReason::OutputLimit);
    const PublishedOutput output = session.commit_preview();
    failures += check(channel_text(output, sinfer::OutputChannel::Reasoning).starts_with("The report has no links") &&
                          channel_text(output, sinfer::OutputChannel::Content) == "{\"done\": false}",
                      "the JSON answer was not split from the reasoning before it");
    return failures;
}

/// Qwen4's release: a template whose first line calls it a compatibility template, and the protocol tokens special.
/// Its tool calls are read with Qwen4's null literals (PromptCapabilities::qwen4_tool_arguments) whatever renders the
/// prompt; another template on the same vocabulary is not Qwen4.
int test_qwen4_tool_arguments_capability() {
    const std::string& base = official_tokenizer_dir();
    const auto protocol = [](const nlohmann::json& added) {
        const std::string content = added.value("content", "");
        return content == "<think>" || content == "</think>" || content == "<tool_call>" || content == "</tool_call>";
    };
    nlohmann::json vocabulary = nlohmann::json::parse(read_file((base + "/tokenizer.json").c_str()));
    for (auto& added : vocabulary["added_tokens"]) {
        if (protocol(added)) { added["special"] = true; }
    }
    nlohmann::json base_config = nlohmann::json::parse(read_file((base + "/tokenizer_config.json").c_str()));
    if (base_config.contains("added_tokens_decoder")) {
        for (auto& [id, added] : base_config["added_tokens_decoder"].items()) {
            if (protocol(added)) { added["special"] = true; }
        }
    }
    constexpr std::string_view kCompatibility =
        "{#- Qwen4 Jinja chat template for compatibility only. -#}\n"
        "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
        "{%- if tools -%}<tool_call>\n<function=f>\n<parameter=p>\nv\n</parameter>\n</function>\n</tool_call>"
        "{%- endif -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>\n{%- endif -%}";
    const auto capabilities = [&](std::string_view jinja) {
        FrontendResources artifact;
        artifact.tokenizer_json  = vocabulary.dump();
        nlohmann::json config    = base_config;
        config["chat_template"]  = std::string(jinja);
        artifact.tokenizer_config_json  = config.dump();
        artifact.chat_template_jinja    = std::string(jinja);
        artifact.generation_config_json = read_file((base + "/generation_config.json").c_str());
        return FrontendFactory::create_component(artifact, false).prompt_capabilities();
    };
    const sinfer::PromptCapabilities qwen4 = capabilities(kCompatibility);
    int failures = check(qwen4.qwen4_tool_arguments && qwen4.qwen4_native_chat && qwen4.qwen3_coder_tool_calls,
                         "a Qwen4 release was not read as one");
    const char* previous = std::getenv("SUROGATE_SERVE_QWEN4_NATIVE_CHAT");
    const std::string kept = previous != nullptr ? previous : "";
    ::setenv("SUROGATE_SERVE_QWEN4_NATIVE_CHAT", "0", 1);
    const sinfer::PromptCapabilities templated = capabilities(kCompatibility);
    if (previous != nullptr) {
        ::setenv("SUROGATE_SERVE_QWEN4_NATIVE_CHAT", kept.c_str(), 1);
    } else {
        ::unsetenv("SUROGATE_SERVE_QWEN4_NATIVE_CHAT");
    }
    failures += check(templated.qwen4_tool_arguments && !templated.qwen4_native_chat,
                      "rendering a Qwen4 release through its template changed how its calls are read");
    const sinfer::PromptCapabilities other = capabilities(kCompatibility.substr(kCompatibility.find('\n') + 1));
    failures += check(!other.qwen4_tool_arguments && !other.qwen4_native_chat,
                      "a template that does not say it is Qwen4's was read as Qwen4's");
    return failures;
}

int test_jinja_template_reasoning_effort() {
    // The artifact's own tokenizer, so the prompt below is the text the model would
    // be given, and its own Jinja rather than a hand-written reproduction.
    const std::string& base = official_tokenizer_dir();
    FrontendResources artifact;
    artifact.tokenizer_json = read_file((base + "/tokenizer.json").c_str());
    nlohmann::json config = nlohmann::json::parse(read_file((base + "/tokenizer_config.json").c_str()));
    config["chat_template"] = std::string(kEffortJinjaTemplate);
    artifact.tokenizer_config_json = config.dump();
    artifact.chat_template_jinja = std::string(kEffortJinjaTemplate);
    artifact.generation_config_json = read_file((base + "/generation_config.json").c_str());

    const Frontend frontend = FrontendFactory::create_component(artifact, false);
    const sinfer::PromptCapabilities capabilities = frontend.prompt_capabilities();
    int failures = check(capabilities.reasoning_effort.low && capabilities.reasoning_effort.high &&
                             capabilities.reasoning_effort.max && !capabilities.reasoning_effort.medium &&
                             capabilities.reasoning_effort.default_effort == sinfer::ReasoningEffort::Max,
                         "the frontend did not take its effort vocabulary from the artifact's own "
                         "template");
    failures += check(capabilities.reasoning_turn && !capabilities.enable_thinking,
                      "a template that always thinks and offers no switch was described as one "
                      "that can be switched");

    const auto render = [&](std::optional<sinfer::ReasoningEffort> effort) {
        sinfer::ChatMessage message;
        message.role = sinfer::ChatRole::User;
        message.parts.push_back(
            sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "hello", .media = {}});
        sinfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.options.reasoning_effort = effort;
        const sinfer::family::PreparedPrompt prompt = frontend.prepare(std::move(input));
        const sinfer::family::PreparedPromptData& data = FrontendFactory::inspect(prompt);
        std::string text;
        for (const std::string& piece : frontend.token_texts(data.token_ids)) {
            text += piece;
        }
        return std::pair<std::string, bool>{text, data.starts_in_reasoning};
    };

    const auto [low_text, low_reasoning] = render(sinfer::ReasoningEffort::Low);
    failures += check(low_text.find("Reasoning Effort: low") != std::string::npos,
                      "the requested reasoning effort never reached the artifact's template");
    failures += check(low_reasoning, "a prompt that ends inside <think> was not marked as starting in reasoning");
    const auto [default_text, ignored_flag] = render(std::nullopt);
    (void)ignored_flag;
    failures += check(default_text.find("Reasoning Effort: max") != std::string::npos,
                      "asking for no effort did not leave the template its own default");
    failures += check(throws_invalid_argument([&] { (void)render(sinfer::ReasoningEffort::Medium); }),
                      "an effort this template ignores was rendered as its default instead of "
                      "being refused");

    // Counting a prompt renders it the same way. It used to render only the
    // hand-written templates, so counting one of these threw.
    sinfer::ChatMessage counted;
    counted.role = sinfer::ChatRole::User;
    counted.parts.push_back(sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "hello", .media = {}});
    sinfer::PromptInput count_input;
    count_input.messages.push_back(std::move(counted));
    count_input.options.reasoning_effort = sinfer::ReasoningEffort::Low;
    std::uint32_t counted_tokens = 0;
    try {
        counted_tokens = frontend.count_tokens(std::move(count_input));
    } catch (const std::exception& error) {
        std::cerr << "count_tokens refused an artifact's own template: " << error.what() << '\n';
    }
    sinfer::ChatMessage prepared_message;
    prepared_message.role = sinfer::ChatRole::User;
    prepared_message.parts.push_back(
        sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "hello", .media = {}});
    sinfer::PromptInput prepared_input;
    prepared_input.messages.push_back(std::move(prepared_message));
    prepared_input.options.reasoning_effort = sinfer::ReasoningEffort::Low;
    const sinfer::family::PreparedPrompt prompt = frontend.prepare(std::move(prepared_input));
    failures += check(counted_tokens == FrontendFactory::inspect(prompt).token_ids.size() && counted_tokens != 0,
                      "counting a prompt disagreed with preparing it");
    return failures;
}

int test_rewrite_checkpoint_trace() {
    const std::string assistant_header = "<|im_start|>assistant\n";
    fi::ChatMessage first              = chat_message(sinfer::ChatRole::Assistant, "");
    first.reasoning_content            = "first thought";
    first.parts.front().text           = "first answer";
    fi::ChatMessage second             = chat_message(sinfer::ChatRole::Assistant, "");
    second.reasoning_content           = "second thought";
    second.parts.front().text          = "second answer";

    const std::vector<fi::ChatMessage> tool_loop{
        chat_message(sinfer::ChatRole::User, "question"), first,
        chat_message(sinfer::ChatRole::Tool, "result one"), second,
        chat_message(sinfer::ChatRole::Tool, "result two")};
    const fi::RenderedChat open    = render_chat(tool_loop);
    const std::size_t first_header = open.text.find(assistant_header);
    int failures =
        check(first_header != std::string::npos && open.rewrite_checkpoint &&
                  open.rewrite_checkpoint->kind ==
                      sinfer::family::RewriteCheckpointKind::TurnClosure &&
                  open.rewrite_checkpoint->offset == first_header + assistant_header.size(),
              "tool loop did not retain its first assistant turn-closure boundary");

    fi::ChatRenderOptions preserve;
    preserve.preserve_thinking         = true;
    const fi::RenderedChat preserved   = render_chat(tool_loop, preserve);
    const std::size_t preserved_header = preserved.text.rfind(assistant_header);
    failures += check(preserved_header != std::string::npos && preserved.rewrite_checkpoint &&
                          preserved.rewrite_checkpoint->kind ==
                              sinfer::family::RewriteCheckpointKind::ResponseReplay &&
                          preserved.rewrite_checkpoint->offset == preserved.text.size() &&
                          preserved.text.ends_with("<think>\n"),
                      "preserve_thinking did not publish the complete generation prologue");

    preserve.enable_thinking           = false;
    const fi::RenderedChat nonthinking = render_chat(tool_loop, preserve);
    failures += check(nonthinking.rewrite_checkpoint &&
                          nonthinking.rewrite_checkpoint->kind ==
                              sinfer::family::RewriteCheckpointKind::ResponseReplay &&
                          nonthinking.rewrite_checkpoint->offset == nonthinking.text.size() &&
                          nonthinking.text.ends_with("<think>\n\n</think>\n\n"),
                      "non-thinking response replay did not retain its complete generation "
                      "prologue");

    std::vector<fi::ChatMessage> next_turn = tool_loop;
    next_turn.push_back(chat_message(sinfer::ChatRole::User, "next question"));
    const fi::RenderedChat next    = render_chat(next_turn);
    const std::size_t final_header = next.text.rfind(assistant_header);
    failures += check(final_header != std::string::npos && next.rewrite_checkpoint &&
                          next.rewrite_checkpoint->kind ==
                              sinfer::family::RewriteCheckpointKind::TurnClosure &&
                          next.rewrite_checkpoint->offset == final_header + assistant_header.size(),
                      "new user turn did not move the rewrite boundary to its generation opener");

    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    const fi::RenderedChat no_assistant =
        render_chat({chat_message(sinfer::ChatRole::User, "question")}, no_generation);
    failures += check(!no_assistant.rewrite_checkpoint,
                      "boundary-less prompt unexpectedly published a rewrite boundary");

    no_generation.preserve_thinking                     = true;
    const fi::RenderedChat preserved_without_generation = render_chat(tool_loop, no_generation);
    failures += check(!preserved_without_generation.rewrite_checkpoint,
                      "response-replay boundary was published without a generation opener");
    no_generation.preserve_thinking = false;

    const fi::RenderedChat wrapped = render_chat(
        {chat_message(sinfer::ChatRole::User, "question"), first,
         chat_message(sinfer::ChatRole::User, "<tool_response>compat result</tool_response>"),
         second},
        no_generation);
    const std::size_t wrapped_first = wrapped.text.find(assistant_header);
    failures +=
        check(wrapped.rewrite_checkpoint &&
                  wrapped.rewrite_checkpoint->kind ==
                      sinfer::family::RewriteCheckpointKind::TurnClosure &&
                  wrapped.rewrite_checkpoint->offset == wrapped_first + assistant_header.size(),
              "bare tool-response wrapper incorrectly advanced the real user turn");
    return failures;
}

int test_official_resource_guards() {
    // Which token a checkpoint pads with says nothing about the text it tokenizes --
    // the exporters of one checkpoint disagree, unsloth naming <|vision_pad|> where
    // the official repositories name <|endoftext|> -- so it must be stated and that
    // is all. What identifies a registered checkpoint is asserted directly, by its
    // token domain.
    FrontendResources exporter_pad = resources();
    nlohmann::json tokenizer_config = nlohmann::json::parse(exporter_pad.tokenizer_config_json);
    tokenizer_config["pad_token"]   = "<|vision_pad|>";
    exporter_pad.tokenizer_config_json = tokenizer_config.dump();
    int failures = check(!throws_invalid_argument([&] { (void)FrontendFactory::create_component(exporter_pad); }),
                         "an exporter's own pad token was refused");
    FrontendResources no_pad = resources();
    tokenizer_config = nlohmann::json::parse(no_pad.tokenizer_config_json);
    tokenizer_config.erase("pad_token");
    no_pad.tokenizer_config_json = tokenizer_config.dump();
    failures += check(throws_invalid_argument([&] { (void)FrontendFactory::create_component(no_pad); }),
                      "a tokenizer_config.json stating no pad token was accepted");

    FrontendResources mismatched       = resources();
    nlohmann::json mismatched_config   = nlohmann::json::parse(mismatched.tokenizer_config_json);
    mismatched_config["chat_template"] = reasoning_effort_template_source();
    mismatched.tokenizer_config_json   = mismatched_config.dump();
    failures +=
        check(throws_invalid_argument([&] { (void)FrontendFactory::create_component(mismatched); }),
              "different standalone and tokenizer-config chat templates were accepted");

    // A template this family reproduces by no hand-written renderer is served as the
    // artifact wrote it, through the tokenizer. It carries no reasoning turn and no
    // switch, and being asked establishes that rather than a digest assuming it.
    FrontendResources unknown = resources("{{ messages }}");
    const Frontend unknown_frontend = FrontendFactory::create_component(unknown, /*vision_enabled=*/false);
    const sinfer::PromptCapabilities unknown_capabilities = unknown_frontend.prompt_capabilities();
    failures += check(!unknown_capabilities.enable_thinking && !unknown_capabilities.reasoning_turn &&
                          !unknown_capabilities.reasoning_effort.any(),
                      "a template that offers neither a reasoning turn nor a switch was credited "
                      "with one");

    const Frontend effort_frontend =
        FrontendFactory::create_component(resources(reasoning_effort_template_source()), false);
    const sinfer::PromptCapabilities capabilities = effort_frontend.prompt_capabilities();
    failures +=
        check(capabilities.reasoning_effort.low && capabilities.reasoning_effort.medium &&
                  capabilities.reasoning_effort.xhigh &&
                  capabilities.reasoning_effort.default_effort == sinfer::ReasoningEffort::XHigh,
              "Frontend did not expose capabilities from its loaded chat template");

    return failures;
}

int test_text_and_image_prepare(const Frontend& frontend) {
    sinfer::ChatMessage text_message;
    text_message.role = sinfer::ChatRole::User;
    text_message.parts.push_back(
        sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "x", .media = {}});
    sinfer::PromptInput text_input;
    text_input.messages.push_back(std::move(text_message));
    auto text             = frontend.prepare(std::move(text_input));
    const auto& text_data = FrontendFactory::inspect(text);
    const std::vector<sinfer::TokenId> expected{248045, 30, 0, 248046, 32, 248045, 31, 248068, 32};
    int failures =
        check(text_data.token_ids == expected, "text frontend did not render/tokenize chat");
    failures += check(text_data.identity.rewrite_checkpoint &&
                          text_data.identity.rewrite_checkpoint->kind ==
                              sinfer::family::RewriteCheckpointKind::TurnClosure &&
                          text_data.identity.rewrite_checkpoint->frontier == 7 &&
                          text_data.starts_in_reasoning && !text_data.has_media(),
                      "text frontend did not preserve prefix/thinking identity");
    failures +=
        check(text_data.position_axis(0).back() == 8 && text_data.position_axis(1).back() == 8 &&
                  text_data.position_axis(2).back() == 8,
              "text frontend did not construct axis-major positions");

    sinfer::ChatMessage preserved_message;
    preserved_message.role = sinfer::ChatRole::User;
    preserved_message.parts.push_back(
        sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "x", .media = {}});
    sinfer::PromptInput preserved_input;
    preserved_input.messages.push_back(std::move(preserved_message));
    preserved_input.options.preserve_thinking = true;
    const auto preserved_prompt               = frontend.prepare(std::move(preserved_input));
    const auto& preserved_data                = FrontendFactory::inspect(preserved_prompt);
    failures += check(preserved_data.identity.rewrite_checkpoint &&
                          preserved_data.identity.rewrite_checkpoint->kind ==
                              sinfer::family::RewriteCheckpointKind::ResponseReplay &&
                          preserved_data.identity.rewrite_checkpoint->frontier ==
                              preserved_data.token_ids.size(),
                      "preserve-thinking prompt did not publish a prompt-frontier response "
                      "checkpoint");

    sinfer::ChatMessage nonthinking_message;
    nonthinking_message.role = sinfer::ChatRole::User;
    nonthinking_message.parts.push_back(
        sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "x", .media = {}});
    sinfer::PromptInput nonthinking_input;
    nonthinking_input.messages.push_back(std::move(nonthinking_message));
    nonthinking_input.options.preserve_thinking = true;
    nonthinking_input.options.enable_thinking   = false;
    const auto nonthinking_prompt               = frontend.prepare(std::move(nonthinking_input));
    const auto& nonthinking_data                = FrontendFactory::inspect(nonthinking_prompt);
    failures += check(nonthinking_data.identity.rewrite_checkpoint &&
                          nonthinking_data.identity.rewrite_checkpoint->kind ==
                              sinfer::family::RewriteCheckpointKind::ResponseReplay &&
                          nonthinking_data.identity.rewrite_checkpoint->frontier ==
                              nonthinking_data.token_ids.size() &&
                          !nonthinking_data.starts_in_reasoning,
                      "non-thinking prompt did not publish a prompt-frontier response checkpoint");

    sinfer::MessagePart image;
    image.kind              = sinfer::MessagePartKind::Media;
    image.media.kind        = sinfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    sinfer::ChatMessage image_message;
    image_message.role = sinfer::ChatRole::User;
    image_message.parts.push_back(std::move(image));
    sinfer::PromptInput image_input;
    image_input.messages.push_back(std::move(image_message));
    auto prepared             = frontend.prepare(std::move(image_input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    const std::array<sinfer::TokenId, 3> continuation{0, 248069, 32};
    const auto extended = prepared.with_suffix(continuation);
    const auto& extended_data = FrontendFactory::inspect(extended);
    const auto original_count = prepared_data.token_ids.size();
    failures += check(extended_data.token_ids.size() == original_count + continuation.size() &&
                          std::equal(prepared_data.token_ids.begin(), prepared_data.token_ids.end(), extended_data.token_ids.begin()) &&
                          std::equal(continuation.begin(), continuation.end(), extended_data.token_ids.begin() + original_count) &&
                          extended_data.media_payloads == prepared_data.media_payloads &&
                          extended_data.vision_items.size() == prepared_data.vision_items.size() &&
                          extended_data.rope_delta == prepared_data.rope_delta &&
                          !extended_data.identity.reusable && !extended_data.identity.rewrite_checkpoint,
                      "image continuation lost tokens, media payloads or position identity");
    for (int axis = 0; axis < 3; ++axis) {
        const auto old_positions = prepared_data.position_axis(axis);
        const auto new_positions = extended_data.position_axis(axis);
        failures += check(std::equal(old_positions.begin(), old_positions.end(), new_positions.begin()) &&
                              new_positions[original_count] == static_cast<std::int64_t>(original_count) + prepared_data.rope_delta &&
                              new_positions.back() == static_cast<std::int64_t>(original_count + 2) + prepared_data.rope_delta,
                          "image continuation corrupted mRoPE axes or their decode offset");
    }
    failures += check(prepared_data.has_media() && prepared_data.vision_items.size() == 1,
                      "image frontend did not retain one Vision item");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "image frontend grid/patch/placeholder geometry is incorrect");
        if (!item.token_spans.empty()) {
            const std::size_t span = item.token_spans.front().begin;
            failures += check(
                prepared_data.position_axis(0)[span] == prepared_data.position_axis(1)[span] &&
                    prepared_data.position_axis(1)[span] == prepared_data.position_axis(2)[span] &&
                    prepared_data.position_axis(1)[span + 2] ==
                        prepared_data.position_axis(1)[span] + 1 &&
                    prepared_data.position_axis(2)[span + 1] ==
                        prepared_data.position_axis(2)[span] + 1,
                "image frontend MRoPE positions are incorrect");
        }
    }
    const std::span<const std::uint16_t> image_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        image_patches.size() == 16 * 1536 && prepared_data.prepare.raw_patches == 16 &&
            prepared_data.prepare.vision_tokens == 4 && prepared_data.identity.reusable &&
            prepared_data.identity.rewrite_checkpoint &&
            prepared_data.identity.rewrite_checkpoint->kind ==
                sinfer::family::RewriteCheckpointKind::TurnClosure &&
            prepared_data.identity.rewrite_checkpoint->frontier < prepared_data.token_ids.size(),
        "image frontend did not own the expected patch payload and identity");
    if (image_patches.size() == 16 * 1536) {
        failures += check(image_patches[0] == bf16_bits(-1.0F) &&
                              image_patches[1] == bf16_bits(1.0F / 127.5F - 1.0F) &&
                              image_patches[256] == bf16_bits(-1.0F) &&
                              image_patches[1536] == bf16_bits(16.0F / 127.5F - 1.0F),
                          "image frontend patch normalization/order is incorrect");
    }
    return failures;
}

int test_checkpoint_vision_ids_and_jinja() {
    auto owned = resources("{% for message in messages %}{{ message.content }}{% endfor %}");
    auto tokenizer = nlohmann::json::parse(owned.tokenizer_json);
    auto config = nlohmann::json::parse(owned.tokenizer_config_json);
    for (auto [old_id, new_id] : {std::pair{248053,151652}, {248054,151653},
                                 {248056,151655}, {248057,151656}}) {
        auto& decoder = config["added_tokens_decoder"];
        decoder[std::to_string(new_id)] = decoder.at(std::to_string(old_id));
        decoder.erase(std::to_string(old_id));
        for (auto& token : tokenizer["added_tokens"]) {
            if (token["id"] == old_id) { token["id"] = new_id; }
        }
    }
    owned.tokenizer_json = tokenizer.dump();
    owned.tokenizer_config_json = config.dump();
    const auto frontend = FrontendFactory::create_component(owned);
    const auto prepared = frontend.prepare(image_input());
    const auto& data = FrontendFactory::inspect(prepared);
    int failures = check(data.vision_items.size() == 1 && data.prepare.vision_tokens == 4,
                         "checkpoint vision token IDs or Jinja image preparation failed");
    failures += check(std::count(data.token_ids.begin(), data.token_ids.end(), 151655) == 4,
                      "image placeholders did not use the checkpoint tokenizer IDs");
    failures += check(frontend.count_tokens(image_input()) == data.token_ids.size(),
                      "Jinja media count_tokens disagrees with preparation");
    return failures;
}

int test_lfm2_image_preparation() {
    auto owned = resources("{% for message in messages %}{{ message.content }}{% endfor %}");
    auto tokenizer = nlohmann::json::parse(owned.tokenizer_json);
    auto config = nlohmann::json::parse(owned.tokenizer_config_json);
    for (auto [id, text] : {std::pair{40, "<image>"}, {41, "<|image_start|>"}, {42, "<|image_end|>"}, {43, "Time 0.000s: "}}) {
        tokenizer["added_tokens"].push_back(added(id, text, true));
        config["added_tokens_decoder"][std::to_string(id)] = decoder_added(text, true);
    }
    owned.tokenizer_json = tokenizer.dump();
    owned.tokenizer_config_json = config.dump();
    owned.preprocessor_config_json =
        R"({"image_processor_type":"Lfm2VlImageProcessor","image_token_id":40,"min_image_tokens":4,"max_image_tokens":256,"do_image_splitting":false})";
    owned.video_preprocessor_config_json.clear();
    const auto frontend = FrontendFactory::create_component(owned);
    const auto prepared = frontend.prepare(image_input());
    const auto& data = FrontendFactory::inspect(prepared);
    int failures = check(data.vision_items.size() == 1 && data.media_payloads.size() == 1 &&
        data.prepare.raw_patches == 16 && data.prepare.vision_tokens == 4,
        "LFM2 image grid/token counts are incorrect");
    failures += check(frontend.count_tokens(image_input()) == data.token_ids.size(),
        "LFM2 image count_tokens disagrees with preparation");
    const auto patches = data.media_payloads.front()->span();
    failures += check(patches.size() == 16 * 768, "LFM2 image patch payload has the wrong width");
    // Original RGB values at (0,0), (0,1), (0,16), (16,0), then (0,32).
    // Check channel-last pixels inside patches and 2x2 patch blocks before the next block.
    for (auto [patch, y, x] : {std::array{0, 0, 0}, {1, 0, 16}, {2, 16, 0}, {4, 0, 32}}) {
        for (int channel = 0; channel < 3; ++channel) {
            const int factor = channel == 0 ? 1 : channel == 1 ? 3 : 7;
            const int value = ((y * 64 + x) * factor) & 255;
            failures += check(patches[patch * 768 + channel] == bf16_bits(value / 127.5F - 1.0F),
                "LFM2 image normalization or pixel-unshuffle order is incorrect");
        }
    }
    for (std::size_t i = 0; i < data.token_ids.size(); ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            failures += check(data.positions[axis * data.token_ids.size() + i] == i,
                "LFM2 images must use ordinary sequence positions");
        }
    }
    const auto reused = frontend.prepare(image_input());
    failures += check(FrontendFactory::inspect(reused).prepare.media_cache_hits == 1,
        "LFM2 image preparation did not reuse the cached payload");
    auto video = image_input();
    for (auto& part : video.messages.front().parts) {
        if (part.kind == sinfer::MessagePartKind::Media) { part.media.kind = sinfer::MediaKind::Video; }
    }
    const auto video_prompt = frontend.prepare(video);
    failures += check(FrontendFactory::inspect(video_prompt).prepare.vision_tokens == 4 &&
        frontend.count_tokens(video) == FrontendFactory::inspect(video_prompt).token_ids.size(),
        "LFM2 sampled video frame counts are wrong");
    return failures;
}

int test_gemma_media_preparation() {
    int failures = 0;
    for (const int version : {3,4,5,6}) { // 5 exercises Gemma 4's encoder-free input.
        const bool unified = version == 5;
        // Muse's templates take media as parts and write one placeholder each, which the processor expands.
        auto owned = resources(version == 6
            ? "{% for message in messages %}{% if message.content is string %}{{ message.content }}{% else %}"
              "{% for part in message.content %}{% if part.type == 'image' %}<|image_pad|>{% elif part.type == 'video' %}"
              "<|video_pad|>{% else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}"
            : "{% for message in messages %}{{ message.content }}{% endfor %}");
        auto tokenizer_json = nlohmann::json::parse(owned.tokenizer_json);
        auto tokenizer_config = nlohmann::json::parse(owned.tokenizer_config_json);
        tokenizer_json["added_tokens"].push_back(added(40,"00:00 ",false));
        tokenizer_config["added_tokens_decoder"]["40"] = decoder_added("00:00 ",false);
        owned.tokenizer_json = tokenizer_json.dump();
        owned.tokenizer_config_json = tokenizer_config.dump();
        const int patch = unified ? 48 : 16;
        const int merge = version == 3 || version == 6 ? 2 : unified ? 1 : 3;
        owned.preprocessor_config_json = nlohmann::json{
            {"gemma_version",version == 3 ? 3 : 4},{"encoder_free",int(unified)},
            {"image_token_id",248056},{"video_token_id",248057},
            {"image_token","<|image_pad|>"},{"video_token","<|video_pad|>"},
            {"boi_token","<|vision_start|>"},{"eoi_token","<|vision_end|>"},
            {"patch_size",patch},{"spatial_merge_size",merge},{"position_embeddings",32},
            {"image_seq_length",4},{"resample",2},{"size",{{"height",64},{"width",64}}}
        }.dump();
        owned.video_preprocessor_config_json = R"({"max_soft_tokens":4,"num_frames":4})";
        if (version == 6) {
            auto config = nlohmann::json::parse(owned.preprocessor_config_json);
            config["muse_glimmer"] = true; config["gemma_version"] = 0;
            config["temporal_patch_size"] = 2; config["resample"] = 1;
            owned.preprocessor_config_json = config.dump();
            owned.video_preprocessor_config_json.clear();
            for (const auto& token : {"<|vid_start|>","Time: 0.0s","<|vid_end|>"}) {
                const int id = 70 + tokenizer_json["added_tokens"].size();
                tokenizer_json["added_tokens"].push_back(added(id,token,false));
                tokenizer_config["added_tokens_decoder"][std::to_string(id)] = decoder_added(token,false);
            }
            owned.tokenizer_json = tokenizer_json.dump();
            owned.tokenizer_config_json = tokenizer_config.dump();
        }
        const auto frontend = FrontendFactory::create_component(owned);
        for (const bool video : {false,true}) {
            auto input = image_input();
            for (auto& part : input.messages.front().parts) {
                if (part.kind == sinfer::MessagePartKind::Media && video) { part.media.kind = sinfer::MediaKind::Video; }
            }
            const auto count = frontend.count_tokens(input);
            const auto prepared = frontend.prepare(input);
            const auto& data = FrontendFactory::inspect(prepared);
            failures += check(data.token_ids.size() == count && data.prepare.vision_tokens == 4 && data.vision_items.size() == 1,
                "Gemma media counts or timestamp expansion are wrong");
            const auto patches = data.media_payloads.front()->span();
            failures += check(patches.size() == std::size_t(4*merge*merge*3*patch*patch*(version == 6 ? 2 : 1)),
                "Gemma patch payload does not match encoder geometry");
            if (version == 6) {
                const std::size_t slab = 3 * patch * patch;
                for (std::size_t at = 0; at < patches.size(); at += slab * 2) {
                    failures += check(std::equal(patches.begin()+at, patches.begin()+at+slab,
                        patches.begin()+at+slab), "Muse still images and odd video frames must duplicate the temporal slab");
                }
            }
            if (!video) {
                failures += check(patches.front() == bf16_bits(unified ? 0.0F : -1.0F),
                    "Gemma image normalization is wrong");
            }
            for (std::size_t i=0;i<data.token_ids.size();++i) {
                failures += check(data.positions[i] == i && data.positions[data.token_ids.size()+i] == i,
                    "Gemma must use ordinary decoder positions");
            }
            const auto repeated = frontend.prepare(input);
            failures += check(FrontendFactory::inspect(repeated).prepare.media_cache_hits == 1,
                "Gemma did not reuse the prepared image/frame");
        }
        auto invalid = nlohmann::json::parse(owned.preprocessor_config_json);
        invalid["patch_size"] = 0;
        owned.preprocessor_config_json = invalid.dump();
        failures += check(throws_invalid_argument([&] { (void)FrontendFactory::create_component(owned); }),
            "Gemma accepted a zero patch size");
    }
    return failures;
}

int test_media_admission_uses_aggregate_resources(const Frontend& frontend) {
    constexpr std::size_t kMediaItems     = 17;
    const std::vector<std::uint8_t> bytes = gradient_ppm();
    sinfer::ChatMessage message;
    message.role = sinfer::ChatRole::User;
    for (std::size_t index = 0; index < kMediaItems; ++index) {
        sinfer::OwnedMedia media;
        media.kind        = sinfer::MediaKind::Image;
        media.bytes       = bytes;
        media.media_type  = "image/x-portable-pixmap";
        media.source_name = "aggregate-" + std::to_string(index) + ".ppm";
        message.parts.push_back(sinfer::MessagePart{
            .kind = sinfer::MessagePartKind::Media, .text = {}, .media = std::move(media)});
    }
    sinfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    int failures        = check(data.prepare.media_items == kMediaItems &&
                                    data.prepare.media_bytes == kMediaItems * bytes.size() &&
                                    data.prepare.raw_patches == kMediaItems * 16 &&
                                    data.prepare.vision_tokens == kMediaItems * 4 &&
                                    data.vision_items.size() == kMediaItems,
                                "frontend retained an item-count admission limit");

    fi::ProcessorOptions options;
    options.max_encoded_media_bytes = bytes.size() * 2 - 1;
    auto cache = std::make_shared<fi::MediaPreprocessCache>(sinfer::kDefaultMediaCacheBytes,
                                                            sinfer::kDefaultMediaLiveBytes);
    fi::Processor processor(official_tokenizer(), thinking_toggle_template(), options,
                            std::move(cache));
    fi::ChatMessage internal_message;
    internal_message.role = sinfer::ChatRole::User;
    for (std::size_t index = 0; index < 2; ++index) {
        internal_message.parts.push_back(
            fi::ChatPart::image(fi::MediaData{.bytes       = bytes,
                                              .media_type  = "image/x-portable-pixmap",
                                              .source_name = "byte-budget.ppm"}));
    }
    failures += check(throws_processor_budget([&] {
                          (void)processor.process(std::vector<fi::ChatMessage>{internal_message});
                      }),
                      "processor did not enforce the aggregate encoded-media byte budget");
    return failures;
}

int test_multimodal_prompt_over_removed_32k_cap(const Frontend& frontend) {
    const std::string long_text(40'000, 'x');
    const std::uint32_t counted =
        frontend.count_tokens(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const auto prepared =
        frontend.prepare(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(counted > 32'768 && data.token_ids.size() == counted,
                         "multimodal prompt retained the removed 32K frontend token cap");
    failures += check(data.has_media() && data.vision_items.size() == 1,
                      "long multimodal prompt lost its Vision item");
    return failures;
}

int test_attention_pairs_are_diagnostic(const Frontend& frontend) {
    constexpr std::uint64_t kRemovedAttentionPairLimit = 128ULL * 1024ULL * 1024ULL;
    const auto prepared =
        frontend.prepare(image_text_input(block_ppm(2048, 1536, 127), {}, "large-grid.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(data.prepare.attention_pairs > kRemovedAttentionPairLimit,
                         "test image did not exceed the removed attention-pair threshold");
    failures += check(data.prepare.raw_patches == 12'288 && data.prepare.vision_tokens == 3'072 &&
                          data.vision_items.size() == 1,
                      "large image did not retain its expected Vision geometry");
    return failures;
}

int test_video_prepare(const Frontend& frontend) {
    sinfer::MessagePart video;
    video.kind              = sinfer::MessagePartKind::Media;
    video.media.kind        = sinfer::MediaKind::Video;
    video.media.bytes       = gradient_ppm();
    video.media.media_type  = "image/x-portable-pixmap";
    video.media.source_name = "single-frame.ppm";
    sinfer::ChatMessage message;
    message.role = sinfer::ChatRole::User;
    message.parts.push_back(std::move(video));
    sinfer::PromptInput input;
    input.messages.push_back(std::move(message));

    auto prepared             = frontend.prepare(std::move(input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    int failures = check(prepared_data.vision_items.size() == 1 && prepared_data.has_media(),
                         "video frontend did not retain one Vision item");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.modality == sinfer::family::PromptModality::Video &&
                      item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.timestamps.size() == 1 && item.timestamps.front() == 0.0 &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "video frontend temporal/grid/placeholder metadata is incorrect");
    }
    const std::span<const std::uint16_t> video_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        video_patches.size() == 16 * 1536 && video_patches[0] == video_patches[256] &&
            prepared_data.prepare.raw_patches == 16 && prepared_data.prepare.vision_tokens == 4 &&
            prepared_data.prepare.media_cache_misses == 1 &&
            prepared_data.prepare.media_cache_hits == 0 && prepared_data.identity.reusable,
        "video frontend did not duplicate the odd temporal frame correctly");
    return failures;
}

int test_cross_round_stop(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    sinfer::StopPolicy stop;
    stop.strings.push_back(sinfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision =
        session.preview(std::array<sinfer::TokenId, 1>{1}, 2, sinfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "cross-round stop ended before the stop string was complete");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, sinfer::OutputChannel::Content) == "hello",
                      "cross-round stop did not retain the ambiguous suffix");

    const auto second_decision =
        session.preview(std::array<sinfer::TokenId, 1>{2}, 1, sinfer::FinishReason::OutputLimit);
    failures += check(second_decision.accepted_tokens == 1 &&
                          second_decision.finish_reason == sinfer::FinishReason::StopString,
                      "cross-round stop did not select the exact terminal token prefix");
    const auto second = session.commit_preview();
    failures += check(second.empty(), "stop marker or same-token suffix leaked to output");
    return failures;
}

int test_same_token_stop_priority(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    sinfer::StopPolicy stop;
    stop.strings = {
        sinfer::StopString{.text = "tail", .include_in_output = true},
        sinfer::StopString{.text = "OPtail"},
        sinfer::StopString{.text = "OP", .include_in_output = true},
    };
    auto session = frontend.make_output_session(prompt, stop);
    const auto decision =
        session.preview(std::array<sinfer::TokenId, 1>{2}, 2, sinfer::FinishReason::OutputLimit);
    int failures      = check(decision.accepted_tokens == 1 &&
                                  decision.finish_reason == sinfer::FinishReason::StopString,
                              "same-token stop strings did not select a terminal prefix");
    const auto output = session.commit_preview();
    failures += check(output.empty(),
                      "same-token stops did not prefer the earliest byte and declaration order");
    return failures;
}

int test_terminal_flush(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    sinfer::StopPolicy stop;
    stop.strings.push_back(sinfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision =
        session.preview(std::array<sinfer::TokenId, 1>{1}, 2, sinfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "terminal flush setup unexpectedly finished");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, sinfer::OutputChannel::Content) == "hello",
                      "terminal flush setup did not retain the possible stop suffix");

    const auto terminal = session.preview_terminal(sinfer::FinishReason::Cancelled);
    failures += check(terminal.accepted_tokens == 0 &&
                          terminal.finish_reason == sinfer::FinishReason::Cancelled,
                      "between-round terminal preview returned the wrong decision");
    const auto flushed = session.commit_preview();
    failures += check(channel_text(flushed, sinfer::OutputChannel::Content) == "ST",
                      "between-round terminal preview lost the pending stop suffix");
    return failures;
}

int test_reasoning_split(const Frontend& frontend) {
    sinfer::ChatMessage message;
    message.role = sinfer::ChatRole::User;
    message.parts.push_back(
        sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "x", .media = {}});
    sinfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.add_generation_prompt = true;
    input.options.enable_thinking       = true;
    auto prompt                         = frontend.prepare(std::move(input));
    auto session                        = frontend.make_output_session(prompt, {});
    const std::array<sinfer::TokenId, 2> tokens{3, 4};
    const auto decision = session.preview(tokens, 2, sinfer::FinishReason::OutputLimit);
    int failures        = check(decision.accepted_tokens == 2 &&
                                    decision.finish_reason == sinfer::FinishReason::OutputLimit,
                                "reasoning output did not finish at the requested token limit");
    const auto output   = session.commit_preview();
    failures += check(channel_text(output, sinfer::OutputChannel::Reasoning) == "thought",
                      "reasoning channel did not remove the close marker");
    failures += check(channel_text(output, sinfer::OutputChannel::Content) == "answer",
                      "content channel did not strip the post-thinking separator");
    failures += check(session.reasoning_tokens() == 2,
                      "reasoning token usage did not count accepted reasoning tokens exactly");
    // The second token completes the close marker: it is not one of the thought's own tokens.
    failures += check(session.thought_tokens() == 1, "the token that closed the thought was counted as thought");
    return failures;
}

sinfer::family::PreparedPrompt thinking_prompt(const Frontend& frontend) {
    sinfer::ChatMessage message;
    message.role = sinfer::ChatRole::User;
    message.parts.push_back(
        sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "x", .media = {}});
    sinfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.add_generation_prompt = true;
    input.options.enable_thinking       = true;
    return frontend.prepare(std::move(input));
}

int test_budgeted_stream(const Frontend& frontend) {
    const auto prompt = thinking_prompt(frontend);
    constexpr sinfer::TokenId open = 248068, close = 248069;
    const std::array<sinfer::TokenId, 8> tokens{3, 4, close, 0, open, 0, close, 0};
    int failures = 0;
    for (std::size_t width : {1U, 2U, 3U, 8U}) {
        sinfer::OutputOptions options;
        options.reasoning_delimiters = std::array{open, close};
        auto session = frontend.make_output_session(prompt, {}, options);
        std::string thought, answer;
        for (std::size_t pos = 0; pos < tokens.size();) {
            const auto count = std::min(width, tokens.size() - pos);
            (void)session.preview(std::span(tokens).subspan(pos, count),
                                  static_cast<std::uint32_t>(tokens.size() - pos), sinfer::FinishReason::OutputLimit);
            const auto out = session.commit_preview();
            thought += channel_text(out, sinfer::OutputChannel::Reasoning);
            answer += channel_text(out, sinfer::OutputChannel::Content);
            pos += count;
        }
        failures += check(thought == "thought</think>\n\nanswerx" && answer == "xx",
                          "a spelled delimiter switched channels or a second control span leaked");
        failures += check(session.reasoning_tokens() == 5, "usage disagreed with the capped token spans");
        failures += check(session.thought_tokens() == 3, "the thought count included a control token");
    }
    // A redundant control in the answer must not erase a literal assembled from ordinary pieces.
    const std::array<sinfer::TokenId, 10> repeated{0, close, 0, close, 3, 4, open, 0, close, 0};
    for (std::size_t width : {1U, 2U, 3U, 10U}) {
        sinfer::OutputOptions options;
        options.reasoning_delimiters = std::array{open, close};
        auto session = frontend.make_output_session(prompt, {}, options);
        std::string thought, answer;
        for (std::size_t pos = 0; pos < repeated.size();) {
            const auto count = std::min(width, repeated.size() - pos);
            const auto remaining = static_cast<std::uint32_t>(repeated.size() - pos);
            const auto decision = session.preview(std::span(repeated).subspan(pos, count), remaining,
                                                  sinfer::FinishReason::OutputLimit);
            failures += check(decision.accepted_tokens == count, "redundant close changed token acceptance");
            const auto published = session.commit_preview();
            thought += channel_text(published, sinfer::OutputChannel::Reasoning);
            answer += channel_text(published, sinfer::OutputChannel::Content);
            pos += count;
        }
        failures += check(thought == "xx" && answer == "xthought</think>\n\nanswerx",
                          "redundant dedicated closer published or literal markup changed");
        failures += check(session.reasoning_tokens() == 4, "redundant closer changed reasoning usage");
        failures += check(session.thought_tokens() == 2, "redundant closer changed the thought count");
    }
    auto raw = frontend.make_output_session(frontend.prepare_tokens({0}), {});
    (void)raw.preview(std::array<sinfer::TokenId, 3>{0, close, close}, 3, sinfer::FinishReason::OutputLimit);
    failures += check(channel_text(raw.commit_preview(), sinfer::OutputChannel::Content) == "x</think></think>",
                      "raw completion lost literal closers");
    return failures;
}

// Feeds a thought three tokens a round, `next()` choosing each, until the session finishes or
// `limit` tokens went in; returns the finish reason, the last round's accepted count and the
// tokens fed.
template <typename Next>
std::tuple<sinfer::FinishReason, std::uint32_t, std::size_t> feed_thought(
    sinfer::family::OutputSession& session, Next next, std::size_t limit) {
    sinfer::FinishReason reason = sinfer::FinishReason::None;
    std::uint32_t accepted      = 0;
    std::size_t fed             = 0;
    while (reason == sinfer::FinishReason::None && fed < limit) {
        std::array<sinfer::TokenId, 3> round{};
        for (sinfer::TokenId& token : round) { token = next(fed++); }
        const auto decision = session.preview(round, 1U << 20, sinfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        reason   = decision.finish_reason;
        accepted = decision.accepted_tokens;
    }
    return {reason, accepted, fed};
}

// StopPolicy::thinking_guard (--thinking-loop-guard, --thinking-answer-reserve; thinking_loop.h).
int test_thinking_guard(const Frontend& frontend) {
    int failures = 0;
    // Tokens that decode inside the thought without closing it or holding back a marker prefix.
    constexpr std::array<sinfer::TokenId, 7> plain{0, 1, 2, 7, 30, 31, 32};
    sinfer::StopPolicy loop;
    loop.thinking_guard.loop = true;
    {
        // A thought that cycles (period 5) repeats every position from its 42nd token on, so the
        // first round past 2,048 tokens ends it, taken whole.
        auto prompt  = thinking_prompt(frontend);
        auto session = frontend.make_output_session(prompt, loop);
        const auto [reason, accepted, fed] =
            feed_thought(session, [&](std::size_t i) { return plain[i % 5]; }, 20000);
        failures += check(reason == sinfer::FinishReason::ThinkingGuard && accepted == 3 && fed == 2049,
                          "the loop guard did not end a cycling thought at the first round past 2,048 tokens");
        failures += check(session.reasoning_tokens() == fed && session.thought_tokens() == fed,
                          "a guarded thought miscounted its tokens");
    }
    {
        // A thought that does not repeat itself is never ended.
        auto prompt          = thinking_prompt(frontend);
        auto session         = frontend.make_output_session(prompt, loop);
        std::uint64_t state  = 20261028;
        const auto random    = [&](std::size_t) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            return plain[(state >> 33U) % plain.size()];
        };
        const auto [reason, accepted, fed] = feed_thought(session, random, 9000);
        (void)accepted;
        failures += check(reason == sinfer::FinishReason::None && fed == 9000,
                          "the loop guard ended a thought that does not repeat itself");
    }
    {
        // The token limit ends the thought at the round that reaches it, taken whole.
        sinfer::StopPolicy limit;
        limit.thinking_guard.token_limit = 10;
        auto prompt  = thinking_prompt(frontend);
        auto session = frontend.make_output_session(prompt, limit);
        const auto [reason, accepted, fed] =
            feed_thought(session, [&](std::size_t i) { return plain[i % plain.size()]; }, 100);
        failures += check(reason == sinfer::FinishReason::ThinkingGuard && accepted == 3 && fed == 12 &&
                              session.reasoning_tokens() == 12,
                          "the thinking token limit did not end the thought at the round reaching it");
    }
    {
        // A round that ends on a close marker in progress waits for the next, and a thought that
        // closes is left to answer: the guard never cuts the model's own close.
        sinfer::StopPolicy limit;
        limit.thinking_guard.token_limit = 1;
        auto prompt          = thinking_prompt(frontend);
        auto session         = frontend.make_output_session(prompt, limit);
        const auto opening   = session.preview(std::array<sinfer::TokenId, 1>{3}, 8, sinfer::FinishReason::OutputLimit);
        const auto thought   = session.commit_preview();
        const auto closing   = session.preview(std::array<sinfer::TokenId, 1>{4}, 7, sinfer::FinishReason::OutputLimit);
        const auto answer    = session.commit_preview();
        failures += check(opening.finish_reason == sinfer::FinishReason::None &&
                              closing.finish_reason == sinfer::FinishReason::None,
                          "the guard cut a thought while it was being closed");
        failures += check(channel_text(thought, sinfer::OutputChannel::Reasoning) +
                                      channel_text(answer, sinfer::OutputChannel::Reasoning) == "thought" &&
                              channel_text(answer, sinfer::OutputChannel::Content) == "answer",
                          "a thought closing under the guard's limit lost its answer");
    }
    {
        // The continuation after a guarded thought: the prompt keeps its identity and the output
        // starts in the answer.
        auto prompt         = thinking_prompt(frontend);
        const auto continued = prompt.with_answer_continuation(std::array<sinfer::TokenId, 2>{0, 248069});
        const auto& before   = FrontendFactory::inspect(prompt);
        const auto& after    = FrontendFactory::inspect(continued);
        failures += check(before.starts_in_reasoning && !after.starts_in_reasoning &&
                              after.identity.reusable == before.identity.reusable &&
                              after.token_ids.size() == before.token_ids.size() + 2,
                          "an answer continuation did not keep the prompt's identity or start in the answer");
        auto session         = frontend.make_output_session(continued, {});
        (void)session.preview(std::array<sinfer::TokenId, 1>{2}, 8, sinfer::FinishReason::OutputLimit);
        const auto output    = session.commit_preview();
        failures += check(channel_text(output, sinfer::OutputChannel::Content) == "OPtail" &&
                              channel_text(output, sinfer::OutputChannel::Reasoning).empty(),
                          "an answer continuation's output was read as a thought");
    }
    return failures;
}

// The thought's token count (OutputSession::thought_tokens, what a Qwen4 reply's usage reports) on a Qwen4-like stream:
// the prompt opens the thought and the model closes it with a special `</think>`. The count is the thought's own tokens
// whatever the round widths (speculative rounds accept several at once); the close and a stop token are not in it.
// reasoning_tokens() keeps its count (closing marker included) on both vocabularies.
int test_thought_tokens_special_closer() {
    int failures = 0;
    constexpr sinfer::TokenId close = 248069, eos = 6;
    sinfer::StopPolicy stop;
    stop.token_ids = {eos};
    // x helloST \n </think> \n \n OPtail <eos>: a three-token thought, then the answer.
    const std::array<sinfer::TokenId, 8> reply{0, 1, 32, close, 32, 32, 2, eos};
    for (const bool special : {true, false}) {
        const FrontendResources owned = resources(thinking_toggle_template_source(), special);
        const Frontend frontend       = FrontendFactory::create_component(owned);
        for (std::size_t width : {1U, 2U, 3U, 8U}) {
            auto session = frontend.make_output_session(thinking_prompt(frontend), stop);
            std::string thought, answer;
            sinfer::FinishReason reason = sinfer::FinishReason::None;
            for (std::size_t pos = 0; pos < reply.size() && reason == sinfer::FinishReason::None;) {
                const auto count    = std::min(width, reply.size() - pos);
                const auto decision = session.preview(std::span(reply).subspan(pos, count),
                                                      static_cast<std::uint32_t>(reply.size() - pos),
                                                      sinfer::FinishReason::OutputLimit);
                const auto out = session.commit_preview();
                thought += channel_text(out, sinfer::OutputChannel::Reasoning);
                answer += channel_text(out, sinfer::OutputChannel::Content);
                reason = decision.finish_reason;
                pos += count;
            }
            failures += check(reason == sinfer::FinishReason::StopToken && thought == "xhelloST\n" &&
                                  answer == "OPtail",
                              "a thought closed by </think> was not split into reasoning and answer");
            failures += check(session.thought_tokens() == 3, "the thought count was not the thought's own tokens");
            failures += check(session.reasoning_tokens() == 4, "the reasoning count (close included) changed");
        }
        // A thought the stop token ends: the stop token is not part of it.
        auto session = frontend.make_output_session(thinking_prompt(frontend), stop);
        const auto decision =
            session.preview(std::array<sinfer::TokenId, 3>{0, 0, eos}, 3, sinfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        failures += check(decision.finish_reason == sinfer::FinishReason::StopToken && session.thought_tokens() == 2,
                          "a stop token inside a thought was counted as thought");
    }
    return failures;
}

// #102: a round may cross the model-opened reasoning boundary repeatedly,
// including several markers inside one decoded token. Stops snapshot this output.
int test_muse_output_headers() {
    // Muse-Glimmer 1.5's `to=commentary` text before a call is content, not a call to a tool named "commentary".
    const std::string source=" to=self<|message|>thought<atem:invoke>example</atem:invoke><|eom|><|start|>assistant to=commentary<|message|>Checking. <|eom|><|start|>assistant to=weather<|message|>call<|eom|><|start|>assistant to=user<|message|>answer<atem:invoke>example</atem:invoke>";
    int failures=0;
    for (std::size_t split=0;split<=source.size();++split) {
        auto owned=resources();
        auto tokenizer=nlohmann::json::parse(owned.tokenizer_json);
        auto config=nlohmann::json::parse(owned.tokenizer_config_json);
        config["response_template"]={{"type","muse_glimmer"}};
        const auto pieces=std::vector<std::string>{source.substr(0,split),source.substr(split)};
        std::vector<sinfer::TokenId> ids;
        for (int i=0;i<2;++i) {
            if (pieces[i].empty()) { continue; }
            tokenizer["added_tokens"].push_back(added(100+i,pieces[i]));
            config["added_tokens_decoder"][std::to_string(100+i)]=decoder_added(pieces[i]);
            ids.push_back(100+i);
        }
        owned.tokenizer_json=tokenizer.dump(); owned.tokenizer_config_json=config.dump();
        const auto frontend=FrontendFactory::create_component(owned,false);
        sinfer::PromptInput input;
        sinfer::ChatMessage message;
        message.role=sinfer::ChatRole::User;
        message.parts.push_back({.kind=sinfer::MessagePartKind::Text,.text="x"});
        input.messages.push_back(std::move(message));
        const auto prompt=frontend.prepare(std::move(input));
        const auto raw_prompt=frontend.prepare_tokens({0});
        auto raw=frontend.make_output_session(raw_prompt,{});
        (void)raw.preview(std::array<sinfer::TokenId,1>{0},1,sinfer::FinishReason::OutputLimit);
        failures+=check(channel_text(raw.commit_preview(),sinfer::OutputChannel::Content)=="x",
                        "Muse raw completion was swallowed as a message header");
        auto session=frontend.make_output_session(prompt,{});
        std::string content, reasoning, tools;
        for (std::size_t i=0;i<ids.size();++i) {
            (void)session.preview(std::span<const sinfer::TokenId>(&ids[i],1),ids.size()-i,sinfer::FinishReason::OutputLimit);
            const auto output=session.commit_preview();
            tools+=channel_text(output,sinfer::OutputChannel::Tool);
            content+=channel_text(output,sinfer::OutputChannel::Content);
            reasoning+=channel_text(output,sinfer::OutputChannel::Reasoning);
        }
        failures+=check(content=="Checking. answer<atem:invoke>example</atem:invoke>" && reasoning=="thought<atem:invoke>example</atem:invoke>" && tools=="call","Muse split header or eom corrupted output channels");
    }
    return failures;
}

int test_interleaved_reasoning_round() {
    auto owned = resources();
    auto tokenizer = nlohmann::json::parse(owned.tokenizer_json);
    auto config = nlohmann::json::parse(owned.tokenizer_config_json);
    constexpr const char* open = "<|channel>thought\n";
    constexpr const char* close = "<channel|>";
    config["response_template"]["fields"]["thinking"] = {{"open", open}, {"close", close}};
    std::string many = "content";
    for (int i = 0; i < 32; ++i) many += std::string(open) + "thought" + close + "content";
    const std::vector<std::string> pieces{
        "before", open, "first", close, "middle", "second",
        "afterSTOPdiscard",
        std::string("before") + open + "first" + close + "middle" + open + "second" + close + "afterSTOPdiscard",
        many};
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const int id = 100 + static_cast<int>(i);
        tokenizer["added_tokens"].push_back(added(id, pieces[i]));
        config["added_tokens_decoder"][std::to_string(id)] = decoder_added(pieces[i]);
    }
    owned.tokenizer_json = tokenizer.dump();
    owned.tokenizer_config_json = config.dump();
    const auto frontend = FrontendFactory::create_component(owned, false);
    const auto prompt = frontend.prepare_tokens({0});
    const std::array<sinfer::TokenId, 8> burst{100, 101, 102, 103, 104, 101, 105, 103};
    const auto matches = [](const PublishedOutput& output, const std::vector<std::string>& expected) {
        if (output.size() != expected.size()) return false;
        std::size_t i = 0;
        for (const auto& delta : output) {
            const auto channel = i % 2 ? sinfer::OutputChannel::Reasoning : sinfer::OutputChannel::Content;
            if (delta.channel != channel || delta.text != expected[i++]) return false;
        }
        return true;
    };
    auto session = frontend.make_output_session(prompt, {});
    const auto first = session.preview(burst, 16, sinfer::FinishReason::OutputLimit);
    int failures = check(first.accepted_tokens == burst.size() && !first.finished(),
                          "interleaved round did not accept its full token burst");
    auto output = session.commit_preview();
    failures += check(matches(output, {"before", "first", "middle", "second"}),
                      "interleaved round lost channel order or text");
    const auto next = session.preview(std::array<sinfer::TokenId, 1>{108}, 1, sinfer::FinishReason::OutputLimit);
    std::vector<std::string> expected{"content"};
    for (int i = 0; i < 32; ++i) { expected.push_back("thought"); expected.push_back("content"); }
    failures += check(next.accepted_tokens == 1 && matches(session.commit_preview(), expected),
                      "one token with many channel changes was truncated or retained an earlier preview");
    failures += check(matches(output, {"before", "first", "middle", "second"}),
                      "committed output changed when the session published another round");

    for (bool include : {false, true}) {
        sinfer::StopPolicy stop;
        stop.strings.push_back({.text = "unmatched-stop"});
        stop.strings.push_back({.text = "STOP", .include_in_output = include});
        stop.strings.push_back({.text = "STOPdiscard"});
        auto stopped = frontend.make_output_session(prompt, stop);
        const auto decision = stopped.preview(std::array<sinfer::TokenId, 1>{107}, 8, sinfer::FinishReason::OutputLimit);
        failures += check(decision.finish_reason == sinfer::FinishReason::StopString &&
                              decision.accepted_tokens == 1 &&
                              matches(stopped.commit_preview(), {"before", "first", "middle", "second", include ? "afterSTOP" : "after"}),
                          "stop snapshot lost an interleaved delta or published the discarded suffix");
        failures += check(stopped.matched_stop_string() == "STOP",
                          "stop metadata did not retain the matching declaration");
    }
    sinfer::StopPolicy eos;
    eos.token_ids = {107};
    auto stopped = frontend.make_output_session(prompt, eos);
    auto hidden_stop = burst;
    hidden_stop.back() = 107;
    const auto decision = stopped.preview(hidden_stop, 16, sinfer::FinishReason::OutputLimit);
    failures += check(decision.finish_reason == sinfer::FinishReason::StopToken &&
                          matches(stopped.commit_preview(), {"before", "first", "middle", "second"}),
                      "hidden stop token did not restore the interleaved output snapshot");
    return failures;
}

int test_terminal_reasoning_preserves_content_stop_prefix() {
    auto owned = resources();
    auto tokenizer = nlohmann::json::parse(owned.tokenizer_json);
    auto config = nlohmann::json::parse(owned.tokenizer_config_json);
    constexpr const char* open = "<|channel>thought\n";
    config["response_template"]["fields"]["thinking"] = {{"open", open}, {"close", "<channel|>"}};
    const std::string piece = std::string("before</ans") + open + "reasonEND";
    tokenizer["added_tokens"].push_back(added(100, piece));
    config["added_tokens_decoder"]["100"] = decoder_added(piece);
    owned.tokenizer_json = tokenizer.dump();
    owned.tokenizer_config_json = config.dump();
    const auto frontend = FrontendFactory::create_component(owned, false);
    const auto prompt = frontend.prepare_tokens({0});
    sinfer::StopPolicy stops;
    stops.strings = {{.text = "</answer>"},
                    {.text = "ENDING", .channel = sinfer::OutputChannel::Reasoning}};
    int failures = 0;
    for (auto reason : {sinfer::FinishReason::OutputLimit, sinfer::FinishReason::ContextCapacity,
                        sinfer::FinishReason::StopToken, sinfer::FinishReason::Cancelled}) {
        auto session = frontend.make_output_session(prompt, stops);
        std::string content, reasoning;
        const auto collect = [&] {
            const auto output = session.commit_preview();
            content += channel_text(output, sinfer::OutputChannel::Content);
            reasoning += channel_text(output, sinfer::OutputChannel::Reasoning);
        };
        if (reason == sinfer::FinishReason::Cancelled) {
            (void)session.preview(std::array<sinfer::TokenId, 1>{100}, 8, sinfer::FinishReason::OutputLimit);
            collect();
            failures += check(content == "before" && reasoning == "reason",
                              "unfinished stop prefixes must stay buffered before termination");
            (void)session.preview_terminal(reason);
        } else if (reason == sinfer::FinishReason::StopToken) {
            const auto decision = session.preview(std::array<sinfer::TokenId, 2>{100, 6}, 8,
                                                    sinfer::FinishReason::OutputLimit);
            failures += check(decision.finish_reason == reason, "EOS terminal reason changed");
        } else {
            const auto decision = session.preview(std::array<sinfer::TokenId, 1>{100}, 1, reason);
            failures += check(decision.finish_reason == reason, "length terminal reason changed");
        }
        collect();
        failures += check(content == "before</ans" && reasoning == "reasonEND",
                          "termination inside reasoning dropped an unfinished stop prefix");
    }
    return failures;
}

/// A quantised Gemma 4 export states no `response_template`, only its channel tokens -- and
/// those are special, so an answer decoded with specials skipped used to publish `thought\n`
/// and the whole thought as content.
int test_channel_tokens_split_reasoning() {
    auto owned = resources();
    auto tokenizer = nlohmann::json::parse(owned.tokenizer_json);
    auto config = nlohmann::json::parse(owned.tokenizer_config_json);
    config.erase("response_template");
    config["soc_token"] = "<|channel>";
    config["eoc_token"] = "<channel|>";
    const std::vector<std::pair<std::string, bool>> pieces{
        {"<|channel>", true}, {"<channel|>", true}, {"thought\n", false}, {"reason", false},
        {"answer", false}, {"<|other|>", true}};
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const int id = 100 + static_cast<int>(i);
        tokenizer["added_tokens"].push_back(added(id, pieces[i].first, pieces[i].second));
        config["added_tokens_decoder"][std::to_string(id)] =
            decoder_added(pieces[i].first, pieces[i].second);
    }
    owned.tokenizer_json = tokenizer.dump();
    owned.tokenizer_config_json = config.dump();
    const auto frontend = FrontendFactory::create_component(owned, false);
    const auto prompt = frontend.prepare_tokens({0});
    auto session = frontend.make_output_session(prompt, {});
    const std::array<sinfer::TokenId, 6> stream{100, 102, 103, 101, 105, 104};
    const auto decision = session.preview(stream, 16, sinfer::FinishReason::OutputLimit);
    const auto output = session.commit_preview();
    int failures = check(decision.accepted_tokens == stream.size(), "channel stream was cut short");
    failures += check(channel_text(output, sinfer::OutputChannel::Reasoning) == "reason",
                      "the thought between Gemma 4's channel tokens did not reach reasoning");
    // `<|other|>` is special and no marker's: still skipped, as every special was before.
    failures += check(channel_text(output, sinfer::OutputChannel::Content) == "answer",
                      "channel markers or a skipped special reached the answer");
    return failures;
}

int test_byte_level_bos() {
    int failures = 0;
    for (bool renderer : {false, true}) {
        for (bool enabled : {false, true}) {
            for (bool token_object : {false, true}) {
                auto owned = resources();
                auto root = nlohmann::json::parse(owned.tokenizer_json);
                auto config = nlohmann::json::parse(owned.tokenizer_config_json);
                root["added_tokens"].push_back(added(100, "<bos>", true));
                config["added_tokens_decoder"]["100"] = decoder_added("<bos>", true);
                config["add_bos_token"] = enabled;
                config["bos_token"] = token_object ? nlohmann::json{{"content", "<bos>"}}
                                                    : nlohmann::json("<bos>");
                owned.tokenizer_json = root.dump();
                owned.tokenizer_config_json = config.dump();
                fi::Tokenizer tokenizer({.tokenizer_json = owned.tokenizer_json,
                    .tokenizer_config_json = owned.tokenizer_config_json,
                    .generation_config_json = owned.generation_config_json,
                    .chat_template_jinja = owned.chat_template_jinja,
                    .render_chat_template = renderer});
                for (bool parse_added : {false, true}) {
                    for (bool add_bos : {false, true}) {
                        const auto expected = enabled && add_bos ? std::vector<int>{100, 0}
                                                                : std::vector<int>{0};
                        failures += check(tokenizer.encode("x", {.parse_added_tokens = parse_added,
                                                               .add_bos = add_bos}) == expected,
                                          "byte-level BOS policy or encode override was ignored");
                    }
                }
                failures += check(tokenizer.encode("<bos>x") == std::vector<int>{100, 0},
                                  "explicit BOS was duplicated");
                failures += check(tokenizer.encode("") == (enabled ? std::vector<int>{100}
                                                                    : std::vector<int>{}),
                                  "empty text did not honor BOS policy");
                const auto frontend = FrontendFactory::create_component(owned, false);
                const auto raw = frontend.prepare_text("x");
                failures += check(sinfer::family::FrontendTestAccess::inspect(raw).token_ids ==
                                      (enabled ? std::vector<int>{100, 0} : std::vector<int>{0}),
                                  "raw prompt preparation dropped the checkpoint BOS");
            }
        }
    }
    return failures;
}

int test_utf8_and_hidden_eos(const Frontend& frontend) {
    auto prompt             = frontend.prepare_tokens({0});
    auto session            = frontend.make_output_session(prompt, {});
    int failures            = 0;
    std::uint32_t remaining = 4;
    for (const sinfer::TokenId token : {10, 11}) {
        const auto decision = session.preview(std::array<sinfer::TokenId, 1>{token}, remaining,
                                              sinfer::FinishReason::OutputLimit);
        failures += check(decision.accepted_tokens == 1 && !decision.finished(),
                          "partial UTF-8 token unexpectedly ended generation");
        const auto output = session.commit_preview();
        remaining -= decision.accepted_tokens;
        failures += check(output.empty(), "partial UTF-8 codepoint was published");
    }
    const auto complete_decision = session.preview(std::array<sinfer::TokenId, 1>{12}, remaining,
                                                   sinfer::FinishReason::OutputLimit);
    failures += check(complete_decision.accepted_tokens == 1 && !complete_decision.finished(),
                      "complete UTF-8 token unexpectedly ended generation");
    const auto complete = session.commit_preview();
    failures += check(channel_text(complete, sinfer::OutputChannel::Content) == "中",
                      "UTF-8 codepoint was not published when complete");

    auto eos_prompt         = frontend.prepare_tokens({0});
    auto eos_session        = frontend.make_output_session(eos_prompt, {});
    const auto eos_decision = eos_session.preview(std::array<sinfer::TokenId, 1>{6}, 2,
                                                  sinfer::FinishReason::OutputLimit);
    failures += check(eos_decision.accepted_tokens == 1 &&
                          eos_decision.finish_reason == sinfer::FinishReason::StopToken,
                      "default EOS token did not end generation");
    const auto eos = eos_session.commit_preview();
    failures += check(eos.empty(), "default EOS token was published");

    auto raw_prompt  = frontend.prepare_tokens({0});
    auto raw_session = frontend.make_output_session(
        raw_prompt, {}, sinfer::OutputOptions{.raw = true, .preserve_special_tokens = false});
    const auto raw_eos_decision = raw_session.preview(std::array<sinfer::TokenId, 1>{6}, 2,
                                                      sinfer::FinishReason::OutputLimit);
    failures += check(raw_eos_decision.accepted_tokens == 1 &&
                          raw_eos_decision.finish_reason == sinfer::FinishReason::StopToken,
                      "raw EOS token did not end generation");
    const auto raw_eos = raw_session.commit_preview();
    failures += check(channel_text(raw_eos, sinfer::OutputChannel::Content) == "<eos>",
                      "raw output did not preserve the terminal special token");
    return failures;
}

int test_disabled_vision() {
    const Frontend frontend = FrontendFactory::create_component(resources(), false);
    int failures = check(throws_invalid_argument([&] { (void)frontend.prepare(image_input()); }),
                         "Vision-disabled frontend accepted media during prepare");
    failures += check(throws_invalid_argument([&] { (void)frontend.count_tokens(image_input()); }),
                      "Vision-disabled frontend accepted media during token counting");

    sinfer::ChatMessage message;
    message.role = sinfer::ChatRole::User;
    message.parts.push_back(
        sinfer::MessagePart{.kind = sinfer::MessagePartKind::Text, .text = "x", .media = {}});
    sinfer::PromptInput input;
    input.messages.push_back(std::move(message));
    failures += check(frontend.prepare(std::move(input)).summary().prompt_tokens != 0,
                      "Vision-disabled frontend rejected a text prompt");
    return failures;
}

int test_media_cache_reuses_immutable_payload() {
    const Frontend frontend = FrontendFactory::create_component(resources());
    auto first              = frontend.prepare(image_input());
    auto second             = frontend.prepare(image_input());
    const auto& first_data  = FrontendFactory::inspect(first);
    const auto& second_data = FrontendFactory::inspect(second);
    int failures            = check(
        first_data.prepare.media_cache_misses == 1 && first_data.prepare.media_cache_hits == 0 &&
            first_data.prepare.built_patch_bytes == 16 * 1536 * sizeof(std::uint16_t),
        "first media preparation did not publish one cache miss");
    failures += check(
        second_data.prepare.media_cache_hits == 1 && second_data.prepare.media_cache_misses == 0 &&
            second_data.prepare.built_patch_bytes == 0 &&
            second_data.prepare.reused_patch_bytes == 16 * 1536 * sizeof(std::uint16_t),
        "second media preparation did not use the prepared-media cache");
    failures +=
        check(first_data.media_payloads.size() == 1 && second_data.media_payloads.size() == 1 &&
                  first_data.media_payloads.front() == second_data.media_payloads.front(),
              "cache hit did not share the immutable per-item patch payload");
    const sinfer::MediaCacheSummary cache = frontend.media_cache_summary();
    failures += check(cache.entries == 1 && cache.misses == 1 && cache.hits == 1 &&
                          cache.retained_bytes == 16 * 1536 * sizeof(std::uint16_t) &&
                          cache.live_bytes == cache.retained_bytes &&
                          cache.preprocess_threads >= 1 && cache.preprocess_threads <= 16,
                      "Frontend media-cache accounting does not describe the retained payload");
    return failures;
}

// --trusted-prefix-scope: the media cache, ready entries and producers in flight alike, is per scope. The
// same image under another scope is prepared again; under its own scope it is a hit.
int test_media_cache_is_scoped() {
    const Frontend frontend = FrontendFactory::create_component(resources());
    const std::string scope_a(64, 'a'), scope_b(64, 'b');
    auto first  = frontend.prepare(image_input(), sinfer::PreparationControl{.prefix_cache_scope = scope_a});
    auto other  = frontend.prepare(image_input(), sinfer::PreparationControl{.prefix_cache_scope = scope_b});
    auto repeat = frontend.prepare(image_input(), sinfer::PreparationControl{.prefix_cache_scope = scope_a});
    const auto& first_data  = FrontendFactory::inspect(first);
    const auto& other_data  = FrontendFactory::inspect(other);
    const auto& repeat_data = FrontendFactory::inspect(repeat);
    int failures = check(first_data.prepare.media_cache_misses == 1 && other_data.prepare.media_cache_misses == 1 &&
                             other_data.prepare.media_cache_hits == 0 && repeat_data.prepare.media_cache_hits == 1 &&
                             repeat_data.prepare.media_cache_misses == 0,
                         "media cache reused an image across prefix scopes or missed within one");
    failures += check(first_data.media_payloads.size() == 1 && other_data.media_payloads.size() == 1 &&
                          repeat_data.media_payloads.size() == 1 &&
                          first_data.media_payloads.front() != other_data.media_payloads.front() &&
                          first_data.media_payloads.front() == repeat_data.media_payloads.front(),
                      "media payload shared across prefix scopes");
    failures += check(first_data.identity.prefix_cache_scope == scope_a &&
                          other_data.identity.prefix_cache_scope == scope_b,
                      "prepared prompt lost its prefix scope");
    return failures;
}

int test_media_payload_outlives_frontend_cache() {
    sinfer::family::PreparedPrompt survivor;
    {
        const Frontend frontend = FrontendFactory::create_component(resources());
        survivor                = frontend.prepare(image_input());
    }
    const auto& data = FrontendFactory::inspect(survivor);
    return check(data.media_payloads.size() == 1 && data.media_payloads.front() &&
                     data.media_payloads.front()->patch_elements == 16 * 1536 &&
                     near(bf16_value(data.media_payloads.front()->span().front()), -1.0F),
                 "request-pinned media payload did not survive its Frontend cache owner");
}

int test_media_live_bytes_follow_last_payload_reference() {
    fi::MediaPreprocessCache cache(0, 1ULL << 20, 1);
    auto payload = cache.allocate_payload(1536, {});
    int failures = check(cache.stats().live_bytes == 1536 * sizeof(std::uint16_t),
                         "media live-byte account did not charge the allocated payload");
    payload.reset();
    failures += check(cache.stats().live_bytes == 0,
                      "media live-byte account did not release the final payload reference");
    return failures;
}

int test_media_cache_singleflight() {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, 2ULL << 20);
    fi::MediaCacheKey key;
    key.digest.front() = 0x5a;

    std::promise<void> producer_started;
    std::future<void> producer_started_future = producer_started.get_future();
    std::promise<void> release_producer;
    std::shared_future<void> release_future = release_producer.get_future().share();
    std::atomic<int> builders{0};
    std::array<fi::PreparedMedia, 2> results;
    std::array<std::exception_ptr, 2> errors;
    std::array<fi::MediaCacheRequestStats, 2> request_stats;

    const auto builder = [&]() {
        const int count = ++builders;
        if (count == 1) { producer_started.set_value(); }
        release_future.wait();
        auto payload                    = cache->allocate_payload(1536, {});
        payload->mutable_span().front() = 42;
        fi::VisionItem item;
        item.grid = {1, 1, 1};
        return fi::PreparedMedia{std::move(item), std::move(payload)};
    };
    const auto run = [&](std::size_t index) {
        try {
            results[index] = cache->get_or_prepare(key, {}, builder, request_stats[index]);
        } catch (...) { errors[index] = std::current_exception(); }
    };

    std::thread first(run, 0);
    producer_started_future.wait();
    std::thread second(run, 1);
    const auto wait_limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (cache->stats().singleflight_waits == 0 &&
           std::chrono::steady_clock::now() < wait_limit) {
        std::this_thread::yield();
    }
    release_producer.set_value();
    first.join();
    second.join();

    return check(!errors[0] && !errors[1] && builders == 1 && results[0].payload &&
                     results[0].payload == results[1].payload &&
                     cache->stats().singleflight_waits == 1,
                 "concurrent identical media did not collapse into one preprocessing flight");
}

int test_media_cache_runs_independent_misses_in_parallel() {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, 2ULL << 20, 4);
    std::array<fi::PendingMedia, 4> pending;
    std::atomic<int> started{0};
    std::atomic<int> active{0};
    std::atomic<int> maximum_active{0};

    for (std::size_t index = 0; index < pending.size(); ++index) {
        fi::MediaCacheKey key;
        key.digest.front() = static_cast<std::uint8_t>(index + 1);
        pending[index]     = cache->begin_prepare(key, {}, [&, index] {
            ++started;
            const int now = ++active;
            int maximum   = maximum_active.load();
            while (now > maximum && !maximum_active.compare_exchange_weak(maximum, now)) {}
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (started.load() != static_cast<int>(pending.size()) &&
                   std::chrono::steady_clock::now() < limit) {
                std::this_thread::yield();
            }
            auto payload                    = cache->allocate_payload(1536, {});
            payload->mutable_span().front() = static_cast<std::uint16_t>(index);
            --active;
            fi::VisionItem item;
            item.grid = {1, 1, 1};
            return fi::PreparedMedia{std::move(item), std::move(payload)};
        });
    }

    fi::MediaCacheRequestStats request_stats;
    std::array<fi::PreparedMedia, 4> results;
    for (std::size_t index = 0; index < pending.size(); ++index) {
        results[index] = cache->await(pending[index], {}, request_stats);
    }
    return check(started == 4 && maximum_active == 4 && request_stats.misses == 4 &&
                     cache->stats().preprocess_threads == 4 && results.back().payload &&
                     results.back().payload->span().front() == 3,
                 "independent media misses did not use the bounded preprocessing pool");
}

int test_many_images_prepare_in_one_parallel_batch() {
    const Frontend frontend = FrontendFactory::create_component(resources());
    sinfer::ChatMessage message;
    message.role = sinfer::ChatRole::User;
    for (int index = 0; index < 19; ++index) {
        sinfer::MessagePart image;
        image.kind               = sinfer::MessagePartKind::Media;
        image.media.kind         = sinfer::MediaKind::Image;
        image.media.bytes        = gradient_ppm();
        image.media.bytes.back() = static_cast<std::uint8_t>(index);
        image.media.media_type   = "image/x-portable-pixmap";
        image.media.source_name  = "parallel-" + std::to_string(index) + ".ppm";
        message.parts.push_back(std::move(image));
    }
    sinfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    return check(data.vision_items.size() == 19 && data.media_payloads.size() == 19 &&
                     data.prepare.media_cache_misses == 19 && data.prepare.raw_patches == 19 * 16 &&
                     frontend.media_cache_summary().preprocess_threads > 1,
                 "one request with 19 distinct images did not complete as a parallel media batch");
}

int test_media_preparation_cancellation() {
    const Frontend frontend = FrontendFactory::create_component(resources());
    sinfer::PreparationControl control{
        .deadline     = {},
        .cancellation = sinfer::CancellationView([] { return true; }),
    };
    try {
        (void)frontend.prepare(image_input(), control);
    } catch (const sinfer::RequestError& error) {
        return check(error.kind() == sinfer::RequestErrorKind::Cancelled &&
                         frontend.media_cache_summary().entries == 0,
                     "cancelled media preparation published a cache entry");
    }
    return check(false, "cancelled media preparation completed successfully");
}

int test_media_cancelled_producer_drains() {
    int failures = 0;
    for (const bool deadline : {false, true}) {
        fi::MediaPreprocessCache cache(1ULL << 20, 2ULL << 20, 1);
        std::promise<void> started, release;
        auto release_future = release.get_future().share();
        std::atomic<bool> cancel{false}, finished{false};
        sinfer::PreparationControl control;
        control.cancellation = sinfer::CancellationView([&] { return cancel.load(); });
        if (deadline) { control.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200); }
        auto request = std::async(std::launch::async, [&] {
            fi::MediaCacheRequestStats stats;
            try {
                (void)cache.get_or_prepare({}, control, [&]() -> fi::PreparedMedia {
                    started.set_value();
                    release_future.wait();
                    finished = true;
                    // A builder failure during the drain must not replace the
                    // cancellation/deadline error that ended the request.
                    throw std::runtime_error("worker stopped");
                }, stats);
            } catch (const sinfer::RequestError& error) {
                return std::pair{error.kind(), finished.load()};
            }
            return std::pair{sinfer::RequestErrorKind::Unavailable, false};
        });
        started.get_future().wait();
        if (!deadline) { cancel = true; }
        const auto limit = deadline ? control.deadline + std::chrono::milliseconds(100)
                                    : std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        const bool drained = request.wait_until(limit) == std::future_status::timeout;
        release.set_value();
        const auto [kind, worker_finished] = request.get();
        failures += check(drained && worker_finished,
                          "cancelled media producer returned before its worker stopped");
        failures += check(kind == (deadline ? sinfer::RequestErrorKind::QueueTimeout
                                           : sinfer::RequestErrorKind::Cancelled),
                          "media drain replaced the original request error");
    }
    return failures;
}

int test_media_cancelled_waiter_does_not_drain_another_request() {
    fi::MediaPreprocessCache cache(1ULL << 20, 2ULL << 20, 1);
    std::promise<void> started, release;
    auto release_future = release.get_future().share();
    auto pending = cache.begin_prepare({}, {}, [&] {
        started.set_value();
        release_future.wait();
        return fi::PreparedMedia{{}, cache.allocate_payload(1, {})};
    });
    started.get_future().wait();
    std::atomic<bool> cancel{false};
    sinfer::PreparationControl control{
        .cancellation = sinfer::CancellationView([&] { return cancel.load(); })};
    auto waiter = std::async(std::launch::async, [&] {
        fi::MediaCacheRequestStats stats;
        try {
            (void)cache.get_or_prepare({}, control, []() -> fi::PreparedMedia {
                throw std::runtime_error("waiter must not build");
            }, stats);
        } catch (const sinfer::RequestError& error) {
            return error.kind() == sinfer::RequestErrorKind::Cancelled;
        }
        return false;
    });
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (cache.stats().singleflight_waits == 0 && std::chrono::steady_clock::now() < limit) {
        std::this_thread::yield();
    }
    cancel = true;
    const bool prompt = waiter.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready;
    release.set_value();
    const bool cancelled = waiter.get();
    fi::MediaCacheRequestStats stats;
    (void)cache.await(pending, {}, stats);
    return check(prompt && cancelled, "cancelled media waiter waited for another request's worker");
}

} // namespace

int main(int argc, char** argv) {
    const FrontendResources owned = resources();
    if (argc == 2 && std::string_view(argv[1]) == "--bounded-stream") {
        return test_budgeted_stream(FrontendFactory::create_component(owned, false));
    }
    const Frontend frontend       = FrontendFactory::create_component(owned);
    int failures                  = 0;
    failures += test_lfm2_image_preparation();
    failures += test_gemma_media_preparation();
    failures += test_checkpoint_vision_ids_and_jinja();
    failures += test_jinja_capability_probe();
    failures += test_official_tokenizer_merge();
    failures += test_transformers5_config_without_decoder();
    failures += test_repeated_special_tokens_scan_linearly();
    failures += test_official_chat_template();
    failures += test_ordered_instruction_turns();
    failures += test_reasoning_effort_chat_template();
    failures += test_rewrite_checkpoint_trace();
    failures += test_official_resource_guards();
    failures += test_jinja_template_reasoning_effort();
    failures += test_qwen4_tool_arguments_capability();
    failures += test_jinja_thinking_retention();
    failures += test_jinja_turn_checkpoint_is_a_token_prefix();
    failures += test_closed_thinking_parts();
    failures += test_json_after_reasoning();
    failures += test_text_and_image_prepare(frontend);
    failures += test_media_admission_uses_aggregate_resources(frontend);
    failures += test_multimodal_prompt_over_removed_32k_cap(frontend);
    failures += test_attention_pairs_are_diagnostic(frontend);
    failures += test_video_prepare(frontend);
    failures += test_cross_round_stop(frontend);
    failures += test_same_token_stop_priority(frontend);
    failures += test_terminal_flush(frontend);
    failures += test_reasoning_split(frontend);
    failures += test_budgeted_stream(frontend);
    failures += test_thinking_guard(frontend);
    failures += test_thought_tokens_special_closer();
    failures += test_interleaved_reasoning_round();
    failures += test_muse_output_headers();
    failures += test_terminal_reasoning_preserves_content_stop_prefix();
    failures += test_channel_tokens_split_reasoning();
    failures += test_byte_level_bos();
    failures += test_utf8_and_hidden_eos(frontend);
    failures += test_media_cache_reuses_immutable_payload();
    failures += test_media_cache_is_scoped();
    failures += test_media_payload_outlives_frontend_cache();
    failures += test_media_live_bytes_follow_last_payload_reference();
    failures += test_media_cache_singleflight();
    failures += test_media_cache_runs_independent_misses_in_parallel();
    failures += test_many_images_prepare_in_one_parallel_batch();
    failures += test_media_preparation_cancellation();
    failures += test_media_cancelled_producer_drains();
    failures += test_media_cancelled_waiter_does_not_drain_another_request();
    failures += test_disabled_vision();
    return failures == 0 ? 0 : 1;
}
