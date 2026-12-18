// The native Mistral renderer and reply reading (family/impl/frontend/mistral_render.h) against vLLM / mistral_common.
//
// Synthetic checks run everywhere (a stand-in text encoder: one id per byte). The reference checks need
//   MISTRAL_TOKENIZER  = the artifact's frontend/tokenizer.json (HF BPE converted from tekken; ids 0..999 special)
//   MISTRAL_GOLDEN     = a directory with render_cases.json ({case: {messages, tools, effort, ids}}, vLLM's
//                        MistralTokenizer.apply_chat_template), chat_a16.json ({case: {prompt_ids, gen_ids, text}},
//                        vLLM greedy chats) and optionally render_extra_cases.json ({case: {messages, tools, effort,
//                        continue_final_message, ids | null, error | null}}, mistral_common's encode_chat_completion)
// and otherwise report "skipped". CPU only, not linked to libsinfer.so (as sinfer_qwen4_frontend_test).

#include "family/impl/frontend/mistral_render.h"
#include "family/impl/frontend/tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fi = sinfer::family::frontend_internal;
namespace ms = sinfer::family::frontend_internal::mistral;
using fi::inkling::PyValue;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The checkpoint's ids (tekken.json special_tokens), for the synthetic encoder.
ms::SpecialTokens synthetic_special() {
    const std::map<std::string, int, std::less<>> ids = {
        {"<s>", 1}, {"</s>", 2}, {"[INST]", 3}, {"[/INST]", 4}, {"[AVAILABLE_TOOLS]", 5}, {"[/AVAILABLE_TOOLS]", 6},
        {"[TOOL_RESULTS]", 7}, {"[/TOOL_RESULTS]", 8}, {"[TOOL_CALLS]", 9}, {"[SYSTEM_PROMPT]", 17},
        {"[/SYSTEM_PROMPT]", 18}, {"[ARGS]", 32}, {"[CALL_ID]", 33}, {"[THINK]", 34}, {"[/THINK]", 35},
        {"[MODEL_SETTINGS]", 36}, {"[/MODEL_SETTINGS]", 37}};
    return ms::SpecialTokens::resolve([&](std::string_view s) -> std::optional<int> {
        const auto it = ids.find(s);
        return it == ids.end() ? std::nullopt : std::optional<int>(it->second);
    });
}

// One id per byte, shifted past the special range: the rendered text can be read back from the ids.
std::vector<int> byte_ids(std::string_view text) {
    std::vector<int> out;
    for (const unsigned char c : text) { out.push_back(1000 + c); }
    return out;
}

// The ids back as text, control tokens by name.
std::string spell(const std::vector<int>& ids) {
    static const std::map<int, std::string> names = {
        {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"}, {5, "[AVAILABLE_TOOLS]"}, {6, "[/AVAILABLE_TOOLS]"},
        {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"}, {17, "[SYSTEM_PROMPT]"},
        {18, "[/SYSTEM_PROMPT]"}, {32, "[ARGS]"}, {34, "[THINK]"}, {35, "[/THINK]"}, {36, "[MODEL_SETTINGS]"},
        {37, "[/MODEL_SETTINGS]"}};
    std::string out;
    for (const int id : ids) {
        if (id >= 1000) {
            out += static_cast<char>(id - 1000);
        } else {
            const auto it = names.find(id);
            out += it == names.end() ? "<?>" : it->second;
        }
    }
    return out;
}

std::string render_text(const std::string& messages, const std::string& tools = {}, ms::EncodeOptions options = {}) {
    static const ms::SpecialTokens special = synthetic_special();
    const PyValue m = fi::inkling::py_json_loads(messages);
    if (tools.empty()) { return spell(ms::render_chat(m, nullptr, options, byte_ids, special)); }
    const PyValue t = fi::inkling::py_json_loads(tools);
    return spell(ms::render_chat(m, &t, options, byte_ids, special));
}

bool refuses(const std::string& messages, const std::string& tools = {}, ms::EncodeOptions options = {}) {
    try {
        (void)render_text(messages, tools, options);
    } catch (const ms::RequestError&) { return true; }
    return false;
}

void synthetic_checks() {
    const std::string tools =
        R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"},"strict":true}}])";
    // Layout: system where it stands, tools and settings before the FIRST user turn, reasoning kept in history.
    check(render_text(R"([{"role":"system","content":"S"},{"role":"user","content":"a"},
                          {"role":"assistant","content":"b","reasoning_content":"r"},{"role":"user","content":"c"}])",
                      tools) ==
              "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": "
              "{\"name\": \"get_weather\", \"description\": \"\", \"parameters\": {\"type\": \"object\"}}}]"
              "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST]"
              "[THINK]r[/THINK]b</s>[INST]c[/INST]",
          "layout of system, tools, settings and a thinking turn");
    // Consecutive user messages merge with a blank line; a message's own parts join with nothing.
    check(render_text(R"([{"role":"user","content":"one"},
                          {"role":"user","content":[{"type":"text","text":"two"},{"type":"text","text":"three"}]}])") ==
              "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]one\n\ntwothree[/INST]",
          "consecutive user messages merged");
    // Calls: arguments re-spelled by json.dumps; results ordered as the calls; no call ids rendered.
    check(render_text(R"([{"role":"user","content":"q"},{"role":"assistant","content":null,"tool_calls":[
                          {"id":"c1","type":"function","function":{"name":"f1","arguments":"{\"a\":1,\"b\":\"ă\"}"}},
                          {"id":"c2","type":"function","function":{"name":"f2","arguments":""}}]},
                          {"role":"tool","tool_call_id":"c2","content":"TWO"},
                          {"role":"tool","tool_call_id":"c1","content":"ONE"}])") ==
              "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]q[/INST]"
              "[TOOL_CALLS]f1[ARGS]{\"a\": 1, \"b\": \"ă\"}[TOOL_CALLS]f2[ARGS]{}</s>"
              "[TOOL_RESULTS]ONE[/TOOL_RESULTS][TOOL_RESULTS]TWO[/TOOL_RESULTS]",
          "tool calls and reordered results");
    // continue_final_message: no </s>, trailing spaces stripped.
    ms::EncodeOptions prefix;
    prefix.add_generation_prompt = false;
    check(render_text(R"([{"role":"user","content":"q"},{"role":"assistant","content":"Hi  "}])", {}, prefix) ==
              "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]q[/INST]Hi",
          "continue_final_message");
    ms::EncodeOptions max;
    max.reasoning_effort = "max";
    check(render_text(R"([{"role":"user","content":"q"}])", {}, max).find("{\"reasoning_effort\": \"max\"}") !=
              std::string::npos,
          "effort max");
    ms::EncodeOptions medium;
    medium.reasoning_effort = "medium";
    check(refuses(R"([{"role":"user","content":"q"}])", {}, medium), "effort medium refused");
    check(refuses(R"([{"role":"user","content":"q"},{"role":"assistant","content":"a"}])"), "last assistant refused");
    check(refuses(R"([{"role":"robot","content":"q"}])"), "unknown role refused");
    check(refuses(R"([])"), "empty conversation refused");
    check(refuses(R"([{"role":"user","content":"q"},{"role":"assistant","content":"a"},{"role":"system","content":"s"},
                     {"role":"user","content":"q"}])"),
          "system after assistant refused");
    check(refuses(R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}])"),
          "images refused (this vocabulary has no image tokens)");
    check(refuses(R"([{"role":"user","content":"q"},{"role":"assistant","content":null,"tool_calls":[
                     {"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},
                     {"role":"tool","tool_call_id":"zz","content":"r"}])"),
          "unexpected tool call id refused");

    // Reply reading.
    const ms::ParsedReply tool = ms::parse_reply("[THINK]call it[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Cluj\"}");
    check(tool.reasoning == "call it" && tool.content.empty() && tool.calls.size() == 1 &&
              tool.calls[0].name == "get_weather" && tool.calls[0].arguments == "{\"city\": \"Cluj\"}",
          "reasoning then a call");
    const ms::ParsedReply plain = ms::parse_reply("[THINK]x[/THINK]\n\nThe answer.");
    check(plain.reasoning == "x" && plain.content == "The answer." && plain.calls.empty(), "reasoning then content");
    const ms::ParsedReply open = ms::parse_reply("[THINK]cut off");
    check(open.reasoning == "cut off" && open.content.empty(), "an unclosed thought is reasoning");
    const ms::ParsedToolCalls bad = ms::parse_tool_calls("[TOOL_CALLS]f[ARGS]{oops");
    check(bad.calls.empty() && bad.content == "[TOOL_CALLS]f[ARGS]{oops", "malformed call stays content");
    std::printf("synthetic checks: %s\n", failures == 0 ? "PASS" : "FAIL");
}

std::vector<int> int_list(const PyValue& list) {
    std::vector<int> out;
    for (const PyValue& v : list.items) { out.push_back(std::atoi(v.text.c_str())); }
    return out;
}

void compare(const std::string& name, const std::vector<int>& want, const std::vector<int>& got) {
    if (want == got) { return; }
    std::size_t at = 0;
    while (at < want.size() && at < got.size() && want[at] == got[at]) { ++at; }
    std::printf("DIFF %s at %zu of %zu / %zu:", name.c_str(), at, got.size(), want.size());
    for (std::size_t i = at > 3 ? at - 3 : 0; i < at + 4 && i < got.size(); ++i) { std::printf(" %d", got[i]); }
    std::printf(" | ref");
    for (std::size_t i = at > 3 ? at - 3 : 0; i < at + 4 && i < want.size(); ++i) { std::printf(" %d", want[i]); }
    std::printf("\n");
    ++failures;
}

// The requests behind chat_a16.json (the vLLM golden capture): messages, tools, reasoning effort.
struct ChatCase {
    const char* name;
    const char* messages;
    bool tools;
    const char* effort;
};
constexpr const char* kWeatherTools =
    R"([{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])";
const ChatCase kChats[] = {
    {"math", R"([{"role": "user", "content": "What is 347 * 29? Answer with the number."}])", false, "low"},
    {"ro_email",
     R"([{"role": "user", "content": "Scrie un e-mail scurt către un client prin care îi spui că livrarea comenzii va întârzia două zile."}])",
     false, "low"},
    {"code", R"([{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively."}])",
     false, "low"},
    {"tool", R"([{"role": "user", "content": "What's the weather in Cluj right now?"}])", true, "low"},
    {"think", R"([{"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05. How long is the trip?"}])",
     false, "high"},
};

} // namespace

int main() {
    synthetic_checks();
    if (failures != 0) { return 1; }
    const char* tokenizer_path = std::getenv("MISTRAL_TOKENIZER");
    const char* golden         = std::getenv("MISTRAL_GOLDEN");
    if (tokenizer_path == nullptr || golden == nullptr) {
        std::cout << "reference vectors skipped: set MISTRAL_TOKENIZER and MISTRAL_GOLDEN\n";
        return 0;
    }
    const std::string tokenizer_json = read_file(tokenizer_path);
    if (tokenizer_json.empty()) {
        std::cout << "SKIP: cannot read " << tokenizer_path << "\n";
        return 77;
    }
    // The artifact's tokenizer_config.json / generation_config.json, as the converter writes them.
    const std::string tokenizer_config =
        R"({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", "add_bos_token": true})";
    const std::string generation = R"({"eos_token_id": 2})";
    const fi::Tokenizer tokenizer(fi::TokenizerResources{tokenizer_json, tokenizer_config, generation, {}, false});
    for (const std::string_view marker : ms::kProtocolMarkers) {
        const std::optional<int> id = tokenizer.token_id(marker);
        check(id && tokenizer.is_special_token(*id), "vocabulary spells " + std::string(marker) + " as a special token");
    }
    const ms::SpecialTokens special = ms::SpecialTokens::resolve(
        [&](std::string_view spelling) { return tokenizer.token_id(spelling); });
    const ms::TextEncoder encode = [&](std::string_view text) {
        return tokenizer.encode(text, fi::EncodeOptions{.parse_added_tokens = false, .add_bos = false});
    };
    const auto render = [&](const PyValue& messages, const PyValue* tools, const PyValue* effort, bool continue_final) {
        ms::EncodeOptions options;
        if (effort != nullptr && effort->is_string()) { options.reasoning_effort = effort->text; }
        options.add_generation_prompt = !continue_final;
        return ms::render_chat(messages, tools != nullptr && !tools->is_null() ? tools : nullptr, options, encode, special);
    };

    int renders = 0;
    // 1. vLLM's renders.
    {
        const std::string text = read_file(std::string(golden) + "/render_cases.json");
        check(!text.empty(), "render_cases.json read");
        const PyValue cases = text.empty() ? PyValue::object() : fi::inkling::py_json_loads(text);
        for (std::size_t i = 0; i < cases.keys.size(); ++i) {
            const PyValue& c = cases.items[i];
            try {
                compare(cases.keys[i], int_list(*c.find("ids")),
                        render(*c.find("messages"), c.find("tools"), c.find("effort"), false));
            } catch (const std::exception& e) {
                std::printf("REFUSE %s: %s\n", cases.keys[i].c_str(), e.what());
                ++failures;
            }
            ++renders;
        }
    }
    // 2. mistral_common's own edge cases (optional file).
    {
        const std::string text = read_file(std::string(golden) + "/render_extra_cases.json");
        const PyValue cases = text.empty() ? PyValue::object() : fi::inkling::py_json_loads(text);
        for (std::size_t i = 0; i < cases.keys.size(); ++i) {
            const PyValue& c = cases.items[i];
            const PyValue* ids = c.find("ids");
            const PyValue* cont = c.find("continue_final_message");
            std::vector<int> got;
            std::string error;
            try {
                got = render(*c.find("messages"), c.find("tools"), c.find("effort"), cont != nullptr && cont->boolean);
            } catch (const std::exception& e) { error = e.what(); }
            if (ids == nullptr || ids->is_null()) {
                if (error.empty()) {
                    std::printf("RENDERS %s (reference: %s)\n", cases.keys[i].c_str(), c.find("error")->text.c_str());
                    ++failures;
                }
            } else if (!error.empty()) {
                std::printf("REFUSE %s: %s\n", cases.keys[i].c_str(), error.c_str());
                ++failures;
            } else {
                compare(cases.keys[i], int_list(*ids), got);
            }
            ++renders;
        }
    }
    // 3. The chats: the prompt vLLM rendered, and its greedy reply read back.
    {
        const std::string text = read_file(std::string(golden) + "/chat_a16.json");
        check(!text.empty(), "chat_a16.json read");
        const PyValue chats = text.empty() ? PyValue::object() : fi::inkling::py_json_loads(text);
        const PyValue tools = fi::inkling::py_json_loads(kWeatherTools);
        for (const ChatCase& chat : kChats) {
            const PyValue* row = chats.find(chat.name);
            if (row == nullptr) {
                check(false, std::string("chat case present: ") + chat.name);
                continue;
            }
            const PyValue effort = PyValue::from_string(chat.effort);
            try {
                compare(std::string("chat ") + chat.name, int_list(*row->find("prompt_ids")),
                        render(fi::inkling::py_json_loads(chat.messages), chat.tools ? &tools : nullptr, &effort, false));
            } catch (const std::exception& e) {
                std::printf("REFUSE chat %s: %s\n", chat.name, e.what());
                ++failures;
            }
            ++renders;
            std::vector<int> generated = int_list(*row->find("gen_ids"));
            if (!generated.empty() && generated.back() == special.eos) { generated.pop_back(); }
            fi::DecodeOptions keep_special;
            keep_special.skip_special_tokens = false;
            const std::string reply = tokenizer.decode(generated, keep_special);
            const std::string& want = row->find("text")->text;
            check(reply == want, std::string("decoded reply matches vLLM's text: ") + chat.name);
            const ms::ParsedReply parsed = ms::parse_reply(reply);
            const std::size_t close = want.find("[/THINK]");
            check(want.rfind("[THINK]", 0) == 0 && close != std::string::npos, std::string("reply thinks: ") + chat.name);
            if (close == std::string::npos) { continue; }
            check(parsed.reasoning == want.substr(7, close - 7), std::string("reasoning: ") + chat.name);
            if (chat.tools) {
                check(parsed.content.empty() && parsed.calls.size() == 1 && parsed.calls[0].name == "get_weather" &&
                          parsed.calls[0].arguments == "{\"city\": \"Cluj\"}",
                      std::string("tool call read: ") + chat.name);
            } else {
                check(parsed.calls.empty() && parsed.content == want.substr(close + 8),
                      std::string("content: ") + chat.name);
            }
        }
    }
    std::cout << (failures == 0 ? "ALL PASS" : "FAILURES: " + std::to_string(failures)) << " (" << renders
              << " renders)\n";
    return failures == 0 ? 0 : 1;
}
