// The native Qwen4 renderer (family/impl/frontend/qwen4_render.h) against the reference encoder's ids.
//
// Vectors: QWEN4_VECTORS = a directory with s1b_cases.jsonl ({case, messages, tools, effort}) and s1b_ref.jsonl
// ({case, ids} or {case, error}) made by the checkpoint's own Qwen4Tokenizer.apply_chat_template(messages, tools,
// add_generation_prompt=True, reasoning_effort=effort, preserve_thinking=True) in a network-none container.
// QWEN4_MODEL_DIR = the release directory (tokenizer-compat/tokenizer.json, tokenizer_config.json). Skips (77)
// without them. CPU only, not linked to libsinfer.so (as sinfer_inkling_frontend_test).

#include "family/impl/frontend/qwen4_render.h"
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
namespace q4 = sinfer::family::frontend_internal::qwen4;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

} // namespace

int main() {
    const char* model_dir = std::getenv("QWEN4_MODEL_DIR");
    const char* vectors   = std::getenv("QWEN4_VECTORS");
    if (model_dir == nullptr || vectors == nullptr) {
        std::cout << "SKIP: set QWEN4_MODEL_DIR and QWEN4_VECTORS\n";
        return 77;
    }
    const std::string dir = model_dir;
    const std::string tokenizer_json   = read_file(dir + "/tokenizer-compat/tokenizer.json");
    const std::string tokenizer_config = read_file(dir + "/tokenizer-compat/tokenizer_config.json");
    const std::string generation       = read_file(dir + "/generation_config.json");
    if (tokenizer_json.empty()) {
        std::cout << "SKIP: no tokenizer-compat/tokenizer.json under " << dir << "\n";
        return 77;
    }
    const fi::Tokenizer tokenizer(fi::TokenizerResources{tokenizer_json, tokenizer_config, generation, {}, false});
    const q4::SegmentEncoder encode = [&](std::string_view text, bool special) {
        return tokenizer.encode(text, fi::EncodeOptions{.parse_added_tokens = special, .add_bos = false});
    };

    std::map<std::string, fi::inkling::PyValue> reference;
    {
        std::ifstream in(std::string(vectors) + "/s1b_ref.jsonl");
        for (std::string line; std::getline(in, line);) {
            if (line.empty()) { continue; }
            fi::inkling::PyValue row = fi::inkling::py_json_loads(line);
            const std::string name = row.find("case")->text;
            reference.emplace(name, std::move(row));
        }
    }
    std::ifstream cases(std::string(vectors) + "/s1b_cases.jsonl");
    std::map<std::string, int> tally;
    int failures = 0, reported = 0;
    for (std::string line; std::getline(cases, line);) {
        if (line.empty()) { continue; }
        const fi::inkling::PyValue row = fi::inkling::py_json_loads(line);
        const std::string name = row.find("case")->text;
        const std::string kind = name.substr(0, name.find(':'));
        const auto ref = reference.find(name);
        if (ref == reference.end()) {
            ++tally[kind + " no reference"];
            continue;
        }
        q4::EncodeOptions options;
        options.add_generation_prompt = true;
        options.reasoning_effort      = row.find("effort")->text;
        options.preserve_thinking     = true;
        std::vector<int> ids;
        std::string error;
        try {
            const fi::inkling::PyValue* tools = row.find("tools");
            ids = q4::segment_ids(q4::encode(*row.find("messages"), tools != nullptr && !tools->is_null() ? tools : nullptr,
                                             options),
                                  encode);
        } catch (const std::exception& e) {
            error = e.what();
        }
        const fi::inkling::PyValue* ref_ids = ref->second.find("ids");
        std::string verdict;
        if (ref_ids == nullptr) {
            verdict = error.empty() ? "ref refuses, ours renders" : "both refuse";
        } else if (!error.empty()) {
            verdict = "ours refuses";
        } else {
            std::vector<int> want;
            for (const auto& v : ref_ids->items) { want.push_back(std::atoi(v.text.c_str())); }
            if (want == ids) {
                verdict = "token-exact";
            } else {
                verdict = "differ";
                std::size_t at = 0;
                while (at < want.size() && at < ids.size() && want[at] == ids[at]) { ++at; }
                if (reported++ < 20) {
                    std::printf("DIFF %s at %zu of %zu / %zu:", name.c_str(), at, ids.size(), want.size());
                    for (std::size_t i = at > 3 ? at - 3 : 0; i < at + 4 && i < ids.size(); ++i) { std::printf(" %d", ids[i]); }
                    std::printf(" | ref");
                    for (std::size_t i = at > 3 ? at - 3 : 0; i < at + 4 && i < want.size(); ++i) { std::printf(" %d", want[i]); }
                    std::printf("\n");
                }
            }
        }
        if (verdict == "ours refuses" && reported++ < 40) { std::printf("REFUSE %s: %s\n", name.c_str(), error.c_str()); }
        if (verdict == "ref refuses, ours renders" && reported++ < 40) {
            std::printf("RENDERS %s (reference: %s)\n", name.c_str(), ref->second.find("error")->text.c_str());
        }
        ++tally[kind + " " + verdict];
        failures += verdict == "token-exact" || verdict == "both refuse" ? 0 : 1;
    }
    for (const auto& [k, v] : tally) { std::printf("%-40s %d\n", k.c_str(), v); }
    int checked = 0;
    for (const auto& [k, v] : tally) { checked += v; }
    if (checked == 0 || reference.empty()) {
        std::cout << "FAILURES: no cases read from " << vectors << " (s1b_cases.jsonl / s1b_ref.jsonl)\n";
        return 1;
    }
    std::cout << (failures == 0 ? "ALL PASS" : "FAILURES: " + std::to_string(failures)) << " (" << checked << " cases)\n";
    return failures == 0 ? 0 : 1;
}
