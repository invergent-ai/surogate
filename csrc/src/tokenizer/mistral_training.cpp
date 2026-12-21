// Training encodes for Mistral tekken v15 checkpoints through the serving engine's renderer (see mistral_training.h).

#include "mistral_training.h"

#include "family/impl/frontend/inkling_json.h"
#include "family/impl/frontend/mistral_render.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tokenizer {
namespace {

namespace ms = sinfer::family::frontend_internal::mistral;
using sinfer::family::frontend_internal::inkling::PyValue;
using sinfer::family::frontend_internal::inkling::py_json_loads;

std::optional<int> token_id(const Tokenizer& tok, std::string_view spelling) {
    try {
        const int32_t id = tok.encode_single_token(std::string(spelling));
        return id >= 0 ? std::optional<int>(id) : std::nullopt;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

struct Renderer {
    const Tokenizer& tok;
    ms::SpecialTokens special;
    ms::TextEncoder encode;
    explicit Renderer(const Tokenizer& t)
        : tok(t),
          special(ms::SpecialTokens::resolve([&](std::string_view s) { return token_id(t, s); })),
          encode([&t](std::string_view text) {
              const std::vector<int32_t> ids = t.encode_ordinary(std::string(text));  // no special-token matching
              return std::vector<int>(ids.begin(), ids.end());
          }) {}

    /// The first `count` messages. Ending with a user or tool message: the prompt as served. Ending with an assistant
    /// message: the served prompt continued by that message (mistral_common's continue_final_message: [THINK] ...
    /// [/THINK], content, [TOOL_CALLS] ...), then the </s> the model writes to end its turn -- the serving
    /// validator takes no complete final assistant turn, so the end of turn is appended here.
    std::vector<int> render(const PyValue& messages, std::size_t count, const PyValue* tools,
                            const std::optional<std::string>& effort) const {
        PyValue part = PyValue::array();
        part.items.assign(messages.items.begin(), messages.items.begin() + static_cast<std::ptrdiff_t>(count));
        const PyValue* role = count > 0 ? part.items.back().find("role") : nullptr;
        const bool assistant_last = role != nullptr && role->is_string() && role->text == "assistant";
        ms::EncodeOptions options;
        options.reasoning_effort = effort;
        options.add_generation_prompt = !assistant_last;
        std::vector<int> ids = ms::render_chat(part, tools, options, encode, special);
        if (assistant_last) ids.push_back(special.eos);
        return ids;
    }
};

bool is_prefix(const std::vector<int>& prefix, const std::vector<int>& full) {
    return prefix.size() <= full.size() && std::equal(prefix.begin(), prefix.end(), full.begin());
}

std::once_flag g_failure_once;
void report_failure(const char* what) {
    std::call_once(g_failure_once, [&] {
        std::fprintf(stderr, "[surogate] mistral encode_for_training: dropping a conversation: %s\n", what);
    });
}

}  // namespace

bool is_mistral_v15(const Tokenizer& tok) {
    if (tok.has_chat_template()) return false;
    for (const std::string_view marker : ms::kProtocolMarkers) {
        const std::optional<int> id = token_id(tok, marker);
        if (!id || !tok.is_special_token(*id)) return false;
    }
    return true;
}

TrainingEncoded mistral_encode_for_training(const Tokenizer& tok, const std::string& messages_json,
                                            const std::vector<std::string>& tool_jsons, LossStrategy strategy,
                                            const ChatTemplateVariables& variables) {
    const Renderer r(tok);
    const PyValue messages = py_json_loads(messages_json);
    if (!messages.is_array() || messages.items.empty()) {
        throw std::invalid_argument("a conversation must be a non-empty list of messages");
    }
    PyValue tools = PyValue::array();
    for (const std::string& t : tool_jsons) tools.items.push_back(py_json_loads(t));
    const PyValue* tools_ptr = tools.items.empty() ? nullptr : &tools;
    const std::vector<int> full = r.render(messages, messages.items.size(), tools_ptr, variables.reasoning_effort);

    // Assistant turns: [start, end) of each: from the end of the prompt before it through its </s>.
    struct Span {
        std::size_t start, end;
    };
    std::vector<Span> spans;
    for (std::size_t i = 0; i < messages.items.size(); ++i) {
        const PyValue* role = messages.items[i].find("role");
        if (role == nullptr || !role->is_string() || role->text != "assistant") continue;
        if (i == 0) throw std::invalid_argument("a conversation cannot open with an assistant message");
        const std::vector<int> before = r.render(messages, i, tools_ptr, variables.reasoning_effort);
        if (!is_prefix(before, full)) {
            throw std::invalid_argument("the renderer does not split this conversation at assistant message " +
                                        std::to_string(i));
        }
        // The turn runs through the first </s> after the prompt before it (text is encoded without special-token
        // matching, so </s> appears only where a turn ends). Taken from the whole render, not from a render that
        // stops at this turn: continue mode strips a final message's trailing spaces, history does not.
        std::size_t end = before.size();
        while (end < full.size() && full[end] != r.special.eos) ++end;
        if (end == full.size()) {
            throw std::invalid_argument("assistant message " + std::to_string(i) + " has no end of turn");
        }
        spans.push_back({before.size(), end + 1});
    }

    TrainingEncoded out;
    out.input_ids.assign(full.begin(), full.end());
    out.labels.assign(full.size(), -100);
    const auto keep = [&](std::size_t a, std::size_t b) {
        for (std::size_t k = a; k < b && k < full.size(); ++k) out.labels[k] = full[k];
    };
    switch (strategy) {
        case LossStrategy::ALL: keep(0, full.size()); break;
        case LossStrategy::LAST_ROUND:
            if (!spans.empty()) keep(spans.back().start, spans.back().end);
            break;
        case LossStrategy::DEFAULT:
            for (const Span& s : spans) keep(s.start, s.end);
            break;
        case LossStrategy::THINKING_ONLY:
        case LossStrategy::FINAL_ONLY:
            for (const Span& s : spans) {
                // As the template path: a turn without a thought trains nothing under either strategy.
                std::size_t split = s.end;
                for (std::size_t k = s.start; k < s.end; ++k) {
                    if (full[k] == r.special.think_end) {
                        split = k + 1;
                        break;
                    }
                }
                if (split == s.end) continue;
                if (strategy == LossStrategy::THINKING_ONLY) {
                    keep(s.start, split);
                } else {
                    keep(split, s.end);
                }
            }
            break;
    }
    if (!out.labels.empty()) out.labels[0] = -100;
    return out;
}

std::vector<TrainingEncoded> mistral_encode_for_training_batch(
    const Tokenizer& tok, const std::vector<Tokenizer::TrainingConversation>& batch, LossStrategy strategy,
    const ChatTemplateVariables& variables) {
    std::vector<TrainingEncoded> results(batch.size());
    const auto one = [&](std::size_t i) {
        try {
            results[i] = mistral_encode_for_training(tok, batch[i].messages_json, batch[i].tool_jsons, strategy,
                                                     variables);
        } catch (const std::exception& e) {
            report_failure(e.what());
            results[i] = TrainingEncoded{};
        } catch (...) {
            results[i] = TrainingEncoded{};
        }
    };
    unsigned threads = std::min<unsigned>(static_cast<unsigned>(batch.size()), std::thread::hardware_concurrency());
    if (threads < 2) {
        for (std::size_t i = 0; i < batch.size(); ++i) one(i);
        return results;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (std::size_t i = next.fetch_add(1); i < batch.size(); i = next.fetch_add(1)) one(i);
        });
    }
    for (auto& th : pool) th.join();
    return results;
}

}  // namespace tokenizer
