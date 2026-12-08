#pragma once

// Adapter between the wire-independent protocol request and the public engine API.

#include "api/types.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <functional>
#include <string_view>

namespace sinfer::serve {

// Media acquisition is a product-layer concern. Translation preserves part order
// and asks the caller to turn each wire source into owning bytes before the
// target frontend sees it.
using MediaAcquirer = std::function<sinfer::OwnedMedia(const ContentPart&)>;

struct ResolvedPromptSemantics {
    bool enable_thinking = true;
    std::optional<sinfer::ReasoningEffort> reasoning_effort;
    bool preserve_thinking = false;
    /// A message's consecutive text parts reach the template as written, one after the other,
    /// rather than joined by a newline (PromptCapabilities::concatenates_text_parts).
    bool concatenate_text_parts = false;
};

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& req,
                                                 const ServeOptions& server,
                                                 const sinfer::PromptCapabilities& capabilities);

/// `system_prompt_append` (--system-prompt-append, system_prompt_append.h): when not empty, the prompt input is the
/// one of the request with that text added to its system prompt. Only the turn that takes the text is copied.
sinfer::PromptInput to_prompt_input(const GenerationRequest& req,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media,
                                    std::string_view system_prompt_append = {});

// Build public request options (output budget, thinking, stop policy, sampler). The
// sampler is resolved from the request's SamplingParams over the server defaults;
// --greedy on the server forces exact argmax regardless of the request.
sinfer::RequestOptions to_request_options(const GenerationRequest& req, const ServeOptions& server);

// Map an internal finish reason onto the OpenAI wire value. Cancelled maps to
// "stop", but no response carries it: the HTTP layer answers a cancelled
// generation with cancelled_generation_error() instead.
const char* finish_reason_wire(sinfer::FinishReason reason);

/// The answer to a generation that ended cancelled (FinishReason::Cancelled). Its text stops
/// wherever the cancel landed, mid-word or mid-thought, so it is never sent as a completion:
/// with a normal finish reason a client could not tell it from the model's own reply.
/// - `shutting_down`: the server is stopping. 503 `service_unavailable`, which clients retry.
/// - `client_gone`: the caller disconnected. 499 `client_disconnected`, the answer a request
///   cancelled during preparation gets; nobody reads it.
/// - neither: the server cancelled it for its own reasons. 500.
ApiError cancelled_generation_error(bool shutting_down, bool client_gone);

} // namespace sinfer::serve
