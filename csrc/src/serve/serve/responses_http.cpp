#include "serve/http_server.h"
#include "serve/model_scheduler.h"

#include "serve/openai_schema.h"
#include "serve/request_log.h"
#include "serve/responses_schema.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sinfer::serve {
namespace {

using Json = nlohmann::json;

class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

struct StreamingResponse {
    PreparedRequest prepared;
    ResponsesRequest request;
    RequestLogContext log_context;
    std::unique_ptr<ResponsesEventStream> encoder;
    std::atomic<bool> cancelled{false};
    bool started = false;
};

void write_error(httplib::Response& response, const ApiError& error) {
    response.status = error.status;
    response.set_content(make_error_body(error), "application/json");
}

ApiError responses_error(ApiError error) {
    if (error.param == "messages") { error.param = "input"; }
    return error;
}

ApiError internal_error(const std::exception& exception) {
    ApiError error;
    error.status  = 500;
    error.type    = "server_error";
    error.message = exception.what();
    return error;
}

void validate_model(const std::string& requested, const std::string& available) {
    if (requested == available) { return; }
    ApiError error;
    error.status  = 404;
    error.type    = "invalid_request_error";
    error.param   = "model";
    error.code    = "model_not_found";
    error.message = "model '" + requested + "' not found";
    throw ApiException(std::move(error));
}

// In the client's key order: the tool schemas in it reach the prompt as written.
nlohmann::ordered_json parse_json_body(const httplib::Request& request) {
    try {
        return nlohmann::ordered_json::parse(request.body);
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = "request body is not valid JSON";
        throw ApiException(std::move(error));
    }
}

void write_stream_item(httplib::DataSink& sink, StreamingResponse& request,
                       const std::string& item) {
    if (request.cancelled.load(std::memory_order_acquire) ||
        (sink.is_writable && !sink.is_writable()) || !sink.write(item.data(), item.size())) {
        request.cancelled.store(true, std::memory_order_release);
        throw ClientDisconnected();
    }
}

void write_stream_items(httplib::DataSink& sink, StreamingResponse& request,
                        std::vector<std::string> items) {
    for (const std::string& item : items) { write_stream_item(sink, request, item); }
}

/// write_stream_items for the output callbacks, which run inside generation: a client that has
/// gone away marks the stream cancelled instead of throwing through the engine, so generation
/// stops at its next step and the request_done record carries the tokens actually generated.
void offer_stream_items(httplib::DataSink& sink, StreamingResponse& request, std::vector<std::string> items) {
    try {
        write_stream_items(sink, request, std::move(items));
    } catch (const ClientDisconnected&) {
        // Recorded in request.cancelled; is_cancelled reports it to the engine.
    }
}

void set_owned_content(httplib::Response& response, std::string body,
                       std::shared_ptr<RequestLifetime> lifetime) {
    response.set_content(std::move(body), "application/json");
    response.hold_resource(std::move(lifetime));
}

ResponsesRuntimeValues runtime_values(const PreparedRequest& prepared,
                                      const GenerationOutcome* outcome = nullptr) {
    ResponsesRuntimeValues runtime;
    runtime.temperature = prepared.sampling.temperature;
    runtime.top_p       = prepared.sampling.top_p;
    runtime.max_output_tokens = prepared.output_budget;
    if (outcome != nullptr) {
        runtime.cached_input_tokens = static_cast<int>(outcome->metrics.prefix_cache_hit_tokens);
    }
    return runtime;
}

} // namespace

void HttpServer::handle_responses(const httplib::Request& req, httplib::Response& res) {
    ResponsesRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        request                   = parse_responses_request(parse_json_body(req), limits);
        request.generation.prefix_cache_scope = prefix_cache_scope(req);
        request.generation.client_request_id =
            client_request_id(req.get_header_value(std::string(kClientRequestIdHeader)));
        t_routed_service = nullptr;
        t_route_reservation.reset();
        if (request.generation.model != public_model_id_) {
            const auto extra = extra_services_.find(request.generation.model);
            if (extra == extra_services_.end()) {
                validate_model(request.generation.model, public_model_id_);
            } else {
                t_routed_service = extra->second;
            }
        }
        if (t_routed_service == nullptr) {
            t_routed_service = &route_primary(&req, conversation_routing_key(request.generation));
        }
    } catch (const ApiException& exception) {
        write_error(res, responses_error(exception.error()));
        return;
    } catch (const std::exception& exception) {
        write_error(res, internal_error(exception));
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    PreparedRequest prepared;
    try {
        prepared = svc().prepare(request.generation, request_cancelled(req), wake_gate());
    } catch (const ApiException& exception) {
        const ApiError error = responses_error(exception.error());
        log_request_rejected(make_request_rejection_log_context(req_id, "openai_responses",
                                                                request.generation, error));
        write_error(res, error);
        return;
    } catch (const std::exception& exception) {
        const ApiError error = internal_error(exception);
        log_request_rejected(make_request_rejection_log_context(req_id, "openai_responses",
                                                                request.generation, error));
        write_error(res, error);
        return;
    }

    const std::string id       = new_response_id();
    const std::int64_t created = unix_time_now();
    const RequestLogContext log_context =
        make_request_log_context(req_id, "openai_responses", request.generation, prepared);
    log_request_start(log_context);

    if (!request.stream) {
        try {
            const GenerationOutcome outcome =
                svc().run(prepared, nullptr, request_cancelled(req));
            if (outcome.finish_reason == sinfer::FinishReason::Cancelled) {
                // Not a 200 with status "cancelled": the Responses API gives that status to a response
                // its own client cancelled.
                log_request_done(log_context, outcome);
                write_error(res, cancelled_request_error(&req));
                return;
            }
            const ResponsesRuntimeValues runtime = runtime_values(prepared, &outcome);
            BuiltResponse response = make_response_object(id, created, request, runtime, outcome);
            log_request_done(log_context, outcome);
            set_owned_content(res, response.body.dump(), prepared.lifetime);
        } catch (const ApiException& exception) {
            const ApiError error = responses_error(exception.error());
            log_request_error(log_context, error.message);
            write_error(res, error);
        } catch (const std::exception& exception) {
            log_request_error(log_context, exception.what());
            write_error(res, internal_error(exception));
        }
        return;
    }

    auto stream              = std::make_shared<StreamingResponse>();
    stream->prepared         = std::move(prepared);
    stream->request          = std::move(request);
    stream->log_context      = log_context;
    stream->encoder          = std::make_unique<ResponsesEventStream>(id, created, stream->request,
                                                                      runtime_values(stream->prepared));

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    GenerationService* const routed = &svc();
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, routed](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;
            bool done_logged    = false;
            try {
                // Offered, not written: a client already gone is noticed by the engine at its
                // first step, and the request still ends in request_done.
                offer_stream_items(sink, *stream, stream->encoder->start());
                StreamSink output;
                output.on_reasoning = [&](const std::string& text) {
                    offer_stream_items(sink, *stream, stream->encoder->reasoning_delta(text));
                };
                output.on_content = [&](const std::string& text) {
                    offer_stream_items(sink, *stream, stream->encoder->content_delta(text));
                };
                output.on_scores = [&](const GenerationOutcome& scored) {
                    offer_stream_items(sink, *stream, stream->encoder->scores_delta(scored));
                };
                output.is_cancelled = [&] {
                    return stopping_.load(std::memory_order_relaxed) ||
                           stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                const GenerationOutcome outcome = routed->run(stream->prepared, &output);
                // The record a caller settles from, written before any final event can fail. A
                // client that left mid-stream is usually noticed by the engine polling
                // is_cancelled, not by a failed write, and its usage is here too.
                log_request_done(stream->log_context, outcome);
                done_logged = true;
                if (stream->cancelled.load(std::memory_order_acquire) ||
                    (sink.is_writable && !sink.is_writable())) {
                    return false;
                }
                if (outcome.finish_reason == sinfer::FinishReason::Cancelled) {
                    // response.failed with the error, not response.cancelled (a client's own cancel).
                    write_stream_item(sink, *stream,
                                      stream->encoder->failed(cancelled_request_error(nullptr)));
                    sink.done();
                    return true;
                }
                ResponsesStreamFinish finished  = stream->encoder->finish(outcome);
                write_stream_items(sink, *stream, std::move(finished.events_before_terminal));
                write_stream_item(sink, *stream, stream->encoder->terminal(finished.response));
                sink.done();
                return true;
            } catch (const ClientDisconnected& exception) {
                // After request_done, a failed final write adds nothing a caller can settle from.
                if (!done_logged) { log_request_error(stream->log_context, exception.what()); }
                return false;
            } catch (const ApiException& exception) {
                if (!done_logged && exception.error().code == "client_disconnected" &&
                    (stream->cancelled.load(std::memory_order_acquire) ||
                     (sink.is_writable && !sink.is_writable()))) {
                    // Generation refused as cancelled because the client left, which is how
                    // parallel decoding reports a drop: settled like any dropped stream.
                    log_cancelled_stream(stream->log_context, stream->prepared);
                    return false;
                }
                const ApiError error = responses_error(exception.error());
                log_stream_failure(stream->log_context, error.message, done_logged);
                try {
                    write_stream_item(sink, *stream, stream->encoder->failed(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& exception) {
                const ApiError error = internal_error(exception);
                log_stream_failure(stream->log_context, error.message, done_logged);
                try {
                    write_stream_item(sink, *stream, stream->encoder->failed(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [this, stream, routed](bool) {
            stream->cancelled.store(true, std::memory_order_release);
            if (!stream->started) {
                stream->started = true;
                settle_abandoned_stream(*routed, stream->prepared, stream->log_context);
            }
        });
}

void HttpServer::handle_response_input_tokens(const httplib::Request& req, httplib::Response& res) {
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        ResponsesRequest request =
            parse_response_input_tokens_request(parse_json_body(req), limits);
        request.generation.prefix_cache_scope = prefix_cache_scope(req);
        t_routed_service = nullptr;
        t_route_reservation.reset();
        if (request.generation.model != public_model_id_) {
            const auto extra = extra_services_.find(request.generation.model);
            if (extra == extra_services_.end()) {
                validate_model(request.generation.model, public_model_id_);
            } else {
                t_routed_service = extra->second;
            }
        }
        if (t_routed_service == nullptr) {
            t_routed_service = &route_primary(&req, conversation_routing_key(request.generation));
        }
        const int tokens =
            svc().count_prompt_tokens(request.generation, request_cancelled(req), wake_gate());
        res.set_content(make_response_input_tokens_body(tokens), "application/json");
    } catch (const ApiException& exception) {
        write_error(res, responses_error(exception.error()));
    } catch (const std::exception& exception) { write_error(res, internal_error(exception)); }
}

void HttpServer::handle_response_compact(const httplib::Request&, httplib::Response& res) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.param   = "context_management";
    error.code    = "compaction_not_supported";
    error.message = "Responses compaction is not supported";
    write_error(res, error);
}

} // namespace sinfer::serve
