#pragma once

#include "serve/generation_service.h"
#include "serve/replica_router.h"
#include "serve/request_log.h"
#include "serve/serve_options.h"
#include "serve/admission_limit.h"
#include "serve/thinking_retention.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace sinfer::serve {

/// Request latencies on /metrics (time to first token, queue wait), in seconds.
struct RequestLatency {
    static constexpr std::array<double, 13> kBounds{0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300};
    std::array<std::uint64_t, kBounds.size() + 1> counts{}; ///< the last bucket is +Inf
    double sum          = 0.0;
    std::uint64_t count = 0;
    void add(double seconds) noexcept {
        std::size_t bucket = 0;
        while (bucket < kBounds.size() && seconds > kBounds[bucket]) { ++bucket; }
        ++counts[bucket];
        sum += seconds;
        ++count;
    }
};

// cpp-httplib invokes the error handler for every application response with status >= 400. Only
// an empty 413 is its own pre-routing payload-limit rejection; application-authored errors must be
// left untouched.
httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response);

/// How many threads the pool runs, and how many connections may wait for one.
struct HttpPoolSizes {
    std::size_t workers;
    std::size_t queued;
};

/// Size the HTTP pool from the serve options.
///
/// The two numbers are not the same thing, and sizing both from the serving capacity is what
/// silently dropped requests: cpp-httplib does not answer a connection past the queue bound, it
/// closes the socket with no response, so the caller reads a dead connection and the server logs
/// nothing. `workers` is what the process can read from at once and costs a thread apiece, so it
/// stays derived. `queued` is only how many accepted connections may wait, and it is unbounded,
/// as `speech/server.cpp` and `encoder/embedding_server.cpp` already leave it: the number that
/// arrives is set by the caller's concurrency, not ours, and shedding load belongs in the
/// executor, which answers 429 rather than killing the socket -- promptly only because the
/// constructor also caps keep-alive at one request per connection. Without that cap a queued
/// connection gets neither a 429 nor a close: it waits for the whole burst ahead of it.
/// `tts/server.cpp` bounds its own queue by its worker count, and it, `speech/server.cpp` and
/// `encoder/embedding_server.cpp` all still pin a worker to a connection; filed separately.
///
/// The trade that buys: accepted sockets are no longer capped here, so a caller determined enough
/// to exhaust RLIMIT_NOFILE gets an accept loop spinning on EMFILE rather than a queue that
/// sheds. Still the better trade, because every bound we could pick is a threshold a legitimate
/// caller crosses -- the rollout client is configured for 8192 connections -- and crossing it
/// fails silently, with nothing logged on either side.
HttpPoolSizes http_pool_sizes(const ServeOptions& options);

class HttpServer {
public:
    explicit HttpServer(ServeOptions options);

    // Reserves the configured address before model loading. The service is attached only after its
    // Engine is ready, then listen() enters the blocking accept loop on the already-bound socket.
    bool bind();
    void attach(GenerationService& service);
    /// Another data-parallel replica of the primary model (--data-parallel): the same model on
    /// its own GPU, under the primary's id. Requests for that id are spread over the primary
    /// and its replicas.
    void attach_replica(GenerationService& service);
    /// An additional model served from this process; routed by its served id.
    void attach_extra(GenerationService& service);
    /// Overcommit mode: the scheduler wakes and evicts models per request.
    void attach_scheduler(class ModelScheduler& scheduler);
    bool listen();
    [[nodiscard]] bool is_running() const { return server_.is_running(); }
    /// Stop serving. In-flight generations are cancelled rather than waited on:
    /// a request may have a thousand tokens left to produce, and the supervisor
    /// that sent the signal escalates to SIGKILL long before that finishes --
    /// which is a process killed mid-flight rather than one that shut down.
    void stop();

    [[nodiscard]] const std::string& public_model_id() const noexcept { return public_model_id_; }

    /// The served ids whose engine worker has died for good (see `GenerationService::healthy`).
    /// Empty while every attached engine is serving. /health answers 503 while it is not, and
    /// the server process exits (server/main.cpp), so a supervisor restarts it.
    [[nodiscard]] std::vector<std::string> failed_models() const;

private:
    friend struct HttpServerTestAccess;
    // Serialize namespace changes across the independently locked model services.
    std::mutex adapter_management_mutex_;
    PreparationGate wake_gate();
    std::function<bool()> request_cancelled(const httplib::Request& request);
    /// The answer to a generation that ended cancelled (translate.h: cancelled_generation_error):
    /// a shutdown, the caller's disconnect (non-streaming `request` only; a stream notices it on
    /// its next write), or the server's own cancel. Never a completion with a normal finish reason.
    [[nodiscard]] ApiError cancelled_request_error(const httplib::Request* request) const;
    void register_routes();
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);
    void handle_tokenize(const httplib::Request& req, httplib::Response& res);
    void handle_completions(const httplib::Request& req, httplib::Response& res);
    /// POST /v1/decisions (stable v1), and its aliases /api/alpha/decisions (OpenRouter's path)
    /// and /api/v1/decisions.
    void handle_decisions(const httplib::Request& req, httplib::Response& res);
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_response_compact(const httplib::Request& req, httplib::Response& res);
    void handle_models(const httplib::Request& req, httplib::Response& res) const;
    nlohmann::json model_listing() const;
    /// GET /kv_stats: per-model KV pool physical occupancy, for elastic-KV sizing.
    void handle_kv_stats(const httplib::Request& req, httplib::Response& res) const;
    /// Prometheus text exposition of the same snapshot `/kv_stats` reads. Behind the API key
    /// when one is set: it names every attached model and its token counts, which is not
    /// something to hand an unauthenticated caller. A scraper sends the key like any client.
    void handle_metrics(const httplib::Request& req, httplib::Response& res) const;
    void handle_model(const httplib::Request& req, httplib::Response& res) const;

    // The process-wide console logger serializes lines from request and reporter threads.
    void log_line(const std::string& line);
    void log_request_start(const RequestLogContext& context);
    void log_request_rejected(const RequestRejectionLogContext& context);
    void log_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void log_request_error(const RequestLogContext& context, const std::string& message);
    /// A stream that failed. Each request gets exactly one terminal record: once its
    /// request_done is written (`record_written`), a later failure goes to the console only.
    void log_stream_failure(const RequestLogContext& context, const std::string& message,
                            bool record_written);
    /// The request_done record of a stream whose client left while its generation was refused
    /// as cancelled, which is how parallel decoding reports a drop: no completion tokens were
    /// delivered.
    void log_cancelled_stream(const RequestLogContext& context, const PreparedRequest& prepared);
    /// A stream whose content provider never ran, because the client left first. Run from the
    /// provider's releaser: settles the prepared request, cancelled at once so the engine does no
    /// further work for it, and writes the terminal record a caller settles from. Never throws.
    void settle_abandoned_stream(GenerationService& service, PreparedRequest& prepared,
                                 const RequestLogContext& context) noexcept;
    void log_throughput(const ThroughputReport& report);
    void run_stats_reporter();
    void stop_stats_reporter();
    /// --trusted-prefix-scope: the gateway-assigned X-Surogate-Prefix-Scope (exactly one, 64 lowercase hex digits;
    /// HTTP 400 otherwise); empty when the switch is off, whatever the request carries.
    std::string prefix_cache_scope(const httplib::Request& http) const;
    /// --thinking-retention: give the request's assistant turns their stored reasoning back (before it is routed,
    /// so the routing key sees the prompt the replica will render). The tenant is the key the request presented.
    void restore_retained_thinking(const httplib::Request& http, GenerationRequest& request);
    /// Whether the model a chat body names renders its prompt from the body itself (Inkling-2): its conversation
    /// fields are then left to that renderer (RequestLimits::raw_chat) and the body travels with the request.
    [[nodiscard]] bool renders_raw_chat(const nlohmann::ordered_json& body) const;
    /// Whether the model a chat body names renders natively from the body (Qwen4, RequestLimits::native_chat): the
    /// body travels with the request and --thinking-retention does not apply (the renderer reads the body as sent).
    [[nodiscard]] bool renders_native_chat(const nlohmann::ordered_json& body) const;
    /// The service a body's `model` routes to (the primary, an extra model, or an adapter of either); null if none.
    [[nodiscard]] const GenerationService* service_for_body(const nlohmann::ordered_json& body) const;
    /// File the reasoning of a finished answer for the conversation's next request; nothing for a cancelled one.
    void retain_answer_thinking(const ThinkingRetentionState& retention, const GenerationOutcome& outcome);

    GenerationService* service_ = nullptr;
    /// The primary model's engines: the primary itself first, then its data-parallel replicas.
    std::vector<GenerationService*> replicas_;
    /// Each replica's KV capacity in pages (its MemorySummary at attach), for the router's KV share.
    std::vector<std::uint32_t> replica_kv_pages_;
    /// Spreads the primary's requests over `replicas_`; null with a single engine.
    std::unique_ptr<ReplicaRouter> router_;
    /// The routing reservation of the request this worker thread is handling; wake_gate() hands
    /// it to the preparation gate, which drops it once the replica has admitted the request.
    static thread_local std::shared_ptr<void> t_route_reservation;
    /// Adapters this server may serve; empty unless --enable-lora named some.
    ServeOptions options_;
    nlohmann::json openrouter_catalog_; // null when provider discovery is disabled
    AdmissionLimit admission_;
    AdmissionLimit thinking_admission_;
    AdmissionLimit image_admission_;
    std::string public_model_id_;
    /// Extra models by served id. Built at attach time, read-only afterwards.
    std::map<std::string, GenerationService*> extra_services_;
    /// The service a request routed to, bound per HTTP worker thread for the
    /// handler's duration; falls back to the primary.
    static thread_local GenerationService* t_routed_service;
    class ModelScheduler* scheduler_ = nullptr;
    /// Per-service startup geometry (weights, resolved KV capacity) for /kv_stats, so serving it
    /// never has to reach into a running engine. Written at attach, read-only afterwards.
    std::map<const GenerationService*, sinfer::MemorySummary> attached_memory_;
    int device_ = 0;
    [[nodiscard]] GenerationService& svc() const {
        return t_routed_service != nullptr ? *t_routed_service : *service_;
    }
    /// Routes `model`: an extra's id, the primary id, or a primary adapter
    /// (writes `lora_adapter`). Throws ApiException 404 otherwise. A request for the primary
    /// goes to one of its replicas: the one `X-data-parallel-rank` names, else the router's
    /// choice for a prompt with this routing `key` (conversation_routing_key).
    GenerationService& route_model(const std::string& model, std::string* lora_adapter,
                                   const httplib::Request* http = nullptr,
                                   const RoutingKey& key = {});
    /// One of the primary's replicas for a request (see route_model).
    GenerationService& route_primary(const httplib::Request* http, const RoutingKey& key);
    /// The service a management endpoint (?model=) addresses; primary default.
    GenerationService& routed_management_service(const httplib::Request& req);
    /// Every engine a management endpoint (?model=) addresses: all the primary's replicas for
    /// the primary, else the one extra.
    std::vector<GenerationService*> routed_management_services(const httplib::Request& req);
    /// Whether `service` is one of the primary's replicas (the primary included).
    [[nodiscard]] bool is_primary_replica(const GenerationService* service) const;
    JsonlRequestLog request_jsonl_;
    mutable std::mutex latency_mutex_;
    RequestLatency ttft_histogram_;
    RequestLatency queue_histogram_;
    /// The process-wide reasoning store (--thinking-retention), shared by every replica and model; null when off.
    std::unique_ptr<ThinkingRetentionStore> thinking_retention_;
    httplib::Server server_;
    /// Set by stop(); every in-flight request's cancellation predicate reads it.
    std::atomic<bool> stopping_{false};
    std::atomic<std::uint64_t> request_seq_{0};
    std::mutex stats_mutex_;
    std::condition_variable stats_cv_;
    std::thread stats_thread_;
    bool stats_stopping_ = false;
};

} // namespace sinfer::serve
