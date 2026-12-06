// Stop a live HTTP server during decode while the client remains connected, on every generation
// endpoint, streaming and not. Generation is cancelled promptly, and a connected client is told
// so with an error: the partial text is never answered as a finished reply (status 200 with a
// normal finish reason, a final chunk, [DONE], message_stop or response.completed). Then, on a
// running server, a client that disconnects mid-generation still cancels its request, and the
// server keeps answering normal requests normally.
#include "serve/http_server.h"

#include <cassert>
#include <functional>
#include <future>
#include <iostream>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <nlohmann/json.hpp>

using namespace sinfer;
using namespace sinfer::serve;
using namespace std::chrono_literals;
using Json = nlohmann::json;

static int unused_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    socklen_t size = sizeof(address);
    assert(getsockname(fd, reinterpret_cast<sockaddr*>(&address), &size) == 0);
    close(fd);
    return ntohs(address.sin_port);
}

template<class F> void eventually(F&& predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!predicate()) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(2ms);
    }
}

static Json generation_request(const std::string& path, bool stream, int max_tokens) {
    Json body{{"model", "target"}, {"stream", stream}, {"temperature", 0}};
    const std::string prompt = "Count the integers from one to ten thousand, one at a time.";
    if (path == "/v1/responses") {
        body["input"] = prompt;
        body["max_output_tokens"] = max_tokens;
    } else {
        body["ignore_eos"] = true;
        body["max_tokens"] = max_tokens;
        if (path == "/v1/completions") { body["prompt"] = prompt; }
        else { body["messages"] = Json::array({{{"role", "user"}, {"content", prompt}}}); }
    }
    return body;
}

static bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

struct Reply {
    int status = 0; // 0: no response (the client gave up or was refused)
    std::string body;
};

// Sends `body` on `connection` and collects the reply as it arrives. `keep_reading` returning
// false drops the connection, as a client that goes away does; so does `connection.stop()`.
static Reply post_and_collect(httplib::Client& connection, const std::string& path, const Json& body,
                              std::atomic<std::size_t>& received, const std::function<bool()>& keep_reading) {
    connection.set_read_timeout(20, 0);
    httplib::Request request;
    request.method = "POST";
    request.path = path;
    request.body = body.dump();
    request.set_header("Content-Type", "application/json");
    Reply reply;
    request.response_handler = [&](const httplib::Response& response) {
        reply.status = response.status;
        return true;
    };
    request.content_receiver = [&](const char* data, std::size_t size, std::uint64_t, std::uint64_t) {
        reply.body.append(data, size);
        received += size;
        return keep_reading();
    };
    (void)connection.send(request);
    return reply;
}

static const std::function<bool()> read_all = [] { return true; };

// What a client still connected at shutdown must see: an error, and nothing that ends the
// reply as a finished one.
static void check_shutdown_reply(const std::string& path, bool stream, const Reply& reply) {
    if (!stream) {
        assert(reply.status == 503);
        const Json body = Json::parse(reply.body);
        if (path == "/v1/messages") {
            assert(body.at("type") == "error");
            assert(body.at("error").at("type") == "api_error");
        } else {
            assert(body.at("error").at("code") == "service_unavailable");
        }
        assert(!body.contains("choices") && !body.contains("content") && !body.contains("output"));
        return;
    }
    assert(reply.status == 200); // the stream's headers went out before the shutdown
    if (path == "/v1/messages") {
        assert(contains(reply.body, "event: error"));
        assert(!contains(reply.body, "message_delta") && !contains(reply.body, "message_stop"));
    } else if (path == "/v1/responses") {
        assert(contains(reply.body, "response.failed") && contains(reply.body, "service_unavailable"));
        assert(!contains(reply.body, "response.completed") && !contains(reply.body, "response.cancelled"));
    } else {
        assert(contains(reply.body, "service_unavailable"));
        // Every chunk carries "finish_reason":null; only a final chunk carries a reason.
        assert(!contains(reply.body, "[DONE]") && !contains(reply.body, "\"finish_reason\":\""));
    }
}

int main() {
    const char* artifact = std::getenv("SUROGATE_SHUTDOWN_TEST_ARTIFACT");
    if (!artifact) { return 77; }
    ServeOptions options;
    options.artifact_path = artifact;
    options.model_id_override = "target";
    options.max_context = 8192;
    options.kv_capacity = KvCapacityPolicy::explicit_capacity(8192);
    options.max_concurrency = 1;
    options.use_cuda_graph = false;
    options.log_stats_interval_ms = 0;
    GenerationService service(options);
    for (const auto& [path, stream] : std::vector<std::pair<std::string, bool>>{
        {"/v1/chat/completions", true}, {"/v1/chat/completions", false},
        {"/v1/completions", true}, {"/v1/completions", false},
        {"/v1/messages", true}, {"/v1/messages", false},
        {"/v1/responses", true}, {"/v1/responses", false}}) {
        options.port = unused_port();
        HttpServer server(options);
        assert(server.bind());
        server.attach(service);
        auto listener = std::async(std::launch::async, [&] { return server.listen(); });
        eventually([&] { return server.is_running(); });
        std::atomic<std::size_t> received{0};
        auto client = std::async(std::launch::async, [&, path = path, stream = stream] {
            httplib::Client connection("127.0.0.1", options.port);
            return post_and_collect(connection, path, generation_request(path, stream, 4096), received, read_all);
        });
        eventually([&] {
            return service.runtime_stats().decode_ready_requests != 0 && (!stream || received != 0);
        });
        server.stop();
        assert(listener.wait_for(2s) == std::future_status::ready);
        assert(listener.get());
        const Reply reply = client.get();
        check_shutdown_reply(path, stream, reply);
        eventually([&] { return service.active_requests() == 0; });
        std::cout << path << " stream=" << stream << " cancelled promptly at shutdown; client got "
                  << reply.status << " with an error\n";
    }

    // A running server: a client that leaves mid-generation cancels its request (well before the
    // 7000 tokens it asked for), and a normal request still finishes normally.
    options.port = unused_port();
    HttpServer server(options);
    assert(server.bind());
    server.attach(service);
    auto listener = std::async(std::launch::async, [&] { return server.listen(); });
    eventually([&] { return server.is_running(); });
    const std::string chat = "/v1/chat/completions";
    for (const bool stream : {true, false}) {
        std::atomic<std::size_t> received{0};
        std::atomic<bool> leave{false};
        httplib::Client connection("127.0.0.1", options.port);
        auto client = std::async(std::launch::async, [&] {
            return post_and_collect(connection, chat, generation_request(chat, stream, 7000), received,
                                    [&] { return !leave.load(); });
        });
        eventually([&] {
            return service.runtime_stats().decode_ready_requests != 0 && (!stream || received != 0);
        });
        // Streaming: the client refuses the next chunk. Non-streaming: it closes its socket while the
        // reply is still decoding.
        leave = true;
        if (!stream) { connection.stop(); }
        const Reply reply = client.get();
        const auto left = std::chrono::steady_clock::now();
        if (!stream) { assert(reply.status == 0); }
        eventually([&] { return service.active_requests() == 0; });
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - left).count();
        assert(seconds < 5.0);
        assert(server.is_running());
        std::cout << chat << " stream=" << stream << " client left: request cancelled after " << seconds
                  << " s, server still serving\n";
    }
    for (const bool stream : {false, true}) {
        std::atomic<std::size_t> received{0};
        httplib::Client connection("127.0.0.1", options.port);
        const Reply reply = post_and_collect(connection, chat, generation_request(chat, stream, 8), received, read_all);
        assert(reply.status == 200);
        if (stream) {
            assert(contains(reply.body, "\"finish_reason\":\"length\"") && contains(reply.body, "[DONE]"));
        } else {
            assert(Json::parse(reply.body).at("choices").at(0).at("finish_reason") == "length");
        }
        std::cout << chat << " stream=" << stream << " normal request finished normally\n";
    }
    server.stop();
    assert(listener.get());
}
