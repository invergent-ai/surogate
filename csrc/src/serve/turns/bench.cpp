// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// surogate-turns-bench: N synthetic calls against a running turn-detection server. Each call
// streams a 16 kHz PCM16 file in 40 ms pieces at the pace of a live caller, starting at a random
// phase within the first 0.32 s, and asks for every chunk's message (probs=1). The latency of a
// chunk runs from just before sending the piece that completes it to receiving its message: the
// time from "chunk final" to "event sent", plus the loopback. The GPU busy share is NVML's utilization of the
// given GPU while every connected call streams, and the steps and their calls come from the
// server's /metrics.
//
// --soak MINUTES runs a churn soak instead: each of N calls starts at an age (chunks already in its
// context) drawn evenly from 0 .. --cap-chunks - 1, reaches it by sending that much audio at once,
// waits there until every call has its age, then streams live from a random point of a chunk; a
// call that reaches --cap-chunks closes and a new one opens in its place at age 0, so the ages stay
// spread evenly up to the cap while calls open and close. The latencies,
// GPU busy share and step counters cover the MINUTES that begin 0.7 s after every call has reached
// its starting age, once the calls are live; calls the server closes for lack of K/V memory (code 4429) are counted, and a new call
// replaces each.
//
// No PyTorch: plain sockets, a minimal WebSocket client (RFC 6455), NVML loaded at run time.

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr int kSampleRate = 16000;
constexpr int64_t kPiece = 640;  // 40 ms
int64_t chunk_final(int64_t k) { return 5120 * (k + 1) + 240; }

const char* usage =
    "surogate-turns-bench HOST:PORT --audio FILE [options]\n"
    "  --audio FILE          16 kHz mono PCM16 (little-endian, no header), looped as needed\n"
    "  --api-key-file PATH   the server's key\n"
    "  --calls N[,N...]      concurrent calls per run (default 8)\n"
    "  --seconds S           audio each call streams (default 20)\n"
    "  --gpu N               NVML index of the server's GPU (as nvidia-smi numbers it), for its busy share\n"
    "  --seed N              random phases and ages (default 1)\n"
    "  --soak MINUTES        churn soak: calls at ages spread evenly up to --cap-chunks, closed and\n"
    "                        reopened at the cap, measured for MINUTES once every call has its age\n"
    "  --cap-chunks N        a soak call's chunks before it closes (default 1990; run the server with\n"
    "                        --soft-reset-chunks above it, so that a call's context holds its age)\n"
    "Prints one JSON line per run: latency percentiles in ms (chunk final to message received), the\n"
    "GPU busy share, and the steps the server ran with their mean number of calls.\n";

/// A connected TCP socket.
class Socket {
public:
    Socket(const std::string& host, const std::string& port) {
        addrinfo hints{}, *found = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &found) != 0 || found == nullptr)
            throw std::runtime_error("cannot resolve " + host);
        for (addrinfo* a = found; a != nullptr; a = a->ai_next) {
            fd_ = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
            if (fd_ < 0) continue;
            if (::connect(fd_, a->ai_addr, a->ai_addrlen) == 0) break;
            ::close(fd_);
            fd_ = -1;
        }
        freeaddrinfo(found);
        if (fd_ < 0) throw std::runtime_error("cannot connect to " + host + ":" + port);
        const int one = 1;
        setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    }
    ~Socket() {
        if (fd_ >= 0) ::close(fd_);
    }
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    void write(const void* data, std::size_t size) {
        const char* p = static_cast<const char*>(data);
        while (size > 0) {
            const ssize_t n = ::send(fd_, p, size, MSG_NOSIGNAL);
            if (n <= 0) throw std::runtime_error("connection closed while sending");
            p += n;
            size -= std::size_t(n);
        }
    }
    void read(void* data, std::size_t size) {
        char* p = static_cast<char*>(data);
        while (size > 0) {
            const ssize_t n = ::recv(fd_, p, size, 0);
            if (n <= 0) throw std::runtime_error("connection closed");
            p += n;
            size -= std::size_t(n);
        }
    }
    /// The HTTP response head, up to the blank line.
    std::string read_head() {
        std::string head;
        char c = 0;
        while (head.size() < 65536) {
            read(&c, 1);
            head += c;
            if (head.size() >= 4 && head.compare(head.size() - 4, 4, "\r\n\r\n") == 0) return head;
        }
        throw std::runtime_error("response head too long");
    }
    /// Up to `size` bytes; 0 once the peer has closed.
    std::size_t read_some(void* data, std::size_t size) {
        const ssize_t n = ::recv(fd_, data, size, 0);
        return n > 0 ? std::size_t(n) : 0;
    }

private:
    int fd_ = -1;
};

std::string base64(const unsigned char* data, std::size_t size) {
    static const char* table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (std::size_t i = 0; i < size; i += 3) {
        const uint32_t n = (uint32_t(data[i]) << 16) | (i + 1 < size ? uint32_t(data[i + 1]) << 8 : 0) |
                           (i + 2 < size ? uint32_t(data[i + 2]) : 0);
        out += table[(n >> 18) & 63];
        out += table[(n >> 12) & 63];
        out += i + 1 < size ? table[(n >> 6) & 63] : '=';
        out += i + 2 < size ? table[n & 63] : '=';
    }
    return out;
}

/// A WebSocket client connection: masked frames out, whole messages in.
class WebSocket {
public:
    /// Opens `path`; nullopt-like failure: throws with the HTTP status line.
    WebSocket(const std::string& host, const std::string& port, const std::string& path, const std::string& key)
        : socket_(host, port), rng_(std::random_device{}()) {
        unsigned char nonce[16];
        for (auto& b : nonce) b = static_cast<unsigned char>(rng_());
        std::string request = "GET " + path + " HTTP/1.1\r\nHost: " + host + ":" + port +
                              "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: " +
                              base64(nonce, sizeof nonce) + "\r\nSec-WebSocket-Version: 13\r\n";
        if (!key.empty()) request += "Authorization: Bearer " + key + "\r\n";
        request += "\r\n";
        socket_.write(request.data(), request.size());
        const std::string head = socket_.read_head();
        if (head.compare(0, 12, "HTTP/1.1 101") != 0) throw std::runtime_error(head.substr(0, head.find('\r')));
    }
    void send(int opcode, const void* data, std::size_t size) {
        std::string frame;
        frame += char(0x80 | opcode);
        if (size < 126) {
            frame += char(0x80 | size);
        } else if (size < 65536) {
            frame += char(0x80 | 126);
            frame += char(size >> 8);
            frame += char(size & 0xff);
        } else {
            frame += char(0x80 | 127);
            for (int i = 7; i >= 0; --i) frame += char((uint64_t(size) >> (8 * i)) & 0xff);
        }
        unsigned char mask[4];
        {
            std::lock_guard lock(send_mutex_);
            for (auto& b : mask) b = static_cast<unsigned char>(rng_());
        }
        frame.append(reinterpret_cast<const char*>(mask), 4);
        const std::size_t at = frame.size();
        frame.append(static_cast<const char*>(data), size);
        for (std::size_t i = 0; i < size; ++i) frame[at + i] = char(frame[at + i] ^ mask[i % 4]);
        std::lock_guard lock(send_mutex_);
        socket_.write(frame.data(), frame.size());
    }
    /// The next text message; nullopt once the server closed (close_code() then gives its code).
    std::optional<std::string> receive_text() {
        for (;;) {
            unsigned char h[2];
            socket_.read(h, 2);
            const int opcode = h[0] & 0x0f;
            uint64_t size = h[1] & 0x7f;
            if (size == 126) {
                unsigned char e[2];
                socket_.read(e, 2);
                size = (uint64_t(e[0]) << 8) | e[1];
            } else if (size == 127) {
                unsigned char e[8];
                socket_.read(e, 8);
                size = 0;
                for (unsigned char b : e) size = (size << 8) | b;
            }
            std::string payload(size, '\0');
            if (size > 0) socket_.read(payload.data(), size);
            if (opcode == 0x8) {
                if (payload.size() >= 2) close_code_ = (int(uint8_t(payload[0])) << 8) | uint8_t(payload[1]);
                return std::nullopt;
            }
            if (opcode == 0x9) send(0xA, payload.data(), payload.size());
            if (opcode == 0x1) return payload;
        }
    }
    void close() {
        const unsigned char code[2] = {0x03, 0xe8};  // 1000
        send(0x8, code, 2);
    }
    int close_code() const { return close_code_; }

private:
    std::atomic<int> close_code_{0};
    Socket socket_;
    std::mutex send_mutex_;
    std::mt19937 rng_;
};

/// NVML's GPU utilization, sampled.
struct Nvml {
    void* device = nullptr;
    int (*utilization)(void*, unsigned int*) = nullptr;  // nvmlUtilization_t {gpu, memory}
    explicit Nvml(int index) {
        if (index < 0) return;
        void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) return;
        auto init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
        auto by_index = reinterpret_cast<int (*)(unsigned, void**)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
        utilization = reinterpret_cast<decltype(utilization)>(dlsym(lib, "nvmlDeviceGetUtilizationRates"));
        if (init == nullptr || by_index == nullptr || utilization == nullptr || init() != 0 ||
            by_index(unsigned(index), &device) != 0)
            device = nullptr;
    }
    std::optional<unsigned> busy() const {
        unsigned rates[2] = {0, 0};
        if (device == nullptr || utilization(device, rates) != 0) return std::nullopt;
        return rates[0];
    }
};

/// The server's step counters from /metrics: steps, calls in them, seconds in them.
std::map<std::string, double> step_counters(const std::string& host, const std::string& port, const std::string& key) {
    std::map<std::string, double> out;
    try {
        Socket s(host, port);
        std::string request = "GET /metrics HTTP/1.1\r\nHost: " + host + "\r\nConnection: close\r\n";
        if (!key.empty()) request += "Authorization: Bearer " + key + "\r\n";
        request += "\r\n";
        s.write(request.data(), request.size());
        std::string body;
        for (;;) {
            char buffer[4096];
            const std::size_t n = s.read_some(buffer, sizeof buffer);
            if (n == 0) break;
            body.append(buffer, n);
        }
        std::istringstream lines(body);
        std::string line;
        while (std::getline(lines, line)) {
            for (const char* name : {"surogate_turns_steps_total", "surogate_turns_step_calls_total",
                                     "surogate_turns_step_seconds_total", "surogate_turns_step_calls_max",
                                     "surogate_audio_seconds_total"}) {
                if (line.rfind(name, 0) == 0) out[name] = std::strtod(line.substr(line.rfind(' ') + 1).c_str(), nullptr);
            }
        }
    } catch (...) {
    }
    return out;
}

struct Run {
    std::vector<double> latency_ms;
    std::vector<std::string> errors;
    int refused = 0;
    std::mutex mutex;
    // Calls streaming now, and calls that failed or were refused: the GPU is sampled while every
    // call that connected streams.
    std::atomic<int> streaming{0}, failed{0};
};

void call(const std::string& host, const std::string& port, const std::string& key, const std::vector<int16_t>& pcm,
          double seconds, double phase, Run& run) {
    try {
        WebSocket ws(host, port, "/v1/audio/turns?probs=1", key);
        const auto ready = ws.receive_text();
        if (!ready || json::parse(*ready).value("type", "") != "ready") throw std::runtime_error("no ready message");
        std::this_thread::sleep_for(std::chrono::duration<double>(phase));
        std::mutex sent_mutex;
        std::map<int64_t, Clock::time_point> sent_at;
        std::vector<double> mine;
        std::thread reader([&] {
            try {
                while (auto text = ws.receive_text()) {
                    const json m = json::parse(*text);
                    if (m.value("type", "") != "chunk") continue;
                    const auto now = Clock::now();
                    std::lock_guard lock(sent_mutex);
                    const auto it = sent_at.find(m["chunk"].get<int64_t>());
                    if (it == sent_at.end()) continue;
                    mine.push_back(std::chrono::duration<double, std::milli>(now - it->second).count());
                    sent_at.erase(it);
                }
            } catch (...) {
            }
        });
        const int64_t total = int64_t(seconds * kSampleRate), length = int64_t(pcm.size());
        const auto start = Clock::now();
        int64_t fed = 0, k = 0;
        std::vector<int16_t> piece;
        struct Streaming {
            std::atomic<int>& count;
            explicit Streaming(std::atomic<int>& c) : count(c) { ++count; }
            ~Streaming() { --count; }
        };
        std::optional<Streaming> streaming(std::in_place, run.streaming);
        while (fed < total) {
            const int64_t n = std::min(kPiece, total - fed);
            piece.resize(std::size_t(n));
            for (int64_t i = 0; i < n; ++i) piece[std::size_t(i)] = pcm[std::size_t((fed + i) % length)];
            std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(
                                                      std::chrono::duration<double>(double(fed + n) / kSampleRate)));
            {
                // The chunks this piece completes start their clock before it is sent.
                const auto now = Clock::now();
                std::lock_guard lock(sent_mutex);
                while (chunk_final(k) <= fed + n) sent_at[k++] = now;
            }
            ws.send(0x2, piece.data(), piece.size() * 2);
            fed += n;
        }
        streaming.reset();
        std::this_thread::sleep_for(std::chrono::seconds(1));
        ws.close();
        reader.join();
        std::lock_guard lock(run.mutex);
        run.latency_ms.insert(run.latency_ms.end(), mine.begin(), mine.end());
    } catch (const std::exception& e) {
        ++run.failed;
        std::lock_guard lock(run.mutex);
        if (std::string(e.what()).find(" 429") != std::string::npos) ++run.refused;
        else run.errors.push_back(e.what());
    }
}

bool refused_at_capacity(const std::exception& e) { return std::string(e.what()).find(" 429") != std::string::npos; }

struct Soak {
    std::vector<double> latency_ms;
    std::vector<std::string> errors;
    std::mutex mutex;
    std::atomic<int> aged{0};  // calls that have reached their starting age
    int lanes = 0;             // the soak's calls: one that has its age waits for all of them
    std::atomic<int> closed_in_window{0}, closed_before{0}, refused{0}, opened{0};
    // In the window: the time between a call's last piece and its successor's first, summed over the
    // calls and the longest; the most a piece was sent after its time; the longest a send took (the
    // server not reading holds it); the longest from a call's close to the server's; the audio
    // samples sent; the chunks sent and never answered.
    std::atomic<int64_t> gap_us{0}, gap_max_us{0}, late_max_us{0}, send_max_us{0}, close_max_us{0};
    std::atomic<int64_t> samples_sent{0}, unanswered{0};
    // A replacement call's start, in the window, the longest: from its predecessor's last piece to its
    // connection attempt, the connection and upgrade, and from the upgrade to the server's ready.
    std::atomic<int64_t> reopen_max_us{0}, connect_max_us{0}, ready_max_us{0};
    std::atomic<bool> stop{false};
    std::atomic<int64_t> window_start{0}, window_end{0};  // steady clock ticks; 0: not yet
    bool in_window(Clock::time_point t) const {
        const int64_t at = t.time_since_epoch().count(), from = window_start, to = window_end;
        return from != 0 && at >= from && (to == 0 || at < to);
    }
};

/// One soak lane: a call at `first_age` chunks, then calls from age 0, each closed at `cap`.
void raise_to(std::atomic<int64_t>& most, int64_t value) {
    for (int64_t m = most; value > m && !most.compare_exchange_weak(m, value);) {
    }
}

void soak_lane(const std::string& host, const std::string& port, const std::string& key,
               const std::vector<int16_t>& pcm, int64_t cap, int64_t first_age, unsigned seed, Soak& soak) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int64_t> offset_of(0, int64_t(pcm.size()) - 1);
    int64_t age = first_age;
    bool first = true;
    std::optional<Clock::time_point> ended;  // the previous call's last piece
    const int64_t length = int64_t(pcm.size());
    while (!soak.stop) {
        std::unique_ptr<WebSocket> ws;
        try {
            const auto opening = Clock::now();
            ws = std::make_unique<WebSocket>(host, port, "/v1/audio/turns?probs=1", key);
            const auto connected = Clock::now();
            const auto ready = ws->receive_text();
            if (!ready || json::parse(*ready).value("type", "") != "ready") throw std::runtime_error("no ready message");
            if (ended && soak.in_window(opening)) {
                const auto us = [](Clock::duration d) {
                    return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
                };
                raise_to(soak.reopen_max_us, us(opening - *ended));
                raise_to(soak.connect_max_us, us(connected - opening));
                raise_to(soak.ready_max_us, us(Clock::now() - connected));
            }
        } catch (const std::exception& e) {
            // A replacement call can arrive before the server has seen its predecessor's close.
            if (refused_at_capacity(e)) ++soak.refused;
            else {
                std::lock_guard lock(soak.mutex);
                soak.errors.push_back(e.what());
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(refused_at_capacity(e) ? 50 : 1000));
            continue;
        }
        ++soak.opened;
        const int64_t offset = offset_of(rng);
        std::mutex sent_mutex;
        std::map<int64_t, Clock::time_point> sent_at;
        std::vector<double> mine;
        std::atomic<int64_t> answered{-1};
        std::atomic<bool> closed{false};
        std::thread reader([&] {
            try {
                while (auto text = ws->receive_text()) {
                    const json m = json::parse(*text);
                    if (m.value("type", "") != "chunk") continue;
                    const auto now = Clock::now();
                    const int64_t k = m["chunk"].get<int64_t>();
                    answered = k;
                    std::lock_guard lock(sent_mutex);
                    const auto it = sent_at.find(k);
                    if (it == sent_at.end()) continue;
                    if (soak.in_window(it->second))
                        mine.push_back(std::chrono::duration<double, std::milli>(now - it->second).count());
                    sent_at.erase(it);
                }
            } catch (...) {
            }
            closed = true;
        });
        const auto wait_for = [&](int64_t chunk, double seconds) {
            const auto until = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
            while (answered < chunk && !closed && !soak.stop && Clock::now() < until)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        };
        std::vector<int16_t> piece;
        const auto fill = [&](int64_t from, int64_t n) {
            piece.resize(std::size_t(n));
            for (int64_t i = 0; i < n; ++i) piece[std::size_t(i)] = pcm[std::size_t((offset + from + i) % length)];
        };
        int64_t fed = 0, k = age;
        try {
            // Its age: that many chunks' audio at once, and their messages.
            const int64_t aged_at = age > 0 ? chunk_final(age - 1) : 0;
            while (fed < aged_at && !closed && !soak.stop) {
                const int64_t n = std::min<int64_t>(64000, aged_at - fed);
                fill(fed, n);
                ws->send(0x2, piece.data(), piece.size() * 2);
                fed += n;
            }
            if (age > 0) wait_for(age - 1, 3600);
            if (first) {
                ++soak.aged;
                first = false;  // counted once, also if the call ends while it waits
                // Wait at the age until every call has its own (a ping every 10 s keeps the server's
                // 60 s read timeout away), so the ages are those drawn when the soak starts; a call
                // that went live at once would age while the others still took theirs, and the ages
                // would bunch. Then live from a random point of a chunk, so the calls' chunks stay
                // spread over the 0.32 s.
                auto pinged = Clock::now();
                while (soak.aged < soak.lanes && !closed && !soak.stop) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    if (Clock::now() - pinged > std::chrono::seconds(10)) {
                        const char none = 0;
                        ws->send(0x9, &none, 0);
                        pinged = Clock::now();
                    }
                }
                std::this_thread::sleep_for(std::chrono::duration<double>(std::uniform_real_distribution<double>(0.0, 0.32)(rng)));
            }
            first = false;
            // Then live, to the cap.
            const auto start = Clock::now() - std::chrono::duration_cast<Clock::duration>(
                                                  std::chrono::duration<double>(double(fed) / kSampleRate));
            while (k < cap && !closed && !soak.stop) {
                const int64_t n = kPiece;
                fill(fed, n);
                const auto due = start + std::chrono::duration_cast<Clock::duration>(
                                             std::chrono::duration<double>(double(fed + n) / kSampleRate));
                std::this_thread::sleep_until(due);
                const auto now = Clock::now();
                const bool in_window = soak.in_window(now);
                {
                    if (in_window) {
                        raise_to(soak.late_max_us, std::chrono::duration_cast<std::chrono::microseconds>(now - due).count());
                        if (ended) {
                            const int64_t gap = std::chrono::duration_cast<std::chrono::microseconds>(now - *ended).count();
                            soak.gap_us += gap;
                            raise_to(soak.gap_max_us, gap);
                        }
                        soak.samples_sent += n;
                    }
                    ended.reset();
                    std::lock_guard lock(sent_mutex);
                    while (k < cap && chunk_final(k) <= fed + n) sent_at[k++] = now;
                }
                ws->send(0x2, piece.data(), piece.size() * 2);
                if (in_window)
                    raise_to(soak.send_max_us,
                             std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - now).count());
                fed += n;
            }
            ended = Clock::now();
            wait_for(k - 1, 2);
            if (!closed) ws->close();
        } catch (const std::exception&) {
            // The server closed the call while it was sending: its code tells why.
            ended = Clock::now();
        }
        const auto closing = Clock::now();
        reader.join();
        if (soak.in_window(closing))
            raise_to(soak.close_max_us, std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - closing).count());
        {
            std::lock_guard lock(sent_mutex);
            for (const auto& [chunk, at] : sent_at) soak.unanswered += soak.in_window(at);
        }
        if (ws->close_code() == 4429) ++(soak.in_window(Clock::now()) ? soak.closed_in_window : soak.closed_before);
        else if (k < cap && !soak.stop && ws->close_code() != 1000) {
            std::lock_guard lock(soak.mutex);
            soak.errors.push_back("call closed with code " + std::to_string(ws->close_code()));
        }
        {
            std::lock_guard lock(soak.mutex);
            soak.latency_ms.insert(soak.latency_ms.end(), mine.begin(), mine.end());
        }
        if (first) ++soak.aged;
        first = false;
        age = 0;
    }
}

/// `x` to `places` decimals, so that the JSON line prints it as such.
double rounded(double x, int places) {
    const double scale = std::pow(10.0, places);
    return std::round(x * scale) / scale;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string target, audio, key_file;
        std::vector<int> calls = {8};
        double seconds = 20, soak_minutes = 0;
        int64_t cap = 1990;
        int gpu = -1;
        unsigned seed = 1;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() {
                if (++i >= argc) throw std::invalid_argument(arg + " needs a value");
                return std::string(argv[i]);
            };
            if (arg == "--help" || arg == "-h") {
                std::cout << usage;
                return 0;
            } else if (arg == "--audio") audio = value();
            else if (arg == "--api-key-file") key_file = value();
            else if (arg == "--seconds") seconds = std::stod(value());
            else if (arg == "--gpu") gpu = std::stoi(value());
            else if (arg == "--seed") seed = unsigned(std::stoul(value()));
            else if (arg == "--soak") soak_minutes = std::stod(value());
            else if (arg == "--cap-chunks") cap = std::stoll(value());
            else if (arg == "--calls") {
                calls.clear();
                std::stringstream list(value());
                for (std::string n; std::getline(list, n, ',');) calls.push_back(std::stoi(n));
            } else if (!arg.starts_with('-') && target.empty()) target = arg;
            else throw std::invalid_argument("unknown option: " + arg);
        }
        const auto colon = target.rfind(':');
        if (target.empty() || colon == std::string::npos || audio.empty()) throw std::invalid_argument(usage);
        for (int n : calls)
            if (n < 1 || n > 1024) throw std::invalid_argument("--calls takes counts in 1..1024");
        if (!(seconds > 0)) throw std::invalid_argument("--seconds must be positive");
        if (soak_minutes < 0) throw std::invalid_argument("--soak must be positive");
        if (cap < 2) throw std::invalid_argument("--cap-chunks must be at least 2");
        const std::string host = target.substr(0, colon), port = target.substr(colon + 1);
        std::string key;
        if (!key_file.empty()) {
            std::ifstream f(key_file);
            std::getline(f, key);
            while (!key.empty() && (key.back() == '\r' || key.back() == ' ')) key.pop_back();
        }
        std::ifstream f(audio, std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (bytes.size() < 2) throw std::invalid_argument("--audio: no samples in " + audio);
        std::vector<int16_t> pcm(bytes.size() / 2);
        std::memcpy(pcm.data(), bytes.data(), pcm.size() * 2);

        const Nvml nvml(gpu);
        std::mt19937 rng(seed);
        if (soak_minutes > 0) {
            std::uniform_int_distribution<int64_t> age_of(0, cap - 1);
            for (int n : calls) {
                Soak soak;
                soak.lanes = n;
                std::vector<std::thread> lanes;
                for (int c = 0; c < n; ++c) {
                    const int64_t age = age_of(rng);
                    const unsigned lane_seed = unsigned(rng());
                    lanes.emplace_back([&, age, lane_seed] { soak_lane(host, port, key, pcm, cap, age, lane_seed, soak); });
                }
                const auto ageing = Clock::now();
                // Every call reaches its age; a call refused at capacity keeps trying, so a server that
                // admits fewer calls than this would hold the soak here: it ends once no call has
                // reached its age for kStuckSeconds.
                constexpr int kStuckSeconds = 300;
                int aged_seen = 0;
                auto progress = ageing;
                while (soak.aged < n) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    if (soak.aged != aged_seen) {
                        aged_seen = soak.aged;
                        progress = Clock::now();
                    } else if (Clock::now() - progress > std::chrono::seconds(kStuckSeconds)) {
                        soak.stop = true;
                        for (auto& t : lanes) t.join();
                        throw std::runtime_error("soak: " + std::to_string(aged_seen) + " of " + std::to_string(n) +
                                                 " calls reached their age, none in the last " +
                                                 std::to_string(kStuckSeconds) + " s (" +
                                                 std::to_string(soak.refused.load()) +
                                                 " refused with 429): does the server admit " + std::to_string(n) +
                                                 " calls?");
                    }
                }
                const double ageing_s = std::chrono::duration<double>(Clock::now() - ageing).count();
                // The calls go live within 0.34 s of now and complete their first live chunk 0.32 s later.
                std::this_thread::sleep_for(std::chrono::milliseconds(700));
                const auto before = step_counters(host, port, key);
                soak.window_start = Clock::now().time_since_epoch().count();
                std::vector<unsigned> busy;
                const auto end = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                                    std::chrono::duration<double>(soak_minutes * 60));
                while (Clock::now() < end) {
                    if (auto b = nvml.busy()) busy.push_back(*b);
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
                soak.window_end = Clock::now().time_since_epoch().count();
                const auto after = step_counters(host, port, key);
                soak.stop = true;
                for (auto& t : lanes) t.join();
                std::sort(soak.latency_ms.begin(), soak.latency_ms.end());
                const auto q = [&](double p) {
                    if (soak.latency_ms.empty()) return std::nan("");
                    const std::size_t i = std::min(soak.latency_ms.size() - 1, std::size_t(double(soak.latency_ms.size()) * p));
                    return rounded(soak.latency_ms[i], 1);
                };
                const double call_hours = n * soak_minutes / 60;
                json line = {{"calls", n},
                             {"soak_minutes", soak_minutes},
                             {"cap_chunks", cap},
                             {"ageing_s", rounded(ageing_s, 1)},
                             {"chunks", soak.latency_ms.size()},
                             {"p50_ms", q(0.5)},
                             {"p95_ms", q(0.95)},
                             {"p99_ms", q(0.99)},
                             {"max_ms", soak.latency_ms.empty() ? std::nan("") : rounded(soak.latency_ms.back(), 1)},
                             {"closed_4429", soak.closed_in_window.load()},
                             {"closed_4429_per_call_hour", rounded(soak.closed_in_window / call_hours, 2)},
                             {"closed_4429_ageing", soak.closed_before.load()},
                             {"calls_opened", soak.opened.load()},
                             {"refused_429", soak.refused.load()},
                             {"errors", soak.errors.size()},
                             {"chunks_streamed_share",
                              rounded(double(soak.latency_ms.size()) / (n * soak_minutes * 60 / 0.32), 3)},
                             {"gap_s_per_call", rounded(soak.gap_us / 1e6 / n, 2)},
                             {"gap_s_max", rounded(soak.gap_max_us / 1e6, 2)},
                             {"late_max_ms", rounded(soak.late_max_us / 1e3, 1)},
                             {"send_ms_max", rounded(soak.send_max_us / 1e3, 1)},
                             {"close_s_max", rounded(soak.close_max_us / 1e6, 2)},
                             {"reopen_s_max", rounded(soak.reopen_max_us / 1e6, 2)},
                             {"connect_s_max", rounded(soak.connect_max_us / 1e6, 2)},
                             {"ready_s_max", rounded(soak.ready_max_us / 1e6, 2)},
                             {"unanswered", soak.unanswered.load()}};
                if (!busy.empty()) {
                    double sum = 0;
                    for (unsigned b : busy) sum += b;
                    line["gpu_busy_pct"] = rounded(sum / double(busy.size()), 1);
                }
                const auto delta = [&](const char* name) {
                    const auto a = after.find(name), b = before.find(name);
                    return a == after.end() || b == before.end() ? std::nan("") : a->second - b->second;
                };
                // The audio the calls sent in the window, and what the server received, as shares of
                // all the calls streaming the whole window.
                const double call_seconds =
                    n * std::chrono::duration<double>(Clock::duration(soak.window_end - soak.window_start)).count();
                line["audio_sent_share"] = rounded(double(soak.samples_sent) / kSampleRate / call_seconds, 3);
                if (const double received = delta("surogate_audio_seconds_total"); std::isfinite(received))
                    line["audio_received_share"] = rounded(received / call_seconds, 3);
                const double steps = delta("surogate_turns_steps_total");
                if (std::isfinite(steps) && steps > 0) {
                    line["steps"] = steps;
                    line["calls_per_step"] = rounded(delta("surogate_turns_step_calls_total") / steps, 2);
                    line["step_ms_mean"] = rounded(delta("surogate_turns_step_seconds_total") / steps * 1000, 1);
                }
                if (!soak.errors.empty()) line["first_error"] = soak.errors.front();
                std::cout << line.dump() << std::endl;
            }
            return 0;
        }
        std::uniform_real_distribution<double> phase(0.0, 0.32);
        for (int n : calls) {
            Run run;
            const auto before = step_counters(host, port, key);
            std::atomic<bool> sampling{true};
            std::vector<unsigned> busy;
            std::thread sampler([&] {
                while (sampling) {
                    const int streaming = run.streaming;
                    if (streaming > 0 && streaming == n - run.failed)
                        if (auto b = nvml.busy()) busy.push_back(*b);
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
            });
            std::vector<std::thread> threads;
            for (int c = 0; c < n; ++c) {
                const double p = phase(rng);
                threads.emplace_back([&, p] { call(host, port, key, pcm, seconds, p, run); });
            }
            for (auto& t : threads) t.join();
            sampling = false;
            sampler.join();
            const auto after = step_counters(host, port, key);
            std::sort(run.latency_ms.begin(), run.latency_ms.end());
            const auto q = [&](double p) {
                if (run.latency_ms.empty()) return std::nan("");
                const std::size_t i = std::min(run.latency_ms.size() - 1, std::size_t(double(run.latency_ms.size()) * p));
                return std::round(run.latency_ms[i] * 10) / 10;
            };
            json line = {{"calls", n},
                         {"seconds", seconds},
                         {"chunks", run.latency_ms.size()},
                         {"p50_ms", q(0.5)},
                         {"p90_ms", q(0.9)},
                         {"p99_ms", q(0.99)},
                         {"max_ms", run.latency_ms.empty() ? std::nan("") : std::round(run.latency_ms.back() * 10) / 10},
                         {"refused", run.refused},
                         {"errors", run.errors.size()}};
            if (!busy.empty()) {
                double sum = 0;
                for (unsigned b : busy) sum += b;
                line["gpu_busy_pct"] = std::round(sum / double(busy.size()) * 10) / 10;
            }
            const auto delta = [&](const char* name) {
                const auto a = after.find(name), b = before.find(name);
                return a == after.end() || b == before.end() ? std::nan("") : a->second - b->second;
            };
            const double steps = delta("surogate_turns_steps_total"), in_steps = delta("surogate_turns_step_calls_total");
            if (std::isfinite(steps) && steps > 0) {
                line["steps"] = steps;
                line["calls_per_step"] = std::round(in_steps / steps * 100) / 100;
                line["step_ms_mean"] = std::round(delta("surogate_turns_step_seconds_total") / steps * 1e4) / 10;
                if (after.count("surogate_turns_step_calls_max")) line["calls_per_step_max"] = after.at("surogate_turns_step_calls_max");
            }
            if (!run.errors.empty()) line["first_error"] = run.errors.front();
            std::cout << line.dump() << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "surogate-turns-bench: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
