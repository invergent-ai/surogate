#pragma once

// Opt-in debug dumps: host-side helpers for the environment-gated dumps of the runtime
// (SUROGATE_SERVE_HIDDEN_DUMP, SUROGATE_SERVE_QSA_DUMP, SUROGATE_SERVE_DSPARK_DRAFT_DUMP). Every dump is
// off unless its variable is set; a call site reads its variable once into a function-local static, so a
// disabled dump costs one load and one branch. The dumps read device memory back with a stream
// synchronisation, so they are for measurement only, and they skip work while a stream is capturing a graph
// (run the engine with eager prefill / decode to see every forward). File writes are serialised by one
// process-wide mutex, and a dump that writes several files for one event holds it across them, so engines on
// several threads of one process can share a dump path. Engines in separate processes need separate paths.

#include "core/device.h"
#include "core/dtype.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::debug_dump {

/// The value of the environment variable `name` when it is set and not empty, else nullptr.
inline const char* env_value(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

/// The value of `text` as an int in [1, INT_MAX]; `fallback` when it is null, not a whole number, out of range or
/// not positive.
inline int parse_positive(const char* text, int fallback) {
    if (text == nullptr || *text == '\0') { return fallback; }
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 1 || value > INT_MAX) { return fallback; }
    return static_cast<int>(value);
}

/// One warning on stderr the first time a dump fails (`flag` is the call site's own): "<dump>: <problem> <path>;
/// further failures are silent".
inline void warn_once(std::atomic<bool>& flag, const char* dump, const std::string& path,
                      const char* problem = "cannot write") {
    if (!flag.exchange(true)) {
        std::fprintf(stderr, "%s: %s %s; further failures are silent\n", dump, problem, path.c_str());
    }
}

/// True while `stream` is capturing a CUDA graph: a dump has nothing to read back then.
inline bool stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

/// `count` values of type T read back from device memory on `stream` (synchronises the stream).
template <class T>
std::vector<T> read_device(const void* device, std::size_t count, cudaStream_t stream) {
    std::vector<T> host(count);
    if (count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return host;
}

/// `rows` rows of `row_bytes` bytes each, `pitch` bytes apart in device memory, read back packed (row r at
/// r * row_bytes) on `stream` (synchronises the stream). For a 2-D view sliced along dim 0 (the fastest dim):
/// each row's elements stay contiguous, the rows keep the full array's pitch.
inline std::vector<std::byte> read_device_rows(const void* device, std::size_t row_bytes, std::size_t rows,
                                               std::size_t pitch, cudaStream_t stream) {
    std::vector<std::byte> host(row_bytes * rows);
    if (!host.empty()) {
        CUDA_CHECK(cudaMemcpy2DAsync(host.data(), row_bytes, device, pitch, row_bytes, rows, cudaMemcpyDeviceToHost,
                                     stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return host;
}

/// The bytes of `t` read back packed (element order of its shape, fastest dim first) on `stream`: a contiguous
/// tensor, or a 2-D view sliced along dim 0 (contiguous elements, rows at least a row apart). std::nullopt for any
/// other layout (a permuted, broadcast or 3-D strided view).
inline std::optional<std::vector<std::byte>> read_tensor_packed(const Tensor& t, cudaStream_t stream) {
    if (t.data == nullptr) { return std::nullopt; }
    if (t.is_contiguous()) { return read_device<std::byte>(t.data, t.bytes(), stream); }
    const auto element  = static_cast<std::int64_t>(dtype_size(t.dtype));
    const std::int64_t row_bytes = static_cast<std::int64_t>(t.ne[0]) * element;
    if (t.ne[2] == 1 && t.ne[3] == 1 && t.nb[0] == element && t.ne[1] > 0 && t.nb[1] >= row_bytes) {
        return read_device_rows(t.data, static_cast<std::size_t>(row_bytes), static_cast<std::size_t>(t.ne[1]),
                                static_cast<std::size_t>(t.nb[1]), stream);
    }
    return std::nullopt;
}

/// A comma-separated list of non-negative integers ("0,2048, 4096"). Blanks around a value are allowed;
/// empty fields and fields that are not a whole number are skipped.
inline std::vector<std::int64_t> parse_positions(std::string_view text) {
    std::vector<std::int64_t> out;
    std::size_t start = 0;
    while (start <= text.size()) {
        std::size_t end = text.find(',', start);
        if (end == std::string_view::npos) { end = text.size(); }
        std::string_view field = text.substr(start, end - start);
        while (!field.empty() && (field.front() == ' ' || field.front() == '\t')) { field.remove_prefix(1); }
        while (!field.empty() && (field.back() == ' ' || field.back() == '\t')) { field.remove_suffix(1); }
        bool digits = !field.empty() && field.size() <= 18;
        std::int64_t value = 0;
        for (const char c : field) {
            if (c < '0' || c > '9') { digits = false; break; }
            value = value * 10 + (c - '0');
        }
        if (digits) { out.push_back(value); }
        start = end + 1;
    }
    return out;
}

/// The mutex every dump write holds: records of engines on different threads never interleave. Recursive, so a
/// dump that writes several files for one event can hold it across them.
inline std::recursive_mutex& file_mutex() {
    static std::recursive_mutex mutex;
    return mutex;
}

/// Appends `data` to `path` (creating it). False when the file cannot be written.
inline bool append_file(const std::string& path, std::span<const std::byte> data) {
    const std::lock_guard<std::recursive_mutex> lock(file_mutex());
    std::FILE* file = std::fopen(path.c_str(), "ab");
    if (file == nullptr) { return false; }
    const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), file) == data.size();
    return std::fclose(file) == 0 && ok;
}

/// Appends one line (a newline is added) to the text file `path`. False when the file cannot be written.
inline bool append_line(const std::string& path, const std::string& line) {
    const std::string text = line + "\n";
    return append_file(path, std::as_bytes(std::span(text.data(), text.size())));
}

/// SUROGATE_SERVE_HIDDEN_DUMP record: int32 {kHiddenRecordMagic, rows, columns, dtype}, then int32
/// ids[columns], then the column-major hidden states (column c = `rows` contiguous elements of `dtype`). `dtype` is
/// the engine's DType code (core/dtype.h: BF16 = 0, FP32 = 1, ...).
inline constexpr std::int32_t kHiddenRecordMagic = 0x48444D50;

/// Appends one hidden-state record to `path`. False when the file cannot be written.
inline bool append_hidden_record(const char* path, std::int32_t rows, std::int32_t columns, std::int32_t dtype,
                                 std::span<const std::int32_t> ids, std::span<const std::byte> hidden) {
    const std::lock_guard<std::recursive_mutex> lock(file_mutex());
    std::FILE* file = std::fopen(path, "ab");
    if (file == nullptr) { return false; }
    const std::int32_t header[4] = {kHiddenRecordMagic, rows, columns, dtype};
    bool ok = std::fwrite(header, sizeof(header), 1, file) == 1;
    ok = ok && (ids.empty() || std::fwrite(ids.data(), sizeof(std::int32_t), ids.size(), file) == ids.size());
    ok = ok && (hidden.empty() || std::fwrite(hidden.data(), 1, hidden.size(), file) == hidden.size());
    return std::fclose(file) == 0 && ok;
}

/// The SUROGATE_SERVE_QSA_DUMP file name of one full-attention layer (its ordinal among the model's full-attention
/// layers) and prompt chunk (its first position): L<ordinal>_p<first position>_<kind>.
inline std::string qsa_file_name(long ordinal, std::int64_t first_position, std::string_view kind) {
    return "L" + std::to_string(ordinal) + "_p" + std::to_string(first_position) + "_" + std::string(kind);
}

/// One SUROGATE_SERVE_DSPARK_DRAFT_DUMP line: "dspark-drafts: round=R b=B k=K ids=i0,i1,..." (B = the draft's
/// column in the proposal round).
inline std::string draft_line(std::uint64_t round, std::int32_t column, std::span<const std::int32_t> ids) {
    std::string line = "dspark-drafts: round=" + std::to_string(round) + " b=" + std::to_string(column) +
                       " k=" + std::to_string(ids.size()) + " ids=";
    for (std::size_t j = 0; j < ids.size(); ++j) {
        if (j > 0) { line += ','; }
        line += std::to_string(ids[j]);
    }
    return line;
}

} // namespace sinfer::debug_dump
