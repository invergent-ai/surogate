#pragma once

// Opt-in debug dumps: host-side helpers for the environment-gated dumps of the runtime
// (SUROGATE_SERVE_HIDDEN_DUMP, SUROGATE_SERVE_QSA_DUMP, SUROGATE_SERVE_DSPARK_DRAFT_DUMP). Every dump is
// off unless its variable is set; a call site reads its variable once into a function-local static, so a
// disabled dump costs one load and one branch. The dumps read device memory back with a stream
// synchronisation, so they are for measurement only, and they skip work while a stream is capturing a graph
// (run the engine with eager prefill / decode to see every forward).

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

/// Writes `data` to `path`, replacing the file. False when the file cannot be written.
inline bool write_file(const std::string& path, std::span<const std::byte> data) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) { return false; }
    const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), file) == data.size();
    return std::fclose(file) == 0 && ok;
}

/// SUROGATE_SERVE_HIDDEN_DUMP record: int32 {kHiddenRecordMagic, rows, columns, dtype}, then int32
/// ids[columns], then the column-major hidden states (column c = `rows` contiguous elements of `dtype`).
inline constexpr std::int32_t kHiddenRecordMagic = 0x48444D50;

/// Appends one hidden-state record to `path`. False when the file cannot be written.
inline bool append_hidden_record(const char* path, std::int32_t rows, std::int32_t columns, std::int32_t dtype,
                                 std::span<const std::int32_t> ids, std::span<const std::byte> hidden) {
    std::FILE* file = std::fopen(path, "ab");
    if (file == nullptr) { return false; }
    const std::int32_t header[4] = {kHiddenRecordMagic, rows, columns, dtype};
    bool ok = std::fwrite(header, sizeof(header), 1, file) == 1;
    ok = ok && (ids.empty() || std::fwrite(ids.data(), sizeof(std::int32_t), ids.size(), file) == ids.size());
    ok = ok && (hidden.empty() || std::fwrite(hidden.data(), 1, hidden.size(), file) == hidden.size());
    return std::fclose(file) == 0 && ok;
}

/// The SUROGATE_SERVE_QSA_DUMP file name of one layer and prompt chunk: L<layer>_p<first position>_<kind>.bin.
inline std::string qsa_file_name(long layer, std::int64_t first_position, std::string_view kind) {
    return "L" + std::to_string(layer) + "_p" + std::to_string(first_position) + "_" + std::string(kind) + ".bin";
}

/// One SUROGATE_SERVE_DSPARK_DRAFT_DUMP line: "dspark-drafts: round=R b=B k=K ids=i0,i1,...".
inline std::string draft_line(std::uint64_t round, std::int32_t lane, std::span<const std::int32_t> ids) {
    std::string line = "dspark-drafts: round=" + std::to_string(round) + " b=" + std::to_string(lane) +
                       " k=" + std::to_string(ids.size()) + " ids=";
    for (std::size_t j = 0; j < ids.size(); ++j) {
        if (j > 0) { line += ','; }
        line += std::to_string(ids[j]);
    }
    return line;
}

} // namespace sinfer::debug_dump
