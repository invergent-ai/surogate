// The opt-in debug dumps' helpers (core/debug_dump.h): environment gating, the position list and width parsers, the
// hidden-state record and file writers, the draft-id line, the capture check and the device read-backs (contiguous and
// strided, and the packed read of Tensor views). `--host-only` runs the host part alone (exit 0); without that flag the
// device part needs a GPU, and without one the test exits 77 (skipped).

#include "core/debug_dump.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace dd = sinfer::debug_dump;

namespace {

std::vector<std::byte> read_all(const std::string& path) {
    std::vector<std::byte> out;
    std::FILE* file = std::fopen(path.c_str(), "rb");
    assert(file != nullptr);
    std::byte buffer[4096];
    std::size_t n = 0;
    while ((n = std::fread(buffer, 1, sizeof(buffer), file)) > 0) { out.insert(out.end(), buffer, buffer + n); }
    std::fclose(file);
    return out;
}

template <class T>
T read_at(const std::vector<std::byte>& bytes, std::size_t offset) {
    T value{};
    assert(offset + sizeof(T) <= bytes.size());
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    return value;
}

void env_gating() {
    const char* name = "SUROGATE_TEST_DEBUG_DUMP_ENV";
    ::unsetenv(name);
    assert(dd::env_value(name) == nullptr);
    ::setenv(name, "", 1);
    assert(dd::env_value(name) == nullptr); // empty means off
    ::setenv(name, "/tmp/x", 1);
    assert(dd::env_value(name) != nullptr && std::string(dd::env_value(name)) == "/tmp/x");
    ::unsetenv(name);
}

void position_list() {
    using V = std::vector<std::int64_t>;
    assert(dd::parse_positions("") == V{});
    assert(dd::parse_positions("0") == V{0});
    assert((dd::parse_positions("0,2048, 4096") == V{0, 2048, 4096}));
    assert((dd::parse_positions(" 12 ,,7,") == V{12, 7}));
    assert((dd::parse_positions("5,x,-3,4a,9") == V{5, 9})); // not whole numbers: skipped
    assert(dd::parse_positive(nullptr, 2048) == 2048);
    assert(dd::parse_positive("", 2048) == 2048);
    assert(dd::parse_positive("512", 2048) == 512);
    assert(dd::parse_positive("0", 2048) == 2048);
    assert(dd::parse_positive("-4", 2048) == 2048);
    assert(dd::parse_positive("12x", 2048) == 2048);
    assert(dd::parse_positive("99999999999999999999", 2048) == 2048); // out of range
}

void hidden_records(const std::filesystem::path& dir) {
    const std::string path = (dir / "hidden.bin").string();
    const std::vector<std::int32_t> ids_a = {11, 12, 13};
    std::vector<std::uint16_t> hidden_a(4 * 3);
    for (std::size_t i = 0; i < hidden_a.size(); ++i) { hidden_a[i] = static_cast<std::uint16_t>(0x3f80 + i); }
    const std::vector<std::int32_t> ids_b = {21};
    const std::vector<std::uint16_t> hidden_b = {1, 2, 3, 4};
    assert(dd::append_hidden_record(path.c_str(), 4, 3, 7, ids_a, std::as_bytes(std::span(hidden_a))));
    assert(dd::append_hidden_record(path.c_str(), 4, 1, 7, ids_b, std::as_bytes(std::span(hidden_b))));
    const auto bytes = read_all(path);
    const std::size_t a_size = 16 + 3 * 4 + hidden_a.size() * 2;
    const std::size_t b_size = 16 + 1 * 4 + hidden_b.size() * 2;
    assert(bytes.size() == a_size + b_size); // appended, not replaced
    assert(read_at<std::int32_t>(bytes, 0) == dd::kHiddenRecordMagic);
    assert(read_at<std::int32_t>(bytes, 4) == 4 && read_at<std::int32_t>(bytes, 8) == 3);
    assert(read_at<std::int32_t>(bytes, 12) == 7);
    for (int c = 0; c < 3; ++c) { assert(read_at<std::int32_t>(bytes, 16 + 4 * c) == ids_a[c]); }
    for (std::size_t i = 0; i < hidden_a.size(); ++i) {
        assert(read_at<std::uint16_t>(bytes, 28 + 2 * i) == hidden_a[i]); // column-major, as given
    }
    assert(read_at<std::int32_t>(bytes, a_size) == dd::kHiddenRecordMagic);
    assert(read_at<std::int32_t>(bytes, a_size + 8) == 1);
    assert(read_at<std::int32_t>(bytes, a_size + 16) == 21);
    assert(read_at<std::uint16_t>(bytes, a_size + 20 + 6) == 4);
    assert(!dd::append_hidden_record((dir / "missing" / "h.bin").string().c_str(), 1, 1, 0, {}, {}));
}

void raw_files(const std::filesystem::path& dir) {
    assert(dd::qsa_file_name(3, 2048, "keys") == "L3_p2048_keys");
    const std::string path = (dir / (dd::qsa_file_name(0, 0, "pos") + ".bin")).string();
    const std::vector<std::int32_t> first = {1, 2, 3};
    const std::vector<std::int32_t> second = {9};
    assert(dd::append_file(path, std::as_bytes(std::span(first))));
    assert(dd::append_file(path, std::as_bytes(std::span(second)))); // appended: a repeated chunk keeps both
    const auto bytes = read_all(path);
    assert(bytes.size() == 16 && read_at<std::int32_t>(bytes, 0) == 1 && read_at<std::int32_t>(bytes, 12) == 9);
    const std::string meta = (dir / "meta.txt").string();
    assert(dd::append_line(meta, "tokens 4") && dd::append_line(meta, "tokens 8"));
    const auto text = read_all(meta);
    assert(std::string(reinterpret_cast<const char*>(text.data()), text.size()) == "tokens 4\ntokens 8\n");
    assert(!dd::append_file((dir / "missing" / "x.bin").string(), {}));
    std::atomic<bool> warned{false};
    dd::warn_once(warned, "test", "x");
    assert(warned.load());
    // A dump that writes several files for one event holds the (recursive) file mutex across them.
    {
        const std::lock_guard<std::recursive_mutex> segment(dd::file_mutex());
        assert(dd::append_file(path, std::as_bytes(std::span(second))) && dd::append_line(meta, "tokens 2"));
    }
    assert(read_all(path).size() == 20 && read_all(meta).size() == 27);
}

void draft_lines() {
    const std::vector<std::int32_t> ids = {5, 6, 70000};
    assert(dd::draft_line(12, 3, ids) == "dspark-drafts: round=12 b=3 k=3 ids=5,6,70000");
    assert(dd::draft_line(0, 0, {}) == "dspark-drafts: round=0 b=0 k=0 ids=");
}

bool device_part() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        (void)cudaGetLastError();
        return false;
    }
    cudaStream_t stream = nullptr;
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    std::vector<std::int32_t> values(1000);
    for (std::size_t i = 0; i < values.size(); ++i) { values[i] = static_cast<std::int32_t>(i * 7 - 3); }
    void* device = nullptr;
    assert(cudaMalloc(&device, values.size() * sizeof(std::int32_t)) == cudaSuccess);
    assert(cudaMemcpy(device, values.data(), values.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice) ==
           cudaSuccess);
    assert(dd::read_device<std::int32_t>(device, values.size(), stream) == values);
    const auto bytes = dd::read_device<std::byte>(device, 8, stream);
    assert(bytes.size() == 8 && read_at<std::int32_t>(bytes, 4) == values[1]);
    assert(dd::read_device<std::int32_t>(device, 0, stream).empty());
    // A strided view: 3 rows of 4 int32 values, 10 values apart (a column slice of a [10, 3] array at column 2).
    const auto rows = dd::read_device_rows(static_cast<const std::int32_t*>(device) + 2, 4 * sizeof(std::int32_t), 3,
                                           10 * sizeof(std::int32_t), stream);
    assert(rows.size() == 48);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            assert(read_at<std::int32_t>(rows, static_cast<std::size_t>(16 * r + 4 * c)) == values[10 * r + 2 + c]);
        }
    }

    // The packed read of a Tensor view, as the QSA dump takes it. A dim-0 slice of a [10, 3] array (one segment of
    // each of three rope axes): 3 rows of 4 values, 10 apart.
    const sinfer::Tensor array(device, sinfer::DType::I32, {10, 3});
    const auto strided = dd::read_tensor_packed(array.slice(0, 2, 4), stream);
    assert(strided.has_value() && *strided == rows);
    // A dim-1 slice is contiguous: one whole row.
    const auto row = dd::read_tensor_packed(array.slice(1, 1, 1), stream);
    assert(row.has_value() && row->size() == 40 && read_at<std::int32_t>(*row, 0) == values[10]);
    assert(dd::read_tensor_packed(array, stream)->size() == 120);
    // Other layouts are refused: a permuted view, a 3-D strided view, a null tensor.
    assert(!dd::read_tensor_packed(array.permute({1, 0, 2, 3}), stream).has_value());
    const sinfer::Tensor cube(device, sinfer::DType::I32, {10, 3, 2});
    assert(!dd::read_tensor_packed(cube.slice(0, 2, 4), stream).has_value());
    assert(!dd::read_tensor_packed(sinfer::Tensor{}, stream).has_value());

    // The capture check: off outside a capture, on inside one (the dumps then read nothing).
    assert(!dd::stream_capturing(stream));
    cudaGraph_t graph = nullptr;
    assert(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    const bool inside = dd::stream_capturing(stream);
    assert(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
    assert(inside);
    assert(!dd::stream_capturing(stream));
    if (graph != nullptr) { cudaGraphDestroy(graph); }
    cudaFree(device);
    cudaStreamDestroy(stream);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const bool host_only = argc > 1 && std::string(argv[1]) == "--host-only";
    const auto dir = std::filesystem::temp_directory_path() / ("sinfer_debug_dump_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    env_gating();
    position_list();
    hidden_records(dir);
    raw_files(dir);
    draft_lines();
    if (host_only) {
        std::filesystem::remove_all(dir);
        std::cout << "sinfer_debug_dump_test: host part PASS\n";
        return 0;
    }
    const bool gpu = device_part();
    std::filesystem::remove_all(dir);
    if (!gpu) {
        std::cout << "sinfer_debug_dump_test: host part PASS; no GPU, device part skipped\n";
        return 77;
    }
    std::cout << "sinfer_debug_dump_test: PASS\n";
    return 0;
}
