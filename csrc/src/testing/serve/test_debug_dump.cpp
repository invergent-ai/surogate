// The opt-in debug dumps' helpers (core/debug_dump.h): environment gating, the position list, the
// hidden-state record and file writers, the draft-id line, the capture check and the device read-back.
// The device part needs a GPU; without one the test checks the host part and exits 77 (skipped).

#include "core/debug_dump.h"

#include <cuda_runtime.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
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
    assert(dd::qsa_file_name(3, 2048, "keys") == "L3_p2048_keys.bin");
    const std::string path = (dir / dd::qsa_file_name(0, 0, "pos")).string();
    const std::vector<std::int32_t> first = {1, 2, 3};
    const std::vector<std::int32_t> second = {9};
    assert(dd::write_file(path, std::as_bytes(std::span(first))));
    assert(dd::write_file(path, std::as_bytes(std::span(second)))); // replaced, not appended
    const auto bytes = read_all(path);
    assert(bytes.size() == 4 && read_at<std::int32_t>(bytes, 0) == 9);
    assert(!dd::write_file((dir / "missing" / "x.bin").string(), {}));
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

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("sinfer_debug_dump_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    env_gating();
    position_list();
    hidden_records(dir);
    raw_files(dir);
    draft_lines();
    const bool gpu = device_part();
    std::filesystem::remove_all(dir);
    if (!gpu) {
        std::cout << "sinfer_debug_dump_test: host part PASS; no GPU, device part skipped\n";
        return 77;
    }
    std::cout << "sinfer_debug_dump_test: PASS\n";
    return 0;
}
