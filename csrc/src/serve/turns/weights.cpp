// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
#include "weights.h"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace sinfer::turns {
namespace {
using json = nlohmann::json;

at::ScalarType parse_dtype(const std::string& s, const std::string& name) {
    if (s == "BF16") return at::kBFloat16;
    if (s == "F16") return at::kHalf;
    if (s == "F32") return at::kFloat;
    if (s == "I64") return at::kLong;
    if (s == "I32") return at::kInt;
    throw std::runtime_error("checkpoint tensor " + name + " has unsupported dtype " + s);
}

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) out += (i ? "," : "") + std::to_string(shape[i]);
    return out + "]";
}

}  // namespace

Checkpoint::Checkpoint(const std::string& dir) {
    namespace fs = std::filesystem;
    if (fs::is_regular_file(dir)) {
        open_file(dir);
        return;
    }
    const fs::path index = fs::path(dir) / "model.safetensors.index.json";
    std::vector<std::string> shards;
    std::map<std::string, std::string> owner;  // tensor -> shard named by the index
    if (fs::is_regular_file(index)) {
        std::ifstream in(index);
        const json doc = json::parse(in);
        std::set<std::string> seen;
        for (const auto& [name, file] : doc.at("weight_map").items()) {
            const std::string f = file.get<std::string>();
            if (f.find('/') != std::string::npos || f == "..") {
                throw std::runtime_error("model.safetensors.index.json names a shard outside the model directory: " + f);
            }
            owner[name] = f;
            if (seen.insert(f).second) shards.push_back(f);
        }
    } else {
        shards.push_back("model.safetensors");
    }
    std::map<std::string, int> shard_index;
    for (const auto& s : shards) {
        shard_index[s] = int(files_.size());
        open_file((fs::path(dir) / s).string());
    }
    for (const auto& [name, f] : owner) {
        const auto it = entries_.find(name);
        if (it == entries_.end()) {
            throw std::runtime_error("model.safetensors.index.json lists " + name + ", which " + f + " lacks");
        }
        if (it->second.file != shard_index.at(f)) {
            throw std::runtime_error("model.safetensors.index.json puts " + name + " in " + f +
                                     ", but another shard holds it");
        }
    }
    if (!owner.empty() && owner.size() != entries_.size()) {
        throw std::runtime_error("the shards hold tensors that model.safetensors.index.json does not list");
    }
}

Checkpoint::~Checkpoint() {
    for (auto& f : files_) {
        if (f.base != nullptr && f.base != MAP_FAILED) ::munmap(f.base, f.size);
        if (f.fd >= 0) ::close(f.fd);
    }
}

void Checkpoint::open_file(const std::string& path) {
    File f;
    f.path = path;
    f.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f.fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    struct stat st {};
    if (::fstat(f.fd, &st) != 0) {
        ::close(f.fd);
        throw std::runtime_error("cannot stat " + path);
    }
    f.size = std::size_t(st.st_size);
    if (f.size < 8) {
        ::close(f.fd);
        throw std::runtime_error(path + " is not a safetensors file");
    }
    f.base = ::mmap(nullptr, f.size, PROT_READ, MAP_PRIVATE, f.fd, 0);
    if (f.base == MAP_FAILED) {
        ::close(f.fd);
        throw std::runtime_error("cannot map " + path + ": " + std::strerror(errno));
    }
    const int index = int(files_.size());
    files_.push_back(f);  // the destructor unmaps it from here on

    uint64_t header_bytes = 0;
    std::memcpy(&header_bytes, f.base, 8);  // little endian on every host we build for
    if (header_bytes > f.size - 8 || header_bytes > (100u << 20)) {
        throw std::runtime_error(path + ": safetensors header size out of range");
    }
    const char* text = static_cast<const char*>(f.base) + 8;
    const json header = json::parse(text, text + header_bytes);
    const std::size_t data_start = 8 + std::size_t(header_bytes);
    for (const auto& [name, v] : header.items()) {
        if (name == "__metadata__") continue;
        Entry e;
        e.file = index;
        e.dtype = parse_dtype(v.at("dtype").get<std::string>(), name);
        e.shape = v.at("shape").get<std::vector<int64_t>>();
        const auto off = v.at("data_offsets").get<std::vector<uint64_t>>();
        if (off.size() != 2 || off[0] > off[1] || off[1] > f.size - data_start) {
            throw std::runtime_error(path + ": bad data_offsets for " + name);
        }
        int64_t count = 1;
        for (int64_t d : e.shape) {
            if (d < 0) throw std::runtime_error(path + ": negative dimension in " + name);
            count *= d;
        }
        e.offset = data_start + std::size_t(off[0]);
        e.bytes = std::size_t(off[1] - off[0]);
        if (std::size_t(count) * c10::elementSize(e.dtype) != e.bytes) {
            throw std::runtime_error(path + ": " + name + " holds " + std::to_string(e.bytes) +
                                     " bytes for shape " + shape_text(e.shape));
        }
        if (!entries_.emplace(name, std::move(e)).second) {
            throw std::runtime_error("tensor " + name + " appears in two shards");
        }
    }
}

const Checkpoint::Entry& Checkpoint::entry(const std::string& name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end()) throw std::runtime_error("checkpoint has no tensor " + name);
    return it->second;
}

const std::byte* Checkpoint::data(const Entry& e) const {
    return static_cast<const std::byte*>(files_[e.file].base) + e.offset;
}

void Checkpoint::drop_cache(const Entry& e) const {
    // The tensor now lives on the device: let the kernel drop its page-cache copy.
    ::posix_fadvise(files_[e.file].fd, off_t(e.offset), off_t(e.bytes), POSIX_FADV_DONTNEED);
}

at::Tensor Checkpoint::load(const std::string& name, const std::vector<int64_t>& shape, at::ScalarType dtype,
                            const at::Device& device) const {
    const Entry& e = entry(name);
    if (e.shape != shape) {
        throw std::runtime_error("checkpoint tensor " + name + " has shape " + shape_text(e.shape) +
                                 ", expected " + shape_text(shape));
    }
    if (e.dtype != dtype && !(at::isFloatingType(e.dtype) && at::isFloatingType(dtype))) {
        throw std::runtime_error("checkpoint tensor " + name + " has dtype " + std::string(c10::toString(e.dtype)) +
                                 ", expected " + c10::toString(dtype));
    }
    const at::Tensor host = at::from_blob(const_cast<std::byte*>(data(e)), e.shape,
                                          at::TensorOptions().dtype(e.dtype));
    at::Tensor out = host.to(at::TensorOptions().device(device).dtype(dtype), /*non_blocking=*/false,
                             /*copy=*/true);
    drop_cache(e);
    loaded_bytes_ += std::size_t(out.numel()) * out.element_size();
    return out;
}

at::Tensor Checkpoint::tensor(const std::string& name, const at::Device& device) const {
    const Entry& e = entry(name);
    return load(name, e.shape, e.dtype, device);
}

at::Tensor Checkpoint::rows(const std::string& name, const std::vector<int64_t>& rows, int64_t width,
                            at::ScalarType dtype, const at::Device& device) const {
    const Entry& e = entry(name);
    if (e.shape.size() != 2 || e.shape[1] != width || e.dtype != dtype) {
        throw std::runtime_error("checkpoint tensor " + name + " has shape " + shape_text(e.shape) +
                                 ", expected [*," + std::to_string(width) + "] " + c10::toString(dtype));
    }
    at::Tensor out = at::empty({int64_t(rows.size()), width}, at::TensorOptions().dtype(dtype));
    const std::size_t row_bytes = std::size_t(width) * c10::elementSize(dtype);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] < 0 || rows[i] >= e.shape[0]) {
            throw std::runtime_error("row " + std::to_string(rows[i]) + " is outside " + name);
        }
        std::memcpy(static_cast<std::byte*>(out.data_ptr()) + i * row_bytes, data(e) + rows[i] * row_bytes,
                    row_bytes);
    }
    out = out.to(device);
    loaded_bytes_ += std::size_t(out.numel()) * out.element_size();
    return out;
}

}  // namespace sinfer::turns
