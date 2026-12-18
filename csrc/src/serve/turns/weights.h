// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Read-only safetensors checkpoint: one file or shards listed by model.safetensors.index.json.
// Tensors are mapped, checked by name, shape and dtype, and copied to the target device on demand.
#pragma once
#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sinfer::turns {

class Checkpoint {
public:
    struct Entry {
        int file = 0;
        at::ScalarType dtype = at::kBFloat16;
        std::vector<int64_t> shape;
        std::size_t offset = 0;  // from the start of the file
        std::size_t bytes = 0;
    };

    /// Opens `path`/model.safetensors.index.json (shards), `path`/model.safetensors, or `path`
    /// itself when it is a .safetensors file.
    explicit Checkpoint(const std::string& path);
    ~Checkpoint();
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;

    bool has(const std::string& name) const { return entries_.count(name) != 0; }
    const Entry& entry(const std::string& name) const;
    const std::map<std::string, Entry>& entries() const { return entries_; }

    /// The tensor on `device` with dtype `dtype`. Throws if it is missing or its shape differs.
    /// A floating-point tensor stored in another float dtype is converted, as a load with
    /// `dtype=` does in the reference.
    at::Tensor load(const std::string& name, const std::vector<int64_t>& shape, at::ScalarType dtype,
                    const at::Device& device) const;
    /// Rows `rows` of the 2-D tensor `name` (for example a few embedding rows), on `device`.
    at::Tensor rows(const std::string& name, const std::vector<int64_t>& rows, int64_t width,
                    at::ScalarType dtype, const at::Device& device) const;
    /// The tensor as stored, on `device`.
    at::Tensor tensor(const std::string& name, const at::Device& device = at::kCPU) const;
    /// Total bytes of the tensors loaded so far.
    std::size_t loaded_bytes() const { return loaded_bytes_; }

private:
    struct File {
        std::string path;
        int fd = -1;
        void* base = nullptr;
        std::size_t size = 0;
    };
    std::vector<File> files_;
    std::map<std::string, Entry> entries_;
    mutable std::size_t loaded_bytes_ = 0;

    void open_file(const std::string& path);
    const std::byte* data(const Entry& e) const;
    void drop_cache(const Entry& e) const;
};

}  // namespace sinfer::turns
