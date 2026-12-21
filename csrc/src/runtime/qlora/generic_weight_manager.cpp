// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// GenericWeightManager: Architecture-agnostic quantized weight manager.

#include "runtime/qlora/generic_weight_manager.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <unordered_set>

#include <fmt/format.h>
#include <cuda_bf16.h>

#include "kernels/kernels.h"
#include "utilities/utils.h"
#include "serve/core/unified_memory.h"

namespace qlora {

namespace {

std::vector<long> tensor_shape(const Tensor& t) {
    return std::vector<long>(t.Sizes.begin(), t.Sizes.begin() + t.Rank);
}

bool tensor_is_on_host(const Tensor& t) {
    return !t.is_null() && t.Device < 0;
}

bool quantized_has_host_storage(const QuantizedTensor& qt) {
    return tensor_is_on_host(qt.data) || tensor_is_on_host(qt.scales) || tensor_is_on_host(qt.meta) ||
           tensor_is_on_host(qt.meta2);
}

struct DeviceQuantizedScratch {
    QuantizedTensor tensor;
    std::vector<void*> allocations;

    ~DeviceQuantizedScratch() noexcept {
        for (void* ptr : allocations) {
            if (ptr) {
                (void)cudaFree(ptr);
            }
        }
    }
};

Tensor allocate_device_like(const Tensor& src, int device_id, std::vector<void*>& allocations) {
    if (src.is_null()) {
        return Tensor{};
    }

    void* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, src.bytes()));
    allocations.push_back(ptr);
    return Tensor::from_pointer(static_cast<std::byte*>(ptr), device_id, src.DType, tensor_shape(src));
}

DeviceQuantizedScratch make_device_scratch_like(const QuantizedTensor& ref, int device_id) {
    DeviceQuantizedScratch scratch;
    scratch.tensor.M = ref.M;
    scratch.tensor.K = ref.K;
    scratch.tensor.format = ref.format;
    scratch.tensor.block_size = ref.block_size;
    scratch.tensor.double_quant = ref.double_quant;
    scratch.tensor.double_quant_group_size = ref.double_quant_group_size;
    scratch.tensor.global_scale = ref.global_scale;
    // Per-component global scales are device-resident and never offloaded: share them.
    scratch.tensor.component_scales = ref.component_scales;
    scratch.tensor.component_rows = ref.component_rows;

    scratch.tensor.data = allocate_device_like(ref.data, device_id, scratch.allocations);
    scratch.tensor.scales = allocate_device_like(ref.scales, device_id, scratch.allocations);
    scratch.tensor.meta = allocate_device_like(ref.meta, device_id, scratch.allocations);
    scratch.tensor.meta2 = allocate_device_like(ref.meta2, device_id, scratch.allocations);

    return scratch;
}

void copy_quantized_storage(QuantizedTensor& dst, const QuantizedTensor& src, cudaStream_t stream) {
    auto copy_one = [&](Tensor& out, const Tensor& in, const char* field) {
        if (out.is_null() || in.is_null()) {
            return;
        }
        if (out.bytes() != in.bytes()) {
            throw std::runtime_error(fmt::format("GenericWeightManager: quantized {} byte mismatch (dst={}, src={})",
                                                 field,
                                                 out.bytes(),
                                                 in.bytes()));
        }
        CUDA_CHECK(cudaMemcpyAsync(out.Data, in.Data, in.bytes(), cudaMemcpyDefault, stream));
    };

    copy_one(dst.data, src.data, "data");
    copy_one(dst.scales, src.scales, "scales");
    copy_one(dst.meta, src.meta, "meta");
    copy_one(dst.meta2, src.meta2, "meta2");

    CUDA_CHECK(cudaStreamSynchronize(stream));
    dst.global_scale = src.global_scale;
    dst.component_scales = src.component_scales;
    dst.component_rows = src.component_rows;
}

/// Dequantize a stored weight. FP8_PER_ROW is the second format of a mixed checkpoint (load-only, not the
/// quantizer's own), so it is decoded here: code x its row's scale.
void dequantize_stored(IQuantizer& quantizer,
                       const QuantizedTensor& qt,
                       Tensor& out,
                       const cudaDeviceProp& dp,
                       cudaStream_t stream) {
    if (qt.format == QuantFormat::FP8_PER_ROW) {
        dequantize_fp8_rowwise(out.get<nv_bfloat16>(),
                               qt.data.get<__nv_fp8_e4m3>(),
                               qt.scales.Data,
                               qt.scales.DType,
                               qt.M,
                               qt.K,
                               dp,
                               stream);
        return;
    }
    quantizer.dequantize(qt, out, stream);
}

}  // namespace

// =============================================================================
// DequantBufferPool
// =============================================================================

DequantBufferPool::DequantBufferPool(std::shared_ptr<TensorAllocator> allocator)
    : mAllocator(std::move(allocator)) {
}

Tensor DequantBufferPool::acquire(int M, int K, const std::vector<long>& shape) {
    const uint64_t key = shape_key(M, K);
    auto it = mPool.find(key);
    if (it != mPool.end() && !it->second.empty()) {
        Tensor buf = std::move(it->second.back());
        it->second.pop_back();
        // The requested shape (same element count; the pool is keyed by it, not by the layout).
        if (!shape.empty()) {
            buf = Tensor::from_pointer(buf.Data, buf.Device, buf.DType, shape);
        } else if (K > 0) {
            buf = Tensor::from_pointer(buf.Data, buf.Device, buf.DType,
                                       std::vector<long>{static_cast<long>(M), static_cast<long>(K)});
        } else {
            buf = Tensor::from_pointer(buf.Data, buf.Device, buf.DType, std::vector<long>{static_cast<long>(M)});
        }
        return buf;
    }

    // No pooled buffer available - allocate a new one
    std::vector<long> alloc_shape;
    if (!shape.empty()) {
        alloc_shape = shape;
    } else if (K > 0) {
        alloc_shape = {static_cast<long>(M), static_cast<long>(K)};
    } else {
        alloc_shape = {static_cast<long>(M)};
    }
    return mAllocator->allocate(ETensorDType::BF16, "dequant_pool_buf", EAllocationType::ON_DEVICE, alloc_shape);
}

void DequantBufferPool::release(int M, int K, Tensor buffer) {
    const uint64_t key = shape_key(M, K);
    mPool[key].push_back(std::move(buffer));
}

int DequantBufferPool::pooled_count() const {
    int count = 0;
    for (const auto& [key, vec] : mPool) {
        count += static_cast<int>(vec.size());
    }
    return count;
}

size_t DequantBufferPool::pooled_bytes() const {
    size_t total = 0;
    for (const auto& [key, vec] : mPool) {
        for (const auto& buf : vec) {
            if (!buf.is_null()) {
                total += buf.bytes();
            }
        }
    }
    return total;
}

// =============================================================================
// Construction / Destruction
// =============================================================================

GenericWeightManager::GenericWeightManager(const GenericWeightManagerConfig& config,
                                           std::unique_ptr<IQuantizer> quantizer,
                                           std::shared_ptr<TensorAllocator> allocator)
    : mConfig(config),
      mQuantizer(std::move(quantizer)),
      mAllocator(std::move(allocator)) {
    CUDA_CHECK(cudaGetDeviceProperties(&mDeviceProps, mConfig.device_id));

    if (mConfig.enable_offloading) {
        mOffloadManager = create_offload_manager(mConfig.offload_config, mAllocator);
    }

    // Create buffer pool when LRU eviction is enabled
    if (mConfig.max_dequant_cache_size > 0) {
        mBufferPool = std::make_unique<DequantBufferPool>(mAllocator);
    }
}

GenericWeightManager::~GenericWeightManager() {
    // In pooled mode, release any active buffers before destroying the pool
    if (mBufferPool) {
        for (auto& [name, entry] : mWeights) {
            if (entry.has_pool_buffer && !entry.dequant_buffer.is_null()) {
                mBufferPool->release(entry.M, entry.K, std::move(entry.dequant_buffer));
                entry.has_pool_buffer = false;
            }
        }
    }

    // Free the transpose temp buffer (allocated with raw cudaMalloc)
    if (!mTransposeTemp.is_null()) {
        cudaFree(mTransposeTemp.Data);
        mTransposeTemp = Tensor{};
    }

    // Release the self-managed arena (if any). Must run after the
    // allocator-tracked buffers above, since owned tensors hold pointers
    // into this arena and the allocator's own destruction would otherwise
    // attempt to free them.
    release_self_arena();
}

// =============================================================================
// Weight registration
// =============================================================================

void GenericWeightManager::register_weight(const std::string& name,
                                           int M,
                                           int K,
                                           int offload_group,
                                           const std::vector<long>& shape) {
    if (mWeights.count(name)) {
        throw std::runtime_error(fmt::format("GenericWeightManager: weight '{}' already registered", name));
    }

    ManagedWeight entry;
    entry.is_quantized_weight = true;
    entry.offload_group = offload_group;
    entry.M = M;
    entry.K = K;
    entry.dequant_shape = shape;

    // Determine allocation type based on offloading
    EAllocationType alloc_type = EAllocationType::ON_DEVICE;
    if (offload_group >= 0 && mConfig.enable_offloading && mConfig.offload_config.max_resident_groups > 0) {
        // This weight will be offloaded: allocate quantized storage on pinned host
        alloc_type = mConfig.offload_config.use_pinned_memory ? EAllocationType::PINNED : EAllocationType::ON_HOST;
    }

    // Allocate quantized storage via IQuantizer (uses flat M*K element count)
    mQuantizer->allocate_storage(M, K, entry.quantized, *mAllocator, alloc_type, name);

    // For 3D expert weights with BnB double quantization, the group-level
    // meta/meta2 allocation may be too small. allocate_storage computes
    // groups = ceil(total_blocks / group_size), but per-expert slicing needs
    // E * ceil(blocks_per_expert / group_size). These differ when
    // blocks_per_expert is not divisible by group_size.
    if (shape.size() == 3 && entry.quantized.double_quant && !entry.quantized.meta.is_null()) {
        const int E = static_cast<int>(shape[0]);
        const int per_expert_M_val = static_cast<int>(shape[1]);
        const long per_expert_elems = static_cast<long>(per_expert_M_val) * K;
        const long blocks_per_expert = (per_expert_elems + entry.quantized.block_size - 1) / entry.quantized.block_size;
        const long groups_per_expert =
            (blocks_per_expert + entry.quantized.double_quant_group_size - 1) / entry.quantized.double_quant_group_size;
        const long required_groups = static_cast<long>(E) * groups_per_expert;

        if (required_groups > entry.quantized.meta.nelem()) {
            // Reallocate with expert-aligned group count. The original
            // (slightly too small) allocation is wasted but harmless since
            // TensorAllocator is a bump allocator with no deallocation.
            entry.quantized.meta = mAllocator->allocate(ETensorDType::FP32,
                                                        fmt::format("{}.absmax_scale", name).c_str(),
                                                        alloc_type,
                                                        {required_groups});
            entry.quantized.meta2 = mAllocator->allocate(ETensorDType::FP32,
                                                         fmt::format("{}.absmax_offset", name).c_str(),
                                                         alloc_type,
                                                         {required_groups});
        }
    }

    // Allocate dequant buffer: pre-allocate in unlimited mode, defer in pooled mode.
    // Use the full shape if provided (e.g., [E, M, K] for 3D expert weights).
    if (!is_pooled()) {
        std::vector<long> dequant_shape;
        if (!shape.empty()) {
            dequant_shape = shape;
        } else {
            dequant_shape = {static_cast<long>(M), static_cast<long>(K)};
        }
        entry.dequant_buffer = mAllocator->allocate(ETensorDType::BF16,
                                                    fmt::format("{}.dequant", name).c_str(),
                                                    EAllocationType::ON_DEVICE,
                                                    dequant_shape);
    }
    // In pooled mode, dequant_buffer starts as null and is acquired on first access

    // Insert into the map FIRST, then register with the offload manager.
    // register_tensor() stores a raw QuantizedTensor* — it must point to the
    // map-resident copy, not the local `entry` which is destroyed after move.
    auto [it, inserted] = mWeights.emplace(name, std::move(entry));

    if (offload_group >= 0 && mOffloadManager) {
        mOffloadManager->register_tensor(&it->second.quantized, offload_group, name);
    }
}

void GenericWeightManager::register_full_precision(const std::string& name, Tensor tensor) {
    if (mWeights.count(name)) {
        throw std::runtime_error(fmt::format("GenericWeightManager: weight '{}' already registered", name));
    }

    ManagedWeight entry;
    entry.is_quantized_weight = false;
    entry.full_precision = tensor;

    mWeights.emplace(name, std::move(entry));
}

void GenericWeightManager::store_prequantized(const std::string& name,
                                              QuantizedTensor&& qt,
                                              int offload_group,
                                              const std::vector<long>& shape,
                                              const std::string& transform_fn,
                                              int fuse_swap_at) {
    if (mWeights.count(name)) {
        throw std::runtime_error(fmt::format("GenericWeightManager: weight '{}' already registered", name));
    }

    ManagedWeight entry;
    entry.is_quantized_weight = true;
    entry.offload_group = offload_group;
    entry.M = qt.M;
    entry.K = qt.K;
    entry.dequant_shape = shape;
    entry.fuse_swap_at = fuse_swap_at;

    // Handle Transform("transpose"): the packed data is in HF (untransposed) order.
    // After dequantization, we need a per-expert 2D transpose to match the DSL layout.
    if (transform_fn == "transpose" && shape.size() >= 3) {
        entry.needs_transpose = true;
        entry.num_experts_for_transpose = static_cast<int>(shape[0]);
        // DSL shape is [E, dim1, dim2]. HF stores [E, dim2, dim1] (inner dims swapped).
        // hf_inner_rows = dim2, hf_inner_cols = dim1 (HF order before transpose).
        entry.hf_inner_rows = static_cast<int>(shape[2]);
        entry.hf_inner_cols = static_cast<int>(shape[1]);
    } else if (transform_fn == "transpose" && shape.size() == 2) {
        entry.needs_transpose = true;
        entry.num_experts_for_transpose = 1;
        entry.hf_inner_rows = static_cast<int>(shape[1]);
        entry.hf_inner_cols = static_cast<int>(shape[0]);
    }

    // Move the pre-populated QuantizedTensor in
    entry.quantized = std::move(qt);

    // Allocate dequant buffer: pre-allocate in unlimited mode, defer in pooled mode.
    if (!is_pooled()) {
        std::vector<long> dequant_shape;
        if (!shape.empty()) {
            dequant_shape = shape;
        } else {
            dequant_shape = {static_cast<long>(entry.M), static_cast<long>(entry.K)};
        }
        entry.dequant_buffer = mAllocator->allocate(ETensorDType::BF16,
                                                    fmt::format("{}.dequant", name).c_str(),
                                                    EAllocationType::ON_DEVICE,
                                                    dequant_shape);
    }

    // Insert into the map FIRST, then register with offload manager.
    auto [it, inserted] = mWeights.emplace(name, std::move(entry));

    if (offload_group >= 0 && mOffloadManager) {
        mOffloadManager->register_tensor(&it->second.quantized, offload_group, name);
    }
}

void GenericWeightManager::quantize_and_store(const std::string& name, const Tensor& bf16, cudaStream_t stream) {
    auto it = mWeights.find(name);
    if (it == mWeights.end()) {
        throw std::runtime_error(fmt::format("GenericWeightManager: weight '{}' not registered", name));
    }

    auto& entry = it->second;
    if (!entry.is_quantized_weight) {
        throw std::runtime_error(fmt::format("GenericWeightManager: weight '{}' is full-precision, "
                                             "cannot quantize",
                                             name));
    }

    // Quantizers write their outputs from CUDA kernels and require device-backed
    // destination buffers. When offloading is enabled, quantized storage can be
    // host-backed; in that case stage quantization through temporary device
    // buffers and copy the packed result back.
    if (quantized_has_host_storage(entry.quantized)) {
        auto scratch = make_device_scratch_like(entry.quantized, mConfig.device_id);
        mQuantizer->quantize(bf16, scratch.tensor, stream);
        copy_quantized_storage(entry.quantized, scratch.tensor, stream);
    } else {
        mQuantizer->quantize(bf16, entry.quantized, stream);
    }

    // Invalidate dequant cache for this weight
    entry.dequant_valid = false;
}

void GenericWeightManager::quantize_expert_slice(const std::string& name,
                                                 int expert_idx,
                                                 int per_expert_M,
                                                 const Tensor& bf16,
                                                 cudaStream_t stream) {
    auto it = mWeights.find(name);
    if (it == mWeights.end()) {
        throw std::runtime_error(fmt::format("GenericWeightManager: weight '{}' not registered", name));
    }

    auto& entry = it->second;
    if (!entry.is_quantized_weight) {
        throw std::runtime_error(fmt::format("GenericWeightManager: weight '{}' is full-precision, "
                                             "cannot quantize",
                                             name));
    }

    auto& full = entry.quantized;
    const int K = full.K;
    const int num_experts = full.M / per_expert_M;
    const long per_expert_elems = static_cast<long>(per_expert_M) * K;

    // FP4: each expert is quantized with its own global scale, which is kept per component
    // (one per expert). It used to land in the temporary view below and be lost, so every expert
    // then dequantized with the stacked tensor's default scale of 1.0.
    const bool per_expert_global = full.format == QuantFormat::FP4_BLOCK_2D;
    if (per_expert_global && (full.component_scales.is_null() || full.component_rows != per_expert_M)) {
        full.component_scales = mAllocator->allocate(ETensorDType::FP32,
                                                     (name + ".component_scales").c_str(),
                                                     EAllocationType::ON_DEVICE,
                                                     {static_cast<long>(num_experts)});
        full.component_rows = per_expert_M;
        const std::vector<float> ones(static_cast<std::size_t>(num_experts), 1.0f);
        CUDA_CHECK(cudaMemcpyAsync(full.component_scales.Data,
                                   ones.data(),
                                   ones.size() * sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Verify expert boundaries align with block boundaries.
    // For 1D block formats (BnB NF4): total elements per expert must be block-aligned.
    // For 2D block formats (FP8): expert rows must align with block rows, since scales
    // are stored as a 2D grid (ceil(M/bs) x ceil(K/bs)).
    if (full.format == QuantFormat::FP8_PER_BLOCK) {
        if (per_expert_M % full.block_size != 0) {
            throw std::runtime_error(fmt::format("GenericWeightManager: per_expert_M ({}) not divisible by "
                                                 "block_size ({}) for FP8 2D-block weight '{}'",
                                                 per_expert_M,
                                                 full.block_size,
                                                 name));
        }
    } else if (per_expert_elems % full.block_size != 0) {
        throw std::runtime_error(fmt::format("GenericWeightManager: expert elements ({}) not divisible by "
                                             "block_size ({}) for '{}'",
                                             per_expert_elems,
                                             full.block_size,
                                             name));
    }

    // Build a QuantizedTensor view pointing to this expert's slice
    QuantizedTensor view;
    view.M = per_expert_M;
    view.K = K;
    view.format = full.format;
    view.block_size = full.block_size;
    view.double_quant = full.double_quant;
    view.double_quant_group_size = full.double_quant_group_size;
    view.global_scale = full.global_scale;

    // Data slice (byte offset computed from total data size / num_experts)
    const size_t data_bytes_per_expert = full.data.bytes() / num_experts;
    const long data_elems_per_expert = full.data.nelem() / num_experts;
    view.data = Tensor::from_pointer(static_cast<std::byte*>(full.data.Data) + expert_idx * data_bytes_per_expert,
                                     full.data.Device,
                                     full.data.DType,
                                     std::vector<long>{data_elems_per_expert});

    // Scales slice: for BnB double-quant these are INT8 absmax (one per block),
    // for non-double-quant these are FP32 absmax. Either way, blocks divide
    // evenly by num_experts (verified by the alignment check above).
    const long blocks_per_expert = (per_expert_elems + full.block_size - 1) / full.block_size;
    const long scales_per_expert = full.scales.nelem() / num_experts;
    const size_t scales_bytes_per_expert = full.scales.bytes() / num_experts;
    view.scales = Tensor::from_pointer(static_cast<std::byte*>(full.scales.Data) + expert_idx * scales_bytes_per_expert,
                                       full.scales.Device,
                                       full.scales.DType,
                                       std::vector<long>{scales_per_expert});

    // For double-quant meta/meta2 (group-level scale/offset), compute per-expert
    // group count from per-expert block count. We cannot simply divide the total
    // group count by num_experts because ceil(total_blocks / group_size) may be
    // less than num_experts * ceil(blocks_per_expert / group_size).
    const long groups_per_expert =
        full.double_quant ? (blocks_per_expert + full.double_quant_group_size - 1) / full.double_quant_group_size : 0;

    // Meta slice (if present, for double quantization)
    if (!full.meta.is_null()) {
        const size_t meta_elem_bytes = full.meta.bytes() / full.meta.nelem();
        view.meta = Tensor::from_pointer(static_cast<std::byte*>(full.meta.Data) +
                                             expert_idx * groups_per_expert * meta_elem_bytes,
                                         full.meta.Device,
                                         full.meta.DType,
                                         std::vector<long>{groups_per_expert});
    }

    // Meta2 slice (if present, for double quantization)
    if (!full.meta2.is_null()) {
        const size_t meta2_elem_bytes = full.meta2.bytes() / full.meta2.nelem();
        view.meta2 = Tensor::from_pointer(static_cast<std::byte*>(full.meta2.Data) +
                                              expert_idx * groups_per_expert * meta2_elem_bytes,
                                          full.meta2.Device,
                                          full.meta2.DType,
                                          std::vector<long>{groups_per_expert});
    }

    // Quantize the single expert into the sub-view.
    if (quantized_has_host_storage(view)) {
        auto scratch = make_device_scratch_like(view, mConfig.device_id);
        mQuantizer->quantize(bf16, scratch.tensor, stream);
        copy_quantized_storage(view, scratch.tensor, stream);
    } else {
        mQuantizer->quantize(bf16, view, stream);
    }
    if (per_expert_global) {
        CUDA_CHECK(cudaMemcpyAsync(full.component_scales.get<float>() + expert_idx,
                                   &view.global_scale,
                                   sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    entry.dequant_valid = false;
}

// =============================================================================
// Weight access
// =============================================================================

Tensor& GenericWeightManager::get(const std::string& name, cudaStream_t stream) {
    auto it = mWeights.find(name);
    if (it == mWeights.end()) {
        throw std::runtime_error(fmt::format("GenericWeightManager: weight '{}' not found", name));
    }

    auto& entry = it->second;

    // Full-precision weights: return directly
    if (!entry.is_quantized_weight) {
        return entry.full_precision;
    }

    // Quantized weights: ensure dequantized
    ensure_dequantized(entry, name, stream);
    return entry.dequant_buffer;
}

const QuantizedTensor* GenericWeightManager::get_quantized(const std::string& name) const {
    auto it = mWeights.find(name);
    if (it == mWeights.end()) {
        return nullptr;
    }
    if (!it->second.is_quantized_weight) {
        return nullptr;
    }
    return &it->second.quantized;
}

const QuantizedTensor* GenericWeightManager::ensure_quantized_resident(const std::string& name, cudaStream_t stream) {
    auto it = mWeights.find(name);
    if (it == mWeights.end()) {
        return nullptr;
    }
    auto& entry = it->second;
    if (!entry.is_quantized_weight) {
        return nullptr;
    }
    if (entry.offload_group >= 0 && mOffloadManager) {
        mOffloadManager->load_group(entry.offload_group, stream);
    }
    return &entry.quantized;
}

bool GenericWeightManager::has_weight(const std::string& name) const {
    return mWeights.count(name) > 0;
}

std::vector<std::string> GenericWeightManager::weight_names() const {
    std::vector<std::string> names;
    names.reserve(mWeights.size());
    for (const auto& [name, _] : mWeights) {
        names.push_back(name);
    }
    return names;
}

int GenericWeightManager::get_offload_group(const std::string& name) const {
    auto it = mWeights.find(name);
    if (it == mWeights.end()) {
        return -1;
    }
    return it->second.offload_group;
}

// =============================================================================
// Offloading
// =============================================================================

void GenericWeightManager::prefetch_group(int group_id, cudaStream_t stream) {
    if (mOffloadManager) {
        mOffloadManager->prefetch_group(group_id, stream);
    }
}

// =============================================================================
// Step management
// =============================================================================

void GenericWeightManager::new_step() {
    // When weights are frozen (QLoRA base weights), skip cache invalidation.
    // Dequantized BF16 buffers remain valid since the quantized data never
    // changes. This avoids redundant FP4/FP8→BF16 dequantization every step,
    // which is the dominant overhead on multi-GPU QLoRA setups.
    // Note: pool eviction still sets dequant_valid=false on evicted entries.
    if (!mFrozenWeights) {
        mCurrentStep++;
        for (auto& [name, entry] : mWeights) {
            entry.dequant_valid = false;
        }
    }

    // Always advance offload manager (for LRU / prefetch tracking)
    if (mOffloadManager) {
        mOffloadManager->new_step();
    }
}

void GenericWeightManager::set_frozen(bool frozen) {
    mFrozenWeights = frozen;
    if (mOffloadManager) {
        mOffloadManager->set_immutable(frozen);
    }
}

// =============================================================================
// Statistics
// =============================================================================

size_t GenericWeightManager::quantized_bytes() const {
    size_t total = 0;
    for (const auto& [name, entry] : mWeights) {
        if (entry.is_quantized_weight) {
            total += entry.quantized.packed_bytes();
            if (!entry.quantized.scales.is_null()) {
                total += entry.quantized.scales.bytes();
            }
            if (!entry.quantized.meta.is_null()) {
                total += entry.quantized.meta.bytes();
            }
            if (!entry.quantized.meta2.is_null()) {
                total += entry.quantized.meta2.bytes();
            }
        }
    }
    return total;
}

size_t GenericWeightManager::dequant_buffer_bytes() const {
    size_t total = 0;
    for (const auto& [name, entry] : mWeights) {
        if (entry.is_quantized_weight && !entry.dequant_buffer.is_null()) {
            total += entry.dequant_buffer.bytes();
        }
    }
    return total;
}

size_t GenericWeightManager::full_precision_bytes() const {
    size_t total = 0;
    for (const auto& [name, entry] : mWeights) {
        if (!entry.is_quantized_weight && !entry.full_precision.is_null()) {
            total += entry.full_precision.bytes();
        }
    }
    return total;
}

int GenericWeightManager::num_weights() const {
    return static_cast<int>(mWeights.size());
}

int GenericWeightManager::num_quantized() const {
    int count = 0;
    for (const auto& [name, entry] : mWeights) {
        if (entry.is_quantized_weight) count++;
    }
    return count;
}

int GenericWeightManager::num_full_precision() const {
    int count = 0;
    for (const auto& [name, entry] : mWeights) {
        if (!entry.is_quantized_weight) count++;
    }
    return count;
}

int GenericWeightManager::num_active_dequant_buffers() const {
    if (!is_pooled()) {
        return num_quantized();  // All pre-allocated in unlimited mode
    }
    return mActivePoolBuffers;
}

// =============================================================================
// Persistent arena rebind
// =============================================================================

namespace {

constexpr std::size_t kPersistentSlotAlign = 256;

bool is_device_resident(const Tensor& t) {
    return t.Data != nullptr && t.Device >= 0;
}

}  // namespace

std::size_t GenericWeightManager::total_persistent_bytes() const {
    std::size_t total = 0;
    std::unordered_set<const std::byte*> seen;
    // Every slot starts on a kPersistentSlotAlign boundary (see rebind_to_persistent_arena).
    auto count = [&](const Tensor& t) {
        if (!is_device_resident(t)) return;
        if (!seen.insert(t.Data).second) return;
        total += (t.bytes() + kPersistentSlotAlign - 1) / kPersistentSlotAlign * kPersistentSlotAlign;
    };
    for (const auto& kv : mWeights) {
        const ManagedWeight& entry = kv.second;
        // Offloaded weights have host-backed quantized storage; skip the
        // whole entry so the CPU-resident primary data stays put.
        if (quantized_has_host_storage(entry.quantized)) continue;
        count(entry.quantized.data);
        count(entry.quantized.scales);
        count(entry.quantized.meta);
        count(entry.quantized.meta2);
        count(entry.dequant_buffer);
        count(entry.full_precision);
    }
    return total;
}

std::vector<std::pair<std::string, std::size_t>> GenericWeightManager::memory_report() const {
    std::size_t q_dev = 0, q_host = 0, fp_emb = 0, fp_head = 0, fp_blocks = 0, fp_other = 0, dq_active = 0;
    std::size_t q_dev_experts = 0;
    auto add_q = [&](const Tensor& t, bool expert) {
        if (t.Data == nullptr) return;
        if (t.Device >= 0) {
            q_dev += t.bytes();
            if (expert) q_dev_experts += t.bytes();
        } else {
            q_host += t.bytes();
        }
    };
    for (const auto& [name, entry] : mWeights) {
        if (entry.is_quantized_weight) {
            const bool expert = name.find("experts") != std::string::npos;
            add_q(entry.quantized.data, expert);
            add_q(entry.quantized.scales, expert);
            add_q(entry.quantized.meta, expert);
            add_q(entry.quantized.meta2, expert);
            add_q(entry.quantized.component_scales, expert);
            if (!entry.dequant_buffer.is_null() && entry.dequant_buffer.Device >= 0) {
                dq_active += entry.dequant_buffer.bytes();
            }
            continue;
        }
        if (entry.full_precision.is_null() || entry.full_precision.Device < 0) continue;
        const std::size_t b = entry.full_precision.bytes();
        if (name == "embedding" || name == "embeddings" || name == "embed_tokens") {
            fp_emb += b;
        } else if (name == "lm_head" || name == "lm_head_weight") {
            fp_head += b;
        } else if (name.find("blocks[") != std::string::npos) {
            fp_blocks += b;
        } else {
            fp_other += b;
        }
    }
    std::vector<std::pair<std::string, std::size_t>> out{
        {"quantized_device", q_dev},
        {"quantized_device_experts", q_dev_experts},
        {"quantized_host", q_host},
        {"full_precision_embedding", fp_emb},
        {"full_precision_lm_head", fp_head},
        {"full_precision_blocks", fp_blocks},
        {"full_precision_other", fp_other},
        {"dequant_active", dq_active},
        {"dequant_pool_idle", mBufferPool ? mBufferPool->pooled_bytes() : 0},
        {"dequant_slots", static_cast<std::size_t>(std::max(0, mConfig.max_dequant_cache_size))},
        {"offload_gpu", mOffloadManager ? mOffloadManager->gpu_memory_used() : 0},
        {"offload_cpu", mOffloadManager ? mOffloadManager->cpu_memory_used() : 0},
        {"transpose_temp", mTransposeTemp.is_null() ? 0 : mTransposeTemp.bytes()},
        {"self_arena", mSelfArenaBytes},
    };
    return out;
}

std::size_t
GenericWeightManager::rebind_to_persistent_arena(std::byte* arena_base, std::size_t max_bytes, cudaStream_t stream) {
    if (arena_base == nullptr || max_bytes == 0) return 0;

    std::size_t cursor = 0;
    std::size_t rebound_quant = 0;
    std::size_t rebound_dequant = 0;
    std::size_t rebound_full = 0;
    std::size_t skipped_host = 0;
    std::unordered_map<const std::byte*, std::byte*> rebind_map;

    auto rebind_one = [&](Tensor& t, std::size_t& counter) {
        if (!is_device_resident(t)) return;
        std::byte* orig = t.Data;
        auto cached = rebind_map.find(orig);
        if (cached != rebind_map.end()) {
            t.Data = cached->second;
            ++counter;
            return;
        }
        const std::size_t bytes = t.bytes();
        if (bytes == 0) return;
        if (cursor + (bytes + kPersistentSlotAlign - 1) / kPersistentSlotAlign * kPersistentSlotAlign > max_bytes) {
            throw std::runtime_error("GenericWeightManager::rebind_to_persistent_arena: slab capacity " +
                                     std::to_string(max_bytes) + " exhausted at cursor " + std::to_string(cursor) +
                                     " needing " + std::to_string(bytes));
        }
        std::byte* slot = arena_base + cursor;
        CUDA_CHECK(cudaMemcpyAsync(slot, orig, bytes, cudaMemcpyDeviceToDevice, stream));
        // Slots stay aligned: packing tensors back to back put every tensor after one whose size is not a multiple
        // of 16 bytes at a misaligned address (cuBLASLt refuses it). Found with dispatch-PP stage residency, where a
        // GPU's resident expert stacks and dense layers share the arena.
        const std::size_t padded = (bytes + kPersistentSlotAlign - 1) / kPersistentSlotAlign * kPersistentSlotAlign;
        float* preserved_stats = t.Stats;
        const int device = t.Device;
        mAllocator->free(t);
        t.Data = slot;
        t.Device = device;
        t.Stats = preserved_stats;
        cursor += padded;
        rebind_map.emplace(orig, slot);
        ++counter;
    };

    // Deterministic order: alphabetic weight name so the slab layout is
    // reproducible across runs for debugging.
    std::vector<std::string> names;
    names.reserve(mWeights.size());
    for (const auto& kv : mWeights)
        names.push_back(kv.first);
    std::sort(names.begin(), names.end());

    for (const auto& name : names) {
        auto it = mWeights.find(name);
        if (it == mWeights.end()) continue;
        ManagedWeight& entry = it->second;
        if (quantized_has_host_storage(entry.quantized)) {
            ++skipped_host;
            continue;
        }
        rebind_one(entry.quantized.data, rebound_quant);
        rebind_one(entry.quantized.scales, rebound_quant);
        rebind_one(entry.quantized.meta, rebound_quant);
        rebind_one(entry.quantized.meta2, rebound_quant);
        rebind_one(entry.dequant_buffer, rebound_dequant);
        rebind_one(entry.full_precision, rebound_full);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (const char* dbg = std::getenv("SUROGATE_DEBUG_ARENA_CONSUME")) {
        if (std::string(dbg) == "1") {
            std::cerr << "[arena-consume qlora_persistent] rebound_quant=" << rebound_quant
                      << " rebound_dequant=" << rebound_dequant << " rebound_full=" << rebound_full
                      << " skipped_host=" << skipped_host << " bytes_used=" << cursor << " slab_bytes=" << max_bytes
                      << "\n";
        }
    }

    return cursor;
}

void GenericWeightManager::consume_self_arena(cudaStream_t stream) {
    if (mSelfArena != nullptr) return;  // already consumed

    const std::size_t bytes = total_persistent_bytes();
    const bool dbg_arena = [] {
        const char* d = std::getenv("SUROGATE_DEBUG_ARENA_CONSUME");
        return d && std::string(d) == "1";
    }();
    if (bytes == 0) {
        if (dbg_arena) {
            std::cerr
                << "[arena-consume qlora_self_arena] nothing to consume (all storage host-backed or no weights)\n";
        }
        return;
    }

    std::size_t free_bytes = 0, total_bytes = 0;
    sinfer::device_mem_get_info(&free_bytes, &total_bytes);
    constexpr std::size_t kSafetyMargin = 1ULL << 30;  // 1 GiB headroom
    if (bytes + kSafetyMargin > free_bytes) {
        if (dbg_arena) {
            std::cerr << "[arena-consume qlora_self_arena] skipped requested=" << bytes / (1024 * 1024)
                      << "MiB free=" << free_bytes / (1024 * 1024) << "MiB total=" << total_bytes / (1024 * 1024)
                      << "MiB (2× peak wouldn't fit)\n";
        }
        return;
    }

    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&mSelfArena), bytes);
    if (err != cudaSuccess) {
        if (dbg_arena) {
            std::cerr << "[arena-consume qlora_self_arena] cudaMalloc(" << bytes
                      << ") failed: " << cudaGetErrorString(err) << "\n";
        }
        mSelfArena = nullptr;
        return;
    }
    mSelfArenaBytes = bytes;

    const std::size_t consumed = rebind_to_persistent_arena(mSelfArena, bytes, stream);
    (void)consumed;  // total_persistent_bytes already accounted for alignment
}

void GenericWeightManager::release_self_arena() {
    if (mSelfArena) {
        cudaFree(mSelfArena);
        mSelfArena = nullptr;
        mSelfArenaBytes = 0;
    }
}

// =============================================================================
// Internal helpers
// =============================================================================

void GenericWeightManager::ensure_dequantized(ManagedWeight& entry, const std::string& name, cudaStream_t stream) {
    // In pooled mode, update LRU even if already valid (for eviction tracking)
    if (is_pooled() && entry.has_pool_buffer) {
        touch_lru(entry, name);
    }

    // Check cache validity
    if (entry.dequant_valid && entry.dequant_step == mCurrentStep) {
        return;  // Already dequantized this step
    }

    // In pooled mode, acquire a buffer from the pool if we don't have one
    if (is_pooled() && !entry.has_pool_buffer) {
        acquire_pool_buffer(entry, name);
    }

    // If offloaded, ensure the quantized data is resident on GPU
    if (entry.offload_group >= 0 && mOffloadManager) {
        mOffloadManager->load_group(entry.offload_group, stream);
    }

    if (entry.needs_transpose) {
        // The packed data is in HF (untransposed) order. Dequantize into a temp
        // buffer, then transpose per-expert into the actual dequant_buffer.
        const long total_elems = (long)entry.M * entry.K;
        const long needed_bytes = total_elems * sizeof(nv_bfloat16);

        // Lazily allocate (or grow) the shared transpose temp buffer
        if (mTransposeTemp.is_null() || mTransposeTemp.bytes() < (size_t)needed_bytes) {
            // Free previous allocation if growing
            if (!mTransposeTemp.is_null()) {
                CUDA_CHECK(cudaFree(mTransposeTemp.Data));
            }
            // Use raw CUDA allocation for the temporary buffer since
            // TensorAllocator has no deallocation and we may need to grow.
            void* ptr = nullptr;
            CUDA_CHECK(cudaMalloc(&ptr, needed_bytes));
            mTransposeTemp = Tensor::from_pointer(static_cast<std::byte*>(ptr),
                                                  mConfig.device_id,
                                                  ETensorDType::BF16,
                                                  std::vector<long>{total_elems});
        }

        // Dequantize into temp buffer (data is in HF order)
        dequantize_stored(*mQuantizer, entry.quantized, mTransposeTemp, mDeviceProps, stream);

        // Batched transpose: [E, hf_rows, hf_cols] → [E, hf_cols, hf_rows]
        // where hf_rows × hf_cols is the per-expert HF shape.
        batched_transpose_2d_bf16(entry.dequant_buffer.get<nv_bfloat16>(),
                                  mTransposeTemp.get<nv_bfloat16>(),
                                  entry.num_experts_for_transpose,
                                  entry.hf_inner_rows,
                                  entry.hf_inner_cols,
                                  mDeviceProps,
                                  stream);
    } else {
        // Standard path: dequantize directly into the buffer
        dequantize_stored(*mQuantizer, entry.quantized, entry.dequant_buffer, mDeviceProps, stream);
    }

    // Swap fused partition halves if needed (e.g., vLLM [gate, up] → surogate [up, gate]).
    // Done on the BF16 dequant buffer — zero extra GPU memory, in-place via registers.
    if (entry.fuse_swap_at > 0) {
        swap_halves_bf16(entry.dequant_buffer.get<nv_bfloat16>(), entry.M, entry.K, entry.fuse_swap_at, stream);
    }

    entry.dequant_valid = true;
    entry.dequant_step = mCurrentStep;
}

void GenericWeightManager::acquire_pool_buffer(ManagedWeight& entry, const std::string& name) {
    // Evict LRU buffers if we're at the limit
    while (mActivePoolBuffers >= mConfig.max_dequant_cache_size) {
        evict_lru_buffer();
    }

    // Acquire a buffer from the pool (with full shape for 3D expert weights)
    entry.dequant_buffer = mBufferPool->acquire(entry.M, entry.K, entry.dequant_shape);
    entry.has_pool_buffer = true;
    mActivePoolBuffers++;

    // Add to front of LRU list
    mDequantLRU.push_front(name);
    entry.lru_it = mDequantLRU.begin();
}

void GenericWeightManager::evict_lru_buffer() {
    if (mDequantLRU.empty()) {
        return;
    }

    // Evict the least recently used (back of list)
    const std::string& victim_name = mDequantLRU.back();
    auto it = mWeights.find(victim_name);
    if (it != mWeights.end()) {
        auto& victim = it->second;
        if (victim.has_pool_buffer && !victim.dequant_buffer.is_null()) {
            mBufferPool->release(victim.M, victim.K, std::move(victim.dequant_buffer));
            victim.dequant_buffer = Tensor{};
            victim.has_pool_buffer = false;
            victim.dequant_valid = false;
            mActivePoolBuffers--;
        }
    }

    mDequantLRU.pop_back();
}

void GenericWeightManager::touch_lru(ManagedWeight& entry, const std::string& name) {
    // Move to front of LRU list (most recently used)
    mDequantLRU.erase(entry.lru_it);
    mDequantLRU.push_front(name);
    entry.lru_it = mDequantLRU.begin();
}

}  // namespace qlora
