// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//

#include "runtime/executor/compiled_ops.h"
#include "runtime/executor/glm_decode_state.h"
#include "kernels/decode.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "kernels/kernels.h"
#include "runtime/attention/attention_backend.h"
#include "runtime/attention/attention_kernels.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/buffer_plan.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/executor/graph_executor_helpers.h"
#include "runtime/executor/graph_executor_utils.h"
#include "runtime/executor/op_registry.h"
#include "runtime/ops/qwen4_qsa.h"
#include "utilities/comm.h"
#include "utilities/dtype.h"
#include "utilities/stack.h"
#include "utilities/utils.h"

namespace dsl {
namespace {

// ---------------------------------------------------------------------------
// Helpers shared by forward and backward dispatch.
// ---------------------------------------------------------------------------

/// Cast a 1-D sinks tensor to ``target_dtype`` if it doesn't already
/// match. Returns a reference to either the original sinks tensor or a
/// newly-allocated temp (tracked via ``temps`` for op-end release).
Tensor& cast_sinks_to(Tensor& sinks,
                      ETensorDType target_dtype,
                      int Hq,
                      std::vector<Tensor>& temps,
                      DslRunState& run_state,
                      cudaStream_t stream,
                      Tensor& scratch /* out */) {
    if (sinks.DType == target_dtype) {
        return sinks;
    }
    scratch = run_state.temp_alloc(target_dtype, {static_cast<long>(Hq)}, "flash_attention_sinks_cast");
    temps.push_back(scratch);
    if (target_dtype == ETensorDType::BF16) {
        convert_dtype(scratch.get<nv_bfloat16>(), sinks.get<float>(), sinks.nelem(), stream);
    } else if (target_dtype == ETensorDType::FP32) {
        convert_dtype(scratch.get<float>(), sinks.get<nv_bfloat16>(), sinks.nelem(), stream);
    } else {
        throw std::logic_error("flash_attention: unsupported sinks dtype conversion");
    }
    return scratch;
}

void apply_sinks_forward(Tensor& out,
                         Tensor& lse,
                         Tensor& sinks,
                         int B,
                         int T,
                         int Hq,
                         int Hs,
                         std::vector<Tensor>& temps,
                         DslRunState& run_state,
                         cudaStream_t stream) {
    Tensor scratch;
    Tensor& sinks_use = cast_sinks_to(sinks, out.DType, Hq, temps, run_state, stream, scratch);
    if (out.DType == ETensorDType::BF16) {
        attention_apply_sinks(out.get<nv_bfloat16>(),
                              lse.get<float>(),
                              sinks_use.get<nv_bfloat16>(),
                              B,
                              T,
                              Hq,
                              Hs,
                              stream);
    } else if (out.DType == ETensorDType::FP32) {
        attention_apply_sinks(out.get<float>(), lse.get<float>(), sinks_use.get<float>(), B, T, Hq, Hs, stream);
    } else {
        throw std::logic_error("flash_attention: unsupported output dtype");
    }
}

std::string tensor_shape_debug(const Tensor& t) {
    std::ostringstream oss;
    oss << "[";
    for (int i = 0; i < t.Rank; ++i) {
        if (i > 0) {
            oss << ",";
        }
        oss << t.Sizes[i];
    }
    oss << "]";
    return oss.str();
}

void debug_dump_runtime_tensor(const std::string& name, const Tensor& t, const char* dump_dir) {
    if (!dump_dir || !*dump_dir || !t.Data || t.nelem() <= 0) {
        return;
    }
    std::string safe;
    safe.reserve(name.size());
    for (char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.') {
            safe += c;
        } else {
            safe += '_';
        }
    }
    const std::size_t nelem = static_cast<std::size_t>(t.nelem());
    std::vector<float> host_data(nelem);
    if (t.DType == ETensorDType::FP32) {
        CUDA_CHECK(cudaMemcpy(host_data.data(), t.Data, nelem * sizeof(float), cudaMemcpyDeviceToHost));
    } else if (t.DType == ETensorDType::BF16) {
        std::vector<uint16_t> bf16_data(nelem);
        CUDA_CHECK(cudaMemcpy(bf16_data.data(), t.Data, nelem * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < nelem; ++i) {
            uint32_t bits = static_cast<uint32_t>(bf16_data[i]) << 16;
            float val;
            std::memcpy(&val, &bits, sizeof(float));
            host_data[i] = val;
        }
    } else {
        return;
    }
    const std::string bin_path = std::string(dump_dir) + "/" + safe + ".bin";
    FILE* bin_f = std::fopen(bin_path.c_str(), "wb");
    if (bin_f) {
        std::fwrite(host_data.data(), sizeof(float), nelem, bin_f);
        std::fclose(bin_f);
    }
    const std::string json_path = std::string(dump_dir) + "/" + safe + ".json";
    FILE* json_f = std::fopen(json_path.c_str(), "w");
    if (json_f) {
        std::fprintf(json_f, "{\"name\": \"%s\", \"dtype\": \"float32\", \"shape\": [", name.c_str());
        for (int i = 0; i < t.Rank; ++i) {
            std::fprintf(json_f, "%ld%s", t.Sizes[i], (i + 1 < t.Rank) ? ", " : "");
        }
        std::fprintf(json_f, "]}\n");
        std::fclose(json_f);
    }
}

bool should_dump_attention_layer(int layer_idx) {
    const char* layer_env = std::getenv("SUROGATE_DEBUG_ATTENTION_DUMP_LAYER");
    if (!layer_env || !*layer_env) {
        return false;
    }
    char* end = nullptr;
    const long requested = std::strtol(layer_env, &end, 10);
    if (end == layer_env) {
        return false;
    }
    return layer_idx == static_cast<int>(requested);
}

bool should_dump_flash_args() {
    const char* env = std::getenv("SUROGATE_DEBUG_FLASH_ARGS");
    return env && *env && std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0;
}

std::string classify_flash_ptr(const void* raw, const dsl::PhaseArenas* arenas, const DeviceMemoryStack& stack) {
    if (!raw) {
        return "null";
    }
    const auto* ptr = static_cast<const std::byte*>(raw);
    std::ostringstream oss;
    if (stack.owns(ptr)) {
        const auto* base = stack.base();
        oss << "Stack";
        if (base) {
            oss << "+0x" << std::hex << static_cast<std::uintptr_t>(ptr - base) << std::dec;
        }
        oss << " live=" << (stack.is_live(ptr) ? 1 : 0);
        return oss.str();
    }
    if (arenas && arenas->allocated) {
        auto in_range = [&](const char* name, const std::byte* base, std::size_t bytes) -> bool {
            if (!base || bytes == 0 || ptr < base || ptr >= base + bytes) {
                return false;
            }
            oss << name << "+0x" << std::hex << static_cast<std::uintptr_t>(ptr - base) << std::dec;
            return true;
        };
        if (in_range("Persistent", arenas->persistent_ptr, arenas->persistent_bytes)) return oss.str();
        if (in_range("PersistentActivation", arenas->persistent_activation_ptr, arenas->persistent_activation_bytes))
            return oss.str();
        if (in_range("ModelScopePersistent", arenas->model_scope_persistent_ptr, arenas->model_scope_persistent_bytes))
            return oss.str();
        if (in_range("Accumulator", arenas->accumulator_ptr, arenas->accumulator_bytes)) return oss.str();
        if (in_range("FwdStack", arenas->fwd_stack_ptr, arenas->fwd_stack_bytes)) return oss.str();
        if (in_range("BwdStack", arenas->bwd_stack_ptr, arenas->bwd_stack_bytes)) return oss.str();
        if (arenas->save_for_bwd_ptr && arenas->save_for_bwd_bytes > 0 && ptr >= arenas->save_for_bwd_ptr &&
            ptr < arenas->save_for_bwd_ptr + arenas->save_for_bwd_bytes) {
            const std::size_t rel = static_cast<std::size_t>(ptr - arenas->save_for_bwd_ptr);
            int block = -1;
            std::size_t block_base = 0;
            for (std::size_t i = 0; i < arenas->save_for_bwd_block_bases.size(); ++i) {
                const std::size_t begin = arenas->save_for_bwd_block_bases[i];
                const std::size_t end = (i + 1 < arenas->save_for_bwd_block_bases.size())
                                            ? arenas->save_for_bwd_block_bases[i + 1]
                                            : arenas->save_for_bwd_bytes;
                if (rel >= begin && rel < end) {
                    block = static_cast<int>(i);
                    block_base = begin;
                    break;
                }
            }
            oss << "SaveForBwd+0x" << std::hex << rel << std::dec;
            if (block >= 0) {
                oss << " block=" << block << " block_off=0x" << std::hex << (rel - block_base) << std::dec;
            }
            return oss.str();
        }
        if (in_range("BwdCrossLayer", arenas->bwd_cross_layer_ptr, arenas->bwd_cross_layer_bytes)) return oss.str();
        if (in_range("MoeSaved", arenas->moe_saved_ptr, arenas->moe_saved_bytes)) return oss.str();
    }
    return "external";
}

void dump_flash_arg_line(const char* phase,
                         const char* role,
                         const TensorRef& ref,
                         const Tensor& tensor,
                         const CompiledGraph* graph,
                         const dsl::PhaseArenas* arenas,
                         const DeviceMemoryStack& stack) {
    std::cerr << "[FLASH_ARGS] " << phase << " role=" << role << " data=" << static_cast<const void*>(tensor.Data)
              << " where=" << classify_flash_ptr(tensor.Data, arenas, stack) << " shape=" << tensor_shape_debug(tensor)
              << " bytes=" << tensor.bytes();
    if (graph && ref.tensor_id >= 0) {
        std::cerr << " " << graph->describe_tensor_id(ref.tensor_id);
    } else if (!ref.name.empty()) {
        std::cerr << " name='" << ref.name << "'";
    }
    std::cerr << "\n";
}

}  // namespace

CompiledExecutor::ChunkAttnState& CompiledExecutor::chunk_attn_state(int layer_idx, int Hkv, int Hs) {
    auto& st = mChunkAttn[layer_idx];
    const std::size_t need = static_cast<std::size_t>(mChunkCount) * mT * Hkv * Hs;
    if (st.kv_elems < need) {
        // Stream-ordered allocation: this runs mid-dispatch on 8 in-process
        // ranks with NCCL kernels at other ranks' stream heads — plain
        // cudaMalloc's global driver lock convoys into a cross-rank stall
        // (the same failure class the EP ring arena eliminated).
        cudaStream_t stream = mRunState.MainStream;
        if (st.k) CUDA_CHECK(cudaFreeAsync(st.k, stream));
        if (st.v) CUDA_CHECK(cudaFreeAsync(st.v, stream));
        if (st.dk) CUDA_CHECK(cudaFreeAsync(st.dk, stream));
        if (st.dv) CUDA_CHECK(cudaFreeAsync(st.dv, stream));
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.k), need * sizeof(nv_bfloat16), stream));
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.v), need * sizeof(nv_bfloat16), stream));
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.dk), need * sizeof(float), stream));
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.dv), need * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(st.dk, 0, need * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(st.dv, 0, need * sizeof(float), stream));
        st.kv_elems = need;
    }
    st.window_elems = static_cast<std::size_t>(mT) * Hkv * Hs;
    return st;
}

CompiledExecutor::ChunkQsaState& CompiledExecutor::chunk_qsa_state(int layer_idx, int head_dim) {
    auto& st = mChunkQsa[layer_idx];
    const std::size_t window = static_cast<std::size_t>(mT / 4) * head_dim;
    const std::size_t need = static_cast<std::size_t>(mChunkCount) * window;
    if (st.elems < need) {
        cudaStream_t stream = mRunState.MainStream;
        if (st.keys) CUDA_CHECK(cudaFreeAsync(st.keys, stream));
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.keys), need * sizeof(nv_bfloat16), stream));
        st.elems = need;
    }
    st.window_elems = window;
    return st;
}

void CompiledExecutor::set_sequence_chunk(int idx, int count, const IModel::ChunkPackMeta* pack) {
    mChunkIdx = idx;
    mChunkCount = count;
    if (pack) {
        mChunkPack = *pack;
    } else {
        mChunkPack = IModel::ChunkPackMeta{};
    }
    // Allocate the cu_seqlens buffers ONCE at a fixed worst case, outside op
    // dispatch: cudaMalloc/cudaMallocHost take the global driver lock and
    // convoy against pending NCCL kernels mid-graph — and REALLOCATING here
    // would free a buffer the previous chunk's in-flight kernels still read.
    // 16384 entries cover chunks of up to 8191 documents (64 KB).
    if (count > 1 && !mChunkCuDev) {
        mChunkCuCap = 16384;
        CUDA_CHECK(cudaMalloc(&mChunkCuDev, mChunkCuCap * sizeof(std::int32_t)));
        CUDA_CHECK(cudaMallocHost(&mChunkCuPinned, mChunkCuCap * sizeof(std::int32_t)));
    }
    if (pack && 2 * (static_cast<std::size_t>(pack->num_segs) + 1) > mChunkCuCap) {
        throw std::runtime_error("chunked-sequence: too many documents in one chunk (" +
                                 std::to_string(pack->num_segs) + ")");
    }
    // Contents are built lazily at attention-dispatch time: mT is only valid
    // while a graph is executing, not here.
    mChunkCuUploaded = -1;
}

void CompiledExecutor::ensure_chunk_cu_uploaded() {
    if (mChunkCuUploaded == mChunkIdx) return;
    if (!mChunkCuDev) {
        throw std::runtime_error("chunked-sequence: cu buffers not allocated (set_sequence_chunk not called)");
    }
    if (mChunkPack.kv_len > 0) {
        // Packed: per-document segments, window-relative (built host-side by
        // the driver from position ids).
        const std::size_t nq = mChunkPack.cu_q.size();
        const std::size_t nk = mChunkPack.cu_k.size();
        for (std::size_t i = 0; i < nq; ++i) mChunkCuPinned[i] = mChunkPack.cu_q[i];
        for (std::size_t i = 0; i < nk; ++i) mChunkCuPinned[nq + i] = mChunkPack.cu_k[i];
        CUDA_CHECK(cudaMemcpyAsync(mChunkCuDev, mChunkCuPinned, (nq + nk) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, mRunState.MainStream));
    } else {
        // Unpacked: one segment spanning the whole prefix.
        mChunkCuPinned[0] = 0;
        mChunkCuPinned[1] = static_cast<std::int32_t>(mT);
        mChunkCuPinned[2] = 0;
        mChunkCuPinned[3] = static_cast<std::int32_t>((mChunkIdx + 1) * mT);
        CUDA_CHECK(cudaMemcpyAsync(
            mChunkCuDev, mChunkCuPinned, 4 * sizeof(std::int32_t), cudaMemcpyHostToDevice, mRunState.MainStream));
    }
    mChunkCuUploaded = mChunkIdx;
}

void CompiledExecutor::zero_sequence_chunk_dkv() {
    zero_sequence_chunk_dkv(0, std::numeric_limits<int>::max());
}

void CompiledExecutor::zero_sequence_chunk_dkv(int lo, int hi) {
    for (auto& [layer, st] : mChunkAttn) {
        if (layer < lo || layer > hi) continue;
        if (st.dk) CUDA_CHECK(cudaMemsetAsync(st.dk, 0, st.kv_elems * sizeof(float), mRunState.MainStream));
        if (st.dv) CUDA_CHECK(cudaMemsetAsync(st.dv, 0, st.kv_elems * sizeof(float), mRunState.MainStream));
    }
    for (auto& [layer, st] : mChunkGdn) {
        if (layer < lo || layer > hi) continue;
        if (st.d_state) CUDA_CHECK(cudaMemsetAsync(st.d_state, 0, st.elems * sizeof(float), mRunState.MainStream));
    }
    for (auto& [layer, st] : mChunkConv) {
        if (layer < lo || layer > hi) continue;
        if (st.d_tail) CUDA_CHECK(cudaMemsetAsync(st.d_tail, 0, st.elems * sizeof(float), mRunState.MainStream));
    }
    for (auto& [layer, st] : mChunkPle) {
        if (layer < lo || layer > hi) continue;
        if (st.d_tail) CUDA_CHECK(cudaMemsetAsync(st.d_tail, 0, st.tail_elems * sizeof(float), mRunState.MainStream));
    }
}

namespace {

std::uint64_t chunk_snapshot_key(int slot, int a, int b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(slot)) << 40) |
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a) & 0xFFFFFu) << 20) |
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b) & 0xFFFFFu));
}

}  // namespace

void CompiledExecutor::save_sequence_chunk_state(int lo, int hi, int slot, int chunks) {
    const std::uint64_t saved_key = chunk_snapshot_key(slot, lo, hi);
    mChunkSnapshotSaved.erase(saved_key);
    if (chunks <= 0) return;
    static const std::size_t budget = [] {
        const char* env = std::getenv("SUROGATE_DISPATCH_CHUNK_SNAPSHOT_GIB");
        const double gib = env ? std::atof(env) : 4.0;
        return static_cast<std::size_t>(std::max(0.0, gib) * static_cast<double>(1ull << 30));
    }();
    // Window c's forward writes K/V rows [c*T, (c+1)*T) and state slot c+1 (slot 0 stays zero), so
    // `chunks` windows fill rows [0, chunks*T) and slots 0 .. chunks.
    struct Part {
        std::uint64_t key;
        const void* src;
        std::size_t bytes;
    };
    std::vector<Part> parts;
    for (const auto& [layer, st] : mChunkAttn) {
        if (layer < lo || layer > hi || !st.k) continue;
        const std::size_t b = static_cast<std::size_t>(chunks) * st.window_elems * sizeof(nv_bfloat16);
        parts.push_back({chunk_snapshot_key(slot, layer, 0), st.k, b});
        parts.push_back({chunk_snapshot_key(slot, layer, 1), st.v, b});
    }
    for (const auto& [layer, st] : mChunkGdn) {
        if (layer < lo || layer > hi || !st.states) continue;
        parts.push_back(
            {chunk_snapshot_key(slot, layer, 2), st.states, static_cast<std::size_t>(chunks + 1) * st.elems * sizeof(float)});
    }
    for (const auto& [layer, st] : mChunkQsa) {
        if (layer < lo || layer > hi || !st.keys) continue;
        parts.push_back({chunk_snapshot_key(slot, layer, 6), st.keys,
                         static_cast<std::size_t>(chunks) * st.window_elems * sizeof(nv_bfloat16)});
    }
    for (const auto& [layer, st] : mChunkPle) {
        if (layer < lo || layer > hi || !st.tails) continue;
        parts.push_back({chunk_snapshot_key(slot, layer, 4), st.ids,
                         static_cast<std::size_t>(chunks + 1) * st.id_elems * sizeof(int)});
        parts.push_back({chunk_snapshot_key(slot, layer, 5), st.tails,
                         static_cast<std::size_t>(chunks + 1) * st.tail_elems * sizeof(nv_bfloat16)});
    }
    for (const auto& [layer, st] : mChunkConv) {
        if (layer < lo || layer > hi || !st.tails) continue;
        parts.push_back({chunk_snapshot_key(slot, layer, 3),
                         st.tails,
                         static_cast<std::size_t>(chunks + 1) * st.elems * get_dtype_size(st.dtype)});
    }
    std::size_t grow = 0;
    for (const auto& p : parts) {
        auto it = mChunkSnapshots.find(p.key);
        const std::size_t cap = it == mChunkSnapshots.end() ? 0 : it->second.cap;
        if (cap < p.bytes) grow += p.bytes - cap;
    }
    if (mChunkSnapshotBytes + grow > budget) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr,
                         "[dispatch_pp] chunk-state copies would pass SUROGATE_DISPATCH_CHUNK_SNAPSHOT_GIB (%.1f GiB): "
                         "the backward re-runs the forward over those rows' earlier windows (reported once)\n",
                         static_cast<double>(budget) / static_cast<double>(1ull << 30));
        }
        return;
    }
    cudaStream_t stream = mRunState.MainStream;
    for (const auto& p : parts) {
        auto& sn = mChunkSnapshots[p.key];
        if (sn.cap < p.bytes) {
            if (sn.host) {
                CUDA_CHECK(cudaStreamSynchronize(stream));  // an earlier copy may still target it
                CUDA_CHECK(cudaFreeHost(sn.host));
                mChunkSnapshotBytes -= sn.cap;
                sn.host = nullptr;
                sn.cap = 0;
            }
            CUDA_CHECK(cudaMallocHost(&sn.host, p.bytes));
            sn.cap = p.bytes;
            mChunkSnapshotBytes += p.bytes;
        }
        CUDA_CHECK(cudaMemcpyAsync(sn.host, p.src, p.bytes, cudaMemcpyDeviceToHost, stream));
        sn.bytes = p.bytes;
    }
    mChunkSnapshotSaved[saved_key] = chunks;
}

bool CompiledExecutor::restore_sequence_chunk_state(int lo, int hi, int slot, int chunks) {
    auto saved = mChunkSnapshotSaved.find(chunk_snapshot_key(slot, lo, hi));
    if (saved == mChunkSnapshotSaved.end() || saved->second < chunks) return false;
    struct Part {
        const ChunkSnapshot* sn;
        void* dst;
        std::size_t bytes;
    };
    std::vector<Part> parts;
    bool complete = true;
    auto add = [&](int layer, int part, void* dst, std::size_t bytes) {
        auto it = mChunkSnapshots.find(chunk_snapshot_key(slot, layer, part));
        if (it == mChunkSnapshots.end() || it->second.bytes < bytes) {
            complete = false;  // the state was reallocated since the save
            return;
        }
        parts.push_back({&it->second, dst, bytes});
    };
    for (auto& [layer, st] : mChunkAttn) {
        if (layer < lo || layer > hi || !st.k) continue;
        const std::size_t b = static_cast<std::size_t>(chunks) * st.window_elems * sizeof(nv_bfloat16);
        add(layer, 0, st.k, b);
        add(layer, 1, st.v, b);
    }
    for (auto& [layer, st] : mChunkGdn) {
        if (layer < lo || layer > hi || !st.states) continue;
        add(layer, 2, st.states, static_cast<std::size_t>(chunks + 1) * st.elems * sizeof(float));
    }
    for (auto& [layer, st] : mChunkConv) {
        if (layer < lo || layer > hi || !st.tails) continue;
        add(layer, 3, st.tails, static_cast<std::size_t>(chunks + 1) * st.elems * get_dtype_size(st.dtype));
    }
    for (auto& [layer, st] : mChunkQsa) {
        if (layer < lo || layer > hi || !st.keys) continue;
        add(layer, 6, st.keys, static_cast<std::size_t>(chunks) * st.window_elems * sizeof(nv_bfloat16));
    }
    for (auto& [layer, st] : mChunkPle) {
        if (layer < lo || layer > hi || !st.tails) continue;
        add(layer, 4, st.ids, static_cast<std::size_t>(chunks + 1) * st.id_elems * sizeof(int));
        add(layer, 5, st.tails, static_cast<std::size_t>(chunks + 1) * st.tail_elems * sizeof(nv_bfloat16));
    }
    if (!complete) return false;
    for (const auto& p : parts)
        CUDA_CHECK(cudaMemcpyAsync(p.dst, p.sn->host, p.bytes, cudaMemcpyHostToDevice, mRunState.MainStream));
    return true;
}

void CompiledExecutor::invalidate_sequence_chunk_snapshots() {
    mChunkSnapshotSaved.clear();
}

CompiledExecutor::ChunkGdnState& CompiledExecutor::chunk_gdn_state(long elems, int key) {
    auto& st = mChunkGdn[key];
    const std::size_t need = static_cast<std::size_t>(elems);
    if (st.elems < need) {
        cudaStream_t stream = mRunState.MainStream;
        if (st.states) CUDA_CHECK(cudaFreeAsync(st.states, stream));
        if (st.d_state) CUDA_CHECK(cudaFreeAsync(st.d_state, stream));
        const std::size_t slots = static_cast<std::size_t>(mChunkCount) + 1;
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.states), slots * need * sizeof(float), stream));
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.d_state), need * sizeof(float), stream));
        // Slot 0 (state before chunk 0) stays zero forever; zero it all once.
        CUDA_CHECK(cudaMemsetAsync(st.states, 0, slots * need * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(st.d_state, 0, need * sizeof(float), stream));
        st.elems = need;
    }
    return st;
}

CompiledExecutor::ChunkPleState& CompiledExecutor::chunk_ple_state(long id_elems, long tail_elems, int key) {
    auto& st = mChunkPle[key];
    const std::size_t ids = static_cast<std::size_t>(id_elems), tails = static_cast<std::size_t>(tail_elems);
    if (st.id_elems < ids || st.tail_elems < tails) {
        cudaStream_t stream = mRunState.MainStream;
        if (st.ids) CUDA_CHECK(cudaFreeAsync(st.ids, stream));
        if (st.tails) CUDA_CHECK(cudaFreeAsync(st.tails, stream));
        if (st.d_tail) CUDA_CHECK(cudaFreeAsync(st.d_tail, stream));
        const std::size_t slots = static_cast<std::size_t>(mChunkCount) + 1;
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.ids), slots * ids * sizeof(int), stream));
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.tails), slots * tails * sizeof(nv_bfloat16), stream));
        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&st.d_tail), tails * sizeof(float), stream));
        // Slot 0 (before chunk 0): no history (-1 = all bytes 0xFF) and a zero tail.
        CUDA_CHECK(cudaMemsetAsync(st.ids, 0xFF, slots * ids * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(st.tails, 0, slots * tails * sizeof(nv_bfloat16), stream));
        CUDA_CHECK(cudaMemsetAsync(st.d_tail, 0, tails * sizeof(float), stream));
        st.id_elems = ids;
        st.tail_elems = tails;
    }
    return st;
}

CompiledExecutor::ChunkConvState& CompiledExecutor::chunk_conv_state(long elems, ETensorDType dtype, int key) {
    auto& st = mChunkConv[key];
    const std::size_t need = static_cast<std::size_t>(elems);
    const std::size_t es = get_dtype_size(dtype);
    if (st.elems < need || st.dtype != dtype) {
        cudaStream_t stream = mRunState.MainStream;
        if (st.tails) CUDA_CHECK(cudaFreeAsync(st.tails, stream));
        if (st.d_tail) CUDA_CHECK(cudaFreeAsync(st.d_tail, stream));
        const std::size_t slots = static_cast<std::size_t>(mChunkCount) + 1;
        CUDA_CHECK(cudaMallocAsync(&st.tails, slots * need * es, stream));
        CUDA_CHECK(cudaMallocAsync(&st.d_tail, need * sizeof(float), stream));  // the carry is FP32
        CUDA_CHECK(cudaMemsetAsync(st.tails, 0, slots * need * es, stream));
        CUDA_CHECK(cudaMemsetAsync(st.d_tail, 0, need * sizeof(float), stream));
        st.elems = need;
        st.dtype = dtype;
    }
    return st;
}

void CompiledExecutor::free_sequence_chunk_state() {
    // KV/dKV buffers are stream-ordered allocations; free them the same way.
    // Probe the context first — teardown may run with it already dead.
    if (cudaFree(nullptr) == cudaSuccess) {
        for (auto& [layer, st] : mChunkAttn) {
            if (st.k) cudaFreeAsync(st.k, mRunState.MainStream);
            if (st.v) cudaFreeAsync(st.v, mRunState.MainStream);
            if (st.dk) cudaFreeAsync(st.dk, mRunState.MainStream);
            if (st.dv) cudaFreeAsync(st.dv, mRunState.MainStream);
        }
        for (auto& [layer, st] : mChunkGdn) {
            if (st.states) cudaFreeAsync(st.states, mRunState.MainStream);
            if (st.d_state) cudaFreeAsync(st.d_state, mRunState.MainStream);
        }
        for (auto& [layer, st] : mChunkConv) {
            if (st.tails) cudaFreeAsync(st.tails, mRunState.MainStream);
            if (st.d_tail) cudaFreeAsync(st.d_tail, mRunState.MainStream);
        }
        for (auto& [layer, st] : mChunkQsa) {
            if (st.keys) cudaFreeAsync(st.keys, mRunState.MainStream);
        }
        for (auto& [layer, st] : mChunkPle) {
            if (st.ids) cudaFreeAsync(st.ids, mRunState.MainStream);
            if (st.tails) cudaFreeAsync(st.tails, mRunState.MainStream);
            if (st.d_tail) cudaFreeAsync(st.d_tail, mRunState.MainStream);
        }
        cudaStreamSynchronize(mRunState.MainStream);
        for (auto& [key, sn] : mChunkSnapshots)
            if (sn.host) cudaFreeHost(sn.host);
    } else {
        (void)cudaGetLastError();
    }
    mChunkAttn.clear();
    mChunkGdn.clear();
    mChunkConv.clear();
    mChunkPle.clear();
    mChunkQsa.clear();
    mChunkSnapshots.clear();
    mChunkSnapshotSaved.clear();
    mChunkSnapshotBytes = 0;
    if (mChunkCuDev) {
        cudaFree(mChunkCuDev);
        mChunkCuDev = nullptr;
    }
    if (mChunkCuPinned) {
        cudaFreeHost(mChunkCuPinned);
        mChunkCuPinned = nullptr;
    }
    mChunkIdx = -1;
    mChunkCount = 0;
}

void CompiledExecutor::dispatch_flash_attention(const CompiledOp& op) {
    Tensor& qkv = resolve_tensor(op.inputs[0]);
    // A Qwen4 QSA layer carries its block selection as input 1 (ops/qwen4_qsa.cpp; attr int_params = [top_k,
    // block]); its windows within the dense budget run below unchanged.
    const bool qsa = !op.attrs.int_params.empty();
    Tensor* sinks = nullptr;
    if (!qsa && op.inputs.size() > 1 && !op.inputs[1].name.empty()) {
        sinks = &resolve_tensor(op.inputs[1]);
    }

    int Hq = static_cast<int>(mConfig.NumQueryHeads);
    int Hkv = static_cast<int>(mConfig.NumKeyValHeads);
    int Hs = derive_head_size(qkv, Hq, Hkv, static_cast<int>(mConfig.head_size()));
    // Hybrid per-layer head dims + tensor-shape reconciliation (Gemma4
    // k_eq_v fewer-KV layers, Laguna per-layer query head counts).
    resolve_attn_head_dims(mRunState.runtime_config(), op_layer_idx(op), qkv, Hq, Hkv, Hs);

    const Tensor& out_candidate = ensure_output_tensor(op.outputs[0]);
    const Tensor& lse_candidate = ensure_output_tensor(op.outputs[1]);
    // Always derive output shape from actual QKV dims (activation layout may
    // have wrong shape for hybrid models with per-block-type head dimensions).
    const std::vector<long> out_shape = {mB, mT, Hq, Hs};
    const std::vector<long> lse_shape =
        !op.outputs[1].shape.empty()
            ? op.outputs[1].shape
            : std::vector<long>(lse_candidate.Sizes.begin(), lse_candidate.Sizes.begin() + lse_candidate.Rank);
    Tensor out = ensure_output_tensor_or_persistent(out_candidate,
                                                    mRunState,
                                                    mSavedCache,
                                                    op.op_id + "." + op.outputs[0].name + ".out",
                                                    qkv.DType,
                                                    out_shape,
                                                    "flash_attention");
    Tensor lse = ensure_output_tensor_or_persistent(lse_candidate,
                                                    mRunState,
                                                    mSavedCache,
                                                    op.op_id + "." + op.outputs[1].name + ".lse",
                                                    ETensorDType::FP32,
                                                    lse_shape,
                                                    "flash_attention");
    if (qsa && qsa_attention_forward(op, qkv, out, lse)) {
        store_tensor(op.outputs[0], out);
        store_tensor(op.outputs[1], lse);
        return;
    }

    const int layer_idx = op_layer_idx(op);

    int window_size = op.attrs.window_size;
    if (window_size <= 0 && mConfig.use_sliding_window && mConfig.is_sliding_layer(layer_idx)) {
        window_size = mConfig.sliding_window_size;
    }

    AttentionParams params;
    params.B = static_cast<int>(mB);
    params.T = static_cast<int>(mT);
    params.Hq = Hq;
    params.Hkv = Hkv;
    params.Hs = Hs;
    params.window_size = window_size;
    params.softmax_scale = op.attrs.softmax_scale;
    params.causal = op.attrs.causal;
    params.dtype = qkv.DType;
    params.qkv = qkv;
    params.out = out;
    params.lse = lse;
    params.sinks = sinks;
    params.cu_seqlens = mCuSeqlensGpu;
    params.cu_seqlens_cpu = mCuSeqlensCpu;
    params.num_docs = mNumDocs;
    params.max_doc_seqlen = mMaxDocSeqlen;
    params.total_doc_tokens = mTotalDocTokens;
    params.stream = mRunState.MainStream;
    // cuDNN's wrapper fixes the softmax scale; the parity forward honors the
    // model's explicit scale and therefore needs a backward that honors it too.
    params.cudnn_handle = mOptions.MoeRolloutParity ? nullptr : mRunState.CudnnHandle;
    params.cublas_handle = mRunState.cublas_handle();
    params.cudnn_workspace = mRunState.scratch().cudnn_workspace;
    params.run_state = &mRunState;
    params.temps = &mTemps;
    params.sm_version = mRunState.DeviceProp.major * 10 + mRunState.DeviceProp.minor;

    if (sequence_chunk_active()) {
        ensure_chunk_cu_uploaded();
        auto& cst = chunk_attn_state(layer_idx, Hkv, Hs);
        const bool packed = mChunkPack.kv_len > 0;
        const int win_start = packed ? mChunkPack.win_start : 0;
        const std::size_t win_off = static_cast<std::size_t>(win_start) * Hkv * Hs;
        params.chunk_pos = mChunkIdx * static_cast<int>(mT) - win_start;
        params.chunk_kv_len = packed ? mChunkPack.kv_len : (mChunkIdx + 1) * static_cast<int>(mT);
        params.chunk_k_cache = cst.k + win_off;
        params.chunk_v_cache = cst.v + win_off;
        params.chunk_cu_q = mChunkCuDev;
        params.chunk_cu_k = mChunkCuDev + (packed ? (mChunkPack.num_segs + 1) : 2);
        params.chunk_num_segs = packed ? mChunkPack.num_segs : 1;
        params.chunk_max_q = packed ? mChunkPack.max_q : static_cast<int>(mT);
        params.chunk_max_k = packed ? mChunkPack.max_k : params.chunk_kv_len;
        params.chunk_append_pos = mChunkIdx * static_cast<int>(mT);
    }

    auto consistent_forward = [&](bool decoding) {
        long pages = (mT + DecodePageRows - 1) / DecodePageRows;
        if (window_size > 0) pages = std::min<long>(pages, (window_size + 2 * DecodePageRows - 2) / DecodePageRows);
        const long per_query = mB * Hq * pages * (Hs + 2L) * sizeof(float);
        const long tile = std::max<long>(
            1,
            std::min<long>({64, mT, static_cast<long>(mRunState.Stack.unused_capacity() / per_query) - 1}));
        auto scratch = mRunState.temp_alloc(ETensorDType::FP32, {mB, tile, Hq, pages, Hs + 2L}, "rollout_attention");
        rollout_consistent_attention(qkv,
                                     out,
                                     lse,
                                     scratch,
                                     decoding ? nullptr : mCuSeqlensGpu,
                                     decoding ? 0 : mNumDocs,
                                     mB,
                                     mT,
                                     Hq,
                                     Hkv,
                                     Hs,
                                     window_size,
                                     params.softmax_scale,
                                     tile,
                                     params.stream);
        mRunState.Stack.free(scratch);
    };
    if (mExecutionRequest && mExecutionRequest->decoding()) {
        const auto& bindings = mExecutionRequest->decode_binding(layer_idx, "attention_kv");
        bool prefill = true;
        long pages = 1;
        for (int row = 0; row < mB; ++row) {
            const auto* state = mExecutionRequest->decode_state(row);
            prefill &= state->length == 0;
            pages = std::max<long>(pages, (state->length + mT + DecodePageRows - 1) / DecodePageRows);
        }
        decode_append_kv_batch(qkv, bindings, mB, mT, Hq, Hkv, Hs, params.stream);
        if (prefill) {
            if (mOptions.MoeRolloutParity)
                consistent_forward(true);
            else
                AttentionBackendRegistry::instance().select(params).forward(params);
        } else {
            if (window_size > 0) pages = std::min<long>(pages, (window_size + 2 * DecodePageRows - 2) / DecodePageRows);
            auto scratch = mRunState.temp_alloc(ETensorDType::FP32, {mB, mT, Hq, pages, Hs + 2L}, "decode_attention");
            decode_paged_attention_batch(qkv,
                                         out,
                                         lse,
                                         bindings,
                                         scratch,
                                         mB,
                                         mT,
                                         Hq,
                                         Hkv,
                                         Hs,
                                         pages,
                                         window_size,
                                         params.softmax_scale,
                                         params.stream);
            mRunState.Stack.free(scratch);
        }
        if (sinks) apply_sinks_forward(out, lse, *sinks, mB, mT, Hq, Hs, mTemps, mRunState, params.stream);
        store_tensor(op.outputs[0], out);
        store_tensor(op.outputs[1], lse);
        return;
    }

    AttentionBackend& backend = AttentionBackendRegistry::instance().select(params);
    if (should_dump_flash_args()) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(mRunState.MainStream, &cap_status);
        std::cerr << "[FLASH_ARGS] phase=fwd"
                  << " ms=" << mMicroStep << " layer=" << layer_idx << " op=" << op.op_id
                  << " backend=" << backend.name() << " capture=" << static_cast<int>(cap_status) << " B=" << mB
                  << " T=" << mT << " num_docs=" << mNumDocs << " max_doc_seqlen=" << mMaxDocSeqlen
                  << " total_doc_tokens=" << mTotalDocTokens
                  << " cu_seqlens_gpu=" << static_cast<const void*>(mCuSeqlensGpu);
        if (mCuSeqlensCpu && mNumDocs >= 0) {
            const int preview = std::min(mNumDocs + 1, 8);
            std::cerr << " cu_seqlens_cpu=[";
            for (int i = 0; i < preview; ++i) {
                if (i > 0) std::cerr << ",";
                std::cerr << mCuSeqlensCpu[i];
            }
            if (mNumDocs + 1 > preview) std::cerr << ",...";
            std::cerr << "]";
        }
        std::cerr << "\n";
        dump_flash_arg_line("fwd", "qkv", op.inputs[0], qkv, mCurrentGraph, mPhaseArenas, mRunState.Stack);
        dump_flash_arg_line("fwd", "out", op.outputs[0], out, mCurrentGraph, mPhaseArenas, mRunState.Stack);
        dump_flash_arg_line("fwd", "lse", op.outputs[1], lse, mCurrentGraph, mPhaseArenas, mRunState.Stack);
    }
    if (env_enabled("SUROGATE_DEBUG_ATTENTION_RUNTIME")) {
        std::cerr << "[ATTN] dir=fwd"
                  << " layer=" << layer_idx << " backend=" << backend.name() << " window=" << window_size
                  << " Hq=" << Hq << " Hkv=" << Hkv << " Hs=" << Hs << " qkv_shape=" << tensor_shape_debug(qkv)
                  << " out_shape=" << tensor_shape_debug(out) << " lse_shape=" << tensor_shape_debug(lse)
                  << " packed=" << (mCuSeqlensGpu ? 1 : 0) << std::endl;
    }
    if (mOptions.MoeRolloutParity)
        consistent_forward(false);
    else
        backend.forward(params);
    if (should_dump_attention_layer(layer_idx)) {
        const char* dump_dir = std::getenv("SUROGATE_DEBUG_DUMP_DIR");
        debug_dump_runtime_tensor(fmt::format("attn_live.layer{}.qkv", layer_idx), qkv, dump_dir);
        debug_dump_runtime_tensor(fmt::format("attn_live.layer{}.out", layer_idx), out, dump_dir);
        debug_dump_runtime_tensor(fmt::format("attn_live.layer{}.lse", layer_idx), lse, dump_dir);
    }

    if (sinks) {
        apply_sinks_forward(out,
                            lse,
                            *sinks,
                            static_cast<int>(mB),
                            static_cast<int>(mT),
                            Hq,
                            Hs,
                            mTemps,
                            mRunState,
                            mRunState.MainStream);
    }

    store_tensor(op.outputs[0], out);
    store_tensor(op.outputs[1], lse);
}

void CompiledExecutor::dispatch_flash_attention_backward(const CompiledOp& op) {
    // inputs (from autodiff): d_out, out (attention output), lse, qkv
    Tensor& d_out = resolve_tensor(op.inputs[0]);
    Tensor& out = resolve_tensor(op.inputs[1]);
    Tensor& lse = resolve_tensor(op.inputs[2]);
    Tensor& qkv = resolve_tensor(op.inputs[3]);
    const bool qsa = !op.attrs.int_params.empty();  // input 4 is then the QSA selection (ops/qwen4_qsa.cpp)
    Tensor* sinks = nullptr;
    if (!qsa && op.inputs.size() > 4 && !op.inputs[4].name.empty()) {
        sinks = &resolve_tensor(op.inputs[4]);
    }

    const std::vector<long> d_qkv_shape(qkv.Sizes.begin(), qkv.Sizes.begin() + qkv.Rank);
    Tensor d_qkv = ensure_output_tensor_or_persistent(ensure_output_tensor(op.outputs[0]),
                                                      mRunState,
                                                      mSavedCache,
                                                      op.op_id + "." + op.outputs[0].name + ".d_qkv",
                                                      d_out.DType,
                                                      d_qkv_shape,
                                                      "flash_attention_backward");
    if (qsa && qsa_attention_backward(op, d_out, out, lse, qkv, d_qkv)) {
        store_tensor(op.outputs[0], d_qkv);
        return;
    }
    int Hq = static_cast<int>(mConfig.NumQueryHeads);
    int Hkv = static_cast<int>(mConfig.NumKeyValHeads);
    int Hs = derive_head_size(qkv, Hq, Hkv, static_cast<int>(mConfig.head_size()));
    // Same Hq/Hkv resolution as forward: per-layer dims plus tensor-shape
    // reconciliation (Gemma4 k_eq_v fewer-KV layers, Laguna per-layer query
    // head counts).
    resolve_attn_head_dims(mRunState.runtime_config(), op_layer_idx(op), qkv, Hq, Hkv, Hs);

    const int layer_idx = op_layer_idx(op);

    int window_size = op.attrs.window_size;
    if (window_size <= 0 && mConfig.use_sliding_window && mConfig.is_sliding_layer(layer_idx)) {
        window_size = mConfig.sliding_window_size;
    }

    AttentionParams params;
    params.B = static_cast<int>(mB);
    params.T = static_cast<int>(mT);
    params.Hq = Hq;
    params.Hkv = Hkv;
    params.Hs = Hs;
    params.window_size = window_size;
    params.softmax_scale = op.attrs.softmax_scale;
    params.causal = op.attrs.causal;
    params.dtype = qkv.DType;
    params.qkv = qkv;
    params.out = out;
    params.lse = lse;
    params.sinks = sinks;
    params.d_out = d_out;
    params.d_qkv = d_qkv;
    params.cu_seqlens = mCuSeqlensGpu;
    params.cu_seqlens_cpu = mCuSeqlensCpu;
    params.num_docs = mNumDocs;
    params.max_doc_seqlen = mMaxDocSeqlen;
    params.total_doc_tokens = mTotalDocTokens;
    params.stream = mRunState.MainStream;
    // cuDNN's wrapper fixes the softmax scale; the parity forward honors the
    // model's explicit scale and therefore needs a backward that honors it too.
    params.cudnn_handle = mOptions.MoeRolloutParity ? nullptr : mRunState.CudnnHandle;
    params.cublas_handle = mRunState.cublas_handle();
    params.cudnn_workspace = mRunState.scratch().cudnn_workspace;
    params.run_state = &mRunState;
    params.temps = &mTemps;
    // FlashAttention varlen's default backward adds dQ partials with fp32 atomics
    // in whatever order the key blocks finish, so the same step gives different
    // gradient bits run to run (and fp8's E5M2 re-rounding amplifies one-ulp dQ
    // flips into percent-level LoRA gradient differences). The deterministic
    // kernel fixes the order -- and, with the split count chosen from the batch
    // geometry rather than the document count (backend_flash_varlen.cpp), fixes
    // it identically for a document padded alone and the same document packed
    // with others. Deterministic is the default; the atomic path is an opt-in
    // (SUROGATE_FLASH_ATTN_VARLEN_BWD_NONDETERMINISTIC=1).
    params.deterministic_bwd = std::getenv("SUROGATE_FLASH_ATTN_VARLEN_BWD_NONDETERMINISTIC") == nullptr;
    params.attn_bwd_chunks = mOptions.AttBwdChunks;
    params.sm_version = mRunState.DeviceProp.major * 10 + mRunState.DeviceProp.minor;

    if (sequence_chunk_active()) {
        ensure_chunk_cu_uploaded();
        auto& cst = chunk_attn_state(layer_idx, Hkv, Hs);
        const bool packed = mChunkPack.kv_len > 0;
        const int win_start = packed ? mChunkPack.win_start : 0;
        const std::size_t win_off = static_cast<std::size_t>(win_start) * Hkv * Hs;
        params.chunk_pos = mChunkIdx * static_cast<int>(mT) - win_start;
        params.chunk_kv_len = packed ? mChunkPack.kv_len : (mChunkIdx + 1) * static_cast<int>(mT);
        params.chunk_k_cache = cst.k + win_off;
        params.chunk_v_cache = cst.v + win_off;
        params.chunk_dk_accum = cst.dk + win_off;
        params.chunk_dv_accum = cst.dv + win_off;
        params.chunk_cu_q = mChunkCuDev;
        params.chunk_cu_k = mChunkCuDev + (packed ? (mChunkPack.num_segs + 1) : 2);
        params.chunk_num_segs = packed ? mChunkPack.num_segs : 1;
        params.chunk_max_q = packed ? mChunkPack.max_q : static_cast<int>(mT);
        params.chunk_max_k = packed ? mChunkPack.max_k : params.chunk_kv_len;
        params.chunk_append_pos = mChunkIdx * static_cast<int>(mT);
    }

    AttentionBackend& backend = AttentionBackendRegistry::instance().select(params);
    if (should_dump_flash_args()) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(mRunState.MainStream, &cap_status);
        std::cerr << "[FLASH_ARGS] phase=bwd"
                  << " ms=" << mMicroStep << " layer=" << layer_idx << " op=" << op.op_id
                  << " backend=" << backend.name() << " capture=" << static_cast<int>(cap_status) << " B=" << mB
                  << " T=" << mT << " num_docs=" << mNumDocs << " max_doc_seqlen=" << mMaxDocSeqlen
                  << " total_doc_tokens=" << mTotalDocTokens
                  << " cu_seqlens_gpu=" << static_cast<const void*>(mCuSeqlensGpu)
                  << " deterministic=" << (params.deterministic_bwd ? 1 : 0);
        if (mCuSeqlensCpu && mNumDocs >= 0) {
            const int preview = std::min(mNumDocs + 1, 8);
            std::cerr << " cu_seqlens_cpu=[";
            for (int i = 0; i < preview; ++i) {
                if (i > 0) std::cerr << ",";
                std::cerr << mCuSeqlensCpu[i];
            }
            if (mNumDocs + 1 > preview) std::cerr << ",...";
            std::cerr << "]";
        }
        std::cerr << "\n";
        dump_flash_arg_line("bwd", "d_out", op.inputs[0], d_out, mCurrentGraph, mPhaseArenas, mRunState.Stack);
        dump_flash_arg_line("bwd", "out", op.inputs[1], out, mCurrentGraph, mPhaseArenas, mRunState.Stack);
        dump_flash_arg_line("bwd", "lse", op.inputs[2], lse, mCurrentGraph, mPhaseArenas, mRunState.Stack);
        dump_flash_arg_line("bwd", "qkv", op.inputs[3], qkv, mCurrentGraph, mPhaseArenas, mRunState.Stack);
        dump_flash_arg_line("bwd", "d_qkv", op.outputs[0], d_qkv, mCurrentGraph, mPhaseArenas, mRunState.Stack);
    }
    if (env_enabled("SUROGATE_DEBUG_ATTENTION_RUNTIME")) {
        std::cerr << "[ATTN] dir=bwd"
                  << " layer=" << layer_idx << " backend=" << backend.name() << " window=" << window_size
                  << " Hq=" << Hq << " Hkv=" << Hkv << " Hs=" << Hs << " qkv_shape=" << tensor_shape_debug(qkv)
                  << " out_shape=" << tensor_shape_debug(out) << " d_out_shape=" << tensor_shape_debug(d_out)
                  << " lse_shape=" << tensor_shape_debug(lse) << " packed=" << (mCuSeqlensGpu ? 1 : 0) << std::endl;
    }
    if (should_dump_attention_layer(layer_idx)) {
        const char* dump_dir = std::getenv("SUROGATE_DEBUG_DUMP_DIR");
        debug_dump_runtime_tensor(fmt::format("attn_live.layer{}.d_out", layer_idx), d_out, dump_dir);
        debug_dump_runtime_tensor(fmt::format("attn_live.layer{}.out_bwd", layer_idx), out, dump_dir);
        debug_dump_runtime_tensor(fmt::format("attn_live.layer{}.lse_bwd", layer_idx), lse, dump_dir);
        debug_dump_runtime_tensor(fmt::format("attn_live.layer{}.qkv_bwd", layer_idx), qkv, dump_dir);
    }
    if (mOptions.MoeRolloutParity && std::string_view(backend.name()) == "flash_varlen" && mB > 1) {
        // The rollout kernels and sinks use [B,H,T]; Flash varlen consumes
        // [H,B*T], including when it synthesizes documents for a dense batch.
        auto packed_lse = mRunState.temp_alloc(ETensorDType::FP32, {Hq, mB * mT}, "rollout_lse_varlen");
        mTemps.push_back(packed_lse);
        for (long b = 0; b < mB; ++b)
            CUDA_CHECK(cudaMemcpy2DAsync(packed_lse.get<float>() + b * mT,
                                         mB * mT * sizeof(float),
                                         lse.get<float>() + b * Hq * mT,
                                         mT * sizeof(float),
                                         mT * sizeof(float),
                                         Hq,
                                         cudaMemcpyDeviceToDevice,
                                         params.stream));
        params.lse = packed_lse;
    }
    backend.backward(params);
    if (should_dump_attention_layer(layer_idx)) {
        debug_dump_runtime_tensor(
            fmt::format("attn_live.layer{}.d_qkv", layer_idx), d_qkv, std::getenv("SUROGATE_DEBUG_DUMP_DIR"));
    }

    // Under EP with dp_size=1, attention activations are replicated
    // across ranks, so the backward must produce identical dQKV per rank.
    // Flash-attention varlen GQA backward emits rank-divergent K/V
    // gradients with identical inputs; the backend advertises that via
    // ``gqa_backward_is_rank_divergent()`` and we recover here.
    if (mComm && mComm->ep_enabled() && (mComm->dp_size() == 1) && (Hq != Hkv) &&
        backend.gqa_backward_is_rank_divergent()) {
        mComm->all_reduce_avg(d_qkv, mRunState.MainStream);
    }

    // Compute ∂L/∂sinks only when the sinks param is live. In QLoRA mode
    // sinks may be offloaded, and on non-sinks-LoRA configs it isn't
    // trained — skip the gradient computation in both cases.
    const bool wants_d_sinks = op.outputs.size() > 1 && !op.outputs[1].name.empty() && sinks && sinks->Data;
    if (wants_d_sinks) {
        const std::vector<long> d_sinks_shape =
            !op.outputs[1].shape.empty() ? op.outputs[1].shape : std::vector<long>{static_cast<long>(Hq)};
        Tensor d_sinks_out = ensure_output_tensor_or_persistent(ensure_output_tensor(op.outputs[1]),
                                                                mRunState,
                                                                mSavedCache,
                                                                op.op_id + "." + op.outputs[1].name + ".d_sinks",
                                                                op.outputs[1].dtype,
                                                                d_sinks_shape,
                                                                "flash_attention_backward");

        bool accumulate = mAccumulateTensors.count(op.outputs[1].name) > 0;
        if (!accumulate && mCurrentGraph) {
            if (auto base = base_param_from_grad_kind(op.outputs[1].tensor_id, *mCurrentGraph)) {
                accumulate = mAccumulateTensors.count("d_" + *base) > 0;
            }
        }

        Tensor d_sinks_f32 =
            mRunState.temp_alloc(ETensorDType::FP32, {static_cast<long>(Hq)}, "flash_attention_d_sinks_f32");
        mTemps.push_back(d_sinks_f32);
        fill_zero(d_sinks_f32, mRunState.MainStream);

        Tensor sinks_scratch;
        Tensor& sinks_use =
            cast_sinks_to(*sinks, out.DType, Hq, mTemps, mRunState, mRunState.MainStream, sinks_scratch);

        if (out.DType == ETensorDType::BF16) {
            attention_sinks_backward(d_sinks_f32.get<float>(),
                                     out.get<nv_bfloat16>(),
                                     d_out.get<nv_bfloat16>(),
                                     lse.get<float>(),
                                     sinks_use.get<nv_bfloat16>(),
                                     static_cast<int>(mB),
                                     static_cast<int>(mT),
                                     Hq,
                                     Hs,
                                     mRunState.MainStream);
        } else if (out.DType == ETensorDType::FP32) {
            attention_sinks_backward(d_sinks_f32.get<float>(),
                                     out.get<float>(),
                                     d_out.get<float>(),
                                     lse.get<float>(),
                                     sinks_use.get<float>(),
                                     static_cast<int>(mB),
                                     static_cast<int>(mT),
                                     Hq,
                                     Hs,
                                     mRunState.MainStream);
        } else {
            throw std::logic_error("flash_attention_backward: unsupported output dtype for sinks grad");
        }

        if (d_sinks_out.DType == ETensorDType::FP32) {
            if (accumulate) {
                vector_add_sr(d_sinks_out,
                              d_sinks_out,
                              d_sinks_f32,
                              1.0f,
                              static_cast<long>(d_sinks_out.nelem()),
                              0,
                              mRunState.MainStream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_sinks_out.Data,
                                           d_sinks_f32.Data,
                                           d_sinks_out.bytes(),
                                           cudaMemcpyDeviceToDevice,
                                           mRunState.MainStream));
            }
        } else if (d_sinks_out.DType == ETensorDType::BF16) {
            Tensor d_sinks_bf16 =
                mRunState.temp_alloc(ETensorDType::BF16, {static_cast<long>(Hq)}, "flash_attention_d_sinks_bf16");
            mTemps.push_back(d_sinks_bf16);
            convert_dtype(d_sinks_bf16.get<nv_bfloat16>(),
                          d_sinks_f32.get<float>(),
                          d_sinks_f32.nelem(),
                          mRunState.MainStream);
            if (accumulate) {
                vector_add_sr(d_sinks_out,
                              d_sinks_out,
                              d_sinks_bf16,
                              1.0f,
                              static_cast<long>(d_sinks_out.nelem()),
                              0,
                              mRunState.MainStream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_sinks_out.Data,
                                           d_sinks_bf16.Data,
                                           d_sinks_out.bytes(),
                                           cudaMemcpyDeviceToDevice,
                                           mRunState.MainStream));
            }
        } else {
            throw std::logic_error("flash_attention_backward: unsupported d_sinks dtype");
        }
        store_tensor(op.outputs[1], d_sinks_out);
    }

    if (!op.outputs.empty() && !op.outputs[0].name.empty()) {
        store_tensor(op.outputs[0], d_qkv);
    }
}

namespace {

// -----------------------------------------------------------------------------
// FlashAttention backward rule
// Forward: out, lse = flash_attention(qkv)
// Backward: d_qkv = flash_attention_backward(d_out, out, lse, qkv)
// -----------------------------------------------------------------------------
std::vector<Operation> flash_attention_backward(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;

    const auto& fwd = ctx.fwd_op;
    std::string out = fwd.outputs.empty() ? "out" : fwd.outputs[0];
    std::string lse = fwd.outputs.size() > 1 ? fwd.outputs[1] : out + "_lse";
    std::string qkv = fwd.inputs.empty() ? "qkv" : fwd.inputs[0];

    AttrMap attrs = copy_attrs(fwd.attrs, {"causal", "softmax_scale", "window_size", "int_params"});

    std::vector<std::string> inputs = {ctx.d_output, saved_ref(out), saved_ref(lse), saved_ref(qkv)};
    // A QSA layer's input 1 is its block selection (no gradient), not sinks.
    const bool qsa = fwd.attrs.find("int_params") != fwd.attrs.end();
    bool has_sinks = (!qsa && fwd.inputs.size() > 1 && !fwd.inputs[1].empty());
    if (has_sinks || qsa) {
        inputs.push_back(saved_ref(fwd.inputs[1]));
    }

    std::vector<std::string> outputs;
    outputs.push_back(ctx.needs_grad(0) ? ctx.d_inputs[0] : "");
    if (has_sinks) {
        outputs.push_back(ctx.needs_grad(1) ? ctx.d_inputs[1] : "");
    }

    ops.push_back(make_operation("flash_attention_backward_" + std::to_string(ctx.op_counter++),
                                 "flash_attention_backward",
                                 "flash_attention_backward",
                                 inputs,
                                 outputs,
                                 attrs));

    return ops;
}

}  // namespace

// Upper bound on stack bytes for the FlashAttention varlen backward backend
// (the most memory-hungry of the available backends — cuDNN uses a pre-
// allocated persistent workspace, custom/sdpa are smaller). If dispatch
// picks a cheaper backend at runtime, this over-provisions — accepted
// because the bound must be safe for every backend selection.
//
// Per-layer temps allocated by FlashVarlenAttention::backward:
//   dq_accum   FP32  padded_total * Hq * Hs_rounded  (× flash_varlen_max_dq_splits)
//   dsoftmax   FP32  padded_total * Hq
//   dk_exp     BF16  total_q * Hq * Hs               (GQA only, Hq != Hkv)
//   dv_exp     BF16  total_q * Hq * Hs               (GQA only, Hq != Hkv)
// where padded_total = total_q + 128 * num_docs, Hs_rounded rounds Hs up
// to 32 (Hs <= 128) or 64 (Hs > 128). Without doc-masking at plan time we
// assume num_docs = 1; the 128-token padding is small relative to B*T.
//
// Inputs from autodiff: [d_out, out, lse, qkv, sinks?]
//   qkv shape = [B, T, Hq + 2*Hkv, Hs]
/// Forward stack bound covering the mem_eff backend's temps
/// (flash-varlen's forward has no appreciable stack temps). Called at
/// compile time regardless of which backend will be selected at run
/// time — the sizing must fit the mem_eff case so the stack arena is
/// large enough.

long flash_attention_backward_stack_bound(const CompiledOp& op, const BufferPlan& plan) {
    if (op.inputs.size() < 4 || op.inputs[3].shape.size() < 4) return 0;
    const auto& qkv_shape = op.inputs[3].shape;
    const long Hq = plan.Hq;
    const long Hkv = plan.Hkv;
    const long Hs = qkv_shape[qkv_shape.size() - 1];
    if (Hq <= 0 || Hs <= 0) return 0;

    constexpr long BF16 = 2, FP32 = 4;
    // Conservative: num_docs = 1 (pre-packing). +128 padding per doc.
    const long total_q = plan.B * plan.T;
    const long padded_total = total_q + 128;
    const long Hs_rounded = Hs <= 128 ? ((Hs + 31) / 32) * 32 : ((Hs + 63) / 64) * 64;

    // Flash-varlen's temp footprint. The deterministic backward (the default)
    // keeps one fp32 dQ accumulator per split.
    long flash_varlen_bytes = 0;
    const long dq_splits = flash_varlen_max_dq_splits(plan.B, plan.T, Hq, Hs);
    flash_varlen_bytes += align_stack_bytes(dq_splits * padded_total * Hq * Hs_rounded * FP32);  // dq_accum
    flash_varlen_bytes += align_stack_bytes(padded_total * Hq * FP32);               // dsoftmax
    if (Hq != Hkv) {
        flash_varlen_bytes += align_stack_bytes(total_q * Hq * Hs * BF16);  // dk_expanded
        flash_varlen_bytes += align_stack_bytes(total_q * Hq * Hs * BF16);  // dv_expanded
    }

    // mem_eff backward's temp footprint — fires for Hs > 256 layers
    // where flash-varlen's Hs<=256 cap rejects (and, after priority
    // upgrade, for many MHA/MQA varlen cases too). The mem_eff backend
    // allocates via rs.temp_alloc so these end up in the same stack
    // arena flash-varlen targets.
    //
    // Fwd: lse_scratch + output_accum.
    // Bwd: lse_scratch + delta + delta_dense + workspace; MQA also
    //      allocates 3 x [B*T, Hq, Hs] BF16 partial-grad scratches.
    // NOTE: the mem_eff backend allocates additional temps (dq/dk/dv
    // partials for MQA, fp32 LSE scratch, workspace) via
    // ``rs.temp_alloc`` at run time. Those are NOT accounted for here;
    // adding them pushed the plan-time graph_peak past ~7 GiB on
    // Gemma4-E2B, which in turn tripped a ~9.5 GiB single-cudaMalloc
    // allocation failure under force-capture when the caching
    // allocator was already fragmented from the model weights. The
    // runtime safety margin inside ``required_stack_bytes`` covers the
    // unaccounted mem_eff temps in practice. See
    // design/capture-safe-runtime-plan.md for the open memory-budget
    // follow-up.
    // QSA (Qwen4): sparse windows run their own backward instead (ops/qwen4_qsa.cpp).
    if (op.attrs.int_params.size() == 2 && op.attrs.int_params[1] > 0) {
        const long qsa = qsa::attention_backward_stack_bound(total_q, Hq, Hkv, Hs,
                                                             static_cast<int>(op.attrs.int_params[0]),
                                                             static_cast<int>(op.attrs.int_params[1]));
        return std::max(flash_varlen_bytes, qsa);
    }
    return flash_varlen_bytes;
}

}  // namespace dsl

REGISTER_AUTODIFF("flash_attention", ::dsl::flash_attention_backward);
REGISTER_AUTODIFF("flash_attention_qkv", ::dsl::flash_attention_backward);
REGISTER_STACK_BOUND("flash_attention_backward", FlashAttentionBackward, ::dsl::flash_attention_backward_stack_bound);

// ---------------------------------------------------------------------------
// Shape signatures (Phase 2c)
// ---------------------------------------------------------------------------
namespace dsl {
namespace shape_checker {
namespace {

// ------------------------------------------------------------------------
// FlashAttention
// ------------------------------------------------------------------------
const int _flash_attention_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "flash_attention";
    sig.min_inputs = 1;
    sig.max_inputs = 2;
    sig.min_outputs = 2;
    sig.max_outputs = 2;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap& attrs,
                       const ShapeEnv& env) -> std::optional<ShapeValidationError> {
        const auto& qkv = inputs[0];
        const auto& out = outputs[0];

        if (qkv.size() < 3 || qkv.size() > 4) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "flash_attention: qkv has rank " << qkv.size() << " but expected 3 or 4";
            err.message = oss.str();
            return std::make_optional(err);
        }

        if (inputs.size() > 1 && attrs.find("int_params") == attrs.end()) {
            const auto& sinks = inputs[1];
            if (!sinks.empty() && sinks.size() != 1) {
                ShapeValidationError err;
                err.message = "flash_attention: sinks must be 1D [Hq]";
                return std::make_optional(err);
            }
        }

        if (out.empty()) {
            return std::optional<ShapeValidationError>();
        }

        if (out.size() != qkv.size()) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "flash_attention: out has rank " << out.size() << " but expected " << qkv.size() << " (same as qkv)";
            err.message = oss.str();
            return std::make_optional(err);
        }

        if (qkv.size() >= 2 && out.size() >= 2) {
            if (qkv[0] != out[0] || qkv[1] != out[1]) {
                ShapeValidationError err;
                std::ostringstream oss;
                oss << "flash_attention: out batch dims [" << out[0] << "," << out[1] << "] don't match qkv [" << qkv[0]
                    << "," << qkv[1] << "]";
                err.message = oss.str();
                return std::make_optional(err);
            }
        }

        return std::optional<ShapeValidationError>();
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();

// ------------------------------------------------------------------------
// FlashAttentionBackward
// ------------------------------------------------------------------------
const int _flash_attention_backward_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "flash_attention_backward";
    sig.min_inputs = 4;
    sig.max_inputs = 5;
    sig.min_outputs = 1;
    sig.max_outputs = 2;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap& attrs,
                       const ShapeEnv& env) -> std::optional<ShapeValidationError> {
        const auto& d_out = inputs[0];
        const auto& qkv = inputs[3];
        const auto& d_qkv = outputs[0];

        if (!d_qkv.empty()) {
            if (auto err = validators::check_same_numel(d_qkv, qkv, "d_qkv", "qkv", "flash_attention_backward")) {
                return err;
            }
        }

        if (!qkv.empty() && (qkv.size() < 3 || qkv.size() > 4)) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "flash_attention_backward: qkv has rank " << qkv.size() << " but expected 3 or 4";
            err.message = oss.str();
            return std::make_optional(err);
        }

        if (inputs.size() > 4 && outputs.size() > 1) {
            const auto& d_sinks = outputs[1];
            if (!d_sinks.empty() && d_sinks.size() != 1) {
                ShapeValidationError err;
                err.message = "flash_attention_backward: d_sinks must be 1D [Hq]";
                return std::make_optional(err);
            }
        }

        return std::optional<ShapeValidationError>();
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();

}  // namespace
}  // namespace shape_checker
}  // namespace dsl
