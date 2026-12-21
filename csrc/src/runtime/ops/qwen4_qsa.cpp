// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 QSA sparse attention in training: the full-attention layers attend, as the serving engine does, only to the
// blocks of 4 positions their indexer selects once a query sees more than top_k + block - 1 positions.
//
// qsa_select (no gradient; the indexer is frozen and the selection is discrete)
//   inputs : x [B, T, C] (the attention input), index_qk [(heads + 1) * head_dim, C] BF16 (query rows, then the
//            key rows; the checkpoint's index_qk_proj), q_norm / k_norm [head_dim] BF16 (zero-centred; folded to
//            FP32 1 + w as the engine stores them), position_ids [3 (or 4), B, T] INT32
//   outputs: blocks [B, T, top_k / block + 1] INT32, the blocks each row attends to, ascending, -1 padded
//   int_params: heads, head_dim, top_k, block, rotary_dim, rope_theta, mrope sections (temporal, height, width)
// The arithmetic is the engine's (kernels/qwen4_qsa.cu); the projections run through cuBLASLt with the engine's
// matmul description and heuristic, so the same input gives the same BF16 keys and queries. Block keys of earlier
// windows of a chunked row are carried in ChunkQsaState (saved / restored with the other chunk states).
//
// flash_attention with int_params = [top_k, block] and the blocks as input 1: a window whose prefix (its own rows
// included) is within top_k + block - 1 positions runs the dense flash path unchanged (the selection is then the
// identity); a longer one runs the sparse kernels (Triton, surogate/kernels/triton/qwen4_qsa.py): out / lse over the
// selected keys, and a deterministic backward (dQ per row tile, dK / dV per key tile added once into the FP32
// prefix accumulators, the window's own rows emitted as the dense kv-prefix path does).
//
// NemoChonk-Nano's DSA (ops/nemochonk_dsa.cpp) shares the route and the sparse attention with block = 1: its
// selection lists single positions (top_k of them, -1 padded to top_k + 1), and its fallbacks answer to
// SUROGATE_TRAIN_DSA.
#include "runtime/ops/qwen4_qsa.h"

#include "runtime/executor/compiled_ops.h"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "kernels/kernels.h"
#include "runtime/attention/attention_kernels.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/buffer_plan.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/executor/op_registry.h"
#include "utilities/dtype.h"
#include "utilities/utils.h"

namespace dsl {

namespace {

enum ParamIndex { kHeads, kHeadDim, kTopK, kBlock, kRotaryDim, kRopeTheta, kMropeT, kMropeH, kMropeW, kCount };

struct Geometry {
    int heads = 0, head_dim = 0, top_k = 0, block = 0, rotary_dim = 0;
    float theta = 0.0F;
    int height_pairs = 0, width_pairs = 0;
    float eps = 1e-6F;
};

Geometry geometry(const CompiledOp& op) {
    const auto& p = op.attrs.int_params;
    if (p.size() != kCount) throw std::runtime_error("qsa_select: int_params must hold 9 values");
    Geometry g;
    g.heads = static_cast<int>(p[kHeads]);
    g.head_dim = static_cast<int>(p[kHeadDim]);
    g.top_k = static_cast<int>(p[kTopK]);
    g.block = static_cast<int>(p[kBlock]);
    g.rotary_dim = static_cast<int>(p[kRotaryDim]);
    g.theta = static_cast<float>(p[kRopeTheta]);
    g.height_pairs = static_cast<int>(p[kMropeH]);
    g.width_pairs = static_cast<int>(p[kMropeW]);
    g.eps = op.attrs.eps;
    return g;
}

/// The longest row the sparse route takes (the served context); the stack bounds are sized for it.
constexpr long kMaxHistory = 262144;

/// The kernels' indexer geometry (the model builds the dense graph for any other, surogate/dsl/models/qwen4_exp.py).
void validate(const Geometry& g) {
    if (g.head_dim != 128 || g.block != 4 || (g.heads != 4 && g.heads != 8) || g.top_k % g.block != 0) {
        throw std::runtime_error(fmt::format("qsa_select: unsupported indexer geometry (heads {}, head_dim {}, block {}, "
                                             "top_k {})", g.heads, g.head_dim, g.block, g.top_k));
    }
}

/// A window past the dense budget in a layout the sparse path does not cover. SUROGATE_TRAIN_QSA=1 (Qwen4's QSA,
/// blocks of 4) or SUROGATE_TRAIN_DSA=1 (NemoChonk-Nano's DSA, block 1) asks for the served attention everywhere: an
/// error. Otherwise the window attends densely (the trainer's attention without the indexer), said once per layout per
/// process.
void dense_fallback(const char* layout, long limit, int block) {
    const bool dsa = block == 1;
    const char* name = dsa ? "DSA" : "QSA";
    const char* var = dsa ? "SUROGATE_TRAIN_DSA" : "SUROGATE_TRAIN_QSA";
    const char* env = std::getenv(var);
    if (env != nullptr && std::strcmp(env, "1") == 0) {
        throw std::runtime_error(fmt::format("{}: {} past {} positions have no sparse attention in training ({}=1)",
                                             name, layout, limit, var));
    }
    static std::mutex mutex;
    static std::set<std::string> said;
    const std::lock_guard<std::mutex> lock(mutex);
    if (said.insert(std::string(name) + layout).second) {
        std::fprintf(stderr,
                     "[surogate] %s: %s past %ld positions attend densely; the served model attends sparsely there "
                     "(%s=1 makes this an error)\n",
                     name, layout, limit, var);
    }
}

/// The serving engine's BF16 cuBLASLt projection (serve ops/linear/bf16/bf16_cublaslt.cpp): out [tokens, rows] =
/// x [tokens, k] . weight [rows, k]^T, FP32 compute, the first heuristic answer under a 32 MiB workspace, cached per
/// device and shape (a workspace per device and stream).
class EngineGemm {
public:
    void run(cublasLtHandle_t handle, const void* weight, int rows, int k, const void* x, int tokens, void* out,
             cudaStream_t stream) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone) {
            throw std::runtime_error("qsa_select: the indexer projection cannot run under stream capture");
        }
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        void* ws = nullptr;
        const Plan* plan = nullptr;
        {
            // The lock covers the caches only (map entries stay where they are), never the launch.
            std::lock_guard<std::mutex> lock(mMutex);
            void*& slot = mWorkspace[{device, stream}];
            // Stream-ordered, once per device and stream (a plain cudaMalloc takes the driver lock mid-dispatch: see
            // chunk_attn_state); one workspace per stream, so launches on different streams never share it.
            if (slot == nullptr) CUDA_CHECK(cudaMallocAsync(&slot, kWorkspaceBytes, stream));
            ws = slot;
            plan = &plan_for(handle, device, rows, k, tokens);
        }
        const float alpha = 1.0F, beta = 0.0F;
        check(cublasLtMatmul(handle, plan->op, &alpha, weight, plan->a, x, plan->b, &beta, out, plan->c, out, plan->c,
                             &plan->algo, ws, kWorkspaceBytes, stream),
              "matmul");
    }

private:
    static constexpr std::size_t kWorkspaceBytes = 32u << 20;
    struct Plan {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };
    static void check(cublasStatus_t status, const char* what) {
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(fmt::format("qsa_select: cuBLASLt {} failed ({})", what, static_cast<int>(status)));
        }
    }
    const Plan& plan_for(cublasLtHandle_t handle, int device, int rows, int k, int tokens) {
        const auto key = std::make_tuple(device, rows, k, tokens);
        if (auto it = mPlans.find(key); it != mPlans.end()) return it->second;
        Plan plan;
        check(cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
        const cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), "transa");
        check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), "transb");
        check(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_16BF, k, rows, k), "a");
        check(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_16BF, k, tokens, k), "b");
        check(cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_16BF, rows, tokens, rows), "c");
        cublasLtMatmulPreference_t preference = nullptr;
        check(cublasLtMatmulPreferenceCreate(&preference), "preference");
        const std::size_t workspace_bytes = kWorkspaceBytes;
        check(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &workspace_bytes, sizeof(workspace_bytes)),
              "workspace");
        cublasLtMatmulHeuristicResult_t result{};
        int found = 0;
        check(cublasLtMatmulAlgoGetHeuristic(handle, plan.op, plan.a, plan.b, plan.c, plan.c, preference, 1, &result,
                                             &found),
              "heuristic");
        cublasLtMatmulPreferenceDestroy(preference);
        if (found == 0) throw std::runtime_error("qsa_select: cuBLASLt offered no algorithm");
        plan.algo = result.algo;
        return mPlans.emplace(key, plan).first->second;
    }
    std::mutex mMutex;
    std::map<std::pair<int, cudaStream_t>, void*> mWorkspace;
    std::map<std::tuple<int, int, int, int>, Plan> mPlans;
};

EngineGemm& engine_gemm() {
    static EngineGemm gemm;
    return gemm;
}

/// RoPE positions of the window (position_ids [planes, B, T]; a 4-plane layout carries a text plane first).
Qwen4QsaRope rope_of(const Tensor& pos_ids, const Geometry& g, long B, long T) {
    Qwen4QsaRope r;
    const int* p = pos_ids.get<int>();
    int planes = pos_ids.Rank == 3 ? static_cast<int>(pos_ids.Sizes[0]) : 1;
    if (planes == 4) {
        p += B * T;
        planes = 3;
    }
    r.positions = p;
    r.axis_stride = B * T;
    r.axes = planes == 3 ? 3 : 1;
    r.rotary_dim = g.rotary_dim;
    r.theta = g.theta;
    r.height_pairs = g.height_pairs;
    r.width_pairs = g.width_pairs;
    return r;
}


/// Carves 256-byte aligned buffers out of one workspace (or, with a null base, measures it).
class Carve {
public:
    explicit Carve(std::byte* base) : mBase(base) {}
    template <typename T>
    T* take(std::size_t count) {
        const std::size_t at = mBytes;
        mBytes += (count * sizeof(T) + 255) / 256 * 256;
        return mBase ? reinterpret_cast<T*>(mBase + at) : nullptr;
    }
    [[nodiscard]] std::size_t bytes() const { return mBytes; }

private:
    std::byte* mBase;
    std::size_t mBytes = 0;
};

struct SelectBuffers {
    std::uint32_t* mask;
    nv_bfloat16* queries;
    float* scores;
};

SelectBuffers carve_select(Carve& c, const qsa::SelectArgs& a) {
    const int words = qwen4_qsa_mask_words(a.kv_len);
    SelectBuffers b{};
    b.mask = c.take<std::uint32_t>(static_cast<std::size_t>(a.rows) * words);
    b.queries = a.raw_queries ? c.take<nv_bfloat16>(static_cast<std::size_t>(a.rows) * a.heads * 128) : nullptr;
    b.scores = c.take<float>(qwen4_qsa_select_scratch_floats(a.rows, a.kv_len));
    return b;
}

struct AttentionBuffers {
    std::uint32_t* mask;
    int* lists;
    int* counts;
    int* row_lists;
    int* row_offsets;
    int* row_counts;
    float* delta;
    int words, width, list_stride, tiles, key_tiles;
};

AttentionBuffers carve_attention(Carve& c, const Qwen4QsaKernels& kernels, const qsa::AttentionArgs& a, bool backward) {
    AttentionBuffers b{};
    b.words = sparse_attention_mask_words(a.kv_len, a.block);
    b.width = a.top_k / a.block + 1;  // the budget and the open tail
    const int R = kernels.tile_rows();
    const int blocks = (a.kv_len + a.block - 1) / a.block;
    b.list_stride = std::min(blocks, R * b.width);
    b.tiles = (a.T + R - 1) / R;
    b.key_tiles = (a.kv_len + kernels.key_tile() - 1) / kernels.key_tile();
    b.mask = c.take<std::uint32_t>(static_cast<std::size_t>(a.T) * b.words);
    b.lists = c.take<int>(static_cast<std::size_t>(b.tiles) * b.list_stride);
    b.counts = c.take<int>(b.tiles);
    if (backward) {
        b.row_lists = c.take<int>(static_cast<std::size_t>(a.T) * b.width);
        b.row_offsets = c.take<int>(static_cast<std::size_t>(b.key_tiles) + 1);
        b.row_counts = c.take<int>(b.key_tiles);
        b.delta = c.take<float>(static_cast<std::size_t>(a.Hq) * a.T);
    }
    return b;
}

Qwen4QsaKernels::Args kernel_args(const qsa::AttentionArgs& a, const AttentionBuffers& b) {
    Qwen4QsaKernels::Args k;
    k.qkv = a.qkv;
    k.k = a.k;
    k.v = a.v;
    k.kv_stride = a.kv_stride;
    k.mask = b.mask;
    k.mask_stride = b.words;
    k.heads = a.Hq;
    k.kv_heads = a.Hkv;
    k.head_dim = a.Hs;
    k.T = a.T;
    k.p0 = a.p0;
    k.kv_len = a.kv_len;
    k.block = a.block;
    k.scale = a.scale;
    return k;
}

void tile_lists(const qsa::AttentionArgs& a, const AttentionBuffers& b, int tile_rows, cudaStream_t stream) {
    qwen4_qsa_lists_to_mask(b.mask, b.words, b.words, a.selected, b.width, a.T, stream);
    qwen4_qsa_tile_union(b.lists, b.list_stride, b.counts, b.mask, b.words, b.words, a.T, tile_rows, stream);
}

}  // namespace

namespace qsa {

void project(cublasLtHandle_t handle, const nv_bfloat16* weight, int rows, int k, const void* x, int tokens, void* out,
             cudaStream_t stream) {
    engine_gemm().run(handle, weight, rows, k, x, tokens, out, stream);
}

std::size_t select_workspace_bytes(const SelectArgs& a) {
    Carve c(nullptr);
    carve_select(c, a);
    return c.bytes();
}

void select(const SelectArgs& a, int* selected, std::byte* workspace, cudaStream_t stream) {
    if (a.p0 + a.rows > a.kv_len || a.top_k % a.block != 0) {
        throw std::runtime_error("qsa::select: rows past the history, or a budget that is not whole blocks");
    }
    Carve c(workspace);
    const SelectBuffers b = carve_select(c, a);
    const int words = qwen4_qsa_mask_words(a.kv_len);
    const nv_bfloat16* queries = a.queries;
    if (a.raw_queries) {
        qwen4_qsa_queries(b.queries, a.queries, a.rows, a.heads, a.q_gain, a.eps, a.rope, stream);
        queries = b.queries;
    }
    qwen4_qsa_select(b.mask, words, queries, a.heads, a.block_keys, a.rows, a.p0, a.kv_len, a.top_k / a.block,
                     b.scores, stream);
    qwen4_qsa_mask_to_lists(selected, a.top_k / a.block + 1, b.mask, words, words, a.rows, stream);
}

std::size_t attention_workspace_bytes(const Qwen4QsaKernels& kernels, const AttentionArgs& a, bool backward) {
    Carve c(nullptr);
    carve_attention(c, kernels, a, backward);
    return c.bytes();
}

void attention_forward(const Qwen4QsaKernels& kernels, const AttentionArgs& a, void* out, void* lse,
                       std::byte* workspace, cudaStream_t stream) {
    Carve c(workspace);
    const AttentionBuffers b = carve_attention(c, kernels, a, false);
    tile_lists(a, b, kernels.tile_rows(), stream);
    kernels.forward(kernel_args(a, b), b.lists, b.counts, b.list_stride, out, lse, stream);
}

void attention_backward(const Qwen4QsaKernels& kernels, const AttentionArgs& a, const void* out, const void* d_out,
                        const void* lse, void* dqkv, float* dk_accum, float* dv_accum, std::byte* workspace,
                        cudaStream_t stream) {
    Carve c(workspace);
    const AttentionBuffers b = carve_attention(c, kernels, a, true);
    tile_lists(a, b, kernels.tile_rows(), stream);
    qwen4_qsa_key_tile_rows(b.row_lists, b.row_offsets, b.row_counts, b.mask, b.words, a.T, b.key_tiles,
                            kernels.key_tile() / a.block, stream);
    kernels.backward(kernel_args(a, b), b.lists, b.counts, b.list_stride, b.row_lists, b.row_offsets, b.row_counts,
                     b.key_tiles, out, d_out, lse, b.delta, dqkv, dk_accum, dv_accum, stream);
    emit_chunk_dkv(static_cast<nv_bfloat16*>(dqkv), dk_accum, dv_accum, a.p0, a.T, a.Hq, a.Hkv, a.Hs, stream);
}

long attention_backward_stack_bound(long rows, long hq, long hkv, long hs, int top_k, int block) {
    constexpr long kHistory = kMaxHistory;
    const long width = top_k / block + 1;
    const long words = sparse_attention_mask_words(static_cast<int>(kHistory), block);
    const auto carved = [](long bytes) { return (bytes + 255) / 256 * 256; };
    // mask, tile lists (at most a row's width per row), tile counts, row lists, key-tile offsets / counts (at most
    // one tile per key), delta: carve_attention's buffers at their largest.
    const long workspace = carved(rows * words * 4) + 2 * carved(rows * width * 4) + carved(rows * 4) +
                           2 * carved((kHistory + 1) * 4) + carved(hq * rows * 4);
    return align_stack_bytes(workspace) + 2 * align_stack_bytes(rows * hkv * hs * 4);
}

}  // namespace qsa

CompiledExecutor::QsaRoute CompiledExecutor::qsa_route(int top_k, int block) {
    QsaRoute r;
    const long limit = static_cast<long>(top_k) + block - 1;  // the selection is the identity up to here
    const bool chunk = sequence_chunk_active();
    r.p0 = chunk ? static_cast<long>(mChunkIdx) * mT : 0;
    r.kv_len = r.p0 + mT;
    if (mExecutionRequest && mExecutionRequest->decoding()) {
        long longest = 0;
        for (int row = 0; row < mB; ++row)
            longest = std::max<long>(longest, mExecutionRequest->decode_state(row)->length + mT);
        if (longest > limit) dense_fallback("in-process decoding steps", limit, block);
        return r;
    }
    const long total = chunk ? static_cast<long>(mChunkCount) * mT : mT;
    if (total <= limit) return r;  // every window attends densely; no block key is ever read
    // Row-level layouts the sparse route does not cover.
    const char* uncovered = total > kMaxHistory           ? "rows of more than 262,144 positions"
                            : mB != 1                     ? "micro-batches of several rows"
                            : mT % block != 0             ? "windows whose length is not a multiple of the indexer block"
                            : mOptions.MoeRolloutParity   ? "rollout-parity forwards"
                                                          : nullptr;
    // Packed documents: each is its own sequence, so dense attention is the served function while every document
    // (a padding segment included) is within the budget. A chunk's document geometry is set for unpacked rows too
    // (one segment from position 0); only several segments, or a document that started after position 0, pack it.
    const bool packed = (mCuSeqlensGpu != nullptr && mNumDocs > 1) ||
                        (chunk && mChunkPack.kv_len > 0 && (mChunkPack.num_segs > 1 || mChunkPack.win_start > 0));
    if (packed) {
        const long longest = chunk && mChunkPack.kv_len > 0 ? mChunkPack.max_k : mMaxDocSeqlen;
        if (longest > limit) {
            dense_fallback(uncovered ? uncovered : "packed documents (padding segments included)", limit, block);
        }
        // A packed window of a row the route covers still keeps its block keys: then every window before a sparse
        // one has folded its keys in this row, whatever the positions.
        r.fold = chunk && uncovered == nullptr;
        return r;
    }
    if (uncovered != nullptr) {
        dense_fallback(uncovered, limit, block);
        return r;
    }
    r.fold = true;
    r.sparse = r.kv_len > limit;
    return r;
}

void CompiledExecutor::dispatch_qsa_select(const CompiledOp& op) {
    Tensor& x = resolve_tensor(op.inputs[0]);
    Tensor& weight = resolve_tensor(op.inputs[1]);
    Tensor& q_norm = resolve_tensor(op.inputs[2]);
    Tensor& k_norm = resolve_tensor(op.inputs[3]);
    Tensor& pos_ids = resolve_tensor(op.inputs[4]);
    const Geometry g = geometry(op);
    const long B = mB, T = mT;
    const long C = static_cast<long>(x.nelem()) / (B * T);
    cudaStream_t stream = mRunState.MainStream;
    // The selection [B, T, top_k / block + 1] (INT32). A custom op's output slot may come without its shape or dtype:
    // then it is a stack temporary like qwen4_ple's rows (the saves keep what the backward needs).
    const int width = g.top_k / g.block + 1;
    Tensor selected = ensure_output_tensor(op.outputs[0]);
    if (selected.DType != ETensorDType::INT32 || static_cast<long>(selected.nelem()) != B * T * width) {
        selected = mRunState.temp_alloc(ETensorDType::INT32, {B, T, static_cast<long>(width)}, "qsa_blocks");
        mTemps.push_back(selected);
    }
    store_tensor(op.outputs[0], selected);

    const QsaRoute route = qsa_route(g.top_k, g.block);
    if (!route.fold) return;  // dense attention: the selection is not read
    validate(g);
    if (x.DType != ETensorDType::BF16 || weight.DType != ETensorDType::BF16 || q_norm.DType != ETensorDType::BF16 ||
        k_norm.DType != ETensorDType::BF16 ||
        static_cast<long>(weight.nelem()) != static_cast<long>(g.heads + 1) * g.head_dim * C ||
        static_cast<long>(q_norm.nelem()) != g.head_dim || static_cast<long>(k_norm.nelem()) != g.head_dim) {
        throw std::runtime_error("qsa_select: x, index_qk and the norms must be BF16 with index_qk [(heads + 1) * 128, "
                                 "C] and the norms [128]");
    }
    if (C % 8 != 0) throw std::runtime_error("qsa_select: the hidden size must be a multiple of 8 (cuBLASLt rows)");
    if (pos_ids.DType != ETensorDType::INT32) throw std::runtime_error("qsa_select: position_ids must be INT32");
    const bool chunk = sequence_chunk_active();
    const long p0 = route.p0;
    const long kv_len = route.kv_len;
    const Qwen4QsaRope rope = rope_of(pos_ids, g, B, T);
    const nv_bfloat16* w_query = weight.get<nv_bfloat16>();
    const nv_bfloat16* w_key = w_query + static_cast<long>(g.heads) * g.head_dim * C;

    Tensor gains = mRunState.temp_alloc(ETensorDType::FP32, {2, g.head_dim}, "qsa_gains");
    qwen4_qsa_unit_offset_gain(gains.get<float>(), q_norm.get<nv_bfloat16>(), g.head_dim, stream);
    qwen4_qsa_unit_offset_gain(gains.get<float>() + g.head_dim, k_norm.get<nv_bfloat16>(), g.head_dim, stream);
    const float* q_gain = gains.get<float>();
    const float* k_gain = gains.get<float>() + g.head_dim;

    // Raw keys of the window -> this window's block keys (kept for the windows after it).
    Tensor raw_keys = mRunState.temp_alloc(ETensorDType::BF16, {T, g.head_dim}, "qsa_raw_keys");
    engine_gemm().run(mRunState.CublasLtHandle, w_key, g.head_dim, static_cast<int>(C), x.Data,
                      static_cast<int>(T), raw_keys.Data, stream);
    Tensor local_keys;
    nv_bfloat16* block_keys = nullptr;  // every block from position 0
    if (chunk) {
        auto& st = chunk_qsa_state(op_layer_idx(op), static_cast<std::size_t>(T / g.block) * g.head_dim);
        block_keys = st.keys;
        qwen4_qsa_fold_blocks(st.keys + static_cast<std::size_t>(mChunkIdx) * st.window_elems,
                              raw_keys.get<nv_bfloat16>(), static_cast<int>(T), k_gain, g.eps, rope, stream);
    } else {
        local_keys = mRunState.temp_alloc(ETensorDType::BF16, {T / g.block, g.head_dim}, "qsa_block_keys");
        block_keys = local_keys.get<nv_bfloat16>();
        qwen4_qsa_fold_blocks(block_keys, raw_keys.get<nv_bfloat16>(), static_cast<int>(T), k_gain, g.eps, rope,
                              stream);
    }

    if (route.sparse) {
        Tensor raw_queries = mRunState.temp_alloc(ETensorDType::BF16, {T, g.heads * g.head_dim}, "qsa_raw_queries");
        engine_gemm().run(mRunState.CublasLtHandle, w_query, g.heads * g.head_dim, static_cast<int>(C), x.Data,
                          static_cast<int>(T), raw_queries.Data, stream);
        qsa::SelectArgs a;
        a.queries = raw_queries.get<nv_bfloat16>();
        a.raw_queries = true;
        a.q_gain = q_gain;
        a.eps = g.eps;
        a.rope = rope;
        a.block_keys = block_keys;
        a.rows = static_cast<int>(T);
        a.p0 = static_cast<int>(p0);
        a.kv_len = static_cast<int>(kv_len);
        a.heads = g.heads;
        a.top_k = g.top_k;
        a.block = g.block;
        Tensor ws = mRunState.temp_alloc(ETensorDType::BYTE, {static_cast<long>(qsa::select_workspace_bytes(a))},
                                         "qsa_select_workspace");
        qsa::select(a, selected.get<int>(), ws.Data, stream);
        mRunState.temp_free(ws);
        mRunState.temp_free(raw_queries);
    }
    if (local_keys.Data) mRunState.temp_free(local_keys);
    mRunState.temp_free(raw_keys);
    mRunState.temp_free(gains);
}

namespace {

/// flash_attention's QSA marker: int_params = [top_k, block].
std::pair<int, int> qsa_budget(const CompiledOp& op) {
    const auto& p = op.attrs.int_params;
    if (p.size() != 2) throw std::runtime_error("flash_attention: QSA int_params must be [top_k, block]");
    return {static_cast<int>(p[0]), static_cast<int>(p[1])};
}

}  // namespace

bool CompiledExecutor::qsa_attention_forward(const CompiledOp& op, const Tensor& qkv, Tensor& out, Tensor& lse) {
    const bool chunk = sequence_chunk_active();
    const auto [top_k, block] = qsa_budget(op);
    const QsaRoute w = qsa_route(top_k, block);  // the route qsa_select took for this window
    if (!w.sparse) return false;
    if (qkv.DType != ETensorDType::BF16) throw std::runtime_error("flash_attention (QSA): sparse windows need BF16 QKV");
    int Hq = static_cast<int>(mConfig.NumQueryHeads);
    int Hkv = static_cast<int>(mConfig.NumKeyValHeads);
    int Hs = derive_head_size(qkv, Hq, Hkv, static_cast<int>(mConfig.head_size()));
    const int layer = op_layer_idx(op);
    resolve_attn_head_dims(mRunState.runtime_config(), layer, qkv, Hq, Hkv, Hs);
    cudaStream_t stream = mRunState.MainStream;

    qsa::AttentionArgs a;
    a.qkv = qkv.Data;
    if (chunk) {
        auto& cst = chunk_attn_state(layer, Hkv, Hs);
        // Idempotent: the re-forward before a window's backward writes the same rows again.
        append_kv_to_cache(cst.k, cst.v, qkv.get<nv_bfloat16>(), static_cast<int>(w.p0), static_cast<int>(mT), Hq,
                           Hkv, Hs, stream);
        a.k = cst.k;
        a.v = cst.v;
        a.kv_stride = Hkv * Hs;
    } else {
        a.k = qkv.get<nv_bfloat16>() + static_cast<long>(Hq) * Hs;
        a.v = qkv.get<nv_bfloat16>() + static_cast<long>(Hq + Hkv) * Hs;
        a.kv_stride = (Hq + 2 * Hkv) * Hs;
    }
    const Tensor& selected = resolve_tensor(op.inputs[1]);
    a.selected = selected.get<int>();
    a.T = static_cast<int>(mT);
    a.p0 = static_cast<int>(w.p0);
    a.kv_len = static_cast<int>(w.kv_len);
    a.Hq = Hq;
    a.Hkv = Hkv;
    a.Hs = Hs;
    a.top_k = top_k;
    a.block = block;
    a.scale = op.attrs.softmax_scale != 0.0F ? op.attrs.softmax_scale : 1.0F / std::sqrt(static_cast<float>(Hs));
    if (selected.DType != ETensorDType::INT32 ||
        static_cast<long>(selected.nelem()) != static_cast<long>(a.T) * (a.top_k / a.block + 1)) {
        throw std::runtime_error("flash_attention (QSA): the selection is not INT32 [B, T, top_k / block + 1]");
    }
    Tensor ws = mRunState.temp_alloc(
        ETensorDType::BYTE, {static_cast<long>(qsa::attention_workspace_bytes(mQsaKernels, a, false))},
        "qsa_attention_workspace");
    qsa::attention_forward(mQsaKernels, a, out.Data, lse.Data, ws.Data, stream);
    mRunState.temp_free(ws);
    return true;
}

bool CompiledExecutor::qsa_attention_backward(const CompiledOp& op, const Tensor& d_out, const Tensor& out,
                                              const Tensor& lse, const Tensor& qkv, Tensor& d_qkv) {
    const bool chunk = sequence_chunk_active();
    const auto [top_k, block] = qsa_budget(op);
    const QsaRoute w = qsa_route(top_k, block);
    if (!w.sparse) return false;
    if (qkv.DType != ETensorDType::BF16 || d_out.DType != ETensorDType::BF16 || d_qkv.DType != ETensorDType::BF16) {
        throw std::runtime_error("flash_attention (QSA): sparse windows need BF16 QKV and gradients");
    }
    if (op.inputs.size() < 5) throw std::runtime_error("flash_attention_backward (QSA): the selection input is missing");
    int Hq = static_cast<int>(mConfig.NumQueryHeads);
    int Hkv = static_cast<int>(mConfig.NumKeyValHeads);
    int Hs = derive_head_size(qkv, Hq, Hkv, static_cast<int>(mConfig.head_size()));
    const int layer = op_layer_idx(op);
    resolve_attn_head_dims(mRunState.runtime_config(), layer, qkv, Hq, Hkv, Hs);
    cudaStream_t stream = mRunState.MainStream;
    const long T = mT;

    qsa::AttentionArgs a;
    a.qkv = qkv.Data;
    float* dk_accum = nullptr;
    float* dv_accum = nullptr;
    Tensor local_dk, local_dv;
    if (chunk) {
        auto& cst = chunk_attn_state(layer, Hkv, Hs);
        a.k = cst.k;
        a.v = cst.v;
        a.kv_stride = Hkv * Hs;
        dk_accum = cst.dk;
        dv_accum = cst.dv;
    } else {
        a.k = qkv.get<nv_bfloat16>() + static_cast<long>(Hq) * Hs;
        a.v = qkv.get<nv_bfloat16>() + static_cast<long>(Hq + Hkv) * Hs;
        a.kv_stride = (Hq + 2 * Hkv) * Hs;
        local_dk = mRunState.temp_alloc(ETensorDType::FP32, {T, Hkv, Hs}, "qsa_dk");
        local_dv = mRunState.temp_alloc(ETensorDType::FP32, {T, Hkv, Hs}, "qsa_dv");
        CUDA_CHECK(cudaMemsetAsync(local_dk.Data, 0, local_dk.bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(local_dv.Data, 0, local_dv.bytes(), stream));
        dk_accum = local_dk.get<float>();
        dv_accum = local_dv.get<float>();
    }
    const Tensor& selected = resolve_tensor(op.inputs[4]);
    a.selected = selected.get<int>();
    a.T = static_cast<int>(T);
    a.p0 = static_cast<int>(w.p0);
    a.kv_len = static_cast<int>(w.kv_len);
    a.Hq = Hq;
    a.Hkv = Hkv;
    a.Hs = Hs;
    a.top_k = top_k;
    a.block = block;
    a.scale = op.attrs.softmax_scale != 0.0F ? op.attrs.softmax_scale : 1.0F / std::sqrt(static_cast<float>(Hs));
    if (selected.DType != ETensorDType::INT32 || static_cast<long>(selected.nelem()) != T * (a.top_k / a.block + 1)) {
        throw std::runtime_error("flash_attention_backward (QSA): the selection is not INT32 [B, T, top_k / block + 1]");
    }
    Tensor ws = mRunState.temp_alloc(
        ETensorDType::BYTE, {static_cast<long>(qsa::attention_workspace_bytes(mQsaKernels, a, true))},
        "qsa_attention_workspace");
    // Every later window has added its part (the backward runs windows last to first): after this window's own
    // contribution its K / V rows are complete, and attention_backward emits them.
    qsa::attention_backward(mQsaKernels, a, out.Data, d_out.Data, lse.Data, d_qkv.Data, dk_accum, dv_accum, ws.Data,
                            stream);
    mRunState.temp_free(ws);
    if (local_dv.Data) mRunState.temp_free(local_dv);
    if (local_dk.Data) mRunState.temp_free(local_dk);
    return true;
}

namespace {

void fwd_qsa_select(CompiledExecutor& exec, const CompiledOp& op, const void* /*hook*/) {
    exec.dispatch_qsa_select(op);
}

// The selection is discrete and the indexer frozen: nothing to differentiate.
std::vector<Operation> qsa_select_backward(const BackwardRuleContext&) {
    return {};
}

// Stack the forward needs at a window of plan.T rows: gains, raw keys, block keys, queries (raw + roped), the score
// scratch (16 MiB at most) and the selection bitmask, sized for a 262,144-position history (1 MiB per 1,024 rows).
long qsa_select_stack_bound(const CompiledOp& op, const BufferPlan& plan) {
    const auto& p = op.attrs.int_params;
    if (p.size() != kCount || p[kBlock] <= 0) return 0;
    const long T = plan.B * plan.T;
    const long heads = p[kHeads], head_dim = p[kHeadDim];
    constexpr int kHistory = static_cast<int>(kMaxHistory);
    long bytes = align_stack_bytes(2 * head_dim * 4) + align_stack_bytes(T * head_dim * 2) +
                 align_stack_bytes(T / 4 * head_dim * 2) + 2 * align_stack_bytes(T * heads * head_dim * 2);
    bytes += align_stack_bytes(
        static_cast<long>(qwen4_qsa_select_scratch_floats(static_cast<int>(T), kHistory)) * 4);
    bytes += align_stack_bytes(T * qwen4_qsa_mask_words(kHistory) * 4L);
    bytes += align_stack_bytes(T * (p[kTopK] / p[kBlock] + 1) * 4);  // the selection, when its slot has no shape
    return bytes;
}

}  // namespace

namespace shape_checker {
namespace {
const int _qsa_select_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "qsa_select";
    sig.min_inputs = 5;
    sig.max_inputs = 5;
    sig.min_outputs = 1;
    sig.max_outputs = 1;
    sig.validator = [](const std::vector<std::vector<long>>&,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap&,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        if (!outputs[0].empty() && outputs[0].size() != 3) {
            ShapeValidationError err;
            err.message = "qsa_select: the selection must be [B, T, top_k / block + 1]";
            return std::make_optional(err);
        }
        return std::optional<ShapeValidationError>();
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();
}  // namespace
}  // namespace shape_checker

}  // namespace dsl

REGISTER_COMPILED_OP_NO_COMM("qsa_select", QsaSelect, ::dsl::fwd_qsa_select, nullptr, Sequence);
REGISTER_AUTODIFF("qsa_select", ::dsl::qsa_select_backward);
REGISTER_STACK_BOUND("qsa_select", QsaSelect, ::dsl::qsa_select_stack_bound);
