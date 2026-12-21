// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.5 gated delta rule operation dispatch using JIT-compiled Triton kernels.

#include "runtime/executor/compiled_ops.h"
#include "runtime/executor/glm_decode_state.h"
#include "kernels/decode.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <vector>

#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/buffer_plan.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/executor/op_registry.h"
#include "runtime/executor/graph_executor_utils.h"
#include "utilities/comm.h"
#include "utilities/stack.h"
#include "utilities/utils.h"

namespace dsl {
namespace {

Tensor make_persistent_tensor(DslRunState& run_state,
                              std::unordered_map<std::string, void*>& buffers,
                              std::unordered_map<std::string, size_t>& sizes,
                              const std::string& key,
                              ETensorDType dtype,
                              const std::vector<long>& shape) {
    const size_t elem_sz = get_dtype_size(dtype);
    size_t nelem = 1;
    for (long d : shape) {
        nelem *= static_cast<size_t>(d);
    }
    const size_t bytes = nelem * elem_sz;
    if (bytes == 0) {
        Tensor t;
        t.DType = dtype;
        t.Rank = static_cast<int>(shape.size());
        for (int i = 0; i < t.Rank; ++i)
            t.Sizes[i] = shape[static_cast<size_t>(i)];
        return t;
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(run_state.MainStream, &capture_status) == cudaSuccess &&
                            capture_status != cudaStreamCaptureStatusNone);

    auto it = buffers.find(key);
    if (it == buffers.end() || sizes[key] < bytes) {
        if (capturing) {
            throw std::runtime_error("gated_delta_rule: missing preallocated persistent buffer for '" + key +
                                     "' during CUDA graph capture");
        }
        if (it != buffers.end() && it->second != nullptr) {
            CUDA_CHECK(cudaFree(it->second));
        }
        void* buf = nullptr;
        CUDA_CHECK(cudaMalloc(&buf, bytes));
        buffers[key] = buf;
        sizes[key] = bytes;
    }

    Tensor t;
    t.DType = dtype;
    t.Rank = static_cast<int>(shape.size());
    for (int i = 0; i < t.Rank; ++i)
        t.Sizes[i] = shape[static_cast<size_t>(i)];
    t.Data = static_cast<std::byte*>(buffers[key]);
    return t;
}

bool tensor_shape_matches(const Tensor& t, long n0, long n1, long n2, long n3) {
    return t.Rank == 4 && t.Sizes[0] == n0 && t.Sizes[1] == n1 && t.Sizes[2] == n2 && t.Sizes[3] == n3;
}

inline int cdiv(int a, int b) {
    return (a + b - 1) / b;
}
inline int next_power_of_2(int v) {
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

// ---------------------------------------------------------------------------------------------
// Packed documents (row packing, sample packing).
//
// The recurrent state of a gated delta rule layer must start at zero where a document starts,
// as attention never looks across a document boundary. The chunked kernels carry the state
// from one 64-token chunk to the next along the whole [B, T] row, so a packed batch would leak
// every document's state into the next one. Every kernel of the pipeline takes its sequence
// length as an argument and addresses its inputs relative to the pointers it is given, and
// training recomputes every intermediate inside the op, so each document is run as a sequence
// of its own: the same launches, at the document's offset, with its length and a zero initial
// state. A document then computes what it computes when it starts a row of a padded batch (the
// per-chunk arithmetic is the same; a document's last chunk may end early, and the causal
// masks already make every position independent of the positions after it).
// ---------------------------------------------------------------------------------------------

struct GdnDocument {
    long offset = 0;  ///< first token, flattened over [B, T]
    long length = 0;  ///< tokens
    long chunk = 0;   ///< first slot of this document in the per-chunk state buffers
};

bool stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

/// The documents of a [B, T] batch from the executor's host cu_seqlens: every token in exactly
/// one document, none crossing a row. Empty trailing slots (pad-to-max layouts) are skipped.
/// `steps` > 1: the op runs `steps` recurrence steps per token (NemoChonk's gated delta product feeds
/// its N Householder steps as a sequence N times the token count, the steps of token t at
/// [t * N, t * N + N)), so a document's span in the op's sequence is its token span times `steps`.
std::vector<GdnDocument> gdn_documents(const std::int32_t* cu_seqlens, int num_docs, long B, long T, long steps,
                                       const char* op_name) {
    std::vector<GdnDocument> docs;
    long expect = 0, chunk = 0;
    for (int d = 0; d < num_docs; ++d) {
        const long start = cu_seqlens[d] * steps;
        const long end = cu_seqlens[d + 1] * steps;
        if (end == start) continue;
        if (start != expect || end < start || end > B * T || start / T != (end - 1) / T) {
            throw std::runtime_error(std::string(op_name) + ": packed documents must tile the [B, T] batch row by row "
                                     "(document " + std::to_string(d) + " spans [" + std::to_string(start) + ", " +
                                     std::to_string(end) + "), expected to start at " + std::to_string(expect) +
                                     ", T=" + std::to_string(T) + ")");
        }
        docs.push_back({start, end - start, chunk});
        chunk += (end - start + 63) / 64;
        expect = end;
    }
    if (expect != B * T) {
        throw std::runtime_error(std::string(op_name) + ": packed documents cover " + std::to_string(expect) +
                                 " of " + std::to_string(B * T) + " tokens");
    }
    return docs;
}

/// Documents are active but the per-document pipeline cannot run (sequence chunks, an initial
/// state, a CUDA graph capture): the whole-row pipeline runs as it always has, and its state then
/// crosses document boundaries. Said once per process rather than refused, so configurations that
/// ran before keep running.
void warn_documents_not_isolated(const char* op_name, const char* why) {
    static std::once_flag once;
    std::call_once(once, [&] {
        std::fprintf(stderr,
                     "[surogate] %s: packed documents with %s: the gated delta rule's recurrent state is carried "
                     "across document boundaries (documents are not isolated in linear-attention layers)\n",
                     op_name, why);
    });
}

inline void* at(void* base, long elements, ETensorDType dtype) {
    return static_cast<std::byte*>(base) + static_cast<std::size_t>(elements) * get_dtype_size(dtype);
}

}  // namespace

void CompiledExecutor::dispatch_gated_delta_rule_common(const CompiledOp& op, const char* op_name) {
    if (!mGdrKernels.is_ready()) {
        throw std::runtime_error(
            std::string(op_name) +
            ": JIT Triton kernels not loaded. "
            "Ensure compile_jit_kernels() ran in Python and manifests were passed via RuntimeOptions.");
    }
    if (op.inputs.size() < 5) {
        throw std::runtime_error(std::string(op_name) + ": expected at least 5 inputs");
    }

    Tensor& q = resolve_tensor(op.inputs[0]);
    Tensor& k = resolve_tensor(op.inputs[1]);
    Tensor& v = resolve_tensor(op.inputs[2]);
    Tensor& g_input = resolve_tensor(op.inputs[3]);
    Tensor& beta = resolve_tensor(op.inputs[4]);

    if (q.Rank != 4 || k.Rank != 4 || v.Rank != 4 || g_input.Rank != 3 || beta.Rank != 3) {
        throw std::runtime_error(std::string(op_name) + ": expected q/k/v rank 4 and g/beta rank 3");
    }

    const long B = q.Sizes[0];
    const long T = q.Sizes[1];
    const long H = q.Sizes[2];
    const long K = q.Sizes[3];
    const long V = v.Sizes[3];

    if (!tensor_shape_matches(k, B, T, H, K)) {
        throw std::runtime_error(std::string(op_name) + ": k shape must match q");
    }
    if (v.Sizes[0] != B || v.Sizes[1] != T || v.Sizes[2] != H) {
        throw std::runtime_error(std::string(op_name) + ": v must share B/T/H with q");
    }

    Tensor* initial_state = nullptr;
    if (op.inputs.size() > 5 && !op.inputs[5].name.empty()) {
        initial_state = &resolve_tensor(op.inputs[5]);
    }

    // Allocate outputs.
    // IMPORTANT: Do NOT store pointers into mTemps — subsequent push_back() calls
    // can reallocate the vector, invalidating any prior pointers. Instead, allocate
    // all temp tensors first, then take stable pointers after all push_backs.
    Tensor out_val;
    bool out_is_ref = false;
    if (!op.outputs.empty() && !op.outputs[0].name.empty()) {
        Tensor& out_ref = ensure_output_tensor(op.outputs[0]);
        if (out_ref.DType == v.DType && tensor_shape_matches(out_ref, B, T, H, V)) {
            out_val = out_ref;
            out_is_ref = true;
        }
    }
    if (!out_is_ref) {
        if (mExecutionRequest && mExecutionRequest->decoding()) {
            out_val = mRunState.temp_alloc(v.DType, {B, T, H, V}, "decode_delta_output");
            mTemps.push_back(out_val);
        } else
            out_val = make_persistent_tensor(mRunState, mSavedCache, op.op_id + ".out_fallback", v.DType, {B, T, H, V});
    }

    Tensor state_val;
    bool state_is_ref = false;
    if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) {
        Tensor& state_ref = ensure_output_tensor(op.outputs[1]);
        if (state_ref.DType == ETensorDType::FP32 && tensor_shape_matches(state_ref, B, H, K, V)) {
            state_val = state_ref;
            state_is_ref = true;
        }
    }
    if (!state_is_ref) {
        if (mExecutionRequest && mExecutionRequest->decoding()) {
            if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) {
                state_val = mRunState.temp_alloc(ETensorDType::FP32, {B, H, K, V}, "decode_delta_final_state");
                mTemps.push_back(state_val);
            }
        } else
            state_val = make_persistent_tensor(mRunState,
                                               mSavedCache,
                                               op.op_id + ".state_fallback",
                                               ETensorDType::FP32,
                                               {B, H, K, V});
    }
    Tensor* out_ptr = &out_val;
    Tensor* final_state_ptr = &state_val;

    float scale = op.attrs.delta_rule_scale;
    if (!(scale > 0.0f)) {
        scale = 1.0f / std::sqrt(static_cast<float>(K));
    }

    const int BT = 64;
    const int NT = cdiv(static_cast<int>(T), BT);
    // V-tile sizes for grid math come from the loaded manifests: the autotuner picks
    // them per (H,K,V) (e.g. fwd_o BV=64 at H=16 but BV=32 at H=32), so re-deriving
    // them here under-launches and leaves output columns uninitialized. The second
    // argument is only a fallback for legacy manifests without recorded constants.
    const int BV_h =
        mGdrKernels.fwd_h_bv((K > 64) ? 32 : std::min(std::max(next_power_of_2(static_cast<int>(V)), 16), 64));
    const int BV_o = mGdrKernels.fwd_o_bv(std::min(std::max(next_power_of_2(static_cast<int>(V)), 16), 64));
    const int BH = static_cast<int>(B * H);
    cudaStream_t stream = mRunState.MainStream;

    // Optional L2 normalization of q and k (Qwen3.5 requires this)
    const bool use_l2norm = op.attrs.use_qk_l2norm_in_kernel;
    void* q_eff = q.Data;
    void* k_eff = k.Data;
    if (use_l2norm) {
        Tensor q_norm = mRunState.temp_alloc(q.DType, {B, T, H, K}, "gated_delta_rule_q_norm");
        mTemps.push_back(q_norm);
        Tensor q_rstd = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_q_rstd");
        mTemps.push_back(q_rstd);
        Tensor k_norm = mRunState.temp_alloc(k.DType, {B, T, H, K}, "gated_delta_rule_k_norm");
        mTemps.push_back(k_norm);
        Tensor k_rstd = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_k_rstd");
        mTemps.push_back(k_rstd);

        // L2 norm Q: (x, y, rstd, T)
        {
            void* x = q.Data;
            void* y = q_norm.Data;
            void* r = q_rstd.Data;
            int32_t T_val = static_cast<int32_t>(T);
            void* args[] = {&x, &y, &r, &T_val};
            mGdrKernels.l2norm_fwd_q({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 4, stream);
        }
        // L2 norm K: same kernel (D=K)
        {
            void* x = k.Data;
            void* y = k_norm.Data;
            void* r = k_rstd.Data;
            int32_t T_val = static_cast<int32_t>(T);
            void* args[] = {&x, &y, &r, &T_val};
            mGdrKernels.l2norm_fwd_q({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 4, stream);
        }
        q_eff = q_norm.Data;
        k_eff = k_norm.Data;
    }

    if (mExecutionRequest && mExecutionRequest->decoding()) {
        Tensor query = q, key = k;
        query.Data = static_cast<std::byte*>(q_eff);
        key.Data = static_cast<std::byte*>(k_eff);
        decode_delta_rule(query,
                          key,
                          v,
                          g_input,
                          beta,
                          mExecutionRequest->decode_binding(op_layer_idx(op), "delta_state"),
                          out_val,
                          state_val,
                          scale,
                          stream);
        store_tensor(op.outputs[0], out_val);
        if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) store_tensor(op.outputs[1], state_val);
        return;
    }

    if (mOptions.MoeRolloutParity) {
        if (sequence_chunk_active() || initial_state)
            throw std::runtime_error("MoE rollout parity requires unchunked gated delta rule sequences");
        Tensor query = q, key = k;
        query.Data = static_cast<std::byte*>(q_eff);
        key.Data = static_cast<std::byte*>(k_eff);
        rollout_delta_rule(query,
                           key,
                           v,
                           g_input,
                           beta,
                           out_val,
                           state_val,
                           {},
                           mCuSeqlensGpu,
                           mNumDocs,
                           scale,
                           stream);
        store_tensor(op.outputs[0], out_val);
        if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) store_tensor(op.outputs[1], state_val);
        return;
    }

    const bool documents = mCuSeqlensGpu != nullptr && mCuSeqlensCpu != nullptr && mNumDocs > 0;
    // Under sequence chunks the executor hands over no documents at all (the state runs along the whole row); the
    // trainer refuses packed supervised documents there instead (check_packed_chunked_documents, py_train.cpp).
    const char* whole_row_reason = sequence_chunk_active() ? "sequence chunks"
                                   : initial_state         ? "an initial state"
                                   : stream_capturing(stream) ? "CUDA graph capture"
                                                              : nullptr;
    if (documents && whole_row_reason) warn_documents_not_isolated(op_name, whole_row_reason);
    if (documents && !whole_row_reason) {
        // Packed documents: one pipeline per document (see GdnDocument). The final state of a row
        // is its last document's.
        const auto docs = gdn_documents(mCuSeqlensCpu, mNumDocs, B, T, recurrence_steps_per_token(T), op_name);
        const long slots = docs.back().chunk + cdiv(static_cast<int>(docs.back().length), BT);
        Tensor g_cum = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_g_cum");
        mTemps.push_back(g_cum);
        Tensor A = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H, BT}, "gated_delta_rule_A");
        mTemps.push_back(A);
        Tensor Ai = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, BT}, "gated_delta_rule_Ai");
        mTemps.push_back(Ai);
        CUDA_CHECK(cudaMemsetAsync(Ai.Data, 0, Ai.nelem() * 2, stream));
        Tensor w = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, K}, "gated_delta_rule_w");
        mTemps.push_back(w);
        Tensor u = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_u");
        mTemps.push_back(u);
        Tensor h = mRunState.temp_alloc(ETensorDType::BF16, {slots, H, K, V}, "gated_delta_rule_h");
        mTemps.push_back(h);
        Tensor v_new = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_v_new");
        mTemps.push_back(v_new);
        Tensor h0_zero = mRunState.temp_alloc(ETensorDType::FP32, {1, H, K, V}, "gated_delta_rule_h0_buf");
        mTemps.push_back(h0_zero);
        CUDA_CHECK(cudaMemsetAsync(h0_zero.Data, 0, h0_zero.nelem() * sizeof(float), stream));
        const ETensorDType qk = q.DType;
        const unsigned Hu = static_cast<unsigned>(H);
        for (const GdnDocument& doc : docs) {
            const long o = doc.offset;
            const int NTd = cdiv(static_cast<int>(doc.length), BT);
            int32_t Td = static_cast<int32_t>(doc.length);
            void* qd = at(q_eff, o * H * K, qk);
            void* kd = at(k_eff, o * H * K, k.DType);
            void* vd = at(v.Data, o * H * V, v.DType);
            void* gin = at(g_input.Data, o * H, g_input.DType);
            void* gc = at(g_cum.Data, o * H, ETensorDType::FP32);
            void* bd = at(beta.Data, o * H, beta.DType);
            void* Ad = at(A.Data, o * H * BT, ETensorDType::FP32);
            void* Aid = at(Ai.Data, o * H * BT, ETensorDType::BF16);
            void* wd = at(w.Data, o * H * K, ETensorDType::BF16);
            void* ud = at(u.Data, o * H * V, ETensorDType::BF16);
            void* vnd = at(v_new.Data, o * H * V, ETensorDType::BF16);
            void* hd = at(h.Data, doc.chunk * H * K * V, ETensorDType::BF16);
            void* od = at(out_ptr->Data, o * H * V, out_ptr->DType);
            void* h0d = h0_zero.Data;
            void* htd = at(final_state_ptr->Data, (o / T) * H * K * V, ETensorDType::FP32);
            float scale_val = scale;
            {
                void* args[] = {&gin, &gc, &Td};
                mGdrKernels.cumsum_fwd({static_cast<unsigned>(NTd), Hu, 1}, args, 3, stream);
            }
            {
                void* args[] = {&kd, &gc, &bd, &Ad, &Td};
                mGdrKernels.kkt_fwd({static_cast<unsigned>(NTd), Hu, 1}, args, 5, stream);
            }
            {
                void* args[] = {&Ad, &Aid, &Td};
                mGdrKernels.solve_tril({static_cast<unsigned>(NTd), Hu, 1}, args, 3, stream);
            }
            {
                void* args[] = {&kd, &vd, &bd, &wd, &ud, &Aid, &gc, &Td};
                mGdrKernels.wy_fwd({static_cast<unsigned>(NTd), Hu, 1}, args, 8, stream);
            }
            {
                void* args[] = {&kd, &ud, &wd, &vnd, &gc, &hd, &h0d, &htd, &Td};
                mGdrKernels.fwd_h({static_cast<unsigned>(cdiv(static_cast<int>(V), BV_h)), Hu, 1}, args, 9, stream);
            }
            {
                void* args[] = {&qd, &kd, &vnd, &hd, &gc, &od, &scale_val, &Td};
                mGdrKernels.fwd_o(
                    {static_cast<unsigned>(cdiv(static_cast<int>(V), BV_o)), static_cast<unsigned>(NTd), Hu},
                    args,
                    8,
                    stream);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        if (!op.outputs.empty() && !op.outputs[0].name.empty()) store_tensor(op.outputs[0], *out_ptr);
        if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) store_tensor(op.outputs[1], *final_state_ptr);
        return;
    }

    // Allocate intermediates
    Tensor g_cum = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_g_cum");
    mTemps.push_back(g_cum);
    Tensor A = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H, BT}, "gated_delta_rule_A");
    mTemps.push_back(A);
    Tensor Ai = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, BT}, "gated_delta_rule_Ai");
    mTemps.push_back(Ai);
    CUDA_CHECK(cudaMemsetAsync(Ai.Data, 0, Ai.nelem() * 2, stream));
    Tensor w = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, K}, "gated_delta_rule_w");
    mTemps.push_back(w);
    Tensor u = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_u");
    mTemps.push_back(u);
    Tensor h = mRunState.temp_alloc(ETensorDType::BF16, {B, static_cast<long>(NT), H, K, V}, "gated_delta_rule_h");
    mTemps.push_back(h);
    Tensor v_new = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_v_new");
    mTemps.push_back(v_new);

    // If no initial_state, allocate a zeroed one.
    // Note: the JIT kernel takes h0 in FP32 (gdr_fwd_h signature): a chunked sequence carries the
    // recurrent state across windows, and a BF16 carry rounded it at every window boundary.
    Tensor h0_buf;
    void* h0_ptr;
    ChunkGdnState* chunk_gdn = nullptr;
    if (sequence_chunk_active()) {
        // Chunked-sequence carry: slot c holds the recurrent state BEFORE
        // chunk c (slot 0 is permanently zero). The final state is copied
        // into slot c+1 after fwd_h below — idempotent across the phase-B
        // re-forward and the backward's recompute of the same chunk.
        chunk_gdn = &chunk_gdn_state(static_cast<long>(B) * H * K * V, op_layer_idx(op));
        h0_ptr = chunk_gdn->states + static_cast<std::size_t>(sequence_chunk_idx()) * chunk_gdn->elems;
    } else if (initial_state && initial_state->DType == ETensorDType::FP32) {
        h0_ptr = initial_state->Data;
    } else {
        h0_buf = mRunState.temp_alloc(ETensorDType::FP32, {B, H, K, V}, "gated_delta_rule_h0_buf");
        mTemps.push_back(h0_buf);
        if (initial_state) {
            convert_dtype(h0_buf.get<float>(), initial_state->get<nv_bfloat16>(), h0_buf.nelem(), stream);
        } else {
            CUDA_CHECK(cudaMemsetAsync(h0_buf.Data, 0, h0_buf.nelem() * sizeof(float), stream));
        }
        h0_ptr = h0_buf.Data;
    }

    // ---- Forward pipeline: launch JIT Triton kernels ----

    // 1. cumsum_fwd: (g_input, g_cum, T) grid=(NT, B*H)
    {
        void* g_in_ptr = g_input.Data;
        void* g_out_ptr = g_cum.Data;
        int32_t T_val = static_cast<int32_t>(T);
        void* args[] = {&g_in_ptr, &g_out_ptr, &T_val};
        mGdrKernels.cumsum_fwd({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 3, stream);
    }

    // 2. kkt_fwd: (k, g_cum, beta, A, T) grid=(NT, B*H)
    {
        void* g_ptr = g_cum.Data;
        void* beta_ptr = beta.Data;
        void* A_ptr = A.Data;
        int32_t T_val = static_cast<int32_t>(T);
        void* args[] = {&k_eff, &g_ptr, &beta_ptr, &A_ptr, &T_val};
        mGdrKernels.kkt_fwd({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 5, stream);
    }

    // 3. solve_tril: (A, Ai, T) grid=(NT, B*H)
    {
        void* A_ptr = A.Data;
        void* Ai_ptr = Ai.Data;
        int32_t T_val = static_cast<int32_t>(T);
        void* args[] = {&A_ptr, &Ai_ptr, &T_val};
        mGdrKernels.solve_tril({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 3, stream);
    }

    // 4. wy_fwd: (k, v, beta, w, u, Ai, g_cum, T) grid=(NT, B*H)
    {
        void* v_ptr = v.Data;
        void* beta_ptr = beta.Data;
        void* w_ptr = w.Data;
        void* u_ptr = u.Data;
        void* Ai_ptr = Ai.Data;
        void* g_ptr = g_cum.Data;
        int32_t T_val = static_cast<int32_t>(T);
        void* args[] = {&k_eff, &v_ptr, &beta_ptr, &w_ptr, &u_ptr, &Ai_ptr, &g_ptr, &T_val};
        mGdrKernels.wy_fwd({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 8, stream);
    }

    // 5. fwd_h: (k, u, w, v_new, g_cum, h, h0, ht, T) grid=(cdiv(V,BV_h), B*H)
    {
        void* u_ptr = u.Data;
        void* w_ptr = w.Data;
        void* vn_ptr = v_new.Data;
        void* g_ptr = g_cum.Data;
        void* h_ptr = h.Data;
        void* ht_ptr = final_state_ptr->Data;
        int32_t T_val = static_cast<int32_t>(T);
        void* args[] = {&k_eff, &u_ptr, &w_ptr, &vn_ptr, &g_ptr, &h_ptr, &h0_ptr, &ht_ptr, &T_val};
        mGdrKernels.fwd_h({static_cast<unsigned>(cdiv(static_cast<int>(V), BV_h)), static_cast<unsigned>(BH), 1},
                          args,
                          9,
                          stream);
    }

    if (chunk_gdn) {
        CUDA_CHECK(cudaMemcpyAsync(chunk_gdn->states + static_cast<std::size_t>(sequence_chunk_idx() + 1) * chunk_gdn->elems,
                                   final_state_ptr->Data,
                                   chunk_gdn->elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice,
                                   stream));
    }

    // 6. fwd_o: (q, k, v_new, h, g_cum, o, scale, T) grid=(cdiv(V,BV_o), NT, B*H)
    {
        void* vn_ptr = v_new.Data;
        void* h_ptr = h.Data;
        void* g_ptr = g_cum.Data;
        void* o_ptr = out_ptr->Data;
        float scale_val = scale;
        int32_t T_val = static_cast<int32_t>(T);
        void* args[] = {&q_eff, &k_eff, &vn_ptr, &h_ptr, &g_ptr, &o_ptr, &scale_val, &T_val};
        mGdrKernels.fwd_o({static_cast<unsigned>(cdiv(static_cast<int>(V), BV_o)),
                           static_cast<unsigned>(NT),
                           static_cast<unsigned>(BH)},
                          args,
                          8,
                          stream);
    }

    CUDA_CHECK(cudaGetLastError());

    if (!op.outputs.empty() && !op.outputs[0].name.empty()) {
        store_tensor(op.outputs[0], *out_ptr);
    }
    if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) {
        store_tensor(op.outputs[1], *final_state_ptr);
    }
}

void CompiledExecutor::dispatch_chunk_gated_delta_rule(const CompiledOp& op) {
    dispatch_gated_delta_rule_common(op, "chunk_gated_delta_rule");
}

void CompiledExecutor::dispatch_chunk_gated_delta_rule_backward(const CompiledOp& op) {
    static const bool debug_replay = std::getenv("SUROGATE_DEBUG_REPLAY") != nullptr;
    if (debug_replay) {
        fprintf(stderr, "[GDR_BWD] inputs=%zu outputs=%zu\n", op.inputs.size(), op.outputs.size());
        for (std::size_t i = 0; i < op.inputs.size(); ++i) {
            fprintf(stderr,
                    "[GDR_BWD]   input[%zu] name='%s' slot=%d layer=%d tid=%d\n",
                    i,
                    op.inputs[i].name.c_str(),
                    static_cast<int>(op.inputs[i].slot),
                    op.inputs[i].layer_idx,
                    op.inputs[i].tensor_id);
        }
    }
    if (!mGdrKernels.is_ready()) {
        throw std::runtime_error("chunk_gated_delta_rule_backward: JIT Triton kernels not loaded.");
    }
    if (op.inputs.size() < 7) {
        throw std::runtime_error("chunk_gated_delta_rule_backward: expected at least 7 inputs");
    }

    if (debug_replay) fprintf(stderr, "[GDR_BWD] resolving d_out...\n");
    Tensor& d_out = resolve_tensor(op.inputs[0]);

    if (debug_replay) fprintf(stderr, "[GDR_BWD] resolving d_final_state...\n");
    Tensor* d_final_state = nullptr;
    if (op.inputs.size() > 1 && !op.inputs[1].name.empty()) {
        d_final_state = &resolve_tensor(op.inputs[1]);
    }
    const std::size_t offs = 2;

    if (debug_replay) fprintf(stderr, "[GDR_BWD] resolving q...\n");
    Tensor& q = resolve_tensor(op.inputs[offs + 0]);
    if (debug_replay) fprintf(stderr, "[GDR_BWD] resolving k...\n");
    Tensor& k = resolve_tensor(op.inputs[offs + 1]);
    if (debug_replay) fprintf(stderr, "[GDR_BWD] resolving v...\n");
    Tensor& v = resolve_tensor(op.inputs[offs + 2]);
    if (debug_replay) fprintf(stderr, "[GDR_BWD] resolving g_input...\n");
    Tensor& g_input = resolve_tensor(op.inputs[offs + 3]);
    if (debug_replay) fprintf(stderr, "[GDR_BWD] resolving beta...\n");
    Tensor& beta = resolve_tensor(op.inputs[offs + 4]);

    if (debug_replay) fprintf(stderr, "[GDR_BWD] resolving initial_state...\n");
    Tensor* initial_state = nullptr;
    if (op.inputs.size() > offs + 5 && !op.inputs[offs + 5].name.empty()) {
        initial_state = &resolve_tensor(op.inputs[offs + 5]);
    }
    if (debug_replay) fprintf(stderr, "[GDR_BWD] all inputs resolved, q.Data=%p\n", q.Data);

    const long B = q.Sizes[0];
    const long T = q.Sizes[1];
    const long H = q.Sizes[2];
    const long K = q.Sizes[3];
    const long V = v.Sizes[3];

    // Allocate gradient outputs.
    // IMPORTANT: Do NOT store pointers into mTemps — subsequent push_back() calls
    // can reallocate the vector, invalidating any prior pointers. Store as values.
    auto ensure_or_temp_val = [&](std::size_t out_idx, ETensorDType dtype, const std::vector<long>& shape) -> Tensor {
        const bool has_output = op.outputs.size() > out_idx && !op.outputs[out_idx].name.empty();
        if (has_output) {
            Tensor& out_ref = ensure_output_tensor(op.outputs[out_idx]);
            bool ok = true;
            if (!out_ref.Data) ok = false;
            if (out_ref.DType != dtype) ok = false;
            if (shape.size() == 4 && !tensor_shape_matches(out_ref, shape[0], shape[1], shape[2], shape[3])) ok = false;
            if (shape.size() == 3 && (out_ref.Rank != 3 || out_ref.Sizes[0] != shape[0] ||
                                      out_ref.Sizes[1] != shape[1] || out_ref.Sizes[2] != shape[2]))
                ok = false;
            if (ok) return out_ref;
        }
        // The stack keeps the name pointer for its high-mark stats, so it must outlive this call.
        static constexpr const char* kTempNames[] = {"gated_delta_rule_bwd_out0",
                                                     "gated_delta_rule_bwd_out1",
                                                     "gated_delta_rule_bwd_out2",
                                                     "gated_delta_rule_bwd_out3",
                                                     "gated_delta_rule_bwd_out4",
                                                     "gated_delta_rule_bwd_out5"};
        const char* tmp_name = out_idx < std::size(kTempNames) ? kTempNames[out_idx] : "gated_delta_rule_bwd_out";
        Tensor tmp = mRunState.temp_alloc(dtype, shape, tmp_name);
        mTemps.push_back(tmp);
        return tmp;
    };

    if (debug_replay) fprintf(stderr, "[GDR_BWD] allocating outputs B=%ld T=%ld H=%ld K=%ld V=%ld\n", B, T, H, K, V);
    Tensor d_q_val = ensure_or_temp_val(0, q.DType, {B, T, H, K});
    if (debug_replay) fprintf(stderr, "[GDR_BWD] d_q done\n");
    Tensor d_k_val = ensure_or_temp_val(1, k.DType, {B, T, H, K});
    if (debug_replay) fprintf(stderr, "[GDR_BWD] d_k done\n");
    Tensor d_v_val = ensure_or_temp_val(2, v.DType, {B, T, H, V});
    if (debug_replay) fprintf(stderr, "[GDR_BWD] d_v done\n");
    Tensor d_g_val = ensure_or_temp_val(3, g_input.DType, {B, T, H});
    if (debug_replay) fprintf(stderr, "[GDR_BWD] d_g done\n");
    Tensor d_beta_val = ensure_or_temp_val(4, beta.DType, {B, T, H});
    if (debug_replay) fprintf(stderr, "[GDR_BWD] d_beta done\n");
    Tensor d_initial_val = ensure_or_temp_val(5, ETensorDType::FP32, {B, H, K, V});
    if (debug_replay) fprintf(stderr, "[GDR_BWD] d_initial done, about to launch kernels\n");
    Tensor* d_q = &d_q_val;
    Tensor* d_k = &d_k_val;
    Tensor* d_v = &d_v_val;
    Tensor* d_g = &d_g_val;
    Tensor* d_beta = &d_beta_val;
    Tensor* d_initial = &d_initial_val;

    float scale = op.attrs.delta_rule_scale;
    if (!(scale > 0.0f)) {
        scale = 1.0f / std::sqrt(static_cast<float>(K));
    }

    const int BT = 64;
    const int NT = cdiv(static_cast<int>(T), BT);
    // Tile sizes for grid math come from the loaded manifests (autotuned per H,K,V);
    // the formulas are only fallbacks for legacy manifests. See the forward dispatch.
    const int bv_default = std::min(std::max(next_power_of_2(static_cast<int>(V)), 16), 64);
    const int BV_h = mGdrKernels.fwd_h_bv((K > 64) ? 32 : bv_default);
    const int BV_dhu = mGdrKernels.bwd_dhu_bv((K > 64) ? 32 : bv_default);
    const int BK_bwd = mGdrKernels.bwd_dqkwg_bk(std::min(std::max(next_power_of_2(static_cast<int>(K)), 16), 64));
    const int NK = cdiv(static_cast<int>(K), BK_bwd);
    const int BH = static_cast<int>(B * H);
    cudaStream_t stream = mRunState.MainStream;

    // Optional L2 normalization recompute (mirrors forward)
    if (debug_replay) fprintf(stderr, "[GDR_BWD] use_l2norm=%d\n", op.attrs.use_qk_l2norm_in_kernel);
    const bool use_l2norm = op.attrs.use_qk_l2norm_in_kernel;
    void* q_eff = q.Data;
    void* k_eff = k.Data;
    void* dq_data = d_q->Data;
    void* dk_data = d_k->Data;
    Tensor q_norm_bwd, k_norm_bwd, q_rstd_bwd, k_rstd_bwd;
    Tensor dq_norm_buf, dk_norm_buf;
    const Tensor* q_eff_tensor = &q;
    const Tensor* k_eff_tensor = &k;
    if (use_l2norm) {
        if (debug_replay) fprintf(stderr, "[GDR_BWD] l2norm: allocating temps...\n");
        q_norm_bwd = mRunState.temp_alloc(q.DType, {B, T, H, K}, "gated_delta_rule_q_norm_bwd");
        mTemps.push_back(q_norm_bwd);
        q_rstd_bwd = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_q_rstd_bwd");
        mTemps.push_back(q_rstd_bwd);
        k_norm_bwd = mRunState.temp_alloc(k.DType, {B, T, H, K}, "gated_delta_rule_k_norm_bwd");
        mTemps.push_back(k_norm_bwd);
        k_rstd_bwd = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_k_rstd_bwd");
        mTemps.push_back(k_rstd_bwd);
        if (debug_replay) fprintf(stderr, "[GDR_BWD] l2norm: launching q_norm kernel...\n");
        {
            void* x = q.Data;
            void* y = q_norm_bwd.Data;
            void* r = q_rstd_bwd.Data;
            int32_t T_val = static_cast<int32_t>(T);
            void* args[] = {&x, &y, &r, &T_val};
            mGdrKernels.l2norm_fwd_q({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 4, stream);
        }
        if (debug_replay) fprintf(stderr, "[GDR_BWD] l2norm: launching k_norm kernel...\n");
        {
            void* x = k.Data;
            void* y = k_norm_bwd.Data;
            void* r = k_rstd_bwd.Data;
            int32_t T_val = static_cast<int32_t>(T);
            void* args[] = {&x, &y, &r, &T_val};
            mGdrKernels.l2norm_fwd_q({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 4, stream);
        }
        if (debug_replay) fprintf(stderr, "[GDR_BWD] l2norm: done, allocating dq/dk norm buffers...\n");
        q_eff = q_norm_bwd.Data;
        k_eff = k_norm_bwd.Data;
        q_eff_tensor = &q_norm_bwd;
        k_eff_tensor = &k_norm_bwd;
        // Backward pipeline writes dq_norm/dk_norm to temp buffers
        try {
            if (debug_replay)
                fprintf(stderr, "[GDR_BWD] l2norm: temp_alloc dq_norm q.DType=%d\n", static_cast<int>(q.DType));
            dq_norm_buf = mRunState.temp_alloc(q.DType, {B, T, H, K}, "gated_delta_rule_dq_norm_buf");
            if (debug_replay) fprintf(stderr, "[GDR_BWD] l2norm: dq_norm_buf.Data=%p\n", dq_norm_buf.Data);
            mTemps.push_back(dq_norm_buf);
            dk_norm_buf = mRunState.temp_alloc(k.DType, {B, T, H, K}, "gated_delta_rule_dk_norm_buf");
            if (debug_replay) fprintf(stderr, "[GDR_BWD] l2norm: dk_norm_buf.Data=%p\n", dk_norm_buf.Data);
            mTemps.push_back(dk_norm_buf);
        } catch (const std::exception& e) {
            fprintf(stderr, "[GDR_BWD] l2norm temp_alloc FAILED: %s\n", e.what());
            throw;
        }
        dq_data = dq_norm_buf.Data;
        dk_data = dk_norm_buf.Data;
        if (debug_replay) fprintf(stderr, "[GDR_BWD] l2norm path complete\n");
    }

    const bool documents = mCuSeqlensGpu != nullptr && mCuSeqlensCpu != nullptr && mNumDocs > 0;
    const char* whole_row_reason = sequence_chunk_active()                ? "sequence chunks"
                                   : initial_state                         ? "an initial state"
                                   : (d_final_state && d_final_state->Data) ? "a final-state gradient"
                                   : stream_capturing(stream)              ? "CUDA graph capture"
                                                                           : nullptr;
    if (documents && whole_row_reason && !mOptions.MoeRolloutParity) {
        warn_documents_not_isolated("chunk_gated_delta_rule_backward", whole_row_reason);
    }
    const bool per_document = documents && !whole_row_reason;
    if (mOptions.MoeRolloutParity) {
        if (sequence_chunk_active() || initial_state || (d_final_state && d_final_state->Data))
            throw std::runtime_error("MoE rollout parity requires unchunked gated delta rule sequences");
        Tensor query = q, key = k, dq_target = *d_q, dk_target = *d_k;
        query.Data = static_cast<std::byte*>(q_eff);
        key.Data = static_cast<std::byte*>(k_eff);
        dq_target.Data = static_cast<std::byte*>(dq_data);
        dk_target.Data = static_cast<std::byte*>(dk_data);
        auto checkpoints = mRunState.temp_alloc(ETensorDType::FP32,
                                                {B, (T + DELTA_RULE_CHECKPOINT - 1) / DELTA_RULE_CHECKPOINT, H, K, V},
                                                "delta_checkpoints");
        // Reuse gradient output buffers for the disposable forward output/state.
        rollout_delta_rule(query,
                           key,
                           v,
                           g_input,
                           beta,
                           *d_v,
                           *d_initial,
                           checkpoints,
                           mCuSeqlensGpu,
                           mNumDocs,
                           scale,
                           stream);
        rollout_delta_rule_backward(query,
                                    key,
                                    v,
                                    g_input,
                                    beta,
                                    d_out,
                                    dq_target,
                                    dk_target,
                                    *d_v,
                                    *d_g,
                                    *d_beta,
                                    checkpoints,
                                    mCuSeqlensGpu,
                                    mNumDocs,
                                    scale,
                                    stream);
        mRunState.Stack.free(checkpoints);
        fill_zero(*d_initial, stream);
    } else if (per_document) {
        // Packed documents: the forward's per-document pipelines recomputed, then each document's
        // backward on its own (see GdnDocument). No gradient crosses a document boundary.
        const auto docs = gdn_documents(mCuSeqlensCpu, mNumDocs, B, T, recurrence_steps_per_token(T),
                                        "chunk_gated_delta_rule_backward");
        const long slots = docs.back().chunk + cdiv(static_cast<int>(docs.back().length), BT);
        long max_length = 0;
        for (const GdnDocument& doc : docs) max_length = std::max(max_length, doc.length);

        Tensor g_cum = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_g_cum");
        mTemps.push_back(g_cum);
        Tensor A = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H, BT}, "gated_delta_rule_A");
        mTemps.push_back(A);
        Tensor Ai = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, BT}, "gated_delta_rule_Ai");
        mTemps.push_back(Ai);
        CUDA_CHECK(cudaMemsetAsync(Ai.Data, 0, Ai.nelem() * 2, stream));
        Tensor w = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, K}, "gated_delta_rule_w");
        mTemps.push_back(w);
        Tensor u_buf = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_u_buf");
        mTemps.push_back(u_buf);
        Tensor h = mRunState.temp_alloc(ETensorDType::BF16, {slots, H, K, V}, "gated_delta_rule_h");
        mTemps.push_back(h);
        Tensor v_new = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_v_new");
        mTemps.push_back(v_new);
        Tensor dh = mRunState.temp_alloc(ETensorDType::BF16, {slots, H, K, V}, "gated_delta_rule_dh");
        mTemps.push_back(dh);
        Tensor dv2 = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_dv2");
        mTemps.push_back(dv2);
        Tensor dw = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, K}, "gated_delta_rule_dw");
        mTemps.push_back(dw);
        Tensor dg_wy = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_dg_wy");
        mTemps.push_back(dg_wy);
        // One document's [NK, 1, Td, H] slice of the dq/dk/dw/dg kernel's per-K-block dg.
        Tensor dg_nk =
            mRunState.temp_alloc(ETensorDType::FP32, {static_cast<long>(NK), max_length, H}, "gated_delta_rule_dg_nk");
        mTemps.push_back(dg_nk);
        Tensor h0_zero = mRunState.temp_alloc(ETensorDType::FP32, {1, H, K, V}, "gated_delta_rule_h0_buf");
        mTemps.push_back(h0_zero);
        CUDA_CHECK(cudaMemsetAsync(h0_zero.Data, 0, h0_zero.nelem() * sizeof(float), stream));
        Tensor ht_scratch = mRunState.temp_alloc(ETensorDType::FP32, {1, H, K, V}, "gated_delta_rule_ht_dummy");
        mTemps.push_back(ht_scratch);
        Tensor dht_zero = mRunState.temp_alloc(ETensorDType::FP32, {1, H, K, V}, "gated_delta_rule_dht_zero");
        mTemps.push_back(dht_zero);
        CUDA_CHECK(cudaMemsetAsync(dht_zero.Data, 0, dht_zero.nelem() * sizeof(float), stream));
        Tensor dh0_scratch = mRunState.temp_alloc(ETensorDType::FP32, {1, H, K, V}, "gated_delta_rule_dh0_scratch");
        mTemps.push_back(dh0_scratch);

        const unsigned Hu = static_cast<unsigned>(H);
        cublasHandle_t handle = mRunState.cublas_handle();
        cublasSetStream(handle, stream);
        for (const GdnDocument& doc : docs) {
            const long o = doc.offset;
            const int NTd = cdiv(static_cast<int>(doc.length), BT);
            int32_t Td = static_cast<int32_t>(doc.length);
            int32_t one = 1;
            float sv = scale;
            void* qd = at(q_eff, o * H * K, q.DType);
            void* kd = at(k_eff, o * H * K, k.DType);
            void* vd = at(v.Data, o * H * V, v.DType);
            void* gin = at(g_input.Data, o * H, g_input.DType);
            void* gc = at(g_cum.Data, o * H, ETensorDType::FP32);
            void* bd = at(beta.Data, o * H, beta.DType);
            void* Ad = at(A.Data, o * H * BT, ETensorDType::FP32);
            void* Aid = at(Ai.Data, o * H * BT, ETensorDType::BF16);
            void* wd = at(w.Data, o * H * K, ETensorDType::BF16);
            void* ud = at(u_buf.Data, o * H * V, ETensorDType::BF16);
            void* vnd = at(v_new.Data, o * H * V, ETensorDType::BF16);
            void* hd = at(h.Data, doc.chunk * H * K * V, ETensorDType::BF16);
            void* dhd = at(dh.Data, doc.chunk * H * K * V, ETensorDType::BF16);
            void* dod = at(d_out.Data, o * H * V, d_out.DType);
            void* dvd = at(d_v->Data, o * H * V, d_v->DType);
            void* dv2d = at(dv2.Data, o * H * V, ETensorDType::BF16);
            void* dqd = at(dq_data, o * H * K, q.DType);
            void* dkd = at(dk_data, o * H * K, k.DType);
            void* dwd = at(dw.Data, o * H * K, ETensorDType::BF16);
            void* dbd = at(d_beta->Data, o * H, d_beta->DType);
            void* dgwyd = at(dg_wy.Data, o * H, ETensorDType::FP32);
            void* dgnk = dg_nk.Data;
            void* h0d = h0_zero.Data;
            void* htd = ht_scratch.Data;
            void* dhtd = dht_zero.Data;
            void* dh0d = dh0_scratch.Data;
            // Recompute the document's forward intermediates.
            {
                void* args[] = {&gin, &gc, &Td};
                mGdrKernels.cumsum_fwd({static_cast<unsigned>(NTd), Hu, 1}, args, 3, stream);
            }
            {
                void* args[] = {&kd, &gc, &bd, &Ad, &Td};
                mGdrKernels.kkt_fwd({static_cast<unsigned>(NTd), Hu, 1}, args, 5, stream);
            }
            {
                void* args[] = {&Ad, &Aid, &Td};
                mGdrKernels.solve_tril({static_cast<unsigned>(NTd), Hu, 1}, args, 3, stream);
            }
            {
                void* args[] = {&kd, &vd, &bd, &wd, &ud, &Aid, &gc, &Td};
                mGdrKernels.wy_fwd({static_cast<unsigned>(NTd), Hu, 1}, args, 8, stream);
            }
            {
                void* args[] = {&kd, &ud, &wd, &vnd, &gc, &hd, &h0d, &htd, &Td};
                mGdrKernels.fwd_h({static_cast<unsigned>(cdiv(static_cast<int>(V), BV_h)), Hu, 1}, args, 9, stream);
            }
            // Backward.
            {
                void* args[] = {&qd, &kd, &gc, &dod, &dvd, &sv, &Td};
                mGdrKernels.bwd_dv_local({static_cast<unsigned>(NTd), Hu, 1}, args, 7, stream);
            }
            {
                void* args[] = {&qd, &kd, &wd, &gc, &dhtd, &dh0d, &dod, &dhd, &dvd, &dv2d, &sv, &Td};
                mGdrKernels.bwd_dhu({static_cast<unsigned>(cdiv(static_cast<int>(V), BV_dhu)), Hu, 1}, args, 12, stream);
            }
            {
                void* args[] = {&qd, &kd, &vnd, &gc, &hd, &dod, &dhd, &dqd, &dkd, &dwd, &dv2d, &dgnk, &sv, &one, &Td};
                mGdrKernels.bwd_dqkwg({static_cast<unsigned>(NK), static_cast<unsigned>(NTd), Hu}, args, 15, stream);
            }
            // dg = sum over the K blocks, into this document's slice.
            {
                const long n = doc.length * H;
                float* dg_doc = static_cast<float*>(at(d_g->Data, o * H, ETensorDType::FP32));
                CUDA_CHECK(cudaMemcpyAsync(dg_doc, dg_nk.Data, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                for (int nk = 1; nk < NK; ++nk) {
                    const float alpha = 1.0f;
                    cublasSaxpy(handle, static_cast<int>(n), &alpha, dg_nk.get<float>() + nk * n, 1, dg_doc, 1);
                }
            }
            {
                void* args[] = {&kd, &vd, &bd, &gc, &Aid, &dwd, &dv2d, &dkd, &dvd, &dbd, &dgwyd, &Td};
                mGdrKernels.bwd_wy({static_cast<unsigned>(NTd), Hu, 1}, args, 12, stream);
            }
        }
        // dg += dg_wy, then the reverse cumulative sum within each document's own chunks.
        {
            const float alpha = 1.0f;
            cublasSaxpy(handle, static_cast<int>(B * T * H), &alpha, dg_wy.get<float>(), 1, d_g->get<float>(), 1);
        }
        Tensor dg_out = mRunState.temp_alloc(d_g->DType, {B, T, H}, "gated_delta_rule_dg_out");
        mTemps.push_back(dg_out);
        for (const GdnDocument& doc : docs) {
            const long o = doc.offset;
            int32_t Td = static_cast<int32_t>(doc.length);
            void* dg_in = at(d_g->Data, o * H, d_g->DType);
            void* dg_o = at(dg_out.Data, o * H, dg_out.DType);
            void* args[] = {&dg_in, &dg_o, &Td};
            mGdrKernels.cumsum_rev({static_cast<unsigned>(cdiv(static_cast<int>(doc.length), BT)), Hu, 1}, args, 3,
                                   stream);
        }
        CUDA_CHECK(
            cudaMemcpyAsync(d_g->Data, dg_out.Data, d_g->nelem() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        fill_zero(*d_initial, stream);
    } else {
        // ---- Recompute forward intermediates ----
        if (debug_replay) fprintf(stderr, "[GDR_BWD] recomputing forward intermediates...\n");
        // g_cum
        Tensor g_cum = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_g_cum");
        mTemps.push_back(g_cum);
        {
            void* g_in = g_input.Data;
            void* g_out = g_cum.Data;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&g_in, &g_out, &Tv};
            mGdrKernels.cumsum_fwd({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 3, stream);
        }
        // A, Ai
        Tensor A = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H, BT}, "gated_delta_rule_A");
        mTemps.push_back(A);
        {
            void* gp = g_cum.Data;
            void* bp = beta.Data;
            void* ap = A.Data;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&k_eff, &gp, &bp, &ap, &Tv};
            mGdrKernels.kkt_fwd({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 5, stream);
        }
        Tensor Ai = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, BT}, "gated_delta_rule_Ai");
        mTemps.push_back(Ai);
        CUDA_CHECK(cudaMemsetAsync(Ai.Data, 0, Ai.nelem() * 2, stream));
        {
            void* ap = A.Data;
            void* aip = Ai.Data;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&ap, &aip, &Tv};
            mGdrKernels.solve_tril({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 3, stream);
        }
        // w, u
        Tensor w = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, K}, "gated_delta_rule_w");
        mTemps.push_back(w);
        Tensor u_buf = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_u_buf");
        mTemps.push_back(u_buf);
        {
            void* vp = v.Data;
            void* bp = beta.Data;
            void* wp = w.Data;
            void* up = u_buf.Data;
            void* aip = Ai.Data;
            void* gp = g_cum.Data;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&k_eff, &vp, &bp, &wp, &up, &aip, &gp, &Tv};
            mGdrKernels.wy_fwd({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 8, stream);
        }
        // h, v_new
        Tensor h = mRunState.temp_alloc(ETensorDType::BF16, {B, static_cast<long>(NT), H, K, V}, "gated_delta_rule_h");
        mTemps.push_back(h);
        Tensor ht_dummy = mRunState.temp_alloc(ETensorDType::FP32, {B, H, K, V}, "gated_delta_rule_ht_dummy");
        mTemps.push_back(ht_dummy);
        Tensor v_new = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_v_new");
        mTemps.push_back(v_new);

        void* h0_ptr;
        Tensor h0_buf;
        ChunkGdnState* chunk_gdn = nullptr;
        if (sequence_chunk_active()) {
            chunk_gdn = &chunk_gdn_state(static_cast<long>(B) * H * K * V, op_layer_idx(op));
            h0_ptr = chunk_gdn->states + static_cast<std::size_t>(sequence_chunk_idx()) * chunk_gdn->elems;
        } else if (initial_state && initial_state->DType == ETensorDType::FP32) {
            h0_ptr = initial_state->Data;
        } else {
            // FP32, as the forward (gdr_fwd_h takes h0 in FP32).
            h0_buf = mRunState.temp_alloc(ETensorDType::FP32, {B, H, K, V}, "gated_delta_rule_h0_buf");
            mTemps.push_back(h0_buf);
            if (initial_state) {
                convert_dtype(h0_buf.get<float>(), initial_state->get<nv_bfloat16>(), h0_buf.nelem(), stream);
            } else {
                CUDA_CHECK(cudaMemsetAsync(h0_buf.Data, 0, h0_buf.nelem() * sizeof(float), stream));
            }
            h0_ptr = h0_buf.Data;
        }
        {
            void* up = u_buf.Data;
            void* wp = w.Data;
            void* vnp = v_new.Data;
            void* gp = g_cum.Data;
            void* hp = h.Data;
            void* htp = ht_dummy.Data;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&k_eff, &up, &wp, &vnp, &gp, &hp, &h0_ptr, &htp, &Tv};
            mGdrKernels.fwd_h({static_cast<unsigned>(cdiv(static_cast<int>(V), BV_h)), static_cast<unsigned>(BH), 1},
                              args,
                              9,
                              stream);
        }

        // ---- Backward pipeline ----
        if (debug_replay) fprintf(stderr, "[GDR_BWD] starting backward pipeline...\n");

        // bwd_dv_local
        {
            void* gp = g_cum.Data;
            void* dop = d_out.Data;
            void* dvp = d_v->Data;
            float sv = scale;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&q_eff, &k_eff, &gp, &dop, &dvp, &sv, &Tv};
            mGdrKernels.bwd_dv_local({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 7, stream);
        }

        // bwd_dhu
        Tensor dh =
            mRunState.temp_alloc(ETensorDType::BF16, {B, static_cast<long>(NT), H, K, V}, "gated_delta_rule_dh");
        mTemps.push_back(dh);
        Tensor dv2 = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, V}, "gated_delta_rule_dv2");
        mTemps.push_back(dv2);
        {
            void* wp = w.Data;
            void* gp = g_cum.Data;
            void* dhtp = d_final_state ? d_final_state->Data : nullptr;
            if (chunk_gdn) {
                // Reverse carry: d(final state of this chunk) = d(initial state)
                // emitted by the NEXT chunk's backward (zeroed at sweep start for
                // the last chunk, whose final state is unused).
                dhtp = chunk_gdn->d_state;
            }
            Tensor dht_zero;
            if (!dhtp) {
                dht_zero = mRunState.temp_alloc(ETensorDType::FP32, {B, H, K, V}, "gated_delta_rule_dht_zero");
                mTemps.push_back(dht_zero);
                CUDA_CHECK(cudaMemsetAsync(dht_zero.Data, 0, dht_zero.nelem() * sizeof(float), stream));
                dhtp = dht_zero.Data;
            }
            void* dh0p = d_initial->Data;
            void* dop = d_out.Data;
            void* dhp = dh.Data;
            void* dvp = d_v->Data;
            void* dv2p = dv2.Data;
            float sv = scale;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&q_eff, &k_eff, &wp, &gp, &dhtp, &dh0p, &dop, &dhp, &dvp, &dv2p, &sv, &Tv};
            mGdrKernels.bwd_dhu(
                {static_cast<unsigned>(cdiv(static_cast<int>(V), BV_dhu)), static_cast<unsigned>(BH), 1},
                args,
                12,
                stream);
        }

        if (chunk_gdn) {
            // Hand this chunk's d_initial to the previous chunk's backward. The
            // kernel above consumed the old carry (dht) before this copy, and
            // both run on the same stream — no hazard.
            CUDA_CHECK(cudaMemcpyAsync(chunk_gdn->d_state,
                                       d_initial->Data,
                                       chunk_gdn->elems * sizeof(float),
                                       cudaMemcpyDeviceToDevice,
                                       stream));
        }

        // bwd_dqkwg
        Tensor dw = mRunState.temp_alloc(ETensorDType::BF16, {B, T, H, K}, "gated_delta_rule_dw");
        mTemps.push_back(dw);
        Tensor dg_nk =
            mRunState.temp_alloc(ETensorDType::FP32, {static_cast<long>(NK), B, T, H}, "gated_delta_rule_dg_nk");
        mTemps.push_back(dg_nk);
        {
            void* vnp = v_new.Data;
            void* gp = g_cum.Data;
            void* hp = h.Data;
            void* dop = d_out.Data;
            void* dhp = dh.Data;
            void* dwp = dw.Data;
            void* dv2p = dv2.Data;
            void* dgnkp = dg_nk.Data;
            float sv = scale;
            int32_t Bv = static_cast<int32_t>(B);
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] =
                {&q_eff, &k_eff, &vnp, &gp, &hp, &dop, &dhp, &dq_data, &dk_data, &dwp, &dv2p, &dgnkp, &sv, &Bv, &Tv};
            mGdrKernels.bwd_dqkwg({static_cast<unsigned>(NK), static_cast<unsigned>(NT), static_cast<unsigned>(BH)},
                                  args,
                                  15,
                                  stream);
        }
        const long dg_bth = B * T * H;

        // TODO: dg_nk reduction across NK dimension needs a small kernel or cumsum approach.
        // For now, the dg reduction is deferred to the cumsum_rev step below, which
        // expects a pre-reduced dg tensor. We handle the NK reduction via a simple
        // device-side sum using the host-side temp approach.
        // Sum dg_nk[NK, B, T, H] -> dg[B, T, H]
        // dg is d_g output. We sum in-place.
        {
            // Simple approach: use first slice as accumulator, add remaining slices.
            // For NK=2 (typical), this is just one addition.
            float* dg_base = dg_nk.get<float>();
            float* dg_out_ptr = d_g->get<float>();
            // Copy first slice
            CUDA_CHECK(cudaMemcpyAsync(dg_out_ptr, dg_base, dg_bth * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            for (int nk = 1; nk < NK; ++nk) {
                // dg_out += dg_nk[nk]
                // Use a simple element-wise add via cublas or a tiny kernel.
                // For correctness, use cuBLAS saxpy: y = alpha*x + y
                float alpha = 1.0f;
                cublasHandle_t handle = mRunState.cublas_handle();
                cublasSetStream(handle, stream);
                cublasSaxpy(handle, static_cast<int>(dg_bth), &alpha, dg_base + nk * dg_bth, 1, dg_out_ptr, 1);
            }
        }

        // bwd_wy: (k, v, beta, g, Ai, dw, dv2, dk, dv, db, dg_wy, T)
        Tensor dg_wy = mRunState.temp_alloc(ETensorDType::FP32, {B, T, H}, "gated_delta_rule_dg_wy");
        mTemps.push_back(dg_wy);
        {
            void* vp = v.Data;
            void* bp = beta.Data;
            void* gp = g_cum.Data;
            void* aip = Ai.Data;
            void* dwp = dw.Data;
            void* dv2p = dv2.Data;
            void* dvp = d_v->Data;
            void* dbp = d_beta->Data;
            void* dgwyp = dg_wy.Data;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&k_eff, &vp, &bp, &gp, &aip, &dwp, &dv2p, &dk_data, &dvp, &dbp, &dgwyp, &Tv};
            mGdrKernels.bwd_wy({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 12, stream);
        }

        // dg += dg_wy
        {
            float alpha = 1.0f;
            cublasHandle_t handle = mRunState.cublas_handle();
            cublasSetStream(handle, stream);
            cublasSaxpy(handle, static_cast<int>(B * T * H), &alpha, dg_wy.get<float>(), 1, d_g->get<float>(), 1);
        }

        // cumsum_rev: reverse cumulative sum for dg
        Tensor dg_out = mRunState.temp_alloc(d_g->DType, {B, T, H}, "gated_delta_rule_dg_out");
        mTemps.push_back(dg_out);
        {
            void* dg_in = d_g->Data;
            void* dg_outp = dg_out.Data;
            int32_t Tv = static_cast<int32_t>(T);
            void* args[] = {&dg_in, &dg_outp, &Tv};
            mGdrKernels.cumsum_rev({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 3, stream);
        }
        // Copy result back to d_g output
        CUDA_CHECK(
            cudaMemcpyAsync(d_g->Data, dg_out.Data, d_g->nelem() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }

    // L2 norm backward: map dq_norm/dk_norm -> dq/dk
    if (use_l2norm) {
        // l2norm_bwd(x_norm, rstd, dout, dx, T)
        {
            void* xn = q_norm_bwd.Data;
            void* r = q_rstd_bwd.Data;
            void* dout = dq_norm_buf.Data;
            void* dx = d_q->Data;
            int32_t T_val = static_cast<int32_t>(T);
            void* args[] = {&xn, &r, &dout, &dx, &T_val};
            mGdrKernels.l2norm_bwd_q({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 5, stream);
        }
        {
            void* xn = k_norm_bwd.Data;
            void* r = k_rstd_bwd.Data;
            void* dout = dk_norm_buf.Data;
            void* dx = d_k->Data;
            int32_t T_val = static_cast<int32_t>(T);
            void* args[] = {&xn, &r, &dout, &dx, &T_val};
            mGdrKernels.l2norm_bwd_q({static_cast<unsigned>(NT), static_cast<unsigned>(BH), 1}, args, 5, stream);
        }
    }

    if (mComm && mComm->ep_enabled() && (mComm->dp_size() == 1)) {
        mComm->all_reduce_avg(*d_g, stream);
    }

    CUDA_CHECK(cudaGetLastError());

    if (op.outputs.size() > 0 && !op.outputs[0].name.empty()) store_tensor(op.outputs[0], *d_q);
    if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) store_tensor(op.outputs[1], *d_k);
    if (op.outputs.size() > 2 && !op.outputs[2].name.empty()) store_tensor(op.outputs[2], *d_v);
    if (op.outputs.size() > 3 && !op.outputs[3].name.empty()) store_tensor(op.outputs[3], *d_g);
    if (op.outputs.size() > 4 && !op.outputs[4].name.empty()) store_tensor(op.outputs[4], *d_beta);
    if (op.outputs.size() > 5 && !op.outputs[5].name.empty()) store_tensor(op.outputs[5], *d_initial);
}

namespace {

// -----------------------------------------------------------------------------
// Qwen3.5 chunk gated delta rule backward rule
// Forward: out, final_state = chunk_gated_delta_rule(q, k, v, g, beta, initial_state?)
// Backward: dq, dk, dv, dg, d_beta, d_initial_state =
//           chunk_gated_delta_rule_backward(d_out, d_final_state, q, k, v, g, beta, initial_state?)
// -----------------------------------------------------------------------------
std::vector<Operation> chunk_gated_delta_rule_backward_rule(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;

    const auto& fwd = ctx.fwd_op;
    if (fwd.inputs.size() < 5) {
        return ops;
    }

    std::string q = fwd.inputs[0];
    std::string k = fwd.inputs[1];
    std::string v = fwd.inputs[2];
    std::string g = fwd.inputs[3];
    std::string beta = fwd.inputs[4];
    std::string initial_state = (fwd.inputs.size() > 5) ? fwd.inputs[5] : "";

    auto resolve_ref = [&](const std::string& name) -> std::string {
        if (name.empty()) return "";
        return ctx.is_param(name) ? name : saved_ref(name);
    };

    std::vector<std::string> inputs;
    inputs.push_back(ctx.d_output);                                      // d_out
    inputs.push_back(ctx.d_outputs.size() > 1 ? ctx.d_outputs[1] : "");  // d_final_state (optional)
    inputs.push_back(resolve_ref(q));
    inputs.push_back(resolve_ref(k));
    inputs.push_back(resolve_ref(v));
    inputs.push_back(resolve_ref(g));
    inputs.push_back(resolve_ref(beta));
    if (!initial_state.empty()) {
        inputs.push_back(resolve_ref(initial_state));
    }

    std::vector<std::string> outputs;
    outputs.push_back(ctx.needs_grad(0) ? ctx.d_inputs[0] : "");  // d_q
    outputs.push_back(ctx.needs_grad(1) ? ctx.d_inputs[1] : "");  // d_k
    outputs.push_back(ctx.needs_grad(2) ? ctx.d_inputs[2] : "");  // d_v
    outputs.push_back(ctx.needs_grad(3) ? ctx.d_inputs[3] : "");  // d_g
    outputs.push_back(ctx.needs_grad(4) ? ctx.d_inputs[4] : "");  // d_beta
    if (!initial_state.empty() && ctx.needs_grad(5)) {
        outputs.push_back(ctx.d_inputs[5]);  // d_initial_state
    }

    AttrMap attrs = copy_attrs(fwd.attrs, {"chunk_size", "scale", "use_qk_l2norm_in_kernel"}, "chunk_gated_delta_rule");

    ops.push_back(make_operation("chunk_gated_delta_rule_backward_" + std::to_string(ctx.op_counter++),
                                 "chunk_gated_delta_rule_backward",
                                 "chunk_gated_delta_rule_backward",
                                 inputs,
                                 outputs,
                                 attrs));

    return ops;
}

}  // namespace

// Upper bound on stack bytes that `bwd_chunk_gated_delta_rule` allocates
// internally. The dispatch recomputes the forward (g_cum, A, Ai, w, u, h,
// v_new, h0_buf, q/k norm temps) and allocates additional backward temps
// (dh, dv2, dht_zero, dw, dg_*). Each is rounded up to the 4 KiB stack
// alignment independently — see `DeviceMemoryStack::allocate`.
//
// Inputs (validated at compile time, see shape signatures below):
//   inputs[2] = q    [B, T, H, K]
//   inputs[4] = v    [B, T, H_v, V]   (H_v may differ from H for GQA)
long cgr_backward_stack_bound(const CompiledOp& op, const BufferPlan& plan) {
    long H = 0, K = 0, V = 0;
    if (op.inputs.size() >= 3 && op.inputs[2].shape.size() == 4) {
        H = op.inputs[2].shape[2];
        K = op.inputs[2].shape[3];
    }
    if (op.inputs.size() >= 5 && op.inputs[4].shape.size() == 4) {
        V = op.inputs[4].shape[3];
    }
    if (H <= 0 || K <= 0 || V <= 0) return 0;

    const long B = plan.B;
    const long T = plan.T;
    const long chunk_size = op.attrs.chunk_size > 0 ? static_cast<long>(op.attrs.chunk_size) : 64L;
    const long NT = (T + chunk_size - 1) / chunk_size;
    constexpr long BF16 = 2, FP32 = 4;

    long bytes = 0;
    // Forward recompute temps
    bytes += align_stack_bytes(B * T * H * FP32);               // g_cum
    bytes += align_stack_bytes(B * T * H * chunk_size * FP32);  // A
    bytes += align_stack_bytes(B * T * H * chunk_size * BF16);  // Ai
    bytes += align_stack_bytes(B * T * H * K * BF16);           // w
    bytes += align_stack_bytes(B * T * H * V * BF16);           // u
    bytes += align_stack_bytes(B * NT * H * K * V * BF16);      // h
    bytes += align_stack_bytes(B * H * K * V * FP32);           // ht_dummy
    bytes += align_stack_bytes(B * T * H * V * BF16);           // v_new
    bytes += align_stack_bytes(B * H * K * V * BF16);           // h0_buf
    // L2-norm temps (forward + backward): q_norm, k_norm, dq_norm, dk_norm + rstds.
    bytes += align_stack_bytes(B * T * H * K * BF16) * 4;
    bytes += align_stack_bytes(B * T * H * FP32) * 4;
    // Backward-specific temps
    // Empty gradient outputs use stack temporaries so absent optional grads do
    // not accumulate persistent cudaMalloc buffers across layers.
    bytes += align_stack_bytes(B * T * H * K * BF16) * 2;   // d_q/d_k fallback
    bytes += align_stack_bytes(B * T * H * V * BF16);       // d_v fallback
    bytes += align_stack_bytes(B * T * H * FP32) * 2;       // d_g/d_beta fallback
    bytes += align_stack_bytes(B * H * K * V * FP32);       // d_initial fallback
    bytes += align_stack_bytes(B * NT * H * K * V * BF16);  // dh
    bytes += align_stack_bytes(B * T * H * V * BF16);       // dv2
    bytes += align_stack_bytes(B * H * K * V * FP32);       // dht_zero
    bytes += align_stack_bytes(B * T * H * K * BF16);       // dw
    bytes += align_stack_bytes(B * T * H * FP32);           // dg_wy
    bytes += align_stack_bytes(B * T * H * FP32);           // dg_out
    // NK depends on the autotuned bwd_dqkwg BK (not known at planning time);
    // bound with the smallest tile the autotuner may pick (BK=32 -> NK=cdiv(K,32)).
    const long NK = std::max(1L, (K + 31) / 32);
    bytes += align_stack_bytes(NK * B * T * H * FP32);  // dg_nk
    return bytes;
}

}  // namespace dsl

REGISTER_AUTODIFF("chunk_gated_delta_rule", ::dsl::chunk_gated_delta_rule_backward_rule);
REGISTER_STACK_BOUND("chunk_gated_delta_rule_backward", ChunkGatedDeltaRuleBackward, ::dsl::cgr_backward_stack_bound);

// ---------------------------------------------------------------------------
// Shape signatures (Phase 2c)
// ---------------------------------------------------------------------------
namespace dsl {
namespace shape_checker {
namespace {

// ------------------------------------------------------------------------
// Qwen3.5 gated delta rule forward ops
// chunk_gated_delta_rule
// ------------------------------------------------------------------------
const int _chunk_gated_delta_rule_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "chunk_gated_delta_rule";
    sig.min_inputs = 5;
    sig.max_inputs = 6;
    sig.min_outputs = 1;
    sig.max_outputs = 2;
    sig.validator = [](const auto& inputs, const auto& outputs, const AttrMap&, const ShapeEnv&) {
        if (inputs.size() < 5 || outputs.empty()) {
            return std::make_optional(
                ShapeValidationError{"chunk_gated_delta_rule: requires 5-6 inputs and 1-2 outputs"});
        }

        const auto& q = inputs[0];
        const auto& k = inputs[1];
        const auto& v = inputs[2];
        const auto& g = inputs[3];
        const auto& beta = inputs[4];

        if (auto err = validators::check_rank(q, 4, "q", "chunk_gated_delta_rule")) return err;
        if (auto err = validators::check_rank(k, 4, "k", "chunk_gated_delta_rule")) return err;
        if (auto err = validators::check_rank(v, 4, "v", "chunk_gated_delta_rule")) return err;
        if (auto err = validators::check_rank(g, 3, "g", "chunk_gated_delta_rule")) return err;
        if (auto err = validators::check_rank(beta, 3, "beta", "chunk_gated_delta_rule")) return err;

        if (q[0] != k[0] || q[1] != k[1] || q[2] != k[2] || q[3] != k[3]) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule: q and k must have the same shape"});
        }
        if (q[0] != v[0] || q[1] != v[1] || q[2] != v[2]) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule: q/k and v must share B/T/H"});
        }
        if (g[0] != q[0] || g[1] != q[1] || g[2] != q[2]) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule: g must be [B,T,H]"});
        }
        if (beta[0] != q[0] || beta[1] != q[1] || beta[2] != q[2]) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule: beta must be [B,T,H]"});
        }

        if (inputs.size() > 5 && !inputs[5].empty()) {
            const auto& initial_state = inputs[5];
            if (auto err = validators::check_rank(initial_state, 4, "initial_state", "chunk_gated_delta_rule")) {
                return err;
            }
            if (initial_state[0] != q[0] || initial_state[1] != q[2] || initial_state[2] != q[3] ||
                initial_state[3] != v[3]) {
                return std::make_optional(
                    ShapeValidationError{"chunk_gated_delta_rule: initial_state must be [B,H,K,V]"});
            }
        }

        if (!outputs[0].empty()) {
            const auto& out = outputs[0];
            if (auto err = validators::check_rank(out, 4, "out", "chunk_gated_delta_rule")) return err;
            if (out[0] != q[0] || out[1] != q[1] || out[2] != q[2] || out[3] != v[3]) {
                return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule: out must be [B,T,H,V]"});
            }
        }
        if (outputs.size() > 1 && !outputs[1].empty()) {
            const auto& final_state = outputs[1];
            if (auto err = validators::check_rank(final_state, 4, "final_state", "chunk_gated_delta_rule")) {
                return err;
            }
            if (final_state[0] != q[0] || final_state[1] != q[2] || final_state[2] != q[3] || final_state[3] != v[3]) {
                return std::make_optional(
                    ShapeValidationError{"chunk_gated_delta_rule: final_state must be [B,H,K,V]"});
            }
        }

        return std::optional<ShapeValidationError>();
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();

// ------------------------------------------------------------------------
// Qwen3.5 chunk gated delta rule backward
// ------------------------------------------------------------------------
const int _chunk_gated_delta_rule_backward_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "chunk_gated_delta_rule_backward";
    sig.min_inputs = 7;
    sig.max_inputs = 8;
    sig.min_outputs = 5;
    sig.max_outputs = 6;
    sig.validator = [](const auto& inputs, const auto& outputs, const AttrMap&, const ShapeEnv&) {
        if (inputs.size() < 7 || outputs.size() < 5) {
            return std::make_optional(
                ShapeValidationError{"chunk_gated_delta_rule_backward: requires 7-8 inputs and 5-6 outputs"});
        }

        const auto& d_out = inputs[0];
        const auto& q = inputs[2];
        const auto& k = inputs[3];
        const auto& v = inputs[4];
        const auto& g = inputs[5];
        const auto& beta = inputs[6];

        if (auto err = validators::check_rank(d_out, 4, "d_out", "chunk_gated_delta_rule_backward")) return err;
        if (auto err = validators::check_rank(q, 4, "q", "chunk_gated_delta_rule_backward")) return err;
        if (auto err = validators::check_rank(k, 4, "k", "chunk_gated_delta_rule_backward")) return err;
        if (auto err = validators::check_rank(v, 4, "v", "chunk_gated_delta_rule_backward")) return err;
        if (auto err = validators::check_rank(g, 3, "g", "chunk_gated_delta_rule_backward")) return err;
        if (auto err = validators::check_rank(beta, 3, "beta", "chunk_gated_delta_rule_backward")) return err;

        if (!inputs[1].empty()) {
            if (auto err = validators::check_rank(inputs[1], 4, "d_final_state", "chunk_gated_delta_rule_backward")) {
                return err;
            }
        }
        if (inputs.size() > 7 && !inputs[7].empty()) {
            if (auto err = validators::check_rank(inputs[7], 4, "initial_state", "chunk_gated_delta_rule_backward")) {
                return err;
            }
        }

        if (q[0] != k[0] || q[1] != k[1] || q[2] != k[2] || q[3] != k[3]) {
            return std::make_optional(
                ShapeValidationError{"chunk_gated_delta_rule_backward: q and k must have the same shape"});
        }
        if (q[0] != v[0] || q[1] != v[1] || q[2] != v[2]) {
            return std::make_optional(
                ShapeValidationError{"chunk_gated_delta_rule_backward: q/k and v must share B/T/H"});
        }
        if (d_out[0] != v[0] || d_out[1] != v[1] || d_out[2] != v[2] || d_out[3] != v[3]) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule_backward: d_out must be [B,T,H,V]"});
        }
        if (g[0] != q[0] || g[1] != q[1] || g[2] != q[2]) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule_backward: g must be [B,T,H]"});
        }
        if (beta[0] != q[0] || beta[1] != q[1] || beta[2] != q[2]) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule_backward: beta must be [B,T,H]"});
        }

        if (!outputs[0].empty() && outputs[0] != q) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule_backward: d_q must match q shape"});
        }
        if (!outputs[1].empty() && outputs[1] != k) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule_backward: d_k must match k shape"});
        }
        if (!outputs[2].empty() && outputs[2] != v) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule_backward: d_v must match v shape"});
        }
        if (!outputs[3].empty() && outputs[3] != g) {
            return std::make_optional(ShapeValidationError{"chunk_gated_delta_rule_backward: d_g must match g shape"});
        }
        if (!outputs[4].empty() && outputs[4] != beta) {
            return std::make_optional(
                ShapeValidationError{"chunk_gated_delta_rule_backward: d_beta must match beta shape"});
        }
        if (outputs.size() > 5 && !outputs[5].empty()) {
            const auto& d_initial_state = outputs[5];
            if (auto err =
                    validators::check_rank(d_initial_state, 4, "d_initial_state", "chunk_gated_delta_rule_backward")) {
                return err;
            }
            if (d_initial_state[0] != q[0] || d_initial_state[1] != q[2] || d_initial_state[2] != q[3] ||
                d_initial_state[3] != v[3]) {
                return std::make_optional(
                    ShapeValidationError{"chunk_gated_delta_rule_backward: d_initial_state must be [B,H,K,V]"});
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
