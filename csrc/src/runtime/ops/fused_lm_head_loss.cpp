#include "runtime/executor/compiled_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "runtime/executor/compiled_ops_helpers.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/op_shape_signatures.h"
#include "runtime/executor/op_registry.h"
#include "runtime/dsl/dsl_weight_manager.h"
#include "runtime/executor/graph_executor_helpers.h"
#include "runtime/executor/graph_executor_utils.h"
#include "kernels/kernels.h"
#include "kernels/decode.h"
#include "kernels/value_head.h"
#include "recipes/recipe.h"
#include "utilities/comm.h"
#include "utilities/dtype.h"

namespace dsl {

namespace {

//! Set once cuBLASLt has refused an FP8 LM-head matmul; see warn_fp8_lm_head_fallback().
bool& fp8_lm_head_unsupported() {
    static bool unsupported = false;
    return unsupported;
}

bool fp8_lm_head_enabled(const recipes::Recipe* recipe) {
    static const bool enabled = (std::getenv("SUROGATE_DISABLE_FP8_LMHEAD") == nullptr);
    return enabled && !fp8_lm_head_unsupported() && recipe && recipe->is_fp8_hybrid();
}

const Tensor* find_cached_lm_head(std::unordered_map<std::string, FP8WeightCacheEntry>* cache,
                                  const std::string& name,
                                  long rows,
                                  long cols) {
    if (!cache) {
        return nullptr;
    }
    const char* fallbacks[] = {"lm_head", "lm_head_weight"};
    const std::string* names[] = {&name, nullptr, nullptr};
    std::string fallback0 = fallbacks[0];
    std::string fallback1 = fallbacks[1];
    names[1] = &fallback0;
    names[2] = &fallback1;

    for (const std::string* key : names) {
        auto it = cache->find(*key);
        if (it == cache->end() || !it->second.initialized || !it->second.weight.Data) {
            continue;
        }
        const Tensor& cached = it->second.weight;
        if (cached.DType == ETensorDType::FP8_E4M3 && cached.Rank == 2 && cached.Sizes[0] == rows &&
            cached.Sizes[1] == cols && cached.scale()) {
            return &cached;
        }
    }
    return nullptr;
}

//! \brief Record that cuBLASLt could not serve an FP8 LM-head matmul, and say so once.
//!
//! cuBLASLt does not have an FP8 algorithm for every shape: a large vocabulary makes the
//! logits GEMM's M dimension far larger than a typical projection, and on some GPUs the
//! heuristic returns nothing (CUBLAS_STATUS_NOT_SUPPORTED). matmul() cannot recover on
//! its own -- its cublasGemmEx fallback is compiled out for 1-byte types -- so the caller
//! reruns the operation in BF16, exactly as FP8HybridRecipe::forward_matmul does.
//!
//! The failure is a property of the shape and the GPU, not of a particular step, so latch
//! it: without that, every step would pay the quantize plus the doomed heuristic again
//! before falling back. The vocabulary is fixed for a run, so once one LM-head GEMM is
//! unsupported the FP8 LM head is unusable for that run.
void warn_fp8_lm_head_fallback(const char* phase, const std::exception& e) {
    const bool first = !fp8_lm_head_unsupported();
    fp8_lm_head_unsupported() = true;
    if (!first) return;
    fprintf(stderr,
            "[WARNING] FP8 LM-head %s unsupported for this shape, using BF16 LM head for the "
            "rest of the run: %s\n",
            phase,
            e.what());
}

}  // namespace

void CompiledExecutor::ensure_lmhead_compact_buffers(int BT) {
    if (BT <= mLmheadCompactBTCap) return;
    if (mLmheadCompactValidIdx) {
        cudaFree(mLmheadCompactValidIdx);
        mLmheadCompactValidIdx = nullptr;
    }
    if (mLmheadCompactNValidDev) {
        cudaFree(mLmheadCompactNValidDev);
        mLmheadCompactNValidDev = nullptr;
    }
    if (mLmheadCompactLogsumexp) {
        cudaFree(mLmheadCompactLogsumexp);
        mLmheadCompactLogsumexp = nullptr;
    }
    CUDA_CHECK(cudaMalloc(&mLmheadCompactValidIdx, static_cast<size_t>(BT) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&mLmheadCompactNValidDev, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&mLmheadCompactLogsumexp, static_cast<size_t>(BT) * sizeof(float)));
    mLmheadCompactBTCap = BT;
}

void CompiledExecutor::lm_head_logits_matmul(Tensor& logits,
                                             Tensor& weight,
                                             Tensor& xF_slice,
                                             const std::string& weight_name,
                                             int V,
                                             int C,
                                             int M) {
    const bool use_fp8_lm_head = fp8_lm_head_enabled(mRecipe);
    const Tensor* cached_weight = nullptr;
    if (use_fp8_lm_head && xF_slice.DType == ETensorDType::BF16 && logits.DType == ETensorDType::BF16) {
        cached_weight = find_cached_lm_head(mFP8Cache, weight_name, V, C);
    }
    if (cached_weight) {
        Tensor xF_fp8 =
            mRunState.temp_alloc(ETensorDType::FP8_E4M3, {static_cast<long>(M), static_cast<long>(C)}, "lm_head_x_fp8");
        Tensor xF_stats = mRunState.temp_alloc(ETensorDType::FP32, {Tensor::STATS_FLOATS}, "lm_head_x_fp8_stats");
        xF_fp8.Stats = xF_stats.get<float>();
        const long numel = static_cast<long>(M) * static_cast<long>(C);
        abs_max(xF_fp8.abs_max(), xF_slice, numel, mRunState.DeviceProp, mRunState.MainStream);
        quantize_with_abs_max(xF_fp8,
                              xF_fp8.scale(),
                              xF_slice,
                              xF_fp8.abs_max(),
                              numel,
                              mRunState.DeviceProp,
                              mRunState.MainStream);
        try {
            matmul(logits,
                   *cached_weight,
                   xF_fp8,
                   std::nullopt,
                   const_cast<Tensor*>(cached_weight)->scale(),
                   xF_fp8.scale(),
                   mRunState.CublasLtHandle,
                   mRunState.CuBlasWorkspace,
                   V,
                   M,
                   C,
                   swap_transpose(EMMTranspose::NT),
                   false,
                   mRunState.MainStream);
            mRunState.temp_free(xF_stats);
            mRunState.temp_free(xF_fp8);
            return;
        } catch (const std::runtime_error& e) {
            // Free before falling through: the temp allocator is a stack, and the BF16
            // matmul below must not see these still on it.
            mRunState.temp_free(xF_stats);
            mRunState.temp_free(xF_fp8);
            warn_fp8_lm_head_fallback("logits matmul", e);
        }
    }

    matmul(logits,
           weight,
           xF_slice,
           std::nullopt,
           nullptr,
           nullptr,
           mRunState.CublasLtHandle,
           mRunState.CuBlasWorkspace,
           V,
           M,
           C,
           swap_transpose(EMMTranspose::NT),
           false,
           mRunState.MainStream);
}

bool CompiledExecutor::lm_head_dx_matmul(Tensor& d_xF_slice,
                                         Tensor& dlogits,
                                         const std::string& weight_name,
                                         int V,
                                         int C,
                                         int M) {
    const bool use_fp8_lm_head = fp8_lm_head_enabled(mRecipe);
    const Tensor* cached_weight_t = nullptr;
    if (use_fp8_lm_head && d_xF_slice.DType == ETensorDType::BF16 && dlogits.DType == ETensorDType::BF16) {
        cached_weight_t = find_cached_lm_head(mFP8CacheT, weight_name, C, V);
    }
    if (!cached_weight_t) {
        return false;
    }

    Tensor dlogits_fp8 = mRunState.temp_alloc(ETensorDType::FP8_E5M2,
                                              {static_cast<long>(M), static_cast<long>(V)},
                                              "lm_head_dlogits_e5m2");
    Tensor dlogits_stats = mRunState.temp_alloc(ETensorDType::FP32, {Tensor::STATS_FLOATS}, "lm_head_dlogits_e5m2_stats");
    dlogits_fp8.Stats = dlogits_stats.get<float>();
    const long numel = static_cast<long>(M) * static_cast<long>(V);
    abs_max(dlogits_fp8.abs_max(), dlogits, numel, mRunState.DeviceProp, mRunState.MainStream);
    quantize_with_abs_max(dlogits_fp8,
                          dlogits_fp8.scale(),
                          dlogits,
                          dlogits_fp8.abs_max(),
                          numel,
                          mRunState.DeviceProp,
                          mRunState.MainStream);
    try {
        matmul(d_xF_slice,
               *cached_weight_t,
               dlogits_fp8,
               std::nullopt,
               const_cast<Tensor*>(cached_weight_t)->scale(),
               dlogits_fp8.scale(),
               mRunState.CublasLtHandle,
               mRunState.CuBlasWorkspace,
               C,
               M,
               V,
               EMMTranspose::TN,
               false,
               mRunState.MainStream);
    } catch (const std::runtime_error& e) {
        // Returning false is this function's "not done" contract; callers then run the
        // same product in BF16.
        mRunState.temp_free(dlogits_stats);
        mRunState.temp_free(dlogits_fp8);
        warn_fp8_lm_head_fallback("dx matmul", e);
        return false;
    }
    mRunState.temp_free(dlogits_stats);
    mRunState.temp_free(dlogits_fp8);
    return true;
}

void CompiledExecutor::dispatch_fused_lm_head_loss(const CompiledOp& op) {
    if (sequence_chunk_kv_sweep()) {
        // KV sweep of the chunked schedule: the loss belongs to the phase-B
        // re-forward/backward pair; computing it here would double-count
        // Losses/ValidTokenCount for accumulation micros past the first
        // (whose buffers the phase-B micro-0 zeroing does not reset) — and
        // the sweep does not need logits at all.
        ensure_output_tensor(op.outputs[0]);
        return;
    }
    Tensor& xF_flat = resolve_tensor(op.inputs[0]);
    Tensor& weight = resolve_tensor(op.inputs[1]);
    Tensor& targets = resolve_tensor(op.inputs[2]);
    Tensor& loss = ensure_output_tensor(op.outputs[0]);

    const long BT = xF_flat.Sizes[0];
    const int V = static_cast<int>(weight.Sizes[0]);
    const int C = static_cast<int>(weight.Sizes[1]);
    const int P = V;

    if (mRunState.value_head_w) {
        // Value-head mode (PPO critic): v[t] = xF[t] . w replaces the logits. Scoring returns v in the log-prob
        // buffer. The forward has no loss of its own (the caller supplies dL/dv); the per-token loss slots hold -v,
        // so every read that turns losses into log-probs (-loss: the dispatch-PP forward that keeps its boundaries,
        // forward_for_grpo) returns v as well. A reported step loss is then -sum(v), not a loss.
        if (mExecutionRequest && mExecutionRequest->generation_positions_cpu) {
            throw std::runtime_error("value-head mode: generation is not supported");
        }
        if (mRunState.value_head_columns != C) {
            throw std::runtime_error("value-head mode: head width differs from the hidden size");
        }
        if (mLogprobsGpu) {
            value_head_forward(mLogprobsGpu, xF_flat, mRunState.value_head_w, BT, C, mRunState.MainStream);
            if (mArgmaxGpu) {
                CUDA_CHECK(cudaMemsetAsync(mArgmaxGpu, 0xff, static_cast<std::size_t>(BT) * sizeof(std::int32_t),
                                           mRunState.MainStream));
            }
        }
        if (loss.Data) {
            if (loss.DType == ETensorDType::FP32 && static_cast<long>(loss.nelem()) == BT) {
                value_head_forward(loss.get<float>(), xF_flat, mRunState.value_head_w, BT, C, mRunState.MainStream,
                                   -1.0f);
            } else {
                // Paths that read -loss (dispatch-PP scoring) would silently get zeros instead of v.
                throw std::runtime_error("value-head mode: the loss buffer must be FP32 [B*T] to carry -v");
            }
        }
        return;
    }

    if (mExecutionRequest && mExecutionRequest->generation_positions_cpu) {
        const auto& request = *mExecutionRequest;
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(mRunState.MainStream, &capture_status));
        if (capture_status != cudaStreamCaptureStatusNone)
            throw std::logic_error(
                "Generation logits must execute outside capture: result addresses are request-local");
        const bool on_gpu = request.generation_logits_gpu.Data != nullptr;
        const auto stream = mRunState.MainStream;
        const long B = request.batch;
        const auto dtype = mRunState.non_block_activations().output.DType;
        if (!on_gpu && request.generation_logits_cpu.DType != dtype)
            throw std::runtime_error("generation logits dtype does not match the output buffer");
        Tensor logits = on_gpu ? request.generation_logits_gpu : mRunState.temp_alloc(dtype, {B, V}, "decode_logits");
        logits.Rank = 2;
        logits.Sizes[0] = B;
        logits.Sizes[1] = V;
        Tensor x = xF_flat;
        Tensor selected, positions;
        if (request.sequence != 1) {
            selected = mRunState.temp_alloc(x.DType, {B, C}, "decode_head_rows");
            positions = mRunState.temp_alloc(ETensorDType::INT32, {B}, "decode_head_positions");
            CUDA_CHECK(cudaMemcpyAsync(positions.Data,
                                       request.generation_positions_cpu,
                                       B * sizeof(int),
                                       cudaMemcpyHostToDevice,
                                       stream));
            decode_gather_rows(xF_flat, positions, selected, B, request.sequence, C, stream);
            x = selected;
        }
        x.Rank = 2;
        x.Sizes[0] = B;
        x.Sizes[1] = C;
        lm_head_logits_matmul(logits, weight, x, op.inputs[1].name, V, C, B);
        if (op.attrs.softcap > 0.0f) softcap_logits(logits, op.attrs.softcap, B, V, stream);
        if (!on_gpu)
            CUDA_CHECK(cudaMemcpyAsync(request.generation_logits_cpu.Data,
                                       logits.Data,
                                       logits.bytes(),
                                       cudaMemcpyDeviceToHost,
                                       stream));
        if (positions.Data) mRunState.Stack.free(positions);
        if (selected.Data) mRunState.Stack.free(selected);
        if (!on_gpu) mRunState.Stack.free(logits);
        return;
    }

    // Drop rows whose target == -100 before the matmul (lm-head row compaction).
    // Skipped only in logprob-extraction mode or when xF/weight aren't BF16
    // (v1 supports BF16 only). FP8-hybrid works through here because
    // lm_head_logits_matmul / lm_head_dx_matmul handle the FP8 cache lookup +
    // on-the-fly quantization for the gathered xF_compact / dlogits_compact
    // slices. NOTE: forward and backward gates MUST stay aligned so backward
    // reads the per-valid-row logsumexp the compact forward saved.
    // KD disables row compaction: the compact backward has no teacher-row
    // gather path. The kd_* request fields are set on both forward and
    // backward requests so this gate stays aligned with the backward's.
    if (mOptions.SkipIgnoredLMHeadRows && !mLogprobsGpu && !kd_active() && xF_flat.DType == ETensorDType::BF16 &&
        weight.DType == ETensorDType::BF16) {
        dispatch_fused_lm_head_loss_compact(op);
        return;
    }

    const int lmhead_chunks = std::max(1, mOptions.LMHeadChunks);
    const long nano_batch_size = BT / static_cast<long>(lmhead_chunks);
    const int n_chunks = (V + CROSS_ENTROPY_MAX_FUSED_SIZE - 1) / CROSS_ENTROPY_MAX_FUSED_SIZE;

    const bool need_lm_head =
        mWeightManager && (mWeightManager->is_streaming_enabled() || mWeightManager->is_offload_enabled());
    if (need_lm_head && mComm) {
        mWeightManager->gather_lm_head(*mComm, mRunState.MainStream);
    }
    const std::string weight_name = op.inputs.size() > 1 ? op.inputs[1].name : std::string();

    // -----------------------------------------------------------------------
    // Log-prob mode: compute log P(target | context) for all BT tokens, skip loss.
    // Chunked to fit within the output buffer (sized for nano_batch_size rows).
    // -----------------------------------------------------------------------
    if (mLogprobsGpu) {
        const std::size_t xf_stride_lp = get_dtype_size(xF_flat.DType);
        const std::size_t tgt_stride_lp = get_dtype_size(targets.DType);

        for (int nano_step = 0; nano_step < lmhead_chunks; ++nano_step) {
            const long token_offset = static_cast<long>(nano_step) * nano_batch_size;

            // Slice xF_flat for this chunk.
            Tensor xF_slice = xF_flat;
            xF_slice.Data = static_cast<std::byte*>(xF_slice.Data) +
                            static_cast<std::size_t>(token_offset) * xf_stride_lp * static_cast<std::size_t>(C);
            xF_slice.Sizes[0] = nano_batch_size;
            xF_slice.Sizes[1] = C;
            xF_slice.Rank = 2;

            // Slice targets for this chunk.
            Tensor tgt_slice = targets;
            tgt_slice.Data =
                static_cast<std::byte*>(tgt_slice.Data) + static_cast<std::size_t>(token_offset) * tgt_stride_lp;
            tgt_slice.Sizes[0] = nano_batch_size;
            tgt_slice.Rank = 1;

            // Logits buffer fits nano_batch_size rows.
            Tensor logits = mRunState.non_block_activations().output;
            logits.Sizes[0] = nano_batch_size;
            logits.Sizes[1] = V;
            logits.Rank = 2;

            lm_head_logits_matmul(logits, weight, xF_slice, weight_name, V, C, static_cast<int>(nano_batch_size));

            if (op.attrs.softcap > 0.0f) {
                softcap_logits(logits, op.attrs.softcap, static_cast<int>(nano_batch_size), V, mRunState.MainStream);
            }

            if (mInvTemperatureGpu) {
                const float* inv_t = mInvTemperatureGpu + token_offset;
                scale_logits_rows(logits, inv_t, static_cast<int>(nano_batch_size), V, P, mRunState.MainStream);
            }

            // Extract log-probs for this chunk into the correct offset of the output buffer.
            extract_logprobs(logits,
                             mLogprobsGpu + token_offset,
                             tgt_slice,
                             static_cast<int>(nano_batch_size),
                             V,
                             P,
                             mRunState.MainStream);
            if (mArgmaxGpu) {
                extract_argmax(logits,
                               mArgmaxGpu + token_offset,
                               tgt_slice,
                               static_cast<int>(nano_batch_size),
                               V,
                               P,
                               mRunState.MainStream);
            }
        }

        if (need_lm_head) {
            mWeightManager->release_lm_head(mRunState.MainStream);
        }
        return;
    }

    const std::size_t xf_stride = get_dtype_size(xF_flat.DType);
    const std::size_t tgt_stride = get_dtype_size(targets.DType);
    const std::size_t loss_stride = get_dtype_size(loss.DType);
    const std::size_t lse_stride = get_dtype_size(ETensorDType::FP32);
    const std::size_t chunk_lse_stride = lse_stride * static_cast<std::size_t>(n_chunks);

    for (int nano_step = 0; nano_step < lmhead_chunks; ++nano_step) {
        const long token_offset = static_cast<long>(nano_step) * nano_batch_size;

        Tensor xF_slice = xF_flat;
        xF_slice.Data = static_cast<std::byte*>(xF_slice.Data) +
                        static_cast<std::size_t>(token_offset) * xf_stride * static_cast<std::size_t>(C);
        xF_slice.Sizes[0] = nano_batch_size;
        xF_slice.Sizes[1] = C;
        xF_slice.Rank = 2;

        Tensor tgt_slice = targets;
        tgt_slice.Data = static_cast<std::byte*>(tgt_slice.Data) + static_cast<std::size_t>(token_offset) * tgt_stride;
        tgt_slice.Sizes[0] = nano_batch_size;
        tgt_slice.Rank = 1;

        Tensor loss_slice = loss;
        loss_slice.Data =
            static_cast<std::byte*>(loss_slice.Data) + static_cast<std::size_t>(token_offset) * loss_stride;
        loss_slice.Sizes[0] = nano_batch_size;
        loss_slice.Rank = 1;

        Tensor logits = mRunState.non_block_activations().output;
        logits.Sizes[0] = nano_batch_size;
        logits.Sizes[1] = V;
        logits.Rank = 2;

        lm_head_logits_matmul(logits, weight, xF_slice, weight_name, V, C, static_cast<int>(nano_batch_size));

        const bool fuse_softcap_forward = (op.attrs.softcap > 0.0f) && (mInvTemperatureGpu == nullptr);

        // Logit softcapping: softcap * tanh(logits / softcap). For the normal
        // SFT path, cross-entropy can consume raw logits and apply softcap
        // internally, avoiding a standalone full-logit tensor pass.
        if ((op.attrs.softcap > 0.0f) && !fuse_softcap_forward) {
            softcap_logits(logits, op.attrs.softcap, static_cast<int>(nano_batch_size), V, mRunState.MainStream);
        }

        if (mInvTemperatureGpu) {
            const float* inv_t = mInvTemperatureGpu + token_offset;
            scale_logits_rows(logits, inv_t, static_cast<int>(nano_batch_size), V, P, mRunState.MainStream);
        }

        Tensor logsumexp_view{};
        Tensor* logsumexp = nullptr;
        if (mRunState.scratch().cross_entropy_logsumexp.Data) {
            logsumexp_view = mRunState.scratch().cross_entropy_logsumexp;
            logsumexp_view.Data =
                static_cast<std::byte*>(logsumexp_view.Data) + static_cast<std::size_t>(token_offset) * lse_stride;
            logsumexp_view.Sizes[0] = nano_batch_size;
            logsumexp_view.Rank = 1;
            logsumexp = &logsumexp_view;
        }

        if (mKdCandidateOnly) {
            const auto* ids = mKdTopkIdsGpu + token_offset * static_cast<long>(mKdTopK);
            auto candidate_forward = [&](auto* typed_logits) {
                candidate_cross_entropy_forward(typed_logits, loss_slice.get<float>(), tgt_slice.get<int>(),
                    ids, mRunState.ValidTokenCount.get<int>(),
                    op.attrs.compute_accuracy ? mRunState.CorrectCount.get<int>() : nullptr,
                    static_cast<int>(nano_batch_size), V, P, mKdTopK,
                    fuse_softcap_forward ? op.attrs.softcap : 0.0f, mRunState.MainStream, mKdCandidateObjective);
            };
            if (logits.DType == ETensorDType::BF16) candidate_forward(logits.get<nv_bfloat16>());
            else if (logits.DType == ETensorDType::FP32) candidate_forward(logits.get<float>());
            else throw std::runtime_error("candidate_only: unsupported logit dtype");
        } else if (V > CROSS_ENTROPY_MAX_FUSED_SIZE) {
            if (!mRunState.scratch().cross_entropy_chunk_logsumexp.Data) {
                throw std::runtime_error("fused_lm_head_loss: chunk logsumexp buffer is not allocated");
            }
            Tensor chunk_lse = mRunState.scratch().cross_entropy_chunk_logsumexp;
            chunk_lse.Data =
                static_cast<std::byte*>(chunk_lse.Data) + static_cast<std::size_t>(token_offset) * chunk_lse_stride;
            chunk_lse.Sizes[0] = nano_batch_size;
            chunk_lse.Sizes[1] = n_chunks;
            chunk_lse.Rank = 2;

            chunked_cross_entropy_forward(logits,
                                          loss_slice,
                                          logsumexp,
                                          chunk_lse,
                                          tgt_slice,
                                          &mRunState.ValidTokenCount,
                                          op.attrs.compute_accuracy ? &mRunState.CorrectCount : nullptr,
                                          static_cast<int>(nano_batch_size),
                                          V,
                                          P,
                                          n_chunks,
                                          fuse_softcap_forward ? op.attrs.softcap : 0.0f,
                                          mRunState.MainStream);
        } else {
            fused_cross_entropy_forward(logits,
                                        loss_slice,
                                        logsumexp,
                                        tgt_slice,
                                        &mRunState.ValidTokenCount,
                                        op.attrs.compute_accuracy ? &mRunState.CorrectCount : nullptr,
                                        static_cast<int>(nano_batch_size),
                                        V,
                                        P,
                                        fuse_softcap_forward ? op.attrs.softcap : 0.0f,
                                        mRunState.MainStream);
        }
    }

    if (need_lm_head) {
        mWeightManager->release_lm_head(mRunState.MainStream);
    }
}

void CompiledExecutor::dispatch_fused_lm_head_loss_backward(const CompiledOp& op) {
    Tensor& d_loss = resolve_tensor(op.inputs[0]);
    Tensor& xF_flat = resolve_tensor(op.inputs[1]);
    Tensor& weight = resolve_tensor(op.inputs[2]);
    Tensor& targets = resolve_tensor(op.inputs[3]);

    if (mRunState.value_head_w) {
        // Value-head mode: dL/dv[t] comes from the caller's per-token gradient (the custom d_loss). dL/dxF[t] =
        // dL/dv[t] w; dL/dw += sum_t dL/dv[t] xF[t]. The LM head takes no gradient here.
        if (!mCustomDLossGpu) {
            throw std::runtime_error("value-head mode: the backward needs per-token gradients dL/dv (custom_dloss)");
        }
        const long BT = xF_flat.Sizes[0];
        const long C = weight.Sizes[1];
        if (mRunState.value_head_columns != C) {
            throw std::runtime_error("value-head mode: head width differs from the hidden size");
        }
        if (d_loss.Data && d_loss.nelem() == BT) {
            CUDA_CHECK(cudaMemcpyAsync(d_loss.Data, mCustomDLossGpu, static_cast<std::size_t>(BT) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, mRunState.MainStream));
        }
        Tensor* d_xF_ptr = nullptr;
        if (!op.outputs.empty() && !op.outputs[0].name.empty()) {
            d_xF_ptr = &ensure_output_tensor(op.outputs[0]);
        }
        value_head_backward(d_xF_ptr, mRunState.value_head_dw, mCustomDLossGpu, xF_flat, mRunState.value_head_w, BT, C,
                            mRunState.MainStream);
        (void)targets;
        return;
    }

    // Dispatch to the compact backward only if the matching forward also took
    // that path (signalled by mLmheadCompactNValid >= 0). Forward and backward
    // gates MUST match — otherwise backward reads stale logsumexp scratch.
    if (mOptions.SkipIgnoredLMHeadRows && !kd_active() && mLmheadCompactNValid >= 0 &&
        xF_flat.DType == ETensorDType::BF16 && weight.DType == ETensorDType::BF16) {
        dispatch_fused_lm_head_loss_backward_compact(op);
        return;
    }

    Tensor* d_xF_ptr = nullptr;
    if (!op.outputs.empty() && !op.outputs[0].name.empty()) {
        d_xF_ptr = &ensure_output_tensor(op.outputs[0]);
    }

    Tensor* d_weight_ptr = nullptr;
    bool d_weight_accumulate = false;
    if (op.outputs.size() > 1 && !op.outputs[1].name.empty() && mCurrentGraph) {
        if (auto weight_name = base_param_from_grad_kind(op.outputs[1].tensor_id, *mCurrentGraph)) {
            bool accum = false;
            Tensor* grad = mGrads.get_param_grad(*weight_name, accum);
            d_weight_accumulate = mAccumulateTensors.count(op.outputs[1].name) > 0;
            if (!d_weight_accumulate) {
                d_weight_accumulate = mAccumulateTensors.count("d_" + *weight_name) > 0;
            }
            if (grad && grad->Data) {
                d_weight_ptr = &ensure_output_tensor(op.outputs[1]);
            }
        }
    }

    // Use reduction="sum" semantics by default.
    // dloss = 1.0 means each valid token contributes equally to the gradient sum.
    // If token scaling is enabled, global_norm_sqrt applies 1/valid_token_count;
    // custom losses may pre-scale dloss instead.
    // Robustly seed d_loss even if the name has SSA suffixes or mapped to loss/losses.
    const std::string d_loss_name = strip_ssa_suffix(op.inputs[0].name);
    bool d_loss_seeded = false;
    const bool d_loss_like = starts_with(d_loss_name, "d_loss") || d_loss_name == "loss" || d_loss_name == "losses";
    const bool standalone_explicit_backward = mCurrentGraph && mCurrentGraph->ops.size() == 1;
    if (!standalone_explicit_backward &&
        (op.inputs[0].slot == TensorSlot::DLoss || op.inputs[0].slot == TensorSlot::Losses || d_loss_like)) {
        if (mCustomDLossGpu) {
            // GRPO mode: seed d_loss from externally-computed per-token gradients.
            // mCustomDLossGpu contains B*T float32 values = -dL/d(log_prob)[t], the gradient w.r.t. the token loss
            // -log p (dL/dv in value-head mode).
            CUDA_CHECK(cudaMemcpyAsync(d_loss.Data,
                                       mCustomDLossGpu,
                                       static_cast<std::size_t>(d_loss.nelem()) * sizeof(float),
                                       cudaMemcpyDeviceToDevice,
                                       mRunState.MainStream));
        } else {
            fill_constant(d_loss, 1.0f, static_cast<std::size_t>(d_loss.nelem()), mRunState.MainStream);
        }
        d_loss_seeded = true;
    }

    const long BT = xF_flat.Sizes[0];
    const int V = static_cast<int>(weight.Sizes[0]);
    const int C = static_cast<int>(weight.Sizes[1]);
    const int P = V;

    // Knowledge distillation: renormalize the teacher top-K logprobs into a
    // probability distribution at the distillation temperature, once for the
    // full BT (nano-chunks below slice into it by token_offset).
    const bool kd_enabled = kd_active();
    Tensor kd_q{};
    if (kd_enabled) {
        if (mInvTemperatureGpu) {
            throw std::runtime_error(
                "fused_lm_head_loss_backward: distillation is not supported with per-token temperatures");
        }
        if (mKdTopK <= 0 || mKdTopK > 1024) {
            throw std::runtime_error("fused_lm_head_loss_backward: kd_top_k must be in [1, 1024]");
        }
        kd_q = mRunState.temp_alloc(ETensorDType::FP32, {BT, static_cast<long>(mKdTopK)}, "kd_teacher_q");
        kd_normalize_teacher_topk(kd_q.get<float>(),
                                  mKdTopkLogprobsGpu,
                                  mKdTopkIdsGpu,
                                  targets.get<int>(),
                                  static_cast<int>(BT),
                                  mKdTopK,
                                  V,
                                  1.0f / mKdTemperature,
                                  mRunState.MainStream);
    }

    const int lmhead_chunks = std::max(1, mOptions.LMHeadChunks);
    const long nano_batch_size = BT / static_cast<long>(lmhead_chunks);
    const bool need_lm_head = mWeightManager &&
                              (mWeightManager->is_streaming_enabled() || mWeightManager->is_offload_enabled()) &&
                              (mOptions.LMHeadChunks > 1);
    if (need_lm_head && mComm) {
        mWeightManager->gather_lm_head(*mComm, mRunState.MainStream);
    }
    const std::string weight_name = op.inputs.size() > 2 ? op.inputs[2].name : std::string();

    const std::size_t xf_stride = get_dtype_size(xF_flat.DType);
    const std::size_t tgt_stride = get_dtype_size(targets.DType);
    const std::size_t lse_stride = get_dtype_size(ETensorDType::FP32);
    const std::size_t dloss_stride = get_dtype_size(d_loss.DType);

    for (int nano_step = 0; nano_step < lmhead_chunks; ++nano_step) {
        const long token_offset = static_cast<long>(nano_step) * nano_batch_size;

        Tensor xF_slice = xF_flat;
        xF_slice.Data = static_cast<std::byte*>(xF_slice.Data) +
                        static_cast<std::size_t>(token_offset) * xf_stride * static_cast<std::size_t>(C);
        xF_slice.Sizes[0] = nano_batch_size;
        xF_slice.Sizes[1] = C;
        xF_slice.Rank = 2;

        Tensor tgt_slice = targets;
        tgt_slice.Data = static_cast<std::byte*>(tgt_slice.Data) + static_cast<std::size_t>(token_offset) * tgt_stride;
        tgt_slice.Sizes[0] = nano_batch_size;
        tgt_slice.Rank = 1;

        Tensor dloss_slice = d_loss;
        dloss_slice.Data =
            static_cast<std::byte*>(dloss_slice.Data) + static_cast<std::size_t>(token_offset) * dloss_stride;
        dloss_slice.Sizes[0] = nano_batch_size;
        dloss_slice.Rank = 1;

        Tensor logits = mRunState.non_block_activations().output;
        logits.Sizes[0] = nano_batch_size;
        logits.Sizes[1] = V;
        logits.Rank = 2;

        lm_head_logits_matmul(logits, weight, xF_slice, weight_name, V, C, static_cast<int>(nano_batch_size));

        const bool fuse_softcap_backward = (op.attrs.softcap > 0.0f) && (mInvTemperatureGpu == nullptr);

        // Mirror forward's logit softcapping so softmax probabilities and the
        // cross-entropy gradient match what the forward saw. Without this the
        // backward computes softmax of *uncapped* raw logits, producing
        // gradients many orders of magnitude too large for models like Gemma4
        // that rely on softcap to keep logits finite. For the normal SFT path,
        // cross-entropy backward applies softcap internally and emits d(raw).
        if ((op.attrs.softcap > 0.0f) && !fuse_softcap_backward) {
            softcap_logits(logits, op.attrs.softcap, static_cast<int>(nano_batch_size), V, mRunState.MainStream);
        }

        Tensor capped_logits_for_softcap_backward{};
        Tensor* capped_logits_ptr = nullptr;
        if ((op.attrs.softcap > 0.0f) && !fuse_softcap_backward) {
            capped_logits_for_softcap_backward =
                mRunState.temp_alloc(logits.DType, {nano_batch_size, static_cast<long>(V)}, "softcap_logits_bwd");
            const std::size_t bytes =
                static_cast<std::size_t>(nano_batch_size) * static_cast<std::size_t>(V) * get_dtype_size(logits.DType);
            CUDA_CHECK(cudaMemcpyAsync(capped_logits_for_softcap_backward.Data,
                                       logits.Data,
                                       bytes,
                                       cudaMemcpyDeviceToDevice,
                                       mRunState.MainStream));
            capped_logits_ptr = &capped_logits_for_softcap_backward;
        }

        Tensor logsumexp_view{};
        Tensor* logsumexp = nullptr;
        if (mRunState.scratch().cross_entropy_logsumexp.Data) {
            logsumexp_view = mRunState.scratch().cross_entropy_logsumexp;
            logsumexp_view.Data =
                static_cast<std::byte*>(logsumexp_view.Data) + static_cast<std::size_t>(token_offset) * lse_stride;
            logsumexp_view.Sizes[0] = nano_batch_size;
            logsumexp_view.Rank = 1;
            logsumexp = &logsumexp_view;
        }

        if (mInvTemperatureGpu) {
            const float* inv_t = mInvTemperatureGpu + token_offset;
            scale_logits_rows(logits, inv_t, static_cast<int>(nano_batch_size), V, P, mRunState.MainStream);
        }

        KdBackwardArgs kd_args;
        const KdBackwardArgs* kd_ptr = nullptr;
        Tensor kd_lse_tau{};
        Tensor kd_lse_scratch{};
        bool kd_lse_allocated = false;
        if (kd_enabled) {
            kd_args.ids = mKdTopkIdsGpu + token_offset * static_cast<long>(mKdTopK);
            kd_args.q = kd_q.get<float>() + token_offset * static_cast<long>(mKdTopK);
            kd_args.inv_tau = 1.0f / mKdTemperature;
            kd_args.ce_w = mKdCeWeight;
            kd_args.kd_scale = mKdWeight * mKdTemperature;
            kd_args.tau_sq = mKdTemperature * mKdTemperature;
            kd_args.kd_loss_accum = mKdLossAccumGpu;
            kd_args.K = mKdTopK;
            kd_args.candidate_only = mKdCandidateOnly;
            kd_args.candidate_objective = mKdCandidateObjective;
            const bool tau_is_one = std::fabs(mKdTemperature - 1.0f) < 1e-6f;
            if (tau_is_one && logsumexp) {
                kd_args.lse_tau = logsumexp->get<float>();
            } else {
                const int lse_chunks = (V + CROSS_ENTROPY_MAX_FUSED_SIZE - 1) / CROSS_ENTROPY_MAX_FUSED_SIZE;
                kd_lse_tau = mRunState.temp_alloc(ETensorDType::FP32, {nano_batch_size}, "kd_lse_tau");
                kd_lse_scratch = mRunState.temp_alloc(ETensorDType::FP32,
                                                      {nano_batch_size, static_cast<long>(lse_chunks)},
                                                      "kd_lse_scratch");
                kd_lse_allocated = true;
                kd_row_logsumexp(kd_lse_tau.get<float>(),
                                 kd_lse_scratch.get<float>(),
                                 logits,
                                 static_cast<int>(nano_batch_size),
                                 V,
                                 P,
                                 lse_chunks,
                                 kd_args.inv_tau,
                                 fuse_softcap_backward ? op.attrs.softcap : 0.0f,
                                 mRunState.MainStream);
                kd_args.lse_tau = kd_lse_tau.get<float>();
            }
            kd_ptr = &kd_args;
        }

        if (V > CROSS_ENTROPY_MAX_FUSED_SIZE) {
            chunked_cross_entropy_backward(logits,
                                           logits,
                                           logsumexp,
                                           dloss_slice,
                                           tgt_slice,
                                           static_cast<int>(nano_batch_size),
                                           V,
                                           P,
                                           fuse_softcap_backward ? op.attrs.softcap : 0.0f,
                                           mRunState.MainStream,
                                           kd_ptr);
        } else {
            fused_cross_entropy_backward(logits,
                                         logits,
                                         logsumexp,
                                         dloss_slice,
                                         tgt_slice,
                                         static_cast<int>(nano_batch_size),
                                         V,
                                         P,
                                         fuse_softcap_backward ? op.attrs.softcap : 0.0f,
                                         mRunState.MainStream,
                                         kd_ptr);
        }

        if (kd_lse_allocated) {
            mRunState.temp_free(kd_lse_scratch);
            mRunState.temp_free(kd_lse_tau);
        }

        if (mInvTemperatureGpu) {
            const float* inv_t = mInvTemperatureGpu + token_offset;
            // Chain through temperature scaling: dlogits *= inv_temperature
            scale_logits_rows(logits, inv_t, static_cast<int>(nano_batch_size), V, P, mRunState.MainStream);
        }

        if (capped_logits_ptr) {
            softcap_logits_backward(logits,
                                    *capped_logits_ptr,
                                    op.attrs.softcap,
                                    static_cast<int>(nano_batch_size),
                                    V,
                                    mRunState.MainStream);
            mRunState.temp_free(*capped_logits_ptr);
        }

        // FP32 logits (unemb_logits_in_fp32): the cross-entropy backward left dlogits in FP32; the dW / dx GEMMs
        // take operands of one dtype, so dlogits is rounded once to xF's dtype for them (what every BF16-logits
        // model feeds them). A no-op view when the logits already have xF's dtype.
        Tensor dlogits_gemm = logits;
        if (logits.DType == ETensorDType::FP32 && xF_slice.DType == ETensorDType::BF16) {
            dlogits_gemm = mRunState.temp_alloc(ETensorDType::BF16, {nano_batch_size, static_cast<long>(V)},
                                                "lm_head_dlogits_bf16");
            convert_dtype(dlogits_gemm.get<nv_bfloat16>(),
                          logits.get<float>(),
                          static_cast<std::size_t>(nano_batch_size) * static_cast<std::size_t>(V),
                          mRunState.MainStream);
        }

        if (d_weight_ptr) {
            const bool accumulate = d_weight_accumulate || (nano_step != 0);
            matmul(*d_weight_ptr,
                   xF_slice,
                   dlogits_gemm,
                   std::nullopt,
                   nullptr,
                   nullptr,
                   mRunState.CublasLtHandle,
                   mRunState.CuBlasWorkspace,
                   static_cast<int>(C),
                   static_cast<int>(V),
                   static_cast<int>(nano_batch_size),
                   swap_transpose(EMMTranspose::TN),
                   accumulate,
                   mRunState.MainStream);
        }

        if (d_xF_ptr) {
            Tensor d_xF_slice = *d_xF_ptr;
            const std::size_t dx_stride = get_dtype_size(d_xF_slice.DType);
            d_xF_slice.Data = static_cast<std::byte*>(d_xF_slice.Data) +
                              static_cast<std::size_t>(token_offset) * dx_stride * static_cast<std::size_t>(C);
            d_xF_slice.Sizes[0] = nano_batch_size;
            d_xF_slice.Sizes[1] = C;
            d_xF_slice.Rank = 2;

            if (!lm_head_dx_matmul(d_xF_slice, dlogits_gemm, weight_name, V, C, static_cast<int>(nano_batch_size))) {
                matmul(d_xF_slice,
                       weight,
                       dlogits_gemm,
                       std::nullopt,
                       nullptr,
                       nullptr,
                       mRunState.CublasLtHandle,
                       mRunState.CuBlasWorkspace,
                       static_cast<int>(C),
                       static_cast<int>(nano_batch_size),
                       static_cast<int>(V),
                       swap_transpose(EMMTranspose::NN),
                       false,
                       mRunState.MainStream);
            }
        }
        if (dlogits_gemm.Data != logits.Data) {
            mRunState.temp_free(dlogits_gemm);
        }
    }

    if (kd_enabled) {
        mRunState.temp_free(kd_q);
    }

    if (need_lm_head) {
        mWeightManager->release_lm_head(mRunState.MainStream);
    }
}

// =============================================================================
// LM-head row-compaction path. Drops rows whose target == -100 before the
// lm_head matmul + cross-entropy. State is shared with the matching backward
// via mLmheadCompactValidIdx / mLmheadCompactNValid (forward writes, backward
// reads then clears). v1 limitations: BF16 xF/weight only, no FP8 lm_head
// cache, not used in logprob-extraction mode. softcap, per-token temperature,
// and GRPO custom dloss are all supported.
// =============================================================================

void CompiledExecutor::dispatch_fused_lm_head_loss_compact(const CompiledOp& op) {
    Tensor& xF_flat = resolve_tensor(op.inputs[0]);
    Tensor& weight = resolve_tensor(op.inputs[1]);
    Tensor& targets = resolve_tensor(op.inputs[2]);
    Tensor& loss = ensure_output_tensor(op.outputs[0]);

    const long BT = xF_flat.Sizes[0];
    const int V = static_cast<int>(weight.Sizes[0]);
    const int C = static_cast<int>(weight.Sizes[1]);
    const int P = V;
    const std::string weight_name = op.inputs.size() > 1 ? op.inputs[1].name : std::string();

    const bool need_lm_head =
        mWeightManager && (mWeightManager->is_streaming_enabled() || mWeightManager->is_offload_enabled());
    if (need_lm_head && mComm) {
        mWeightManager->gather_lm_head(*mComm, mRunState.MainStream);
    }

    ensure_lmhead_compact_buffers(static_cast<int>(BT));

    // Compute valid indices on device, then sync n_valid to host.
    compact_valid_indices(targets.get<int>(),
                          mLmheadCompactValidIdx,
                          mLmheadCompactNValidDev,
                          static_cast<int>(BT),
                          mRunState.MainStream);
    int n_valid = 0;
    CUDA_CHECK(
        cudaMemcpyAsync(&n_valid, mLmheadCompactNValidDev, sizeof(int), cudaMemcpyDeviceToHost, mRunState.MainStream));
    CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));
    mLmheadCompactNValid = n_valid;

    if (n_valid == 0) {
        // Whole micro-batch masked. No work; loss[BT] keeps its accumulated value.
        if (need_lm_head) {
            mWeightManager->release_lm_head(mRunState.MainStream);
        }
        return;
    }

    const int lmhead_chunks = std::max(1, mOptions.LMHeadChunks);
    const long max_nano = std::max<long>(1, BT / static_cast<long>(lmhead_chunks));
    const int n_chunks_vocab = (V + CROSS_ENTROPY_MAX_FUSED_SIZE - 1) / CROSS_ENTROPY_MAX_FUSED_SIZE;

    // Allocate compact buffers via the temp stack.
    Tensor xF_compact = mRunState.temp_alloc(ETensorDType::BF16,
                                             {static_cast<long>(n_valid), static_cast<long>(C)},
                                             "lmhead_xF_compact");
    Tensor targets_compact =
        mRunState.temp_alloc(ETensorDType::INT32, {static_cast<long>(n_valid)}, "lmhead_targets_compact");
    Tensor losses_compact =
        mRunState.temp_alloc(ETensorDType::FP32, {static_cast<long>(n_valid)}, "lmhead_losses_compact");
    Tensor inv_t_compact{};
    bool has_inv_t_compact = false;
    if (mInvTemperatureGpu) {
        inv_t_compact = mRunState.temp_alloc(ETensorDType::FP32, {static_cast<long>(n_valid)}, "lmhead_inv_t_compact");
        has_inv_t_compact = true;
    }

    gather_rows_bf16(xF_flat.get<nv_bfloat16>(),
                     mLmheadCompactValidIdx,
                     xF_compact.get<nv_bfloat16>(),
                     n_valid,
                     C,
                     mRunState.MainStream);
    gather_int(targets.get<int>(), mLmheadCompactValidIdx, targets_compact.get<int>(), n_valid, mRunState.MainStream);
    if (has_inv_t_compact) {
        gather_float(mInvTemperatureGpu,
                     mLmheadCompactValidIdx,
                     inv_t_compact.get<float>(),
                     n_valid,
                     mRunState.MainStream);
    }
    // CE forward accumulates into losses[*]; we want it fresh per micro-step here.
    CUDA_CHECK(
        cudaMemsetAsync(losses_compact.Data, 0, static_cast<size_t>(n_valid) * sizeof(float), mRunState.MainStream));

    const std::size_t xf_stride = get_dtype_size(xF_compact.DType);
    const std::size_t tgt_stride = get_dtype_size(targets_compact.DType);
    const std::size_t loss_stride = get_dtype_size(losses_compact.DType);
    const std::size_t lse_stride = sizeof(float);

    for (long start = 0; start < n_valid; start += max_nano) {
        const long nano = std::min<long>(max_nano, static_cast<long>(n_valid) - start);

        Tensor xF_slice = xF_compact;
        xF_slice.Data = static_cast<std::byte*>(xF_compact.Data) +
                        static_cast<std::size_t>(start) * xf_stride * static_cast<std::size_t>(C);
        xF_slice.Sizes[0] = nano;
        xF_slice.Sizes[1] = C;
        xF_slice.Rank = 2;

        Tensor tgt_slice = targets_compact;
        tgt_slice.Data = static_cast<std::byte*>(targets_compact.Data) + static_cast<std::size_t>(start) * tgt_stride;
        tgt_slice.Sizes[0] = nano;
        tgt_slice.Rank = 1;

        Tensor loss_slice = losses_compact;
        loss_slice.Data = static_cast<std::byte*>(losses_compact.Data) + static_cast<std::size_t>(start) * loss_stride;
        loss_slice.Sizes[0] = nano;
        loss_slice.Rank = 1;

        Tensor logits = mRunState.non_block_activations().output;
        logits.Sizes[0] = nano;
        logits.Sizes[1] = V;
        logits.Rank = 2;

        lm_head_logits_matmul(logits, weight, xF_slice, weight_name, V, C, static_cast<int>(nano));

        const bool fuse_softcap_forward = (op.attrs.softcap > 0.0f) && !has_inv_t_compact;
        if ((op.attrs.softcap > 0.0f) && !fuse_softcap_forward) {
            softcap_logits(logits, op.attrs.softcap, static_cast<int>(nano), V, mRunState.MainStream);
        }

        if (has_inv_t_compact) {
            const float* inv_t = inv_t_compact.get<float>() + start;
            scale_logits_rows(logits, inv_t, static_cast<int>(nano), V, P, mRunState.MainStream);
        }

        // logsumexp_compact[start : start+nano]
        Tensor logsumexp_view{};
        logsumexp_view.DType = ETensorDType::FP32;
        logsumexp_view.Data = reinterpret_cast<std::byte*>(mLmheadCompactLogsumexp + start);
        logsumexp_view.Sizes[0] = nano;
        logsumexp_view.Rank = 1;

        if (V > CROSS_ENTROPY_MAX_FUSED_SIZE) {
            if (!mRunState.scratch().cross_entropy_chunk_logsumexp.Data) {
                throw std::runtime_error("fused_lm_head_loss_compact: chunk logsumexp buffer not allocated");
            }
            Tensor chunk_lse = mRunState.scratch().cross_entropy_chunk_logsumexp;
            chunk_lse.Data =
                static_cast<std::byte*>(chunk_lse.Data) + static_cast<std::size_t>(start) * lse_stride * n_chunks_vocab;
            chunk_lse.Sizes[0] = nano;
            chunk_lse.Sizes[1] = n_chunks_vocab;
            chunk_lse.Rank = 2;

            chunked_cross_entropy_forward(logits,
                                          loss_slice,
                                          &logsumexp_view,
                                          chunk_lse,
                                          tgt_slice,
                                          &mRunState.ValidTokenCount,
                                          op.attrs.compute_accuracy ? &mRunState.CorrectCount : nullptr,
                                          static_cast<int>(nano),
                                          V,
                                          P,
                                          n_chunks_vocab,
                                          fuse_softcap_forward ? op.attrs.softcap : 0.0f,
                                          mRunState.MainStream);
        } else {
            fused_cross_entropy_forward(logits,
                                        loss_slice,
                                        &logsumexp_view,
                                        tgt_slice,
                                        &mRunState.ValidTokenCount,
                                        op.attrs.compute_accuracy ? &mRunState.CorrectCount : nullptr,
                                        static_cast<int>(nano),
                                        V,
                                        P,
                                        fuse_softcap_forward ? op.attrs.softcap : 0.0f,
                                        mRunState.MainStream);
        }
    }

    // Scatter losses_compact into loss[BT] (atomicAdd; -100 rows untouched).
    scatter_loss_add(losses_compact.get<float>(),
                     mLmheadCompactValidIdx,
                     loss.get<float>(),
                     n_valid,
                     mRunState.MainStream);

    if (has_inv_t_compact) {
        mRunState.temp_free(inv_t_compact);
    }
    mRunState.temp_free(losses_compact);
    mRunState.temp_free(targets_compact);
    mRunState.temp_free(xF_compact);

    if (need_lm_head) {
        mWeightManager->release_lm_head(mRunState.MainStream);
    }
}

void CompiledExecutor::dispatch_fused_lm_head_loss_backward_compact(const CompiledOp& op) {
    Tensor& d_loss = resolve_tensor(op.inputs[0]);
    Tensor& xF_flat = resolve_tensor(op.inputs[1]);
    Tensor& weight = resolve_tensor(op.inputs[2]);
    Tensor& targets = resolve_tensor(op.inputs[3]);

    Tensor* d_xF_ptr = nullptr;
    if (!op.outputs.empty() && !op.outputs[0].name.empty()) {
        d_xF_ptr = &ensure_output_tensor(op.outputs[0]);
    }

    Tensor* d_weight_ptr = nullptr;
    bool d_weight_accumulate = false;
    if (op.outputs.size() > 1 && !op.outputs[1].name.empty() && mCurrentGraph) {
        if (auto weight_name = base_param_from_grad_kind(op.outputs[1].tensor_id, *mCurrentGraph)) {
            bool accum = false;
            Tensor* grad = mGrads.get_param_grad(*weight_name, accum);
            d_weight_accumulate = mAccumulateTensors.count(op.outputs[1].name) > 0;
            if (!d_weight_accumulate) {
                d_weight_accumulate = mAccumulateTensors.count("d_" + *weight_name) > 0;
            }
            if (grad && grad->Data) {
                d_weight_ptr = &ensure_output_tensor(op.outputs[1]);
            }
        }
    }

    // Seed d_loss[BT] (mirror the existing path).
    const std::string d_loss_name = strip_ssa_suffix(op.inputs[0].name);
    bool d_loss_seeded = false;
    const bool d_loss_like = starts_with(d_loss_name, "d_loss") || d_loss_name == "loss" || d_loss_name == "losses";
    const bool standalone_explicit_backward = mCurrentGraph && mCurrentGraph->ops.size() == 1;
    if (!standalone_explicit_backward &&
        (op.inputs[0].slot == TensorSlot::DLoss || op.inputs[0].slot == TensorSlot::Losses || d_loss_like)) {
        if (mCustomDLossGpu) {
            CUDA_CHECK(cudaMemcpyAsync(d_loss.Data,
                                       mCustomDLossGpu,
                                       static_cast<std::size_t>(d_loss.nelem()) * sizeof(float),
                                       cudaMemcpyDeviceToDevice,
                                       mRunState.MainStream));
        } else {
            fill_constant(d_loss, 1.0f, static_cast<std::size_t>(d_loss.nelem()), mRunState.MainStream);
        }
        d_loss_seeded = true;
    }

    const long BT = xF_flat.Sizes[0];
    const int V = static_cast<int>(weight.Sizes[0]);
    const int C = static_cast<int>(weight.Sizes[1]);
    const int P = V;

    const int n_valid = mLmheadCompactNValid;

    if (n_valid == 0) {
        if (d_xF_ptr) {
            // Zero d_xF_flat — no rows contributed.
            CUDA_CHECK(cudaMemsetAsync(d_xF_ptr->Data,
                                       0,
                                       static_cast<size_t>(d_xF_ptr->nelem()) * get_dtype_size(d_xF_ptr->DType),
                                       mRunState.MainStream));
        }
        mLmheadCompactNValid = -1;
        return;
    }

    const bool need_lm_head =
        mWeightManager && (mWeightManager->is_streaming_enabled() || mWeightManager->is_offload_enabled());
    if (need_lm_head && mComm) {
        mWeightManager->gather_lm_head(*mComm, mRunState.MainStream);
    }
    const std::string weight_name = op.inputs.size() > 2 ? op.inputs[2].name : std::string();

    const int lmhead_chunks = std::max(1, mOptions.LMHeadChunks);
    const long max_nano = std::max<long>(1, BT / static_cast<long>(lmhead_chunks));

    Tensor xF_compact = mRunState.temp_alloc(ETensorDType::BF16,
                                             {static_cast<long>(n_valid), static_cast<long>(C)},
                                             "lmhead_bwd_xF_compact");
    Tensor targets_compact =
        mRunState.temp_alloc(ETensorDType::INT32, {static_cast<long>(n_valid)}, "lmhead_bwd_targets_compact");
    Tensor d_loss_compact =
        mRunState.temp_alloc(ETensorDType::FP32, {static_cast<long>(n_valid)}, "lmhead_bwd_dloss_compact");
    Tensor d_xF_compact{};
    bool has_d_xF = false;
    if (d_xF_ptr) {
        d_xF_compact = mRunState.temp_alloc(d_xF_ptr->DType,
                                            {static_cast<long>(n_valid), static_cast<long>(C)},
                                            "lmhead_bwd_d_xF_compact");
        has_d_xF = true;
    }
    Tensor inv_t_compact{};
    bool has_inv_t_compact = false;
    if (mInvTemperatureGpu) {
        inv_t_compact =
            mRunState.temp_alloc(ETensorDType::FP32, {static_cast<long>(n_valid)}, "lmhead_bwd_inv_t_compact");
        has_inv_t_compact = true;
    }

    gather_rows_bf16(xF_flat.get<nv_bfloat16>(),
                     mLmheadCompactValidIdx,
                     xF_compact.get<nv_bfloat16>(),
                     n_valid,
                     C,
                     mRunState.MainStream);
    gather_int(targets.get<int>(), mLmheadCompactValidIdx, targets_compact.get<int>(), n_valid, mRunState.MainStream);
    gather_float(d_loss.get<float>(),
                 mLmheadCompactValidIdx,
                 d_loss_compact.get<float>(),
                 n_valid,
                 mRunState.MainStream);
    if (has_inv_t_compact) {
        gather_float(mInvTemperatureGpu,
                     mLmheadCompactValidIdx,
                     inv_t_compact.get<float>(),
                     n_valid,
                     mRunState.MainStream);
    }

    const std::size_t xf_stride = get_dtype_size(xF_compact.DType);
    const std::size_t tgt_stride = get_dtype_size(targets_compact.DType);
    const std::size_t dloss_stride = get_dtype_size(d_loss_compact.DType);
    const std::size_t dxf_stride = has_d_xF ? get_dtype_size(d_xF_compact.DType) : 0;
    const std::size_t lse_stride = sizeof(float);

    for (long start = 0; start < n_valid; start += max_nano) {
        const long nano = std::min<long>(max_nano, static_cast<long>(n_valid) - start);

        Tensor xF_slice = xF_compact;
        xF_slice.Data = static_cast<std::byte*>(xF_compact.Data) +
                        static_cast<std::size_t>(start) * xf_stride * static_cast<std::size_t>(C);
        xF_slice.Sizes[0] = nano;
        xF_slice.Sizes[1] = C;
        xF_slice.Rank = 2;

        Tensor tgt_slice = targets_compact;
        tgt_slice.Data = static_cast<std::byte*>(targets_compact.Data) + static_cast<std::size_t>(start) * tgt_stride;
        tgt_slice.Sizes[0] = nano;
        tgt_slice.Rank = 1;

        Tensor dloss_slice = d_loss_compact;
        dloss_slice.Data =
            static_cast<std::byte*>(d_loss_compact.Data) + static_cast<std::size_t>(start) * dloss_stride;
        dloss_slice.Sizes[0] = nano;
        dloss_slice.Rank = 1;

        Tensor logits = mRunState.non_block_activations().output;
        logits.Sizes[0] = nano;
        logits.Sizes[1] = V;
        logits.Rank = 2;

        lm_head_logits_matmul(logits, weight, xF_slice, weight_name, V, C, static_cast<int>(nano));

        const bool fuse_softcap_backward = (op.attrs.softcap > 0.0f) && !has_inv_t_compact;
        if ((op.attrs.softcap > 0.0f) && !fuse_softcap_backward) {
            softcap_logits(logits, op.attrs.softcap, static_cast<int>(nano), V, mRunState.MainStream);
        }

        Tensor capped_logits_for_softcap_backward{};
        Tensor* capped_logits_ptr = nullptr;
        if ((op.attrs.softcap > 0.0f) && !fuse_softcap_backward) {
            capped_logits_for_softcap_backward =
                mRunState.temp_alloc(logits.DType, {nano, static_cast<long>(V)}, "lmhead_bwd_softcap_logits");
            const std::size_t bytes =
                static_cast<std::size_t>(nano) * static_cast<std::size_t>(V) * get_dtype_size(logits.DType);
            CUDA_CHECK(cudaMemcpyAsync(capped_logits_for_softcap_backward.Data,
                                       logits.Data,
                                       bytes,
                                       cudaMemcpyDeviceToDevice,
                                       mRunState.MainStream));
            capped_logits_ptr = &capped_logits_for_softcap_backward;
        }

        Tensor logsumexp_view{};
        logsumexp_view.DType = ETensorDType::FP32;
        logsumexp_view.Data = reinterpret_cast<std::byte*>(mLmheadCompactLogsumexp + start);
        logsumexp_view.Sizes[0] = nano;
        logsumexp_view.Rank = 1;

        if (has_inv_t_compact) {
            const float* inv_t = inv_t_compact.get<float>() + start;
            scale_logits_rows(logits, inv_t, static_cast<int>(nano), V, P, mRunState.MainStream);
        }

        if (V > CROSS_ENTROPY_MAX_FUSED_SIZE) {
            chunked_cross_entropy_backward(logits,
                                           logits,
                                           &logsumexp_view,
                                           dloss_slice,
                                           tgt_slice,
                                           static_cast<int>(nano),
                                           V,
                                           P,
                                           fuse_softcap_backward ? op.attrs.softcap : 0.0f,
                                           mRunState.MainStream);
        } else {
            fused_cross_entropy_backward(logits,
                                         logits,
                                         &logsumexp_view,
                                         dloss_slice,
                                         tgt_slice,
                                         static_cast<int>(nano),
                                         V,
                                         P,
                                         fuse_softcap_backward ? op.attrs.softcap : 0.0f,
                                         mRunState.MainStream);
        }

        if (has_inv_t_compact) {
            const float* inv_t = inv_t_compact.get<float>() + start;
            scale_logits_rows(logits, inv_t, static_cast<int>(nano), V, P, mRunState.MainStream);
        }

        if (capped_logits_ptr) {
            softcap_logits_backward(logits,
                                    *capped_logits_ptr,
                                    op.attrs.softcap,
                                    static_cast<int>(nano),
                                    V,
                                    mRunState.MainStream);
            mRunState.temp_free(*capped_logits_ptr);
        }

        // FP32 logits: dlogits rounded once to xF's dtype for the dW / dx GEMMs (see the non-compact backward).
        Tensor dlogits_gemm = logits;
        if (logits.DType == ETensorDType::FP32 && xF_slice.DType == ETensorDType::BF16) {
            dlogits_gemm =
                mRunState.temp_alloc(ETensorDType::BF16, {nano, static_cast<long>(V)}, "lmhead_bwd_dlogits_bf16");
            convert_dtype(dlogits_gemm.get<nv_bfloat16>(),
                          logits.get<float>(),
                          static_cast<std::size_t>(nano) * static_cast<std::size_t>(V),
                          mRunState.MainStream);
        }

        if (d_weight_ptr) {
            const bool accumulate = d_weight_accumulate || (start != 0);
            matmul(*d_weight_ptr,
                   xF_slice,
                   dlogits_gemm,
                   std::nullopt,
                   nullptr,
                   nullptr,
                   mRunState.CublasLtHandle,
                   mRunState.CuBlasWorkspace,
                   static_cast<int>(C),
                   static_cast<int>(V),
                   static_cast<int>(nano),
                   swap_transpose(EMMTranspose::TN),
                   accumulate,
                   mRunState.MainStream);
        }

        if (has_d_xF) {
            Tensor d_xF_slice = d_xF_compact;
            d_xF_slice.Data = static_cast<std::byte*>(d_xF_compact.Data) +
                              static_cast<std::size_t>(start) * dxf_stride * static_cast<std::size_t>(C);
            d_xF_slice.Sizes[0] = nano;
            d_xF_slice.Sizes[1] = C;
            d_xF_slice.Rank = 2;

            if (!lm_head_dx_matmul(d_xF_slice, dlogits_gemm, weight_name, V, C, static_cast<int>(nano))) {
                matmul(d_xF_slice,
                       weight,
                       dlogits_gemm,
                       std::nullopt,
                       nullptr,
                       nullptr,
                       mRunState.CublasLtHandle,
                       mRunState.CuBlasWorkspace,
                       static_cast<int>(C),
                       static_cast<int>(nano),
                       static_cast<int>(V),
                       swap_transpose(EMMTranspose::NN),
                       false,
                       mRunState.MainStream);
            }
        }
        if (dlogits_gemm.Data != logits.Data) {
            mRunState.temp_free(dlogits_gemm);
        }
    }

    // Scatter d_xF_compact -> d_xF_flat with zero-fill at -100 rows.
    if (has_d_xF) {
        if (d_xF_ptr->DType == ETensorDType::BF16) {
            scatter_rows_zerofill_bf16(d_xF_compact.get<nv_bfloat16>(),
                                       mLmheadCompactValidIdx,
                                       d_xF_ptr->get<nv_bfloat16>(),
                                       static_cast<int>(BT),
                                       n_valid,
                                       C,
                                       mRunState.MainStream);
        } else if (d_xF_ptr->DType == ETensorDType::FP32) {
            scatter_rows_zerofill_fp32(d_xF_compact.get<float>(),
                                       mLmheadCompactValidIdx,
                                       d_xF_ptr->get<float>(),
                                       static_cast<int>(BT),
                                       n_valid,
                                       C,
                                       mRunState.MainStream);
        } else {
            throw std::runtime_error("fused_lm_head_loss_backward_compact: unsupported d_xF dtype");
        }
    }

    if (has_inv_t_compact) mRunState.temp_free(inv_t_compact);
    if (has_d_xF) mRunState.temp_free(d_xF_compact);
    mRunState.temp_free(d_loss_compact);
    mRunState.temp_free(targets_compact);
    mRunState.temp_free(xF_compact);

    // Consume forward state so a stray backward (without a paired forward) can't reuse it.
    mLmheadCompactNValid = -1;

    if (need_lm_head) {
        mWeightManager->release_lm_head(mRunState.MainStream);
    }
}

namespace {

// -----------------------------------------------------------------------------
// Fused LMHead + loss backward
// Forward: loss = fused_lm_head_loss(xF_flat, weight, targets)
// Backward: d_xF_flat, d_weight = fused_lm_head_loss_backward(d_loss, xF_flat, weight, targets)
// -----------------------------------------------------------------------------
std::vector<Operation> fused_lm_head_loss_backward(const BackwardRuleContext& ctx) {
    std::vector<Operation> ops;

    if (!ctx.needs_grad(0) && !ctx.needs_grad(1)) {
        return ops;
    }

    const auto& fwd = ctx.fwd_op;
    const std::string& xF_flat = fwd.inputs[0];
    const std::string& weight = fwd.inputs[1];
    const std::string& targets = fwd.inputs[2];

    std::string xF_ref = ctx.is_param(xF_flat) ? xF_flat : saved_ref(xF_flat);
    std::string weight_ref = ctx.is_param(weight) ? weight : saved_ref(weight);

    std::vector<std::string> inputs = {ctx.d_output, xF_ref, weight_ref, targets};
    std::vector<std::string> outputs;
    outputs.push_back(ctx.needs_grad(0) ? ctx.d_inputs[0] : "");
    outputs.push_back(ctx.needs_grad(1) ? ctx.d_inputs[1] : "");

    // Forward attrs (softcap, compute_accuracy, etc.) must propagate so that
    // dispatch_fused_lm_head_loss_backward can mirror the forward's softcap /
    // temperature pipeline. Without the softcap attr, the backward would
    // recompute softmax of raw (uncapped) logits and produce gradients orders
    // of magnitude too large for softcap-using models like Gemma4.
    ops.push_back(make_operation("fused_lm_head_loss_backward_" + std::to_string(ctx.op_counter++),
                                 "fused_lm_head_loss_backward",
                                 "fused_lm_head_loss_backward",
                                 inputs,
                                 outputs,
                                 fwd.attrs));

    return ops;
}

}  // namespace

}  // namespace dsl

REGISTER_AUTODIFF("fused_lm_head_loss", ::dsl::fused_lm_head_loss_backward);
REGISTER_AUTODIFF("lm_head_loss", ::dsl::fused_lm_head_loss_backward);

// ---------------------------------------------------------------------------
// Shape signatures (Phase 2c)
// ---------------------------------------------------------------------------
namespace dsl {
namespace shape_checker {
namespace {

// ------------------------------------------------------------------------
// FusedLMHeadLoss
// ------------------------------------------------------------------------
const int _fused_lm_head_loss_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "fused_lm_head_loss";
    sig.min_inputs = 3;
    sig.max_inputs = 3;
    sig.min_outputs = 1;
    sig.max_outputs = 1;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap&,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        const auto& xF_flat = inputs[0];
        const auto& weight = inputs[1];
        const auto& targets = inputs[2];
        const auto& loss = outputs[0];

        if (auto err = validators::check_rank(xF_flat, 2, "xF_flat", "fused_lm_head_loss")) {
            return err;
        }
        if (auto err = validators::check_rank(weight, 2, "weight", "fused_lm_head_loss")) {
            return err;
        }
        if (targets.size() != 1 && targets.size() != 2) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss: targets has rank " << targets.size() << " but expected 1 or 2";
            err.message = oss.str();
            return std::make_optional(err);
        }
        if (auto err = validators::check_rank(loss, 1, "loss", "fused_lm_head_loss")) {
            return err;
        }

        if (!xF_flat.empty() && !weight.empty() && xF_flat[1] != weight[1]) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss: xF_flat C (" << xF_flat[1] << ") doesn't match weight C (" << weight[1] << ")";
            err.message = oss.str();
            return std::make_optional(err);
        }
        if (!xF_flat.empty() && !targets.empty()) {
            const long target_bt = (targets.size() == 2) ? targets[0] * targets[1] : targets[0];
            if (xF_flat[0] != target_bt) {
                ShapeValidationError err;
                std::ostringstream oss;
                oss << "fused_lm_head_loss: xF_flat BT (" << xF_flat[0] << ") doesn't match targets BT (" << target_bt
                    << ")";
                err.message = oss.str();
                return std::make_optional(err);
            }
        }
        if (!xF_flat.empty() && !loss.empty() && xF_flat[0] != loss[0]) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss: xF_flat BT (" << xF_flat[0] << ") doesn't match loss BT (" << loss[0] << ")";
            err.message = oss.str();
            return std::make_optional(err);
        }

        return std::optional<ShapeValidationError>();
    };
    OpShapeRegistry::instance().register_signature(sig);
    return 0;
}();

// ------------------------------------------------------------------------
// FusedLMHeadLossBackward
// ------------------------------------------------------------------------
const int _fused_lm_head_loss_backward_shape_reg = [] {
    OpShapeSignature sig;
    sig.op_name = "fused_lm_head_loss_backward";
    sig.min_inputs = 4;
    sig.max_inputs = 4;
    sig.min_outputs = 2;
    sig.max_outputs = 2;
    sig.validator = [](const std::vector<std::vector<long>>& inputs,
                       const std::vector<std::vector<long>>& outputs,
                       const AttrMap&,
                       const ShapeEnv&) -> std::optional<ShapeValidationError> {
        const auto& d_loss = inputs[0];
        const auto& xF_flat = inputs[1];
        const auto& weight = inputs[2];
        const auto& targets = inputs[3];
        const auto& d_xF_flat = outputs[0];
        const auto& d_weight = outputs[1];

        if (auto err = validators::check_rank(d_loss, 1, "d_loss", "fused_lm_head_loss_backward")) {
            return err;
        }
        if (auto err = validators::check_rank(xF_flat, 2, "xF_flat", "fused_lm_head_loss_backward")) {
            return err;
        }
        if (auto err = validators::check_rank(weight, 2, "weight", "fused_lm_head_loss_backward")) {
            return err;
        }
        if (targets.size() != 1 && targets.size() != 2) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss_backward: targets has rank " << targets.size() << " but expected 1 or 2";
            err.message = oss.str();
            return std::make_optional(err);
        }
        if (auto err = validators::check_rank(d_xF_flat, 2, "d_xF_flat", "fused_lm_head_loss_backward")) {
            return err;
        }
        if (auto err = validators::check_rank(d_weight, 2, "d_weight", "fused_lm_head_loss_backward")) {
            return err;
        }

        if (!xF_flat.empty() && !d_xF_flat.empty() && xF_flat[0] != d_xF_flat[0]) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss_backward: xF_flat BT (" << xF_flat[0] << ") doesn't match d_xF_flat BT ("
                << d_xF_flat[0] << ")";
            err.message = oss.str();
            return std::make_optional(err);
        }
        if (!xF_flat.empty() && !d_xF_flat.empty() && xF_flat[1] != d_xF_flat[1]) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss_backward: xF_flat C (" << xF_flat[1] << ") doesn't match d_xF_flat C ("
                << d_xF_flat[1] << ")";
            err.message = oss.str();
            return std::make_optional(err);
        }
        if (!weight.empty() && !d_weight.empty() && weight[0] != d_weight[0]) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss_backward: weight V (" << weight[0] << ") doesn't match d_weight V ("
                << d_weight[0] << ")";
            err.message = oss.str();
            return std::make_optional(err);
        }
        if (!weight.empty() && !d_weight.empty() && weight[1] != d_weight[1]) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss_backward: weight C (" << weight[1] << ") doesn't match d_weight C ("
                << d_weight[1] << ")";
            err.message = oss.str();
            return std::make_optional(err);
        }
        if (!xF_flat.empty() && !targets.empty()) {
            const long target_bt = (targets.size() == 2) ? targets[0] * targets[1] : targets[0];
            if (xF_flat[0] != target_bt) {
                ShapeValidationError err;
                std::ostringstream oss;
                oss << "fused_lm_head_loss_backward: xF_flat BT (" << xF_flat[0] << ") doesn't match targets BT ("
                    << target_bt << ")";
                err.message = oss.str();
                return std::make_optional(err);
            }
        }
        if (!xF_flat.empty() && !d_loss.empty() && xF_flat[0] != d_loss[0]) {
            ShapeValidationError err;
            std::ostringstream oss;
            oss << "fused_lm_head_loss_backward: xF_flat BT (" << xF_flat[0] << ") doesn't match d_loss BT ("
                << d_loss[0] << ")";
            err.message = oss.str();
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
