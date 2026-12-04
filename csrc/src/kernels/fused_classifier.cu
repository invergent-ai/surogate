// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// Copyright (c) 2025, IST Austria, developed by Erik Schultheis
// SPDX-License-Identifier: Apache-2.0
//
// Based on llm.c https://github.com/karpathy/llm.c

/**
 * @file fused_classifier.cu
 * @brief Fused softmax, cross-entropy loss, and backward pass kernel.
 *
 * Implements a highly optimized kernel that fuses:
 * 1. Softmax computation over vocabulary dimension
 * 2. Cross-entropy loss calculation
 * 3. Gradient computation (dlogits = prob - indicator)
 *
 * This fusion reduces memory bandwidth by avoiding materialization of
 * intermediate probabilities and reading logits only twice (softmax prep + gradient).
 */

#include <cassert>
#include <climits>
#include <stdexcept>

#include "kernel_utils.cuh"
#include "kernels.h"
#include "utilities/utils.h"
#include "utilities/vec.cuh"

// ----------------------------------------------------------------------------
// CUDA kernels

/// @brief Function pointer type for warp reduction operations.
using reduction_func_t = float (*)(float);

/**
 * @brief Block-wide reduction using warp shuffles and shared memory.
 *
 * Performs a two-level hierarchical reduction:
 * 1. Warp-level reduction using shuffle instructions
 * 2. Cross-warp reduction via shared memory
 * 3. Final warp-level reduction of partial results
 *
 * @note Requires all 32 threads in each warp to be active.
 * @note Uses non-dynamic shared memory (128 bytes per call).
 * @note If called inside a loop, set final_sync=true to avoid shared memory races.
 *
 * @tparam warp_reduction Warp reduction function (e.g., warpReduceMax, warpReduceSum).
 * @param val Thread's input value to reduce.
 * @param final_sync If true, adds __syncthreads() at end (needed in loops).
 * @param out_of_bounds Value for inactive lanes in final reduction (e.g., -INFINITY for max, 0 for sum).
 * @return The reduced value (same on all threads).
 */
template <reduction_func_t warp_reduction>
__device__ inline float blockReduce(float val, bool final_sync = false, float out_of_bounds = 0.0f) {
    // two reductions of up to 1024 threads:
    // 1) inside warp (shuffle), 2) cross-warp (shared memory), 3) inside warp (shuffle)
    __shared__ float shared_val[32];
    const int lane_id = threadIdx.x % 32;
    const int warp_id = threadIdx.x / 32;
    const int num_warps = blockDim.x / 32;

    float warp_val = warp_reduction(val);
    if (lane_id == 0) {
        shared_val[warp_id] = warp_val;
    }
    __syncthreads();
    warp_val = (lane_id < num_warps) ? shared_val[lane_id] : out_of_bounds;
    float block_val = warp_reduction(warp_val);

    if (final_sync) {
        __syncthreads();  // only needed in loops when effectively reusing shared memory etc.
    }
    return block_val;
}

/**
 * @brief Parameters for numerically stable softmax computation.
 *
 * Stores the normalization factor (1/sum) and offset (max) for computing
 * softmax as: prob[i] = exp(logit[i] - Offset) * Scale
 */
struct SoftmaxParams {
    float Scale;   ///< Reciprocal of sum of exponentials (1 / sum(exp(x - max)))
    float Offset;  ///< Maximum logit value for numerical stability
};

__device__ __forceinline__ float maybe_softcap_value(float v, float softcap) {
    return softcap > 0.0f ? softcap * tanhf(v / softcap) : v;
}

/**
 * @brief Computes softmax parameters (max and sum) for one row using block-wide reduction.
 *
 * Uses online softmax algorithm to compute max and sum in a single pass:
 * - Maintains running max and sum, rescaling sum when max changes
 * - Vectorized loads (128-bit) for memory efficiency
 * - Two-pass block reduction: first for max, then for sum
 *
 * @tparam floatX Data type (float or nv_bfloat16).
 * @param idx Row index in the input tensor.
 * @param[in] inp Input logits tensor of shape (BT, P).
 * @param V Actual vocabulary size (may be < P due to padding).
 * @param P Padded vocabulary size (for memory alignment).
 * @return SoftmaxParams containing Scale (1/sum) and Offset (max).
 */
template <class floatX>
__device__ SoftmaxParams
prepare_softmax_blockwide3(int64_t idx, const floatX* inp, int V, int P, float softcap = 0.0f) {
    using x128 = GenericVector<floatX, 16 / sizeof(floatX)>;
    // same but not float4
    // one row of inp, i.e. inp[idx, :] of shape (V,)

    const floatX* x = inp + idx * P;
    float thread_maxval = -INFINITY;
    float thread_sumval = 0.0f;
    int i = (V + x128::size - 1) / x128::size + threadIdx.x - blockDim.x;

    // special-case loop to handle the unaligned elements at the end of the array
    // this lets us skip the bounds check in the main loop below, which improves performance
    while ((i + 1) * static_cast<int>(x128::size) > V) {
        for (int k = 0; k < x128::size; ++k) {
            if (i * x128::size + k >= V) {
                break;  // bounds checking against real V (rather than padded P)
            }
            float v = maybe_softcap_value((float)x[i * x128::size + k], softcap);
            float old_maxval = thread_maxval;
            thread_maxval = fmaxf(thread_maxval, v);
            thread_sumval *= expf((old_maxval - thread_maxval));
            thread_sumval += expf(v - thread_maxval);
        }
        i -= blockDim.x;
    }

    // main loop for the bulk of the iterations (no bounds checking required!)
    for (; i >= 0; i -= blockDim.x) {
        x128 packed_x = x128::load(x + i * x128::size);  // load and keep in cache until fused_classifier loop
        for (int k = 0; k < x128::size; ++k) {
            float v = maybe_softcap_value((float)packed_x[k], softcap);
            float old_maxval = thread_maxval;
            thread_maxval = fmaxf(thread_maxval, v);
            thread_sumval *= expf((old_maxval - thread_maxval));
            thread_sumval += expf(v - thread_maxval);
        }
    }

    // Block Max Reduction -> Maths -> Block Sum Reduction
    float block_maxval = blockReduce<warpReduceMax>(thread_maxval, false, -INFINITY);
    thread_sumval *= expf(thread_maxval - block_maxval);
    float block_sumval = blockReduce<warpReduceSum>(thread_sumval);

    // return the softmax parameters
    return SoftmaxParams{1.f / block_sumval, block_maxval};
}

/**
 * @brief Fused kernel for softmax, cross-entropy loss, and gradient computation.
 *
 * Performs three operations in a single kernel launch:
 * 1. Softmax: Computes probabilities from logits (numerically stable)
 * 2. Loss: Computes cross-entropy loss = -log(prob[target])
 * 3. Gradient: Computes dlogits = (prob - indicator) * dloss
 *
 * Key optimizations:
 * - Reads logits twice: once for softmax prep, once for gradient (likely cached)
 * - Reverse block order for better cache hits on matmul output
 * - Vectorized 128-bit loads/stores
 * - Supports masked tokens (target == -100)
 *
 * @note Will _update_ logits to logit gradients in-place.
 * @note Uses template to decide whether to write logits and probs.
 * @note Split both loops in "multiple-of-x128-size" and "bounds-checked remainder" parts.
 *
 * @tparam floatX Data type (float or nv_bfloat16).
 * @tparam WriteDLogits If true, writes gradients back to logits tensor.
 * @tparam WriteProbs If true, writes probabilities to probs tensor.
 * @param[in,out] logits Logits tensor of shape (BT, P), overwritten with gradients if WriteDLogits.
 * @param[in,out] losses Loss tensor of shape (BT,), accumulated (not overwritten).
 * @param[out] probs Probabilities tensor of shape (BT, P), written if WriteProbs.
 * @param dloss Upstream gradient scalar (typically 1.0 / num_tokens).
 * @param[in] targets Target token indices of shape (BT,), -100 for masked positions.
 * @param BT Batch size * sequence length.
 * @param V Actual vocabulary size.
 * @param P Padded vocabulary size.
 */
template <class floatX, bool WriteDLogits = true, bool WriteProbs = false>
__global__ void __launch_bounds__(1024, 1) fused_classifier_kernel5(floatX* logits,
                                                                    float* losses,
                                                                    floatX* probs,
                                                                    const float dloss,
                                                                    const int* targets,
                                                                    int* valid_token_count,
                                                                    int* correct_count,
                                                                    int BT,
                                                                    int V,
                                                                    int P,
                                                                    std::bool_constant<WriteDLogits>) {
    using x128 = GenericVector<floatX, 16 / sizeof(floatX)>;
    // note: idx is small enough that it easily fits into 32 bit;
    // by making it a long here, we ensure that any offsets calculated with it (e.g., idx * P)
    // are done is 64 bit
    int64_t idx = gridDim.x - (blockIdx.x + 1);  // reverse order for cache hits on matmul data
    int ix = targets[idx];
    if (ix == -100) {
        if (WriteDLogits) {
            x128 zero = x128::zeros();
            for (int i = threadIdx.x; i < V / x128::size; i += blockDim.x) {
                zero.store(logits + idx * P + i * x128::size);
            }
        }
        return;  // mask
    }
    assert(0 <= ix && ix < V);

    // Count this as a valid token (one thread per block to avoid races)
    if (threadIdx.x == 0 && valid_token_count != nullptr) {
        atomicAdd(valid_token_count, 1);
    }

    // softmax (reading B * T * V, same logits read again below, hopefully still in cache)
    SoftmaxParams sp = prepare_softmax_blockwide3(idx, logits, V, P);

    // Find argmax for accuracy computation (block-wide reduction)
    __shared__ int shared_max_idx[32];
    __shared__ float shared_max_val[32];

    const floatX* logits_vec = logits + idx * P;
    float thread_max_val = -INFINITY;
    int thread_max_idx = 0;

    // Each thread finds its local maximum
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float val = (float)logits_vec[i];
        if (val > thread_max_val) {
            thread_max_val = val;
            thread_max_idx = i;
        }
    }

    // Warp-level reduction
    const int lane_id = threadIdx.x % 32;
    const int warp_id = threadIdx.x / 32;
    const int num_warps = blockDim.x / 32;

    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xffffffff, thread_max_val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, thread_max_idx, offset);
        if (other_val > thread_max_val) {
            thread_max_val = other_val;
            thread_max_idx = other_idx;
        }
    }

    // First thread in each warp writes to shared memory
    if (lane_id == 0) {
        shared_max_val[warp_id] = thread_max_val;
        shared_max_idx[warp_id] = thread_max_idx;
    }
    __syncthreads();

    // Final reduction by first warp
    if (warp_id == 0) {
        thread_max_val = (lane_id < num_warps) ? shared_max_val[lane_id] : -INFINITY;
        thread_max_idx = (lane_id < num_warps) ? shared_max_idx[lane_id] : 0;

        for (int offset = 16; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffff, thread_max_val, offset);
            int other_idx = __shfl_down_sync(0xffffffff, thread_max_idx, offset);
            if (other_val > thread_max_val) {
                thread_max_val = other_val;
                thread_max_idx = other_idx;
            }
        }

        // Thread 0 has the final argmax, check if it matches target
        if (threadIdx.x == 0 && correct_count != nullptr) {
            if (thread_max_idx == ix) {
                atomicAdd(correct_count, 1);
            }
        }
    }
    __syncthreads();

    // calculate the probability needed for the loss and update (single-threaded)
    if (threadIdx.x == 0) {
        float logit_val = (float)logits[idx * P + ix];
        float prob = expf(logit_val - sp.Offset) * sp.Scale;
        float loss_contrib = -logf(prob);
        losses[idx] -= logf(prob);
    }

    // without this synchronization point we have a race condition:
    // the logits used above to compute the loss are concurrently (race) modified to carry backward pass grads.
    __syncthreads();

    // calculate the gradients directly, saves bandwidth from probs during training
    // but also supports writing probs for inference-only and debugging
    // Note: logits_vec already declared above for argmax computation
    for (int i = threadIdx.x; i < V / x128::size; i += blockDim.x) {
        // this is the 2nd read of logits after the one in prepare_softmax2
        // it will be overwritten by the logits gradients which is when we reduce cache persistence
        x128 packed_logits_vec = x128::load(logits_vec + i * x128::size);  // rely on cs of store128cs
        x128 packed_probs;
        for (int k = 0; k < x128::size; ++k) {
            int element = i * x128::size + k;
            float prob = expf((float)packed_logits_vec[k] - sp.Offset) * sp.Scale;
            packed_probs[k] = (floatX)prob;
            float indicator = (element == ix) ? 1.0f : 0.0f;
            packed_logits_vec[k] = (floatX)((prob - indicator) * dloss);
        }
        if (WriteDLogits) {
            // reduce cache persistence for the overwritten logits
            // to maximise the probability that logits remain in cache between prepare_softmax and here
            packed_logits_vec.store_cs(logits + idx * P + i * x128::size);
        }
        if (WriteProbs) {
            packed_probs.store_cs(probs + idx * P + i * x128::size);
        }
    }

    // handle remaining elements after the last multiple of x128::size
    // e.g. if V = 8003, and x128::size = 8, we need to handle the last 3 elements
    int unaligned_start = V & ~(x128::size - 1);  // round down to multiple of x128::size
    for (int i = threadIdx.x + unaligned_start; i < V; i += blockDim.x) {
        float prob = expf((float)logits_vec[i] - sp.Offset) * sp.Scale;
        float indicator = (i == ix) ? 1.0f : 0.0f;
        float dlogit = (prob - indicator) * dloss;
        if (WriteDLogits) {
            __stcs(logits + idx * P + i, (floatX)dlogit);
        }
        if (WriteProbs) {
            probs[idx * P + i] = (floatX)prob;
        }
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

/**
 * @brief Template implementation for fused classifier kernel launch.
 *
 * Launches the fused_classifier_kernel5 with 1024 threads per block,
 * one block per sequence position. Dispatches based on write_dlogits flag.
 *
 * @note Replaces logits with logit gradients when write_dlogits is true.
 *
 * @tparam Type Data type (float or nv_bfloat16).
 * @param[in,out] logits Logits tensor, overwritten with gradients if write_dlogits.
 * @param[in,out] losses Loss tensor, accumulated.
 * @param dloss Upstream gradient scalar.
 * @param[in] targets Target token indices.
 * @param BT Batch size * sequence length.
 * @param V Actual vocabulary size.
 * @param P Padded vocabulary size.
 * @param write_dlogits If true, writes gradients to logits tensor.
 * @param stream CUDA stream for asynchronous execution.
 */
template <typename Type>
void fused_classifier_imp(Type* logits,
                          float* losses,
                          const float dloss,
                          const int* targets,
                          int* valid_token_count,
                          int* correct_count,
                          int BT,
                          int V,
                          int P,
                          bool write_dlogits,
                          cudaStream_t stream) {
    const int block_size = 1024;
    const int grid_size = BT;
    if (write_dlogits) {
        fused_classifier_kernel5<<<grid_size, block_size, 0, stream>>>(logits,
                                                                       losses,
                                                                       (Type*)NULL,
                                                                       dloss,
                                                                       targets,
                                                                       valid_token_count,
                                                                       correct_count,
                                                                       BT,
                                                                       V,
                                                                       P,
                                                                       std::bool_constant<true>());
    } else {
        fused_classifier_kernel5<<<grid_size, block_size, 0, stream>>>(logits,
                                                                       losses,
                                                                       (Type*)NULL,
                                                                       dloss,
                                                                       targets,
                                                                       valid_token_count,
                                                                       correct_count,
                                                                       BT,
                                                                       V,
                                                                       P,
                                                                       std::bool_constant<false>());
    }
    CUDA_CHECK(cudaGetLastError());
}

/**
 * @brief Fused softmax + cross-entropy + backward for FP32 tensors.
 *
 * Computes cross-entropy loss and optionally the gradient in a single kernel.
 *
 * @param[in,out] logits Logits tensor of shape (BT, P) in FP32, overwritten with gradients.
 * @param[in,out] losses Loss tensor of shape (BT,) in FP32, accumulated.
 * @param dloss Upstream gradient scalar (typically 1.0 / num_tokens).
 * @param[in] targets Target token indices of shape (BT,), -100 for masked.
 * @param[out] valid_token_count Optional GPU buffer to accumulate count of non-masked tokens (nullptr to skip).
 * @param BT Batch size * sequence length.
 * @param V Actual vocabulary size.
 * @param P Padded vocabulary size.
 * @param write_dlogits If true, writes gradients to logits.
 * @param stream CUDA stream.
 */
void fused_classifier(float* logits,
                      float* losses,
                      const float dloss,
                      const int* targets,
                      int* valid_token_count,
                      int BT,
                      int V,
                      int P,
                      bool write_dlogits,
                      cudaStream_t stream) {
    fused_classifier_imp(logits, losses, dloss, targets, valid_token_count, nullptr, BT, V, P, write_dlogits, stream);
}

void fused_classifier(float* logits,
                      float* losses,
                      const float dloss,
                      const int* targets,
                      int* valid_token_count,
                      int* correct_count,
                      int BT,
                      int V,
                      int P,
                      bool write_dlogits,
                      cudaStream_t stream) {
    fused_classifier_imp(logits,
                         losses,
                         dloss,
                         targets,
                         valid_token_count,
                         correct_count,
                         BT,
                         V,
                         P,
                         write_dlogits,
                         stream);
}

/**
 * @brief Fused softmax + cross-entropy + backward for BF16 tensors.
 *
 * Computes cross-entropy loss and optionally the gradient in a single kernel.
 *
 * @param[in,out] logits Logits tensor of shape (BT, P) in BF16, overwritten with gradients.
 * @param[in,out] losses Loss tensor of shape (BT,) in FP32, accumulated.
 * @param dloss Upstream gradient scalar (typically 1.0 / num_tokens).
 * @param[in] targets Target token indices of shape (BT,), -100 for masked.
 * @param[out] valid_token_count Optional GPU buffer to accumulate count of non-masked tokens (nullptr to skip).
 * @param BT Batch size * sequence length.
 * @param V Actual vocabulary size.
 * @param P Padded vocabulary size.
 * @param write_dlogits If true, writes gradients to logits.
 * @param stream CUDA stream.
 */
void fused_classifier(nv_bfloat16* logits,
                      float* losses,
                      const float dloss,
                      const int* targets,
                      int* valid_token_count,
                      int BT,
                      int V,
                      int P,
                      bool write_dlogits,
                      cudaStream_t stream) {
    fused_classifier_imp(logits, losses, dloss, targets, valid_token_count, nullptr, BT, V, P, write_dlogits, stream);
}

void fused_classifier(nv_bfloat16* logits,
                      float* losses,
                      const float dloss,
                      const int* targets,
                      int* valid_token_count,
                      int* correct_count,
                      int BT,
                      int V,
                      int P,
                      bool write_dlogits,
                      cudaStream_t stream) {
    fused_classifier_imp(logits,
                         losses,
                         dloss,
                         targets,
                         valid_token_count,
                         correct_count,
                         BT,
                         V,
                         P,
                         write_dlogits,
                         stream);
}

// ----------------------------------------------------------------------------
// Cross-entropy forward/backward (non-fused with matmul) helpers

template <class floatX>
__global__ void cross_entropy_forward_kernel(const floatX* logits,
                                             float* losses,
                                             float* logsumexp,
                                             const int* targets,
                                             int* valid_token_count,
                                             int* correct_count,
                                             int BT,
                                             int V,
                                             int P,
                                             float softcap) {
    int idx = static_cast<int>(blockIdx.x);
    if (idx >= BT) {
        return;
    }
    int ix = targets[idx];
    if (ix == -100) {
        // For padding tokens, don't touch the loss buffer to preserve accumulated values
        // from previous micro-steps. Only zero logsumexp for backward correctness.
        if (threadIdx.x == 0 && logsumexp) {
            logsumexp[idx] = 0.0f;
        }
        return;
    }

    if (threadIdx.x == 0 && valid_token_count) {
        atomicAdd(valid_token_count, 1);
    }

    SoftmaxParams sp = prepare_softmax_blockwide3(idx, logits, V, P, softcap);
    float lse = sp.Offset + logf(1.0f / sp.Scale);

    // Optional accuracy computation (argmax)
    if (correct_count) {
        __shared__ int shared_max_idx[32];
        __shared__ float shared_max_val[32];

        const floatX* logits_vec = logits + static_cast<int64_t>(idx) * P;
        float thread_max_val = -INFINITY;
        int thread_max_idx = 0;

        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            float val = (float)logits_vec[i];
            if (val > thread_max_val) {
                thread_max_val = val;
                thread_max_idx = i;
            }
        }

        const int lane_id = threadIdx.x % 32;
        const int warp_id = threadIdx.x / 32;
        const int num_warps = blockDim.x / 32;

        for (int offset = 16; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffff, thread_max_val, offset);
            int other_idx = __shfl_down_sync(0xffffffff, thread_max_idx, offset);
            if (other_val > thread_max_val) {
                thread_max_val = other_val;
                thread_max_idx = other_idx;
            }
        }

        if (lane_id == 0) {
            shared_max_val[warp_id] = thread_max_val;
            shared_max_idx[warp_id] = thread_max_idx;
        }
        __syncthreads();

        if (warp_id == 0) {
            thread_max_val = (lane_id < num_warps) ? shared_max_val[lane_id] : -INFINITY;
            thread_max_idx = (lane_id < num_warps) ? shared_max_idx[lane_id] : 0;

            for (int offset = 16; offset > 0; offset /= 2) {
                float other_val = __shfl_down_sync(0xffffffff, thread_max_val, offset);
                int other_idx = __shfl_down_sync(0xffffffff, thread_max_idx, offset);
                if (other_val > thread_max_val) {
                    thread_max_val = other_val;
                    thread_max_idx = other_idx;
                }
            }

            if (threadIdx.x == 0) {
                if (thread_max_idx == ix) {
                    atomicAdd(correct_count, 1);
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float logit_val = maybe_softcap_value((float)logits[idx * P + ix], softcap);
        // Accumulate loss (not overwrite) to support gradient accumulation
        losses[idx] += lse - logit_val;
        if (logsumexp) {
            logsumexp[idx] = lse;
        }
    }
}

template <class floatX>
__global__ void cross_entropy_backward_kernel(floatX* dlogits,
                                              const floatX* logits,
                                              const float* logsumexp,
                                              const float* dloss,
                                              const int* targets,
                                              int BT,
                                              int V,
                                              int P,
                                              float softcap) {
    // HuggingFace-style normalization: dloss is already scaled by 1/accumulated_valid_tokens
    // at the caller level (GraphExecutor/CompiledExecutor). No per-batch token scaling here.
    int idx = static_cast<int>(blockIdx.x);
    if (idx >= BT) {
        return;
    }
    int ix = targets[idx];
    if (ix == -100) {
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            dlogits[idx * P + i] = (floatX)0.0f;
        }
        return;
    }

    float lse = 0.0f;
    if (logsumexp) {
        lse = logsumexp[idx];
    } else {
        SoftmaxParams sp = prepare_softmax_blockwide3(idx, logits, V, P);
        lse = sp.Offset + logf(1.0f / sp.Scale);
    }

    float dloss_val = dloss ? dloss[idx] : 1.0f;
    const floatX* logits_vec = logits + static_cast<int64_t>(idx) * P;
    const float inv_softcap = softcap > 0.0f ? 1.0f / softcap : 0.0f;

    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float raw = (float)logits_vec[i];
        float capped = maybe_softcap_value(raw, softcap);
        float prob = expf(capped - lse);
        float indicator = (i == ix) ? 1.0f : 0.0f;
        float dlogit = (prob - indicator) * dloss_val;
        if (softcap > 0.0f) {
            float y = capped * inv_softcap;
            dlogit *= 1.0f - y * y;
        }
        dlogits[idx * P + i] = (floatX)dlogit;
    }
}

template <class floatX>
__global__ void chunked_cross_entropy_forward_kernel(const floatX* logits,
                                                     float* losses,
                                                     float* chunk_logsumexp,
                                                     const int* targets,
                                                     int* valid_token_count,
                                                     int BT,
                                                     int V,
                                                     int P,
                                                     int n_chunks,
                                                     int chunk_size,
                                                     float softcap) {
    int row_idx = static_cast<int>(blockIdx.x);
    int chunk_idx = static_cast<int>(blockIdx.y);
    int start = chunk_idx * chunk_size;
    if (row_idx >= BT || start >= V) {
        return;
    }
    int end = (start + chunk_size < V) ? (start + chunk_size) : V;

    float thread_maxval = -INFINITY;
    float thread_sumval = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = maybe_softcap_value((float)logits[row_idx * P + i], softcap);
        float old_max = thread_maxval;
        thread_maxval = fmaxf(thread_maxval, v);
        thread_sumval *= expf(old_max - thread_maxval);
        thread_sumval += expf(v - thread_maxval);
    }

    float block_maxval = blockReduce<warpReduceMax>(thread_maxval, false, -INFINITY);
    thread_sumval *= expf(thread_maxval - block_maxval);
    float block_sumval = blockReduce<warpReduceSum>(thread_sumval);

    if (threadIdx.x == 0) {
        chunk_logsumexp[row_idx * n_chunks + chunk_idx] = block_maxval + logf(block_sumval);
        if (chunk_idx == 0) {
            int ix = targets[row_idx];
            if (ix != -100) {
                if (valid_token_count) {
                    atomicAdd(valid_token_count, 1);
                }
                float logit_val = maybe_softcap_value((float)logits[row_idx * P + ix], softcap);
                // Accumulate loss (not overwrite) to support gradient accumulation
                losses[row_idx] -= logit_val;
            }
            // For padding tokens (ix == -100), don't touch the loss buffer
            // to preserve accumulated values from previous micro-steps
        }
    }
}

__global__ void logsumexp_reduce_kernel(float* logsumexp_out, const float* chunk_logsumexp, int BT, int n_chunks) {
    int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= BT) {
        return;
    }

    float thread_maxval = -INFINITY;
    for (int i = threadIdx.x; i < n_chunks; i += blockDim.x) {
        float v = chunk_logsumexp[row_idx * n_chunks + i];
        thread_maxval = fmaxf(thread_maxval, v);
    }
    float block_maxval = blockReduce<warpReduceMax>(thread_maxval, false, -INFINITY);

    float thread_sumval = 0.0f;
    for (int i = threadIdx.x; i < n_chunks; i += blockDim.x) {
        float v = chunk_logsumexp[row_idx * n_chunks + i];
        thread_sumval += expf(v - block_maxval);
    }
    float block_sumval = blockReduce<warpReduceSum>(thread_sumval);

    if (threadIdx.x == 0) {
        logsumexp_out[row_idx] = block_maxval + logf(block_sumval);
    }
}

__global__ void finalize_loss_kernel(float* losses, const float* logsumexp, const int* targets, int BT) {
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= BT) {
        return;
    }
    if (targets[idx] != -100) {
        losses[idx] += logsumexp[idx];
    }
}

template <class floatX>
__global__ void chunked_cross_entropy_backward_kernel(floatX* dlogits,
                                                      const floatX* logits,
                                                      const float* logsumexp,
                                                      const float* dloss,
                                                      const int* targets,
                                                      int BT,
                                                      int V,
                                                      int P,
                                                      int chunk_size,
                                                      float softcap) {
    // HuggingFace-style normalization: dloss is already scaled by 1/accumulated_valid_tokens
    // at the caller level (GraphExecutor/CompiledExecutor). No per-batch token scaling here.
    int row_idx = static_cast<int>(blockIdx.x);
    int block_idx = static_cast<int>(blockIdx.y);
    int start = block_idx * chunk_size;
    if (row_idx >= BT || start >= V) {
        return;
    }
    int end = (start + chunk_size < V) ? (start + chunk_size) : V;

    int ix = targets[row_idx];
    if (ix == -100) {
        for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
            dlogits[row_idx * P + i] = (floatX)0.0f;
        }
        return;
    }

    float lse = logsumexp ? logsumexp[row_idx] : 0.0f;
    float dloss_val = dloss ? dloss[row_idx] : 1.0f;
    const floatX* logits_vec = logits + static_cast<int64_t>(row_idx) * P;
    const float inv_softcap = softcap > 0.0f ? 1.0f / softcap : 0.0f;

    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float raw = (float)logits_vec[i];
        float capped = maybe_softcap_value(raw, softcap);
        float prob = expf(capped - lse);
        float indicator = (i == ix) ? 1.0f : 0.0f;
        float dlogit = (prob - indicator) * dloss_val;
        if (softcap > 0.0f) {
            float y = capped * inv_softcap;
            dlogit *= 1.0f - y * y;
        }
        dlogits[row_idx * P + i] = (floatX)dlogit;
    }
}

// ----------------------------------------------------------------------------
// Knowledge-distillation variants of the cross-entropy backward.
//
// dlogit = dloss[t] * (ce_w*(p - onehot) + kd_scale*(p_tau - q_scatter))
// where p_tau = softmax(capped_logits / tau) and q is the renormalized
// teacher top-K distribution. Kept as separate kernels so the standard CE
// backward's inner loop stays untouched.
//
// dlogits aliases logits (in-place), so the capped logit values at the
// teacher's top-K ids are preloaded into shared memory before the dense
// pass overwrites them.

constexpr int KD_MAX_TOPK_SMEM = 1024;

template<class T>
__global__ void candidate_ce_forward_kernel(const T* logits, float* losses, const int* targets,
                                           const int* ids, int* valid, int* correct,
                                           int BT, int P, int K, float softcap, CandidateObjective objective) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= BT || targets[row] == -100) return;
    const int64_t offset = static_cast<int64_t>(row) * P;
    const int64_t base = static_cast<int64_t>(row) * K;
    float maximum = -INFINITY, sum = 0.0f;
    int chosen = -1, count = 0;
    for (int k = 0; k < K; ++k) {
        const int id = ids[base + k];
        if (id < 0) continue;
        ++count;
        const float value = maybe_softcap_value(float(logits[offset + id]), softcap);
        if (value > maximum) { maximum = value; chosen = id; }
    }
    for (int k = 0; k < K; ++k) {
        const int id = ids[base + k];
        if (id >= 0) sum += expf(maybe_softcap_value(float(logits[offset + id]), softcap) - maximum);
    }
    if (objective == CandidateObjective::CrossEntropy) {
        losses[row] += maximum + logf(sum) - maybe_softcap_value(float(logits[offset + targets[row]]), softcap);
    } else {
        float loss = 0.0f, cdf_difference = 0.0f;
        int seen = 0;
        for (int k = 0; k < K; ++k) {
            const int id = ids[base + k];
            if (id < 0) continue;
            const float probability = expf(maybe_softcap_value(float(logits[offset + id]), softcap) - maximum) / sum;
            const float difference = probability - float(id == targets[row]);
            if (objective == CandidateObjective::Brier) {
                loss += difference * difference;
            } else {
                cdf_difference += difference;
                if (++seen < count) loss += cdf_difference * cdf_difference;
            }
        }
        losses[row] += objective == CandidateObjective::Rps ? loss / float(count - 1) : loss;
    }
    if (valid) atomicAdd(valid, 1);
    if (correct && chosen == targets[row]) atomicAdd(correct, 1);
}

void candidate_cross_entropy_forward(const float* logits, float* losses, const int* targets,
                                     const int* ids, int* valid, int* correct,
                                     int BT, int V, int P, int K, float softcap, cudaStream_t stream, CandidateObjective objective) {
    validate_candidate_objective(objective);
    candidate_ce_forward_kernel<<<(BT+127)/128,128,0,stream>>>(logits,losses,targets,ids,valid,correct,BT,P,K,softcap,objective);
    CUDA_CHECK(cudaGetLastError());
}
void candidate_cross_entropy_forward(const nv_bfloat16* logits, float* losses, const int* targets,
                                     const int* ids, int* valid, int* correct,
                                     int BT, int V, int P, int K, float softcap, cudaStream_t stream, CandidateObjective objective) {
    validate_candidate_objective(objective);
    candidate_ce_forward_kernel<<<(BT+127)/128,128,0,stream>>>(logits,losses,targets,ids,valid,correct,BT,P,K,softcap,objective);
    CUDA_CHECK(cudaGetLastError());
}

// Exact hard-label CE/Brier/RPS on a supplied set. IDs are validated on the host;
// -1 pads variable-size sets. Preserve candidate logits before zeroing an aliased
// dense gradient buffer. Non-candidate logits have exactly zero derivative.
template <class floatX>
__global__ void candidate_cross_entropy_backward_kernel(floatX* dlogits,
                                                        const floatX* logits,
                                                        const float* full_lse,
                                                        const float* dloss,
                                                        const int* targets,
                                                        int BT, int V, int P,
                                                        float softcap,
                                                        KdBackwardArgs args) {
    const int row = blockIdx.x;
    if (row >= BT) return;
    const int gold = targets[row];
    const int64_t offset = static_cast<int64_t>(row) * P;
    if (gold == -100) {
        for (int j = threadIdx.x; j < V; j += blockDim.x) dlogits[offset + j] = floatX(0.0f);
        return;
    }
    __shared__ float values[KD_MAX_TOPK_SMEM];
    __shared__ float candidate_lse;
    __shared__ float probability_derivative[KD_MAX_TOPK_SMEM];
    __shared__ float derivative_mean;
    const int64_t base = static_cast<int64_t>(row) * args.K;
    for (int k = threadIdx.x; k < args.K; k += blockDim.x) {
        const int id = args.ids[base + k];
        values[k] = id >= 0 ? maybe_softcap_value(float(logits[offset + id]), softcap) : -INFINITY;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float maximum = -INFINITY, sum = 0.0f, gold_value = 0.0f;
        for (int k = 0; k < args.K; ++k) maximum = fmaxf(maximum, values[k]);
        for (int k = 0; k < args.K; ++k) {
            sum += expf(values[k] - maximum);
            if (args.ids[base + k] == gold) gold_value = values[k];
        }
        candidate_lse = maximum + logf(sum);
        if (args.candidate_objective == CandidateObjective::CrossEntropy) {
            if (args.kd_loss_accum) atomicAdd(args.kd_loss_accum, candidate_lse - gold_value);
        } else {
            int count = 0, seen = 0;
            for (int k = 0; k < args.K; ++k) count += args.ids[base + k] >= 0;
            float loss = 0.0f, cdf_difference = 0.0f;
            for (int k = 0; k < args.K; ++k) {
                const int id = args.ids[base + k];
                probability_derivative[k] = 0.0f;
                if (id < 0) continue;
                const float probability = expf(values[k] - candidate_lse);
                const float difference = probability - float(id == gold);
                if (args.candidate_objective == CandidateObjective::Brier) {
                    loss += difference * difference;
                    probability_derivative[k] = 2.0f * difference;
                } else {
                    cdf_difference += difference;
                    if (++seen < count) {
                        loss += cdf_difference * cdf_difference / float(count - 1);
                        probability_derivative[k] = 2.0f * cdf_difference / float(count - 1);
                    }
                }
            }
            if (args.candidate_objective == CandidateObjective::Rps) {
                float reverse_cdf = 0.0f;
                for (int k = args.K - 1; k >= 0; --k) {
                    if (args.ids[base + k] < 0) continue;
                    reverse_cdf += probability_derivative[k];
                    probability_derivative[k] = reverse_cdf;
                }
            }
            derivative_mean = 0.0f;
            for (int k = 0; k < args.K; ++k) {
                if (args.ids[base + k] >= 0) {
                    derivative_mean += expf(values[k] - candidate_lse) * probability_derivative[k];
                }
            }
            if (args.kd_loss_accum) atomicAdd(args.kd_loss_accum, loss);
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < V; j += blockDim.x) dlogits[offset + j] = floatX(0.0f);
    __syncthreads();
    const float scale = dloss ? dloss[row] : 1.0f;
    for (int k = threadIdx.x; k < args.K; k += blockDim.x) {
        const int id = args.ids[base + k];
        if (id < 0) continue;
        const float probability = expf(values[k] - candidate_lse);
        float grad = args.candidate_objective == CandidateObjective::CrossEntropy
            ? (probability - float(id == gold)) * scale
            : probability * (probability_derivative[k] - derivative_mean) * scale;
        if (softcap > 0.0f) {
            const float y = values[k] / softcap;
            grad *= 1.0f - y * y;
        }
        dlogits[offset + id] = floatX(grad);
    }
}

template <class floatX>
__global__ void kd_cross_entropy_backward_kernel(floatX* dlogits,
                                                 const floatX* logits,
                                                 const float* logsumexp,
                                                 const float* dloss,
                                                 const int* targets,
                                                 int BT,
                                                 int V,
                                                 int P,
                                                 float softcap,
                                                 KdBackwardArgs kd) {
    __shared__ float kd_capped[KD_MAX_TOPK_SMEM];

    int idx = static_cast<int>(blockIdx.x);
    if (idx >= BT) {
        return;
    }
    int ix = targets[idx];
    if (ix == -100) {
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            dlogits[static_cast<int64_t>(idx) * P + i] = (floatX)0.0f;
        }
        return;
    }

    float lse = 0.0f;
    if (logsumexp) {
        lse = logsumexp[idx];
    } else {
        SoftmaxParams sp = prepare_softmax_blockwide3(idx, logits, V, P);
        lse = sp.Offset + logf(1.0f / sp.Scale);
    }
    const float lse_tau = kd.lse_tau[idx];
    const float dloss_val = dloss ? dloss[idx] : 1.0f;
    const floatX* logits_vec = logits + static_cast<int64_t>(idx) * P;
    const float inv_softcap = softcap > 0.0f ? 1.0f / softcap : 0.0f;
    const int64_t kd_base = static_cast<int64_t>(idx) * kd.K;

    // Preserve the capped logit at each teacher id before the dense pass
    // overwrites the (aliased) logits buffer with gradients.
    for (int k = threadIdx.x; k < kd.K; k += blockDim.x) {
        int id = kd.ids[kd_base + k];
        if (id >= 0 && id < V) {
            kd_capped[k] = maybe_softcap_value((float)logits_vec[id], softcap);
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float raw = (float)logits_vec[i];
        float capped = maybe_softcap_value(raw, softcap);
        float prob = expf(capped - lse);
        float prob_tau = expf(capped * kd.inv_tau - lse_tau);
        float indicator = (i == ix) ? 1.0f : 0.0f;
        float dlogit = (kd.ce_w * (prob - indicator) + kd.kd_scale * prob_tau) * dloss_val;
        if (softcap > 0.0f) {
            float y = capped * inv_softcap;
            dlogit *= 1.0f - y * y;
        }
        dlogits[static_cast<int64_t>(idx) * P + i] = (floatX)dlogit;
    }
    __syncthreads();

    float kl_partial = 0.0f;
    for (int k = threadIdx.x; k < kd.K; k += blockDim.x) {
        int id = kd.ids[kd_base + k];
        if (id < 0 || id >= V) {
            continue;
        }
        float qk = kd.q[kd_base + k];
        float capped = kd_capped[k];
        float sub = kd.kd_scale * qk * dloss_val;
        if (softcap > 0.0f) {
            float y = capped * inv_softcap;
            sub *= 1.0f - y * y;
        }
        int64_t out_idx = static_cast<int64_t>(idx) * P + id;
        dlogits[out_idx] = (floatX)((float)dlogits[out_idx] - sub);
        kl_partial += qk * (logf(fmaxf(qk, 1e-30f)) - (capped * kd.inv_tau - lse_tau));
    }
    if (kd.kd_loss_accum) {
        float row_kl = blockReduce<warpReduceSum>(kl_partial);
        if (threadIdx.x == 0) {
            atomicAdd(kd.kd_loss_accum, kd.tau_sq * row_kl);
        }
    }
}

template <class floatX>
__global__ void kd_chunked_cross_entropy_backward_kernel(floatX* dlogits,
                                                         const floatX* logits,
                                                         const float* logsumexp,
                                                         const float* dloss,
                                                         const int* targets,
                                                         int BT,
                                                         int V,
                                                         int P,
                                                         int chunk_size,
                                                         float softcap,
                                                         KdBackwardArgs kd) {
    __shared__ float kd_capped[KD_MAX_TOPK_SMEM];

    int row_idx = static_cast<int>(blockIdx.x);
    int block_idx = static_cast<int>(blockIdx.y);
    int start = block_idx * chunk_size;
    if (row_idx >= BT || start >= V) {
        return;
    }
    int end = (start + chunk_size < V) ? (start + chunk_size) : V;

    int ix = targets[row_idx];
    if (ix == -100) {
        for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
            dlogits[static_cast<int64_t>(row_idx) * P + i] = (floatX)0.0f;
        }
        return;
    }

    float lse = logsumexp ? logsumexp[row_idx] : 0.0f;
    const float lse_tau = kd.lse_tau[row_idx];
    const float dloss_val = dloss ? dloss[row_idx] : 1.0f;
    const floatX* logits_vec = logits + static_cast<int64_t>(row_idx) * P;
    const float inv_softcap = softcap > 0.0f ? 1.0f / softcap : 0.0f;
    const int64_t kd_base = static_cast<int64_t>(row_idx) * kd.K;

    // Each (row, chunk) block owns [start, end) exclusively, so preloading
    // only the in-range teacher ids is race-free against other chunks.
    for (int k = threadIdx.x; k < kd.K; k += blockDim.x) {
        int id = kd.ids[kd_base + k];
        if (id >= start && id < end) {
            kd_capped[k] = maybe_softcap_value((float)logits_vec[id], softcap);
        }
    }
    __syncthreads();

    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float raw = (float)logits_vec[i];
        float capped = maybe_softcap_value(raw, softcap);
        float prob = expf(capped - lse);
        float prob_tau = expf(capped * kd.inv_tau - lse_tau);
        float indicator = (i == ix) ? 1.0f : 0.0f;
        float dlogit = (kd.ce_w * (prob - indicator) + kd.kd_scale * prob_tau) * dloss_val;
        if (softcap > 0.0f) {
            float y = capped * inv_softcap;
            dlogit *= 1.0f - y * y;
        }
        dlogits[static_cast<int64_t>(row_idx) * P + i] = (floatX)dlogit;
    }
    __syncthreads();

    float kl_partial = 0.0f;
    for (int k = threadIdx.x; k < kd.K; k += blockDim.x) {
        int id = kd.ids[kd_base + k];
        if (id < start || id >= end) {
            continue;
        }
        float qk = kd.q[kd_base + k];
        float capped = kd_capped[k];
        float sub = kd.kd_scale * qk * dloss_val;
        if (softcap > 0.0f) {
            float y = capped * inv_softcap;
            sub *= 1.0f - y * y;
        }
        int64_t out_idx = static_cast<int64_t>(row_idx) * P + id;
        dlogits[out_idx] = (floatX)((float)dlogits[out_idx] - sub);
        kl_partial += qk * (logf(fmaxf(qk, 1e-30f)) - (capped * kd.inv_tau - lse_tau));
    }
    if (kd.kd_loss_accum) {
        float row_kl = blockReduce<warpReduceSum>(kl_partial);
        if (threadIdx.x == 0) {
            atomicAdd(kd.kd_loss_accum, kd.tau_sq * row_kl);
        }
    }
}

// Renormalize teacher top-K logprobs into probabilities at temperature tau.
// Entries whose id falls outside the student vocab [0, V) are excluded from
// the normalization and receive q = 0 — otherwise their probability mass would
// be counted in the normalizer but never scattered, leaving the KD gradient's
// vocab-sum non-zero (a uniform drift on every logit of that token).
__global__ void kd_normalize_teacher_topk_kernel(float* q_out,
                                                 const float* teacher_logprobs,
                                                 const int* ids,
                                                 const int* targets,
                                                 int BT,
                                                 int K,
                                                 int V,
                                                 float inv_tau) {
    int row = static_cast<int>(blockIdx.x);
    if (row >= BT) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * K;
    if (targets[row] == -100) {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            q_out[base + k] = 0.0f;
        }
        return;
    }

    float thread_max = -INFINITY;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int id = ids[base + k];
        if (id >= 0 && id < V) {
            thread_max = fmaxf(thread_max, teacher_logprobs[base + k] * inv_tau);
        }
    }
    float block_max = blockReduce<warpReduceMax>(thread_max, true, -INFINITY);
    if (block_max == -INFINITY) {
        // No usable teacher entries (all out of range or -inf) — no KD signal.
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            q_out[base + k] = 0.0f;
        }
        return;
    }

    float thread_sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int id = ids[base + k];
        if (id >= 0 && id < V) {
            thread_sum += expf(teacher_logprobs[base + k] * inv_tau - block_max);
        }
    }
    float block_sum = blockReduce<warpReduceSum>(thread_sum, true);

    const float inv_sum = 1.0f / block_sum;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int id = ids[base + k];
        q_out[base + k] = (id >= 0 && id < V) ? expf(teacher_logprobs[base + k] * inv_tau - block_max) * inv_sum : 0.0f;
    }
}

// Per-(row, chunk) partial logsumexp of softcapped logits scaled by inv_tau.
// Final per-row reduction is done by logsumexp_reduce_kernel.
template <class floatX>
__global__ void kd_row_chunk_logsumexp_kernel(float* chunk_lse,
                                              const floatX* logits,
                                              int BT,
                                              int V,
                                              int P,
                                              int n_chunks,
                                              int chunk_size,
                                              float inv_tau,
                                              float softcap) {
    int row_idx = static_cast<int>(blockIdx.x);
    int chunk_idx = static_cast<int>(blockIdx.y);
    int start = chunk_idx * chunk_size;
    if (row_idx >= BT || start >= V) {
        return;
    }
    int end = (start + chunk_size < V) ? (start + chunk_size) : V;

    float thread_maxval = -INFINITY;
    float thread_sumval = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = maybe_softcap_value((float)logits[static_cast<int64_t>(row_idx) * P + i], softcap) * inv_tau;
        float old_max = thread_maxval;
        thread_maxval = fmaxf(thread_maxval, v);
        thread_sumval *= expf(old_max - thread_maxval);
        thread_sumval += expf(v - thread_maxval);
    }

    float block_maxval = blockReduce<warpReduceMax>(thread_maxval, false, -INFINITY);
    thread_sumval *= expf(thread_maxval - block_maxval);
    float block_sumval = blockReduce<warpReduceSum>(thread_sumval);

    if (threadIdx.x == 0) {
        chunk_lse[static_cast<int64_t>(row_idx) * n_chunks + chunk_idx] = block_maxval + logf(block_sumval);
    }
}

template <class floatX>
__global__ void
argmax_correct_kernel(const floatX* logits, const int* targets, int* correct_count, int BT, int V, int P) {
    int idx = static_cast<int>(blockIdx.x);
    if (idx >= BT) {
        return;
    }
    int ix = targets[idx];
    if (ix == -100 || correct_count == nullptr) {
        return;
    }

    __shared__ int shared_max_idx[32];
    __shared__ float shared_max_val[32];

    const floatX* logits_vec = logits + static_cast<int64_t>(idx) * P;
    float thread_max_val = -INFINITY;
    int thread_max_idx = 0;

    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float val = (float)logits_vec[i];
        if (val > thread_max_val) {
            thread_max_val = val;
            thread_max_idx = i;
        }
    }

    const int lane_id = threadIdx.x % 32;
    const int warp_id = threadIdx.x / 32;
    const int num_warps = blockDim.x / 32;

    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xffffffff, thread_max_val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, thread_max_idx, offset);
        if (other_val > thread_max_val) {
            thread_max_val = other_val;
            thread_max_idx = other_idx;
        }
    }

    if (lane_id == 0) {
        shared_max_val[warp_id] = thread_max_val;
        shared_max_idx[warp_id] = thread_max_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        thread_max_val = (lane_id < num_warps) ? shared_max_val[lane_id] : -INFINITY;
        thread_max_idx = (lane_id < num_warps) ? shared_max_idx[lane_id] : 0;

        for (int offset = 16; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffff, thread_max_val, offset);
            int other_idx = __shfl_down_sync(0xffffffff, thread_max_idx, offset);
            if (other_val > thread_max_val) {
                thread_max_val = other_val;
                thread_max_idx = other_idx;
            }
        }

        if (threadIdx.x == 0 && thread_max_idx == ix) {
            atomicAdd(correct_count, 1);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel launchers

void fused_cross_entropy_forward(float* logits,
                                 float* losses,
                                 float* logsumexp,
                                 const int* targets,
                                 int* valid_token_count,
                                 int* correct_count,
                                 int BT,
                                 int V,
                                 int P,
                                 float softcap,
                                 cudaStream_t stream) {
    const int block_size = 256;
    const int grid_size = BT;
    cross_entropy_forward_kernel<<<grid_size, block_size, 0, stream>>>(logits,
                                                                       losses,
                                                                       logsumexp,
                                                                       targets,
                                                                       valid_token_count,
                                                                       correct_count,
                                                                       BT,
                                                                       V,
                                                                       P,
                                                                       softcap);
    CUDA_CHECK(cudaGetLastError());
}

void fused_cross_entropy_forward(nv_bfloat16* logits,
                                 float* losses,
                                 float* logsumexp,
                                 const int* targets,
                                 int* valid_token_count,
                                 int* correct_count,
                                 int BT,
                                 int V,
                                 int P,
                                 float softcap,
                                 cudaStream_t stream) {
    const int block_size = 256;
    const int grid_size = BT;
    cross_entropy_forward_kernel<<<grid_size, block_size, 0, stream>>>(logits,
                                                                       losses,
                                                                       logsumexp,
                                                                       targets,
                                                                       valid_token_count,
                                                                       correct_count,
                                                                       BT,
                                                                       V,
                                                                       P,
                                                                       softcap);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

void validate_kd_args(const KdBackwardArgs* kd) {
    if (!kd) {
        return;
    }
    assert(kd->ids != nullptr && kd->q != nullptr && kd->lse_tau != nullptr);
    assert(kd->K > 0 && kd->K <= 1024);
}

}  // namespace

template <typename Type>
static void fused_cross_entropy_backward_imp(Type* dlogits,
                                             const Type* logits,
                                             const float* logsumexp,
                                             const float* dloss,
                                             const int* targets,
                                             int BT,
                                             int V,
                                             int P,
                                             float softcap,
                                             cudaStream_t stream,
                                             const KdBackwardArgs* kd) {
    const int block_size = 256;
    const int grid_size = BT;
    if (kd && kd->candidate_only) {
        validate_candidate_objective(kd->candidate_objective);
        if (!kd->ids || kd->K < 2 || kd->K > KD_MAX_TOPK_SMEM) {
            throw std::invalid_argument("candidate_only: invalid candidate buffer/slot count");
        }
        candidate_cross_entropy_backward_kernel<<<grid_size, block_size, 0, stream>>>(
            dlogits, logits, logsumexp, dloss, targets, BT, V, P, softcap, *kd);
    } else if (kd && kd->ids) {
        validate_kd_args(kd);
        kd_cross_entropy_backward_kernel<<<grid_size, block_size, 0, stream>>>(dlogits,
                                                                               logits,
                                                                               logsumexp,
                                                                               dloss,
                                                                               targets,
                                                                               BT,
                                                                               V,
                                                                               P,
                                                                               softcap,
                                                                               *kd);
    } else {
        cross_entropy_backward_kernel<<<grid_size, block_size, 0, stream>>>(dlogits,
                                                                            logits,
                                                                            logsumexp,
                                                                            dloss,
                                                                            targets,
                                                                            BT,
                                                                            V,
                                                                            P,
                                                                            softcap);
    }
    CUDA_CHECK(cudaGetLastError());
}

void fused_cross_entropy_backward(float* dlogits,
                                  const float* logits,
                                  const float* logsumexp,
                                  const float* dloss,
                                  const int* targets,
                                  int BT,
                                  int V,
                                  int P,
                                  float softcap,
                                  cudaStream_t stream,
                                  const KdBackwardArgs* kd) {
    fused_cross_entropy_backward_imp(dlogits, logits, logsumexp, dloss, targets, BT, V, P, softcap, stream, kd);
}

void fused_cross_entropy_backward(nv_bfloat16* dlogits,
                                  const nv_bfloat16* logits,
                                  const float* logsumexp,
                                  const float* dloss,
                                  const int* targets,
                                  int BT,
                                  int V,
                                  int P,
                                  float softcap,
                                  cudaStream_t stream,
                                  const KdBackwardArgs* kd) {
    fused_cross_entropy_backward_imp(dlogits, logits, logsumexp, dloss, targets, BT, V, P, softcap, stream, kd);
}

void chunked_cross_entropy_forward(float* logits,
                                   float* losses,
                                   float* logsumexp,
                                   float* chunk_logsumexp,
                                   const int* targets,
                                   int* valid_token_count,
                                   int* correct_count,
                                   int BT,
                                   int V,
                                   int P,
                                   int n_chunks,
                                   float softcap,
                                   cudaStream_t stream) {
    const int block_size = 256;
    dim3 grid(BT, n_chunks);
    chunked_cross_entropy_forward_kernel<<<grid, block_size, 0, stream>>>(logits,
                                                                          losses,
                                                                          chunk_logsumexp,
                                                                          targets,
                                                                          valid_token_count,
                                                                          BT,
                                                                          V,
                                                                          P,
                                                                          n_chunks,
                                                                          CROSS_ENTROPY_MAX_FUSED_SIZE,
                                                                          softcap);
    CUDA_CHECK(cudaGetLastError());

    logsumexp_reduce_kernel<<<BT, block_size, 0, stream>>>(logsumexp, chunk_logsumexp, BT, n_chunks);
    CUDA_CHECK(cudaGetLastError());

    const int threads = 256;
    const int blocks = (BT + threads - 1) / threads;
    finalize_loss_kernel<<<blocks, threads, 0, stream>>>(losses, logsumexp, targets, BT);
    CUDA_CHECK(cudaGetLastError());

    if (correct_count) {
        argmax_correct_kernel<<<BT, block_size, 0, stream>>>(logits, targets, correct_count, BT, V, P);
        CUDA_CHECK(cudaGetLastError());
    }
}

void chunked_cross_entropy_forward(nv_bfloat16* logits,
                                   float* losses,
                                   float* logsumexp,
                                   float* chunk_logsumexp,
                                   const int* targets,
                                   int* valid_token_count,
                                   int* correct_count,
                                   int BT,
                                   int V,
                                   int P,
                                   int n_chunks,
                                   float softcap,
                                   cudaStream_t stream) {
    const int block_size = 256;
    dim3 grid(BT, n_chunks);
    chunked_cross_entropy_forward_kernel<<<grid, block_size, 0, stream>>>(logits,
                                                                          losses,
                                                                          chunk_logsumexp,
                                                                          targets,
                                                                          valid_token_count,
                                                                          BT,
                                                                          V,
                                                                          P,
                                                                          n_chunks,
                                                                          CROSS_ENTROPY_MAX_FUSED_SIZE,
                                                                          softcap);
    CUDA_CHECK(cudaGetLastError());

    logsumexp_reduce_kernel<<<BT, block_size, 0, stream>>>(logsumexp, chunk_logsumexp, BT, n_chunks);
    CUDA_CHECK(cudaGetLastError());

    const int threads = 256;
    const int blocks = (BT + threads - 1) / threads;
    finalize_loss_kernel<<<blocks, threads, 0, stream>>>(losses, logsumexp, targets, BT);
    CUDA_CHECK(cudaGetLastError());

    if (correct_count) {
        argmax_correct_kernel<<<BT, block_size, 0, stream>>>(logits, targets, correct_count, BT, V, P);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <typename Type>
static void chunked_cross_entropy_backward_imp(Type* dlogits,
                                               const Type* logits,
                                               const float* logsumexp,
                                               const float* dloss,
                                               const int* targets,
                                               int BT,
                                               int V,
                                               int P,
                                               float softcap,
                                               cudaStream_t stream,
                                               const KdBackwardArgs* kd) {
    const int block_size = 256;
    const int n_blocks = (V + CROSS_ENTROPY_BACKWARD_CHUNK_SIZE - 1) / CROSS_ENTROPY_BACKWARD_CHUNK_SIZE;
    dim3 grid(BT, n_blocks);
    if (kd && kd->candidate_only) {
        validate_candidate_objective(kd->candidate_objective);
        if (!kd->ids || kd->K < 2 || kd->K > KD_MAX_TOPK_SMEM) {
            throw std::invalid_argument("candidate_only: invalid candidate buffer/slot count");
        }
        candidate_cross_entropy_backward_kernel<<<BT, block_size, 0, stream>>>(
            dlogits, logits, logsumexp, dloss, targets, BT, V, P, softcap, *kd);
    } else if (kd && kd->ids) {
        validate_kd_args(kd);
        kd_chunked_cross_entropy_backward_kernel<<<grid, block_size, 0, stream>>>(dlogits,
                                                                                  logits,
                                                                                  logsumexp,
                                                                                  dloss,
                                                                                  targets,
                                                                                  BT,
                                                                                  V,
                                                                                  P,
                                                                                  CROSS_ENTROPY_BACKWARD_CHUNK_SIZE,
                                                                                  softcap,
                                                                                  *kd);
    } else {
        chunked_cross_entropy_backward_kernel<<<grid, block_size, 0, stream>>>(dlogits,
                                                                               logits,
                                                                               logsumexp,
                                                                               dloss,
                                                                               targets,
                                                                               BT,
                                                                               V,
                                                                               P,
                                                                               CROSS_ENTROPY_BACKWARD_CHUNK_SIZE,
                                                                               softcap);
    }
    CUDA_CHECK(cudaGetLastError());
}

void chunked_cross_entropy_backward(float* dlogits,
                                    const float* logits,
                                    const float* logsumexp,
                                    const float* dloss,
                                    const int* targets,
                                    int BT,
                                    int V,
                                    int P,
                                    float softcap,
                                    cudaStream_t stream,
                                    const KdBackwardArgs* kd) {
    chunked_cross_entropy_backward_imp(dlogits, logits, logsumexp, dloss, targets, BT, V, P, softcap, stream, kd);
}

void chunked_cross_entropy_backward(nv_bfloat16* dlogits,
                                    const nv_bfloat16* logits,
                                    const float* logsumexp,
                                    const float* dloss,
                                    const int* targets,
                                    int BT,
                                    int V,
                                    int P,
                                    float softcap,
                                    cudaStream_t stream,
                                    const KdBackwardArgs* kd) {
    chunked_cross_entropy_backward_imp(dlogits, logits, logsumexp, dloss, targets, BT, V, P, softcap, stream, kd);
}

// ----------------------------------------------------------------------------
// Per-token log-probability extraction

/**
 * @brief Kernel: compute log P(target | context) for each token position.
 *
 * For each row idx in [0, BT):
 *   if target == -100: logprobs[idx] = 0  (masked)
 *   else: logprobs[idx] = logit[target] - logsumexp(logits[idx, :])
 *
 * Uses prepare_softmax_blockwide3 for a numerically stable logsumexp.
 * Only thread 0 writes the output (no race).
 *
 * @tparam floatX  Data type (float or nv_bfloat16).
 * @param logits   Logits tensor of shape (BT, P), read-only.
 * @param logprobs Output per-token log-probabilities, shape (BT,), FP32.
 * @param targets  Target token indices, shape (BT,); -100 = masked.
 * @param BT       Batch * sequence length.
 * @param V        Actual vocabulary size (logits dimension).
 * @param P        Padded vocabulary size (stride).
 */
template <class floatX>
__global__ void
extract_logprobs_kernel(const floatX* logits, float* logprobs, const int* targets, int BT, int V, int P) {
    int64_t idx = static_cast<int64_t>(blockIdx.x);
    if (idx >= static_cast<int64_t>(BT)) {
        return;
    }

    int ix = targets[idx];
    if (ix == -100) {
        if (threadIdx.x == 0) {
            logprobs[idx] = 0.0f;
        }
        return;
    }

    SoftmaxParams sp = prepare_softmax_blockwide3(idx, logits, V, P);
    float lse = sp.Offset + logf(1.0f / sp.Scale);

    if (threadIdx.x == 0) {
        logprobs[idx] = (float)logits[idx * static_cast<int64_t>(P) + ix] - lse;
    }
}

void extract_logprobs(const float* logits,
                      float* logprobs,
                      const int* targets,
                      int BT,
                      int V,
                      int P,
                      cudaStream_t stream) {
    const int block_size = 256;
    extract_logprobs_kernel<<<BT, block_size, 0, stream>>>(logits, logprobs, targets, BT, V, P);
    CUDA_CHECK(cudaGetLastError());
}

void extract_logprobs(const nv_bfloat16* logits,
                      float* logprobs,
                      const int* targets,
                      int BT,
                      int V,
                      int P,
                      cudaStream_t stream) {
    const int block_size = 256;
    extract_logprobs_kernel<<<BT, block_size, 0, stream>>>(logits, logprobs, targets, BT, V, P);
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Per-token top-1 (argmax) extraction for scoring passes

template <class floatX>
__global__ void extract_argmax_kernel(const floatX* logits, int* argmax, const int* targets, int BT, int V, int P) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x);
    if (idx >= static_cast<int64_t>(BT)) {
        return;
    }
    if (targets != nullptr && targets[idx] == -100) {
        if (threadIdx.x == 0) {
            argmax[idx] = -1;
        }
        return;
    }
    const floatX* row = logits + idx * static_cast<int64_t>(P);
    float best = -INFINITY;
    int best_i = INT_MAX;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = static_cast<float>(row[i]);
        if (v > best || (v == best && i < best_i)) {
            best = v;
            best_i = i;
        }
    }
    // Ties resolve to the lowest index, so the result does not depend on the reduction order.
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best || (ov == best && oi < best_i)) {
            best = ov;
            best_i = oi;
        }
    }
    __shared__ float s_best[32];
    __shared__ int s_idx[32];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (lane == 0) {
        s_best[warp] = best;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        const int warps = static_cast<int>(blockDim.x / 32);
        best = lane < warps ? s_best[lane] : -INFINITY;
        best_i = lane < warps ? s_idx[lane] : INT_MAX;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best || (ov == best && oi < best_i)) {
                best = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            argmax[idx] = best_i == INT_MAX ? -1 : best_i;
        }
    }
}

void extract_argmax(const float* logits, int* argmax, const int* targets, int BT, int V, int P,
                    cudaStream_t stream) {
    extract_argmax_kernel<<<BT, 256, 0, stream>>>(logits, argmax, targets, BT, V, P);
    CUDA_CHECK(cudaGetLastError());
}

void extract_argmax(const nv_bfloat16* logits, int* argmax, const int* targets, int BT, int V, int P,
                    cudaStream_t stream) {
    extract_argmax_kernel<<<BT, 256, 0, stream>>>(logits, argmax, targets, BT, V, P);
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Native GRPO custom dloss generation

enum GrpoMetricOffset {
    GRPO_METRIC_POLICY_LOSS = 0,
    GRPO_METRIC_MISMATCH_KL = 1,
    GRPO_METRIC_MASKED_MISMATCH_KL = 2,
    GRPO_METRIC_UNMASKED_MISMATCH_KL = 3,
    GRPO_METRIC_IS_MASKED = 4,
    GRPO_METRIC_IS_MASKED_LOW = 5,
    GRPO_METRIC_IS_MASKED_HIGH = 6,
    GRPO_METRIC_TEACHER_KL = 7,
    GRPO_METRIC_SAMPLE_COUNT = 8,
    GRPO_METRIC_KEEP_TOKENS = 9,
    GRPO_METRIC_TOTAL_TOKENS = 10,
    GRPO_METRIC_COUNT = 11,
};

__global__ void grpo_custom_dloss_kernel(float* custom_dloss,
                                         float* metrics,
                                         float* sample_metrics,
                                         const float* losses,
                                         const float* inference_logprobs,
                                         const float* advantages,
                                         const std::uint8_t* loss_mask,
                                         const float* teacher_logprobs,
                                         const std::int32_t* sample_starts,
                                         const std::int32_t* sample_ends,
                                         int sample_count,
                                         int BT,
                                         float inv_loss_scale,
                                         float ipo_mask_low,
                                         float ipo_mask_high,
                                         float adv_tau,
                                         float teacher_tau,
                                         float kl_tau,
                                         float ratio_clip,
                                         long window_start) {
    // Chunked-sequence GRPO: `losses`/`custom_dloss` are CHUNK-local buffers
    // covering global slots [window_start, window_start + BT); the per-token
    // arrays (inference_logprobs/advantages/loss_mask) and sample ranges are
    // GLOBAL over the full packed sequence. window_start == 0 with BT = full
    // sequence reproduces the unchunked behavior exactly.
    __shared__ float reductions[GRPO_METRIC_COUNT][256];

    const int sample_idx = static_cast<int>(blockIdx.x);
    if (sample_idx >= sample_count) {
        return;
    }

    const int start = sample_starts[sample_idx];
    const int end = sample_ends[sample_idx];
    const long window_end = window_start + static_cast<long>(BT);
    if (start < 0 || start >= end) {
        return;
    }
    // Intersect this sample with the chunk window; empty slices exit early.
    const long lo = start > window_start ? start : window_start;
    const long hi = static_cast<long>(end) < window_end ? static_cast<long>(end) : window_end;
    if (lo >= hi) {
        return;
    }

    float policy_sum = 0.0f;
    float mismatch_sum = 0.0f;
    float masked_mismatch_sum = 0.0f;
    float unmasked_mismatch_sum = 0.0f;
    float is_masked_sum = 0.0f;
    float is_masked_low_sum = 0.0f;
    float is_masked_high_sum = 0.0f;
    float teacher_kl_sum = 0.0f;
    float keep_count = 0.0f;
    float total_count = 0.0f;
    float masked_count = 0.0f;
    float unmasked_count = 0.0f;

    for (long out_idx = lo + static_cast<long>(threadIdx.x); out_idx < hi; out_idx += static_cast<long>(blockDim.x)) {
        const long local_idx = out_idx - window_start;  // chunk-local slot
        if (out_idx + 1 >= end) {
            custom_dloss[local_idx] = 0.0f;
            continue;
        }

        const long logical_idx = out_idx + 1;
        if (loss_mask[logical_idx] == 0) {
            custom_dloss[local_idx] = 0.0f;
            continue;
        }

        const float trainer_logprob = -losses[local_idx];
        const float inference_logprob = inference_logprobs[logical_idx];
        const float log_importance_ratio = trainer_logprob - inference_logprob;
        const float importance_ratio = expf(log_importance_ratio);
        const float probs_diff = expf(trainer_logprob) - expf(inference_logprob);
        const bool is_masked = (probs_diff > ipo_mask_high) || (probs_diff < -ipo_mask_low);
        const bool is_masked_low = probs_diff < -ipo_mask_low;
        const bool is_masked_high = probs_diff > ipo_mask_high;
        const bool keep = !is_masked;

        float dloss = -2.0f * kl_tau * log_importance_ratio;
        float scaled_advantage = adv_tau * advantages[logical_idx];
        if (teacher_logprobs) {
            const float teacher_kl = teacher_logprobs[logical_idx] - trainer_logprob;
            scaled_advantage += teacher_tau * teacher_kl;
            teacher_kl_sum += teacher_kl;
        }
        if (keep) {
            // Gradient uses the CAPPED ratio (GRPOLossConfig.ratio_clip);
            // mismatch metrics below keep the uncapped value so staleness
            // monitoring sees real drift.
            const float capped_ratio = fminf(importance_ratio, ratio_clip);
            dloss += scaled_advantage * capped_ratio;
            policy_sum -= scaled_advantage * capped_ratio;
            keep_count += 1.0f;
            unmasked_mismatch_sum += importance_ratio - log_importance_ratio - 1.0f;
            unmasked_count += 1.0f;
        }
        const float mismatch_kl = importance_ratio - log_importance_ratio - 1.0f;
        const float kl_loss = kl_tau * log_importance_ratio * log_importance_ratio;
        policy_sum += kl_loss;
        mismatch_sum += mismatch_kl;
        masked_mismatch_sum += is_masked ? mismatch_kl : 0.0f;
        masked_count += is_masked ? 1.0f : 0.0f;
        is_masked_sum += is_masked ? 1.0f : 0.0f;
        is_masked_low_sum += is_masked_low ? 1.0f : 0.0f;
        is_masked_high_sum += is_masked_high ? 1.0f : 0.0f;
        total_count += 1.0f;
        custom_dloss[local_idx] = dloss * inv_loss_scale;
    }

    reductions[GRPO_METRIC_POLICY_LOSS][threadIdx.x] = policy_sum;
    reductions[GRPO_METRIC_MISMATCH_KL][threadIdx.x] = mismatch_sum;
    reductions[GRPO_METRIC_MASKED_MISMATCH_KL][threadIdx.x] = masked_mismatch_sum;
    reductions[GRPO_METRIC_UNMASKED_MISMATCH_KL][threadIdx.x] = unmasked_mismatch_sum;
    reductions[GRPO_METRIC_IS_MASKED][threadIdx.x] = is_masked_sum;
    reductions[GRPO_METRIC_IS_MASKED_LOW][threadIdx.x] = is_masked_low_sum;
    reductions[GRPO_METRIC_IS_MASKED_HIGH][threadIdx.x] = is_masked_high_sum;
    reductions[GRPO_METRIC_TEACHER_KL][threadIdx.x] = teacher_kl_sum;
    reductions[GRPO_METRIC_SAMPLE_COUNT][threadIdx.x] = 0.0f;  // counted below, once per sample
    reductions[GRPO_METRIC_KEEP_TOKENS][threadIdx.x] = keep_count;
    reductions[GRPO_METRIC_TOTAL_TOKENS][threadIdx.x] = total_count;
    __syncthreads();

    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            for (int metric_idx = 0; metric_idx < GRPO_METRIC_COUNT; ++metric_idx) {
                reductions[metric_idx][threadIdx.x] += reductions[metric_idx][threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x != 0) {
        return;
    }
    // The reported metrics are per-sample means over ALL of a sample's loss tokens, and a
    // chunked sample reaches this kernel one window at a time. Carry the window sums per
    // sample (the caller zeroes sample_metrics once per micro-batch) and fold them into the
    // step metrics only from the window that holds the sample's first token: the chunked
    // path walks the windows in reverse, so that window is the last one to see the sample;
    // unchunked it is the only one. Dividing each window's sums by that window's own token
    // count instead reported a sum of per-chunk means, over a sample count that skipped
    // every sample whose first chunk is all prompt.
    float* sample_sums = sample_metrics + static_cast<long>(sample_idx) * GRPO_METRIC_COUNT;
    for (int metric_idx = 0; metric_idx < GRPO_METRIC_COUNT; ++metric_idx) {
        sample_sums[metric_idx] += reductions[metric_idx][0];
    }
    if (static_cast<long>(start) >= window_start && sample_sums[GRPO_METRIC_TOTAL_TOKENS] > 0.0f) {
        const float sample_total = sample_sums[GRPO_METRIC_TOTAL_TOKENS];
        const float sample_masked = sample_sums[GRPO_METRIC_MASKED_MISMATCH_KL];
        const float sample_unmasked = sample_sums[GRPO_METRIC_UNMASKED_MISMATCH_KL];
        const float masked_denom = fmaxf(sample_sums[GRPO_METRIC_IS_MASKED], 1.0f);
        const float unmasked_denom = fmaxf(sample_sums[GRPO_METRIC_KEEP_TOKENS], 1.0f);
        atomicAdd(metrics + GRPO_METRIC_POLICY_LOSS, sample_sums[GRPO_METRIC_POLICY_LOSS] / sample_total);
        atomicAdd(metrics + GRPO_METRIC_MISMATCH_KL, sample_sums[GRPO_METRIC_MISMATCH_KL] / sample_total);
        atomicAdd(metrics + GRPO_METRIC_MASKED_MISMATCH_KL, sample_masked / masked_denom);
        atomicAdd(metrics + GRPO_METRIC_UNMASKED_MISMATCH_KL, sample_unmasked / unmasked_denom);
        atomicAdd(metrics + GRPO_METRIC_IS_MASKED, sample_sums[GRPO_METRIC_IS_MASKED] / sample_total);
        atomicAdd(metrics + GRPO_METRIC_IS_MASKED_LOW, sample_sums[GRPO_METRIC_IS_MASKED_LOW] / sample_total);
        atomicAdd(metrics + GRPO_METRIC_IS_MASKED_HIGH, sample_sums[GRPO_METRIC_IS_MASKED_HIGH] / sample_total);
        if (teacher_logprobs) {
            atomicAdd(metrics + GRPO_METRIC_TEACHER_KL, sample_sums[GRPO_METRIC_TEACHER_KL] / sample_total);
        }
        atomicAdd(metrics + GRPO_METRIC_SAMPLE_COUNT, 1.0f);
        atomicAdd(metrics + GRPO_METRIC_KEEP_TOKENS, sample_sums[GRPO_METRIC_KEEP_TOKENS]);
        atomicAdd(metrics + GRPO_METRIC_TOTAL_TOKENS, sample_total);
    }
}

void compute_grpo_custom_dloss(float* custom_dloss,
                               float* metrics,
                               float* sample_metrics,
                               const float* losses,
                               const float* inference_logprobs,
                               const float* advantages,
                               const std::uint8_t* loss_mask,
                               const float* teacher_logprobs,
                               const std::int32_t* sample_starts,
                               const std::int32_t* sample_ends,
                               int sample_count,
                               int BT,
                               float loss_scale,
                               float ipo_mask_low,
                               float ipo_mask_high,
                               float adv_tau,
                               float teacher_tau,
                               float kl_tau,
                               float ratio_clip,
                               long window_start,
                               cudaStream_t stream) {
    if (sample_count <= 0 || BT <= 0) {
        return;
    }
    CUDA_CHECK(cudaMemsetAsync(custom_dloss, 0, static_cast<std::size_t>(BT) * sizeof(float), stream));
    const float inv_loss_scale = (loss_scale == 0.0f) ? 1.0f : (1.0f / loss_scale);
    grpo_custom_dloss_kernel<<<sample_count, 256, 0, stream>>>(custom_dloss,
                                                               metrics,
                                                               sample_metrics,
                                                               losses,
                                                               inference_logprobs,
                                                               advantages,
                                                               loss_mask,
                                                               teacher_logprobs,
                                                               sample_starts,
                                                               sample_ends,
                                                               sample_count,
                                                               BT,
                                                               inv_loss_scale,
                                                               ipo_mask_low,
                                                               ipo_mask_high,
                                                               adv_tau,
                                                               teacher_tau,
                                                               kl_tau,
                                                               ratio_clip,
                                                               window_start);
    CUDA_CHECK(cudaGetLastError());
}

// --- DPO custom dloss -------------------------------------------------------
// Reduce one sample's response-token log-prob sums (policy and reference) plus
// the response-token count. All 256 block threads must call this in lock-step;
// it is invoked twice per block (chosen then rejected) and reuses the same
// shared buffers, so a trailing __syncthreads() guards the next invocation.
__device__ void dpo_reduce_sample(const float* losses,
                                  const float* ref_logprobs,
                                  const std::uint8_t* loss_mask,
                                  int start,
                                  int end,
                                  double& s_pol,
                                  double& s_ref,
                                  int& len) {
    __shared__ double sh_pol[256];
    __shared__ double sh_ref[256];
    __shared__ int sh_len[256];

    double lp = 0.0;
    double lr = 0.0;
    int n = 0;
    for (int t = start + 1 + static_cast<int>(threadIdx.x); t < end; t += static_cast<int>(blockDim.x)) {
        if (loss_mask[t] == 0) {
            continue;
        }
        const int out_idx = t - 1;  // shifted layout: trainer_logprob = -losses[out_idx]
        lp += -static_cast<double>(losses[out_idx]);
        lr += static_cast<double>(ref_logprobs[out_idx]);
        n += 1;
    }

    sh_pol[threadIdx.x] = lp;
    sh_ref[threadIdx.x] = lr;
    sh_len[threadIdx.x] = n;
    __syncthreads();

    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            sh_pol[threadIdx.x] += sh_pol[threadIdx.x + stride];
            sh_ref[threadIdx.x] += sh_ref[threadIdx.x + stride];
            sh_len[threadIdx.x] += sh_len[threadIdx.x + stride];
        }
        __syncthreads();
    }

    s_pol = sh_pol[0];
    s_ref = sh_ref[0];
    len = sh_len[0];
    __syncthreads();  // all threads finished reading before the next call rewrites shared
}

__global__ void dpo_custom_dloss_kernel(float* custom_dloss,
                                        float* metrics,
                                        const float* losses,
                                        const float* ref_logprobs,
                                        const std::uint8_t* loss_mask,
                                        const std::int32_t* sample_starts,
                                        const std::int32_t* sample_ends,
                                        const std::int32_t* pair_chosen,
                                        const std::int32_t* pair_rejected,
                                        int pair_count,
                                        int BT,
                                        float inv_loss_scale,
                                        float beta,
                                        int length_norm) {
    const int pair = static_cast<int>(blockIdx.x);
    if (pair >= pair_count) {
        return;
    }
    const int ci = pair_chosen[pair];
    const int ri = pair_rejected[pair];
    const int c_start = sample_starts[ci];
    const int c_end = sample_ends[ci];
    const int r_start = sample_starts[ri];
    const int r_end = sample_ends[ri];
    if (c_start < 0 || c_end > BT || c_start >= c_end || r_start < 0 || r_end > BT || r_start >= r_end) {
        return;
    }

    double sc_pol, sc_ref, sr_pol, sr_ref;
    int len_c, len_r;
    dpo_reduce_sample(losses, ref_logprobs, loss_mask, c_start, c_end, sc_pol, sc_ref, len_c);
    dpo_reduce_sample(losses, ref_logprobs, loss_mask, r_start, r_end, sr_pol, sr_ref, len_r);

    const double wc = (length_norm && len_c > 0) ? 1.0 / static_cast<double>(len_c) : 1.0;
    const double wr = (length_norm && len_r > 0) ? 1.0 / static_cast<double>(len_r) : 1.0;
    const double margin = static_cast<double>(beta) * ((sc_pol - sc_ref) * wc - (sr_pol - sr_ref) * wr);
    // g = beta * sigmoid(-margin); custom_dloss = -dL/dlogp_theta = +g*w (chosen) / -g*w (rejected).
    const double g = static_cast<double>(beta) * (1.0 / (1.0 + exp(margin)));

    for (int t = c_start + 1 + static_cast<int>(threadIdx.x); t < c_end; t += static_cast<int>(blockDim.x)) {
        if (loss_mask[t] != 0) {
            custom_dloss[t - 1] = static_cast<float>((g * wc) * static_cast<double>(inv_loss_scale));
        }
    }
    for (int t = r_start + 1 + static_cast<int>(threadIdx.x); t < r_end; t += static_cast<int>(blockDim.x)) {
        if (loss_mask[t] != 0) {
            custom_dloss[t - 1] = static_cast<float>((-g * wr) * static_cast<double>(inv_loss_scale));
        }
    }

    if (threadIdx.x == 0) {
        const double loss = -log(1.0 / (1.0 + exp(-margin)));  // -log sigmoid(margin)
        atomicAdd(metrics + 0, static_cast<float>(loss));
        atomicAdd(metrics + 1, margin > 0.0 ? 1.0f : 0.0f);
        atomicAdd(metrics + 2, static_cast<float>(margin));
        atomicAdd(metrics + 3, 1.0f);
    }
}

void compute_dpo_custom_dloss(float* custom_dloss,
                              float* metrics,
                              const float* losses,
                              const float* ref_logprobs,
                              const std::uint8_t* loss_mask,
                              const std::int32_t* sample_starts,
                              const std::int32_t* sample_ends,
                              const std::int32_t* pair_chosen,
                              const std::int32_t* pair_rejected,
                              int pair_count,
                              int BT,
                              float loss_scale,
                              float beta,
                              int length_norm,
                              cudaStream_t stream) {
    if (BT <= 0) {
        return;
    }
    // Zero the full dloss buffer so backward never consumes stale values for the
    // prompt / padding / final-no-next-token slots the kernel does not write.
    // metrics is NOT reset here: the kernel atomicAdds across micro-steps and the
    // caller resets it once per optimizer step (step_dpo_native, micro_step 0).
    CUDA_CHECK(cudaMemsetAsync(custom_dloss, 0, static_cast<std::size_t>(BT) * sizeof(float), stream));
    if (pair_count <= 0) {
        return;
    }
    const float inv_loss_scale = (loss_scale == 0.0f) ? 1.0f : (1.0f / loss_scale);
    dpo_custom_dloss_kernel<<<pair_count, 256, 0, stream>>>(custom_dloss,
                                                            metrics,
                                                            losses,
                                                            ref_logprobs,
                                                            loss_mask,
                                                            sample_starts,
                                                            sample_ends,
                                                            pair_chosen,
                                                            pair_rejected,
                                                            pair_count,
                                                            BT,
                                                            inv_loss_scale,
                                                            beta,
                                                            length_norm);
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Per-token temperature scaling (in-place): logits[idx, :] *= inv_temperature[idx]

template <class floatX>
__global__ void scale_logits_rows_kernel(floatX* logits, const float* inv_temperature, int BT, int V, int P) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (row >= BT || col >= V) {
        return;
    }
    const float inv_t = inv_temperature[row];
    const int64_t idx = static_cast<int64_t>(row) * static_cast<int64_t>(P) + col;
    float v = static_cast<float>(logits[idx]);
    v *= inv_t;
    logits[idx] = static_cast<floatX>(v);
}

void scale_logits_rows(float* logits, const float* inv_temperature, int BT, int V, int P, cudaStream_t stream) {
    if (!inv_temperature) return;
    const int block_size = 256;
    dim3 grid(BT, (V + block_size - 1) / block_size);
    scale_logits_rows_kernel<<<grid, block_size, 0, stream>>>(logits, inv_temperature, BT, V, P);
    CUDA_CHECK(cudaGetLastError());
}

void scale_logits_rows(nv_bfloat16* logits, const float* inv_temperature, int BT, int V, int P, cudaStream_t stream) {
    if (!inv_temperature) return;
    const int block_size = 256;
    dim3 grid(BT, (V + block_size - 1) / block_size);
    scale_logits_rows_kernel<<<grid, block_size, 0, stream>>>(logits, inv_temperature, BT, V, P);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Logit softcapping: y = softcap * tanh(x / softcap)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void softcap_logits_kernel(T* data, float inv_softcap, float softcap, long n) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = static_cast<float>(data[idx]);
        float y = softcap * tanhf(x * inv_softcap);
        data[idx] = static_cast<T>(y);
    }
}

void launch_softcap_logits_bf16(nv_bfloat16* data, float softcap, long n, cudaStream_t stream) {
    const int block_size = 256;
    int grid = static_cast<int>((n + block_size - 1) / block_size);
    softcap_logits_kernel<<<grid, block_size, 0, stream>>>(data, 1.0f / softcap, softcap, n);
    CUDA_CHECK(cudaGetLastError());
}

void launch_softcap_logits_fp32(float* data, float softcap, long n, cudaStream_t stream) {
    const int block_size = 256;
    int grid = static_cast<int>((n + block_size - 1) / block_size);
    softcap_logits_kernel<<<grid, block_size, 0, stream>>>(data, 1.0f / softcap, softcap, n);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Logit softcapping backward: d_raw = d_capped * (1 - (capped / softcap)^2)
//
// Forward was: capped = softcap * tanh(raw / softcap).
// Derivative: d(capped)/d(raw) = 1 - tanh^2(raw/softcap) = 1 - (capped/softcap)^2.
// We multiply the incoming gradient (stored in `d_logits`) by that factor,
// using the saved capped logits. Operates in-place on `d_logits`.
// ---------------------------------------------------------------------------
template <typename TDLogits, typename TCap>
__global__ void softcap_logits_backward_kernel(TDLogits* d_logits, const TCap* capped, float inv_softcap, long n) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float y = static_cast<float>(capped[idx]) * inv_softcap;  // tanh(raw/cap)
        float scale = 1.0f - y * y;                               // sech^2(raw/cap)
        float d = static_cast<float>(d_logits[idx]) * scale;
        d_logits[idx] = static_cast<TDLogits>(d);
    }
}

void launch_softcap_logits_backward_bf16(nv_bfloat16* d_logits,
                                         const nv_bfloat16* capped,
                                         float softcap,
                                         long n,
                                         cudaStream_t stream) {
    const int block_size = 256;
    int grid = static_cast<int>((n + block_size - 1) / block_size);
    softcap_logits_backward_kernel<<<grid, block_size, 0, stream>>>(d_logits, capped, 1.0f / softcap, n);
    CUDA_CHECK(cudaGetLastError());
}

void launch_softcap_logits_backward_fp32(float* d_logits,
                                         const float* capped,
                                         float softcap,
                                         long n,
                                         cudaStream_t stream) {
    const int block_size = 256;
    int grid = static_cast<int>((n + block_size - 1) / block_size);
    softcap_logits_backward_kernel<<<grid, block_size, 0, stream>>>(d_logits, capped, 1.0f / softcap, n);
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Knowledge-distillation helper launchers

void kd_normalize_teacher_topk(float* q_out,
                               const float* teacher_logprobs,
                               const int* ids,
                               const int* targets,
                               int BT,
                               int K,
                               int V,
                               float inv_tau,
                               cudaStream_t stream) {
    const int block_size = 128;
    kd_normalize_teacher_topk_kernel<<<BT, block_size, 0, stream>>>(q_out,
                                                                    teacher_logprobs,
                                                                    ids,
                                                                    targets,
                                                                    BT,
                                                                    K,
                                                                    V,
                                                                    inv_tau);
    CUDA_CHECK(cudaGetLastError());
}

template <typename Type>
static void kd_row_logsumexp_imp(float* lse_out,
                                 float* chunk_scratch,
                                 const Type* logits,
                                 int BT,
                                 int V,
                                 int P,
                                 int n_chunks,
                                 float inv_tau,
                                 float softcap,
                                 cudaStream_t stream) {
    const int block_size = 256;
    dim3 grid(BT, n_chunks);
    kd_row_chunk_logsumexp_kernel<<<grid, block_size, 0, stream>>>(chunk_scratch,
                                                                   logits,
                                                                   BT,
                                                                   V,
                                                                   P,
                                                                   n_chunks,
                                                                   (V + n_chunks - 1) / n_chunks,
                                                                   inv_tau,
                                                                   softcap);
    CUDA_CHECK(cudaGetLastError());
    logsumexp_reduce_kernel<<<BT, block_size, 0, stream>>>(lse_out, chunk_scratch, BT, n_chunks);
    CUDA_CHECK(cudaGetLastError());
}

void kd_row_logsumexp(float* lse_out,
                      float* chunk_scratch,
                      const float* logits,
                      int BT,
                      int V,
                      int P,
                      int n_chunks,
                      float inv_tau,
                      float softcap,
                      cudaStream_t stream) {
    kd_row_logsumexp_imp(lse_out, chunk_scratch, logits, BT, V, P, n_chunks, inv_tau, softcap, stream);
}

void kd_row_logsumexp(float* lse_out,
                      float* chunk_scratch,
                      const nv_bfloat16* logits,
                      int BT,
                      int V,
                      int P,
                      int n_chunks,
                      float inv_tau,
                      float softcap,
                      cudaStream_t stream) {
    kd_row_logsumexp_imp(lse_out, chunk_scratch, logits, BT, V, P, n_chunks, inv_tau, softcap, stream);
}
