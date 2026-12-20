#pragma once
#include "family/vision_tower.h"

namespace sinfer::family {
// The patch blocks a Muse item averages after the tower: `video_pool` for a video item of a 1.5 tower, else 1.
[[nodiscard]] inline std::int32_t muse_video_pool(const VisionGeometry& geometry, PromptModality modality) {
    return modality == PromptModality::Video && geometry.video_pool > 1 ? geometry.video_pool : 1;
}
std::size_t muse_vision_workspace_bytes(const VisionGeometry& geometry, std::size_t tokens, std::int32_t pool = 1);
bool encode_muse_vision_step(const VisionGeometry& geometry, const VisionWeights& weights,
                             const VisionItemView& item, Tensor& output, WorkspaceArena& workspace,
                             cudaStream_t stream, const VisionContext::Probe& probe,
                             VisionEncodeState& state);
// Muse stores rotary cos/sin tables in BF16 before applying them in FP32.
void muse_vision_rope(const Tensor& positions, float theta, Tensor& q, Tensor& k,
                      cudaStream_t stream);
// Input columns group each 2x2 neighborhood; output features keep channels outermost.
void muse_pixel_shuffle(const Tensor& input, Tensor& output, cudaStream_t stream);
// output[:, j] = mean of input[:, j * group .. j * group + group - 1], summed in FP32 and rounded once
// (Muse-Glimmer 1.5's video pooling, `.float().mean().to(bf16)`).
void muse_mean_columns(const Tensor& input, std::int32_t group, Tensor& output, cudaStream_t stream);
} // namespace sinfer::family
