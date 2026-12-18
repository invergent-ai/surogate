#pragma once
#include "family/vision_tower.h"
#include "family/pixtral_vision_ops.h"

namespace sinfer::family {
// Mistral's Pixtral tower as NemoChonk-Nano ships it (vLLM model_executor/models/pixtral.py VisionTransformer,
// PatchMerger, VisionLanguageAdapter, configured by mistral_large5's MistralLarge5ForConditionalGeneration): a patch
// conv without bias, RMSNorm (1e-5), blocks of RMSNorm -> attention with interleaved 2D RoPE (rows on the first half of
// the pairs, columns on the second, frequencies alternating between the two) -> SwiGLU, then RMSNorm, a 2 x 2 patch
// merger and a GELU-tanh adapter into the decoder's width. The patches arrive in merge order (2 x 2 blocks in raster
// order; frontend/pixtral_vision.h); attention is bidirectional over one image, so the rows stay in that order
// throughout and pooling a block is a view of 4 consecutive columns (the converter reorders the merger's columns).
std::size_t pixtral_vision_workspace_bytes(const VisionGeometry& geometry, std::size_t tokens);
bool encode_pixtral_vision_step(const VisionGeometry& geometry, const VisionWeights& weights,
                                const VisionItemView& item, Tensor& output, WorkspaceArena& workspace,
                                cudaStream_t stream, const VisionContext::Probe& probe,
                                VisionEncodeState& state);

} // namespace sinfer::family
