#pragma once

// Pixtral image preprocessing for the Mistral (tekken v15) frontend: an image vLLM has decoded -> the [IMG] token grid
// and the vision tower's input, bit-identical to what vLLM (mistral_common 2.0.0rc1, opencv-python-headless 5.1.0,
// aarch64) hands the model.
//
// Reference, in mistral_common/tokens/tokenizers/image.py (ImageConfig(image_patch_size=14, max_image_size=1540,
// spatial_merge_size=2) of tekken.json):
//   ImageEncoder._image_to_num_tokens   the token grid from the image size: scaled down to fit 1540 x 1540 (Python
//                                       round, half to even, at least 1 px), then ceil(side / 28) per axis.
//   transform_image                     cv2.resize(np.float32 RGB, (wt * 28, ht * 28), interpolation=INTER_AREA), then
//                                       normalize: np.divide(x, float32(255)), -= mean (float32), /= std (float32).
// vLLM's MistralCommonImageProcessor feeds that encoder the PIL image its chat parser loaded (ImageMediaIO:
// exif_transpose, transparency composited on white, RGB): inkling::decode_image(..., DecodePath::Served).
//
// cv::resize(INTER_AREA) on float32 3-channel images is ported from OpenCV 5.1.0 imgproc/src/resize.cpp with the
// arithmetic its aarch64 build performs: GCC contracts a*b+c into one FMA there (and v_muladd is vfmaq), so the ports
// below fuse exactly where that build does, which was settled against the venv's cv2 (see pixtral_vision.cpp).
//
// The payload handed to the engine (PreparedMediaPayload) is one row per 14 x 14 patch in MERGE order -- 2 x 2 blocks
// of patches in raster order of blocks, inside a block (dy, dx) = (0,0), (0,1), (1,0), (1,1) -- each row 588 bf16 values
// in (channel, py, px) order, the value the bf16 RNE of mistral_common's float32.
// Test: sinfer_mistral_vision_test over csrc/src/testing/serve/mistral/vision_*.json (generated from vLLM).

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace sinfer::family::frontend_internal::pixtral {

inline constexpr int kPatchSize       = 14;    // image_patch_size
inline constexpr int kMergeSize       = 2;     // spatial_merge_size
inline constexpr int kTokenPixels     = kPatchSize * kMergeSize;  // 28: one [IMG] token per 28 x 28 pixels
inline constexpr int kMaxImageSize    = 1540;  // max_image_size
inline constexpr int kPatchFeatures   = kPatchSize * kPatchSize * 3;  // 588: (channel, py, px)
inline constexpr int kPatchesPerToken = kMergeSize * kMergeSize;

struct TokenGrid {
    int width_tokens  = 0;
    int height_tokens = 0;
    [[nodiscard]] std::uint64_t tokens() const noexcept {
        return static_cast<std::uint64_t>(width_tokens) * static_cast<std::uint64_t>(height_tokens);
    }
    [[nodiscard]] std::uint64_t patches() const noexcept { return tokens() * kPatchesPerToken; }
    friend bool operator==(const TokenGrid&, const TokenGrid&) = default;
};

/// ImageEncoder._image_to_num_tokens for an image of `width` x `height` pixels (both > 0).
[[nodiscard]] TokenGrid image_to_num_tokens(int width, int height);

/// cv2.resize(src.astype(np.float32), (dst_width, dst_height), interpolation=cv2.INTER_AREA) for an HWC uint8 RGB image:
/// HWC float32, bit-identical to OpenCV 5.1.0's aarch64 build.
[[nodiscard]] std::vector<float> resize_area(std::span<const std::uint8_t> rgb, int width, int height, int dst_width,
                                             int dst_height);

/// The payload rows of one HWC uint8 RGB image: [grid.patches(), 588] bf16 in merge order (see above), the image resized
/// to the grid and normalised. `out` must hold exactly grid.patches() * 588 values; `grid` must be
/// image_to_num_tokens(width, height).
void write_patches_merge(std::span<const std::uint8_t> rgb, int width, int height, TokenGrid grid,
                         std::span<std::uint16_t> out);

/// The normalised float32 value of a resized `value` in `channel` (normalize), before the bf16 rounding. Tests only.
[[nodiscard]] float normalized(float value, int channel) noexcept;

} // namespace sinfer::family::frontend_internal::pixtral
