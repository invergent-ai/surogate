#include "family/impl/frontend/pixtral_vision.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

// Every product-plus-sum below is written as std::fma where OpenCV's aarch64 build fuses it and as a separate product
// and sum where it does not, so the result does not depend on how this file is compiled (-ffp-contract). Which ones
// fuse was measured, not assumed: each of the choices below flipped on its own breaks bit-exactness against the venv's
// cv2 on random images (204 resizes covering every path, 1-pixel-wide images and 2000:1 aspect ratios included):
//   area (decimation):  the row pass  buf += S * alpha       fused (the scalar code, contracted by GCC)
//                       the row sum   sum += beta * buf      fused (v_add(sum, v_mul(beta, buf)) and its scalar tail)
//                       a new row     sum  = beta * buf      a product
//   linear (any axis upscaled):
//                       the weights   fx = (dx + 1) - (sx + 1) * inv_scale    fused, in double
//                       horizontal    S[sx] * a0 + S[sx + 3] * a1             fma(S[sx], a0, S[sx + 3] * a1)
//                       vertical      S0 * b0 + S1 * b1                       fma(S0, b0, S1 * b1) (v_muladd)
//   area fast (integer factor): sums of integers, exact in any order, then sum * (1 / area).
// Values that are not fused but could be contracted by a compiler go through `opaque` (a store the compiler must not
// look through), so no flag of this file's build can fuse them either.

namespace sinfer::family::frontend_internal::pixtral {
namespace {

constexpr int kChannels = 3;

// mistral_common DATASET_MEAN / DATASET_STD: Python floats, np.asarray(..., dtype=float32).
constexpr std::array<double, 3> kMean = {0.48145466, 0.4578275, 0.40821073};
constexpr std::array<double, 3> kStd  = {0.26862954, 0.26130258, 0.27577711};

double opaque(double value) noexcept {
    volatile double stored = value;
    return stored;
}

std::uint16_t bf16_bits(float value) noexcept {
    // torch's float32 -> bfloat16 conversion: round to nearest even (no NaN reaches here).
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

// Python's round() on a float: to nearest, ties to even.
double round_half_even(double value) noexcept {
    const double floor = std::floor(value);
    const double frac  = value - floor;
    if (frac > 0.5) { return floor + 1.0; }
    if (frac < 0.5) { return floor; }
    return std::fmod(floor, 2.0) == 0.0 ? floor : floor + 1.0;
}

// cvRound: lrint under the default rounding mode, i.e. to nearest, ties to even.
int cv_round(double value) noexcept { return static_cast<int>(round_half_even(value)); }
int cv_floor(double value) noexcept { return static_cast<int>(std::floor(value)); }
int cv_ceil(double value) noexcept { return static_cast<int>(std::ceil(value)); }

struct DecimateAlpha {
    int si      = 0;
    int di      = 0;
    float alpha = 0.f;
};

// computeResizeAreaTab: the source cells each destination pixel of one axis covers, and their weights.
std::vector<DecimateAlpha> area_tab(int ssize, int dsize, int cn, double scale) {
    std::vector<DecimateAlpha> tab;
    tab.reserve(static_cast<std::size_t>(ssize) * 2);
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1      = opaque(dx * scale);
        const double fsx2      = fsx1 + scale;
        const double cellWidth = std::min(scale, ssize - fsx1);
        int sx1 = cv_ceil(fsx1), sx2 = cv_floor(fsx2);
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        const auto emit = [&](int si, float alpha) { tab.push_back({si * cn, dx * cn, alpha}); };
        if (sx1 - fsx1 > 1e-3) { emit(sx1 - 1, static_cast<float>((sx1 - fsx1) / cellWidth)); }
        for (int sx = sx1; sx < sx2; ++sx) { emit(sx, static_cast<float>(1.0 / cellWidth)); }
        if (fsx2 - sx2 > 1e-3) {
            emit(sx2, static_cast<float>(std::min(std::min(fsx2 - sx2, 1.), cellWidth) / cellWidth));
        }
    }
    return tab;
}

// resizeAreaFast_ (float, 3 channels: ResizeAreaFastVec_SIMD_32f has no 3-channel kernel, so the generic loop). The
// destination is the source divided by whole factors, so every destination pixel's block lies inside the source.
void resize_area_fast(const std::uint8_t* src, int width, int height, float* dst, int dst_width, int dst_height,
                      int scale_x, int scale_y) {
    const int area    = scale_x * scale_y;
    const float scale = 1.f / static_cast<float>(area);
    const std::size_t src_step = static_cast<std::size_t>(width) * kChannels;
    std::vector<std::size_t> ofs(static_cast<std::size_t>(area));
    for (int sy = 0, k = 0; sy < scale_y; ++sy) {
        for (int sx = 0; sx < scale_x; ++sx) { ofs[static_cast<std::size_t>(k++)] = sy * src_step + sx * kChannels; }
    }
    if (static_cast<std::int64_t>(dst_width) * scale_x > width || static_cast<std::int64_t>(dst_height) * scale_y > height) {
        throw std::logic_error("area-fast resize past the source image");
    }
    const int row = dst_width * kChannels;
    for (int dy = 0; dy < dst_height; ++dy) {
        const std::uint8_t* s0 = src + static_cast<std::size_t>(dy) * scale_y * src_step;
        float* d               = dst + static_cast<std::size_t>(dy) * row;
        for (int dx = 0; dx < row; ++dx) {
            const std::uint8_t* s = s0 + static_cast<std::size_t>(scale_x) * (dx - dx % kChannels) + dx % kChannels;
            float sum = 0.f;  // integers below 2^24: exact whatever the order
            for (int k = 0; k < area; ++k) { sum += static_cast<float>(s[ofs[static_cast<std::size_t>(k)]]); }
            d[dx] = sum * scale;
        }
    }
}

// resizeArea_<float, float> (ResizeArea_Invoker): each source row's weighted cells summed into its destination row.
void resize_area_general(const std::uint8_t* src, int width, int height, float* dst, int dst_width, int dst_height,
                         double scale_x, double scale_y) {
    const std::vector<DecimateAlpha> xtab = area_tab(width, dst_width, kChannels, scale_x);
    const std::vector<DecimateAlpha> ytab = area_tab(height, dst_height, 1, scale_y);
    const int row = dst_width * kChannels;
    std::vector<float> buf(static_cast<std::size_t>(row)), sum(static_cast<std::size_t>(row), 0.f);
    // inter_area::muladd: NEON lanes while dx + 4 < row, then the scalar tail -- both fused, so one loop.
    int prev_dy = ytab.front().di;
    const auto store = [&](int dy) { std::copy(sum.begin(), sum.end(), dst + static_cast<std::size_t>(dy) * row); };
    for (const DecimateAlpha& y : ytab) {
        const float beta      = y.alpha;
        const std::uint8_t* s = src + static_cast<std::size_t>(y.si) * width * kChannels;
        std::fill(buf.begin(), buf.end(), 0.f);
        for (const DecimateAlpha& x : xtab) {
            float* b = buf.data() + x.di;
            const std::uint8_t* p = s + x.si;
            b[0] = std::fma(static_cast<float>(p[0]), x.alpha, b[0]);
            b[1] = std::fma(static_cast<float>(p[1]), x.alpha, b[1]);
            b[2] = std::fma(static_cast<float>(p[2]), x.alpha, b[2]);
        }
        if (y.di != prev_dy) {
            store(prev_dy);
            for (int dx = 0; dx < row; ++dx) { sum[dx] = beta * buf[dx]; }
            prev_dy = y.di;
        } else {
            for (int dx = 0; dx < row; ++dx) { sum[dx] = std::fma(beta, buf[dx], sum[dx]); }
        }
    }
    store(prev_dy);
}

// resizeGeneric_ with HResizeLinear / VResizeLinear and the INTER_AREA weights (area_mode in hal::resize): what
// INTER_AREA does once either axis is enlarged.
void resize_area_linear(const std::uint8_t* src, int width, int height, float* dst, int dst_width, int dst_height,
                        double inv_scale_x, double inv_scale_y, double scale_x, double scale_y) {
    const int row = dst_width * kChannels;
    int xmax      = dst_width;
    std::vector<int> xofs(static_cast<std::size_t>(row));
    std::vector<float> alpha(static_cast<std::size_t>(row) * 2);
    for (int dx = 0; dx < dst_width; ++dx) {
        int sx   = cv_floor(dx * scale_x);
        float fx = static_cast<float>(std::fma(-static_cast<double>(sx + 1), inv_scale_x, static_cast<double>(dx + 1)));
        fx       = fx <= 0 ? 0.f : fx - static_cast<float>(cv_floor(fx));
        if (sx + 1 >= width) {
            xmax = std::min(xmax, dx);
            if (sx >= width - 1) { fx = 0.f, sx = width - 1; }
        }
        for (int k = 0; k < kChannels; ++k) {
            const std::size_t i = static_cast<std::size_t>(dx) * kChannels + k;
            xofs[i]             = sx * kChannels + k;
            alpha[i * 2]        = 1.f - fx;
            alpha[i * 2 + 1]    = fx;
        }
    }
    xmax *= kChannels;
    // HResizeLinear: interpolated up to xmax (NEON lanes below xmax & -4, the scalar tail after: both the same fused
    // expression), the last source pixel copied after it.
    const auto horizontal = [&](const std::uint8_t* s, float* d) {
        int dx = 0;
        for (; dx < xmax; ++dx) {
            const float s0 = s[xofs[dx]], s1 = s[xofs[dx] + kChannels];
            d[dx]          = std::fma(s0, alpha[dx * 2], s1 * alpha[dx * 2 + 1]);
        }
        for (; dx < row; ++dx) { d[dx] = static_cast<float>(s[xofs[dx]]); }
    };
    std::vector<float> rows[2] = {std::vector<float>(static_cast<std::size_t>(row)),
                                  std::vector<float>(static_cast<std::size_t>(row))};
    // The source row each buffer holds: a destination row whose source rows are already interpolated reuses them (the
    // values do not depend on it; OpenCV keeps the same two-row ring).
    int held[2] = {-1, -1};
    const std::size_t src_step = static_cast<std::size_t>(width) * kChannels;
    const auto find = [&held](int sy) { return held[0] == sy ? 0 : held[1] == sy ? 1 : -1; };
    const auto fill = [&](int sy, int slot) {
        horizontal(src + static_cast<std::size_t>(sy) * src_step, rows[slot].data());
        held[slot] = sy;
    };
    for (int dy = 0; dy < dst_height; ++dy) {
        const int sy0 = cv_floor(dy * scale_y);
        float fy = static_cast<float>(std::fma(-static_cast<double>(sy0 + 1), inv_scale_y, static_cast<double>(dy + 1)));
        fy       = fy <= 0 ? 0.f : fy - static_cast<float>(cv_floor(fy));
        const float b0 = 1.f - fy, b1 = fy;
        // Rows below the image repeat its last row (sy0 + 1 == height at the bottom edge).
        const int sy_a = std::clamp(sy0, 0, height - 1), sy_b = std::clamp(sy0 + 1, 0, height - 1);
        int a = find(sy_a);
        if (a < 0) {
            a = find(sy_b) == 0 ? 1 : 0;
            fill(sy_a, a);
        }
        int b = find(sy_b);
        if (b < 0) {
            b = 1 - a;
            fill(sy_b, b);
        }
        const float* r0 = rows[a].data();
        const float* r1 = rows[b].data();
        // VResizeLinearVec_32f: v_muladd(S0, b0, S1 * b1) over the NEON lanes; the scalar tail of a row that is not a
        // multiple of 4 floats (never one of ours: widths are multiples of 28) measured as the same fused expression.
        float* d = dst + static_cast<std::size_t>(dy) * row;
        for (int x = 0; x < row; ++x) { d[x] = std::fma(r0[x], b0, r1[x] * b1); }
    }
}

} // namespace

TokenGrid image_to_num_tokens(int width, int height) {
    if (width <= 0 || height <= 0) { throw std::invalid_argument("image dimensions must be positive"); }
    double w = width, h = height;
    const double ratio = std::max(h / kMaxImageSize, w / kMaxImageSize);
    if (ratio > 1) {
        w = std::max(round_half_even(w / ratio), 1.0);
        h = std::max(round_half_even(h / ratio), 1.0);
    }
    const auto tokens = [](double side) { return (static_cast<int>(side) - 1) / kTokenPixels + 1; };
    return {tokens(w), tokens(h)};
}

std::vector<float> resize_area(std::span<const std::uint8_t> rgb, int width, int height, int dst_width,
                               int dst_height) {
    if (width <= 0 || height <= 0 || dst_width <= 0 || dst_height <= 0) {
        throw std::invalid_argument("image dimensions must be positive");
    }
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (rgb.size() != pixels * kChannels) { throw std::invalid_argument("RGB image has the wrong size"); }
    std::vector<float> out(static_cast<std::size_t>(dst_width) * static_cast<std::size_t>(dst_height) * kChannels);
    const std::uint8_t* src = rgb.data();
    if (width == dst_width && height == dst_height) {  // cv::resize: the same size is a copy
        std::transform(rgb.begin(), rgb.end(), out.begin(), [](std::uint8_t v) { return static_cast<float>(v); });
        return out;
    }
    // hal::resize: the scales and the integer-factor test, in double as OpenCV computes them.
    const double inv_scale_x = static_cast<double>(dst_width) / width;
    const double inv_scale_y = static_cast<double>(dst_height) / height;
    const double scale_x = 1. / inv_scale_x, scale_y = 1. / inv_scale_y;
    const int iscale_x = cv_round(scale_x), iscale_y = cv_round(scale_y);
    const bool is_area_fast = std::abs(scale_x - iscale_x) < DBL_EPSILON && std::abs(scale_y - iscale_y) < DBL_EPSILON;
    if (scale_x >= 1 && scale_y >= 1) {
        if (is_area_fast) {
            resize_area_fast(src, width, height, out.data(), dst_width, dst_height, iscale_x, iscale_y);
        } else {
            resize_area_general(src, width, height, out.data(), dst_width, dst_height, scale_x, scale_y);
        }
        return out;
    }
    resize_area_linear(src, width, height, out.data(), dst_width, dst_height, inv_scale_x, inv_scale_y, scale_x,
                       scale_y);
    return out;
}

float normalized(float value, int channel) noexcept {
    const float mean = static_cast<float>(kMean[static_cast<std::size_t>(channel)]);
    const float std_ = static_cast<float>(kStd[static_cast<std::size_t>(channel)]);
    // np.divide(x, float32(255)); x -= mean; x /= std: three correctly rounded float32 operations.
    return (value / 255.f - mean) / std_;
}

void write_patches_merge(std::span<const std::uint8_t> rgb, int width, int height, TokenGrid grid,
                         std::span<std::uint16_t> out) {
    if (grid.width_tokens <= 0 || grid.height_tokens <= 0) { throw std::invalid_argument("empty image token grid"); }
    if (out.size() != grid.patches() * kPatchFeatures) {
        throw std::invalid_argument("Pixtral payload has " + std::to_string(out.size()) + " values, expected " +
                                    std::to_string(grid.patches() * kPatchFeatures));
    }
    const int dst_width  = grid.width_tokens * kTokenPixels;
    const int dst_height = grid.height_tokens * kTokenPixels;
    const std::vector<float> resized = resize_area(rgb, width, height, dst_width, dst_height);
    const std::size_t row = static_cast<std::size_t>(dst_width) * kChannels;
    std::size_t at        = 0;
    for (int ty = 0; ty < grid.height_tokens; ++ty) {
        for (int tx = 0; tx < grid.width_tokens; ++tx) {
            for (int block = 0; block < kPatchesPerToken; ++block) {
                const int py0 = (ty * kMergeSize + block / kMergeSize) * kPatchSize;
                const int px0 = (tx * kMergeSize + block % kMergeSize) * kPatchSize;
                for (int c = 0; c < kChannels; ++c) {
                    for (int py = 0; py < kPatchSize; ++py) {
                        const float* line = resized.data() + static_cast<std::size_t>(py0 + py) * row +
                                            static_cast<std::size_t>(px0) * kChannels + c;
                        for (int px = 0; px < kPatchSize; ++px) {
                            out[at++] = bf16_bits(normalized(line[static_cast<std::size_t>(px) * kChannels], c));
                        }
                    }
                }
            }
        }
    }
}

} // namespace sinfer::family::frontend_internal::pixtral
