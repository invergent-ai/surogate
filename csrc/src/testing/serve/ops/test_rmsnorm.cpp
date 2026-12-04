#include "api/ops/residual_add.h"
#include "api/ops/rmsnorm.h"
#include "ops/norm_test_common.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;
using namespace sinfer::test::norm;

namespace {

constexpr ReductionCriterion rmsnorm_bf16_criterion() {
    return {/*relative_l2*/ 1.85e-3, /*gross_absolute*/ 1.0e-5,
            /*gross_relative_to_max_reference*/ 3.4e-3};
}

std::vector<double> rmsnorm_oracle(const std::vector<float>& input,
                                   const std::vector<float>& weight, const Shape& shape,
                                   bool unit_offset) {
    std::vector<double> output(input.size());
    const auto row_count = static_cast<std::int64_t>(shape.rows) * shape.tokens;
    for (std::int64_t row = 0; row < row_count; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * shape.d;
        double sum_squares     = 0.0;
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double value = input[base + column];
            sum_squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(shape.d) + kEps);
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double gain     = static_cast<double>(weight[column]) + (unit_offset ? 1.0 : 0.0);
            output[base + column] = static_cast<double>(input[base + column]) * inverse * gain;
        }
    }
    return output;
}

int run_case(const char* label, const Shape& shape, bool unit_offset, std::uint32_t seed,
             float input_scale = 4.0F, bool bf16x2_unaligned = false) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count), weight(shape.d);
    fill_uniform(input, seed, -input_scale, input_scale);
    fill_uniform(weight, seed + 1U, unit_offset ? -0.5F : 0.25F, unit_offset ? 0.5F : 1.75F);
    round_to_bf16(input);
    round_to_bf16(weight);
    const std::vector<double> reference = rmsnorm_oracle(input, weight, shape, unit_offset);

    DeviceInput device_input  = make_input(input, bf16x2_unaligned);
    DeviceInput device_weight = make_input(weight, bf16x2_unaligned);
    const std::size_t leading = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + count * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor input_tensor = tensor_for(device_input.data, shape);
    Tensor weight_tensor(device_weight.data, DType::BF16, {shape.d});
    Tensor output_tensor = tensor_for(output_data, shape);
    ops::rmsnorm(input_tensor, weight_tensor, kEps, unit_offset, output_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_reduction(label, from_device_bf16(output_data, count), reference,
                                    rmsnorm_bf16_criterion());
    failures += verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
    failures += verify_preserved(std::string(label) + " preserves input", device_input);
    failures += verify_preserved(std::string(label) + " preserves weight", device_weight);
    return failures;
}

// `rmsnorm_add` exists to replace `rmsnorm` into a scratch plane followed by
// `residual_add`, so what it owes is not "close to the oracle" but "the same
// bits as the pair". This runs both and compares the raw BF16 storage: if the
// fused epilogue ever stopped rounding the normalised term before adding, or
// routed to a kernel that reduces in a different order than its base epilogue,
// the two would drift in the last bit and this fails while a tolerance-based
// oracle check would not.
int run_composition_case(const char* label, const Shape& shape, bool unit_offset,
                         std::uint32_t seed) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count), weight(shape.d), prior(count);
    fill_uniform(input, seed, -4.0F, 4.0F);
    fill_uniform(weight, seed + 1U, unit_offset ? -0.5F : 0.25F, unit_offset ? 0.5F : 1.75F);
    fill_uniform(prior, seed + 2U, -8.0F, 8.0F);
    round_to_bf16(input);
    round_to_bf16(weight);
    round_to_bf16(prior);

    DeviceInput device_input  = make_input(input, false);
    DeviceInput device_weight = make_input(weight, false);
    Tensor input_tensor = tensor_for(device_input.data, shape);
    Tensor weight_tensor(device_weight.data, DType::BF16, {shape.d});

    // Fused: the prior is the destination, read and written in place.
    DeviceInput fused_storage = make_input(prior, false);
    Tensor fused = tensor_for(fused_storage.data, shape);
    ops::rmsnorm_add(input_tensor, weight_tensor, kEps, unit_offset, fused, nullptr);

    // The pair it replaces: normalise into a plane, then add that plane on.
    GuardedDeviceBuffer plane(count * sizeof(std::uint16_t));
    plane.fill(0xff);
    Tensor plane_tensor = tensor_for(plane.data(), shape);
    ops::rmsnorm(input_tensor, weight_tensor, kEps, unit_offset, plane_tensor, nullptr);
    DeviceInput staged_storage = make_input(prior, false);
    Tensor staged = tensor_for(staged_storage.data, shape);
    ops::residual_add(plane_tensor, staged, nullptr);
    cuda_synchronize();

    int failures = verify_exact(label, from_device<std::uint16_t>(fused_storage.data, count),
                                from_device<std::uint16_t>(staged_storage.data, count));
    failures += verify_preserved(std::string(label) + " preserves input", device_input);
    failures += verify_preserved(std::string(label) + " preserves weight", device_weight);
    return failures;
}

/// The sandwich against the two ops it stands for: rmsnorm_add onto the residual, then rmsnorm
/// of the result. Both the updated residual and the normalised output must match bit for bit,
/// on the fused kernel's widths and on the ones it hands back to the two ops.
int run_sandwich_case(const char* label, const Shape& shape, bool unit_offset, std::uint32_t seed,
                      bool bf16x2_unaligned = false) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count), weight(shape.d), next_weight(shape.d), prior(count);
    fill_uniform(input, seed, -4.0F, 4.0F);
    fill_uniform(weight, seed + 1U, unit_offset ? -0.5F : 0.25F, unit_offset ? 0.5F : 1.75F);
    fill_uniform(next_weight, seed + 2U, unit_offset ? -0.5F : 0.25F, unit_offset ? 0.5F : 1.75F);
    fill_uniform(prior, seed + 3U, -8.0F, 8.0F);
    round_to_bf16(input);
    round_to_bf16(weight);
    round_to_bf16(next_weight);
    round_to_bf16(prior);

    DeviceInput device_input       = make_input(input, bf16x2_unaligned);
    DeviceInput device_weight      = make_input(weight, false);
    DeviceInput device_next_weight = make_input(next_weight, false);
    Tensor input_tensor = tensor_for(device_input.data, shape);
    Tensor weight_tensor(device_weight.data, DType::BF16, {shape.d});
    Tensor next_weight_tensor(device_next_weight.data, DType::BF16, {shape.d});

    DeviceInput fused_residual = make_input(prior, false);
    Tensor fused_residual_tensor = tensor_for(fused_residual.data, shape);
    GuardedDeviceBuffer fused_out(count * sizeof(std::uint16_t));
    fused_out.fill(0xff);
    Tensor fused_out_tensor = tensor_for(fused_out.data(), shape);
    ops::rmsnorm_add_rmsnorm(input_tensor, weight_tensor, next_weight_tensor, kEps, unit_offset,
                             fused_residual_tensor, fused_out_tensor, nullptr);

    DeviceInput staged_residual = make_input(prior, false);
    Tensor staged_residual_tensor = tensor_for(staged_residual.data, shape);
    GuardedDeviceBuffer staged_out(count * sizeof(std::uint16_t));
    staged_out.fill(0xff);
    Tensor staged_out_tensor = tensor_for(staged_out.data(), shape);
    ops::rmsnorm_add(input_tensor, weight_tensor, kEps, unit_offset, staged_residual_tensor, nullptr);
    ops::rmsnorm(staged_residual_tensor, next_weight_tensor, kEps, unit_offset, staged_out_tensor,
                 nullptr);
    cuda_synchronize();

    const std::string residual_label = std::string(label) + " residual";
    const std::string out_label      = std::string(label) + " output";
    int failures = verify_exact(residual_label.c_str(),
                                from_device<std::uint16_t>(fused_residual.data, count),
                                from_device<std::uint16_t>(staged_residual.data, count));
    failures += verify_exact(out_label.c_str(), from_device<std::uint16_t>(fused_out.data(), count),
                             from_device<std::uint16_t>(staged_out.data(), count));
    failures += verify_output_storage(out_label, fused_out, false);
    failures += verify_preserved(std::string(label) + " preserves input", device_input);
    return failures;
}

/// The weightless form, twice over.
///
/// Once against an oracle that has no weight in it at all -- not a ones vector, because the
/// op has no weight to pass and an oracle that invented one would be answering a different
/// question than the kernel is asked.
///
/// And once against `rmsnorm` with a ones weight, which must agree *bit for bit*: the gain
/// multiply is by exactly 1.0f, which is exact in float, so any difference means the
/// weightless path reduced in a different order or took a different route than its weighted
/// twin. That is the failure a tolerance check would wave through.
int run_unweighted_case(const char* label, const Shape& shape, std::uint32_t seed,
                        float input_scale = 4.0F, bool bf16x2_unaligned = false) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count);
    fill_uniform(input, seed, -input_scale, input_scale);
    round_to_bf16(input);

    std::vector<double> reference(count);
    const auto row_count = static_cast<std::int64_t>(shape.rows) * shape.tokens;
    for (std::int64_t row = 0; row < row_count; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * shape.d;
        double sum_squares     = 0.0;
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double value = input[base + column];
            sum_squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(shape.d) + kEps);
        for (std::int32_t column = 0; column < shape.d; ++column) {
            reference[base + column] = static_cast<double>(input[base + column]) * inverse;
        }
    }

    DeviceInput device_input  = make_input(input, bf16x2_unaligned);
    const std::size_t leading = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + count * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor input_tensor  = tensor_for(device_input.data, shape);
    Tensor output_tensor = tensor_for(output_data, shape);
    ops::rmsnorm_unweighted(input_tensor, kEps, output_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_reduction(label, from_device_bf16(output_data, count), reference,
                                    rmsnorm_bf16_criterion());
    failures += verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
    failures += verify_preserved(std::string(label) + " preserves input", device_input);

    // The same thing said the other way: a ones weight with no offset.
    std::vector<float> ones(static_cast<std::size_t>(shape.d), 1.0F);
    DeviceInput device_ones = make_input(ones, bf16x2_unaligned);
    GuardedDeviceBuffer weighted(leading + count * sizeof(std::uint16_t));
    weighted.fill(0xff);
    void* weighted_data = static_cast<std::uint8_t*>(weighted.data()) + leading;
    Tensor ones_tensor(device_ones.data, DType::BF16, {shape.d});
    Tensor weighted_tensor = tensor_for(weighted_data, shape);
    ops::rmsnorm(input_tensor, ones_tensor, kEps, false, weighted_tensor, nullptr);
    cuda_synchronize();
    const std::string equivalence = std::string(label) + " == rmsnorm(ones)";
    failures += verify_exact(equivalence.c_str(),
                             from_device<std::uint16_t>(output_data, count),
                             from_device<std::uint16_t>(weighted_data, count));
    return failures;
}


/// An FP32 gain (a folded `1 + w` that BF16 cannot hold: Qwen4's indexer and NextN gains).
///
/// First, an FP32 gain that holds BF16 values must give the BF16 gain's bits on every route --
/// the kernels widen both to FP32 and nothing else changes -- for the plain, offset, accumulate
/// and FP32-input forms. Then a folded gain `1 + w` with w off the BF16 grid, against the FP64
/// oracle: within the op's criterion, and no further from the oracle than the BF16-rounded gain
/// the artifacts used to store (the error the FP32 storage removes).
int run_fp32_gain_case(const char* label, const Shape& shape, bool unit_offset, std::uint32_t seed,
                       bool accumulate = false, bool fp32_input = false) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count), weight(shape.d), prior(count);
    fill_uniform(input, seed, -4.0F, 4.0F);
    fill_uniform(weight, seed + 1U, unit_offset ? -0.5F : 0.25F, unit_offset ? 0.5F : 1.75F);
    fill_uniform(prior, seed + 2U, -8.0F, 8.0F);
    round_to_bf16(input);
    round_to_bf16(weight);
    round_to_bf16(prior);
    int failures = 0;

    const auto run = [&](const Tensor& gain, std::vector<std::uint16_t>& out_bits) {
        DeviceInput device_input = make_input(input, false);
        DeviceBuffer input_fp32  = to_device(input);
        Tensor input_tensor = fp32_input ? Tensor(input_fp32.p, DType::FP32, {shape.d, shape.rows * shape.tokens})
                                         : tensor_for(device_input.data, shape);
        DeviceInput out_storage = make_input(prior, false);
        Tensor out_tensor = fp32_input ? Tensor(out_storage.data, DType::BF16, {shape.d, shape.rows * shape.tokens})
                                       : tensor_for(out_storage.data, shape);
        if (accumulate) {
            ops::rmsnorm_add(input_tensor, gain, kEps, unit_offset, out_tensor, nullptr);
        } else {
            ops::rmsnorm(input_tensor, gain, kEps, unit_offset, out_tensor, nullptr);
        }
        cuda_synchronize();
        out_bits = from_device<std::uint16_t>(out_storage.data, count);
    };

    // (1) FP32 gain holding BF16 values == BF16 gain, bit for bit.
    DeviceInput bf16_gain = make_input(weight, false);
    DeviceBuffer fp32_gain = to_device(weight);
    std::vector<std::uint16_t> from_bf16, from_fp32;
    run(Tensor(bf16_gain.data, DType::BF16, {shape.d}), from_bf16);
    run(Tensor(fp32_gain.p, DType::FP32, {shape.d}), from_fp32);
    failures += verify_exact((std::string(label) + " FP32 gain == BF16 gain").c_str(), from_fp32, from_bf16);

    if (accumulate || !unit_offset) { return failures; }
    // (2) A folded gain off the BF16 grid: g = 1 + w in FP32, against the oracle on g, compared
    // with the stored bf16(g) the artifacts used to carry (unit_offset off, the gain is folded).
    std::vector<float> folded(shape.d), folded_bf16(shape.d), zero(shape.d, 0.0F);
    std::vector<float> small(shape.d);
    fill_uniform(small, seed + 3U, -0.3F, 0.3F);
    round_to_bf16(small);
    for (std::int32_t i = 0; i < shape.d; ++i) {
        folded[i]      = 1.0F + small[i];
        folded_bf16[i] = bf16_to_f32(f32_to_bf16(folded[i]));
    }
    const std::vector<double> reference = rmsnorm_oracle(input, folded, shape, false);
    const bool saved = unit_offset;
    unit_offset = false;
    DeviceBuffer folded_gain = to_device(folded);
    DeviceInput folded_old   = make_input(folded_bf16, false);
    std::vector<std::uint16_t> exact_bits, old_bits;
    run(Tensor(folded_gain.p, DType::FP32, {shape.d}), exact_bits);
    run(Tensor(folded_old.data, DType::BF16, {shape.d}), old_bits);
    unit_offset = saved;
    std::vector<double> exact(count), old(count);
    double err_exact = 0.0, err_old = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        exact[i] = bf16_to_f32(exact_bits[i]);
        old[i]   = bf16_to_f32(old_bits[i]);
        err_exact += (exact[i] - reference[i]) * (exact[i] - reference[i]);
        err_old += (old[i] - reference[i]) * (old[i] - reference[i]);
        norm += reference[i] * reference[i];
    }
    // Relative L2 only: the gross per-value bound is the BF16 output's own half ulp at these
    // magnitudes (values just above 2 round by up to 0.0078), whatever the gain's width.
    const double rel_exact = std::sqrt(err_exact / norm), rel_old = std::sqrt(err_old / norm);
    std::cout << label << ": folded gain rel-L2 vs FP64 oracle: FP32 gain " << rel_exact
              << ", bf16(1 + w) gain " << rel_old << "\n";
    if (!(rel_exact <= rmsnorm_bf16_criterion().relative_l2)) {
        std::cout << "FAIL " << label << ": FP32 folded gain rel-L2 " << rel_exact << " over the op's bound\n";
        ++failures;
    }
    if (!(rel_exact <= rel_old)) {
        std::cout << "FAIL " << label << ": the FP32 gain is further from the oracle than bf16(1 + w)\n";
        ++failures;
    }
    return failures;
}
} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("rmsnorm offset [5120,1]", {5120, 1}, true, 1101U);
    failures += run_case("rmsnorm offset [5120,128]", {5120, 128}, true, 1102U);
    failures += run_case("rmsnorm offset [2048,7]", {2048, 7}, true, 1103U);
    failures += run_case("rmsnorm offset [256,24,7]", {256, 24, 7}, true, 1104U);
    failures += run_case("rmsnorm offset [256,2,1]", {256, 2}, true, 1105U);
    failures += run_case("rmsnorm offset [256,4,48]", {256, 4, 48}, true, 1106U);
    failures += run_case("rmsnorm plain [2048,1]", {2048, 1}, false, 1201U);
    failures += run_case("rmsnorm plain [2048,128]", {2048, 128}, false, 1202U);
    failures += run_case("rmsnorm plain [128,32,7]", {128, 32, 7}, false, 1203U);
    failures += run_case("rmsnorm plain [128,8,128]", {128, 8, 128}, false, 1204U);
    failures += run_case("rmsnorm offset unaligned [128,32]", {128, 32}, true, 1301U, 4.0F, true);
    failures += run_case("rmsnorm plain unaligned [128,8]", {128, 8}, false, 1302U, 4.0F, true);
    failures += run_case("rmsnorm plain near-zero [128,32]", {128, 32}, false, 1303U, 1.0e-5F);
    // Widths between the fixed routes, on the CTA kernel with a partly idle last pass:
    // EmbeddingGemma's 768, Gemma 3 1B's 1152, and Gemma 3 12B's and 27B's 3840 and 5376.
    failures += run_case("rmsnorm offset [768,37]", {768, 37}, true, 1311U);
    failures += run_case("rmsnorm plain [1152,9]", {1152, 9}, false, 1312U);
    failures += run_case("rmsnorm offset [3840,3]", {3840, 3}, true, 1313U);
    failures += run_case("rmsnorm plain [5376,2]", {5376, 2}, false, 1314U);

    // The accumulating form, against the two-kernel sequence it replaces. 640 is
    // Gemma 3's hidden extent and the shape the engine actually runs; the others
    // cover the warp, d128, cta and d2048 routes so a route that diverged from
    // its base epilogue is caught rather than assumed away.
    failures += run_composition_case("rmsnorm_add offset [640,1]", {640, 1}, true, 1401U);
    failures += run_composition_case("rmsnorm_add offset [640,37]", {640, 37}, true, 1402U);
    failures += run_composition_case("rmsnorm_add offset [256,4,9]", {256, 4, 9}, true, 1403U);
    failures += run_composition_case("rmsnorm_add offset [2048,5]", {2048, 5}, true, 1404U);
    failures += run_composition_case("rmsnorm_add plain [128,32]", {128, 32}, false, 1405U);
    failures += run_composition_case("rmsnorm_add plain [2048,9]", {2048, 9}, false, 1406U);
    failures += run_composition_case("rmsnorm_add plain [5120,3]", {5120, 3}, false, 1407U);
    failures += run_composition_case("rmsnorm_add offset [768,37]", {768, 37}, true, 1408U);
    failures += run_composition_case("rmsnorm_add plain [1152,5]", {1152, 5}, false, 1409U);
    // The sandwich: on each block size of the one-pass kernel (768 and 1152 on 128 threads,
    // 2048 offset on 256, 3840 and 5120 on 512), and on widths it hands to the two ops (a plain
    // 2048 takes the d2048 kernel, 256 the warp kernel, 130 the generic one, and an unaligned row).
    failures += run_sandwich_case("rmsnorm_add_rmsnorm offset [768,37]", {768, 37}, true, 1601U);
    failures += run_sandwich_case("rmsnorm_add_rmsnorm plain [1152,9]", {1152, 9}, false, 1602U);
    failures += run_sandwich_case("rmsnorm_add_rmsnorm offset [2048,5]", {2048, 5}, true, 1603U);
    failures += run_sandwich_case("rmsnorm_add_rmsnorm offset [3840,3]", {3840, 3}, true, 1604U);
    failures += run_sandwich_case("rmsnorm_add_rmsnorm plain [5120,3]", {5120, 3}, false, 1605U);
    failures += run_sandwich_case("rmsnorm_add_rmsnorm plain [2048,4]", {2048, 4}, false, 1606U);
    failures += run_sandwich_case("rmsnorm_add_rmsnorm offset [256,4,9]", {256, 4, 9}, true, 1607U);
    failures += run_sandwich_case("rmsnorm_add_rmsnorm offset [130,9]", {130, 9}, true, 1608U);
    failures += run_sandwich_case("rmsnorm_add_rmsnorm unaligned [768,5]", {768, 5}, true, 1609U, true);
    // The weightless form Gemma 4's attention value takes. 256 and 512 are its two head
    // widths -- the value plane is viewed as [head_dim, kv_heads * columns], so the head
    // width *is* this op's ne[0] -- and the rest cover the warp, d128, cta, generic and
    // unaligned routes so one that diverged from its weighted twin is caught.
    failures += run_unweighted_case("rmsnorm unweighted [256,8,37]", {256, 8, 37}, 1501U);
    failures += run_unweighted_case("rmsnorm unweighted [512,1,37]", {512, 1, 37}, 1502U);
    failures += run_unweighted_case("rmsnorm unweighted [256,1]", {256, 1}, 1503U);
    failures += run_unweighted_case("rmsnorm unweighted [128,32]", {128, 32}, 1504U);
    failures += run_unweighted_case("rmsnorm unweighted [2048,5]", {2048, 5}, 1505U);
    failures += run_unweighted_case("rmsnorm unweighted [5120,3]", {5120, 3}, 1506U);
    failures += run_unweighted_case("rmsnorm unweighted generic [130,9]", {130, 9}, 1507U);
    failures += run_unweighted_case("rmsnorm unweighted unaligned [256,8]", {256, 8}, 1508U, 4.0F,
                                    true);
    failures += run_unweighted_case("rmsnorm unweighted near-zero [256,8]", {256, 8}, 1509U,
                                    1.0e-5F);
    // FP32 gains on every route: d128 (indexer query heads [128, 4, T]), warp (256), d2048 (the
    // NextN embedding norm), CTA (768), generic (130), unaligned-free FP32 input, and accumulate.
    failures += run_fp32_gain_case("rmsnorm FP32 gain plain [128,4,9]", {128, 4, 9}, false, 1701U);
    failures += run_fp32_gain_case("rmsnorm FP32 gain offset [128,4,9]", {128, 4, 9}, true, 1702U);
    failures += run_fp32_gain_case("rmsnorm FP32 gain offset [256,4,9]", {256, 4, 9}, true, 1703U);
    failures += run_fp32_gain_case("rmsnorm FP32 gain plain [2048,5]", {2048, 5}, false, 1704U);
    failures += run_fp32_gain_case("rmsnorm FP32 gain offset [2048,5]", {2048, 5}, true, 1705U);
    failures += run_fp32_gain_case("rmsnorm FP32 gain offset [768,37]", {768, 37}, true, 1706U);
    failures += run_fp32_gain_case("rmsnorm FP32 gain offset [130,9]", {130, 9}, true, 1707U);
    failures += run_fp32_gain_case("rmsnorm FP32 gain fp32-input offset [2048,3]", {2048, 3}, true, 1708U,
                                   false, true);
    failures += run_fp32_gain_case("rmsnorm_add FP32 gain plain [2048,5]", {2048, 5}, false, 1709U, true);
    failures += run_fp32_gain_case("rmsnorm_add FP32 gain offset [128,32]", {128, 32}, true, 1710U, true);
    std::cout << (failures ? "FAIL" : "OK") << " rmsnorm\n";
    return failures ? 1 : 0;
}
