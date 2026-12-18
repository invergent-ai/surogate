#include "family/pixtral_vision.h"
#include "core/layout.h"
#include "api/ops/encoder_attention.h"
#include "api/ops/gelu.h"
#include "api/ops/linear.h"
#include "api/ops/residual_add.h"
#include "api/ops/rmsnorm.h"
#include "api/ops/silu_mul.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace sinfer::family {
namespace {
struct Layout {
    TensorRegion x, a, b, q, k, v, gate_up, act, patches, positions, table, segments, projected;
    std::size_t bytes;

    Layout(const VisionGeometry& g, std::size_t tokens, int side) {
        if (!tokens || tokens > static_cast<std::size_t>(g.max_image_tokens) ||
            tokens > static_cast<std::size_t>(std::numeric_limits<int>::max()) / g.merge_unit()) {
            throw std::invalid_argument("Pixtral image exceeds its token budget");
        }
        const int p = static_cast<int>(tokens) * g.merge_unit();
        LayoutBuilder builder;
        const auto add = [&](DType type, std::initializer_list<int> shape) {
            return builder.add_tensor(type, shape, kVisionWorkspaceAlignment, "Pixtral vision");
        };
        const auto bf = [&](int h, int t) { return add(DType::BF16, {h, t}); };
        x         = bf(g.hidden, p); // the standalone tower's residual; the prefill session hands its own
        a         = bf(g.hidden, p);
        b         = bf(g.hidden, p);
        positions = add(DType::I32, {p, 2});
        table     = add(DType::FP32, {2, side, g.head_dim() / 2});
        segments  = add(DType::I32, {1, 2});
        {
            auto phase = builder.scope();
            patches    = bf(g.patch_dim, p);
        }
        {
            auto phase = builder.scope();
            q          = bf(g.hidden, p);
            k          = bf(g.hidden, p);
            v          = bf(g.hidden, p);
        }
        {
            auto phase = builder.scope();
            gate_up    = bf(2 * g.intermediate, p);
            act        = bf(g.intermediate, p);
        }
        {
            auto phase = builder.scope();
            projected  = bf(g.projector_hidden, static_cast<int>(tokens));
        }
        bytes = builder.finish(kVisionWorkspaceAlignment);
    }
};

int grid_side(const VisionGeometry& g) {
    const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(g.position_embeddings))));
    if (side <= 0 || side * side != g.position_embeddings) {
        throw std::invalid_argument("Pixtral patch grid bound is not square");
    }
    return side;
}

/// vLLM's precompute_freqs_cis_2d(head_dim, side, side, theta) as [pairs][side] (cos, sin), evaluated as torch does on
/// the CPU in float32: freqs_j = 1 / theta ** (2 j / head_dim); pair i < head_dim / 4 turns by row * freqs_{2 i}, the
/// others by column * freqs_{2 (i - head_dim / 4) + 1}; torch.polar's cos / sin of that float angle.
const std::vector<float>& rope_table(const VisionGeometry& g, int side) {
    static std::mutex mutex;
    static std::vector<float> table;
    static float theta = 0.0F;
    static int dim = 0, built_side = 0;
    const std::lock_guard<std::mutex> lock(mutex);
    if (theta != g.rope_theta || dim != g.head_dim() || built_side != side) {
        const int pairs = g.head_dim() / 2, quarter = g.head_dim() / 4;
        std::vector<float> freqs(static_cast<std::size_t>(pairs));
        for (int j = 0; j < pairs; ++j) {
            const float exponent = static_cast<float>(2 * j) / static_cast<float>(g.head_dim());
            freqs[static_cast<std::size_t>(j)] = 1.0F / std::pow(g.rope_theta, exponent);
        }
        table.assign(static_cast<std::size_t>(pairs) * side * 2, 0.0F);
        for (int i = 0; i < pairs; ++i) {
            const float f = freqs[static_cast<std::size_t>(i < quarter ? 2 * i : 2 * (i - quarter) + 1)];
            for (int position = 0; position < side; ++position) {
                const float angle = static_cast<float>(position) * f;
                const std::size_t at = (static_cast<std::size_t>(i) * side + position) * 2;
                table[at]     = std::cos(angle);
                table[at + 1] = std::sin(angle);
            }
        }
        theta = g.rope_theta, dim = g.head_dim(), built_side = side;
    }
    return table;
}

/// SUROGATE_SERVE_PIXTRAL_VISION_DUMP=<dir> (parity work only): each encoded image's input patches and projected
/// output, as <dir>/image_<n>.bin = int32 {grid height, grid width, patches, tokens, patch_dim, output_hidden}, then the
/// BF16 patches [patches][patch_dim] (merge order) and the BF16 output [tokens][output_hidden]. Synchronises the stream.
void dump_image(const VisionGeometry& g, const VisionItemView& item, const Tensor& output, int tokens,
                cudaStream_t stream) {
    static const char* dir = [] {
        const char* raw = std::getenv("SUROGATE_SERVE_PIXTRAL_VISION_DUMP");
        return raw != nullptr && *raw != '\0' ? raw : nullptr;
    }();
    if (dir == nullptr) { return; }
    static std::atomic<int> counter{0};
    const auto& control = *item.control;
    std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * g.output_hidden);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), output.data, out.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::string path = std::string(dir) + "/image_" + std::to_string(counter++) + ".bin";
    FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) { return; }
    const std::int32_t header[6] = {control.grid.height, control.grid.width,
                                    static_cast<std::int32_t>(control.patch_count), tokens, g.patch_dim,
                                    g.output_hidden};
    std::fwrite(header, sizeof(header), 1, file);
    std::fwrite(item.patches.data(), 2, item.patches.size(), file);
    std::fwrite(out.data(), 2, out.size(), file);
    std::fclose(file);
}

void upload(const void* source, Tensor& destination, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(destination.data, source, destination.bytes(), cudaMemcpyHostToDevice, stream));
}
} // namespace

std::size_t pixtral_vision_workspace_bytes(const VisionGeometry& g, std::size_t tokens) {
    return Layout(g, tokens, grid_side(g)).bytes;
}

bool encode_pixtral_vision_step(const VisionGeometry& g, const VisionWeights& weights, const VisionItemView& item,
                                Tensor& output, WorkspaceArena& workspace, cudaStream_t stream,
                                const VisionContext::Probe& probe, VisionEncodeState& state) {
    const auto& control = *item.control;
    const int side      = grid_side(g);
    if (control.segment_count != 1 || control.grid.temporal != 1 ||
        control.patch_count != control.merged_count * static_cast<std::size_t>(g.merge_unit()) ||
        control.position_ids.size() != control.patch_count * 2 || control.grid.height > side ||
        control.grid.width > side) {
        throw std::invalid_argument("Pixtral encodes one still image of at most its patch grid at a time");
    }
    const int p = static_cast<int>(control.patch_count), h = g.hidden;
    const int tokens = static_cast<int>(control.merged_count);
    const Layout layout(g, control.merged_count, side);
    workspace.reset();
    const auto storage = workspace.alloc_bytes(layout.bytes, kVisionWorkspaceAlignment);
    Tensor x = state.residual.data ? state.residual : layout.x.bind(storage);
    if (x.dtype != DType::BF16 || x.ne[0] != h || x.ne[1] != p || !x.is_contiguous()) {
        throw std::invalid_argument("Pixtral vision residual must be BF16 [hidden, patches]");
    }
    Tensor a = layout.a.bind(storage), b = layout.b.bind(storage);
    const auto tensor = [&](const std::string& name) -> const Tensor& { return weights.extra_tensors.at(name); };
    const auto linear = [&](const std::string& name, const Tensor& input, Tensor& out) {
        ops::linear(input, weights.extra_linears.at(name), out, stream);
    };
    const auto norm = [&](const std::string& name, const Tensor& input, Tensor& out) {
        ops::rmsnorm(input, tensor(name), g.norm_epsilon, false, out, stream);
    };

    if (state.phase == VisionEncodeState::Phase::Embedding) {
        Tensor patches = layout.patches.bind(storage);
        upload(item.patches.data(), patches, stream);
        linear("patch_embedding", patches, a);
        norm("pre_norm", a, x);
        state.phase = VisionEncodeState::Phase::Blocks;
        return false;
    }
    if (state.phase == VisionEncodeState::Phase::Blocks) {
        const auto prefix = "layers/" + std::to_string(state.layer) + "/";
        Tensor q = layout.q.bind(storage), k = layout.k.bind(storage), v = layout.v.bind(storage);
        norm(prefix + "attention_norm", x, a);
        linear(prefix + "attention/query", a, q);
        linear(prefix + "attention/key", a, k);
        linear(prefix + "attention/value", a, v);
        Tensor qh = q.view({g.head_dim(), g.heads, p}), kh = k.view({g.head_dim(), g.heads, p});
        Tensor positions = layout.positions.bind(storage), table = layout.table.bind(storage);
        upload(control.position_ids.data(), positions, stream);
        upload(rope_table(g, side).data(), table, stream);
        pixtral_vision_rope(positions, table, side, qh, kh, stream);
        Tensor segments = layout.segments.bind(storage);
        const std::int32_t segment[2] = {0, p};
        upload(segment, segments, stream);
        const float scale = 1.0F / std::sqrt(static_cast<float>(g.head_dim()));
        if (!ops::encoder_attention_batch(q, k, v, segments, p, 0, scale, b, stream, g.heads, false)) {
            throw std::runtime_error("Pixtral vision attention: the flash route declined head_dim " +
                                     std::to_string(g.head_dim()));
        }
        linear(prefix + "attention/output", b, a);
        ops::residual_add(a, x, stream);
        norm(prefix + "ffn_norm", x, a);
        Tensor gate_up = layout.gate_up.bind(storage), act = layout.act.bind(storage);
        linear(prefix + "mlp/gate_up", a, gate_up);
        ops::silu_mul(gate_up.slice(0, 0, g.intermediate), gate_up.slice(0, g.intermediate, g.intermediate), act,
                      stream);
        linear(prefix + "mlp/down", act, a);
        ops::residual_add(a, x, stream);
        if (++state.layer == static_cast<std::size_t>(g.layers)) { state.phase = VisionEncodeState::Phase::Projection; }
        return false;
    }
    // pre_mm_projector_norm, then the merger pools 4 consecutive patch columns (one 2 x 2 block) per visual token.
    norm("merge_norm", x, a);
    const Tensor pooled(a.data, DType::BF16, {g.merger_hidden(), tokens});
    Tensor merged(b.data, DType::BF16, {h, tokens});
    linear("merger", pooled, merged);
    Tensor projected = layout.projected.bind(storage);
    linear("projector/in", merged, projected);
    ops::gelu(projected, ops::GeluMode::Tanh, stream);
    Tensor final_output(output.data, DType::BF16, {g.output_hidden, tokens});
    linear("projector/out", projected, final_output);
    if (probe) { probe("vision_projection", final_output.slice(1, 0, std::min(tokens, 64)), g.layers, stream); }
    dump_image(g, item, final_output, tokens, stream);
    state.phase = VisionEncodeState::Phase::Complete;
    return true;
}
} // namespace sinfer::family
