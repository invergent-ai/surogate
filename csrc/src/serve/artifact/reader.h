#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace sinfer::artifact {

class ArtifactError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class NumericFormat {
    BF16,
    FP32,
    I32,
    Q4G64_F16S,
    Q5G64_F16S,
    Q6G64_F16S,
    W8G32_F16S,
    NVFP4,
    FP8_E4M3FN_ROW_BF16S,
    FP8_E4M3FN_BLK128_F32S,
    FP8_E4M3FN_ROW_F32S,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
    Q4_1,
    Q5_1,
    IQ4_NL,
    Q4_0,
    Q5_0,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ1_S,
    IQ1_M,
    IQ4_XS,
    TQ1_0,
    TQ2_0,
    MXFP4,
    NVFP4_GGML,
    Q1_0,
    Q2_0,
    F16,
    /// NVFP4 weights served with BF16 activations (W4A16): NVFP4's planes, but the trailing
    /// FP32 word is the second level as a multiplier (ModelOpt's `weight_scale_2`) rather than
    /// a divisor, and there is no activation divisor, because the activations are never
    /// quantised. A routed bank stores the identity there and its multipliers per expert.
    NVFP4_A16,
    /// OCP MX FP8 (Inkling-2-Mini's experts, layers 20-23): E4M3FN codes [rows][columns] and one
    /// E8M0 scale word (2^(word - 127); 0xFF refused) per row per 32 columns, natural order.
    /// Not a linear format: the MoE op binds it as a raw bank through `mxfp8_geometry`.
    MXFP8,
    /// E4M3FN codes with one FP32 scale per row per 128 columns (Inkling's FP8-attention
    /// candidates "1x128" and, with each block's scale repeated per row, "128x128").
    FP8_E4M3FN_1X128_F32S,
};

enum class StorageLayout {
    ContiguousLeV1,
    RowSplitK128V1,
    BlockScaleK16M128x4V1,
    RowScaleV1,
    GgmlBlocksV1,
    BlockScale128Fp8V1,
    RowScaleF32V1,
    /// mxfp8-k32-v1: E4M3FN codes [rows][columns], then, 256-aligned, E8M0 words [rows][columns/32].
    Mxfp8K32V1,
    /// fp8-1x128-f32-v1: E4M3FN codes [rows][columns], then, 256-aligned, FP32 scales
    /// [rows][columns/128].
    Fp8Grid1x128F32V1,
};

enum class ResourceEncoding {
    RawBytesV1,
};

std::string_view format_name(NumericFormat format) noexcept;
std::string_view layout_name(StorageLayout layout) noexcept;
std::string_view encoding_name(ResourceEncoding encoding) noexcept;

std::uint64_t tensor_alignment(StorageLayout layout) noexcept;
std::uint64_t resource_alignment(ResourceEncoding encoding) noexcept;
/// Bytes of one 256-value superblock for a GGML K-quant format.
std::uint64_t ggml_block_bytes(NumericFormat format);
/// Values a stored block holds: 256 for a K-quant superblock, 32 for the plain block types.
std::uint64_t ggml_block_values(NumericFormat format);
std::uint64_t tensor_encoded_size(StorageLayout layout, NumericFormat format,
                                  std::span<const std::uint64_t> shape);

struct RowSplitGeometry {
    std::uint64_t rows                 = 0;
    std::uint64_t columns              = 0;
    std::uint64_t padded_columns       = 0;
    std::uint64_t group_size           = 0;
    std::uint64_t groups_per_row       = 0;
    std::uint64_t low_bytes_per_group  = 0;
    std::uint64_t high_bytes_per_group = 0;
    std::uint64_t low_plane_bytes      = 0;
    std::uint64_t high_plane_offset    = 0;
    std::uint64_t high_plane_bytes     = 0;
    std::uint64_t scale_plane_offset   = 0;
    std::uint64_t scale_plane_bytes    = 0;
    std::uint64_t encoded_bytes        = 0;
};

RowSplitGeometry row_split_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

struct BlockScaleGeometry {
    std::uint64_t rows                  = 0;
    std::uint64_t columns               = 0;
    std::uint64_t groups_per_row        = 0;
    std::uint64_t k_tiles               = 0;
    std::uint64_t code_plane_bytes      = 0;
    std::uint64_t scale_plane_offset    = 0;
    std::uint64_t scale_plane_bytes     = 0;
    std::uint64_t weight_divisor_offset = 0;
    std::uint64_t encoded_bytes         = 0;
};

BlockScaleGeometry block_scale_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

struct RowScaleGeometry {
    std::uint64_t rows               = 0;
    std::uint64_t columns            = 0;
    std::uint64_t code_plane_bytes   = 0;
    std::uint64_t scale_plane_offset = 0;
    std::uint64_t scale_plane_bytes  = 0;
    std::uint64_t encoded_bytes      = 0;
};

RowScaleGeometry row_scale_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

/// block-scale-128-fp8-v1: the E4M3 code plane [rows][columns], then, 256-aligned, an FP32
/// scale grid [rows/128][columns/128]. Both dimensions are whole 128-blocks.
struct BlockScale128Geometry {
    std::uint64_t rows               = 0;
    std::uint64_t columns            = 0;
    std::uint64_t code_plane_bytes   = 0;
    std::uint64_t scale_plane_offset = 0;
    std::uint64_t scale_plane_bytes  = 0;
    std::uint64_t encoded_bytes      = 0;
};
BlockScale128Geometry block_scale128_geometry(NumericFormat format, std::span<const std::uint64_t> shape);
/// row-scale-f32-v1: the E4M3 code plane [rows][columns], then, 256-aligned, one FP32 scale
/// per row. The block route reads it as a [rows][1] grid.
BlockScale128Geometry row_scale_f32_geometry(NumericFormat format, std::span<const std::uint64_t> shape);
/// fp8-1x128-f32-v1: the E4M3 code plane [rows][columns], then, 256-aligned, an FP32 scale grid
/// [rows][columns/128]; columns a whole number of 128s.
BlockScale128Geometry fp8_grid_1x128_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

/// mxfp8-k32-v1: the E4M3 code plane [rows][columns], then, 256-aligned, the E8M0 scale plane
/// [rows][columns/32] row-major; columns a whole number of 32s.
struct Mxfp8Geometry {
    std::uint64_t rows               = 0;
    std::uint64_t columns            = 0;
    std::uint64_t groups_per_row     = 0;
    std::uint64_t code_plane_bytes   = 0;
    std::uint64_t scale_plane_offset = 0;
    std::uint64_t scale_plane_bytes  = 0;
    std::uint64_t encoded_bytes      = 0;
};
Mxfp8Geometry mxfp8_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

/// How an object's runs become its stored form. `None` is a copy, which is what every object
/// written into the artifact's own payload is. `Q8ToW8RowSplit` rearranges Q8_0 blocks into the
/// row-split planes -- the same numbers either way, so the file's bytes can serve a weight whose
/// kernels want planes without either a copy or a loss.
enum class PayloadTransform : std::uint8_t {
    None,
    Q8ToW8RowSplit,
};

/// A run of rows in one format, for a ggml-blocks object whose rows come in more than one.
struct TensorSegment {
    NumericFormat format;
    std::uint64_t rows;
};

struct TensorDescriptor {
    std::string name;
    std::vector<std::uint64_t> shape;
    NumericFormat format;
    StorageLayout layout;
    std::uint64_t offset;
    std::uint64_t bytes;
    PayloadTransform transform = PayloadTransform::None;
    /// `k / 32` entries naming the source block each destination block takes, when the transform
    /// also carries a column permutation. Empty when the columns are in order.
    std::vector<std::int32_t> group_map;
    /// Consecutive typed row runs covering the object, when its rows are not all `format`
    /// (which then names the first run). Empty for a homogeneous object.
    std::vector<TensorSegment> segments;
};

struct ResourceDescriptor {
    std::string name;
    ResourceEncoding encoding;
    std::uint64_t offset;
    std::uint64_t bytes;
};

using ObjectDescriptor = std::variant<TensorDescriptor, ResourceDescriptor>;

std::string_view object_name(const ObjectDescriptor& object) noexcept;
std::uint64_t object_offset(const ObjectDescriptor& object) noexcept;
std::uint64_t object_bytes(const ObjectDescriptor& object) noexcept;

struct PayloadSpan {
    std::uint64_t absolute_offset;
    std::span<const std::byte> data;
    /// Which file the offset is in: zero is this artifact, one and up index `external_files()`.
    std::uint32_t source = 0;
};

/// One contiguous run of an object's bytes. An object written into the artifact's own payload is
/// a single run at source zero -- every artifact before external sources existed is exactly that.
/// An object served straight from a GGUF is one run per contiguous stretch of that file, which is
/// more than one whenever the recipe interleaves two of its tensors: a fused routed gate/up takes
/// each expert's gate rows and then its up rows, and those live in two different GGUF tensors.
struct PayloadRun {
    std::uint32_t source = 0;
    std::uint64_t offset = 0; // absolute within that file
    std::uint64_t bytes  = 0;
};

/// A file the artifact serves bytes from without copying them into itself.
struct ExternalFile {
    std::string path;
    std::uint64_t bytes = 0;
};

struct ArtifactIdentity {
    std::string model_id;
    std::string weights_id;
    std::string architecture;

    bool operator==(const ArtifactIdentity&) const = default;
};

class Reader {
public:
    static constexpr std::size_t direct_io_alignment = 4096;

    explicit Reader(const std::filesystem::path& path);
    ~Reader();

    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&)            = delete;
    Reader& operator=(const Reader&) = delete;

    const ArtifactIdentity& identity() const noexcept;
    /// Unique for this open artifact, shared by its pipeline-stage binders.
    [[nodiscard]] std::uint64_t instance_id() const noexcept { return instance_id_; }
    const std::vector<ObjectDescriptor>& objects() const noexcept;
    const ObjectDescriptor* find(std::string_view name) const noexcept;

    std::uint64_t file_bytes() const noexcept;
    std::uint64_t payload_offset() const noexcept;
    /// Valid for any object that is one contiguous run; an object spread over several runs of an
    /// external file has no single span and must be read through `runs()`.
    PayloadSpan payload(const ObjectDescriptor& object) const;
    PayloadSpan payload(std::string_view name) const;
    /// The runs an object's bytes are assembled from, in order.
    std::span<const PayloadRun> runs(const ObjectDescriptor& object) const;
    /// The bytes one run names, in whichever file holds them. An object assembled from several
    /// runs has no single payload span, but each of its runs does.
    std::span<const std::byte> run_span(const PayloadRun& run) const;
    const std::vector<ExternalFile>& external_files() const noexcept;
    /// The file a payload source names: zero is the artifact itself (as opened, made absolute),
    /// one and up the external files (a relative declared path resolved against the artifact's
    /// directory).
    [[nodiscard]] const std::filesystem::path& source_path(std::uint32_t source) const;
    /// The open descriptor this reader maps a payload source through (as `source_path` numbers
    /// them), owned by the reader: what identifies the file the mapping reads (fstat), where its
    /// path may since name another file.
    [[nodiscard]] int source_descriptor(std::uint32_t source) const;
    /// The artifact's declared dimensions, keyed as `family::TextGeometry` names them; empty
    /// for an artifact written without a `geometry` member.
    const std::map<std::string, double>& geometry() const noexcept;
    const std::vector<std::string>& layer_types() const noexcept;
    /// The declared dimensions of the artifact's vision tower, keyed as `family::VisionGeometry`
    /// names them; empty for a text-only artifact and for one written before the member existed.
    const std::map<std::string, double>& vision_geometry() const noexcept;
    const std::map<std::string, double>& dflash_geometry() const noexcept;
    const std::vector<std::int32_t>& dflash_target_layers() const noexcept;
    std::size_t read_direct(std::uint32_t source, std::uint64_t absolute_offset,
                            std::span<std::byte> destination) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::uint64_t instance_id_ = 0;
};

} // namespace sinfer::artifact
