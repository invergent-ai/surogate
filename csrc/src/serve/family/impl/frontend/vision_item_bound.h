#pragma once

#include <cstdint>
#include <string>

namespace sinfer::family {

/// The most merged visual tokens ONE image becomes under an artifact's Qwen-VL pixel processor
/// (frontend/preprocessor_config.json and frontend/video_preprocessor_config.json, read as the
/// frontend reads them), or 0 when either config is absent or belongs to another processor
/// (Gemma, Muse, LFM2-VL). The sequence planner sizes a Qwen-VL tower's encode for it
/// (targets/registry.cpp declared_vision_geometry).
[[nodiscard]] std::uint64_t qwen_vl_largest_image_tokens(const std::string& preprocessor_config_json,
                                                         const std::string& video_preprocessor_config_json);

} // namespace sinfer::family
