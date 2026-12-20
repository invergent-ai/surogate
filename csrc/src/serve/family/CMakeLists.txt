target_sources(sinfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/host_decode.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/host_bank.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/shared_host_copy.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/routed_nvfp4.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/moe/expert_cache.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/moe/banked_experts.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/chat_template.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/digest.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/frontend.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/inkling_json.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/inkling_parse.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/inkling_render.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/qwen4_render.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/mistral_render.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/pixtral_vision.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/inkling_vision.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/media_cache.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/processor.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/lfm2_processor.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/gemma_processor.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/resources.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/tokenizer.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/prefix_identity.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/kv_tier/host_pool.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/kv_tier/keys.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/target_support.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/state/decoder_state.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/state/round_state.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/runtime/visual_scatter.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/vision/bindings.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/vision/control.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/muse_vision.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/muse_vision_ops.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling_vision.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling_vision_ops.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/pixtral_vision.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/pixtral_vision_ops.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/gemma_vision.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/gemma_vision_ops.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/vision_tower.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vision_fp8.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/draft_head.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vision_standalone.cpp)

# GCC contracts a*b+c into an FMA by default on aarch64, and did so differently in the unrolled
# copies of the Gemma / Muse pixel scaling: Muse's two temporal slabs of one still image came out
# one BF16 step apart at a few pixels on a DGX Spark. Keep the arithmetic as written, as the
# Python processors compute it.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/gemma_processor.cpp
    TARGET_DIRECTORY sinfer_engine
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

target_include_directories(sinfer_engine PRIVATE
  ${SERVE_ROOT})
