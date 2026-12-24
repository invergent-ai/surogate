find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)

add_executable(sinfer_adaptive_dflash_test test_adaptive_dflash.cpp)
target_include_directories(sinfer_adaptive_dflash_test PRIVATE ${SERVE_ROOT})
target_compile_options(sinfer_adaptive_dflash_test PRIVATE -UNDEBUG -fno-fast-math)
add_test(NAME sinfer_adaptive_dflash_test COMMAND sinfer_adaptive_dflash_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_adaptive_dflash_test)

add_executable(sinfer_readout_policy_test test_readout_policy.cpp)
target_include_directories(sinfer_readout_policy_test PRIVATE ${SERVE_ROOT})
target_compile_options(sinfer_readout_policy_test PRIVATE -UNDEBUG)
add_test(NAME sinfer_readout_policy_test COMMAND sinfer_readout_policy_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_readout_policy_test)

add_executable(sinfer_lora_slots_test test_lora_slots.cpp)
target_include_directories(sinfer_lora_slots_test PRIVATE ${SERVE_ROOT})
target_link_libraries(sinfer_lora_slots_test PRIVATE Threads::Threads)
target_compile_options(sinfer_lora_slots_test PRIVATE -UNDEBUG)
add_test(NAME sinfer_lora_slots_test COMMAND sinfer_lora_slots_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_lora_slots_test)

add_executable(sinfer_device_footprint_test test_device_footprint.cpp ${SERVE_ROOT}/core/device_footprint.cpp)
target_include_directories(sinfer_device_footprint_test PRIVATE ${SERVE_ROOT} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_device_footprint_test PRIVATE Threads::Threads)
target_link_options(sinfer_device_footprint_test PRIVATE -Wl,--wrap=dlopen -Wl,--wrap=dlsym)
target_compile_options(sinfer_device_footprint_test PRIVATE -UNDEBUG)
add_test(NAME sinfer_device_footprint_test COMMAND sinfer_device_footprint_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_device_footprint_test)

# This target deliberately receives no src/, CUDA, artifact, kernel, or target
# include root. It proves that the installed product headers stand alone.
add_executable(sinfer_public_api_test test_public_api.cpp)
target_include_directories(sinfer_public_api_test PRIVATE ${SERVE_ROOT})
add_test(NAME sinfer_public_api_test COMMAND sinfer_public_api_test)
# It joins the aggregate like every test built by the helper below. It is excluded
# from `all` and was not on the list, so `make serve-test-build` never compiled it
# and ctest reported it Not Run -- the exact failure the helper's comment describes,
# in the one test that predates the helper.
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_public_api_test)

# Metadata validation has no device dependency and must also work in a standalone reader.
add_executable(sinfer_checkpoint_geometry_test test_checkpoint_geometry.cpp)
target_include_directories(sinfer_checkpoint_geometry_test PRIVATE ${SERVE_ROOT})
target_compile_options(sinfer_checkpoint_geometry_test PRIVATE -UNDEBUG -fno-fast-math)
add_test(NAME sinfer_checkpoint_geometry_test COMMAND sinfer_checkpoint_geometry_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_checkpoint_geometry_test)

# Template compatibility is CPU-only and must use this build's patched header.
add_executable(sinfer_jinja_compat_test family/test_jinja_compat.cpp)
target_include_directories(sinfer_jinja_compat_test PRIVATE
  ${minja_SOURCE_DIR}/include ${SINFER_JSON_INCLUDE})
add_test(NAME sinfer_jinja_compat_test COMMAND sinfer_jinja_compat_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_jinja_compat_test)

# The native Qwen4 renderer against the checkpoint's own encoder (encoding_qwen4.py; recorded vectors, not in
# this repository): CPU only, not linked to libsinfer.so. Skips (77) without QWEN4_MODEL_DIR / QWEN4_VECTORS.
add_executable(sinfer_qwen4_frontend_test
  qwen4/test_qwen4_frontend.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_json.cpp
  ${SERVE_ROOT}/family/impl/frontend/qwen4_render.cpp
  ${SERVE_ROOT}/family/impl/frontend/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tok_profile.cpp
  ${SERVE_ROOT}/../tokenizer/unicode.cpp
  ${SERVE_ROOT}/../tokenizer/unicode_data.cpp)
target_include_directories(sinfer_qwen4_frontend_test PRIVATE
  ${SERVE_ROOT} ${SERVE_ROOT}/.. ${SERVE_ROOT}/../tokenizer ${SINFER_JSON_INCLUDE}
  ${SUROGATE_VENDOR_DIR} ${SUROGATE_VENDOR_DIR}/utf8proc ${minja_SOURCE_DIR}/include ${fmt_SOURCE_DIR}/include
  ${CUDAToolkit_INCLUDE_DIRS})
target_compile_definitions(sinfer_qwen4_frontend_test PRIVATE FMT_HEADER_ONLY=1)
target_compile_options(sinfer_qwen4_frontend_test PRIVATE -UNDEBUG)
target_link_libraries(sinfer_qwen4_frontend_test PRIVATE sinfer_text Threads::Threads)
add_test(NAME sinfer_qwen4_frontend_test COMMAND sinfer_qwen4_frontend_test)
set_tests_properties(sinfer_qwen4_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_qwen4_frontend_test)

# The native Mistral (tekken v15, NemoChonk-Nano) renderer and reply reading against vLLM / mistral_common (golden
# vectors, not in this repository): CPU only, not linked to libsinfer.so. Without MISTRAL_TOKENIZER / MISTRAL_GOLDEN
# only the synthetic checks run.
add_executable(sinfer_mistral_frontend_test
  mistral/test_mistral_frontend.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_json.cpp
  ${SERVE_ROOT}/family/impl/frontend/mistral_render.cpp
  ${SERVE_ROOT}/family/impl/frontend/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tok_profile.cpp
  ${SERVE_ROOT}/../tokenizer/unicode.cpp
  ${SERVE_ROOT}/../tokenizer/unicode_data.cpp)
target_include_directories(sinfer_mistral_frontend_test PRIVATE
  ${SERVE_ROOT} ${SERVE_ROOT}/.. ${SERVE_ROOT}/../tokenizer ${SINFER_JSON_INCLUDE}
  ${SUROGATE_VENDOR_DIR} ${SUROGATE_VENDOR_DIR}/utf8proc ${minja_SOURCE_DIR}/include ${fmt_SOURCE_DIR}/include
  ${CUDAToolkit_INCLUDE_DIRS})
target_compile_definitions(sinfer_mistral_frontend_test PRIVATE FMT_HEADER_ONLY=1)
target_compile_options(sinfer_mistral_frontend_test PRIVATE -UNDEBUG)
target_link_libraries(sinfer_mistral_frontend_test PRIVATE sinfer_text Threads::Threads)
add_test(NAME sinfer_mistral_frontend_test COMMAND sinfer_mistral_frontend_test)
set_tests_properties(sinfer_mistral_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_mistral_frontend_test)

# Mistral (Pixtral) images: the [IMG] grid, the cv2 INTER_AREA port and the bf16 payload, the renderer with images and
# vLLM's placeholder scan, against the vectors in mistral/ (gen_mistral_vision.py, vLLM's venv). CPU only, not linked to
# libsinfer.so; the renders need MISTRAL_TOKENIZER (skipped without it).
add_executable(sinfer_mistral_vision_test
  mistral/test_mistral_vision.cpp
  ${SERVE_ROOT}/family/impl/frontend/digest.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_json.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_vision.cpp
  ${SERVE_ROOT}/family/impl/frontend/mistral_render.cpp
  ${SERVE_ROOT}/family/impl/frontend/pixtral_vision.cpp
  ${SERVE_ROOT}/family/impl/frontend/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tok_profile.cpp
  ${SERVE_ROOT}/../tokenizer/unicode.cpp
  ${SERVE_ROOT}/../tokenizer/unicode_data.cpp)
target_include_directories(sinfer_mistral_vision_test PRIVATE
  ${SERVE_ROOT} ${SERVE_ROOT}/.. ${SERVE_ROOT}/../tokenizer ${SINFER_JSON_INCLUDE}
  ${SUROGATE_VENDOR_DIR} ${SUROGATE_VENDOR_DIR}/utf8proc ${minja_SOURCE_DIR}/include ${fmt_SOURCE_DIR}/include
  ${CUDAToolkit_INCLUDE_DIRS})
target_compile_definitions(sinfer_mistral_vision_test PRIVATE FMT_HEADER_ONLY=1
  MISTRAL_VISION_VECTORS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/mistral")
target_compile_options(sinfer_mistral_vision_test PRIVATE -UNDEBUG)
target_link_libraries(sinfer_mistral_vision_test PRIVATE sinfer_text sinfer_media_decode Threads::Threads)
add_test(NAME sinfer_mistral_vision_test COMMAND sinfer_mistral_vision_test)
set_tests_properties(sinfer_mistral_vision_test PROPERTIES SKIP_RETURN_CODE 77)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_mistral_vision_test)

# The native Inkling-2 renderer / output parser against vLLM's own Python (token-exact golden
# vectors, generated by the reference tools; not in this repository). CPU only and deliberately not linked to libsinfer.so: the
# frontend tokenizer and the Inkling sources are compiled in, so it builds in a minute and runs where no device is.
# Skips (77) without INKLING_MODEL_DIR / INKLING_VECTORS.
add_executable(sinfer_inkling_frontend_test
  inkling/test_inkling_frontend.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_json.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_render.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_parse.cpp
  ${SERVE_ROOT}/family/impl/frontend/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tok_profile.cpp
  ${SERVE_ROOT}/../tokenizer/unicode.cpp
  ${SERVE_ROOT}/../tokenizer/unicode_data.cpp)
target_include_directories(sinfer_inkling_frontend_test PRIVATE
  ${SERVE_ROOT} ${SERVE_ROOT}/.. ${SERVE_ROOT}/../tokenizer ${SINFER_JSON_INCLUDE}
  ${SUROGATE_VENDOR_DIR} ${SUROGATE_VENDOR_DIR}/utf8proc ${minja_SOURCE_DIR}/include ${fmt_SOURCE_DIR}/include
  ${CUDAToolkit_INCLUDE_DIRS})
target_compile_definitions(sinfer_inkling_frontend_test PRIVATE FMT_HEADER_ONLY=1)
target_compile_options(sinfer_inkling_frontend_test PRIVATE -UNDEBUG)
target_link_libraries(sinfer_inkling_frontend_test PRIVATE sinfer_text Threads::Threads)
add_test(NAME sinfer_inkling_frontend_test COMMAND sinfer_inkling_frontend_test)
set_tests_properties(sinfer_inkling_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_inkling_frontend_test)

# The Inkling-2 tool-call parser keeps a JSON null null whatever the declared parameter type (vLLM's coercion turned
# it into the string "null" for "string" parameters). CPU only, no vectors: built like the frontend test.
add_executable(sinfer_inkling_tool_nulls_test
  inkling/test_inkling_tool_nulls.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_json.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_render.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_parse.cpp
  ${SERVE_ROOT}/family/impl/frontend/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tok_profile.cpp
  ${SERVE_ROOT}/../tokenizer/unicode.cpp
  ${SERVE_ROOT}/../tokenizer/unicode_data.cpp)
target_include_directories(sinfer_inkling_tool_nulls_test PRIVATE
  ${SERVE_ROOT} ${SERVE_ROOT}/.. ${SERVE_ROOT}/../tokenizer ${SINFER_JSON_INCLUDE}
  ${SUROGATE_VENDOR_DIR} ${SUROGATE_VENDOR_DIR}/utf8proc ${minja_SOURCE_DIR}/include ${fmt_SOURCE_DIR}/include
  ${CUDAToolkit_INCLUDE_DIRS})
target_compile_definitions(sinfer_inkling_tool_nulls_test PRIVATE FMT_HEADER_ONLY=1)
target_compile_options(sinfer_inkling_tool_nulls_test PRIVATE -UNDEBUG)
target_link_libraries(sinfer_inkling_tool_nulls_test PRIVATE sinfer_text Threads::Threads)
add_test(NAME sinfer_inkling_tool_nulls_test COMMAND sinfer_inkling_tool_nulls_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_inkling_tool_nulls_test)

# Inkling-2 image requests (renderer with images, Pillow-faithful decode, the 40 px grid, the
# [4N, 1200] payload) against vision vectors taken from vLLM (vectors/vision). CPU only, same pattern as above plus
# the FFmpeg decoder library. Skips (77) without INKLING_MODEL_DIR / INKLING_VECTORS.
add_executable(sinfer_inkling_vision_test
  inkling/test_inkling_vision.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_json.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_render.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_vision.cpp
  ${SERVE_ROOT}/family/impl/frontend/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tok_profile.cpp
  ${SERVE_ROOT}/../tokenizer/unicode.cpp
  ${SERVE_ROOT}/../tokenizer/unicode_data.cpp)
target_include_directories(sinfer_inkling_vision_test PRIVATE
  ${SERVE_ROOT} ${SERVE_ROOT}/.. ${SERVE_ROOT}/../tokenizer ${SINFER_JSON_INCLUDE}
  ${SUROGATE_VENDOR_DIR} ${SUROGATE_VENDOR_DIR}/utf8proc ${minja_SOURCE_DIR}/include ${fmt_SOURCE_DIR}/include
  ${CUDAToolkit_INCLUDE_DIRS})
target_compile_definitions(sinfer_inkling_vision_test PRIVATE FMT_HEADER_ONLY=1)
target_compile_options(sinfer_inkling_vision_test PRIVATE -UNDEBUG)
target_link_libraries(sinfer_inkling_vision_test PRIVATE sinfer_text sinfer_media_decode Threads::Threads)
add_test(NAME sinfer_inkling_vision_test COMMAND sinfer_inkling_vision_test)
set_tests_properties(sinfer_inkling_vision_test PROPERTIES SKIP_RETURN_CODE 77)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_inkling_vision_test)
# The same sources: Inkling-2 streaming (inkling::StreamParser) -- the concatenated deltas equal the non-streamed
# message for every parser vector, and deltas come as the tokens do. The frontend gate's streaming check.
add_executable(sinfer_inkling_stream_test
  inkling/test_inkling_stream.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_json.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_render.cpp
  ${SERVE_ROOT}/family/impl/frontend/inkling_parse.cpp
  ${SERVE_ROOT}/family/impl/frontend/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tokenizer.cpp
  ${SERVE_ROOT}/../tokenizer/tok_profile.cpp
  ${SERVE_ROOT}/../tokenizer/unicode.cpp
  ${SERVE_ROOT}/../tokenizer/unicode_data.cpp)
target_include_directories(sinfer_inkling_stream_test PRIVATE
  ${SERVE_ROOT} ${SERVE_ROOT}/.. ${SERVE_ROOT}/../tokenizer ${SINFER_JSON_INCLUDE}
  ${SUROGATE_VENDOR_DIR} ${SUROGATE_VENDOR_DIR}/utf8proc ${minja_SOURCE_DIR}/include ${fmt_SOURCE_DIR}/include
  ${CUDAToolkit_INCLUDE_DIRS})
target_compile_definitions(sinfer_inkling_stream_test PRIVATE FMT_HEADER_ONLY=1)
target_compile_options(sinfer_inkling_stream_test PRIVATE -UNDEBUG)
target_link_libraries(sinfer_inkling_stream_test PRIVATE sinfer_text Threads::Threads)
add_test(NAME sinfer_inkling_stream_test COMMAND sinfer_inkling_stream_test)
set_tests_properties(sinfer_inkling_stream_test PROPERTIES SKIP_RETURN_CODE 77)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_inkling_stream_test)

function(sinfer_add_test name)
  cmake_parse_arguments(arg "NEEDS_SOURCE_DIR" "" "SOURCES;LIBRARIES" ${ARGN})
  add_executable(${name} ${arg_SOURCES})
  target_include_directories(${name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${SERVE_ROOT}
    ${SINFER_JSON_INCLUDE}
    ${SUROGATE_VENDOR_DIR}
    ${SUROGATE_VENDOR_DIR}/cpp-httplib
    ${SUROGATE_VENDOR_DIR}/utf8proc
    # Serve headers reach cuda_runtime.h on their own now -- a package header
    # pulls in the KV pool, which pulls in the demand-mapped region. A test that
    # links sinfer_engine rather than sinfer_core does not inherit the toolkit's
    # include path, so give every test target its own.
    ${CUDAToolkit_INCLUDE_DIRS})
  # Every sinfer archive a test names resolves to the one shared library. libsinfer.so
  # holds all of them, and a test that links the archives statically embeds the device
  # code the way the products used to: 132 test binaries at ~450 MB each was 60 GB of
  # build directory, and every link paid for writing it. The LIBRARIES argument is kept
  # as the record of what a test actually uses; anything that is not a sinfer archive
  # (CUDA::cudart, and whatever a test adds later) still links as itself.
  set(test_libraries "")
  foreach(requested IN LISTS arg_LIBRARIES)
    if(requested MATCHES "^sinfer_")
      list(APPEND test_libraries sinfer_shared)
    else()
      list(APPEND test_libraries ${requested})
    endif()
  endforeach()
  if(NOT test_libraries MATCHES "sinfer_shared")
    list(APPEND test_libraries sinfer_shared)
  endif()
  list(REMOVE_DUPLICATES test_libraries)
  target_link_libraries(${name} PRIVATE ${test_libraries})
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE
      SINFER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
      SINFER_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
  endif()
  add_test(NAME ${name} COMMAND ${name})
  # Every test joins one aggregate target. Without it nothing builds these: they are
  # excluded from `all`, so `cmake --build` skips them and ctest then reports "Not Run"
  # for a binary that was never compiled -- which is how six of them came to be broken
  # against renamed symbols without anyone noticing.
  set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS ${name})
  # 77 is this suite's skip convention: a test whose fixture is absent (real
  # weights, tokenizer resources) says so and exits 77. Without this property
  # ctest reads that as a failure, which is how the frontend test came to be
  # reported failing while a serial loop that treated 77 as a skip called it
  # green -- and the test only actually runs under ctest, which supplies the
  # source directory it needs.
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

function(sinfer_add_op_test name)
  sinfer_add_test(${name} ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endfunction()

sinfer_add_op_test(sinfer_sparse_gqa_batch_test SOURCES ops/test_sparse_gqa_batch.cpp LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_mixed_attention_workspace_test SOURCES ops/test_mixed_attention_workspace.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_marlin_fp8_wide_test SOURCES ops/test_marlin_fp8_wide.cpp LIBRARIES sinfer_ops)
# Log-prob scoring on a full device is a DeviceOutOfMemory, not an abort.
sinfer_add_op_test(sinfer_sampled_logprob_oom_test SOURCES ops/test_sampled_logprob_oom.cpp LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_marlin_fused_parent_test SOURCES ops/test_marlin_fused_parent.cpp LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_marlin_moe_reduce_test SOURCES ops/test_marlin_moe_reduce.cpp LIBRARIES sinfer_ops)
# Weight-only NVFP4 (NVFP4_A16): the load-time Marlin rewrite, the dense GEMM at every row-block
# class and the mixture route, against the values the stored words stand for.
sinfer_add_op_test(sinfer_nvfp4_marlin_test SOURCES ops/test_nvfp4_marlin.cpp LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_sparse_moe_fp8_sm90_test SOURCES ops/test_sparse_moe_fp8_sm90.cu LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_ngram_ple_segments_test SOURCES ops/test_ngram_ple_segments.cpp LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_kv_fp4_round_trip_test SOURCES ops/test_kv_fp4_round_trip.cpp LIBRARIES sinfer_ops)
# The opt-in debug dumps' helpers (core/debug_dump.h): environment gating, record and file formats, the
# capture check and the device read-backs. The host part also runs as its own entry, so it reports on hosts
# without a usable GPU (the full test exits 77 there); the binary still needs the CUDA driver library to load.
sinfer_add_op_test(sinfer_debug_dump_test SOURCES test_debug_dump.cpp LIBRARIES sinfer_core CUDA::cudart)
target_compile_options(sinfer_debug_dump_test PRIVATE -UNDEBUG)
add_test(NAME sinfer_debug_dump_host_test COMMAND sinfer_debug_dump_test --host-only)
# Packed FP4 K/V cache (--kv-cache-dtype fp4): the codec exact on round-tripped blocks, and every
# attention route over it bit-identical to BF16 storage of the same values.
sinfer_add_op_test(sinfer_gqa_attention_kv_fp4_test SOURCES ops/test_gqa_attention_kv_fp4.cu LIBRARIES sinfer_ops)
# Inkling-2-Mini hidden-stream ops: tests T1-T5 of the target design.
sinfer_add_op_test(sinfer_inkling_mix_test SOURCES targets/inkling2/test_inkling_mix.cpp LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_inkling_invariance_test SOURCES targets/inkling2/test_inkling_invariance.cpp LIBRARIES sinfer_ops)
# Attention LoRA delta: the tiled shrink / expand kernels bit-identical to the original per-(token, slice) kernels
# (kept in the test as the reference); `--bench` times both. -fmad=false as the op's own source.
sinfer_add_op_test(sinfer_inkling_lora_tiled_test SOURCES targets/inkling2/test_inkling_lora_tiled.cu LIBRARIES sinfer_ops)
set_source_files_properties(targets/inkling2/test_inkling_lora_tiled.cu
  PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>")
# Expert LoRA shrink: the rank-group kernel bit-identical to the original one-warp-per-bank kernel (kept in the test).
sinfer_add_op_test(sinfer_inkling_moe_lora_shrink_test SOURCES targets/inkling2/test_inkling_moe_lora_shrink.cu LIBRARIES sinfer_ops)
set_source_files_properties(targets/inkling2/test_inkling_moe_lora_shrink.cu
  PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
# CUDA graph launch cost by graph shape (plain / PDL / memcpy nodes / split); a bench (exit 77 without a GPU).
sinfer_add_test(sinfer_inkling_graph_launch_bench SOURCES targets/inkling2/bench_graph_launch.cu LIBRARIES CUDA::cudart)
# Critical-path cost of the mix ops in a decode-like PDL graph, reference vs latency-cut kernels (a bench).
sinfer_add_op_test(sinfer_inkling_mix_bench SOURCES targets/inkling2/bench_inkling_mix.cu LIBRARIES sinfer_ops)
# wo GEMM per call in a PDL graph, generic vs narrow kernel (the wo plan's op gate; a bench).
sinfer_add_op_test(sinfer_inkling_wo_bench SOURCES targets/inkling2/bench_wo_narrow.cu LIBRARIES sinfer_ops)
# Inkling-2-Mini DSpark drafter ops vs the Python reference's golden vectors (argument: the
# vector dir with mtp.safetensors).
sinfer_add_op_test(sinfer_dspark_test SOURCES targets/inkling2/test_dspark.cpp
  ${SERVE_ROOT}/targets/inkling2/impl/dspark.cpp LIBRARIES sinfer_ops sinfer_inkling_attention)
# The draft attention of a block that ends past the sequence capacity reads only keys below it (the
# cudaErrorIllegalAddress when a sequence decodes to the capacity: query rows at anchor + 7 read the block-table entry
# one past the row).
sinfer_add_op_test(sinfer_dspark_context_end_test SOURCES targets/inkling2/test_dspark_context_end.cpp
  LIBRARIES sinfer_ops sinfer_inkling_attention)
# Inkling-2-Mini's mixture: quantisers bit-exact, SiTU, router, MoE vs a host
# pipeline, width invariance, capture rows, expert LoRA (the mixture design, section 9).
sinfer_add_op_test(sinfer_inkling_moe_test SOURCES ops/test_inkling_moe.cpp LIBRARIES sinfer_ops)

function(sinfer_add_linear_test name source)
  sinfer_add_op_test(${name}
    SOURCES ${source}
            ops/linear/linear_test_common.cpp
    LIBRARIES sinfer_ops)
endfunction()

function(sinfer_add_fused_linear_test name source common)
  sinfer_add_op_test(${name}
    SOURCES ${source} ${common}
    LIBRARIES sinfer_ops)
endfunction()

# Artifact framing and model-independent runtime contracts.
sinfer_add_test(sinfer_checkpoint_identity_test SOURCES test_checkpoint_identity.cpp)
target_compile_options(sinfer_checkpoint_identity_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_checkpoint_workspace_test SOURCES test_checkpoint_workspace.cpp)
target_compile_options(sinfer_checkpoint_workspace_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_qwen4exp_mtp_workspace_test SOURCES test_qwen4exp_mtp_workspace.cpp)
target_compile_options(sinfer_qwen4exp_mtp_workspace_test PRIVATE -UNDEBUG)
# The host-copy file protocol behind one shared n-gram table per host (no GPU): per-user directory,
# completion trailer, identity from the open descriptor, last holder removes, refusals.
sinfer_add_test(sinfer_shared_host_copy_test SOURCES test_shared_host_copy.cpp)
target_compile_options(sinfer_shared_host_copy_test PRIVATE -UNDEBUG)
# The NextN head's fold normalises the 4-stream residual with one mean square over all of it
# (the references' flattened pre_fc_norm_hidden), against FP64 joint and per-stream references.
sinfer_add_op_test(sinfer_qwen4exp_mtp_fold_test SOURCES test_qwen4exp_mtp_fold.cpp LIBRARIES sinfer_ops)
# The CUDA Graph allowance of a plan armed for adapters: both round flavors without a draft
# head, MTP's bound unchanged.
sinfer_add_test(sinfer_lora_graph_plan_test SOURCES test_lora_graph_plan.cpp)
target_compile_options(sinfer_lora_graph_plan_test PRIVATE -UNDEBUG)
# Every serving shape of the windowed targets plans and finalizes affinely under
# --kv-capacity auto (and as a pipeline stage), and the curve's minimum holds one full request + its window
# charge. Needs a device context only; artifacts by --inkling / --gemma3 (77 without them).
sinfer_add_test(sinfer_kv_capacity_shapes_test SOURCES test_kv_capacity_shapes.cpp)
target_compile_options(sinfer_kv_capacity_shapes_test PRIVATE -UNDEBUG)
add_executable(sinfer_radix_prefix_cache_test test_radix_prefix_cache.cpp)
target_include_directories(sinfer_radix_prefix_cache_test PRIVATE ${SERVE_ROOT})
target_compile_options(sinfer_radix_prefix_cache_test PRIVATE -UNDEBUG)
add_test(NAME sinfer_radix_prefix_cache_test COMMAND sinfer_radix_prefix_cache_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_radix_prefix_cache_test)
add_executable(sinfer_routing_rows_test test_routing_rows.cpp)
target_include_directories(sinfer_routing_rows_test PRIVATE ${SERVE_ROOT})
add_test(NAME sinfer_routing_rows_test COMMAND sinfer_routing_rows_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_routing_rows_test)
sinfer_add_test(sinfer_prefix_image_test SOURCES test_prefix_image.cpp)
target_compile_options(sinfer_prefix_image_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_embedding_request_test SOURCES encoder/test_embedding_request.cpp)

sinfer_add_test(sinfer_artifact_reader_test
  SOURCES test_sinfer_artifact_reader.cpp
  LIBRARIES sinfer_artifact)
sinfer_add_test(sinfer_artifact_materialization_test
  SOURCES test_artifact_materialization.cpp
  LIBRARIES sinfer_artifact)
# Inkling-2: the MXFP8 / FP8 1x128 formats; with INKLING2_ARTIFACT, the converted artifact.
sinfer_add_test(sinfer_inkling2_artifact_formats_test
  SOURCES test_inkling2_artifact_formats.cpp
  LIBRARIES sinfer_artifact)
sinfer_add_test(sinfer_inkling2_bindings_test
  SOURCES test_inkling2_bindings.cpp ${SERVE_ROOT}/targets/inkling2/impl/load/bindings.cpp
  LIBRARIES sinfer_artifact)
# NemoChonk-Nano: what each pipeline stage keeps on its device (artifact checks with NEMOCHONK_ARTIFACT).
sinfer_add_test(sinfer_nemochonk_bindings_test
  SOURCES test_nemochonk_bindings.cpp ${SERVE_ROOT}/targets/nemochonk/impl/load/bindings.cpp
  LIBRARIES sinfer_engine sinfer_artifact)
# NemoChonk-Nano routed-expert adapters on a GPU: the raw up projection and the expert LoRA deltas (skips without a GPU).
sinfer_add_test(sinfer_nemochonk_expert_lora_test
  SOURCES test_nemochonk_expert_lora.cpp
  LIBRARIES sinfer_engine CUDA::cudart)
# Inkling-2 decision adapter: the host heads against the System 1.5 reference (arguments: adapter dir, fixture dir).
sinfer_add_test(sinfer_inkling2_decision_heads_test
  SOURCES test_inkling2_decision_heads.cpp
  LIBRARIES sinfer_engine)
sinfer_add_test(sinfer_inkling2_decision_parity
  SOURCES test_inkling2_decision_parity.cpp
  LIBRARIES sinfer_engine sinfer_artifact)
# Compile-only check of the same sources (no link, no CUDA objects): fits the SMALL build queue.
add_library(sinfer_inkling2_load_check OBJECT EXCLUDE_FROM_ALL
  test_inkling2_bindings.cpp test_inkling2_artifact_formats.cpp
  ${SERVE_ROOT}/targets/inkling2/impl/load/bindings.cpp)
target_include_directories(sinfer_inkling2_load_check PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${SERVE_ROOT} ${SINFER_JSON_INCLUDE} ${SUROGATE_VENDOR_DIR}
  ${CUDAToolkit_INCLUDE_DIRS})
# surogate vendor patch (csrc/src/serve/PATCHES.md): the media-decode test
# exercises real FFmpeg decoding and cannot pass against the stub.
if(SINFER_ENABLE_FFMPEG)
  sinfer_add_test(sinfer_media_decode_test
    SOURCES test_media_decode.cpp
    LIBRARIES sinfer_media_decode)
endif()
sinfer_add_test(sinfer_device_test       SOURCES test_device.cpp)
sinfer_add_test(sinfer_executor_failure_lock_test SOURCES test_executor_failure_lock.cpp LIBRARIES sinfer_engine)
sinfer_add_test(sinfer_media_network_policy_test SOURCES test_media_network_policy.cpp)
sinfer_add_test(sinfer_media_ipv6_test SOURCES test_media_ipv6.cpp LIBRARIES sinfer_media_acquire)
sinfer_add_test(sinfer_pipeline_staging_test SOURCES test_pipeline_staging.cpp)
sinfer_add_test(sinfer_dflash_admission_test SOURCES test_dflash_admission.cpp
  LIBRARIES sinfer_engine ${CMAKE_DL_LIBS})
sinfer_add_test(sinfer_elastic_kv_rollback_test SOURCES test_elastic_kv_rollback.cpp
  LIBRARIES ${CMAKE_DL_LIBS})
sinfer_add_test(sinfer_elastic_kv_device_gate_test SOURCES test_elastic_kv_device_gate.cpp
  LIBRARIES ${CMAKE_DL_LIBS})
sinfer_add_test(sinfer_decode_graph_test SOURCES test_decode_graph.cpp)
sinfer_add_test(sinfer_tensor_test       SOURCES test_tensor.cpp)
sinfer_add_test(sinfer_arena_test        SOURCES test_arena.cpp)
sinfer_add_test(sinfer_request_memory_test SOURCES test_request_memory.cpp)
sinfer_add_test(sinfer_admission_policy_test SOURCES test_admission_policy.cpp)
sinfer_add_test(sinfer_model_device_budget_test SOURCES test_model_device_budget.cpp)
target_compile_options(sinfer_model_device_budget_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_model_scheduler_test SOURCES test_model_scheduler.cpp LIBRARIES sinfer_serve)
target_compile_options(sinfer_model_scheduler_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_model_wake_http_test SOURCES test_model_wake_http.cpp LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_model_routing_http_test SOURCES test_model_routing_http.cpp LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_lora_admin_http_test SOURCES test_lora_admin_http.cpp LIBRARIES sinfer_serve)
target_compile_options(sinfer_lora_admin_http_test PRIVATE -UNDEBUG)
target_compile_options(sinfer_model_routing_http_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_shutdown_http_test SOURCES test_shutdown_http.cpp LIBRARIES sinfer_serve)
# TCP_NODELAY on the HTTP servers: socket options and keep-alive timing, no model or GPU.
sinfer_add_test(sinfer_http_nodelay_test SOURCES test_http_nodelay.cpp LIBRARIES sinfer_serve)
target_compile_options(sinfer_http_nodelay_test PRIVATE -UNDEBUG)
target_compile_options(sinfer_shutdown_http_test PRIVATE -UNDEBUG)
target_compile_options(sinfer_model_wake_http_test PRIVATE -UNDEBUG)
# The connection backlog is not bounded by the serving capacity, so a burst of
# rollouts cannot get a weight update's connection closed. No model or GPU.
sinfer_add_test(sinfer_http_pool_capacity_test SOURCES test_http_pool_capacity.cpp
                LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_http_admission_test SOURCES test_http_admission.cpp LIBRARIES sinfer_serve)
target_compile_options(sinfer_http_admission_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_transient_slots_test SOURCES test_transient_slots.cpp)
target_compile_options(sinfer_transient_slots_test PRIVATE -UNDEBUG)
target_compile_options(sinfer_http_pool_capacity_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_pipeline_partition_test SOURCES test_pipeline_partition.cpp)
sinfer_add_test(sinfer_pipeline_kv_test SOURCES test_pipeline_kv.cpp)
target_compile_options(sinfer_pipeline_kv_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_pipeline_schedule_test SOURCES test_pipeline_schedule.cpp)
sinfer_add_test(sinfer_pipeline_prefill_sample_test SOURCES test_pipeline_prefill_sample.cpp)
target_compile_options(sinfer_pipeline_prefill_sample_test PRIVATE -UNDEBUG)
target_compile_options(sinfer_pipeline_schedule_test PRIVATE -UNDEBUG)
sinfer_add_op_test(sinfer_bounded_expert_cache_test SOURCES ops/test_bounded_expert_cache.cpp LIBRARIES sinfer_ops)
foreach(mode handshake callback)
  add_test(NAME sinfer_cpu_split_${mode}_test COMMAND sinfer_bounded_expert_cache_test)
  set_tests_properties(sinfer_cpu_split_${mode}_test PROPERTIES
    ENVIRONMENT "SUROGATE_TEST_CPU_SPLIT=1;SUROGATE_CPU_EXPERT_THREADS=8"
    TIMEOUT 120 SKIP_RETURN_CODE 77)
endforeach()
set_property(TEST sinfer_cpu_split_callback_test APPEND PROPERTY
  ENVIRONMENT "SUROGATE_SERVE_NO_MEMOP_HANDSHAKE=1")
target_compile_options(sinfer_pipeline_partition_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_multi_device_test SOURCES test_multi_device.cpp LIBRARIES sinfer_serve)
target_compile_options(sinfer_multi_device_test PRIVATE -UNDEBUG)
set_tests_properties(sinfer_multi_device_test PROPERTIES SKIP_RETURN_CODE 77)

sinfer_add_test(sinfer_high_concurrency_test
  SOURCES test_high_concurrency.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_high_concurrency_test PRIVATE -UNDEBUG)
set_tests_properties(sinfer_high_concurrency_test PROPERTIES SKIP_RETURN_CODE 77)

sinfer_add_test(sinfer_kv_capacity_test SOURCES test_kv_capacity.cpp)
sinfer_add_test(sinfer_cuda_visibility_test
  SOURCES test_cuda_visibility.cpp
  LIBRARIES sinfer_product_cuda_visibility)
sinfer_add_test(sinfer_sampling_defaults_test
  SOURCES test_sampling_defaults.cpp
  LIBRARIES sinfer_engine sinfer_serve)
sinfer_add_test(sinfer_reply_phase_test
  SOURCES test_reply_phase.cpp
  LIBRARIES sinfer_engine sinfer_serve)
# The reply-phase vocabulary on Inkling-2's own tokenizer files. CPU; skips (77) without INKLING_MODEL_DIR.
sinfer_add_test(sinfer_reply_phase_inkling_test
  SOURCES inkling/test_reply_phase_inkling.cpp
  LIBRARIES sinfer_serve sinfer_engine sinfer_core)
target_include_directories(sinfer_reply_phase_inkling_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)
sinfer_add_test(sinfer_kv_cache_test
  SOURCES test_kv_cache.cpp
  LIBRARIES sinfer_core)
sinfer_add_test(sinfer_kv_admission_test
  SOURCES test_kv_admission.cpp
  LIBRARIES sinfer_core)
# Window-bounded KV pages: the host-only page manager; needs no device. Header-only
# (core/kv_window_pages.h), so it links nothing and builds in seconds without libsinfer.so.
add_executable(sinfer_kv_window_pages_test test_kv_window_pages.cpp)
target_include_directories(sinfer_kv_window_pages_test PRIVATE ${SERVE_ROOT})
target_compile_options(sinfer_kv_window_pages_test PRIVATE -UNDEBUG)
add_test(NAME sinfer_kv_window_pages_test COMMAND sinfer_kv_window_pages_test)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_kv_window_pages_test)
# The pool's window class on a device (exits 77 without one).
sinfer_add_test(sinfer_kv_window_pool_test
  SOURCES test_kv_window_pool.cpp
  LIBRARIES sinfer_core)
sinfer_add_test(sinfer_elastic_kv_region_test
  SOURCES test_elastic_kv_region.cpp
  LIBRARIES sinfer_core)
sinfer_add_test(sinfer_prefill_graph_reach_test
  SOURCES test_prefill_graph_reach.cpp
  LIBRARIES sinfer_core)
sinfer_add_op_test(sinfer_prefill_graph_budget_test
  SOURCES test_prefill_graph_budget.cpp
  LIBRARIES sinfer_ops)
sinfer_add_test(sinfer_state_store_test
  SOURCES test_state_store.cpp
  LIBRARIES sinfer_core)
sinfer_add_test(sinfer_gdn_replay_records_test
  SOURCES test_gdn_replay_records.cpp
  LIBRARIES sinfer_core)
set_tests_properties(
  sinfer_artifact_materialization_test
  sinfer_device_test
  sinfer_decode_graph_test
  sinfer_arena_test
  sinfer_request_memory_test
  sinfer_kv_cache_test
  sinfer_state_store_test
  PROPERTIES SKIP_RETURN_CODE 77)
# Family frontend and one opt-in real-artifact prefix/MTP integration test.
sinfer_add_test(sinfer_family_frontend_test
  SOURCES family/test_frontend.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES sinfer_engine sinfer_core)
target_include_directories(sinfer_family_frontend_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)
add_test(NAME sinfer_bounded_stream_test COMMAND sinfer_family_frontend_test --bounded-stream)
# Prompt-render parity with vLLM: request bodies through the serving layer against the
# prompts vLLM renders for them (fixtures/frontend/prompt_parity). No checkpoint: the
# tokenizer is a byte-level one the test builds.
sinfer_add_test(sinfer_prompt_parity_test
  SOURCES family/test_prompt_parity.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES sinfer_serve sinfer_engine sinfer_core)
target_include_directories(sinfer_prompt_parity_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)
# The Inkling-2 path through the serving layer (raw-chat parse, translate, Frontend detection,
# render, count, reply bytes) against vLLM's vectors. CPU; skips (77) without INKLING_MODEL_DIR / INKLING_VECTORS.
sinfer_add_test(sinfer_inkling_wiring_test
  SOURCES inkling/test_inkling_wiring.cpp
  LIBRARIES sinfer_serve sinfer_engine sinfer_core)
target_include_directories(sinfer_inkling_wiring_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)
# Inkling-2 image requests through the serving layer (raw-chat image collection, translate's
# acquisition) and Frontend::prepare / count_tokens (vision on / off) against the vision vectors. CPU; skips (77)
# without INKLING_MODEL_DIR / INKLING_VECTORS.
sinfer_add_test(sinfer_inkling_vision_wiring_test
  SOURCES inkling/test_inkling_vision_wiring.cpp
  LIBRARIES sinfer_serve sinfer_engine sinfer_core)
target_include_directories(sinfer_inkling_vision_wiring_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)
# Mistral (Pixtral) image requests through the strict chat parser, translate (acquisition of data: URLs) and
# Frontend::prepare / count_tokens against the vectors in mistral/ (gen_mistral_vision.py). CPU; skips (77) without
# MISTRAL_TOKENIZER.
sinfer_add_test(sinfer_mistral_vision_wiring_test
  SOURCES mistral/test_mistral_vision_wiring.cpp
  LIBRARIES sinfer_serve sinfer_engine sinfer_core)
target_include_directories(sinfer_mistral_vision_wiring_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)
target_compile_definitions(sinfer_mistral_vision_wiring_test PRIVATE
  MISTRAL_VISION_VECTORS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/mistral")
# The tokenizer_config.json chat-template contract: three JSON strings and no
# tokenizer, so it runs where sinfer_family_frontend_test skips.
sinfer_add_test(sinfer_family_pretokenizer_digits_test
  SOURCES family/test_pretokenizer_digits.cpp
  LIBRARIES sinfer_engine sinfer_core)
sinfer_add_test(sinfer_family_bpe_merges_test
  SOURCES family/test_bpe_merges.cpp LIBRARIES sinfer_engine)
set_tests_properties(sinfer_family_bpe_merges_test PROPERTIES TIMEOUT 30)
target_include_directories(sinfer_family_pretokenizer_digits_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)

sinfer_add_test(sinfer_family_tokenizer_config_test
  SOURCES family/test_tokenizer_config.cpp
  LIBRARIES sinfer_engine sinfer_core)
sinfer_add_test(sinfer_added_token_matching_test
  SOURCES family/test_added_token_matching.cpp
  LIBRARIES sinfer_engine sinfer_core)
target_include_directories(sinfer_added_token_matching_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../..)
target_compile_options(sinfer_added_token_matching_test PRIVATE -UNDEBUG)
target_include_directories(sinfer_family_tokenizer_config_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)
sinfer_add_test(sinfer_family_runtime_mechanisms_test
  SOURCES family/test_runtime_mechanisms.cpp
  LIBRARIES sinfer_engine sinfer_core)
sinfer_add_test(sinfer_qwen3_5_prefix_real_test
  SOURCES targets/qwen3_5/test_engine_prefix_real.cpp
  LIBRARIES sinfer_engine)
set_tests_properties(sinfer_qwen3_5_prefix_real_test PROPERTIES SKIP_RETURN_CODE 77)
# surogate: 4B prefix/rewrite-checkpoint exercise, run in both checkpoint
# modes — the "defer" registration is the gate for defaulting
# SUROGATE_SERVE_DEFER_REWRITE_CHECKPOINT on (PATCHES.md #24).
# surogate: byte-exact host verification of the derived FP8/NVFP4 planes
# (PATCHES.md #20/#21/#25) incl the cutlass atom SF layout.
sinfer_add_test(sinfer_lora_store_test
  SOURCES ops/test_lora_store.cpp
  LIBRARIES sinfer_ops)
set_tests_properties(sinfer_lora_store_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_lora_lifecycle_test
  SOURCES test_lora_lifecycle.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_lora_lifecycle_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_target_lora_models_test SOURCES test_target_lora_models.cpp LIBRARIES sinfer_engine CUDA::cudart)
target_compile_options(sinfer_target_lora_models_test PRIVATE -UNDEBUG)
set_tests_properties(sinfer_lora_lifecycle_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_lora_base_rounds_test
  SOURCES test_lora_base_rounds.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_lora_base_rounds_test PRIVATE -UNDEBUG)
set_tests_properties(sinfer_lora_base_rounds_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_lora_kv_auto_test SOURCES test_lora_kv_auto.cpp LIBRARIES sinfer_engine CUDA::cudart)
target_compile_options(sinfer_lora_kv_auto_test PRIVATE -UNDEBUG)
set_tests_properties(sinfer_lora_kv_auto_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_burst_prefix_test SOURCES test_burst_prefix.cpp LIBRARIES sinfer_serve)
target_compile_options(sinfer_burst_prefix_test PRIVATE -UNDEBUG -fno-fast-math)
sinfer_add_test(sinfer_completed_kv_test SOURCES test_completed_kv.cpp LIBRARIES sinfer_engine)
# The host KV tier (--prefix-cache-host-gb): its pool, keys and C back-end table without a GPU, and
# (opt-in, SUROGATE_HOST_KV_TEST_ARTIFACT) spill, background copy and restore on a real model,
# bit-identical to a GPU-resident hit.
sinfer_add_test(sinfer_host_kv_pool_test SOURCES test_host_kv_pool.cpp LIBRARIES sinfer_engine)
target_compile_options(sinfer_host_kv_pool_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_host_kv_tier_test SOURCES test_host_kv_tier.cpp LIBRARIES sinfer_engine CUDA::cudart)
target_compile_options(sinfer_host_kv_tier_test PRIVATE -UNDEBUG)
set_tests_properties(sinfer_host_kv_tier_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_conversation_checkpoints_test SOURCES test_conversation_checkpoints.cpp
  LIBRARIES sinfer_engine CUDA::cudart)
target_compile_options(sinfer_conversation_checkpoints_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_lora_coverage_test
  SOURCES test_lora_coverage.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_lora_coverage_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_lora_extended_test
  SOURCES test_lora_extended.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_lora_extended_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_lora_registry_test
  SOURCES test_lora_registry.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_lora_registry_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_w8_quant_planes_test
  SOURCES ops/test_w8_quant_planes.cpp
  LIBRARIES sinfer_ops)
set_tests_properties(sinfer_w8_quant_planes_test PROPERTIES SKIP_RETURN_CODE 77)
# Pure host: the route selector takes n, k and T and returns a launcher, so this needs no
# device and catches an alignment regression before a checkpoint does.
sinfer_add_test(sinfer_w8_route_selection_test
  SOURCES ops/test_w8_route_selection.cpp
  LIBRARIES sinfer_ops)
sinfer_add_test(sinfer_qwen3_5_4b_prefix_real_test
  SOURCES targets/qwen3_5/test_engine_prefix_real_4b.cpp
  LIBRARIES sinfer_engine)
set_tests_properties(sinfer_qwen3_5_4b_prefix_real_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME sinfer_qwen3_5_4b_prefix_defer_test
  COMMAND sinfer_qwen3_5_4b_prefix_real_test defer)
set_tests_properties(sinfer_qwen3_5_4b_prefix_defer_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_qwen3_5_load_plan_test
  SOURCES targets/qwen3_5/test_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES sinfer_engine)
target_include_directories(sinfer_qwen3_5_load_plan_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/targets/qwen3_5/export)
target_link_libraries(sinfer_qwen3_5_load_plan_test PRIVATE CUDA::cudart)
set_tests_properties(sinfer_qwen3_5_load_plan_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_qwen3_5_moe_real_test
  SOURCES targets/qwen3_5_moe/test_engine_real.cpp
  LIBRARIES sinfer_engine)
set_tests_properties(sinfer_qwen3_5_moe_real_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_qwen3_5_moe_dflash_real_test
  SOURCES targets/qwen3_5_moe/test_engine_dflash_real.cpp
  LIBRARIES sinfer_engine)
set_tests_properties(sinfer_qwen3_5_moe_dflash_real_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_test(sinfer_qwen3_5_moe_dflash_load_plan_test
  SOURCES targets/qwen3_5_moe/test_dflash_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES sinfer_engine)
target_include_directories(sinfer_qwen3_5_moe_dflash_load_plan_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/targets/qwen3_5_moe/export)
target_link_libraries(sinfer_qwen3_5_moe_dflash_load_plan_test PRIVATE CUDA::cudart)
set_tests_properties(sinfer_qwen3_5_moe_dflash_load_plan_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Product protocol contracts.
sinfer_add_test(sinfer_openai_schema_test
  SOURCES test_openai_schema.cpp
  LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_responses_schema_test
  SOURCES test_responses_schema.cpp
  LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_anthropic_schema_test
  SOURCES test_anthropic_schema.cpp
  LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_tool_call_parser_test
  SOURCES test_tool_call_parser.cpp
  LIBRARIES sinfer_serve)
# Tool-call arguments as vLLM 0.31's qwen3_coder parser returns them, against its recorded outputs.
sinfer_add_test(sinfer_vllm_tool_arguments_test
  SOURCES test_vllm_tool_arguments.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES sinfer_serve)
# A finished generation's reasoning, content and tool calls as vLLM 0.31's qwen3 parser returns them, against its
# own results on Surogate3.7 outputs (fixtures/serve/vllm_qwen3_parser).
sinfer_add_test(sinfer_vllm_qwen3_parser_test
  SOURCES test_vllm_qwen3_parser.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES sinfer_serve)
# prompt + max_tokens against the context, decided as vLLM 0.31 decides it (fixtures/serve/vllm_max_tokens), and
# the same refusals over HTTP from a server whose engine is a stand-in (no model, no GPU work).
sinfer_add_test(sinfer_vllm_max_tokens_test
  SOURCES test_vllm_max_tokens.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_serve_options_test
  SOURCES test_serve_options.cpp
  LIBRARIES sinfer_serve)
# --data-parallel routing: replica choice, prefix affinity, bounded load. No model or GPU.
sinfer_add_test(sinfer_replica_router_test
  SOURCES test_replica_router.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_replica_router_test PRIVATE -UNDEBUG)
# --thinking-retention: normalization and matching (a tau2-style re-serialized request), LRU / TTL, tenant and model
# isolation, the context budget. No model or GPU.
sinfer_add_test(sinfer_thinking_retention_test
  SOURCES test_thinking_retention.cpp
  LIBRARIES sinfer_serve)
# --thinking-guard-transition: what the guard writes when it ends a thought (thinking_guard_close.h). No model or GPU.
sinfer_add_test(sinfer_thinking_guard_close_test
  SOURCES test_thinking_guard_close.cpp
  LIBRARIES sinfer_serve)
# --system-prompt-append: the file's text added to parsed messages and to a chat-completions body
# (system_prompt_append.h). No model or GPU.
sinfer_add_test(sinfer_system_prompt_append_test
  SOURCES test_system_prompt_append.cpp
  LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_host_offload_test
  SOURCES test_host_offload.cpp
  LIBRARIES sinfer_engine CUDA::cudart)
sinfer_add_test(sinfer_derived_plane_lifetime_test
  SOURCES test_derived_plane_lifetime.cpp
  LIBRARIES sinfer_engine CUDA::cudart)
sinfer_add_test(sinfer_cutlass_streamk_devices_test
  SOURCES test_cutlass_streamk_devices.cpp
  LIBRARIES sinfer_engine CUDA::cudart)
sinfer_add_test(sinfer_cli_options_test
  SOURCES test_cli_options.cpp ${SERVE_ROOT}/cli/options.cpp
  LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_output_parsers_test
  SOURCES test_output_parsers.cpp
  LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_request_log_test
  SOURCES test_request_log.cpp
  LIBRARIES sinfer_serve)
sinfer_add_test(sinfer_http_error_handler_test
  SOURCES test_http_error_handler.cpp
  LIBRARIES sinfer_serve)
target_include_directories(sinfer_http_error_handler_test PRIVATE
  ${SUROGATE_VENDOR_DIR}/cpp-httplib)
sinfer_add_test(sinfer_bench_support_test
  SOURCES test_sinfer_bench_support.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/bench/targets/qwen3_5/sinfer_bench_support.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES sinfer_engine)
target_include_directories(sinfer_bench_support_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/bench/targets/qwen3_5)

# The encoder CLI: one sequence in, one vector out. Not a ctest — it needs an
# artifact — but built beside the tests so it stays compiling.
add_executable(sinfer_embed_cli encoder/embed_cli.cpp)
target_include_directories(sinfer_embed_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${SERVE_ROOT})
target_link_libraries(sinfer_embed_cli PRIVATE sinfer_shared)

# The host kernels: no GPU and no artifact, so this one is a real ctest.
sinfer_add_op_test(sinfer_cpu_ops_test
  SOURCES encoder/test_cpu_ops.cpp
  LIBRARIES sinfer_encoder)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sinfer_cpu_ops_test PRIVATE OpenMP::OpenMP_CXX)
endif()
add_test(NAME sinfer_cpu_ops_limited_team_test COMMAND sinfer_cpu_ops_test)
set_tests_properties(sinfer_cpu_ops_limited_team_test PROPERTIES ENVIRONMENT "OMP_THREAD_LIMIT=1")
add_test(NAME sinfer_cpu_ops_dynamic_team_test COMMAND sinfer_cpu_ops_test)
set_tests_properties(sinfer_cpu_ops_dynamic_team_test PROPERTIES
  ENVIRONMENT "OMP_THREAD_LIMIT=2;OMP_DYNAMIC=TRUE")

add_executable(sinfer_cpu_embed_cli encoder/cpu_embed_cli.cpp)
target_include_directories(sinfer_cpu_embed_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${SERVE_ROOT})
target_link_libraries(sinfer_cpu_embed_cli PRIVATE sinfer_shared)

# The /v1/embeddings server moved to the product build as `surogate-embed`
# (csrc/CMakeLists.txt): `surogate serve --embed` execs it, so it is not a test
# fixture. Building it here too would compile the same source twice.

# Shared Op numerical tests. Target-composed schedule tests are registered separately below.
set(sinfer_op_tests
  spark_numerics
  batch_invariant
  add_bias
  gelu
  gelu_mul
  silu_mul
  head_linear
  mean_pool
  encoder_attention
  residual_add
  sigmoid_mul
  rmsnorm
  gated_rmsnorm
  expert_slot_cache
  lora
  qsa_indexer
  glm_indexer
  cpu_expert_compute
  l2norm
  gated_delta_net
  causal_conv1d_silu
  layer_norm
  logit_softcap
  embedding
  argmax
  gdn_gating
  gdn_gating_proj
  rope
  qk_norm_rope
  vision_pos_embed
  vision_attention
  sampling
  scalar
  cast
  scatter
  short_conv
  position)
foreach(op IN LISTS sinfer_op_tests)
  sinfer_add_op_test(sinfer_${op}_test
    SOURCES ops/test_${op}.cpp
    LIBRARIES sinfer_ops)
endforeach()

# Stateful, fused, and exact-shape Ops remain central even when the current implementation domain
# is one checkpoint/device.
sinfer_add_op_test(sinfer_gqa_attention_test
  SOURCES ops/test_gqa_attention.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_bidirectional_gqa_attention_test
  SOURCES ops/test_bidirectional_gqa_attention.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_gqa_long_context_test
  SOURCES ops/test_gqa_long_context.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_swa_test
  SOURCES ops/test_swa.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_kv_cache_append_prefix_test
  SOURCES ops/test_kv_cache_append_prefix.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_prepare_masked_block_test
  SOURCES ops/test_prepare_masked_block.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_dflash2_test
  SOURCES ops/test_dflash2.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_kimi_delta_net_test
  SOURCES ops/test_kimi_delta_net.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_manifold_hyper_connection_test
  SOURCES ops/test_manifold_hyper_connection.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_hyper_connection_test
  SOURCES ops/test_hyper_connection.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_sparse_moe_test
    SOURCES ops/test_sparse_moe.cpp
    LIBRARIES sinfer_ops)
# Routed-expert LoRA beside a native (BF16) shared expert, Qwen4's mixture: a zero adapter is a base
# round bit for bit on the W4A4 and W4A16 routes, a random one matches an FP64 reference of
# W + scale * B A. `--artifact PATH --layer N` runs it on a converted artifact's layer.
sinfer_add_op_test(sinfer_sparse_moe_routed_lora_test
    SOURCES ops/test_sparse_moe_routed_lora.cpp
    LIBRARIES sinfer_ops sinfer_artifact)
# Random adapters on qwen4exp's attention (q / k / v / gate / o) and gated-delta-net (in_proj_qkv /
# z / a / b, out_proj) projections at Qwen4-35B-A3B's shapes, bound by the serving binders, against
# an FP64 reference of the PEFT modules. `--artifact PATH` runs it on a converted artifact's layers.
sinfer_add_op_test(sinfer_qwen4exp_lora_projection_test
    SOURCES ops/test_qwen4exp_lora_projections.cpp
    LIBRARIES sinfer_ops sinfer_artifact)
# The router's top-k on NaN logits, which once selected expert id 0x7fffffff (an illegal address
# in every consumer), and on finite ones, which must select the reference top-k exactly.
sinfer_add_op_test(sinfer_sparse_moe_route_test
    SOURCES ops/test_sparse_moe_route.cu
    LIBRARIES sinfer_ops)
# The routed GGML pair a Gemma 4 GGUF actually holds -- a K-quant gate/up beside a Q8_0 down --
# against the small-T slices that served it before it had prefill kernels. Registered twice so
# both prefill routes are covered: the default int8 tensor-core one and, with the veto set, the
# BF16-activation one, which is the tighter comparison.
sinfer_add_op_test(sinfer_sparse_moe_ggml_prefill_test
    SOURCES ops/test_sparse_moe_ggml_prefill.cpp
    LIBRARIES sinfer_ops)
add_test(NAME sinfer_sparse_moe_ggml_prefill_bf16_test
    COMMAND sinfer_sparse_moe_ggml_prefill_test)
set_tests_properties(sinfer_sparse_moe_ggml_prefill_bf16_test PROPERTIES
    SKIP_RETURN_CODE 77 ENVIRONMENT "SUROGATE_SERVE_MOE_INT8=0")
# Qwen3.5-122B's mixture through the W8 profile its MTP block's experts are converted to.
add_test(NAME sinfer_sparse_moe_qwen35_122b_test COMMAND sinfer_sparse_moe_test --qwen35-122b)
set_tests_properties(sinfer_sparse_moe_qwen35_122b_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME sinfer_sparse_moe_nvfp4_small_t_test COMMAND sinfer_sparse_moe_test --nvfp4-small-t)
set_tests_properties(sinfer_sparse_moe_nvfp4_small_t_test PROPERTIES
    SKIP_RETURN_CODE 77 ENVIRONMENT "SUROGATE_SERVE_MOE_TRTLLM_MIN=16")
# The prefill route's scan and gather with every warp but a block's first held back
# (SUROGATE_SERVE_FAULT_MOE_WARP_SKEW_NS): each once replaced block-shared state without a barrier,
# so a rare lagging warp corrupted its prefill round. The W8 pair against the oracle, and Gemma 4's
# own geometry on the BF16-gather route against its small-T slices.
add_test(NAME sinfer_sparse_moe_prefill_warp_skew_test
    COMMAND sinfer_sparse_moe_test --prefill-warp-skew)
set_tests_properties(sinfer_sparse_moe_prefill_warp_skew_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME sinfer_sparse_moe_ggml_prefill_warp_skew_test
    COMMAND sinfer_sparse_moe_ggml_prefill_test)
set_tests_properties(sinfer_sparse_moe_ggml_prefill_warp_skew_test PROPERTIES
    SKIP_RETURN_CODE 77 ENVIRONMENT "SUROGATE_SERVE_MOE_INT8=0;SUROGATE_SERVE_FAULT_MOE_WARP_SKEW_NS=20000")
# SparseMoeRouting::WidthInvariant: a token column computes the same bits at every round width.
add_test(NAME sinfer_sparse_moe_width_invariance_test
    COMMAND sinfer_sparse_moe_test --width-invariance)
set_tests_properties(sinfer_sparse_moe_width_invariance_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME sinfer_sparse_moe_qwen3_vl_235b_test
    COMMAND sinfer_sparse_moe_test --qwen3-vl-235b)
set_tests_properties(sinfer_sparse_moe_qwen3_vl_235b_test PROPERTIES SKIP_RETURN_CODE 77)
sinfer_add_op_test(sinfer_mtp_pack_test
  SOURCES ops/test_mtp_pack.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_mtp_round_test
  SOURCES ops/test_mtp_round.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_speculative_round_test
  SOURCES ops/test_speculative_round.cpp
  LIBRARIES sinfer_ops)
# Verify sampling as a distribution: emitted tokens per column against the exact target distribution.
sinfer_add_op_test(sinfer_speculative_sampling_exact_test
  SOURCES ops/test_speculative_sampling_exact.cpp
  LIBRARIES sinfer_ops)
sinfer_add_linear_test(sinfer_linear_q4_a16_test ops/linear/test_q4_a16.cpp)
sinfer_add_linear_test(sinfer_linear_ggml_k_test ops/linear/ggml/test_ggml_k.cpp)
sinfer_add_linear_test(sinfer_linear_q5_a16_test ops/linear/test_q5_a16.cpp)
sinfer_add_linear_test(sinfer_linear_q6_a16_test ops/linear/test_q6_a16.cpp)
sinfer_add_linear_test(sinfer_linear_w8_a16_test ops/linear/test_w8_a16.cpp)
sinfer_add_test(sinfer_w8_precision_test SOURCES ops/linear/test_w8_precision.cpp LIBRARIES sinfer_ops CUDA::cudart)
sinfer_add_test(sinfer_w8_moe_precision_test SOURCES ops/linear/test_w8_moe_precision.cpp LIBRARIES sinfer_ops CUDA::cudart)
sinfer_add_op_test(sinfer_w8_tail_test SOURCES ops/linear/test_w8_tail.cu LIBRARIES sinfer_ops CUDA::cudart)
# The pipelined and wgmma W8 kernels against the medium-T one, bit for bit; `bench` times them.
sinfer_add_op_test(sinfer_w8_pipelined_test SOURCES ops/linear/test_w8_pipelined.cu LIBRARIES sinfer_ops CUDA::cudart)
# Every W8 launcher against SIMT on two Gemma shapes; `bench n k ...` times them all beside the
# dispatcher's own pick, which is how an unmeasured shape gets its w8_dispatch.cpp entry.
sinfer_add_op_test(sinfer_w8_route_bench
  SOURCES ops/linear/bench_w8_routes.cpp ops/linear/linear_test_common.cpp
  LIBRARIES sinfer_ops CUDA::cudart)
sinfer_add_op_test(sinfer_nvfp4_route_bench
  SOURCES ops/linear/bench_nvfp4_routes.cpp ops/linear/linear_test_common.cpp
  LIBRARIES sinfer_ops CUDA::cudart CUDA::cublasLt)
sinfer_add_linear_test(sinfer_linear_nvfp4_a16_test ops/linear/test_nvfp4_a16.cpp)
sinfer_add_linear_test(sinfer_linear_nvfp4_a4_test ops/linear/test_nvfp4_a4.cpp)
sinfer_add_op_test(sinfer_linear_nvfp4_cublaslt_test SOURCES ops/linear/test_nvfp4_cublaslt.cpp  LIBRARIES sinfer_ops CUDA::cublasLt)
sinfer_add_linear_test(sinfer_linear_fp8_a16_test ops/linear/test_fp8_a16.cpp)
sinfer_add_linear_test(sinfer_linear_fp8_a8_test ops/linear/test_fp8_a8.cpp)
sinfer_add_linear_test(sinfer_linear_fp8_generic_test ops/linear/test_fp8_generic.cpp)
sinfer_add_op_test(sinfer_linear_bf16_a16_test
  SOURCES ops/linear/test_bf16_a16.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_linear_mxfp8_test
  SOURCES ops/linear/test_mxfp8.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_vision_attention_fp8_test
  SOURCES ops/test_vision_attention_fp8.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_checkpoint_projection_test
  SOURCES ops/test_checkpoint_projection.cpp
  LIBRARIES sinfer_ops CUDA::cudart)

sinfer_add_op_test(sinfer_attn_input_proj_test
  SOURCES ops/test_attn_input_proj.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_gdn_input_proj_test
  SOURCES ops/test_gdn_input_proj.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_gdn_input_proj_conv_snapshot_test
  SOURCES ops/test_gdn_input_proj_conv_snapshot.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_gdn_input_proj_conv_record_test
  SOURCES ops/test_gdn_input_proj_conv_record.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_gated_delta_net_replay_record_test
  SOURCES ops/test_gated_delta_net_replay_record.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_gdn_replay_fold_test
  SOURCES ops/test_gdn_replay_fold.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_gdn_deferred_fold_test
  SOURCES ops/test_gdn_deferred_fold.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_kimi_delta_net_replay_test
  SOURCES ops/test_kimi_delta_net_replay.cpp
  LIBRARIES sinfer_ops)
sinfer_add_fused_linear_test(
  sinfer_linear_add_q5_a16_test
  ops/linear_add/test_q5_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
sinfer_add_fused_linear_test(
  sinfer_linear_add_bf16_a16_test
  ops/linear_add/test_bf16_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
sinfer_add_fused_linear_test(
  sinfer_linear_add_w8_a16_test
  ops/linear_add/test_w8_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
sinfer_add_op_test(sinfer_linear_add_nvfp4_test
  SOURCES ops/linear_add/test_nvfp4.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_linear_add_fp8_test
  SOURCES ops/linear_add/test_fp8.cpp
  LIBRARIES sinfer_ops)
sinfer_add_op_test(sinfer_linear_fp8_block_test
  SOURCES ops/linear/fp8_block/test_fp8_block.cpp
  LIBRARIES sinfer_ops)
# The same cases with the narrow tensor-core kernel off (Hopper's GEMV / CUTLASS split at three
# to sixteen tokens) and forced on (the GPUs it is not the default on).
foreach(mma 0 1)
  add_test(NAME sinfer_linear_fp8_block_mma${mma}_test COMMAND sinfer_linear_fp8_block_test)
  set_tests_properties(sinfer_linear_fp8_block_mma${mma}_test PROPERTIES
    ENVIRONMENT "SUROGATE_SERVE_FP8_BLOCK_MMA=${mma}" SKIP_RETURN_CODE 77)
endforeach()
# Hopper's CUTLASS tiles alone, which the DeepGEMM kernel otherwise replaces from 33 tokens.
add_test(NAME sinfer_linear_fp8_block_deepgemm0_test COMMAND sinfer_linear_fp8_block_test)
set_tests_properties(sinfer_linear_fp8_block_deepgemm0_test PROPERTIES
  ENVIRONMENT "SUROGATE_SERVE_FP8_BLOCK_DEEPGEMM=0" SKIP_RETURN_CODE 77)
# DeepGEMM against the CUTLASS tiles per shape (a benchmark, not a ctest; serve-tests builds it).
add_executable(sinfer_fp8_block_gemm_bench ops/linear/fp8_block/bench_fp8_block_gemm.cpp)
target_include_directories(sinfer_fp8_block_gemm_bench PRIVATE ${SERVE_ROOT} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_fp8_block_gemm_bench PRIVATE sinfer_shared CUDA::cudart)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_fp8_block_gemm_bench)
# The sm_12x CUTLASS kernel off (the engine's own tile), and each of its tiles on every case.
add_test(NAME sinfer_linear_fp8_block_sm120_0_test COMMAND sinfer_linear_fp8_block_test)
set_tests_properties(sinfer_linear_fp8_block_sm120_0_test PROPERTIES
  ENVIRONMENT "SUROGATE_SERVE_FP8_BLOCK_SM120=0" SKIP_RETURN_CODE 77)
foreach(tile p32 c32 c64 c128)
  add_test(NAME sinfer_linear_fp8_block_sm120_tile${tile}_test COMMAND sinfer_linear_fp8_block_test)
  set_tests_properties(sinfer_linear_fp8_block_sm120_tile${tile}_test PROPERTIES
    ENVIRONMENT "SUROGATE_SERVE_FP8_BLOCK_SM120_TILE=${tile}" SKIP_RETURN_CODE 77)
endforeach()
# The whole block-FP8 linear route per shape and width, on any GPU (a benchmark, not a ctest).
add_executable(sinfer_fp8_block_linear_bench ops/linear/fp8_block/bench_fp8_block_linear.cpp)
target_include_directories(sinfer_fp8_block_linear_bench PRIVATE ${SERVE_ROOT} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_fp8_block_linear_bench PRIVATE sinfer_shared CUDA::cudart)
set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS sinfer_fp8_block_linear_bench)
sinfer_add_fused_linear_test(
  sinfer_linear_pair_w8_a16_test
  ops/linear_pair/test_w8_a16.cpp
  ops/linear_pair/linear_pair_test_common.cpp)
sinfer_add_fused_linear_test(
  sinfer_linear_swiglu_q4_a16_test
  ops/linear_swiglu/test_q4_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
sinfer_add_fused_linear_test(
  sinfer_linear_swiglu_w8_a16_test
  ops/linear_swiglu/test_w8_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
sinfer_add_fused_linear_test(
  sinfer_linear_swiglu_w8_delta_test
  ops/linear_swiglu/test_w8_preactivation_delta.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
sinfer_add_fused_linear_test(
  sinfer_linear_swiglu_nvfp4_test
  ops/linear_swiglu/test_nvfp4.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
sinfer_add_fused_linear_test(
  sinfer_linear_swiglu_fp8_test
  ops/linear_swiglu/test_fp8.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)

sinfer_add_test(sinfer_qwen3_5_visual_scatter_test
  SOURCES targets/qwen3_5/test_visual_scatter.cpp
  LIBRARIES sinfer_engine sinfer_core)
set_tests_properties(sinfer_qwen3_5_visual_scatter_test PROPERTIES SKIP_RETURN_CODE 77)

# These tests deliberately compile against the exact target's internal contracts; the target does
# not export impl/ to ordinary consumers.
set(sinfer_qwen3_5_internal_tests
  sinfer_qwen3_5_visual_scatter_test)
foreach(test_target IN LISTS sinfer_qwen3_5_internal_tests)
  target_include_directories(${test_target} PRIVATE
    ${SERVE_ROOT}/targets/qwen3_5/impl
    ${SERVE_ROOT}/targets/qwen3_5/export
    ${SERVE_ROOT}/family/export)
endforeach()


sinfer_add_test(sinfer_thought_budget_test
  SOURCES test_thought_budget.cpp
  LIBRARIES sinfer_engine)
target_compile_options(sinfer_thought_budget_test PRIVATE -UNDEBUG)
sinfer_add_test(sinfer_tenant_prefix_scope_test
  SOURCES test_tenant_prefix_scope.cpp
  LIBRARIES sinfer_engine)
target_compile_options(sinfer_tenant_prefix_scope_test PRIVATE -UNDEBUG)

sinfer_add_test(sinfer_json_constraint_test
  SOURCES test_json_constraint.cpp
  LIBRARIES sinfer_engine)
target_compile_options(sinfer_json_constraint_test PRIVATE -UNDEBUG)

sinfer_add_test(sinfer_tool_constraints_test
  SOURCES test_tool_constraints.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_tool_constraints_test PRIVATE -UNDEBUG)


sinfer_add_test(sinfer_parallel_decoding_test
  SOURCES test_parallel_decoding.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_parallel_decoding_test PRIVATE -UNDEBUG -fno-fast-math)

sinfer_add_test(sinfer_decisions_test
  SOURCES test_decisions.cpp
  LIBRARIES sinfer_serve)
# -ffp-contract=off: the test's own copy of the pre-temperature readout must round as decisions_schema.cpp does
# (built with it, see the root CMakeLists); GCC on aarch64 otherwise fuses its a*b+c into FMAs and the copy's last
# bits differ from the library's on a DGX Spark.
target_compile_options(sinfer_decisions_test PRIVATE -UNDEBUG -fno-fast-math -ffp-contract=off)

# Decisions v1 is stable: prompts and answers pinned against fixtures/serve/decisions_v1.
sinfer_add_test(sinfer_decisions_v1_test
  NEEDS_SOURCE_DIR
  SOURCES test_decisions_v1.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_decisions_v1_test PRIVATE -UNDEBUG -fno-fast-math)

# Decisions thinking (decisions_thinking.h): model-free, and held to the v1 golden set's messages.
sinfer_add_test(sinfer_decisions_thinking_test
  NEEDS_SOURCE_DIR
  SOURCES test_decisions_thinking.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_decisions_thinking_test PRIVATE -UNDEBUG -fno-fast-math)

# Decisions option-order averaging (decisions_schema.h): model-free, and held to the v1 golden set.
sinfer_add_test(sinfer_decisions_order_averaging_test
  NEEDS_SOURCE_DIR
  SOURCES test_decisions_order_averaging.cpp
  LIBRARIES sinfer_serve)
target_compile_options(sinfer_decisions_order_averaging_test PRIVATE -UNDEBUG -fno-fast-math)

# The thinking prompt on Gemma 4's own template and tokenizer (CPU); skipped without them.
sinfer_add_test(sinfer_decisions_thinking_gemma4_test
  SOURCES test_decisions_thinking_gemma4.cpp
  LIBRARIES sinfer_serve sinfer_engine)
target_include_directories(sinfer_decisions_thinking_gemma4_test PRIVATE
  ${SERVE_ROOT}/family/export
  ${SERVE_ROOT}/family/impl)
target_compile_options(sinfer_decisions_thinking_gemma4_test PRIVATE -UNDEBUG)

sinfer_add_test(sinfer_candidate_readout_test
  SOURCES test_candidate_readout.cpp
  LIBRARIES sinfer_engine)
target_compile_options(sinfer_candidate_readout_test PRIVATE -UNDEBUG -fno-fast-math)

sinfer_add_test(sinfer_dflash_readout_test
  SOURCES test_dflash_readout.cpp
  LIBRARIES sinfer_engine)
target_compile_options(sinfer_dflash_readout_test PRIVATE -UNDEBUG -fno-fast-math)
set_tests_properties(sinfer_dflash_readout_test PROPERTIES TIMEOUT 600)

sinfer_add_test(sinfer_gemma_vision_test SOURCES test_gemma_vision.cpp LIBRARIES sinfer_engine CUDA::cudart)

sinfer_add_op_test(sinfer_muse_vision_ops_test SOURCES test_muse_vision_ops.cpp LIBRARIES sinfer_engine CUDA::cudart)
sinfer_add_op_test(sinfer_nemochonk_decode_invariance_test SOURCES test_nemochonk_decode_invariance.cpp
  LIBRARIES sinfer_engine CUDA::cudart)

# The aggregate: `cmake --build <dir> --target serve-tests` builds every registered test,
# and `ctest` then has a binary for each of them. It collects only the tests registered above
# it, so it stays last.
get_property(_sinfer_serve_test_targets GLOBAL PROPERTY SINFER_SERVE_TEST_TARGETS)
if(_sinfer_serve_test_targets)
  add_custom_target(serve-tests DEPENDS ${_sinfer_serve_test_targets})
  list(LENGTH _sinfer_serve_test_targets _sinfer_serve_test_count)
  message(STATUS "serve tests: ${_sinfer_serve_test_count} targets under `serve-tests`")
endif()

# The Inkling attention op test links its own archive and sinfer_core directly
# (libsinfer does not hold the archive yet). Not in the SINFER_SERVE_TEST_TARGETS aggregate.
add_executable(sinfer_inkling_attention_test EXCLUDE_FROM_ALL ops/test_inkling_attention.cpp)
target_include_directories(sinfer_inkling_attention_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${SERVE_ROOT} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_inkling_attention_test PRIVATE sinfer_inkling_attention)
target_compile_options(sinfer_inkling_attention_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off> -UNDEBUG)
add_test(NAME sinfer_inkling_attention_test COMMAND sinfer_inkling_attention_test)
set_tests_properties(sinfer_inkling_attention_test PROPERTIES SKIP_RETURN_CODE 77)

# S1: the split full-vocabulary draw vs the one-CTA kernel through ops::sample() (old-vs-new
# token and count identity) -- compiles the sampling launcher / wrapper itself and links sinfer_core only.
add_executable(sinfer_sampling_split_test EXCLUDE_FROM_ALL ops/test_sampling_split.cu
  ${SERVE_ROOT}/ops/launcher/sampling.cu ${SERVE_ROOT}/ops/wrapper/sampling.cpp)
target_include_directories(sinfer_sampling_split_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${SERVE_ROOT} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_sampling_split_test PRIVATE sinfer_core)
target_compile_options(sinfer_sampling_split_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# The split route of untruncated stochastic verify rows through
# ops::speculative_accept_greedy_drafts -- batch / width invariance, determinism, the T1 distribution (chi-square over
# many seeds) and old-vs-new; compiles the speculative + sampling launchers / wrappers itself, links sinfer_core only.
add_executable(sinfer_spec_exact_split_test EXCLUDE_FROM_ALL ops/test_spec_exact_split.cu
  ${SERVE_ROOT}/ops/launcher/speculative_round.cu ${SERVE_ROOT}/ops/wrapper/speculative_round.cpp
  ${SERVE_ROOT}/ops/launcher/sampling.cu ${SERVE_ROOT}/ops/wrapper/sampling.cpp)
target_include_directories(sinfer_spec_exact_split_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${SERVE_ROOT} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_spec_exact_split_test PRIVATE sinfer_core)
target_compile_options(sinfer_spec_exact_split_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# The engine-op trainer's fast-route shim (extern "C", ctypes from
# surogate/train/inkling_fastpath/) over libsinfer.so -- the trainer drives the engine's own Inkling forward.
# A shared library beside the op tests; nothing in the engine links it.
add_library(sinfer_inkling_train SHARED EXCLUDE_FROM_ALL ${SERVE_ROOT}/inkling_fastpath/inkling_train_shim.cpp)
target_include_directories(sinfer_inkling_train PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${SERVE_ROOT} ${SINFER_JSON_INCLUDE} ${SUROGATE_VENDOR_DIR} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_inkling_train PRIVATE sinfer_shared CUDA::cudart)
set_target_properties(sinfer_inkling_train PROPERTIES BUILD_RPATH "$ORIGIN:$ORIGIN/.." CXX_VISIBILITY_PRESET default)
target_compile_options(sinfer_inkling_train PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
# Additive: the same shim + explicit S10 attention LoRA (inkling_fastpath/inkling_train_shim_t8.cpp); nothing links it.
add_library(sinfer_inkling_train_t8 SHARED EXCLUDE_FROM_ALL ${SERVE_ROOT}/inkling_fastpath/inkling_train_shim_t8.cpp)
target_include_directories(sinfer_inkling_train_t8 PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${SERVE_ROOT} ${SINFER_JSON_INCLUDE} ${SUROGATE_VENDOR_DIR} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_inkling_train_t8 PRIVATE sinfer_shared CUDA::cudart)
set_target_properties(sinfer_inkling_train_t8 PROPERTIES BUILD_RPATH "$ORIGIN:$ORIGIN/.." CXX_VISIBILITY_PRESET default)
target_compile_options(sinfer_inkling_train_t8 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)

# Inkling-2 trainer backward kernels (csrc/src/kernels/inkling): the hand-written backward of the visit's ops and the
# relative-bias attention fork, behind a flat C API (inkling_capi.cpp). A shared library of its own beside the trainer
# shim; nothing in the engine links it. The trainer loads it with ctypes (surogate/train/inkling_fastpath/).
set(INKLING_KERNEL_DIR ${SERVE_ROOT}/../kernels/inkling)
add_library(sinfer_inkling_bwd SHARED EXCLUDE_FROM_ALL
  ${INKLING_KERNEL_DIR}/elementwise.cu
  ${INKLING_KERNEL_DIR}/attn_res_blend.cu
  ${INKLING_KERNEL_DIR}/attention_glue.cu
  ${INKLING_KERNEL_DIR}/visit_backward.cu
  ${INKLING_KERNEL_DIR}/moe_backward.cu
  ${INKLING_KERNEL_DIR}/inkling_capi.cpp
  ${INKLING_KERNEL_DIR}/flash_rel/inkling_flash_fwd.cu
  ${INKLING_KERNEL_DIR}/flash_rel/inkling_flash_bwd.cu)
target_include_directories(sinfer_inkling_bwd PRIVATE
  ${SERVE_ROOT}/.. ${SERVE_ROOT}/../shims ${SERVE_ROOT}/../third_party
  ${cutlass_SOURCE_DIR}/include ${cutlass_SOURCE_DIR}/tools/util/include ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(sinfer_inkling_bwd PRIVATE CUDA::cudart CUDA::cublasLt CUDA::cublas)
set_target_properties(sinfer_inkling_bwd PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET default)
target_compile_options(sinfer_inkling_bwd PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
