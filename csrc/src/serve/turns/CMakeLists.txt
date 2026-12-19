# Turn detection (Realtime1-Mini-ATD): a LibTorch build like the speech server. The CUDA backend
# is the installed PyTorch's (libtorch_cuda.so); the CUDA graphs (graphs.cpp) need the CUDA
# runtime's headers too, and the paged attention kernel (attention.cu) nvcc and the CUDA runtime
# library, from the CUDA toolkit or from the CUDA wheels PyTorch installs (nvidia-cuda-nvcc,
# nvidia-nvvm and nvidia-cuda-cccl of PyTorch's CUDA version). The model's Python reference is a
# validation oracle only, never a dependency.
cmake_minimum_required(VERSION 3.25)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80 89 90 100 120)  # the kernel's BF16 tensor-core products need sm_80
    endif()
    project(SurogateTurns LANGUAGES CXX CUDA)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CUDA_STANDARD 17)
    include(FetchContent)
    FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz)
    FetchContent_MakeAvailable(json)
    set(SINFER_JSON_INCLUDE "${json_SOURCE_DIR}/single_include")
    get_filename_component(SUROGATE_VENDOR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party" ABSOLUTE)
    option(SUROGATE_SERVE_TESTS "Build the turn-detection tests" ON)
    enable_testing()
endif()
if(SUROGATE_SERVE_TESTS)
    enable_testing()
endif()
find_package(Python COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
    "import pathlib, torch; print(pathlib.Path(torch.__file__).parent)"
    OUTPUT_VARIABLE TURNS_TORCH_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)

# The decode chain is plain C++: its tests need neither Torch nor a model.
add_library(sinfer_turns_chain STATIC EXCLUDE_FROM_ALL decode_chain.cpp)
target_include_directories(sinfer_turns_chain PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# The CUDA runtime's headers (with crt/): the toolkit's when the build has one, else those of
# PyTorch's CUDA wheels (nvidia-cuda-runtime, nvidia-cuda-crt).
find_path(SUROGATE_TURNS_CUDA_INCLUDE crt/host_config.h
    HINTS ${CUDAToolkit_INCLUDE_DIRS} "${TURNS_TORCH_ROOT}/../nvidia/cu13/include"
    PATHS /usr/local/cuda/include)
if(NOT SUROGATE_TURNS_CUDA_INCLUDE)
    message(FATAL_ERROR "surogate-turns needs the CUDA runtime headers (cuda_runtime_api.h, crt/host_config.h): "
                        "install the CUDA toolkit, or pip install nvidia-cuda-runtime nvidia-cuda-crt for "
                        "PyTorch's CUDA version")
endif()
# The CUDA runtime library that PyTorch loads (the toolkit's, or the nvidia-cuda-runtime wheel's).
find_library(SUROGATE_TURNS_CUDART NAMES cudart libcudart.so.13 libcudart.so.12
    HINTS ${CUDAToolkit_LIBRARY_DIR} "${TURNS_TORCH_ROOT}/../nvidia/cu13/lib" PATHS /usr/local/cuda/lib64)
if(NOT SUROGATE_TURNS_CUDART)
    message(FATAL_ERROR "surogate-turns needs the CUDA runtime library (libcudart): install the CUDA toolkit, or "
                        "pip install nvidia-cuda-runtime for PyTorch's CUDA version")
endif()
add_library(sinfer_turns STATIC EXCLUDE_FROM_ALL config.cpp weights.cpp mel.cpp encoder.cpp lm.cpp session.cpp
    graphs.cpp placement.cpp attention.cu)
set_target_properties(sinfer_turns PROPERTIES CUDA_RUNTIME_LIBRARY None)
if(DEFINED SUROGATE_SERVE_CUDA_ARCHS)  # in the engine's build: the serve targets' architectures
    set_target_properties(sinfer_turns PROPERTIES CUDA_ARCHITECTURES "${SUROGATE_SERVE_CUDA_ARCHS}")
endif()
target_include_directories(sinfer_turns PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    "${TURNS_TORCH_ROOT}/include" "${TURNS_TORCH_ROOT}/include/torch/csrc/api/include"
    ${SINFER_JSON_INCLUDE})
target_include_directories(sinfer_turns PRIVATE ${SUROGATE_TURNS_CUDA_INCLUDE})
target_link_directories(sinfer_turns PUBLIC "${TURNS_TORCH_ROOT}/lib")
target_link_libraries(sinfer_turns PUBLIC sinfer_turns_chain torch_cuda c10_cuda torch_cpu c10 ${SUROGATE_TURNS_CUDART}
    ${CMAKE_DL_LIBS})

add_executable(surogate-turns EXCLUDE_FROM_ALL server.cpp)
target_include_directories(surogate-turns PRIVATE ${SUROGATE_VENDOR_DIR}/cpp-httplib)
target_link_libraries(surogate-turns PRIVATE sinfer_turns)
# Installed under surogate/serve/_bin: PyTorch's libraries, and the CUDA runtime from the nvidia
# wheels (cu13 keeps every library in nvidia/cu13/lib, cu12 in one directory per library).
set_target_properties(surogate-turns PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    INSTALL_RPATH "$ORIGIN/../../../torch/lib;$ORIGIN/../../../nvidia/cu13/lib;$ORIGIN/../../../nvidia/cuda_runtime/lib")

# The capacity bench: a WebSocket client of a running server; neither Torch nor a GPU library
# (NVML is loaded at run time).
find_package(Threads REQUIRED)
add_executable(surogate-turns-bench EXCLUDE_FROM_ALL bench.cpp)
target_include_directories(surogate-turns-bench PRIVATE ${SINFER_JSON_INCLUDE})
target_link_libraries(surogate-turns-bench PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(surogate-turns-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

if(SUROGATE_SERVE_TESTS)
    set(TURNS_TESTS ${CMAKE_CURRENT_SOURCE_DIR}/../../testing/serve)
    # Every rule of the decode chain on written sequences; with SUROGATE_TURNS_GOLDEN, a replay
    # of every golden row. CPU only.
    add_executable(test_turns_decode_chain EXCLUDE_FROM_ALL ${TURNS_TESTS}/test_turns_decode_chain.cpp)
    target_include_directories(test_turns_decode_chain PRIVATE ${SINFER_JSON_INCLUDE})
    target_link_libraries(test_turns_decode_chain PRIVATE sinfer_turns_chain)
    target_compile_options(test_turns_decode_chain PRIVATE -UNDEBUG)
    set_target_properties(test_turns_decode_chain PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS test_turns_decode_chain)
    add_test(NAME turns_decode_chain COMMAND test_turns_decode_chain)
    # Slot sizing arithmetic for --gpu-memory-limit-mib and --max-num-seqs auto. CPU only.
    add_executable(test_turns_placement EXCLUDE_FROM_ALL ${TURNS_TESTS}/test_turns_placement.cpp)
    target_link_libraries(test_turns_placement PRIVATE sinfer_turns)
    target_compile_options(test_turns_placement PRIVATE -UNDEBUG)
    set_target_properties(test_turns_placement PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        INSTALL_RPATH "$ORIGIN/../../../torch/lib")
    set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS test_turns_placement)
    add_test(NAME turns_placement COMMAND test_turns_placement)
    # Step scheduling with a stand-in step: no chunk waits for a later one, no pile-up of step jobs.
    # CPU only.
    add_executable(test_turns_step_batcher EXCLUDE_FROM_ALL ${TURNS_TESTS}/test_turns_step_batcher.cpp)
    target_include_directories(test_turns_step_batcher PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_turns_step_batcher PRIVATE Threads::Threads)
    target_compile_options(test_turns_step_batcher PRIVATE -UNDEBUG)
    set_target_properties(test_turns_step_batcher PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS test_turns_step_batcher)
    add_test(NAME turns_step_batcher COMMAND test_turns_step_batcher)
    # Front end against the golden windows (needs SUROGATE_TURNS_GOLDEN; exit 77 without).
    add_executable(test_turns_mel EXCLUDE_FROM_ALL ${TURNS_TESTS}/test_turns_mel.cpp)
    target_link_libraries(test_turns_mel PRIVATE sinfer_turns)
    set_target_properties(test_turns_mel PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        INSTALL_RPATH "$ORIGIN/../../../torch/lib")
    set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS test_turns_mel)
    add_test(NAME turns_mel COMMAND test_turns_mel)
    set_tests_properties(turns_mel PROPERTIES SKIP_RETURN_CODE 77)
    # Stage parity on a GPU (needs SUROGATE_TURNS_GOLDEN and SUROGATE_TURNS_MODEL; exit 77 without).
    # The paged attention kernel against the matrix products it replaces. Needs a CUDA GPU.
    add_executable(test_turns_attention EXCLUDE_FROM_ALL ${TURNS_TESTS}/test_turns_attention.cpp)
    target_link_libraries(test_turns_attention PRIVATE sinfer_turns)
    target_include_directories(test_turns_attention PRIVATE ${SUROGATE_TURNS_CUDA_INCLUDE})
    set_target_properties(test_turns_attention PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        INSTALL_RPATH "$ORIGIN/../../../torch/lib")
    set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS test_turns_attention)
    add_test(NAME turns_attention COMMAND test_turns_attention)
    set_tests_properties(turns_attention PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test_turns_model EXCLUDE_FROM_ALL ${TURNS_TESTS}/test_turns_model.cpp)
    target_link_libraries(test_turns_model PRIVATE sinfer_turns)
    set_target_properties(test_turns_model PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        INSTALL_RPATH "$ORIGIN/../../../torch/lib")
    set_property(GLOBAL APPEND PROPERTY SINFER_SERVE_TEST_TARGETS test_turns_model)
    add_test(NAME turns_model COMMAND test_turns_model)
    set_tests_properties(turns_model PROPERTIES SKIP_RETURN_CODE 77)
endif()
