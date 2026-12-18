# NemoChonk-Nano (Mistral 5 Nano, `mistral_large5`): the 40-block visit-schedule target.
target_sources(sinfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/package.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/model.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/forward.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/bindings.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/variant.cpp)

target_include_directories(sinfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/impl
  ${SERVE_ROOT})

# The target's own device kernels, compiled with the ops.
target_sources(sinfer_ops PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/kernels.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/dsa.cu)
