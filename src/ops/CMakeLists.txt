# 100% pure-CPU shared validation, geometry math, and physics cost models.
add_library(ninfer_ops_common STATIC
  common/linear/operands.cpp
  common/base/operands.cpp
  common/attention/operands.cpp
  common/linear_attention/operands.cpp
  common/linear_attention/replay_layout.cpp)
target_include_directories(ninfer_ops_common
  PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ninfer_ops_common
  PUBLIC ninfer_headers ninfer_weight_meta ninfer_artifact)
ninfer_apply_warnings(ninfer_ops_common)

# Pure-CPU FP64 reference & test/bench support library (linked ONLY by tests/ and bench/).
add_library(ninfer_ops_test_support STATIC
  common/testing/linear/reference.cpp
  common/testing/base/reference.cpp
  common/testing/attention/reference.cpp
  common/testing/linear_attention/reference.cpp)
target_link_libraries(ninfer_ops_test_support
  PUBLIC ninfer_ops_common)
ninfer_apply_warnings(ninfer_ops_test_support)

if(NINFER_HAS_GPU)
  set(NINFER_OPS_TARGET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/targets/${NINFER_TARGET}")
  if(EXISTS "${NINFER_OPS_TARGET_DIR}/CMakeLists.txt")
    add_subdirectory("targets/${NINFER_TARGET}")
  else()
    message(FATAL_ERROR "No ops target implementation for NINFER_TARGET=${NINFER_TARGET}")
  endif()
endif()
