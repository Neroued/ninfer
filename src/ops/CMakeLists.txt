add_library(ninfer_ops_common STATIC
  common/linear/operands.cpp
  common/linear/reference.cpp)
target_include_directories(ninfer_ops_common
  PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ninfer_ops_common
  PUBLIC ninfer_weight_meta ninfer_artifact)
ninfer_apply_warnings(ninfer_ops_common)

if(NINFER_HAS_GPU)
  set(NINFER_OPS_TARGET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/targets/${NINFER_TARGET}")
  if(EXISTS "${NINFER_OPS_TARGET_DIR}/CMakeLists.txt")
    add_subdirectory("targets/${NINFER_TARGET}")
  else()
    message(FATAL_ERROR "No ops target implementation for NINFER_TARGET=${NINFER_TARGET}")
  endif()
endif()
