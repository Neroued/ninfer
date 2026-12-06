set(ninfer_targets cpu-only rtx5090 spark h200 b200 b300 ivcore30)
set_property(CACHE NINFER_TARGET PROPERTY STRINGS ${ninfer_targets})
if(NOT NINFER_TARGET IN_LIST ninfer_targets)
  list(JOIN ninfer_targets ", " ninfer_target_choices)
  message(FATAL_ERROR "Unknown NINFER_TARGET '${NINFER_TARGET}'. Expected one of: ${ninfer_target_choices}")
endif()

set(NINFER_TRAIT_SHARED_PHYS_MEM false)
set(NINFER_TRAIT_HOST_OFFLOAD false)
if(NINFER_TARGET STREQUAL "spark")
  set(NINFER_TRAIT_SHARED_PHYS_MEM true)
elseif(NOT NINFER_TARGET STREQUAL "cpu-only")
  set(NINFER_TRAIT_HOST_OFFLOAD true)
endif()

set(ninfer_generated_include_dir "${CMAKE_BINARY_DIR}/generated/include")
configure_file(
  "${PROJECT_SOURCE_DIR}/include/ninfer/target_traits.h.in"
  "${ninfer_generated_include_dir}/ninfer/target_traits.h"
  @ONLY)

add_library(ninfer_headers INTERFACE)
target_include_directories(ninfer_headers INTERFACE
  "${PROJECT_SOURCE_DIR}/include"
  "${ninfer_generated_include_dir}")
