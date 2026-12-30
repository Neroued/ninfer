# 100% pure-CPU shared validation, geometry math, and physics cost models.
add_library(ninfer_ops_common STATIC
  common/linear/operands.cpp
  common/base/operands.cpp
  common/base/vocoder_operands.cpp
  common/attention/operands.cpp
  common/attention/indexer_operands.cpp
  common/attention/qsa_operands.cpp
  common/attention/kpool_mla_operands.cpp
  common/attention/csa2_operands.cpp
  common/residual/operands.cpp
  common/residual/mhc_operands.cpp
  common/residual/engram_operands.cpp
  common/linear_attention/operands.cpp
  common/linear_attention/replay_layout.cpp
  common/moe/operands.cpp
  common/moe/planner.cpp)
target_include_directories(ninfer_ops_common
  PUBLIC "${PROJECT_SOURCE_DIR}/src/ops")
target_link_libraries(ninfer_ops_common
  PUBLIC ninfer_headers ninfer_weight_meta ninfer_artifact)
ninfer_apply_warnings(ninfer_ops_common)

# Pure-CPU FP64 reference & test/bench support library (linked ONLY by tests/ and bench/).
add_library(ninfer_ops_test_support STATIC
  common/testing/linear/reference.cpp
  common/testing/base/reference.cpp
  common/testing/attention/reference.cpp
  common/testing/attention/kpool_mla_reference.cpp
  common/testing/attention/csa2_reference.cpp
  common/testing/linear_attention/reference.cpp
  common/testing/moe/reference.cpp
  common/testing/residual/mhc_reference.cpp
  common/testing/residual/engram_reference.cpp
  common/testing/residual/reference.cpp)
target_link_libraries(ninfer_ops_test_support
  PUBLIC ninfer_ops_common)
ninfer_apply_warnings(ninfer_ops_test_support)


# Pure-CPU MoE Offload engine (runtime AVX2/AVX512 dispatch on x86-64, portable fallback on ARM64).
add_library(ninfer_ops_moe_cpu STATIC
  cpu/moe/dispatch.cpp
  cpu/moe/scalar_kernels.cpp
  cpu/moe/avx2_kernels.cpp
  cpu/moe/avx512_kernels.cpp
  cpu/moe/avx512_bf16_kernels.cpp)
target_include_directories(ninfer_ops_moe_cpu
  PRIVATE "${PROJECT_SOURCE_DIR}/src/ops")
target_link_libraries(ninfer_ops_moe_cpu
  PUBLIC ninfer_base
  PRIVATE ninfer_ops_common)
ninfer_apply_warnings(ninfer_ops_moe_cpu)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set_source_files_properties(cpu/moe/avx2_kernels.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(cpu/moe/avx512_kernels.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mf16c")
  set_source_files_properties(cpu/moe/avx512_bf16_kernels.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512bf16;-mf16c")
endif()

if(NINFER_HAS_GPU)
  set(NINFER_OPS_TARGET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/targets/${NINFER_TARGET}")
  if(EXISTS "${NINFER_OPS_TARGET_DIR}/CMakeLists.txt")
    add_subdirectory("targets/${NINFER_TARGET}")
  else()
    message(FATAL_ERROR "No ops target implementation for NINFER_TARGET=${NINFER_TARGET}")
  endif()
endif()

# The offline optimizer loads only C++ host scheduling and arithmetic.
set(NINFER_LINEAR_COST_CAPI_SOURCE "shared/sm12x/linear/core/cost_capi.cpp"
    CACHE STRING "Source file implementing the linear cost C ABI")
add_library(ninfer_linear_cost_capi SHARED "${NINFER_LINEAR_COST_CAPI_SOURCE}")
target_include_directories(ninfer_linear_cost_capi PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ninfer_linear_cost_capi PUBLIC ninfer_headers)
set_target_properties(ninfer_linear_cost_capi PROPERTIES
  OUTPUT_NAME ninfer_linear_cost LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
ninfer_apply_warnings(ninfer_linear_cost_capi)
