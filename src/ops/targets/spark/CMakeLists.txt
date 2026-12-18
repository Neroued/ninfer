include("${PROJECT_SOURCE_DIR}/src/ops/cmake/NinferOpsTarget.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/cuda/base/sources.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/sources.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/attention/sources.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear_attention/sources.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/moe/sources.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/residual/sources.cmake")

ninfer_init_ops_target(
  HW_PROFILE_SOURCE hw_profile.cpp
  EXTRA_PRIVATE_LIBS ninfer_gpu_runtime)

ninfer_add_ops_domain(
  NAME base
  NON_RDC_SOURCES ${NINFER_CUDA_BASE_NON_RDC_SOURCES})

ninfer_add_ops_domain(
  NAME linear
  NON_RDC_SOURCES ${NINFER_SM12X_LINEAR_NON_RDC_SOURCES}
  HOST_SOURCES ${NINFER_SM12X_LINEAR_HOST_SOURCES} linear/entry.cpp)

ninfer_add_ops_domain(
  NAME attention
  NON_RDC_SOURCES ${NINFER_SM12X_ATTENTION_NON_RDC_SOURCES}
  HOST_SOURCES attention/entry.cpp)

ninfer_add_ops_domain(
  NAME linear_attention
  NON_RDC_SOURCES ${NINFER_SM12X_LINEAR_ATTENTION_NON_RDC_SOURCES}
  HOST_SOURCES linear_attention/entry.cpp)

ninfer_add_ops_domain(
  NAME moe
  NON_RDC_SOURCES ${NINFER_SM12X_MOE_NON_RDC_SOURCES}
  HOST_SOURCES moe/entry.cpp)
target_link_libraries(ninfer_ops_moe PUBLIC ninfer_ops_moe_cpu)

ninfer_add_ops_domain(
  NAME residual
  NON_RDC_SOURCES ${NINFER_SM12X_RESIDUAL_NON_RDC_SOURCES}
  HOST_SOURCES residual/entry.cpp)
target_link_libraries(ninfer_ops_residual PRIVATE ninfer_ops_linear)

# L1 Domain Boundary Guard: linear_attention MUST NEVER depend on linear.
ninfer_assert_no_link_dependency(ninfer_ops_linear_attention ninfer_ops_linear)

ninfer_finalize_ops_target(
  DOMAINS ninfer_ops_base ninfer_ops_linear ninfer_ops_attention ninfer_ops_linear_attention ninfer_ops_moe ninfer_ops_residual
  WEIGHT_PREPARER_SOURCE weight_preparer.cpp)
