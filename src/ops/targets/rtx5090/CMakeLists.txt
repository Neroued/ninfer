include("${PROJECT_SOURCE_DIR}/src/ops/cmake/NinferOpsTarget.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/cuda/base/sources.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/sources.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/attention/sources.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear_attention/sources.cmake")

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

ninfer_finalize_ops_target(
  DOMAINS ninfer_ops_base ninfer_ops_linear ninfer_ops_attention ninfer_ops_linear_attention
  WEIGHT_PREPARER_SOURCE weight_preparer.cpp)
