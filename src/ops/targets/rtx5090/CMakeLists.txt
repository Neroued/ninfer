include("${PROJECT_SOURCE_DIR}/src/ops/cmake/NinferOpsTarget.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/sources.cmake")

ninfer_add_ops_target(
  NON_RDC_SOURCES ${NINFER_SM12X_LINEAR_NON_RDC_SOURCES}
  HOST_SOURCES ${NINFER_SM12X_LINEAR_HOST_SOURCES} linear/entry.cpp)
