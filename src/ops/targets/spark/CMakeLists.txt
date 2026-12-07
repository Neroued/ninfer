include("${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/sources.cmake")

add_library(ninfer_ops_non_rdc STATIC
  ${NINFER_SM12X_LINEAR_NON_RDC_SOURCES})
target_link_libraries(ninfer_ops_non_rdc
  PUBLIC ninfer_ops_common ninfer_device CUDA::cudart CUDA::cuda_driver)
ninfer_cuda_non_rdc_archive(ninfer_ops_non_rdc)
ninfer_apply_target_private_defines(ninfer_ops_non_rdc)
ninfer_apply_warnings(ninfer_ops_non_rdc)

add_library(ninfer_ops STATIC
  ${NINFER_SM12X_LINEAR_HOST_SOURCES}
  linear/entry.cpp)
target_link_libraries(ninfer_ops
  PUBLIC ninfer_ops_common ninfer_device
  PRIVATE ninfer_ops_non_rdc CUDA::cudart CUDA::cuda_driver)
ninfer_apply_target_private_defines(ninfer_ops)
ninfer_apply_warnings(ninfer_ops)
