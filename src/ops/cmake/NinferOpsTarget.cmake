function(ninfer_add_ops_target)
  cmake_parse_arguments(PARSE_ARGV 0 OPS "" "" "NON_RDC_SOURCES;HOST_SOURCES")

  add_library(ninfer_ops_non_rdc STATIC ${OPS_NON_RDC_SOURCES})
  target_link_libraries(ninfer_ops_non_rdc
    PRIVATE ninfer_ops_common ninfer_device CUDA::cudart CUDA::cuda_driver)
  ninfer_cuda_non_rdc_archive(ninfer_ops_non_rdc)
  ninfer_apply_target_private_defines(ninfer_ops_non_rdc)
  ninfer_apply_warnings(ninfer_ops_non_rdc)

  add_library(ninfer_ops STATIC ${OPS_HOST_SOURCES})
  target_link_libraries(ninfer_ops
    PUBLIC ninfer_headers ninfer_device ninfer_artifact
    PRIVATE ninfer_ops_common ninfer_ops_non_rdc CUDA::cudart CUDA::cuda_driver)
  ninfer_apply_target_private_defines(ninfer_ops)
  ninfer_apply_warnings(ninfer_ops)
endfunction()
