set(NINFER_SM12X_LINEAR_NON_RDC_SOURCES
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_gemv.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_simt.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_sliced_k.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_cpasync.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_tma_warpspec_a.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_tma_warpspec_b.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_tma_regb_persist.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_post.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/nvfp4/nvfp4_a16_small.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/nvfp4/nvfp4_a16_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/nvfp4/nvfp4_a4_quantize.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/nvfp4/nvfp4_a4_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/nvfp4/nvfp4_a4_tma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q8/q8_small.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q8/q8_sliced.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q8/q8_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q8/q8_tma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q8/q8_tma_k32_pref.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_row/fp8_a8_quantize.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_row/fp8_row_a16_small.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_row/fp8_row_a16_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_row/fp8_row_a8_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_row/fp8_row_a8_tma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/mxfp8/mxfp8_a8_quantize.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/mxfp8/mxfp8_a16.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/mxfp8/mxfp8_a8_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/mxfp8/mxfp8_a8_tma_large.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/mxfp8/mxfp8_a8_tma_xl.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_block/fp8_block_a16.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_block/fp8_block_tma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_block/fp8_block_a8_quantize.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_block/fp8_block_a8_tma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q4/q4_small.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q4/q4_sliced.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q4/q4_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q4/q4_tma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q5/q5_small.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q5/q5_sliced.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q5/q5_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q5/q5_tma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q6/q6_small.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q6/q6_sliced.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q6/q6_mma.cu"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q6/q6_tma.cu"
)

set(NINFER_SM12X_LINEAR_HOST_SOURCES
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/bf16/bf16_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/nvfp4/nvfp4_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q8/q8_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_row/fp8_row_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/mxfp8/mxfp8_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/fp8_block/fp8_block_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q4/q4_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q5/q5_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/q6/q6_descriptors.cpp"
  "${PROJECT_SOURCE_DIR}/src/ops/shared/sm12x/linear/core/sm12x_dispatch.cpp"
)

function(ninfer_add_sm12x_target_ops)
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
endfunction()
