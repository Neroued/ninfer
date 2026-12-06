target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execute.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fp8/convolution.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fp8/projection_a16.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fp8/projection_a8.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fp8/projection_decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/input_conv.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/control.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/convolution_decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/convolution_window.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/projection_a16.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/projection_a4.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/projection_decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/projection_window.cu"
  "${CMAKE_CURRENT_LIST_DIR}/operands.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projected_conv.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q4_q5/convolution.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q4_q5/projection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q4_q5/projection_independent.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q4_q5/projection_mma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q8/projection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q8/projection_decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q8/projection_mma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q8/sliced_k.cu"
)

target_sources(ninfer_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/projection_a4_tma.cu"
)

include("${CMAKE_CURRENT_LIST_DIR}/${NINFER_TARGET}/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/q8/${NINFER_TARGET}/sources.cmake")

# Whole-TU compilation keeps the FP8 window MMA register footprint low.
target_sources(ninfer_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/fp8/convolution_n12288_k2048.cu"
)
include("${CMAKE_CURRENT_LIST_DIR}/fp8/${NINFER_TARGET}/sources.cmake")
