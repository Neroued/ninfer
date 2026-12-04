target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/convolution.cu"
  "${CMAKE_CURRENT_LIST_DIR}/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection_a16.cu"
  "${CMAKE_CURRENT_LIST_DIR}/projection_a8.cu"
)
