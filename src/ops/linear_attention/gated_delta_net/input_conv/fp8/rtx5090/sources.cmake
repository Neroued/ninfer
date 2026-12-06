target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection_a16.cu"
  "${CMAKE_CURRENT_LIST_DIR}/projection_a8.cu"
)

# Whole-TU compilation keeps the window MMA at 64 registers/thread on SM120.
target_sources(ninfer_ops_non_rdc PRIVATE "${CMAKE_CURRENT_LIST_DIR}/convolution.cu")
