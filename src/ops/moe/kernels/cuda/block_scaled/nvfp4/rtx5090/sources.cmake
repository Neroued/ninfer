target_sources(ninfer_ops_non_rdc PRIVATE "${CMAKE_CURRENT_LIST_DIR}/launch.cu")
target_sources(ninfer_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/h2048_i512_e256_k8.cu"
  "${CMAKE_CURRENT_LIST_DIR}/h2048_shared.cu"
  "${CMAKE_CURRENT_LIST_DIR}/h2048_tma.cu")
