target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/operands.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/finish/finish.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prepare/prepare.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prepare/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/add/add.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/add/launch.cu")

if(NINFER_TARGET STREQUAL "dgx_spark")
  target_sources(ninfer_ops_non_rdc PRIVATE "${CMAKE_CURRENT_LIST_DIR}/add/dgx_spark/launch.cu")
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/prepare/dgx_spark/launch.cu")
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/finish/dgx_spark/launch.cu")
else()
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/prepare/rtx5090/launch.cu")
endif()
