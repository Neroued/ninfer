target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/weights.cpp")
include("${CMAKE_CURRENT_LIST_DIR}/bf16/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/fp8/sources.cmake")
