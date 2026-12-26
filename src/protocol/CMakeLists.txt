add_library(ninfer_protocol STATIC
  codec.cpp
  sse_emitter.cpp
  response_store.cpp
)
target_link_libraries(ninfer_protocol PUBLIC
  ninfer_base
)
ninfer_apply_warnings(ninfer_protocol)
ninfer_assert_no_compile_dependency(ninfer_protocol
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)
