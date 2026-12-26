add_library(ninfer_model_contract STATIC
  topology.cpp
  sharding.cpp
  pd_remap.cpp
  registry.cpp)
target_link_libraries(ninfer_model_contract
  PUBLIC ninfer_base ninfer_context)
ninfer_apply_warnings(ninfer_model_contract)
ninfer_assert_no_compile_dependency(ninfer_model_contract
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)
