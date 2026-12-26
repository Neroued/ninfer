add_library(ninfer_engine STATIC
  scheduler.cpp
  flight.cpp
  engine_core.cpp
  engine_admission.cpp
  engine_cache_policy.cpp
  background.cpp
  runtime.cpp
  shm_control_bus.cpp
  control_wire.cpp
)
target_link_libraries(ninfer_engine
  PUBLIC ninfer_base ninfer_context ninfer_grammar ninfer_model_contract
  PRIVATE ninfer_internal_containers
)
ninfer_apply_warnings(ninfer_engine)
ninfer_assert_no_compile_dependency(ninfer_engine
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)
