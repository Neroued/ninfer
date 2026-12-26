add_library(ninfer_distributed STATIC
  deployment.cpp
  bootstrap.cpp
  launcher.cpp
  mux_control_transport.cpp
  media_transfer.cpp
  execution_driver.cpp)
target_include_directories(ninfer_distributed
  PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ninfer_distributed
  PUBLIC
    ninfer_base
    ninfer_model_contract
    ninfer_comm
    ninfer_engine
    ninfer_net
  PRIVATE ninfer_eplb_core)
ninfer_apply_warnings(ninfer_distributed)
ninfer_assert_no_compile_dependency(ninfer_distributed
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)
