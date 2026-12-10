add_library(ninfer_distributed STATIC
  deployment.cpp
  bootstrap.cpp
  launcher.cpp
  execution_driver.cpp)
target_include_directories(ninfer_distributed
  PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ninfer_distributed
  PUBLIC
    ninfer_base
    ninfer_model_contract
    ninfer_comm
    ninfer_engine
    ninfer_engine_net
    ninfer_net)
ninfer_apply_warnings(ninfer_distributed)
