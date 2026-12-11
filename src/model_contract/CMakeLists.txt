add_library(ninfer_model_contract STATIC
  topology.cpp
  sharding.cpp
  remap.cpp
  pd_remap.cpp
  registry.cpp)
target_link_libraries(ninfer_model_contract
  PUBLIC ninfer_base ninfer_context)
ninfer_apply_warnings(ninfer_model_contract)
