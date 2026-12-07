add_library(ninfer_engine STATIC
  scheduler.cpp
  flight.cpp
  engine.cpp
  background.cpp
  runtime.cpp
  shm_control_bus.cpp
)
target_link_libraries(ninfer_engine
  PUBLIC ninfer_base ninfer_context ninfer_grammar ninfer_model_contract
  PRIVATE ninfer_internal_containers
)
ninfer_apply_warnings(ninfer_engine)

add_library(ninfer_engine_net STATIC
  mux_control_transport.cpp
)
target_link_libraries(ninfer_engine_net PUBLIC
  ninfer_engine
  ninfer_net
)
ninfer_apply_warnings(ninfer_engine_net)
