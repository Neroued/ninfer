add_library(ninfer_engine STATIC
  scheduler.cpp
  flight.cpp
  engine.cpp
  background.cpp
  shm_control_bus.cpp
)
target_include_directories(ninfer_engine PUBLIC ${NINFER_INCLUDE_DIRS})
target_link_libraries(ninfer_engine PUBLIC
  ninfer_base
  ninfer_context
  ninfer_grammar
  ninfer_model_contract
)
ninfer_apply_warnings(ninfer_engine)
