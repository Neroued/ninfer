add_library(ninfer_mux_wire STATIC
  mux_wire.cpp
)
target_include_directories(ninfer_mux_wire PUBLIC ${NINFER_INCLUDE_DIRS})
target_link_libraries(ninfer_mux_wire PUBLIC ninfer_base)
ninfer_apply_warnings(ninfer_mux_wire)

add_library(ninfer_serve STATIC
  server.cpp
)
target_include_directories(ninfer_serve PUBLIC ${NINFER_INCLUDE_DIRS})
target_link_libraries(ninfer_serve PUBLIC
  ninfer_base
  ninfer_mux_wire
  ninfer_net
  ninfer_protocol
  ninfer_frontends
  ninfer_engine
)
ninfer_apply_warnings(ninfer_serve)
