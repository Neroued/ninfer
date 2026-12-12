add_library(ninfer_mux_wire STATIC
  mux_wire.cpp
)
target_link_libraries(ninfer_mux_wire PUBLIC ninfer_base ninfer_context ninfer_replica_router ninfer_frontends)
ninfer_apply_warnings(ninfer_mux_wire)

add_library(ninfer_serve STATIC
  server.cpp
)
target_link_libraries(ninfer_serve
  PUBLIC ninfer_base ninfer_mux_wire ninfer_net ninfer_protocol ninfer_frontends ninfer_engine
  PRIVATE ninfer_internal_containers ninfer_frontend_grammar
)
ninfer_apply_warnings(ninfer_serve)
