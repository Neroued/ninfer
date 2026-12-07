add_library(ninfer_router_service STATIC
  router_server.cpp
)
target_link_libraries(ninfer_router_service PUBLIC
  ninfer_base
  ninfer_mux_wire
  ninfer_net
  ninfer_protocol
  ninfer_frontends
  ninfer_replica_router
)
ninfer_apply_warnings(ninfer_router_service)
