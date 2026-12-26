add_library(ninfer_replica_router STATIC
  replica_router.cpp
)
target_link_libraries(ninfer_replica_router
  PUBLIC ninfer_base ninfer_context
  PRIVATE ninfer_internal_containers
)
ninfer_apply_warnings(ninfer_replica_router)
ninfer_assert_no_compile_dependency(ninfer_replica_router
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)

add_library(ninfer_router_service STATIC
  router_server.cpp
)
target_link_libraries(ninfer_router_service
  PUBLIC ninfer_base ninfer_mux_wire ninfer_net ninfer_protocol ninfer_frontends ninfer_replica_router
  PRIVATE ninfer_internal_containers
)
ninfer_apply_warnings(ninfer_router_service)
ninfer_assert_no_compile_dependency(ninfer_router_service
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)
