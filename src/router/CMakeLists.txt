add_library(ninfer_replica_router STATIC
  replica_router.cpp
)
target_link_libraries(ninfer_replica_router PUBLIC
  ninfer_base
  ninfer_context
)
ninfer_apply_warnings(ninfer_replica_router)
