add_library(ninfer_replica_router STATIC
  replica_router.cpp
)
target_include_directories(ninfer_replica_router PUBLIC ${NINFER_INCLUDE_DIRS})
target_link_libraries(ninfer_replica_router PUBLIC
  ninfer_base
  ninfer_context
  ninfer_model_contract
  ninfer_engine
)
ninfer_apply_warnings(ninfer_replica_router)
