add_library(ninfer_context STATIC
  schema.cpp
  arena.cpp
  retirement.cpp
  radix_tree.cpp
  store_core.cpp
  store_eviction.cpp
  store_migration.cpp)
target_link_libraries(ninfer_context
  PUBLIC ninfer_base
  PRIVATE ninfer_internal_containers)
ninfer_apply_warnings(ninfer_context)
ninfer_assert_no_compile_dependency(ninfer_context
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)
