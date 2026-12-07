add_library(ninfer_context STATIC
  schema.cpp
  arena.cpp
  retirement.cpp
  store.cpp)
target_link_libraries(ninfer_context
  PUBLIC ninfer_base)
ninfer_apply_warnings(ninfer_context)
