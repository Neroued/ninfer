add_library(ninfer_protocol STATIC
  codec.cpp
  response_store.cpp
)
target_link_libraries(ninfer_protocol PUBLIC
  ninfer_base
)
ninfer_apply_warnings(ninfer_protocol)
