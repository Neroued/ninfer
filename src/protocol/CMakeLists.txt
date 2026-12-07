add_library(ninfer_protocol STATIC
  response_store.cpp
  codec.cpp
)
target_include_directories(ninfer_protocol PUBLIC ${NINFER_INCLUDE_DIRS})
target_link_libraries(ninfer_protocol PUBLIC
  ninfer_base
  ninfer_text
)
ninfer_apply_warnings(ninfer_protocol)
