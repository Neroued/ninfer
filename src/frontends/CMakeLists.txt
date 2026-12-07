add_library(ninfer_frontends STATIC
  common/common.cpp
  qwen/qwen_frontend.cpp
)
target_include_directories(ninfer_frontends PUBLIC ${NINFER_INCLUDE_DIRS})
target_link_libraries(ninfer_frontends PUBLIC
  ninfer_base
  ninfer_text
  ninfer_jinja
  ninfer_grammar
  ninfer_context
  ninfer_protocol
)
ninfer_apply_warnings(ninfer_frontends)
