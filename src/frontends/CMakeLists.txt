add_library(ninfer_frontends STATIC
  common/common.cpp
  qwen/qwen_frontend.cpp
)
target_link_libraries(ninfer_frontends PUBLIC
  ninfer_base
  ninfer_text
  ninfer_jinja
  ninfer_context
  ninfer_protocol
)
ninfer_apply_warnings(ninfer_frontends)
