add_library(ninfer_frontends STATIC
  common/common.cpp
  qwen/prompt_layout.cpp
  qwen/tool_contract.cpp
  qwen/tool_call_parser.cpp
  qwen/qwen_frontend.cpp
)
target_include_directories(ninfer_frontends PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ninfer_frontends PUBLIC
  ninfer_base
  ninfer_text
  ninfer_jinja
  ninfer_context
  ninfer_protocol
)
ninfer_apply_warnings(ninfer_frontends)

# Serve-only companion library for model-native XGrammar tool constraints (never linked by ninfer-router).
add_library(ninfer_frontend_grammar STATIC
  qwen/tool_name_constraint.cpp
  qwen/tool_grammar.cpp
)
target_include_directories(ninfer_frontend_grammar
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/src/text"
    "${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp"
)
target_include_directories(ninfer_frontend_grammar SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson"
)
target_link_libraries(ninfer_frontend_grammar
  PUBLIC
    ninfer_frontends
    ninfer_grammar
  PRIVATE
    ninfer_xgrammar
)
ninfer_apply_warnings(ninfer_frontend_grammar)
