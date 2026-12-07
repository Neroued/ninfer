add_library(ninfer_llama_jinja STATIC
  jinja/json.cpp
  jinja/lexer.cpp
  jinja/parser.cpp
  jinja/runtime.cpp
  jinja/string.cpp
  jinja/value.cpp
  jinja/unicode.cpp
)
target_include_directories(ninfer_llama_jinja
  SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE "${PROJECT_SOURCE_DIR}/src/text")
target_link_libraries(ninfer_llama_jinja PRIVATE ninfer_base ninfer_text ninfer_utf8proc)
