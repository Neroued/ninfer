add_library(ninfer_text STATIC unicode.cpp tokenizer.cpp schema_types.cpp)
target_link_libraries(ninfer_text PUBLIC ninfer_headers PRIVATE ninfer_base ninfer_utf8proc)
ninfer_apply_warnings(ninfer_text)

add_library(ninfer_jinja STATIC jinja.cpp)
target_link_libraries(ninfer_jinja PUBLIC ninfer_base ninfer_text PRIVATE ninfer_llama_jinja)
ninfer_apply_warnings(ninfer_jinja)

add_library(ninfer_grammar STATIC
  grammar.cpp
  json_number_check.cpp
  json_schema.cpp
  schema_composition.cpp)
target_link_libraries(ninfer_grammar PUBLIC ninfer_base ninfer_text PRIVATE ninfer_xgrammar)
target_include_directories(ninfer_grammar SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp")
target_include_directories(ninfer_grammar SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson")
ninfer_apply_warnings(ninfer_grammar)
