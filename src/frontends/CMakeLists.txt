add_library(ninfer_frontends STATIC
  common/common.cpp
  common/registry.cpp
  common/tool_contract.cpp
  common/tool_schema_utils.cpp
  qwen/prompt_layout.cpp
  qwen/tool_contract.cpp
  qwen/tool_call_parser.cpp
  qwen/qwen_frontend.cpp
  glm/prompt_layout.cpp
  glm/tool_contract.cpp
  glm/tool_call_parser.cpp
  glm/glm_frontend.cpp
  deepseek/prompt_layout.cpp
  deepseek/tool_contract.cpp
  deepseek/tool_call_parser.cpp
  deepseek/deepseek_frontend.cpp
)
# Use the converter's canonical templates even when no artifact template is supplied.
set(qwen4_template_path "${PROJECT_SOURCE_DIR}/tools/chat_templates/qwen4.jinja")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${qwen4_template_path}")
file(READ "${qwen4_template_path}" qwen4_template)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwen4_template.h" CONTENT [=[
#pragma once
namespace ninfer::frontend::qwen_detail {
inline constexpr char kDefaultQwen4ChatTemplate[] = R"JINJA(@qwen4_template@)JINJA";
}
]=] @ONLY)

set(glm_template_path "${PROJECT_SOURCE_DIR}/tools/chat_templates/glm.jinja")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${glm_template_path}")
file(READ "${glm_template_path}" glm_template)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/glm_template.h" CONTENT [=[
#pragma once
namespace ninfer::frontend::glm_detail {
inline constexpr char kDefaultGlmChatTemplate[] = R"JINJA(@glm_template@)JINJA";
}
]=] @ONLY)

set(deepseek_v41_template_path "${PROJECT_SOURCE_DIR}/tools/chat_templates/deepseek_v41.jinja")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${deepseek_v41_template_path}")
file(READ "${deepseek_v41_template_path}" deepseek_v41_template)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_template.h" CONTENT [=[
#pragma once
namespace ninfer::frontend::deepseek_detail {
inline constexpr char kDefaultChatTemplate[] = R"JINJA(@deepseek_v41_template@)JINJA";
}
]=] @ONLY)
target_include_directories(ninfer_frontends PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${PROJECT_SOURCE_DIR}/src/text"
)
target_link_libraries(ninfer_frontends PUBLIC
  ninfer_base
  ninfer_text
  ninfer_jinja
  ninfer_context
  ninfer_protocol
)
ninfer_apply_warnings(ninfer_frontends)
ninfer_assert_no_compile_dependency(ninfer_frontends
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)

# Serve-only companion library for model-native XGrammar tool constraints (never linked by ninfer-router).
add_library(ninfer_frontend_grammar STATIC
  common/grammar.cpp
  qwen/tool_name_constraint.cpp
  qwen/tool_grammar.cpp
  glm/tool_name_constraint.cpp
  glm/tool_grammar.cpp
  deepseek/tool_name_constraint.cpp
  deepseek/tool_grammar.cpp
)
target_include_directories(ninfer_frontend_grammar
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/src/text"
)
target_include_directories(ninfer_frontend_grammar SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp"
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
ninfer_assert_no_compile_dependency(ninfer_frontend_grammar
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)
