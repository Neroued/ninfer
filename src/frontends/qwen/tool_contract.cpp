#include "qwen/internal.h"

#include "common/tool_schema_utils.h"
#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/text/json_schema.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::frontend::qwen_detail {
namespace {

using Contract   = ToolCallOutputContract;
using SchemaType = text::SchemaType;

constexpr std::uint8_t type_bit(SchemaType type) noexcept {
    return static_cast<std::uint8_t>(type);
}

[[noreturn]] void fail_tool_constraint(std::string message, std::string path = {}) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, std::move(message),
                       std::move(path));
}

std::string parameter_path(const Contract::Tool& tool) {
    return "/tools/" + std::to_string(tool.declaration_index) + "/parameters";
}

void prepare_strict_parameters(Contract::Tool& tool) {
    std::optional<json::Doc> doc;
    try {
        doc.emplace(json::Doc::parse(tool.schema_json));
        if (doc->root().contains("allOf") || doc->root().contains("$ref")) {
            detail::normalize_strict_object_schema(tool, doc->root());
            doc.emplace(json::Doc::parse(tool.schema_json));
        }
    } catch (const json::JsonError& e) {
        fail_tool_constraint("invalid parameters for tool '" + tool.name + "': " + e.what(),
                             parameter_path(tool));
    }
    const json::Val root = text::resolve_schema(doc->root(), doc->root());
    if (!root.is_object() ||
        root.find("type").try_string().value_or("object") != "object") {
        fail_tool_constraint("tool '" + tool.name + "' requires an object parameter schema",
                             parameter_path(tool));
    }
    const json::Val type_v = root.find("type");
    const json::Val ap_v   = root.find("additionalProperties");
    if (!type_v.is_string() || type_v.as_string() != "object" || !ap_v.is_bool() ||
        ap_v.as_bool()) {
        fail_tool_constraint(
            "strict tool '" + tool.name +
                "' requires type='object' and additionalProperties=false",
            parameter_path(tool));
    }
    for (const char* assertion : {"const", "enum", "anyOf", "oneOf"}) {
        if (root.contains(assertion)) {
            fail_tool_constraint(
                "strict tool '" + tool.name +
                    "' requires a single declared object parameter list",
                parameter_path(tool) + "/" + assertion);
        }
    }
    tool.parameters.clear();
    const json::Val props = root.find("properties");
    if (!props.valid()) return;
    if (!props.is_object()) {
        fail_tool_constraint("tool properties must be an object", parameter_path(tool));
    }
    for (const auto& [name, schema] : props.object()) {
        if (!valid_parameter_name(name)) {
            fail_tool_constraint(
                "parameter name cannot be represented in Qwen tool format: " + std::string(name),
                parameter_path(tool));
        }
        Contract::Parameter parameter;
        parameter.name = std::string(name);
        const std::uint8_t types = text::schema_type_domain(schema, doc->root());
        const bool has_string    = (types & type_bit(SchemaType::String)) != 0;
        if (has_string && types != type_bit(SchemaType::String)) {
            fail_tool_constraint("strict tool '" + tool.name + "' parameter '" +
                                     std::string(name) +
                                     "' mixes raw string and JSON value types",
                                 parameter_path(tool));
        }
        parameter.types.bits = types;
        tool.parameters.push_back(std::move(parameter));
    }
}

} // namespace

bool valid_function_name(std::string_view name, std::size_t max_len) noexcept {
    if (name.empty() || name.size() > max_len) return false;
    for (unsigned char c : name) {
        if (c < 0x20U || c == '<' || c == '>' || c == '\r' || c == '\n') return false;
    }
    return true;
}

bool valid_parameter_name(std::string_view name) noexcept {
    if (name.empty()) return false;
    for (unsigned char c : name) {
        if (c < 0x20U || c == '<' || c == '>' || c == '\r' || c == '\n') return false;
    }
    return true;
}

std::shared_ptr<const ToolCallOutputContract>
prepare_tools(const protocol::CanonicalRequest& request, protocol::ToolStrictLevel level) {
    auto declarations = build_tool_call_output_contract(request.tools);
    if (!declarations) return select_tool_call_contract({}, request.tool_choice, level);
    for (const auto& tool : declarations->tools) {
        if (!valid_function_name(tool.name))
            fail_tool_constraint("invalid tool name for Qwen tool format: " + tool.name,
                                 "/tools/" + std::to_string(tool.declaration_index));
    }
    auto selected = select_tool_call_contract(std::move(declarations), request.tool_choice, level);
    for (auto& tool : selected->tools) {
        if (tool.strict) prepare_strict_parameters(tool);
    }
    return selected;
}

} // namespace ninfer::frontend::qwen_detail
