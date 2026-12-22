#include "deepseek/internal.h"

#include "common/tool_schema_utils.h"
#include "ninfer/error.h"

#include <algorithm>
#include <unordered_set>

namespace ninfer::frontend::deepseek_detail {

bool valid_parameter(std::string_view name) noexcept {
    return name.find_first_of("\"\r\n") == name.npos && name.find(kDsml) == name.npos;
}

std::string qualified_name(std::string_view name, std::string_view group, std::string_view wire) {
    std::string result =
        group.empty() ? std::string(name) : std::string(group) + "::" + std::string(wire);
    const auto split = result.find("::");
    if (result.empty() || !valid_parameter(result) ||
        result.find_first_of("<> \t") != result.npos ||
        (split != result.npos &&
         (split == 0 || split + 2 == result.size() || result.find("::", split + 2) != result.npos)))
        throw RequestError(RequestErrorKind::InvalidToolConstraint, "invalid DSML tool name");
    return result;
}

std::shared_ptr<const ToolCallOutputContract>
prepare_tools(const protocol::CanonicalRequest& request, protocol::ToolStrictLevel level) {
    auto declarations = build_tool_call_output_contract(request.tools);
    if (declarations) {
        std::unordered_set<std::string> names;
        for (const auto& tool : declarations->tools) {
            if (!names.insert(qualified_name(tool.name, tool.wire_namespace, tool.wire_name))
                     .second)
                throw RequestError(RequestErrorKind::InvalidToolConstraint,
                                   "duplicate DSML tool name");
        }
    }
    auto selected = select_tool_call_contract(std::move(declarations), request.tool_choice, level);
    if (!selected) return {};
    for (auto& tool : selected->tools) {
        if (!tool.strict) continue;
        const auto path = "/tools/" + std::to_string(tool.declaration_index) + "/parameters";
        auto doc        = json::Doc::parse(tool.schema_json);
        if (doc.root().contains("allOf") || doc.root().contains("$ref")) {
            detail::normalize_strict_object_schema(tool, doc.root());
            doc = json::Doc::parse(tool.schema_json);
        }
        const auto root = doc.root();
        if (root.find("type").try_string() != "object" ||
            root.find("additionalProperties").try_bool() != false || root.contains("anyOf") ||
            root.contains("oneOf") || root.contains("const") || root.contains("enum"))
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "strict DSML tools require a single closed object schema", path);
        tool.parameters.clear();
        if (const auto props = root.find("properties")) {
            if (!props.is_object())
                throw RequestError(RequestErrorKind::InvalidToolConstraint, "invalid properties",
                                   path);
            for (const auto& [name, schema] : props.object()) {
                if (!valid_parameter(name))
                    throw RequestError(RequestErrorKind::InvalidToolConstraint,
                                       "invalid DSML parameter name", path);
                tool.parameters.push_back(
                    {std::string(name), {text::schema_type_domain(schema, root)}});
            }
        }
    }
    return selected;
}

} // namespace ninfer::frontend::deepseek_detail
