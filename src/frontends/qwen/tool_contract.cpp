#include "qwen/internal.h"

#include "json_tree.h"
#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/text/json_schema.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace ninfer::frontend::qwen_detail {
namespace {

using Contract            = ToolCallOutputContract;
using SchemaType          = text::SchemaType;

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

// Strict XML has exactly one ordered object at the root. Materialize that object
// before the contract crosses the router boundary, where XGrammar is unavailable.
// Retain the source assertions by reference so nested schemas, closed branches
// and number spellings still go through the regular schema compiler.
constexpr std::string_view kSourcePath = "/$defs/source";

void relocate_references(json::MutDoc& doc, json::MutVal node) {
    if (!node.is_object()) return;
    if (auto ref = node.find("$ref").try_string(); ref && ref->starts_with('#'))
        doc.obj_put(node, "$ref",
                    doc.str("#" + std::string(kSourcePath) + std::string(ref->substr(1))));
    for (const auto& [key, value] : node.object()) {
        if (key == "properties" || key == "$defs" || key == "definitions") {
            if (value.is_object())
                for (auto [name, schema] : value.object()) relocate_references(doc, schema);
        } else if (key == "items" || key == "additionalItems" || key == "additionalProperties" ||
                   key == "prefixItems" || key == "allOf" || key == "anyOf" || key == "oneOf") {
            if (value.is_array()) {
                for (auto schema : value.array()) relocate_references(doc, schema);
            } else {
                relocate_references(doc, value);
            }
        }
    }
}

void normalize_parameter_object(Contract::Tool& tool, json::Val source) {
    using text::detail::child;

    struct Clause {
        json::Val node;
        std::string path;
    };

    std::vector<Clause> clauses;
    std::unordered_set<std::string> expanded;
    std::vector<std::string_view> properties;
    std::unordered_set<std::string_view> declared, mandatory;
    json::MutDoc doc;
    auto root        = doc.obj();
    auto required    = doc.arr();
    bool closed      = false;
    const auto visit = [&](const auto& self, json::Val node, const std::string& path) -> void {
        if (!expanded.insert(path).second) return;
        if (node.try_bool() == true) return;
        if (!node.is_object())
            fail_tool_constraint("expected a tool parameter object", parameter_path(tool) + path);
        if (const auto ref = node.find("$ref")) {
            const auto target = ref.try_string().value_or("");
            if (target != "#" && !target.starts_with("#/"))
                fail_tool_constraint("expected a local reference", parameter_path(tool) + path);
            self(self, source.ptr(target.substr(1)), std::string(target.substr(1)));
        }
        if (const auto branches = node.find("allOf")) {
            std::size_t i = 0;
            for (auto branch : branches.array())
                self(self, branch, path + "/allOf/" + std::to_string(i++));
        }
        for (const auto* assertion : {"const", "enum", "anyOf", "oneOf"})
            if (node.contains(assertion))
                fail_tool_constraint("strict tool requires one object parameter list",
                                     parameter_path(tool) + child(path, assertion));
        if (auto props = node.find("properties"))
            for (const auto& [key, schema] : props.object())
                if (declared.insert(key).second) properties.push_back(key);
        if (auto keys = node.find("required"))
            for (auto key : keys.array())
                if (mandatory.insert(key.as_string()).second) doc.arr_push(required, doc.copy(key));
        closed |= node.find("additionalProperties").try_bool() == false;
        clauses.push_back({node, path});
    };
    visit(visit, source, "");
    if (!closed || text::schema_type_domain(source, source) != type_bit(SchemaType::Object))
        fail_tool_constraint("strict tool requires a closed object schema", parameter_path(tool));

    auto props = doc.obj();
    for (const auto name : properties) {
        auto terms = doc.arr();
        for (const auto& [node, path] : clauses) {
            const bool named = node.find("properties").contains(name);
            if (!named && !node.contains("additionalProperties")) continue;
            auto ref = doc.obj();
            const auto pointer =
                named ? child(path + "/properties", name) : path + "/additionalProperties";
            doc.obj_put(ref, "$ref", doc.str("#" + std::string(kSourcePath) + pointer));
            doc.arr_push(terms, ref);
        }
        auto schema = doc.obj();
        doc.obj_put(schema, "allOf", terms);
        doc.obj_put(props, name, schema);
    }
    auto defs     = doc.obj();
    auto original = doc.copy(json::Doc::parse(tool.schema_json, {.raw_numbers = true}).root());
    for (const auto* key : {"$schema", "$id"}) {
        if (source.contains(key)) {
            doc.obj_put(root, key, doc.copy(source.at(key)));
            doc.obj_remove(original, key);
        }
    }
    relocate_references(doc, original);
    doc.obj_put(defs, "source", original);
    doc.obj_put(root, "$defs", defs);
    doc.obj_put(root, "type", doc.str("object"));
    doc.obj_put(root, "properties", props);
    doc.obj_put(root, "required", required);
    doc.obj_put(root, "additionalProperties", doc.boolean(false));
    doc.set_root(root);
    tool.schema_json = doc.dump();
}

void prepare_strict_parameters(Contract::Tool& tool) {
    std::optional<json::Doc> doc;
    try {
        doc.emplace(json::Doc::parse(tool.schema_json));
        if (doc->root().contains("allOf") || doc->root().contains("$ref")) {
            normalize_parameter_object(tool, doc->root());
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
