#include "common/tool_schema_utils.h"

#include "json_tree.h"
#include "ninfer/error.h"
#include "ninfer/text/json_schema.h"
#include "text_unicode.h"

#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::frontend::detail {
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

constexpr std::string_view kSourcePath = "/$defs/source";

void relocate_references(json::MutDoc& doc, json::MutVal node) {
    if (!node.is_object()) return;
    if (auto ref = node.find("$ref").try_string(); ref && ref->starts_with('#')) {
        doc.obj_put(node, "$ref",
                    doc.str("#" + std::string(kSourcePath) + std::string(ref->substr(1))));
    }
    for (const auto& [key, value] : node.object()) {
        if (key == "properties" || key == "$defs" || key == "definitions") {
            if (value.is_object()) {
                for (auto [name, schema] : value.object()) {
                    (void)name;
                    relocate_references(doc, schema);
                }
            }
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

} // namespace

void normalize_strict_object_schema(Contract::Tool& tool, json::Val source) {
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
        if (!node.is_object()) {
            fail_tool_constraint("expected a tool parameter object", parameter_path(tool) + path);
        }
        if (const auto ref = node.find("$ref")) {
            const auto target = ref.try_string().value_or("");
            if (target != "#" && !target.starts_with("#/")) {
                fail_tool_constraint("expected a local reference", parameter_path(tool) + path);
            }
            self(self, source.ptr(target.substr(1)), std::string(target.substr(1)));
        }
        if (const auto branches = node.find("allOf")) {
            std::size_t i = 0;
            for (auto branch : branches.array()) {
                self(self, branch, path + "/allOf/" + std::to_string(i++));
            }
        }
        for (const auto* assertion : {"const", "enum", "anyOf", "oneOf"}) {
            if (node.contains(assertion)) {
                fail_tool_constraint("strict tool requires one object parameter list",
                                     parameter_path(tool) + child(path, assertion));
            }
        }
        if (auto props = node.find("properties")) {
            for (const auto& [key, schema] : props.object()) {
                (void)schema;
                if (declared.insert(key).second) properties.push_back(key);
            }
        }
        if (auto keys = node.find("required")) {
            for (auto key : keys.array()) {
                if (mandatory.insert(key.as_string()).second) doc.arr_push(required, doc.copy(key));
            }
        }
        closed |= node.find("additionalProperties").try_bool() == false;
        clauses.push_back({node, path});
    };
    visit(visit, source, "");
    if (!closed || text::schema_type_domain(source, source) != type_bit(SchemaType::Object)) {
        fail_tool_constraint("strict tool requires a closed object schema", parameter_path(tool));
    }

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

json::MutVal parse_history_tool_arguments(json::MutDoc& ctx, const protocol::ToolCallRecord& call,
                                          std::size_t message_index, std::size_t call_index,
                                          bool allow_object_array) {
    const auto invalid = [&](std::string reason) -> json::MutVal {
        auto diagnostic = "messages[" + std::to_string(message_index) + "].tool_calls[" +
                          std::to_string(call_index) + "] ('" + call.name + "'): arguments " +
                          reason;
        throw RequestError(RequestErrorKind::InvalidRequest, std::move(diagnostic));
    };
    std::string_view bytes = call.arguments_json;
    namespace uni          = text::unicode_internal;
    try {
        const auto range =
            uni::trim_utf8(bytes, true, true, uni::is_python_whitespace, "tool call arguments");
        bytes = bytes.substr(range.begin, range.end - range.begin);
    } catch (const std::invalid_argument& e) {
        return invalid(std::string("contain invalid UTF-8: ") + e.what());
    }
    if (bytes.empty()) return ctx.obj();
    try {
        const auto doc   = json::Doc::parse(bytes);
        const auto value = doc.root();
        if (value.is_object()) return ctx.copy(value);
        if (!allow_object_array) return invalid("must contain a JSON object");
        if (value.is_array()) {
            for (auto item : value.array()) {
                if (!item.is_object()) return invalid("must contain an object or an array of objects");
            }
            return ctx.copy(value);
        }
        return invalid("must contain an object or an array of objects");
    } catch (const json::JsonError& e) {
        return invalid(std::string("contain invalid JSON: ") + e.what());
    }
}

json::MutVal build_prompt_tool_function(json::MutDoc& ctx, const protocol::ToolDefinition& tool) {
    using Field       = protocol::ToolPromptField;
    auto fn           = ctx.obj();
    const auto append = [&](Field field) {
        switch (field) {
        case Field::Name:
            ctx.obj_put(fn, "name", ctx.str(tool.name));
            break;
        case Field::Description:
            ctx.obj_put(fn, "description", ctx.str(tool.description));
            break;
        case Field::Parameters:
            ctx.obj_put(fn, "parameters", ctx.copy(json::Doc::parse(tool.parameters_json).root()));
            break;
        case Field::Strict:
            ctx.obj_put(fn, "strict", ctx.boolean(tool.strict));
            break;
        case Field::InputExamples:
            ctx.obj_put(fn, "input_examples",
                        ctx.copy(json::Doc::parse(*tool.input_examples_json).root()));
            break;
        }
    };
    if (tool.prompt_fields.empty()) {
        append(Field::Name);
        if (tool.has_description || !tool.description.empty()) append(Field::Description);
        if (!tool.parameters_json.empty()) append(Field::Parameters);
        if (tool.input_examples_json) append(Field::InputExamples);
        if (tool.has_strict || tool.strict) append(Field::Strict);
    } else {
        for (auto field : tool.prompt_fields) append(field);
    }
    return fn;
}

} // namespace ninfer::frontend::detail
