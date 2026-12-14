#include "json_schema_internal.h"
#include "schema_composition.h"
#include "json_number_check.h"
#include "json_tree.h"
#include "json_string_grammar.h"
#include "json_number.h"
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::text {
namespace {
using json::MutDoc;
using json::MutVal;
using detail::child;
using Kind = RequestErrorKind;

[[noreturn]] void fail(Kind kind, const std::string& path, const std::string& message) {
    throw RequestError(kind, message + " at " + (path.empty() ? "/" : path), path);
}

bool annotation(std::string_view key) {
    static const std::unordered_set<std::string_view> keys{
        "title",    "description", "default", "examples", "$comment", "deprecated",
        "readOnly", "writeOnly",   "$schema", "$id",      "$defs",    "definitions"};
    return keys.contains(key);
}

bool matches_type(MutVal value, std::string_view type) {
    if (type == "object") return value.is_object();
    if (type == "array") return value.is_array();
    if (type == "string") return value.is_string();
    if (type == "boolean") return value.is_bool();
    if (type == "null") return value.is_null();
    if (type == "number") return value.is_number();
    if (type == "integer")
        return value.is_int() || (value.is_real() && std::floor(value.as_f64()) == value.as_f64());
    return false;
}

void check_literal(MutVal value, const std::string& path) {
    if ((value.is_uint() &&
         value.as_u64() > std::uint64_t(std::numeric_limits<std::int64_t>::max())) ||
        (value.is_real() && std::abs(value.as_f64()) >= 0x1p63))
        fail(Kind::UnsupportedJsonSchema, path,
             "const/enum integers must fit signed 64-bit integers");
    if (value.is_object()) {
        for (const auto& [key, item] : value.object()) check_literal(item, child(path, key));
    } else if (value.is_array()) {
        std::size_t index = 0;
        for (auto item : value.array()) check_literal(item, child(path, std::to_string(index++)));
    }
}

class Schema {
public:
    Schema(MutDoc& document, bool validate_source, bool is_draft7)
        : doc(document), source_validation(validate_source), draft7(is_draft7) {}

    MutDoc& doc;
    bool source_validation;
    bool draft7;
    std::vector<std::pair<std::string, std::string>> references;
    std::unordered_set<std::string> locations;

    void check(MutVal node, const std::string& path) {
        locations.insert(path);
        if (node.is_bool()) return;
        if (!node.is_object())
            fail(Kind::InvalidJsonSchema, path, "schema must be an object or boolean");
        static const std::unordered_set<std::string_view> keywords{"type",
                                                                   "properties",
                                                                   "required",
                                                                   "additionalProperties",
                                                                   "items",
                                                                   "prefixItems",
                                                                   "additionalItems",
                                                                   "minItems",
                                                                   "maxItems",
                                                                   "minLength",
                                                                   "maxLength",
                                                                   "pattern",
                                                                   "minimum",
                                                                   "maximum",
                                                                   "exclusiveMinimum",
                                                                   "exclusiveMaximum",
                                                                   "const",
                                                                   "enum",
                                                                   "anyOf",
                                                                   "oneOf",
                                                                   "allOf",
                                                                   "$ref"};
        for (const auto& [key, value] : node.object()) {
            if (!annotation(key) && !keywords.contains(key))
                fail(Kind::UnsupportedJsonSchema, child(path, key),
                     "unsupported schema keyword: " + std::string(key));
        }
        if (node.contains("prefixItems") && draft7)
            fail(Kind::UnsupportedJsonSchema, child(path, "prefixItems"),
                 "draft-07 tuples use an items array");
        if (node.contains("additionalItems") && !draft7)
            fail(Kind::UnsupportedJsonSchema, child(path, "additionalItems"),
                 "2020-12 tuples use prefixItems and items");
        if (node.contains("$schema")) {
            const auto& dialect = node.at("$schema");
            if (!dialect.is_string())
                fail(Kind::InvalidJsonSchema, child(path, "$schema"), "dialect must be a string");
            const auto name = dialect.as_string();
            if (name != "https://json-schema.org/draft/2020-12/schema" &&
                name != "https://json-schema.org/draft/2020-12/schema#" &&
                name != "http://json-schema.org/draft-07/schema#" &&
                name != "https://json-schema.org/draft-07/schema#")
                fail(Kind::UnsupportedJsonSchema, child(path, "$schema"),
                     "unsupported JSON Schema dialect");
        }
        if (node.contains("$id")) {
            if (!node.at("$id").is_string())
                fail(Kind::InvalidJsonSchema, child(path, "$id"), "$id must be a string");
            if (!path.empty())
                fail(Kind::UnsupportedJsonSchema, child(path, "$id"),
                     "nested reference scopes are not supported");
        }
        for (const char* key : {"$defs", "definitions"}) {
            if (!node.contains(key)) continue;
            if (!node.at(key).is_object())
                fail(Kind::InvalidJsonSchema, child(path, key), "definitions must be an object");
            for (const auto& [name, definition] : node.at(key).object())
                check(definition, child(child(path, key), name));
        }
        for (const char* key : {"$ref", "anyOf", "oneOf", "allOf"}) {
            if (!node.contains(key)) continue;
            for (const auto& [sibling, value] : node.object()) {
                if ((!source_validation || (draft7 && std::string_view(key) == "$ref")) &&
                    sibling != key && !annotation(sibling))
                    fail(Kind::UnsupportedJsonSchema, child(path, sibling),
                         "assertion siblings of " + std::string(key) + " are not supported");
            }
            if (std::string_view(key) == "$ref") {
                if (!node.at(key).is_string())
                    fail(Kind::InvalidJsonSchema, child(path, key), "$ref must be a string");
                const auto ref = node.at(key).as_string();
                if (ref != "#" && !ref.starts_with("#/"))
                    fail(Kind::UnsupportedJsonSchema, child(path, key),
                         "only local JSON Pointer references are supported");
                references.emplace_back(std::string(ref.substr(1)), child(path, key));
            } else {
                if (!node.at(key).is_array() || node.at(key).empty())
                    fail(Kind::InvalidJsonSchema, child(path, key),
                         "schema alternatives must be a nonempty array");
                if (!source_validation && std::string_view(key) == "allOf" &&
                    node.at(key).size() != 1 &&
                    !std::all_of(node.at(key).array().begin(), node.at(key).array().end(),
                                 [](const auto& branch) {
                                     return branch.is_object() &&
                                            branch.find("type").try_string() == "string";
                                 }))
                    fail(Kind::UnsupportedJsonSchema, child(path, key),
                         "allOf cannot be reduced to supported constraints");
                std::size_t index = 0;
                for (auto item : node.at(key).array())
                    check(item, child(child(path, key), std::to_string(index++)));
            }
            if (!source_validation) return;
        }
        std::set<std::string_view> types;
        if (node.contains("type")) {
            const auto add = [&](MutVal value) {
                if (!value.is_string())
                    fail(Kind::InvalidJsonSchema, child(path, "type"),
                         "type must name a JSON type");
                const auto type = value.as_string();
                if (type != "object" && type != "array" && type != "string" && type != "integer" &&
                    type != "number" && type != "boolean" && type != "null")
                    fail(Kind::InvalidJsonSchema, child(path, "type"),
                         "unknown JSON type: " + std::string(type));
                if (!types.insert(type).second)
                    fail(Kind::InvalidJsonSchema, child(path, "type"), "duplicate JSON type");
            };
            if (node.at("type").is_array()) {
                if (node.at("type").empty())
                    fail(Kind::InvalidJsonSchema, child(path, "type"),
                         "type array must not be empty");
                for (auto type : node.at("type").array()) add(type);
            } else
                add(node.at("type"));
        }
        if (node.contains("const") || node.contains("enum")) {
            const bool constant = node.contains("const");
            const char* key     = constant ? "const" : "enum";
            for (const auto& [sibling, value] : node.object())
                if (!source_validation && sibling != key && sibling != "type" &&
                    !annotation(sibling))
                    fail(Kind::UnsupportedJsonSchema, child(path, sibling),
                         "finite values support only a type assertion alongside const/enum");
            if (node.contains("enum")) {
                if (!node.at("enum").is_array() || node.at("enum").empty())
                    fail(Kind::InvalidJsonSchema, child(path, "enum"),
                         "enum must be a nonempty array");
                check_literal(node.at("enum"), child(path, "enum"));
            }
            if (constant) check_literal(node.at("const"), child(path, "const"));
            if (!source_validation) {
                const auto admitted = [&](MutVal value) {
                    return types.empty() ||
                           std::any_of(types.begin(), types.end(),
                                       [&](const auto& t) { return matches_type(value, t); });
                };
                const auto impossible = [&] {
                    // Definitions remain addressable even when their containing schema admits no
                    // value.
                    std::vector<std::string_view> assertions;
                    for (const auto& [name, value] : node.object())
                        if (!annotation(name)) assertions.push_back(name);
                    for (auto name : assertions) doc.obj_remove(node, name);
                    auto all_of = doc.arr();
                    doc.arr_push(all_of, doc.boolean(false));
                    doc.obj_put(node, "allOf", all_of);
                };
                if (constant) {
                    if (!admitted(node.at(key))) impossible();
                } else {
                    auto filtered = doc.arr();
                    for (auto value : node.at(key).array())
                        if (admitted(value)) doc.arr_push(filtered, doc.copy(value));
                    if (filtered.empty())
                        impossible();
                    else
                        doc.obj_put(node, key, filtered);
                }
                return;
            }
        }
        // Without type, typed assertions apply only to their own instance types. Preserve that
        // JSON Schema meaning instead of silently treating the whole schema as unrestricted.
        if (!source_validation && types.empty()) {
            bool assertions = false;
            for (const auto& [key, value] : node.object()) assertions |= !annotation(key);
            if (assertions) {
                auto all_types = doc.arr();
                for (const char* type :
                     {"object", "array", "string", "number", "boolean", "null"}) {
                    doc.arr_push(all_types, doc.str(type));
                    types.insert(type);
                }
                doc.obj_put(node, "type", all_types);
            }
        }
        for (const char* key : {"minItems", "maxItems", "minLength", "maxLength"}) {
            if (!node.contains(key)) continue;
            const auto& value = node.at(key);
            if (!value.try_u64())
                fail(Kind::InvalidJsonSchema, child(path, key),
                     "bound must be a nonnegative integer");
            if (value.as_u64() > std::numeric_limits<std::int32_t>::max())
                fail(Kind::UnsupportedJsonSchema, child(path, key),
                     "length bound exceeds the supported range");
        }
        xgrammar::NumberRange number_range;
        for (const char* key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}) {
            if (!node.contains(key)) continue;
            const auto& value = node.at(key);
            if (!value.is_number())
                fail(Kind::InvalidJsonSchema, child(path, key), "numeric bound must be a number");
            if (value.is_uint() &&
                value.as_u64() > std::uint64_t(std::numeric_limits<std::int64_t>::max()))
                fail(Kind::UnsupportedJsonSchema, child(path, key),
                     "integer bounds must fit signed 64-bit integers");
            if (!source_validation && types.contains("integer") && !value.is_int())
                fail(Kind::UnsupportedJsonSchema, child(path, key),
                     "integer interval was not reduced to whole-number bounds");
            if (types.contains("integer") &&
                ((std::string_view(key) == "exclusiveMinimum" &&
                  value.try_i64() == std::numeric_limits<std::int64_t>::max()) ||
                 (std::string_view(key) == "exclusiveMaximum" &&
                  value.try_i64() == std::numeric_limits<std::int64_t>::min())))
                fail(Kind::UnsupportedJsonSchema, child(path, key),
                     "exclusive bound requires integers beyond the supported range");
            auto endpoint = xgrammar::DecimalNumber::Parse(value.dump());
            const std::string_view name(key);
            if (name == "minimum" || name == "exclusiveMinimum")
                number_range.Lower(std::move(endpoint), name.starts_with("exclusive"));
            else
                number_range.Upper(std::move(endpoint), name.starts_with("exclusive"));
        }
        if (!source_validation && types.contains("number") && !number_range.HasPublishableValue())
            fail(Kind::UnsupportedJsonSchema, path, "numeric interval has no publishable value");
        if (node.contains("pattern")) {
            if (!node.at("pattern").is_string())
                fail(Kind::InvalidJsonSchema, child(path, "pattern"), "pattern must be a string");
        }
        if (node.contains("pattern") && (source_validation || types.contains("string"))) {
            try {
                (void)xgrammar::JSONStringPattern(std::string(node.at("pattern").as_string()));
            } catch (const std::exception& error) {
                fail(Kind::UnsupportedJsonSchema, child(path, "pattern"), error.what());
            }
        }
        if (node.contains("properties")) {
            if (!node.at("properties").is_object())
                fail(Kind::InvalidJsonSchema, child(path, "properties"),
                     "properties must be an object");
            for (const auto& [key, value] : node.at("properties").object())
                check(value, child(child(path, "properties"), key));
        }
        if (node.contains("required")) {
            if (!node.at("required").is_array())
                fail(Kind::InvalidJsonSchema, child(path, "required"), "required must be an array");
            std::set<std::string_view> names;
            for (auto item : node.at("required").array()) {
                if (!item.is_string() || !names.insert(item.as_string()).second)
                    fail(Kind::InvalidJsonSchema, child(path, "required"),
                         "required must contain distinct property names");
                if (!source_validation && (!node.contains("properties") ||
                                           !node.at("properties").contains(item.as_string())))
                    fail(Kind::UnsupportedJsonSchema, child(path, "required"),
                         "required properties must be declared in properties");
            }
        }
        for (const char* key :
             {"items", "prefixItems", "additionalItems", "additionalProperties"}) {
            if (!node.contains(key)) continue;
            const bool tuple =
                std::string_view(key) == "prefixItems" ||
                (draft7 && std::string_view(key) == "items" && node.at(key).is_array());
            if (tuple) {
                if (!node.at(key).is_array() || node.at(key).empty())
                    fail(Kind::InvalidJsonSchema, child(path, key),
                         "tuple positions must be a nonempty array of schemas");
                std::size_t index = 0;
                for (auto item : node.at(key).array())
                    check(item, child(child(path, key), std::to_string(index++)));
            } else {
                check(node.at(key), child(path, key));
            }
        }
    }
};
} // namespace

std::string prepare_json_schema(std::string_view source) {
    auto parsed = [&] {
        try {
            return parse_json_numbers(source);
        } catch (const json::JsonError& error) { fail(Kind::InvalidJsonSchema, {}, error.what()); }
    }();
    if (const auto pointer = inexact_schema_number(parsed))
        fail(Kind::UnsupportedJsonSchema, *pointer,
             "numeric schema value cannot be preserved by the JSON number representation");
    const auto root    = parsed.value.root();
    const auto dialect = root.find("$schema").try_string();
    const bool draft7  = dialect && dialect->find("draft-07") != std::string_view::npos;
    Schema schema(parsed.value, true, draft7);
    schema.check(root, {});
    for (const auto& [pointer, path] : schema.references) {
        const auto target = root.ptr(pointer);
        if (!target) fail(Kind::InvalidJsonSchema, path, "unresolved local reference");
        if (!schema.locations.contains(pointer) || (!target.is_object() && !target.is_bool()))
            fail(Kind::UnsupportedJsonSchema, path, "reference target is not a schema location");
    }
    auto normalized = normalize_schema_composition(root, draft7);
    Schema prepared(normalized.schema, false, false);
    const auto normalized_root = normalized.schema.root();
    try {
        prepared.check(normalized_root, {});
    } catch (const RequestError& error) {
        std::string pointer = error.pointer();
        std::size_t matched = 0;
        for (const auto& [generated, source] : normalized.origins)
            if (generated.size() > matched &&
                (error.pointer() == generated || error.pointer().starts_with(generated + "/"))) {
                pointer = source + error.pointer().substr(generated.size());
                matched = generated.size();
            }
        if (pointer == error.pointer()) throw;
        std::string message      = error.what();
        const std::string suffix = " at " + (error.pointer().empty() ? "/" : error.pointer());
        if (message.ends_with(suffix)) message.resize(message.size() - suffix.size());
        throw RequestError(error.kind(), message + " at " + (pointer.empty() ? "/" : pointer),
                           pointer);
    }
    if (normalized_root.try_bool() == false)
        fail(Kind::UnsatisfiableJsonSchema, {}, "schema cannot accept any value");
    return normalized.schema.dump();
}

xgrammar::Grammar build_json_grammar(const OutputConstraint& constraint) {
    try {
        if (!constraint.choices.empty())
            throw RequestError(Kind::InvalidJsonSchema,
                               "JSON constraints do not accept literal alternatives");
        std::string source;
        if (constraint.kind == OutputConstraintKind::JsonObject && constraint.source.empty())
            source = R"({"type":"object"})";
        else if (constraint.kind == OutputConstraintKind::JsonSchema)
            source = prepare_json_schema(constraint.source);
        else
            throw RequestError(Kind::InvalidJsonSchema,
                               "expected JSON object or schema constraint");
        auto grammar = xgrammar::Grammar::FromJSONSchema(
            source, true, std::nullopt, std::pair<std::string, std::string>{",", ":"}, false,
            kMaxJsonWhitespace, false, false);
        auto whitespace = xgrammar::Grammar::FromEBNF("root ::= [ \\t\\r\\n]{0," +
                                                      std::to_string(kMaxJsonEdgeWhitespace) + "}");
        return xgrammar::Grammar::Concat({whitespace, grammar, whitespace});
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? Kind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? Kind::UnsatisfiableJsonSchema
                              : Kind::InvalidJsonSchema;
        throw RequestError(kind,
                           std::string(error.what()) + " at " +
                               (error.pointer.empty() ? "/" : error.pointer),
                           error.pointer);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(Kind::InvalidJsonSchema, error.what());
    } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
        throw RequestError(Kind::InvalidJsonSchema, error.what());
    }
}
} // namespace ninfer::text
