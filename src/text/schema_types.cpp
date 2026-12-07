#include "ninfer/text/json_schema.h"
#include "ninfer/text/schema_composition.h"
#include <cmath>
#include <set>

namespace ninfer::text {
using json::Val;

namespace {
constexpr std::uint8_t type_bit(SchemaType type) { return static_cast<std::uint8_t>(type); }

bool schema_type(std::string_view name, SchemaType& type) {
    if (name == "null") {
        type = SchemaType::Null;
    } else if (name == "boolean") {
        type = SchemaType::Boolean;
    } else if (name == "integer") {
        type = SchemaType::Integer;
    } else if (name == "number") {
        type = SchemaType::Number;
    } else if (name == "string") {
        type = SchemaType::String;
    } else if (name == "object") {
        type = SchemaType::Object;
    } else if (name == "array") {
        type = SchemaType::Array;
    } else {
        return false;
    }
    return true;
}

bool compile_direct_types(Val type_definition, SchemaTypes& types) {
    types = {};
    if (type_definition.is_string()) {
        SchemaType type;
        if (!schema_type(type_definition.as_string(), type)) { return false; }
        types.bits = type_bit(type);
        return true;
    }
    if (!type_definition.is_array() || type_definition.empty()) { return false; }
    for (auto member : type_definition.array()) {
        if (!member.is_string()) { return false; }
        SchemaType type;
        if (!schema_type(member.as_string(), type)) { return false; }
        types.bits |= type_bit(type);
    }
    return types.bits != 0;
}

Val resolve(Val node, Val document, std::set<std::string_view>& seen) {
    if (!node.is_object()) return node;
    if (node.contains("$ref") && node.at("$ref").is_string()) {
        const auto ref = node.at("$ref").as_string();
        if ((ref != "#" && !ref.starts_with("#/")) || !seen.insert(ref).second)
            throw RequestError(RequestErrorKind::UnsupportedJsonSchema,
                               "schema requires resolvable local references");
        const auto target = document.ptr(ref.substr(1));
        if (!target) throw json::JsonError("unresolved local reference");
        return resolve(target, document, seen);
    }
    if (node.contains("allOf") && node.at("allOf").is_array() && node.at("allOf").size() == 1)
        return resolve(node.at("allOf").at(0), document, seen);
    return node;
}

std::uint8_t value_type(Val value) {
    if (value.is_string()) return type_bit(SchemaType::String);
    if (value.is_bool()) return type_bit(SchemaType::Boolean);
    if (value.is_null()) return type_bit(SchemaType::Null);
    if (value.is_object()) return type_bit(SchemaType::Object);
    if (value.is_array()) return type_bit(SchemaType::Array);
    // JSON Schema classifies numbers by value: 1.0 belongs to the integer domain too.
    const bool integer =
        value.is_int() || (value.is_real() && std::floor(value.as_f64()) == value.as_f64());
    return type_bit(integer ? SchemaType::Integer : SchemaType::Number);
}

struct TypeDomain {
    std::uint8_t bits = 0x7f;
    bool known        = false;

    void intersect(TypeDomain other) {
        bits &= other.bits;
        known |= other.known;
    }
};

// Encoding hints inspect only type-bearing assertions. Unknown constraints and unresolved
// references remain unconstrained; language validation belongs to prepare_json_schema.
struct Ancestor {
    Val node;
    const Ancestor* parent;
};

TypeDomain domain(Val node, Val document, const Ancestor* parent = nullptr) {
    if (node.is_bool()) return node.as_bool() ? TypeDomain{} : TypeDomain{0, true};
    if (!node.is_object()) return {};
    for (auto ancestor = parent; ancestor; ancestor = ancestor->parent)
        if (node.same_node(ancestor->node)) return {};
    const Ancestor current{node, parent};
    TypeDomain result;
    if (node.contains("$ref") && node.at("$ref").is_string()) {
        const auto ref = node.at("$ref").as_string();
        if (ref == "#" || ref.starts_with("#/"))
            if (const auto target = document.ptr(ref.substr(1)))
                result.intersect(domain(target, document, &current));
        // draft-07 ignores assertion siblings of $ref.
        if (document.is_object() && document.contains("$schema") &&
            (document.find("$schema").try_string() == "http://json-schema.org/draft-07/schema#" ||
             document.find("$schema").try_string() == "https://json-schema.org/draft-07/schema#"))
            return result;
    }
    if (node.contains("type")) {
        SchemaTypes direct;
        if (compile_direct_types(node.at("type"), direct)) {
            if (direct.bits & type_bit(SchemaType::Number))
                direct.bits |= type_bit(SchemaType::Integer);
            result.intersect({direct.bits, true});
        }
    }
    if (node.contains("const")) result.intersect({value_type(node.at("const")), true});
    if (node.contains("enum") && node.at("enum").is_array()) {
        std::uint8_t values = 0;
        for (auto item : node.at("enum").array()) values |= value_type(item);
        result.intersect({values, true});
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        if (!node.contains(key) || !node.at(key).is_array() || node.at(key).empty()) continue;
        TypeDomain combined{0, true};
        for (auto branch : node.at(key).array()) {
            const auto candidate = domain(branch, document, &current);
            combined.bits |= candidate.bits;
            combined.known &= candidate.known;
        }
        result.intersect(combined);
    }
    if (node.contains("allOf") && node.at("allOf").is_array())
        for (auto branch : node.at("allOf").array())
            result.intersect(domain(branch, document, &current));
    return result;
}

} // namespace

bool read_schema_types(Val schema, Val document, SchemaTypes& types) {
    const auto result = domain(schema, document);
    types.bits        = result.known ? result.bits : 0;
    return types.bits != 0;
}

std::uint8_t schema_type_domain(Val schema, Val document) { return domain(schema, document).bits; }

Val resolve_schema(Val schema, Val document) {
    std::set<std::string_view> seen;
    return resolve(schema, document, seen);
}
} // namespace ninfer::text
