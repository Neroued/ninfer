#pragma once

#include "ninfer/json/json.h"
#include "ninfer/text/constraint.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace ninfer::text {

enum class SchemaType : std::uint8_t {
    Null    = 1U << 0U,
    Boolean = 1U << 1U,
    Integer = 1U << 2U,
    Number  = 1U << 3U,
    String  = 1U << 4U,
    Object  = 1U << 5U,
    Array   = 1U << 6U,
};

struct SchemaTypes {
    std::uint8_t bits = 0;
};

// Consecutive formatting bytes in the model's JSON language, outside string payloads.
inline constexpr int kMaxJsonEdgeWhitespace = 4;
inline constexpr int kMaxJsonWhitespace     = 32;

// Validate the supported JSON Schema dialect, retaining property order and literal data.
// Returns normalized schema text for the grammar compiler; errors carry a JSON Pointer.
std::string prepare_json_schema(std::string_view source);

// Pure yyjson type inspection (zero XGrammar dependency, safe for ninfer-router).
// Type hints follow local references and type-bearing assertions without validating a schema
// or enforcing its value constraints. An unresolved domain returns false.
bool read_schema_types(json::Val schema, json::Val document, SchemaTypes& types);
std::uint8_t schema_type_domain(json::Val schema, json::Val document);
json::Val resolve_schema(json::Val schema, json::Val document);

} // namespace ninfer::text
