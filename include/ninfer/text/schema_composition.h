#pragma once

#include "ninfer/json/json.h"
#include "ninfer/text/json_schema.h"

#include <string>
#include <utility>
#include <vector>

namespace ninfer::text {

// Type hints follow local references and type-bearing assertions without validating a schema
// or enforcing its value constraints. An unresolved domain returns false.
bool read_schema_types(json::Val schema, json::Val document, SchemaTypes& types);

// Strict domain inspection and root resolution consume prepare_json_schema output.
std::uint8_t schema_type_domain(json::Val schema, json::Val document);
json::Val resolve_schema(json::Val schema, json::Val document);

struct NormalizedSchema {
    json::MutDoc schema;
    std::vector<std::pair<std::string, std::string>> origins;
};

// Reduce a source validated by prepare_json_schema before vocabulary compilation.
// References remain a graph; dialect and keyword validation belong to the caller.
NormalizedSchema normalize_schema_composition(json::MutVal source, bool draft7 = false);

} // namespace ninfer::text
