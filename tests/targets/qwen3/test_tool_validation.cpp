#include "targets/qwen3/impl/frontend/test_access.h"
#include "targets/qwen3/impl/frontend/token_grammar.h"

#include <iostream>
#include <string>
#include <vector>

using Json = nlohmann::ordered_json;
using FrontendTestAccess = ninfer::targets::qwen3::FrontendTestAccess;
using Definition         = ninfer::targets::qwen3::TokenGrammarData::Definition;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int test_missing_required_string() {
    // Schema requires "query" (string) and "limit" (integer).
    Definition def;
    def.name = "search";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "search term"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100}
        },
        "required": ["query", "limit"]
    })");

    std::vector<Definition> defs{def};

    // Model emitted empty arguments — both required fields missing.
    std::string result = FrontendTestAccess::validate_tool_arguments(
        "search", "{}", defs);
    auto parsed = Json::parse(result);
    int failures = 0;
    failures += check(parsed.contains("query"), "missing query key after validation");
    failures += check(parsed.contains("limit"), "missing limit key after validation");
    failures += check(parsed["query"] == "", "query default should be empty string");
    failures += check(parsed["limit"] == 0, "limit default should be 0");

    // Model emitted one field — only limit missing.
    result = FrontendTestAccess::validate_tool_arguments(
        "search", R"({"query":"hello"})", defs);
    parsed = Json::parse(result);
    failures += check(parsed.contains("query") && parsed["query"] == "hello",
                      "existing query should be preserved");
    failures += check(parsed.contains("limit") && parsed["limit"] == 0,
                      "missing limit should be filled with 0");

    return failures;
}

int test_missing_required_boolean() {
    Definition def;
    def.name = "toggle";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "enabled": {"type": "boolean"},
            "name": {"type": "string"}
        },
        "required": ["enabled"]
    })");

    std::vector<Definition> defs{def};

    std::string result = FrontendTestAccess::validate_tool_arguments(
        "toggle", R"({"name":"light"})", defs);
    auto parsed = Json::parse(result);
    int failures = 0;
    failures += check(parsed.contains("enabled"), "missing enabled key after validation");
    failures += check(parsed["enabled"] == false, "boolean default should be false");
    failures += check(parsed["name"] == "light", "existing name should be preserved");

    return failures;
}

int test_no_required_fields() {
    // Schema with no required array — validation is a no-op.
    Definition def;
    def.name = "optional";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {"x": {"type": "string"}}
    })");

    std::vector<Definition> defs{def};

    std::string result = FrontendTestAccess::validate_tool_arguments(
        "optional", "{}", defs);
    int failures = check(result == "{}", "no-op validation should return unchanged arguments");

    return failures;
}

int test_unknown_tool() {
    // Tool not in definitions — validation is a no-op.
    std::vector<Definition> defs;
    std::string result = FrontendTestAccess::validate_tool_arguments(
        "unknown", "{}", defs);
    int failures = check(result == "{}", "unknown tool should return unchanged arguments");

    return failures;
}

int test_malformed_json() {
    Definition def;
    def.name = "search";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"]
    })");
    std::vector<Definition> defs{def};

    // Malformed JSON — should be returned as-is (not crash).
    std::string result = FrontendTestAccess::validate_tool_arguments(
        "search", "{invalid", defs);
    int failures = check(result == "{invalid",
                         "malformed JSON should be returned unchanged");

    return failures;
}

int test_default_from_schema() {
    // Schema with explicit default value.
    Definition def;
    def.name = "config";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "mode": {"type": "string", "default": "auto"}
        },
        "required": ["mode"]
    })");
    std::vector<Definition> defs{def};

    std::string result = FrontendTestAccess::validate_tool_arguments(
        "config", "{}", defs);
    auto parsed = Json::parse(result);
    int failures = 0;
    failures += check(parsed.contains("mode"), "missing mode should be filled");
    failures += check(parsed["mode"] == "auto", "default should come from schema");

    return failures;
}

int test_key_order_preserved() {
    // ordered_json must preserve original key order; new keys appended at end.
    Definition def;
    def.name = "multi";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "zeta": {"type": "string"},
            "alpha": {"type": "string"},
            "beta": {"type": "integer"}
        },
        "required": ["zeta", "alpha", "beta"]
    })");
    std::vector<Definition> defs{def};

    // Original has only zeta; alpha and beta are added.
    std::string result = FrontendTestAccess::validate_tool_arguments(
        "multi", R"({"zeta":"value"})", defs);
    int failures = 0;
    // Key order: zeta (original), then alpha, beta (appended in schema required order).
    failures += check(result.find(R"("zeta":)" ) < result.find(R"("alpha":)"),
                      "original key zeta should come before added key alpha");
    failures += check(result.find(R"("alpha":)" ) < result.find(R"("beta":)"),
                      "added keys should appear in schema required order");

    return failures;
}

int main() {
    int failures = 0;
    failures += test_missing_required_string();
    failures += test_missing_required_boolean();
    failures += test_no_required_fields();
    failures += test_unknown_tool();
    failures += test_malformed_json();
    failures += test_default_from_schema();
    failures += test_key_order_preserved();
    if (failures == 0) {
        std::cout << "All tool validation tests passed." << std::endl;
    } else {
        std::cout << failures << " test(s) failed." << std::endl;
    }
    return failures;
}
