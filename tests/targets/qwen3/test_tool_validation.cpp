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

// Helper to extract just the JSON string from the pair return
std::string validate(std::string_view tool_name, std::string args,
                     const std::vector<Definition>& defs) {
    auto [result, modified] = FrontendTestAccess::validate_tool_arguments(tool_name, std::move(args), defs);
    return result;
}

// ============================================================================
// EXISTING TESTS — top-level required fields (these pass)
// ============================================================================

int test_missing_required_string() {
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

    std::string result = validate("search", "{}", defs);
    auto parsed = Json::parse(result);
    int failures = 0;
    failures += check(parsed.contains("query"), "missing query key after validation");
    failures += check(parsed.contains("limit"), "missing limit key after validation");
    failures += check(parsed["query"] == "", "query default should be empty string");
    failures += check(parsed["limit"] == 0, "limit default should be 0");

    result = validate(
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

    std::string result = validate(
        "toggle", R"({"name":"light"})", defs);
    auto parsed = Json::parse(result);
    int failures = 0;
    failures += check(parsed.contains("enabled"), "missing enabled key after validation");
    failures += check(parsed["enabled"] == false, "boolean default should be false");
    failures += check(parsed["name"] == "light", "existing name should be preserved");

    return failures;
}

int test_no_required_fields() {
    Definition def;
    def.name = "optional";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {"x": {"type": "string"}}
    })");

    std::vector<Definition> defs{def};

    std::string result = validate("optional", "{}", defs);
    int failures = check(result == "{}", "no-op validation should return unchanged arguments");

    return failures;
}

int test_unknown_tool() {
    std::vector<Definition> defs;
    std::string result = validate("unknown", "{}", defs);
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

    std::string result = validate("search", "{invalid", defs);
    int failures = check(result == "{invalid",
                         "malformed JSON should be returned unchanged");

    return failures;
}

int test_default_from_schema() {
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

    std::string result = validate("config", "{}", defs);
    auto parsed = Json::parse(result);
    int failures = 0;
    failures += check(parsed.contains("mode"), "missing mode should be filled");
    failures += check(parsed["mode"] == "auto", "default should come from schema");

    return failures;
}

int test_key_order_preserved() {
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

    std::string result = validate(
        "multi", R"({"zeta":"value"})", defs);
    int failures = 0;
    failures += check(result.find(R"("zeta":)") < result.find(R"("alpha":)"),
                      "original key zeta should come before added key alpha");
    failures += check(result.find(R"("alpha":)") < result.find(R"("beta":)"),
                      "added keys should appear in schema required order");

    return failures;
}

// ============================================================================
// NEW TESTS — nested required fields (THE ACTUAL BUG)
// ============================================================================

int test_nested_required_in_object_property() {
    // BUG DEMO: required field inside a nested object is NOT validated.
    Definition def;
    def.name = "create_item";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "item": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "integer"}
                },
                "required": ["name", "value"]
            }
        },
        "required": ["item"]
    })");

    std::vector<Definition> defs{def};

    // Top-level "item" is present, but nested "name" and "value" are missing.
    std::string result = validate(
        "create_item", R"({"item":{}})", defs);
    auto parsed = Json::parse(result);
    int failures = 0;

    // These should PASS after the fix:
    failures += check(parsed["item"].contains("name"),
                      "BUG: nested 'name' not filled (top-level only validation)");
    failures += check(parsed["item"].contains("value"),
                      "BUG: nested 'value' not filled (top-level only validation)");
    if (parsed["item"].contains("name")) {
        failures += check(parsed["item"]["name"] == "",
                          "nested name default should be empty string");
        failures += check(parsed["item"]["value"] == 0,
                          "nested value default should be 0");
    }

    return failures;
}

int test_hermes_tool_call_schema() {
    // THE REAL BUG: Hermes tool_call schema with nested arguments.
    // Model emits: {"calls":[{"name":"recall","arguments":{}}]}
    // "calls" is present at top level, so top-level validation passes.
    // But nested "arguments" is missing required "query" and "tags".
    Definition def;
    def.name = "tool_call";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "arguments": {"type": "object"}
                    },
                    "required": ["name", "arguments"]
                }
            }
        },
        "required": ["calls"]
    })");

    std::vector<Definition> defs{def};

    // Model output: top-level "calls" present, but nested arguments is {}
    std::string model_output = R"({"calls":[{"name":"mcp__hindsight_semantic__recall","arguments":{}}]})";
    std::string result = validate(
        "tool_call", model_output, defs);

    // The generic tool_call schema doesn't have "query" in required (that's
    // in the nested tool's schema). So this test verifies that validation
    // doesn't crash and doesn't corrupt the output.
    auto parsed = Json::parse(result);
    int failures = 0;
    failures += check(parsed.contains("calls"), "calls should be present");
    failures += check(parsed["calls"].size() == 1, "should have 1 call");
    failures += check(parsed["calls"][0]["name"] == "mcp__hindsight_semantic__recall",
                      "tool name preserved");
    // The fix should NOT crash on this input
    failures += check(result != "", "validation should not empty the output");

    return failures;
}

int test_nested_required_in_array_items() {
    // Required fields inside array items.
    Definition def;
    def.name = "batch_create";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "label": {"type": "string"}
                    },
                    "required": ["id", "label"]
                }
            }
        },
        "required": ["items"]
    })");

    std::vector<Definition> defs{def};

    // Array item has empty object — nested required fields missing.
    std::string result = validate(
        "batch_create", R"({"items":[{}]})", defs);
    auto parsed = Json::parse(result);
    int failures = 0;

    failures += check(parsed["items"].size() == 1, "should have 1 item");
    failures += check(parsed["items"][0].contains("id"),
                      "BUG: nested array item 'id' not filled");
    failures += check(parsed["items"][0].contains("label"),
                      "BUG: nested array item 'label' not filled");
    if (parsed["items"][0].contains("id")) {
        failures += check(parsed["items"][0]["id"] == 0, "id default should be 0");
        failures += check(parsed["items"][0]["label"] == "",
                          "label default should be empty string");
    }

    return failures;
}

int test_deeply_nested_required() {
    // Three levels of nesting.
    Definition def;
    def.name = "deep";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "level1": {
                "type": "object",
                "properties": {
                    "level2": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"}
                        },
                        "required": ["field"]
                    }
                },
                "required": ["level2"]
            }
        },
        "required": ["level1"]
    })");

    std::vector<Definition> defs{def};

    std::string result = validate(
        "deep", R"({"level1":{}})", defs);
    auto parsed = Json::parse(result);
    int failures = 0;

    failures += check(parsed["level1"].contains("level2"),
                      "level1.level2 should be filled");
    if (parsed["level1"].contains("level2")) {
        failures += check(parsed["level1"]["level2"].contains("field"),
                          "level1.level2.field should be filled");
        if (parsed["level1"]["level2"].contains("field")) {
            failures += check(parsed["level1"]["level2"]["field"] == "",
                              "deep field default should be empty string");
        }
    }

    return failures;
}

int test_nested_array_of_objects_with_required() {
    // Nested array inside an object, with required fields in items.
    Definition def;
    def.name = "complex";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "config": {
                "type": "object",
                "properties": {
                    "endpoints": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string"},
                                "port": {"type": "integer"}
                            },
                            "required": ["url", "port"]
                        }
                    }
                },
                "required": ["endpoints"]
            }
        },
        "required": ["config"]
    })");

    std::vector<Definition> defs{def};

    std::string result = validate(
        "complex", R"({"config":{}})", defs);
    auto parsed = Json::parse(result);
    int failures = 0;

    failures += check(parsed["config"].contains("endpoints"),
                      "config.endpoints should be filled");
    if (parsed["config"].contains("endpoints")) {
        failures += check(parsed["config"]["endpoints"].is_array(),
                          "endpoints should be an array");
    }

    return failures;
}

int test_mixed_nested_and_top_level() {
    // Both top-level and nested required fields missing.
    Definition def;
    def.name = "mixed";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "top": {"type": "string"},
            "nested": {
                "type": "object",
                "properties": {
                    "inner": {"type": "integer"}
                },
                "required": ["inner"]
            }
        },
        "required": ["top", "nested"]
    })");

    std::vector<Definition> defs{def};

    std::string result = validate("mixed", "{}", defs);
    auto parsed = Json::parse(result);
    int failures = 0;

    failures += check(parsed.contains("top"), "top-level 'top' should be filled");
    failures += check(parsed.contains("nested"), "top-level 'nested' should be filled");
    if (parsed.contains("nested")) {
        failures += check(parsed["nested"].contains("inner"),
                          "nested 'inner' should be filled");
        if (parsed["nested"].contains("inner")) {
            failures += check(parsed["nested"]["inner"] == 0,
                              "inner default should be 0");
        }
    }

    return failures;
}

int test_nested_with_explicit_defaults() {
    // Nested required field with schema default.
    Definition def;
    def.name = "defaults";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "settings": {
                "type": "object",
                "properties": {
                    "timeout": {"type": "integer", "default": 30},
                    "retries": {"type": "integer", "default": 3}
                },
                "required": ["timeout", "retries"]
            }
        },
        "required": ["settings"]
    })");

    std::vector<Definition> defs{def};

    std::string result = validate(
        "defaults", R"({"settings":{}})", defs);
    auto parsed = Json::parse(result);
    int failures = 0;

    failures += check(parsed["settings"].contains("timeout"),
                      "settings.timeout should be filled");
    failures += check(parsed["settings"].contains("retries"),
                      "settings.retries should be filled");
    if (parsed["settings"].contains("timeout")) {
        failures += check(parsed["settings"]["timeout"] == 30,
                          "timeout should use schema default 30");
        failures += check(parsed["settings"]["retries"] == 3,
                          "retries should use schema default 3");
    }

    return failures;
}

int test_no_infinite_recursion() {
    // Ensure validation terminates on deep but finite nesting.
    Definition def;
    def.name = "deep_chain";
    def.parameters = Json::parse(R"({
        "type": "object",
        "properties": {
            "a": {"type": "object", "properties": {
                "b": {"type": "object", "properties": {
                    "c": {"type": "object", "properties": {
                        "d": {"type": "string"}
                    }, "required": ["d"]}
                }, "required": ["c"]}
            }, "required": ["b"]}
        },
        "required": ["a"]
    })");

    std::vector<Definition> defs{def};

    // Should complete without crashing
    std::string result = validate("deep_chain", "{}", defs);
    int failures = check(!result.empty(), "deep nesting should complete");

    return failures;
}

// ============================================================================
// MAIN
// ============================================================================

int main() {
    int failures = 0;

    // Existing top-level tests
    std::cout << "--- Top-level required field tests ---" << std::endl;
    failures += test_missing_required_string();
    failures += test_missing_required_boolean();
    failures += test_no_required_fields();
    failures += test_unknown_tool();
    failures += test_malformed_json();
    failures += test_default_from_schema();
    failures += test_key_order_preserved();

    // NEW: nested required field tests (demonstrate the bug)
    std::cout << "--- Nested required field tests ---" << std::endl;
    failures += test_nested_required_in_object_property();
    failures += test_hermes_tool_call_schema();
    failures += test_nested_required_in_array_items();
    failures += test_deeply_nested_required();
    failures += test_nested_array_of_objects_with_required();
    failures += test_mixed_nested_and_top_level();
    failures += test_nested_with_explicit_defaults();
    failures += test_no_infinite_recursion();

    if (failures == 0) {
        std::cout << "All tool validation tests passed." << std::endl;
    } else {
        std::cout << failures << " test(s) failed." << std::endl;
    }
    return failures;
}
