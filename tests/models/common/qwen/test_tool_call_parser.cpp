#include "tool_decoder_test_support.h"
#include "models/common/qwen/frontend/tool_call_parser.h"
#include "models/common/qwen/frontend/tool_format.h"

#include <nlohmann/json.hpp>

#include <initializer_list>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using tool_decoder_test::feed;
using tool_decoder_test::finish;
using tool_decoder_test::completed;

using Json   = nlohmann::json;
namespace fi = ninfer::models::qwen::frontend;

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

std::string tool_definition(const std::string& tool_name, Json properties,
                            Json required = Json::array()) {
    Json parameters{{"type", "object"}, {"properties", std::move(properties)}};
    if (!required.empty()) { parameters["required"] = std::move(required); }
    return Json{{"type", "function"},
                {"function", Json{{"name", tool_name}, {"parameters", std::move(parameters)}}}}
        .dump();
}

std::shared_ptr<const fi::ToolCallOutputContract>
contract_from_definitions(const std::vector<std::string>& definitions) {
    return fi::build_tool_call_output_contract(definitions);
}

std::shared_ptr<const fi::ToolCallOutputContract> output_contract_for(const std::string& tool_name,
                                                                      Json properties) {
    const std::vector<std::string> definitions = {
        tool_definition(tool_name, std::move(properties))};
    return contract_from_definitions(definitions);
}

fi::ToolCallOutputContract contract_for(const std::string& tool_name, Json properties) {
    return *output_contract_for(tool_name, std::move(properties));
}

std::string
tool_call(std::string_view tool_name,
          std::initializer_list<std::pair<std::string_view, std::string_view>> parameters = {}) {
    std::string text = "<tool_call>\n<function=";
    text.append(tool_name);
    text += ">\n";
    for (const auto& [name, value] : parameters) {
        text += "<parameter=";
        text.append(name);
        text += ">\n";
        text.append(value);
        text += "\n</parameter>\n";
    }
    text += "</function>\n</tool_call>";
    return text;
}

int check_fallback(const std::string& text, const fi::ToolCallOutputContract& contract,
                   ninfer::ToolCallParseFallbackReason reason, std::string_view message) {
    const auto parsed = fi::parse_qwen_tool_call_output(text, 64, contract);
    return check(!parsed.is_tool_call_response && parsed.content == text &&
                     parsed.tool_calls.empty() && parsed.diagnostics.marker_seen &&
                     parsed.diagnostics.fallback_reason == reason,
                 std::string(message));
}

int check_invalid(const std::string& text, const fi::ToolCallOutputContract& contract,
                  std::string_view message) {
    try {
        (void)fi::parse_qwen_tool_call_output(text, 64, contract);
    } catch (const ninfer::RequestError& error) {
        return check(error.kind() == ninfer::RequestErrorKind::InvalidToolOutput,
                     std::string(message));
    }
    return check(false, std::string(message));
}

int check_parameter_schema_mismatch(const fi::ToolCallOutputContract& contract,
                                    std::string_view parameter_name, std::string_view value,
                                    std::string_view expected_json_value,
                                    std::string_view message) {
    const auto parsed = fi::parse_qwen_tool_call_output(
        tool_call("configure", {{parameter_name, value}}), 64, contract);
    const std::string expected_arguments = "{" + Json(std::string(parameter_name)).dump() + ":" +
                                           std::string(expected_json_value) + "}";
    return check(
        parsed.is_tool_call_response && parsed.content.empty() && parsed.tool_calls.size() == 1 &&
            parsed.tool_calls.front().arguments_json == expected_arguments &&
            parsed.diagnostics.marker_seen && parsed.diagnostics.structured_call_count == 1 &&
            parsed.diagnostics.schema_mismatch_arguments == 1 &&
            parsed.diagnostics.fallback_reason == ninfer::ToolCallParseFallbackReason::None,
        std::string(message));
}

int test_untyped_parameters() {
    const auto contract = contract_for("get_weather", Json::object());
    const auto parsed   = fi::parse_qwen_tool_call_output("Calling weather.\n"
                                                            "<tool_call>\n"
                                                            "<function=get_weather>\n"
                                                            "<parameter=city>\nParis\n</parameter>\n"
                                                            "<parameter=days>\n2\n</parameter>\n"
                                                            "</function>\n"
                                                            "</tool_call>",
                                                          64, contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response, "untyped call was not parsed");
    failures += check(parsed.content == "Calling weather.", "content prefix was not trimmed");
    failures += check(parsed.tool_calls.size() == 1, "untyped call count changed");
    if (parsed.tool_calls.size() != 1) { return failures; }
    failures += check(parsed.tool_calls.front().name == "get_weather", "function name changed");
    const Json args = Json::parse(parsed.tool_calls.front().arguments_json);
    failures += check(args.at("city") == "Paris", "untyped string inference changed");
    failures += check(args.at("days") == 2, "untyped JSON inference changed");
    return failures;
}

int test_multiple_calls() {
    const auto contract = contract_from_definitions(
        {tool_definition("first", Json::object()), tool_definition("second", Json::object())});
    const std::string text = tool_call("first", {{"payload", "{\"ok\":true,\"items\":[1,2]}"}}) +
                             "\n" + tool_call("second", {{"value", "plain text"}});
    const auto parsed = fi::parse_qwen_tool_call_output(text, 64, *contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 2,
                      "multiple complete calls were not parsed");
    if (parsed.tool_calls.size() != 2) { return failures; }
    const Json first  = Json::parse(parsed.tool_calls[0].arguments_json);
    const Json second = Json::parse(parsed.tool_calls[1].arguments_json);
    failures +=
        check(first.at("payload").at("ok") == true && first.at("payload").at("items").at(1) == 2,
              "legacy object value changed");
    failures += check(second.at("value") == "plain text", "legacy plain text value changed");
    return failures;
}

int test_declared_strings_preserve_text() {
    const auto contract =
        contract_for("TaskUpdate",
                     Json{{"taskId", Json{{"type", "string"}}},
                          {"content", Json{{"type", "string"}}},
                          {"truthy", Json{{"type", "string"}}},
                          {"nullish", Json{{"type", "string"}}},
                          {"quoted", Json{{"type", "string"}}},
                          {"windows", Json{{"type", "string"}}},
                          {"string_or_number", Json{{"type", Json::array({"number", "string"})}}}});
    const auto parsed =
        fi::parse_qwen_tool_call_output("<tool_call>\n"
                                        "<function=TaskUpdate>\n"
                                        "<parameter=taskId>\n1\n</parameter>\n"
                                        "<parameter=content>\n  {\"x\":1}\n\n</parameter>\n"
                                        "<parameter=truthy>\ntrue\n</parameter>\n"
                                        "<parameter=nullish>\nnull\n</parameter>\n"
                                        "<parameter=quoted>\n\"literal\"\n</parameter>\n"
                                        "<parameter=windows>\r\n  value  \r\n</parameter>\n"
                                        "<parameter=string_or_number>\n7\n</parameter>\n"
                                        "</function>\n"
                                        "</tool_call>",
                                        128, contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1,
                      "declared string call was rejected");
    if (parsed.tool_calls.size() != 1) { return failures; }
    const Json args = Json::parse(parsed.tool_calls.front().arguments_json);
    failures += check(args.at("taskId") == "1", "numeric-shaped string was promoted");
    failures +=
        check(args.at("content") == "  {\"x\":1}\n", "string whitespace or content changed");
    failures += check(args.at("truthy") == "true" && args.at("nullish") == "null",
                      "boolean/null-shaped string was promoted");
    failures +=
        check(args.at("quoted") == "\"literal\"", "quoted string was reinterpreted as JSON");
    failures += check(args.at("windows") == "  value  ", "CRLF framing changed string content");
    failures +=
        check(args.at("string_or_number") == "7", "string-admitting union did not preserve text");
    return failures;
}

int test_nullable_strings_decode_bare_null() {
    const Json nullable = Json{
        {"anyOf", Json::array({Json{{"type", "string"}}, Json{{"type", "null"}}})}};
    const auto declared = output_contract_for(
        "api_fetch", Json{{"body", nullable},
                          {"listed", Json{{"type", Json::array({"string", "null"})}}},
                          {"plain", Json{{"type", "string"}}},
                          {"string_or_number", Json{{"type", Json::array({"string", "number"})}}}});
    const auto constrained = fi::select_tool_call_contract(declared, ninfer::ToolChoice{});
    struct Case {
        std::string_view parameter, value;
        Json expected;
    };
    const std::vector<Case> cases = {
        {"body", "null", nullptr},
        {"body", "NULL", nullptr},
        {"body", "nUlL", nullptr},
        {"listed", "null", nullptr},
        {"plain", "null", "null"},
        {"string_or_number", "null", "null"},
        {"body", "nul", "nul"},
        {"body", "nullable", "nullable"},
        {"body", "null value", "null value"},
        {"body", " null", " null"},
        {"body", "null ", "null "},
        {"body", "null\n", "null\n"},
        {"body", "\"null\"", "\"null\""},
        {"body", "", ""},
        {"body", "{\"a\":1}", "{\"a\":1}"},
    };

    int failures = 0;
    for (const auto& contract : {declared, constrained}) {
        for (const auto& item : cases) {
            const auto text     = tool_call("api_fetch", {{item.parameter, item.value}});
            const auto expected = Json{{std::string(item.parameter), item.expected}}.dump();
            const auto label    = std::string(contract->constrained ? "constrained " : "free ") +
                               std::string(item.parameter) + "=" + Json(item.value).dump();
            const auto parsed   = fi::parse_qwen_tool_call_output(text, 64, *contract);
            failures += check(parsed.tool_calls.size() == 1 &&
                                  parsed.tool_calls[0].arguments_json == expected &&
                                  parsed.diagnostics.schema_mismatch_arguments == 0,
                              "nullable string decode changed: " + label);
            for (std::size_t split = 0; split <= text.size(); ++split) {
                fi::ToolCallOutputDecoder decoder(contract, 64);
                std::string streamed;
                const auto collect = [&](const std::vector<ninfer::OutputEvent>& events) {
                    for (const auto& event : events)
                        if (const auto* delta = std::get_if<ninfer::ToolArgumentsDelta>(&event))
                            streamed += delta->text;
                };
                collect(decoder.feed(std::string_view(text).substr(0, split)));
                collect(decoder.feed(std::string_view(text).substr(split)));
                collect(decoder.finish(ninfer::FinishReason::StopToken));
                const auto calls = decoder.take_tool_calls();
                failures += check(!decoder.error() && calls.size() == 1 &&
                                      calls[0].arguments_json == expected && streamed == expected,
                                  "split at " + std::to_string(split) + " changed " + label);
            }
        }
    }
    const auto crlf = fi::parse_qwen_tool_call_output(
        "<tool_call>\n<function=api_fetch>\n<parameter=body>\r\nnull\r\n</parameter>\n"
        "</function>\n</tool_call>",
        64, *declared);
    failures += check(crlf.tool_calls.size() == 1 &&
                          crlf.tool_calls[0].arguments_json == R"({"body":null})",
                      "CRLF framing hid a nullable bare null");
    const auto bare_cr = fi::parse_qwen_tool_call_output(
        "<tool_call>\n<function=api_fetch>\n<parameter=body>\nnull\r</parameter>\n"
        "</function>\n</tool_call>",
        64, *declared);
    failures += check(bare_cr.tool_calls.size() == 1 &&
                          bare_cr.tool_calls[0].arguments_json == R"({"body":"null\r"})",
                      "trailing CR without LF collapsed into bare null");
    for (const auto& [suffix, expected] : std::vector<std::pair<std::string_view, std::string>>{
             {"ll\n</parameter>\n</function>\n</tool_call>", R"({"body":null})"},
             {"mber\n</parameter>\n</function>\n</tool_call>", R"({"body":"number"})"}}) {
        fi::ToolCallOutputDecoder continuation(constrained, 64);
        continuation.initialize_continuation("<tool_call>\n<function=api_fetch>\n<parameter=body>\nnu");
        std::string streamed;
        const auto collect = [&](const std::vector<ninfer::OutputEvent>& events) {
            for (const auto& event : events)
                if (const auto* delta = std::get_if<ninfer::ToolArgumentsDelta>(&event))
                    streamed += delta->text;
        };
        collect(continuation.feed(suffix));
        collect(continuation.finish(ninfer::FinishReason::StopToken));
        const auto calls = continuation.take_tool_calls();
        failures += check(!continuation.error() && calls.size() == 1 &&
                              calls[0].arguments_json == expected && streamed == expected,
                          "continuation across nullable prefix failed for " + expected);
    }
    return failures;
}

int test_string_values_preserve_embedded_tool_markup() {
    const auto contract       = contract_for("bash", Json{{"command", Json{{"type", "string"}}},
                                                          {"timeout", Json{{"type", "integer"}}}});
    const std::string command = "python3 - <<'PY'\n"
                                "import re\n"
                                "pattern = r'<parameter=edits>\\n(.*?)\\n</parameter>'\n"
                                "print(pattern)\n"
                                "PY";
    const std::string text    = tool_call("bash", {{"command", command}, {"timeout", "30"}});
    const auto parsed         = fi::parse_qwen_tool_call_output(text, 64, contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1,
                      "balanced parameter markup inside a string broke the tool call");
    if (parsed.tool_calls.size() != 1) { return failures; }
    const Json args = Json::parse(parsed.tool_calls.front().arguments_json);
    failures += check(args.at("command") == command,
                      "embedded parameter markup was removed from the string value");
    failures +=
        check(args.at("timeout") == 30, "sibling parameter after embedded markup was not parsed");

    const std::string nested_markup =
        "literal closes: </function> and </tool_call>\n"
        "<function=fake>body</function>\n"
        "<tool_call>body</tool_call>\n"
        "<parameter=outer>before<parameter=inner>value</parameter>after</parameter>";
    const std::string nested_text = tool_call("bash", {{"command", nested_markup}});
    const auto nested             = fi::parse_qwen_tool_call_output(nested_text, 64, contract);
    failures += check(nested.is_tool_call_response && nested.tool_calls.size() == 1,
                      "nested tool markup inside a string broke outer structure");
    if (nested.tool_calls.size() == 1) {
        const Json nested_args = Json::parse(nested.tool_calls.front().arguments_json);
        failures += check(nested_args.at("command") == nested_markup,
                          "nested function/tool/parameter markup was not preserved exactly");
    }
    return failures;
}

int test_unrepresentable_parameter_delimiters_fail() {
    const auto contract = contract_for("bash", Json{{"command", Json{{"type", "string"}}}});
    const std::string unmatched_open =
        tool_call("bash", {{"command", "echo '<parameter=unterminated>'"}});
    // Only a closer followed by the next grammar token can end the value.
    const std::string closer_before_structure =
        tool_call("bash", {{"command", "echo\n</parameter>\n</function>\ntail"}});

    int failures = 0;
    failures += check_invalid(unmatched_open, contract,
                              "unbalanced nested parameter open was silently repaired");
    failures += check_invalid(closer_before_structure, contract,
                              "structurally ambiguous parameter close was guessed");
    return failures;
}

int test_quoted_parameter_close_stays_in_value() {
    const auto contract =
        contract_for("agent", Json{{"task", Json{{"type", "string"}}},
                                   {"mode", Json{{"type", "string"}}}});
    // Shape of an observed advisor call: prose quotes the closer sequence with escaped newlines.
    const std::string close_marker = std::string(fi::kToolClose);
    const std::string task =
        "Failures:\n"
        "   2. `</parameter>\\n</function>\\n" +
        close_marker + "\\n<function=todo_write>` - stopped mid value\n"
                       "   4. `>\\n</function>` - stopped mid `</parameter>`\n"
                       "echo '</parameter>'";
    const std::string text = tool_call("agent", {{"task", task}, {"mode", "read"}});
    const auto parsed      = fi::parse_qwen_tool_call_output(text, 64, contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1 &&
                          parsed.content.empty(),
                      "quoted parameter close demoted a valid call to text");
    if (parsed.tool_calls.size() == 1) {
        const Json args = Json::parse(parsed.tool_calls.front().arguments_json);
        failures += check(args.at("task") == task && args.at("mode") == "read",
                          "quoted parameter close changed parameter values");
    }
    const std::string truncated =
        std::string(fi::kToolOpen) + "\n<function=agent>\n<parameter=task>\n" + task;
    failures += check_invalid(truncated, contract,
                              "truncated value with quoted closers was accepted");
    return failures;
}

int test_quoted_marker_before_real_call() {
    const auto contract = contract_for("todo_write", Json{{"todos", Json{{"type", "array"}}}});
    // Shape of an observed turn: reasoning quoted the opener, then the model made the real call.
    const std::string quoted_header = std::string(fi::kToolOpen) + "\n<function=NAME>";
    const std::string prose =
        "Avoid `" + quoted_header + "`; set continuation.\nDesign ready; recording the plan.";
    const std::string call = tool_call("todo_write", {{"todos", "[{\"id\":\"a\"}]"}});
    const std::string text = prose + "\n\n" + call;

    int failures = 0;
    const auto parsed = fi::parse_qwen_tool_call_output(text, 64, contract);
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1 &&
                          parsed.content == prose && parsed.diagnostics.marker_seen &&
                          parsed.diagnostics.fallback_reason ==
                              ninfer::ToolCallParseFallbackReason::None,
                      "quoted marker swallowed the real call");

    // Every call after the quote is kept, not only the last one.
    const std::string two = prose + "\n" + call + "\n" + call;
    const auto both       = fi::parse_qwen_tool_call_output(two, 64, contract);
    failures += check(both.tool_calls.size() == 2 && both.content == prose,
                      "recovery dropped an earlier call of a multi-call suffix");

    // A marker quoted inside the real call's value does not hide the call itself.
    const auto bash = contract_for("bash", Json{{"command", Json{{"type", "string"}}}});
    const std::string quoted_value =
        prose + "\n" +
        tool_call("bash", {{"command", "grep '" + std::string(fi::kToolOpen) + "'"}});
    const auto in_value = fi::parse_qwen_tool_call_output(quoted_value, 64, bash);
    failures += check(in_value.tool_calls.size() == 1 && in_value.content == prose,
                      "marker quoted in the recovered call's value was chosen as the start");

    // A complete first call is not a quote, so text after it still fails the request.
    failures += check_invalid(call + "\nNow also:\n" + call, contract,
                              "a later call was recovered after a complete first call");

    // Every candidate fails: raw bytes and the last demotion's reason are kept.
    failures += check_fallback(prose + "\nthen " + std::string(fi::kToolOpen) + " again", contract,
                               ninfer::ToolCallParseFallbackReason::MalformedStructure,
                               "failed recovery lost raw bytes or the fallback reason");

    // Streamed in uneven chunks, including a split inside the quoted marker.
    auto streaming = output_contract_for("todo_write", Json{{"todos", Json{{"type", "array"}}}});
    fi::ToolCallOutputDecoder decoder(std::move(streaming), 64);
    std::string visible;
    constexpr std::size_t kChunk = 7;
    for (std::size_t offset = 0; offset < text.size(); offset += kChunk) {
        visible += feed(decoder, std::string_view(text).substr(offset, kChunk));
    }
    auto terminal = finish(decoder);
    failures +=
        check(visible == prose && terminal.content.empty() && terminal.tool_calls.size() == 1,
              "streamed quoted marker lost prose bytes or the real call");
    return failures;
}

int test_declared_json_types() {
    const auto contract = contract_for(
        "configure", Json{{"count", Json{{"type", "integer"}}},
                          {"total", Json{{"type", "number"}}},
                          {"ratio", Json{{"type", "number"}}},
                          {"enabled", Json{{"type", "boolean"}}},
                          {"payload", Json{{"type", "object"}}},
                          {"items", Json{{"type", "array"}}},
                          {"unset", Json{{"type", "null"}}},
                          {"optional", Json{{"type", Json::array({"integer", "null"})}}}});
    const std::string text = tool_call("configure", {{"count", "7"},
                                                     {"total", "8"},
                                                     {"ratio", "1.5"},
                                                     {"enabled", "true"},
                                                     {"payload", "{\"x\":1}"},
                                                     {"items", "[\"a\",2]"},
                                                     {"unset", "null"},
                                                     {"optional", "null"}});
    const auto parsed      = fi::parse_qwen_tool_call_output(text, 64, contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1,
                      "valid declared JSON values were rejected");
    if (parsed.tool_calls.size() != 1) { return failures; }
    const Json args = Json::parse(parsed.tool_calls.front().arguments_json);
    failures += check(args.at("count") == 7, "integer was not decoded");
    failures += check(args.at("total") == 8, "integer did not satisfy number");
    failures += check(args.at("ratio") == 1.5, "fractional number was not decoded");
    failures += check(args.at("enabled") == true, "JSON boolean was not decoded");
    failures += check(args.at("payload").is_object() && args.at("payload").at("x") == 1,
                      "object was not decoded");
    failures +=
        check(args.at("items").is_array() && args.at("items").at(1) == 2, "array was not decoded");
    failures += check(args.at("unset").is_null() && args.at("optional").is_null(),
                      "declared null was not decoded");
    return failures;
}

int test_boolean_boundary() {
    const auto bound = contract_for("configure", Json{{"flag", Json{{"type", "boolean"}}}});
    int failures     = 0;
    for (const auto text : {"true", "false", " \ttrue ", "\r\nfalse\r\n"}) {
        const auto parsed =
            fi::parse_qwen_tool_call_output(tool_call("configure", {{"flag", text}}), 64, bound);
        failures += check(Json::parse(parsed.tool_calls.at(0).arguments_json)["flag"].is_boolean(),
                          "valid JSON boolean lost its type");
    }
    for (const auto text : {"True", "FALSE", "yes", "None", ""})
        failures += check_invalid(tool_call("configure", {{"flag", text}}), bound,
                                  "JSON codec accepted non-JSON boolean text");
    for (const auto text : {"1", "0", "\"true\"", "null"})
        failures += check_parameter_schema_mismatch(bound, "flag", text, text,
                                                    "valid JSON mismatch was not retained");
    return failures;
}

int test_exact_integer_boundary() {
    const auto integer_contract =
        contract_for("configure", Json{{"decimal", Json{{"type", "integer"}}},
                                       {"exponent", Json{{"type", "integer"}}},
                                       {"scaled", Json{{"type", "integer"}}},
                                       {"negative_zero", Json{{"type", "integer"}}},
                                       {"large", Json{{"type", "integer"}}}});
    const std::string valid = tool_call("configure", {{"decimal", "7.0"},
                                                      {"exponent", "1e2"},
                                                      {"scaled", "100e-2"},
                                                      {"negative_zero", "-0.0"},
                                                      {"large", "9007199254740992.0"}});
    const auto parsed       = fi::parse_qwen_tool_call_output(valid, 64, integer_contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1,
                      "mathematically integral JSON numbers were rejected");
    if (parsed.tool_calls.size() == 1) {
        failures += check(parsed.tool_calls.front().arguments_json ==
                              "{\"decimal\":7.0,\"exponent\":1e2,\"scaled\":100e-2,"
                              "\"negative_zero\":-0.0,\"large\":9007199254740992.0}",
                          "integer JSON lexemes were rewritten");
    }

    const auto one_integer = contract_for("configure", Json{{"value", Json{{"type", "integer"}}}});
    failures += check_parameter_schema_mismatch(one_integer, "value", "7.5", "7.5",
                                                "fractional integer mismatch was not structured");
    failures += check_parameter_schema_mismatch(one_integer, "value", "1e-1", "1e-1",
                                                "fractional exponent mismatch was not structured");
    failures += check_parameter_schema_mismatch(
        one_integer, "value", "9007199254740992.5", "9007199254740992.5",
        "large fractional integer mismatch lost its exact lexeme");

    const auto one_number = contract_for("configure", Json{{"value", Json{{"type", "number"}}}});
    const std::string large_fraction = tool_call("configure", {{"value", "9007199254740992.5"}});
    const auto number_parsed = fi::parse_qwen_tool_call_output(large_fraction, 64, one_number);
    failures += check(number_parsed.is_tool_call_response && number_parsed.tool_calls.size() == 1 &&
                          number_parsed.tool_calls.front().arguments_json ==
                              "{\"value\":9007199254740992.5}",
                      "valid number was rejected or lost its original precision");
    return failures;
}

int test_composed_schema_types() {
    const auto contract = contract_for(
        "configure",
        Json{{"flag",
              Json{{"anyOf", Json::array({Json{{"type", "boolean"}}, Json{{"type", "null"}}})}}},
             {"unset",
              Json{{"oneOf", Json::array({Json{{"type", "null"}}, Json{{"type", "boolean"}}})}}},
             {"count",
              Json{{"anyOf", Json::array({Json{{"type", "integer"}}, Json{{"type", "null"}}})}}},
             {"nested",
              Json{{"anyOf", Json::array({Json{{"oneOf", Json::array({Json{{"type", "boolean"}},
                                                                      Json{{"type", "null"}}})}},
                                          Json{{"type", "integer"}}})}}},
             {"string_or_number",
              Json{{"oneOf", Json::array({Json{{"type", "string"}}, Json{{"type", "number"}}})}}}});
    const std::string text = tool_call("configure", {{"flag", "false"},
                                                     {"unset", "null"},
                                                     {"count", "7.0"},
                                                     {"nested", "true"},
                                                     {"string_or_number", "7"}});
    const auto parsed      = fi::parse_qwen_tool_call_output(text, 64, contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1,
                      "explicit anyOf/oneOf primitive union was rejected");
    if (parsed.tool_calls.size() == 1) {
        const Json args = Json::parse(parsed.tool_calls.front().arguments_json);
        failures += check(args.at("flag") == false && args.at("unset").is_null(),
                          "nullable boolean composition was decoded incorrectly");
        failures += check(args.at("count") == 7.0 && args.at("nested") == true,
                          "nested primitive composition was decoded incorrectly");
        failures += check(args.at("string_or_number") == "7",
                          "string-admitting composition did not preserve text");
    }
    failures += check_parameter_schema_mismatch(
        contract, "count", "7.5", "7.5",
        "fractional anyOf integer/null mismatch was not structured");
    return failures;
}

int test_empty_parameter_encoding() {
    const auto bound = output_contract_for("configure", Json{{"flag", Json{{"type", "boolean"}}}});
    const auto text  = tool_call("configure", {{"flag", ""}});
    int failures     = check_invalid(text, *bound, "empty JSON value was silently omitted");
    for (std::size_t split = 0; split <= text.size(); ++split) {
        fi::ToolCallOutputDecoder decoder(bound, 64);
        (void)feed(decoder, std::string_view(text).substr(0, split));
        (void)feed(decoder, std::string_view(text).substr(split));
        (void)decoder.finish();
        failures += check(decoder.error().has_value(), "chunking hid an invalid empty JSON value");
    }
    const auto strings = contract_for("configure", Json{{"label", Json{{"type", "string"}}}});
    const auto empty   = fi::parse_qwen_tool_call_output(
        tool_call("configure", {{"label", ""}, {"unknown", ""}}), 64, strings);
    failures += check(Json::parse(empty.tool_calls.at(0).arguments_json) ==
                          Json{{"label", ""}, {"unknown", ""}},
                      "empty raw and inferred strings changed");
    return failures;
}

int test_schema_mismatches_remain_structured() {
    const auto contract =
        contract_for("configure", Json{{"integer_value", Json{{"type", "integer"}}},
                                       {"number_value", Json{{"type", "number"}}},
                                       {"boolean_value", Json{{"type", "boolean"}}},
                                       {"object_value", Json{{"type", "object"}}},
                                       {"array_value", Json{{"type", "array"}}},
                                       {"null_value", Json{{"type", "null"}}}});

    int failures = 0;
    failures += check_parameter_schema_mismatch(contract, "number_value", "\"1\"", "\"1\"",
                                                "string number mismatch was not structured");
    failures += check_parameter_schema_mismatch(contract, "boolean_value", "[]", "[]",
                                                "array boolean mismatch was not structured");
    failures += check_parameter_schema_mismatch(contract, "object_value", "[]", "[]",
                                                "array object mismatch was not structured");
    failures += check_parameter_schema_mismatch(contract, "array_value", "{}", "{}",
                                                "object array mismatch was not structured");
    failures += check_parameter_schema_mismatch(contract, "null_value", "false", "false",
                                                "boolean null mismatch was not structured");
    for (const auto& [name, value] :
         {std::pair{"object_value", "{'x': True}"}, {"array_value", "['a', None]"}}) {
        bool rejected = false;
        try {
            (void)fi::parse_qwen_tool_call_output(tool_call("configure", {{name, value}}), 64,
                                                  contract);
        } catch (const ninfer::RequestError& error) {
            rejected = error.kind() == ninfer::RequestErrorKind::InvalidToolOutput;
        }
        failures += check(rejected, "started JSON was retroactively converted to a string");
    }
    return failures;
}

int test_unknown_and_inferred_schema_types() {
    const auto contract = contract_for(
        "configure",
        Json{{"missing_type", Json::object()},
             {"alias", Json{{"type", "int"}}},
             {"invalid_type_array", Json{{"type", Json::array({"integer", "int"})}}},
             {"partial_anyof", Json{{"anyOf", Json::array({Json{{"type", "integer"}},
                                                           Json{{"enum", Json::array({1, 2})}}})}}},
             {"mixed_composition", Json{{"anyOf", Json::array({Json{{"type", "boolean"}}})},
                                        {"oneOf", Json::array({Json{{"type", "null"}}})}}}});
    const std::string text = tool_call("configure", {{"missing_type", "7"},
                                                     {"alias", "8"},
                                                     {"invalid_type_array", "9"},
                                                     {"partial_anyof", "7.5"},
                                                     {"mixed_composition", "True"},
                                                     {"undeclared", "{\"x\":1}"}});
    const auto parsed      = fi::parse_qwen_tool_call_output(text, 64, contract);

    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1 &&
                          parsed.diagnostics.schema_mismatch_arguments == 2,
                      "enum-inferred integer mismatch or undeclared argument was not reported");
    if (parsed.tool_calls.size() != 1) { return failures; }
    const Json args = Json::parse(parsed.tool_calls.front().arguments_json);
    failures += check(args.at("missing_type") == 7 && args.at("alias") == 8 &&
                          args.at("invalid_type_array") == 9,
                      "legacy numeric inference changed");
    failures += check(args.at("partial_anyof") == 7.5 && args.at("mixed_composition") == "True",
                      "basic type hints changed a value instead of reporting its mismatch");
    failures +=
        check(args.at("undeclared").at("x") == 1, "undeclared parameter legacy inference changed");
    return failures;
}

int test_strict_structure_and_active_tool_set() {
    const auto contract = contract_for("configure", Json{{"value", Json{{"type", "string"}}}});
    int failures        = 0;

    const std::string malformed = "<tool_call>\n<function=configure>\n";
    failures += check_invalid(malformed, contract, "missing structural tags were accepted");

    const std::string suffix = tool_call("configure", {{"value", "x"}}) + "\nextra answer";
    failures += check_invalid(suffix, contract, "non-whitespace suffix was accepted");

    const std::string missing_parameter_close =
        "<tool_call>\n<function=configure>\n<parameter=value>\nx\n"
        "</function>\n</tool_call>";
    failures +=
        check_invalid(missing_parameter_close, contract, "missing parameter close was repaired");

    const std::string duplicate = tool_call("configure", {{"value", "first"}, {"value", "second"}});
    failures += check_invalid(duplicate, contract, "duplicate parameter was silently overwritten");

    const std::string unknown_tool = tool_call("other", {{"value", "x"}});
    failures +=
        check_fallback(unknown_tool, contract, ninfer::ToolCallParseFallbackReason::UndeclaredTool,
                       "undeclared tool name was accepted");

    const std::string invalid_name = tool_call("bad.name", {{"value", "x"}});
    failures +=
        check_fallback(invalid_name, contract, ninfer::ToolCallParseFallbackReason::InvalidToolName,
                       "invalid function-name character was accepted");
    return failures;
}

int test_name_limits_and_non_strict_omissions() {
    const std::string name(128, 'a');
    const auto name_contract        = contract_for(name, Json::object());
    const std::string text          = tool_call(name);
    const auto anthropic            = fi::parse_qwen_tool_call_output(text, 128, name_contract);
    const auto openai               = fi::parse_qwen_tool_call_output(text, 64, name_contract);
    const std::string too_long_text = tool_call(std::string(129, 'a'));
    const auto too_long = fi::parse_qwen_tool_call_output(too_long_text, 128, name_contract);

    int failures = 0;
    failures += check(anthropic.is_tool_call_response && anthropic.tool_calls.size() == 1,
                      "128-character Anthropic tool name was rejected");
    failures += check(!openai.is_tool_call_response, "128-character OpenAI tool name was accepted");
    failures +=
        check(!too_long.is_tool_call_response, "129-character Anthropic tool name was accepted");

    const std::string definition = tool_definition(
        "optional", Json{{"value", Json{{"type", "string"}}}}, Json::array({"value"}));
    const std::vector<std::string> definitions = {definition};
    const auto contract                        = contract_from_definitions(definitions);
    const auto omitted = fi::parse_qwen_tool_call_output(tool_call("optional"), 64, *contract);
    failures += check(omitted.is_tool_call_response && omitted.tool_calls.size() == 1 &&
                          omitted.tool_calls.front().arguments_json == "{}",
                      "non-strict parser enforced required parameters");
    return failures;
}

int test_duplicate_tool_contracts_rejected() {
    const auto definition =
        tool_definition("configure", Json{{"value", Json{{"type", "integer"}}}});
    try {
        (void)contract_from_definitions({definition, definition});
    } catch (const ninfer::RequestError& error) {
        return check(error.kind() == ninfer::RequestErrorKind::InvalidToolConstraint,
                     "duplicate declaration error kind");
    }
    return check(false, "duplicate declarations were accepted");
}

int test_malformed_tail_fails_request() {
    const auto contract    = contract_for("configure", Json{{"flag", Json{{"type", "boolean"}}}});
    const std::string text = tool_call("configure", {{"flag", "true"}}) +
                             "\n<tool_call>\n<function=configure>\n<parameter=flag>\nfalse\n";
    return check_invalid(text, contract,
                         "partially valid tool-call region was partially committed");
}

int test_incremental_valid_and_boolean() {
    fi::ToolCallOutputDecoder legacy(output_contract_for("get_weather", Json::object()), 64);
    std::string visible;
    visible += feed(legacy, "Calling weather.  \n<tool_");
    visible += feed(legacy, "call>\n<function=get_weather>");
    visible += feed(legacy, "\n</function>\n</tool_call>");
    auto legacy_terminal = finish(legacy);
    visible += legacy_terminal.content;

    auto bool_contract =
        output_contract_for("configure", Json{{"enabled", Json{{"type", "boolean"}}}});
    fi::ToolCallOutputDecoder boolean(std::move(bool_contract), 64);
    std::string boolean_visible;
    boolean_visible += feed(boolean, "<tool_call>\n<function=configure>\n<parameter=enabled>\nt");
    boolean_visible += feed(boolean, "r");
    boolean_visible += feed(boolean, "ue\n</parameter>\n</function>\n</tool_call>");
    auto boolean_terminal = finish(boolean);

    int failures = 0;
    failures += check(visible == "Calling weather." && legacy_terminal.tool_calls.size() == 1,
                      "incremental valid call was not committed");
    failures += check(boolean_visible.empty() && boolean_terminal.content.empty() &&
                          boolean_terminal.tool_calls.size() == 1,
                      "incremental boolean call leaked as content");
    if (boolean_terminal.tool_calls.size() == 1) {
        const Json args = Json::parse(boolean_terminal.tool_calls.front().arguments_json);
        failures += check(args.at("enabled") == true, "split JSON boolean changed its value");
    }
    return failures;
}

int test_incremental_fallback_preserves_bytes() {
    const std::string original = "prefix  \n<tool_call>\n<function=missing>";
    fi::ToolCallOutputDecoder malformed(output_contract_for("broken", Json::object()), 64);
    std::string restored;
    restored += feed(malformed, original.substr(0, 10));
    restored += feed(malformed, original.substr(10));
    auto malformed_terminal = finish(malformed);
    restored += malformed_terminal.content;

    fi::ToolCallOutputDecoder ordinary(std::make_shared<fi::ToolCallOutputContract>(), 64);
    std::string ordinary_text;
    ordinary_text += feed(ordinary, "ordinary text  ");
    ordinary_text += finish(ordinary).content;

    const std::string partial_original = "  <tool_x then <tool_";
    fi::ToolCallOutputDecoder partial(std::make_shared<fi::ToolCallOutputContract>(), 64);
    std::string partial_restored;
    partial_restored += feed(partial, "  <too");
    partial_restored += feed(partial, "l_x then <tool_");
    partial_restored += finish(partial).content;

    int failures = 0;
    failures += check(restored == original && malformed_terminal.diagnostics.marker_seen &&
                          malformed_terminal.diagnostics.fallback_reason ==
                              ninfer::ToolCallParseFallbackReason::UndeclaredTool,
                      "malformed incremental call lost raw bytes or fallback diagnostics");
    failures += check(ordinary_text == "ordinary text  ",
                      "ordinary incremental output lost trailing whitespace");
    failures +=
        check(partial_restored == partial_original, "partial marker mismatch lost raw bytes");
    return failures;
}

int test_incremental_embedded_parameter_markup() {
    auto contract = output_contract_for("bash", Json{{"command", Json{{"type", "string"}}}});
    const std::string command = "pattern='<parameter=inner>value</parameter>'\n"
                                "printf '%s' \"$pattern\"";
    const std::string text    = tool_call("bash", {{"command", command}});

    fi::ToolCallOutputDecoder decoder(std::move(contract), 64);
    std::string visible;
    constexpr std::size_t kChunk = 7;
    for (std::size_t offset = 0; offset < text.size(); offset += kChunk) {
        visible += feed(decoder, std::string_view(text).substr(offset, kChunk));
    }
    auto terminal = finish(decoder);

    int failures = 0;
    failures +=
        check(visible.empty() && terminal.content.empty() && terminal.tool_calls.size() == 1,
              "chunked embedded parameter markup was not committed as a tool call");
    if (terminal.tool_calls.size() == 1) {
        const Json args = Json::parse(terminal.tool_calls.front().arguments_json);
        failures += check(args.at("command") == command,
                          "chunked embedded parameter markup changed string bytes");
    }
    return failures;
}

int test_free_tool_continuation() {
    const auto contract = output_contract_for("echo", Json{{"value", {{"type", "string"}}}});
    int failures        = 0;
    for (const auto& [prefix, suffix] :
         std::initializer_list<std::pair<std::string_view, std::string_view>>{
             {"Earlier <tool_ca", "broken"}, {"Earlier <tool_ca", "ll>broken"}}) {
        fi::ToolCallOutputDecoder decoder(contract, 64);
        decoder.initialize_continuation(prefix);
        std::string visible = feed(decoder, suffix);
        visible += finish(decoder, ninfer::FinishReason::OutputLimit).content;
        failures += check(visible == suffix, "free continuation republished its prompt prefix");
    }
    const auto complete = tool_call("echo", {{"value", "hello"}});
    const auto split    = complete.find("hello") + 2;
    fi::ToolCallOutputDecoder decoder(contract, 64);
    decoder.initialize_continuation(std::string_view(complete).substr(0, split));
    (void)feed(decoder, std::string_view(complete).substr(split));
    const auto result = finish(decoder);
    failures += check(result.tool_calls.size() == 1 && result.content.empty() &&
                          result.tool_calls[0].arguments_json == R"({"value":"hello"})",
                      "free continuation lost the completed call");
    bool rejected = false;
    try {
        fi::ToolCallOutputDecoder completed(contract, 64);
        completed.initialize_continuation(complete);
    } catch (const ninfer::RequestError&) { rejected = true; }
    failures += check(rejected, "free continuation accepted an already published call");
    return failures;
}

int test_qwen4_adjacent_calls() {
    using namespace tool_decoder_test;
    const auto contract = contract_from_definitions(
        {tool_definition("first", Json::object()), tool_definition("second", Json::object())});
    int failures = 0;
    for (std::string_view delimiter : {"", "\n"}) {
        const std::string before = "Answer with space ";
        const auto bytes         = before + tool_call("first", {{"number", "12"}}) +
                           std::string(delimiter) + tool_call("second", {{"quoted", "ok"}});
        fi::ToolCallOutputDecoder decoder(contract, 64, false, fi::ChatProtocol::Qwen4);
        std::string content;
        for (const char& byte : bytes) content += feed(decoder, std::string_view(&byte, 1));
        const auto result = finish(decoder);
        failures += check(content + result.content == before && completed(result.tool_calls) == 2 &&
                              result.tool_calls[0].arguments_json == R"({"number":12})" &&
                              result.tool_calls[1].arguments_json == R"({"quoted":"ok"})",
                          "Qwen4 incremental decoder lost content or adjacent calls");
    }
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_free_tool_continuation();
    failures += test_untyped_parameters();
    failures += test_multiple_calls();
    failures += test_declared_strings_preserve_text();
    failures += test_nullable_strings_decode_bare_null();
    failures += test_string_values_preserve_embedded_tool_markup();
    failures += test_unrepresentable_parameter_delimiters_fail();
    failures += test_quoted_parameter_close_stays_in_value();
    failures += test_quoted_marker_before_real_call();
    failures += test_declared_json_types();
    failures += test_boolean_boundary();
    failures += test_exact_integer_boundary();
    failures += test_composed_schema_types();
    failures += test_empty_parameter_encoding();
    failures += test_schema_mismatches_remain_structured();
    failures += test_unknown_and_inferred_schema_types();
    failures += test_strict_structure_and_active_tool_set();
    failures += test_name_limits_and_non_strict_omissions();
    failures += test_duplicate_tool_contracts_rejected();
    failures += test_malformed_tail_fails_request();
    failures += test_incremental_valid_and_boolean();
    failures += test_incremental_fallback_preserves_bytes();
    failures += test_incremental_embedded_parameter_markup();
    failures += test_qwen4_adjacent_calls();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
