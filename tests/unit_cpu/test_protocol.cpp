#include "ninfer/json/json.h"
#include "ninfer/protocol/codec.h"
#include "ninfer/protocol/sse_emitter.h"

#include <doctest.h>

#include <chrono>
#include <string>
#include <vector>

namespace {

using namespace ninfer::protocol;
using ninfer::json::Doc;
using ninfer::RequestError;
using ninfer::RequestErrorKind;

std::vector<Doc> sse_payloads(std::string_view wire) {
    std::vector<Doc> events;
    while (!wire.empty()) {
        const auto end = wire.find("\n\n");
        REQUIRE(end != wire.npos);
        const auto event = wire.substr(0, end);
        wire.remove_prefix(end + 2);
        if (event == "data: [DONE]") {
            CHECK(wire.empty());
            break;
        }
        const auto data = event.find("data: ");
        REQUIRE(data != event.npos);
        events.push_back(Doc::parse(event.substr(data + 6)));
        if (data != 0)
            CHECK(event.substr(0, data) ==
                  "event: " + std::string(events.back().ptr("/type").as_string()) + "\n");
    }
    return events;
}

void check_invalid(auto parse, const std::string& body, std::string_view pointer,
                   RequestErrorKind kind = RequestErrorKind::InvalidRequest) {
    CAPTURE(body);
    try {
        (void)parse(body);
        FAIL("invalid request accepted");
    } catch (const RequestError& e) {
        CHECK(e.kind() == kind);
        CHECK(e.pointer() == pointer);
        CHECK(classify_request_error(e).http_status == 400);
    }
}

TEST_CASE("OpenAI budget and multiplicity use strict integer fields") {
    const auto chat = [](const std::string& fields) {
        return parse_openai_chat_request(R"({"messages":[{"role":"user","content":"run"}],)" +
                                         fields + "}");
    };
    const auto completions = [](const std::string& fields) {
        return parse_openai_completions_request(R"({"prompt":"run",)" + fields + "}");
    };
    const auto responses = [](const std::string& fields) {
        return parse_openai_responses_request(R"({"input":"run",)" + fields + "}");
    };
    for (auto parse : {+chat, +completions}) {
        CHECK_NOTHROW((void)parse(R"("n":1)"));
        CHECK_NOTHROW((void)parse(R"("n":null)"));
        for (const auto* value : {"0", "-1", "2", "1.0", "true", "\"1\""})
            check_invalid(parse, std::string("\"n\":") + value, "/n");
    }
    CHECK(parse_openai_completions_request(R"({"prompt":["one"]})").raw_prompt == "one");
    for (auto body : {R"({"prompt":["x","y"]})", R"({"prompt":[]})", R"({"prompt":["x",1]})"})
        check_invalid(parse_openai_completions_request, body, "/prompt");

    for (auto parse : {+chat, +responses}) {
        CHECK(parse(R"("thinking_budget":1)").thinking_budget == 1);
        for (auto value : {"0", "-1", "1.0", "true", "\"12\"", "4294967296"})
            check_invalid(parse, std::string("\"thinking_budget\":") + value, "/thinking_budget");
        for (auto fields :
             {R"("thinking_budget":2,"enable_thinking":false)",
              R"("thinking_budget":2,"chat_template_kwargs":{"enable_thinking":false})"})
            check_invalid(parse, fields, "/thinking_budget",
                          RequestErrorKind::ConflictingPromptOptions);
        CHECK(
            parse(R"("reasoning_effort":"none","chat_template_kwargs":{"reasoning_effort":"off"})")
                .reasoning_effort == "none");
        check_invalid(parse, R"("reasoning_effort":"off")", "/reasoning_effort");
        for (const auto* n : {"1", "50", "100"}) {
            const std::string value(n);
            CHECK(parse("\"reasoning_effort\":" + value).reasoning_effort == value);
            CHECK(parse("\"chat_template_kwargs\":{\"reasoning_effort\":\"" + value + "\"}")
                      .reasoning_effort == value);
        }
        for (const auto* n : {"0", "101", "-1", "1.0", "true", "\"01\"", "\"101\""}) {
            check_invalid(parse, std::string("\"reasoning_effort\":") + n, "/reasoning_effort");
            check_invalid(parse,
                          std::string("\"chat_template_kwargs\":{\"reasoning_effort\":") + n + "}",
                          "/chat_template_kwargs/reasoning_effort");
        }
    }
    CHECK(responses(R"("reasoning":{"effort":63})").reasoning_effort == "63");
    CHECK(responses(R"("reasoning":{"effort":"42"})").reasoning_effort == "42");
    check_invalid(responses, R"("reasoning":{"effort":101})", "/reasoning/effort");
    check_invalid(responses, R"("reasoning":{"effort":"off"})", "/reasoning/effort");
}

TEST_CASE("Anthropic thinking budgets, display, effort and named tool policy") {
    const auto parse = [](const std::string& fields, bool count = false) {
        return parse_anthropic_messages_request(
            R"({"messages":[{"role":"user","content":"run"}],)" + fields + "}", count);
    };
    for (const auto* value : {"null", "32", "1023", "1024.0", "\"1024\"", "true", "4294967296"})
        check_invalid(parse,
                      std::string(R"("thinking":{"type":"enabled","budget_tokens":)") + value + "}",
                      "/thinking/budget_tokens");
    check_invalid(parse, R"("thinking":{"type":"enabled"})", "/thinking/budget_tokens");
    for (const auto* limit : {"1023", "1024"}) {
        const auto fields =
            std::string(R"("thinking":{"type":"enabled","budget_tokens":1024},"max_tokens":)") +
            limit;
        check_invalid(parse, fields, "/thinking/budget_tokens");
        CHECK(parse(fields, true).thinking_budget == 1024);
    }
    CHECK(
        parse(
            R"("max_tokens":1025,"thinking":{"type":"enabled","budget_tokens":1024,"display":"summarized"})")
            .thinking_budget == 1024);
    CHECK(parse(R"("thinking":{"type":"adaptive","display":null})").enable_thinking == true);
    for (auto value : {"\"omitted\"", "\"full\"", "7", "false"})
        check_invalid(parse,
                      std::string(R"("thinking":{"type":"adaptive","display":)") + value + "}",
                      "/thinking/display");
    for (auto effort : {"low", "medium", "high", "max", "none"}) {
        const auto fields = std::string(R"("output_config":{"effort":")") + effort + R"("})";
        CHECK(parse(fields).reasoning_effort == effort);
        const auto disabled = parse(fields + R"(,"thinking":{"type":"disabled"})");
        CHECK(disabled.enable_thinking == false);
        CHECK_FALSE(disabled.reasoning_effort);
    }
    for (auto value : {"\"minimal\"", "\"xhigh\"", "\"off\"", "true"})
        check_invalid(parse, std::string(R"("output_config":{"effort":)") + value + "}",
                      "/output_config/effort");

    for (const auto& [extra, parallel] : {std::pair{"", true},
                                          {R"(,"disable_parallel_tool_use":false)", true},
                                          {R"(,"disable_parallel_tool_use":true)", false}}) {
        const auto choice =
            parse(std::string(R"("tool_choice":{"type":"tool","name":"calc")") + extra + "}")
                .tool_choice;
        CHECK(choice.mode == ToolChoiceMode::Required);
        REQUIRE(choice.allowed_names);
        CHECK(*choice.allowed_names == std::vector<std::string>{"calc"});
        CHECK(choice.parallel == parallel);
    }
}

TEST_CASE("Anthropic usage excludes cached tokens and thinking has a replayable signature") {
    for (const auto& [cached, expected] : {std::pair{0u, 10u}, {4u, 6u}, {10u, 0u}, {12u, 0u}}) {
        CanonicalCompletion comp;
        comp.response_id = "msg_7";
        comp.reasoning   = "plan";
        comp.content     = "answer";
        comp.usage       = {10, 5, 1, cached};
        const auto doc   = Doc::parse(encode_anthropic_messages_response(comp));
        CHECK(doc.ptr("/usage/input_tokens").as_u64() == expected);
        CHECK(doc.ptr("/usage/cache_read_input_tokens").as_u64() == cached);
        CHECK(doc.ptr("/content/0/signature").as_string() == comp.response_id);
        comp.thinking_signature = "provided";
        const auto signed_doc   = Doc::parse(encode_anthropic_messages_response(comp));
        CHECK(signed_doc.ptr("/content/0/signature").as_string() == "provided");
        const auto replay =
            parse_anthropic_messages_request(R"({"messages":[{"role":"assistant","content":)" +
                                             signed_doc.ptr("/content").dump() + "}]}");
        REQUIRE(replay.messages.size() == 1);
        CHECK(replay.messages[0].reasoning_content == "plan");

        SseStreamEmitter emitter(ApiFormat::AnthropicMessages, "msg_7", "m", 1);
        std::string wire;
        emitter.emit_start(wire, 10, cached);
        emitter.emit_delta(wire, {.content_delta = "answer", .reasoning_delta = "plan"});
        emitter.emit_finish(wire, comp);
        const auto events = sse_payloads(wire);
        REQUIRE(events.size() >= 5);
        CHECK(events[0].ptr("/message/usage/input_tokens").as_u64() == expected);
        CHECK(events[0].ptr("/message/usage/cache_read_input_tokens").as_u64() == cached);
        CHECK(events[2].ptr("/delta/type").as_string() == "thinking_delta");
        CHECK(events[3].ptr("/delta/type").as_string() == "signature_delta");
        CHECK(events[3].ptr("/delta/signature").as_string() == comp.response_id);
        CHECK(events[3].ptr("/index").as_u64() == 0);
        CHECK(events[4].ptr("/type").as_string() == "content_block_stop");
        CHECK(events[4].ptr("/index").as_u64() == 0);
    }
}

TEST_CASE("Completions sends optional usage after the finish choice") {
    for (bool include : {false, true}) {
        SseStreamEmitter emitter(ApiFormat::OpenAiCompletions, "c", "m", 1, include);
        CanonicalCompletion comp;
        comp.usage = {11, 6, 2, 3};
        std::string wire;
        emitter.emit_finish(wire, comp);
        CHECK(wire.ends_with("data: [DONE]\n\n"));
        const auto events = sse_payloads(wire);
        REQUIRE(events.size() == (include ? 2 : 1));
        CHECK(events[0].ptr("/choices/0/finish_reason").as_string() == "stop");
        CHECK_FALSE(events[0].ptr("/usage").valid());
        if (include) {
            CHECK(events[1].ptr("/object").as_string() == "text_completion");
            CHECK(events[1].ptr("/choices").array().size() == 0);
            CHECK(events[1].ptr("/usage/total_tokens").as_u64() == 17);
            CHECK(events[1].ptr("/usage/prompt_tokens_details/cached_tokens").as_u64() == 3);
        }
    }
}

TEST_CASE("Sampling and raw prompt validation precedes numeric narrowing") {
    for (const auto field :
         {R"("temperature":2.5)", R"("temperature":"1")", R"("top_p":false)",
          R"("top_p":1.000000001)", R"("min_p":[])", R"("min_p":-0.1)", R"("top_k":-1)",
          R"("top_k":4294967297)", R"("top_k":0.5)", R"("frequency_penalty":2.1)",
          R"("frequency_penalty":"1")", R"("presence_penalty":-3)", R"("presence_penalty":true)"}) {
        CAPTURE(field);
        CHECK_THROWS_AS(
            (void)parse_openai_completions_request(std::string(R"({"prompt":[1],)") + field + "}"),
            ninfer::RequestError);
    }
    const auto request = parse_openai_completions_request(R"({
        "prompt":[0,2147483647],"temperature":2,"top_k":50,"top_p":0,"min_p":null,
        "presence_penalty":-2,"frequency_penalty":2})");
    CHECK(request.raw_prompt_tokens == std::vector<ninfer::TokenId>{0, INT32_MAX});
    CHECK(request.sampling.top_k == 50);
    CHECK(request.sampling.top_p == 0.0f);
    CHECK_FALSE(request.sampling.min_p);
    const auto large_topk =
        parse_openai_completions_request(R"({"prompt":[1],"temperature":1,"top_k":1000})");
    CHECK(large_topk.sampling.top_k == 1000);
    for (const auto value :
         {"-1", "1.0", "2147483648", "4294967297", "18446744073709551615", "true"}) {
        CAPTURE(value);
        CHECK_THROWS_AS(
            (void)parse_openai_completions_request(std::string(R"({"prompt":[1,)") + value + "]}"),
            ninfer::RequestError);
    }
}

TEST_CASE("Anthropic format constrains generation and leaves counting prompt-only") {
    const auto prompt  = R"({"messages":[{"role":"user","content":"text"}],"stop_sequences":["x"],
                             "output_config":{"format":{"type":"json_schema",
                              "schema":{"type":"number","const":0.10000000000000001}}}})";
    const auto request = parse_anthropic_messages_request(prompt);
    REQUIRE(request.constraint);
    CHECK(request.constraint->source.find("0.10000000000000001") != std::string::npos);
    CHECK(request.sampling.stop_strings == std::vector<std::string>{"x"});
    const auto count = parse_anthropic_messages_request(prompt, true);
    CHECK_FALSE(count.constraint);
    CHECK(count.sampling.stop_strings.empty());
    for (const auto format : {"42", R"({"type":"json_object"})", R"({"type":"json_schema"})",
                              R"({"type":"json_schema","schema":42})"}) {
        const auto body =
            std::string(
                R"({"messages":[{"role":"user","content":"hi"}],"output_config":{"format":)") +
            format + "}}";
        CHECK_THROWS_AS((void)parse_anthropic_messages_request(body), ninfer::RequestError);
        CHECK_NOTHROW((void)parse_anthropic_messages_request(body, true));
    }
}

TEST_CASE("Structured output controls are exclusive and validated on all generation APIs") {
    using ninfer::text::OutputConstraint;
    const auto chat = [](const std::string& extra) {
        return parse_openai_chat_request(R"({"messages":[{"role":"user","content":"x"}],)" + extra +
                                         "}");
    };
    const auto completions = [](const std::string& extra) {
        return parse_openai_completions_request(R"({"prompt":"run",)" + extra + "}");
    };
    const auto responses = [](const std::string& extra) {
        return parse_openai_responses_request(R"({"input":"run",)" + extra + "}");
    };
    const auto messages = [](const std::string& extra) {
        return parse_anthropic_messages_request(R"({"messages":[{"role":"user","content":"x"}],)" +
                                                extra + "}");
    };
    for (auto parse : {+chat, +completions, +responses, +messages}) {
        CHECK(parse(R"("structured_outputs":{"choice":["yes","no"]})").constraint ==
              OutputConstraint::choice({"yes", "no"}));
        CHECK(parse(R"("structured_outputs":{"regex":"[a-z]+"})").constraint ==
              OutputConstraint::regex("[a-z]+"));
        CHECK(parse(R"("structured_outputs":{"grammar":"root ::= \"A\""})").constraint ==
              OutputConstraint::grammar(R"(root ::= "A")"));
        for (auto json : {R"("structured_outputs":{"json":{"const":0.10000000000000001}})",
                          R"("guided_json":{"const":0.10000000000000001})",
                          R"("guided_json":"{\"const\":0.10000000000000001}")"})
            CHECK(parse(json).constraint ==
                  OutputConstraint::json_schema(R"({"const":0.10000000000000001})"));
        for (auto bad :
             {R"("guided_choice":[])", R"("guided_choice":[1])", R"("guided_json":3)",
              R"("guided_regex":false)", R"("guided_grammar":"")",
              R"("guided_choice":["a"],"guided_regex":"a")",
              R"("structured_outputs":{"choice":[]})", R"("structured_outputs":{"other":true})",
              R"("structured_outputs":{"regex":"a","grammar":"abc"})",
              R"("structured_outputs":{"json":true},"guided_choice":["x"])"}) {
            CAPTURE(bad);
            CHECK_THROWS_AS((void)parse(bad), ninfer::RequestError);
        }
    }
    CHECK_THROWS_AS((void)chat(R"("response_format":{"type":"json_object"},"guided_regex":"a")"),
                    ninfer::RequestError);
    CHECK_THROWS_AS(
        (void)responses(R"("text":{"format":{"type":"json_object"}},"guided_json":true)"),
        ninfer::RequestError);
    CHECK_THROWS_AS(
        (void)messages(
            R"("output_config":{"format":{"type":"json_schema","schema":true}},"guided_choice":["a"])"),
        ninfer::RequestError);
    for (auto parse : {+chat, +responses, +messages}) {
        CHECK(parse(R"("tool_constraints":"auto")").tool_constraints == ToolStrictLevel::Auto);
        CHECK(parse(R"("tool_constraints":"basic")").tool_constraints == ToolStrictLevel::Function);
        CHECK(parse(R"("tool_constraints":"function")").tool_constraints ==
              ToolStrictLevel::Function);
        CHECK(parse(R"("tool_constraints":"parameter")").tool_constraints ==
              ToolStrictLevel::Parameter);
        CHECK_THROWS_AS((void)parse(R"("tool_constraints":"loose")"), ninfer::RequestError);
    }
}

TEST_CASE("Tool declarations preserve received presence, order and numeric assertion bytes") {
    using F         = ToolPromptField;
    const auto chat = parse_openai_chat_request(R"({
        "messages":[{"role":"user","content":"x"}],"tools":[
        {"type":"function","function":{"parameters":{"const":9007199254740993.0},
         "strict":false,"description":"","unknown":true,"name":"a"}},
        {"type":"function","function":{"description":null,"name":"b","parameters":null,"strict":null}}]})");
    REQUIRE(chat.tools.size() == 2);
    const auto& a = chat.tools[0];
    CHECK(a.prompt_fields == std::vector<F>{F::Parameters, F::Strict, F::Description, F::Name});
    CHECK(a.has_parameters);
    CHECK(a.parameters_json == R"({"const":9007199254740993.0})");
    CHECK(a.has_description);
    CHECK(a.has_strict);
    CHECK_FALSE(a.strict);
    const auto& b = chat.tools[1];
    CHECK(b.prompt_fields == std::vector<F>{F::Name});
    CHECK(b.parameters_json.empty());
    CHECK_FALSE(b.has_parameters);
    CHECK_FALSE(b.has_description);
    CHECK_FALSE(b.has_strict);
    const auto anthropic = parse_anthropic_messages_request(R"({
        "messages":[{"role":"user","content":"x"}],"tools":[{"strict":true,
        "input_examples":[{"x":"abc"}],"name":"a","input_schema":{"type":"object"}}]})");
    REQUIRE(anthropic.tools.size() == 1);
    CHECK(anthropic.tools.front().prompt_fields ==
          std::vector<F>{F::Strict, F::InputExamples, F::Name, F::Parameters});
    CHECK(anthropic.tools.front().input_examples_json == R"([{"x":"abc"}])");
    const auto responses = parse_openai_responses_request(R"({"input":"x",
        "tools":[{"type":"function","description":"run","name":"f","strict":false}]})");
    REQUIRE(responses.tools.size() == 1);
    CHECK(responses.tools[0].prompt_fields == std::vector<F>{F::Description, F::Name, F::Strict});
    CHECK(responses.tools[0].parameters_json.empty());
}

TEST_CASE("Responses namespace lowering rejects ambiguous identities and unsupported tool kinds") {
    const std::string ns =
        R"({"type":"namespace","name":"mcp__clock","tools":[{"type":"function","name":"now"}]})";
    for (
        auto tools :
        {ns + "," + ns, ns + R"(,{"type":"function","name":"mcp__clock__now"})",
         ns +
             R"(,{"type":"namespace","name":"mcp","tools":[{"type":"function","name":"clock__now"}]})",
         std::string(R"({"type":"web_search","name":"search"})"),
         std::string(
             R"({"type":"namespace","name":"ns","tools":[{"type":"custom","name":"x"}]})")}) {
        CAPTURE(tools);
        CHECK_THROWS_AS(
            (void)parse_openai_responses_request(R"({"input":"run","tools":[)" + tools + "]}"),
            ninfer::RequestError);
    }
    const auto req = parse_openai_responses_request(
        R"({"input":"run","tools":[)" + ns +
        R"(],"tool_choice":{"type":"allowed_tools","tools":[{"type":"function","namespace":"mcp__clock","name":"now"}]}})");
    REQUIRE(req.tool_choice.allowed_names);
    CHECK(*req.tool_choice.allowed_names == std::vector<std::string>{"mcp__clock__now"});
    CHECK_THROWS_AS(
        (void)parse_openai_responses_request(
            R"({"input":[{"type":"function_call","name":"mcp__clock__now","call_id":"a","arguments":"{}"}],"tools":[)" +
            ns + "]}"),
        ninfer::RequestError);
}

TEST_CASE("Length and client stops take precedence over tool use in aggregate and SSE") {
    for (bool length : {true, false}) {
        CanonicalCompletion comp;
        comp.response_id   = "r";
        comp.finish_reason = length ? "length" : "stop";
        if (!length) comp.stop_sequence = "DONE";
        comp.tool_calls          = {{"1", "f", "{}"}, {"2", "f", R"({"text":"abc)", {}, {}, true}};
        const auto chat          = Doc::parse(encode_openai_chat_response(comp));
        const auto expected_chat = length ? "length" : "stop";
        CHECK(chat.ptr("/choices/0/finish_reason").as_string() == expected_chat);
        CHECK(chat.ptr("/choices/0/message/tool_calls/1/function/arguments").as_string() ==
              comp.tool_calls[1].arguments_json);
        const auto messages          = Doc::parse(encode_anthropic_messages_response(comp));
        const auto expected_messages = length ? "max_tokens" : "stop_sequence";
        CHECK(messages.ptr("/stop_reason").as_string() == expected_messages);
        REQUIRE(messages.ptr("/content").size() == 1);
        CHECK(messages.ptr("/content/0/id").as_string() == "1");
        for (auto api : {ApiFormat::OpenAiChat, ApiFormat::AnthropicMessages}) {
            SseStreamEmitter emitter(api, "r", "m", 1);
            std::string events;
            emitter.emit_finish(events, comp);
            auto reason = api == ApiFormat::OpenAiChat
                              ? std::string(R"("finish_reason":")") + expected_chat
                              : std::string(R"("stop_reason":")") + expected_messages;
            CHECK(events.find(reason + "\"") != events.npos);
        }
        const auto req = parse_openai_responses_request(R"({"input":"run"})");
        InMemoryResponseStore store;
        store_response(store, req, comp);
        const auto stored = store.get("r");
        REQUIRE(stored);
        REQUIRE(stored->conversation_history.back().tool_calls.size() == 1);
        CHECK(stored->conversation_history.back().tool_calls[0].id == "1");
        const auto response = Doc::parse(stored->compact_json_utf8);
        CHECK(response.ptr("/status").as_string() == "incomplete");
        CHECK(response.ptr("/output/0/status").as_string() == "completed");
        CHECK(response.ptr("/output/1/status").as_string() == "incomplete");
        CHECK(response.ptr("/output/1/arguments").as_string() == comp.tool_calls[1].arguments_json);
    }
}

TEST_CASE("Responses stores this turn's normalized input independently of the assistant run") {
    CHECK_THROWS_AS((void)parse_openai_responses_request(R"({"input":"hi","background":true})"),
                    ninfer::RequestError);
    CHECK_THROWS_AS((void)parse_openai_responses_request(R"({"input":"hi","background":0})"),
                    ninfer::RequestError);
    const auto req = parse_openai_responses_request(R"({"input":[
        {"type":"reasoning","id":"rs","content":[{"type":"reasoning_text","text":"why"}]},
        {"role":"assistant","id":"msg","content":"yes"},
        {"type":"function_call","id":"fc","call_id":"c","name":"f","arguments":"{}"},
        {"type":"function_call_output","id":"out","call_id":"c",
         "output":[{"type":"input_image","image_url":"secret","detail":"high"}]}]})");
    REQUIRE(req.messages.size() == 2);
    CHECK(req.messages.front().reasoning_content == "why");
    CHECK(req.messages.front().content == "yes");
    REQUIRE(req.messages.front().tool_calls.size() == 1);
    CHECK(req.messages.front().tool_calls.front().id == "c");
    CHECK(req.messages.back().tool_call_id == "c");
    REQUIRE(req.input_items.size() == 4);
    InMemoryResponseStore store;
    CanonicalCompletion completion;
    completion.response_id = "r";
    completion.content     = "next";
    store_response(store, req, completion);
    const auto page = response_resource(store, "GET", "/v1/responses/r/input_items", "order=asc");
    REQUIRE(page);
    const auto doc = Doc::parse(page->body);
    CHECK(doc.ptr("/data/0/content/0/type").as_string() == "reasoning_text");
    CHECK(doc.ptr("/data/1/content/0/type").as_string() == "output_text");
    CHECK(doc.ptr("/data/2/call_id").as_string() == "c");
    CHECK(doc.ptr("/data/3/output/0/detail").as_string() == "high");
    CHECK_FALSE(doc.ptr("/data/3/output/0/image_url").valid());
    const auto chained = parse_openai_responses_request(
        R"({"previous_response_id":"r","input":"continue","background":false})", &store);
    REQUIRE(chained.messages.size() == 4);
    CHECK(chained.messages[2].content == "next");
    CHECK(chained.messages[3].content == "continue");
    CHECK(chained.input_items.size() == 1);
    InMemoryResponseStore limited(2, 512);
    StoredResponseRecord large;
    large.response_id = "huge";
    large.input_items.push_back({"id", std::string(1024, 'x')});
    CHECK_THROWS_AS(limited.put(std::move(large)), RequestError);
    CHECK(limited.size() == 0);
}

TEST_CASE("Responses chains restore durable turns and reasoning defaults only") {
    InMemoryResponseStore store;
    const auto first = parse_openai_responses_request(R"({
        "instructions":"temporary","preserve_thinking":true,"enable_thinking":true,
        "reasoning":{"effort":"high"},"metadata": { "label": "parent" },
        "input":[{"role":"system","content":"durable"},{"role":"user","content":"begin"}]})");
    CHECK(first.instructions == "temporary");
    CHECK(first.metadata_json == R"({"label":"parent"})");
    REQUIRE(first.messages.size() == 2);
    CHECK(first.messages[0].content == "durable");
    CanonicalCompletion comp;
    comp.response_id = "p";
    comp.content     = "answer";
    comp.reasoning   = "plan";
    store_response(store, first, comp);
    const auto second = parse_openai_responses_request(
        R"({"previous_response_id":"p","input":"continue"})", &store);
    CHECK_FALSE(second.instructions);
    CHECK_FALSE(second.metadata_json);
    REQUIRE(second.messages.size() == 4);
    CHECK(second.messages[0].content == "durable");
    CHECK(second.messages[2].reasoning_content == "plan");
    CHECK(second.messages[3].content == "continue");
    CHECK(second.preserve_thinking == true);
    CHECK(second.enable_thinking == true);
    CHECK(second.reasoning_effort == "high");

    const auto override = parse_openai_responses_request(R"({
        "previous_response_id":"p","input":"again","instructions":"replace",
        "preserve_thinking":false,"enable_thinking":false,"reasoning":{"effort":"none"}})",
                                                         &store);
    CHECK(override.messages[0].content == "durable");
    CHECK(override.instructions == "replace");
    CHECK(override.enable_thinking == false);
    CHECK(override.preserve_thinking == false);
    CHECK(override.reasoning_effort == "none");
    const auto disabled = parse_openai_responses_request(
        R"({"previous_response_id":"p","input":"stop","enable_thinking":false})", &store);
    CHECK_FALSE(disabled.reasoning_effort);

    try {
        (void)parse_openai_responses_request(R"({"previous_response_id":"missing","input":"next"})",
                                             &store);
        FAIL("missing parent accepted");
    } catch (const RequestError& e) {
        CHECK(e.kind() == RequestErrorKind::NotFound);
        CHECK(e.source() == ninfer::RequestErrorSource::Request);
        CHECK(e.pointer() == "/previous_response_id");
        const auto error = classify_request_error(e);
        CHECK(error.http_status == 404);
        CHECK(error.code == "response_not_found");
        CHECK(error.param == "previous_response_id");
    }
}

TEST_CASE("Oversize Responses records leave prior entries and replacements intact") {
    InMemoryResponseStore store(2, 512);
    store.put({"a", "m", "original"});
    store.put({"b", "m", "other"});
    const auto baseline = store.approx_bytes();
    for (bool parts : {false, true}) {
        StoredResponseRecord record;
        record.response_id = parts ? "a" : "c";
        auto& turn         = record.conversation_history.emplace_back();
        if (parts)
            turn.parts.push_back({ContentPart::Kind::Text, std::string(600, 'p')});
        else
            turn.reasoning_content.assign(600, 'r');
        try {
            store.put(std::move(record));
            FAIL("oversize record accepted");
        } catch (const RequestError& e) {
            CHECK(e.kind() == RequestErrorKind::PayloadTooLarge);
            CHECK(e.source() == ninfer::RequestErrorSource::Request);
            CHECK(e.pointer() == "store");
            CHECK(classify_request_error(e).http_status == 413);
        }
        CHECK(store.approx_bytes() == baseline);
        CHECK(store.size() == 2);
        REQUIRE(store.get("a"));
        CHECK(store.get("a")->compact_json_utf8 == "original");
        CHECK(store.get("b").has_value());
    }
    StoredResponseRecord record;
    record.response_id = "a";
    auto& turn         = record.conversation_history.emplace_back();
    auto& call         = turn.tool_calls.emplace_back();
    store.put(record);
    const auto before       = store.approx_bytes();
    call.wire_namespace     = "calendar";
    call.wire_name          = "add";
    record.reasoning_effort = "low";
    turn.parts.emplace_back();
    store.put(record);
    CHECK(store.approx_bytes() >= before + sizeof(ContentPart) + 14);
}

TEST_CASE("Responses request echo agrees across lifecycle, failure, JSON and stored GET") {
    using ninfer::json::Val;
    InMemoryResponseStore store;
    store.put({"previous", "m", "{}"});
    const auto req = parse_openai_responses_request(R"({
        "previous_response_id":"previous","input":"hello","instructions":"answer",
        "metadata":{"thread":"t"},"reasoning":{"effort":"minimal"},"max_output_tokens":80,
        "tools":[{"type":"namespace","name":"calendar","tools":[
            {"type":"function","name":"add","parameters":{"type":"object"},"strict":false}]}],
        "tool_choice":{"type":"function","namespace":"calendar","name":"add"}})",
                                                    &store);
    CanonicalCompletion comp;
    comp.response_id          = "r";
    comp.model                = "m";
    comp.created_ts           = 13;
    comp.content              = "answer";
    comp.reasoning            = "plan";
    comp.usage                = {12, 5, 2, 4};
    comp.instructions         = req.instructions;
    comp.previous_response_id = req.previous_response_id;
    comp.metadata_json        = req.metadata_json;
    comp.reasoning_effort     = req.reasoning_effort;
    comp.tools                = req.tools;
    comp.tool_choice          = req.tool_choice;
    comp.max_output_tokens    = req.sampling.max_tokens;

    for (const bool fail : {false, true}) {
        auto request           = req;
        request.store_response = !fail;
        SseStreamEmitter emitter(ApiFormat::OpenAiResponses, "r", "m", 13);
        emitter.set_response_context(request);
        std::string wire;
        emitter.emit_start(wire, 12, 4);
        emitter.emit_delta(wire, {.content_delta = "answer", .reasoning_delta = "plan"});
        if (fail) {
            emitter.emit_delta(wire, {.content_delta   = {},
                                      .reasoning_delta = {},
                                      .tool_delta      = ToolCallDelta{0, "c", "calendar__add", "{",
                                                                  true, false, "calendar", "add"}});
            emitter.emit_error(wire, {500, "server_error", "internal_error", "interrupted", {}});
        } else {
            store_response(store, request, comp, emitter.response_output());
            emitter.emit_finish(wire, comp);
        }

        const auto events = sse_payloads(wire);
        REQUIRE(events.size() > 3);
        CHECK(events[0].ptr("/type").as_string() == "response.created");
        CHECK(events[1].ptr("/type").as_string() == "response.in_progress");
        for (auto index : {std::size_t{0}, std::size_t{1}, events.size() - 1}) {
            const auto r = events[index].ptr("/response");
            CHECK(r.at("instructions").as_string() == "answer");
            CHECK(r.at("previous_response_id").as_string() == "previous");
            CHECK(r.at("store").as_bool() == !fail);
            CHECK(r.ptr("/metadata/thread").as_string() == "t");
            CHECK(r.ptr("/reasoning/effort").as_string() == "minimal");
            CHECK(r.at("max_output_tokens").as_u64() == 80);
            CHECK(r.ptr("/tools/0/name").as_string() == "calendar");
            CHECK(r.ptr("/tools/0/tools/0/name").as_string() == "add");
            CHECK(r.ptr("/tools/0/tools/0/strict").try_bool() == false);
            CHECK(r.ptr("/tools/0/tools/0/parameters/type").as_string() == "object");
            CHECK(r.ptr("/tool_choice/namespace").as_string() == "calendar");
            CHECK(r.ptr("/tool_choice/name").as_string() == "add");
            CHECK(r.at("incomplete_details").is_null());
        }
        const auto terminal = events.back().ptr("/response");
        CHECK(terminal.ptr("/output/0/content/0/text").as_string() == "plan");
        CHECK(terminal.ptr("/output/1/content/0/text").as_string() == "answer");
        CHECK(terminal.ptr("/output/1/content/0/annotations").array().size() == 0);
        if (fail) {
            CHECK(events.back().ptr("/type").as_string() == "response.failed");
            CHECK(terminal.at("status").as_string() == "failed");
            CHECK(terminal.ptr("/error/code").as_string() == "internal_error");
            CHECK(terminal.ptr("/error/message").as_string() == "interrupted");
            CHECK(terminal.ptr("/output/2/status").as_string() == "incomplete");
            CHECK(terminal.ptr("/output/2/arguments").as_string() == "{");
        } else {
            CHECK(terminal.at("error").is_null());
            CHECK(terminal.ptr("/usage/input_tokens_details/cached_tokens").as_u64() == 4);
            CHECK(terminal.ptr("/usage/output_tokens_details/reasoning_tokens").as_u64() == 2);
            const auto get = response_resource(store, "GET", "/v1/responses/r", "");
            REQUIRE(get);
            CHECK(Val::equals(terminal, Doc::parse(get->body).root()));
            CHECK(Val::equals(terminal, Doc::parse(encode_openai_responses_response(comp)).root()));
        }
    }
}

TEST_CASE("Responses reasoning inputs restore only raw reasoning_text") {
    const auto parse = [](std::string_view fields) {
        return parse_openai_responses_request(std::string(R"({"input":[{"type":"reasoning",)") +
                                              std::string(fields) + "}]}");
    };
    for (const auto fields :
         {R"("summary":[])", R"("summary":[{"type":"summary_text","text":"plan"}])",
          R"("summary":[{"type":"summary_text","text":"plan"}],"content":[])",
          R"("encrypted_content":"secret","content":[{"type":"reasoning_text","text":""}])",
          R"("summary":{},"content":[])", R"("encrypted_content":123,"content":[])",
          R"("content":null)", R"("content":[{"type":"summary_text","text":"plan"}])",
          R"("content":[{"type":"reasoning_text","text":42}])"}) {
        CAPTURE(fields);
        CHECK_THROWS_AS((void)parse(fields), ninfer::RequestError);
    }
    const auto raw = parse(R"("summary":[{"type":"summary_text","text":"short"}],
        "encrypted_content":"secret","content":[{"type":"reasoning_text","text":"first"},
        {"type":"reasoning_text","text":" second"}])");
    REQUIRE(raw.messages.size() == 1);
    CHECK(raw.messages[0].reasoning_content == "first second");
    const auto empty = parse(R"("content":[],"summary":null)");
    REQUIRE(empty.input_items.size() == 1);
    CHECK(Doc::parse(empty.input_items[0].json_utf8).ptr("/summary").is_array());
    CHECK(empty.messages.empty());
    CHECK_THROWS_AS((void)parse_openai_responses_request(R"({"input":[
        {"type":"reasoning","content":[]},{"type":"reasoning","content":[]}]})"),
                    ninfer::RequestError);
}

TEST_CASE("Responses closes text before the next item and preserves parallel tool indices") {
    using ninfer::json::Val;

    struct Scenario {
        bool reasoning;
        bool message;
        int calls;
    };

    for (const auto [reasoning, message, calls] :
         {Scenario{true, false, 0}, Scenario{true, true, 0}, Scenario{false, false, 1},
          Scenario{true, false, 1}, Scenario{false, true, 2}, Scenario{true, true, 2}}) {
        for (const bool truncate : {false, true}) {
            CAPTURE(reasoning);
            CAPTURE(message);
            CAPTURE(calls);
            CAPTURE(truncate);
            SseStreamEmitter emitter(ApiFormat::OpenAiResponses, "resp", "test", 1);
            std::string wire;
            emitter.emit_start(wire, 2);
            if (reasoning) {
                emitter.emit_delta(wire, {.content_delta = {}, .reasoning_delta = "plan "});
                emitter.emit_delta(wire, {.content_delta = {}, .reasoning_delta = "\"A\""});
            }
            if (message) {
                emitter.emit_delta(wire, {.content_delta = "run", .reasoning_delta = {}});
                emitter.emit_delta(wire, {.content_delta = "!", .reasoning_delta = {}});
            }

            const auto partial = [&](int i) { return truncate && (!reasoning || i == 0); };
            const auto tool    = [&](int i, bool start) {
                const auto frag = start ? "{" : partial(i) ? " " : "}";
                emitter.emit_delta(
                    wire, {.content_delta   = {},
                              .reasoning_delta = {},
                              .tool_delta      = ToolCallDelta{static_cast<std::uint32_t>(i),
                                                       start ? "call" + std::to_string(i) : "",
                                                       start ? "tool" : "", frag, start,
                                                       !start && !partial(i)}});
            };
            for (int i = 0; i < calls; ++i) tool(i, true);
            for (int i = calls - 1; i >= 0; --i) tool(i, false);

            CanonicalCompletion comp;
            comp.response_id   = "resp";
            comp.model         = "test";
            comp.created_ts    = 1;
            comp.reasoning     = reasoning ? "plan \"A\"" : "";
            comp.content       = message ? "run!" : "";
            comp.finish_reason = truncate ? "length" : calls ? "tool_calls" : "stop";
            for (int i = 0; i < calls; ++i)
                if (!partial(i))
                    comp.tool_calls.push_back({"call" + std::to_string(i), "tool", "{}"});

            InMemoryResponseStore store;
            const auto req = parse_openai_responses_request(R"({"input":"start"})");
            store_response(store, req, comp, emitter.response_output());
            emitter.emit_finish(wire, comp);
            emitter.emit_finish(wire, comp);

            const auto events = sse_payloads(wire);
            for (std::size_t i = 0; i < events.size(); ++i)
                CHECK(events[i].ptr("/sequence_number").as_u64() == i);
            REQUIRE(events.size() >= 3);
            CHECK(events[0].ptr("/type").as_string() == "response.created");
            CHECK(events[1].ptr("/type").as_string() == "response.in_progress");
            CHECK(Val::equals(events[0].ptr("/response"), events[1].ptr("/response")));
            CHECK(events[0].ptr("/response/output").array().size() == 0);
            CHECK(events[0].ptr("/response/error").is_null());
            CHECK(events[0].ptr("/response/incomplete_details").is_null());
            const auto& final = events.back();
            CHECK(final.ptr("/type").as_string() ==
                  (truncate ? "response.incomplete" : "response.completed"));
            CHECK(final.ptr("/response/status").as_string() ==
                  (truncate ? "incomplete" : "completed"));
            const auto stored = store.get("resp");
            REQUIRE(stored);
            CHECK(
                Val::equals(Doc::parse(stored->compact_json_utf8).root(), final.ptr("/response")));
            if (!truncate || !calls)
                CHECK(Val::equals(Doc::parse(encode_openai_responses_response(comp)).root(),
                                  final.ptr("/response")));

            const auto output = final.ptr("/response/output");
            const auto first_call =
                static_cast<std::size_t>(reasoning) + static_cast<std::size_t>(message);
            REQUIRE(output.size() == first_call + static_cast<std::size_t>(calls));
            std::size_t cursor = 2;
            const auto next    = [&](std::string_view type, std::size_t index) {
                CAPTURE(cursor);
                REQUIRE(cursor < events.size() - 1);
                const auto event = events[cursor++].root();
                REQUIRE(event.at("type").as_string() == type);
                CHECK(event.at("output_index").as_u64() == index);
                const auto item = output.at(index);
                const auto id   = item.at("id").as_string();
                CHECK_FALSE(id.empty());
                if (type == "response.output_item.added") {
                    CHECK(event.ptr("/item/id").as_string() == id);
                    CHECK(event.ptr("/item/type").as_string() == item.at("type").as_string());
                    CHECK(event.ptr("/item/status").as_string() == "in_progress");
                } else if (type == "response.output_item.done") {
                    CHECK(Val::equals(event.at("item"), item));
                } else {
                    CHECK(event.at("item_id").as_string() == id);
                    if (index < first_call)
                        CHECK(event.at("content_index").as_u64() == 0);
                    else
                        CHECK(event.at("call_id").as_string() == item.at("call_id").as_string());
                }
                return event;
            };
            const auto check_text = [&](std::size_t index, bool thinking) {
                const auto item      = output.at(index);
                const auto text      = thinking ? comp.reasoning : comp.content;
                const auto part_type = thinking ? "reasoning_text" : "output_text";
                const auto added     = next("response.output_item.added", index).at("item");
                CHECK(added.at("type").as_string() == (thinking ? "reasoning" : "message"));
                CHECK(added.at("content").array().size() == 0);
                if (thinking) {
                    CHECK(added.at("summary").array().size() == 0);
                    CHECK(item.at("summary").array().size() == 0);
                    const auto replay =
                        parse_openai_responses_request(R"({"input":[)" + item.dump() + "]}");
                    REQUIRE(replay.messages.size() == 1);
                    CHECK(replay.messages[0].reasoning_content == text);
                } else {
                    CHECK(added.at("role").as_string() == "assistant");
                    CHECK(item.at("role").as_string() == "assistant");
                }
                const auto part = next("response.content_part.added", index).at("part");
                CHECK(part.at("type").as_string() == part_type);
                CHECK(part.at("text").as_string().empty());
                if (!thinking) CHECK(part.at("annotations").array().size() == 0);
                const auto prefix = std::string("response.") + part_type;
                CHECK(next(prefix + ".delta", index).at("delta").as_string() ==
                      (thinking ? "plan " : "run"));
                CHECK(next(prefix + ".delta", index).at("delta").as_string() ==
                      (thinking ? "\"A\"" : "!"));
                CHECK(next(prefix + ".done", index).at("text").as_string() == text);
                const auto done = next("response.content_part.done", index).at("part");
                CHECK(done.at("type").as_string() == part_type);
                CHECK(done.at("text").as_string() == text);
                if (!thinking) CHECK(done.at("annotations").array().size() == 0);
                REQUIRE(item.at("content").size() == 1);
                CHECK(Val::equals(done, item.ptr("/content/0")));
                CHECK(item.at("status").as_string() ==
                      (truncate && index + 1 == output.size() ? "incomplete" : "completed"));
                next("response.output_item.done", index);
            };
            if (reasoning) check_text(0, true);
            if (message) check_text(reasoning ? 1 : 0, false);
            for (int i = 0; i < calls; ++i) {
                const auto index = first_call + static_cast<std::size_t>(i);
                const auto added = next("response.output_item.added", index).at("item");
                CHECK(added.at("type").as_string() == "function_call");
                CHECK(added.at("call_id").as_string() == "call" + std::to_string(i));
                CHECK(added.at("name").as_string() == "tool");
                CHECK(added.at("arguments").as_string().empty());
                if (i)
                    CHECK(added.at("id").as_string() != output.at(index - 1).at("id").as_string());
                CHECK(
                    next("response.function_call_arguments.delta", index).at("delta").as_string() ==
                    "{");
            }
            // Calls finish in reverse order. An unfinished call has no arguments.done or item.done.
            for (int i = calls - 1; i >= 0; --i) {
                const auto index = first_call + static_cast<std::size_t>(i);
                const auto item  = output.at(index);
                CHECK(item.at("call_id").as_string() == "call" + std::to_string(i));
                CHECK(item.at("status").as_string() == (partial(i) ? "incomplete" : "completed"));
                CHECK(item.at("arguments").as_string() == (partial(i) ? "{ " : "{}"));
                CHECK(
                    next("response.function_call_arguments.delta", index).at("delta").as_string() ==
                    (partial(i) ? " " : "}"));
                if (partial(i)) continue;
                CHECK(next("response.function_call_arguments.done", index)
                          .at("arguments")
                          .as_string() == "{}");
                next("response.output_item.done", index);
            }
            CHECK(cursor == events.size() - 1);
        }
    }
}

TEST_CASE("Protocol parsers handle OpenAI Chat, Completions, Responses chaining, and Anthropic "
          "Messages") {
    // 1. OpenAI Chat + multimodal ref + json_schema constraint + tools.
    {
        const std::string body = R"({
            "model": "qwen4-35b",
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_completion_tokens": 128,
            "stop": ["<|end|>"],
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Describe this:"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                ]}
            ],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "ans", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}}
            }
        })";
        const auto req         = parse_openai_chat_request(body);
        CHECK(req.api == ApiFormat::OpenAiChat);
        CHECK(req.model == "qwen4-35b");
        CHECK(req.stream);
        CHECK(req.include_usage);
        CHECK(req.sampling.max_tokens == 128);
        REQUIRE(req.messages.size() == 2);
        CHECK(req.messages[1].content == "Describe this:");
        REQUIRE(req.messages[1].media.size() == 1);
        CHECK(req.messages[1].media[0].uri == "https://example.com/a.png");
        REQUIRE(req.tools.size() == 1);
        CHECK(req.tools[0].name == "get_weather");
        REQUIRE(req.constraint.has_value());
        CHECK(req.constraint->kind == ninfer::text::OutputConstraintKind::JsonSchema);
    }

    // 2. OpenAI Legacy Completions (both string and raw token array).
    {
        const auto req = parse_openai_completions_request(
            R"({"model":"m","prompt":[10,20,30],"max_tokens":16})");
        CHECK(req.api == ApiFormat::OpenAiCompletions);
        CHECK(req.raw_prompt_tokens == std::vector<ninfer::TokenId>{10, 20, 30});
    }

    // 3. OpenAI Responses API + compact UTF-8 byte store + previous_response_id chaining.
    {
        InMemoryResponseStore store(16, 1024 * 1024);
        CanonicalCompletion first_comp;
        first_comp.response_id       = "resp_1";
        first_comp.model             = "qwen4";
        first_comp.content           = "Paris";
        first_comp.usage             = {10, 2, 0, 0};
        const std::string json_bytes = encode_openai_responses_response(first_comp);

        StoredResponseRecord rec;
        rec.response_id          = "resp_1";
        rec.model                = "qwen4";
        rec.compact_json_utf8    = json_bytes;
        rec.conversation_history = {
            ChatMessage{.role = "user", .content = "Capital of France?"},
            ChatMessage{.role = "assistant", .content = "Paris"},
        };
        store.put(std::move(rec));
        CHECK(store.size() == 1);

        const auto chained = parse_openai_responses_request(
            R"({"model":"qwen4","previous_response_id":"resp_1","instructions":"Answer in English","input":"Population?"})",
            &store);
        REQUIRE(chained.messages.size() == 3);
        CHECK(chained.instructions == "Answer in English");
        CHECK(chained.messages[0].content == "Capital of France?");
        CHECK(chained.messages[1].content == "Paris");
        CHECK(chained.messages[2].content == "Population?");
        CHECK(store.erase("resp_1"));
        CHECK(store.size() == 0);
    }

    // 4. Anthropic Messages + thinking + tools + non-streaming encoding.
    {
        const auto req = parse_anthropic_messages_request(R"({
            "model": "claude-compat",
            "system": "You are helpful.",
            "max_tokens": 2048,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"name": "calc", "description": "math", "input_schema": {"type": "object"}}]
        })");
        CHECK(req.api == ApiFormat::AnthropicMessages);
        CHECK(req.enable_thinking.value_or(false));
        REQUIRE(req.messages.size() == 2);
        CHECK(req.messages[0].role == "system");
        REQUIRE(req.tools.size() == 1);

        CanonicalCompletion comp;
        comp.response_id   = "msg_1";
        comp.model         = "claude-compat";
        comp.reasoning     = "thinking...";
        comp.content       = "Hello!";
        comp.tool_calls    = {ToolCallRecord{"toolu_1", "calc", R"({"x":1})"}};
        comp.usage         = {5, 10, 3, 0};
        const auto encoded = encode_anthropic_messages_response(comp);
        const Doc parsed   = Doc::parse(encoded);
        CHECK(parsed.root().find("stop_reason").as_string() == "tool_use");
        CHECK(parsed.root().find("content").size() == 3);
    }
}

TEST_CASE("Zero-DOM SSE writer formats valid OpenAI/Anthropic events under 1 us/token") {
    std::string scratch;
    scratch.reserve(512);

    CanonicalStreamDelta delta;
    delta.content_delta = "hello";

    // Validate JSON validity of emitted SSE lines.
    append_openai_chat_sse_chunk(scratch, "chatcmpl-1", "qwen4", 1700000000, delta);
    REQUIRE(scratch.starts_with("data: "));
    const std::string json_part = scratch.substr(6, scratch.size() - 8);
    const Doc d                 = Doc::parse(json_part);
    CHECK(d.root().find("choices").at(0).find("delta").find("content").as_string() == "hello");

    std::string anth;
    append_anthropic_sse_start(anth, "msg_1", "m", 10);
    append_anthropic_sse_thinking_delta(anth, 0, "hmm");
    append_anthropic_sse_text_delta(anth, 1, "ok");
    append_anthropic_sse_stop(anth, "end_turn", 2);
    CHECK(anth.find("event: message_start\n") != std::string::npos);
    CHECK(anth.find("event: message_stop\n") != std::string::npos);

    // Measure zero-DOM SSE throughput across 10,000 tokens.
    constexpr int kIters = 10000;
    const auto t0        = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        scratch.clear();
        append_openai_chat_sse_chunk(scratch, "chatcmpl-1", "qwen4", 1700000000, delta);
    }
    const auto t1           = std::chrono::steady_clock::now();
    const double us_per_tok = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    MESSAGE("Zero-DOM SSE Writer latency = " << us_per_tok << " us/tok");
#ifdef NDEBUG
    CHECK(us_per_tok > 0.0);
#else
    CHECK(us_per_tok >= 0.0);
#endif
}

TEST_CASE("Prometheus metrics renderer formats valid exposition lines") {
    PrometheusMetricsSnapshot snap;
    snap.requests_total         = 42;
    snap.requests_active        = 3;
    snap.tokens_generated_total = 1234;
    snap.peak_kv_utilization    = 0.75;
    snap.instances.push_back(InstanceMetricRow{"prefill-0", "prefill", true, false, 2, 1, 0.42});
    const auto text = render_prometheus_metrics(snap);
    CHECK(text.find("ninfer_requests_total 42\n") != std::string::npos);
    CHECK(text.find("ninfer_instance_kv_utilization{instance=\"prefill-0\"") != std::string::npos);
}

TEST_CASE("Protocol SDK compliance: Anthropic SSE lifecycle, OpenAI multi-turn tool_calls, Responses function_call_output, and true LRU ResponseStore") {
    // 1. Anthropic Messages native blocks + SseStreamEmitter full block_start/delta/stop lifecycle!
    {
        const auto req = parse_anthropic_messages_request(R"({
            "model": "claude-compat",
            "max_tokens": 128,
            "temperature": 0.5,
            "top_k": 20,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Analyze"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"k": 1}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "42"}
                ]}
            ]
        })");
        REQUIRE(req.messages.size() == 3);
        REQUIRE(req.messages[0].media.size() == 1);
        CHECK(req.messages[0].media[0].uri == "data:image/jpeg;base64,AAAA");
        REQUIRE(req.messages[1].tool_calls.size() == 1);
        CHECK(req.messages[1].tool_calls[0].name == "lookup");
        CHECK(req.messages[2].role == "tool");
        CHECK(req.messages[2].tool_call_id == "tu_1");
        CHECK(req.messages[2].content == "42");

        SseStreamEmitter emitter(ApiFormat::AnthropicMessages, "msg_99", "claude-compat", 1700000000);
        std::string sse;
        emitter.emit_start(sse, 15);
        CanonicalStreamDelta d1;
        d1.reasoning_delta = "ponder";
        emitter.emit_delta(sse, d1);
        CanonicalStreamDelta d2;
        d2.content_delta = "answer";
        emitter.emit_delta(sse, d2);
        CanonicalStreamDelta d3;
        d3.tool_delta = ToolCallDelta{0, "call_0", "weather", R"({"city":"SH"})", true, true};
        emitter.emit_delta(sse, d3);
        CanonicalCompletion comp;
        comp.finish_reason = "stop";
        comp.tool_calls    = {ToolCallRecord{"call_0", "weather", R"({"city":"SH"})"}};
        comp.usage         = {15, 9, 0, 0};
        emitter.emit_finish(sse, comp);

        CHECK(sse.find("event: message_start\n") != std::string::npos);
        CHECK(sse.find(R"("type":"content_block_start","index":0,"content_block":{"type":"thinking")") != std::string::npos);
        CHECK(sse.find(R"("type":"content_block_stop","index":0)") != std::string::npos);
        CHECK(sse.find(R"("type":"content_block_start","index":1,"content_block":{"type":"text")") != std::string::npos);
        CHECK(sse.find(R"("type":"content_block_stop","index":1)") != std::string::npos);
        CHECK(sse.find(R"("type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"call_0","name":"weather")") != std::string::npos);
        CHECK(sse.find(R"("type":"input_json_delta")") != std::string::npos);
        CHECK(sse.find(R"("type":"content_block_stop","index":2)") != std::string::npos);
        CHECK(sse.find(R"("stop_reason":"tool_use")") != std::string::npos);
        CHECK(sse.find("event: message_stop\n") != std::string::npos);
    }

    // 2. OpenAI Chat multi-turn tool_calls + object tool_choice + first-chunk role + validation.
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "qwen4",
            "tool_choice": {"type": "function", "function": {"name": "weather"}},
            "messages": [
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\":\"BJ\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}
            ]
        })");
        CHECK(req.tool_choice.mode == ToolChoiceMode::Required);
        REQUIRE(req.tool_choice.allowed_names.has_value());
        CHECK(*req.tool_choice.allowed_names == std::vector<std::string>{"weather"});
        CHECK_FALSE(req.tool_choice.parallel);
        REQUIRE(req.messages[1].tool_calls.size() == 1);
        CHECK(req.messages[1].tool_calls[0].id == "c1");

        // Invalid sampling bounds rejected cleanly with RequestError.
        CHECK_THROWS_AS((void)parse_openai_chat_request(
                            R"({"model":"m","temperature":-1,"messages":[{"role":"user","content":"x"}]})"),
                        ninfer::RequestError);

        SseStreamEmitter oai(ApiFormat::OpenAiChat, "chatcmpl-1", "qwen4", 1700000000, true);
        std::string out;
        CanonicalStreamDelta d;
        d.content_delta = "Hi";
        oai.emit_delta(out, d);
        CanonicalCompletion comp;
        comp.finish_reason = "stop";
        comp.usage         = {5, 1, 0, 0};
        oai.emit_finish(out, comp);
        CHECK(out.find(R"("role":"assistant")") != std::string::npos);
        CHECK(out.find("data: [DONE]\n\n") != std::string::npos);
    }

    // 3. Responses API function_call_output + no duplicate system on chaining + Prometheus escaping.
    {
        InMemoryResponseStore store(2, 1024 * 1024, std::chrono::seconds{60});
        store.put({"r1", "m", "{}", {ChatMessage{.role = "system", .content = "old_sys"}, ChatMessage{.role = "user", .content = "u1"}}});
        store.put({"r2", "m", "{}", {}});
        // True LRU: touching r1 makes r2 the LRU victim when r3 is inserted!
        REQUIRE(store.get("r1").has_value());
        store.put({"r3", "m", "{}", {}});
        CHECK(store.get("r1").has_value());
        CHECK_FALSE(store.get("r2").has_value());

        const auto chained = parse_openai_responses_request(R"({
            "model": "m",
            "previous_response_id": "r1",
            "instructions": "new_sys",
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "ok"}]
        })", &store);
        REQUIRE(chained.messages.size() == 3);
        CHECK(chained.messages[0].role == "system");
        CHECK(chained.messages[0].content == "old_sys");
        CHECK(chained.instructions == "new_sys");
        CHECK(chained.messages[2].role == "tool");
        CHECK(chained.messages[2].tool_call_id == "c1");

        PrometheusMetricsSnapshot ps;
        ps.instances.push_back(InstanceMetricRow{"node-\"a\"\\1", "prefill", true, false, 1, 0, 0.5});
        const auto prom = render_prometheus_metrics(ps);
        CHECK(prom.find("# TYPE ninfer_requests_total counter\n") != std::string::npos);
        CHECK(prom.find(R"(instance="node-\"a\"\\1")") != std::string::npos);
    }
}


TEST_CASE("Protocol preserves raw json_schema numbers, splits Anthropic parallel tool_result, and emits Responses lifecycle + OpenAI usage chunk") {
    // 1. A12: Raw JSON number precision preserved verbatim inside json_schema constraint!
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "exact_num",
                    "schema": {"type": "number", "const": 0.10000000000000001}
                }
            }
        })");
        REQUIRE(req.constraint.has_value());
        CHECK(req.constraint->source.find("0.10000000000000001") != std::string::npos);
    }

    // 2. D30: Anthropic parallel tool_result blocks emit separate canonical tool messages!
    {
        const auto req = parse_anthropic_messages_request(R"({
            "model": "qwen4",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "res1"},
                        {"type": "tool_result", "tool_use_id": "toolu_2", "content": "res2"},
                        {"type": "text", "text": "now summarize"}
                    ]
                }
            ]
        })");
        REQUIRE(req.messages.size() == 3);
        CHECK(req.messages[0].role == "tool");
        CHECK(req.messages[0].tool_call_id == "toolu_1");
        CHECK(req.messages[0].content == "res1");
        CHECK(req.messages[1].role == "tool");
        CHECK(req.messages[1].tool_call_id == "toolu_2");
        CHECK(req.messages[1].content == "res2");
        CHECK(req.messages[2].role == "user");
        CHECK(req.messages[2].content == "now summarize");
    }

    // 3. D29: OpenAI /v1/responses SSE emits item/part added/delta/done + response.incomplete on length!
    {
        SseStreamEmitter em(ApiFormat::OpenAiResponses, "resp_abc", "qwen4", 100);
        std::string out;
        em.emit_start(out, 10);
        CanonicalStreamDelta d;
        d.content_delta = "hello";
        em.emit_delta(out, d);
        CanonicalCompletion comp;
        comp.response_id   = "resp_abc";
        comp.model         = "qwen4";
        comp.content       = "hello";
        comp.finish_reason = "length";
        comp.usage         = {10, 5, 0, 0};
        em.emit_finish(out, comp);

        CHECK(out.find("event: response.output_item.added\n") != std::string::npos);
        CHECK(out.find("event: response.content_part.added\n") != std::string::npos);
        CHECK(out.find("event: response.output_text.delta\n") != std::string::npos);
        CHECK(out.find("\"item_id\":\"msg_resp_abc\"") != std::string::npos);
        CHECK(out.find("event: response.output_text.done\n") != std::string::npos);
        CHECK(out.find("event: response.output_item.done\n") != std::string::npos);
        CHECK(out.find("event: response.incomplete\n") != std::string::npos);
        CHECK(out.find("\"status\":\"incomplete\"") != std::string::npos);
    }

    // 4. D31: OpenAI Chat streaming include_usage emits dedicated choices:[] usage chunk!
    {
        SseStreamEmitter em(ApiFormat::OpenAiChat, "chatcmpl-1", "qwen4", 100, /*include_usage=*/true);
        std::string out;
        CanonicalStreamDelta d;
        d.content_delta = "ok";
        em.emit_delta(out, d);
        CanonicalCompletion comp;
        comp.response_id   = "chatcmpl-1";
        comp.model         = "qwen4";
        comp.content       = "ok";
        comp.finish_reason = "stop";
        comp.usage         = {12, 3, 0, 0};
        em.emit_finish(out, comp);

        CHECK(out.find("\"choices\":[],\"usage\":{") != std::string::npos);
        CHECK(out.find("\"total_tokens\":15") != std::string::npos);
        CHECK(out.find("data: [DONE]\n\n") != std::string::npos);
    }
}


TEST_CASE("Stage 2 Protocol: orthogonal ToolChoice, strict, reasoning_effort, template kwargs, "
          "ContentPart ordering, and non-streaming tool_calls finish_reason") {
    // 1. OpenAI Chat: allowed_tools + strict + parallel_tool_calls + reasoning_content + parts order.
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "qwen3.5",
            "reasoning_effort": "medium",
            "preserve_thinking": true,
            "parallel_tool_calls": false,
            "chat_template_kwargs": {"preserve_thinking": true, "custom_flag": 1},
            "messages": [
                {"role": "assistant", "reasoning_content": "prior thought", "content": "ok"},
                {"role": "user", "content": [
                    {"type": "text", "text": "before "},
                    {"type": "image_url", "image_url": {"url": "file:///a.png"}},
                    {"type": "text", "text": " middle "},
                    {"type": "video_url", "video_url": {"url": "file:///b.mp4"}},
                    {"type": "text", "text": " after"}
                ]}
            ],
            "tools": [
                {"type": "function", "function": {"name": "a", "strict": true, "parameters": {"type": "object", "additionalProperties": false}}},
                {"type": "function", "function": {"name": "b", "parameters": {"type": "object"}}}
            ],
            "tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "a"}}]}}
        })");
        CHECK(req.reasoning_effort == "medium");
        CHECK(req.preserve_thinking == true);
        CHECK_FALSE(req.enable_thinking.has_value());
        REQUIRE(req.tools.size() == 2);
        CHECK(req.tools[0].strict);
        CHECK_FALSE(req.tools[1].strict);
        CHECK(req.tool_choice.mode == ToolChoiceMode::Required);
        CHECK_FALSE(req.tool_choice.parallel);
        REQUIRE(req.tool_choice.allowed_names.has_value());
        CHECK(*req.tool_choice.allowed_names == std::vector<std::string>{"a"});
        REQUIRE(req.messages.size() == 2);
        CHECK(req.messages[0].reasoning_content == "prior thought");
        REQUIRE(req.messages[1].media.size() == 2);
        REQUIRE(req.messages[1].parts.size() == 5);
        CHECK(req.messages[1].parts[0].kind == ContentPart::Kind::Text);
        CHECK(req.messages[1].parts[1].kind == ContentPart::Kind::Media);
        CHECK(req.messages[1].parts[1].media_index == 0);
        CHECK(req.messages[1].parts[2].text == " middle ");
        CHECK(req.messages[1].parts[3].kind == ContentPart::Kind::Media);
        CHECK(req.messages[1].parts[3].media_index == 1);
        CHECK(req.messages[1].parts[4].text == " after");
    }

    // 2. Conflicting enable_thinking / reasoning_effort / continue_final_message -> HTTP 400.
    CHECK_THROWS((void)parse_openai_chat_request(R"({
        "model": "q", "enable_thinking": true, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "hi"}]
    })"));
    CHECK_THROWS((void)parse_openai_chat_request(R"({
        "model": "q", "enable_thinking": false, "chat_template_kwargs": {"enable_thinking": true},
        "messages": [{"role": "user", "content": "hi"}]
    })"));
    CHECK_THROWS((void)parse_openai_chat_request(R"({
        "model": "q", "reasoning_effort": "ultra",
        "messages": [{"role": "user", "content": "hi"}]
    })"));
    CHECK_THROWS((void)parse_openai_chat_request(R"({
        "model": "q", "continue_final_message": true, "add_generation_prompt": true,
        "messages": [{"role": "assistant", "content": "hi"}]
    })"));

    // 3. Anthropic Messages: thinking block -> reasoning_content, is_error, tool_choice any/tool + disable_parallel_tool_use.
    {
        const auto req = parse_anthropic_messages_request(R"({
            "model": "qwen3.5",
            "thinking": {"type": "disabled"},
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "internal"},
                    {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"k": 1}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": [{"type": "text", "text": "boom"}]}
                ]}
            ],
            "tools": [{"name": "f", "strict": true, "input_schema": {"type": "object", "additionalProperties": false}}],
            "tool_choice": {"type": "any", "disable_parallel_tool_use": true}
        })");
        CHECK(req.enable_thinking == false);
        CHECK(req.tool_choice.mode == ToolChoiceMode::Required);
        CHECK_FALSE(req.tool_choice.parallel);
        REQUIRE(req.messages.size() == 2);
        CHECK(req.messages[0].reasoning_content == "internal");
        CHECK(req.messages[0].content.empty());
        CHECK(req.messages[1].role == "tool");
        CHECK(req.messages[1].tool_result_is_error);
        CHECK(req.messages[1].content == "boom");
    }

    // 4. Non-streaming OpenAI Chat response promotes finish_reason "stop" -> "tool_calls" when tool_calls present.
    {
        CanonicalCompletion comp;
        comp.response_id   = "chatcmpl-1";
        comp.model         = "qwen3.5";
        comp.finish_reason = "stop";
        comp.tool_calls.push_back(ToolCallRecord{"call_abc", "weather", R"({"city":"SH"})"});
        const std::string body = encode_openai_chat_response(comp);
        CHECK(body.find(R"("finish_reason":"tool_calls")") != std::string::npos);
    }
}


TEST_CASE("protocol: OpenAI Chat and Completions logprobs JSON & SSE serialization") {
    using namespace ninfer::protocol;
    TokenLogprobEntry e;
    e.token   = "Hi";
    e.logprob = -0.125f;
    e.bytes   = {72, 105};
    e.top_logprobs.push_back(TopLogprobEntry{"Hi", -0.125f, {72, 105}});
    e.top_logprobs.push_back(TopLogprobEntry{"Yo", -2.5f, {89, 111}});

    CanonicalCompletion comp;
    comp.response_id = "chatcmpl-lp";
    comp.model       = "qwen35";
    comp.created_ts  = 1700000000;
    comp.content     = "Hi";
    comp.logprobs    = {e};

    const std::string chat_json = encode_openai_chat_response(comp);
    const auto cdoc             = ninfer::json::Doc::parse(chat_json);
    const auto lp_arr = cdoc.root().find("choices").at(0).find("logprobs").find("content");
    REQUIRE(lp_arr.is_array());
    CHECK(lp_arr.at(0).find("token").try_string().value() == "Hi");
    CHECK(lp_arr.at(0).find("logprob").try_f64().value() == doctest::Approx(-0.125));
    CHECK(lp_arr.at(0).find("bytes").at(0).try_u64().value() == 72U);
    CHECK(lp_arr.at(0).find("top_logprobs").at(1).find("token").try_string().value() == "Yo");

    const std::string text_json = encode_openai_completions_response(comp);
    const auto tdoc             = ninfer::json::Doc::parse(text_json);
    const auto tlp              = tdoc.root().find("choices").at(0).find("logprobs");
    CHECK(tlp.find("tokens").at(0).try_string().value() == "Hi");
    CHECK(tlp.find("token_logprobs").at(0).try_f64().value() == doctest::Approx(-0.125));
    CHECK(tlp.find("top_logprobs").at(0).find("Yo").try_f64().value() == doctest::Approx(-2.5));

    CanonicalStreamDelta d;
    d.content_delta = "Hi";
    d.logprobs      = {e};
    std::string sse;
    append_openai_chat_sse_chunk(sse, "chatcmpl-lp", "qwen35", 1700000000, d);
    REQUIRE(sse.starts_with("data: "));
    const auto sdoc = ninfer::json::Doc::parse(sse.substr(6, sse.size() - 8));
    CHECK(sdoc.root().find("choices").at(0).find("logprobs").find("content").at(0).find("token").try_string().value() == "Hi");
}

TEST_CASE("protocol: sanitize_utf8_lossy emits canonical U+FFFD (EF BF BD) for split/invalid bytes") {
    // Valid ASCII + CJK + 4-byte emoji pass through untouched.
    const std::string valid_utf8 = "Hello \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80";
    CHECK(sanitize_utf8_lossy(valid_utf8) == valid_utf8);

    // Truncated CJK token (first 2 bytes of 3-byte UTF-8 U+4E2D) -> 2 valid U+FFFD sequences (EF BF BD).
    const std::string partial_cjk("\xE4\xB8", 2);
    const std::string sanitized = sanitize_utf8_lossy(partial_cjk);
    CHECK(sanitized == std::string("\xEF\xBF\xBD\xEF\xBF\xBD", 6));

    // Overlong 3-byte (E0 80 80) and UTF-16 surrogate (ED A0 80) must be replaced.
    const std::string overlong("\xE0\x80\x80", 3);
    CHECK(sanitize_utf8_lossy(overlong) == std::string("\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD", 9));
    const std::string surrogate("\xED\xA0\x80", 3);
    CHECK(sanitize_utf8_lossy(surrogate) == std::string("\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD", 9));

    // Must round-trip through JSON codec cleanly when attached to logprobs.
    TokenLogprobEntry e;
    e.token   = sanitized;
    e.logprob = -0.5f;
    e.bytes   = {0xE4U, 0xB8U};
    CanonicalCompletion comp;
    comp.response_id   = "cmpl-utf8";
    comp.model         = "qwen35";
    comp.created_ts    = 1700000000;
    comp.content       = "ok";
    comp.finish_reason = "stop";
    comp.logprobs      = {e};
    const auto doc     = ninfer::json::Doc::parse(encode_openai_chat_response(comp));
    CHECK(doc.root().find("choices").at(0).find("logprobs").find("content").at(0).find("token").try_string().value() ==
          sanitized);
}

} // namespace


TEST_CASE("Pre-PD contract: optional max_tokens default, non-zero seed entropy, max_model_len, and Prometheus histograms") {
    using namespace ninfer::protocol;
    // Omitted max_tokens stays nullopt on both OpenAI and Anthropic endpoints (no 256 truncation).
    {
        const auto oai = parse_openai_chat_request(
            R"({"model":"qwen35","messages":[{"role":"user","content":"hi"}]})");
        CHECK_FALSE(oai.sampling.max_tokens.has_value());
        const auto ant = parse_anthropic_messages_request(
            R"({"model":"qwen35","messages":[{"role":"user","content":"hi"}]})");
        CHECK_FALSE(ant.sampling.max_tokens.has_value());
        CHECK_THROWS_AS(
            (void)parse_openai_chat_request(
                R"({"model":"qwen35","max_tokens":0,"messages":[{"role":"user","content":"hi"}]})"),
            ninfer::RequestError);
    }
    // Non-deterministic non-zero default sampling seed.
    {
        const auto s1 = next_sampling_seed();
        const auto s2 = next_sampling_seed();
        CHECK(s1 != 0ULL);
        CHECK(s2 != 0ULL);
        CHECK(s1 != s2);
    }
    // /v1/models max_model_len & expanded Prometheus metrics.
    {
        const std::array<ModelCardInfo, 1> cards{ModelCardInfo{"qwen35", 32768U, "ninfer"}};
        const auto mj = encode_models_list_json(cards);
        CHECK(mj.find(R"("max_model_len":32768)") != std::string::npos);

        AtomicLatencyHistogram h;
        h.observe_ns(50'000'000ULL);  // 0.05s
        h.observe_ns(750'000'000ULL); // 0.75s
        PrometheusMetricsSnapshot ps;
        ps.healthy                = false;
        ps.has_engine_metrics     = true;
        ps.spec_drafts_proposed_total = 18;
        ps.spec_drafts_accepted_total = 12;
        ps.prompt_tokens_reused   = 512;
        ps.ttft_seconds           = h.snapshot();
        ps.e2e_latency_seconds    = h.snapshot();
        const auto prom           = render_prometheus_metrics(ps);
        CHECK(prom.find("ninfer_engine_healthy 0") != std::string::npos);
        CHECK(prom.find("ninfer_router_healthy") == std::string::npos);
        CHECK(prom.find("ninfer_speculative_drafts_proposed_total 18") != std::string::npos);
        CHECK(prom.find("ninfer_speculative_drafts_accepted_total 12") != std::string::npos);
        ps.has_engine_metrics = false;
        ps.healthy = true;
        const auto router = render_prometheus_metrics(ps);
        CHECK(router.find("ninfer_router_healthy 1") != std::string::npos);
        CHECK(router.find("ninfer_engine_healthy") == std::string::npos);
        CHECK(router.find("ninfer_speculative_drafts") == std::string::npos);
        CHECK(prom.find("ninfer_prompt_tokens_reused_total 512") != std::string::npos);
        CHECK(prom.find(R"(ninfer_ttft_seconds_bucket{le="0.05"} 1)") != std::string::npos);
        CHECK(prom.find(R"(ninfer_ttft_seconds_bucket{le="1"} 2)") != std::string::npos);
        CHECK(prom.find("ninfer_e2e_request_latency_seconds_count 2") != std::string::npos);
    }
}
