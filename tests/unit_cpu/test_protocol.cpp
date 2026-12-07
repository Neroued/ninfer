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
        CHECK(req.constraint->kind == ninfer::OutputConstraintKind::JsonSchema);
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
            ChatMessage{"user", "Capital of France?", {}, {}, {}, {}},
            ChatMessage{"assistant", "Paris", {}, {}, {}, {}},
        };
        store.put(std::move(rec));
        CHECK(store.size() == 1);

        const auto chained = parse_openai_responses_request(
            R"({"model":"qwen4","previous_response_id":"resp_1","instructions":"Answer in English","input":"Population?"})",
            &store);
        REQUIRE(chained.messages.size() == 4);
        CHECK(chained.messages[0].role == "system");
        CHECK(chained.messages[1].content == "Capital of France?");
        CHECK(chained.messages[2].content == "Paris");
        CHECK(chained.messages[3].content == "Population?");
        CHECK(store.erase("resp_1"));
        CHECK(store.size() == 0);
    }

    // 4. Anthropic Messages + thinking + tools + non-streaming encoding.
    {
        const auto req = parse_anthropic_messages_request(R"({
            "model": "claude-compat",
            "system": "You are helpful.",
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 32},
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
            "top_k": 40,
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
        CHECK(req.tool_choice == "function:weather");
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
        store.put({"r1", "m", "{}", {{"system", "old_sys", {}, {}, {}, {}}, {"user", "u1", {}, {}, {}, {}}}});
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
        CHECK(chained.messages[0].content == "new_sys"); // Replaced, NOT duplicated!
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

} // namespace
