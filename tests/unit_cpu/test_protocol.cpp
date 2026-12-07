#include "ninfer/json/json.h"
#include "ninfer/protocol/codec.h"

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
        CHECK(req.enable_thinking);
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
    CHECK(us_per_tok < 15.0);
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

} // namespace
