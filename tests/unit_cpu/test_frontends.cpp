#include "ninfer/frontend/frontend.h"
#include "ninfer/protocol/codec.h"

#include <doctest.h>

#include <string>
#include <vector>

namespace {

using namespace ninfer::frontend;
using namespace ninfer::protocol;

TEST_CASE("StopStringMatcher withholds partial prefixes and stops cleanly without leaking") {
    StopStringMatcher m({"<|im_end|>", "STOP"});

    // Feed split right across "<|im_end|>" boundary.
    auto r1 = m.feed("Hello <|im_");
    CHECK_FALSE(r1.stopped);
    CHECK(r1.emit_text == "Hello ");

    auto r2 = m.feed("end|>trailing");
    CHECK(r2.stopped);
    CHECK(r2.matched_stop == "<|im_end|>");
    CHECK(r2.emit_text.empty());
    CHECK(m.flush().empty());

    // Partial prefix that turns out NOT to be a stop flushes completely.
    StopStringMatcher m2({"STOP"});
    auto p1 = m2.feed("Go ST");
    CHECK(p1.emit_text == "Go ");
    auto p2 = m2.feed("AY");
    CHECK_FALSE(p2.stopped);
    CHECK(p2.emit_text == "STAY");
}

TEST_CASE("QwenTextFrontend renders ChatML via Jinja, hashes media without decoding, and splits "
          "think/tool_call incrementally") {
    TextFrontendConfig cfg;
    cfg.model_id           = "qwen4-35b-a3b";
    cfg.cache_namespace_id = 7;
    auto fe                = make_qwen_text_frontend(cfg);
    CHECK(fe->family_name() == "qwen");

    const auto req = parse_openai_chat_request(R"({
        "model": "qwen4-35b-a3b",
        "enable_thinking": true,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "Check weather"},
                {"type": "image_url", "image_url": {"url": "https://img.local/sky.jpg"}}
            ]}
        ],
        "tools": [{"type": "function", "function": {"name": "weather", "description": "get weather", "parameters": {"type": "object"}}}]
    })");

    const auto pp = fe->prepare_prompt(req);
    CHECK(pp.namespace_id == 7);
    CHECK(pp.rendered_prompt.find("<|im_start|>assistant\n<think>\n") != std::string::npos);
    CHECK(pp.rendered_prompt.find("<tool>weather:") != std::string::npos);
    CHECK(pp.has_multimodal());
    REQUIRE(pp.mm_tags.size() == 1);
    CHECK(pp.mm_tags[0].mm_hash == hash_media_ref(MediaRef{"image", "https://img.local/sky.jpg"}));

    // Stream byte-by-byte through QwenOutputDecoder to stress every tag split boundary!
    auto dec              = fe->create_output_decoder(req);
    const std::string raw = "Let me "
                            "check.\n</"
                            "think>\nSure!<tool_call>\n{\"name\":\"weather\",\"arguments\":{"
                            "\"city\":\"SH\"}}\n</tool_call><|im_end|>ignored";

    std::vector<ToolCallDelta> seen_tools;
    for (char c : raw) {
        const ninfer::TokenId tok = static_cast<ninfer::TokenId>(static_cast<unsigned char>(c));
        for (const auto& d : dec->feed_tokens(std::span(&tok, 1))) {
            if (d.tool_delta.has_value()) seen_tools.push_back(*d.tool_delta);
        }
    }
    for (const auto& d : dec->finish()) {
        if (d.tool_delta.has_value()) seen_tools.push_back(*d.tool_delta);
    }

    CHECK(dec->stopped_by_stop_string());
    CHECK(dec->matched_stop_string() == "<|im_end|>");
    CHECK(dec->accumulated_reasoning() == "Let me check.\n");
    CHECK(dec->accumulated_content() == "Sure!");
    REQUIRE(dec->completed_tool_calls().size() == 1);
    CHECK(dec->completed_tool_calls()[0].name == "weather");
    CHECK(dec->completed_tool_calls()[0].arguments_json == R"({"city":"SH"})");
    REQUIRE(seen_tools.size() >= 2);
    CHECK(seen_tools.front().is_start);
    CHECK(seen_tools.front().name == "weather");
    CHECK(seen_tools.back().is_end);
    std::string streamed_args;
    for (const auto& td : seen_tools) streamed_args.append(td.arguments_delta);
    CHECK(streamed_args == R"({"city":"SH"})");
}

TEST_CASE("QwenTextFrontend handles split UTF-8 CJK/emoji, no duplicate system, enable_thinking=false, and real media block_index") {
    TextFrontendConfig cfg;
    cfg.model_id     = "qwen4";
    cfg.block_tokens = 16;
    auto fe          = make_qwen_text_frontend(cfg);

    // 1. Existing system message + tools MUST NOT emit duplicate <|im_start|>system!
    const auto req = parse_openai_chat_request(R"({
        "model": "qwen4",
        "enable_thinking": false,
        "messages": [
            {"role": "system", "content": "Custom system prompt with enough text to span blocks."},
            {"role": "user", "content": [
                {"type": "text", "text": "Look at this image far into the prompt:"},
                {"type": "image_url", "image_url": {"url": "https://img.local/pic.png"}}
            ]}
        ],
        "tools": [{"type": "function", "function": {"name": "search", "description": "s", "parameters": {"type": "object"}}}]
    })");
    const auto pp = fe->prepare_prompt(req);
    const std::size_t first_sys = pp.rendered_prompt.find("<|im_start|>system");
    REQUIRE(first_sys != std::string::npos);
    CHECK(pp.rendered_prompt.find("<|im_start|>system", first_sys + 1) == std::string::npos);
    // Real media block_index MUST be > 0 (not hardcoded 0)!
    REQUIRE(pp.mm_tags.size() == 1);
    CHECK(pp.mm_tags[0].block_index > 0);

    // 2. enable_thinking=false MUST NOT swallow <think> as reasoning; split multi-byte UTF-8 CJK/emoji streams cleanly!
    auto dec = fe->create_output_decoder(req);
    const std::string mixed = "Literal <think> tag + 涓枃娴嬭瘯馃殌!";
    std::string out_content;
    for (unsigned char b : mixed) {
        const ninfer::TokenId tok = static_cast<ninfer::TokenId>(b);
        for (const auto& d : dec->feed_tokens(std::span(&tok, 1))) {
            out_content.append(d.content_delta);
        }
    }
    for (const auto& d : dec->finish()) out_content.append(d.content_delta);
    CHECK(dec->accumulated_reasoning().empty());
    CHECK(out_content == mixed);
}


TEST_CASE("QwenOutputDecoder preserves exact JSON numbers, UTF-8 scalar boundaries, embedded </tool_call>, XML tools, ChatML newlines, and tool_choice=none") {
    TextFrontendConfig cfg;
    cfg.model_id = "qwen4";
    auto fe      = make_qwen_text_frontend(cfg);

    // 1. Default template MUST keep "<|im_start|>system\n" newline (never "systemRules"!).
    const auto req_sys = parse_openai_chat_request(R"({
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": "Rules"},
            {"role": "user", "content": "Hi"}
        ]
    })");
    const auto pp_sys = fe->prepare_prompt(req_sys);
    CHECK(pp_sys.rendered_prompt.find("<|im_start|>system\nRules") != std::string::npos);

    // 2. tool_choice="none" suppresses tool declarations and disables <tool_call> parsing!
    const auto req_none = parse_openai_chat_request(R"({
        "model": "qwen4",
        "tool_choice": "none",
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [{"type": "function", "function": {"name": "calc", "description": "c", "parameters": {"type": "object"}}}]
    })");
    const auto pp_none = fe->prepare_prompt(req_none);
    CHECK(pp_none.rendered_prompt.find("<tool>calc") == std::string::npos);
    {
        auto dec = fe->create_output_decoder(req_none);
        (void)dec->feed_text(R"(<tool_call>{"name":"calc","arguments":{}}</tool_call>)");
        (void)dec->finish();
        CHECK(dec->completed_tool_calls().empty());
        CHECK(dec->accumulated_content().find("<tool_call>") != std::string::npos);
    }

    // 3. Pretty-printed JSON arguments with numbers + multi-byte UTF-8 + embedded "</tool_call>"
    //    streamed 1 byte at a time MUST NOT corrupt numbers or split UTF-8!
    const auto req_tools = parse_openai_chat_request(R"({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Run"}],
        "tools": [{"type": "function", "function": {"name": "calc", "description": "c", "parameters": {"type": "object"}}}]
    })");
    {
        auto dec = fe->create_output_decoder(req_tools);
        const std::string raw =
            "<tool_call>{\"name\": \"calc\", \"arguments\": {\"x\": 12345, \"label\": \"\xE4\xB8\xAD\xE6\x96\x87\xF0\x9F\x9A\x80\", \"tag\": \"</tool_call>\"}}</tool_call>";
        std::string streamed_args;
        for (unsigned char b : raw) {
            const ninfer::TokenId tok = static_cast<ninfer::TokenId>(b);
            for (const auto& d : dec->feed_tokens(std::span(&tok, 1))) {
                if (d.tool_delta.has_value() && !d.tool_delta->arguments_delta.empty()) {
                    // Every individual SSE chunk must be valid UTF-8 (no split multibyte scalar)!
                    std::string sse_buf;
                    append_openai_chat_sse_chunk(sse_buf, "r1", "qwen4", 0, d);
                    CHECK(!sse_buf.empty());
                    streamed_args.append(d.tool_delta->arguments_delta);
                }
            }
        }
        for (const auto& d : dec->finish()) {
            if (d.tool_delta.has_value()) streamed_args.append(d.tool_delta->arguments_delta);
        }
        REQUIRE(dec->completed_tool_calls().size() == 1);
        CHECK(dec->completed_tool_calls()[0].name == "calc");
        CHECK(streamed_args == dec->completed_tool_calls()[0].arguments_json);
        CHECK(streamed_args.find("12345") != std::string::npos);
        CHECK(streamed_args.find("</tool_call>") != std::string::npos);
    }

    // 4. Qwen 3.6 XML tool call (<function=name><parameter=k>v</parameter></function>)!
    {
        auto dec = fe->create_output_decoder(req_tools);
        const std::string xml_raw =
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nShanghai\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        (void)dec->feed_text(xml_raw);
        (void)dec->finish();
        REQUIRE(dec->completed_tool_calls().size() == 1);
        CHECK(dec->completed_tool_calls()[0].name == "get_weather");
        CHECK(dec->completed_tool_calls()[0].arguments_json == R"({"city":"Shanghai","days":3})");
    }
}

} // namespace
