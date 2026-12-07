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
    REQUIRE(seen_tools.size() == 1);
}

} // namespace
