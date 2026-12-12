#include "ninfer/engine/engine.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/frontend/grammar.h"
#include "ninfer/protocol/codec.h"
#include "ninfer/text/grammar.h"

#include <doctest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::frontend;
using namespace ninfer::protocol;

// Byte-level vocabulary (0..255 = single ASCII bytes, 256 = EOS) for deterministic XGrammar tests.
text::GrammarCompiler make_byte_compiler() {
    std::vector<std::string> vocab(257);
    for (int i = 0; i < 256; ++i) vocab[static_cast<std::size_t>(i)] = std::string(1, static_cast<char>(i));
    vocab[256] = ""; // EOS special
    return text::GrammarCompiler(std::move(vocab), {256}, std::size_t{16} << 20, 1U);
}

bool accepts_sequence(text::GrammarSession& sess, std::string_view bytes, bool check_eos = true) {
    std::vector<std::uint32_t> mask(sess.mask_words(), 0U);
    auto allowed = [&](TokenId tok) -> bool {
        (void)sess.masks({}, mask);
        const std::size_t idx = static_cast<std::size_t>(tok);
        return (mask[idx / 32U] & (1U << (idx % 32U))) != 0U;
    };
    for (unsigned char c : bytes) {
        const TokenId t = static_cast<TokenId>(c);
        if (!allowed(t)) return false;
        sess.accept(t);
        sess.confirm();
    }
    return !check_eos || allowed(256);
}

TEST_CASE("T-01: Qwen XGrammar tool constraints (none/required/specific/strict/parallel/duplicate/union)") {
    auto compiler = make_byte_compiler();
    TextFrontendConfig cfg;
    cfg.model_id = "qwen3.5";
    auto fe      = make_qwen_text_frontend(cfg);

    // 1. tool_choice="auto" with non-strict tools -> nullptr (zero grammar overhead!).
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
        })");
        const auto pp = fe->prepare_prompt(req);
        auto sess     = compile_frontend_grammar(compiler, pp);
        CHECK(sess == nullptr);
    }

    // 2. tool_choice="none" with declared tools -> grammar blocks <tool_call> while allowing text!
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false, "tool_choice": "none",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
        })");
        const auto pp = fe->prepare_prompt(req);
        auto s1       = compile_frontend_grammar(compiler, pp);
        REQUIRE(s1 != nullptr);
        CHECK(accepts_sequence(*s1, "Hello plain text"));

        auto s2 = compile_frontend_grammar(compiler, pp);
        REQUIRE(s2 != nullptr);
        CHECK_FALSE(accepts_sequence(*s2, "<tool_call>", /*check_eos=*/false));
    }

    // 3. tool_choice="required" + parallel_tool_calls=false + ToolNameStateConstraint duplicate rejection!
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false, "tool_choice": "required", "parallel_tool_calls": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}
            }}]
        })");
        const auto pp = fe->prepare_prompt(req);

        // Plain text rejected under required.
        auto s_plain = compile_frontend_grammar(compiler, pp);
        REQUIRE(s_plain != nullptr);
        CHECK_FALSE(accepts_sequence(*s_plain, "Hello", /*check_eos=*/false));

        // Valid single XML call accepted.
        const std::string valid_call =
            "<tool_call>\n<function=weather>\n"
            "<parameter=city>\nShanghai\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "</function>\n</tool_call>";
        auto s_ok = compile_frontend_grammar(compiler, pp);
        CHECK(accepts_sequence(*s_ok, valid_call));

        // Second parallel call rejected under parallel_tool_calls=false.
        auto s_par = compile_frontend_grammar(compiler, pp);
        CHECK_FALSE(accepts_sequence(*s_par, valid_call + "\n" + valid_call, /*check_eos=*/false));

        // Duplicate parameter name rejected by ToolNameStateConstraint bitmask!
        const std::string dup_call =
            "<tool_call>\n<function=weather>\n"
            "<parameter=city>\nSH\n</parameter>\n"
            "<parameter=city>\nBJ\n</parameter>\n"
            "</function>\n</tool_call>";
        auto s_dup = compile_frontend_grammar(compiler, pp);
        CHECK_FALSE(accepts_sequence(*s_dup, dup_call, /*check_eos=*/false));

        // Transactional discard() restores duplicate-name state cleanly (speculative rollback!).
        auto s_spec = compile_frontend_grammar(compiler, pp);
        const std::string prefix =
            "<tool_call>\n<function=weather>\n<parameter=city>\nSH\n</parameter>\n";
        CHECK(accepts_sequence(*s_spec, prefix, /*check_eos=*/false));
        for (unsigned char c : std::string_view("<parameter=days>\n2\n</parameter>\n")) {
            s_spec->accept(static_cast<TokenId>(c));
        }
        s_spec->discard(); // Roll back speculative <parameter=days>
        // After discard, <parameter=days> must still be allowed!
        CHECK(accepts_sequence(*s_spec, "<parameter=days>\n5\n</parameter>\n</function>\n</tool_call>"));
    }

    // 4. strict: true enforces required fields & JSON types via kQwenXML; invalid strict schema throws 400!
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false, "tool_choice": "required",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "add", "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                    "additionalProperties": false
                }
            }}]
        })");
        const auto pp = fe->prepare_prompt(req);
        auto s_good   = compile_frontend_grammar(compiler, pp);
        CHECK(accepts_sequence(*s_good,
                               "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n"
                               "<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>"));

        auto s_missing = compile_frontend_grammar(compiler, pp);
        CHECK_FALSE(accepts_sequence(
            *s_missing,
            "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"));

        auto s_badtype = compile_frontend_grammar(compiler, pp);
        CHECK_FALSE(accepts_sequence(
            *s_badtype,
            "<tool_call>\n<function=add>\n<parameter=a>\nhello\n</parameter>\n",
            /*check_eos=*/false));
    }

    // Missing additionalProperties=false on strict tool fails cleanly at prepare_prompt.
    {
        const auto bad_strict = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "bad", "strict": true,
                "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}
            }}]
        })");
        CHECK_THROWS((void)fe->prepare_prompt(bad_strict));
    }

    // 5. tools + response_format(json_object): auto -> Union(json, tools); required -> tools only.
    {
        const auto req_union = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
        })");
        const auto pp_u = fe->prepare_prompt(req_union);
        auto su1        = compile_frontend_grammar(compiler, pp_u);
        REQUIRE(su1 != nullptr);
        CHECK(accepts_sequence(*su1, R"({"ok":true})"));
        auto su2 = compile_frontend_grammar(compiler, pp_u);
        CHECK(accepts_sequence(*su2, "<tool_call>\n<function=calc>\n</function>\n</tool_call>"));
    }

    // 6. G-04: Pre-compiled GrammarSession moved into engine::RequestSpec works with null
    //    GrammarCompiler inside EngineCore (proving zero duplicate compilation on RT thread!).
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false, "tool_choice": "required",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
        })");
        const auto pp = fe->prepare_prompt(req);
        auto sess     = compile_frontend_grammar(compiler, pp);
        REQUIRE(sess != nullptr);

        class DummyBackend final : public model::ExecutionBackend {
        public:
            void submit_envelope(const model::CollectiveEnvelope&) override {}
            std::vector<model::StepOutcome> poll_outcomes(std::uint64_t) override { return {}; }
        } backend;

        context::ContextSchema raw_cs;
        raw_cs.model_id     = "dummy";
        raw_cs.paged_tracks = {{"kv", context::TrackResidency::DeviceResident, 16, 0, 16, {}, 64}};
        engine::EngineConfig ecfg;
        ecfg.model_spec.vocab_size         = 257;
        ecfg.model_spec.max_context_tokens = 256;
        ecfg.model_spec.max_batch_size     = 4;
        ecfg.model_spec.eos_token_ids      = {256};
        ecfg.model_spec.context_schema     = context::compile_schema(raw_cs);
        // Deliberately pass nullptr GrammarCompiler to EngineCore!
        engine::EngineCore core(ecfg, backend, /*grammar_compiler=*/nullptr);

        engine::RequestSpec rspec;
        rspec.prompt_tokens   = {1, 2, 3};
        rspec.constraint      = OutputConstraint::json_object();
        rspec.grammar_session = std::move(sess);
        // Must succeed WITHOUT throwing "GrammarCompiler is null" because pre-compiled session is moved in!
        CHECK_NOTHROW((void)core.submit(std::move(rspec)));
    }
}

} // namespace
