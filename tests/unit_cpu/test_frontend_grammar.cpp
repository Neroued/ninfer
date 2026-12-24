#include "ninfer/engine/engine.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/frontend/grammar.h"
#include "ninfer/protocol/codec.h"
#include "ninfer/text/grammar.h"

#include <doctest.h>

#include <algorithm>
#include <barrier>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::frontend;
using namespace ninfer::protocol;

// Byte-level vocabulary (0..255 = single ASCII bytes, 256 = EOS) for deterministic XGrammar tests.
text::GrammarCompiler make_byte_compiler(std::uint32_t threads = 1) {
    std::vector<std::string> vocab(257);
    for (int i = 0; i < 256; ++i) vocab[static_cast<std::size_t>(i)] = std::string(1, static_cast<char>(i));
    vocab[256] = ""; // EOS special
    return text::GrammarCompiler(std::move(vocab), {256}, std::size_t{16} << 20, threads);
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
    auto grammar = FrontendGrammarRegistry::instance().create("qwen", compiler, {});
    TextFrontendConfig cfg;
    cfg.model_id = "qwen3.5";
    auto fe      = FrontendRegistry::instance().get("qwen").create(cfg);

    // Auto tool choice constrains structure by default. Only explicit auto opts out.
    {
        auto req           = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters":
                {"type":"object","properties":{"obj":{"type":"object"}}}}}]
        })");
        const auto pp = fe->prepare_prompt(req);
        const auto accepts = [&](const std::string& value) {
            auto sess = grammar->compile(pp);
            REQUIRE(sess);
            return accepts_sequence(*sess, value);
        };
        CHECK(accepts("ordinary text"));
        CHECK_FALSE(accepts("<tool_call>\n<function=missing>\n</function>\n</tool_call>"));
        const auto call = [](const std::string& value) {
            return "<tool_call>\n<function=calc>\n<parameter=obj>\n" + value +
                   "\n</parameter>\n</function>\n</tool_call>";
        };
        CHECK(accepts(call("{" + std::string(32, ' ') + "}")));
        CHECK_FALSE(accepts(call("{" + std::string(33, ' ') + "}")));
        CHECK(accepts(call("{\n    \"x\": \"" + std::string(80, ' ') + "\"\n}")));
        req.tool_constraints = ToolStrictLevel::Auto;
        CHECK_FALSE(grammar->compile(fe->prepare_prompt(req)));
        req.tool_choice.parallel = false;
        CHECK(grammar->compile(fe->prepare_prompt(req)));
        req.tool_choice.parallel = true;
        req.tool_choice.mode     = ToolChoiceMode::Required;
        CHECK(grammar->compile(fe->prepare_prompt(req)));
        req.tool_choice.mode = ToolChoiceMode::Auto;
        req.enable_thinking  = true;
        req.tool_constraints.reset();
        const auto thinking = fe->prepare_prompt(req);
        CHECK_FALSE(accepts_sequence(*grammar->compile(thinking), call("{}")));
        CHECK(accepts_sequence(*grammar->compile(thinking),
                               "plan\n</think>\n\n" + call("{}")));
    }

    // 2. tool_choice="none" with declared tools -> grammar blocks <tool_call> while allowing text!
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "q", "enable_thinking": false, "tool_choice": "none",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
        })");
        const auto pp = fe->prepare_prompt(req);
        auto s1       = grammar->compile(pp);
        REQUIRE(s1 != nullptr);
        CHECK(accepts_sequence(*s1, "Hello plain text"));

        auto s2 = grammar->compile(pp);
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
        auto s_plain = grammar->compile(pp);
        REQUIRE(s_plain != nullptr);
        CHECK_FALSE(accepts_sequence(*s_plain, "Hello", /*check_eos=*/false));

        // Valid single XML call accepted.
        const std::string valid_call =
            "<tool_call>\n<function=weather>\n"
            "<parameter=city>\nShanghai\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "</function>\n</tool_call>";
        auto s_ok = grammar->compile(pp);
        CHECK(accepts_sequence(*s_ok, valid_call));

        // Second parallel call rejected under parallel_tool_calls=false.
        auto s_par = grammar->compile(pp);
        CHECK_FALSE(accepts_sequence(*s_par, valid_call + "\n" + valid_call, /*check_eos=*/false));

        // Duplicate parameter name rejected by ToolNameStateConstraint bitmask!
        const std::string dup_call =
            "<tool_call>\n<function=weather>\n"
            "<parameter=city>\nSH\n</parameter>\n"
            "<parameter=city>\nBJ\n</parameter>\n"
            "</function>\n</tool_call>";
        auto s_dup = grammar->compile(pp);
        CHECK_FALSE(accepts_sequence(*s_dup, dup_call, /*check_eos=*/false));

        // Transactional discard() restores duplicate-name state cleanly (speculative rollback!).
        auto s_spec = grammar->compile(pp);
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
        auto s_good   = grammar->compile(pp);
        CHECK(accepts_sequence(*s_good,
                               "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n"
                               "<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>"));

        auto s_missing = grammar->compile(pp);
        CHECK_FALSE(accepts_sequence(
            *s_missing,
            "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"));

        auto s_badtype = grammar->compile(pp);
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
        auto su1        = grammar->compile(pp_u);
        REQUIRE(su1 != nullptr);
        CHECK(accepts_sequence(*su1, R"({"ok":true})"));
        auto su2 = grammar->compile(pp_u);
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
        auto sess     = grammar->compile(pp);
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
        rspec.constraint      = text::OutputConstraint::json_object();
        rspec.grammar_session = std::move(sess);
        // Must succeed WITHOUT throwing "GrammarCompiler is null" because pre-compiled session is moved in!
        CHECK_NOTHROW((void)core.submit(std::move(rspec)));
    }
}

TEST_CASE("Strict tool schema composition shares one ordered object with the decoder") {
    auto compiler       = make_byte_compiler();
    auto grammar = FrontendGrammarRegistry::instance().create("qwen", compiler, {});
    const auto frontend = FrontendRegistry::instance().get("qwen").create({});

    struct Example {
        std::string schema;
        std::string parameters;
        std::string expected;
    };

    for (
        const auto& example :
        {Example{
             R"({"type":"object","additionalProperties":false,"properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a","b"],"allOf":[{"properties":{"b":{"type":"string"}}},true]})",
             "<parameter=b>\nabc\n</parameter>\n<parameter=a>\n42\n</parameter>\n",
             R"({"b":"abc","a":42})"},
         Example{
             R"({"allOf":[{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":false},{"required":["x"]}]})",
             "<parameter=x>\nnull\n</parameter>\n", R"({"x":"null"})"},
         Example{
             R"({"$defs":{"object":{"type":"object","properties":{"x":{"$ref":"#/$defs/n"}},"additionalProperties":false},"n":{"type":"integer"}},"allOf":[{"$ref":"#/$defs/object"},{"required":["x"]}]})",
             "<parameter=x>\n42\n</parameter>\n", R"({"x":42})"}}) {
        CAPTURE(example.schema);
        auto req = parse_openai_chat_request(
            R"({"messages":[{"role":"user","content":"run"}],"enable_thinking":false,"tool_choice":"required","tools":[{"type":"function","function":{"name":"run","strict":true,"parameters":)" +
            example.schema + "}}]}");
        const auto prepared = frontend->prepare_prompt(req);
        const std::string call =
            "<tool_call>\n<function=run>\n" + example.parameters + "</function>\n</tool_call>";
        REQUIRE(accepts_sequence(*grammar->compile(prepared), call));
        CHECK_FALSE(accepts_sequence(*grammar->compile(prepared),
                                     "<tool_call>\n<function=run>\n</function>\n</tool_call>"));
        auto decoder = frontend->create_output_decoder(req, &prepared);
        (void)decoder->feed_text(call);
        (void)decoder->finish_for_response(false);
        REQUIRE(decoder->completed_tool_calls().size() == 1);
        CHECK(decoder->completed_tool_calls()[0].arguments_json == example.expected);
    }
}

TEST_CASE("Qwen4 grammar exposes framing IDs and separates parallel call dialects in one cache") {
    auto asset = json::MutDoc::parse(R"({
        "model":{"type":"BPE","vocab":{},"merges":[["a","b"]]},
        "added_tokens":[],"decoder":{"type":"ByteLevel"},
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated"},
            {"type":"Split","pattern":{"Regex":"\\S+"},"behavior":"Isolated"},
            {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]}
    })");
    auto vocab = asset.ptr("/model/vocab");
    // The complete ByteLevel alphabet, in vocabulary ID order.
    for (int cp = 33; cp <= 323; ++cp) {
        if ((cp > 126 && cp < 161) || cp == 173) continue;
        std::string symbol;
        if (cp < 128) {
            symbol.push_back(static_cast<char>(cp));
        } else {
            symbol.push_back(static_cast<char>(0xc0 | (cp >> 6)));
            symbol.push_back(static_cast<char>(0x80 | (cp & 63)));
        }
        asset.obj_put(vocab, symbol, asset.u64(vocab.size()));
    }
    REQUIRE(vocab.size() == 256);
    auto added = asset.root().at("added_tokens");
    for (const auto marker :
         {"<|im_end|>", "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}) {
        auto token = asset.obj();
        asset.obj_put(token, "id", asset.u64(256 + added.size()));
        asset.obj_put(token, "content", asset.str(marker));
        asset.obj_put(token, "special", asset.boolean(true));
        for (const auto flag : {"single_word", "lstrip", "rstrip", "normalized"})
            asset.obj_put(token, flag, asset.boolean(false));
        asset.arr_push(added, token);
    }
    asset.obj_put(vocab, "ab", asset.u64(262));
    const auto tokenizer_json = asset.dump();
    TextFrontendConfig cfg;
    cfg.tokenizer_config_json = R"({"tokenizer_class":"Qwen4Tokenizer"})";
    text::TokenizerResources resources{tokenizer_json, cfg.tokenizer_config_json};
    cfg.tokenizer = std::make_shared<text::Tokenizer>(resources);
    CHECK_THROWS_AS((void)FrontendRegistry::instance().get("qwen").create(cfg), std::invalid_argument);
    resources.visible_added_tokens = FrontendRegistry::instance().get("qwen").visible_added_tokens(cfg.tokenizer_config_json);
    cfg.tokenizer                  = std::make_shared<text::Tokenizer>(resources);
    auto frontend                  = FrontendRegistry::instance().get("qwen").create(cfg);
    std::vector<std::string> pieces;
    for (std::size_t i = 0; i < cfg.tokenizer->vocab_size(); ++i)
        pieces.emplace_back(cfg.tokenizer->decode_token_bytes(static_cast<TokenId>(i), true));
    text::GrammarCompiler compiler(std::move(pieces), {256}, std::size_t{16} << 20, 1U);
    auto grammar = FrontendGrammarRegistry::instance().create("qwen", compiler, cfg.tokenizer_config_json);
    auto qwen3_grammar = FrontendGrammarRegistry::instance().create("qwen", compiler, {});
    auto generic_grammar = FrontendGrammarRegistry::instance().create("generic", compiler, {});
    CHECK_THROWS_AS((void)FrontendGrammarRegistry::instance().create("unknown", compiler, {}),
                    std::invalid_argument);
    auto req = parse_openai_chat_request(R"({
        "model":"q","messages":[{"role":"user","content":[
            {"type":"text","text":"a"},
            {"type":"text","text":"b<tool_call></think>"}]}],
        "tool_choice":"required","parallel_tool_calls":true,
        "tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}]
    })");
    // Raw HTTP JSON preserves adjacent text parts so two data segments cannot merge into "ab" (262).
    REQUIRE(req.messages.front().parts.size() == 2);
    const auto thinking = frontend->prepare_prompt(req);
    REQUIRE(cfg.tokenizer->encode("ab") == std::vector<TokenId>{262});
    CHECK(std::ranges::count(thinking.token_ids, 262) == 0);
    const auto close = cfg.tokenizer->encode("</think>");
    REQUIRE(close.size() == 1);
    CHECK(std::ranges::count(thinking.token_ids, close.front()) == 0);
    const std::string call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    const auto accepts     = [&](text::GrammarSession& session, const std::string& output) {
        auto ids = cfg.tokenizer->encode(output);
        ids.push_back(256);
        std::vector<std::uint32_t> mask(session.mask_words());
        for (auto id : ids) {
            if (session.masks({}, mask) != 0) return false;
            const auto index = static_cast<std::size_t>(id);
            if ((mask[index / 32] & (1U << (index % 32))) == 0) return false;
            session.accept(id);
            session.confirm();
        }
        return true;
    };
    // Use the model's visible added token as the only forced transition into the tool grammar.
    req.thinking_budget = 1;
    const auto budgeted = frontend->prepare_prompt(req);
    REQUIRE(budgeted.thinking_budget == 1);
    CHECK(budgeted.reasoning_close_tokens == close);
    auto constrained = grammar->compile_async(budgeted);
    REQUIRE(constrained);
    constrained->attach_thinking_budget(*budgeted.thinking_budget, budgeted.reasoning_close,
                                        budgeted.reasoning_close_tokens);
    const auto draft = cfg.tokenizer->encode("abx");
    REQUIRE(draft.size() == 2);
    std::vector<std::uint32_t> lookahead(3 * constrained->mask_words());
    const auto result = constrained->fill_masks_ex(draft, lookahead);
    CHECK(result.valid_drafts == 1);
    CHECK_FALSE(result.state_violated);
    CHECK(accepts(*constrained, "ab</think>" + call));
    req.thinking_budget.reset();

    {
        const auto limited = frontend->prepare_prompt(req, {.max_prompt_tokens = 5});
        CHECK(limited.truncated_prompt_budget);
        CHECK(limited.token_ids ==
              std::vector<TokenId>(thinking.token_ids.begin(), thinking.token_ids.begin() + 5));
        CHECK(limited.semantic_boundaries.empty());
    }
    const auto generic = FrontendRegistry::instance().get("generic").create(cfg);
    const auto raw     = parse_openai_completions_request(R"({"prompt":"ab</think>xyz"})");
    for (const auto* fe : {frontend.get(), generic.get()}) {
        const auto limited = fe->prepare_prompt(raw, {.max_prompt_tokens = 2});
        CHECK(limited.truncated_prompt_budget);
        CHECK(limited.token_ids == std::vector<TokenId>{262, close.front()});
        CHECK(fe->prepare_prompt(raw).token_ids.size() == 5);
    }

    auto started = grammar->compile(thinking);
    REQUIRE(started != nullptr);
    CHECK(accepts(*started, "Plan</think>" + call + call));
    auto decoder = frontend->create_output_decoder(req, &thinking);
    (void)decoder->feed_tokens(cfg.tokenizer->encode("Plan</think>" + call + call));
    (void)decoder->finish();
    CHECK(decoder->accumulated_reasoning() == "Plan");
    CHECK(decoder->completed_tool_calls().size() == 2);

    // Both have exactly the same tools and an empty reasoning prefix.
    req.enable_thinking = false;
    const auto qwen3   = FrontendRegistry::instance().get("qwen").create({})->prepare_prompt(req);
    const auto qwen4    = frontend->prepare_prompt(req);
    for (const auto* prompt : {&qwen3, &qwen4}) {
        const auto& dialect = prompt == &qwen4 ? grammar : qwen3_grammar;
        auto tight = dialect->compile(*prompt);
        REQUIRE(tight != nullptr);
        CHECK(tight->observation().cache == text::ConstraintCacheAccess::Built);
        CHECK(accepts(*tight, call + call) == (prompt == &qwen4));
        auto spaced = dialect->compile(*prompt);
        REQUIRE(spaced != nullptr);
        CHECK(spaced->observation().cache == text::ConstraintCacheAccess::Hit);
        CHECK(accepts(*spaced, call + "\n" + call));
    }

    // P1 #4: tool_choice="none" with declared tools still allows non-JSON guided_choice!
    auto choice_req = parse_openai_chat_request(R"({
        "model":"q","enable_thinking":false,
        "messages":[{"role":"user","content":"pick"}],
        "tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}],
        "tool_choice":"none",
        "guided_choice":["yes","no"]
    })");
    const auto choice_pp = frontend->prepare_prompt(choice_req);
    CHECK_THROWS_AS((void)generic_grammar->compile(choice_pp), RequestError);
    auto generic_body = choice_pp;
    generic_body.tool_contract.reset();
    CHECK(accepts(*generic_grammar->compile(generic_body), "yes"));
    auto choice_gram     = grammar->compile(choice_pp);
    REQUIRE(choice_gram != nullptr);
    CHECK(accepts(*choice_gram, "yes"));
    CHECK_FALSE(accepts(*choice_gram, "maybe"));
}

TEST_CASE("Eight simultaneous cold GLM tool schemas produce independent cached matchers") {
    auto compiler = make_byte_compiler(8);
    auto grammar = FrontendGrammarRegistry::instance().create("glm", compiler, {});
    TextFrontendConfig config;
    config.model_id = "glm";
    config.chat_template_source = "<|assistant|><think></think>";
    auto frontend = FrontendRegistry::instance().get("glm").create(config);
    std::vector<PreparedPrompt> prompts;
    for (int i = 0; i < 8; ++i) {
        auto request = parse_openai_chat_request(R"({
            "model":"glm","enable_thinking":false,"tool_choice":"required",
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"calc","strict":true,
                "parameters":{"type":"object","required":["x"],"additionalProperties":false,
                              "properties":{"x":{"type":"integer","const":)" +
            std::to_string(i) + R"(}}}}}]})");
        prompts.push_back(frontend->prepare_prompt(request));
    }

    std::barrier start(8);
    std::vector<std::future<std::unique_ptr<text::GrammarSession>>> tasks;
    for (const auto& prompt : prompts) {
        tasks.push_back(std::async(std::launch::async, [&grammar, &prompt, &start] {
            start.arrive_and_wait();
            return grammar->compile_async(prompt);
        }));
    }
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        CAPTURE(i);
        auto session = tasks[i].get();
        REQUIRE(session);
        session->wait_ready();
        CHECK(session->observation().cache == text::ConstraintCacheAccess::Built);
        const auto call = [](std::size_t value) {
            return "<tool_call>calc<arg_key>x</arg_key><arg_value>" + std::to_string(value) +
                   "</arg_value></tool_call>";
        };
        CHECK(accepts_sequence(*session, call(i)));
        auto cached = grammar->compile_async(prompts[i]);
        REQUIRE(cached->is_ready());
        CHECK(cached->observation().cache == text::ConstraintCacheAccess::Hit);
        CHECK_FALSE(accepts_sequence(*cached, call((i + 1) % prompts.size())));
    }
}

TEST_CASE("T-04: GLM XGrammar tool constraints (kGlmXML, StringDispatch, GlmToolNameConstraint, "
          "embedded </arg_value>, non-thinking empty close, thinking_budget, and combined JSON)") {
    // Byte vocab 0..255 + EOS(256) + multi-key duplicate super-token(257).
    std::vector<std::string> vocab(258);
    for (int i = 0; i < 256; ++i) vocab[static_cast<std::size_t>(i)] = std::string(1, static_cast<char>(i));
    vocab[256] = "";
    vocab[257] = "<tool_call>calc<arg_key>x</arg_key><arg_value>a</arg_value><arg_key>x</arg_key>";
    text::GrammarCompiler compiler(std::move(vocab), {256}, std::size_t{16} << 20, 1U);

    auto grammar = FrontendGrammarRegistry::instance().create("glm", compiler, {});
    TextFrontendConfig cfg;
    cfg.model_id = "glm-5.3-flash";
    // Custom template supporting enable_thinking=false so both thinking & non-thinking paths run.
    cfg.chat_template_source =
        "[gMASK]<sop>"
        "{%- for m in messages -%}<|{{ m.role }}|>{{ m.content }}{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|assistant|>"
        "{%- if enable_thinking is defined and enable_thinking is false -%}<think></think>"
        "{%- else -%}<think>{%- endif -%}{%- endif -%}";
    auto fe = FrontendRegistry::instance().get("glm").create(cfg);

    auto make_call = [](const std::string& fn, const std::string& k, const std::string& v) {
        return "<tool_call>" + fn + "<arg_key>" + k + "</arg_key><arg_value>" + v +
               "</arg_value></tool_call>";
    };

    // 1. Basic mode: open GLM parameter names (empty, <other>, UTF-8, quotes), JSON whitespace cap,
    //    known JSON param cannot escape to raw string, parallel=false, none, required, combined JSON.
    {
        auto req = parse_openai_chat_request(R"({
            "model": "glm", "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "calc",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "string"},
                        "n": {"type": "integer", "minimum": 10},
                        "obj": {"type": "object"},
                        "键": {"type": "integer"}
                    }
                }
            }}]
        })");
        const auto pp      = fe->prepare_prompt(req);
        CHECK_FALSE(pp.starts_in_reasoning);
        CHECK(pp.reasoning_close.empty());
        const auto accepts = [&](const std::string& s) {
            auto sess = grammar->compile(pp);
            REQUIRE(sess != nullptr);
            return accepts_sequence(*sess, s);
        };
        CHECK(accepts("ordinary text"));
        CHECK(accepts(make_call("calc", "x", "007")));
        CHECK(accepts(make_call("calc", "n", "1"))); // basic does not enforce strict minimum
        CHECK_FALSE(accepts(make_call("calc", "n", "bad"))); // known JSON param enforced
        CHECK(accepts(make_call("calc", "键", "42")));
        CHECK_FALSE(accepts(make_call("calc", "键", "raw")));
        // Open parameter names including empty, XML-like, quotes, UTF-8!
        for (const auto* k : {"", "<other>", "a\"&键", "键名", "a</arg_"}) {
            CAPTURE(k);
            CHECK(accepts(make_call("calc", k, "raw")));
        }
        // Adjacent multi-call allowed when parallel=true.
        CHECK(accepts(make_call("calc", "x", "a") + make_call("calc", "x", "b")));
        // JSON whitespace cap (32 ok, 33 rejected).
        CHECK(accepts(make_call("calc", "obj", "{" + std::string(32, ' ') + "}")));
        CHECK_FALSE(accepts(make_call("calc", "obj", "{" + std::string(33, ' ') + "}")));
        // Unknown function rejected.
        CHECK_FALSE(accepts("<tool_call>missing</tool_call>"));
        // Duplicate parameter rejected by GlmToolNameConstraint.
        CHECK_FALSE(accepts(
            "<tool_call>calc<arg_key>x</arg_key><arg_value>a</arg_value>"
            "<arg_key>x</arg_key><arg_value>b</arg_value></tool_call>"));

        // Single super-token duplicate (token 257) masked out by GlmToolNameConstraint!
        {
            auto s = grammar->compile(pp);
            REQUIRE(s != nullptr);
            std::vector<std::uint32_t> mask(s->mask_words(), 0U);
            (void)s->masks({}, mask);
            CHECK((mask[257U / 32U] & (1U << (257U % 32U))) == 0U);
        }

        // JSON string containing embedded "</arg_value>" MUST NOT confuse GlmToolNameConstraint!
        CHECK(accepts(
            "<tool_call>calc<arg_key>obj</arg_key><arg_value>{\"tag\":\"</arg_value>\"}</arg_value>"
            "<arg_key>x</arg_key><arg_value>ok</arg_value></tool_call>"));
        CHECK_FALSE(accepts(
            "<tool_call>calc<arg_key>obj</arg_key><arg_value>{\"tag\":\"</arg_value>\"}</arg_value>"
            "<arg_key>obj</arg_key><arg_value>{}</arg_value></tool_call>"));

        // Transactional discard() restores duplicate-name state cleanly!
        {
            auto s = grammar->compile(pp);
            REQUIRE(s != nullptr);
            CHECK(accepts_sequence(*s, "<tool_call>calc<arg_key>x</arg_key><arg_value>a</arg_value>",
                                   /*check_eos=*/false));
            for (unsigned char c : std::string_view("<arg_key>n</arg_key><arg_value>1</arg_value>")) {
                s->accept(static_cast<TokenId>(c));
            }
            s->discard();
            CHECK(accepts_sequence(*s, "<arg_key>n</arg_key><arg_value>2</arg_value></tool_call>"));
        }

        // Explicit tool_constraints=auto opts out of grammar when auto+parallel.
        req.tool_constraints = ToolStrictLevel::Auto;
        CHECK_FALSE(grammar->compile(fe->prepare_prompt(req)));

        // parallel=false rejects second adjacent call.
        req.tool_constraints.reset();
        req.tool_choice.parallel = false;
        {
            auto s = grammar->compile(fe->prepare_prompt(req));
            REQUIRE(s != nullptr);
            CHECK_FALSE(accepts_sequence(
                *s, make_call("calc", "x", "a") + make_call("calc", "x", "b"), false));
        }

        // tool_choice="none" blocks <tool_call> and allows plain text or guided_choice.
        req.tool_choice.parallel = true;
        req.tool_choice.mode     = ToolChoiceMode::None;
        {
            const auto pp_none = fe->prepare_prompt(req);
            auto s1            = grammar->compile(pp_none);
            REQUIRE(s1 != nullptr);
            CHECK(accepts_sequence(*s1, "Hello plain text"));
            auto s2 = grammar->compile(pp_none);
            CHECK_FALSE(accepts_sequence(*s2, "<tool_call>", false));
        }
        req.constraint = text::OutputConstraint::choice({"yes", "no"});
        {
            auto sc = grammar->compile(fe->prepare_prompt(req));
            REQUIRE(sc != nullptr);
            CHECK(accepts_sequence(*sc, "yes"));
            auto sc2 = grammar->compile(fe->prepare_prompt(req));
            CHECK_FALSE(accepts_sequence(*sc2, "maybe", false));
        }

        // Combined json_object + auto tools -> Union(json, tools); required -> tools only.
        req.constraint       = text::OutputConstraint::json_object();
        req.tool_choice.mode = ToolChoiceMode::Auto;
        {
            const auto pp_u = fe->prepare_prompt(req);
            auto su1        = grammar->compile(pp_u);
            CHECK(accepts_sequence(*su1, R"({"ok":true})"));
            auto su2 = grammar->compile(pp_u);
            CHECK(accepts_sequence(*su2, make_call("calc", "x", "a")));
            auto su3 = grammar->compile(pp_u);
            CHECK_FALSE(accepts_sequence(*su3, "plain text", false));
        }
        req.tool_choice.mode = ToolChoiceMode::Required;
        {
            const auto pp_r = fe->prepare_prompt(req);
            auto sr1        = grammar->compile(pp_r);
            CHECK_FALSE(accepts_sequence(*sr1, R"({"ok":true})", false));
            auto sr2 = grammar->compile(pp_r);
            CHECK(accepts_sequence(*sr2, make_call("calc", "x", "a")));
        }
    }

    // 2. Strict mode (kGlmXML): required fields, verbatim string spacing, pattern/minLength,
    //    allOf/$ref root normalization, embedded </arg_value>, and rejecting mixed string unions.
    {
        const auto req = parse_openai_chat_request(R"({
            "model": "glm", "enable_thinking": false, "tool_choice": "required",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "add", "strict": true,
                "parameters": {
                    "$defs": {
                        "base": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "string", "const": " a "},
                                "b": {"type": "integer"}
                            },
                            "required": ["a", "b"],
                            "additionalProperties": false
                        }
                    },
                    "allOf": [{"$ref": "#/$defs/base"}]
                }
            }}]
        })");
        const auto pp = fe->prepare_prompt(req);
        auto s_ok     = grammar->compile(pp);
        CHECK(accepts_sequence(*s_ok,
                               "<tool_call>add<arg_key>a</arg_key><arg_value> a </arg_value>"
                               "<arg_key>b</arg_key><arg_value>7</arg_value></tool_call>"));
        auto s_bad_ws = grammar->compile(pp);
        CHECK_FALSE(accepts_sequence(*s_bad_ws,
                                     "<tool_call>add<arg_key>a</arg_key><arg_value>  a  </arg_value>",
                                     false));
        auto s_missing = grammar->compile(pp);
        CHECK_FALSE(accepts_sequence(
            *s_missing,
            "<tool_call>add<arg_key>a</arg_key><arg_value> a </arg_value></tool_call>"));
    }

    // Reject strict mixed string+null union, invalid tool name, and </arg_key> in param name.
    {
        const auto bad_union = parse_openai_chat_request(R"({
            "model": "glm", "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "f", "strict": true,
                "parameters": {"type": "object", "properties": {"x": {"type": ["string", "null"]}},
                               "additionalProperties": false}
            }}]
        })");
        CHECK_THROWS_AS((void)fe->prepare_prompt(bad_union), RequestError);

        const auto bad_fn = parse_openai_chat_request(R"({
            "model": "glm", "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "bad name", "parameters": {"type": "object"}
            }}]
        })");
        CHECK_THROWS_AS((void)fe->prepare_prompt(bad_fn), RequestError);

        const auto bad_param = parse_openai_chat_request(R"({
            "model": "glm", "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "f", "strict": true,
                "parameters": {"type": "object", "properties": {"a</arg_key>b": {"type": "string"}},
                               "additionalProperties": false}
            }}]
        })");
        CHECK_THROWS_AS((void)fe->prepare_prompt(bad_param), RequestError);
    }

    // 3. Thinking mode + thinking_budget forces tight </think> before GLM tool call.
    {
        auto req = parse_openai_chat_request(R"({
            "model": "glm", "enable_thinking": true, "tool_choice": "required",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "ping", "parameters": {"type": "object", "properties": {}}
            }}]
        })");
        req.thinking_budget = 2;
        const auto pp       = fe->prepare_prompt(req);
        CHECK(pp.starts_in_reasoning);
        CHECK(pp.reasoning_close == "</think>");
        REQUIRE(pp.thinking_budget == 2U);
        CHECK_FALSE(pp.reasoning_close_tokens.empty());

        auto s = grammar->compile(pp);
        REQUIRE(s != nullptr);
        s->attach_thinking_budget(*pp.thinking_budget, pp.reasoning_close,
                                  pp.reasoning_close_tokens);
        CHECK(accepts_sequence(*s, "ab</think><tool_call>ping</tool_call>"));

        auto s_no_close = grammar->compile(pp);
        CHECK_FALSE(accepts_sequence(*s_no_close, "<tool_call>ping</tool_call>"));
    }
}

} // namespace
