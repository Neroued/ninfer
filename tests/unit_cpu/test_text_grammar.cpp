#include "ninfer/text/grammar.h"
#include "ninfer/text/json_schema.h"

#include <doctest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <future>
#include <string>
#include <string_view>
#include <vector>

namespace {
using ninfer::text::ConstraintCacheAccess;
using ninfer::text::ConstraintOutputBranch;
using ninfer::text::OutputConstraint;
using ninfer::RequestError;
using ninfer::RequestErrorKind;
using namespace ninfer::text;

constexpr int byte_eos = 256;

GrammarCompiler byte_compiler(std::size_t bytes = 4 * 1024 * 1024) {
    std::vector<std::string> vocabulary;
    for (int i = 0; i < byte_eos; ++i) vocabulary.emplace_back(1, static_cast<char>(i));
    vocabulary.emplace_back();
    return {std::move(vocabulary), {byte_eos}, bytes};
}

bool accepts(GrammarCompiler& compiler, const OutputConstraint& constraint, std::string_view text) {
    auto session = compiler.compile(constraint, {}, {});
    std::vector<std::uint32_t> words(session->mask_words());
    const auto allows = [&](int token) {
        return session->masks({}, words) == 0 && (words[token / 32] & (1u << (token % 32)));
    };
    for (unsigned char byte : text) {
        if (!allows(byte)) return false;
        session->accept(byte);
        session->confirm();
    }
    return allows(byte_eos);
}

TEST_CASE("JSON Schema validates dialects, local pointers and number spellings") {
    struct Invalid {
        std::string_view source;
        RequestErrorKind kind;
        std::string_view pointer;
    };

    using Kind = RequestErrorKind;
    constexpr Invalid cases[]{
        {"{", Kind::InvalidJsonSchema, ""},
        {R"({"type":["array","array"]})", Kind::InvalidJsonSchema, "/type"},
        {R"({"properties":{"a/~":{"pattern": 3}}})", Kind::InvalidJsonSchema,
         "/properties/a~1~0/pattern"},
        {R"({"$ref":"#/$defs/a~1b"})", Kind::InvalidJsonSchema, "/$ref"},
        {R"({"$ref":"#/const","const":{"type":"number"}})", Kind::UnsupportedJsonSchema, "/$ref"},
        {R"({"type":"number","minimum":0.10000000000000001})", Kind::UnsupportedJsonSchema,
         "/minimum"},
        {R"({"type":"number","maximum":1e-400})", Kind::UnsupportedJsonSchema, "/maximum"},
        {R"({"type":"number","minimum":0.1,"minimum":0.10000000000000001})",
         Kind::UnsupportedJsonSchema, "/minimum"},
        {R"({"const":{"a/~":[0,0.10000000000000001]}})", Kind::UnsupportedJsonSchema,
         "/const/a~1~0/1"},
        {R"({"enum":[{"a":{"b":1e-400}}]})", Kind::UnsupportedJsonSchema, "/enum/0/a/b"},
        {R"({"const":2.6980186865462268e-58})", Kind::UnsupportedJsonSchema, "/const"},
        {"false", Kind::UnsatisfiableJsonSchema, ""},
    };
    for (const auto& item : cases) {
        CAPTURE(item.source);
        try {
            (void)prepare_json_schema(item.source);
            FAIL("schema was accepted");
        } catch (const RequestError& error) {
            CHECK(error.kind() == item.kind);
            CHECK(error.pointer() == item.pointer);
        }
    }
    for (
        const char* source :
        {"true", R"({"const":2.6980186865462267e-58})",
         R"({"type":"number","minimum":0.10000000000000001,"minimum":0.1})",
         R"({"default":{"x":1e-400},"type":"number","minimum":0.1})",
         R"({"const":{"x":{"n":1e-400},"x":{"n":1}}})",
         R"({"$defs":{"a/b":{"type":"integer"}},"$ref":"#/$defs/a~1b"})",
         R"({"$schema":"http://json-schema.org/draft-07/schema#","type":"array","items":[{"type":"integer"}],"additionalItems":false})",
         R"({"type":"array","prefixItems":[{"type":"integer"}],"items":false})"}) {
        CAPTURE(source);
        CHECK_NOTHROW((void)prepare_json_schema(source));
    }
    const auto normalized = ninfer::json::Doc::parse(
        prepare_json_schema(R"({"const":{"first":1,"second":2,"first":3}})"));
    CHECK(normalized.root().at("const").dump() == R"({"first":3,"second":2})");
    // Duplicate object keys keep the last spelling; non-schema default/payload numbers are ignored.
    CHECK_THROWS_AS((void)prepare_json_schema(
                        R"({"$defs":{"s":{"minimum":1e-400},"s":{"maximum":1e-400}},"$ref":"#/$defs/s"})"),
                    RequestError);
}

TEST_CASE("Grammar constraints match their public languages") {
    struct Language {
        OutputConstraint constraint;
        std::vector<std::string_view> accepted, rejected;
    };

    const std::vector<Language> languages{
        {OutputConstraint::regex("a[0-9]+|北京"), {"a0", "a123", "北京"}, {"a", "a-1", "x北京"}},
        {OutputConstraint::choice({"yes", "你", "yes"}), {"yes", "你"}, {"", "y", "yes!"}},
        {OutputConstraint::json_object(),
         {"{}\n", " \t{\"x\":[1,true,null]}"},
         {"[]", "{}{}", "{\"x\":1,}", "{\"x\":t rue}"}},
        {OutputConstraint::grammar(R"(root ::= "AB" | "AC")"), {"AB", "AC"}, {"A", "AD", "ABA"}},
        {OutputConstraint::json_schema(
             R"({"type":"number","allOf":[{"minimum":0},{"exclusiveMinimum":0,"maximum":1}]})"),
         {"0.5", "1"},
         {"0", "-1", "1.5"}},
        {OutputConstraint::json_schema(
             R"({"type":"integer","oneOf":[{"enum":[1,2]},{"const":3}]})"),
         {"1", "2", "3"},
         {"0", "4", "\"1\""}},
        {OutputConstraint::json_schema(R"({"type":"string","anyOf":[{"const":"ok"},{"const":2}]})"),
         {"\"ok\""},
         {"2", "\"no\""}},
        {OutputConstraint::json_schema(
             R"({"allOf":[{"const":[1000000000000000100]},{"enum":[[1.0000000000000001e18]]}]})"),
         {"[1000000000000000100]"},
         {"[1000000000000000128]"}},
        {OutputConstraint::json_schema(
             R"({"$defs":{"node":{"type":"object","properties":{"next":{"anyOf":[{"type":"null"},{"$ref":"#/$defs/node"}]}},"required":["next"],"additionalProperties":false}},"$ref":"#/$defs/node"})"),
         {"{\"next\":{\"next\":null}}"},
         {"{\"next\":true}", "{}"}},
    };
    auto compiler = byte_compiler();
    for (const auto& item : languages) {
        CAPTURE(item.constraint.source);
        for (auto text : item.accepted) {
            CAPTURE(text);
            CHECK(accepts(compiler, item.constraint, text));
        }
        for (auto text : item.rejected) {
            CAPTURE(text);
            CHECK_FALSE(accepts(compiler, item.constraint, text));
        }
    }

    const std::array invalid{
        std::pair{OutputConstraint::regex("["), RequestErrorKind::InvalidRegex},
        std::pair{OutputConstraint::json_schema("{"), RequestErrorKind::InvalidJsonSchema},
        std::pair{OutputConstraint::json_schema(R"({"type":"number","maximum":1e-400})"),
                  RequestErrorKind::UnsupportedJsonSchema},
        std::pair{OutputConstraint::choice({}), RequestErrorKind::InvalidChoice},
        std::pair{OutputConstraint::grammar("missing ::= \"x\""), RequestErrorKind::InvalidGrammar},
        std::pair{OutputConstraint::json_schema(R"({"$ref":"#"})"),
                  RequestErrorKind::UnsatisfiableJsonSchema},
        std::pair{
            OutputConstraint::json_schema(
                R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"})"),
            RequestErrorKind::UnsatisfiableJsonSchema},
        std::pair{OutputConstraint::json_schema(R"({"type":"unknown"})"),
                  RequestErrorKind::InvalidJsonSchema},
        std::pair{
            OutputConstraint::json_schema(
                R"({"allOf":[{"const":1000000000000000128},{"const":1.0000000000000001e18}]})"),
            RequestErrorKind::UnsatisfiableJsonSchema},
    };
    for (const auto& [constraint, kind] : invalid) {
        CAPTURE(constraint.source);
        try {
            (void)compiler.compile(constraint, {}, {});
            FAIL("constraint was accepted");
        } catch (const RequestError& expected) {
            CHECK(expected.kind() == kind);
            try {
                (void)compiler.compile_async(constraint, {}, {});
                FAIL("invalid constraint escaped synchronous validation");
            } catch (const RequestError& actual) {
                CHECK(actual.kind() == expected.kind());
                CHECK(actual.pointer() == expected.pointer());
                CHECK(std::string(actual.what()) == expected.what());
            }
        }
    }
    const auto choice = OutputConstraint::choice({"yes"});
    CHECK_THROWS_AS((void)compiler.compile_async(choice, {}, "no"), RequestError);
    CHECK_THROWS_AS((void)compiler.compile_model_async(
                        "tool", [&] { return compiler.build_constraint(choice); }, {}, "no"),
                    RequestError);
    CHECK_THROWS_AS((void)compiler.compile_model_async(
                        "invalid", [&] { return compiler.build_constraint(invalid.front().first); },
                        {}, {}),
                    RequestError);
}

TEST_CASE("JSON formatting bounds count bytes across token boundaries and exclude strings") {
    auto compiler = byte_compiler();
    for (const auto& constraint :
         {OutputConstraint::json_object(), OutputConstraint::json_schema(R"({"type":"object"})")}) {
        CHECK(accepts(compiler, constraint, " \t\r\n{}\n\n\n\n"));
        CHECK_FALSE(accepts(compiler, constraint, " \t\r\n {}"));
        CHECK_FALSE(accepts(compiler, constraint, "{}\n\n\n\n\n"));
        for (const auto& pattern :
             {std::pair{"{", "}"}, std::pair{"{\"x\":", "1}"}, std::pair{"{\"x\":1,", "\"y\":2}"},
              std::pair{"{\"x\":[", "]}"}}) {
            CHECK(accepts(compiler, constraint,
                          pattern.first + std::string(32, ' ') + pattern.second));
            CHECK_FALSE(accepts(compiler, constraint,
                                pattern.first + std::string(33, ' ') + pattern.second));
        }
        CHECK(accepts(compiler, constraint,
                      "{\n    \"a\": {\n        \"text\": \"" + std::string(80, ' ') +
                          "\"\n    }\n}"));
    }

    GrammarCompiler pieces({"  ", "\t{\n", "{", "\"x\" \t", ":\r\n", "\"ok\"\n}\n", "\n", ""}, {7},
                           4 * 1024 * 1024);
    auto sess = pieces.compile(OutputConstraint::json_object(), {}, {});
    std::array<std::uint32_t, 1> mask{};
    auto allowed = [&](int id) {
        REQUIRE(sess->masks({}, mask) == 0);
        return (mask[0] & (1u << id)) != 0;
    };
    for (int id : {0, 0, 2, 3, 4, 5, 0, 6}) {
        REQUIRE(allowed(id));
        if (id == 2) {
            CHECK_FALSE(allowed(0));
            CHECK_FALSE(allowed(1));
        }
        sess->accept(id);
        sess->confirm();
    }
    CHECK(allowed(7));
    CHECK_FALSE(allowed(6));
    CHECK_FALSE(allowed(0));
}

TEST_CASE("Thinking budgets require a positive limit and a usable close sequence") {
    auto compiler = byte_compiler();

    struct Invalid {
        std::uint32_t limit;
        std::string_view close;
        std::vector<ninfer::TokenId> tokens;
    };

    for (const auto& invalid : {Invalid{0, "!", {'!'}},
                                {1, "", {'!'}},
                                {1, "!", {}},
                                {1, "!", {-1}},
                                {1, "!", {'!', byte_eos + 1}}}) {
        try {
            (void)compiler.compile_thinking_budget(invalid.limit, invalid.close, invalid.tokens);
            FAIL("invalid thinking budget accepted");
        } catch (const RequestError& error) {
            CHECK(error.kind() == RequestErrorKind::ThinkingBudgetCapacityInsufficient);
        }
    }
}

TEST_CASE("Thinking budget lookahead shares the accept transaction with optional JSON grammar") {
    constexpr std::string_view close = "\n</think>\n\n";
    GrammarCompiler compiler({"plan", "\n", "</think>", "\n\n", "{}", "x", "end\n", "\n\n{}", "",
                              "more\n</think>\n\n{}"},
                             {8}, 4 * 1024 * 1024);
    for (bool json : {false, true}) {
        CAPTURE(json);
        const auto start = [&](std::uint32_t budget) {
            if (!json) return compiler.compile_thinking_budget(budget, close, {1, 2, 3});
            auto session = compiler.compile(OutputConstraint::json_object(), close, {});
            session->attach_thinking_budget(budget, close, {1, 2, 3});
            return session;
        };
        auto session = start(2);
        REQUIRE(session->mask_words() == 1);
        std::array<std::uint32_t, 1> mask{};
        const auto check_free = [&] {
            const auto result = session->fill_masks_ex({}, mask);
            CHECK(result.dead_mask == 0);
            if (!json)
                CHECK(result.active_mask == 0);
            else
                CHECK((mask[0] & (1u << 5)) != 0);
        };
        check_free();

        // A wrong token in the middle of a forced sequence shortens the draft prefix.
        std::array<std::uint32_t, 5> masks{};
        const auto rejected = session->fill_masks_ex(std::array{0, 0, 1, 5}, masks);
        CHECK(rejected.valid_drafts == 3);
        CHECK_FALSE(rejected.state_violated);
        CHECK(rejected.dead_mask == 0);
        CHECK(masks[2] == (1u << 1));
        CHECK(masks[3] == (1u << 2));
        CHECK(session->try_accept(std::array{0, 0, 1, 5}) == GrammarAcceptStatus::StateViolation);
        check_free();
        CHECK_FALSE(session->observation().complete);

        // The second draft ends in a newline. Only the rest of the close is forced.
        const auto accepted = session->fill_masks_ex(std::array{0, 6, 2, 3}, masks);
        REQUIRE(accepted.valid_drafts == 4);
        CHECK(accepted.dead_mask == 0);
        CHECK(masks[2] == (1u << 2));
        CHECK(masks[3] == (1u << 3));
        CHECK((masks[4] & (1u << 4)) != 0);
        if (!json) {
            CHECK(accepted.active_mask == 0b01100);
            CHECK((masks[0] & 1u) != 0);
            CHECK((masks[1] & (1u << 6)) != 0);
        }
        check_free();
        session->accept(std::array{0, 6});
        session->confirm();
        session->accept(2);
        session->discard();
        CHECK(session->fill_masks_ex({}, mask).active_mask == 1);
        CHECK(mask[0] == (1u << 2));
        session->accept(2);
        session->confirm();
        CHECK(session->try_accept(5) == GrammarAcceptStatus::StateViolation);
        CHECK(session->fill_masks_ex({}, mask).active_mask == 1);
        CHECK(mask[0] == (1u << 3));
        session->accept(3);
        session->confirm();
        const auto after = session->fill_masks_ex({}, mask);
        CHECK(after.dead_mask == 0);
        if (json) {
            CHECK(after.active_mask == 1);
            CHECK(session->try_accept(5) == GrammarAcceptStatus::GrammarViolation);
        } else {
            CHECK(after.active_mask == 0);
            session->accept(5);
        }
        session->accept(4);
        session->confirm();
        CHECK(session->observation().complete);

        // A natural delimiter may span multiple pieces or share one with the JSON body.
        for (const auto& natural : {std::vector<int>{0, 6, 2, 7}, std::vector<int>{9}}) {
            auto early = start(5);
            early->accept(natural);
            early->discard();
            early->accept(natural);
            early->confirm();
            CHECK(early->observation().complete);
            if (json) {
                early->accept(8);
                early->confirm();
                CHECK(early->is_terminated());
            } else {
                early->accept(std::array{0, 0, 0, 0, 0, 0});
                early->confirm();
                CHECK(early->fill_masks_ex({}, mask).active_mask == 0);
            }
        }
    }

    auto narrow = compiler.compile(OutputConstraint::choice({"xx"}), {}, {});
    narrow->attach_thinking_budget(1, "\n", {1});
    std::array<std::uint32_t, 2> words{};
    const auto dead = narrow->fill_masks_ex(std::array{5}, words);
    CHECK(dead.dead_mask == 2);
    CHECK(dead.valid_drafts == 0);
}

TEST_CASE("Async grammar sessions retain validated inputs, budgets and results across shutdown") {
    std::unique_ptr<GrammarSession> retained;
    {
        auto compiler = byte_compiler();
        auto budget = compiler.compile_thinking_budget(1, "!", {'!'});
        CHECK(budget->is_ready());
        const auto build = [&] { return compiler.build_constraint(OutputConstraint::choice({"OK"})); };
        auto first = compiler.compile_model_async("tool", build, "!", {});
        first->attach_thinking_budget(1, "!", {'!'});
        CHECK(first->try_accept('a') == GrammarAcceptStatus::Ok);
        first->confirm();
        CHECK(first->try_accept('b') == GrammarAcceptStatus::StateViolation);
        CHECK(first->try_accept('!') == GrammarAcceptStatus::Ok);
        first->confirm();
        CHECK(first->observation().cache == ConstraintCacheAccess::Built);
        auto hit = compiler.compile_model_async("tool", {}, "!", {});
        CHECK(hit->is_ready());
        CHECK(hit->observation().cache == ConstraintCacheAccess::Hit);
        CHECK(compiler.compile_model("tool", {}, "!", {})->observation().cache ==
              ConstraintCacheAccess::Hit);
        auto other = compiler.compile_model_async("tool", build, "?", {});
        CHECK(other->observation().cache == ConstraintCacheAccess::Built);
        retained = compiler.compile_async(OutputConstraint::json_object(), {}, {});
    }
    REQUIRE(retained->is_ready());
    CHECK_FALSE(retained->has_error());
    CHECK(retained->error_message().empty());
    CHECK(retained->try_accept('{') == GrammarAcceptStatus::Ok);
}

TEST_CASE("Pending same-key requests do not block validation, cancellation or compiler shutdown") {
    using namespace std::chrono_literals;
    auto compiler = byte_compiler();
    const auto build = [&] { return compiler.build_constraint(OutputConstraint::choice({"x"})); };
    std::promise<void> started, release;
    auto gate = release.get_future();
    auto owner = std::async(std::launch::async, [&] {
        return compiler.compile_model("shared", [&] {
            started.set_value();
            if (gate.wait_for(5s) != std::future_status::ready)
                throw std::runtime_error("blocked waiting for cold cache entry");
            return build();
        }, {}, {});
    });
    REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);
    auto first = compiler.compile_model_async("shared", build, {}, {});
    auto second = compiler.compile_model_async("shared", build, {}, {});
    auto cancelled = compiler.compile_model_async("cancelled", build, {}, {});
    CHECK_FALSE(first->is_ready());
    CHECK_FALSE(cancelled->is_ready());
    cancelled->discard();
    cancelled->cancel();
    second.reset();
    release.set_value();
    CHECK(owner.get()->is_ready());
    first->wait_ready();
    CHECK_FALSE(first->has_error());
    CHECK_THROWS_AS(cancelled->wait_ready(), std::runtime_error);
    CHECK(cancelled->has_error());
    CHECK_FALSE(cancelled->error_message().empty());
    CHECK(compiler.compile_model("cancelled", build, {}, {})->observation().cache ==
          ConstraintCacheAccess::Built);
}

TEST_CASE("Grammar cache and speculative sessions expose committed state") {
    const auto constraint = OutputConstraint::choice({"ab", "ac"});
    const std::vector<std::string> vocab{"a", "b", "c", "d", ""};
    GrammarCompiler compiler(vocab, {4}, 1024 * 1024);
    auto session = compiler.compile(constraint, {}, {});
    CHECK(session->observation().cache == ConstraintCacheAccess::Built);
    CHECK(compiler.compile(OutputConstraint::choice({"ac", "ab", "ab"}), {}, {})
              ->observation()
              .cache == ConstraintCacheAccess::Hit);

    auto warm = compiler.compile_async(OutputConstraint::choice({"ac", "ab", "ab"}), {}, {});
    REQUIRE(warm->is_ready());
    CHECK(warm->observation().cache == ConstraintCacheAccess::Hit);
    int notifications = 0;
    warm->set_ready_callback([&] {
        ++notifications;
        warm->set_ready_callback([&] { ++notifications; });
    });
    CHECK(notifications == 2);

    GrammarCompiler disabled(vocab, {4}, 0);
    CHECK(disabled.compile(constraint, {}, {})->observation().cache == ConstraintCacheAccess::Built);
    CHECK(disabled.compile_async(constraint, {}, {})->observation().cache == ConstraintCacheAccess::Built);

    GrammarCompiler bounded(vocab, {4}, 1);
    auto retained = bounded.compile(constraint, {}, {});
    CHECK(retained->observation().cache == ConstraintCacheAccess::Built);
    auto replacement = bounded.compile(OutputConstraint::choice({"d"}), {}, {});
    CHECK(replacement->observation().cache == ConstraintCacheAccess::Built);
    CHECK(bounded.compile(constraint, {}, {})->observation().cache == ConstraintCacheAccess::Built);
    std::array<std::uint32_t, 1> retained_mask{};
    CHECK(retained->masks({}, retained_mask) == 0);
    CHECK(retained_mask[0] == 1u);

    session->observe(true, 0.25);
    REQUIRE(session->mask_words() == 1);
    const std::array<std::int32_t, 2> draft{0, 1};
    std::array<std::uint32_t, 3> looks{};
    CHECK(session->masks(draft, looks) == 0);
    const std::array<std::uint32_t, 3> expected{1u, (1u << 1) | (1u << 2), 1u << 4};
    CHECK(looks == expected);
    CHECK_FALSE(session->observation().complete);

    std::array<std::uint32_t, 1> mask{};
    session->accept(draft);
    session->discard();
    CHECK(session->masks({}, mask) == 0);
    CHECK(mask[0] == expected[0]);
    session->accept(draft);
    session->confirm();
    CHECK(session->masks({}, mask) == 0);
    CHECK(mask[0] == expected.back());
    session->uploaded(sizeof(looks));
    const auto complete = session->observation();
    CHECK(complete.branch == ConstraintOutputBranch::Undecided);
    CHECK(complete.complete);
    CHECK_FALSE(complete.terminated);
    CHECK(complete.timings_collected);
    CHECK(complete.prepare_seconds == 0.25);
    CHECK(complete.mask_positions == 5);
    CHECK(complete.mask_upload_bytes == sizeof(looks));

    session->accept(4);
    session->confirm();
    CHECK(session->observation().terminated);
}
} // namespace

TEST_CASE("fill_grammar_masks_batch fills multiple sessions in parallel and reports active_mask") {
    std::vector<std::string> vocab;
    vocab.reserve(129);
    for (int c = 0; c < 128; ++c) vocab.emplace_back(1, static_cast<char>(c));
    vocab.emplace_back(""); // EOS=128
    ninfer::text::GrammarCompiler compiler(vocab, {128}, 1024 * 1024, /*compiler_threads=*/2);

    ninfer::text::OutputConstraint c1{ninfer::text::OutputConstraintKind::Choice, "", {"yes", "no"}};
    ninfer::text::OutputConstraint c2{ninfer::text::OutputConstraintKind::Choice, "", {"ok", "err"}};
    auto s1 = compiler.compile(c1, "", "");
    auto s2 = compiler.compile(c2, "", "");
    const std::size_t w = s1->mask_words();
    std::vector<std::uint32_t> buf(2 * w, 0U);

    ninfer::TaskPool pool(ninfer::TaskPoolOptions{2, 16, {}, {}});
    const std::array<ninfer::text::GrammarBatchItem, 2> items{{
        {s1.get(), {}, std::span<std::uint32_t>(buf.data(), w)},
        {s2.get(), {}, std::span<std::uint32_t>(buf.data() + w, w)},
    }};
    const auto res = ninfer::text::fill_grammar_masks_batch(items, &pool);
    REQUIRE(res.size() == 2);
    CHECK(res[0].dead_mask == 0);
    CHECK((res[0].active_mask & 1U) != 0);
    CHECK(res[1].dead_mask == 0);
    CHECK((res[1].active_mask & 1U) != 0);
    // 'y' and 'n' allowed in s1, 'o' and 'e' allowed in s2
    CHECK((buf[static_cast<std::size_t>('y') / 32] & (1U << ('y' % 32))) != 0);
    CHECK((buf[w + static_cast<std::size_t>('o') / 32] & (1U << ('o' % 32))) != 0);
    pool.shutdown();
}
