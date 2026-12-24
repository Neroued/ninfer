#include "deepseek/internal.h"

#include "grammar_xgrammar_bridge.h"
#include "ninfer/frontend/grammar.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"
#include "json_string_grammar.h"

#include <map>
#include <utility>

namespace ninfer::frontend::deepseek_detail {

std::unique_ptr<text::GrammarStateConstraint>
make_name_constraint(std::shared_ptr<const text::GrammarVocabulary> vocabulary, bool thinking,
                     bool combined);

namespace {

using Contract = ToolCallOutputContract;
using Builder  = xgrammar::GrammarBuilder;

xgrammar::Grammar strict_arguments(const Contract::Tool& tool) {
    const auto path  = "/tools/" + std::to_string(tool.declaration_index) + "/parameters";
    const auto label = "tool '" + tool.name + "': ";
    try {
        return xgrammar::JSONSchemaToGrammar(
            text::prepare_json_schema(tool.schema_json), true, std::nullopt, std::nullopt, false,
            text::kMaxJsonWhitespace, false, xgrammar::JSONFormat::kDeepSeekV41XML);
    } catch (const RequestError& e) {
        throw RequestError(e.kind(), label + e.what(), path + e.pointer());
    } catch (const xgrammar::JSONSchemaCompileError& e) {
        const auto kind = e.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? RequestErrorKind::UnsupportedJsonSchema
                          : e.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, label + e.what(), path + e.pointer);
    } catch (const xgrammar::LogFatalError& e) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint, label + e.what(), path);
    }
}

// Function-level constraints allow additional names but still bind each declared key's
// string attribute to its type domain. Share value rules across the whole declaration set.
class Parameters {
public:
    explicit Parameters(Builder& builder) : b_(builder), names_(b_, "\"", value(0x7f), "\r\n") {}

    int build(const Contract::Tool& tool) {
        std::vector<std::pair<std::string, int>> cases;
        for (const auto& p : tool.parameters)
            if (valid_parameter(p.name) && p.types.bits)
                cases.emplace_back(p.name, value(p.types.bits));
        const auto p = b_.AddSequence(
            {b_.AddByteString(std::string(kParameter)), b_.AddRuleRef(names_.Add(cases))});
        const auto rule = b_.AddRuleWithHint("parameter", p);
        const auto next = b_.AddSequence({b_.AddByteString("\n"), b_.AddRuleRef(rule)});
        return b_.AddRuleWithHint(
            "parameters",
            b_.AddChoices(
                {b_.AddEmptyStr(), b_.AddSequence({b_.AddRuleRef(rule),
                                                   b_.AddRepeatFromExpr("more", next, 0, -1)})}));
    }

private:
    int value(std::uint8_t bits) {
        if (auto it = rules_.find(bits); it != rules_.end()) return it->second;
        using T        = text::SchemaType;
        const auto has = [bits](T type) { return bits & static_cast<std::uint8_t>(type); };
        std::vector<int> choices;
        if (has(T::String)) {
            if (!string_)
                string_ = xgrammar::SubGrammarAdder::Apply(
                    &b_,
                    xgrammar::StringConstraints({}, 0, -1, {std::string(kEndParameter)}, false));
            choices.push_back(
                b_.AddSequence({b_.AddByteString(" string=\"true\">"), b_.AddRuleRef(*string_)}));
        }
        std::string types;
        for (const auto& [type, name] : {std::pair{T::Boolean, "boolean"},
                                         {T::Number, "number"},
                                         {T::Integer, "integer"},
                                         {T::Null, "null"},
                                         {T::Array, "array"},
                                         {T::Object, "object"}}) {
            if (!has(type) || (type == T::Integer && has(T::Number))) continue;
            if (!types.empty()) types += ",";
            types += "\"" + std::string(name) + "\"";
        }
        if (!types.empty()) {
            auto grammar =
                xgrammar::JSONSchemaToGrammar("{\"type\":[" + types + "]}", true, std::nullopt,
                                              std::nullopt, false, text::kMaxJsonWhitespace);
            const auto id = xgrammar::SubGrammarAdder::Apply(&b_, grammar);
            choices.push_back(
                b_.AddSequence({b_.AddByteString(" string=\"false\">"), b_.AddRuleRef(id)}));
        }
        return rules_[bits] = b_.AddRuleWithHint(
                   "value", b_.AddSequence({b_.AddChoices(choices),
                                            b_.AddByteString(std::string(kEndParameter))}));
    }

    Builder& b_;
    std::map<std::uint8_t, int> rules_;
    std::optional<int> string_;
    xgrammar::StringDispatch names_;
};

xgrammar::Grammar build_tools(const Contract& tc, const std::optional<text::OutputConstraint>& body) {
    Builder b;
    if (tc.tools.empty())
        return b.Get(
            b.AddRuleWithHint("root", b.AddTagDispatch({{}, false, {std::string(kDsml)}})));
    std::vector<int> choices;
    std::optional<Parameters> parameters;
    for (const auto& tool : tc.tools) {
        if (!tool.strict && !parameters) parameters.emplace(b);
        const auto args = tool.strict ? xgrammar::SubGrammarAdder::Apply(&b, strict_arguments(tool))
                                      : parameters->build(tool);
        auto name       = qualified_name(tool.name, tool.wire_namespace, tool.wire_name);
        choices.push_back(
            b.AddSequence({b.AddByteString(std::string(kInvoke) + name + "\">\n"),
                           b.AddRuleRef(args), b.AddByteString("\n" + std::string(kEndInvoke))}));
    }
    const auto call = b.AddRuleWithHint("call", b.AddChoices(choices));
    const auto list = tc.parallel ? b.AddRepeatFromExpr("invocations", b.AddRuleRef(call), 1, -1)
                                  : b.AddRuleRef(call);
    const auto block =
        b.AddRuleWithHint("block", b.AddSequence({b.AddByteString(" calls>\n"), list,
                                                  b.AddByteString(std::string(kEndCalls))}));
    const auto root =
        (tc.required || body)
            ? b.AddSequence({b.AddByteString("\n\n<" + std::string(kDsml)), b.AddRuleRef(block)})
            : b.AddTagDispatch({{{std::string(kDsml), block}}, false, {}});
    auto calls = xgrammar::GrammarNormalizer::Apply(b.Get(b.AddRuleWithHint("root", root)));
    if (body) {
        auto json = text::detail::build_json_xgrammar(*body);
        if (!tc.required) return xgrammar::Grammar::Union({json, calls});
    }
    return calls;
}

std::string cache_key(const Contract& tc, const std::optional<text::OutputConstraint>& body) {
    std::string key;
    json::Writer w(key);
    w.begin_arr();
    w.val_str("deepseek");
    w.val_bool(tc.required);
    w.val_bool(tc.parallel);
    if (body) {
        w.val_i64(static_cast<int>(body->kind));
        w.val_str(body->source);
    }
    for (const auto& t : tc.tools) {
        w.begin_arr();
        w.val_str(qualified_name(t.name, t.wire_namespace, t.wire_name));
        w.val_bool(t.strict);
        if (t.strict) {
            w.val_u64(t.declaration_index);
            w.val_str(t.schema_json);
        } else
            for (const auto& p : t.parameters) {
                w.val_str(p.name);
                w.val_u64(p.types.bits);
            }
        w.end_arr();
    }
    w.end_arr();
    return key;
}

class Compiler final : public FrontendGrammarCompiler {
public:
    using FrontendGrammarCompiler::FrontendGrammarCompiler;

    std::unique_ptr<text::GrammarSession> compile(const PreparedPrompt& pp) const override {
        return session(pp, false);
    }

    std::unique_ptr<text::GrammarSession> compile_async(const PreparedPrompt& pp) const override {
        return session(pp, true);
    }

private:
    std::unique_ptr<text::GrammarSession> session(const PreparedPrompt& pp, bool async) const {
        const auto& tc   = pp.tool_contract;
        const auto& body = pp.constraint;
        const std::string_view close =
            pp.starts_in_reasoning ? std::string_view(pp.reasoning_close) : std::string_view{};
        if (!tc || (body ? tc->tools.empty() : !tc->constrained)) {
            if (!body) return {};
            return async ? compiler.compile_async(*body, close, pp.continuation)
                         : compiler.compile(*body, close, pp.continuation);
        }
        if (body && !body->choices.empty())
            throw RequestError(RequestErrorKind::InvalidJsonSchema,
                               "JSON constraints do not accept literal alternatives");
        const auto identity = cache_key(*tc, body);
        auto state          = tc->tools.empty() ? nullptr
                                                : make_name_constraint(compiler.vocabulary(), !close.empty(),
                                                                       body && !tc->required);
        const auto build    = [&] { return text::detail::wrap_xgrammar(build_tools(*tc, body)); };
        if (async)
            return compiler.compile_model_async(identity, build, close, pp.continuation,
                                                std::move(state));
        return compiler.compile_model(identity, build, close, pp.continuation, std::move(state));
    }
};

} // namespace
} // namespace ninfer::frontend::deepseek_detail

namespace ninfer::frontend {
std::unique_ptr<FrontendGrammarCompiler> deepseek_grammar(text::GrammarCompiler& compiler,
                                                          std::string_view) {
    return std::make_unique<deepseek_detail::Compiler>(compiler);
}
} // namespace ninfer::frontend
