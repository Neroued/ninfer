#include "ninfer/frontend/grammar.h"

#include "glm/internal.h"
#include "grammar_xgrammar_bridge.h"

#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"
#include "json_schema_converter_ext.h"
#include "json_string_grammar.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::frontend::glm_detail {

std::unique_ptr<text::GrammarStateConstraint>
make_glm_tool_name_constraint(std::shared_ptr<const text::GrammarVocabulary> vocabulary,
                              std::shared_ptr<const ToolCallOutputContract> contract,
                              std::string_view reasoning_close, bool combined_body);

} // namespace ninfer::frontend::glm_detail

namespace ninfer::frontend {
namespace {

using namespace glm_detail;
using Contract = ToolCallOutputContract;

xgrammar::Grammar strict_arguments(const Contract::Tool& tool) {
    try {
        const std::string source = text::prepare_json_schema(tool.schema_json);
        return xgrammar::JSONSchemaToGrammar(
            source, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
            std::nullopt, false, xgrammar::JSONFormat::kGlmXML, {});
    } catch (const RequestError& error) {
        throw RequestError(error.kind(), "tool '" + tool.name + "': " + error.what(),
                           "/tools/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer());
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, "tool '" + tool.name + "': " + error.what(),
                           "/tools/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "tool '" + tool.name + "': " + error.what(),
                           "/tools/" + std::to_string(tool.declaration_index) + "/parameters");
    }
}

std::int32_t basic_arguments(xgrammar::GrammarBuilder& builder, const Contract::Tool& tool,
                             xgrammar::StringDispatch& names, std::int32_t json_val) {
    std::vector<std::pair<std::string, std::int32_t>> cases;
    for (const auto& item : tool.parameters) {
        if (valid_parameter_name(item.name) && encoding(item) == Codec::JsonValue) {
            cases.emplace_back(item.name, json_val);
        }
    }
    const auto parameter = builder.AddSequence(
        {builder.AddByteString(std::string(kKeyOpen)), builder.AddRuleRef(names.Add(cases))});
    return builder.AddRuleWithHint("parameters",
                                   builder.AddRepeatFromExpr("parameter", parameter, 0, -1));
}

xgrammar::Grammar build_glm_tool_xgrammar(const Contract& contract,
                                          const std::optional<text::OutputConstraint>& body) {
    std::optional<xgrammar::Grammar> json_gram;
    if (body.has_value()) {
        json_gram = text::detail::build_json_xgrammar(*body);
    }
    if (json_gram.has_value() && contract.tools.empty()) {
        return *json_gram;
    }

    xgrammar::GrammarBuilder builder;
    if (contract.tools.empty()) {
        // tool_choice == None with tools declared in prompt: physically block <tool_call>.
        return builder.Get(builder.AddRuleWithHint(
            "root", builder.AddTagDispatch({{}, false, {std::string(kToolOpen)}})));
    }

    std::vector<std::int32_t> choices;
    choices.reserve(contract.tools.size());
    std::optional<xgrammar::StringDispatch> names;
    std::int32_t json_value = -1;

    for (const auto& tool : contract.tools) {
        if (!tool.strict && !names.has_value()) {
            const auto raw_value = xgrammar::SubGrammarAdder::Apply(
                &builder,
                xgrammar::StringConstraints({}, 0, -1, {std::string(kValueClose)}, false));
            xgrammar::XMLToolCallingConverter json_codec(
                std::nullopt, std::nullopt, true, text::kMaxJsonWhitespace, nullptr,
                xgrammar::JSONFormat::kGlmXML);
            const auto json_v =
                xgrammar::SubGrammarAdder::Apply(&builder, json_codec.ConvertJSONValue());
            const auto wrap_value = [&](std::int32_t val_rule) {
                return builder.AddRuleWithHint(
                    "parameter_value",
                    builder.AddSequence({builder.AddByteString(std::string(kValueOpen)),
                                         builder.AddRuleRef(val_rule),
                                         builder.AddByteString(std::string(kValueClose))}));
            };
            json_value = wrap_value(json_v);
            names.emplace(builder, std::string(kKeyClose), wrap_value(raw_value));
        }
        const auto parameters =
            tool.strict ? xgrammar::SubGrammarAdder::Apply(&builder, strict_arguments(tool))
                        : basic_arguments(builder, tool, *names, json_value);
        choices.push_back(
            builder.AddSequence({builder.AddByteString(tool.name), builder.AddRuleRef(parameters),
                                 builder.AddByteString(std::string(kToolClose))}));
    }

    const auto call_body = builder.AddRuleWithHint("call_body", builder.AddChoices(choices));
    const auto next_call = builder.AddSequence(
        {builder.AddByteString(std::string(kToolOpen)), builder.AddRuleRef(call_body)});
    const auto tail  = contract.parallel ? builder.AddRepeatFromExpr("calls", next_call, 0, -1)
                                         : builder.AddEmptyStr();
    const auto first = builder.AddRuleWithHint(
        "calls", builder.AddSequence({builder.AddRuleRef(call_body), tail}));

    const auto root =
        (contract.required || body.has_value())
            ? builder.AddSequence(
                  {builder.AddByteString(std::string(kToolOpen)), builder.AddRuleRef(first)})
            : builder.AddTagDispatch({{{std::string(kToolOpen), first}}, false, {}});

    auto calls =
        xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
    return (json_gram.has_value() && !contract.required)
               ? xgrammar::Grammar::Union({*json_gram, calls})
               : calls;
}

std::string build_cache_identity(const Contract& contract,
                                 const std::optional<text::OutputConstraint>& body) {
    std::string out;
    out.reserve(256);
    json::Writer w(out);
    w.begin_obj();
    w.key("required");
    w.val_bool(contract.required);
    w.key("parallel");
    w.val_bool(contract.parallel);
    if (body.has_value()) {
        w.key("body");
        w.begin_obj();
        w.key("kind");
        w.val_i64(static_cast<std::int64_t>(body->kind));
        w.key("source");
        w.val_str(body->source);
        w.end_obj();
    }
    w.key("glm_tools");
    w.begin_arr();
    for (const auto& tool : contract.tools) {
        w.begin_obj();
        w.key("name");
        w.val_str(tool.name);
        w.key("strict");
        w.val_bool(tool.strict);
        if (tool.strict) {
            w.key("schema");
            w.val_str(tool.schema_json);
            w.key("source_index");
            w.val_u64(tool.declaration_index);
        } else {
            w.key("encodings");
            w.begin_arr();
            for (const auto& param : tool.parameters) {
                if (valid_parameter_name(param.name)) {
                    w.begin_arr();
                    w.val_str(param.name);
                    w.val_i64(static_cast<std::int64_t>(encoding(param)));
                    w.end_arr();
                }
            }
            w.end_arr();
        }
        w.end_obj();
    }
    w.end_arr();
    w.end_obj();
    return out;
}

class GlmGrammar final : public FrontendGrammarCompiler {
public:
    using FrontendGrammarCompiler::FrontendGrammarCompiler;
    std::unique_ptr<text::GrammarSession> compile(const PreparedPrompt& prepared) const override {
        return compile_impl(prepared, false);
    }

    std::unique_ptr<text::GrammarSession> compile_async(const PreparedPrompt& prepared) const override {
        return compile_impl(prepared, true);
    }

private:
    std::unique_ptr<text::GrammarSession> compile_impl(const PreparedPrompt&, bool async) const;
};

std::unique_ptr<text::GrammarSession>
GlmGrammar::compile_impl(const PreparedPrompt& prepared, bool async) const {
    const auto& tc   = prepared.tool_contract;
    const auto& body = prepared.constraint;

    const bool active_tools = tc != nullptr && !tc->tools.empty();
    const bool use_tool_grammar =
        tc != nullptr && (tc->constrained || (body.has_value() && active_tools));

    const std::string_view close =
        prepared.starts_in_reasoning ? std::string_view(prepared.reasoning_close)
                                     : std::string_view{};

    if (!use_tool_grammar || (body && tc->tools.empty())) {
        if (!body) return nullptr;
        return async ? compiler.compile_async(*body, close, prepared.continuation)
                     : compiler.compile(*body, close, prepared.continuation);
    }

    if (body.has_value()) {
        if (!body->choices.empty()) {
            throw RequestError(RequestErrorKind::InvalidJsonSchema,
                               "JSON constraints do not accept literal alternatives");
        }
        if (active_tools && body->kind != text::OutputConstraintKind::JsonObject &&
            body->kind != text::OutputConstraintKind::JsonSchema) {
            throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                               "active tools can only be combined with json_object or json_schema");
        }
    }

    const std::string identity = build_cache_identity(*tc, body);
    const bool combined_body   = combined_json_tools(body, tc);
    auto state                 = tc->tools.empty()
                                     ? nullptr
                                     : make_glm_tool_name_constraint(compiler.vocabulary(), tc, close,
                                                                     combined_body);

    const auto build = [&] {
        return text::detail::wrap_xgrammar(build_glm_tool_xgrammar(*tc, body));
    };
    if (async)
        return compiler.compile_model_async(identity, build, close,
                                            prepared.continuation, std::move(state));
    return compiler.compile_model(identity, build, close,
                                  prepared.continuation, std::move(state));
}

} // namespace

std::unique_ptr<FrontendGrammarCompiler> glm_grammar(text::GrammarCompiler& compiler,
                                                     std::string_view) {
    return std::make_unique<GlmGrammar>(compiler);
}

} // namespace ninfer::frontend
