#include "ninfer/frontend/grammar.h"

#include "qwen/internal.h"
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

namespace ninfer::frontend::qwen_detail {

std::unique_ptr<text::GrammarStateConstraint>
make_tool_name_constraint(std::shared_ptr<const text::GrammarVocabulary> vocabulary,
                          std::string_view reasoning_close, bool combined_body);

} // namespace ninfer::frontend::qwen_detail

namespace ninfer::frontend {
namespace {

using namespace qwen_detail;
using Contract = ToolCallOutputContract;

xgrammar::Grammar strict_arguments(const Contract::Tool& tool) {
    try {
        const std::string source = text::prepare_json_schema(tool.schema_json);
        return xgrammar::JSONSchemaToGrammar(
            source, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
            std::nullopt, false, xgrammar::JSONFormat::kQwenXML, {});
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
        {builder.AddByteString(std::string(kParamOpen)), builder.AddRuleRef(names.Add(cases))});
    return builder.AddRuleWithHint("parameters",
                                   builder.AddRepeatFromExpr("parameter", parameter, 0, -1));
}

xgrammar::Grammar build_qwen_tool_xgrammar(const Contract& contract,
                                           const std::optional<text::OutputConstraint>& body,
                                           QwenChatProtocol protocol) {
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
                xgrammar::StringConstraints({}, 0, -1, {std::string(kParameterEnd)}, false));
            xgrammar::XMLToolCallingConverter json_codec(std::nullopt, std::nullopt, true,
                                                         text::kMaxJsonWhitespace);
            const auto json_v =
                xgrammar::SubGrammarAdder::Apply(&builder, json_codec.ConvertJSONValue());
            const auto wrap_value = [&](std::int32_t val_rule) {
                return builder.AddRuleWithHint(
                    "parameter_value",
                    builder.AddSequence(
                        {builder.AddRuleRef(val_rule),
                         builder.AddByteString(std::string(kParameterEnd) + "\n")}));
            };
            json_value = wrap_value(json_v);
            names.emplace(builder, ">\n", wrap_value(raw_value), "<>\r\n", true);
        }
        const auto parameters =
            tool.strict ? xgrammar::SubGrammarAdder::Apply(&builder, strict_arguments(tool))
                        : basic_arguments(builder, tool, *names, json_value);
        choices.push_back(builder.AddSequence(
            {builder.AddByteString("\n<function=" + tool.name + ">\n"),
             builder.AddRuleRef(parameters), builder.AddByteString("</function>\n</tool_call>")}));
    }

    const auto call_body = builder.AddRuleWithHint("call_body", builder.AddChoices(choices));
    const auto with_newline = builder.AddByteString("\n<tool_call>");
    const auto next_open =
        protocol == QwenChatProtocol::Qwen4
            ? builder.AddChoices({builder.AddByteString(std::string(kToolOpen)), with_newline})
            : with_newline;
    const auto next_call = builder.AddSequence({next_open, builder.AddRuleRef(call_body)});
    const auto tail  = contract.parallel ? builder.AddRepeatFromExpr("calls", next_call, 0, -1)
                                         : builder.AddEmptyStr();
    const auto first = builder.AddRuleWithHint(
        "calls", builder.AddSequence({builder.AddRuleRef(call_body), tail}));

    const auto root =
        (contract.required || body.has_value())
            ? builder.AddSequence({builder.AddByteString("<tool_call>"), builder.AddRuleRef(first)})
            : builder.AddTagDispatch({{{std::string(kToolOpen), first}}, false, {}});

    auto calls =
        xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
    return (json_gram.has_value() && !contract.required)
               ? xgrammar::Grammar::Union({*json_gram, calls})
               : calls;
}

std::string build_cache_identity(const Contract& contract,
                                 const std::optional<text::OutputConstraint>& body,
                                 QwenChatProtocol protocol) {
    std::string out;
    out.reserve(256);
    json::Writer w(out);
    w.begin_obj();
    w.key("protocol");
    w.val_u64(static_cast<std::uint64_t>(protocol));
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
    w.key("qwen_tools");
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

class QwenGrammar final : public FrontendGrammarCompiler {
public:
    QwenGrammar(text::GrammarCompiler& source, std::string_view config)
        : FrontendGrammarCompiler(source), protocol_(detect_qwen_chat_protocol(config)) {}
    std::unique_ptr<text::GrammarSession> compile(const PreparedPrompt& prepared) const override {
        return compile_impl(prepared, false);
    }

    std::unique_ptr<text::GrammarSession> compile_async(const PreparedPrompt& prepared) const override {
        return compile_impl(prepared, true);
    }

private:
    QwenChatProtocol protocol_;
    std::unique_ptr<text::GrammarSession> compile_impl(const PreparedPrompt&, bool async) const;
};

std::unique_ptr<text::GrammarSession>
QwenGrammar::compile_impl(const PreparedPrompt& prepared, bool async) const {
    const auto& tc   = prepared.tool_contract;
    const auto& body = prepared.constraint;

    const bool active_tools = tc != nullptr && !tc->tools.empty();
    const bool use_tool_grammar =
        tc != nullptr && (tc->constrained || (body.has_value() && active_tools));

    if (!use_tool_grammar || (body && tc->tools.empty())) {
        if (!body) return nullptr;
        return async ? compiler.compile_async(*body, prepared.reasoning_close, prepared.continuation)
                     : compiler.compile(*body, prepared.reasoning_close, prepared.continuation);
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

    const std::string identity = build_cache_identity(*tc, body, protocol_);
    const bool combined_body   = combined_json_tools(body, tc);
    auto state = tc->tools.empty()
                     ? nullptr
                     : make_tool_name_constraint(compiler.vocabulary(), prepared.reasoning_close,
                                                 combined_body);

    const auto build = [&] {
        return text::detail::wrap_xgrammar(build_qwen_tool_xgrammar(*tc, body, protocol_));
    };
    if (async)
        return compiler.compile_model_async(identity, build, prepared.reasoning_close,
                                            prepared.continuation, std::move(state));
    return compiler.compile_model(identity, build, prepared.reasoning_close,
                                  prepared.continuation, std::move(state));
}

} // namespace

std::unique_ptr<FrontendGrammarCompiler> qwen_grammar(text::GrammarCompiler& compiler,
                                                      std::string_view config) {
    return std::make_unique<QwenGrammar>(compiler, config);
}

} // namespace ninfer::frontend
