#include "qwen/internal.h"
#include "qwen4_template.h"
#include "text_unicode.h"

#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/text/jinja.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::frontend {

std::span<const std::string_view> qwen_visible_added_tokens(QwenChatProtocol protocol) noexcept {
    static constexpr std::array markers{qwen_detail::kThinkClose, qwen_detail::kToolOpen,
                                        qwen_detail::kToolClose};
    if (protocol == QwenChatProtocol::Qwen4) return markers;
    return {};
}

QwenChatProtocol detect_qwen_chat_protocol(std::string_view tokenizer_config_json) {
    if (tokenizer_config_json.empty()) return QwenChatProtocol::Legacy;
    try {
        const auto doc    = json::Doc::parse(tokenizer_config_json);
        const auto config = doc.root();
        if (config.find("tokenizer_class").try_string() == "Qwen4Tokenizer")
            return QwenChatProtocol::Qwen4;
        const auto added = config.find("added_tokens_decoder");
        if (!added.is_object() ||
            config.ptr("/response_template/fields/reasoning_content/close").try_string() !=
                qwen_detail::kThinkClose)
            return QwenChatProtocol::Legacy;
        for (auto marker : qwen_visible_added_tokens(QwenChatProtocol::Qwen4)) {
            bool found = false;
            for (const auto& [id, token] : added.object()) {
                if (token.find("content").try_string() == marker &&
                    token.find("special").try_bool() == true) {
                    found = true;
                    break;
                }
            }
            if (!found) return QwenChatProtocol::Legacy;
        }
        return QwenChatProtocol::Qwen4;
    } catch (const json::JsonError&) { return QwenChatProtocol::Legacy; }
}

namespace {

using namespace qwen_detail;

// Canonical Qwen3.5/3.8 fallback template used when TextFrontendConfig::chat_template_source is
// empty (real deployments always load the model artifact's embedded chat_template.jinja).
constexpr std::string_view kDefaultQwenChatTemplate = R"JINJA(
{%- macro render_content(content) -%}
{%- if content is string -%}
{{- content -}}
{%- elif content is iterable and content is not mapping -%}
{%- for item in content -%}
{%- if item.type == 'image' -%}
{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
{%- elif item.type == 'video' -%}
{{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
{%- elif 'text' in item -%}
{{- item.text -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- endmacro -%}
{%- if tools -%}
{{- '<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>' -}}
{%- for tool in tools -%}
{{- '\n' -}}
{{- tool | tojson -}}
{%- endfor -%}
{{- '\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>' -}}
{%- if messages and messages[0].role == 'system' -%}
{%- set sys_c = render_content(messages[0].content) -%}
{%- if sys_c -%}
{{- '\n\n' + sys_c -}}
{%- endif -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{%- if messages and messages[0].role == 'system' -%}
{{- '<|im_start|>system\n' + render_content(messages[0].content) + '<|im_end|>\n' -}}
{%- endif -%}
{%- endif -%}
{%- set ns = namespace(last_query_index=-1) -%}
{%- for m in messages -%}
{%- if m.role == 'user' -%}
{%- set ns.last_query_index = loop.index0 -%}
{%- endif -%}
{%- endfor -%}
{%- for m in messages -%}
{%- if m.role == 'system' and loop.first -%}
{%- elif m.role == 'tool' -%}
{{- '<|im_start|>user\n<tool_response>\n' + render_content(m.content) + '\n</tool_response><|im_end|>\n' -}}
{%- elif m.role == 'assistant' -%}
{%- set rc = m.reasoning_content if m.reasoning_content is defined and m.reasoning_content is string else '' -%}
{%- if (preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index) and rc -%}
{{- '<|im_start|>assistant\n<think>\n' + rc + '\n</think>\n\n' + render_content(m.content) -}}
{%- else -%}
{{- '<|im_start|>assistant\n' + render_content(m.content) -}}
{%- endif -%}
{%- if m.tool_calls is defined and m.tool_calls -%}
{%- for tc in m.tool_calls -%}
{%- set fn = tc.function if tc.function is defined else tc -%}
{{- '\n<tool_call>\n<function=' + fn.name + '>\n' -}}
{%- if fn.arguments is defined and fn.arguments is mapping -%}
{%- for k, v in fn.arguments|items -%}
{{- '<parameter=' + k + '>\n' -}}
{%- if v is string -%}
{{- v -}}
{%- else -%}
{{- v | tojson -}}
{%- endif -%}
{{- '\n</parameter>\n' -}}
{%- endfor -%}
{%- endif -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + render_content(m.content) + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}
{{- '<think>\n\n</think>\n\n' -}}
{%- else -%}
{{- '<think>\n' -}}
{%- endif -%}
{%- endif -%}
)JINJA";

bool is_reserved_template_key(std::string_view key) noexcept {
    static const std::unordered_set<std::string_view> kReserved{
        "messages",
        "tools",
        kControlSegment,
        kDataSegment,
        "add_generation_prompt",
        "continue_final_message",
        "bos_token",
        "eos_token",
        "pad_token",
        "unk_token",
        "sep_token",
        "cls_token",
        "mask_token",
        "additional_special_tokens",
    };
    return kReserved.contains(key);
}

void merge_json_object(json::MutDoc& doc, json::MutVal dst, json::Val src, bool reject_reserved) {
    if (!src.is_object()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "chat_template_kwargs must be a JSON object");
    }
    for (const auto& [k, v] : src.object()) {
        if (reject_reserved && is_reserved_template_key(k)) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat_template_kwargs cannot override reserved key: " +
                                   std::string(k));
        }
        doc.obj_put(dst, k, doc.copy(v));
    }
}

std::vector<TokenId> byte_tokens(std::string_view bytes) {
    std::vector<TokenId> tokens;
    tokens.reserve(bytes.size());
    for (unsigned char byte : bytes) tokens.push_back(byte);
    return tokens;
}

std::string_view qwen38_effort(std::string_view effort) {
    if (effort == "minimal") return "low";
    if (effort == "high" || effort == "max") return "xhigh";
    return effort;
}

std::string_view qwen4_effort(std::string_view effort) {
    if (effort == "none") return "off";
    if (effort == "minimal") return "low";
    if (effort == "medium") return "high";
    if (effort == "max") return "xhigh";
    if (effort == "off" || effort == "low" || effort == "high" || effort == "xhigh") return effort;
    throw RequestError(RequestErrorKind::InvalidRequest,
                       "invalid reasoning_effort template parameter");
}

void validate_qwen4_tokenizer(const text::Tokenizer& tokenizer) {
    const auto visible = qwen_visible_added_tokens(QwenChatProtocol::Qwen4);
    for (const auto marker : {std::string_view("<|im_start|>"), std::string_view("<|im_end|>"),
                              kThinkOpen, kThinkClose, kToolOpen, kToolClose}) {
        const auto ids = tokenizer.encode(marker);
        if (ids.size() != 1 || ids == tokenizer.encode(marker, {.parse_added_tokens = false}))
            throw std::invalid_argument("Qwen4 tokenizer must provide an added token for " +
                                        std::string(marker));
        if (std::ranges::find(visible, marker) != visible.end() &&
            tokenizer.decoded_token(ids.front()).special)
            throw std::invalid_argument("Qwen4 tokenizer must expose " + std::string(marker) +
                                        " via visible_added_tokens");
    }
}

void add_segment_markers(json::MutDoc& ctx, json::MutVal root,
                         std::vector<text::TemplateInputRegion>& regions) {
    ctx.obj_put(root, kControlSegment, ctx.str(""));
    ctx.obj_put(root, kDataSegment, ctx.str(""));
    regions.push_back({"/" + std::string(kControlSegment), kControlTag});
    regions.push_back({"/" + std::string(kDataSegment), kDataTag});
}

std::optional<text::ByteSpan> unique_region(const text::TemplateOutput& output, std::uint32_t tag) {
    std::optional<text::ByteSpan> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag) continue;
        if (result) return std::nullopt;
        result = text::ByteSpan{region.begin, region.end};
    }
    return result;
}

void validate_protocol(const text::JinjaTemplate& tmpl, QwenChatProtocol protocol,
                       json::MutVal special_tokens, std::span<const std::string> controls) {
    auto ctx = json::MutDoc::parse(R"({
        "add_generation_prompt":false, "continue_final_message":false,
        "messages":[
            {"role":"user","content":"Question"},
            {"role":"assistant","content":"","reasoning_content":"Plan","tool_calls":[
                {"type":"function","id":"call","function":{"name":"lookup","arguments":{}}}]},
            {"role":"tool","tool_call_id":"call","content":"Result"}],
        "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]
    })");
    for (const auto& [key, value] : special_tokens.object())
        ctx.obj_put(ctx.root(), key, ctx.copy(value));
    constexpr std::uint32_t tool_tag = 3;
    std::vector<text::TemplateInputRegion> regions{{"/messages/2/content", tool_tag}};
    add_segment_markers(ctx, ctx.root(), regions);
    bool tight = false, standalone = false, control = false, data = false;
    try {
        const auto probe = tmpl.render(
            ctx.root(), {.checkpoint = {}, .regions = regions, .control_variables = controls});
        for (const auto& region : probe.regions) {
            control |= region.tag == kControlTag;
            data |= region.tag == kDataTag;
        }
        const auto tool   = unique_region(probe, tool_tag);
        const auto layout = inspect_prompt_layout(probe, {});
        for (const auto& turn : layout.messages) {
            if (!turn.closed) continue;
            const auto body =
                std::string_view(probe.text)
                    .substr(turn.content_begin, turn.content_end - turn.content_begin);
            if (turn.role == "assistant" && body.starts_with("<think>Plan</think>")) tight = true;
            if (turn.role == "tool" && tool && tool->begin == turn.content_begin &&
                tool->end + 1 == turn.content_end && body == "Result\n")
                standalone = true;
        }
    } catch (const std::invalid_argument& error) {
        // Legacy custom templates may support only a subset of conversations.
        if (protocol == QwenChatProtocol::Qwen4)
            throw std::invalid_argument(
                std::string("Qwen4 chat template tool-turn probe failed: ") + error.what());
    }
    if (protocol == QwenChatProtocol::Qwen4 && !(tight && standalone && control && data))
        throw std::invalid_argument("Qwen4 tokenizer requires tight thinking, standalone tool "
                                    "turns, and Qwen4 segment markers");
    if (protocol == QwenChatProtocol::Legacy && (control || data || (tight && standalone)))
        throw std::invalid_argument("legacy tokenizer cannot use a Qwen4 chat template");
}

// Legacy results carry no IDs on the model side. Keep protocol input items and
// Qwen4 media indices in wire order (the Qwen4 template sorts by call ID itself).
std::vector<std::size_t> prompt_order(const protocol::CanonicalRequest& request, bool qwen4) {
    const auto& messages = request.messages;
    std::vector<std::size_t> order;
    order.reserve(messages.size());
    std::unordered_set<std::string_view> seen;
    const auto invalid = [](std::string message) {
        throw RequestError(RequestErrorKind::InvalidRequest, std::move(message), "/messages");
    };
    for (std::size_t i = 0; i < messages.size();) {
        const auto& turn = messages[i];
        if (turn.role == "tool") invalid("tool result must immediately follow its assistant calls");
        order.push_back(i++);
        if (turn.tool_calls.empty()) continue;
        if (turn.role != "assistant") invalid("only assistant messages can contain tool calls");
        std::unordered_map<std::string_view, std::size_t> positions;
        for (std::size_t j = 0; j < turn.tool_calls.size(); ++j) {
            const auto& call = turn.tool_calls[j];
            if (call.incomplete) invalid("incomplete tool calls cannot enter history");
            if (call.id.empty()) continue;
            if (!seen.insert(call.id).second) invalid("duplicate tool call id: " + call.id);
            positions.emplace(call.id, j);
        }
        const auto first = i;
        std::vector<std::size_t> results(turn.tool_calls.size(), messages.size());
        while (i < messages.size() && messages[i].role == "tool") {
            const auto& result = messages[i];
            const auto pos     = positions.find(result.tool_call_id);
            if (pos == positions.end())
                invalid("tool result has no matching call in this group: " + result.tool_call_id);
            const auto index = pos->second;
            if (results[index] != messages.size())
                invalid("duplicate tool result: " + result.tool_call_id);
            if (request.api == protocol::ApiFormat::OpenAiResponses && !result.name.empty() &&
                result.name != turn.tool_calls[index].name)
                invalid("function_call_output identity does not match call_id");
            results[index] = i++;
        }
        for (std::size_t j = 0; j < i - first; ++j) {
            if (results[j] == messages.size())
                invalid("partial tool results must cover a prefix of the call group");
            order.push_back(qwen4 ? first + j : results[j]);
        }
    }
    return order;
}

json::MutVal prompt_function(json::MutDoc& ctx, const protocol::ToolDefinition& tool) {
    using Field       = protocol::ToolPromptField;
    auto fn           = ctx.obj();
    const auto append = [&](Field field) {
        switch (field) {
        case Field::Name:
            ctx.obj_put(fn, "name", ctx.str(tool.name));
            break;
        case Field::Description:
            ctx.obj_put(fn, "description", ctx.str(tool.description));
            break;
        case Field::Parameters:
            ctx.obj_put(fn, "parameters", ctx.copy(json::Doc::parse(tool.parameters_json).root()));
            break;
        case Field::Strict:
            ctx.obj_put(fn, "strict", ctx.boolean(tool.strict));
            break;
        case Field::InputExamples:
            ctx.obj_put(fn, "input_examples",
                        ctx.copy(json::Doc::parse(*tool.input_examples_json).root()));
            break;
        }
    };
    if (tool.prompt_fields.empty()) {
        // Direct C++ callers have no wire member order.
        append(Field::Name);
        if (tool.has_description || !tool.description.empty()) append(Field::Description);
        if (!tool.parameters_json.empty()) append(Field::Parameters);
        if (tool.input_examples_json) append(Field::InputExamples);
        if (tool.has_strict || tool.strict) append(Field::Strict);
    } else {
        for (auto field : tool.prompt_fields) append(field);
    }
    return fn;
}

json::MutVal tool_arguments(json::MutDoc& ctx, const protocol::ToolCallRecord& call,
                            std::size_t message, std::size_t index, QwenChatProtocol protocol) {
    const bool qwen4   = protocol == QwenChatProtocol::Qwen4;
    const auto invalid = [&](std::string reason) -> json::MutVal {
        auto diagnostic = "messages[" + std::to_string(message) + "].tool_calls[" +
                          std::to_string(index) + "] ('" + call.name + "'): arguments " + reason;
        throw RequestError(RequestErrorKind::InvalidRequest, std::move(diagnostic));
    };
    std::string_view bytes = call.arguments_json;
    if (qwen4) {
        namespace uni = text::unicode_internal;
        const auto range =
            uni::trim_utf8(bytes, true, true, uni::is_python_whitespace, "tool call arguments");
        bytes = bytes.substr(range.begin, range.end - range.begin);
    }
    if (bytes.empty()) return ctx.obj();
    try {
        const auto doc   = json::Doc::parse(bytes);
        const auto value = doc.root();
        if (value.is_object()) return ctx.copy(value);
        if (!qwen4) return invalid("must contain a JSON object");
        if (value.is_array()) {
            for (auto item : value.array())
                if (!item.is_object())
                    return invalid("must contain an object or an array of objects");
            return ctx.copy(value);
        }
        return invalid("must contain an object or an array of objects");
    } catch (const json::JsonError& e) {
        return invalid(std::string("contain invalid JSON: ") + e.what());
    }
}

std::vector<std::string> resolve_default_stops(const TextFrontendConfig& cfg) {
    if (!cfg.stop_strings.empty()) return cfg.stop_strings;
    std::vector<std::string> stops;
    if (cfg.tokenizer) {
        for (TokenId id : cfg.eos_token_ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= cfg.tokenizer->vocab_size()) continue;
            const auto piece = cfg.tokenizer->decoded_token(id).bytes;
            if (!piece.empty() &&
                std::ranges::find(stops, std::string(piece)) == stops.end()) {
                stops.emplace_back(piece);
            }
        }
    }
    if (stops.empty()) stops.emplace_back("<|im_end|>");
    return stops;
}

class QwenTextFrontend final : public TextFrontend {
public:
    explicit QwenTextFrontend(TextFrontendConfig cfg)
        : cfg_(std::move(cfg)), protocol_(detect_qwen_chat_protocol(cfg_.tokenizer_config_json)),
          three_level_effort_(cfg_.chat_template_source.find(
                                  "resolved_reasoning_effort not in ('xhigh', 'medium', 'low')") !=
                              std::string::npos),
          tmpl_(cfg_.chat_template_source.empty()
                    ? std::string(protocol_ == QwenChatProtocol::Qwen4
                                      ? std::string_view(kDefaultQwen4ChatTemplate)
                                      : kDefaultQwenChatTemplate)
                    : std::move(cfg_.chat_template_source),
                "qwen_chat_template"),
          default_stops_(resolve_default_stops(cfg_)) {
        if (protocol_ == QwenChatProtocol::Qwen4 && cfg_.tokenizer)
            validate_qwen4_tokenizer(*cfg_.tokenizer);
        special_tokens_.set_root(special_tokens_.obj());
        if (!cfg_.tokenizer_config_json.empty() && cfg_.tokenizer) {
            const auto config = json::Doc::parse(cfg_.tokenizer_config_json);
            for (const auto key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                                   "cls_token", "mask_token", "additional_special_tokens"}) {
                auto value = config.root().find(key);
                if (value.is_object()) value = value.find("content");
                if (!value.is_string() && !value.is_array()) continue;
                special_tokens_.obj_put(special_tokens_.root(), key, special_tokens_.copy(value));
                controls_.emplace_back(key);
            }
        }
        controls_.emplace_back(kControlSegment);
        controls_.emplace_back(kDataSegment);
        validate_protocol(tmpl_, protocol_, special_tokens_.root(), controls_);
        if (!cfg_.default_chat_template_kwargs_json.empty()) {
            const auto doc = json::Doc::parse(cfg_.default_chat_template_kwargs_json);
            if (!doc.root().is_object()) {
                throw std::invalid_argument(
                    "default_chat_template_kwargs_json must be a JSON object");
            }
        }
    }

    std::string_view family_name() const noexcept override { return "qwen"; }
    std::string_view model_id() const noexcept override { return cfg_.model_id; }

    std::string decode_token_bytes(TokenId id) const override {
        if (cfg_.tokenizer) {
            return std::string(cfg_.tokenizer->decode_token_bytes(id, /*skip_special_tokens=*/false));
        }
        if (id >= 0 && id < 256) { return std::string(1, static_cast<char>(id)); }
        return {};
    }

    PreparedPrompt prepare_prompt(const protocol::CanonicalRequest& request,
                                  const PrepareOptions& options) const override {
        PreparedPrompt pp;
        const bool qwen4 = protocol_ == QwenChatProtocol::Qwen4;
        pp.chat_protocol = protocol_;
        pp.namespace_id = cfg_.cache_namespace_id;
        pp.constraint   = request.constraint;
        const SamplingPreset fallback_thinking{
            .temperature       = 1.0f,
            .top_k             = 20,
            .top_p             = 0.95f,
            .min_p             = 0.0f,
            .presence_penalty  = 0.0f,
            .frequency_penalty = 0.0f,
        };
        const SamplingPreset fallback_non_thinking =
            qwen4 ? SamplingPreset{.temperature       = 0.7f,
                                   .top_k             = 20,
                                   .top_p             = 0.8f,
                                   .min_p             = 0.0f,
                                   .presence_penalty  = 1.5f,
                                   .frequency_penalty = 0.0f}
                  : fallback_thinking;
        const SamplingPreset thinking_preset =
            options.sampling_defaults.has_presets ? options.sampling_defaults.thinking
                                                  : fallback_thinking;
        const SamplingPreset non_thinking_preset =
            options.sampling_defaults.has_presets ? options.sampling_defaults.non_thinking
                                                  : fallback_non_thinking;
        pp.sampling_defaults = non_thinking_preset;

        text::EncodeOptions encode_options;
        if (options.max_prompt_tokens) encode_options.max_tokens = options.max_prompt_tokens;

        // Raw completions bypass chat template rendering.
        if (request.api == protocol::ApiFormat::OpenAiCompletions) {
            validate_output_stops(request, false);
            if (!request.raw_prompt_tokens.empty()) {
                const auto n =
                    std::min(request.raw_prompt_tokens.size(), encode_options.max_tokens);
                pp.token_ids.assign(request.raw_prompt_tokens.begin(),
                                    request.raw_prompt_tokens.begin() + n);
            } else {
                pp.rendered_prompt = request.raw_prompt;
                pp.token_ids       = cfg_.tokenizer
                                         ? cfg_.tokenizer->encode(pp.rendered_prompt, encode_options)
                                         : byte_tokens(std::string_view(pp.rendered_prompt)
                                                           .substr(0, encode_options.max_tokens));
            }
            pp.truncated_prompt_budget = pp.token_ids.size() == encode_options.max_tokens;
            return pp;
        }

        if (qwen4 && request.messages.empty())
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat requires at least one message");
        if (request.continue_final_message &&
            (request.messages.empty() || request.messages.back().role != "assistant")) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "continue_final_message requires the final message to have role "
                               "'assistant'");
        }

        // Build & validate tool contract before rendering so invalid tool_choice / strict schemas
        // fail cleanly with HTTP 400.
        pp.tool_contract = tool_contract(request);

        validate_output_stops(request, pp.tool_contract && pp.tool_contract->constrained);

        // Validate combined constraint + active tools early (both Router & Serve reject non-JSON
        // output constraints combined with active tools).
        if (pp.constraint.has_value() && pp.tool_contract && !pp.tool_contract->tools.empty()) {
            const auto k = pp.constraint->kind;
            if (k != OutputConstraintKind::JsonObject && k != OutputConstraintKind::JsonSchema) {
                throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                                   "active tools can only be combined with json_object or "
                                   "json_schema response_format");
            }
        }

        auto ctx  = template_parameters(request);
        auto root = ctx.root();
        std::vector<text::TemplateInputRegion> regions;
        std::vector<std::uint32_t> media_tags, continuation_tags;
        if (qwen4) add_segment_markers(ctx, root, regions);
        const auto tag = [&](std::string pointer) {
            const auto id = static_cast<std::uint32_t>(regions.size() + 1);
            regions.push_back({std::move(pointer), id});
            return id;
        };

        // Keep each Qwen4 content part separate so the template can mark its boundaries.
        std::vector<std::uint8_t> media_is_video;
        auto msgs = ctx.arr();
        if (request.instructions && !request.instructions->empty()) {
            auto system = ctx.obj();
            ctx.obj_put(system, "role", ctx.str("system"));
            ctx.obj_put(system, "content", ctx.str(*request.instructions));
            ctx.arr_push(msgs, system);
        }
        std::vector<bool> input_msg_had_reasoning;
        input_msg_had_reasoning.reserve(request.messages.size());

        for (const auto mi : prompt_order(request, qwen4)) {
            const auto& m = request.messages[mi];
            input_msg_had_reasoning.push_back(m.role == "assistant" &&
                                              !m.reasoning_content.empty());
            auto mo = ctx.obj();
            ctx.obj_put(mo, "role", ctx.str(m.role));

            if (qwen4 && (m.role == "system" || m.role == "developer") &&
                (m.has_media() || !m.reasoning_content.empty() || !m.tool_calls.empty() ||
                 !m.tool_call_id.empty()))
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "system and developer messages may contain only text");
            const bool continuing =
                qwen4 && request.continue_final_message && mi + 1 == request.messages.size();
            if (continuing &&
                (m.has_media() || !m.reasoning_content.empty() || !m.tool_calls.empty()))
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "assistant continuation requires a text-only final turn");
            const auto content_path = [&] {
                return "/messages/" + std::to_string(msgs.size()) + "/content";
            };
            const bool tool_error = m.role == "tool" && m.tool_result_is_error;
            if (!m.has_media() && (!qwen4 || m.parts.size() < 2)) {
                std::string content;
                if (tool_error) content.append("[tool_error]\n");
                content.append(qwen4 && !m.parts.empty() ? m.parts.front().text : m.content);
                ctx.obj_put(mo, "content", ctx.str(content));
                if (continuing) continuation_tags.push_back(tag(content_path()));
            } else {
                auto content_arr = ctx.arr();
                const auto item_path = [&] {
                    return content_path() + "/" + std::to_string(content_arr.size());
                };
                const auto append_text = [&](std::string_view bytes) {
                    auto item = ctx.obj();
                    ctx.obj_put(item, "type", ctx.str("text"));
                    ctx.obj_put(item, "text", ctx.str(bytes));
                    if (continuing) continuation_tags.push_back(tag(item_path() + "/text"));
                    ctx.arr_push(content_arr, item);
                };
                const auto append_media = [&](const protocol::MediaRef& ref) {
                    const bool video = ref.kind == "video";
                    pp.media_refs.push_back(ref);
                    media_is_video.push_back(video ? 1U : 0U);
                    auto item = ctx.obj();
                    ctx.obj_put(item, "type", ctx.str(video ? "video" : "image"));
                    if (qwen4) {
                        ctx.obj_put(item, "ninfer_media_anchor", ctx.str(""));
                        media_tags.push_back(tag(item_path() + "/ninfer_media_anchor"));
                    }
                    ctx.arr_push(content_arr, item);
                };
                if (tool_error) append_text("[tool_error]\n");
                if (!m.parts.empty()) {
                    for (const auto& part : m.parts) {
                        if (part.kind == protocol::ContentPart::Kind::Text)
                            append_text(part.text);
                        else if (part.media_index < m.media.size())
                            append_media(m.media[part.media_index]);
                        else
                            throw RequestError(RequestErrorKind::InvalidRequest,
                                               "content part refers to missing media");
                    }
                } else {
                    // Direct C++ callers may supply media and content without structured parts.
                    for (const auto& ref : m.media) append_media(ref);
                    if (!m.content.empty()) append_text(m.content);
                }
                ctx.obj_put(mo, "content", content_arr);
            }

            if (!m.name.empty()) ctx.obj_put(mo, "name", ctx.str(m.name));
            if (!m.tool_call_id.empty()) ctx.obj_put(mo, "tool_call_id", ctx.str(m.tool_call_id));
            if (!m.reasoning_content.empty()) {
                ctx.obj_put(mo, "reasoning_content", ctx.str(m.reasoning_content));
            }
            if (!m.tool_calls.empty()) {
                auto tcs = ctx.arr();
                for (std::size_t j = 0; j < m.tool_calls.size(); ++j) {
                    const auto& tc = m.tool_calls[j];
                    auto tco       = ctx.obj();
                    if (!qwen4 || !tc.id.empty()) ctx.obj_put(tco, "id", ctx.str(tc.id));
                    ctx.obj_put(tco, "type", ctx.str("function"));
                    auto fn = ctx.obj();
                    ctx.obj_put(fn, "name", ctx.str(tc.name));

                    ctx.obj_put(fn, "arguments", tool_arguments(ctx, tc, mi, j, protocol_));
                    ctx.obj_put(tco, "function", fn);
                    ctx.arr_push(tcs, tco);
                }
                ctx.obj_put(mo, "tool_calls", tcs);
            }
            ctx.arr_push(msgs, mo);
        }
        ctx.obj_put(root, "messages", msgs);

        // Always keep declared tools in prompt (including when tool_choice == None) so
        // multi-turn conversations preserve prefix cache; output grammar/decoder enforces None.
        if (!request.tools.empty()) {
            auto tools_arr = ctx.arr();
            for (const auto& t : request.tools) {
                auto to = ctx.obj();
                ctx.obj_put(to, "type", ctx.str("function"));
                ctx.obj_put(to, "function", prompt_function(ctx, t));
                ctx.arr_push(tools_arr, to);
            }
            ctx.obj_put(root, "tools", tools_arr);
        }

        const bool add_gen =
            !request.continue_final_message && request.add_generation_prompt.value_or(true);
        ctx.obj_put(root, "add_generation_prompt", ctx.boolean(add_gen));
        if (qwen4 || request.continue_final_message)
            ctx.obj_put(root, "continue_final_message",
                        ctx.boolean(request.continue_final_message));

        text::TemplateOutput rendered;
        try {
            rendered = tmpl_.render(
                root, {.checkpoint = {}, .regions = regions, .control_variables = controls_});
            if (qwen4) pp.segment_boundaries = extract_segment_boundaries(rendered);
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception& e) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               std::string("chat template render failed: ") + e.what());
        }

        // Handle continue_final_message when template appended trailing <|im_end|>\n to the final
        // assistant turn.
        if (!qwen4 && request.continue_final_message) {
            constexpr std::string_view kImEndNl = "<|im_end|>\n";
            constexpr std::string_view kImEnd   = "<|im_end|>";
            const auto trim_if_template_tail    = [&](std::string_view suffix) -> bool {
                if (rendered.text.size() < suffix.size() || !rendered.text.ends_with(suffix)) {
                    return false;
                }
                const std::size_t beg = rendered.text.size() - suffix.size();
                if (text::overlaps(rendered.literal_spans, beg, rendered.text.size())) return false;
                rendered.text.resize(beg);
                return true;
            };
            if (!trim_if_template_tail(kImEndNl)) { (void)trim_if_template_tail(kImEnd); }
        }

        auto layout = inspect_prompt_layout(rendered, media_is_video, media_tags);
        if (qwen4 && request.continue_final_message) {
            // Keep the exact rendered assistant content, including any framing-like user bytes.
            std::optional<text::ByteSpan> content;
            for (const auto id : continuation_tags) {
                const auto part = unique_region(rendered, id);
                if (!part || (content && part->begin != content->end))
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "ambiguous assistant continuation in chat template");
                if (!content) content = part;
                content->end = part->end;
            }
            if (!content || layout.messages.empty() || layout.messages.back().role != "assistant" ||
                content->begin < layout.messages.back().content_begin ||
                content->end > layout.messages.back().content_end)
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "chat template does not expose the final assistant content");
            pp.continuation = rendered.text.substr(content->begin, content->end - content->begin);
            if (content->end < rendered.text.size()) {
                rendered.text.resize(content->end);
                std::erase_if(rendered.literal_spans,
                              [&](auto span) { return span.begin >= content->end; });
                if (!rendered.literal_spans.empty()) {
                    auto& last = rendered.literal_spans.back();
                    last.end   = std::min(last.end, content->end);
                }
                std::erase_if(pp.segment_boundaries, [&](auto cut) { return cut >= content->end; });
                layout = inspect_prompt_layout(rendered, media_is_video, media_tags);
            }
        }

        pp.rendered_prompt     = std::move(rendered.text);
        pp.literal_spans       = std::move(rendered.literal_spans);
        pp.media_placeholders  = std::move(layout.media_placeholders);
        pp.starts_in_reasoning = layout.starts_in_reasoning;
        if (pp.starts_in_reasoning) {
            pp.sampling_defaults = thinking_preset;
            pp.reasoning_close   = qwen4 ? kThinkClose : kCanonicalReasoningCloseSerialization;
            if (request.thinking_budget && request.enable_thinking != false) {
                pp.thinking_budget = request.thinking_budget;
                pp.reasoning_close_tokens =
                    cfg_.tokenizer
                        ? cfg_.tokenizer->encode(pp.reasoning_close, {.parse_added_tokens = true})
                        : byte_tokens(pp.reasoning_close);
                if (pp.reasoning_close_tokens.empty())
                    throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                       "thinking budget requires model reasoning close tokens");
            }
        }
        if (!qwen4 && request.continue_final_message && !layout.messages.empty() &&
            layout.messages.back().role == "assistant") {
            const auto& final_msg = layout.messages.back();
            const std::string_view body =
                std::string_view(pp.rendered_prompt)
                    .substr(final_msg.content_begin,
                            final_msg.content_end - final_msg.content_begin);
            if (pp.starts_in_reasoning) {
                pp.continuation.clear();
            } else {
                const auto close_pos = body.find(kThinkClose);
                if (close_pos != std::string_view::npos) {
                    std::size_t off = close_pos + kThinkClose.size();
                    while (off < body.size() && (body[off] == '\r' || body[off] == '\n')) ++off;
                    pp.continuation.assign(body.substr(off));
                } else {
                    pp.continuation.assign(body);
                }
            }
        }

        // Collect semantic message boundaries and detect any history thinking rewrite frontier
        // (for Stage 4 CapturePlan prefix cache anchoring).
        std::optional<std::size_t> rewrite_boundary_idx;
        std::size_t assistant_seen_idx = 0;
        for (std::size_t i = 0; i < layout.messages.size(); ++i) {
            const auto& lm = layout.messages[i];
            if (!lm.closed) continue;
            if (lm.role == "assistant") {
                // Find the assistant_seen_idx-th assistant message in request.messages.
                std::size_t match_i = 0;
                std::size_t count   = 0;
                bool had_reasoning  = false;
                for (; match_i < request.messages.size(); ++match_i) {
                    if (request.messages[match_i].role == "assistant") {
                        if (count == assistant_seen_idx) {
                            had_reasoning = input_msg_had_reasoning[match_i];
                            break;
                        }
                        ++count;
                    }
                }
                ++assistant_seen_idx;
                if (had_reasoning && !rewrite_boundary_idx.has_value()) {
                    const std::string_view body =
                        std::string_view(pp.rendered_prompt)
                            .substr(lm.content_begin, lm.content_end - lm.content_begin);
                    if (!body.starts_with(kThinkOpen) ||
                        (qwen4 && body.starts_with("<think></think>"))) {
                        // This assistant message's <think> was stripped by template!
                        // The last unrewritten boundary is the previous closed message (if any).
                        if (!pp.semantic_byte_boundaries.empty()) {
                            rewrite_boundary_idx = pp.semantic_byte_boundaries.size() - 1;
                        }
                    }
                }
            }
            pp.semantic_byte_boundaries.push_back(lm.end);
            pp.semantic_boundary_roles.push_back(lm.role);
        }
        pp.rewrite_recovery_boundary_index = rewrite_boundary_idx;

        // Deferred multimodal tokenization: skip dummy placeholder encoding when caller (Serve)
        // will immediately run single-pass literal_spans-protected segmented tokenization!
        if (options.defer_multimodal_tokenization && pp.has_multimodal()) {
            pp.tokenized = false;
            return pp;
        }

        // Single-pass tokenization (pure text OR pure-CPU ninfer-router affinity routing).
        std::vector<std::size_t> all_byte_offsets;
        all_byte_offsets.reserve(pp.media_placeholders.size() + pp.semantic_byte_boundaries.size());
        for (const auto& mp : pp.media_placeholders) all_byte_offsets.push_back(mp.byte_begin);
        for (std::size_t b : pp.semantic_byte_boundaries) all_byte_offsets.push_back(b);

        const std::uint32_t bt = std::max(1U, cfg_.block_tokens);
        if (cfg_.tokenizer) {
            auto bres = cfg_.tokenizer->encode_segmented_with_boundaries(
                pp.rendered_prompt, all_byte_offsets, pp.segment_boundaries, encode_options,
                pp.literal_spans);
            pp.token_ids = std::move(bres.input_ids);
            pp.truncated_prompt_budget = pp.token_ids.size() == encode_options.max_tokens;
            if (pp.truncated_prompt_budget) return pp;

            const std::size_t n_media = pp.media_placeholders.size();
            for (std::size_t i = 0; i < n_media; ++i) {
                const std::size_t tok_off =
                    (i < bres.boundaries.size())
                        ? bres.boundaries[i].exact_frontier.value_or(
                              bres.boundaries[i].stable_frontier)
                        : 0U;
                pp.mm_tags.push_back(context::MultimodalTag{
                    static_cast<std::uint32_t>(tok_off / bt),
                    hash_media_ref(pp.media_refs[pp.media_placeholders[i].media_index])});
            }
            for (std::size_t j = 0; j < pp.semantic_byte_boundaries.size(); ++j) {
                const std::size_t bi = n_media + j;
                const std::size_t tok_off =
                    (bi < bres.boundaries.size())
                        ? bres.boundaries[bi].exact_frontier.value_or(
                              bres.boundaries[bi].stable_frontier)
                        : pp.token_ids.size();
                const bool is_sys = (j == 0 && pp.semantic_boundary_roles[j] == "system");
                pp.semantic_boundaries.push_back(SemanticBoundary{
                    static_cast<std::uint32_t>(tok_off), pp.semantic_boundary_roles[j], is_sys});
            }
        } else {
            pp.token_ids = byte_tokens(
                std::string_view(pp.rendered_prompt).substr(0, encode_options.max_tokens));
            pp.truncated_prompt_budget = pp.token_ids.size() == encode_options.max_tokens;
            if (pp.truncated_prompt_budget) return pp;
            for (std::size_t i = 0; i < pp.media_placeholders.size(); ++i) {
                pp.mm_tags.push_back(context::MultimodalTag{
                    static_cast<std::uint32_t>(pp.media_placeholders[i].byte_begin / bt),
                    hash_media_ref(pp.media_refs[pp.media_placeholders[i].media_index])});
            }
            for (std::size_t j = 0; j < pp.semantic_byte_boundaries.size(); ++j) {
                const bool is_sys = (j == 0 && pp.semantic_boundary_roles[j] == "system");
                pp.semantic_boundaries.push_back(SemanticBoundary{
                    static_cast<std::uint32_t>(pp.semantic_byte_boundaries[j]),
                    pp.semantic_boundary_roles[j], is_sys});
            }
        }

        if (rewrite_boundary_idx.has_value() &&
            *rewrite_boundary_idx < pp.semantic_boundaries.size()) {
            pp.rewrite_recovery_frontier = pp.semantic_boundaries[*rewrite_boundary_idx].token_offset;
        }
        return pp;
    }

    std::unique_ptr<StreamingOutputDecoder>
    create_output_decoder(const protocol::CanonicalRequest& request,
                          const PreparedPrompt* prepared) const override {
        bool starts_in_reasoning = false;
        std::shared_ptr<const ToolCallOutputContract> contract;
        std::string continuation;
        if (prepared != nullptr) {
            starts_in_reasoning = prepared->starts_in_reasoning;
            contract            = prepared->tool_contract;
            continuation        = prepared->continuation;
        } else {
            // Standalone call (e.g., unit test without passing PreparedPrompt): derive faithfully.
            if (protocol_ == QwenChatProtocol::Qwen4) {
                const auto ctx      = template_parameters(request);
                starts_in_reasoning = ctx.root().at("enable_thinking").as_bool();
            } else if (request.enable_thinking.has_value()) {
                starts_in_reasoning = *request.enable_thinking;
            } else if (request.reasoning_effort.has_value()) {
                starts_in_reasoning = (*request.reasoning_effort != "none");
            } else {
                starts_in_reasoning = true; // Qwen3.5/3.8 template default
            }
            contract = tool_contract(request);
            validate_output_stops(request, contract && contract->constrained);
        }

        const auto& body       = prepared ? prepared->constraint : request.constraint;
        const bool combined    = combined_json_tools(body, contract);
        const auto protocol    = prepared ? prepared->chat_protocol : protocol_;
        std::string_view close = kThinkClose;
        if (starts_in_reasoning && (body || (contract && contract->constrained))) {
            close = prepared ? std::string_view(prepared->reasoning_close)
                    : protocol == QwenChatProtocol::Qwen4 ? kThinkClose
                                                          : kCanonicalReasoningCloseSerialization;
        }
        return make_qwen_output_decoder(cfg_.tokenizer, cfg_.eos_token_ids, default_stops_,
                                        request.sampling.stop_strings, starts_in_reasoning, close,
                                        std::move(contract), protocol, std::move(continuation),
                                        combined);
    }

private:
    std::shared_ptr<const ToolCallOutputContract>
    tool_contract(const protocol::CanonicalRequest& request) const {
        const auto level =
            std::max(cfg_.tool_strict_level,
                     request.tool_constraints.value_or(protocol::ToolStrictLevel::Function));
        return select_tool_call_contract(build_tool_call_output_contract(request.tools),
                                         request.tool_choice, level);
    }

    json::MutDoc template_parameters(const protocol::CanonicalRequest& request) const {
        const bool qwen4 = protocol_ == QwenChatProtocol::Qwen4;
        json::MutDoc ctx;
        auto root = ctx.copy(special_tokens_.root());

        // 1. Server-level --default-chat-template-kwargs
        if (!cfg_.default_chat_template_kwargs_json.empty()) {
            const auto ddoc = json::Doc::parse(cfg_.default_chat_template_kwargs_json);
            merge_json_object(ctx, root, ddoc.root(), /*reject_reserved=*/true);
        }

        // 2. Request-level chat_template_kwargs
        bool req_set_thinking = request.enable_thinking.has_value();
        bool req_set_effort   = request.reasoning_effort.has_value();
        if (!request.chat_template_kwargs_json.empty()) {
            const auto rdoc = json::Doc::parse(request.chat_template_kwargs_json);
            merge_json_object(ctx, root, rdoc.root(), /*reject_reserved=*/true);
            if (const auto et = rdoc.root().find("enable_thinking"); et.valid() && !et.is_null()) {
                req_set_thinking = true;
            }
            if (const auto ef = rdoc.root().find("reasoning_effort"); ef.valid() && !ef.is_null()) {
                req_set_effort = true;
            }
            // Compare the request's raw options before folding Qwen4 aliases.
            if (qwen4) {
                const auto effort = rdoc.root().find("reasoning_effort").try_string();
                if (request.reasoning_effort && effort &&
                    protocol::detail::canonical_effort(*request.reasoning_effort) !=
                        protocol::detail::canonical_effort(*effort))
                    throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                       "conflicting reasoning_effort values");
                const auto check_bool = [&](std::string_view key, std::optional<bool> option) {
                    const auto value = rdoc.root().find(key).try_bool();
                    if (option && value && option != value)
                        throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                           "conflicting " + std::string(key) + " values");
                };
                check_bool("enable_thinking", request.enable_thinking);
                check_bool("preserve_thinking", request.preserve_thinking);
            }
        }

        // Explicit request thinking/effort overrides opposite-axis server defaults cleanly.
        if (req_set_effort && !req_set_thinking) ctx.obj_remove(root, "enable_thinking");
        if (req_set_thinking && !req_set_effort) ctx.obj_remove(root, "reasoning_effort");

        // Normalize null template options out so template defaults apply cleanly.
        for (const char* key :
             {"enable_thinking", "preserve_thinking", "reasoning_effort", "add_vision_id"}) {
            const auto v = root.find(key);
            if (v.valid() && v.is_null()) ctx.obj_remove(root, key);
        }

        // 3. Explicit normalized request options override defaults.
        if (request.enable_thinking.has_value()) {
            ctx.obj_put(root, "enable_thinking", ctx.boolean(*request.enable_thinking));
        }
        if (request.preserve_thinking.has_value()) {
            ctx.obj_put(root, "preserve_thinking", ctx.boolean(*request.preserve_thinking));
        }
        // Validate boolean types for standard Qwen template kwargs.
        for (const char* key : {"enable_thinking", "preserve_thinking", "add_vision_id"}) {
            const auto v = root.find(key);
            if (v.valid() && !v.is_bool()) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   std::string(key) + " must be a boolean");
            }
        }

        if (request.reasoning_effort)
            ctx.obj_put(root, "reasoning_effort", ctx.str(*request.reasoning_effort));
        if (const auto value = root.find("reasoning_effort"); value) {
            if (!value.is_string())
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "invalid reasoning_effort template parameter");
            const auto effort   = qwen4 ? qwen4_effort(value.as_string()) : value.as_string();
            const bool thinking = effort != (qwen4 ? "off" : "none");
            const auto enabled  = root.find("enable_thinking").try_bool();
            if (enabled && *enabled != thinking &&
                (qwen4 || !request.reasoning_effort || request.enable_thinking))
                throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                   "reasoning_effort conflicts with enable_thinking");
            ctx.obj_put(root, "enable_thinking", ctx.boolean(thinking));
            if (qwen4)
                ctx.obj_put(root, "reasoning_effort", ctx.str(effort));
            else if (!thinking)
                ctx.obj_remove(root, "reasoning_effort");
            else if (three_level_effort_)
                ctx.obj_put(root, "reasoning_effort", ctx.str(qwen38_effort(effort)));
        }
        if (qwen4) {
            if (!root.contains("enable_thinking"))
                ctx.obj_put(root, "enable_thinking", ctx.boolean(!request.continue_final_message));
            if (!root.contains("preserve_thinking"))
                ctx.obj_put(root, "preserve_thinking", ctx.boolean(true));
            if (request.continue_final_message && root.at("enable_thinking").as_bool())
                throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                                   "assistant continuation requires disabled thinking");
        }
        ctx.set_root(root);
        return ctx;
    }

    TextFrontendConfig cfg_;
    QwenChatProtocol protocol_;
    bool three_level_effort_;
    text::JinjaTemplate tmpl_;
    json::MutDoc special_tokens_;
    std::vector<std::string> controls_;
    std::vector<std::string> default_stops_;
};

} // namespace

std::unique_ptr<TextFrontend> make_qwen_text_frontend(TextFrontendConfig cfg) {
    return std::make_unique<QwenTextFrontend>(std::move(cfg));
}

} // namespace ninfer::frontend
