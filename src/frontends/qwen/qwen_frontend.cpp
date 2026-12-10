#include "qwen/internal.h"

#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/core/log.h"
#include "ninfer/text/jinja.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::frontend {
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
        "messages",        "tools",
        "add_generation_prompt",
        "continue_final_message",
        "bos_token",       "eos_token",
        "pad_token",       "unk_token",
        "sep_token",       "cls_token",
        "mask_token",      "additional_special_tokens",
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
        : cfg_(std::move(cfg)),
          tmpl_(cfg_.chat_template_source.empty() ? std::string(kDefaultQwenChatTemplate)
                                                  : cfg_.chat_template_source,
                "qwen_chat_template"),
          default_stops_(resolve_default_stops(cfg_)) {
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
        pp.namespace_id = cfg_.cache_namespace_id;
        pp.constraint   = request.constraint;

        // Raw completions bypass chat template rendering.
        if (request.api == protocol::ApiFormat::OpenAiCompletions) {
            if (!request.raw_prompt_tokens.empty()) {
                pp.token_ids = request.raw_prompt_tokens;
            } else {
                pp.rendered_prompt = request.raw_prompt;
                if (cfg_.tokenizer) {
                    pp.token_ids = cfg_.tokenizer->encode(pp.rendered_prompt);
                } else {
                    pp.token_ids.reserve(pp.rendered_prompt.size());
                    for (unsigned char c : pp.rendered_prompt) {
                        pp.token_ids.push_back(static_cast<TokenId>(c));
                    }
                }
            }
            return pp;
        }

        if (request.continue_final_message &&
            (request.messages.empty() || request.messages.back().role != "assistant")) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "continue_final_message requires the final message to have role "
                               "'assistant'");
        }

        // Build & validate tool contract before rendering so invalid tool_choice / strict schemas
        // fail cleanly with HTTP 400.
        const auto declarations = build_tool_call_output_contract(request.tools);
        pp.tool_contract =
            select_tool_call_contract(declarations, request.tool_choice, cfg_.tool_strict_level);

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

        json::MutDoc ctx;
        auto root = ctx.obj();

        // 1. Server-level --default-chat-template-kwargs
        if (!cfg_.default_chat_template_kwargs_json.empty()) {
            const auto ddoc = json::Doc::parse(cfg_.default_chat_template_kwargs_json);
            merge_json_object(ctx, root, ddoc.root(), /*reject_reserved=*/true);
        }

        // 2. Request-level chat_template_kwargs
        if (!request.chat_template_kwargs_json.empty()) {
            const auto rdoc = json::Doc::parse(request.chat_template_kwargs_json);
            merge_json_object(ctx, root, rdoc.root(), /*reject_reserved=*/true);
        }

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
        if (request.reasoning_effort.has_value()) {
            const bool implies_thinking = (*request.reasoning_effort != "none");
            const auto existing_et      = root.find("enable_thinking");
            if (existing_et.is_bool() && existing_et.as_bool() != implies_thinking &&
                request.enable_thinking.has_value()) {
                throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                   "reasoning_effort conflicts with enable_thinking");
            }
            ctx.obj_put(root, "enable_thinking", ctx.boolean(implies_thinking));
            if (implies_thinking) {
                ctx.obj_put(root, "reasoning_effort", ctx.str(*request.reasoning_effort));
            } else {
                ctx.obj_remove(root, "reasoning_effort");
            }
        } else if (const auto eff = root.find("reasoning_effort"); eff.is_string()) {
            const bool implies_thinking = (eff.as_string() != "none");
            const auto existing_et      = root.find("enable_thinking");
            if (existing_et.is_bool() && existing_et.as_bool() != implies_thinking) {
                throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                   "reasoning_effort conflicts with enable_thinking");
            }
            ctx.obj_put(root, "enable_thinking", ctx.boolean(implies_thinking));
            if (!implies_thinking) ctx.obj_remove(root, "reasoning_effort");
        }

        // Validate boolean types for standard Qwen template kwargs.
        for (const char* key : {"enable_thinking", "preserve_thinking", "add_vision_id"}) {
            const auto v = root.find(key);
            if (v.valid() && !v.is_bool()) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   std::string(key) + " must be a boolean");
            }
        }

        // 4. Build messages array with exact ContentPart ordering (zero fake <|vision_0|> strings).
        std::vector<std::uint8_t> media_is_video;
        auto msgs = ctx.arr();
        std::vector<bool> input_msg_had_reasoning;
        input_msg_had_reasoning.reserve(request.messages.size());

        for (std::size_t mi = 0; mi < request.messages.size(); ++mi) {
            const auto& m = request.messages[mi];
            input_msg_had_reasoning.push_back(m.role == "assistant" &&
                                              !m.reasoning_content.empty());
            auto mo = ctx.obj();
            ctx.obj_put(mo, "role", ctx.str(m.role));

            if (!m.has_media()) {
                std::string text;
                if (m.role == "tool" && m.tool_result_is_error) text.append("[tool_error]\n");
                text.append(m.content);
                ctx.obj_put(mo, "content", ctx.str(text));
            } else {
                auto content_arr = ctx.arr();
                if (m.role == "tool" && m.tool_result_is_error) {
                    auto err_item = ctx.obj();
                    ctx.obj_put(err_item, "type", ctx.str("text"));
                    ctx.obj_put(err_item, "text", ctx.str("[tool_error]\n"));
                    ctx.arr_push(content_arr, err_item);
                }
                if (!m.parts.empty()) {
                    for (const auto& part : m.parts) {
                        if (part.kind == protocol::ContentPart::Kind::Text) {
                            auto item = ctx.obj();
                            ctx.obj_put(item, "type", ctx.str("text"));
                            ctx.obj_put(item, "text", ctx.str(part.text));
                            ctx.arr_push(content_arr, item);
                        } else if (part.media_index < m.media.size()) {
                            const auto& ref = m.media[part.media_index];
                            const bool is_vid = (ref.kind == "video");
                            pp.media_refs.push_back(ref);
                            media_is_video.push_back(is_vid ? 1U : 0U);
                            auto item = ctx.obj();
                            ctx.obj_put(item, "type", ctx.str(is_vid ? "video" : "image"));
                            ctx.arr_push(content_arr, item);
                        }
                    }
                } else {
                    // Fallback for C++ callers that populated m.media + m.content without m.parts.
                    for (const auto& ref : m.media) {
                        const bool is_vid = (ref.kind == "video");
                        pp.media_refs.push_back(ref);
                        media_is_video.push_back(is_vid ? 1U : 0U);
                        auto item = ctx.obj();
                        ctx.obj_put(item, "type", ctx.str(is_vid ? "video" : "image"));
                        ctx.arr_push(content_arr, item);
                    }
                    if (!m.content.empty()) {
                        auto item = ctx.obj();
                        ctx.obj_put(item, "type", ctx.str("text"));
                        ctx.obj_put(item, "text", ctx.str(m.content));
                        ctx.arr_push(content_arr, item);
                    }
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
                    ctx.obj_put(tco, "id", ctx.str(tc.id));
                    ctx.obj_put(tco, "type", ctx.str("function"));
                    auto fn = ctx.obj();
                    ctx.obj_put(fn, "name", ctx.str(tc.name));

                    // Qwen official templates iterate `tool_call.arguments|items` (requires object).
                    // If history contains truncated/malformed arguments from an earlier failed turn,
                    // degrade cleanly to {} instead of returning 400 and bricking the conversation.
                    json::MutVal args_val = ctx.obj();
                    if (!tc.arguments_json.empty()) {
                        try {
                            const auto adoc = json::Doc::parse(tc.arguments_json);
                            if (adoc.root().is_object()) {
                                args_val = ctx.copy(adoc.root());
                            } else {
                                ninfer::log::warn(
                                    "qwen_frontend",
                                    "messages[" + std::to_string(mi) + "].tool_calls[" +
                                        std::to_string(j) + "] ('" + tc.name +
                                        "') arguments is not a JSON object; coercing history entry "
                                        "to {} so harness can recover");
                            }
                        } catch (const std::exception& e) {
                            ninfer::log::warn(
                                "qwen_frontend",
                                "messages[" + std::to_string(mi) + "].tool_calls[" +
                                    std::to_string(j) + "] ('" + tc.name +
                                    "') has malformed JSON arguments (" + e.what() +
                                    "); coercing history entry to {} so harness can recover");
                        }
                    }
                    ctx.obj_put(fn, "arguments", args_val);
                    ctx.obj_put(tco, "function", fn);
                    ctx.arr_push(tcs, tco);
                }
                ctx.obj_put(mo, "tool_calls", tcs);
            }
            ctx.arr_push(msgs, mo);
        }
        ctx.obj_put(root, "messages", msgs);

        // 5. Always keep declared tools in prompt (including when tool_choice == None) so
        // multi-turn conversations preserve prefix cache; output grammar/decoder enforces None.
        if (!request.tools.empty()) {
            auto tools_arr = ctx.arr();
            for (const auto& t : request.tools) {
                auto to = ctx.obj();
                ctx.obj_put(to, "type", ctx.str("function"));
                auto fn = ctx.obj();
                ctx.obj_put(fn, "name", ctx.str(t.name));
                ctx.obj_put(fn, "description", ctx.str(t.description));
                if (!t.parameters_json.empty()) {
                    const auto pdoc = json::Doc::parse(t.parameters_json);
                    ctx.obj_put(fn, "parameters", ctx.copy(pdoc.root()));
                } else {
                    ctx.obj_put(fn, "parameters", ctx.obj());
                }
                ctx.obj_put(to, "function", fn);
                ctx.arr_push(tools_arr, to);
            }
            ctx.obj_put(root, "tools", tools_arr);
        }

        const bool add_gen =
            request.add_generation_prompt.value_or(!request.continue_final_message);
        ctx.obj_put(root, "add_generation_prompt", ctx.boolean(add_gen));
        if (request.continue_final_message) {
            ctx.obj_put(root, "continue_final_message", ctx.boolean(true));
        }
        ctx.set_root(root);

        text::TemplateOutput rendered;
        try {
            rendered = tmpl_.render(ctx.root());
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception& e) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               std::string("chat template render failed: ") + e.what());
        }

        // Handle continue_final_message when template appended trailing <|im_end|>\n to the final
        // assistant turn.
        if (request.continue_final_message) {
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

        const auto layout = inspect_prompt_layout(rendered, media_is_video);

        pp.rendered_prompt     = std::move(rendered.text);
        pp.literal_spans       = std::move(rendered.literal_spans);
        pp.media_placeholders  = layout.media_placeholders;
        pp.starts_in_reasoning = layout.starts_in_reasoning;
        if (pp.starts_in_reasoning) {
            pp.reasoning_close = std::string(kCanonicalReasoningCloseSerialization);
        }
        if (request.continue_final_message && !layout.messages.empty() &&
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
                    if (!body.starts_with(kThinkOpen)) {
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
            const auto bres = cfg_.tokenizer->encode_with_boundaries(
                pp.rendered_prompt, all_byte_offsets, {}, pp.literal_spans);
            pp.token_ids = bres.input_ids;

            const std::size_t n_media = pp.media_placeholders.size();
            for (std::size_t i = 0; i < n_media; ++i) {
                const std::size_t tok_off =
                    (i < bres.boundaries.size())
                        ? bres.boundaries[i].exact_frontier.value_or(
                              bres.boundaries[i].stable_frontier)
                        : 0U;
                pp.mm_tags.push_back(context::MultimodalTag{
                    static_cast<std::uint32_t>(tok_off / bt), hash_media_ref(pp.media_refs[i])});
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
            pp.token_ids.reserve(pp.rendered_prompt.size());
            for (unsigned char c : pp.rendered_prompt) {
                pp.token_ids.push_back(static_cast<TokenId>(c));
            }
            for (std::size_t i = 0; i < pp.media_placeholders.size(); ++i) {
                pp.mm_tags.push_back(context::MultimodalTag{
                    static_cast<std::uint32_t>(pp.media_placeholders[i].byte_begin / bt),
                    hash_media_ref(pp.media_refs[i])});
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
        auto stops = request.sampling.stop_strings;
        for (const auto& s : default_stops_) {
            if (std::ranges::find(stops, s) == stops.end()) stops.push_back(s);
        }

        bool starts_in_reasoning = false;
        std::shared_ptr<const ToolCallOutputContract> contract;
        std::string continuation;
        if (prepared != nullptr) {
            starts_in_reasoning = prepared->starts_in_reasoning;
            contract            = prepared->tool_contract;
            continuation        = prepared->continuation;
        } else {
            // Standalone call (e.g., unit test without passing PreparedPrompt): derive faithfully.
            if (request.enable_thinking.has_value()) {
                starts_in_reasoning = *request.enable_thinking;
            } else if (request.reasoning_effort.has_value()) {
                starts_in_reasoning = (*request.reasoning_effort != "none");
            } else {
                starts_in_reasoning = true; // Qwen3.5/3.8 template default
            }
            const auto decls = build_tool_call_output_contract(request.tools);
            contract =
                select_tool_call_contract(decls, request.tool_choice, cfg_.tool_strict_level);
        }

        return make_qwen_output_decoder(cfg_.tokenizer, cfg_.eos_token_ids, std::move(stops),
                                        starts_in_reasoning, std::move(contract),
                                        std::move(continuation));
    }

private:
    TextFrontendConfig cfg_;
    text::JinjaTemplate tmpl_;
    std::vector<std::string> default_stops_;
};

} // namespace

std::unique_ptr<TextFrontend> make_qwen_text_frontend(TextFrontendConfig cfg) {
    return std::make_unique<QwenTextFrontend>(std::move(cfg));
}

} // namespace ninfer::frontend
