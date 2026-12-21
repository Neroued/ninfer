#include "glm/internal.h"
#include "glm_template.h"

#include "common/tool_schema_utils.h"
#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/text/jinja.h"
#include "text_unicode.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::frontend {
namespace {

using namespace glm_detail;

bool is_reserved_template_key(std::string_view key) noexcept {
    static const std::unordered_set<std::string_view> kReserved{
        "messages",
        "tools",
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
        "extra_special_tokens",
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

std::optional<text::ByteSpan> unique_region(const text::TemplateOutput& output, std::uint32_t tag) {
    std::optional<text::ByteSpan> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag) continue;
        if (result) return std::nullopt;
        result = text::ByteSpan{region.begin, region.end};
    }
    return result;
}

std::size_t find_non_literal(const text::TemplateOutput& output, std::string_view marker,
                             std::size_t begin) {
    for (auto pos = output.text.find(marker, begin); pos != std::string::npos;
         pos      = output.text.find(marker, pos + marker.size())) {
        if (!text::overlaps(output.literal_spans, pos, pos + marker.size())) return pos;
    }
    return std::string::npos;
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
    if (stops.empty()) {
        stops.emplace_back("<|endoftext|>");
        stops.emplace_back("<|user|>");
        stops.emplace_back("<|observation|>");
    }
    return stops;
}

std::string_view glm_role(std::string_view role) {
    if (role == "developer") return "system";
    return role;
}

class GlmTextFrontend final : public TextFrontend {
public:
    explicit GlmTextFrontend(TextFrontendConfig cfg)
        : cfg_(std::move(cfg)),
          tmpl_(cfg_.chat_template_source.empty() ? std::string(kDefaultGlmChatTemplate)
                                                  : std::move(cfg_.chat_template_source),
                "glm_chat_template"),
          default_stops_(resolve_default_stops(cfg_)) {
        special_tokens_.set_root(special_tokens_.obj());
        if (!cfg_.tokenizer_config_json.empty()) {
            const auto config = json::Doc::parse(cfg_.tokenizer_config_json);
            if (!config.root().is_object()) {
                throw std::invalid_argument("tokenizer_config_json must be a JSON object");
            }
            if (cfg_.tokenizer) {
                for (const auto key : {"bos_token", "eos_token", "pad_token", "unk_token",
                                       "sep_token", "cls_token", "mask_token",
                                       "additional_special_tokens", "extra_special_tokens"}) {
                    auto value = config.root().find(key);
                    if (value.is_object()) value = value.find("content");
                    if (!value.is_string() && !value.is_array()) continue;
                    special_tokens_.obj_put(special_tokens_.root(), key,
                                            special_tokens_.copy(value));
                    controls_.emplace_back(key);
                }
            }
        }
        if (!cfg_.default_chat_template_kwargs_json.empty()) {
            const auto doc = json::Doc::parse(cfg_.default_chat_template_kwargs_json);
            if (!doc.root().is_object()) {
                throw std::invalid_argument(
                    "default_chat_template_kwargs_json must be a JSON object");
            }
        }
    }

    std::string_view family_name() const noexcept override { return "glm"; }
    std::string_view model_id() const noexcept override { return cfg_.model_id; }

    std::string decode_token_bytes(TokenId id) const override {
        if (cfg_.tokenizer) {
            return std::string(cfg_.tokenizer->decode_token_bytes(id, /*skip_special_tokens=*/false));
        }
        if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
        return {};
    }

    PreparedPrompt prepare_prompt(const protocol::CanonicalRequest& request,
                                  const PrepareOptions& options) const override {
        PreparedPrompt pp;
        pp.namespace_id = cfg_.cache_namespace_id;
        pp.constraint   = request.constraint;

        const SamplingPreset fallback_preset{
            .temperature       = 1.0f,
            .top_k             = 0,
            .top_p             = 0.95f,
            .min_p             = 0.0f,
            .presence_penalty  = 0.0f,
            .frequency_penalty = 0.0f,
        };
        const SamplingPreset thinking_preset =
            options.sampling_defaults.has_presets ? options.sampling_defaults.thinking
                                                  : fallback_preset;
        const SamplingPreset non_thinking_preset =
            options.sampling_defaults.has_presets ? options.sampling_defaults.non_thinking
                                                  : fallback_preset;
        pp.sampling_defaults = non_thinking_preset;

        text::EncodeOptions encode_options;
        if (options.max_prompt_tokens) encode_options.max_tokens = options.max_prompt_tokens;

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

        if (request.messages.empty()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat requires at least one message");
        }
        if (request.continue_final_message) {
            const auto& tail = request.messages.back();
            if (tail.role != "assistant" || tail.has_media() || !tail.tool_calls.empty()) {
                throw RequestError(
                    RequestErrorKind::UnsupportedPromptContinuation,
                    "GLM continuation requires a final text-only assistant message");
            }
        }

        pp.tool_contract = tool_contract(request);
        validate_output_stops(request, pp.tool_contract && pp.tool_contract->constrained);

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
        std::vector<MediaProbeSlot> media_slots;
        std::optional<std::uint32_t> continuation_tag;
        std::string continuation_raw_text;
        bool has_tool_media = false;
        const auto add_region = [&](std::string pointer) {
            const auto id = static_cast<std::uint32_t>(regions.size() + 1);
            regions.push_back({std::move(pointer), id});
            return id;
        };

        std::vector<std::uint8_t> media_is_video;
        auto msgs = ctx.arr();
        if (request.instructions && !request.instructions->empty()) {
            auto sys = ctx.obj();
            ctx.obj_put(sys, "role", ctx.str("system"));
            ctx.obj_put(sys, "content", ctx.str(*request.instructions));
            ctx.arr_push(msgs, sys);
        }

        std::vector<bool> input_assistant_had_reasoning;
        for (std::size_t mi = 0; mi < request.messages.size(); ++mi) {
            const auto& m = request.messages[mi];
            if (m.role != "assistant" && (!m.reasoning_content.empty() || !m.tool_calls.empty())) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "reasoning and tool calls require an assistant message",
                                   "/messages/" + std::to_string(mi));
            }
            if (m.role != "tool" && (!m.tool_call_id.empty() || m.tool_result_is_error)) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "tool result fields require a tool message",
                                   "/messages/" + std::to_string(mi));
            }
            if ((m.role == "system" || m.role == "developer") && m.has_media()) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "system and developer messages may contain only text",
                                   "/messages/" + std::to_string(mi));
            }
            if (m.role == "assistant") {
                input_assistant_had_reasoning.push_back(!m.reasoning_content.empty());
            }

            const std::size_t ctx_msg_idx = msgs.size();
            auto mo                       = ctx.obj();
            ctx.obj_put(mo, "role", ctx.str(glm_role(m.role)));

            const bool continuing =
                request.continue_final_message && (mi + 1 == request.messages.size());
            const bool tool_error = m.role == "tool" && m.tool_result_is_error;
            if (!m.has_media()) {
                std::string content;
                if (tool_error) content.append("[tool_error]\n");
                if (!m.parts.empty()) {
                    for (const auto& part : m.parts) {
                        if (part.kind == protocol::ContentPart::Kind::Text) {
                            content.append(part.text);
                        }
                    }
                } else {
                    content.append(m.content);
                }
                if (continuing) {
                    continuation_raw_text = content;
                    continuation_tag =
                        add_region("/messages/" + std::to_string(ctx_msg_idx) + "/content");
                }
                ctx.obj_put(mo, "content", ctx.str(content));
            } else {
                if (m.role == "tool") has_tool_media = true;
                auto content_arr = ctx.arr();
                const auto append_text = [&](std::string_view bytes) {
                    auto item = ctx.obj();
                    ctx.obj_put(item, "type", ctx.str("text"));
                    ctx.obj_put(item, "text", ctx.str(bytes));
                    ctx.arr_push(content_arr, item);
                };
                const auto append_media = [&](const protocol::MediaRef& ref) {
                    const bool video          = ref.kind == "video";
                    const std::size_t midx    = pp.media_refs.size();
                    const std::size_t part_ix = content_arr.size();
                    pp.media_refs.push_back(ref);
                    media_is_video.push_back(video ? 1U : 0U);
                    auto item = ctx.obj();
                    ctx.obj_put(item, "type", ctx.str(video ? "video" : "image"));
                    ctx.arr_push(content_arr, item);
                    media_slots.push_back(MediaProbeSlot{ctx_msg_idx, part_ix, midx, 0U});
                };
                if (tool_error) append_text("[tool_error]\n");
                if (!m.parts.empty()) {
                    for (const auto& part : m.parts) {
                        if (part.kind == protocol::ContentPart::Kind::Text) {
                            append_text(part.text);
                        } else if (part.media_index < m.media.size()) {
                            append_media(m.media[part.media_index]);
                        } else {
                            throw RequestError(RequestErrorKind::InvalidRequest,
                                               "content part refers to missing media");
                        }
                    }
                } else {
                    for (const auto& ref : m.media) append_media(ref);
                    if (!m.content.empty()) append_text(m.content);
                }
                ctx.obj_put(mo, "content", content_arr);
            }

            if (!m.name.empty()) ctx.obj_put(mo, "name", ctx.str(m.name));
            if (!m.tool_call_id.empty()) ctx.obj_put(mo, "tool_call_id", ctx.str(m.tool_call_id));
            if (m.role == "assistant") {
                // Always emit explicit reasoning_content (including "") so glm.jinja does not
                // treat literal </think> inside structured content as imported reasoning.
                ctx.obj_put(mo, "reasoning_content", ctx.str(m.reasoning_content));
            }
            if (!m.tool_calls.empty()) {
                auto tcs = ctx.arr();
                for (std::size_t j = 0; j < m.tool_calls.size(); ++j) {
                    const auto& tc = m.tool_calls[j];
                    if (tc.incomplete) {
                        throw RequestError(RequestErrorKind::InvalidRequest,
                                           "incomplete tool calls cannot enter history",
                                           "/messages/" + std::to_string(mi));
                    }
                    auto tco = ctx.obj();
                    ctx.obj_put(tco, "id", ctx.str(tc.id));
                    ctx.obj_put(tco, "type", ctx.str("function"));
                    auto fn = ctx.obj();
                    ctx.obj_put(fn, "name", ctx.str(tc.name));
                    ctx.obj_put(fn, "arguments",
                                detail::parse_history_tool_arguments(
                                    ctx, tc, mi, j, /*allow_object_array=*/false));
                    ctx.obj_put(tco, "function", fn);
                    ctx.arr_push(tcs, tco);
                }
                ctx.obj_put(mo, "tool_calls", tcs);
            }
            ctx.arr_push(msgs, mo);
        }
        ctx.obj_put(root, "messages", msgs);

        if (!request.tools.empty()) {
            auto tools_arr = ctx.arr();
            for (const auto& t : request.tools) {
                auto to = ctx.obj();
                ctx.obj_put(to, "type", ctx.str("function"));
                ctx.obj_put(to, "function", detail::build_prompt_tool_function(ctx, t));
                ctx.arr_push(tools_arr, to);
            }
            ctx.obj_put(root, "tools", tools_arr);
        }

        const bool add_gen =
            !request.continue_final_message && request.add_generation_prompt.value_or(true);
        ctx.obj_put(root, "add_generation_prompt", ctx.boolean(add_gen));
        ctx.obj_put(root, "continue_final_message", ctx.boolean(request.continue_final_message));

        text::TemplateOutput rendered;
        try {
            rendered = tmpl_.render(
                root, {.checkpoint = {}, .regions = regions, .control_variables = controls_});
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception& e) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               std::string("chat template render failed: ") + e.what());
        }

        // If any tool message contains media and there are multiple media items, probe rendered
        // output order so tool-result sorting in glm.jinja maps every placeholder to its exact ref.
        std::vector<std::size_t> media_order;
        if (has_tool_media && media_slots.size() > 1U) {
            media_order = probe_media_order(ctx, media_slots);
        }

        auto layout = inspect_prompt_layout(rendered, media_is_video, media_order);

        if (request.continue_final_message) {
            if (layout.messages.empty() || layout.messages.back().role != "assistant") {
                throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                                   "GLM chat template must end in an assistant message");
            }
            if (!layout.starts_in_reasoning) {
                const auto& last        = layout.messages.back();
                const auto close_think  = find_non_literal(rendered, kThinkClose, last.content_begin);
                const std::size_t anchor =
                    (close_think != std::string::npos && close_think < last.content_end)
                        ? (close_think + kThinkClose.size())
                        : last.content_begin;
                namespace uni = text::unicode_internal;
                const auto trim = uni::trim_utf8(continuation_raw_text, true, true,
                                                 uni::is_python_whitespace,
                                                 "assistant continuation");
                std::size_t cut_end = anchor;
                if (trim.begin != trim.end) {
                    const auto region =
                        continuation_tag ? unique_region(rendered, *continuation_tag) : std::nullopt;
                    const std::string_view expected =
                        std::string_view(continuation_raw_text)
                            .substr(trim.begin, trim.end - trim.begin);
                    if (!region.has_value()) {
                        throw RequestError(
                            RequestErrorKind::UnsupportedPromptContinuation,
                            "GLM chat template must expose the final assistant text once");
                    }
                    const auto reg_span = *region;
                    if (reg_span.begin < anchor ||
                        std::string_view(rendered.text)
                                .substr(reg_span.begin, reg_span.end - reg_span.begin) != expected) {
                        throw RequestError(
                            RequestErrorKind::UnsupportedPromptContinuation,
                            "GLM chat template must expose the final assistant text once");
                    }
                    pp.continuation =
                        rendered.text.substr(reg_span.begin, reg_span.end - reg_span.begin);
                    cut_end = reg_span.end;
                }
                if (cut_end < rendered.text.size()) {
                    rendered.text.resize(cut_end);
                    std::erase_if(rendered.literal_spans,
                                  [&](auto span) { return span.begin >= cut_end; });
                    if (!rendered.literal_spans.empty()) {
                        auto& back = rendered.literal_spans.back();
                        back.end   = std::min(back.end, cut_end);
                    }
                    layout = inspect_prompt_layout(rendered, media_is_video, media_order);
                }
            }
        }

        pp.rendered_prompt     = std::move(rendered.text);
        pp.literal_spans       = std::move(rendered.literal_spans);
        pp.media_placeholders  = std::move(layout.media_placeholders);
        pp.starts_in_reasoning = layout.starts_in_reasoning;
        if (pp.starts_in_reasoning) {
            pp.sampling_defaults = thinking_preset;
            pp.reasoning_close   = std::string(kThinkClose);
            if (request.thinking_budget) {
                pp.thinking_budget = request.thinking_budget;
                pp.reasoning_close_tokens =
                    cfg_.tokenizer
                        ? cfg_.tokenizer->encode(pp.reasoning_close, {.parse_added_tokens = true})
                        : byte_tokens(pp.reasoning_close);
                if (pp.reasoning_close_tokens.empty()) {
                    throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                       "thinking budget requires model reasoning close tokens");
                }
            }
        }

        // Collect semantic message boundaries and detect history thinking rewrite frontier.
        std::optional<std::size_t> rewrite_boundary_idx;
        std::size_t assistant_seen_idx = 0;
        for (const auto& lm : layout.messages) {
            if (!lm.closed) continue;
            if (lm.role == "assistant") {
                const bool had_reasoning =
                    assistant_seen_idx < input_assistant_had_reasoning.size() &&
                    input_assistant_had_reasoning[assistant_seen_idx];
                ++assistant_seen_idx;
                if (had_reasoning && !rewrite_boundary_idx.has_value()) {
                    const std::string_view body =
                        std::string_view(pp.rendered_prompt)
                            .substr(lm.content_begin, lm.content_end - lm.content_begin);
                    if (!body.starts_with(kThinkOpen) || body.starts_with("<think></think>")) {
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

        if (options.defer_multimodal_tokenization && pp.has_multimodal()) {
            pp.tokenized = false;
            return pp;
        }

        std::vector<std::size_t> all_byte_offsets;
        all_byte_offsets.reserve(pp.media_placeholders.size() + pp.semantic_byte_boundaries.size());
        for (const auto& mp : pp.media_placeholders) all_byte_offsets.push_back(mp.byte_begin);
        for (std::size_t b : pp.semantic_byte_boundaries) all_byte_offsets.push_back(b);

        const std::uint32_t bt = std::max(1U, cfg_.block_tokens);
        if (cfg_.tokenizer) {
            auto bres = cfg_.tokenizer->encode_segmented_with_boundaries(
                pp.rendered_prompt, all_byte_offsets, pp.segment_boundaries, encode_options,
                pp.literal_spans);
            pp.token_ids               = std::move(bres.input_ids);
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
            bool in_leading_system = true;
            for (std::size_t j = 0; j < pp.semantic_byte_boundaries.size(); ++j) {
                const std::size_t bi = n_media + j;
                const std::size_t tok_off =
                    (bi < bres.boundaries.size())
                        ? bres.boundaries[bi].exact_frontier.value_or(
                              bres.boundaries[bi].stable_frontier)
                        : pp.token_ids.size();
                const bool is_sys = in_leading_system && (pp.semantic_boundary_roles[j] == "system");
                if (!is_sys) { in_leading_system = false; }
                pp.semantic_boundaries.push_back(SemanticBoundary{
                    static_cast<std::uint32_t>(tok_off), pp.semantic_boundary_roles[j], is_sys});
            }
        } else {
            pp.token_ids = byte_tokens(
                std::string_view(pp.rendered_prompt).substr(0, encode_options.max_tokens));
            pp.truncated_prompt_budget = pp.token_ids.size() == encode_options.max_tokens;
            if (pp.truncated_prompt_budget) return pp;
            for (const auto& mp : pp.media_placeholders) {
                pp.mm_tags.push_back(context::MultimodalTag{
                    static_cast<std::uint32_t>(mp.byte_begin / bt),
                    hash_media_ref(pp.media_refs[mp.media_index])});
            }
            bool in_leading_system = true;
            for (std::size_t j = 0; j < pp.semantic_byte_boundaries.size(); ++j) {
                const bool is_sys = in_leading_system && (pp.semantic_boundary_roles[j] == "system");
                if (!is_sys) { in_leading_system = false; }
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
        std::string_view close;
        std::shared_ptr<const ToolCallOutputContract> contract;
        std::string continuation;
        if (prepared != nullptr) {
            starts_in_reasoning = prepared->starts_in_reasoning;
            close               = starts_in_reasoning ? std::string_view(prepared->reasoning_close)
                                                      : std::string_view{};
            contract            = prepared->tool_contract;
            continuation        = prepared->continuation;
        } else {
            if (request.continue_final_message) {
                starts_in_reasoning = false;
            } else if (request.enable_thinking.has_value()) {
                starts_in_reasoning = *request.enable_thinking;
            } else if (request.reasoning_effort.has_value()) {
                starts_in_reasoning =
                    (protocol::detail::canonical_effort(*request.reasoning_effort) != "none");
            } else {
                starts_in_reasoning = true;
            }
            close    = starts_in_reasoning ? kThinkClose : std::string_view{};
            contract = tool_contract(request);
            validate_output_stops(request, contract && contract->constrained);
        }

        const auto& body    = prepared ? prepared->constraint : request.constraint;
        const bool combined = combined_json_tools(body, contract);
        return make_glm_output_decoder(cfg_.tokenizer, cfg_.eos_token_ids, default_stops_,
                                       request.sampling.stop_strings, starts_in_reasoning, close,
                                       std::move(contract), std::move(continuation), combined);
    }

private:
    std::shared_ptr<const ToolCallOutputContract>
    tool_contract(const protocol::CanonicalRequest& request) const {
        const auto level =
            std::max(cfg_.tool_strict_level,
                     request.tool_constraints.value_or(protocol::ToolStrictLevel::Function));
        return prepare_tools(request, level);
    }

    struct MediaProbeSlot {
        std::size_t msg_index;
        std::size_t part_index;
        std::size_t media_index;
        std::uint32_t tag;
    };

    std::vector<std::size_t> probe_media_order(const json::MutDoc& ctx,
                                               std::span<const MediaProbeSlot> slots) const {
        json::MutDoc probe_doc;
        auto probe_root = probe_doc.copy(ctx.root());
        probe_doc.set_root(probe_root);
        auto probe_msgs = probe_root.find("messages");
        std::vector<text::TemplateInputRegion> probe_regions;
        probe_regions.reserve(slots.size());
        std::vector<std::pair<std::uint32_t, std::size_t>> tag_to_media;
        tag_to_media.reserve(slots.size());

        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& slot       = slots[i];
            const auto tag_id      = static_cast<std::uint32_t>(i + 1U);
            const std::string mark = "NInferGlmMedia" + std::to_string(tag_id) + "End";
            auto msg               = probe_msgs.at(slot.msg_index);
            auto content           = msg.find("content");
            auto item              = content.at(slot.part_index);
            probe_doc.obj_put(item, "type", probe_doc.str("text"));
            probe_doc.obj_put(item, "text", probe_doc.str(mark));
            probe_regions.push_back(
                {"/messages/" + std::to_string(slot.msg_index) + "/content/" +
                     std::to_string(slot.part_index) + "/text",
                 tag_id});
            tag_to_media.emplace_back(tag_id, slot.media_index);
        }

        const auto probe_out = tmpl_.render(
            probe_root,
            {.checkpoint = {}, .regions = probe_regions, .control_variables = controls_});

        struct Located {
            std::size_t begin;
            std::size_t media_index;
        };
        std::vector<Located> located;
        located.reserve(slots.size());
        for (const auto& [tag_id, media_index] : tag_to_media) {
            const auto reg         = unique_region(probe_out, tag_id);
            const std::string mark = "NInferGlmMedia" + std::to_string(tag_id) + "End";
            if (!reg || std::string_view(probe_out.text)
                                .substr(reg->begin, reg->end - reg->begin) != mark) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "GLM template must emit each media item exactly once");
            }
            located.push_back({reg->begin, media_index});
        }
        std::ranges::sort(located, {}, &Located::begin);
        std::vector<std::size_t> order;
        order.reserve(located.size());
        for (const auto& entry : located) order.push_back(entry.media_index);
        return order;
    }

    json::MutDoc template_parameters(const protocol::CanonicalRequest& request) const {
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
        bool req_set_preserve = request.preserve_thinking.has_value();
        bool req_set_clear    = false;
        std::optional<bool> req_kw_preserve;
        std::optional<bool> req_kw_clear;

        if (!request.chat_template_kwargs_json.empty()) {
            const auto rdoc = json::Doc::parse(request.chat_template_kwargs_json);
            merge_json_object(ctx, root, rdoc.root(), /*reject_reserved=*/true);

            if (const auto et = rdoc.root().find("enable_thinking"); et.valid() && !et.is_null()) {
                req_set_thinking = true;
                const auto v     = et.try_bool();
                if (!v) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "enable_thinking must be a boolean");
                }
                if (request.enable_thinking && *request.enable_thinking != *v) {
                    throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                       "conflicting enable_thinking values");
                }
            }
            if (const auto ef = rdoc.root().find("reasoning_effort"); ef.valid() && !ef.is_null()) {
                req_set_effort = true;
                const auto v   = ef.try_string();
                if (!v) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "invalid reasoning_effort template parameter");
                }
                if (request.reasoning_effort &&
                    protocol::detail::canonical_effort(*request.reasoning_effort) !=
                        protocol::detail::canonical_effort(*v)) {
                    throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                       "conflicting reasoning_effort values");
                }
            }
            if (const auto pt = rdoc.root().find("preserve_thinking");
                pt.valid() && !pt.is_null()) {
                req_set_preserve = true;
                const auto v     = pt.try_bool();
                if (!v) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "preserve_thinking must be a boolean");
                }
                if (request.preserve_thinking && *request.preserve_thinking != *v) {
                    throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                       "conflicting preserve_thinking values");
                }
                req_kw_preserve = *v;
            }
            if (const auto ct = rdoc.root().find("clear_thinking"); ct.valid() && !ct.is_null()) {
                req_set_clear = true;
                const auto v  = ct.try_bool();
                if (!v) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "clear_thinking must be a boolean");
                }
                req_kw_clear = *v;
            }
        }

        // Request-level thinking/effort/preserve/clear override opposite-axis server defaults cleanly.
        if (req_set_effort && !req_set_thinking) ctx.obj_remove(root, "enable_thinking");
        if (req_set_thinking && !req_set_effort) ctx.obj_remove(root, "reasoning_effort");
        if (req_set_preserve && !req_set_clear) ctx.obj_remove(root, "clear_thinking");
        if (req_set_clear && !req_set_preserve) ctx.obj_remove(root, "preserve_thinking");

        // Strip explicit nulls so template defaults apply cleanly.
        for (const char* key : {"enable_thinking", "preserve_thinking", "clear_thinking",
                                "reasoning_effort", "add_vision_id"}) {
            const auto v = root.find(key);
            if (v.valid() && v.is_null()) ctx.obj_remove(root, key);
        }

        // 3. Apply explicit top-level normalized request options.
        if (request.enable_thinking.has_value()) {
            ctx.obj_put(root, "enable_thinking", ctx.boolean(*request.enable_thinking));
        }
        if (request.preserve_thinking.has_value()) {
            ctx.obj_put(root, "preserve_thinking", ctx.boolean(*request.preserve_thinking));
        }
        if (request.reasoning_effort.has_value()) {
            ctx.obj_put(root, "reasoning_effort", ctx.str(*request.reasoning_effort));
        }

        // Validate boolean types for standard GLM template kwargs (no policy bans in C++).
        for (const char* key :
             {"enable_thinking", "preserve_thinking", "clear_thinking", "add_vision_id"}) {
            const auto v = root.find(key);
            if (v.valid() && !v.is_bool()) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   std::string(key) + " must be a boolean");
            }
        }

        // Normalize preserve_thinking -> clear_thinking, rejecting direct contradiction.
        if (req_set_preserve && req_set_clear) {
            const bool preserve = request.preserve_thinking.value_or(*req_kw_preserve);
            if (*req_kw_clear == preserve) {
                throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                   "conflicting preserve_thinking and clear_thinking values");
            }
        }
        if (const auto pt = root.find("preserve_thinking"); pt.valid()) {
            const bool expected_clear = !pt.as_bool();
            if (const auto ct = root.find("clear_thinking");
                ct.valid() && ct.as_bool() != expected_clear) {
                throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                   "conflicting preserve_thinking and clear_thinking values");
            }
            ctx.obj_put(root, "clear_thinking", ctx.boolean(expected_clear));
            ctx.obj_remove(root, "preserve_thinking");
        }

        // Strict GLM reasoning_effort domain: low | high | max (+ none/off -> enable_thinking=false).
        // Reject minimal/medium/xhigh cleanly rather than letting glm.jinja silently default to max.
        if (const auto value = root.find("reasoning_effort"); value.valid()) {
            if (!value.is_string()) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "invalid reasoning_effort template parameter");
            }
            const auto raw_effort = value.as_string();
            const auto canonical  = protocol::detail::canonical_effort(raw_effort);
            if (canonical == "none") {
                if (const auto enabled = root.find("enable_thinking").try_bool();
                    enabled && *enabled) {
                    throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                       "reasoning_effort conflicts with enable_thinking");
                }
                ctx.obj_put(root, "enable_thinking", ctx.boolean(false));
                ctx.obj_remove(root, "reasoning_effort");
            } else if (raw_effort == "low" || raw_effort == "high" || raw_effort == "max") {
                if (const auto enabled = root.find("enable_thinking").try_bool();
                    enabled && !*enabled) {
                    throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                                       "reasoning_effort conflicts with enable_thinking");
                }
                ctx.obj_put(root, "enable_thinking", ctx.boolean(true));
            } else {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "GLM reasoning_effort must be none, low, high or max");
            }
        }

        ctx.set_root(root);
        return ctx;
    }

    TextFrontendConfig cfg_;
    text::JinjaTemplate tmpl_;
    json::MutDoc special_tokens_;
    std::vector<std::string> controls_;
    std::vector<std::string> default_stops_;
};

} // namespace

class GlmFactory final : public FrontendFactory {
public:
    std::string_view family_name() const noexcept override { return "glm"; }
    std::span<const std::string_view> visible_added_tokens(std::string_view) const override {
        return {};
    }
    std::unique_ptr<TextFrontend> create(TextFrontendConfig cfg) const override {
        return std::make_unique<GlmTextFrontend>(std::move(cfg));
    }
};

std::unique_ptr<FrontendFactory> glm_factory() { return std::make_unique<GlmFactory>(); }

} // namespace ninfer::frontend
