#include "deepseek/internal.h"
#include "deepseek_v41_template.h"

#include "common/tool_schema_utils.h"
#include "ninfer/error.h"

#include <algorithm>
#include <charconv>
#include <unordered_map>
#include <utility>

namespace ninfer::frontend {
namespace {

using namespace deepseek_detail;
using namespace protocol;

[[noreturn]] void invalid(std::string what) {
    throw RequestError(RequestErrorKind::InvalidRequest, std::move(what));
}

unsigned effort_value(std::string_view effort) {
    if (effort == "minimal" || effort == "low") return 50;
    if (effort == "medium" || effort == "high" || effort == "xhigh" || effort == "none") return 75;
    if (effort == "max") return 100;
    unsigned n           = 0;
    const auto [end, ec] = std::from_chars(effort.data(), effort.data() + effort.size(), n);
    if (ec != std::errc{} || end != effort.data() + effort.size() || n < 1 || n > 100 ||
        effort.front() == '0')
        invalid("invalid reasoning_effort, expected 1..100 or a named effort");
    return n;
}

struct Settings {
    std::optional<bool> enabled;
    std::optional<bool> drop;
    std::string effort;

    static void set(std::optional<bool>& target, bool value) {
        if (target && *target != value)
            throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                               "conflicting thinking options");
        target = value;
    }

    void merge(json::MutDoc& ctx, std::string_view kwargs, const CanonicalRequest* request) {
        Settings current;
        if (request) {
            current.enabled = request->enable_thinking;
            if (request->preserve_thinking) current.drop = !*request->preserve_thinking;
            if (request->reasoning_effort) current.effort = *request->reasoning_effort;
        }
        if (!kwargs.empty()) {
            const auto doc = json::Doc::parse(kwargs);
            if (!doc.root().is_object()) invalid("chat_template_kwargs must be an object");
            for (const auto& [key, value] : doc.root().object()) {
                if (key == "messages" || key == "tools" || key == "add_generation_prompt" ||
                    key == "continue_final_message" || key == "bos_token" || key == "eos_token")
                    invalid("reserved chat template key: " + std::string(key));
                if (value.is_null()) continue;
                if (key == "thinking_mode") {
                    const auto mode = value.try_string();
                    if (mode != "thinking" && mode != "chat") invalid("invalid thinking_mode");
                    set(current.enabled, mode == "thinking");
                } else if (key == "thinking" || key == "enable_thinking" ||
                           key == "drop_thinking" || key == "preserve_thinking") {
                    if (!value.is_bool()) invalid(std::string(key) + " must be boolean");
                    if (key == "drop_thinking")
                        set(current.drop, value.as_bool());
                    else if (key == "preserve_thinking")
                        set(current.drop, !value.as_bool());
                    else
                        set(current.enabled, value.as_bool());
                } else if (key == "reasoning_effort") {
                    if (!value.is_string() && !value.is_int()) invalid("invalid reasoning_effort");
                    auto normalized =
                        value.is_string()
                            ? std::string(protocol::canonical_effort(value.as_string()))
                            : value.dump();
                    if (normalized.empty() ||
                        (!current.effort.empty() && current.effort != normalized))
                        invalid("conflicting or empty reasoning_effort");
                    current.effort = std::move(normalized);
                } else
                    ctx.obj_put(ctx.root(), key, ctx.copy(value));
            }
        }
        if (current.drop) drop = current.drop;
        if (current.enabled || !current.effort.empty()) {
            enabled = current.enabled.value_or(current.effort != "none");
            if (!current.effort.empty())
                effort = std::move(current.effort);
            else if (effort == "none")
                effort.clear();
        }
    }
};

void check_image(std::string_view data) {
    if (data.find(kImage) != data.npos) invalid("image markers must be supplied as image parts");
}

json::MutVal content(json::MutDoc& ctx, const ChatMessage& m, PreparedPrompt& pp) {
    check_image(m.content);
    check_image(m.reasoning_content);
    if (m.parts.empty() && !m.has_media()) return ctx.str(m.content);
    auto items      = ctx.arr();
    const auto text = [&](std::string_view value) {
        check_image(value);
        auto item = ctx.obj();
        ctx.obj_put(item, "type", ctx.str("text"));
        ctx.obj_put(item, "text", ctx.str(value));
        ctx.arr_push(items, item);
    };
    const auto image = [&](const MediaRef& ref) {
        if (ref.kind != "image" || ref.uri.empty()) invalid("expected an image with a source");
        auto item = ctx.obj();
        ctx.obj_put(item, "type", ctx.str("image"));
        ctx.arr_push(items, item);
        pp.media_refs.push_back(ref);
    };
    if (m.parts.empty()) {
        for (const auto& ref : m.media) image(ref);
        if (!m.content.empty()) text(m.content);
    } else {
        for (const auto& part : m.parts) {
            if (part.kind == ContentPart::Kind::Text)
                text(part.text);
            else if (part.media_index < m.media.size())
                image(m.media[part.media_index]);
            else
                invalid("missing image content part");
        }
    }
    if (items.size() == 1 && !m.has_media()) return ctx.copy(items.at(0).at("text"));
    return items;
}

json::MutVal history(json::MutDoc& ctx, const ChatMessage& msg, std::size_t index,
                     std::string_view pointer, std::vector<text::TemplateInputRegion>& origins) {
    auto calls = ctx.arr();
    for (const auto& tc : msg.tool_calls) {
        if (tc.incomplete) invalid("incomplete tool call in history");
        auto call = ctx.obj();
        ctx.obj_put(call, "id", ctx.str(tc.id));
        ctx.obj_put(call, "type", ctx.str("function"));
        auto fn = ctx.obj();
        ctx.obj_put(fn, "name", ctx.str(qualified_name(tc.name, tc.wire_namespace, tc.wire_name)));
        // Some clients encode the argument object twice.
        const auto start = tc.arguments_json.find_first_not_of(" \n\r\t");
        json::MutVal args;
        if (start != std::string::npos && tc.arguments_json[start] == '"') {
            const auto inner       = json::Doc::parse(tc.arguments_json);
            ToolCallRecord decoded = tc;
            decoded.arguments_json = inner.root().as_string();
            args = frontend::detail::parse_history_tool_arguments(ctx, decoded, index, calls.size(),
                                                                  false);
        } else {
            args =
                frontend::detail::parse_history_tool_arguments(ctx, tc, index, calls.size(), false);
        }
        for (auto [key, value] : args.object()) {
            (void)value;
            if (!valid_parameter(key)) invalid("invalid DSML parameter name in history");
        }
        origins.push_back({std::string(pointer) + "/tool_calls/" + std::to_string(calls.size()) +
                               "/function/arguments",
                           kAssistantData});
        ctx.obj_put(fn, "arguments", args);
        ctx.obj_put(call, "function", fn);
        ctx.arr_push(calls, call);
    }
    return calls;
}

// Merge each run of tool results and user blocks, sorting only result slots. Materialize
// media in the same traversal so nested images follow the order of the rendered results.
json::MutVal user_blocks(json::MutDoc& ctx, std::span<const ChatMessage> run,
                         std::span<const ToolCallRecord> previous, PreparedPrompt& pp) {
    std::unordered_map<std::string_view, std::size_t> order;
    for (std::size_t i = 0; i < previous.size(); ++i)
        if (!previous[i].id.empty()) order[previous[i].id] = i;
    std::vector<const ChatMessage*> results;
    for (const auto& m : run)
        if (m.role == "tool") results.push_back(&m);
    std::stable_sort(results.begin(), results.end(), [&](const auto* a, const auto* b) {
        const auto rank = [&](const auto* msg) {
            const auto it = order.find(msg->tool_call_id);
            return it == order.end() ? std::size_t{} : it->second;
        };
        return rank(a) < rank(b);
    });
    auto blocks      = ctx.arr();
    std::size_t next = 0;
    for (const auto& m : run) {
        if (m.role == "tool") {
            const auto& result = *results[next++];
            auto block         = ctx.obj();
            ctx.obj_put(block, "type", ctx.str("tool_result"));
            ctx.obj_put(block, "tool_use_id", ctx.str(result.tool_call_id));
            ctx.obj_put(block, "content", content(ctx, result, pp));
            ctx.arr_push(blocks, block);
        } else {
            auto data = content(ctx, m, pp);
            if (data.is_string()) {
                auto block = ctx.obj();
                ctx.obj_put(block, "type", ctx.str("text"));
                ctx.obj_put(block, "text", data);
                ctx.arr_push(blocks, block);
            } else {
                for (auto part : data.array()) ctx.arr_push(blocks, ctx.copy(part));
            }
        }
    }
    return blocks;
}

class Frontend final : public TextFrontend {
public:
    explicit Frontend(TextFrontendConfig cfg)
        : cfg_(std::move(cfg)),
          tmpl_(cfg_.chat_template_source.empty() ? std::string(kDefaultChatTemplate)
                                                  : std::move(cfg_.chat_template_source),
                "deepseek_chat_template") {
        if (!cfg_.tokenizer) return;
        const auto control = [&](std::string_view marker) {
            const auto ids = cfg_.tokenizer->encode(marker);
            if (ids.size() != 1)
                throw std::invalid_argument("missing dedicated control token: " +
                                            std::string(marker));
            return ids.front();
        };
        controls_.dsml  = control(kDsml);
        controls_.close = control(kThinkClose);
        const auto eos  = control(kEos);
        // The default 256 sentinel belongs to the byte tokenizer.
        if (cfg_.eos_token_ids == std::vector<TokenId>{256}) cfg_.eos_token_ids.clear();
        if (std::ranges::find(cfg_.eos_token_ids, eos) == cfg_.eos_token_ids.end())
            cfg_.eos_token_ids.push_back(eos);
    }

    std::string_view family_name() const noexcept override { return "deepseek"; }

    std::string_view model_id() const noexcept override { return cfg_.model_id; }

    std::string decode_token_bytes(TokenId id) const override {
        return cfg_.tokenizer ? std::string(cfg_.tokenizer->decode_token_bytes(id))
                              : TextFrontend::decode_token_bytes(id);
    }

    PreparedPrompt prepare_prompt(const CanonicalRequest& r,
                                  const PrepareOptions& options) const override try {
        PreparedPrompt pp;
        pp.namespace_id      = cfg_.cache_namespace_id;
        pp.constraint        = r.constraint;
        pp.sampling_defaults = options.sampling_defaults.has_presets
                                   ? options.sampling_defaults.non_thinking
                                   : SamplingPreset{.temperature = 1};
        if (r.api == ApiFormat::OpenAiCompletions) {
            validate_output_stops(r, false);
            if (!r.raw_prompt_tokens.empty()) {
                const auto n = options.max_prompt_tokens
                                   ? std::min(options.max_prompt_tokens, r.raw_prompt_tokens.size())
                                   : r.raw_prompt_tokens.size();
                pp.token_ids.assign(r.raw_prompt_tokens.begin(), r.raw_prompt_tokens.begin() + n);
                pp.truncated_prompt_budget =
                    options.max_prompt_tokens && n == options.max_prompt_tokens;
            } else {
                pp.rendered_prompt = r.raw_prompt;
                tokenize(pp, cfg_, options);
            }
            return pp;
        }
        if (r.messages.empty()) invalid("chat requires at least one message");
        const auto& last = r.messages.back();
        if (r.continue_final_message &&
            (last.role != "assistant" || last.has_media() || !last.tool_calls.empty() ||
             r.add_generation_prompt.value_or(false)))
            throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                               "continuation requires a final text assistant message");
        pp.tool_contract =
            prepare_tools(r, std::max(cfg_.tool_strict_level,
                                      r.tool_constraints.value_or(ToolStrictLevel::Function)));
        validate_output_stops(r, pp.tool_contract && pp.tool_contract->constrained);
        if (r.constraint && pp.tool_contract && !pp.tool_contract->tools.empty() &&
            r.constraint->kind != text::OutputConstraintKind::JsonObject &&
            r.constraint->kind != text::OutputConstraintKind::JsonSchema)
            throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                               "tools require a JSON response format when constrained");

        render(r, pp);
        if (pp.starts_in_reasoning) {
            pp.reasoning_close = kThinkClose;
            if (options.sampling_defaults.has_presets)
                pp.sampling_defaults = options.sampling_defaults.thinking;
            if (r.thinking_budget) {
                pp.thinking_budget = r.thinking_budget;
                if (cfg_.tokenizer)
                    pp.reasoning_close_tokens = {controls_.close};
                else
                    for (unsigned char c : kThinkClose) pp.reasoning_close_tokens.push_back(c);
            }
        }
        tokenize(pp, cfg_, options);
        return pp;
    } catch (const json::JsonError& e) {

        invalid(e.what());
    } catch (const std::invalid_argument& e) { invalid(e.what()); }

    std::unique_ptr<StreamingOutputDecoder>
    create_output_decoder(const CanonicalRequest& r,
                          const PreparedPrompt* prepared) const override {
        if (prepared) return make_decoder(cfg_, r, *prepared, controls_);
        PreparedPrompt pp;
        pp.constraint = r.constraint;
        if (r.api != ApiFormat::OpenAiCompletions) {
            pp.tool_contract =
                prepare_tools(r, std::max(cfg_.tool_strict_level,
                                          r.tool_constraints.value_or(ToolStrictLevel::Function)));
            if (!r.messages.empty())
                render(r, pp);
            else
                pp.starts_in_reasoning = r.enable_thinking.value_or(r.reasoning_effort != "none");
        }
        validate_output_stops(r, pp.tool_contract && pp.tool_contract->constrained);
        return make_decoder(cfg_, r, pp, controls_);
    }

private:
    void render(const CanonicalRequest& r, PreparedPrompt& pp) const {
        json::MutDoc ctx;
        auto root = ctx.obj();
        ctx.set_root(root);
        Settings settings;
        settings.merge(ctx, cfg_.default_chat_template_kwargs_json, nullptr);
        settings.merge(ctx, r.chat_template_kwargs_json, &r);
        ctx.obj_put(root, "enable_thinking", ctx.boolean(settings.enabled.value_or(true)));
        ctx.obj_put(root, "drop_thinking", ctx.boolean(settings.drop.value_or(true)));
        ctx.obj_put(root, "reasoning_effort",
                    ctx.u64(effort_value(settings.effort.empty() ? "high" : settings.effort)));
        ctx.obj_put(
            root, "add_generation_prompt",
            ctx.boolean(!r.continue_final_message && r.add_generation_prompt.value_or(true)));
        ctx.obj_put(root, "continue_final_message", ctx.boolean(r.continue_final_message));
        ctx.obj_put(root, "bos_token", ctx.str(kBos));
        ctx.obj_put(root, "eos_token", ctx.str(kEos));
        auto tools = ctx.arr();
        for (const auto& t : r.tools) {
            auto obj = ctx.obj();
            ctx.obj_put(obj, "type", ctx.str("function"));
            auto fn = frontend::detail::build_prompt_tool_function(ctx, t);
            if (!t.wire_namespace.empty())
                ctx.obj_put(fn, "name",
                            ctx.str(qualified_name(t.name, t.wire_namespace, t.wire_name)));
            ctx.obj_put(obj, "function", fn);
            ctx.arr_push(tools, obj);
        }
        ctx.obj_put(root, "tools", tools);
        auto messages = ctx.arr();
        std::vector<text::TemplateInputRegion> origins;
        std::vector<std::uint8_t> reasoning;
        const auto placement = root.find("tools_message_index");
        const auto tasks     = root.find("message_tasks");
        if (tasks && !tasks.is_object())
            invalid("message_tasks must map message indices to task names");
        const auto schema = r.constraint && r.constraint->kind == text::OutputConstraintKind::JsonSchema;
        const auto& first = r.messages.front();
        if (r.instructions) check_image(*r.instructions);
        if ((r.instructions && !r.instructions->empty()) ||
            (((!tools.empty() && !placement) || schema) && first.role != "system" &&
             first.role != "developer")) {
            auto sys = ctx.obj();
            ctx.obj_put(sys, "role", ctx.str("system"));
            ctx.obj_put(sys, "content", ctx.str(r.instructions.value_or("")));
            ctx.arr_push(messages, sys);
        }
        std::size_t tools_index = 0;
        if (placement) {
            const auto i = placement.try_u64();
            if (!i || *i >= r.messages.size() || r.messages[*i].role != "system")
                invalid("tools_message_index must select a system message");
        }
        std::span<const ToolCallRecord> previous;
        for (const auto& m : r.messages) {
            if (m.role != "assistant" && (!m.reasoning_content.empty() || !m.tool_calls.empty()))
                invalid("reasoning and calls require an assistant message");
            if (m.role != "tool" && (!m.tool_call_id.empty() || m.tool_result_is_error))
                invalid("tool result fields require a tool message");
        }
        for (std::size_t i = 0; i < r.messages.size();) {
            const auto& m      = r.messages[i];
            const auto pointer = "/messages/" + std::to_string(messages.size());
            const auto task    = tasks.find(std::to_string(i));
            if (placement.try_u64() == i) tools_index = messages.size();
            auto msg = ctx.obj();
            if (task) ctx.obj_put(msg, "task", ctx.copy(task));
            if (m.role == "user" || m.role == "tool") {
                auto j    = i + 1;
                bool only = m.role == "tool";
                while (j < r.messages.size() && !task && !tasks.contains(std::to_string(j))) {
                    if (r.messages[j].role == "user")
                        only = false;
                    else if (r.messages[j].role != "tool")
                        break;
                    ++j;
                }
                ctx.obj_put(msg, "role", ctx.str("user"));
                ctx.obj_put(msg, "tool_only", ctx.boolean(only));
                ctx.obj_put(
                    msg, "content",
                    user_blocks(ctx, std::span(r.messages).subspan(i, j - i), previous, pp));
                i = j;
            } else {
                if (m.role != "assistant" && m.role != "system" && m.role != "developer" &&
                    m.role != "latest_reminder")
                    invalid("unsupported chat role: " + m.role);
                ctx.obj_put(msg, "role", ctx.str(m.role == "developer" ? "system" : m.role));
                ctx.obj_put(msg, "content", content(ctx, m, pp));
                if (m.role == "assistant") {
                    reasoning.push_back(!m.reasoning_content.empty());
                    origins.push_back({pointer + "/content", kAssistantData});
                    origins.push_back({pointer + "/reasoning_content", kAssistantData});
                    ctx.obj_put(msg, "reasoning_content", ctx.str(m.reasoning_content));
                    if (!m.tool_calls.empty()) {
                        previous = m.tool_calls;
                        ctx.obj_put(msg, "tool_calls", history(ctx, m, i, pointer, origins));
                    }
                }
                ++i;
            }
            ctx.arr_push(messages, msg);
        }
        if (schema)
            ctx.obj_put(messages.at(0), "response_format",
                        ctx.copy(json::Doc::parse(r.constraint->source).root()));
        ctx.obj_put(root, "tools_message_index", ctx.u64(tools_index));
        ctx.obj_put(root, "messages", messages);
        static const std::array<std::string, 2> controls{"bos_token", "eos_token"};
        auto out = tmpl_.render(
            root, {.checkpoint = {}, .regions = origins, .control_variables = controls});
        if (r.continue_final_message) {
            pp.continuation = r.messages.back().content;
            if (!out.text.ends_with(pp.continuation))
                throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                                   "continuation text must end the rendered prompt");
        }
        inspect_layout(pp, std::move(out), reasoning);
    }

    TextFrontendConfig cfg_;
    text::JinjaTemplate tmpl_;
    ControlIds controls_;
};

class Factory final : public FrontendFactory {
public:
    std::string_view family_name() const noexcept override { return "deepseek"; }

    std::span<const std::string_view> visible_added_tokens(std::string_view) const override {
        return kGrounding;
    }

    std::unique_ptr<TextFrontend> create(TextFrontendConfig cfg) const override {
        return std::make_unique<Frontend>(std::move(cfg));
    }
};

} // namespace

std::unique_ptr<FrontendFactory> deepseek_factory() { return std::make_unique<Factory>(); }

} // namespace ninfer::frontend
