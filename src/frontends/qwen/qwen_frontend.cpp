#include "ninfer/frontend/frontend.h"

#include "ninfer/json/json.h"
#include "ninfer/text/jinja.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace ninfer::frontend {
namespace {

constexpr std::string_view kDefaultQwenTemplate =
    "{%- if tools -%}"
    "<|im_start|>system\nYou have access to tools:\n"
    "{%- for t in tools -%}<tool>{{ t.name }}: {{ t.description }} {{ t.parameters }}</tool>\n{%- "
    "endfor -%}"
    "<|im_end|>\n"
    "{%- endif -%}"
    "{%- for m in messages -%}"
    "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
    "{%- endfor -%}"
    "<|im_start|>assistant\n"
    "{% if enable_thinking %}<think>\n{% endif %}";

constexpr std::string_view kThinkOpen     = "<think>";
constexpr std::string_view kThinkClose    = "</think>";
constexpr std::string_view kToolCallOpen  = "<tool_call>";
constexpr std::string_view kToolCallClose = "</tool_call>";

std::size_t partial_suffix_match(std::string_view buf, std::string_view tag) noexcept {
    const std::size_t max_len = std::min(buf.size(), tag.size() - 1);
    for (std::size_t len = max_len; len > 0; --len) {
        if (tag.starts_with(buf.substr(buf.size() - len))) return len;
    }
    return 0;
}

std::string_view trim_ws(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

// Incremental Qwen decoder: handles <think>...</think> reasoning separation,
// <tool_call>{"name":...,"arguments":...}</tool_call> structured tool extraction, and stop strings.
class QwenOutputDecoder final : public StreamingOutputDecoder {
public:
    QwenOutputDecoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                      std::vector<std::string> stops, bool starts_in_thinking)
        : tok_(std::move(tok)), eos_ids_(std::move(eos_ids)), matcher_(std::move(stops)),
          state_(starts_in_thinking ? State::Thinking : State::Content) {}

    std::vector<protocol::CanonicalStreamDelta>
    feed_tokens(std::span<const TokenId> tokens) override {
        std::string text;
        if (tok_) {
            std::vector<int> filtered;
            filtered.reserve(tokens.size());
            for (TokenId id : tokens) {
                if (std::ranges::find(eos_ids_, id) != eos_ids_.end()) continue;
                filtered.push_back(static_cast<int>(id));
            }
            text = tok_->decode(filtered);
        } else {
            text.reserve(tokens.size());
            for (TokenId id : tokens) {
                if (std::ranges::find(eos_ids_, id) != eos_ids_.end()) continue;
                if (id >= 0 && id < 256) text.push_back(static_cast<char>(id));
            }
        }
        return feed_text(text);
    }

    std::vector<protocol::CanonicalStreamDelta> feed_text(std::string_view text) override {
        std::vector<protocol::CanonicalStreamDelta> deltas;
        if (matcher_.stopped() || text.empty()) return deltas;
        auto stopped = matcher_.feed(text);
        if (!stopped.emit_text.empty()) {
            process_stream(stopped.emit_text, deltas, /*eof=*/false);
        }
        return deltas;
    }

    std::vector<protocol::CanonicalStreamDelta> finish() override {
        std::vector<protocol::CanonicalStreamDelta> deltas;
        const std::string tail = matcher_.flush();
        if (!tail.empty()) process_stream(tail, deltas, /*eof=*/false);
        process_stream({}, deltas, /*eof=*/true);
        return deltas;
    }

    bool stopped_by_stop_string() const noexcept override { return matcher_.stopped(); }

    std::string_view matched_stop_string() const noexcept override {
        return matcher_.matched_stop();
    }

    const std::string& accumulated_content() const noexcept override { return content_; }

    const std::string& accumulated_reasoning() const noexcept override { return reasoning_; }

    const std::vector<protocol::ToolCallRecord>& completed_tool_calls() const noexcept override {
        return tool_calls_;
    }

private:
    enum class State : std::uint8_t {
        Thinking,
        Content,
        InToolCall,
    };

    void emit_reasoning(std::string s, std::vector<protocol::CanonicalStreamDelta>& out) {
        if (s.empty()) return;
        reasoning_.append(s);
        protocol::CanonicalStreamDelta d;
        d.reasoning_delta = std::move(s);
        out.push_back(std::move(d));
    }

    void emit_content(std::string s, std::vector<protocol::CanonicalStreamDelta>& out) {
        if (s.empty()) return;
        content_.append(s);
        protocol::CanonicalStreamDelta d;
        d.content_delta = std::move(s);
        out.push_back(std::move(d));
    }

    void commit_tool_call(std::string_view raw_json,
                          std::vector<protocol::CanonicalStreamDelta>& out) {
        const std::string_view trimmed = trim_ws(raw_json);
        if (trimmed.empty()) return;
        try {
            const auto doc  = json::Doc::parse(trimmed);
            const auto root = doc.root();
            if (!root.is_object()) return;
            const auto name = root.find("name").try_string();
            if (!name || name->empty()) return;

            std::string args_str = "{}";
            const auto args_val  = root.find("arguments");
            if (args_val.valid()) {
                args_str =
                    args_val.is_string() ? std::string(args_val.as_string()) : args_val.dump();
            }

            const std::uint32_t idx = static_cast<std::uint32_t>(tool_calls_.size());
            const std::string id    = "call_" + std::to_string(idx);
            tool_calls_.push_back(protocol::ToolCallRecord{id, std::string(*name), args_str});

            protocol::CanonicalStreamDelta d;
            d.tool_delta = protocol::ToolCallDelta{idx,
                                                   id,
                                                   std::string(*name),
                                                   args_str,
                                                   /*is_start=*/true,
                                                   /*is_end=*/true};
            out.push_back(std::move(d));
        } catch (const json::JsonError&) {
            // Malformed tool JSON stays suppressed from content (never silently retracted).
        }
    }

    void process_stream(std::string_view chunk, std::vector<protocol::CanonicalStreamDelta>& out,
                        bool eof) {
        buf_.append(chunk);
        for (;;) {
            if (state_ == State::Thinking) {
                const std::size_t pos = buf_.find(kThinkClose);
                if (pos != std::string::npos) {
                    emit_reasoning(buf_.substr(0, pos), out);
                    buf_.erase(0, pos + kThinkClose.size());
                    strip_next_leading_nl_ = true;
                    state_                 = State::Content;
                    continue;
                }
                const std::size_t hold = eof ? 0 : partial_suffix_match(buf_, kThinkClose);
                const std::size_t emit = buf_.size() - hold;
                if (emit > 0) {
                    emit_reasoning(buf_.substr(0, emit), out);
                    buf_.erase(0, emit);
                }
                break;
            }

            if (state_ == State::Content) {
                if (strip_next_leading_nl_ && !buf_.empty()) {
                    strip_next_leading_nl_ = false;
                    if (buf_.front() == '\n') {
                        buf_.erase(0, 1);
                        if (buf_.empty()) break;
                    }
                }
                const std::size_t think_pos = buf_.find(kThinkOpen);
                const std::size_t tool_pos  = buf_.find(kToolCallOpen);
                if (think_pos != std::string::npos &&
                    (tool_pos == std::string::npos || think_pos < tool_pos)) {
                    emit_content(buf_.substr(0, think_pos), out);
                    buf_.erase(0, think_pos + kThinkOpen.size());
                    if (!buf_.empty() && buf_.front() == '\n') buf_.erase(0, 1);
                    state_ = State::Thinking;
                    continue;
                }
                if (tool_pos != std::string::npos) {
                    emit_content(buf_.substr(0, tool_pos), out);
                    buf_.erase(0, tool_pos + kToolCallOpen.size());
                    tool_buf_.clear();
                    state_ = State::InToolCall;
                    continue;
                }
                const std::size_t hold = eof ? 0
                                             : std::max(partial_suffix_match(buf_, kThinkOpen),
                                                        partial_suffix_match(buf_, kToolCallOpen));
                const std::size_t emit = buf_.size() - hold;
                if (emit > 0) {
                    emit_content(buf_.substr(0, emit), out);
                    buf_.erase(0, emit);
                }
                break;
            }

            // State::InToolCall
            const std::size_t pos = buf_.find(kToolCallClose);
            if (pos != std::string::npos) {
                tool_buf_.append(buf_.data(), pos);
                buf_.erase(0, pos + kToolCallClose.size());
                commit_tool_call(tool_buf_, out);
                tool_buf_.clear();
                state_ = State::Content;
                continue;
            }
            const std::size_t hold = eof ? 0 : partial_suffix_match(buf_, kToolCallClose);
            const std::size_t take = buf_.size() - hold;
            if (take > 0) {
                tool_buf_.append(buf_.data(), take);
                buf_.erase(0, take);
            }
            if (eof && !tool_buf_.empty()) {
                commit_tool_call(tool_buf_, out);
                tool_buf_.clear();
            }
            break;
        }
    }

    std::shared_ptr<const text::Tokenizer> tok_;
    std::vector<TokenId> eos_ids_;
    StopStringMatcher matcher_;
    State state_                = State::Content;
    bool strip_next_leading_nl_ = false;
    std::string buf_;
    std::string tool_buf_;
    std::string content_;
    std::string reasoning_;
    std::vector<protocol::ToolCallRecord> tool_calls_;
};

class QwenTextFrontend final : public TextFrontend {
public:
    explicit QwenTextFrontend(TextFrontendConfig cfg)
        : cfg_(std::move(cfg)),
          tmpl_(cfg_.chat_template_source.empty() ? std::string(kDefaultQwenTemplate)
                                                  : cfg_.chat_template_source,
                "qwen_chat") {}

    std::string_view family_name() const noexcept override { return "qwen"; }

    std::string_view model_id() const noexcept override { return cfg_.model_id; }

    PreparedPrompt prepare_prompt(const protocol::CanonicalRequest& request) const override {
        PreparedPrompt pp;
        pp.namespace_id    = cfg_.cache_namespace_id;
        pp.constraint      = request.constraint;
        pp.reasoning_close = request.enable_thinking ? std::string(kThinkClose) : std::string{};

        if (request.api == protocol::ApiFormat::OpenAiCompletions) {
            if (!request.raw_prompt_tokens.empty()) {
                pp.token_ids = request.raw_prompt_tokens;
                return pp;
            }
            pp.rendered_prompt = request.raw_prompt;
        } else {
            json::MutDoc ctx;
            auto root  = ctx.obj();
            auto msgs  = ctx.arr();
            auto tools = ctx.arr();
            for (const auto& t : request.tools) {
                auto to = ctx.obj();
                ctx.obj_put(to, "name", ctx.str(t.name));
                ctx.obj_put(to, "description", ctx.str(t.description));
                ctx.obj_put(to, "parameters", ctx.str(t.parameters_json));
                ctx.arr_push(tools, to);
            }
            for (const auto& m : request.messages) {
                auto mo = ctx.obj();
                ctx.obj_put(mo, "role", ctx.str(m.role));
                ctx.obj_put(mo, "content", ctx.str(m.content));
                ctx.arr_push(msgs, mo);
                for (const auto& media : m.media) pp.media_refs.push_back(media);
            }
            ctx.obj_put(root, "messages", msgs);
            ctx.obj_put(root, "tools", tools);
            ctx.obj_put(root, "enable_thinking", ctx.boolean(request.enable_thinking));
            ctx.set_root(root);
            pp.rendered_prompt = tmpl_.render(ctx.root()).text;
        }

        if (cfg_.tokenizer) {
            const auto ids = cfg_.tokenizer->encode(pp.rendered_prompt);
            pp.token_ids.reserve(ids.size());
            for (int id : ids) pp.token_ids.push_back(static_cast<TokenId>(id));
        } else {
            pp.token_ids.reserve(pp.rendered_prompt.size());
            for (unsigned char c : pp.rendered_prompt)
                pp.token_ids.push_back(static_cast<TokenId>(c));
        }
        pp.mm_tags = build_multimodal_tags(pp.media_refs, 0);
        return pp;
    }

    std::unique_ptr<StreamingOutputDecoder>
    create_output_decoder(const protocol::CanonicalRequest& request) const override {
        auto stops = request.sampling.stop_strings;
        stops.emplace_back("<|im_end|>");
        return std::make_unique<QwenOutputDecoder>(cfg_.tokenizer, cfg_.eos_token_ids,
                                                   std::move(stops), request.enable_thinking);
    }

private:
    TextFrontendConfig cfg_;
    text::JinjaTemplate tmpl_;
};

} // namespace

std::unique_ptr<TextFrontend> make_qwen_text_frontend(TextFrontendConfig cfg) {
    return std::make_unique<QwenTextFrontend>(std::move(cfg));
}

} // namespace ninfer::frontend
