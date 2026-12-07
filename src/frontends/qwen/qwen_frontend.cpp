#include "ninfer/frontend/frontend.h"

#include "ninfer/json/json.h"
#include "ninfer/text/jinja.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace ninfer::frontend {
namespace {

// Never duplicates <|im_start|>system: merges tool declarations into existing leading system msg!
constexpr std::string_view kDefaultQwenTemplate =
    "{%- set has_sys = (messages|length > 0 and messages[0].role == 'system') -%}"
    "{%- if tools or has_sys -%}"
    "<|im_start|>system\n"
    "{%- if has_sys -%}{{ messages[0].content }}{%- if tools -%}\n{%- endif -%}{%- endif -%}"
    "{%- if tools -%}You have access to tools:\n"
    "{%- for t in tools -%}<tool>{{ t.name }}: {{ t.description }} {{ t.parameters }}</tool>\n{%- endfor -%}"
    "{%- endif -%}"
    "<|im_end|>\n"
    "{%- endif -%}"
    "{%- for m in messages -%}"
    "{%- if not (loop.first and has_sys) -%}"
    "<|im_start|>{{ m.role }}\n{{ m.content }}"
    "{%- if m.tool_calls -%}"
    "{%- for tc in m.tool_calls -%}<tool_call>{\"name\":\"{{ tc.function.name }}\",\"arguments\":{{ tc.function.arguments }}}</tool_call>{%- endfor -%}"
    "{%- endif -%}"
    "<|im_end|>\n"
    "{%- endif -%}"
    "{%- endfor -%}"
    "<|im_start|>assistant\n"
    "{% if enable_thinking %}<think>\n{% endif %}";

constexpr std::string_view kThinkOpen     = "<think>";
constexpr std::string_view kThinkClose    = "</think>";
constexpr std::string_view kToolCallOpen  = "<tool_call>";
constexpr std::string_view kToolCallClose = "</tool_call>";
constexpr std::size_t kMaxToolBufBytes    = std::size_t{1024} * 1024;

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

bool is_eos(TokenId id, std::span<const TokenId> eos_ids) noexcept {
    return std::ranges::find(eos_ids, id) != eos_ids.end();
}

// Incremental Qwen decoder:
// - Uses Utf8IncrementalDecoder (never throws on split CJK/emoji BPE tokens).
// - Only parses <think>...</think> when enable_thinking == true.
// - Streams <tool_call> incrementally once name + arguments prefix are observed, with 1 MiB cap.
class QwenOutputDecoder final : public StreamingOutputDecoder {
public:
    QwenOutputDecoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                      std::vector<std::string> stop_strings, bool start_in_thinking,
                      bool parse_think_tags)
        : tok_(std::move(tok)), eos_ids_(std::move(eos_ids)), matcher_(std::move(stop_strings)),
          parse_think_tags_(parse_think_tags),
          state_(start_in_thinking ? State::Thinking : State::Content) {}

    std::vector<protocol::CanonicalStreamDelta>
    feed_tokens(std::span<const TokenId> tokens) override {
        if (matcher_.stopped() || tokens.empty()) return {};
        std::string piece;
        if (tok_) {
            for (TokenId id : tokens) {
                if (is_eos(id, eos_ids_)) break;
                piece.append(utf8_dec_.feed_token(*tok_, id, /*skip_special_tokens=*/false));
            }
        } else {
            for (TokenId id : tokens) {
                if (is_eos(id, eos_ids_)) break;
                if (id >= 0 && id <= 255) {
                    const char ch = static_cast<char>(id);
                    piece.append(utf8_dec_.feed_bytes(std::string_view(&ch, 1)));
                }
            }
        }
        return feed_text(piece);
    }

    std::vector<protocol::CanonicalStreamDelta> feed_text(std::string_view text) override {
        std::vector<protocol::CanonicalStreamDelta> out;
        if (matcher_.stopped() || text.empty()) return out;
        const auto res = matcher_.feed(text);
        if (!res.emit_text.empty()) process_stream(res.emit_text, out, /*eof=*/false);
        if (res.stopped) process_stream({}, out, /*eof=*/true);
        return out;
    }

    std::vector<protocol::CanonicalStreamDelta> finish() override {
        std::vector<protocol::CanonicalStreamDelta> out;
        const std::string utf8_tail = utf8_dec_.finish();
        if (!utf8_tail.empty()) {
            auto d = feed_text(utf8_tail);
            out.insert(out.end(), std::make_move_iterator(d.begin()),
                       std::make_move_iterator(d.end()));
        }
        const std::string stop_tail = matcher_.flush();
        process_stream(stop_tail, out, /*eof=*/true);
        return out;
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

    void emit_content(std::string_view text, std::vector<protocol::CanonicalStreamDelta>& out) {
        if (text.empty()) return;
        content_.append(text);
        protocol::CanonicalStreamDelta d;
        d.content_delta = std::string(text);
        out.push_back(std::move(d));
    }

    void emit_reasoning(std::string_view text, std::vector<protocol::CanonicalStreamDelta>& out) {
        if (text.empty()) return;
        reasoning_.append(text);
        protocol::CanonicalStreamDelta d;
        d.reasoning_delta = std::string(text);
        out.push_back(std::move(d));
    }

    // Attempts incremental emission of tool_call header + arguments prefix while inside <tool_call>.
    void try_stream_tool_progress(std::vector<protocol::CanonicalStreamDelta>& out) {
        if (!tool_started_) {
            const std::size_t nkey = tool_buf_.find("\"name\"");
            const std::size_t akey = tool_buf_.find("\"arguments\"");
            if (nkey == std::string::npos || akey == std::string::npos || akey < nkey) return;
            const std::size_t q1 = tool_buf_.find('"', nkey + 6);
            if (q1 == std::string::npos || q1 >= akey) return;
            const std::size_t q2 = tool_buf_.find('"', q1 + 1);
            if (q2 == std::string::npos || q2 >= akey) return;
            const std::size_t acolon = tool_buf_.find(':', akey + 11);
            if (acolon == std::string::npos) return;
            std::size_t astart = acolon + 1;
            while (astart < tool_buf_.size() &&
                   std::isspace(static_cast<unsigned char>(tool_buf_[astart]))) {
                ++astart;
            }
            if (astart >= tool_buf_.size()) return;

            tool_started_      = true;
            tool_stream_idx_   = static_cast<std::uint32_t>(tool_calls_.size());
            tool_stream_id_    = "call_" + std::to_string(tool_stream_idx_);
            tool_stream_name_  = tool_buf_.substr(q1 + 1, q2 - (q1 + 1));
            tool_args_offset_  = astart;
            tool_args_emitted_ = 0;

            protocol::CanonicalStreamDelta d;
            d.tool_delta = protocol::ToolCallDelta{tool_stream_idx_,
                                                   tool_stream_id_,
                                                   tool_stream_name_,
                                                   "",
                                                   /*is_start=*/true,
                                                   /*is_end=*/false};
            out.push_back(std::move(d));
        }

        // Stream safe prefix of arguments (holding back trailing 4 chars for closing "}" / whitespace).
        if (tool_started_ && tool_buf_.size() > tool_args_offset_ + tool_args_emitted_ + 4) {
            const std::size_t safe_end = tool_buf_.size() - 4;
            const std::size_t from     = tool_args_offset_ + tool_args_emitted_;
            if (safe_end > from) {
                std::string chunk = tool_buf_.substr(from, safe_end - from);
                tool_args_emitted_ += chunk.size();
                protocol::CanonicalStreamDelta d;
                d.tool_delta = protocol::ToolCallDelta{tool_stream_idx_,
                                                       tool_stream_id_,
                                                       tool_stream_name_,
                                                       std::move(chunk),
                                                       /*is_start=*/false,
                                                       /*is_end=*/false};
                out.push_back(std::move(d));
            }
        }
    }

    void commit_tool_call(std::string_view raw_json,
                          std::vector<protocol::CanonicalStreamDelta>& out) {
        const std::string_view trimmed = trim_ws(raw_json);
        if (trimmed.empty()) {
            reset_tool_stream_state();
            return;
        }
        try {
            const auto doc  = json::Doc::parse(trimmed);
            const auto root = doc.root();
            if (!root.is_object()) {
                reset_tool_stream_state();
                return;
            }
            const auto name = root.find("name").try_string();
            if (!name || name->empty()) {
                reset_tool_stream_state();
                return;
            }

            std::string args_str = "{}";
            const auto args_val  = root.find("arguments");
            if (args_val.valid()) {
                args_str =
                    args_val.is_string() ? std::string(args_val.as_string()) : args_val.dump();
            }

            const std::uint32_t idx =
                tool_started_ ? tool_stream_idx_ : static_cast<std::uint32_t>(tool_calls_.size());
            const std::string id = tool_started_ ? tool_stream_id_ : ("call_" + std::to_string(idx));
            tool_calls_.push_back(protocol::ToolCallRecord{id, std::string(*name), args_str});

            if (tool_started_) {
                // Emit remaining un-emitted tail (or empty closing chunk with is_end=true).
                std::string rem;
                if (tool_args_emitted_ < args_str.size()) {
                    rem = args_str.substr(tool_args_emitted_);
                }
                protocol::CanonicalStreamDelta d;
                d.tool_delta = protocol::ToolCallDelta{idx,
                                                       id,
                                                       std::string(*name),
                                                       std::move(rem),
                                                       /*is_start=*/false,
                                                       /*is_end=*/true};
                out.push_back(std::move(d));
            } else {
                protocol::CanonicalStreamDelta d;
                d.tool_delta = protocol::ToolCallDelta{idx,
                                                       id,
                                                       std::string(*name),
                                                       args_str,
                                                       /*is_start=*/true,
                                                       /*is_end=*/true};
                out.push_back(std::move(d));
            }
        } catch (const json::JsonError&) {
            // Malformed or truncated tool JSON stays suppressed from content.
        }
        reset_tool_stream_state();
    }

    void reset_tool_stream_state() {
        tool_buf_.clear();
        tool_started_      = false;
        tool_stream_idx_   = 0;
        tool_stream_id_.clear();
        tool_stream_name_.clear();
        tool_args_offset_  = 0;
        tool_args_emitted_ = 0;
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
                // Only match <think> when enable_thinking == true!
                const std::size_t think_pos =
                    parse_think_tags_ ? buf_.find(kThinkOpen) : std::string::npos;
                const std::size_t tool_pos = buf_.find(kToolCallOpen);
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
                    reset_tool_stream_state();
                    state_ = State::InToolCall;
                    continue;
                }
                const std::size_t hold =
                    eof ? 0
                        : std::max(parse_think_tags_ ? partial_suffix_match(buf_, kThinkOpen) : 0U,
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
                if (tool_buf_.size() + pos <= kMaxToolBufBytes) {
                    tool_buf_.append(buf_.data(), pos);
                }
                buf_.erase(0, pos + kToolCallClose.size());
                commit_tool_call(tool_buf_, out);
                state_ = State::Content;
                continue;
            }
            const std::size_t hold = eof ? 0 : partial_suffix_match(buf_, kToolCallClose);
            const std::size_t take = buf_.size() - hold;
            if (take > 0) {
                if (tool_buf_.size() + take > kMaxToolBufBytes) {
                    // Truncation guard: abort malformed unbounded tool_call cleanly.
                    reset_tool_stream_state();
                    buf_.erase(0, take);
                    state_ = State::Content;
                    continue;
                }
                tool_buf_.append(buf_.data(), take);
                buf_.erase(0, take);
                if (!eof) try_stream_tool_progress(out);
            }
            if (eof && !tool_buf_.empty()) {
                commit_tool_call(tool_buf_, out);
            }
            break;
        }
    }

    std::shared_ptr<const text::Tokenizer> tok_;
    std::vector<TokenId> eos_ids_;
    text::Utf8IncrementalDecoder utf8_dec_;
    StopStringMatcher matcher_;
    bool parse_think_tags_      = true;
    State state_                = State::Content;
    bool strip_next_leading_nl_ = false;
    std::string buf_;
    std::string tool_buf_;
    bool tool_started_              = false;
    std::uint32_t tool_stream_idx_  = 0;
    std::string tool_stream_id_;
    std::string tool_stream_name_;
    std::size_t tool_args_offset_  = 0;
    std::size_t tool_args_emitted_ = 0;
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
        const bool start_thinking = request.enable_thinking.value_or(false);
        pp.reasoning_close = start_thinking ? std::string(kThinkClose) : std::string{};

        std::vector<std::string> markers;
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
                std::string c = m.content;
                for (const auto& media : m.media) {
                    const std::string mk =
                        "<|vision_" + std::to_string(pp.media_refs.size()) + "|>";
                    if (!c.empty()) c.push_back(' ');
                    c.append(mk);
                    markers.push_back(mk);
                    pp.media_refs.push_back(media);
                }
                auto mo = ctx.obj();
                ctx.obj_put(mo, "role", ctx.str(m.role));
                ctx.obj_put(mo, "content", ctx.str(c));
                if (!m.name.empty()) ctx.obj_put(mo, "name", ctx.str(m.name));
                if (!m.tool_call_id.empty()) ctx.obj_put(mo, "tool_call_id", ctx.str(m.tool_call_id));
                if (!m.tool_calls.empty()) {
                    auto tcs = ctx.arr();
                    for (const auto& tc : m.tool_calls) {
                        auto tco = ctx.obj();
                        ctx.obj_put(tco, "id", ctx.str(tc.id));
                        ctx.obj_put(tco, "type", ctx.str("function"));
                        auto fn = ctx.obj();
                        ctx.obj_put(fn, "name", ctx.str(tc.name));
                        ctx.obj_put(fn, "arguments", ctx.str(tc.arguments_json));
                        ctx.obj_put(tco, "function", fn);
                        ctx.arr_push(tcs, tco);
                    }
                    ctx.obj_put(mo, "tool_calls", tcs);
                }
                ctx.arr_push(msgs, mo);
            }
            ctx.obj_put(root, "messages", msgs);
            ctx.obj_put(root, "tools", tools);
            ctx.obj_put(root, "enable_thinking", ctx.boolean(start_thinking));
            ctx.set_root(root);
            pp.rendered_prompt = tmpl_.render(ctx.root()).text;
        }

        const std::uint32_t bt = std::max(1U, cfg_.block_tokens);
        if (!pp.media_refs.empty()) {
            std::vector<std::size_t> byte_offsets;
            byte_offsets.reserve(markers.size());
            std::size_t from = 0;
            for (const auto& mk : markers) {
                const std::size_t pos = pp.rendered_prompt.find(mk, from);
                if (pos != std::string::npos) {
                    byte_offsets.push_back(pos);
                    from = pos + mk.size();
                } else {
                    byte_offsets.push_back(0);
                }
            }
            if (cfg_.tokenizer) {
                const auto bres =
                    cfg_.tokenizer->encode_with_boundaries(pp.rendered_prompt, byte_offsets);
                pp.token_ids = bres.input_ids;
                for (std::size_t i = 0; i < pp.media_refs.size(); ++i) {
                    const std::size_t tok_off =
                        (i < bres.boundaries.size())
                            ? bres.boundaries[i].exact_frontier.value_or(
                                  bres.boundaries[i].stable_frontier)
                            : 0U;
                    pp.mm_tags.push_back(context::MultimodalTag{
                        static_cast<std::uint32_t>(tok_off / bt), hash_media_ref(pp.media_refs[i])});
                }
            } else {
                pp.token_ids.reserve(pp.rendered_prompt.size());
                for (unsigned char c : pp.rendered_prompt) {
                    pp.token_ids.push_back(static_cast<TokenId>(c));
                }
                for (std::size_t i = 0; i < pp.media_refs.size(); ++i) {
                    pp.mm_tags.push_back(context::MultimodalTag{
                        static_cast<std::uint32_t>(byte_offsets[i] / bt),
                        hash_media_ref(pp.media_refs[i])});
                }
            }
        } else {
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

    std::unique_ptr<StreamingOutputDecoder>
    create_output_decoder(const protocol::CanonicalRequest& request) const override {
        auto stops = request.sampling.stop_strings;
        stops.emplace_back("<|im_end|>");
        return std::make_unique<QwenOutputDecoder>(cfg_.tokenizer, cfg_.eos_token_ids,
                                                   std::move(stops), request.enable_thinking.value_or(false), request.enable_thinking.value_or(true));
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
