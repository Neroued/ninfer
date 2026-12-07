#include "ninfer/frontend/frontend.h"

#include "ninfer/json/json.h"
#include "ninfer/text/jinja.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace ninfer::frontend {
namespace {

// Preserves required ChatML newlines (<|im_start|>system\n ... <|im_end|>\n) without whitespace-trimming bugs (A08)
// and merges tool declarations into existing leading system messages cleanly!
constexpr std::string_view kDefaultQwenTemplate =
    "{%- set has_sys = (messages|length > 0 and messages[0].role == 'system') -%}"
    "{%- if tools or has_sys -%}"
    "<|im_start|>system\n"
    "{% if has_sys %}{{ messages[0].content }}{% if tools %}\n{% endif %}{% endif %}"
    "{% if tools %}You have access to tools:\n"
    "{%- for t in tools -%}<tool>{{ t.name }}: {{ t.description }} {{ t.parameters | tojson }}</tool>\n{%- endfor -%}"
    "{% endif %}"
    "<|im_end|>\n"
    "{% endif %}"
    "{%- for m in messages -%}"
    "{%- if not (loop.first and has_sys) -%}"
    "<|im_start|>{{ m.role }}\n{{ m.content }}"
    "{%- if m.tool_calls -%}"
    "{%- for tc in m.tool_calls -%}<tool_call>{\"name\":\"{{ tc.function.name }}\",\"arguments\":{{ tc.function.arguments | tojson }}}</tool_call>{%- endfor -%}"
    "{%- endif -%}"
    "<|im_end|>\n"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "<|im_start|>assistant\n"
    "{% if enable_thinking %}<think>\n{% endif %}"
    "{%- endif -%}";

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

// Clamp a byte prefix length strictly to a complete UTF-8 scalar boundary (BUG-02 / A01).
std::size_t utf8_safe_prefix_len(std::string_view s, std::size_t max_len) noexcept {
    std::size_t n = std::min(s.size(), max_len);
    if (n == 0 || n == s.size()) return n;
    // Walk back past any trailing UTF-8 continuation bytes (10xxxxxx).
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0U) == 0x80U) { --n; }
    return n;
}

// Locate end of a JSON value starting at `start` (returns std::string::npos if incomplete).
std::size_t find_json_value_end(std::string_view s, std::size_t start) noexcept {
    if (start >= s.size()) return std::string::npos;
    const char first = s[start];
    if (first == '{' || first == '[') {
        std::size_t depth = 0;
        bool in_str       = false;
        bool esc          = false;
        for (std::size_t i = start; i < s.size(); ++i) {
            const char c = s[i];
            if (in_str) {
                if (esc) {
                    esc = false;
                } else if (c == '\\') {
                    esc = true;
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (c == '"') {
                in_str = true;
            } else if (c == '{' || c == '[') {
                ++depth;
            } else if (c == '}' || c == ']') {
                if (depth == 0) return std::string::npos;
                if (--depth == 0) return i + 1;
            }
        }
        return std::string::npos;
    }
    if (first == '"') {
        bool esc = false;
        for (std::size_t i = start + 1; i < s.size(); ++i) {
            const char c = s[i];
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                return i + 1;
            }
        }
        return std::string::npos;
    }
    // Primitive scalar (number / bool / null): ends at structural delimiter or whitespace.
    for (std::size_t i = start; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == ',' || c == '}' || c == ']' || std::isspace(c)) return i;
    }
    return std::string::npos;
}

// Return how many safe bytes starting at `args_start` are strictly inside the JSON `arguments` value
// (never crossing past the closing `}` / `]` / `"` of the value itself).
std::size_t safe_json_args_stream_end(std::string_view s, std::size_t start) noexcept {
    if (start >= s.size()) return start;
    const char first = s[start];
    if (first != '{' && first != '[') return start;
    std::size_t depth = 0;
    bool in_str       = false;
    bool esc          = false;
    for (std::size_t i = start; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            if (depth == 0) return start;
            if (--depth == 0) return i + 1; // Exact inclusive end of arguments value!
        }
    }
    // Still inside arguments object/array: every byte up to s.size() belongs to arguments!
    return s.size();
}

// Find `</tool_call>` inside `buf` ONLY outside JSON string literals (when tool_buf_ starts with `{`).
std::size_t find_tool_close_aware(std::string_view combined, std::size_t search_from) noexcept {
    const std::string_view trimmed = trim_ws(combined);
    if (trimmed.empty() || trimmed.front() != '{') {
        return combined.find(kToolCallClose, search_from);
    }
    bool in_str = false;
    bool esc    = false;
    for (std::size_t i = 0; i < combined.size(); ++i) {
        const char c = combined[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (i >= search_from && c == '<' &&
            combined.substr(i).starts_with(kToolCallClose)) {
            return i;
        }
        if (c == '"') in_str = true;
    }
    return std::string::npos;
}

// Parse Qwen 3.6 XML tool call: <function=NAME><parameter=K>V</parameter>...</function>
bool try_parse_qwen_xml_tool_call(std::string_view raw, std::string& out_name,
                                  std::string& out_args_json) {
    const std::string_view s = trim_ws(raw);
    const std::size_t fn_pos = s.find("<function=");
    if (fn_pos == std::string::npos) return false;
    const std::size_t name_start = fn_pos + 10;
    const std::size_t name_end   = s.find('>', name_start);
    if (name_end == std::string::npos) return false;
    out_name = std::string(trim_ws(s.substr(name_start, name_end - name_start)));
    if (out_name.empty()) return false;

    std::size_t body_end = s.find("</function>", name_end + 1);
    if (body_end == std::string::npos) body_end = s.size();
    const std::string_view body = s.substr(name_end + 1, body_end - (name_end + 1));

    std::string json_buf;
    json::Writer w(json_buf);
    w.begin_obj();
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t p_open = body.find("<parameter=", pos);
        if (p_open == std::string::npos) break;
        const std::size_t k_start = p_open + 11;
        const std::size_t k_end   = body.find('>', k_start);
        if (k_end == std::string::npos) break;
        const std::string_view key = trim_ws(body.substr(k_start, k_end - k_start));
        const std::size_t v_start  = k_end + 1;
        const std::size_t p_close  = body.find("</parameter>", v_start);
        if (p_close == std::string::npos) break;
        std::string_view val = body.substr(v_start, p_close - v_start);
        // Strip single leading/trailing formatting newline per Qwen 3.6 XML schema.
        if (!val.empty() && val.front() == '\n') val.remove_prefix(1);
        if (!val.empty() && val.back() == '\n') val.remove_suffix(1);

        w.key(key);
        // Preserve native JSON values (numbers, booleans, objects, arrays) when parseable; else string.
        const std::string_view vtrim = trim_ws(val);
        bool wrote_raw               = false;
        if (!vtrim.empty() && (vtrim.front() == '{' || vtrim.front() == '[' ||
                               vtrim == "true" || vtrim == "false" || vtrim == "null" ||
                               std::isdigit(static_cast<unsigned char>(vtrim.front())) ||
                               vtrim.front() == '-')) {
            try {
                const auto parsed = json::Doc::parse(vtrim);
                if (parsed.root().valid()) {
                    w.val_raw_json(parsed.root().dump());
                    wrote_raw = true;
                }
            } catch (...) {}
        }
        if (!wrote_raw) w.val_str(val);
        pos = p_close + 12;
    }
    w.end_obj();
    out_args_json = std::move(json_buf);
    return true;
}

bool is_eos(TokenId id, std::span<const TokenId> eos_ids) noexcept {
    return std::ranges::find(eos_ids, id) != eos_ids.end();
}

// Incremental Qwen decoder:
// - Uses Utf8IncrementalDecoder (never throws on split CJK/emoji BPE tokens).
// - Only parses <think>...</think> when enable_thinking == true.
// - Streams JSON <tool_call> incrementally with exact UTF-8 & JSON boundary tracking (never
//   corrupts numbers or splits multi-byte scalars) and supports Qwen 3.6 <function=...> XML syntax!
class QwenOutputDecoder final : public StreamingOutputDecoder {
public:
    QwenOutputDecoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                      std::vector<std::string> stop_strings, bool start_in_thinking,
                      bool parse_think_tags, bool parse_tool_calls = true)
        : tok_(std::move(tok)), eos_ids_(std::move(eos_ids)), matcher_(std::move(stop_strings)),
          parse_think_tags_(parse_think_tags), parse_tool_calls_(parse_tool_calls),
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
        if (!res.emit_text.empty()) {
            buf_.append(res.emit_text);
            pump(out, /*eof=*/false);
        }
        if (res.stopped) { pump(out, /*eof=*/true); }
        return out;
    }

    std::vector<protocol::CanonicalStreamDelta> finish() override {
        std::vector<protocol::CanonicalStreamDelta> out;
        const std::string utf8_tail = utf8_dec_.finish();
        if (!utf8_tail.empty() && !matcher_.stopped()) {
            const auto res = matcher_.feed(utf8_tail);
            if (!res.emit_text.empty()) buf_.append(res.emit_text);
        }
        const std::string rem = matcher_.flush();
        if (!rem.empty()) buf_.append(rem);
        pump(out, /*eof=*/true);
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

    void emit_content(std::string_view s, std::vector<protocol::CanonicalStreamDelta>& out) {
        if (s.empty()) return;
        content_.append(s);
        protocol::CanonicalStreamDelta d;
        d.content_delta = std::string(s);
        out.push_back(std::move(d));
    }

    void emit_reasoning(std::string_view s, std::vector<protocol::CanonicalStreamDelta>& out) {
        if (s.empty()) return;
        reasoning_.append(s);
        protocol::CanonicalStreamDelta d;
        d.reasoning_delta = std::string(s);
        out.push_back(std::move(d));
    }

    void reset_tool_stream_state() {
        tool_buf_.clear();
        tool_started_      = false;
        tool_stream_name_.clear();
        tool_stream_id_.clear();
        tool_args_offset_  = 0;
        tool_args_emitted_ = 0;
    }

    void try_stream_tool_progress(std::vector<protocol::CanonicalStreamDelta>& out) {
        if (!tool_started_) {
            const std::size_t nkey = tool_buf_.find("\"name\"");
            const std::size_t akey = tool_buf_.find("\"arguments\"");
            if (nkey == std::string::npos || akey == std::string::npos || akey <= nkey) return;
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
            // Only incrementally stream object/array raw JSON arguments (string-encoded JSON args
            // are unescaped on commit so we don't emit escaped quotes prematurely).
            if (tool_buf_[astart] != '{' && tool_buf_[astart] != '[') return;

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

        // BUG-02 / A01: Stream strictly within the tracked JSON arguments span AND strictly on
        // complete UTF-8 scalar boundaries (zero arbitrary 4-byte holdback, zero UTF-8 splitting!).
        if (tool_started_) {
            const std::size_t val_end = safe_json_args_stream_end(tool_buf_, tool_args_offset_);
            const std::size_t from    = tool_args_offset_ + tool_args_emitted_;
            if (val_end > from) {
                const std::string_view avail(tool_buf_.data() + from, val_end - from);
                const std::size_t safe_len = utf8_safe_prefix_len(avail, avail.size());
                if (safe_len > 0) {
                    std::string chunk(avail.substr(0, safe_len));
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
    }

    void commit_tool_call(std::string_view raw_body,
                          std::vector<protocol::CanonicalStreamDelta>& out) {
        const std::string_view trimmed = trim_ws(raw_body);
        if (trimmed.empty()) {
            reset_tool_stream_state();
            return;
        }

        // 1. Qwen 3.6 XML syntax: <function=name><parameter=k>v</parameter></function>
        std::string xml_name;
        std::string xml_args;
        if (try_parse_qwen_xml_tool_call(trimmed, xml_name, xml_args)) {
            const std::uint32_t idx = static_cast<std::uint32_t>(tool_calls_.size());
            const std::string id    = "call_" + std::to_string(idx);
            tool_calls_.push_back(protocol::ToolCallRecord{id, xml_name, xml_args});
            protocol::CanonicalStreamDelta d1;
            d1.tool_delta = protocol::ToolCallDelta{idx, id, xml_name, "", true, false};
            out.push_back(std::move(d1));
            protocol::CanonicalStreamDelta d2;
            d2.tool_delta = protocol::ToolCallDelta{idx, id, xml_name, std::move(xml_args), false, true};
            out.push_back(std::move(d2));
            reset_tool_stream_state();
            return;
        }

        // 2. Classic JSON tool call: {"name":"...","arguments":{...}}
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

            std::string canonical_args = "{}";
            const auto args_val        = root.find("arguments");
            if (args_val.valid()) {
                canonical_args =
                    args_val.is_string() ? std::string(args_val.as_string()) : args_val.dump();
            }

            const std::uint32_t idx =
                tool_started_ ? tool_stream_idx_ : static_cast<std::uint32_t>(tool_calls_.size());
            const std::string id = tool_started_ ? tool_stream_id_ : ("call_" + std::to_string(idx));

            if (tool_started_) {
                // BUG-02 / A01: Flush the remaining bytes from the EXACT SAME raw arguments slice
                // in tool_buf_ so streamed deltas ALWAYS concatenate cleanly with zero corruption!
                const std::size_t raw_end = find_json_value_end(tool_buf_, tool_args_offset_);
                std::string raw_full_args =
                    (raw_end != std::string::npos && raw_end > tool_args_offset_)
                        ? tool_buf_.substr(tool_args_offset_, raw_end - tool_args_offset_)
                        : canonical_args;
                std::string rem;
                if (tool_args_emitted_ < raw_full_args.size()) {
                    rem = raw_full_args.substr(tool_args_emitted_);
                }
                tool_calls_.push_back(
                    protocol::ToolCallRecord{id, std::string(*name), std::move(raw_full_args)});
                protocol::CanonicalStreamDelta d;
                d.tool_delta = protocol::ToolCallDelta{idx,
                                                       id,
                                                       std::string(*name),
                                                       std::move(rem),
                                                       /*is_start=*/false,
                                                       /*is_end=*/true};
                out.push_back(std::move(d));
            } else {
                tool_calls_.push_back(
                    protocol::ToolCallRecord{id, std::string(*name), canonical_args});
                protocol::CanonicalStreamDelta d1;
                d1.tool_delta = protocol::ToolCallDelta{idx, id, std::string(*name), "", true, false};
                out.push_back(std::move(d1));

                protocol::CanonicalStreamDelta d2;
                d2.tool_delta = protocol::ToolCallDelta{
                    idx, id, std::string(*name), std::move(canonical_args), false, true};
                out.push_back(std::move(d2));
            }
        } catch (...) {
            // Malformed tool call JSON -> safely ignored without crashing server.
        }
        reset_tool_stream_state();
    }

    void pump(std::vector<protocol::CanonicalStreamDelta>& out, bool eof) {
        while (!buf_.empty() || (eof && state_ == State::InToolCall && !tool_buf_.empty())) {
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
                const std::size_t emit = utf8_safe_prefix_len(buf_, buf_.size() - hold);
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
                const std::size_t think_pos =
                    parse_think_tags_ ? buf_.find(kThinkOpen) : std::string::npos;
                const std::size_t tool_pos =
                    parse_tool_calls_ ? buf_.find(kToolCallOpen) : std::string::npos;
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
                                   parse_tool_calls_ ? partial_suffix_match(buf_, kToolCallOpen)
                                                     : 0U);
                const std::size_t emit = utf8_safe_prefix_len(buf_, buf_.size() - hold);
                if (emit > 0) {
                    emit_content(buf_.substr(0, emit), out);
                    buf_.erase(0, emit);
                }
                break;
            }

            // State::InToolCall 鈥?string-aware close scan so "</tool_call>" inside JSON string
            // values does NOT prematurely terminate the tool call!
            const std::size_t prev_len = tool_buf_.size();
            if (!buf_.empty()) {
                if (tool_buf_.size() + buf_.size() > kMaxToolBufBytes) {
                    reset_tool_stream_state();
                    buf_.clear();
                    state_ = State::Content;
                    continue;
                }
                tool_buf_.append(buf_);
                buf_.clear();
            }

            const std::size_t search_from =
                prev_len >= kToolCallClose.size() ? (prev_len - kToolCallClose.size()) : 0U;
            const std::size_t close_pos = find_tool_close_aware(tool_buf_, search_from);
            if (close_pos != std::string::npos) {
                const std::string trailing =
                    tool_buf_.substr(close_pos + kToolCallClose.size());
                tool_buf_.resize(close_pos);
                commit_tool_call(tool_buf_, out);
                buf_   = trailing;
                state_ = State::Content;
                continue;
            }

            if (eof) {
                if (!tool_buf_.empty()) commit_tool_call(tool_buf_, out);
                state_ = State::Content;
                break;
            }

            try_stream_tool_progress(out);
            break;
        }
    }

    std::shared_ptr<const text::Tokenizer> tok_;
    std::vector<TokenId> eos_ids_;
    text::Utf8IncrementalDecoder utf8_dec_;
    StopStringMatcher matcher_;
    bool parse_think_tags_      = true;
    bool parse_tool_calls_      = true;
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
                "qwen") {}

    std::string_view family_name() const noexcept override { return "qwen"; }
    std::string_view model_id() const noexcept override { return cfg_.model_id; }

    PreparedPrompt prepare_prompt(const protocol::CanonicalRequest& request) const override {
        PreparedPrompt pp;
        pp.namespace_id    = cfg_.cache_namespace_id;
        pp.constraint      = request.constraint;
        const bool start_thinking = request.enable_thinking.value_or(false);
        if (start_thinking) pp.reasoning_close = "</think>";

        std::vector<std::string> markers;
        std::vector<text::ByteSpan> literal_spans;

        if (!request.raw_prompt.empty() || !request.raw_prompt_tokens.empty()) {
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

            // A04: Enforce CanonicalRequest::tool_choice!
            const bool tools_disabled = (request.tool_choice == "none");
            const bool specific_tool =
                !request.tool_choice.empty() && request.tool_choice != "auto" &&
                request.tool_choice != "none" && request.tool_choice != "required";

            if (!tools_disabled) {
                for (const auto& t : request.tools) {
                    if (specific_tool && t.name != request.tool_choice) continue;
                    auto to = ctx.obj();
                    ctx.obj_put(to, "type", ctx.str("function"));
                    ctx.obj_put(to, "name", ctx.str(t.name));
                    ctx.obj_put(to, "description", ctx.str(t.description));

                    // A03: Parse tool parameters into real JSON object (compatible with qwen3_6.jinja!)
                    json::MutVal params_val;
                    bool parsed_params = false;
                    if (!t.parameters_json.empty()) {
                        try {
                            const auto pdoc = json::Doc::parse(t.parameters_json);
                            if (pdoc.root().valid()) {
                                params_val    = ctx.copy(pdoc.root());
                                parsed_params = true;
                            }
                        } catch (...) {}
                    }
                    if (!parsed_params) params_val = ctx.str(t.parameters_json);

                    auto fn = ctx.obj();
                    ctx.obj_put(fn, "name", ctx.str(t.name));
                    ctx.obj_put(fn, "description", ctx.str(t.description));
                    ctx.obj_put(fn, "parameters", ctx.copy(params_val));
                    ctx.obj_put(to, "function", fn);
                    ctx.obj_put(to, "parameters", params_val);
                    ctx.arr_push(tools, to);
                }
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
                        bool parsed_args = false;
                        if (!tc.arguments_json.empty()) {
                            try {
                                const auto adoc = json::Doc::parse(tc.arguments_json);
                                if (adoc.root().valid()) {
                                    ctx.obj_put(fn, "arguments", ctx.copy(adoc.root()));
                                    parsed_args = true;
                                }
                            } catch (...) {}
                        }
                        if (!parsed_args) ctx.obj_put(fn, "arguments", ctx.str(tc.arguments_json));
                        ctx.obj_put(tco, "function", fn);
                        ctx.arr_push(tcs, tco);
                    }
                    ctx.obj_put(mo, "tool_calls", tcs);
                }
                ctx.arr_push(msgs, mo);
            }
            ctx.obj_put(root, "messages", msgs);
            ctx.obj_put(root, "tools", tools);
            ctx.obj_put(root, "add_generation_prompt", ctx.boolean(true));
            ctx.obj_put(root, "enable_thinking", ctx.boolean(start_thinking));
            ctx.set_root(root);

            const auto rendered = tmpl_.render(ctx.root());
            pp.rendered_prompt  = rendered.text;
            literal_spans       = rendered.literal_spans;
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
                const auto bres = cfg_.tokenizer->encode_with_boundaries(
                    pp.rendered_prompt, byte_offsets, {}, literal_spans);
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
                const auto bres = cfg_.tokenizer->encode_with_boundaries(
                    pp.rendered_prompt, {}, {}, literal_spans);
                pp.token_ids = bres.input_ids;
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
        const bool allow_tools = (request.tool_choice != "none");
        return std::make_unique<QwenOutputDecoder>(cfg_.tokenizer, cfg_.eos_token_ids,
                                                   std::move(stops),
                                                   request.enable_thinking.value_or(false),
                                                   request.enable_thinking.value_or(true),
                                                   allow_tools);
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
