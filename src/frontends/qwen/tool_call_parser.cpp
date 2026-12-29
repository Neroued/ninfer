#include "qwen/internal.h"

#include "ninfer/json/json.h"
#include "ninfer/error.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::frontend::qwen_detail {
namespace {

using Contract            = ToolCallOutputContract;
using SchemaType          = text::SchemaType;

bool is_eos(TokenId id, std::span<const TokenId> eos_ids) noexcept {
    return std::ranges::find(eos_ids, id) != eos_ids.end();
}

bool should_skip_special_token(const text::Tokenizer& tok, TokenId id) noexcept {
    const auto decoded = tok.decoded_token(id);
    if (!decoded.special) return false;
    return decoded.bytes != "<think>" && decoded.bytes != "</think>" &&
           decoded.bytes != "<tool_call>" && decoded.bytes != "</tool_call>";
}

bool is_format_whitespace(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

void skip_format_whitespace(std::string_view input, std::size_t& pos) noexcept {
    while (pos < input.size() && is_format_whitespace(input[pos])) ++pos;
}

std::string_view trim_format_whitespace(std::string_view input) noexcept {
    std::size_t b = 0;
    std::size_t e = input.size();
    while (b < e && is_format_whitespace(input[b])) ++b;
    while (e > b && is_format_whitespace(input[e - 1])) --e;
    return input.substr(b, e - b);
}

std::string_view rtrim_format_whitespace(std::string_view input) noexcept {
    std::size_t e = input.size();
    while (e > 0 && is_format_whitespace(input[e - 1])) --e;
    return input.substr(0, e);
}

bool starts_with_at(std::string_view input, std::size_t pos, std::string_view prefix) noexcept {
    return pos <= input.size() && input.substr(pos).starts_with(prefix);
}

std::size_t suffix_prefix(std::string_view value, std::string_view marker) noexcept {
    if (marker.size() <= 1 || value.empty()) return 0;
    for (std::size_t n = std::min(value.size(), marker.size() - 1); n != 0; --n) {
        if (value.substr(value.size() - n) == marker.substr(0, n)) return n;
    }
    return 0;
}

bool null_literal_prefix(std::string_view bytes) noexcept {
    constexpr std::string_view literal = "null";
    if (bytes.size() > literal.size()) return false;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (bytes[i] != literal[i] && bytes[i] != literal[i] - ('a' - 'A')) return false;
    }
    return true;
}

std::size_t codepoint_bytes(std::string_view input) noexcept {
    if (input.empty()) return 0;
    const auto lead         = static_cast<unsigned char>(input.front());
    const std::size_t count = lead < 0x80U ? 1U : lead < 0xe0U ? 2U : lead < 0xf0U ? 3U : 4U;
    return input.size() >= count ? count : 0U;
}

std::string escape_json_string_content(std::string_view bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() + 8);
    for (unsigned char c : bytes) {
        switch (c) {
        case '"': out.append("\\\""); break;
        case '\\': out.append("\\\\"); break;
        case '\b': out.append("\\b"); break;
        case '\f': out.append("\\f"); break;
        case '\n': out.append("\\n"); break;
        case '\r': out.append("\\r"); break;
        case '\t': out.append("\\t"); break;
        default:
            if (c < 0x20U) {
                out.append("\\u00");
                out.push_back(kHex[(c >> 4U) & 0x0fU]);
                out.push_back(kHex[c & 0x0fU]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    return out;
}

std::string encode_json_string(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');
    out.append(escape_json_string_content(value));
    out.push_back('"');
    return out;
}

bool is_ascii_digit(char c) noexcept { return c >= '0' && c <= '9'; }

bool json_number_is_integer(std::string_view number) noexcept {
    if (number.empty()) return false;
    std::size_t i = (number[0] == '-') ? 1U : 0U;
    const std::size_t int_begin = i;
    while (i < number.size() && is_ascii_digit(number[i])) ++i;
    const std::size_t int_end = i;
    if (int_end == int_begin) return false;
    std::size_t frac_begin = i;
    std::size_t frac_end   = i;
    if (i < number.size() && number[i] == '.') {
        ++i;
        frac_begin = i;
        while (i < number.size() && is_ascii_digit(number[i])) ++i;
        frac_end = i;
        if (frac_end == frac_begin) return false;
    }
    bool exp_neg          = false;
    std::uint64_t exp_val = 0;
    if (i < number.size() && (number[i] == 'e' || number[i] == 'E')) {
        ++i;
        if (i < number.size() && (number[i] == '+' || number[i] == '-')) {
            exp_neg = (number[i] == '-');
            ++i;
        }
        const std::size_t exp_begin = i;
        while (i < number.size() && is_ascii_digit(number[i])) {
            if (exp_val < 1000000ULL) {
                exp_val = exp_val * 10ULL + static_cast<std::uint64_t>(number[i] - '0');
            }
            ++i;
        }
        if (i == exp_begin) return false;
    }
    if (i != number.size()) return false;
    bool coeff_zero      = true;
    std::size_t trailing = 0;
    auto observe         = [&](char ch) {
        if (ch == '0') {
            if (!coeff_zero) ++trailing;
        } else {
            coeff_zero = false;
            trailing   = 0;
        }
    };
    for (std::size_t k = int_begin; k < int_end; ++k) observe(number[k]);
    for (std::size_t k = frac_begin; k < frac_end; ++k) observe(number[k]);
    if (coeff_zero) return true;
    const std::size_t frac_digits = frac_end - frac_begin;
    if (!exp_neg) {
        if (exp_val >= frac_digits) return true;
        return (frac_digits - exp_val) <= trailing;
    }
    if (exp_val > trailing) return false;
    return frac_digits <= (trailing - exp_val);
}

enum class JsonValueKind : std::uint8_t {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Object,
    Array,
};

bool classify_json_value(std::string_view raw, JsonValueKind& kind) {
    const std::string_view value = trim_format_whitespace(raw);
    if (value.empty()) return false;
    try {
        const json::Doc doc = json::Doc::parse(value);
        const json::Val v   = doc.root();
        if (!v.valid()) return false;
        if (v.is_null()) {
            kind = JsonValueKind::Null;
            return true;
        }
        if (v.is_bool()) {
            kind = JsonValueKind::Boolean;
            return true;
        }
        if (v.is_string()) {
            kind = JsonValueKind::String;
            return true;
        }
        if (v.is_object()) {
            kind = JsonValueKind::Object;
            return true;
        }
        if (v.is_array()) {
            kind = JsonValueKind::Array;
            return true;
        }
        if (v.is_int() || v.is_uint() || v.is_real()) {
            kind = json_number_is_integer(value) ? JsonValueKind::Integer : JsonValueKind::Number;
            return true;
        }
        return false;
    } catch (...) {
        return false;
    }
}

bool admits_type(text::SchemaTypes types, SchemaType t) noexcept {
    return (types.bits & static_cast<std::uint8_t>(t)) != 0;
}

bool admits_value(text::SchemaTypes types, JsonValueKind kind) noexcept {
    switch (kind) {
    case JsonValueKind::Null: return admits_type(types, SchemaType::Null);
    case JsonValueKind::Boolean: return admits_type(types, SchemaType::Boolean);
    case JsonValueKind::Integer:
        return admits_type(types, SchemaType::Integer) || admits_type(types, SchemaType::Number);
    case JsonValueKind::Number: return admits_type(types, SchemaType::Number);
    case JsonValueKind::String: return admits_type(types, SchemaType::String);
    case JsonValueKind::Object: return admits_type(types, SchemaType::Object);
    case JsonValueKind::Array: return admits_type(types, SchemaType::Array);
    }
    return false;
}

const Contract::Tool* find_tool(const Contract& contract, std::string_view name) noexcept {
    for (const auto& t : contract.tools) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const Contract::Parameter* find_parameter(const Contract::Tool& tool,
                                          std::string_view name) noexcept {
    for (const auto& p : tool.parameters) {
        if (p.name == name) return &p;
    }
    return nullptr;
}

class QwenOutputDecoder final : public StreamingOutputDecoder {
public:
    QwenOutputDecoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                      std::vector<std::string> model_stops, std::vector<std::string> user_stops,
                      bool starts_in_reasoning, std::string_view reasoning_close,
                      std::shared_ptr<const Contract> tool_contract, QwenChatProtocol protocol,
                      std::string continuation, bool combined)
        : tok_(std::move(tok)), eos_ids_(std::move(eos_ids)), model_stops_(std::move(model_stops)),
          user_stops_(std::move(user_stops)), protocol_(protocol),
          in_reasoning_(starts_in_reasoning), reasoning_close_(reasoning_close),
          contract_(std::move(tool_contract)),
          constrained_(combined || (contract_ && contract_->constrained)),
          state_(combined ? State::Branch : State::Text) {
        if (!in_reasoning_ && !continuation.empty() && has_active_tools()) {
            suppress_prefix_bytes_ = continuation.size();
            process_body(continuation);
            if (state_ == State::Failed || !completed_calls_.empty()) {
                throw RequestError(RequestErrorKind::InvalidToolConstraint,
                                   "tool continuation contains a malformed or completed call");
            }
            // Tool start and argument fragments seed the new stream. emit_content already
            // suppresses text from the prompt, including a withheld partial marker.
        }
    }

    std::vector<protocol::CanonicalStreamDelta>
    feed_tokens(std::span<const TokenId> tokens) override {
        if (stopped_by_stop_string() || tokens.empty()) return {};
        if (!in_reasoning_) {
            std::string piece;
            if (tok_) {
                for (TokenId id : tokens) {
                    if (is_eos(id, eos_ids_)) break;
                    if (should_skip_special_token(*tok_, id)) continue;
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
        std::vector<protocol::CanonicalStreamDelta> all_deltas;
        for (TokenId id : tokens) {
            if (stopped_by_stop_string() || is_eos(id, eos_ids_)) break;
            const bool was_reasoning       = in_reasoning_;
            const std::size_t prev_r_bytes = reasoning_.size();
            std::string tok_piece;
            if (tok_) {
                if (should_skip_special_token(*tok_, id)) continue;
                tok_piece = utf8_dec_.feed_token(*tok_, id, /*skip_special_tokens=*/false);
            } else if (id >= 0 && id <= 255) {
                const char ch = static_cast<char>(id);
                tok_piece     = utf8_dec_.feed_bytes(std::string_view(&ch, 1));
            }
            auto deltas = feed_text(tok_piece);
            if (was_reasoning) {
                if (in_reasoning_) {
                    if (reasoning_.size() > prev_r_bytes) {
                        reasoning_tokens_ += 1U + pending_think_tokens_;
                        pending_think_tokens_ = 0U;
                    } else {
                        ++pending_think_tokens_;
                    }
                } else {
                    if (reasoning_.size() > prev_r_bytes) {
                        reasoning_tokens_ += pending_think_tokens_ > 0U ? pending_think_tokens_ : 1U;
                    }
                    pending_think_tokens_ = 0U;
                }
            }
            for (auto& d : deltas) { all_deltas.push_back(std::move(d)); }
        }
        return all_deltas;
    }

    std::vector<protocol::CanonicalStreamDelta> feed_text(std::string_view text) override {
        if (stopped_by_stop_string() || text.empty()) return {};
        auto res = model_stops_.feed(text);
        if (!res.emit_text.empty()) { process_clean_text(res.emit_text); }
        return drain_deltas();
    }

    std::vector<protocol::CanonicalStreamDelta> finish() override {
        const std::string tail_utf8 = utf8_dec_.finish();
        if (!tail_utf8.empty() && !stopped_by_stop_string()) {
            auto res = model_stops_.feed(tail_utf8);
            if (!res.emit_text.empty()) process_clean_text(res.emit_text);
        }
        const std::string tail_stop = model_stops_.flush();
        if (!tail_stop.empty()) { process_clean_text(tail_stop); }

        if (in_reasoning_) {
            if (!think_pending_.empty()) {
                emit_reasoning(std::exchange(think_pending_, {}));
            }
            reasoning_tokens_ += pending_think_tokens_;
            pending_think_tokens_ = 0U;
            return drain_deltas();
        }

        process_body(user_stops_.flush());
        if (!has_active_tools()) return drain_deltas();

        // The scanner has consumed all unambiguous bytes. Never reinterpret a withheld
        // structural suffix as parameter data just because the stream ended.

        switch (state_) {
        case State::Branch:
        case State::Plain:
        case State::Text:
            flush_pending_as_content();
            break;
        case State::Header:
            if (!constrained_ && completed_calls_.empty() && !active_call_.has_value()) {
                emit_content(std::exchange(preamble_, {}));
                flush_pending_as_content();
            } else {
                status_ = ToolOutputStatus::Incomplete;
            }
            break;
        case State::Parameters:
        case State::ValueStart:
        case State::Value:
        case State::ToolClose:
            status_ = ToolOutputStatus::Incomplete;
            break;
        case State::Between:
            if (!trim_format_whitespace(pending_).empty()) status_ = ToolOutputStatus::Incomplete;
            break;
        case State::Failed:
            break;
        }
        return drain_deltas();
    }

    std::vector<protocol::CanonicalStreamDelta> finish_for_response(bool interrupted) override {
        auto deltas = finish();
        if (status_ == ToolOutputStatus::Incomplete) {
            if (interrupted || user_stops_.stopped()) {
                if (active_call_) save_call(true);
            } else {
                status_ = ToolOutputStatus::Malformed;
            }
        }
        return deltas;
    }

    ToolOutputStatus tool_output_status() const noexcept override { return status_; }

    std::size_t schema_mismatch_arguments() const noexcept override { return mismatches_; }

    bool stopped_by_stop_string() const noexcept override {
        return user_stops_.stopped() || model_stops_.stopped();
    }
    std::string_view matched_stop_string() const noexcept override {
        return user_stops_.matched_stop();
    }
    const std::string& accumulated_content() const noexcept override { return content_; }
    const std::string& accumulated_reasoning() const noexcept override { return reasoning_; }
    std::uint32_t reasoning_tokens() const noexcept override { return reasoning_tokens_; }
    const std::vector<protocol::ToolCallRecord>& completed_tool_calls() const noexcept override {
        return completed_calls_;
    }

private:
    enum class State : std::uint8_t {
        Branch,
        Text,
        Header,
        Parameters,
        ValueStart,
        Value,
        ToolClose,
        Between,
        Plain,
        Failed,
    };

    struct ActiveCall {
        std::uint32_t index = 0;
        std::string id;
        std::string name;
        std::string arguments_json;
    };

    [[nodiscard]] bool has_active_tools() const noexcept {
        return contract_ != nullptr && !contract_->tools.empty();
    }

    void emit_reasoning(std::string text) {
        if (text.empty()) return;
        reasoning_.append(text);
        if (!pending_deltas_.empty() && !pending_deltas_.back().tool_delta.has_value() &&
            pending_deltas_.back().content_delta.empty()) {
            pending_deltas_.back().reasoning_delta.append(text);
            return;
        }
        protocol::CanonicalStreamDelta d;
        d.reasoning_delta = std::move(text);
        pending_deltas_.push_back(std::move(d));
    }

    void emit_content(std::string text) {
        if (suppress_prefix_bytes_ > 0) {
            const std::size_t n = std::min(suppress_prefix_bytes_, text.size());
            text.erase(0, n);
            suppress_prefix_bytes_ -= n;
        }
        if (text.empty()) return;
        content_.append(text);
        if (!pending_deltas_.empty() && !pending_deltas_.back().tool_delta.has_value() &&
            pending_deltas_.back().reasoning_delta.empty()) {
            pending_deltas_.back().content_delta.append(text);
            return;
        }
        protocol::CanonicalStreamDelta d;
        d.content_delta = std::move(text);
        pending_deltas_.push_back(std::move(d));
    }

    void emit_tool_start(const ActiveCall& call) {
        protocol::CanonicalStreamDelta d;
        protocol::ToolCallDelta td;
        td.index    = call.index;
        td.id       = call.id;
        td.name     = call.name;
        td.wire_namespace = tool_->wire_namespace;
        td.wire_name      = tool_->wire_name;
        td.is_start = true;
        d.tool_delta = std::move(td);
        pending_deltas_.push_back(std::move(d));
    }

    void emit_tool_args(std::string fragment, bool is_end = false) {
        if (!active_call_.has_value()) return;
        active_call_->arguments_json.append(fragment);
        if (fragment.empty() && !is_end) return;
        if (!is_end && !pending_deltas_.empty() && pending_deltas_.back().tool_delta.has_value()) {
            auto& prev = *pending_deltas_.back().tool_delta;
            if (!prev.is_start && !prev.is_end && prev.index == active_call_->index) {
                prev.arguments_delta.append(fragment);
                return;
            }
        }
        protocol::CanonicalStreamDelta d;
        protocol::ToolCallDelta td;
        td.index           = active_call_->index;
        td.id              = active_call_->id;
        td.name            = active_call_->name;
        td.arguments_delta = std::move(fragment);
        td.is_end          = is_end;
        d.tool_delta       = std::move(td);
        pending_deltas_.push_back(std::move(d));
    }

    void save_call(bool incomplete) {
        if (!incomplete) emit_tool_args("}", /*is_end=*/true);
        completed_calls_.push_back(
            protocol::ToolCallRecord{std::move(active_call_->id), std::move(active_call_->name),
                                     std::move(active_call_->arguments_json), tool_->wire_namespace,
                                     tool_->wire_name, incomplete});
        active_call_.reset();
    }

    void abort_active_call() { active_call_.reset(); }

    std::vector<protocol::CanonicalStreamDelta> drain_deltas() {
        return std::exchange(pending_deltas_, {});
    }

    void consume(std::size_t n) noexcept { cursor_ += n; }

    void compact_pending() {
        if (cursor_ > 0) {
            pending_.erase(0, cursor_);
            cursor_ = 0;
        }
    }

    void flush_pending_as_content() {
        if (cursor_ < pending_.size()) {
            emit_content(std::string(std::string_view(pending_).substr(cursor_)));
        }
        pending_.clear();
        cursor_ = 0;
    }

    void process_clean_text(std::string_view text) {
        if (text.empty()) return;
        if (in_reasoning_) {
            // Strictly stay inside reasoning until explicit </think>; never implicitly close on
            // <tool_call> because thinking text may legitimately discuss tool-call examples.
            think_pending_.append(text);
            const std::size_t pos = think_pending_.find(reasoning_close_);
            if (pos != std::string::npos) {
                if (pos > 0) emit_reasoning(think_pending_.substr(0, pos));
                std::string rest = think_pending_.substr(pos + reasoning_close_.size());
                think_pending_.clear();
                in_reasoning_              = false;
                strip_post_think_newlines_ =
                    protocol_ == QwenChatProtocol::Qwen3 && reasoning_close_ == kThinkClose ? 2
                                                                                             : 0;
                if (!rest.empty()) process_post_reasoning(rest);
            } else {
                const std::size_t hold = suffix_prefix(think_pending_, reasoning_close_);
                const std::size_t safe = think_pending_.size() - hold;
                if (safe > 0) {
                    emit_reasoning(think_pending_.substr(0, safe));
                    think_pending_.erase(0, safe);
                }
            }
            return;
        }
        process_post_reasoning(text);
    }

    void process_post_reasoning(std::string_view text) {
        std::size_t off = 0;
        while (strip_post_think_newlines_ > 0 && off < text.size()) {
            if (text[off] == '\r') {
                ++off;
                continue;
            }
            if (text[off] == '\n') {
                ++off;
                --strip_post_think_newlines_;
                continue;
            }
            strip_post_think_newlines_ = 0;
            break;
        }
        text.remove_prefix(off);
        if (user_stops_.empty())
            process_body(text);
        else
            process_body(user_stops_.feed(text).emit_text);
    }

    void process_body(std::string_view text) {
        if (text.empty()) return;
        if (!has_active_tools()) {
            emit_content(std::string(text));
            return;
        }

        if (state_ == State::Failed) return;
        pending_.append(text);
        while (step_tool_parser()) {}
        compact_pending();
    }

    bool fail_tool_call() {
        abort_active_call();
        status_ = ToolOutputStatus::Malformed;
        state_ = State::Failed;
        pending_.clear();
        cursor_ = 0;
        return false;
    }

    bool fallback_header() {
        if (constrained_ || !completed_calls_.empty() || active_call_.has_value()) {
            return fail_tool_call();
        }
        emit_content(std::exchange(preamble_, {}));
        emit_content(std::string(kToolOpen));
        consume(kToolOpen.size());
        state_ = State::Text;
        return true;
    }

    void begin_value(Codec selected) {
        codec_ = selected;
        if (codec_ == Codec::BufferedNormalize) return;
        std::string prefix = (members_++ > 0 ? "," : "") + encode_json_string(parameter_name_) + ":";
        // Defer the opening quote only while a declared nullable string could be bare null.
        null_pending_ =
            codec_ == Codec::RawString && admits_type(parameter_->types, SchemaType::Null);
        if (codec_ == Codec::RawString && !null_pending_) prefix.push_back('"');
        emit_tool_args(std::move(prefix));
        value_offset_ = active_call_->arguments_json.size();
    }

    void emit_raw_string_bytes(std::string_view bytes) {
        if (constrained_ && !null_pending_) {
            emit_tool_args(escape_json_string_content(bytes));
            return;
        }
        value_tail_.append(bytes);
        // Free mode owns the framing LF/CRLF. Constrained mode includes LF in the delimiter.
        std::size_t hold = 0;
        if (!constrained_) {
            if (value_tail_.ends_with("\r\n"))
                hold = 2;
            else if (value_tail_.ends_with('\n') || value_tail_.ends_with('\r'))
                hold = 1;
        }
        const std::size_t ready = value_tail_.size() - hold;
        if (null_pending_) {
            if (null_literal_prefix(std::string_view(value_tail_).substr(0, ready))) return;
            null_pending_ = false;
            emit_tool_args("\"");
        }
        if (ready > 0) {
            emit_tool_args(escape_json_string_content(std::string_view(value_tail_).substr(0, ready)));
            value_tail_.erase(0, ready);
        }
    }

    void feed_value_bytes(std::string_view bytes) {
        if (codec_ == Codec::BufferedNormalize) {
            buffered_value_.append(bytes);
            // Track whether we are inside a JSON string literal to avoid stopping early on a
            // closing tag embedded inside a JSON string.
            for (char c : bytes) {
                if (!value_seen_) {
                    if (is_format_whitespace(c)) continue;
                    value_seen_    = true;
                    buffered_json_ = (c == '"' || c == '{' || c == '[');
                }
                if (!buffered_json_) continue;
                if (c == '\n' || c == '\r') {
                    quoted_  = false;
                    escaped_ = false;
                } else if (quoted_) {
                    if (escaped_) {
                        escaped_ = false;
                    } else if (c == '\\') {
                        escaped_ = true;
                    } else if (c == '"') {
                        quoted_ = false;
                    }
                } else if (c == '"') {
                    quoted_ = true;
                }
            }
            return;
        }
        if (codec_ == Codec::RawString) {
            emit_raw_string_bytes(bytes);
            return;
        }
        // Codec::JsonValue
        for (char c : bytes) {
            if (!value_seen_) {
                if (is_format_whitespace(c)) continue;
                value_seen_ = true;
            }
            if (quoted_) {
                if (escaped_) {
                    escaped_ = false;
                } else if (c == '\\') {
                    escaped_ = true;
                } else if (c == '"') {
                    quoted_ = false;
                }
            } else if (c == '"') {
                quoted_ = true;
            }
        }
        if (value_seen_) {
            // Hold back trailing formatting whitespace so trailing framing newline before
            // </parameter> is not appended inside JSON number/literal validation.
            value_tail_.append(bytes);
            std::size_t flush_end = value_tail_.size();
            while (flush_end > 0 && is_format_whitespace(value_tail_[flush_end - 1])) --flush_end;
            if (flush_end > 0) {
                emit_tool_args(value_tail_.substr(0, flush_end));
                value_tail_.erase(0, flush_end);
            }
        }
    }

    bool finish_value() {
        if (codec_ == Codec::BufferedNormalize) {
            const std::string_view trimmed = trim_format_whitespace(buffered_value_);
            std::string encoded;
            JsonValueKind kind{};
            if (classify_json_value(trimmed, kind)) {
                encoded.assign(trimmed);
            } else {
                encoded = encode_json_string(trimmed);
            }
            emit_tool_args((members_++ > 0 ? "," : "") + encode_json_string(parameter_name_) + ":" +
                           encoded);
        } else if (codec_ == Codec::RawString) {
            if (!constrained_) {
                if (value_tail_.ends_with("\r\n")) {
                    value_tail_.resize(value_tail_.size() - 2);
                } else if (value_tail_.ends_with("\n")) {
                    value_tail_.resize(value_tail_.size() - 1);
                }
            }
            if (null_pending_ && value_tail_.size() == 4 && null_literal_prefix(value_tail_)) {
                emit_tool_args("null");
            } else {
                if (null_pending_) emit_tool_args("\"");
                if (!value_tail_.empty()) emit_tool_args(escape_json_string_content(value_tail_));
                emit_tool_args("\"");
            }
            null_pending_ = false;
        } else {
            // Codec::JsonValue: strict JSON value & declared schema type check (zero fabrication).
            const std::string_view val =
                std::string_view(active_call_->arguments_json).substr(value_offset_);
            JsonValueKind kind{};
            if (!classify_json_value(val, kind)) return fail_tool_call();
            if (parameter_ && parameter_->types.bits != 0 &&
                !admits_value(parameter_->types, kind)) {
                if (tool_->strict) return fail_tool_call();
                ++mismatches_;
            }
        }
        if (!parameter_) ++mismatches_;
        buffered_value_.clear();
        value_tail_.clear();
        parameter_ = nullptr;
        parameter_name_.clear();
        state_ = State::Parameters;
        return true;
    }

    bool step_tool_parser() {
        if (cursor_ == pending_.size()) return false;
        const std::string_view input = std::string_view(pending_).substr(cursor_);

        switch (state_) {
        case State::Branch: {
            // Same first non-whitespace byte as the grammar's name constraint. Once JSON
            // wins, no bytes inside it (even a complete XML example) are tool delimiters.
            const auto first = input.find_first_not_of(" \t\r\n");
            if (first == std::string_view::npos) {
                flush_pending_as_content();
                return false;
            }
            state_ = input[first] == '<' ? State::Text : State::Plain;
            return true;
        }
        case State::Plain:
            flush_pending_as_content();
            return false;
        case State::Failed:
            return false;
        case State::Text: {
            const std::size_t marker = input.find(kToolOpen);
            if (marker != std::string::npos) {
                const auto before = input.substr(0, marker);
                const auto visible = protocol_ == QwenChatProtocol::Qwen4
                                         ? before
                                         : rtrim_format_whitespace(before);
                emit_content(std::string(visible));
                preamble_.assign(before.substr(visible.size()));
                consume(marker);
                state_ = State::Header;
                return true;
            }
            std::size_t count = input.size() - suffix_prefix(input, kToolOpen);
            if (protocol_ == QwenChatProtocol::Qwen3) {
                while (count > 0 && is_format_whitespace(input[count - 1])) --count;
            }
            std::size_t complete = 0;
            while (complete < count) {
                const std::size_t n = codepoint_bytes(input.substr(complete, count - complete));
                if (n == 0) break;
                complete += n;
            }
            if (complete == 0) return false;
            emit_content(std::string(input.substr(0, complete)));
            consume(complete);
            return true;
        }
        case State::Header: {
            std::size_t pos = kToolOpen.size();
            skip_format_whitespace(input, pos);
            if (pos < input.size() && kFunctionOpen.starts_with(input.substr(pos)) &&
                input.substr(pos).size() < kFunctionOpen.size()) {
                return false;
            }
            if (pos == input.size()) return false;
            if (!starts_with_at(input, pos, kFunctionOpen)) return fallback_header();
            pos += kFunctionOpen.size();
            const std::size_t end = input.find('>', pos);
            if (end == std::string::npos) {
                if (input.size() - pos > kMaxToolNameLen) return fallback_header();
                return false;
            }
            const std::string_view name = input.substr(pos, end - pos);
            if (!valid_function_name(name, kMaxToolNameLen)) return fallback_header();
            tool_ = find_tool(*contract_, name);
            if (!tool_) return fallback_header();
            if (!contract_->parallel && !completed_calls_.empty()) return fail_tool_call();

            active_call_ = ActiveCall{static_cast<std::uint32_t>(completed_calls_.size()),
                                      new_tool_call_id(), std::string(name), {}};
            emit_tool_start(*active_call_);
            emit_tool_args("{");
            consume(end + 1);
            preamble_.clear();
            suppress_prefix_bytes_ = 0;
            members_               = 0;
            previous_parameter_    = -1;
            seen_param_names_.clear();
            state_ = State::Parameters;
            return true;
        }
        case State::Parameters: {
            std::size_t pos = 0;
            skip_format_whitespace(input, pos);
            if (pos > 0) {
                consume(pos);
                return true;
            }
            if (input.starts_with(kFunctionClose)) {
                consume(kFunctionClose.size());
                state_ = State::ToolClose;
                return true;
            }
            if ((kFunctionClose.starts_with(input) && input.size() < kFunctionClose.size()) ||
                (kParamOpen.starts_with(input) && input.size() < kParamOpen.size())) {
                return false;
            }
            if (!input.starts_with(kParamOpen)) return fail_tool_call();
            const std::size_t end = input.find('>', kParamOpen.size());
            if (end == std::string::npos) return false;
            parameter_name_.assign(input.substr(kParamOpen.size(), end - kParamOpen.size()));
            if (!valid_parameter_name(parameter_name_)) return fail_tool_call();
            if (!seen_param_names_.insert(parameter_name_).second) return fail_tool_call();
            parameter_ = find_parameter(*tool_, parameter_name_);
            if (tool_->strict) {
                if (!parameter_) return fail_tool_call();
                const auto ordinal = static_cast<std::ptrdiff_t>(parameter_ - tool_->parameters.data());
                if (ordinal <= previous_parameter_) return fail_tool_call();
                previous_parameter_ = ordinal;
            }
            consume(end + 1);
            state_ = State::ValueStart;
            return true;
        }
        case State::ValueStart: {
            if (input == "\r") return false;
            const std::size_t frame =
                input.starts_with("\r\n") ? 2U : (input.starts_with('\n') ? 1U : 0U);
            if (constrained_ && frame != 1U) return fail_tool_call();
            consume(frame);
            buffered_value_.clear();
            value_tail_.clear();
            quoted_        = false;
            escaped_       = false;
            value_seen_    = false;
            buffered_json_ = false;
            nested_        = 0;
            state_         = State::Value;
            begin_value(parameter_ ? encoding(*parameter_) : Codec::BufferedNormalize);
            return true;
        }
        case State::Value: {
            const std::string_view delimiter = constrained_ ? kParameterEnd : kParamClose;
            if (!(quoted_ && (codec_ == Codec::JsonValue || (buffered_json_ && !constrained_)))) {
                if (input.size() < delimiter.size() && delimiter.starts_with(input)) {
                    return false;
                }
                if (input.starts_with(delimiter)) {
                    if (!constrained_ && nested_ > 0) {
                        --nested_;
                        feed_value_bytes(delimiter);
                        consume(delimiter.size());
                        return true;
                    }
                    if (!constrained_) {
                        // A quoted pair of closing tags in prose is still data. Only commit
                        // a function boundary when the entire structural suffix is present.
                        std::size_t after = delimiter.size();
                        skip_format_whitespace(input, after);
                        auto tail     = input.substr(after);
                        bool boundary = tail.starts_with(kParamOpen);
                        if (tail.starts_with(kFunctionClose)) {
                            after += kFunctionClose.size();
                            skip_format_whitespace(input, after);
                            tail = input.substr(after);
                            if (tail.size() < kToolClose.size() && kToolClose.starts_with(tail))
                                return false;
                            boundary = tail.starts_with(kToolClose);
                        } else if (!boundary && (kParamOpen.starts_with(tail) ||
                                                 kFunctionClose.starts_with(tail))) {
                            return false;
                        }
                        if (!boundary) {
                            feed_value_bytes(delimiter);
                            consume(delimiter.size());
                            return true;
                        }
                    }
                    consume(delimiter.size());
                    return finish_value();
                }
                if (!constrained_ && codec_ != Codec::JsonValue) {
                    if (kParamOpen.starts_with(input) && input.size() < kParamOpen.size()) {
                        return false;
                    }
                    if (input.starts_with(kParamOpen)) {
                        const std::size_t end = input.find('>', kParamOpen.size());
                        if (end == std::string::npos) return false;
                        if (end > kParamOpen.size()) ++nested_;
                        feed_value_bytes(input.substr(0, end + 1));
                        consume(end + 1);
                        return true;
                    }
                }
            }
            const std::size_t count = codepoint_bytes(input);
            if (count == 0) return false;
            feed_value_bytes(input.substr(0, count));
            consume(count);
            return true;
        }
        case State::ToolClose:
        case State::Between: {
            std::size_t pos = 0;
            skip_format_whitespace(input, pos);
            if (pos > 0) {
                consume(pos);
                return true;
            }
            const std::string_view marker = (state_ == State::ToolClose) ? kToolClose : kToolOpen;
            if (marker.starts_with(input) && input.size() < marker.size()) return false;
            if (!input.starts_with(marker)) return fail_tool_call();
            if (state_ == State::ToolClose) {
                consume(marker.size());
                save_call(false);
                state_ = State::Between;
            } else {
                state_ = State::Header;
            }
            return true;
        }
        }
        return false;
    }

    static constexpr std::size_t kMaxToolNameLen = 128;

    std::shared_ptr<const text::Tokenizer> tok_;
    std::vector<TokenId> eos_ids_;
    text::Utf8IncrementalDecoder utf8_dec_;
    StopStringMatcher model_stops_;
    StopStringMatcher user_stops_;

    QwenChatProtocol protocol_;
    bool in_reasoning_                 = false;
    std::uint32_t reasoning_tokens_    = 0;
    std::uint32_t pending_think_tokens_ = 0;
    int strip_post_think_newlines_     = 0;
    std::string reasoning_close_;
    std::string think_pending_;

    std::shared_ptr<const Contract> contract_;
    bool constrained_;
    ToolOutputStatus status_           = ToolOutputStatus::Ok;
    std::size_t suppress_prefix_bytes_ = 0;

    State state_ = State::Text;
    std::string pending_;
    std::size_t cursor_ = 0;
    std::string preamble_;

    const Contract::Tool* tool_           = nullptr;
    const Contract::Parameter* parameter_ = nullptr;
    std::string parameter_name_;
    Codec codec_                    = Codec::BufferedNormalize;
    std::size_t members_            = 0;
    std::size_t value_offset_       = 0;
    std::ptrdiff_t previous_parameter_ = -1;
    std::unordered_set<std::string> seen_param_names_;
    std::string buffered_value_;
    std::string value_tail_;
    bool quoted_        = false;
    bool escaped_       = false;
    bool value_seen_    = false;
    bool buffered_json_ = false;
    bool null_pending_      = false;
    std::size_t mismatches_ = 0;
    std::size_t nested_ = 0;

    std::optional<ActiveCall> active_call_;
    std::vector<protocol::ToolCallRecord> completed_calls_;
    std::string content_;
    std::string reasoning_;
    std::vector<protocol::CanonicalStreamDelta> pending_deltas_;
};

} // namespace

std::unique_ptr<StreamingOutputDecoder>
make_qwen_output_decoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                         std::vector<std::string> model_stops, std::vector<std::string> user_stops,
                         bool starts_in_reasoning, std::string_view reasoning_close,
                         std::shared_ptr<const ToolCallOutputContract> tool_contract,
                         QwenChatProtocol protocol, std::string continuation, bool combined) {
    return std::make_unique<QwenOutputDecoder>(
        std::move(tok), std::move(eos_ids), std::move(model_stops), std::move(user_stops),
        starts_in_reasoning, reasoning_close, std::move(tool_contract), protocol,
        std::move(continuation), combined);
}

} // namespace ninfer::frontend::qwen_detail
