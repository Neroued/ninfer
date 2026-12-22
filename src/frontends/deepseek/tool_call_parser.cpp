#include "deepseek/internal.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <utility>

namespace ninfer::frontend::deepseek_detail {
namespace {

using namespace protocol;
using Deltas = std::vector<CanonicalStreamDelta>;

std::string quoted_json(std::string_view bytes) {
    std::string out;
    json::Writer(out).val_str(bytes);
    return out;
}

text::SchemaType value_kind(json::Val value) {
    using T = text::SchemaType;
    if (value.is_string()) return T::String;
    if (value.is_bool()) return T::Boolean;
    if (value.is_null()) return T::Null;
    if (value.is_array()) return T::Array;
    if (value.is_object()) return T::Object;
    if (value.is_int() || std::floor(value.as_f64()) == value.as_f64()) return T::Integer;
    return T::Number;
}

class Decoder final : public StreamingOutputDecoder {
    enum class Phase {
        Reasoning,
        Content,
        Invoke,
        Function,
        Parameter,
        Key,
        Value,
        EndInvoke,
        Between,
        Done
    };
    enum class Origin : std::uint8_t { Literal, Wire, Dsml, Think };
public:
    Decoder(const TextFrontendConfig& cfg, const CanonicalRequest& req, const PreparedPrompt& pp,
            ControlIds controls)
        : tokenizer_(cfg.tokenizer), eos_(cfg.eos_token_ids), model_stops_(cfg.stop_strings),
          stops_(req.sampling.stop_strings), contract_(pp.tool_contract),
          phase_(pp.starts_in_reasoning ? Phase::Reasoning : Phase::Content),
          combined_(pp.constraint && contract_ && !contract_->required), controls_(controls) {
        if (combined_ && pp.continuation.find_first_not_of(" \t\r\n") != std::string::npos)
            plain_ = true;
    }

    Deltas feed_tokens(std::span<const TokenId> tokens) override {
        for (const auto id : tokens) {
            if (stopped_ || finished_ || failed()) break;
            if (std::ranges::find(eos_, id) != eos_.end()) {
                eos_seen_ = true;
                break;
            }
            if (eos_seen_) break;
            const bool reasoning = phase_ == Phase::Reasoning;
            if (tokenizer_) {
                const auto origin = id == controls_.dsml    ? Origin::Dsml
                                    : id == controls_.close ? Origin::Think
                                                            : Origin::Literal;
                if (origin != Origin::Literal) process(utf8_.finish(), Origin::Literal);
                process(utf8_.feed_token(*tokenizer_, id, false), origin);
            } else if (id >= 0 && id < 256) {
                const auto c = static_cast<char>(id);
                process(utf8_.feed_bytes({&c, 1}), Origin::Wire);
            }
            if (reasoning && phase_ == Phase::Reasoning)
                ++reasoning_tokens_;
            else if (reasoning && !tokenizer_)
                reasoning_tokens_ -=
                    std::min<std::uint32_t>(reasoning_tokens_, kThinkClose.size() - 1);
        }
        return std::exchange(deltas_, {});
    }

    Deltas feed_text(std::string_view wire) override {
        // Serialized completions carry explicit markup. Token input instead identifies
        // the two dedicated added tokens before any bytes are joined.
        if (!eos_seen_ && !finished_) process(utf8_.feed_bytes(wire), Origin::Wire);
        return std::exchange(deltas_, {});
    }

    Deltas finish() override {
        if (!finished_) {
            process(utf8_.finish(), Origin::Literal, true);
            finished_ = true;
            if (!failed() && phase_ != Phase::Done && phase_ != Phase::Reasoning &&
                (phase_ != Phase::Content || (contract_ && contract_->required)))
                status_ = ToolOutputStatus::Incomplete;
        }
        return std::exchange(deltas_, {});
    }

    Deltas finish_for_response(bool interrupted) override {
        auto result = finish();
        if (status_ == ToolOutputStatus::Incomplete) {
            if (!interrupted && matched_.empty())
                status_ = ToolOutputStatus::Malformed;
            else if (active_) {
                active_->incomplete = true;
                calls_.push_back(std::move(*active_));
                active_.reset();
            }
        }
        return result;
    }

    bool stopped_by_stop_string() const noexcept override { return stopped_; }

    std::string_view matched_stop_string() const noexcept override { return matched_; }

    const std::string& accumulated_content() const noexcept override { return content_; }

    const std::string& accumulated_reasoning() const noexcept override { return reasoning_; }

    std::uint32_t reasoning_tokens() const noexcept override { return reasoning_tokens_; }

    const std::vector<ToolCallRecord>& completed_tool_calls() const noexcept override {
        return calls_;
    }

    ToolOutputStatus tool_output_status() const noexcept override { return status_; }

    std::size_t schema_mismatch_arguments() const noexcept override { return mismatches_; }

private:
    bool failed() const { return status_ == ToolOutputStatus::Malformed; }

    void fail() { status_ = ToolOutputStatus::Malformed; }

    void emit_text(std::string_view s) {
        const bool reasoning = phase_ == Phase::Reasoning;
        (reasoning ? reasoning_ : content_).append(s);
        if (deltas_.empty() || deltas_.back().tool_delta ||
            !(reasoning ? deltas_.back().content_delta : deltas_.back().reasoning_delta).empty())
            deltas_.emplace_back();
        auto& delta = deltas_.back();
        (reasoning ? delta.reasoning_delta : delta.content_delta).append(s);
    }

    void args(std::string_view fragment, bool start = false, bool end = false) {
        active_->arguments_json.append(fragment);
        if (!start && !end && !deltas_.empty() && deltas_.back().tool_delta) {
            auto& prev = *deltas_.back().tool_delta;
            if (!prev.is_start && !prev.is_end) {
                prev.arguments_delta.append(fragment);
                return;
            }
        }
        deltas_.emplace_back().tool_delta = ToolCallDelta{static_cast<std::uint32_t>(calls_.size()),
                                                          active_->id,
                                                          active_->name,
                                                          std::string(fragment),
                                                          start,
                                                          end,
                                                          active_->wire_namespace,
                                                          active_->wire_name};
    }

    void begin_call() {
        const auto tool = std::ranges::find_if(contract_->tools, [&](const auto& t) {
            return t.wire_namespace.empty()
                       ? t.name == name_
                       : qualified_name(t.name, t.wire_namespace, t.wire_name) == name_;
        });
        if (tool == contract_->tools.end() || (!contract_->parallel && !calls_.empty()))
            return fail();
        tool_   = &*tool;
        active_ = ToolCallRecord{
            new_tool_call_id(), tool->name, {}, tool->wire_namespace, tool->wire_name};
        args({}, true);
        args("{");
        name_.clear();
        seen_.clear();
        phase_ = Phase::Parameter;
    }

    void begin_value(bool raw) {
        if (!valid_parameter(name_) || !seen_.insert(name_).second) return fail();
        const auto p =
            std::ranges::find(tool_->parameters, name_, &ToolCallOutputContract::Parameter::name);
        if (p == tool_->parameters.end() && tool_->strict) return fail();
        parameter_ = p == tool_->parameters.end() ? nullptr : &*p;
        args((seen_.size() > 1 ? ", " : "") + quoted_json(name_) + ": ");
        name_.clear();
        raw_ = raw;
        if (raw) args("\"");
        value_begin_ = active_->arguments_json.size();
        phase_       = Phase::Value;
    }

    void end_value() {
        auto kind = text::SchemaType::String;
        if (raw_)
            args("\"");
        else {
            const auto value = std::string_view(active_->arguments_json).substr(value_begin_);
            try {
                kind = value_kind(json::Doc::parse(value).root());
                if (kind == text::SchemaType::String) return fail();
            } catch (const json::JsonError&) { return fail(); }
        }
        if (!parameter_ || (parameter_->types.bits &&
                            !(parameter_->types.bits & static_cast<std::uint8_t>(kind)))) {
            if (tool_->strict) return fail();
            ++mismatches_;
        }
        phase_ = Phase::Parameter;
    }

    // pending_ holds only an undecided delimiter or stop prefix between chunks. Each
    // successful transition consumes bytes. Name and value payloads stream separately.
    void process(std::string_view bytes, Origin origin, bool final = false) {
        if (stopped_ || failed() || (bytes.empty() && !final)) return;
        pending_.append(bytes);
        origins_.insert(origins_.end(), bytes.size(), origin);
        std::size_t pos = 0;
        while (pos < pending_.size() && !failed() && !stopped_) {
            const auto s     = std::string_view(pending_).substr(pos);
            bool partial     = false;
            const auto match = [&](std::string_view marker) {
                if (marker.empty()) return false;
                if (s.size() < marker.size()) {
                    if (marker.starts_with(s)) partial = true;
                    return false;
                }
                return s.starts_with(marker);
            };
            const auto marked = [&](std::string_view marker, std::size_t index, Origin kind) {
                if (s.size() > index && origins_[pos + index] != Origin::Wire &&
                    origins_[pos + index] != kind)
                    return false;
                return match(marker);
            };
            const auto tag = [&](std::string_view marker) {
                return marked(marker, marker.find(kDsml), Origin::Dsml);
            };
            if (origins_[pos] == Origin::Wire && match(kEos)) {
                eos_seen_ = true;
                pos       = pending_.size();
                break;
            }
            for (const auto& stop : model_stops_) {
                if (stop == kEos && origins_[pos] != Origin::Wire) continue;
                if (match(stop)) stopped_ = true;
            }
            if (phase_ != Phase::Reasoning) {
                for (const auto& stop : stops_) {
                    if (match(stop) && stop.size() > matched_.size()) {
                        matched_ = stop;
                        stopped_ = true;
                    }
                }
            }
            if (stopped_ || (partial && !final)) break;
            if (phase_ == Phase::Reasoning || phase_ == Phase::Content || phase_ == Phase::Value) {
                if (phase_ == Phase::Reasoning && marked(kThinkClose, 0, Origin::Think)) {
                    pos += kThinkClose.size();
                    phase_ = Phase::Content;
                    continue;
                }
                if (phase_ == Phase::Content && !plain_ && contract_ && !contract_->tools.empty()) {
                    if (tag(kCalls)) {
                        pos += kCalls.size();
                        phase_ = Phase::Invoke;
                        continue;
                    }
                    if (combined_ && std::string_view(" \n\r\t").find(s.front()) == s.npos)
                        plain_ = true;
                }
                if (phase_ == Phase::Value && !quoted_ && tag(kEndParameter)) {
                    if (s.size() == kEndParameter.size()) break;
                    if (s[kEndParameter.size()] != '\n') {
                        fail();
                        break;
                    }
                    end_value();
                    pos += kEndParameter.size() + 1;
                    continue;
                }
                if (partial && !final) break;
                auto n = std::size_t{1};
                while (n < s.size() && (static_cast<unsigned char>(s[n]) & 0xc0U) == 0x80U) ++n;
                if (phase_ == Phase::Value) {
                    if (!raw_) {
                        if (escaped_)
                            escaped_ = false;
                        else if (quoted_ && s[0] == '\\')
                            escaped_ = true;
                        else if (s[0] == '"')
                            quoted_ = !quoted_;
                    }
                    if (raw_ &&
                        (s[0] == '"' || s[0] == '\\' || static_cast<unsigned char>(s[0]) < 32)) {
                        const auto escaped = quoted_json(s.substr(0, n));
                        args(std::string_view(escaped).substr(1, escaped.size() - 2));
                    } else
                        args(s.substr(0, n));
                } else
                    emit_text(s.substr(0, n));
                pos += n;
                continue;
            }

            if (phase_ == Phase::Function || phase_ == Phase::Key) {
                if (s.front() != '"') {
                    name_.push_back(s.front());
                    ++pos;
                    continue;
                }
                constexpr std::string_view fn   = "\">\n";
                constexpr std::string_view raw  = "\" string=\"true\">";
                constexpr std::string_view json = "\" string=\"false\">";
                if (phase_ == Phase::Function && match(fn)) {
                    pos += fn.size();
                    begin_call();
                    continue;
                }
                if (phase_ == Phase::Key && (match(raw) || match(json))) {
                    const bool is_raw = s.starts_with(raw);
                    pos += is_raw ? raw.size() : json.size();
                    begin_value(is_raw);
                    continue;
                }
            } else if ((phase_ == Phase::Invoke || phase_ == Phase::Between) && tag(kInvoke)) {
                pos += kInvoke.size();
                phase_ = Phase::Function;
                continue;
            } else if (phase_ == Phase::Between && tag(kEndCalls)) {
                pos += kEndCalls.size();
                phase_ = Phase::Done;
                continue;
            } else if (phase_ == Phase::Parameter && tag(kParameter)) {
                pos += kParameter.size();
                phase_ = Phase::Key;
                continue;
            } else if (phase_ == Phase::Parameter && seen_.empty() && s.front() == '\n') {
                ++pos;
                phase_ = Phase::EndInvoke;
                continue;
            } else if ((phase_ == Phase::EndInvoke || phase_ == Phase::Parameter) &&
                       tag(kEndInvoke)) {
                pos += kEndInvoke.size();
                args("}", false, true);
                calls_.push_back(std::move(*active_));
                active_.reset();
                phase_ = Phase::Between;
                continue;
            }
            if (partial) break;
            fail();
        }
        pending_.erase(0, pos);
        origins_.erase(origins_.begin(), origins_.begin() + pos);
    }

    std::shared_ptr<const text::Tokenizer> tokenizer_;
    std::vector<TokenId> eos_;
    std::vector<std::string> model_stops_, stops_;
    std::shared_ptr<const ToolCallOutputContract> contract_;
    Phase phase_;
    bool quoted_ = false, escaped_ = false;
    bool combined_, plain_ = false, stopped_ = false, eos_seen_ = false, finished_ = false,
                    raw_ = false;
    ControlIds controls_;
    text::Utf8IncrementalDecoder utf8_;
    ToolOutputStatus status_ = ToolOutputStatus::Ok;
    std::string pending_, reasoning_, content_, matched_, name_;
    std::vector<Origin> origins_;
    std::uint32_t reasoning_tokens_ = 0;
    std::size_t value_begin_ = 0, mismatches_ = 0;
    const ToolCallOutputContract::Tool* tool_           = nullptr;
    const ToolCallOutputContract::Parameter* parameter_ = nullptr;
    std::unordered_set<std::string> seen_;
    std::optional<ToolCallRecord> active_;
    std::vector<ToolCallRecord> calls_;
    Deltas deltas_;
};

} // namespace

std::unique_ptr<StreamingOutputDecoder> make_decoder(const TextFrontendConfig& cfg,
                                                     const CanonicalRequest& request,
                                                     const PreparedPrompt& prepared,
                                                     ControlIds controls) {
    return std::make_unique<Decoder>(cfg, request, prepared, controls);
}

} // namespace ninfer::frontend::deepseek_detail
