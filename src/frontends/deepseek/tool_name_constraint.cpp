#include "deepseek/internal.h"

#include "ninfer/text/grammar.h"

#include <algorithm>
#include <bit>
#include <utility>

namespace ninfer::frontend::deepseek_detail {
namespace {

// A prefix table for each fixed delimiter keeps matching incremental across BPE pieces.
template <std::size_t N>
struct Pattern {
    std::string_view bytes;
    std::array<std::size_t, N> back{};

    constexpr explicit Pattern(std::string_view value) : bytes(value) {
        for (std::size_t i = 1, n = 0; i < N; ++i) {
            while (n && bytes[i] != bytes[n]) n = back[n - 1];
            if (bytes[i] == bytes[n]) ++n;
            back[i] = n;
        }
    }

    bool feed(char c, std::size_t& n) const {
        while (n && bytes[n] != c) n = back[n - 1];
        if (c == bytes[n]) ++n;
        if (n != N) return false;
        n = 0;
        return true;
    }
};

inline constexpr Pattern<kThinkClose.size()> think(kThinkClose);
inline constexpr Pattern<kDsml.size()> marker(kDsml);
inline constexpr Pattern<kCalls.size()> opener(kCalls);
inline constexpr Pattern<kEndParameter.size()> end_value(kEndParameter);

// XGrammar owns names, attributes and schema languages. This overlay requires the
// exact line breaks around XML parameters and rejects repeated keys per invocation.
// All mutable payloads are append-only until confirm, including during mask probes.
class NameConstraint final : public text::GrammarStateConstraint {
    enum class Phase {
        Reasoning,
        Text,
        Body,
        Invoke,
        Header,
        Line,
        First,
        Tag,
        Name,
        Attribute,
        Value,
        Next
    };

    struct Cursor {
        Phase phase         = Phase::Text;
        std::size_t matched = 0, dsml = 0, call = 0, begin = 0;
        bool first = false, empty = false, raw = false, quoted = false, escaped = false,
             control = false;
    };

    struct Mark {
        Cursor cursor;
        std::size_t size = 0, names = 0;
    };
public:
    NameConstraint(std::shared_ptr<const text::GrammarVocabulary> vocab, bool reasoning,
                   bool combined)
        : vocab_(std::move(vocab)), combined_(combined), endings_(vocab_->containing('>')),
          quotes_(vocab_->containing('"')),
          bars_(vocab_->containing(static_cast<unsigned char>(kDsml.back()))) {
        dedicated_ =
            std::ranges::any_of(bars_, [&](TokenId id) { return vocab_->pieces()[id] == kDsml; });
        dedicated_close_ = std::ranges::any_of(
            endings_, [&](TokenId id) { return vocab_->pieces()[id] == kThinkClose; });
        if (reasoning) cursor_.phase = Phase::Reasoning;
        committed_ = mark();
    }

    void filter(std::span<std::uint32_t> mask) override {
        if (cursor_.phase == Phase::Body) return;
        const auto before = mark();
        auto check        = [&](std::size_t id) {
            const auto bit = 1U << (id % 32);
            if (!(mask[id / 32] & bit)) return;
            if (!accept(vocab_->pieces()[id])) mask[id / 32] &= ~bit;
            restore(before);
        };
        // In free text/value states only pieces completing a delimiter can fail.
        // Tags have a narrow static mask. Test all surviving tokens there.
        switch (cursor_.phase) {
        case Phase::Text:
            for (auto id : bars_) check(id);
            break;
        case Phase::Value:
        case Phase::Reasoning:
            for (auto id : endings_) check(id);
            break;
        case Phase::Name:
            for (auto id : quotes_) check(id);
            break;
        default:
            for (std::size_t i = 0; i < mask.size(); ++i)
                for (auto bits = mask[i]; bits; bits &= bits - 1)
                    check(i * 32 + std::countr_zero(bits));
        }
    }

    bool accept(std::string_view bytes) override {
        auto saved = mark();
        try {
            if (consume(bytes)) return true;
        } catch (...) {
            restore(saved);
            throw;
        }
        restore(saved);
        return false;
    }

    void confirm() noexcept override {
        if (cursor_.phase == Phase::Name)
            buffer_.erase(0, cursor_.begin);
        else
            buffer_.clear();
        cursor_.begin = 0;
        std::erase_if(names_, [&](const auto& entry) { return entry.first != cursor_.call; });
        committed_ = mark();
    }

    void discard() noexcept override { restore(committed_); }
private:
    Mark mark() const { return {cursor_, buffer_.size(), names_.size()}; }

    void restore(const Mark& saved) noexcept {
        cursor_ = saved.cursor;
        buffer_.resize(saved.size);
        names_.resize(saved.names);
    }

    bool consume(std::string_view piece) {
        auto& s = cursor_;
        for (char c : piece) {
            switch (s.phase) {
            case Phase::Body:
                return true;
            case Phase::Reasoning:
                if (think.feed(c, s.matched)) {
                    if (dedicated_close_ && piece != kThinkClose) return false;
                    s.phase = Phase::Text;
                }
                break;
            case Phase::Text:
                if (combined_ && (c == '{' || c == '[')) {
                    s.phase = Phase::Body;
                    break;
                }
                if (marker.feed(c, s.dsml) && (s.matched + 1 != kCalls.find(kDsml) + kDsml.size() ||
                                               (dedicated_ && piece != kDsml)))
                    return false;
                if (opener.feed(c, s.matched)) {
                    s.dsml  = 0;
                    s.phase = Phase::Invoke;
                }
                break;
            case Phase::Invoke:
            case Phase::Next:
                if (dedicated_ && c == kDsml.front() && piece != kDsml) return false;
                if (c == '"') {
                    s.phase = Phase::Header;
                    ++s.call;
                }
                break;
            case Phase::Header:
                if (c == '>') {
                    s.phase = Phase::Line;
                    s.first = true;
                    s.empty = false;
                }
                break;
            case Phase::Line:
                if (c != '\n') return false;
                s.phase = s.first ? Phase::First : Phase::Tag;
                break;
            case Phase::First:
                s.phase = Phase::Tag;
                if (c == '\n') {
                    s.empty = true;
                    break;
                }
                [[fallthrough]];
            case Phase::Tag:
                if (!s.matched && c != '<') return false;
                if (s.matched == 1 && s.first && (s.empty != (c == '/'))) return false;
                if (dedicated_ && c == kDsml.front() && piece != kDsml) return false;
                ++s.matched;
                if (c == '"') {
                    s.phase   = Phase::Name;
                    s.begin   = buffer_.size();
                    s.matched = 0;
                } else if (c == '>') {
                    s.phase   = Phase::Next;
                    s.matched = 0;
                }
                break;
            case Phase::Name:
                if (c == '"') {
                    const auto key = std::string_view(buffer_).substr(s.begin);
                    if (std::ranges::any_of(names_, [&](const auto& entry) {
                            return entry.first == s.call && entry.second == key;
                        }))
                        return false;
                    names_.emplace_back(s.call, key);
                    s.phase = Phase::Attribute;
                } else
                    buffer_.push_back(c);
                break;
            case Phase::Attribute:
                // XGrammar checks the fixed suffix. The first byte after ' string="'
                // distinguishes a raw value from JSON.
                if (s.matched++ == std::string_view(" string=\"").size()) s.raw = c == 't';
                if (c == '>') {
                    s.matched = 0;
                    s.phase   = Phase::Value;
                }
                break;
            case Phase::Value:
                if (!s.raw) {
                    if (s.escaped)
                        s.escaped = false;
                    else if (s.quoted && c == '\\')
                        s.escaped = true;
                    else if (c == '"')
                        s.quoted = !s.quoted;
                    if (s.quoted) {
                        s.matched = 0;
                        break;
                    }
                }
                if (s.matched == 2) s.control = piece == kDsml;
                if (end_value.feed(c, s.matched)) {
                    if (dedicated_ && !s.control) return false;
                    s.phase = Phase::Line;
                    s.first = false;
                }
                break;
            }
        }
        return true;
    }

    std::shared_ptr<const text::GrammarVocabulary> vocab_;
    bool combined_, dedicated_, dedicated_close_;
    const std::vector<TokenId>& endings_;
    const std::vector<TokenId>& quotes_;
    const std::vector<TokenId>& bars_;
    Cursor cursor_;
    Mark committed_{};
    std::string buffer_;
    std::vector<std::pair<std::size_t, std::string>> names_;
};

} // namespace

std::unique_ptr<text::GrammarStateConstraint>
make_name_constraint(std::shared_ptr<const text::GrammarVocabulary> vocabulary, bool thinking,
                     bool combined) {
    return std::make_unique<NameConstraint>(std::move(vocabulary), thinking, combined);
}

} // namespace ninfer::frontend::deepseek_detail
