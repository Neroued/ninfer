#include "qwen/internal.h"

#include "ninfer/text/grammar.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::frontend::qwen_detail {
namespace {

bool match_delimiter(std::string_view marker, std::size_t& matched, char byte) noexcept {
    while (matched > 0 && marker[matched] != byte) {
        std::size_t next = matched - 1;
        while (next > 0 && marker.substr(matched - next, next) != marker.substr(0, next)) --next;
        matched = next;
    }
    if (marker[matched] == byte) {
        if (++matched == marker.size()) {
            matched = 0;
            return true;
        }
    }
    return false;
}

// Static grammar owns XML syntax and value encoding. This stateful companion enforces unique
// parameter names per <tool_call>, including across lookahead/confirm/discard transactions.
class ToolNameConstraint final : public text::GrammarStateConstraint {
    enum class Phase : std::uint8_t {
        Reasoning,
        Branch,
        Text,
        Function,
        Parameters,
        Name,
        ValueStart,
        Value,
        ToolClose,
        Body,
    };

    struct Cursor {
        Phase phase            = Phase::Text;
        std::size_t matched    = 0;
        std::size_t closing    = 0;
        std::size_t call       = 0;
        std::size_t name_begin = 0;
    };

    struct Inserted {
        std::size_t call         = 0;
        const std::string* name  = nullptr;
    };

    struct Mark {
        Cursor cursor{};
        std::size_t bytes    = 0;
        std::size_t inserted = 0;
    };

public:
    ToolNameConstraint(std::shared_ptr<const text::GrammarVocabulary> vocabulary,
                       std::string_view close, bool combined)
        : vocabulary_(std::move(vocabulary)),
          endings_(vocabulary_->containing('>')),
          reasoning_close_(close),
          combined_(combined) {
        cursor_.phase = !close.empty() ? Phase::Reasoning : body_phase();
        committed_    = mark();
    }

    void filter(std::span<std::uint32_t> mask) override {
        if (cursor_.phase == Phase::Body) return;
        const auto before = mark();
        for (const auto id : endings_) {
            if (!(mask[static_cast<std::size_t>(id) / 32U] &
                  (1U << (static_cast<std::size_t>(id) % 32U)))) {
                continue;
            }
            const auto& bytes = vocabulary_->pieces()[static_cast<std::size_t>(id)];
            // Completing a parameter name requires '>'. Outside an already-started name or opener,
            // it must also contain the parameter opener in this token.
            if (cursor_.phase != Phase::Name &&
                !(cursor_.phase == Phase::Parameters && cursor_.matched > 0) &&
                bytes.find(kParamOpen) == std::string::npos) {
                continue;
            }
            try {
                if (!consume(bytes)) {
                    mask[static_cast<std::size_t>(id) / 32U] &=
                        ~(1U << (static_cast<std::size_t>(id) % 32U));
                }
            } catch (...) {
                restore(before);
                throw;
            }
            restore(before);
        }
    }

    bool accept(std::string_view bytes) override {
        const auto before = mark();
        try {
            if (consume(bytes)) return true;
        } catch (...) {
            restore(before);
            throw;
        }
        restore(before);
        return false;
    }

    void confirm() noexcept override {
        inserted_.clear();
        for (auto it = seen_.begin(); it != seen_.end();) {
            if (it->first != cursor_.call) {
                it = seen_.erase(it);
            } else {
                ++it;
            }
        }
        if (cursor_.phase == Phase::Name) {
            names_.erase(0, cursor_.name_begin);
        } else {
            names_.clear();
        }
        cursor_.name_begin = 0;
        committed_         = mark();
    }

    void discard() noexcept override { restore(committed_); }

private:
    Phase body_phase() const noexcept { return combined_ ? Phase::Branch : Phase::Text; }

    Mark mark() const noexcept { return Mark{cursor_, names_.size(), inserted_.size()}; }

    void restore(const Mark& m) noexcept {
        while (inserted_.size() > m.inserted) {
            const auto value = inserted_.back();
            auto found       = seen_.find(value.call);
            if (found != seen_.end()) {
                found->second.erase(*value.name);
                if (found->second.empty()) seen_.erase(found);
            }
            inserted_.pop_back();
        }
        names_.resize(m.bytes);
        cursor_ = m.cursor;
    }

    bool consume(std::string_view bytes) {
        for (const char byte : bytes) {
            switch (cursor_.phase) {
            case Phase::Reasoning:
                if (match_delimiter(reasoning_close_, cursor_.matched, byte)) {
                    cursor_.phase = body_phase();
                }
                break;
            case Phase::Branch:
                if (byte == ' ' || byte == '\n' || byte == '\r' || byte == '\t') break;
                cursor_.phase = (byte == '<') ? Phase::Text : Phase::Body;
                if (cursor_.phase == Phase::Body) break;
                [[fallthrough]];
            case Phase::Text:
                if (match_delimiter(kToolOpen, cursor_.matched, byte)) {
                    ++cursor_.call;
                    cursor_.phase = Phase::Function;
                }
                break;
            case Phase::Function:
                if (byte == '>') cursor_.phase = Phase::Parameters;
                break;
            case Phase::Parameters:
                if (match_delimiter(kParamOpen, cursor_.matched, byte)) {
                    cursor_.phase      = Phase::Name;
                    cursor_.closing    = 0;
                    cursor_.name_begin = names_.size();
                } else if (match_delimiter(kFunctionClose, cursor_.closing, byte)) {
                    cursor_.phase   = Phase::ToolClose;
                    cursor_.matched = 0;
                }
                break;
            case Phase::Name:
                if (byte != '>') {
                    names_.push_back(byte);
                } else {
                    auto& call_names          = seen_[cursor_.call];
                    const auto [entry, added] = call_names.emplace(names_.substr(cursor_.name_begin));
                    if (!added) return false;
                    inserted_.push_back(Inserted{cursor_.call, &*entry});
                    cursor_.phase = Phase::ValueStart;
                }
                break;
            case Phase::ValueStart:
                cursor_.phase = Phase::Value;
                break;
            case Phase::Value:
                if (match_delimiter(kParameterEnd, cursor_.matched, byte)) {
                    cursor_.phase = Phase::Parameters;
                }
                break;
            case Phase::ToolClose:
                if (match_delimiter(kToolClose, cursor_.matched, byte)) {
                    cursor_.phase = Phase::Text;
                }
                break;
            case Phase::Body:
                break;
            }
        }
        return true;
    }

    std::shared_ptr<const text::GrammarVocabulary> vocabulary_;
    const std::vector<TokenId>& endings_;
    std::string reasoning_close_;
    bool combined_ = false;
    Cursor cursor_{};
    std::string names_;
    std::unordered_map<std::size_t, std::unordered_set<std::string>> seen_;
    std::vector<Inserted> inserted_;
    Mark committed_{};
};

} // namespace

std::unique_ptr<text::GrammarStateConstraint>
make_tool_name_constraint(std::shared_ptr<const text::GrammarVocabulary> vocabulary,
                          std::string_view reasoning_close, bool combined_body) {
    return std::make_unique<ToolNameConstraint>(std::move(vocabulary), reasoning_close,
                                                combined_body);
}

} // namespace ninfer::frontend::qwen_detail
