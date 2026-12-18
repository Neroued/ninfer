#include "glm/internal.h"

#include "ninfer/text/grammar.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::frontend::glm_detail {
namespace {

using Contract = ToolCallOutputContract;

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

// Static grammar owns GLM XML syntax and value encoding. This transactional companion rejects
// duplicate argument names per <tool_call> and tracks JSON string quoting for JsonValue parameters
// so an embedded </arg_value> inside a JSON string stays value data.
class GlmToolNameConstraint final : public text::GrammarStateConstraint {
    enum class Phase : std::uint8_t {
        Reasoning,
        Branch,
        Body,
        Text,
        Function,
        Parameters,
        Name,
        ValueStart,
        Value,
    };

    struct Cursor {
        Phase phase                = Phase::Text;
        std::size_t matched        = 0;
        std::size_t closing        = 0;
        std::size_t call           = 0;
        std::size_t begin          = 0;
        const Contract::Tool* tool = nullptr;
        bool json                  = false;
        bool quoted                = false;
        bool escaped               = false;
    };

    struct Inserted {
        std::size_t call        = 0;
        const std::string* name = nullptr;
    };

    struct Mark {
        Cursor cursor{};
        std::size_t bytes    = 0;
        std::size_t inserted = 0;
    };

public:
    GlmToolNameConstraint(std::shared_ptr<const text::GrammarVocabulary> vocabulary,
                          std::shared_ptr<const Contract> contract, std::string_view close,
                          bool combined)
        : vocabulary_(std::move(vocabulary)),
          endings_(vocabulary_->containing('>')),
          contract_(std::move(contract)),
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
            if (cursor_.phase != Phase::Name &&
                !((cursor_.phase == Phase::Parameters || cursor_.phase == Phase::Function) &&
                  cursor_.matched > 0) &&
                bytes.find(kKeyOpen) == std::string::npos) {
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
        if (cursor_.phase == Phase::Name || cursor_.phase == Phase::Function) {
            buffer_.erase(0, cursor_.begin);
        } else {
            buffer_.clear();
        }
        cursor_.begin = 0;
        committed_    = mark();
    }

    void discard() noexcept override { restore(committed_); }

private:
    Phase body_phase() const noexcept { return combined_ ? Phase::Branch : Phase::Text; }

    Mark mark() const noexcept { return Mark{cursor_, buffer_.size(), inserted_.size()}; }

    void restore(const Mark& m) noexcept {
        while (inserted_.size() > m.inserted) {
            const auto item = inserted_.back();
            auto found      = seen_.find(item.call);
            if (found != seen_.end()) {
                found->second.erase(*item.name);
                if (found->second.empty()) seen_.erase(found);
            }
            inserted_.pop_back();
        }
        buffer_.resize(m.bytes);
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
                    cursor_.begin   = buffer_.size();
                    cursor_.closing = 0;
                    cursor_.tool    = nullptr;
                    cursor_.phase   = Phase::Function;
                }
                break;
            case Phase::Function:
                buffer_.push_back(byte);
                if (match_delimiter(kKeyOpen, cursor_.matched, byte)) {
                    const std::string_view name = std::string_view(buffer_).substr(
                        cursor_.begin, buffer_.size() - cursor_.begin - kKeyOpen.size());
                    const auto found =
                        std::ranges::find_if(contract_->tools,
                                             [&](const auto& t) { return t.name == name; });
                    if (found == contract_->tools.end()) return false;
                    cursor_.tool    = &*found;
                    cursor_.begin   = buffer_.size();
                    cursor_.closing = 0;
                    cursor_.phase   = Phase::Name;
                } else if (match_delimiter(kToolClose, cursor_.closing, byte)) {
                    cursor_.matched = 0;
                    cursor_.phase   = Phase::Text;
                }
                break;
            case Phase::Parameters:
                if (match_delimiter(kKeyOpen, cursor_.matched, byte)) {
                    cursor_.begin   = buffer_.size();
                    cursor_.closing = 0;
                    cursor_.phase   = Phase::Name;
                } else if (match_delimiter(kToolClose, cursor_.closing, byte)) {
                    cursor_.matched = 0;
                    cursor_.phase   = Phase::Text;
                }
                break;
            case Phase::Name:
                buffer_.push_back(byte);
                if (match_delimiter(kKeyClose, cursor_.matched, byte)) {
                    const std::string name = buffer_.substr(
                        cursor_.begin, buffer_.size() - cursor_.begin - kKeyClose.size());
                    auto& call_names          = seen_[cursor_.call];
                    const auto [entry, added] = call_names.emplace(name);
                    if (!added) return false;
                    inserted_.push_back(Inserted{cursor_.call, &*entry});
                    const auto found = std::ranges::find_if(
                        cursor_.tool->parameters,
                        [&](const auto& p) { return p.name == name; });
                    cursor_.json   = found != cursor_.tool->parameters.end() &&
                                     encoding(*found) == Codec::JsonValue;
                    cursor_.quoted = cursor_.escaped = false;
                    cursor_.phase                    = Phase::ValueStart;
                }
                break;
            case Phase::ValueStart:
                if (match_delimiter(kValueOpen, cursor_.matched, byte)) {
                    cursor_.phase = Phase::Value;
                }
                break;
            case Phase::Value:
                if (cursor_.json && cursor_.quoted) {
                    if (cursor_.escaped) {
                        cursor_.escaped = false;
                    } else if (byte == '\\') {
                        cursor_.escaped = true;
                    } else if (byte == '"') {
                        cursor_.quoted = false;
                    }
                } else if (cursor_.json && byte == '"') {
                    cursor_.quoted  = true;
                    cursor_.matched = 0;
                } else if (match_delimiter(kValueClose, cursor_.matched, byte)) {
                    cursor_.closing = 0;
                    cursor_.phase   = Phase::Parameters;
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
    std::shared_ptr<const Contract> contract_;
    std::string reasoning_close_;
    bool combined_ = false;
    Cursor cursor_{};
    std::string buffer_;
    std::unordered_map<std::size_t, std::unordered_set<std::string>> seen_;
    std::vector<Inserted> inserted_;
    Mark committed_{};
};

} // namespace

std::unique_ptr<text::GrammarStateConstraint>
make_glm_tool_name_constraint(std::shared_ptr<const text::GrammarVocabulary> vocabulary,
                              std::shared_ptr<const ToolCallOutputContract> contract,
                              std::string_view reasoning_close, bool combined_body) {
    return std::make_unique<GlmToolNameConstraint>(
        std::move(vocabulary), std::move(contract), reasoning_close, combined_body);
}

} // namespace ninfer::frontend::glm_detail
