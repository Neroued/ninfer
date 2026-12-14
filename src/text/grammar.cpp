#include "ninfer/text/grammar.h"
#include "grammar_xgrammar_bridge.h"
#include "json_schema_internal.h"
#include <atomic>
#include <condition_variable>
#include "text_unicode.h"

#include <xgrammar/xgrammar.h>
#include "fsm_builder.h"
#include "grammar_functor.h"
#include "grammar_impl.h"
#include "json_string_grammar.h"
#include "regex_converter.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace ninfer::text {
namespace {
class WorkTimer {
public:
    WorkTimer(bool enabled, double& seconds) : seconds_(enabled ? &seconds : nullptr) {
        if (seconds_) started_ = std::chrono::steady_clock::now();
    }

    ~WorkTimer() {
        if (seconds_)
            *seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    }
private:
    double* seconds_;
    std::chrono::steady_clock::time_point started_;
};

ConstraintCacheAccess cache_access(xgrammar::CompilationCacheAccess access) {
    switch (access) {
    case xgrammar::CompilationCacheAccess::kHit:
        return ConstraintCacheAccess::Hit;
    case xgrammar::CompilationCacheAccess::kBuilt:
        return ConstraintCacheAccess::Built;
    case xgrammar::CompilationCacheAccess::kWaited:
        return ConstraintCacheAccess::Waited;
    }
    throw std::logic_error("invalid compilation cache observation");
}

void validate_utf8(std::string_view value) {
    for (std::size_t offset = 0; offset < value.size();) {
        offset += unicode_internal::utf8_codepoint_at(value, offset, "output constraint").length;
    }
}

// Text publication consumes Unicode scalar values, including in negated regex classes.
class ScalarRegex final : public xgrammar::GrammarMutator {
    int32_t VisitCharacterClass(const GrammarExpr& expression) final {
        using Range = xgrammar::GrammarBuilder::CharacterClassElement;
        std::vector<Range> ranges;
        const bool negative = expression[0] != 0;
        for (int i = 1; i < expression.size(); i += 2) {
            const int lo = expression[i], hi = expression[i + 1];
            if (negative) {
                ranges.push_back({lo, hi});
            } else {
                if (lo <= 0xd7ff) ranges.push_back({lo, std::min(hi, 0xd7ff)});
                if (hi >= 0xe000) ranges.push_back({std::max(lo, 0xe000), hi});
            }
        }
        if (negative) ranges.push_back({0xd800, 0xdfff});
        std::sort(ranges.begin(), ranges.end(),
                  [](const auto& a, const auto& b) { return a.lower < b.lower; });
        std::vector<Range> merged;
        for (const auto& range : ranges) {
            if (!merged.empty() && range.lower <= merged.back().upper + 1)
                merged.back().upper = std::max(merged.back().upper, range.upper);
            else
                merged.push_back(range);
        }
        return builder_->AddCharacterClass(merged, negative);
    }

    int32_t VisitCharacterClassStar(const GrammarExpr& expression) final {
        return builder_->AddRepeatFromExpr("scalar", VisitCharacterClass(expression), 0, -1);
    }
};

xgrammar::Grammar choice_grammar(const std::vector<std::string>& choices) {
    if (choices.empty()) throw std::invalid_argument("choice requires at least one string");
    xgrammar::GrammarBuilder builder;
    std::vector<int32_t> alternatives;
    alternatives.reserve(choices.size());
    for (const auto& value : choices) {
        validate_utf8(value);
        alternatives.push_back(builder.AddByteString(value));
    }
    return xgrammar::GrammarNormalizer::Apply(
        builder.Get(builder.AddRuleWithHint("root", builder.AddChoices(alternatives))));
}

// Both the grammar and the budget track the longest suffix matching a delimiter prefix.
std::vector<int> prefix_table(std::string_view delimiter) {
    std::vector<int> failure(delimiter.size());
    for (int i = 1, matched = 0; i < static_cast<int>(delimiter.size()); ++i) {
        while (matched && delimiter[i] != delimiter[matched]) matched = failure[matched - 1];
        if (delimiter[i] == delimiter[matched]) ++matched;
        failure[i] = matched;
    }
    return failure;
}

// Consume through the first complete delimiter, including tokens that cross it.
xgrammar::Grammar reasoning_prefix(std::string_view delimiter) {
    if (delimiter.empty()) throw std::logic_error("empty reasoning delimiter");
    const int length   = static_cast<int>(delimiter.size());
    const auto failure = prefix_table(delimiter);
    xgrammar::FSM fsm;
    for (int state = 0; state <= length; ++state) fsm.AddState();
    // The first complete delimiter is terminal. A separate arbitrary-prefix rule
    // would also accept overlapping delimiters across its concatenation boundary.
    for (int state = 0; state < length; ++state) {
        const auto advance = [&](int byte) {
            int matched = state;
            while (matched && byte != static_cast<unsigned char>(delimiter[matched]))
                matched = failure[matched - 1];
            return matched + (byte == static_cast<unsigned char>(delimiter[matched]));
        };
        int begin = 0, destination = advance(0);
        for (int byte = 1; byte <= 256; ++byte) {
            const int next = byte < 256 ? advance(byte) : -1;
            if (next == destination) continue;
            fsm.AddEdge(state, destination, begin, byte - 1);
            begin       = byte;
            destination = next;
        }
    }
    xgrammar::GrammarBuilder builder;
    const auto value = xgrammar::AddScalarStringFSM(
        builder, xgrammar::FSMWithStartEnd(fsm, 0, {length}), "reasoning", false);
    return xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", value)));
}

void validate(const xgrammar::Grammar& grammar, const std::vector<std::string>& vocab,
              const std::vector<std::int32_t>& eos) {
    for (int i = 0; i < grammar->NumRules(); ++i) {
        const auto& rule = grammar->GetRule(i);
        if (rule.max_tokens >= 0 || rule.max_chars >= 0 || !rule.capture_name.empty() ||
            rule.is_lazy || rule.temperature || grammar->GetSuffixStopInfo(i)) {
            throw std::invalid_argument(
                "GBNF rules cannot set budgets, captures, lazy matching or temperature");
        }
    }
    using Type = xgrammar::Grammar::Impl::GrammarExprType;
    for (int i = 0; i < grammar->NumGrammarExprs(); ++i) {
        const auto expression = grammar->GetGrammarExpr(i);
        if (expression.type == Type::kTagDispatch || expression.type == Type::kTokenTagDispatch ||
            expression.type == Type::kRegex || expression.type == Type::kByteFSM ||
            expression.type == Type::kSubstring) {
            throw std::invalid_argument("grammar uses an extension outside the GBNF contract");
        }
        if (expression.type == Type::kToken || expression.type == Type::kExcludeToken) {
            for (int id : expression) {
                if (id < 0 || static_cast<std::size_t>(id) >= vocab.size() || vocab[id].empty() ||
                    std::find(eos.begin(), eos.end(), id) != eos.end()) {
                    throw std::invalid_argument(
                        "GBNF token references must name ordinary vocabulary tokens");
                }
            }
        }
    }
}
} // namespace

RequestErrorKind constraint_error_kind(OutputConstraintKind kind) {
    switch (kind) {
    case OutputConstraintKind::Grammar:
        return RequestErrorKind::InvalidGrammar;
    case OutputConstraintKind::Choice:
        return RequestErrorKind::InvalidChoice;
    case OutputConstraintKind::Regex:
        return RequestErrorKind::InvalidRegex;
    case OutputConstraintKind::JsonObject:
    case OutputConstraintKind::JsonSchema:
        return RequestErrorKind::InvalidJsonSchema;
    }
    throw std::invalid_argument("unknown output constraint kind");
}

class GrammarVocabulary::Impl {
public:
    explicit Impl(std::vector<std::string> value) : pieces(std::move(value)) {}

    std::vector<std::string> pieces;
    mutable std::mutex mutex;
    mutable std::map<unsigned char, std::vector<std::int32_t>> indexes;
};

GrammarVocabulary::GrammarVocabulary(std::vector<std::string> pieces)
    : impl_(std::make_unique<Impl>(std::move(pieces))) {}

GrammarVocabulary::~GrammarVocabulary() = default;

const std::vector<std::string>& GrammarVocabulary::pieces() const noexcept { return impl_->pieces; }

const std::vector<std::int32_t>& GrammarVocabulary::containing(unsigned char byte) const {
    std::lock_guard lock(impl_->mutex);
    const auto found = impl_->indexes.find(byte);
    if (found != impl_->indexes.end()) return found->second;
    std::vector<std::int32_t> ids;
    for (std::size_t i = 0; i < impl_->pieces.size(); ++i)
        if (impl_->pieces[i].find(static_cast<char>(byte)) != std::string::npos)
            ids.push_back(static_cast<std::int32_t>(i));
    return impl_->indexes.emplace(byte, std::move(ids)).first->second;
}


struct CompiledGrammarSpec::Impl {
    xgrammar::Grammar grammar;
    explicit Impl(xgrammar::Grammar g) : grammar(std::move(g)) {}
};

CompiledGrammarSpec::CompiledGrammarSpec() = default;
CompiledGrammarSpec::CompiledGrammarSpec(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
CompiledGrammarSpec::~CompiledGrammarSpec()                                        = default;
CompiledGrammarSpec::CompiledGrammarSpec(CompiledGrammarSpec&&) noexcept            = default;
CompiledGrammarSpec& CompiledGrammarSpec::operator=(CompiledGrammarSpec&&) noexcept = default;
bool CompiledGrammarSpec::valid() const noexcept { return impl_ != nullptr; }

class GrammarCompiler::Impl {
public:
    Impl(std::vector<std::string> vocab_, std::vector<TokenId> eos_, std::size_t bytes,
         std::uint32_t threads)
        : vocabulary(std::make_shared<GrammarVocabulary>(std::move(vocab_))),
          vocab(vocabulary->pieces()), eos(std::move(eos_)),
          tokenizer(vocab, xgrammar::VocabType::RAW, static_cast<int>(vocab.size()), eos),
          compiler(tokenizer, static_cast<int>(std::max(1U, threads)), true,
                   static_cast<std::int64_t>(bytes)) {}

    std::shared_ptr<const GrammarVocabulary> vocabulary;
    const std::vector<std::string>& vocab;
    std::vector<std::int32_t> eos;
    xgrammar::TokenizerInfo tokenizer;
    xgrammar::GrammarCompiler compiler;
};

namespace {

class ThinkingBudget {
public:
    ThinkingBudget(std::uint32_t limit, std::string_view close, std::vector<TokenId> tokens)
        : limit_(limit), close_(close), failure_(prefix_table(close)), tokens_(std::move(tokens)) {}

    std::optional<TokenId> forced_token() const noexcept {
        if (current_.reasoning && current_.count == limit_) return tokens_[current_.index];
        return {};
    }

    void advance(TokenId token, const std::vector<std::string>& pieces) noexcept {
        if (!current_.reasoning) return;
        if (current_.count == limit_) {
            if (++current_.index == tokens_.size()) current_.reasoning = false;
            return;
        }
        auto& matched = current_.matched;
        for (char c : pieces[token]) {
            while (matched && c != close_[matched]) matched = failure_[matched - 1];
            if (c == close_[matched] && ++matched == close_.size()) {
                current_.reasoning = false;
                matched            = 0;
                return;
            }
        }
        if (++current_.count == limit_ && matched) {
            // Reuse a partial delimiter only at an exact token boundary. The suffix must
            // decode to the remaining bytes, including any template-specific newlines.
            auto remaining = std::string_view(close_).substr(matched);
            auto i         = tokens_.size();
            while (i && !remaining.empty()) {
                const auto& piece = pieces[tokens_[--i]];
                if (!remaining.ends_with(piece)) break;
                remaining.remove_suffix(piece.size());
            }
            if (remaining.empty()) current_.index = i;
            matched = 0;
        }
    }

    void confirm() noexcept { committed_ = current_; }

    void discard() noexcept { current_ = committed_; }

    bool complete() const noexcept { return !current_.reasoning; }

private:
    struct Cursor {
        bool reasoning      = true;
        std::uint32_t count = 0;
        std::size_t matched = 0;
        std::size_t index   = 0;
    } current_, committed_;

    std::uint32_t limit_;
    std::string close_;
    std::vector<int> failure_;
    std::vector<TokenId> tokens_;
};

} // namespace

class GrammarSession::Impl {
public:
    explicit Impl(std::shared_ptr<const GrammarVocabulary> bytes)
        : vocabulary(static_cast<int>(bytes->pieces().size())), words((vocabulary + 31) / 32),
          token_bytes(std::move(bytes)) {}

    std::optional<xgrammar::GrammarMatcher> matcher;
    int vocabulary;
    std::size_t words;
    int tentative = 0;
    ConstraintObservation observed;
    std::shared_ptr<const GrammarVocabulary> token_bytes;
    std::unique_ptr<GrammarStateConstraint> state;
    std::unique_ptr<ThinkingBudget> budget;

    bool terminated() const noexcept { return matcher && matcher->IsTerminated(); }

    void allow_all(std::span<std::uint32_t> target) const {
        std::fill(target.begin(), target.end(), ~0u);
        if (vocabulary % 32) target.back() &= (1u << (vocabulary % 32)) - 1u;
    }

    bool fill(std::span<std::uint32_t> target) {
        bool restricted = false;
        if (matcher) {
            std::int64_t shape[] = {1, static_cast<std::int64_t>(words)};
            DLTensor tensor{target.data(), {kDLCPU, 0}, 2, {kDLInt, 32, 1}, shape, nullptr, 0};
            restricted = matcher->FillNextTokenBitmask(&tensor);
            if (!restricted)
                allow_all(target);
            else if (vocabulary % 32)
                target.back() &= (1u << (vocabulary % 32)) - 1u;
            if (state) {
                state->filter(target);
                restricted = true;
            }
        }
        if (budget) {
            if (const auto id = budget->forced_token()) {
                const auto bit     = 1u << (*id % 32);
                const bool allowed = !restricted || (target[*id / 32] & bit);
                std::fill(target.begin(), target.end(), 0);
                if (allowed) target[*id / 32] = bit;
                return true;
            }
        }
        return restricted;
    }

    GrammarAcceptStatus advance(TokenId token) {
        if (terminated()) return GrammarAcceptStatus::Terminated;
        if (budget) {
            if (const auto forced = budget->forced_token(); forced && *forced != token)
                return GrammarAcceptStatus::StateViolation;
        }
        if (token < 0 || token >= vocabulary || (matcher && !matcher->AcceptToken(token)))
            return GrammarAcceptStatus::GrammarViolation;
        ++tentative;
        if (state && !state->accept(token_bytes->pieces()[token]))
            return GrammarAcceptStatus::StateViolation;
        if (budget) budget->advance(token, token_bytes->pieces());
        return GrammarAcceptStatus::Ok;
    }

    void rollback() {
        if (matcher && tentative) matcher->Rollback(tentative);
        tentative = 0;
        if (state) state->discard();
        if (budget) budget->discard();
    }
};

GrammarCompiler::GrammarCompiler(std::vector<std::string> vocab, std::vector<TokenId> eos,
                                 std::size_t bytes, std::uint32_t compiler_threads)
    : impl_(std::make_unique<Impl>(std::move(vocab), std::move(eos), bytes, compiler_threads)) {}

GrammarCompiler::~GrammarCompiler() = default;

std::shared_ptr<const GrammarVocabulary> GrammarCompiler::vocabulary() const {
    return impl_->vocabulary;
}

std::unique_ptr<GrammarSession>
GrammarCompiler::compile_model(std::string_view identity,
                               const std::function<CompiledGrammarSpec()>& build,
                               std::string_view close, std::string_view continuation,
                               std::unique_ptr<GrammarStateConstraint> state) {
    const std::string key =
        "model:" + std::to_string(close.size()) + ":" + std::string(close) + std::string(identity);
    xgrammar::CompilationCacheAccess access;
    auto compiled = impl_->compiler.CompileCachedGrammar(
        key,
        [&] {
            auto spec = build(); if (!spec.valid()) throw std::invalid_argument("empty CompiledGrammarSpec"); auto grammar = spec.impl_->grammar;
            return close.empty() ? grammar
                                 : xgrammar::Grammar::Concat({reasoning_prefix(close), grammar});
        },
        &access);
    auto session = std::make_unique<GrammarSession::Impl>(impl_->vocabulary);
    session->matcher.emplace(compiled);
    session->observed.cache = cache_access(access);
    session->state          = std::move(state);
    if (!continuation.empty()) {
        if (!session->matcher->AcceptString(std::string(continuation)) ||
            (session->state && !session->state->accept(continuation)))
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "assistant continuation is not a prefix of the tool constraint");
        if (session->state) session->state->confirm();
    }
    return std::unique_ptr<GrammarSession>(new GrammarSession(std::move(session)));
}

CompiledGrammarSpec GrammarCompiler::build_constraint(const OutputConstraint& constraint) const {
    const auto wrap = [](xgrammar::Grammar g) {
        return CompiledGrammarSpec(std::make_unique<CompiledGrammarSpec::Impl>(std::move(g)));
    };
    const auto error_kind = constraint_error_kind(constraint.kind);
    try {
        auto choices = constraint.choices;
        if (constraint.kind == OutputConstraintKind::Choice) {
            if (!constraint.source.empty())
                throw std::invalid_argument("choice uses literal alternatives, not source text");
            std::sort(choices.begin(), choices.end());
            choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
        } else if (!choices.empty()) {
            throw std::invalid_argument("literal alternatives require a choice constraint");
        }
        if (constraint.kind == OutputConstraintKind::Grammar) {
            auto parsed = xgrammar::Grammar::FromEBNF(constraint.source, "root");
            validate(parsed, impl_->vocab, impl_->eos);
            return wrap(std::move(parsed));
        }
        if (constraint.kind == OutputConstraintKind::Choice) {
            return wrap(choice_grammar(choices));
        }
        if (constraint.kind == OutputConstraintKind::Regex) {
            validate_utf8(constraint.source);
            return wrap(xgrammar::GrammarNormalizer::Apply(
                ScalarRegex().Apply(xgrammar::Grammar::FromRegex(
                    xgrammar::NormalizeRegexPattern(constraint.source, true)))));
        }
        return wrap(build_json_grammar(constraint));
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        RequestErrorKind kind = RequestErrorKind::InvalidJsonSchema;
        if (error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema)
            kind = RequestErrorKind::UnsupportedJsonSchema;
        else if (error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema)
            kind = RequestErrorKind::UnsatisfiableJsonSchema;
        throw RequestError(kind,
                           std::string(error.what()) + " at " +
                               (error.pointer.empty() ? "/" : error.pointer),
                           error.pointer);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(error_kind, error.what());
    } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
        throw RequestError(error_kind, error.what());
    }
}

std::unique_ptr<GrammarSession> GrammarCompiler::compile(const OutputConstraint& constraint,
                                                         std::string_view close,
                                                         std::string_view continuation) {
    const auto error_kind = constraint_error_kind(constraint.kind);
    try {
        auto choices = constraint.choices;
        if (constraint.kind == OutputConstraintKind::Choice) {
            if (!constraint.source.empty())
                throw std::invalid_argument("choice uses literal alternatives, not source text");
            std::sort(choices.begin(), choices.end());
            choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
        } else if (!choices.empty()) {
            throw std::invalid_argument("literal alternatives require a choice constraint");
        }
        std::string key = std::to_string(static_cast<int>(constraint.kind)) + ":" +
                          std::to_string(close.size()) + ":" + std::string(close) +
                          constraint.source;
        for (const auto& value : choices) key += std::to_string(value.size()) + ":" + value;
        xgrammar::CompilationCacheAccess access;
        auto compiled = impl_->compiler.CompileCachedGrammar(
            key,
            [&] {
                auto grammar = build_constraint(constraint).impl_->grammar;
                if (!close.empty())
                    grammar = xgrammar::Grammar::Concat({reasoning_prefix(close), grammar});
                return grammar;
            },
            &access);
        auto session = std::make_unique<GrammarSession::Impl>(impl_->vocabulary);
        session->matcher.emplace(compiled);
        session->observed.cache = cache_access(access);
        if (!continuation.empty() && !session->matcher->AcceptString(std::string(continuation))) {
            throw std::invalid_argument("assistant continuation is not a prefix of the grammar");
        }
        return std::unique_ptr<GrammarSession>(new GrammarSession(std::move(session)));
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        RequestErrorKind kind = RequestErrorKind::InvalidJsonSchema;
        if (error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema)
            kind = RequestErrorKind::UnsupportedJsonSchema;
        else if (error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema)
            kind = RequestErrorKind::UnsatisfiableJsonSchema;
        throw RequestError(kind,
                           std::string(error.what()) + " at " +
                               (error.pointer.empty() ? "/" : error.pointer),
                           error.pointer);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(error_kind, error.what());
    } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
        throw RequestError(error_kind, error.what());
    }
}

GrammarSession::GrammarSession(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

GrammarSession::~GrammarSession()                                    = default;
GrammarSession::GrammarSession(GrammarSession&&) noexcept            = default;
GrammarSession& GrammarSession::operator=(GrammarSession&&) noexcept = default;

std::size_t GrammarSession::mask_words() const noexcept { return impl_->words; }

MaskFillResult GrammarSession::fill_masks_ex(std::span<const TokenId> drafts,
                                             std::span<std::uint32_t> words) {
    if (drafts.size() >= 32 || impl_->tentative ||
        words.size() != (drafts.size() + 1) * impl_->words) {
        throw std::logic_error("invalid grammar lookahead transaction");
    }
    WorkTimer timer(impl_->observed.timings_collected, impl_->observed.mask_seconds);
    bool reachable = true;
    MaskFillResult result{};
    try {
        for (std::size_t position = 0; position <= drafts.size(); ++position) {
            auto mask = words.subspan(position * impl_->words, impl_->words);
            if (reachable && !impl_->terminated()) {
                const bool restricted = impl_->fill(mask);
                ++impl_->observed.mask_positions;
                if (restricted) {
                    result.active_mask |= (1u << position);
                    if (std::all_of(mask.begin(), mask.end(), [](auto word) { return word == 0; })) {
                        result.dead_mask |= 1u << position;
                        reachable = false;
                        mask[0]   = 1;
                    }
                }
            } else {
                if (position == 0 && impl_->terminated()) {
                    result.terminated_base = true;
                    result.dead_mask |= 1u;
                }
                result.active_mask |= (1u << position);
                std::fill(mask.begin(), mask.end(), 0);
                mask[0] = 1;
            }
            if (position == drafts.size()) { break; }
            const auto draft = drafts[position];
            if (!reachable) continue;
            // An ordinary draft mismatch (including a forced close) shortens verification.
            // Only a state rejection after passing the mask is a constraint failure.
            if ((result.active_mask & (1u << position)) &&
                (draft < 0 || draft >= impl_->vocabulary ||
                 !(mask[draft / 32] & (1u << (draft % 32))))) {
                reachable = false;
                continue;
            }
            const auto status = impl_->advance(draft);
            reachable         = status == GrammarAcceptStatus::Ok;
            if (status == GrammarAcceptStatus::StateViolation) {
                result.state_violated = true;
                result.dead_mask |= (1u << position);
            }
        }
    } catch (...) {
        impl_->rollback();
        throw;
    }
    std::uint32_t eff_drafts = static_cast<std::uint32_t>(impl_->tentative);
    impl_->rollback();
    // Verification uploads all positions together when any position is restricted.
    // Leave a fully inactive standalone batch untouched.
    if (!impl_->matcher && result.active_mask) {
        for (std::size_t p = 0; p <= drafts.size(); ++p)
            if (!(result.active_mask & (1u << p)))
                impl_->allow_all(words.subspan(p * impl_->words, impl_->words));
    }
    for (std::uint32_t d = 1; d <= eff_drafts; ++d) {
        if ((result.dead_mask & (1u << d)) != 0u) {
            eff_drafts = d - 1;
            break;
        }
    }
    result.valid_drafts = eff_drafts;
    return result;
}

std::uint32_t GrammarSession::masks(std::span<const TokenId> drafts,
                                    std::span<std::uint32_t> words) {
    const auto result = fill_masks_ex(drafts, words);
    // This interface has no active_mask, so materialize unrestricted positions too.
    if (!impl_->matcher && !result.active_mask)
        for (std::size_t p = 0; p <= drafts.size(); ++p)
            impl_->allow_all(words.subspan(p * impl_->words, impl_->words));
    return result.dead_mask;
}

std::vector<MaskFillResult> fill_grammar_masks_batch(std::span<const GrammarBatchItem> items,
                                                     TaskPool* pool) {
    std::vector<MaskFillResult> out(items.size());
    if (items.empty()) return out;
    if (!pool || items.size() == 1) {
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (items[i].session) {
                try {
                    out[i] = items[i].session->fill_masks_ex(items[i].drafts, items[i].words);
                } catch (...) {
                    out[i].state_violated = true;
                    out[i].dead_mask |= 1u;
                }
            }
        }
        return out;
    }

    std::size_t remaining = 0;
    std::mutex done_mu;
    std::condition_variable done_cv;
    std::exception_ptr enqueue_error;

    // Maintain remaining strictly under done_mu so workers never touch done_mu/done_cv
    // after the main thread wakes and destroys stack locals, and isolate per-item faults.
    for (std::size_t i = 0; i < items.size(); ++i) {
        {
            std::lock_guard lk(done_mu);
            ++remaining;
        }
        try {
            pool->enqueue([&, i]() {
                try {
                    if (items[i].session) {
                        out[i] = items[i].session->fill_masks_ex(items[i].drafts, items[i].words);
                    }
                } catch (...) {
                    out[i].state_violated = true;
                    out[i].dead_mask |= 1u;
                }
                std::lock_guard lk(done_mu);
                if (--remaining == 0) done_cv.notify_one();
            });
        } catch (...) {
            enqueue_error = std::current_exception();
            std::lock_guard lk(done_mu);
            if (--remaining == 0) done_cv.notify_one();
            break;
        }
    }
    {
        std::unique_lock lk(done_mu);
        done_cv.wait(lk, [&]() { return remaining == 0; });
    }
    if (enqueue_error) std::rethrow_exception(enqueue_error);
    return out;
}

bool GrammarSession::is_terminated() const noexcept { return impl_->terminated(); }

GrammarAcceptStatus GrammarSession::try_accept(std::int32_t token) noexcept {
    return try_accept(std::span(&token, 1));
}

GrammarAcceptStatus GrammarSession::try_accept(std::span<const std::int32_t> tokens) noexcept {
    try {
        WorkTimer timer(impl_->observed.timings_collected, impl_->observed.matcher_seconds);
        for (const auto token : tokens) {
            const auto status = impl_->advance(token);
            if (status != GrammarAcceptStatus::Ok) {
                discard();
                return status;
            }
        }
        return GrammarAcceptStatus::Ok;
    } catch (...) {
        try {
            discard();
        } catch (...) {}
        return GrammarAcceptStatus::StateViolation;
    }
}

void GrammarSession::accept(std::int32_t token) { accept(std::span(&token, 1)); }

void GrammarSession::accept(std::span<const std::int32_t> tokens) {
    const auto status = try_accept(tokens);
    if (status == GrammarAcceptStatus::Ok) return;
    if (status == GrammarAcceptStatus::StateViolation)
        throw std::logic_error("selected token violates the request grammar state");
    throw std::logic_error("selected token violates the request grammar");
}

void GrammarSession::observe(bool timings, double prepare_seconds) noexcept {
    impl_->observed.timings_collected = timings;
    impl_->observed.prepare_seconds   = timings ? prepare_seconds : 0.0;
}

void GrammarSession::uploaded(std::size_t bytes) noexcept {
    impl_->observed.mask_upload_bytes += bytes;
}

ConstraintObservation GrammarSession::observation() const {
    if (impl_->tentative) throw std::logic_error("cannot publish tentative grammar state");
    auto result       = impl_->observed;
    result.terminated = impl_->terminated();
    result.complete   = impl_->matcher ? result.terminated || impl_->matcher->IsCompleted()
                                       : impl_->budget->complete();
    return result;
}

void GrammarSession::confirm() noexcept {
    impl_->tentative = 0;
    if (impl_->state) impl_->state->confirm();
    if (impl_->budget) impl_->budget->confirm();
}

void GrammarSession::discard() {
    WorkTimer timer(impl_->observed.timings_collected, impl_->observed.matcher_seconds);
    impl_->rollback();
}

void GrammarSession::attach_thinking_budget(std::uint32_t budget, std::string_view reasoning_close,
                                            std::vector<TokenId> close_tokens) {
    if (!budget || reasoning_close.empty() || close_tokens.empty() ||
        std::ranges::any_of(close_tokens,
                            [&](TokenId id) { return id < 0 || id >= impl_->vocabulary; }))
        throw RequestError(
            RequestErrorKind::ThinkingBudgetCapacityInsufficient,
            "thinking budget requires a positive limit and valid reasoning close tokens");
    impl_->budget =
        std::make_unique<ThinkingBudget>(budget, reasoning_close, std::move(close_tokens));
}

std::unique_ptr<GrammarSession>
GrammarCompiler::compile_thinking_budget(std::uint32_t budget, std::string_view reasoning_close,
                                         std::vector<TokenId> close_tokens) {
    auto session = std::unique_ptr<GrammarSession>(
        new GrammarSession(std::make_unique<GrammarSession::Impl>(impl_->vocabulary)));
    session->attach_thinking_budget(budget, reasoning_close, std::move(close_tokens));
    return session;
}

struct CompiledGrammarSpecBridge {
    static CompiledGrammarSpec wrap(xgrammar::Grammar g) {
        return CompiledGrammarSpec(std::make_unique<CompiledGrammarSpec::Impl>(std::move(g)));
    }
};

namespace detail {

CompiledGrammarSpec wrap_xgrammar(xgrammar::Grammar g) {
    return CompiledGrammarSpecBridge::wrap(std::move(g));
}

xgrammar::Grammar build_json_xgrammar(const OutputConstraint& constraint) {
    return build_json_grammar(constraint);
}

} // namespace detail

} // namespace ninfer::text
