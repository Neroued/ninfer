#pragma once

#include "ninfer/core/task_pool.h"
#include "ninfer/text/constraint.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::text {

[[nodiscard]] RequestErrorKind constraint_error_kind(OutputConstraintKind kind);

// Opaque grammar specification handle (keeps third-party grammar types private to src/text/).
class CompiledGrammarSpec {
public:
    CompiledGrammarSpec();
    ~CompiledGrammarSpec();
    CompiledGrammarSpec(CompiledGrammarSpec&&) noexcept;
    CompiledGrammarSpec& operator=(CompiledGrammarSpec&&) noexcept;
    CompiledGrammarSpec(const CompiledGrammarSpec&)            = delete;
    CompiledGrammarSpec& operator=(const CompiledGrammarSpec&) = delete;

    [[nodiscard]] bool valid() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit CompiledGrammarSpec(std::unique_ptr<Impl> impl) noexcept;
    friend class GrammarCompiler;
    friend struct CompiledGrammarSpecBridge;
};

// Shared raw token bytes and lazily built byte indexes. A session may outlive its compiler.
class GrammarVocabulary {
public:
    explicit GrammarVocabulary(std::vector<std::string> pieces);
    ~GrammarVocabulary();
    [[nodiscard]] const std::vector<std::string>& pieces() const noexcept;
    [[nodiscard]] const std::vector<TokenId>& containing(unsigned char byte) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// Model-owned state that can only narrow the static grammar's token set. Both states share the
// same lookahead/accept/confirm/discard transaction; this interface is not a public Engine API.
class GrammarStateConstraint {
public:
    virtual ~GrammarStateConstraint()                  = default;
    virtual void filter(std::span<std::uint32_t> mask) = 0;
    virtual bool accept(std::string_view bytes)        = 0;
    virtual void confirm() noexcept                    = 0;
    virtual void discard() noexcept                    = 0;
};

struct MaskFillResult {
    // Bit p is 1 if position p has zero allowed tokens (constraint dead end).
    std::uint32_t dead_mask = 0;
    // Bit p is 1 if position p actually restricts tokens (0 = all valid tokens allowed, skip mask!).
    std::uint32_t active_mask = 0;
    // Longest prefix [0..valid_drafts) of proposed drafts that are allowed, accepted, and lead to
    // non-dead subsequent positions. Safe upper bound for speculative verify extent (prevents GPU trap).
    std::uint32_t valid_drafts = 0;
    // True when the base matcher (position 0) is already terminated before masking.
    bool terminated_base = false;
    // True when a per-request grammar/state violation occurred during lookahead (never kills batch).
    bool state_violated = false;
};

enum class GrammarAcceptStatus : std::uint8_t {
    Ok,
    Terminated,
    GrammarViolation,
    StateViolation,
};

// One immutable vocabulary/compiler per model; one transactional matcher per request.
class GrammarSession {
public:
    ~GrammarSession();
    GrammarSession(GrammarSession&&) noexcept;
    GrammarSession& operator=(GrammarSession&&) noexcept;

    // Ready includes failed compilation. wait_ready rethrows the original exception.
    [[nodiscard]] bool is_ready() const noexcept;
    [[nodiscard]] bool has_error() const noexcept;
    [[nodiscard]] std::string error_message() const;
    void wait_ready() const;
    // Called once on completion or inline if already ready. A callback already
    // dispatched can outlive the session, so it must own its wakeup target.
    void set_ready_callback(std::function<void()> cb);
    void cancel() noexcept;

    [[nodiscard]] MaskFillResult fill_masks_ex(std::span<const TokenId> drafts,
                                               std::span<std::uint32_t> words);
    [[nodiscard]] std::uint32_t masks(std::span<const TokenId> drafts,
                                      std::span<std::uint32_t> words);
    [[nodiscard]] bool is_terminated() const noexcept;
    [[nodiscard]] GrammarAcceptStatus try_accept(TokenId token) noexcept;
    [[nodiscard]] GrammarAcceptStatus try_accept(std::span<const TokenId> tokens) noexcept;
    void accept(TokenId token);
    void accept(std::span<const TokenId> tokens);
    void confirm() noexcept;
    void discard();
    [[nodiscard]] std::size_t mask_words() const noexcept;
    void observe(bool timings, double prepare_seconds = 0.0) noexcept;
    void uploaded(std::size_t bytes) noexcept;
    [[nodiscard]] ConstraintObservation observation() const;
    // Forces `close_tokens` once `budget` reasoning tokens are consumed without `reasoning_close`.
    void attach_thinking_budget(std::uint32_t budget, std::string_view reasoning_close,
                                std::vector<TokenId> close_tokens);

private:
    class Impl;
    explicit GrammarSession(std::shared_ptr<Impl> impl);
    std::shared_ptr<Impl> impl_;
    friend class GrammarCompiler;
};

struct GrammarBatchItem {
    GrammarSession* session = nullptr;
    std::span<const TokenId> drafts{};
    std::span<std::uint32_t> words{};
};

// Fills grammar bitmasks for a batch of active sessions directly into caller-owned buffers.
// When pool != nullptr and items.size() > 1, fans out across TaskPool workers in parallel.
[[nodiscard]] std::vector<MaskFillResult>
fill_grammar_masks_batch(std::span<const GrammarBatchItem> items, TaskPool* pool = nullptr);

class GrammarCompiler {
public:
    // Empty entries explicitly identify forbidden/special IDs. EOS is supplied separately.
    GrammarCompiler(std::vector<std::string> vocabulary, std::vector<TokenId> eos,
                    std::size_t cache_bytes, std::uint32_t compiler_threads = 2);
    ~GrammarCompiler();
    [[nodiscard]] std::unique_ptr<GrammarSession> compile(const OutputConstraint& constraint,
                                                          std::string_view reasoning_close,
                                                          std::string_view continuation);
    // Validate on the calling thread. Only cold vocabulary compilation runs in
    // the background. Continuation prefixes are always checked synchronously.
    [[nodiscard]] std::unique_ptr<GrammarSession> compile_async(const OutputConstraint& constraint,
                                                                std::string_view reasoning_close,
                                                                std::string_view continuation);
    [[nodiscard]] CompiledGrammarSpec build_constraint(const OutputConstraint& constraint) const;
    // Model-owned composition, built only on a miss in the same bounded compiler cache.
    [[nodiscard]] std::unique_ptr<GrammarSession>
    compile_model(std::string_view identity, const std::function<CompiledGrammarSpec()>& build,
                  std::string_view reasoning_close, std::string_view continuation,
                  std::unique_ptr<GrammarStateConstraint> state = {});
    [[nodiscard]] std::unique_ptr<GrammarSession>
    compile_model_async(std::string_view identity,
                        const std::function<CompiledGrammarSpec()>& build,
                        std::string_view reasoning_close, std::string_view continuation,
                        std::unique_ptr<GrammarStateConstraint> state = {});
    [[nodiscard]] std::shared_ptr<const GrammarVocabulary> vocabulary() const;
    // Unconstrained session that only enforces thinking_budget closure (zero mask cost until hit).
    [[nodiscard]] std::unique_ptr<GrammarSession>
    compile_thinking_budget(std::uint32_t budget, std::string_view reasoning_close,
                            std::vector<TokenId> close_tokens);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::text
