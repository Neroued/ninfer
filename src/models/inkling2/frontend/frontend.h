#pragma once

#include "models/common/frontend/output_session.h"
#include "models/common/frontend/prompt.h"
#include "ninfer/types.h"
#include "runtime/contract/recovery.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2 {
struct FrontendResources;
struct PreparedPromptData;
class PreparedPromptAccess;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;
    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    [[nodiscard]] runtime::PrefixKey prefix_key(std::uint32_t frontier,
                                                std::uint32_t domain = 0) const;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;
    friend class Frontend;
    friend class PreparedPromptAccess;
};

class Frontend {
public:
    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> tokens,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const noexcept;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] std::shared_ptr<const void> identity() const noexcept;
    [[nodiscard]] SamplingPreset sampling_for(const PreparedPrompt& prompt) const;
    [[nodiscard]] models::frontend::OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& stop,
                        const OutputOptions& output, const ThinkingControlOptions& thinking,
                        const std::optional<OutputConstraint>& constraint,
                        const ToolChoice& choice) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;

private:
    class Impl;

    explicit Frontend(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}

    std::shared_ptr<const Impl> impl_;
    friend Frontend make_frontend(const FrontendResources&, models::frontend::FrontendOptions);
};

Frontend make_frontend(const FrontendResources& resources,
                       models::frontend::FrontendOptions options);

} // namespace ninfer::models::inkling2
