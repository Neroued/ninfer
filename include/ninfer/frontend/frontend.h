#pragma once

#include "ninfer/context/store.h"
#include "ninfer/frontend/tool_contract.h"
#include "ninfer/hash.h"
#include "ninfer/protocol/types.h"
#include "ninfer/sampling_defaults.h"
#include "ninfer/text/byte_span.h"
#include "ninfer/text/constraint.h"
#include "ninfer/text/tokenizer.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::frontend {

struct PrepareOptions {
    // When true and the request has media, skip dummy placeholder tokenization so L2
    // MultimodalPreprocessor performs single-pass literal_spans-protected segmented tokenization.
    bool defer_multimodal_tokenization = false;
    ModelSamplingDefaults sampling_defaults{};
    // 0 = unlimited (for token counting). Generation passes max_context + 1 to stop early.
    std::size_t max_prompt_tokens = 0;
};

struct MediaPlaceholderSpan {
    std::size_t byte_begin  = 0; // Start of <|image_pad|> or <|video_pad|> inside rendered_prompt
    std::size_t byte_end    = 0; // End of <|image_pad|> or <|video_pad|> inside rendered_prompt
    std::size_t media_index = 0; // Index into PreparedPrompt::media_refs
    bool is_video           = false;
};

struct SemanticBoundary {
    std::uint32_t token_offset = 0;
    std::string role;
    bool is_system_or_tools_end = false;
};

struct PreparedPrompt {
    std::string rendered_prompt;
    std::vector<TokenId> token_ids{};
    std::vector<context::MultimodalTag> mm_tags{};
    std::vector<protocol::MediaRef> media_refs{};
    std::vector<text::ByteSpan> literal_spans{};
    // Byte offsets where tokenization restarts, including between adjacent data parts.
    std::vector<std::size_t> segment_boundaries{};
    std::vector<MediaPlaceholderSpan> media_placeholders{};
    // Byte boundaries aligned with semantic_boundary_roles (used for deferred multimodal expansion).
    std::vector<std::size_t> semantic_byte_boundaries{};
    std::vector<std::string> semantic_boundary_roles{};
    std::optional<std::size_t> rewrite_recovery_boundary_index{};
    std::vector<SemanticBoundary> semantic_boundaries{};
    // Last unrewritten message token boundary when multi-turn history strips earlier <think> blocks.
    std::optional<std::uint32_t> rewrite_recovery_frontier{};
    std::shared_ptr<const ToolCallOutputContract> tool_contract{};
    std::uint64_t namespace_id = 0;
    std::optional<OutputConstraint> constraint{};
    std::string reasoning_close;
    std::string continuation;
    bool starts_in_reasoning       = false;
    bool tokenized                 = true;
    SamplingPreset sampling_defaults{};
    std::optional<std::uint32_t> thinking_budget{};
    std::vector<TokenId> reasoning_close_tokens{};
    // True when tokenization stopped early because prompt exceeded PrepareOptions::max_prompt_tokens.
    bool truncated_prompt_budget = false;

    [[nodiscard]] bool has_multimodal() const noexcept { return !media_refs.empty(); }
};

struct StopMatchResult {
    std::string emit_text;
    bool stopped = false;
    std::string matched_stop;
};

// Incremental UTF-8-safe sliding tail matcher that holds back ambiguous stop prefixes.
class StopStringMatcher {
public:
    explicit StopStringMatcher(std::vector<std::string> stop_strings = {});

    [[nodiscard]] StopMatchResult feed(std::string_view text);
    [[nodiscard]] std::string flush();

    [[nodiscard]] bool empty() const noexcept { return stops_.empty(); }
    [[nodiscard]] bool stopped() const noexcept { return stopped_; }

    [[nodiscard]] std::string_view matched_stop() const noexcept { return matched_; }

private:
    std::vector<std::string> stops_;
    std::size_t max_stop_len_ = 0;
    std::string pending_;
    bool stopped_ = false;
    std::string matched_;
};

// Router affinity hint only. Execution-side caches must identify the bytes read by the model.
[[nodiscard]] Hash128 hash_media_ref(const protocol::MediaRef& ref) noexcept;
[[nodiscard]] std::vector<context::MultimodalTag>
build_multimodal_tags(std::span<const protocol::MediaRef> refs, std::uint32_t block_index = 0);

void validate_output_stops(const protocol::CanonicalRequest& request, bool constrained_tools);

enum class ToolOutputStatus : std::uint8_t { Ok, Incomplete, Malformed };

// Incremental per-request output decoder: separates reasoning, content, tool calls, and stops.
class StreamingOutputDecoder {
public:
    virtual ~StreamingOutputDecoder() = default;

    [[nodiscard]] virtual std::vector<protocol::CanonicalStreamDelta>
    feed_tokens(std::span<const TokenId> tokens) = 0;

    [[nodiscard]] virtual std::vector<protocol::CanonicalStreamDelta>
    feed_text(std::string_view text) = 0;

    [[nodiscard]] virtual std::vector<protocol::CanonicalStreamDelta> finish() = 0;
    // A length bound or client stop can interrupt a valid call. A model EOS cannot.
    [[nodiscard]] virtual std::vector<protocol::CanonicalStreamDelta>
    finish_for_response(bool /*interrupted*/) {
        return finish();
    }

    [[nodiscard]] virtual bool stopped_by_stop_string() const noexcept              = 0;
    [[nodiscard]] virtual std::string_view matched_stop_string() const noexcept     = 0;
    [[nodiscard]] virtual const std::string& accumulated_content() const noexcept   = 0;
    [[nodiscard]] virtual const std::string& accumulated_reasoning() const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t reasoning_tokens() const noexcept { return 0U; }

    // finish() retains only complete calls. finish_for_response() also publishes a final
    // interrupted record with incomplete=true and no end delta.
    [[nodiscard]] virtual const std::vector<protocol::ToolCallRecord>&
    completed_tool_calls() const noexcept = 0;

    [[nodiscard]] virtual std::size_t schema_mismatch_arguments() const noexcept { return 0; }
    [[nodiscard]] virtual ToolOutputStatus tool_output_status() const noexcept {
        return ToolOutputStatus::Ok;
    }
};

// 100% pure-CPU, zero-media text frontend shared by ninfer-serve and ninfer-router.
class TextFrontend {
public:
    virtual ~TextFrontend() = default;

    [[nodiscard]] virtual std::string_view family_name() const noexcept = 0;
    [[nodiscard]] virtual std::string_view model_id() const noexcept    = 0;

    [[nodiscard]] virtual PreparedPrompt
    prepare_prompt(const protocol::CanonicalRequest& request,
                   const PrepareOptions& options = {}) const = 0;

    [[nodiscard]] virtual std::unique_ptr<StreamingOutputDecoder>
    create_output_decoder(const protocol::CanonicalRequest& request,
                          const PreparedPrompt* prepared = nullptr) const = 0;

    // Decodes a single token ID into its raw vocabulary bytes (for OpenAI logprobs token/bytes).
    [[nodiscard]] virtual std::string decode_token_bytes(TokenId id) const {
        if (id >= 0 && id < 256) { return std::string(1, static_cast<char>(id)); }
        return {};
    }
};

struct TextFrontendConfig {
    std::string model_id;
    // Optional real BPE tokenizer; when null, falls back to deterministic UTF-8 byte tokens
    // (0..255).
    std::shared_ptr<const text::Tokenizer> tokenizer{};
    std::string tokenizer_config_json;
    // Optional custom Jinja chat template; empty uses the family's canonical template.
    std::string chat_template_source;
    // Optional server-level JSON object merged as defaults into chat_template_kwargs.
    std::string default_chat_template_kwargs_json;
    protocol::ToolStrictLevel tool_strict_level = protocol::ToolStrictLevel::Auto;
    // Optional explicit default model stop strings; empty derives from tokenizer EOS tokens.
    std::vector<std::string> stop_strings{};
    std::uint32_t block_tokens       = 64;
    std::uint64_t cache_namespace_id = 0;
    std::vector<TokenId> eos_token_ids{256};
};

class FrontendFactory {
public:
    virtual ~FrontendFactory() = default;
    [[nodiscard]] virtual std::string_view family_name() const noexcept = 0;
    [[nodiscard]] virtual std::span<const std::string_view>
    visible_added_tokens(std::string_view tokenizer_config_json) const = 0;
    [[nodiscard]] virtual std::unique_ptr<TextFrontend> create(TextFrontendConfig cfg) const = 0;
};

class FrontendRegistry {
public:
    static FrontendRegistry& instance();
    void register_factory(std::unique_ptr<FrontendFactory> factory);
    [[nodiscard]] const FrontendFactory& get(std::string_view family) const;

private:
    FrontendRegistry();
    std::map<std::string, std::unique_ptr<FrontendFactory>, std::less<>> factories_;
};

} // namespace ninfer::frontend
