#pragma once

#include "ninfer/context/store.h"
#include "ninfer/hash.h"
#include "ninfer/protocol/types.h"
#include "ninfer/text/constraint.h"
#include "ninfer/text/tokenizer.h"
#include "ninfer/types.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::frontend {

struct PreparedPrompt {
    std::string rendered_prompt;
    std::vector<TokenId> token_ids{};
    std::vector<context::MultimodalTag> mm_tags{};
    std::vector<protocol::MediaRef> media_refs{};
    std::uint64_t namespace_id = 0;
    std::optional<OutputConstraint> constraint{};
    std::string reasoning_close;
    std::string continuation;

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

    [[nodiscard]] bool stopped() const noexcept { return stopped_; }

    [[nodiscard]] std::string_view matched_stop() const noexcept { return matched_; }

private:
    std::vector<std::string> stops_;
    std::size_t max_stop_len_ = 0;
    std::string pending_;
    bool stopped_ = false;
    std::string matched_;
};

// Pure-CPU multimodal content fingerprint (XXH3_128bits over canonical kind + URI; zero decoding).
[[nodiscard]] Hash128 hash_media_ref(const protocol::MediaRef& ref) noexcept;
[[nodiscard]] std::vector<context::MultimodalTag>
build_multimodal_tags(std::span<const protocol::MediaRef> refs, std::uint32_t block_index = 0);

// Incremental per-request output decoder: separates reasoning, content, tool calls, and stops.
class StreamingOutputDecoder {
public:
    virtual ~StreamingOutputDecoder() = default;

    [[nodiscard]] virtual std::vector<protocol::CanonicalStreamDelta>
    feed_tokens(std::span<const TokenId> tokens) = 0;

    [[nodiscard]] virtual std::vector<protocol::CanonicalStreamDelta>
    feed_text(std::string_view text) = 0;

    [[nodiscard]] virtual std::vector<protocol::CanonicalStreamDelta> finish() = 0;

    [[nodiscard]] virtual bool stopped_by_stop_string() const noexcept              = 0;
    [[nodiscard]] virtual std::string_view matched_stop_string() const noexcept     = 0;
    [[nodiscard]] virtual const std::string& accumulated_content() const noexcept   = 0;
    [[nodiscard]] virtual const std::string& accumulated_reasoning() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<protocol::ToolCallRecord>&
    completed_tool_calls() const noexcept = 0;
};

// 100% pure-CPU, zero-media text frontend shared by ninfer-serve and ninfer-router.
class TextFrontend {
public:
    virtual ~TextFrontend() = default;

    [[nodiscard]] virtual std::string_view family_name() const noexcept = 0;
    [[nodiscard]] virtual std::string_view model_id() const noexcept    = 0;

    [[nodiscard]] virtual PreparedPrompt
    prepare_prompt(const protocol::CanonicalRequest& request) const = 0;

    [[nodiscard]] virtual std::unique_ptr<StreamingOutputDecoder>
    create_output_decoder(const protocol::CanonicalRequest& request) const = 0;
};

struct TextFrontendConfig {
    std::string model_id;
    // Optional real BPE tokenizer; when null, falls back to deterministic UTF-8 byte tokens
    // (0..255).
    std::shared_ptr<const text::Tokenizer> tokenizer{};
    // Optional custom Jinja chat template; empty uses the family's canonical template.
    std::string chat_template_source;
    std::uint32_t block_tokens       = 64;
    std::uint64_t cache_namespace_id = 0;
    std::vector<TokenId> eos_token_ids{256};
};

[[nodiscard]] std::unique_ptr<TextFrontend> make_generic_text_frontend(TextFrontendConfig cfg);
[[nodiscard]] std::unique_ptr<TextFrontend> make_qwen_text_frontend(TextFrontendConfig cfg);

} // namespace ninfer::frontend
