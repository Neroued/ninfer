#pragma once

#include "ninfer/obs/types.h"
#include "ninfer/text/constraint.h"
#include "ninfer/types.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::protocol {

enum class ApiFormat : std::uint8_t {
    OpenAiChat,
    OpenAiCompletions,
    OpenAiResponses,
    AnthropicMessages,
};

enum class ToolChoiceMode : std::uint8_t {
    Auto,
    None,
    Required,
};

enum class ToolStrictLevel : std::uint8_t {
    Auto,
    Function,
    Parameter,
};

struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    // When set, restricts callable tools to this subset (Specific=[name], allowed_tools=[...]).
    std::optional<std::vector<std::string>> allowed_names{};
    // False when parallel_tool_calls=false, Anthropic disable_parallel_tool_use=true, or specific
    // OpenAI tool.
    bool parallel = true;

    [[nodiscard]] bool operator==(const ToolChoice&) const = default;
};

struct MediaRef {
    std::string kind; // "image", "video", "audio"
    std::string uri;  // URL or data: URI (hashed only in pure-CPU frontends; never decoded)
};

struct ToolCallRecord {
    std::string id;
    std::string name;
    std::string arguments_json;
    std::string wire_namespace{};
    std::string wire_name{};
    // An interrupted generation may carry a committed JSON prefix, never executable input.
    bool incomplete = false;
};

struct ContentPart {
    enum class Kind : std::uint8_t { Text, Media };
    Kind kind = Kind::Text;
    std::string text;
    std::size_t media_index = 0; // Index into ChatMessage::media when kind == Media

    [[nodiscard]] bool operator==(const ContentPart&) const = default;
};

struct ChatMessage {
    std::string role{};
    std::string content{};
    std::string reasoning_content{};
    std::vector<MediaRef> media{};
    std::vector<ContentPart> parts{};
    std::string tool_call_id{};
    std::string name{};
    std::vector<ToolCallRecord> tool_calls{};
    bool tool_result_is_error = false;

    [[nodiscard]] bool has_media() const noexcept { return !media.empty(); }
};

enum class ToolPromptField : std::uint8_t {
    Name,
    Description,
    Parameters,
    Strict,
    InputExamples,
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json;
    bool strict          = false;
    bool has_description = false;
    bool has_parameters  = false;
    bool has_strict      = false;
    std::optional<std::string> input_examples_json{};
    // Received non-null prompt field order; empty falls back to canonical non-synthetic projection.
    std::vector<ToolPromptField> prompt_fields{};
    // Optional wire identity for Responses namespaced tools (reversible internal name <-> wire).
    std::string wire_namespace{};
    std::string wire_name{};
};

struct SamplingParams {
    // Preserve omission until the rendered prompt establishes the reasoning mode.
    std::optional<float> temperature{};
    std::optional<std::int32_t> top_k{};
    std::optional<float> top_p{};
    std::optional<float> min_p{};
    std::optional<float> presence_penalty{};
    std::optional<float> frequency_penalty{};
    float repetition_penalty   = 1.0f;
    std::optional<std::uint32_t> max_tokens{};
    std::uint32_t min_tokens   = 0;
    bool ignore_eos            = false;
    bool return_logprobs       = false;
    std::uint32_t top_logprobs = 0;
    std::optional<std::int64_t> seed{};
    std::vector<std::string> stop_strings{};
};

// One normalized Responses item. Assistant items may merge into one model turn.
struct ResponseInputItem {
    std::string id;
    std::string json_utf8;
};

// Only template kwargs accept the model-native spelling. Public effort fields stay strict.
constexpr std::string_view canonical_effort(std::string_view value) noexcept {
    return value == "off" ? "none" : value;
}

struct AudioOutputConfig {
    bool enabled = false;
    std::string voice{};
    std::string format = "wav"; // "wav" | "pcm16"
};

struct AudioOutputPayload {
    std::string id;
    std::string data_base64;
    std::string transcript;
    std::int64_t expires_at = 0;
};

struct CanonicalRequest {
    bool require_exact_swa = false;
    ApiFormat api = ApiFormat::OpenAiChat;
    std::string model;
    std::string request_id;
    bool stream        = false;
    bool include_usage = false;
    AudioOutputConfig audio_output{};
    std::optional<bool> enable_thinking{};
    std::optional<bool> preserve_thinking{};
    std::optional<std::string> reasoning_effort{};
    std::string chat_template_kwargs_json{};
    bool continue_final_message = false;
    std::optional<bool> add_generation_prompt{};
    bool store_response = true;
    std::vector<ChatMessage> messages{};
    std::string raw_prompt;
    std::vector<TokenId> raw_prompt_tokens{};
    std::vector<ToolDefinition> tools{};
    ToolChoice tool_choice{};
    std::optional<ToolStrictLevel> tool_constraints{};
    std::optional<text::OutputConstraint> constraint{};
    SamplingParams sampling{};
    std::optional<std::string> previous_response_id{};
    std::vector<ResponseInputItem> input_items{};
    std::optional<std::uint32_t> thinking_budget{};
    // Request-scoped Responses instructions (never persisted into durable conversation history).
    std::optional<std::string> instructions{};
    std::optional<std::string> metadata_json{};
    std::string raw_tools_json{};
};

struct UsageStats {
    std::uint32_t prompt_tokens     = 0;
    std::uint32_t completion_tokens = 0;
    std::uint32_t reasoning_tokens  = 0;
    std::uint32_t cached_tokens     = 0;
};

struct ToolCallDelta {
    std::uint32_t index = 0;
    std::string id;
    std::string name;
    std::string arguments_delta;
    bool is_start = false;
    bool is_end   = false;
    std::string wire_namespace{};
    std::string wire_name{};
};

struct TopLogprobEntry {
    std::string token;
    float logprob = 0.0f;
    std::vector<std::uint8_t> bytes{};
};

struct TokenLogprobEntry {
    std::string token;
    float logprob = 0.0f;
    std::vector<std::uint8_t> bytes{};
    std::vector<TopLogprobEntry> top_logprobs{};
};

struct CanonicalStreamDelta {
    bool is_first_chunk = false;
    std::string content_delta;
    std::string reasoning_delta;
    std::optional<ToolCallDelta> tool_delta{};
    std::optional<AudioOutputPayload> audio_delta{};
    std::vector<TokenLogprobEntry> logprobs{};
    std::optional<std::string> finish_reason{};
    std::optional<UsageStats> usage{};
    std::optional<obs::RequestRecord> metrics{};
};

struct ResponseOutputItem {
    enum class Kind { Reasoning, Message, FunctionCall };
    Kind kind;
    std::string id;
    ToolCallRecord call{};
    bool completed = false;
};

struct CanonicalCompletion {
    std::string response_id;
    std::string model;
    std::int64_t created_ts = 0;
    std::string content;
    std::string reasoning;
    std::vector<ToolCallRecord> tool_calls{};
    std::optional<AudioOutputPayload> audio{};
    std::vector<TokenLogprobEntry> logprobs{};
    std::string finish_reason = "stop";
    std::string stop_sequence{};
    UsageStats usage{};
    std::optional<obs::RequestRecord> metrics{};
    std::string thinking_signature{};
    std::optional<std::string> instructions{};
    std::optional<std::string> previous_response_id{};
    bool store_response = true;
    std::optional<std::string> metadata_json{};
    std::optional<std::string> reasoning_effort{};
    std::vector<ToolDefinition> tools{};
    ToolChoice tool_choice{};
    std::optional<std::uint32_t> max_output_tokens{};
};

// Compact UTF-8 byte record stored for OpenAI /v1/responses state (3-5x smaller than DOM trees).
struct StoredResponseRecord {
    std::string response_id;
    std::string model;
    std::string compact_json_utf8;
    std::vector<ChatMessage> conversation_history{};
    std::vector<ResponseInputItem> input_items{};
    std::optional<bool> preserve_thinking{};
    std::optional<bool> enable_thinking{};
    std::optional<std::string> reasoning_effort{};
};

class ResponseStateStore {
public:
    virtual ~ResponseStateStore() = default;

    virtual void put(StoredResponseRecord record)                                            = 0;
    [[nodiscard]] virtual std::optional<StoredResponseRecord> get(std::string_view id) const = 0;
    virtual bool erase(std::string_view id)                                                  = 0;
    [[nodiscard]] virtual std::size_t size() const noexcept                                  = 0;
};

class InMemoryResponseStore final : public ResponseStateStore {
public:
    explicit InMemoryResponseStore(std::size_t max_entries = 4096,
                                   std::size_t max_bytes   = std::size_t{64} * 1024 * 1024,
                                   std::chrono::seconds ttl = std::chrono::seconds{3600});
    ~InMemoryResponseStore() override;

    void put(StoredResponseRecord record) override;
    [[nodiscard]] std::optional<StoredResponseRecord> get(std::string_view id) const override;
    bool erase(std::string_view id) override;
    [[nodiscard]] std::size_t size() const noexcept override;
    [[nodiscard]] std::size_t approx_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::protocol
