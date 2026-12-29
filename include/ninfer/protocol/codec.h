#pragma once

#include "ninfer/protocol/types.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::protocol {

// Request parsers (all backed exclusively by ninfer::json / yyjson; throw RequestError on invalid
// input).
[[nodiscard]] CanonicalRequest parse_openai_chat_request(std::string_view body);
[[nodiscard]] CanonicalRequest parse_openai_completions_request(std::string_view body);
[[nodiscard]] CanonicalRequest
parse_openai_responses_request(std::string_view body, const ResponseStateStore* store = nullptr);
[[nodiscard]] CanonicalRequest parse_anthropic_messages_request(std::string_view body,
                                                                bool count_only = false);
struct ApiErrorResponse {
    int http_status = 500;
    std::string error_type;
    std::string code{};
    std::string message;
    std::string param{};
};

[[nodiscard]] ApiErrorResponse classify_request_error(const std::exception& error);
[[nodiscard]] std::string encode_api_error_json(ApiFormat api, const ApiErrorResponse& err,
                                                std::string_view request_id = {});
[[nodiscard]] std::string encode_request_error(const std::exception& error);
void validate_prompt_tokens(std::span<const TokenId> tokens, std::uint32_t vocab_size,
                            std::optional<TokenId> first_token = {});

[[nodiscard]] bool is_input_count_path(std::string_view path) noexcept;
[[nodiscard]] std::string encode_input_count(ApiFormat api, std::size_t tokens);

struct ResponseResourceReply {
    int status;
    std::string body;
};

void store_response(ResponseStateStore& store, const CanonicalRequest& request,
                    const CanonicalCompletion& comp,
                    std::span<const ResponseOutputItem> output = {});
[[nodiscard]] std::optional<ResponseResourceReply> response_resource(ResponseStateStore& store,
                                                                     std::string_view method,
                                                                     std::string_view path,
                                                                     std::string_view query);

// Zero-DOM SSE chunk formatters (append directly to caller's reusable scratch buffer).
void append_openai_chat_sse_chunk(std::string& out, std::string_view response_id,
                                  std::string_view model, std::int64_t created_ts,
                                  const CanonicalStreamDelta& delta);
void append_openai_sse_done(std::string& out);

void append_openai_completions_sse_chunk(std::string& out, std::string_view response_id,
                                         std::string_view model, std::int64_t created_ts,
                                         const CanonicalStreamDelta& delta);

void append_openai_responses_sse_created(std::string& out, std::string_view response_id,
                                         std::string_view model, std::int64_t created_ts);
[[nodiscard]] std::string encode_response_function_call(const ResponseOutputItem& item,
                                                        std::string_view status);
void append_openai_responses_sse_completed(std::string& out, const CanonicalCompletion& comp,
                                           std::span<const ResponseOutputItem> output,
                                           std::uint32_t sequence_number);

// Full Anthropic Messages SSE lifecycle (message_start -> content_block_start/delta/stop ->
// message_delta -> message_stop).
void append_anthropic_sse_start(std::string& out, std::string_view response_id,
                                std::string_view model, std::uint32_t input_tokens,
                                std::uint32_t cached_tokens = 0);
void append_anthropic_sse_block_start(std::string& out, std::uint32_t block_index,
                                      std::string_view block_type,
                                      std::string_view tool_id   = {},
                                      std::string_view tool_name = {});
void append_anthropic_sse_text_delta(std::string& out, std::uint32_t block_index,
                                     std::string_view text_delta);
void append_anthropic_sse_thinking_delta(std::string& out, std::uint32_t block_index,
                                         std::string_view thinking_delta);
void append_anthropic_sse_signature_delta(std::string& out, std::uint32_t block_index,
                                          std::string_view signature);
void append_anthropic_sse_input_json_delta(std::string& out, std::uint32_t block_index,
                                           std::string_view partial_json);
void append_anthropic_sse_block_stop(std::string& out, std::uint32_t block_index);
void append_anthropic_sse_stop(std::string& out, std::string_view stop_reason,
                               std::uint32_t output_tokens,
                               std::string_view stop_sequence = {},
                               const std::optional<obs::RequestRecord>& metrics = std::nullopt);

[[nodiscard]] std::string_view openai_finish_reason(const CanonicalCompletion& comp) noexcept;
[[nodiscard]] std::string_view map_anthropic_stop_reason(std::string_view canonical_reason,
                                                         bool has_tool_calls,
                                                         bool stopped_by_sequence = false) noexcept;

// Non-streaming JSON encoders (also zero-DOM via ninfer::json::Writer).
[[nodiscard]] std::string encode_openai_chat_response(const CanonicalCompletion& comp);
[[nodiscard]] std::string encode_openai_completions_response(const CanonicalCompletion& comp);
[[nodiscard]] std::string
encode_openai_responses_response(const CanonicalCompletion& comp,
                                 std::span<const ResponseOutputItem> output = {});
[[nodiscard]] std::string encode_anthropic_messages_response(const CanonicalCompletion& comp);
[[nodiscard]] std::string encode_completion_response(ApiFormat api, const CanonicalCompletion& comp);

[[nodiscard]] std::string encode_error_json(int http_status, std::string_view error_type,
                                            std::string_view message,
                                            std::string_view code = {});
struct ModelCardInfo {
    std::string id;
    std::uint32_t max_model_len = 0;
    std::string owned_by        = "ninfer";
};

[[nodiscard]] std::string encode_models_list_json(std::span<const std::string> model_ids);
[[nodiscard]] std::string encode_models_list_json(std::span<const ModelCardInfo> models);

// Generates a non-deterministic, non-zero 64-bit sampling seed when caller omits `seed`.
[[nodiscard]] std::uint64_t next_sampling_seed() noexcept;

// Replaces malformed UTF-8 byte sequences with canonical U+FFFD (EF BF BD).
[[nodiscard]] std::string sanitize_utf8_lossy(std::string_view raw);

} // namespace ninfer::protocol
