#pragma once

#include "ninfer/protocol/types.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::protocol {

// Request parsers (all backed exclusively by ninfer::json / yyjson; throw RequestError on invalid
// input).
[[nodiscard]] CanonicalRequest parse_openai_chat_request(std::string_view body);
[[nodiscard]] CanonicalRequest parse_openai_completions_request(std::string_view body);
[[nodiscard]] CanonicalRequest
parse_openai_responses_request(std::string_view body, const ResponseStateStore* store = nullptr);
[[nodiscard]] CanonicalRequest parse_anthropic_messages_request(std::string_view body);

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
void append_openai_responses_sse_delta(std::string& out, std::string_view response_id,
                                       const CanonicalStreamDelta& delta);
void append_openai_responses_sse_completed(std::string& out, const CanonicalCompletion& comp);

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
void append_anthropic_sse_input_json_delta(std::string& out, std::uint32_t block_index,
                                           std::string_view partial_json);
void append_anthropic_sse_block_stop(std::string& out, std::uint32_t block_index);
void append_anthropic_sse_stop(std::string& out, std::string_view stop_reason,
                               std::uint32_t output_tokens,
                               std::string_view stop_sequence = {});

[[nodiscard]] std::string_view map_anthropic_stop_reason(std::string_view canonical_reason,
                                                         bool has_tool_calls,
                                                         bool stopped_by_sequence = false) noexcept;

// Non-streaming JSON encoders (also zero-DOM via ninfer::json::Writer).
[[nodiscard]] std::string encode_openai_chat_response(const CanonicalCompletion& comp);
[[nodiscard]] std::string encode_openai_completions_response(const CanonicalCompletion& comp);
[[nodiscard]] std::string encode_openai_responses_response(const CanonicalCompletion& comp);
[[nodiscard]] std::string encode_anthropic_messages_response(const CanonicalCompletion& comp);
[[nodiscard]] std::string encode_completion_response(ApiFormat api, const CanonicalCompletion& comp);

[[nodiscard]] std::string encode_error_json(int http_status, std::string_view error_type,
                                            std::string_view message);
[[nodiscard]] std::string encode_models_list_json(std::span<const std::string> model_ids);

struct InstanceMetricRow {
    std::string instance_id;
    std::string role;
    bool healthy          = true;
    bool draining         = false;
    std::uint64_t active  = 0;
    std::uint64_t leases  = 0;
    double kv_utilization = 0.0;
};

struct PrometheusMetricsSnapshot {
    std::uint64_t requests_total         = 0;
    std::uint64_t requests_active        = 0;
    std::uint64_t requests_queued        = 0;
    std::uint64_t tokens_generated_total = 0;
    std::uint64_t preemptions_total      = 0;
    std::uint64_t mux_errors_total       = 0;
    double peak_kv_utilization           = 0.0;
    std::vector<InstanceMetricRow> instances{};
};

[[nodiscard]] std::string render_prometheus_metrics(const PrometheusMetricsSnapshot& snap);

// Replaces malformed UTF-8 byte sequences with canonical U+FFFD (EF BF BD).
[[nodiscard]] std::string sanitize_utf8_lossy(std::string_view raw);

} // namespace ninfer::protocol
