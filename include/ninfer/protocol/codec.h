#pragma once

#include "ninfer/protocol/types.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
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
                               std::string_view stop_sequence = {});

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

struct InstanceMetricRow {
    std::string instance_id;
    std::string role;
    bool healthy          = true;
    bool draining         = false;
    std::uint64_t active  = 0;
    std::uint64_t leases  = 0;
    double kv_utilization = 0.0;
};

struct PrometheusHistogramSnapshot {
    static constexpr std::size_t kBucketCount = 12;
    static constexpr std::array<double, kBucketCount> kBoundsSec{
        0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0};
    std::array<std::uint64_t, kBucketCount> bucket_counts{}; // cumulative counts
    std::uint64_t count = 0;
    double sum_seconds  = 0.0;
};

// Lock-free, zero-allocation fixed-bucket latency recorder for TTFT and E2E histograms.
class AtomicLatencyHistogram {
public:
    void observe_ns(std::uint64_t elapsed_ns) noexcept {
        const double sec = static_cast<double>(elapsed_ns) * 1.0e-9;
        std::size_t idx  = PrometheusHistogramSnapshot::kBucketCount;
        for (std::size_t i = 0; i < PrometheusHistogramSnapshot::kBucketCount; ++i) {
            if (sec <= PrometheusHistogramSnapshot::kBoundsSec[i]) {
                idx = i;
                break;
            }
        }
        if (idx < PrometheusHistogramSnapshot::kBucketCount) {
            bins_[idx].fetch_add(1ULL, std::memory_order_relaxed);
        }
        count_.fetch_add(1ULL, std::memory_order_relaxed);
        sum_us_.fetch_add(elapsed_ns / 1000ULL, std::memory_order_relaxed);
    }

    [[nodiscard]] PrometheusHistogramSnapshot snapshot() const noexcept {
        PrometheusHistogramSnapshot out;
        std::uint64_t cum = 0;
        for (std::size_t i = 0; i < PrometheusHistogramSnapshot::kBucketCount; ++i) {
            cum += bins_[i].load(std::memory_order_relaxed);
            out.bucket_counts[i] = cum;
        }
        out.count       = count_.load(std::memory_order_relaxed);
        out.sum_seconds = static_cast<double>(sum_us_.load(std::memory_order_relaxed)) * 1.0e-6;
        return out;
    }

private:
    std::array<std::atomic<std::uint64_t>, PrometheusHistogramSnapshot::kBucketCount> bins_{};
    std::atomic<std::uint64_t> count_{0};
    std::atomic<std::uint64_t> sum_us_{0};
};

struct PrometheusMetricsSnapshot {
    bool healthy                             = true;
    bool has_engine_metrics                  = false;
    std::uint64_t requests_total             = 0;
    std::uint64_t requests_active            = 0;
    std::uint64_t requests_queued            = 0;
    std::uint64_t requests_prefilling        = 0;
    std::uint64_t requests_decoding          = 0;
    std::uint64_t requests_promoting         = 0;
    std::uint64_t queued_prefill_tokens      = 0;
    std::uint64_t tokens_generated_total     = 0;
    std::uint64_t committed_decode_tokens    = 0;
    std::uint64_t decode_rounds              = 0;
    std::uint64_t prompt_tokens_computed     = 0;
    std::uint64_t prompt_tokens_reused       = 0;
    std::uint64_t preemptions_total          = 0;
    std::uint64_t mux_errors_total           = 0;
    std::uint64_t kv_device_used_bytes       = 0;
    std::uint64_t kv_device_usable_bytes     = 0;
    std::uint64_t spec_drafts_proposed_total = 0;
    std::uint64_t spec_drafts_accepted_total = 0;
    std::uint64_t host_demotions_completed   = 0;
    std::uint64_t host_promotions_completed  = 0;
    std::uint64_t pd_active_export_leases    = 0;
    std::uint64_t pd_active_imports          = 0;
    std::uint64_t pd_expired_export_leases   = 0;
    std::uint64_t pd_quarantined_peers       = 0;
    std::uint64_t pd_pulls_completed         = 0;
    std::uint64_t pd_pulls_failed            = 0;
    std::uint64_t pd_bytes_imported          = 0;
    double pd_pull_duration_seconds_total    = 0.0;
    double peak_kv_utilization               = 0.0;
    PrometheusHistogramSnapshot ttft_seconds{};
    PrometheusHistogramSnapshot tpot_seconds{};
    PrometheusHistogramSnapshot e2e_latency_seconds{};
    std::vector<InstanceMetricRow> instances{};
};

[[nodiscard]] std::string render_prometheus_metrics(const PrometheusMetricsSnapshot& snap);

// Generates a non-deterministic, non-zero 64-bit sampling seed when caller omits `seed`.
[[nodiscard]] std::uint64_t next_sampling_seed() noexcept;

// Replaces malformed UTF-8 byte sequences with canonical U+FFFD (EF BF BD).
[[nodiscard]] std::string sanitize_utf8_lossy(std::string_view raw);

} // namespace ninfer::protocol
