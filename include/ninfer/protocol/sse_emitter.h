#pragma once

#include "ninfer/protocol/codec.h"
#include "ninfer/protocol/types.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace ninfer::json {
class Writer;
}

namespace ninfer::protocol {

namespace detail {

// SSE parts and items use the same wire representation as the stored response.
struct ResponseText {
    ResponseOutputItem::Kind kind;
    std::string_view id;
    std::string_view text;

    void write_part(json::Writer& w) const;
    void write_item(json::Writer& w, std::string_view status) const;
};

bool needs_response_message(const CanonicalCompletion& comp);

} // namespace detail

// Stateful shared SSE emitter used by both ServingRuntime and RouterRuntime across all 4 APIs.
// Guarantees SDK-compliant framing (OpenAI Chat initial role, Anthropic content_block_start/stop
// with sequential indices, Responses created/delta/completed, and [DONE]).
class SseStreamEmitter {
public:
    SseStreamEmitter(ApiFormat api, std::string response_id, std::string model,
                     std::int64_t created_ts, bool include_usage = false);

    // Optional canonical request projection echoed in Responses lifecycle/error envelopes.
    void set_response_context(const CanonicalRequest& request);

    // Emits initial stream framing (Anthropic message_start, Responses response.created, etc.).
    void emit_start(std::string& out, std::uint32_t prompt_tokens,
                    std::uint32_t cached_tokens = 0);

    // Emits one incremental content / reasoning / tool delta.
    void emit_delta(std::string& out, const CanonicalStreamDelta& delta);

    // Closes open blocks, emits final finish_reason / usage / terminal events.
    // The completion carries the decoder's accumulated text and confirmed calls.
    void emit_finish(std::string& out, const CanonicalCompletion& comp);

    // Emits a protocol-level terminal error event on an already-started live SSE stream.
    void emit_error(std::string& out, const ApiErrorResponse& err,
                    std::string_view request_id = {});

    [[nodiscard]] bool started() const noexcept { return started_; }
    [[nodiscard]] bool finished() const noexcept { return finished_; }

    [[nodiscard]] std::span<const ResponseOutputItem> response_output() const noexcept {
        return resp_output_;
    }

private:
    void emit_response_event(std::string& out, std::string_view type, std::size_t index,
                             auto write_payload);
    void emit_response_text(std::string& out, ResponseOutputItem::Kind kind,
                            std::string_view delta);
    void close_response_text(std::string& out, bool completed = true);
    void emit_response_tool(std::string& out, const ToolCallDelta& delta);
    enum class BlockKind : std::uint8_t {
        None,
        Thinking,
        Text,
        ToolUse,
    };

    void ensure_anthropic_block(std::string& out, BlockKind kind, std::string_view tool_id = {},
                                std::string_view tool_name = {}, std::uint32_t tool_index = 0);
    void close_anthropic_block(std::string& out);

    ApiFormat api_;
    std::string response_id_;
    std::string model_;
    std::int64_t created_ts_ = 0;
    bool include_usage_      = false;
    bool started_            = false;
    bool finished_           = false;
    bool sent_first_chunk_   = false;

    // Anthropic block state machine.
    BlockKind active_block_       = BlockKind::None;
    std::uint32_t next_block_idx_ = 0;
    std::uint32_t cur_block_idx_  = 0;
    std::uint32_t cur_tool_idx_   = 0;

    // Reasoning and message each own one part. Only the last item can be an open
    // text item. Parallel calls retain their original positions until finish.
    std::uint32_t resp_seq_no_ = 0;
    std::string resp_text_;
    std::vector<ResponseOutputItem> resp_output_;
    std::unordered_map<std::uint32_t, std::size_t> resp_tool_indices_;
    std::optional<std::string> resp_instructions_{};
    std::optional<std::string> resp_previous_id_{};
    bool resp_store_response_ = true;
    std::optional<std::string> resp_metadata_json_{};
    std::optional<std::string> resp_reasoning_effort_{};
    std::vector<ToolDefinition> resp_tools_{};
    ToolChoice resp_tool_choice_{};
    std::optional<std::uint32_t> resp_max_output_tokens_{};
};

} // namespace ninfer::protocol
