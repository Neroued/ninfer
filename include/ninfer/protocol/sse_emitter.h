#pragma once

#include "ninfer/protocol/codec.h"
#include "ninfer/protocol/types.h"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace ninfer::protocol {

// Stateful shared SSE emitter used by both ServingRuntime and RouterRuntime across all 4 APIs.
// Guarantees SDK-compliant framing (OpenAI Chat initial role, Anthropic content_block_start/stop
// with sequential indices, Responses created/delta/completed, and [DONE]).
class SseStreamEmitter {
public:
    SseStreamEmitter(ApiFormat api, std::string response_id, std::string model,
                     std::int64_t created_ts, bool include_usage = false);

    // Emits initial stream framing (Anthropic message_start, Responses response.created, etc.).
    void emit_start(std::string& out, std::uint32_t prompt_tokens,
                    std::uint32_t cached_tokens = 0);

    // Emits one incremental content / reasoning / tool delta.
    void emit_delta(std::string& out, const CanonicalStreamDelta& delta);

    // Closes open blocks, emits final finish_reason / usage / terminal events.
    void emit_finish(std::string& out, const CanonicalCompletion& comp);

    [[nodiscard]] bool started() const noexcept { return started_; }
    [[nodiscard]] bool finished() const noexcept { return finished_; }

    [[nodiscard]] std::span<const ResponseOutputItem> response_output() const noexcept {
        return resp_output_;
    }

private:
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

    // OpenAI /v1/responses item & content_part lifecycle state machine (D29).
    bool resp_msg_item_open_        = false;
    bool resp_text_part_open_       = false;
    std::uint32_t resp_seq_no_      = 0;
    std::size_t resp_msg_index_     = 0;
    std::optional<std::size_t> resp_reasoning_index_;
    std::vector<ResponseOutputItem> resp_output_;
    std::unordered_map<std::uint32_t, std::size_t> resp_tool_indices_;
    std::string resp_msg_item_id_;
};

} // namespace ninfer::protocol
