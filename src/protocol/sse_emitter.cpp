#include "ninfer/protocol/sse_emitter.h"

#include <utility>

namespace ninfer::protocol {

SseStreamEmitter::SseStreamEmitter(ApiFormat api, std::string response_id, std::string model,
                                   std::int64_t created_ts, bool include_usage)
    : api_(api), response_id_(std::move(response_id)), model_(std::move(model)),
      created_ts_(created_ts), include_usage_(include_usage) {}

void SseStreamEmitter::emit_start(std::string& out, std::uint32_t prompt_tokens) {
    if (started_) return;
    started_ = true;
    switch (api_) {
    case ApiFormat::OpenAiResponses:
        append_openai_responses_sse_created(out, response_id_, model_, created_ts_);
        break;
    case ApiFormat::AnthropicMessages:
        append_anthropic_sse_start(out, response_id_, model_, prompt_tokens);
        break;
    case ApiFormat::OpenAiChat:
    case ApiFormat::OpenAiCompletions:
        break;
    }
}

void SseStreamEmitter::close_anthropic_block(std::string& out) {
    if (active_block_ != BlockKind::None) {
        append_anthropic_sse_block_stop(out, cur_block_idx_);
        active_block_ = BlockKind::None;
    }
}

void SseStreamEmitter::ensure_anthropic_block(std::string& out, BlockKind kind,
                                              std::string_view tool_id, std::string_view tool_name,
                                              std::uint32_t tool_index) {
    if (active_block_ == kind && (kind != BlockKind::ToolUse || cur_tool_idx_ == tool_index)) {
        return;
    }
    close_anthropic_block(out);
    cur_block_idx_ = next_block_idx_++;
    active_block_  = kind;
    cur_tool_idx_  = tool_index;
    switch (kind) {
    case BlockKind::Thinking:
        append_anthropic_sse_block_start(out, cur_block_idx_, "thinking");
        break;
    case BlockKind::Text:
        append_anthropic_sse_block_start(out, cur_block_idx_, "text");
        break;
    case BlockKind::ToolUse:
        append_anthropic_sse_block_start(out, cur_block_idx_, "tool_use", tool_id, tool_name);
        break;
    case BlockKind::None:
        break;
    }
}

void SseStreamEmitter::emit_delta(std::string& out, const CanonicalStreamDelta& delta) {
    if (finished_) return;
    if (!started_) emit_start(out, 0);

    switch (api_) {
    case ApiFormat::OpenAiChat: {
        CanonicalStreamDelta d = delta;
        if (!sent_first_chunk_) {
            d.is_first_chunk  = true;
            sent_first_chunk_ = true;
        }
        append_openai_chat_sse_chunk(out, response_id_, model_, created_ts_, d);
        break;
    }
    case ApiFormat::OpenAiCompletions:
        append_openai_completions_sse_chunk(out, response_id_, model_, created_ts_, delta);
        break;
    case ApiFormat::OpenAiResponses:
        append_openai_responses_sse_delta(out, response_id_, delta);
        break;
    case ApiFormat::AnthropicMessages:
        if (!delta.reasoning_delta.empty()) {
            ensure_anthropic_block(out, BlockKind::Thinking);
            append_anthropic_sse_thinking_delta(out, cur_block_idx_, delta.reasoning_delta);
        }
        if (!delta.content_delta.empty()) {
            ensure_anthropic_block(out, BlockKind::Text);
            append_anthropic_sse_text_delta(out, cur_block_idx_, delta.content_delta);
        }
        if (delta.tool_delta.has_value()) {
            const auto& td = *delta.tool_delta;
            ensure_anthropic_block(out, BlockKind::ToolUse, td.id, td.name, td.index);
            if (!td.arguments_delta.empty()) {
                append_anthropic_sse_input_json_delta(out, cur_block_idx_, td.arguments_delta);
            }
            if (td.is_end) close_anthropic_block(out);
        }
        break;
    }
}

void SseStreamEmitter::emit_finish(std::string& out, const CanonicalCompletion& comp) {
    if (finished_) return;
    if (!started_) emit_start(out, comp.usage.prompt_tokens);
    finished_ = true;

    const std::string eff_finish =
        (!comp.tool_calls.empty() && comp.finish_reason == "stop") ? "tool_calls"
                                                                   : comp.finish_reason;

    switch (api_) {
    case ApiFormat::OpenAiChat: {
        CanonicalStreamDelta fin;
        if (!sent_first_chunk_) {
            fin.is_first_chunk = true;
            sent_first_chunk_  = true;
        }
        fin.finish_reason = eff_finish;
        if (include_usage_) fin.usage = comp.usage;
        append_openai_chat_sse_chunk(out, response_id_, model_, created_ts_, fin);
        append_openai_sse_done(out);
        break;
    }
    case ApiFormat::OpenAiCompletions: {
        CanonicalStreamDelta fin;
        fin.finish_reason = eff_finish;
        if (include_usage_) fin.usage = comp.usage;
        append_openai_completions_sse_chunk(out, response_id_, model_, created_ts_, fin);
        append_openai_sse_done(out);
        break;
    }
    case ApiFormat::OpenAiResponses:
        append_openai_responses_sse_completed(out, comp);
        break;
    case ApiFormat::AnthropicMessages:
        close_anthropic_block(out);
        append_anthropic_sse_stop(
            out,
            map_anthropic_stop_reason(comp.finish_reason, !comp.tool_calls.empty(),
                                      !comp.stop_sequence.empty()),
            comp.usage.completion_tokens, comp.stop_sequence);
        break;
    }
}

} // namespace ninfer::protocol
