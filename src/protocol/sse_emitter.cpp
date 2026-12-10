#include "ninfer/protocol/sse_emitter.h"

#include "ninfer/json/json.h"

#include <utility>

namespace ninfer::protocol {
namespace {

using ninfer::json::Writer;

void append_openai_chat_usage_chunk(std::string& out, std::string_view response_id,
                                    std::string_view model, std::int64_t created_ts,
                                    const UsageStats& usage) {
    out.append("data: ");
    Writer w(out);
    w.begin_obj();
    w.key("id");
    w.val_str(response_id);
    w.key("object");
    w.val_str("chat.completion.chunk");
    w.key("created");
    w.val_i64(created_ts);
    w.key("model");
    w.val_str(model);
    w.key("choices");
    w.begin_arr();
    w.end_arr();
    w.key("usage");
    w.begin_obj();
    w.key("prompt_tokens");
    w.val_u64(usage.prompt_tokens);
    w.key("completion_tokens");
    w.val_u64(usage.completion_tokens);
    w.key("total_tokens");
    w.val_u64(static_cast<std::uint64_t>(usage.prompt_tokens) + usage.completion_tokens);
    w.key("prompt_tokens_details");
    w.begin_obj();
    w.key("cached_tokens");
    w.val_u64(usage.cached_tokens);
    w.end_obj();
    if (usage.reasoning_tokens > 0U) {
        w.key("completion_tokens_details");
        w.begin_obj();
        w.key("reasoning_tokens");
        w.val_u64(usage.reasoning_tokens);
        w.end_obj();
    }
    w.end_obj();
    w.end_obj();
    out.append("\n\n");
}

} // namespace

SseStreamEmitter::SseStreamEmitter(ApiFormat api, std::string response_id, std::string model,
                                   std::int64_t created_ts, bool include_usage)
    : api_(api), response_id_(std::move(response_id)), model_(std::move(model)),
      created_ts_(created_ts), include_usage_(include_usage),
      resp_msg_item_id_("msg_" + response_id_) {}

void SseStreamEmitter::emit_start(std::string& out, std::uint32_t prompt_tokens,
                                  std::uint32_t cached_tokens) {
    if (started_) return;
    started_ = true;
    switch (api_) {
    case ApiFormat::OpenAiResponses:
        append_openai_responses_sse_created(out, response_id_, model_, created_ts_);
        ++resp_seq_no_;
        break;
    case ApiFormat::AnthropicMessages:
        append_anthropic_sse_start(out, response_id_, model_, prompt_tokens, cached_tokens);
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
    case ApiFormat::OpenAiResponses: {
        // D29: Emit OpenAI Responses item/part lifecycle events with item_id & indices!
        if (!delta.reasoning_delta.empty()) {
            out.append("event: response.reasoning_text.delta\ndata: ");
            Writer w(out);
            w.begin_obj();
            w.key("type");
            w.val_str("response.reasoning_text.delta");
            w.key("response_id");
            w.val_str(response_id_);
            w.key("sequence_number");
            w.val_u64(resp_seq_no_++);
            w.key("delta");
            w.val_str(delta.reasoning_delta);
            w.end_obj();
            out.append("\n\n");
        }
        if (!delta.content_delta.empty()) {
            if (!resp_msg_item_open_) {
                resp_msg_item_open_ = true;
                out.append("event: response.output_item.added\ndata: ");
                Writer w(out);
                w.begin_obj();
                w.key("type");
                w.val_str("response.output_item.added");
                w.key("output_index");
                w.val_u64(resp_output_idx_);
                w.key("sequence_number");
                w.val_u64(resp_seq_no_++);
                w.key("item");
                w.begin_obj();
                w.key("id");
                w.val_str(resp_msg_item_id_);
                w.key("type");
                w.val_str("message");
                w.key("status");
                w.val_str("in_progress");
                w.key("role");
                w.val_str("assistant");
                w.key("content");
                w.begin_arr();
                w.end_arr();
                w.end_obj();
                w.end_obj();
                out.append("\n\n");
            }
            if (!resp_text_part_open_) {
                resp_text_part_open_ = true;
                out.append("event: response.content_part.added\ndata: ");
                Writer w(out);
                w.begin_obj();
                w.key("type");
                w.val_str("response.content_part.added");
                w.key("item_id");
                w.val_str(resp_msg_item_id_);
                w.key("output_index");
                w.val_u64(resp_output_idx_);
                w.key("content_index");
                w.val_u64(0);
                w.key("sequence_number");
                w.val_u64(resp_seq_no_++);
                w.key("part");
                w.begin_obj();
                w.key("type");
                w.val_str("output_text");
                w.key("text");
                w.val_str("");
                w.end_obj();
                w.end_obj();
                out.append("\n\n");
            }
            out.append("event: response.output_text.delta\ndata: ");
            Writer w(out);
            w.begin_obj();
            w.key("type");
            w.val_str("response.output_text.delta");
            w.key("response_id");
            w.val_str(response_id_);
            w.key("item_id");
            w.val_str(resp_msg_item_id_);
            w.key("output_index");
            w.val_u64(resp_output_idx_);
            w.key("content_index");
            w.val_u64(0);
            w.key("sequence_number");
            w.val_u64(resp_seq_no_++);
            w.key("delta");
            w.val_str(delta.content_delta);
            w.end_obj();
            out.append("\n\n");
        }
        if (delta.tool_delta.has_value()) {
            const auto& td = *delta.tool_delta;
            if (!td.arguments_delta.empty()) {
                out.append("event: response.function_call_arguments.delta\ndata: ");
                Writer w(out);
                w.begin_obj();
                w.key("type");
                w.val_str("response.function_call_arguments.delta");
                w.key("response_id");
                w.val_str(response_id_);
                w.key("call_id");
                w.val_str(td.id);
                w.key("sequence_number");
                w.val_u64(resp_seq_no_++);
                w.key("delta");
                w.val_str(td.arguments_delta);
                w.end_obj();
                out.append("\n\n");
            }
        }
        break;
    }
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
    if (!started_) emit_start(out, comp.usage.prompt_tokens, comp.usage.cached_tokens);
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
        append_openai_chat_sse_chunk(out, response_id_, model_, created_ts_, fin);
        // D31: Emit dedicated usage chunk with empty choices[] when stream_options.include_usage=true!
        if (include_usage_) {
            append_openai_chat_usage_chunk(out, response_id_, model_, created_ts_, comp.usage);
        }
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
        if (resp_text_part_open_) {
            resp_text_part_open_ = false;
            out.append("event: response.output_text.done\ndata: ");
            {
                Writer w(out);
                w.begin_obj();
                w.key("type");
                w.val_str("response.output_text.done");
                w.key("item_id");
                w.val_str(resp_msg_item_id_);
                w.key("output_index");
                w.val_u64(resp_output_idx_);
                w.key("content_index");
                w.val_u64(0);
                w.key("sequence_number");
                w.val_u64(resp_seq_no_++);
                w.key("text");
                w.val_str(comp.content);
                w.end_obj();
            }
            out.append("\n\n");
            out.append("event: response.content_part.done\ndata: ");
            {
                Writer w(out);
                w.begin_obj();
                w.key("type");
                w.val_str("response.content_part.done");
                w.key("item_id");
                w.val_str(resp_msg_item_id_);
                w.key("output_index");
                w.val_u64(resp_output_idx_);
                w.key("content_index");
                w.val_u64(0);
                w.key("sequence_number");
                w.val_u64(resp_seq_no_++);
                w.key("part");
                w.begin_obj();
                w.key("type");
                w.val_str("output_text");
                w.key("text");
                w.val_str(comp.content);
                w.end_obj();
                w.end_obj();
            }
            out.append("\n\n");
        }
        if (resp_msg_item_open_) {
            resp_msg_item_open_ = false;
            out.append("event: response.output_item.done\ndata: ");
            {
                Writer w(out);
                w.begin_obj();
                w.key("type");
                w.val_str("response.output_item.done");
                w.key("output_index");
                w.val_u64(resp_output_idx_);
                w.key("sequence_number");
                w.val_u64(resp_seq_no_++);
                w.key("item");
                w.begin_obj();
                w.key("id");
                w.val_str(resp_msg_item_id_);
                w.key("type");
                w.val_str("message");
                w.key("status");
                w.val_str("completed");
                w.key("role");
                w.val_str("assistant");
                w.key("content");
                w.begin_arr();
                w.begin_obj();
                w.key("type");
                w.val_str("output_text");
                w.key("text");
                w.val_str(comp.content);
                w.end_obj();
                w.end_arr();
                w.end_obj();
                w.end_obj();
            }
            out.append("\n\n");
        }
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
