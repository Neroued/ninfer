#include "ninfer/protocol/sse_emitter.h"

#include "ninfer/json/json.h"
#include "ninfer/obs/json_codec.h"
#include "ninfer/protocol/codec.h"

#include <utility>

namespace ninfer::protocol {
namespace {

using ninfer::json::Writer;
using ItemKind = ResponseOutputItem::Kind;

void write_part_position(Writer& w, std::string_view id) {
    w.key("item_id");
    w.val_str(id);
    w.key("content_index");
    w.val_u64(0);
}

void append_openai_usage_chunk(std::string& out, ApiFormat api, std::string_view response_id,
                               std::string_view model, std::int64_t created_ts,
                               const UsageStats& usage,
                               const std::optional<obs::RequestRecord>& metrics) {
    out.append("data: ");
    Writer w(out);
    w.begin_obj();
    w.key("id");
    w.val_str(response_id);
    w.key("object");
    w.val_str(api == ApiFormat::OpenAiChat ? "chat.completion.chunk" : "text_completion");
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
    if (metrics.has_value()) {
        w.key("ninfer_metrics");
        obs::write_request_record_json(w, *metrics);
    }
    w.end_obj();
    out.append("\n\n");
}

} // namespace

SseStreamEmitter::SseStreamEmitter(ApiFormat api, std::string response_id, std::string model,
                                   std::int64_t created_ts, bool include_usage)
    : api_(api), response_id_(std::move(response_id)), model_(std::move(model)),
      created_ts_(created_ts), include_usage_(include_usage) {}

void SseStreamEmitter::emit_start(std::string& out, std::uint32_t prompt_tokens,
                                  std::uint32_t cached_tokens) {
    if (started_) return;
    started_ = true;
    switch (api_) {
    case ApiFormat::OpenAiResponses: {
        CanonicalCompletion comp;
        comp.response_id = response_id_;
        comp.model       = model_;
        comp.created_ts  = created_ts_;
        const detail::ResponseEnvelope start{comp, {}, response_context(), true};
        start.append_sse(out, resp_seq_no_++, true);
        start.append_sse(out, resp_seq_no_++);
        break;
    }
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
        if (active_block_ == BlockKind::Thinking)
            append_anthropic_sse_signature_delta(out, cur_block_idx_, response_id_);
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

void SseStreamEmitter::emit_response_event(std::string& out, std::string_view type,
                                           std::size_t index, auto write_payload) {
    out.append("event: ").append(type).append("\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str(type);
    w.key("sequence_number");
    w.val_u64(resp_seq_no_++);
    w.key("output_index");
    w.val_u64(index);
    write_payload(w);
    w.end_obj();
    out.append("\n\n");
}

void SseStreamEmitter::emit_response_text(std::string& out, ItemKind kind, std::string_view delta) {
    const bool reasoning = kind == ItemKind::Reasoning;
    if (resp_output_.empty() || resp_output_.back().kind != kind) {
        // The only transition between text items is reasoning -> message.
        if (!resp_output_.empty()) {
            if (reasoning || resp_output_.back().kind != ItemKind::Reasoning) return;
            close_response_text(out);
        }
        const auto index = resp_output_.size();
        resp_output_.push_back({kind, (reasoning ? "rs_" : "msg_") + response_id_});
        const detail::ResponseText text{kind, resp_output_.back().id, {}};
        emit_response_event(out, "response.output_item.added", index, [&](Writer& w) {
            w.key("item");
            text.write_item(w, "in_progress");
        });
        emit_response_event(out, "response.content_part.added", index, [&](Writer& w) {
            write_part_position(w, text.id);
            w.key("part");
            text.write_part(w);
        });
    }
    if (delta.empty()) return;
    (reasoning ? resp_reasoning_ : resp_text_).append(delta);
    const auto type = reasoning ? "response.reasoning_text.delta" : "response.output_text.delta";
    emit_response_event(out, type, resp_output_.size() - 1, [&](Writer& w) {
        write_part_position(w, resp_output_.back().id);
        w.key("response_id");
        w.val_str(response_id_);
        w.key("delta");
        w.val_str(delta);
    });
}

void SseStreamEmitter::close_response_text(std::string& out, bool completed) {
    if (resp_output_.empty()) return;
    auto& item = resp_output_.back();
    if (item.kind == ItemKind::FunctionCall || item.completed) return;

    item.completed   = completed;
    const auto index = resp_output_.size() - 1;
    const detail::ResponseText text{
        item.kind, item.id, item.kind == ItemKind::Reasoning ? resp_reasoning_ : resp_text_};
    const auto type = item.kind == ItemKind::Reasoning ? "response.reasoning_text.done"
                                                       : "response.output_text.done";
    emit_response_event(out, type, index, [&](Writer& w) {
        write_part_position(w, text.id);
        w.key("text");
        w.val_str(text.text);
    });
    emit_response_event(out, "response.content_part.done", index, [&](Writer& w) {
        write_part_position(w, text.id);
        w.key("part");
        text.write_part(w);
    });
    emit_response_event(out, "response.output_item.done", index, [&](Writer& w) {
        w.key("item");
        text.write_item(w, completed ? "completed" : "incomplete");
    });
}

void SseStreamEmitter::emit_response_tool(std::string& out, const ToolCallDelta& delta) {
    if (delta.is_start) {
        if (!resp_tool_indices_.emplace(delta.index, resp_output_.size()).second) return;
        close_response_text(out);
        resp_output_.push_back({ItemKind::FunctionCall,
                                "fc_" + response_id_ + "_" + std::to_string(delta.index),
                                {delta.id, delta.name, {}, delta.wire_namespace, delta.wire_name}});
    }
    const auto it = resp_tool_indices_.find(delta.index);
    if (it == resp_tool_indices_.end()) return;
    const auto index = it->second;
    auto& item       = resp_output_[index];
    if (item.completed) return;

    const auto write_item = [&](Writer& w) {
        w.key("item");
        w.val_raw_json(
            encode_response_function_call(item, item.completed ? "completed" : "in_progress"));
    };
    const auto write_arguments = [&](Writer& w) {
        w.key("item_id");
        w.val_str(item.id);
        w.key("call_id");
        w.val_str(item.call.id);
        w.key("response_id");
        w.val_str(response_id_);
        if (item.completed) {
            w.key("name");
            w.val_str(item.call.wire_name.empty() ? item.call.name : item.call.wire_name);
            if (!item.call.wire_namespace.empty()) {
                w.key("namespace");
                w.val_str(item.call.wire_namespace);
            }
            w.key("arguments");
            w.val_str(item.call.arguments_json);
        } else {
            w.key("delta");
            w.val_str(delta.arguments_delta);
        }
    };
    if (delta.is_start) emit_response_event(out, "response.output_item.added", index, write_item);
    if (!delta.arguments_delta.empty()) {
        item.call.arguments_json += delta.arguments_delta;
        emit_response_event(out, "response.function_call_arguments.delta", index, write_arguments);
    }
    // Only the parser can confirm the complete closing marker. A length
    // finish leaves any open tool incomplete, including partially emitted JSON.
    if (delta.is_end) {
        item.completed = true;
        emit_response_event(out, "response.function_call_arguments.done", index, write_arguments);
        emit_response_event(out, "response.output_item.done", index, write_item);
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
        if (!delta.reasoning_delta.empty())
            emit_response_text(out, ItemKind::Reasoning, delta.reasoning_delta);
        if (!delta.content_delta.empty())
            emit_response_text(out, ItemKind::Message, delta.content_delta);
        if (delta.tool_delta) emit_response_tool(out, *delta.tool_delta);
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
    if (!started_) emit_start(out, comp.usage.prompt_tokens, comp.usage.cached_tokens);
    finished_ = true;

    const auto eff_finish = openai_finish_reason(comp);

    switch (api_) {
    case ApiFormat::OpenAiChat: {
        CanonicalStreamDelta fin;
        if (!sent_first_chunk_) {
            fin.is_first_chunk = true;
            sent_first_chunk_  = true;
        }
        fin.finish_reason = eff_finish;
        append_openai_chat_sse_chunk(out, response_id_, model_, created_ts_, fin);
        // Emit dedicated usage/metrics chunk with empty choices[] when requested.
        if (include_usage_ || comp.metrics.has_value()) {
            append_openai_usage_chunk(out, api_, response_id_, model_, created_ts_, comp.usage,
                                      comp.metrics);
        }
        append_openai_sse_done(out);
        break;
    }
    case ApiFormat::OpenAiCompletions: {
        CanonicalStreamDelta fin;
        fin.finish_reason = eff_finish;
        if (!include_usage_) fin.metrics = comp.metrics;
        append_openai_completions_sse_chunk(out, response_id_, model_, created_ts_, fin);
        if (include_usage_)
            append_openai_usage_chunk(out, api_, response_id_, model_, created_ts_, comp.usage,
                                      comp.metrics);
        append_openai_sse_done(out);
        break;
    }
    case ApiFormat::OpenAiResponses:
        if (resp_output_.empty() && comp.tool_calls.empty()) {
            if (!comp.reasoning.empty())
                emit_response_text(out, ItemKind::Reasoning, comp.reasoning);
            if (detail::needs_response_message(comp))
                emit_response_text(out, ItemKind::Message, comp.content);
        }
        close_response_text(out, eff_finish != "length");
        detail::ResponseEnvelope{comp, resp_output_,
                                 resp_context_set_ ? response_context()
                                                   : detail::ResponseContext::from(comp)}
            .append_sse(out, resp_seq_no_++);
        break;
    case ApiFormat::AnthropicMessages:
        close_anthropic_block(out);
        append_anthropic_sse_stop(
            out,
            map_anthropic_stop_reason(comp.finish_reason, !comp.tool_calls.empty(),
                                      !comp.stop_sequence.empty()),
            comp.usage.completion_tokens, comp.stop_sequence, comp.metrics);
        break;
    }
}

detail::ResponseContext SseStreamEmitter::response_context() const {
    return {resp_instructions_,  resp_previous_id_,      resp_store_response_,
            resp_metadata_json_, resp_reasoning_effort_, resp_tools_,
            resp_tool_choice_,   resp_max_output_tokens_};
}

void SseStreamEmitter::set_response_context(const CanonicalRequest& request) {
    resp_context_set_       = true;
    resp_instructions_      = request.instructions;
    resp_previous_id_       = request.previous_response_id;
    resp_store_response_    = request.store_response;
    resp_metadata_json_     = request.metadata_json;
    resp_reasoning_effort_  = request.reasoning_effort;
    resp_tools_             = request.tools;
    resp_tool_choice_       = request.tool_choice;
    resp_max_output_tokens_ = request.sampling.max_tokens;
}

void SseStreamEmitter::emit_error(std::string& out, const ApiErrorResponse& err,
                                  std::string_view request_id) {
    if (finished_) return;
    finished_ = true;
    switch (api_) {
    case ApiFormat::OpenAiChat:
    case ApiFormat::OpenAiCompletions:
        out.append("event: error\ndata: ");
        out.append(encode_api_error_json(api_, err, request_id));
        out.append("\n\n");
        break;
    case ApiFormat::OpenAiResponses: {
        close_response_text(out, false);
        CanonicalCompletion snapshot;
        snapshot.response_id = response_id_;
        snapshot.model       = model_;
        snapshot.created_ts  = created_ts_;
        snapshot.reasoning   = std::move(resp_reasoning_);
        snapshot.content     = std::move(resp_text_);
        detail::ResponseEnvelope{snapshot, resp_output_, response_context(), false, &err}
            .append_sse(out, resp_seq_no_++);
        break;
    }
    case ApiFormat::AnthropicMessages:
        close_anthropic_block(out);
        out.append("event: error\ndata: ");
        out.append(encode_api_error_json(api_, err, request_id));
        out.append("\n\n");
        break;
    }
}

} // namespace ninfer::protocol
