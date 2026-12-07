#include "ninfer/protocol/codec.h"

#include "ninfer/error.h"
#include "ninfer/json/json.h"

#include <cstdio>
#include <stdexcept>
#include <utility>

namespace ninfer::protocol {
namespace {

using ninfer::json::Doc;
using ninfer::json::JsonError;
using ninfer::json::Val;
using ninfer::json::Writer;

[[noreturn]] void bad_request(std::string msg, std::string pointer = {}) {
    throw RequestError(RequestErrorKind::InvalidRequest, std::move(msg), std::move(pointer));
}

Doc parse_json_object(std::string_view body) {
    try {
        auto doc = Doc::parse(body);
        if (!doc.root().is_object()) bad_request("request body must be a JSON object");
        return doc;
    } catch (const JsonError& e) { bad_request(std::string("invalid JSON: ") + e.what()); }
}

void parse_stop_strings(Val v, std::vector<std::string>& out) {
    if (!v.valid() || v.is_null()) return;
    if (v.is_string()) {
        out.emplace_back(v.as_string());
    } else if (v.is_array()) {
        for (const Val item : v.array()) {
            if (!item.is_string()) bad_request("stop entries must be strings", "/stop");
            out.emplace_back(item.as_string());
        }
    } else {
        bad_request("stop must be a string or array of strings", "/stop");
    }
}

void parse_response_format(Val rf, std::optional<OutputConstraint>& out) {
    if (!rf.valid() || rf.is_null()) return;
    if (!rf.is_object()) bad_request("response_format must be an object", "/response_format");
    const Val type_v = rf.find("type");
    if (!type_v.is_string()) bad_request("response_format.type must be a string");
    const auto kind = type_v.as_string();
    if (kind == "text") {
        out.reset();
        return;
    }
    if (kind == "json_object") {
        out = OutputConstraint::json_object();
        return;
    }
    if (kind == "json_schema") {
        const Val js = rf.find("json_schema");
        const Val sc = js.is_object() ? js.find("schema") : rf.find("schema");
        if (!sc.valid() || !sc.is_object()) {
            bad_request("json_schema response_format requires a schema object");
        }
        out = OutputConstraint::json_schema(sc.dump());
        return;
    }
    bad_request("unsupported response_format.type: " + std::string(kind));
}

void parse_content_into_message(Val content_v, ChatMessage& msg) {
    if (!content_v.valid() || content_v.is_null()) return;
    if (content_v.is_string()) {
        msg.content = std::string(content_v.as_string());
        return;
    }
    if (!content_v.is_array()) {
        bad_request("message content must be a string or array of content parts");
    }
    for (const Val part : content_v.array()) {
        if (!part.is_object()) bad_request("content part must be an object");
        const auto ptype = part.find("type").try_string().value_or("");
        if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
            if (const auto txt = part.find("text").try_string()) { msg.content.append(*txt); }
        } else if (ptype == "image_url" || ptype == "input_image") {
            std::string uri;
            const Val iu = part.find("image_url");
            if (iu.is_string()) {
                uri = std::string(iu.as_string());
            } else if (iu.is_object() && iu.find("url").is_string()) {
                uri = std::string(iu.find("url").as_string());
            } else if (part.find("url").is_string()) {
                uri = std::string(part.find("url").as_string());
            }
            if (!uri.empty()) msg.media.push_back(MediaRef{"image", std::move(uri)});
        } else if (ptype == "video_url" || ptype == "input_video") {
            const Val vu = part.find("video_url");
            if (vu.is_object() && vu.find("url").is_string()) {
                msg.media.push_back(MediaRef{"video", std::string(vu.find("url").as_string())});
            }
        }
    }
}

void parse_tools_openai(Val tools_v, std::vector<ToolDefinition>& out) {
    if (!tools_v.valid() || tools_v.is_null()) return;
    if (!tools_v.is_array()) bad_request("tools must be an array", "/tools");
    for (const Val t : tools_v.array()) {
        if (!t.is_object()) bad_request("tool entry must be an object");
        const Val fn    = t.find("function").is_object() ? t.find("function") : t;
        const auto name = fn.find("name").try_string();
        if (!name || name->empty()) bad_request("tool function requires non-empty name");
        ToolDefinition def;
        def.name         = std::string(*name);
        def.description  = std::string(fn.find("description").try_string().value_or(""));
        const Val params = fn.find("parameters");
        if (params.valid() && params.is_object()) {
            def.parameters_json = params.dump();
        } else {
            def.parameters_json = R"({"type":"object","properties":{}})";
        }
        out.push_back(std::move(def));
    }
}

void parse_common_sampling(Val root, SamplingParams& sp) {
    if (const auto t = root.find("temperature").try_f64()) sp.temperature = static_cast<float>(*t);
    if (const auto p = root.find("top_p").try_f64()) sp.top_p = static_cast<float>(*p);
    if (const auto m = root.find("max_completion_tokens").try_u64()) {
        sp.max_tokens = static_cast<std::uint32_t>(*m);
    } else if (const auto m2 = root.find("max_tokens").try_u64()) {
        sp.max_tokens = static_cast<std::uint32_t>(*m2);
    } else if (const auto m3 = root.find("max_output_tokens").try_u64()) {
        sp.max_tokens = static_cast<std::uint32_t>(*m3);
    }
    if (const auto sd = root.find("seed").try_i64()) sp.seed = *sd;
    parse_stop_strings(root.find("stop"), sp.stop_strings);
}

void write_usage_object(Writer& w, const UsageStats& u, bool anthropic_style = false) {
    w.begin_obj();
    if (anthropic_style) {
        w.key("input_tokens");
        w.val_u64(u.prompt_tokens);
        w.key("output_tokens");
        w.val_u64(u.completion_tokens);
    } else {
        w.key("prompt_tokens");
        w.val_u64(u.prompt_tokens);
        w.key("completion_tokens");
        w.val_u64(u.completion_tokens);
        w.key("total_tokens");
        w.val_u64(static_cast<std::uint64_t>(u.prompt_tokens) + u.completion_tokens);
    }
    w.end_obj();
}

} // namespace

CanonicalRequest parse_openai_chat_request(std::string_view body) {
    const Doc doc = parse_json_object(body);
    const Val r   = doc.root();

    CanonicalRequest req;
    req.api    = ApiFormat::OpenAiChat;
    req.model  = std::string(r.find("model").try_string().value_or(""));
    req.stream = r.find("stream").try_bool().value_or(false);
    if (const Val so = r.find("stream_options"); so.is_object()) {
        req.include_usage = so.find("include_usage").try_bool().value_or(false);
    }
    req.enable_thinking = r.find("enable_thinking").try_bool().value_or(false);

    const Val msgs = r.find("messages");
    if (!msgs.is_array() || msgs.size() == 0) {
        bad_request("messages must be a non-empty array", "/messages");
    }
    for (const Val m : msgs.array()) {
        if (!m.is_object()) bad_request("each message must be an object");
        const auto role = m.find("role").try_string();
        if (!role || role->empty()) bad_request("message requires role");
        ChatMessage cm;
        cm.role         = std::string(*role);
        cm.name         = std::string(m.find("name").try_string().value_or(""));
        cm.tool_call_id = std::string(m.find("tool_call_id").try_string().value_or(""));
        parse_content_into_message(m.find("content"), cm);
        req.messages.push_back(std::move(cm));
    }

    parse_common_sampling(r, req.sampling);
    parse_tools_openai(r.find("tools"), req.tools);
    if (const auto tc = r.find("tool_choice").try_string()) req.tool_choice = std::string(*tc);
    parse_response_format(r.find("response_format"), req.constraint);

    // Optional custom guided decoding shortcuts (choice / regex / grammar).
    if (!req.constraint.has_value()) {
        if (const Val rx = r.find("guided_regex"); rx.is_string()) {
            req.constraint = OutputConstraint::regex(std::string(rx.as_string()));
        } else if (const Val ch = r.find("guided_choice"); ch.is_array()) {
            std::vector<std::string> vals;
            for (const Val item : ch.array()) {
                if (!item.is_string()) bad_request("guided_choice items must be strings");
                vals.emplace_back(item.as_string());
            }
            req.constraint = OutputConstraint::choice(std::move(vals));
        }
    }
    return req;
}

CanonicalRequest parse_openai_completions_request(std::string_view body) {
    const Doc doc = parse_json_object(body);
    const Val r   = doc.root();

    CanonicalRequest req;
    req.api    = ApiFormat::OpenAiCompletions;
    req.model  = std::string(r.find("model").try_string().value_or(""));
    req.stream = r.find("stream").try_bool().value_or(false);
    if (const Val so = r.find("stream_options"); so.is_object()) {
        req.include_usage = so.find("include_usage").try_bool().value_or(false);
    }

    const Val pr = r.find("prompt");
    if (pr.is_string()) {
        req.raw_prompt = std::string(pr.as_string());
    } else if (pr.is_array() && pr.size() > 0 && pr.at(0).is_int()) {
        req.raw_prompt_tokens.reserve(pr.size());
        for (const Val t : pr.array()) {
            if (!t.is_int()) bad_request("token prompt entries must be integers", "/prompt");
            req.raw_prompt_tokens.push_back(static_cast<TokenId>(t.as_i64()));
        }
    } else {
        bad_request("prompt must be a string or integer token array", "/prompt");
    }

    parse_common_sampling(r, req.sampling);
    parse_response_format(r.find("response_format"), req.constraint);
    return req;
}

CanonicalRequest parse_openai_responses_request(std::string_view body,
                                                const ResponseStateStore* store) {
    const Doc doc = parse_json_object(body);
    const Val r   = doc.root();

    CanonicalRequest req;
    req.api            = ApiFormat::OpenAiResponses;
    req.model          = std::string(r.find("model").try_string().value_or(""));
    req.stream         = r.find("stream").try_bool().value_or(false);
    req.store_response = r.find("store").try_bool().value_or(true);

    if (const auto prev_id = r.find("previous_response_id").try_string();
        prev_id && !prev_id->empty()) {
        req.previous_response_id = std::string(*prev_id);
        if (!store) bad_request("previous_response_id requires an enabled ResponseStateStore");
        const auto prior = store->get(*prev_id);
        if (!prior.has_value()) {
            bad_request("previous_response_id not found: " + std::string(*prev_id),
                        "/previous_response_id");
        }
        req.messages = prior->conversation_history;
    }

    if (const auto inst = r.find("instructions").try_string(); inst && !inst->empty()) {
        ChatMessage sys;
        sys.role    = "system";
        sys.content = std::string(*inst);
        req.messages.insert(req.messages.begin(), std::move(sys));
    }

    const Val inp = r.find("input");
    if (inp.is_string()) {
        ChatMessage u;
        u.role    = "user";
        u.content = std::string(inp.as_string());
        req.messages.push_back(std::move(u));
    } else if (inp.is_array()) {
        for (const Val item : inp.array()) {
            if (!item.is_object()) bad_request("responses input items must be objects", "/input");
            ChatMessage cm;
            cm.role = std::string(item.find("role").try_string().value_or("user"));
            parse_content_into_message(item.find("content"), cm);
            req.messages.push_back(std::move(cm));
        }
    } else {
        bad_request("responses input must be a string or message array", "/input");
    }

    parse_common_sampling(r, req.sampling);
    parse_tools_openai(r.find("tools"), req.tools);
    if (const Val text_obj = r.find("text"); text_obj.is_object()) {
        parse_response_format(text_obj.find("format"), req.constraint);
    }
    return req;
}

CanonicalRequest parse_anthropic_messages_request(std::string_view body) {
    const Doc doc = parse_json_object(body);
    const Val r   = doc.root();

    CanonicalRequest req;
    req.api    = ApiFormat::AnthropicMessages;
    req.model  = std::string(r.find("model").try_string().value_or(""));
    req.stream = r.find("stream").try_bool().value_or(false);

    if (const Val sys = r.find("system"); sys.valid() && !sys.is_null()) {
        ChatMessage sm;
        sm.role = "system";
        parse_content_into_message(sys, sm);
        if (!sm.content.empty()) req.messages.push_back(std::move(sm));
    }

    const Val msgs = r.find("messages");
    if (!msgs.is_array() || msgs.size() == 0) {
        bad_request("messages must be a non-empty array", "/messages");
    }
    for (const Val m : msgs.array()) {
        if (!m.is_object()) bad_request("each message must be an object");
        const auto role = m.find("role").try_string();
        if (!role || role->empty()) bad_request("message requires role");
        ChatMessage cm;
        cm.role = std::string(*role);
        parse_content_into_message(m.find("content"), cm);
        req.messages.push_back(std::move(cm));
    }

    parse_common_sampling(r, req.sampling);
    parse_stop_strings(r.find("stop_sequences"), req.sampling.stop_strings);

    if (const Val th = r.find("thinking"); th.is_object()) {
        if (th.find("type").try_string().value_or("") == "enabled") req.enable_thinking = true;
    }

    if (const Val tools = r.find("tools"); tools.is_array()) {
        for (const Val t : tools.array()) {
            if (!t.is_object()) bad_request("anthropic tool must be an object");
            const auto name = t.find("name").try_string();
            if (!name || name->empty()) bad_request("anthropic tool requires name");
            ToolDefinition def;
            def.name            = std::string(*name);
            def.description     = std::string(t.find("description").try_string().value_or(""));
            const Val isch      = t.find("input_schema");
            def.parameters_json = isch.is_object()
                                      ? isch.dump()
                                      : std::string(R"({"type":"object","properties":{}})");
            req.tools.push_back(std::move(def));
        }
    }
    return req;
}

// ---------- Zero-DOM SSE Formatters ----------

void append_openai_chat_sse_chunk(std::string& out, std::string_view response_id,
                                  std::string_view model, std::int64_t created_ts,
                                  const CanonicalStreamDelta& delta) {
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
    w.begin_obj();
    w.key("index");
    w.val_u64(0);
    w.key("delta");
    w.begin_obj();
    if (!delta.reasoning_delta.empty()) {
        w.key("reasoning_content");
        w.val_str(delta.reasoning_delta);
    }
    if (!delta.content_delta.empty()) {
        w.key("content");
        w.val_str(delta.content_delta);
    }
    if (delta.tool_delta.has_value()) {
        const auto& td = *delta.tool_delta;
        w.key("tool_calls");
        w.begin_arr();
        w.begin_obj();
        w.key("index");
        w.val_u64(td.index);
        if (td.is_start) {
            w.key("id");
            w.val_str(td.id);
            w.key("type");
            w.val_str("function");
        }
        w.key("function");
        w.begin_obj();
        if (td.is_start) {
            w.key("name");
            w.val_str(td.name);
        }
        w.key("arguments");
        w.val_str(td.arguments_delta);
        w.end_obj();
        w.end_obj();
        w.end_arr();
    }
    w.end_obj();
    w.key("finish_reason");
    if (delta.finish_reason.has_value()) {
        w.val_str(*delta.finish_reason);
    } else {
        w.val_null();
    }
    w.end_obj();
    w.end_arr();
    if (delta.usage.has_value()) {
        w.key("usage");
        write_usage_object(w, *delta.usage);
    }
    w.end_obj();
    out.append("\n\n");
}

void append_openai_sse_done(std::string& out) { out.append("data: [DONE]\n\n"); }

void append_openai_completions_sse_chunk(std::string& out, std::string_view response_id,
                                         std::string_view model, std::int64_t created_ts,
                                         const CanonicalStreamDelta& delta) {
    out.append("data: ");
    Writer w(out);
    w.begin_obj();
    w.key("id");
    w.val_str(response_id);
    w.key("object");
    w.val_str("text_completion");
    w.key("created");
    w.val_i64(created_ts);
    w.key("model");
    w.val_str(model);
    w.key("choices");
    w.begin_arr();
    w.begin_obj();
    w.key("index");
    w.val_u64(0);
    w.key("text");
    w.val_str(delta.content_delta);
    w.key("finish_reason");
    if (delta.finish_reason.has_value()) {
        w.val_str(*delta.finish_reason);
    } else {
        w.val_null();
    }
    w.end_obj();
    w.end_arr();
    if (delta.usage.has_value()) {
        w.key("usage");
        write_usage_object(w, *delta.usage);
    }
    w.end_obj();
    out.append("\n\n");
}

void append_openai_responses_sse_created(std::string& out, std::string_view response_id,
                                         std::string_view model, std::int64_t created_ts) {
    out.append("event: response.created\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("response.created");
    w.key("response");
    w.begin_obj();
    w.key("id");
    w.val_str(response_id);
    w.key("object");
    w.val_str("response");
    w.key("created_at");
    w.val_i64(created_ts);
    w.key("status");
    w.val_str("in_progress");
    w.key("model");
    w.val_str(model);
    w.end_obj();
    w.end_obj();
    out.append("\n\n");
}

void append_openai_responses_sse_delta(std::string& out, std::string_view response_id,
                                       const CanonicalStreamDelta& delta) {
    if (delta.content_delta.empty()) return;
    out.append("event: response.output_text.delta\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("response.output_text.delta");
    w.key("response_id");
    w.val_str(response_id);
    w.key("delta");
    w.val_str(delta.content_delta);
    w.end_obj();
    out.append("\n\n");
}

void append_openai_responses_sse_completed(std::string& out, const CanonicalCompletion& comp) {
    out.append("event: response.completed\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("response.completed");
    w.key("response");
    w.val_raw_json(encode_openai_responses_response(comp));
    w.end_obj();
    out.append("\n\n");
}

void append_anthropic_sse_start(std::string& out, std::string_view response_id,
                                std::string_view model, std::uint32_t input_tokens) {
    out.append("event: message_start\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("message_start");
    w.key("message");
    w.begin_obj();
    w.key("id");
    w.val_str(response_id);
    w.key("type");
    w.val_str("message");
    w.key("role");
    w.val_str("assistant");
    w.key("model");
    w.val_str(model);
    w.key("content");
    w.begin_arr();
    w.end_arr();
    w.key("usage");
    w.begin_obj();
    w.key("input_tokens");
    w.val_u64(input_tokens);
    w.key("output_tokens");
    w.val_u64(0);
    w.end_obj();
    w.end_obj();
    w.end_obj();
    out.append("\n\n");
}

void append_anthropic_sse_text_delta(std::string& out, std::uint32_t block_index,
                                     std::string_view text_delta) {
    out.append("event: content_block_delta\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("content_block_delta");
    w.key("index");
    w.val_u64(block_index);
    w.key("delta");
    w.begin_obj();
    w.key("type");
    w.val_str("text_delta");
    w.key("text");
    w.val_str(text_delta);
    w.end_obj();
    w.end_obj();
    out.append("\n\n");
}

void append_anthropic_sse_thinking_delta(std::string& out, std::uint32_t block_index,
                                         std::string_view thinking_delta) {
    out.append("event: content_block_delta\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("content_block_delta");
    w.key("index");
    w.val_u64(block_index);
    w.key("delta");
    w.begin_obj();
    w.key("type");
    w.val_str("thinking_delta");
    w.key("thinking");
    w.val_str(thinking_delta);
    w.end_obj();
    w.end_obj();
    out.append("\n\n");
}

void append_anthropic_sse_stop(std::string& out, std::string_view stop_reason,
                               std::uint32_t output_tokens) {
    out.append("event: message_delta\ndata: ");
    {
        Writer w(out);
        w.begin_obj();
        w.key("type");
        w.val_str("message_delta");
        w.key("delta");
        w.begin_obj();
        w.key("stop_reason");
        w.val_str(stop_reason);
        w.end_obj();
        w.key("usage");
        w.begin_obj();
        w.key("output_tokens");
        w.val_u64(output_tokens);
        w.end_obj();
        w.end_obj();
    }
    out.append("\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
}

// ---------- Non-streaming JSON Encoders ----------

std::string encode_openai_chat_response(const CanonicalCompletion& comp) {
    std::string out;
    out.reserve(256 + comp.content.size() + comp.reasoning.size());
    Writer w(out);
    w.begin_obj();
    w.key("id");
    w.val_str(comp.response_id);
    w.key("object");
    w.val_str("chat.completion");
    w.key("created");
    w.val_i64(comp.created_ts);
    w.key("model");
    w.val_str(comp.model);
    w.key("choices");
    w.begin_arr();
    w.begin_obj();
    w.key("index");
    w.val_u64(0);
    w.key("message");
    w.begin_obj();
    w.key("role");
    w.val_str("assistant");
    if (!comp.reasoning.empty()) {
        w.key("reasoning_content");
        w.val_str(comp.reasoning);
    }
    if (!comp.content.empty() || comp.tool_calls.empty()) {
        w.key("content");
        w.val_str(comp.content);
    } else {
        w.key("content");
        w.val_null();
    }
    if (!comp.tool_calls.empty()) {
        w.key("tool_calls");
        w.begin_arr();
        for (const auto& tc : comp.tool_calls) {
            w.begin_obj();
            w.key("id");
            w.val_str(tc.id);
            w.key("type");
            w.val_str("function");
            w.key("function");
            w.begin_obj();
            w.key("name");
            w.val_str(tc.name);
            w.key("arguments");
            w.val_str(tc.arguments_json);
            w.end_obj();
            w.end_obj();
        }
        w.end_arr();
    }
    w.end_obj();
    w.key("finish_reason");
    w.val_str(comp.finish_reason);
    w.end_obj();
    w.end_arr();
    w.key("usage");
    write_usage_object(w, comp.usage);
    w.end_obj();
    return out;
}

std::string encode_openai_completions_response(const CanonicalCompletion& comp) {
    std::string out;
    out.reserve(192 + comp.content.size());
    Writer w(out);
    w.begin_obj();
    w.key("id");
    w.val_str(comp.response_id);
    w.key("object");
    w.val_str("text_completion");
    w.key("created");
    w.val_i64(comp.created_ts);
    w.key("model");
    w.val_str(comp.model);
    w.key("choices");
    w.begin_arr();
    w.begin_obj();
    w.key("index");
    w.val_u64(0);
    w.key("text");
    w.val_str(comp.content);
    w.key("finish_reason");
    w.val_str(comp.finish_reason);
    w.end_obj();
    w.end_arr();
    w.key("usage");
    write_usage_object(w, comp.usage);
    w.end_obj();
    return out;
}

std::string encode_openai_responses_response(const CanonicalCompletion& comp) {
    std::string out;
    out.reserve(256 + comp.content.size());
    Writer w(out);
    w.begin_obj();
    w.key("id");
    w.val_str(comp.response_id);
    w.key("object");
    w.val_str("response");
    w.key("created_at");
    w.val_i64(comp.created_ts);
    w.key("status");
    w.val_str("completed");
    w.key("model");
    w.val_str(comp.model);
    w.key("output_text");
    w.val_str(comp.content);
    w.key("output");
    w.begin_arr();
    w.begin_obj();
    w.key("type");
    w.val_str("message");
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
    w.end_arr();
    w.key("usage");
    w.begin_obj();
    w.key("input_tokens");
    w.val_u64(comp.usage.prompt_tokens);
    w.key("output_tokens");
    w.val_u64(comp.usage.completion_tokens);
    w.key("total_tokens");
    w.val_u64(static_cast<std::uint64_t>(comp.usage.prompt_tokens) + comp.usage.completion_tokens);
    w.end_obj();
    w.end_obj();
    return out;
}

std::string encode_anthropic_messages_response(const CanonicalCompletion& comp) {
    std::string out;
    out.reserve(256 + comp.content.size() + comp.reasoning.size());
    Writer w(out);
    w.begin_obj();
    w.key("id");
    w.val_str(comp.response_id);
    w.key("type");
    w.val_str("message");
    w.key("role");
    w.val_str("assistant");
    w.key("model");
    w.val_str(comp.model);
    w.key("content");
    w.begin_arr();
    if (!comp.reasoning.empty()) {
        w.begin_obj();
        w.key("type");
        w.val_str("thinking");
        w.key("thinking");
        w.val_str(comp.reasoning);
        w.end_obj();
    }
    if (!comp.content.empty() || comp.tool_calls.empty()) {
        w.begin_obj();
        w.key("type");
        w.val_str("text");
        w.key("text");
        w.val_str(comp.content);
        w.end_obj();
    }
    for (const auto& tc : comp.tool_calls) {
        w.begin_obj();
        w.key("type");
        w.val_str("tool_use");
        w.key("id");
        w.val_str(tc.id);
        w.key("name");
        w.val_str(tc.name);
        w.key("input");
        w.val_raw_json(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
        w.end_obj();
    }
    w.end_arr();
    w.key("stop_reason");
    w.val_str(comp.tool_calls.empty() ? "end_turn" : "tool_use");
    w.key("usage");
    write_usage_object(w, comp.usage, /*anthropic_style=*/true);
    w.end_obj();
    return out;
}

std::string encode_error_json(int http_status, std::string_view error_type,
                              std::string_view message) {
    std::string out;
    Writer w(out);
    w.begin_obj();
    w.key("error");
    w.begin_obj();
    w.key("type");
    w.val_str(error_type);
    w.key("message");
    w.val_str(message);
    w.key("code");
    w.val_i64(http_status);
    w.end_obj();
    w.end_obj();
    return out;
}

std::string encode_models_list_json(std::span<const std::string> model_ids) {
    std::string out;
    Writer w(out);
    w.begin_obj();
    w.key("object");
    w.val_str("list");
    w.key("data");
    w.begin_arr();
    for (const auto& id : model_ids) {
        w.begin_obj();
        w.key("id");
        w.val_str(id);
        w.key("object");
        w.val_str("model");
        w.key("owned_by");
        w.val_str("ninfer");
        w.end_obj();
    }
    w.end_arr();
    w.end_obj();
    return out;
}

std::string render_prometheus_metrics(const PrometheusMetricsSnapshot& snap) {
    std::string out;
    out.reserve(512 + snap.instances.size() * 192);
    char buf[256];
    const auto add_u64 = [&](const char* name, std::uint64_t val) {
        std::snprintf(buf, sizeof(buf), "%s %llu\n", name, static_cast<unsigned long long>(val));
        out.append(buf);
    };
    const auto add_f64 = [&](const char* name, double val) {
        std::snprintf(buf, sizeof(buf), "%s %.6f\n", name, val);
        out.append(buf);
    };
    add_u64("ninfer_requests_total", snap.requests_total);
    add_u64("ninfer_requests_active", snap.requests_active);
    add_u64("ninfer_requests_queued", snap.requests_queued);
    add_u64("ninfer_tokens_generated_total", snap.tokens_generated_total);
    add_u64("ninfer_preemptions_total", snap.preemptions_total);
    add_u64("ninfer_mux_errors_total", snap.mux_errors_total);
    add_f64("ninfer_kv_peak_utilization", snap.peak_kv_utilization);
    for (const auto& inst : snap.instances) {
        std::snprintf(buf, sizeof(buf),
                      "ninfer_instance_kv_utilization{instance=\"%s\",role=\"%s\",healthy=\"%d\","
                      "draining=\"%d\"} %.6f\n",
                      inst.instance_id.c_str(), inst.role.c_str(), inst.healthy ? 1 : 0,
                      inst.draining ? 1 : 0, inst.kv_utilization);
        out.append(buf);
    }
    return out;
}

} // namespace ninfer::protocol
