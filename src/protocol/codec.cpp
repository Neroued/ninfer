#include "ninfer/protocol/codec.h"
#include "ninfer/protocol/sse_emitter.h"

#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/obs/json_codec.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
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

void parse_response_format(Val rf, std::optional<text::OutputConstraint>& out,
                           std::string_view raw_body, std::string_view rf_ptr) {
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
        out = text::OutputConstraint::json_object();
        return;
    }
    if (kind == "json_schema") {
        const Val js = rf.find("json_schema");
        const Val sc = js.is_object() ? js.find("schema") : rf.find("schema");
        if (!sc.valid() || !sc.is_object()) {
            bad_request("json_schema response_format requires a schema object");
        }
        // A12: Re-parse schema subtree with raw_numbers=true so decimal literals like
        // 0.10000000000000001 reach json_number_check unrounded!
        std::string schema_src;
        if (!raw_body.empty()) {
            try {
                const auto raw_doc = Doc::parse(raw_body, {.raw_numbers = true});
                const Val raw_rf   = raw_doc.ptr(rf_ptr);
                if (raw_rf.is_object()) {
                    const Val rjs = raw_rf.find("json_schema");
                    const Val rsc = rjs.is_object() ? rjs.find("schema") : raw_rf.find("schema");
                    if (rsc.is_object()) schema_src = rsc.dump();
                }
            } catch (...) {}
        }
        if (schema_src.empty()) schema_src = sc.dump();
        out = text::OutputConstraint::json_schema(std::move(schema_src));
        return;
    }
    bad_request("unsupported response_format.type: " + std::string(kind));
}

void parse_output_controls(Val root, std::string_view body, CanonicalRequest& req) {
    if (const auto mode = root.find("tool_constraints"); mode && !mode.is_null()) {
        const auto value = mode.try_string();
        if (value == "auto")
            req.tool_constraints = ToolStrictLevel::Auto;
        else if (value == "basic" || value == "function")
            req.tool_constraints = ToolStrictLevel::Function;
        else if (value == "parameter")
            req.tool_constraints = ToolStrictLevel::Parameter;
        else
            bad_request("tool_constraints must be auto, basic, function or parameter",
                        "/tool_constraints");
    }

    const auto set = [&](std::string_view kind, Val value, const std::string& path) {
        if (req.constraint) bad_request("conflicting output constraints", path);
        if (kind == "choice") {
            if (!value.is_array() || value.empty())
                bad_request("choice requires a non-empty array of strings", path);
            std::vector<std::string> choices;
            for (auto item : value.array()) {
                if (!item.is_string()) bad_request("choice entries must be strings", path);
                choices.emplace_back(item.as_string());
            }
            req.constraint = text::OutputConstraint::choice(std::move(choices));
        } else if (kind == "json") {
            if (value.is_string()) {
                try {
                    const auto schema = Doc::parse(value.as_string());
                    if (!schema.root().is_object() && !schema.root().is_bool())
                        bad_request("expected JSON Schema object or boolean", path);
                } catch (const JsonError&) { bad_request("invalid JSON Schema text", path); }
                req.constraint = text::OutputConstraint::json_schema(std::string(value.as_string()));
            } else if (value.is_object() || value.is_bool()) {
                req.constraint = text::OutputConstraint::json_schema(
                    Doc::parse(body, {.raw_numbers = true}).ptr(path).dump());
            } else {
                bad_request("expected JSON Schema object or boolean", path);
            }
        } else if (kind == "regex" || kind == "grammar") {
            if (!value.is_string() || (kind == "grammar" && value.as_string().empty()))
                bad_request("invalid " + std::string(kind) + " constraint", path);
            std::string source(value.as_string());
            req.constraint = kind == "regex" ? text::OutputConstraint::regex(std::move(source))
                                             : text::OutputConstraint::grammar(std::move(source));
        } else {
            bad_request("unknown structured_outputs option: " + std::string(kind), path);
        }
    };
    if (const auto so = root.find("structured_outputs"); so && !so.is_null()) {
        if (!so.is_object() || so.size() != 1)
            bad_request("structured_outputs requires exactly one option", "/structured_outputs");
        const auto [kind, value] = *so.object().begin();
        set(kind, value, "/structured_outputs/" + std::string(kind));
    }
    for (const std::string_view key :
         {"guided_choice", "guided_regex", "guided_grammar", "guided_json", "grammar"}) {
        if (const auto value = root.find(key); value && !value.is_null())
            set(key.starts_with("guided_") ? key.substr(7) : key, value, "/" + std::string(key));
    }
}

void parse_openai_tool_calls(Val tc_arr, std::vector<ToolCallRecord>& out) {
    if (!tc_arr.valid() || tc_arr.is_null()) return;
    if (!tc_arr.is_array()) bad_request("message.tool_calls must be an array");
    for (const Val item : tc_arr.array()) {
        if (!item.is_object()) bad_request("tool_call entry must be an object");
        const Val fn = item.find("function");
        if (!fn.is_object()) bad_request("tool_call requires function object");
        ToolCallRecord rec;
        rec.id   = std::string(item.find("id").try_string().value_or(""));
        rec.name = std::string(fn.find("name").try_string().value_or(""));
        if (rec.name.empty()) bad_request("tool_call function requires name");
        const Val args = fn.find("arguments");
        if (args.is_string()) {
            rec.arguments_json = std::string(args.as_string());
        } else if (args.valid() && !args.is_null()) {
            rec.arguments_json = args.dump();
        } else {
            rec.arguments_json = "{}";
        }
        out.push_back(std::move(rec));
    }
}

void append_text_part(ChatMessage& msg, std::string_view txt) {
    if (txt.empty()) return;
    msg.content.append(txt);
    ContentPart p;
    p.kind = ContentPart::Kind::Text;
    p.text.assign(txt);
    msg.parts.push_back(std::move(p));
}

void append_media_part(ChatMessage& msg, std::string kind, std::string uri) {
    if (uri.empty()) return;
    const std::size_t idx = msg.media.size();
    msg.media.push_back(MediaRef{std::move(kind), std::move(uri)});
    ContentPart p;
    p.kind        = ContentPart::Kind::Media;
    p.media_index = idx;
    msg.parts.push_back(std::move(p));
}

std::string parse_effort(Val value, std::string_view path, bool template_kwarg = false) {
    if (value.is_string()) {
        const auto raw  = value.as_string();
        const auto name = template_kwarg ? canonical_effort(raw) : raw;
        if (name == "none" || name == "minimal" || name == "low" || name == "medium" ||
            name == "high" || name == "xhigh" || name == "max")
            return std::string(name);
        if (!name.empty() && name.find_first_not_of("0123456789") == name.npos) {
            if (name == "100" || (name.size() <= 2 && name.front() != '0'))
                return std::string(name);
        } else if (template_kwarg) {
            // Other named template options belong to the selected frontend.
            return {};
        }
    } else if (const auto n = value.try_u64(); n && *n >= 1 && *n <= 100) {
        return std::to_string(*n);
    }
    bad_request("reasoning effort must be none, minimal, low, medium, high, xhigh, max "
                "or an integer in [1, 100]",
                std::string(path));
}

std::optional<bool> parse_optional_bool(Val obj, std::string_view key, std::string_view ptr) {
    const Val v = obj.find(key);
    if (!v.valid() || v.is_null()) return std::nullopt;
    if (!v.is_bool()) bad_request(std::string(key) + " must be a boolean", std::string(ptr));
    return v.as_bool();
}

void parse_content_into_message(Val content_v, ChatMessage& msg, bool anthropic_mode = false) {
    if (!content_v.valid() || content_v.is_null()) return;
    if (content_v.is_string()) {
        append_text_part(msg, content_v.as_string());
        return;
    }
    if (!content_v.is_array()) {
        bad_request("message content must be a string or array of content parts");
    }
    for (const Val part : content_v.array()) {
        if (part.is_string()) {
            append_text_part(msg, part.as_string());
            continue;
        }
        if (!part.is_object()) bad_request("content part must be an object");
        const auto ptype = part.find("type").try_string().value_or("");
        if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
            if (const auto txt = part.find("text").try_string()) { append_text_part(msg, *txt); }
        } else if (ptype == "thinking") {
            if (const auto th = part.find("thinking").try_string()) {
                if (!msg.reasoning_content.empty()) msg.reasoning_content.push_back('\n');
                msg.reasoning_content.append(*th);
            }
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
            append_media_part(msg, "image", std::move(uri));
        } else if (ptype == "image" && anthropic_mode) {
            const Val src = part.find("source");
            if (src.is_object()) {
                const auto stype = src.find("type").try_string().value_or("");
                if (stype == "url") {
                    if (const auto u = src.find("url").try_string(); u && !u->empty()) {
                        append_media_part(msg, "image", std::string(*u));
                    }
                } else if (stype == "base64") {
                    const auto mt   = src.find("media_type").try_string().value_or("image/png");
                    const auto data = src.find("data").try_string().value_or("");
                    if (!data.empty()) {
                        append_media_part(
                            msg, "image",
                            "data:" + std::string(mt) + ";base64," + std::string(data));
                    }
                }
            }
        } else if (ptype == "video_url" || ptype == "input_video") {
            std::string uri;
            const Val vu = part.find("video_url");
            if (vu.is_string()) {
                uri = std::string(vu.as_string());
            } else if (vu.is_object() && vu.find("url").is_string()) {
                uri = std::string(vu.find("url").as_string());
            } else if (part.find("url").is_string()) {
                uri = std::string(part.find("url").as_string());
            }
            append_media_part(msg, "video", std::move(uri));
        } else if (ptype == "tool_use" && anthropic_mode) {
            ToolCallRecord tc;
            tc.id   = std::string(part.find("id").try_string().value_or(""));
            tc.name = std::string(part.find("name").try_string().value_or(""));
            if (!tc.name.empty()) {
                const Val inp     = part.find("input");
                tc.arguments_json = inp.valid() && !inp.is_null() ? inp.dump() : "{}";
                msg.tool_calls.push_back(std::move(tc));
            }
        } else if (ptype == "tool_result" && anthropic_mode) {
            msg.role         = "tool";
            msg.tool_call_id = std::string(part.find("tool_use_id").try_string().value_or(""));
            if (const auto ie = parse_optional_bool(part, "is_error", "/messages")) {
                msg.tool_result_is_error = *ie;
            }
            const Val rc = part.find("content");
            if (rc.is_string()) {
                append_text_part(msg, rc.as_string());
            } else if (rc.is_array()) {
                parse_content_into_message(rc, msg, true);
            }
        }
    }
}

// Responses names are flattened for the model only. A literal "__" can occur on
// either side, so every identity in this request must agree on the inverse.
struct ResponseNames {
    struct Identity {
        std::string group;
        std::string name;
        bool operator==(const Identity&) const = default;
    };

    std::unordered_map<std::string, Identity> identities;

    std::string lower(std::string_view name, std::string_view group, std::string_view path) {
        const auto valid = [](std::string_view part) {
            return !part.empty() && part.size() <= 64 &&
                   part.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                          "0123456789_-") == part.npos;
        };
        if (!valid(name) || (!group.empty() && !valid(group)))
            bad_request("invalid Responses function name or namespace", std::string(path));
        auto internal =
            group.empty() ? std::string(name) : std::string(group) + "__" + std::string(name);
        if (internal.size() > 128)
            bad_request("namespaced function name exceeds 128 bytes", std::string(path));
        Identity id{std::string(group), std::string(name)};
        const auto [pos, inserted] = identities.try_emplace(internal, id);
        if (!inserted && pos->second != id)
            bad_request("function identity collision: " + internal, std::string(path));
        return internal;
    }

    std::string read(Val item, std::string_view path) {
        const auto ns    = item.find("namespace");
        const auto group = ns.try_string().value_or("");
        if (ns && !ns.is_null() && group.empty())
            bad_request("namespace requires a non-empty string", std::string(path));
        return lower(item.find("name").try_string().value_or(""), group, path);
    }
};

ToolDefinition parse_function(Val fn, bool anthropic) {
    if (!fn.is_object()) bad_request("tool function must be an object", "/tools");
    ToolDefinition def;
    for (const auto& [key, value] : fn.object()) {
        if (value.is_null()) continue;
        if (key == "name") {
            if (!value.is_string()) bad_request("tool name must be a string", "/tools");
            def.name = value.as_string();
            def.prompt_fields.push_back(ToolPromptField::Name);
        } else if (key == "description") {
            if (!value.is_string()) bad_request("tool description must be a string", "/tools");
            def.description     = value.as_string();
            def.has_description = true;
            def.prompt_fields.push_back(ToolPromptField::Description);
        } else if (key == (anthropic ? "input_schema" : "parameters")) {
            if (!value.is_object()) bad_request("tool schema must be an object", "/tools");
            def.parameters_json = value.dump();
            def.has_parameters  = true;
            def.prompt_fields.push_back(ToolPromptField::Parameters);
        } else if (key == "strict") {
            if (!value.is_bool()) bad_request("tool strict must be boolean", "/tools");
            def.strict     = value.as_bool();
            def.has_strict = true;
            def.prompt_fields.push_back(ToolPromptField::Strict);
        } else if (anthropic && key == "input_examples") {
            if (!value.is_array()) bad_request("input_examples must be an array", "/tools");
            def.input_examples_json = value.dump();
            def.prompt_fields.push_back(ToolPromptField::InputExamples);
        }
    }
    if (def.name.empty()) bad_request("tool function requires non-empty name", "/tools");
    return def;
}

void parse_tools(Val root, std::string_view body, CanonicalRequest& req,
                 ResponseNames* names = nullptr) {
    const auto tools = root.find("tools");
    if (!tools || tools.is_null()) return;
    if (!tools.is_array()) bad_request("tools must be an array", "/tools");
    // Preserve assertion spellings until strict schema preparation, including server-forced strict.
    const auto raw = Doc::parse(body, {.raw_numbers = true});
    if (names) req.raw_tools_json = raw.root().at("tools").dump();
    std::unordered_set<std::string> declarations, groups;
    const auto add = [&](Val item, std::string_view group = {}, std::string_view context = {}) {
        if (!item.is_object()) bad_request("tool entry must be an object", "/tools");
        const auto kind      = item.find("type").try_string().value_or("");
        const bool anthropic = req.api == ApiFormat::AnthropicMessages;
        if (!anthropic && kind != "function" && (names || item.contains("type")))
            bad_request("unsupported tool type: " + std::string(kind), "/tools");
        const auto fn = req.api == ApiFormat::OpenAiChat && item.contains("function")
                            ? item.at("function")
                            : item;
        auto def      = parse_function(fn, anthropic);
        if (names) {
            if (item.find("namespace") && !item.at("namespace").is_null())
                bad_request("declare namespaces with a namespace tool", "/tools");
            def.wire_namespace = group;
            def.wire_name      = def.name;
            def.name           = names->lower(def.wire_name, group, "/tools");
            if (!declarations.insert(def.name).second)
                bad_request("duplicate function tool: " + def.name, "/tools");
            if (!context.empty()) {
                if (!def.has_description) {
                    auto name = std::ranges::find(def.prompt_fields, ToolPromptField::Name);
                    def.prompt_fields.insert(name + 1, ToolPromptField::Description);
                }
                def.description = std::string(context) +
                                  (def.description.empty() ? "" : "\n\n" + def.description);
            }
        }
        req.tools.push_back(std::move(def));
    };
    for (const auto item : raw.root().at("tools").array()) {
        if (!names || item.find("type").try_string() != "namespace") {
            add(item);
            continue;
        }
        const auto group  = item.find("name").try_string().value_or("");
        const auto nested = item.find("tools");
        if (group.empty() || !nested.is_array() || nested.empty())
            bad_request("namespace requires a name and a non-empty tools array", "/tools");
        if (!groups.emplace(group).second) bad_request("duplicate tool namespace", "/tools");
        const auto desc = item.find("description");
        if (desc && !desc.is_null() && !desc.is_string())
            bad_request("namespace description must be a string", "/tools");
        for (const auto child : nested.array()) add(child, group, desc.try_string().value_or(""));
    }
}

std::string choice_name(Val item, ResponseNames* names) {
    if (names && item.find("type").try_string() != "function")
        bad_request("only function tool choices are supported", "/tool_choice");
    const auto fn = item.find("function").is_object() ? item.at("function") : item;
    if (names) return names->read(fn, "/tool_choice");
    const auto name = fn.find("name").try_string();
    if (!name || name->empty()) bad_request("tool choice requires function name", "/tool_choice");
    return std::string(*name);
}

void parse_allowed_tools_object(Val obj, ToolChoice& out, ResponseNames* identities) {
    if (!obj.is_object()) bad_request("allowed_tools must be an object", "/tool_choice");
    const auto mode_s = obj.find("mode").try_string().value_or("auto");
    if (mode_s == "auto") {
        out.mode = ToolChoiceMode::Auto;
    } else if (mode_s == "required") {
        out.mode = ToolChoiceMode::Required;
    } else {
        bad_request("allowed_tools.mode must be 'auto' or 'required'", "/tool_choice");
    }
    const Val list = obj.find("tools");
    if (!list.is_array()) bad_request("allowed_tools.tools must be an array", "/tool_choice");
    std::vector<std::string> names;
    names.reserve(list.size());
    for (const Val item : list.array()) {
        if (!item.is_object()) {
            bad_request("allowed_tools.tools entries must be objects", "/tool_choice");
        }
        names.push_back(choice_name(item, identities));
    }
    out.allowed_names = std::move(names);
}

void parse_tool_choice(Val tc, ToolChoice& out, bool anthropic_mode = false,
                       ResponseNames* names = nullptr) {
    if (!tc.valid() || tc.is_null()) return;
    if (tc.is_string()) {
        const auto s = tc.as_string();
        if (s == "auto") {
            out.mode = ToolChoiceMode::Auto;
            return;
        }
        if (s == "none") {
            out.mode = ToolChoiceMode::None;
            return;
        }
        if (s == "required" || (anthropic_mode && s == "any")) {
            out.mode = ToolChoiceMode::Required;
            return;
        }
        bad_request("tool_choice must be 'auto', 'none', 'required', or a tool choice object",
                    "/tool_choice");
    }
    if (tc.is_object()) {
        if (const auto dpu = parse_optional_bool(tc, "disable_parallel_tool_use", "/tool_choice")) {
            if (*dpu) out.parallel = false;
        }
        const auto t = tc.find("type").try_string();
        if (!t || t->empty()) bad_request("tool_choice object requires string type", "/tool_choice");
        if (*t == "auto") {
            out.mode = ToolChoiceMode::Auto;
            return;
        }
        if (*t == "none") {
            out.mode = ToolChoiceMode::None;
            return;
        }
        if (*t == "any" && anthropic_mode) {
            out.mode = ToolChoiceMode::Required;
            return;
        }
        if (*t == "allowed_tools") {
            const Val inner = tc.find("allowed_tools");
            parse_allowed_tools_object(inner.is_object() ? inner : tc, out, names);
            return;
        }
        if (*t == "function") {
            out.mode          = ToolChoiceMode::Required;
            out.allowed_names = std::vector<std::string>{choice_name(tc, names)};
            out.parallel      = false;
            return;
        }
        if (*t == "tool" && anthropic_mode) {
            const auto name = tc.find("name").try_string();
            if (!name || name->empty()) {
                bad_request("anthropic tool_choice type 'tool' requires non-empty name",
                            "/tool_choice");
            }
            out.mode          = ToolChoiceMode::Required;
            out.allowed_names = std::vector<std::string>{std::string(*name)};
            return;
        }
        bad_request("unsupported tool_choice type: " + std::string(*t), "/tool_choice");
    }
    bad_request("tool_choice must be a string or object", "/tool_choice");
}

void parse_parallel_tool_calls(Val r, ToolChoice& out) {
    if (const auto p = parse_optional_bool(r, "parallel_tool_calls", "/parallel_tool_calls")) {
        out.parallel = out.parallel && *p;
    }
}

void parse_template_and_thinking_options(Val r, CanonicalRequest& req,
                                         bool responses_mode = false) {
    req.enable_thinking   = parse_optional_bool(r, "enable_thinking", "/enable_thinking");
    req.preserve_thinking = parse_optional_bool(r, "preserve_thinking", "/preserve_thinking");

    const Val effort_v = r.find("reasoning_effort");
    if (effort_v.valid() && !effort_v.is_null()) {
        req.reasoning_effort = parse_effort(effort_v, "/reasoning_effort");
    } else if (responses_mode) {
        const auto effort = r.find("reasoning").find("effort");
        if (effort && !effort.is_null())
            req.reasoning_effort = parse_effort(effort, "/reasoning/effort");
    }

    const Val ctk = r.find("chat_template_kwargs");
    if (ctk.valid() && !ctk.is_null()) {
        if (!ctk.is_object()) {
            bad_request("chat_template_kwargs must be an object", "/chat_template_kwargs");
        }
        req.chat_template_kwargs_json = ctk.dump();

        auto merge_bool = [&](std::string_view key, std::optional<bool>& target) {
            const auto nested = parse_optional_bool(ctk, key, "/chat_template_kwargs");
            if (nested.has_value()) {
                if (target.has_value() && *target != *nested) {
                    bad_request("conflicting " + std::string(key) + " values",
                                "/" + std::string(key));
                }
                target = nested;
            }
        };
        merge_bool("enable_thinking", req.enable_thinking);
        merge_bool("preserve_thinking", req.preserve_thinking);

        const Val nested_effort = ctk.find("reasoning_effort");
        if (nested_effort.valid() && !nested_effort.is_null()) {
            const auto effort =
                parse_effort(nested_effort, "/chat_template_kwargs/reasoning_effort",
                             /*template_kwarg=*/true);
            if (req.reasoning_effort && *req.reasoning_effort != effort)
                bad_request("conflicting reasoning_effort values", "/reasoning_effort");
            if (!effort.empty()) req.reasoning_effort = effort;
        }
    }

    if (const auto v = r.find("thinking_budget"); v && !v.is_null()) {
        const auto budget = v.try_u64();
        if (!budget || !*budget || *budget > UINT32_MAX)
            bad_request("thinking_budget must be a positive integer", "/thinking_budget");
        if (req.enable_thinking == false)
            throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                               "thinking_budget conflicts with disabled thinking",
                               "/thinking_budget", RequestErrorSource::Request);
        req.thinking_budget = static_cast<std::uint32_t>(*budget);
    }

    if (req.reasoning_effort.has_value()) {
        const bool implies_thinking = (*req.reasoning_effort != "none");
        if (req.enable_thinking.has_value() && *req.enable_thinking != implies_thinking) {
            bad_request("reasoning_effort conflicts with enable_thinking", "/reasoning_effort");
        }
    }

    if (const auto cfm =
            parse_optional_bool(r, "continue_final_message", "/continue_final_message")) {
        req.continue_final_message = *cfm;
    }
    req.add_generation_prompt =
        parse_optional_bool(r, "add_generation_prompt", "/add_generation_prompt");
    if (req.continue_final_message && req.add_generation_prompt.value_or(false)) {
        bad_request("continue_final_message and add_generation_prompt cannot both be true",
                    "/continue_final_message");
    }
}

void require_single_choice(Val root) {
    if (const auto n = root.find("n"); n && !n.is_null() && n.try_u64() != 1)
        bad_request("n must be the integer 1", "/n");
}

void parse_common_sampling(Val root, SamplingParams& sp) {
    auto number = [&](std::string_view key, double lo, double hi) -> std::optional<float> {
        const Val v = root.find(key);
        if (!v.valid() || v.is_null()) return {};
        if (!v.is_number())
            bad_request(std::string(key) + " must be a number", "/" + std::string(key));
        const double d = v.as_f64();
        if (!std::isfinite(d) || d < lo || d > hi || !std::isfinite(static_cast<float>(d))) {
            bad_request(std::string(key) + " is outside the supported range",
                        "/" + std::string(key));
        }
        return static_cast<float>(d);
    };
    sp.temperature       = number("temperature", 0, 2);
    sp.top_p             = number("top_p", 0, 1);
    sp.min_p             = number("min_p", 0, 1);
    sp.presence_penalty  = number("presence_penalty", -2, 2);
    sp.frequency_penalty = number("frequency_penalty", -2, 2);
    if (const auto v = root.find("top_k"); v.valid() && !v.is_null()) {
        const auto k = v.try_i64();
        if (!k || *k < 0 || *k > std::numeric_limits<std::int32_t>::max()) {
            bad_request("top_k must be a non-negative 32-bit integer", "/top_k");
        }
        sp.top_k = static_cast<std::int32_t>(*k);
    }
    if (const auto rp = number("repetition_penalty", 0, std::numeric_limits<float>::max())) {
        if (*rp <= 0) bad_request("repetition_penalty must be > 0", "/repetition_penalty");
        sp.repetition_penalty = *rp;
    }
    auto parse_max_tok = [&](const char* key) -> bool {
        const Val v = root.find(key);
        if (!v.valid() || v.is_null()) return false;
        const auto u = v.try_u64();
        if (!u || *u == 0 || *u > UINT32_MAX) {
            bad_request(std::string(key) + " must be a positive integer", std::string("/") + key);
        }
        sp.max_tokens = static_cast<std::uint32_t>(*u);
        return true;
    };
    if (!parse_max_tok("max_completion_tokens") && !parse_max_tok("max_tokens")) {
        (void)parse_max_tok("max_output_tokens");
    }
    if (const Val v = root.find("min_tokens"); v.valid() && !v.is_null()) {
        const auto mt = v.try_u64();
        if (!mt || *mt > UINT32_MAX) bad_request("invalid min_tokens", "/min_tokens");
        sp.min_tokens = static_cast<std::uint32_t>(*mt);
    }
    sp.ignore_eos = parse_optional_bool(root, "ignore_eos", "/ignore_eos").value_or(false);
    if (const Val lp_v = root.find("logprobs"); lp_v.is_bool()) {
        sp.return_logprobs = lp_v.as_bool();
    } else if (const auto lp_n = lp_v.try_u64()) {
        if (*lp_n > 20) bad_request("logprobs must be <= 20", "/logprobs");
        sp.return_logprobs = true;
        sp.top_logprobs    = static_cast<std::uint32_t>(*lp_n);
    } else if (lp_v.valid() && !lp_v.is_null()) {
        bad_request("logprobs must be a boolean or integer in [0, 20]", "/logprobs");
    }
    if (const Val v = root.find("top_logprobs"); v.valid() && !v.is_null()) {
        const auto tlp = v.try_u64();
        if (!tlp || *tlp > 20) bad_request("top_logprobs must be <= 20", "/top_logprobs");
        sp.top_logprobs    = static_cast<std::uint32_t>(*tlp);
        sp.return_logprobs = true;
    }
    if (const Val v = root.find("seed"); v.valid() && !v.is_null()) {
        sp.seed = v.try_i64();
        if (!sp.seed) bad_request("seed must be a signed 64-bit integer", "/seed");
    }
    parse_stop_strings(root.find("stop"), sp.stop_strings);
}

void write_logprob_float(Writer& w, float v) {
    if (std::isfinite(v)) {
        w.val_f64(static_cast<double>(v));
    } else {
        w.val_null();
    }
}

void write_logprob_bytes(Writer& w, const std::vector<std::uint8_t>& bytes) {
    w.key("bytes");
    w.begin_arr();
    for (std::uint8_t b : bytes) { w.val_u64(b); }
    w.end_arr();
}

void write_openai_chat_logprobs(Writer& w, const std::vector<TokenLogprobEntry>& entries) {
    w.key("logprobs");
    w.begin_obj();
    w.key("content");
    w.begin_arr();
    for (const auto& e : entries) {
        w.begin_obj();
        w.key("token");
        w.val_str(e.token);
        w.key("logprob");
        write_logprob_float(w, e.logprob);
        write_logprob_bytes(w, e.bytes);
        w.key("top_logprobs");
        w.begin_arr();
        for (const auto& top : e.top_logprobs) {
            w.begin_obj();
            w.key("token");
            w.val_str(top.token);
            w.key("logprob");
            write_logprob_float(w, top.logprob);
            write_logprob_bytes(w, top.bytes);
            w.end_obj();
        }
        w.end_arr();
        w.end_obj();
    }
    w.end_arr();
    w.end_obj();
}

void write_openai_completions_logprobs(Writer& w, const std::vector<TokenLogprobEntry>& entries) {
    w.key("logprobs");
    w.begin_obj();
    w.key("tokens");
    w.begin_arr();
    for (const auto& e : entries) { w.val_str(e.token); }
    w.end_arr();
    w.key("token_logprobs");
    w.begin_arr();
    for (const auto& e : entries) { write_logprob_float(w, e.logprob); }
    w.end_arr();
    w.key("top_logprobs");
    w.begin_arr();
    for (const auto& e : entries) {
        if (e.top_logprobs.empty()) {
            w.val_null();
        } else {
            w.begin_obj();
            for (const auto& top : e.top_logprobs) {
                w.key(top.token);
                write_logprob_float(w, top.logprob);
            }
            w.end_obj();
        }
    }
    w.end_arr();
    w.end_obj();
}

void write_usage_object(Writer& w, const UsageStats& u, bool anthropic_style = false) {
    w.begin_obj();
    if (anthropic_style) {
        w.key("input_tokens");
        const std::uint32_t uncached_input =
            u.prompt_tokens >= u.cached_tokens ? u.prompt_tokens - u.cached_tokens : 0U;
        w.val_u64(uncached_input);
        w.key("cache_read_input_tokens");
        w.val_u64(u.cached_tokens);
        w.key("output_tokens");
        w.val_u64(u.completion_tokens);
    } else {
        w.key("prompt_tokens");
        w.val_u64(u.prompt_tokens);
        w.key("completion_tokens");
        w.val_u64(u.completion_tokens);
        w.key("total_tokens");
        w.val_u64(static_cast<std::uint64_t>(u.prompt_tokens) + u.completion_tokens);
        w.key("prompt_tokens_details");
        w.begin_obj();
        w.key("cached_tokens");
        w.val_u64(u.cached_tokens);
        w.end_obj();
        if (u.reasoning_tokens > 0U) {
            w.key("completion_tokens_details");
            w.begin_obj();
            w.key("reasoning_tokens");
            w.val_u64(u.reasoning_tokens);
            w.end_obj();
        }
    }
    w.end_obj();
}

void append_prom_escaped_label(std::string& out, std::string_view v) {
    for (char c : v) {
        if (c == '\\') {
            out.append("\\\\");
        } else if (c == '"') {
            out.append("\\\"");
        } else if (c == '\n') {
            out.append("\\n");
        } else {
            out.push_back(c);
        }
    }
}

} // namespace

std::string_view openai_finish_reason(const CanonicalCompletion& comp) noexcept {
    if (comp.finish_reason == "length" || comp.finish_reason == "max_tokens") return "length";
    if (!comp.stop_sequence.empty() || comp.finish_reason == "stop_sequence") return "stop";
    if (comp.finish_reason == "stop" && !comp.tool_calls.empty()) return "tool_calls";
    return comp.finish_reason;
}

std::string_view map_anthropic_stop_reason(std::string_view canonical_reason, bool has_tool_calls,
                                           bool stopped_by_sequence) noexcept {
    if (canonical_reason == "length" || canonical_reason == "max_tokens") return "max_tokens";
    if (stopped_by_sequence || canonical_reason == "stop_sequence") return "stop_sequence";
    if (has_tool_calls) return "tool_use";
    if (canonical_reason == "tool_calls" || canonical_reason == "tool_use") return "tool_use";
    return "end_turn";
}

static bool requires_exact_swa(Val root) {
    const auto prompt = root.find("prompt_logprobs");
    return parse_optional_bool(root, "exact_swa", "/exact_swa").value_or(false) ||
           (prompt && !prompt.is_null() && prompt.try_bool().value_or(true)) ||
           parse_optional_bool(root, "return_hidden_states", "/return_hidden_states")
               .value_or(false) ||
           parse_optional_bool(root, "return_routed_experts", "/return_routed_experts")
               .value_or(false);
}

CanonicalRequest parse_openai_chat_request(std::string_view body) {
    const Doc doc = parse_json_object(body);
    const Val r   = doc.root();

    CanonicalRequest req;
    req.require_exact_swa = requires_exact_swa(r);
    req.api    = ApiFormat::OpenAiChat;
    req.model  = std::string(r.find("model").try_string().value_or(""));
    req.stream = r.find("stream").try_bool().value_or(false);
    require_single_choice(r);
    if (const Val so = r.find("stream_options"); so.is_object()) {
        req.include_usage = so.find("include_usage").try_bool().value_or(false);
    }
    parse_template_and_thinking_options(r, req, /*responses_mode=*/false);

    const Val msgs = r.find("messages");
    if (!msgs.is_array() || msgs.size() == 0) {
        bad_request("messages must be a non-empty array", "/messages");
    }
    for (const Val m : msgs.array()) {
        if (!m.is_object()) bad_request("each message must be an object", "/messages");
        const auto role = m.find("role").try_string();
        if (!role || role->empty()) bad_request("message requires role", "/messages");
        ChatMessage cm;
        cm.role         = std::string(*role);
        cm.name         = std::string(m.find("name").try_string().value_or(""));
        cm.tool_call_id = std::string(m.find("tool_call_id").try_string().value_or(""));
        if (const Val rc = m.find("reasoning_content"); rc.valid() && !rc.is_null()) {
            if (!rc.is_string()) {
                bad_request("message.reasoning_content must be a string", "/messages");
            }
            cm.reasoning_content = std::string(rc.as_string());
        }
        parse_content_into_message(m.find("content"), cm, false);
        parse_openai_tool_calls(m.find("tool_calls"), cm.tool_calls);
        req.messages.push_back(std::move(cm));
    }

    parse_common_sampling(r, req.sampling);
    parse_tools(r, body, req);
    parse_tool_choice(r.find("tool_choice"), req.tool_choice, /*anthropic_mode=*/false);
    parse_parallel_tool_calls(r, req.tool_choice);
    parse_response_format(r.find("response_format"), req.constraint, body, "/response_format");

    parse_output_controls(r, body, req);
    return req;
}

void validate_prompt_tokens(std::span<const TokenId> tokens, std::uint32_t vocab_size,
                            std::optional<TokenId> first_token) {
    const auto invalid = [vocab_size](TokenId id) {
        return id < 0 || (vocab_size && static_cast<std::uint32_t>(id) >= vocab_size);
    };
    if (std::ranges::any_of(tokens, invalid) || (first_token && invalid(*first_token))) {
        bad_request("token id outside model vocabulary", "/prompt");
    }
}

CanonicalRequest parse_openai_completions_request(std::string_view body) {
    const Doc doc = parse_json_object(body);
    const Val r   = doc.root();

    CanonicalRequest req;
    req.require_exact_swa = requires_exact_swa(r);
    req.api    = ApiFormat::OpenAiCompletions;
    req.model  = std::string(r.find("model").try_string().value_or(""));
    req.stream = r.find("stream").try_bool().value_or(false);
    require_single_choice(r);
    if (const Val so = r.find("stream_options"); so.is_object()) {
        req.include_usage = so.find("include_usage").try_bool().value_or(false);
    }

    const Val p = r.find("prompt");
    if (p.is_string()) {
        req.raw_prompt = std::string(p.as_string());
    } else if (p.is_array() && p.size() > 0) {
        if (p.at(0).is_int()) {
            req.raw_prompt_tokens.reserve(p.size());
            for (const Val tok : p.array()) {
                const auto v = tok.try_i64();
                if (!v || *v < 0 || *v > INT32_MAX)
                    bad_request("prompt token ids must be integers in [0, INT32_MAX]", "/prompt");
                req.raw_prompt_tokens.push_back(static_cast<TokenId>(*v));
            }
        } else if (p.at(0).is_string()) {
            if (p.size() != 1) bad_request("only one string prompt is supported", "/prompt");
            req.raw_prompt = std::string(p.at(0).as_string());
        } else {
            bad_request("unsupported prompt array element type", "/prompt");
        }
    } else {
        bad_request("prompt must be a string or non-empty array", "/prompt");
    }

    parse_common_sampling(r, req.sampling);
    parse_response_format(r.find("response_format"), req.constraint, body, "/response_format");
    parse_output_controls(r, body, req);
    return req;
}

namespace {

std::string_view required_input_string(Val item, const char* field) {
    const auto value = item.find(field).try_string();
    if (!value) bad_request(std::string("input item requires string ") + field, "/input");
    return *value;
}

void parse_response_reasoning(Val item, json::MutDoc& canonical, ChatMessage& turn) {
    const auto root  = canonical.root();
    const auto parts = item.find("content");
    if (!parts.is_array()) bad_request("reasoning requires a content array", "/input");
    for (const auto part : parts.array()) {
        if (part.find("type").try_string() != "reasoning_text")
            bad_request("reasoning only supports reasoning_text", "/input");
        turn.reasoning_content += required_input_string(part, "text");
    }
    const auto summary = item.find("summary");
    if (!summary.valid() || summary.is_null())
        canonical.obj_put(root, "summary", canonical.arr());
    else if (!summary.is_array())
        bad_request("reasoning summary must be an array", "/input");
    const auto encrypted = item.find("encrypted_content");
    if (encrypted.valid() && !encrypted.is_null() && !encrypted.is_string())
        bad_request("encrypted_content must be a string", "/input");
    if (turn.reasoning_content.empty() && (encrypted.is_string() || summary.size()))
        bad_request("raw reasoning_text is required to restore reasoning", "/input");
}

void parse_response_content(Val item, json::MutDoc& canonical, ChatMessage& turn, bool output) {
    const auto root   = canonical.root();
    const char* key   = output ? "output" : "content";
    const Val content = item.is_string() ? item : item.find(key);
    if (content.is_string()) {
        append_text_part(turn, content.as_string());
        if (!output) {
            auto parts = canonical.arr();
            auto part  = canonical.obj();
            canonical.obj_put(
                part, "type",
                canonical.str(turn.role == "assistant" ? "output_text" : "input_text"));
            canonical.obj_put(part, "text", canonical.str(content.as_string()));
            if (turn.role == "assistant") canonical.obj_put(part, "annotations", canonical.arr());
            canonical.arr_push(parts, part);
            canonical.obj_put(root, key, parts);
        }
        return;
    }
    if (!content.is_array()) bad_request("input content must be a string or array", "/input");
    for (auto part : root.at(key).array()) {
        const auto kind = part.find("type").try_string().value_or("");
        if (kind == "input_text" || (turn.role == "assistant" && kind == "output_text")) {
            if (!part.find("text").is_string()) bad_request("missing input text", "/input");
            if (kind == "output_text" && !part.contains("annotations"))
                canonical.obj_put(part, "annotations", canonical.arr());
            append_text_part(turn, part.at("text").as_string());
        } else if (turn.role == "assistant" && kind == "refusal") {
            if (!part.find("refusal").is_string()) bad_request("missing refusal", "/input");
            append_text_part(turn, part.at("refusal").as_string());
        } else if (kind == "input_image" || kind == "input_video") {
            const bool image = kind == "input_image";
            if (turn.role != "user" && !(image && (output || turn.role == "assistant")))
                bad_request("invalid media role", "/input");
            const auto url = part.find(image ? "image_url" : "video_url").try_string();
            if (!url || url->empty()) bad_request("missing media URL", "/input");
            append_media_part(turn, image ? "image" : "video", std::string(*url));
            if (image) {
                const auto detail = part.find("detail");
                if (!detail.valid() || detail.is_null())
                    canonical.obj_put(part, "detail", canonical.str("auto"));
                else if (!detail.is_string())
                    bad_request("image detail must be a string", "/input");
            }
        } else {
            bad_request("unsupported input content type: " + std::string(kind), "/input");
        }
    }
}

// Keep protocol items intact even when reasoning, content, and parallel calls
// are rendered together as one assistant message.
void parse_response_input(Val input, CanonicalRequest& req, ResponseNames& names) {
    const auto previous_turns = req.messages.size();
    std::unordered_set<std::string> item_ids;
    bool empty_reasoning = false;
    const auto append = [&](Val item, std::string_view type) {
        auto canonical = item.is_string() ? json::MutDoc{} : json::MutDoc::from(item);
        if (item.is_string()) canonical.set_root(canonical.obj());
        auto root = canonical.root();
        canonical.obj_put(root, "type", canonical.str(type));

        const char* prefix   = "msg_";
        const bool message   = type == "message";
        const bool output    = type == "function_call_output";
        const bool reasoning = type == "reasoning";
        const bool call      = type == "function_call";
        if (!message && !output && !reasoning && !call) {
            bad_request("unsupported input item type: " + std::string(type), "/input");
        }

        const auto role = message
                              ? (item.is_string() ? "user" : required_input_string(item, "role"))
                          : output ? "tool"
                                   : "assistant";
        if (role != "assistant" && role != "user" && role != "system" && role != "developer" &&
            !output)
            bad_request("invalid message role", "/input");
        const bool merge = role == "assistant" && req.messages.size() > previous_turns &&
                           req.messages.back().role == "assistant";
        if (!merge) req.messages.push_back(ChatMessage{.role = std::string(role)});
        auto& turn = req.messages.back();

        if (reasoning) {
            prefix = "rs_";
            if (merge || empty_reasoning)
                bad_request("reasoning must precede assistant content and calls", "/input");
            parse_response_reasoning(item, canonical, turn);
        } else if (call) {
            prefix = "fc_";
            ToolCallRecord tc;
            tc.id             = required_input_string(item, "call_id");
            tc.name           = names.read(item, "/input");
            tc.wire_name      = required_input_string(item, "name");
            tc.wire_namespace = item.find("namespace").try_string().value_or("");
            tc.arguments_json = required_input_string(item, "arguments");
            if (tc.id.empty() || tc.name.empty())
                bad_request("empty function call identity", "/input");
            turn.tool_calls.push_back(std::move(tc));
        } else {
            if (!turn.tool_calls.empty()) bad_request("message cannot follow calls", "/input");
            if (output) {
                prefix            = "fco_";
                turn.tool_call_id = required_input_string(item, "call_id");
                if (turn.tool_call_id.empty()) bad_request("empty call_id", "/input");
                const auto name  = item.find("name");
                const auto group = item.find("namespace");
                if ((name && !name.is_null()) || (group && !group.is_null()))
                    turn.name = names.read(item, "/input");
            } else {
                canonical.obj_put(root, "role", canonical.str(role));
                if (auto rc = item.find("reasoning_content").try_string())
                    turn.reasoning_content += *rc;
            }
            parse_response_content(item, canonical, turn, output);
        }
        // An empty reasoning item still participates in item ordering and pagination,
        // but contributes no assistant turn to the model prompt.
        empty_reasoning = reasoning && turn.reasoning_content.empty();
        if (empty_reasoning) req.messages.pop_back();
        if (call || output) {
            const auto status = item.find("status");
            if (status.valid() && !status.is_null() && status.try_string() != "completed")
                bad_request("partial function calls cannot enter model history", "/input");
            canonical.obj_put(root, "status", canonical.str("completed"));
        }
        static std::atomic<std::uint64_t> next_item{1};
        std::string id;
        if (const auto v = item.find("id"); v.valid() && !v.is_null()) {
            id = required_input_string(item, "id");
        } else {
            id = prefix + std::to_string(next_item.fetch_add(1, std::memory_order_relaxed));
            canonical.obj_put(root, "id", canonical.str(id));
        }
        if (id.empty() || !item_ids.insert(id).second)
            bad_request("empty or duplicate input item id", "/input");
        req.input_items.push_back({std::move(id), canonical.dump()});
    };

    if (input.is_string()) {
        append(input, "message");
    } else if (input.is_array()) {
        for (const Val item : input.array()) {
            if (!item.is_object()) bad_request("responses input items must be objects", "/input");
            const auto type = item.find("type");
            append(item, !type.valid() || type.is_null() ? "message"
                                                         : required_input_string(item, "type"));
        }
    } else {
        bad_request("responses input must be a string or message array", "/input");
    }
}

} // namespace

CanonicalRequest parse_openai_responses_request(std::string_view body,
                                                const ResponseStateStore* store) {
    const Doc doc = parse_json_object(body);
    const Val r   = doc.root();

    CanonicalRequest req;
    req.require_exact_swa = requires_exact_swa(r);
    if (parse_optional_bool(r, "background", "/background").value_or(false)) {
        throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                           "background execution is not supported", "/background");
    }
    req.api            = ApiFormat::OpenAiResponses;
    req.model          = std::string(r.find("model").try_string().value_or(""));
    req.stream         = r.find("stream").try_bool().value_or(false);
    req.store_response = r.find("store").try_bool().value_or(true);
    parse_template_and_thinking_options(r, req, /*responses_mode=*/true);

    if (const auto inst = r.find("instructions").try_string()) req.instructions = *inst;
    if (const auto metadata = r.find("metadata"); metadata.is_object())
        req.metadata_json = metadata.dump();

    if (const auto prev_id = r.find("previous_response_id").try_string()) {
        req.previous_response_id = *prev_id;
        auto prior               = store ? store->get(*prev_id) : std::nullopt;
        if (!prior)
            throw RequestError(RequestErrorKind::NotFound, "response not found",
                               "/previous_response_id", RequestErrorSource::Request);
        req.messages = std::move(prior->conversation_history);
        if (!req.preserve_thinking) req.preserve_thinking = prior->preserve_thinking;
        // An explicit switch or effort also supersedes a contradictory inherited setting.
        if (!req.enable_thinking &&
            (!req.reasoning_effort || prior->enable_thinking == (*req.reasoning_effort != "none")))
            req.enable_thinking = prior->enable_thinking;
        if (!req.reasoning_effort && prior->reasoning_effort &&
            (!req.enable_thinking || *req.enable_thinking == (*prior->reasoning_effort != "none")))
            req.reasoning_effort = std::move(prior->reasoning_effort);
    }

    ResponseNames names;
    for (const auto& msg : req.messages) {
        for (const auto& call : msg.tool_calls)
            names.lower(call.wire_name.empty() ? call.name : call.wire_name, call.wire_namespace,
                        "/previous_response_id");
    }
    parse_response_input(r.find("input"), req, names);

    parse_common_sampling(r, req.sampling);
    parse_tools(r, body, req, &names);
    parse_tool_choice(r.find("tool_choice"), req.tool_choice, false, &names);
    parse_parallel_tool_calls(r, req.tool_choice);
    if (const Val text_obj = r.find("text"); text_obj.is_object()) {
        parse_response_format(text_obj.find("format"), req.constraint, body, "/text/format");
    }
    parse_output_controls(r, body, req);
    return req;
}

CanonicalRequest parse_anthropic_messages_request(std::string_view body, bool count_only) {
    const Doc doc = parse_json_object(body);
    const Val r   = doc.root();

    CanonicalRequest req;
    req.require_exact_swa = requires_exact_swa(r);
    req.api    = ApiFormat::AnthropicMessages;
    req.model  = std::string(r.find("model").try_string().value_or(""));
    req.stream = r.find("stream").try_bool().value_or(false);

    if (const Val sys = r.find("system"); sys.valid() && !sys.is_null()) {
        ChatMessage sm;
        sm.role = "system";
        parse_content_into_message(sys, sm, true);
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
        const Val content_v  = m.find("content");
        bool has_tool_result = false;
        if (content_v.is_array()) {
            for (const Val part : content_v.array()) {
                if (part.is_object() &&
                    part.find("type").try_string().value_or("") == "tool_result") {
                    has_tool_result = true;
                    break;
                }
            }
        }
        if (has_tool_result) {
            // Emit one canonical tool message per tool_result block (plus any user text/media)
            // so parallel tool_result blocks never overwrite each other's tool_call_id.
            ChatMessage other_msg;
            other_msg.role = std::string(*role);
            for (const Val part : content_v.array()) {
                if (part.is_object() &&
                    part.find("type").try_string().value_or("") == "tool_result") {
                    ChatMessage tm;
                    tm.role         = "tool";
                    tm.tool_call_id = std::string(part.find("tool_use_id").try_string().value_or(""));
                    if (const auto ie = parse_optional_bool(part, "is_error", "/messages")) {
                        tm.tool_result_is_error = *ie;
                    }
                    const Val rc = part.find("content");
                    if (rc.is_string()) {
                        append_text_part(tm, rc.as_string());
                    } else if (rc.is_array()) {
                        parse_content_into_message(rc, tm, true);
                    }
                    req.messages.push_back(std::move(tm));
                } else {
                    if (part.is_string()) {
                        append_text_part(other_msg, part.as_string());
                    } else if (part.is_object()) {
                        const auto pt = part.find("type").try_string().value_or("");
                        if (pt == "text") {
                            append_text_part(other_msg, part.find("text").try_string().value_or(""));
                        } else if (pt == "image") {
                            const Val src = part.find("source");
                            if (src.is_object()) {
                                const auto stype = src.find("type").try_string().value_or("");
                                if (stype == "url") {
                                    if (const auto u = src.find("url").try_string(); u && !u->empty()) {
                                        append_media_part(other_msg, "image", std::string(*u));
                                    }
                                } else if (stype == "base64") {
                                    const auto mt =
                                        src.find("media_type").try_string().value_or("image/png");
                                    const auto dat = src.find("data").try_string().value_or("");
                                    if (!dat.empty()) {
                                        append_media_part(other_msg, "image",
                                                          "data:" + std::string(mt) + ";base64," +
                                                              std::string(dat));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!other_msg.content.empty() || !other_msg.media.empty()) {
                req.messages.push_back(std::move(other_msg));
            }
        } else {
            ChatMessage cm;
            cm.role = std::string(*role);
            parse_content_into_message(content_v, cm, true);
            req.messages.push_back(std::move(cm));
        }
    }

    if (!count_only) {
        parse_common_sampling(r, req.sampling);
        parse_stop_strings(r.find("stop_sequences"), req.sampling.stop_strings);
    }
    if (const Val config = r.find("output_config"); config.valid() && !config.is_null()) {
        if (!config.is_object()) bad_request("output_config must be an object", "/output_config");
        if (const auto effort = config.find("effort"); effort && !effort.is_null()) {
            const auto value = effort.try_string();
            if (value != "low" && value != "medium" && value != "high" && value != "max" &&
                value != "none")
                bad_request("invalid output_config.effort", "/output_config/effort");
            req.reasoning_effort = *value;
        }
        const Val format = config.find("format");
        if (!count_only && format.valid() && !format.is_null()) {
            if (!format.is_object() || format.find("type").try_string() != "json_schema" ||
                format.size() != 2 || !format.find("schema").valid()) {
                bad_request("output_config.format requires type json_schema and schema",
                            "/output_config/format");
            }
            const auto schema = format.find("schema");
            if (schema.is_bool()) {
                req.constraint = text::OutputConstraint::json_schema(schema.dump());
            } else {
                parse_response_format(format, req.constraint, body, "/output_config/format");
            }
        }
    }

    if (const Val th = r.find("thinking"); th.valid() && !th.is_null()) {
        if (!th.is_object()) bad_request("thinking must be an object", "/thinking");
        if (const auto display = th.find("display");
            display && !display.is_null() && display.try_string() != "summarized") {
            bad_request(display.try_string() == "omitted"
                            ? "thinking.display 'omitted' is not supported"
                            : "thinking.display must be 'summarized'",
                        "/thinking/display");
        }
        const auto ttype = th.find("type").try_string().value_or("");
        if (ttype == "enabled" || ttype == "adaptive") {
            req.enable_thinking = true;
            if (ttype == "enabled") {
                const auto budget = th.find("budget_tokens").try_u64();
                if (!budget || *budget < 1024 || *budget > UINT32_MAX)
                    bad_request("thinking.budget_tokens must be an integer of at least 1024",
                                "/thinking/budget_tokens");
                if (!count_only && req.sampling.max_tokens && *budget >= *req.sampling.max_tokens)
                    bad_request("thinking.budget_tokens must be less than max_tokens",
                                "/thinking/budget_tokens");
                req.thinking_budget = static_cast<std::uint32_t>(*budget);
            }
        } else if (ttype == "disabled") {
            req.enable_thinking = false;
            req.reasoning_effort.reset();
        } else {
            bad_request("thinking.type must be 'enabled', 'adaptive', or 'disabled'",
                        "/thinking/type");
        }
    }

    parse_tools(r, body, req);
    parse_tool_choice(r.find("tool_choice"), req.tool_choice, /*anthropic_mode=*/true);
    if (!count_only) parse_output_controls(r, body, req);
    return req;
}

// ---------- Zero-DOM SSE Encoders ----------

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
    if (delta.is_first_chunk) {
        w.key("role");
        w.val_str("assistant");
    }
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
    if (!delta.logprobs.empty()) { write_openai_chat_logprobs(w, delta.logprobs); }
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
    if (delta.metrics.has_value()) {
        w.key("ninfer_metrics");
        obs::write_request_record_json(w, *delta.metrics);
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
    if (!delta.logprobs.empty()) { write_openai_completions_logprobs(w, delta.logprobs); }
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
    if (delta.metrics.has_value()) {
        w.key("ninfer_metrics");
        obs::write_request_record_json(w, *delta.metrics);
    }
    w.end_obj();
    out.append("\n\n");
}

void append_openai_responses_sse_created(std::string& out, std::string_view response_id,
                                         std::string_view model, std::int64_t created_ts) {
    CanonicalCompletion comp;
    comp.response_id = response_id;
    comp.model       = model;
    comp.created_ts  = created_ts;
    detail::ResponseEnvelope{comp, {}, detail::ResponseContext::from(comp), true}.append_sse(out, 0,
                                                                                             true);
}

void append_openai_responses_sse_completed(std::string& out, const CanonicalCompletion& comp,
                                           std::span<const ResponseOutputItem> output,
                                           std::uint32_t sequence_number) {
    detail::ResponseEnvelope{comp, output, detail::ResponseContext::from(comp)}.append_sse(
        out, sequence_number);
}

void append_anthropic_sse_start(std::string& out, std::string_view response_id,
                                std::string_view model, std::uint32_t input_tokens,
                                std::uint32_t cached_tokens) {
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
    w.key("stop_reason");
    w.val_null();
    w.key("stop_sequence");
    w.val_null();
    w.key("usage");
    write_usage_object(w, {.prompt_tokens = input_tokens, .cached_tokens = cached_tokens},
                       /*anthropic_style=*/true);
    w.end_obj();
    w.end_obj();
    out.append("\n\n");
}

void append_anthropic_sse_block_start(std::string& out, std::uint32_t block_index,
                                      std::string_view block_type, std::string_view tool_id,
                                      std::string_view tool_name) {
    out.append("event: content_block_start\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("content_block_start");
    w.key("index");
    w.val_u64(block_index);
    w.key("content_block");
    w.begin_obj();
    w.key("type");
    w.val_str(block_type);
    if (block_type == "text") {
        w.key("text");
        w.val_str("");
    } else if (block_type == "thinking") {
        w.key("thinking");
        w.val_str("");
    } else if (block_type == "tool_use") {
        w.key("id");
        w.val_str(tool_id);
        w.key("name");
        w.val_str(tool_name);
        w.key("input");
        w.begin_obj();
        w.end_obj();
    }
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

void append_anthropic_sse_signature_delta(std::string& out, std::uint32_t block_index,
                                          std::string_view signature) {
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
    w.val_str("signature_delta");
    w.key("signature");
    w.val_str(signature);
    w.end_obj();
    w.end_obj();
    out.append("\n\n");
}

void append_anthropic_sse_input_json_delta(std::string& out, std::uint32_t block_index,
                                           std::string_view partial_json) {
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
    w.val_str("input_json_delta");
    w.key("partial_json");
    w.val_str(partial_json);
    w.end_obj();
    w.end_obj();
    out.append("\n\n");
}

void append_anthropic_sse_block_stop(std::string& out, std::uint32_t block_index) {
    out.append("event: content_block_stop\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("content_block_stop");
    w.key("index");
    w.val_u64(block_index);
    w.end_obj();
    out.append("\n\n");
}

void append_anthropic_sse_stop(std::string& out, std::string_view stop_reason,
                               std::uint32_t output_tokens, std::string_view stop_sequence) {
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
        w.key("stop_sequence");
        if (!stop_sequence.empty()) {
            w.val_str(stop_sequence);
        } else {
            w.val_null();
        }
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
    if (!comp.logprobs.empty()) { write_openai_chat_logprobs(w, comp.logprobs); }
    w.key("finish_reason");
    w.val_str(openai_finish_reason(comp));
    w.end_obj();
    w.end_arr();
    w.key("usage");
    write_usage_object(w, comp.usage);
    if (comp.metrics.has_value()) {
        w.key("ninfer_metrics");
        obs::write_request_record_json(w, *comp.metrics);
    }
    w.end_obj();
    return out;
}

std::string encode_openai_completions_response(const CanonicalCompletion& comp) {
    std::string out;
    out.reserve(256 + comp.content.size());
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
    if (!comp.logprobs.empty()) { write_openai_completions_logprobs(w, comp.logprobs); }
    w.key("finish_reason");
    w.val_str(openai_finish_reason(comp));
    w.end_obj();
    w.end_arr();
    w.key("usage");
    write_usage_object(w, comp.usage);
    if (comp.metrics.has_value()) {
        w.key("ninfer_metrics");
        obs::write_request_record_json(w, *comp.metrics);
    }
    w.end_obj();
    return out;
}

std::string encode_response_function_call(const ResponseOutputItem& item, std::string_view status) {
    std::string out;
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str("function_call");
    w.key("id");
    w.val_str(item.id);
    w.key("status");
    w.val_str(status);
    w.key("call_id");
    w.val_str(item.call.id);
    w.key("name");
    w.val_str(item.call.wire_name.empty() ? item.call.name : item.call.wire_name);
    if (!item.call.wire_namespace.empty()) {
        w.key("namespace");
        w.val_str(item.call.wire_namespace);
    }
    w.key("arguments");
    w.val_str(item.call.arguments_json);
    w.end_obj();
    return out;
}

void detail::ResponseText::write_part(Writer& w) const {
    w.begin_obj();
    w.key("type");
    w.val_str(kind == ResponseOutputItem::Kind::Reasoning ? "reasoning_text" : "output_text");
    w.key("text");
    w.val_str(text);
    if (kind == ResponseOutputItem::Kind::Message) {
        w.key("annotations");
        w.begin_arr();
        w.end_arr();
    }
    w.end_obj();
}

void detail::ResponseText::write_item(Writer& w, std::string_view status) const {
    const bool reasoning = kind == ResponseOutputItem::Kind::Reasoning;
    w.begin_obj();
    w.key("id");
    w.val_str(id);
    w.key("type");
    w.val_str(reasoning ? "reasoning" : "message");
    w.key("status");
    w.val_str(status);
    if (reasoning) {
        w.key("summary");
        w.begin_arr();
        w.end_arr();
    } else {
        w.key("role");
        w.val_str("assistant");
    }
    w.key("content");
    w.begin_arr();
    if (status != "in_progress") write_part(w);
    w.end_arr();
    w.end_obj();
}

bool detail::needs_response_message(const CanonicalCompletion& comp) {
    return !comp.content.empty() ||
           (comp.reasoning.empty() && comp.tool_calls.empty() && comp.finish_reason != "length");
}

namespace {

void write_response_tools(Writer& w, std::span<const ToolDefinition> tools) {
    w.begin_arr();
    std::string_view group;
    for (const auto& tool : tools) {
        if (tool.wire_namespace != group) {
            if (!group.empty()) {
                w.end_arr();
                w.end_obj();
            }
            group = tool.wire_namespace;
            if (!group.empty()) {
                w.begin_obj();
                w.key("type");
                w.val_str("namespace");
                w.key("name");
                w.val_str(group);
                w.key("tools");
                w.begin_arr();
            }
        }
        w.begin_obj();
        w.key("type");
        w.val_str("function");
        w.key("name");
        w.val_str(tool.wire_name.empty() ? tool.name : tool.wire_name);
        if (tool.has_description || !tool.description.empty()) {
            w.key("description");
            w.val_str(tool.description);
        }
        if (!tool.parameters_json.empty()) {
            w.key("parameters");
            w.val_raw_json(tool.parameters_json);
        }
        if (tool.has_strict || tool.strict) {
            w.key("strict");
            w.val_bool(tool.strict);
        }
        w.end_obj();
    }
    if (!group.empty()) {
        w.end_arr();
        w.end_obj();
    }
    w.end_arr();
}

void write_response_choice(Writer& w, const ToolChoice& choice,
                           std::span<const ToolDefinition> tools) {
    const auto mode = choice.mode == ToolChoiceMode::None       ? "none"
                      : choice.mode == ToolChoiceMode::Required ? "required"
                                                                : "auto";
    if (!choice.allowed_names) {
        w.val_str(mode);
        return;
    }
    const auto write_function = [&](const std::string& name) {
        const auto tool = std::ranges::find(tools, name, &ToolDefinition::name);
        w.begin_obj();
        w.key("type");
        w.val_str("function");
        w.key("name");
        w.val_str(tool != tools.end() && !tool->wire_name.empty() ? tool->wire_name : name);
        if (tool != tools.end() && !tool->wire_namespace.empty()) {
            w.key("namespace");
            w.val_str(tool->wire_namespace);
        }
        w.end_obj();
    };
    if (choice.mode == ToolChoiceMode::Required && choice.allowed_names->size() == 1 &&
        !choice.parallel) {
        write_function(choice.allowed_names->front());
        return;
    }
    w.begin_obj();
    w.key("type");
    w.val_str("allowed_tools");
    w.key("mode");
    w.val_str(mode);
    w.key("tools");
    w.begin_arr();
    for (const auto& name : *choice.allowed_names) write_function(name);
    w.end_arr();
    w.end_obj();
}

} // namespace

detail::ResponseContext detail::ResponseContext::from(const CanonicalCompletion& comp) {
    return {comp.instructions,  comp.previous_response_id, comp.store_response,
            comp.metadata_json, comp.reasoning_effort,     comp.tools,
            comp.tool_choice,   comp.max_output_tokens};
}

void detail::ResponseContext::write(Writer& w) const {
    const auto optional_string = [&](std::string_view key, std::optional<std::string_view> value) {
        w.key(key);
        if (value)
            w.val_str(*value);
        else
            w.val_null();
    };
    optional_string("instructions", instructions);
    optional_string("previous_response_id", previous_id);
    w.key("store");
    w.val_bool(store);
    w.key("metadata");
    w.val_raw_json(metadata_json.value_or("{}"));
    w.key("reasoning");
    w.begin_obj();
    optional_string("effort", effort);
    w.end_obj();
    w.key("tools");
    write_response_tools(w, tools);
    w.key("tool_choice");
    write_response_choice(w, tool_choice, tools);
    w.key("parallel_tool_calls");
    w.val_bool(tool_choice.parallel);
    w.key("max_output_tokens");
    if (max_output_tokens)
        w.val_u64(*max_output_tokens);
    else
        w.val_null();
}

std::string_view detail::ResponseEnvelope::status() const {
    if (error) return "failed";
    if (in_progress) return "in_progress";
    if (openai_finish_reason(comp) == "length" ||
        std::ranges::any_of(comp.tool_calls, &ToolCallRecord::incomplete) ||
        std::ranges::any_of(output, [](const auto& item) {
            return item.kind == ResponseOutputItem::Kind::FunctionCall && !item.completed;
        }))
        return "incomplete";
    return "completed";
}

void detail::ResponseEnvelope::append_sse(std::string& out, std::uint32_t sequence_number,
                                          bool created) const {
    const auto phase = status();
    const auto type  = "response." + std::string(created ? "created" : phase);
    out.append("event: ").append(type).append("\ndata: ");
    Writer w(out);
    w.begin_obj();
    w.key("type");
    w.val_str(type);
    w.key("sequence_number");
    w.val_u64(sequence_number);
    w.key("response");
    write(w, phase);
    w.end_obj();
    out.append("\n\n");
}

std::string detail::ResponseEnvelope::encode() const {
    std::string out;
    out.reserve(512 + comp.content.size() + comp.reasoning.size());
    Writer w(out);
    write(w, status());
    return out;
}

void detail::ResponseEnvelope::write(Writer& w, std::string_view phase) const {
    w.begin_obj();
    w.key("id");
    w.val_str(comp.response_id);
    w.key("object");
    w.val_str("response");
    w.key("created_at");
    w.val_i64(comp.created_ts);
    w.key("status");
    w.val_str(phase);
    w.key("error");
    if (error) {
        w.begin_obj();
        w.key("code");
        if (error->code.empty())
            w.val_null();
        else
            w.val_str(error->code);
        w.key("message");
        w.val_str(error->message);
        w.end_obj();
    } else {
        w.val_null();
    }
    w.key("incomplete_details");
    if (phase == "incomplete") {
        w.begin_obj();
        w.key("reason");
        w.val_str(openai_finish_reason(comp) == "length" ? "max_output_tokens" : "stop_sequence");
        w.end_obj();
    } else {
        w.val_null();
    }
    w.key("model");
    w.val_str(comp.model);
    context.write(w);
    w.key("output");
    w.begin_arr();
    using Kind = ResponseOutputItem::Kind;
    // Both serving paths store the response before emit_finish. A transition has
    // already completed earlier items, even if a later item hits the token limit.
    const auto write_text = [&](Kind kind, std::string_view id, bool completed) {
        const auto& text = kind == Kind::Reasoning ? comp.reasoning : comp.content;
        detail::ResponseText{kind, id, text}.write_item(
            w, completed || phase == "completed" ? "completed" : "incomplete");
    };
    if (output.empty() && !in_progress && !error) {
        if (!comp.reasoning.empty())
            write_text(Kind::Reasoning, "rs_" + comp.response_id,
                       !comp.content.empty() || !comp.tool_calls.empty());
        if (detail::needs_response_message(comp))
            write_text(Kind::Message, "msg_" + comp.response_id, !comp.tool_calls.empty());
        for (std::size_t i = 0; i < comp.tool_calls.size(); ++i) {
            const auto id = "fc_" + comp.response_id + "_" + std::to_string(i);
            w.val_raw_json(encode_response_function_call(
                {ResponseOutputItem::Kind::FunctionCall, id, comp.tool_calls[i],
                 !comp.tool_calls[i].incomplete},
                comp.tool_calls[i].incomplete ? "incomplete" : "completed"));
        }
    } else {
        for (const auto& item : output) {
            switch (item.kind) {
            case ResponseOutputItem::Kind::Reasoning:
            case ResponseOutputItem::Kind::Message:
                write_text(item.kind, item.id, item.completed);
                break;
            case ResponseOutputItem::Kind::FunctionCall:
                w.val_raw_json(encode_response_function_call(item, item.completed ? "completed"
                                                                                  : "incomplete"));
                break;
            }
        }
    }
    w.end_arr();
    w.key("usage");
    if (in_progress || error) {
        w.val_null();
        w.end_obj();
        return;
    }
    w.begin_obj();
    w.key("input_tokens");
    w.val_u64(comp.usage.prompt_tokens);
    w.key("input_tokens_details");
    w.begin_obj();
    w.key("cached_tokens");
    w.val_u64(comp.usage.cached_tokens);
    w.end_obj();
    w.key("output_tokens");
    w.val_u64(comp.usage.completion_tokens);
    w.key("output_tokens_details");
    w.begin_obj();
    w.key("reasoning_tokens");
    w.val_u64(comp.usage.reasoning_tokens);
    w.end_obj();
    w.key("total_tokens");
    w.val_u64(static_cast<std::uint64_t>(comp.usage.prompt_tokens) + comp.usage.completion_tokens);
    w.end_obj();
    if (comp.metrics.has_value()) {
        w.key("ninfer_metrics");
        obs::write_request_record_json(w, *comp.metrics);
    }
    w.end_obj();
}

std::string encode_openai_responses_response(const CanonicalCompletion& comp,
                                             std::span<const ResponseOutputItem> output) {
    return detail::ResponseEnvelope{comp, output, detail::ResponseContext::from(comp)}.encode();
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
        w.key("signature");
        w.val_str(comp.thinking_signature.empty() ? comp.response_id : comp.thinking_signature);
        w.end_obj();
    }
    const bool has_calls =
        std::ranges::any_of(comp.tool_calls, [](const auto& call) { return !call.incomplete; });
    if (!comp.content.empty() || !has_calls) {
        w.begin_obj();
        w.key("type");
        w.val_str("text");
        w.key("text");
        w.val_str(comp.content);
        w.end_obj();
    }
    for (const auto& tc : comp.tool_calls) {
        if (tc.incomplete) continue;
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
    w.val_str(
        map_anthropic_stop_reason(comp.finish_reason, has_calls, !comp.stop_sequence.empty()));
    w.key("stop_sequence");
    if (!comp.stop_sequence.empty()) {
        w.val_str(comp.stop_sequence);
    } else {
        w.val_null();
    }
    w.key("usage");
    write_usage_object(w, comp.usage, /*anthropic_style=*/true);
    if (comp.metrics.has_value()) {
        w.key("ninfer_metrics");
        obs::write_request_record_json(w, *comp.metrics);
    }
    w.end_obj();
    return out;
}

std::string encode_completion_response(ApiFormat api, const CanonicalCompletion& comp) {
    switch (api) {
    case ApiFormat::OpenAiChat:
        return encode_openai_chat_response(comp);
    case ApiFormat::OpenAiCompletions:
        return encode_openai_completions_response(comp);
    case ApiFormat::OpenAiResponses:
        return encode_openai_responses_response(comp);
    case ApiFormat::AnthropicMessages:
        return encode_anthropic_messages_response(comp);
    }
    return encode_openai_chat_response(comp);
}

bool is_input_count_path(std::string_view path) noexcept {
    return path == "/v1/responses/input_tokens" || path == "/v1/messages/count_tokens";
}

std::string encode_input_count(ApiFormat api, std::size_t tokens) {
    std::string out;
    Writer w(out);
    w.begin_obj();
    if (api == ApiFormat::OpenAiResponses) {
        w.key("object");
        w.val_str("response.input_tokens");
    }
    w.key("input_tokens");
    w.val_u64(tokens);
    w.end_obj();
    return out;
}

void store_response(ResponseStateStore& store, const CanonicalRequest& request,
                    const CanonicalCompletion& comp, std::span<const ResponseOutputItem> output) {
    if (request.api != ApiFormat::OpenAiResponses || !request.store_response) return;
    StoredResponseRecord rec;
    rec.response_id          = comp.response_id;
    rec.model                = comp.model;
    const detail::ResponseContext context{request.instructions,     request.previous_response_id,
                                          request.store_response,   request.metadata_json,
                                          request.reasoning_effort, request.tools,
                                          request.tool_choice,      request.sampling.max_tokens};
    rec.compact_json_utf8    = detail::ResponseEnvelope{comp, output, context}.encode();
    rec.conversation_history = request.messages;
    rec.input_items          = request.input_items;
    rec.preserve_thinking    = request.preserve_thinking;
    rec.enable_thinking      = request.enable_thinking;
    rec.reasoning_effort     = request.reasoning_effort;
    rec.conversation_history.push_back(ChatMessage{.role              = "assistant",
                                                   .content           = comp.content,
                                                   .reasoning_content = comp.reasoning,
                                                   .tool_calls        = comp.tool_calls});
    std::erase_if(rec.conversation_history.back().tool_calls, &ToolCallRecord::incomplete);
    store.put(std::move(rec));
}

namespace {

ResponseResourceReply response_error(int status, std::string_view code, std::string_view param,
                                     std::string_view message) {
    std::string out;
    Writer w(out);
    w.begin_obj();
    w.key("error");
    w.begin_obj();
    w.key("type");
    w.val_str("invalid_request_error");
    w.key("code");
    w.val_str(code);
    w.key("param");
    if (param.empty())
        w.val_null();
    else
        w.val_str(param);
    w.key("message");
    w.val_str(message);
    w.end_obj();
    w.end_obj();
    return {status, std::move(out)};
}

void write_input_item(Writer& w, const ResponseInputItem& item, bool include_urls) {
    if (include_urls) {
        w.val_raw_json(item.json_utf8);
        return;
    }
    auto doc        = json::MutDoc::parse(item.json_utf8);
    const auto root = doc.root();
    const auto content =
        root.find(root.find("type").try_string() == "function_call_output" ? "output" : "content");
    if (content.is_array()) {
        for (auto part : content.array()) {
            if (part.find("type").try_string() == "input_image") doc.obj_remove(part, "image_url");
        }
    }
    w.val_raw_json(doc.dump());
}

ResponseResourceReply input_page(const StoredResponseRecord& rec, std::string_view query) {
    std::size_t limit = 20;
    bool descending   = true;
    bool include_urls = false;
    std::optional<std::string_view> after;
    while (!query.empty()) {
        const auto amp  = query.find('&');
        const auto pair = query.substr(0, amp);
        query.remove_prefix(amp == query.npos ? query.size() : amp + 1);
        const auto eq    = pair.find('=');
        const auto key   = pair.substr(0, eq);
        const auto value = pair.substr(eq == pair.npos ? pair.size() : eq + 1);
        if (key == "after") {
            after = value;
        } else if (key == "limit") {
            const auto [end, ec] =
                std::from_chars(value.data(), value.data() + value.size(), limit);
            if (ec != std::errc{} || end != value.data() + value.size() || !limit || limit > 100)
                return response_error(400, "invalid_pagination", key, "limit must be in [1,100]");
        } else if (key == "order") {
            if (value != "asc" && value != "desc")
                return response_error(400, "invalid_pagination", key, "order must be asc or desc");
            descending = value == "desc";
        } else if (key == "include") {
            if (!value.empty() && value != "message.input_image.image_url")
                return response_error(400, "include_not_supported", key, "unsupported include");
            include_urls = !value.empty();
        } else {
            return response_error(400, "unknown_parameter", key, "unknown pagination parameter");
        }
    }

    const auto n     = rec.input_items.size();
    const auto index = [&](std::size_t i) { return descending ? n - i - 1 : i; };
    const auto id = [&](std::size_t i) -> std::string_view { return rec.input_items[index(i)].id; };
    std::size_t begin = 0;
    if (after) {
        while (begin < n && id(begin) != *after) ++begin;
        if (begin == n)
            return response_error(400, "invalid_pagination", "after", "unknown input item");
        ++begin;
    }
    const auto end = std::min(begin + limit, n);
    std::string out;
    Writer w(out);
    w.begin_obj();
    w.key("object");
    w.val_str("list");
    w.key("data");
    w.begin_arr();
    for (auto i = begin; i < end; ++i) {
        write_input_item(w, rec.input_items[index(i)], include_urls);
    }
    w.end_arr();
    w.key("first_id");
    if (begin == end)
        w.val_null();
    else
        w.val_str(id(begin));
    w.key("last_id");
    if (begin == end)
        w.val_null();
    else
        w.val_str(id(end - 1));
    w.key("has_more");
    w.val_bool(end < n);
    w.end_obj();
    return {200, std::move(out)};
}

} // namespace

std::optional<ResponseResourceReply> response_resource(ResponseStateStore& store,
                                                       std::string_view method,
                                                       std::string_view path,
                                                       std::string_view query) {
    constexpr std::string_view base = "/v1/responses/";
    if (!path.starts_with(base)) return std::nullopt;
    path.remove_prefix(base.size());
    if (method == "POST" && path == "compact") {
        return response_error(400, "compaction_not_supported", "context_management",
                              "Responses compaction is not supported");
    }
    const auto slash  = path.find('/');
    const auto id     = path.substr(0, slash);
    const auto action = path.substr(id.size());
    if (id.empty()) return std::nullopt;
    const auto missing = [&] {
        return response_error(404, "response_not_found", "response_id", "response not found");
    };
    if (method == "DELETE" && action.empty()) {
        if (!store.erase(id)) return missing();
        std::string out;
        Writer w(out);
        w.begin_obj();
        w.key("id");
        w.val_str(id);
        w.key("object");
        w.val_str("response.deleted");
        w.key("deleted");
        w.val_bool(true);
        w.end_obj();
        return ResponseResourceReply{200, std::move(out)};
    }
    if (method == "POST" && action == "/cancel") {
        if (!store.get(id)) return missing();
        return response_error(400, "background_not_supported", {},
                              "only background responses can be cancelled");
    }
    if (method != "GET" || (!action.empty() && action != "/input_items")) return std::nullopt;
    auto rec = store.get(id);
    if (!rec) return missing();
    if (action == "/input_items") return input_page(*rec, query);
    return ResponseResourceReply{200, std::move(rec->compact_json_utf8)};
}

ApiErrorResponse classify_request_error(const std::exception& error) {
    if (const auto* e = dynamic_cast<const RequestError*>(&error)) {
        std::string param = e->pointer();
        if (!param.empty() && param.front() == '/') { param.erase(param.begin()); }
        switch (e->kind()) {
        case RequestErrorKind::ContextLengthExceeded:
            return {400, "invalid_request_error", "context_length_exceeded", e->what(),
                    std::move(param)};
        case RequestErrorKind::MediaBudgetExceeded:
            return {400, "invalid_request_error", "media_budget_exceeded", e->what(),
                    std::move(param)};
        case RequestErrorKind::ThinkingBudgetCapacityInsufficient:
            return {400, "invalid_request_error", "thinking_budget_capacity_insufficient",
                    e->what(), std::move(param)};
        case RequestErrorKind::InvalidMedia:
            return {400, "invalid_request_error", "invalid_media", e->what(), std::move(param)};
        case RequestErrorKind::ModelNotFound:
            return {404, "invalid_request_error", "model_not_found", e->what(),
                    param.empty() ? "model" : std::move(param)};
        case RequestErrorKind::NotFound:
            return {404, "invalid_request_error", "response_not_found", e->what(),
                    std::move(param)};
        case RequestErrorKind::PayloadTooLarge:
            return {413, "invalid_request_error", "request_too_large", e->what(),
                    std::move(param)};
        case RequestErrorKind::Overloaded:
            return {503, "overloaded_error", "overloaded", e->what(), std::move(param)};
        case RequestErrorKind::QueueTimeout:
            return {504, "timeout_error", "queue_timeout", e->what(), std::move(param)};
        case RequestErrorKind::Unavailable:
            return {503, "server_error", "service_unavailable", e->what(), std::move(param)};
        case RequestErrorKind::Cancelled:
            return {499, "request_cancelled", "cancelled", e->what(), std::move(param)};
        case RequestErrorKind::UnsupportedOutputCombination:
            if (e->pointer() == "/background") {
                return {400, "invalid_request_error", "background_not_supported", e->what(),
                        "background"};
            }
            return {400, "invalid_request_error", "unsupported_output_combination", e->what(),
                    std::move(param)};
        default:
            return {400, "invalid_request_error", {}, e->what(), std::move(param)};
        }
    }
    return {400, "invalid_request_error", {}, error.what(), {}};
}

std::string encode_api_error_json(ApiFormat api, const ApiErrorResponse& err,
                                  std::string_view request_id) {
    if (api == ApiFormat::AnthropicMessages) {
        std::string_view a_type = err.error_type;
        if (err.http_status == 404) {
            a_type = "not_found_error";
        } else if (err.http_status == 413) {
            a_type = "request_too_large";
        } else if (err.http_status == 429 || err.http_status == 503 ||
                   err.error_type == "overloaded_error" || err.error_type == "server_busy") {
            a_type = "overloaded_error";
        } else if (err.http_status == 504 || err.error_type == "timeout_error") {
            a_type = "timeout_error";
        } else if (err.http_status >= 500) {
            a_type = "api_error";
        } else if (a_type.empty()) {
            a_type = "invalid_request_error";
        }
        std::string out;
        Writer w(out);
        w.begin_obj();
        w.key("type");
        w.val_str("error");
        w.key("error");
        w.begin_obj();
        w.key("type");
        w.val_str(a_type);
        w.key("message");
        w.val_str(err.message);
        w.end_obj();
        if (!request_id.empty()) {
            w.key("request_id");
            w.val_str(request_id);
        }
        w.end_obj();
        return out;
    }
    std::string out;
    Writer w(out);
    w.begin_obj();
    w.key("error");
    w.begin_obj();
    w.key("message");
    w.val_str(err.message);
    w.key("type");
    w.val_str(err.error_type.empty() ? "invalid_request_error" : err.error_type);
    w.key("param");
    if (err.param.empty()) {
        w.val_null();
    } else {
        w.val_str(err.param);
    }
    w.key("code");
    if (!err.code.empty()) {
        w.val_str(err.code);
    } else {
        w.val_null();
    }
    w.end_obj();
    w.end_obj();
    return out;
}

std::string encode_request_error(const std::exception& error) {
    const auto err = classify_request_error(error);
    if (!err.code.empty() || !err.param.empty()) {
        return encode_api_error_json(ApiFormat::OpenAiChat, err);
    }
    return encode_error_json(err.http_status, err.error_type, err.message, err.code);
}

std::string encode_error_json(int http_status, std::string_view error_type,
                              std::string_view message, std::string_view code) {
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
    if (!code.empty()) {
        w.val_str(code);
    } else {
        w.val_i64(http_status);
    }
    w.end_obj();
    w.end_obj();
    return out;
}

std::string encode_models_list_json(std::span<const ModelCardInfo> models) {
    std::string out;
    Writer w(out);
    w.begin_obj();
    w.key("object");
    w.val_str("list");
    w.key("data");
    w.begin_arr();
    for (const auto& m : models) {
        w.begin_obj();
        w.key("id");
        w.val_str(m.id);
        w.key("object");
        w.val_str("model");
        w.key("owned_by");
        w.val_str(m.owned_by.empty() ? "ninfer" : m.owned_by);
        if (m.max_model_len > 0U) {
            w.key("max_model_len");
            w.val_u64(m.max_model_len);
        }
        w.end_obj();
    }
    w.end_arr();
    w.end_obj();
    return out;
}

std::string encode_models_list_json(std::span<const std::string> model_ids) {
    std::vector<ModelCardInfo> cards;
    cards.reserve(model_ids.size());
    for (const auto& id : model_ids) { cards.push_back(ModelCardInfo{id, 0U, "ninfer"}); }
    return encode_models_list_json(cards);
}

std::string render_prometheus_metrics(const PrometheusMetricsSnapshot& snap) {
    std::string out;
    out.reserve(1024 + snap.instances.size() * 256);

    const auto add_metric_u64 = [&](std::string_view name, std::string_view type,
                                    std::string_view help, std::uint64_t val) {
        out.append("# HELP ").append(name).append(" ").append(help).push_back('\n');
        out.append("# TYPE ").append(name).append(" ").append(type).push_back('\n');
        out.append(name).push_back(' ');
        out.append(std::to_string(val));
        out.push_back('\n');
    };
    const auto format_f64 = [](double v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6f", v);
        return std::string(buf);
    };
    const auto add_metric_f64 = [&](std::string_view name, std::string_view type,
                                    std::string_view help, double val) {
        out.append("# HELP ").append(name).append(" ").append(help).push_back('\n');
        out.append("# TYPE ").append(name).append(" ").append(type).push_back('\n');
        out.append(name).push_back(' ');
        out.append(format_f64(val));
        out.push_back('\n');
    };

    const auto add_histogram = [&](std::string_view name, std::string_view help,
                                   const PrometheusHistogramSnapshot& h) {
        out.append("# HELP ").append(name).append(" ").append(help).push_back('\n');
        out.append("# TYPE ").append(name).append(" histogram\n");
        for (std::size_t i = 0; i < PrometheusHistogramSnapshot::kBucketCount; ++i) {
            char bbuf[32];
            std::snprintf(bbuf, sizeof(bbuf), "%g", PrometheusHistogramSnapshot::kBoundsSec[i]);
            out.append(name).append("_bucket{le=\"").append(bbuf).append("\"} ")
                .append(std::to_string(h.bucket_counts[i])).push_back('\n');
        }
        out.append(name).append("_bucket{le=\"+Inf\"} ")
            .append(std::to_string(h.count)).push_back('\n');
        out.append(name).append("_sum ").append(format_f64(h.sum_seconds)).push_back('\n');
        out.append(name).append("_count ").append(std::to_string(h.count)).push_back('\n');
    };

    add_metric_u64(snap.has_engine_metrics ? "ninfer_engine_healthy" : "ninfer_router_healthy",
                   "gauge", "Health status (1=healthy, 0=unhealthy)", snap.healthy ? 1ULL : 0ULL);
    add_metric_u64("ninfer_requests_total", "counter", "Total serving requests accepted",
                   snap.requests_total);
    add_metric_u64("ninfer_requests_active", "gauge", "Currently active requests",
                   snap.requests_active);
    add_metric_u64("ninfer_requests_queued", "gauge", "Currently queued requests",
                   snap.requests_queued);
    add_metric_u64("ninfer_tokens_generated_total", "counter", "Total output tokens generated",
                   snap.tokens_generated_total);
    add_metric_u64("ninfer_preemptions_total", "counter", "Total KV preemptions",
                   snap.preemptions_total);
    add_metric_u64("ninfer_mux_errors_total", "counter", "Total internal mux errors",
                   snap.mux_errors_total);

    out.append("# HELP ninfer_kv_peak_utilization Peak KV cache utilization across replicas\n");
    out.append("# TYPE ninfer_kv_peak_utilization gauge\n");
    out.append("ninfer_kv_peak_utilization ").append(format_f64(snap.peak_kv_utilization)).push_back('\n');

    if (snap.has_engine_metrics) {
        add_metric_u64("ninfer_requests_prefilling", "gauge", "Currently prefilling requests",
                       snap.requests_prefilling);
        add_metric_u64("ninfer_requests_decoding", "gauge", "Currently decoding requests",
                       snap.requests_decoding);
        add_metric_u64("ninfer_requests_promoting", "gauge", "Currently promoting requests from host tier",
                       snap.requests_promoting);
        add_metric_u64("ninfer_queued_prefill_tokens", "gauge", "Uncomputed prompt tokens across queued/active requests",
                       snap.queued_prefill_tokens);
        add_metric_u64("ninfer_committed_decode_tokens_total", "counter", "Total committed decode tokens (excluding prefill first token)",
                       snap.committed_decode_tokens);
        add_metric_u64("ninfer_decode_rounds_total", "counter", "Total decode and speculative verify rounds",
                       snap.decode_rounds);
        add_metric_u64("ninfer_kv_device_used_bytes", "gauge", "Live device bytes used in unified KV/State context store",
                       snap.kv_device_used_bytes);
        add_metric_u64("ninfer_kv_device_usable_bytes", "gauge", "Total usable device bytes in unified KV/State context store",
                       snap.kv_device_usable_bytes);
        add_metric_u64("ninfer_prompt_tokens_computed_total", "counter", "Total prompt tokens computed on GPU",
                       snap.prompt_tokens_computed);
        add_metric_u64("ninfer_prompt_tokens_reused_total", "counter", "Total prompt tokens reused from prefix cache",
                       snap.prompt_tokens_reused);
        add_metric_u64("ninfer_speculative_drafts_proposed_total", "counter", "Total speculative draft tokens proposed",
                       snap.spec_drafts_proposed_total);
        add_metric_u64("ninfer_speculative_drafts_accepted_total", "counter", "Total speculative draft tokens accepted",
                       snap.spec_drafts_accepted_total);
        add_metric_u64("ninfer_host_demotions_completed_total", "counter", "Total KV/State host tier demotions completed",
                       snap.host_demotions_completed);
        add_metric_u64("ninfer_host_promotions_completed_total", "counter", "Total KV/State host tier promotions completed",
                       snap.host_promotions_completed);
        add_metric_u64("ninfer_pd_active_export_leases", "gauge", "Currently active PD export leases",
                       snap.pd_active_export_leases);
        add_metric_u64("ninfer_pd_active_imports", "gauge", "Currently active PD KV/State imports",
                       snap.pd_active_imports);
        add_metric_u64("ninfer_pd_expired_export_leases_total", "counter", "Total expired PD export leases",
                       snap.pd_expired_export_leases);
        add_metric_u64("ninfer_pd_quarantined_peers_total", "counter", "Total quarantined PD peers",
                       snap.pd_quarantined_peers);
        add_metric_u64("ninfer_pd_pulls_completed_total", "counter", "Total completed PD KV/State transfer pulls",
                       snap.pd_pulls_completed);
        add_metric_u64("ninfer_pd_pulls_failed_total", "counter", "Total failed PD KV/State transfer pulls",
                       snap.pd_pulls_failed);
        add_metric_u64("ninfer_pd_bytes_imported_total", "counter", "Total PD KV/State bytes imported",
                       snap.pd_bytes_imported);
        add_metric_f64("ninfer_pd_pull_duration_seconds_total", "counter",
                       "Cumulative PD KV/State transfer pull duration in seconds",
                       snap.pd_pull_duration_seconds_total);
    }

    add_histogram("ninfer_ttft_seconds", "Time to first output token in seconds", snap.ttft_seconds);
    if (snap.has_engine_metrics) {
        add_histogram("ninfer_tpot_seconds", "Time per output token during decode in seconds",
                      snap.tpot_seconds);
    }
    add_histogram("ninfer_e2e_request_latency_seconds", "End-to-end request latency in seconds",
                  snap.e2e_latency_seconds);

    if (!snap.instances.empty()) {
        out.append("# HELP ninfer_instance_kv_utilization Per-instance KV cache utilization\n");
        out.append("# TYPE ninfer_instance_kv_utilization gauge\n");
        for (const auto& inst : snap.instances) {
            out.append("ninfer_instance_kv_utilization{instance=\"");
            append_prom_escaped_label(out, inst.instance_id);
            out.append("\",role=\"");
            append_prom_escaped_label(out, inst.role);
            out.append("\",healthy=\"");
            out.push_back(inst.healthy ? '1' : '0');
            out.append("\",draining=\"");
            out.push_back(inst.draining ? '1' : '0');
            out.append("\"} ");
            out.append(format_f64(inst.kv_utilization));
            out.push_back('\n');
        }
    }
    return out;
}

std::uint64_t next_sampling_seed() noexcept {
    static std::atomic<std::uint64_t> counter{[]() noexcept -> std::uint64_t {
        try {
            std::random_device rd;
            return (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
        } catch (...) {
            return static_cast<std::uint64_t>(
                       std::chrono::steady_clock::now().time_since_epoch().count()) ^
                   0x9E3779B97F4A7C15ULL;
        }
    }()};
    std::uint64_t z = counter.fetch_add(1ULL, std::memory_order_relaxed) +
                      static_cast<std::uint64_t>(
                          std::chrono::steady_clock::now().time_since_epoch().count()) +
                      0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z != 0ULL ? z : 1ULL;
}

std::string sanitize_utf8_lossy(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    std::size_t i = 0;
    while (i < raw.size()) {
        const auto b0 = static_cast<unsigned char>(raw[i]);
        if (b0 < 0x80U) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        std::size_t need = 0;
        if ((b0 & 0xE0U) == 0xC0U && b0 >= 0xC2U) {
            need = 2;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            need = 3;
        } else if ((b0 & 0xF8U) == 0xF0U && b0 <= 0xF4U) {
            need = 4;
        }
        bool valid = (need >= 2 && i + need <= raw.size());
        if (valid) {
            const auto b1 = static_cast<unsigned char>(raw[i + 1]);
            // Reject overlong 3-byte, UTF-16 surrogates (U+D800..U+DFFF), and > U+10FFFF.
            if (b0 == 0xE0U && b1 < 0xA0U) { valid = false; }
            if (b0 == 0xEDU && b1 >= 0xA0U) { valid = false; }
            if (b0 == 0xF0U && b1 < 0x90U) { valid = false; }
            if (b0 == 0xF4U && b1 >= 0x90U) { valid = false; }
        }
        for (std::size_t k = 1; valid && k < need; ++k) {
            if ((static_cast<unsigned char>(raw[i + k]) & 0xC0U) != 0x80U) { valid = false; }
        }
        if (valid) {
            out.append(raw.data() + i, need);
            i += need;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }
    return out;
}

} // namespace ninfer::protocol
