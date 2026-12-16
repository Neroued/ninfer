#include "ninfer/frontend/frontend.h"

#include "ninfer/json/json.h"
#include "ninfer/error.h"
#include "ninfer/text/jinja.h"

#include <algorithm>
#include <utility>

namespace ninfer::frontend {
namespace {

constexpr std::string_view kGenericChatTemplate =
    "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: ";

bool is_eos(TokenId id, std::span<const TokenId> eos_ids) noexcept {
    return std::ranges::find(eos_ids, id) != eos_ids.end();
}

json::MutVal build_jinja_message(json::MutDoc& ctx, const protocol::ChatMessage& m,
                                 std::string_view content_override) {
    auto mo = ctx.obj();
    ctx.obj_put(mo, "role", ctx.str(m.role));
    ctx.obj_put(mo, "content", ctx.str(content_override));
    if (!m.name.empty()) ctx.obj_put(mo, "name", ctx.str(m.name));
    if (!m.tool_call_id.empty()) ctx.obj_put(mo, "tool_call_id", ctx.str(m.tool_call_id));
    if (!m.tool_calls.empty()) {
        auto tcs = ctx.arr();
        for (const auto& tc : m.tool_calls) {
            auto tco = ctx.obj();
            ctx.obj_put(tco, "id", ctx.str(tc.id));
            ctx.obj_put(tco, "type", ctx.str("function"));
            auto fn = ctx.obj();
            ctx.obj_put(fn, "name", ctx.str(tc.name));
            ctx.obj_put(fn, "arguments", ctx.str(tc.arguments_json));
            ctx.obj_put(tco, "function", fn);
            ctx.arr_push(tcs, tco);
        }
        ctx.obj_put(mo, "tool_calls", tcs);
    }
    return mo;
}

class GenericOutputDecoder final : public StreamingOutputDecoder {
public:
    GenericOutputDecoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                         std::vector<std::string> stop_strings)
        : tok_(std::move(tok)), eos_ids_(std::move(eos_ids)), matcher_(std::move(stop_strings)) {}

    std::vector<protocol::CanonicalStreamDelta>
    feed_tokens(std::span<const TokenId> tokens) override {
        if (matcher_.stopped() || tokens.empty()) return {};
        std::string piece;
        if (tok_) {
            for (TokenId id : tokens) {
                if (is_eos(id, eos_ids_)) break;
                piece.append(utf8_dec_.feed_token(*tok_, id, /*skip_special_tokens=*/true));
            }
        } else {
            for (TokenId id : tokens) {
                if (is_eos(id, eos_ids_)) break;
                if (id >= 0 && id <= 255) {
                    const char ch = static_cast<char>(id);
                    piece.append(utf8_dec_.feed_bytes(std::string_view(&ch, 1)));
                }
            }
        }
        return feed_text(piece);
    }

    std::vector<protocol::CanonicalStreamDelta> feed_text(std::string_view text) override {
        if (matcher_.stopped() || text.empty()) return {};
        auto res = matcher_.feed(text);
        std::vector<protocol::CanonicalStreamDelta> out;
        if (!res.emit_text.empty()) {
            content_.append(res.emit_text);
            protocol::CanonicalStreamDelta d;
            d.content_delta = std::move(res.emit_text);
            out.push_back(std::move(d));
        }
        return out;
    }

    std::vector<protocol::CanonicalStreamDelta> finish() override {
        std::vector<protocol::CanonicalStreamDelta> out;
        const std::string tail_utf8 = utf8_dec_.finish();
        if (!tail_utf8.empty()) {
            auto d = feed_text(tail_utf8);
            out.insert(out.end(), std::make_move_iterator(d.begin()),
                       std::make_move_iterator(d.end()));
        }
        std::string tail = matcher_.flush();
        if (!tail.empty()) {
            content_.append(tail);
            protocol::CanonicalStreamDelta d;
            d.content_delta = std::move(tail);
            out.push_back(std::move(d));
        }
        return out;
    }

    bool stopped_by_stop_string() const noexcept override { return matcher_.stopped(); }
    std::string_view matched_stop_string() const noexcept override {
        return matcher_.matched_stop();
    }
    const std::string& accumulated_content() const noexcept override { return content_; }
    const std::string& accumulated_reasoning() const noexcept override { return reasoning_; }
    const std::vector<protocol::ToolCallRecord>& completed_tool_calls() const noexcept override {
        return tool_calls_;
    }

private:
    std::shared_ptr<const text::Tokenizer> tok_;
    std::vector<TokenId> eos_ids_;
    text::Utf8IncrementalDecoder utf8_dec_;
    StopStringMatcher matcher_;
    std::string content_;
    std::string reasoning_;
    std::vector<protocol::ToolCallRecord> tool_calls_;
};

class GenericTextFrontend final : public TextFrontend {
public:
    explicit GenericTextFrontend(TextFrontendConfig cfg)
        : cfg_(std::move(cfg)),
          tmpl_(cfg_.chat_template_source.empty() ? std::string(kGenericChatTemplate)
                                                  : cfg_.chat_template_source,
                "generic_chat") {}

    std::string_view family_name() const noexcept override { return "generic"; }
    std::string_view model_id() const noexcept override { return cfg_.model_id; }

    std::string decode_token_bytes(TokenId id) const override {
        if (cfg_.tokenizer) {
            return std::string(cfg_.tokenizer->decode_token_bytes(id, /*skip_special_tokens=*/false));
        }
        if (id >= 0 && id < 256) { return std::string(1, static_cast<char>(id)); }
        return {};
    }

    PreparedPrompt prepare_prompt(const protocol::CanonicalRequest& request,
                                  const PrepareOptions& options) const override {
        if (request.thinking_budget)
            throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                               "generic frontend does not support thinking_budget enforcement");
        validate_output_stops(request, false);
        PreparedPrompt pp;
        pp.namespace_id = cfg_.cache_namespace_id;
        pp.constraint   = request.constraint;

        text::EncodeOptions encode_options;
        if (options.max_prompt_tokens) encode_options.max_tokens = options.max_prompt_tokens;
        const auto encode = [&](std::span<const std::size_t> offsets,
                                std::span<const text::ByteSpan> literals) {
            std::vector<text::TokenBoundaryResult> boundaries;
            if (cfg_.tokenizer) {
                auto result  = cfg_.tokenizer->encode_with_boundaries(pp.rendered_prompt, offsets,
                                                                      encode_options, literals);
                pp.token_ids = std::move(result.input_ids);
                boundaries   = std::move(result.boundaries);
            } else {
                const auto bytes =
                    std::string_view(pp.rendered_prompt).substr(0, encode_options.max_tokens);
                pp.token_ids.reserve(bytes.size());
                for (unsigned char c : bytes) pp.token_ids.push_back(c);
            }
            pp.truncated_prompt_budget = pp.token_ids.size() == encode_options.max_tokens;
            return boundaries;
        };

        if (request.api == protocol::ApiFormat::OpenAiCompletions) {
            if (!request.raw_prompt_tokens.empty()) {
                const auto n =
                    std::min(request.raw_prompt_tokens.size(), encode_options.max_tokens);
                pp.token_ids.assign(request.raw_prompt_tokens.begin(),
                                    request.raw_prompt_tokens.begin() + n);
                pp.truncated_prompt_budget = n == encode_options.max_tokens;
            } else {
                pp.rendered_prompt = request.raw_prompt;
                encode({}, {});
            }
            return pp;
        }

        // Insert deterministic media markers so we can compute exact token offset & block_index!
        json::MutDoc ctx;
        auto root = ctx.obj();
        auto msgs = ctx.arr();
        if (request.instructions && !request.instructions->empty())
            ctx.arr_push(msgs, build_jinja_message(ctx, {.role = "system"}, *request.instructions));
        std::vector<std::string> markers;
        for (const auto& m : request.messages) {
            std::string c = m.content;
            for (const auto& media : m.media) {
                const std::string marker =
                    "<|" + media.kind + "_" + std::to_string(pp.media_refs.size()) + "|>";
                if (!c.empty()) c.push_back(' ');
                c.append(marker);
                markers.push_back(marker);
                pp.media_refs.push_back(media);
            }
            ctx.arr_push(msgs, build_jinja_message(ctx, m, c));
        }
        ctx.obj_put(root, "messages", msgs);
        ctx.obj_put(root, "add_generation_prompt", ctx.boolean(true));
        ctx.set_root(root);

        auto rendered      = tmpl_.render(ctx.root());
        pp.rendered_prompt = std::move(rendered.text);
        std::vector<std::size_t> byte_offsets;
        byte_offsets.reserve(markers.size());
        std::size_t search_from = 0;
        for (const auto& mk : markers) {
            const std::size_t pos = pp.rendered_prompt.find(mk, search_from);
            if (pos != std::string::npos) {
                byte_offsets.push_back(pos);
                search_from = pos + mk.size();
            } else {
                byte_offsets.push_back(0);
            }
        }
        const auto boundaries = encode(byte_offsets, rendered.literal_spans);
        if (pp.truncated_prompt_budget) return pp;
        const std::uint32_t bt = std::max(1U, cfg_.block_tokens);
        for (std::size_t i = 0; i < pp.media_refs.size(); ++i) {
            const auto offset =
                cfg_.tokenizer
                    ? boundaries[i].exact_frontier.value_or(boundaries[i].stable_frontier)
                    : byte_offsets[i];
            pp.mm_tags.push_back(context::MultimodalTag{static_cast<std::uint32_t>(offset / bt),
                                                        hash_media_ref(pp.media_refs[i])});
        }
        return pp;
    }

    std::unique_ptr<StreamingOutputDecoder>
    create_output_decoder(const protocol::CanonicalRequest& request,
                          const PreparedPrompt* prepared) const override {
        if (!prepared) validate_output_stops(request, false);
        return std::make_unique<GenericOutputDecoder>(cfg_.tokenizer, cfg_.eos_token_ids,
                                                      request.sampling.stop_strings);
    }

private:
    TextFrontendConfig cfg_;
    text::JinjaTemplate tmpl_;
};

} // namespace

void validate_output_stops(const protocol::CanonicalRequest& request, bool constrained_tools) {
    if (!request.sampling.stop_strings.empty() && (request.constraint || constrained_tools)) {
        throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                           "constrained output cannot use custom stop strings", "/stop");
    }
}

StopStringMatcher::StopStringMatcher(std::vector<std::string> stop_strings) {
    for (auto& s : stop_strings) {
        if (s.empty()) continue;
        max_stop_len_ = std::max(max_stop_len_, s.size());
        stops_.push_back(std::move(s));
    }
}

StopMatchResult StopStringMatcher::feed(std::string_view text) {
    StopMatchResult res;
    if (stopped_ || text.empty()) return res;
    if (stops_.empty()) {
        res.emit_text = std::string(text);
        return res;
    }

    pending_.append(text);

    std::size_t best_pos = std::string::npos;
    std::string best_stop;
    for (const auto& stop : stops_) {
        const std::size_t pos = pending_.find(stop);
        if (pos != std::string::npos && (best_pos == std::string::npos || pos < best_pos ||
                                         (pos == best_pos && stop.size() > best_stop.size()))) {
            best_pos  = pos;
            best_stop = stop;
        }
    }

    if (best_pos != std::string::npos) {
        res.emit_text    = pending_.substr(0, best_pos);
        res.stopped      = true;
        res.matched_stop = best_stop;
        stopped_         = true;
        matched_         = std::move(best_stop);
        pending_.clear();
        return res;
    }

    std::size_t hold            = 0;
    const std::size_t max_check = std::min(pending_.size(), max_stop_len_ - 1);
    for (std::size_t len = max_check; len > 0; --len) {
        const std::string_view suffix(pending_.data() + (pending_.size() - len), len);
        bool is_prefix = false;
        for (const auto& stop : stops_) {
            if (stop.size() > len && std::string_view(stop).starts_with(suffix)) {
                is_prefix = true;
                break;
            }
        }
        if (is_prefix) {
            hold = len;
            break;
        }
    }

    const std::size_t emit_len = pending_.size() - hold;
    if (emit_len > 0) {
        res.emit_text = pending_.substr(0, emit_len);
        pending_.erase(0, emit_len);
    }
    return res;
}

std::string StopStringMatcher::flush() {
    if (stopped_) {
        pending_.clear();
        return {};
    }
    std::string out;
    out.swap(pending_);
    return out;
}

Hash128 hash_media_ref(const protocol::MediaRef& ref) noexcept {
    // Routing must not open local paths or decode payloads.
    Hasher128 h(0x4E494E464D4D4853ULL); // "NINFMMHS"
    h.update(ref.kind);
    const char sep = '\0';
    h.update(std::string_view(&sep, 1));
    h.update(ref.uri);
    return h.finish();
}

std::vector<context::MultimodalTag> build_multimodal_tags(std::span<const protocol::MediaRef> refs,
                                                          std::uint32_t block_index) {
    std::vector<context::MultimodalTag> tags;
    tags.reserve(refs.size());
    for (const auto& r : refs) {
        tags.push_back(context::MultimodalTag{block_index, hash_media_ref(r)});
    }
    return tags;
}

class GenericFactory final : public FrontendFactory {
public:
    std::string_view family_name() const noexcept override { return "generic"; }
    std::span<const std::string_view> visible_added_tokens(std::string_view) const override {
        return {};
    }
    std::unique_ptr<TextFrontend> create(TextFrontendConfig cfg) const override {
        return std::make_unique<GenericTextFrontend>(std::move(cfg));
    }
};

std::unique_ptr<FrontendFactory> generic_factory() {
    return std::make_unique<GenericFactory>();
}

} // namespace ninfer::frontend
