#include "ninfer/frontend/frontend.h"

#include "ninfer/json/json.h"
#include "ninfer/text/jinja.h"

#include <algorithm>
#include <utility>

namespace ninfer::frontend {
namespace {

constexpr std::string_view kDefaultGenericTemplate =
    "{%- for m in messages -%}{{ m.role }}: {{ m.content }}\n{%- endfor -%}assistant:";

std::vector<TokenId> encode_text_with_optional_tokenizer(const text::Tokenizer* tok,
                                                         std::string_view text) {
    if (tok) {
        const auto ids = tok->encode(text);
        std::vector<TokenId> out;
        out.reserve(ids.size());
        for (int id : ids) out.push_back(static_cast<TokenId>(id));
        return out;
    }
    std::vector<TokenId> out;
    out.reserve(text.size());
    for (unsigned char c : text) out.push_back(static_cast<TokenId>(c));
    return out;
}

std::string decode_tokens_with_optional_tokenizer(const text::Tokenizer* tok,
                                                  std::span<const TokenId> ids,
                                                  std::span<const TokenId> eos_ids) {
    if (tok) {
        std::vector<int> filtered;
        filtered.reserve(ids.size());
        for (TokenId id : ids) {
            if (std::ranges::find(eos_ids, id) != eos_ids.end()) continue;
            filtered.push_back(static_cast<int>(id));
        }
        return tok->decode(filtered);
    }
    std::string out;
    out.reserve(ids.size());
    for (TokenId id : ids) {
        if (std::ranges::find(eos_ids, id) != eos_ids.end()) continue;
        if (id >= 0 && id < 256) out.push_back(static_cast<char>(id));
    }
    return out;
}

class GenericOutputDecoder final : public StreamingOutputDecoder {
public:
    GenericOutputDecoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                         std::vector<std::string> stops)
        : tok_(std::move(tok)), eos_ids_(std::move(eos_ids)), matcher_(std::move(stops)) {}

    std::vector<protocol::CanonicalStreamDelta>
    feed_tokens(std::span<const TokenId> tokens) override {
        return feed_text(decode_tokens_with_optional_tokenizer(tok_.get(), tokens, eos_ids_));
    }

    std::vector<protocol::CanonicalStreamDelta> feed_text(std::string_view text) override {
        std::vector<protocol::CanonicalStreamDelta> out;
        if (matcher_.stopped() || text.empty()) return out;
        auto res = matcher_.feed(text);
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
        return tools_;
    }

private:
    std::shared_ptr<const text::Tokenizer> tok_;
    std::vector<TokenId> eos_ids_;
    StopStringMatcher matcher_;
    std::string content_;
    std::string reasoning_;
    std::vector<protocol::ToolCallRecord> tools_;
};

class GenericTextFrontend final : public TextFrontend {
public:
    explicit GenericTextFrontend(TextFrontendConfig cfg)
        : cfg_(std::move(cfg)),
          tmpl_(cfg_.chat_template_source.empty() ? std::string(kDefaultGenericTemplate)
                                                  : cfg_.chat_template_source,
                "generic_chat") {}

    std::string_view family_name() const noexcept override { return "generic"; }

    std::string_view model_id() const noexcept override { return cfg_.model_id; }

    PreparedPrompt prepare_prompt(const protocol::CanonicalRequest& request) const override {
        PreparedPrompt pp;
        pp.namespace_id = cfg_.cache_namespace_id;
        pp.constraint   = request.constraint;

        if (request.api == protocol::ApiFormat::OpenAiCompletions) {
            if (!request.raw_prompt_tokens.empty()) {
                pp.token_ids = request.raw_prompt_tokens;
                return pp;
            }
            pp.rendered_prompt = request.raw_prompt;
            pp.token_ids =
                encode_text_with_optional_tokenizer(cfg_.tokenizer.get(), pp.rendered_prompt);
            return pp;
        }

        // Collect multimodal refs & render Jinja chat template via Step 1 ninfer::json::MutDoc.
        json::MutDoc ctx;
        auto root = ctx.obj();
        auto msgs = ctx.arr();
        for (const auto& m : request.messages) {
            auto mo = ctx.obj();
            ctx.obj_put(mo, "role", ctx.str(m.role));
            ctx.obj_put(mo, "content", ctx.str(m.content));
            ctx.arr_push(msgs, mo);
            for (const auto& media : m.media) pp.media_refs.push_back(media);
        }
        ctx.obj_put(root, "messages", msgs);
        ctx.obj_put(root, "add_generation_prompt", ctx.boolean(true));
        ctx.set_root(root);

        pp.rendered_prompt = tmpl_.render(ctx.root()).text;
        pp.token_ids =
            encode_text_with_optional_tokenizer(cfg_.tokenizer.get(), pp.rendered_prompt);
        pp.mm_tags = build_multimodal_tags(pp.media_refs, 0);
        return pp;
    }

    std::unique_ptr<StreamingOutputDecoder>
    create_output_decoder(const protocol::CanonicalRequest& request) const override {
        return std::make_unique<GenericOutputDecoder>(cfg_.tokenizer, cfg_.eos_token_ids,
                                                      request.sampling.stop_strings);
    }

private:
    TextFrontendConfig cfg_;
    text::JinjaTemplate tmpl_;
};

} // namespace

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

    // Search for earliest full occurrence of any stop string.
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

    // Hold back ONLY the longest suffix that matches a proper prefix of some stop string.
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

std::unique_ptr<TextFrontend> make_generic_text_frontend(TextFrontendConfig cfg) {
    return std::make_unique<GenericTextFrontend>(std::move(cfg));
}

} // namespace ninfer::frontend
