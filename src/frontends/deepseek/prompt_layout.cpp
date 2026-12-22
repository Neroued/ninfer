#include "deepseek/internal.h"

#include "ninfer/error.h"

#include <algorithm>
#include <utility>

namespace ninfer::frontend::deepseek_detail {
namespace {

// Only tagged assistant fields may promote a grounding marker out of the literal spans.
// Checking the whole marker against one origin prevents splicing adjacent data fields.
std::vector<text::ByteSpan> protected_data(const text::TemplateOutput& out) {
    std::vector<text::ByteSpan> result;
    auto origin = out.regions.begin();
    for (const auto span : out.literal_spans) {
        auto start       = span.begin;
        const auto bytes = std::string_view(out.text).substr(span.begin, span.end - span.begin);
        for (auto i = bytes.find("<｜"); i != bytes.npos; i = bytes.find("<｜", i + 1)) {
            const auto at = span.begin + i;
            while (origin != out.regions.end() && origin->end <= at) ++origin;
            if (origin == out.regions.end() || origin->tag != kAssistantData || origin->begin > at)
                continue;
            for (const auto marker : kGrounding) {
                if (at + marker.size() > origin->end || !bytes.substr(i).starts_with(marker))
                    continue;
                if (at > start) result.push_back({start, at});
                start = at + marker.size();
                break;
            }
        }
        if (start < span.end) result.push_back({start, span.end});
    }
    return result;
}

} // namespace

void inspect_layout(PreparedPrompt& pp, text::TemplateOutput out,
                    std::span<const std::uint8_t> had_reasoning) {
    pp.literal_spans              = protected_data(out);
    pp.rendered_prompt            = std::move(out.text);
    const std::string_view source = pp.rendered_prompt;
    std::string_view role;
    std::size_t assistant = 0;
    const auto boundary   = [&](std::size_t end) {
        if (role.empty()) return;
        pp.semantic_byte_boundaries.push_back(end);
        pp.semantic_boundary_roles.emplace_back(role);
        role = {};
    };
    for (auto pos = source.find('<'); pos != source.npos; pos = source.find('<', pos + 1)) {
        const auto is = [&](std::string_view marker) {
            return source.substr(pos).starts_with(marker) &&
                   !text::overlaps(pp.literal_spans, pos, pos + marker.size());
        };
        if (is(kImage)) {
            pp.media_placeholders.push_back(
                {pos, pos + kImage.size(), pp.media_placeholders.size(), false});
        } else if (is(kSystem) || is(kUser) || is(kReminder) || is(kAssistant)) {
            boundary(pos);
            role                   = is(kSystem)     ? "system"
                                     : is(kUser)     ? "user"
                                     : is(kReminder) ? "latest_reminder"
                                                     : "assistant";
            pp.starts_in_reasoning = false;
            if (role == "assistant") {
                const auto open = pos + kAssistant.size();
                const bool thinking =
                    source.substr(open).starts_with(kThinkOpen) &&
                    !text::overlaps(pp.literal_spans, open, open + kThinkOpen.size());
                if (assistant < had_reasoning.size() && had_reasoning[assistant] && !thinking &&
                    !pp.rewrite_recovery_boundary_index && !pp.semantic_byte_boundaries.empty())
                    pp.rewrite_recovery_boundary_index = pp.semantic_byte_boundaries.size() - 1;
                ++assistant;
                pp.starts_in_reasoning = thinking;
            }
        } else if (role == "assistant" && is(kThinkClose)) {
            pp.starts_in_reasoning = false;
        } else if (is(kEos)) {
            pp.starts_in_reasoning = false;
            boundary(pos + kEos.size());
        }
    }
    if (role != "assistant") boundary(source.size());
    if (pp.media_placeholders.size() != pp.media_refs.size())
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "image placeholders do not match input media");
}

void tokenize(PreparedPrompt& pp, const TextFrontendConfig& cfg, const PrepareOptions& options) {
    if (options.defer_multimodal_tokenization && pp.has_multimodal()) {
        pp.tokenized = false;
        return;
    }
    text::EncodeOptions encode;
    if (options.max_prompt_tokens) encode.max_tokens = options.max_prompt_tokens;
    auto offsets = pp.semantic_byte_boundaries;
    for (const auto& mp : pp.media_placeholders) offsets.push_back(mp.byte_begin);
    if (cfg.tokenizer) {
        auto encoded = cfg.tokenizer->encode_segmented_with_boundaries(
            pp.rendered_prompt, offsets, pp.segment_boundaries, encode, pp.literal_spans);
        pp.token_ids = std::move(encoded.input_ids);
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            const auto& point = encoded.boundaries[i];
            offsets[i]        = point.exact_frontier.value_or(point.stable_frontier);
        }
    } else {
        const auto bytes = std::string_view(pp.rendered_prompt).substr(0, encode.max_tokens);
        pp.token_ids.reserve(bytes.size());
        for (unsigned char c : bytes) pp.token_ids.push_back(c);
    }
    pp.truncated_prompt_budget = pp.token_ids.size() == encode.max_tokens;
    if (pp.truncated_prompt_budget) return;
    bool leading  = true;
    std::size_t i = 0;
    for (const auto& role : pp.semantic_boundary_roles) {
        leading = leading && role == "system";
        pp.semantic_boundaries.push_back({static_cast<std::uint32_t>(offsets[i++]), role, leading});
    }
    if (const auto index = pp.rewrite_recovery_boundary_index)
        pp.rewrite_recovery_frontier = pp.semantic_boundaries[*index].token_offset;
    for (const auto& mp : pp.media_placeholders)
        pp.mm_tags.push_back(
            {static_cast<std::uint32_t>(offsets[i++] / std::max(1U, cfg.block_tokens)),
             hash_media_ref(pp.media_refs[mp.media_index])});
}

} // namespace ninfer::frontend::deepseek_detail
