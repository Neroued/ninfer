#include "glm/internal.h"

#include "ninfer/error.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace ninfer::frontend::glm_detail {
namespace {

bool template_bytes(const text::TemplateOutput& output, std::size_t begin, std::size_t end) {
    return !text::overlaps(output.literal_spans, begin, end);
}

std::size_t find_marker(const text::TemplateOutput& output, std::string_view marker,
                        std::size_t begin) {
    for (auto pos = output.text.find(marker, begin); pos != std::string::npos;
         pos      = output.text.find(marker, pos + marker.size())) {
        if (template_bytes(output, pos, pos + marker.size())) return pos;
    }
    return std::string::npos;
}

std::optional<std::string_view> glm_role_for_marker(std::string_view name) noexcept {
    if (name == "system") return "system";
    if (name == "user") return "user";
    if (name == "assistant") return "assistant";
    if (name == "observation") return "tool";
    return std::nullopt;
}

bool is_ascii_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

} // namespace

PromptLayout inspect_prompt_layout(const text::TemplateOutput& output,
                                   std::span<const std::uint8_t> media_is_video,
                                   std::span<const std::size_t> media_order) {
    PromptLayout result;
    const std::string_view source = output.text;

    for (std::size_t pos = 0; (pos = source.find("<|", pos)) != std::string_view::npos; ++pos) {
        const auto close = source.find("|>", pos + 2);
        if (close == std::string_view::npos) break;
        const std::size_t tag_end = close + 2;
        if (!template_bytes(output, pos, tag_end)) continue;
        const auto role = glm_role_for_marker(source.substr(pos + 2, close - pos - 2));
        if (!role) continue;
        if (!result.messages.empty()) {
            auto& prev       = result.messages.back();
            prev.content_end = pos;
            prev.end         = pos;
            prev.closed      = true;
        }
        result.messages.push_back(PromptMessageLayout{
            std::string(*role), pos, tag_end, source.size(), source.size(), false});
        pos = tag_end - 1;
    }

    // Objectively derive starts_in_reasoning from the actual final unclosed assistant turn.
    if (!result.messages.empty()) {
        const auto& last = result.messages.back();
        if (last.role == "assistant" && !last.closed) {
            std::size_t body_pos = last.content_begin;
            while (body_pos < last.content_end && is_ascii_ws(source[body_pos])) ++body_pos;
            const bool has_open =
                body_pos + kThinkOpen.size() <= last.content_end &&
                source.substr(body_pos, kThinkOpen.size()) == kThinkOpen &&
                template_bytes(output, body_pos, body_pos + kThinkOpen.size());
            if (has_open) {
                const auto close_think = find_marker(output, kThinkClose, body_pos + kThinkOpen.size());
                result.starts_in_reasoning =
                    (close_think == std::string::npos || close_think >= last.content_end);
            }
        }
    }

    for (std::size_t pos = 0; pos < source.size();) {
        const auto image = find_marker(output, kImagePad, pos);
        const auto video = find_marker(output, kVideoPad, pos);
        const auto pad   = std::min(image, video);
        if (pad == std::string::npos) break;
        const bool is_video           = (pad == video && pad != image);
        const std::string_view start  = is_video ? kVideoStart : kImageStart;
        const std::string_view token  = is_video ? kVideoPad : kImagePad;
        const std::string_view finish = is_video ? kVideoEnd : kImageEnd;
        const std::size_t wrapper_end = pad + token.size() + finish.size();
        if (pad < start.size() || wrapper_end > source.size() ||
            source.substr(pad - start.size(), start.size()) != start ||
            source.substr(pad + token.size(), finish.size()) != finish ||
            !template_bytes(output, pad - start.size(), wrapper_end)) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat template media pad requires a complete GLM vision wrapper");
        }
        const auto ordinal = result.media_placeholders.size();
        const auto index   = ordinal < media_order.size() ? media_order[ordinal] : ordinal;
        if (index >= media_is_video.size() || (media_is_video[index] != 0) != is_video) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat template media placeholders do not match input media items");
        }
        result.media_placeholders.push_back(
            MediaPlaceholder{pad, pad + token.size(), index, is_video});
        pos = pad + token.size();
    }
    if (result.media_placeholders.size() != media_is_video.size()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "chat template did not emit placeholders for all input media items");
    }
    return result;
}

} // namespace ninfer::frontend::glm_detail
