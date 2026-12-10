#include "qwen/internal.h"

#include "ninfer/error.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::frontend::qwen_detail {
namespace {

constexpr std::string_view kStart       = "<|im_start|>";
constexpr std::string_view kEnd         = "<|im_end|>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";
constexpr std::string_view kImagePad    = "<|image_pad|>";
constexpr std::string_view kVideoPad    = "<|video_pad|>";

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

} // namespace

PromptLayout inspect_prompt_layout(const text::TemplateOutput& output,
                                   std::span<const std::uint8_t> media_is_video) {
    PromptLayout result;
    const std::string_view source = output.text;

    for (auto pos = find_marker(output, kStart, 0); pos != std::string::npos;) {
        const auto header_end = source.find('\n', pos + kStart.size());
        if (header_end == std::string::npos) break;
        const auto role = source.substr(pos + kStart.size(), header_end - pos - kStart.size());
        if (role != "assistant" && role != "user" && role != "system" && role != "developer" &&
            role != "tool") {
            pos = find_marker(output, kStart, header_end + 1);
            continue;
        }
        const auto next  = find_marker(output, kStart, header_end + 1);
        const auto close = find_marker(output, kEnd, header_end + 1);
        const bool closed =
            close != std::string::npos && (next == std::string::npos || close < next);
        const auto content_end =
            closed ? close : (next == std::string::npos ? source.size() : next);
        auto end = closed ? close + kEnd.size() : content_end;
        if (closed && end < source.size() && source[end] == '\n') ++end;
        result.messages.push_back(
            PromptMessageLayout{std::string(role), pos, header_end + 1, content_end, end, closed});
        if (role == "assistant" && !closed && next == std::string::npos) {
            // Only the final unclosed assistant turn determines whether generation begins inside
            // <think>...</think> reasoning.
            const auto body     = source.substr(header_end + 1, content_end - header_end - 1);
            const auto open_end = (body.starts_with(kThinkOpen) &&
                                   template_bytes(output, header_end + 1,
                                                  header_end + 1 + kThinkOpen.size()))
                                      ? (header_end + 1 + kThinkOpen.size())
                                      : std::string::npos;
            const auto close_think = open_end == std::string::npos
                                         ? std::string::npos
                                         : find_marker(output, kThinkClose, open_end);
            result.starts_in_reasoning =
                open_end != std::string::npos && close_think == std::string::npos;
        }
        pos = next;
    }

    // Extract template-emitted Qwen vision placeholders in input order, ignoring any user literal text.
    for (std::size_t pos = 0; pos < source.size();) {
        const auto image = find_marker(output, kImagePad, pos);
        const auto video = find_marker(output, kVideoPad, pos);
        const auto pad   = std::min(image, video);
        if (pad == std::string::npos) break;
        const bool is_video           = (pad == video && pad != image);
        const std::string_view token  = is_video ? kVideoPad : kImagePad;
        const std::size_t wrapper_end = pad + token.size() + kVisionEnd.size();
        if (pad < kVisionStart.size() || wrapper_end > source.size() ||
            source.substr(pad - kVisionStart.size(), kVisionStart.size()) != kVisionStart ||
            source.substr(pad + token.size(), kVisionEnd.size()) != kVisionEnd ||
            !template_bytes(output, pad - kVisionStart.size(), wrapper_end)) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat template media pad requires a complete Qwen vision wrapper");
        }
        const std::size_t index = result.media_placeholders.size();
        if (index >= media_is_video.size() || (media_is_video[index] != 0) != is_video) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat template media placeholders do not match input media items");
        }
        result.media_placeholders.push_back(
            MediaPlaceholderSpan{pad, pad + token.size(), index, is_video});
        pos = pad + token.size();
    }
    if (result.media_placeholders.size() != media_is_video.size()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "chat template did not emit placeholders for all input media items");
    }
    return result;
}

} // namespace ninfer::frontend::qwen_detail
