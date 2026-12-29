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
                                   std::span<const std::uint8_t> media_is_video,
                                   std::span<const std::uint32_t> media_tags) {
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

    // Tool results can be rendered in call order. Anchors distinguish even identical pads.
    std::vector<std::size_t> media_order;
    if (!media_tags.empty()) {
        std::vector<bool> seen(media_is_video.size());
        for (const auto& region : output.regions) {
            const auto tag = std::ranges::lower_bound(media_tags, region.tag);
            if (tag == media_tags.end() || *tag != region.tag) continue;
            const auto index = static_cast<std::size_t>(tag - media_tags.begin());
            if (region.begin != region.end || index >= seen.size() || seen[index])
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "chat template emitted an invalid or repeated media anchor");
            media_order.push_back(index);
            seen[index] = true;
        }
        if (!media_order.empty() && media_order.size() != media_is_video.size())
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat template omitted a media anchor");
    }

    constexpr std::string_view kAudioPad         = "<|audio_pad|>";
    constexpr std::string_view kMiniImage        = "<image>./</image>";
    constexpr std::string_view kMiniImageWrapped = "(<image>./</image>)";
    constexpr std::string_view kMiniVideo        = "<video>./</video>";
    constexpr std::string_view kMiniVideoWrapped = "(<video>./</video>)";
    constexpr std::string_view kMiniAudio        = "<audio>./</audio>";
    constexpr std::string_view kMiniAudioWrapped = "(<audio>./</audio>)";

    for (std::size_t pos = 0; pos < source.size();) {
        const auto qwen_img  = find_marker(output, kImagePad, pos);
        const auto qwen_vid  = find_marker(output, kVideoPad, pos);
        const auto qwen_aud  = find_marker(output, kAudioPad, pos);
        const auto mini_imgw = find_marker(output, kMiniImageWrapped, pos);
        const auto mini_img  = find_marker(output, kMiniImage, pos);
        const auto mini_vidw = find_marker(output, kMiniVideoWrapped, pos);
        const auto mini_vid  = find_marker(output, kMiniVideo, pos);
        const auto mini_audw = find_marker(output, kMiniAudioWrapped, pos);
        const auto mini_aud  = find_marker(output, kMiniAudio, pos);
        const auto pad       = std::min({qwen_img, qwen_vid, qwen_aud, mini_imgw, mini_img,
                                         mini_vidw, mini_vid, mini_audw, mini_aud});
        if (pad == std::string::npos) break;

        std::uint8_t kind    = 0U; // 0 = image, 1 = video, 2 = audio
        std::size_t span_len = 0;
        if (pad == qwen_img || pad == qwen_vid) {
            const bool is_video           = (pad == qwen_vid && pad != qwen_img);
            kind                          = is_video ? 1U : 0U;
            const std::string_view token  = is_video ? kVideoPad : kImagePad;
            const std::size_t wrapper_end = pad + token.size() + kVisionEnd.size();
            if (pad < kVisionStart.size() || wrapper_end > source.size() ||
                source.substr(pad - kVisionStart.size(), kVisionStart.size()) != kVisionStart ||
                source.substr(pad + token.size(), kVisionEnd.size()) != kVisionEnd ||
                !template_bytes(output, pad - kVisionStart.size(), wrapper_end)) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "chat template media pad requires a complete Qwen vision wrapper");
            }
            span_len = token.size();
        } else if (pad == qwen_aud) {
            kind     = 2U;
            span_len = kAudioPad.size();
        } else if (pad == mini_imgw) {
            kind     = 0U;
            span_len = kMiniImageWrapped.size();
        } else if (pad == mini_img) {
            kind     = 0U;
            span_len = kMiniImage.size();
        } else if (pad == mini_vidw) {
            kind     = 1U;
            span_len = kMiniVideoWrapped.size();
        } else if (pad == mini_vid) {
            kind     = 1U;
            span_len = kMiniVideo.size();
        } else if (pad == mini_audw) {
            kind     = 2U;
            span_len = kMiniAudioWrapped.size();
        } else {
            kind     = 2U;
            span_len = kMiniAudio.size();
        }
        const auto ordinal = result.media_placeholders.size();
        const auto index   = ordinal < media_order.size() ? media_order[ordinal] : ordinal;
        if (index >= media_is_video.size() || media_is_video[index] != kind) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat template media placeholders do not match input media items");
        }
        result.media_placeholders.push_back(
            MediaPlaceholder{pad, pad + span_len, index, kind == 1U, kind == 2U});
        pos = pad + span_len;
    }
    if (result.media_placeholders.size() != media_is_video.size()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "chat template did not emit placeholders for all input media items");
    }
    return result;
}

std::vector<std::size_t> extract_segment_boundaries(text::TemplateOutput& output) {
    std::vector<std::size_t> boundaries;
    std::optional<std::size_t> data_begin;
    const auto end_segment = [&](std::size_t end) {
        if (data_begin && *data_begin < end) output.literal_spans.push_back({*data_begin, end});
    };
    const auto original_literals = output.literal_spans.size();
    for (const auto& region : output.regions) {
        if (region.tag != kControlTag && region.tag != kDataTag) continue;
        if (region.begin != region.end)
            throw std::logic_error("Qwen4 segment markers must be empty");
        end_segment(region.begin);
        if (boundaries.empty() || boundaries.back() != region.begin)
            boundaries.push_back(region.begin);
        data_begin = region.tag == kDataTag ? std::optional(region.begin) : std::nullopt;
    }
    if (boundaries.empty()) return boundaries;
    end_segment(output.text.size());
    if (output.literal_spans.size() != original_literals) {
        std::inplace_merge(
            output.literal_spans.begin(),
            output.literal_spans.begin() + static_cast<std::ptrdiff_t>(original_literals),
            output.literal_spans.end(), [](auto a, auto b) { return a.begin < b.begin; });
        std::size_t count = 0;
        for (auto span : output.literal_spans) {
            if (count && span.begin <= output.literal_spans[count - 1].end)
                output.literal_spans[count - 1].end =
                    std::max(output.literal_spans[count - 1].end, span.end);
            else
                output.literal_spans[count++] = span;
        }
        output.literal_spans.resize(count);
    }
    std::erase_if(boundaries,
                  [&](auto offset) { return offset == 0 || offset == output.text.size(); });
    return boundaries;
}

} // namespace ninfer::frontend::qwen_detail
