#include "models/common/qwen/frontend/prompt_layout.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen::frontend {
namespace {

constexpr std::string_view kStart       = "<|im_start|>";
constexpr std::string_view kEnd         = "<|im_end|>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";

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
                                   std::span<const models::frontend::Modality> media,
                                   std::span<const std::size_t> media_order) {
    PromptLayout result;
    const std::string_view source = output.text;
    for (auto pos = find_marker(output, kStart, 0); pos != std::string::npos;) {
        const auto header_end = source.find('\n', pos + kStart.size());
        if (header_end == std::string::npos) break;
        const auto role = source.substr(pos + kStart.size(), header_end - pos - kStart.size());
        ChatRole parsed;
        if (role == "assistant")
            parsed = ChatRole::Assistant;
        else if (role == "user")
            parsed = ChatRole::User;
        else if (role == "system")
            parsed = ChatRole::System;
        else if (role == "developer")
            parsed = ChatRole::Developer;
        else if (role == "tool")
            parsed = ChatRole::Tool;
        else {
            pos = find_marker(output, kStart, header_end + 1);
            continue;
        }
        const auto next  = find_marker(output, kStart, header_end + 1);
        const auto close = find_marker(output, kEnd, header_end + 1);
        const bool closed =
            close != std::string::npos && (next == std::string::npos || close < next);
        const auto content_end = closed ? close : next == std::string::npos ? source.size() : next;
        auto end               = closed ? close + kEnd.size() : content_end;
        if (closed && end < source.size() && source[end] == '\n') ++end;
        result.messages.push_back({parsed, pos, header_end + 1, content_end, end, closed});
        if (parsed == ChatRole::Assistant) {
            const auto body = source.substr(header_end + 1, content_end - header_end - 1);
            if (!closed && next == std::string::npos) {
                // Only the final assistant prefix controls the initial output channel.
                const auto open_end =
                    body.starts_with("<think>") &&
                            template_bytes(output, header_end + 1, header_end + 1 + 7)
                        ? header_end + 1 + 7
                        : std::string::npos;
                const auto close_think = open_end == std::string::npos
                                             ? std::string::npos
                                             : find_marker(output, "</think>", open_end);
                result.starts_in_reasoning =
                    open_end != std::string::npos && close_think == std::string::npos;
            }
        }
        pos = next;
    }

    // Each media input contributes one complete placeholder in the serialized turn order.
    for (std::size_t pos = 0; pos < source.size();) {
        const auto image = find_marker(output, "<|image_pad|>", pos);
        const auto video = find_marker(output, "<|video_pad|>", pos);
        const auto pad   = std::min(image, video);
        if (pad == std::string::npos) break;
        const auto modality =
            pad == image ? models::frontend::Modality::Image : models::frontend::Modality::Video;
        const std::string_view token =
            modality == models::frontend::Modality::Image ? "<|image_pad|>" : "<|video_pad|>";
        if (pad < kVisionStart.size() ||
            source.substr(pad - kVisionStart.size(), kVisionStart.size()) != kVisionStart ||
            source.substr(pad + token.size(), kVisionEnd.size()) != kVisionEnd ||
            !template_bytes(output, pad - kVisionStart.size(),
                            pad + token.size() + kVisionEnd.size())) {
            throw std::invalid_argument(
                "chat template media pad requires a complete Qwen vision wrapper");
        }
        const auto ordinal = result.media_placeholders.size();
        if (ordinal >= media.size()) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        const auto index = media_order.empty() ? ordinal : media_order[ordinal];
        if (media[index] != modality) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        result.media_placeholders.push_back({{pad, pad + token.size()}, modality, index});
        pos = pad + token.size();
    }
    if (result.media_placeholders.size() != media.size()) {
        throw std::invalid_argument("chat template omitted an input media placeholder");
    }
    return result;
}

std::vector<std::size_t> extract_segment_boundaries(text::TemplateOutput& output,
                                                    std::uint32_t control_tag,
                                                    std::uint32_t data_tag) {
    std::vector<std::size_t> boundaries;
    std::optional<std::size_t> data_begin;
    const auto end_segment = [&](std::size_t end) {
        if (data_begin && *data_begin < end) output.literal_spans.push_back({*data_begin, end});
    };
    const auto original_literals = output.literal_spans.size();
    for (const auto& region : output.regions) {
        if (region.tag != control_tag && region.tag != data_tag) continue;
        if (region.begin != region.end)
            throw std::logic_error("Qwen4 segment markers must be empty");
        end_segment(region.begin);
        if (boundaries.empty() || boundaries.back() != region.begin)
            boundaries.push_back(region.begin);
        data_begin = region.tag == data_tag ? std::optional(region.begin) : std::nullopt;
    }
    if (boundaries.empty()) return boundaries;
    end_segment(output.text.size());
    if (output.literal_spans.size() != original_literals) {
        std::inplace_merge(
            output.literal_spans.begin(), output.literal_spans.begin() + original_literals,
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

} // namespace ninfer::models::qwen::frontend
