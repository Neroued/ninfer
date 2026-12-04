#pragma once

#include "models/common/qwen/frontend/chat_template.h"

namespace ninfer::models::qwen::frontend {

struct MessageLayout {
    ChatRole role             = ChatRole::User;
    std::size_t begin         = 0;
    std::size_t content_begin = 0;
    std::size_t content_end   = 0;
    std::size_t end           = 0;
    bool closed               = false;
};

struct PromptLayout {
    std::vector<MessageLayout> messages;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
    bool starts_in_reasoning = false;
};

[[nodiscard]] PromptLayout inspect_prompt_layout(const text::TemplateOutput& rendered,
                                                 std::span<const models::frontend::Modality> media,
                                                 std::span<const std::size_t> media_order = {});

// Tagged empty strings mark the start of a segment without changing the rendered prompt.
[[nodiscard]] std::vector<std::size_t> extract_segment_boundaries(text::TemplateOutput& output,
                                                                  std::uint32_t control_tag,
                                                                  std::uint32_t data_tag);
} // namespace ninfer::models::qwen::frontend
