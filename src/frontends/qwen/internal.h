#pragma once

#include "ninfer/frontend/frontend.h"
#include "ninfer/frontend/tool_contract.h"
#include "ninfer/text/jinja.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::frontend::qwen_detail {

inline constexpr std::string_view kToolOpen       = "<tool_call>";
inline constexpr std::string_view kToolClose      = "</tool_call>";
inline constexpr std::string_view kFunctionOpen   = "<function=";
inline constexpr std::string_view kFunctionClose  = "</function>";
inline constexpr std::string_view kParamOpen      = "<parameter=";
inline constexpr std::string_view kParamClose     = "</parameter>";
inline constexpr std::string_view kParameterEnd   = "\n</parameter>";
inline constexpr std::string_view kThinkOpen      = "<think>";
inline constexpr std::string_view kThinkClose     = "</think>";
inline constexpr std::string_view kCanonicalReasoningCloseSerialization = "\n</think>\n\n";

inline constexpr std::string_view kControlSegment = "ninfer_control_segment";
inline constexpr std::string_view kDataSegment    = "ninfer_data_segment";
inline constexpr std::uint32_t kControlTag = 1;
inline constexpr std::uint32_t kDataTag    = 2;

struct PromptMessageLayout {
    std::string role;
    std::size_t begin         = 0;
    std::size_t content_begin = 0;
    std::size_t content_end   = 0;
    std::size_t end           = 0;
    bool closed               = false;
};

struct PromptLayout {
    std::vector<PromptMessageLayout> messages{};
    std::vector<MediaPlaceholderSpan> media_placeholders{};
    bool starts_in_reasoning = false;
};

[[nodiscard]] PromptLayout inspect_prompt_layout(const text::TemplateOutput& output,
                                                 std::span<const std::uint8_t> media_is_video,
                                                 std::span<const std::uint32_t> media_tags = {});

[[nodiscard]] std::vector<std::size_t> extract_segment_boundaries(text::TemplateOutput& output);

[[nodiscard]] inline bool
combined_json_tools(const std::optional<OutputConstraint>& body,
                    const std::shared_ptr<const ToolCallOutputContract>& contract) noexcept {
    return body && contract && !contract->tools.empty() && !contract->required;
}

[[nodiscard]] std::unique_ptr<StreamingOutputDecoder>
make_qwen_output_decoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                         std::vector<std::string> model_stops, std::vector<std::string> user_stops,
                         bool starts_in_reasoning, std::string_view reasoning_close,
                         std::shared_ptr<const ToolCallOutputContract> tool_contract,
                         QwenChatProtocol protocol, std::string continuation, bool combined);

} // namespace ninfer::frontend::qwen_detail
