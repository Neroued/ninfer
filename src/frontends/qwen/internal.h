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
                                                 std::span<const std::uint8_t> media_is_video);

[[nodiscard]] std::unique_ptr<StreamingOutputDecoder>
make_qwen_output_decoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                         std::vector<std::string> stop_strings, bool starts_in_reasoning,
                         std::shared_ptr<const ToolCallOutputContract> tool_contract,
                         std::string continuation = {});

} // namespace ninfer::frontend::qwen_detail
