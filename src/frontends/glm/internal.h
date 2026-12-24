#pragma once

#include "ninfer/frontend/frontend.h"
#include "ninfer/frontend/tool_contract.h"
#include "ninfer/media_placeholder.h"
#include "ninfer/text/jinja.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::frontend::glm_detail {

enum class Codec : std::uint8_t { BufferedNormalize, RawString, JsonValue };

inline Codec encoding(const ToolCallOutputContract::Parameter& parameter) noexcept {
    if (!parameter.types.bits) return Codec::BufferedNormalize;
    return (parameter.types.bits & static_cast<std::uint8_t>(text::SchemaType::String))
               ? Codec::RawString
               : Codec::JsonValue;
}

inline constexpr std::string_view kToolOpen   = "<tool_call>";
inline constexpr std::string_view kToolClose  = "</tool_call>";
inline constexpr std::string_view kKeyOpen    = "<arg_key>";
inline constexpr std::string_view kKeyClose   = "</arg_key>";
inline constexpr std::string_view kValueOpen  = "<arg_value>";
inline constexpr std::string_view kValueClose = "</arg_value>";
inline constexpr std::string_view kThinkOpen  = "<think>";
inline constexpr std::string_view kThinkClose = "</think>";

inline constexpr std::string_view kImageStart = "<|begin_of_image|>";
inline constexpr std::string_view kImagePad   = "<|image|>";
inline constexpr std::string_view kImageEnd   = "<|end_of_image|>";
inline constexpr std::string_view kVideoStart = "<|begin_of_video|>";
inline constexpr std::string_view kVideoPad   = "<|video|>";
inline constexpr std::string_view kVideoEnd   = "<|end_of_video|>";

bool valid_function_name(std::string_view name, std::size_t max_len = 128) noexcept;
bool valid_parameter_name(std::string_view name) noexcept;

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
prepare_tools(const protocol::CanonicalRequest& request, protocol::ToolStrictLevel level);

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
    std::vector<MediaPlaceholder> media_placeholders{};
    bool starts_in_reasoning = false;
};

[[nodiscard]] PromptLayout inspect_prompt_layout(const text::TemplateOutput& output,
                                                 std::span<const std::uint8_t> media_is_video,
                                                 std::span<const std::size_t> media_order = {});

[[nodiscard]] inline bool
combined_json_tools(const std::optional<text::OutputConstraint>& body,
                    const std::shared_ptr<const ToolCallOutputContract>& contract) noexcept {
    return body && contract && !contract->tools.empty() && !contract->required;
}

[[nodiscard]] std::unique_ptr<StreamingOutputDecoder>
make_glm_output_decoder(std::shared_ptr<const text::Tokenizer> tok, std::vector<TokenId> eos_ids,
                        std::vector<std::string> model_stops, std::vector<std::string> user_stops,
                        bool starts_in_reasoning, std::string_view reasoning_close,
                        std::shared_ptr<const ToolCallOutputContract> tool_contract,
                        std::string continuation, bool combined);

} // namespace ninfer::frontend::glm_detail
