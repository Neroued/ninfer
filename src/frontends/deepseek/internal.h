#pragma once

#include "ninfer/frontend/frontend.h"
#include "ninfer/text/jinja.h"

#include <array>
#include <string_view>

namespace ninfer::frontend::deepseek_detail {

inline constexpr std::string_view kBos          = "<｜begin▁of▁sentence｜>";
inline constexpr std::string_view kEos          = "<｜end▁of▁sentence｜>";
inline constexpr std::string_view kSystem       = "<｜System｜>";
inline constexpr std::string_view kUser         = "<｜User｜>";
inline constexpr std::string_view kAssistant    = "<｜Assistant｜>";
inline constexpr std::string_view kReminder     = "<｜latest_reminder｜>";
inline constexpr std::string_view kImage        = "<｜deepseek_image｜>";
inline constexpr std::string_view kThinkOpen    = "<think>";
inline constexpr std::string_view kThinkClose   = "</think>";
inline constexpr std::string_view kDsml         = "｜DSML｜";
inline constexpr std::string_view kCalls        = "\n\n<｜DSML｜ calls>\n";
inline constexpr std::string_view kEndCalls     = "</｜DSML｜ calls>";
inline constexpr std::string_view kInvoke       = "<｜DSML｜ invoke name=\"";
inline constexpr std::string_view kEndInvoke    = "</｜DSML｜ invoke>\n";
inline constexpr std::string_view kParameter    = "<｜DSML｜ parameter name=\"";
inline constexpr std::string_view kEndParameter = "</｜DSML｜ parameter>";
inline constexpr std::array<std::string_view, 8> kGrounding{
    "<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>",
    "<｜/box｜>",     "<｜box｜>",     "<｜/ref｜>",   "<｜ref｜>"};
inline constexpr std::uint32_t kAssistantData = 1;

std::string qualified_name(std::string_view name, std::string_view group, std::string_view wire);
bool valid_parameter(std::string_view name) noexcept;
std::shared_ptr<const ToolCallOutputContract>
prepare_tools(const protocol::CanonicalRequest& request, protocol::ToolStrictLevel level);

void inspect_layout(PreparedPrompt& prompt, text::TemplateOutput rendered,
                    std::span<const std::uint8_t> had_reasoning);
void tokenize(PreparedPrompt& prompt, const TextFrontendConfig& cfg, const PrepareOptions& options);

struct ControlIds {
    TokenId dsml  = -1;
    TokenId close = -1;
};

std::unique_ptr<StreamingOutputDecoder> make_decoder(const TextFrontendConfig& config,
                                                     const protocol::CanonicalRequest& request,
                                                     const PreparedPrompt& prepared,
                                                     ControlIds controls);

} // namespace ninfer::frontend::deepseek_detail
