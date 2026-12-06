#pragma once

#include <string_view>

namespace ninfer::models::qwen::frontend {

enum class ChatProtocol { Legacy, Qwen4 };

inline constexpr std::string_view kThinkClose = "</think>";

constexpr std::string_view reasoning_close(ChatProtocol protocol) {
    return protocol == ChatProtocol::Qwen4 ? kThinkClose : "\n</think>\n\n";
}

} // namespace ninfer::models::qwen::frontend
