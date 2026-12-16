#pragma once

#include "ninfer/json/json.h"

#include <array>
#include <string_view>

namespace ninfer::models::qwen {

inline constexpr std::string_view kThinkClose = "</think>";
inline constexpr std::string_view kToolOpen   = "<tool_call>";
inline constexpr std::string_view kToolClose  = "</tool_call>";

inline constexpr std::array kVisibleMarkers{kThinkClose, kToolOpen, kToolClose};

inline bool is_qwen4_protocol(std::string_view tokenizer_config_json) {
    if (tokenizer_config_json.empty()) { return false; }
    try {
        const auto doc    = json::Doc::parse(tokenizer_config_json);
        const auto config = doc.root();
        if (config.find("tokenizer_class").try_string() == "Qwen4Tokenizer") { return true; }
        const auto added = config.find("added_tokens_decoder");
        if (!added.is_object() ||
            config.ptr("/response_template/fields/reasoning_content/close").try_string() !=
                kThinkClose) {
            return false;
        }
        for (const auto marker : kVisibleMarkers) {
            bool found = false;
            for (const auto& [id, token] : added.object()) {
                (void)id;
                if (token.find("content").try_string() == marker &&
                    token.find("special").try_bool() == true) {
                    found = true;
                    break;
                }
            }
            if (!found) { return false; }
        }
        return true;
    } catch (const json::JsonError&) { return false; }
}

} // namespace ninfer::models::qwen
