#pragma once

#include <ninfer/targets/qwen3/frontend.h>
#include <ninfer/targets/qwen3/frontend_resources.h>
#include <ninfer/targets/qwen3/prepared_prompt.h>
#include "targets/qwen3/impl/frontend/token_grammar.h"
#include <span>
#include <utility>
#include <string_view>

namespace ninfer::targets::qwen3 {

class FrontendTestAccess {
public:
    [[nodiscard]] static Frontend create_component(const FrontendResources& resources,
                                                   bool vision_enabled = true);
    [[nodiscard]] static const PreparedPromptData& inspect(const PreparedPrompt& prompt);

    // Post-parse tool argument validation: checks decoded arguments against the
    // tool schema's required fields and fills missing values with type-appropriate
    // defaults. Exposed for unit testing.
    [[nodiscard]] static std::pair<std::string, bool> validate_tool_arguments(
        std::string_view tool_name, std::string arguments_json,
        std::span<const TokenGrammarData::Definition> definitions);
};

} // namespace ninfer::targets::qwen3
