#pragma once

#include "ninfer/protocol/types.h"
#include "ninfer/text/json_schema.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::frontend {

struct ToolCallOutputContract {
    struct Parameter {
        std::string name;
        text::SchemaTypes types{};
    };

    struct Tool {
        std::size_t declaration_index = 0;
        std::string name;
        std::string description;
        std::string schema_json;
        bool strict = false;
        std::vector<Parameter> parameters{};
        // Local decoder metadata only. The grammar uses the lowered name.
        std::string wire_namespace{};
        std::string wire_name{};
    };

    bool required    = false;
    bool parallel    = true;
    bool constrained = false;
    std::vector<Tool> tools{};
};

[[nodiscard]] std::shared_ptr<ToolCallOutputContract>
build_tool_call_output_contract(std::span<const protocol::ToolDefinition> tools);

[[nodiscard]] std::shared_ptr<ToolCallOutputContract> select_tool_call_contract(
    std::shared_ptr<ToolCallOutputContract> declarations,
    const protocol::ToolChoice& choice,
    protocol::ToolStrictLevel strict_level = protocol::ToolStrictLevel::Function);

// Globally unique high-entropy OpenAI-compatible tool call identifier: "call_<24 alnum>".
[[nodiscard]] std::string new_tool_call_id();

} // namespace ninfer::frontend
