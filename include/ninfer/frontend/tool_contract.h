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
    enum class Encoding : std::uint8_t {
        BufferedNormalize, // Undeclared parameter schema: buffer then decide JSON literal vs string
        RawString,         // Declared schema includes string: stream raw bytes as JSON string
        JsonValue,         // Declared non-string JSON value: stream and validate JSON value
    };

    enum class NormalizationPolicy : std::uint8_t {
        Legacy,
        DeclaredTypes,
    };

    struct Parameter {
        std::string name;
        Encoding encoding          = Encoding::BufferedNormalize;
        NormalizationPolicy policy = NormalizationPolicy::Legacy;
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

[[nodiscard]] bool valid_function_name(std::string_view name, std::size_t max_len = 128) noexcept;
[[nodiscard]] bool valid_parameter_name(std::string_view name) noexcept;

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const protocol::ToolDefinition> tools);

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract> select_tool_call_contract(
    const std::shared_ptr<const ToolCallOutputContract>& declarations,
    const protocol::ToolChoice& choice,
    protocol::ToolStrictLevel strict_level = protocol::ToolStrictLevel::Function);

// Globally unique high-entropy OpenAI-compatible tool call identifier: "call_<24 alnum>".
[[nodiscard]] std::string new_tool_call_id();

} // namespace ninfer::frontend
