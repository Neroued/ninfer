#pragma once

#include "ninfer/frontend/tool_contract.h"
#include "ninfer/json/json.h"
#include "ninfer/protocol/types.h"

#include <cstddef>

namespace ninfer::frontend::detail {

// Materialize a single closed root object schema for strict XML tool parameters
// (resolving root-level allOf / $ref while relocating nested local refs under /$defs/source).
void normalize_strict_object_schema(ToolCallOutputContract::Tool& tool, json::Val source);

// Validate and copy history tool_calls[].function.arguments JSON for chat template rendering.
// Throws RequestError(InvalidRequest) on malformed JSON or unsupported root type.
[[nodiscard]] json::MutVal
parse_history_tool_arguments(json::MutDoc& ctx, const protocol::ToolCallRecord& call,
                             std::size_t message_index, std::size_t call_index,
                             bool allow_object_array);

// Project a ToolDefinition into a Jinja function object preserving received wire field order.
[[nodiscard]] json::MutVal build_prompt_tool_function(json::MutDoc& ctx,
                                                      const protocol::ToolDefinition& tool);

} // namespace ninfer::frontend::detail
