#pragma once

#include "ninfer/json/json.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::text {

struct ParsedJsonNumbers {
    json::MutDoc value;
    std::vector<std::string> inexact_numbers;
};

// Keep the last value of repeated keys and report the surviving inexact number locations.
[[nodiscard]] ParsedJsonNumbers parse_json_numbers(std::string_view source);

// Applies the precision contract to assertions in the selected schema.
[[nodiscard]] std::optional<std::string>
inexact_schema_number(const ParsedJsonNumbers& parsed, std::string_view schema_pointer = {});

} // namespace ninfer::text
