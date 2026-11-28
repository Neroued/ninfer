#pragma once

#include "ninfer/types.h"

namespace ninfer::runtime::stage {

using ninfer::PlePlacementPolicy;
using ninfer::ple_placement_from_option;
using ninfer::ple_placement_name;

[[nodiscard]] inline PlePlacementPolicy parse_ple_placement(std::string_view text) {
    return ninfer::ple_placement_from_option(text);
}

} // namespace ninfer::runtime::stage
