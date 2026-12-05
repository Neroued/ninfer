#pragma once

#include <cstddef>

#include <stdexcept>

namespace ninfer::models::qwen4::ple {

inline constexpr std::size_t kHostReserveBytes = 8ULL << 30;

class HostRamBudgetError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

void require_host_placement();

// The offer excludes ordinary model weights and media. Only a pending table is charged here.
// The returned offer still includes Host execution and control allocations.
[[nodiscard]] std::size_t host_execution_budget(std::size_t offered, std::size_t required_runtime,
                                                std::size_t pending_table);

} // namespace ninfer::models::qwen4::ple
