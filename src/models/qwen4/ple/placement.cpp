#include "models/qwen4/ple/placement.h"

#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4::ple {

std::size_t host_execution_budget(std::size_t offered, std::size_t required_runtime,
                                  std::size_t pending_table) {
    const auto net = offered >= required_runtime ? offered - required_runtime : 0;
    if (net < kHostReserveBytes || pending_table > net - kHostReserveBytes)
        throw HostRamBudgetError(
            "PLE Host RAM budget is insufficient: " + std::to_string(pending_table) +
            " bytes of pending table backing and the 8 GiB reserve require more than " +
            std::to_string(net) + " bytes available after other allocations");
    return offered - kHostReserveBytes - pending_table;
}

} // namespace ninfer::models::qwen4::ple
