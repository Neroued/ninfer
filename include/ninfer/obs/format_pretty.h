#pragma once

#include "ninfer/obs/types.h"

namespace ninfer::obs {

[[nodiscard]] std::string format_boot_summary_pretty(const InstanceInfo& info);
[[nodiscard]] std::string format_heartbeat_pretty(const HeartbeatSnapshot& heartbeat);
[[nodiscard]] std::string format_request_log_pretty(const RequestRecord& record);
[[nodiscard]] std::string format_shutdown_summary_pretty(const ShutdownSummary& summary);

} // namespace ninfer::obs
