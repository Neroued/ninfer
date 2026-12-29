#pragma once

#include "ninfer/obs/types.h"

namespace ninfer::json {
class Writer;
}

namespace ninfer::obs {

[[nodiscard]] std::string encode_instance_info_json(const InstanceInfo& info);
[[nodiscard]] std::string encode_router_info_json(const RouterInfo& info);
[[nodiscard]] std::string encode_serve_snapshot_json(const ServeSnapshot& snapshot,
                                                     bool compact = false);
[[nodiscard]] std::string encode_router_snapshot_json(const RouterSnapshot& snapshot,
                                                      bool compact = false);
[[nodiscard]] std::string encode_requests_ledger_json(const RequestLedgerQueryResult& result);
[[nodiscard]] std::string encode_events_recent_json(std::span<const ObsEvent> events,
                                                    std::uint64_t latest_seq,
                                                    std::string_view service = "serve");
[[nodiscard]] std::string encode_event_sse(const ObsEvent& event);
[[nodiscard]] std::string encode_shutdown_summary_json(const ShutdownSummary& summary);
void write_request_record_json(json::Writer&, const RequestRecord&);
void write_step_metrics_json(json::Writer&, const StepMetricsSnapshot&, bool compact = false);
void write_step_timing_summary_json(json::Writer&, const StepTimingSummary&);

} // namespace ninfer::obs
