#pragma once

#include "ninfer/engine/background.h"
#include "ninfer/engine/engine.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::engine {

struct EngineRuntimeConfig {
    EngineConfig engine{};
    HostTransferPacerConfig pacer{};
    PdCoordinatorConfig pd{};
    std::chrono::microseconds idle_wait{1000};
    std::chrono::milliseconds pd_maintenance_interval{5};
    // CPU fixtures only. A real host arena requires a TransferSubmitter.
    bool allow_mock_host_transfers = false;
};

// Lock-free / snapshot-published health and telemetry state for /ready and /metrics.
struct EngineRuntimeSnapshot {
    bool running                         = false;
    bool healthy                         = true;
    std::string fatal_error{};
    bool paused                          = false;
    bool drained                         = true;
    ServingRole role                     = ServingRole::Unified;
    std::optional<ServingRole> pending_role{};
    EngineStats engine_stats{};
    KvPressureSummary kv_pressure{};
    std::vector<obs::ContextShardSnapshot> context_shards{};
    double lifetime_max_pressure_ratio      = 0.0;
    double lifetime_max_host_pressure_ratio = 0.0;
    obs::PacerStats pacer_stats{};
    bool step_timing_enabled = false;
    PdStats pd_stats{};
    std::uint64_t export_leases_released = 0;
    std::uint64_t snapshot_ns            = 0;
};

struct ExportedPrefixLease {
    std::uint64_t lease_id    = 0;
    std::uint32_t replica_idx = 0;
    std::vector<context::NodeId> node_ids;
};

using DeltaEventCallback  = std::function<void(std::vector<RequestDeltaEvent>)>;
using PdImportedCallback  = std::function<void(model::RequestId)>;
using PrefixDeltaCallback = std::function<void(std::vector<context::PrefixDelta>, bool overflowed)>;

// Single authoritative thread-safe EngineRuntime:
// - RT thread EXCLUSIVELY owns EngineCore, ContextStore(s), and PdCoordinator metadata (0 races).
// - AsyncBackgroundPlane executes pure-value TransferCopy I/O off the RT thread.
// - Command ingress uses mutex + condition_variable exact wakeup (zero blind sleep on arrival).
// - /ready and /metrics read published EngineRuntimeSnapshot.
class EngineRuntime {
public:
    EngineRuntime(EngineRuntimeConfig config, model::ExecutionBackend& backend,
                  text::GrammarCompiler* grammar_compiler = nullptr,
                  TransferSubmitter* pd_submitter         = nullptr,
                  StepObserver* observer                  = nullptr);
    ~EngineRuntime();

    EngineRuntime(const EngineRuntime&)            = delete;
    EngineRuntime& operator=(const EngineRuntime&) = delete;

    // Must be called before start() (or safely swaps callback under internal lock).
    void set_event_callback(DeltaEventCallback cb);
    void set_pd_imported_callback(PdImportedCallback cb);
    void set_prefix_delta_callback(PrefixDeltaCallback cb);

    void start();
    void stop();

    [[nodiscard]] bool running() const noexcept;

    // Thread-safe command ingress (assigns RequestId immediately if spec.request_id == 0).
    [[nodiscard]] model::RequestId submit(RequestSpec spec);
    void cancel(model::RequestId request_id);
    void request_role_switch(ServingRole new_role);
    // Synchronous while running. Returns after the RT thread publishes the new state.
    void set_step_timing_enabled(bool enabled);
    [[nodiscard]] std::future<void> request_refit(std::uint64_t new_weight_epoch);

    // Thread-safe PD export / import / quarantine commands (executed on RT thread).
    [[nodiscard]] std::future<std::uint64_t>
    issue_export_lease(std::uint32_t replica_idx, context::PeerId decode_peer,
                       std::vector<context::NodeId> node_ids, std::uint64_t ttl_ns = 0);

    // Non-blocking prefix match + export lease issuance across all local replicas.
    void export_prefix_lease_async(std::uint64_t namespace_id, std::vector<TokenId> tokens,
                                   std::vector<context::MultimodalTag> mm_tags,
                                   context::PeerId decode_peer, std::uint64_t ttl_ns,
                                   std::function<void(ExportedPrefixLease)> on_done,
                                   std::uint64_t lora_id = 0);

    void bind_export_lease_peer(std::uint64_t lease_id, context::PeerId decode_peer);
    void release_export_lease(std::uint64_t lease_id, context::RetirementFence fence = {});
    void on_peer_disconnected(context::PeerId peer,
                              std::vector<std::uint64_t> explicit_lease_ids = {});
    void on_peer_quarantine_reclaimed(context::PeerId peer, context::RetirementFence fence = {});

    // Caches remote P's PdInstanceLayout (from Router/Hello) for heterogeneous PdRemapPlan compile.
    void register_remote_pd_layout(context::PeerId peer, model::PdInstanceLayout layout);
    [[nodiscard]] bool has_remote_pd_layout(context::PeerId peer) const;
    [[nodiscard]] std::optional<model::PdInstanceLayout>
    remote_pd_layout(context::PeerId peer) const;

    // Direct transfer-copy PD import used when copy descriptors are already resolved.
    [[nodiscard]] model::RequestId
    start_pd_import(RequestSpec spec, context::PeerId prefill_peer,
                    std::uint64_t remote_export_lease_id,
                    std::vector<context::TransferCopy> copies);

    // Generalized Stage 5 zero-copy heterogeneous PD pull import (Prefix-Delta + 1D/2D Remap).
    [[nodiscard]] model::RequestId
    start_pd_manifest_import(RequestSpec spec, context::PeerId prefill_peer,
                             std::uint64_t remote_export_lease_id,
                             model::PdContextManifest src_manifest);

    // Thread-safe background demotion request (RT begins migration -> BG copies -> RT completes).
    void request_demote_to_host(std::uint32_t replica_idx, context::NodeId node_id,
                                context::MigrationTarget target = context::MigrationTarget::PagedBlock);

    // Zero-contention published snapshot for /ready, /metrics, and telemetry heartbeats.
    [[nodiscard]] EngineRuntimeSnapshot snapshot() const;

    // Immutable metadata accessors (safe from any thread).
    [[nodiscard]] const context::CompiledContextSchema& context_schema() const noexcept;
    [[nodiscard]] std::uint32_t replica_count() const noexcept;

    // Thread-safe synchronous status query (executes on RT thread if running).
    [[nodiscard]] std::optional<RequestStatusView> request_status(model::RequestId id) const;

    [[nodiscard]] AsyncBackgroundPlane& background() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::engine
