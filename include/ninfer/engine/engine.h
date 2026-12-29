#pragma once

#include "ninfer/context/store.h"
#include "ninfer/engine/config.h"
#include "ninfer/engine/flight.h"
#include "ninfer/engine/scheduler.h"
#include "ninfer/model/contract.h"
#include "ninfer/text/grammar.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::engine {

// A distributed arena transfer owns one ordered copy range per CP shard. The driver
// reports failures separately from the success-only ExecutionBackend ID stream.
struct ArenaTransferResult {
    std::uint64_t transfer_id;
    bool ok;
    bool remote_retired;
    std::string error;
};

class DistributedArenaPort {
public:
    virtual ~DistributedArenaPort() = default;
    virtual bool submit_arena_shards(std::uint64_t transfer_id,
                                     std::span<const context::TransferCopy> copies,
                                     std::span<const std::uint32_t> cp_ends,
                                     std::uint32_t replica_id) = 0;
    virtual std::vector<ArenaTransferResult> poll_arena_transfer_results() = 0;
};

using ShardMigration = std::pair<std::uint32_t, context::MigrationId>;

struct PendingHostTransfer {
    std::uint64_t transfer_id = 0;
    bool is_promote = false;
    std::uint32_t replica_idx = 0;
    std::vector<ShardMigration> migration_ids{};
    std::vector<context::TransferCopy> copies{};
    // Exclusive end of each shard's range in copies, in kv_cp.rank order.
    std::vector<std::uint32_t> cp_ends{};
    std::size_t total_bytes = 0;
    bool drop_device_on_complete = false;
};

// Deterministic, zero-lock L4 real-time engine core for one coupled ExecutionDomain.
// Owns one ContextStore per CP shard per replica, request registry, scheduler, domain planner,
// FlightWindow, and StallWatchdog. Driven via tick(now_ns) from either tests or EngineRuntime.
class EngineCore {
public:
    EngineCore(EngineConfig config, model::ExecutionBackend& backend,
               text::GrammarCompiler* grammar_compiler = nullptr, StepObserver* observer = nullptr,
               TaskPool* grammar_pool = nullptr);
    ~EngineCore();

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;
    EngineCore(EngineCore&&) noexcept;
    EngineCore& operator=(EngineCore&&) noexcept;

    // Runtime binds its dedicated worker pool and idle-loop notification before starting.
    void bind_media_pool(TaskPool& pool, std::function<void()> wake);
    void bind_grammar_wakeup(std::function<void()> wake);
    void cancel_media_jobs();

    // Request lifecycle.
    struct AdoptedPdSequence {
        std::uint32_t local_replica_idx      = 0;
        context::SequenceId seq_id           = context::kInvalidId;
        SmallVector<context::SequenceId, 4> cp_seq_ids{};
        context::TableRow table_row          = context::kInvalidIndex;
        std::uint32_t published_blocks       = 0;
        std::uint32_t cached_prompt_tokens   = 0;
        context::PrefixKey last_prefix_key{};
        model::PdHandoffMode pd_handoff_mode = model::PdHandoffMode::FullState;
        BridgeSlot bridge{};
        std::uint32_t bridge_tokens           = 0;
        std::uint32_t encoder_swa_valid_floor = 0;
        model::TailImageMask tail_image_mask{};
        bool decoder_truncated               = false;
        bool has_draft_context               = false;
        context::ContextStepPatch admit_patch{};
        std::vector<context::ContextStepPatch> cp_admit_patches{};
    };

    [[nodiscard]] model::RequestId submit(RequestSpec spec);

    struct ImportLoad {
        std::uint32_t active_pulls = 0;
        std::size_t bytes          = 0;
    };

    [[nodiscard]] std::optional<std::uint32_t>
    choose_decode_import_replica(std::span<const context::PrefixKey> keys,
                                 std::span<const std::uint32_t> required_tracks,
                                 std::span<const ImportLoad> loads) const;
    [[nodiscard]] BridgeSlot acquire_bridge(std::uint32_t replica);
    void release_bridge(std::uint32_t replica, BridgeSlot slot);
    // Adopts the imported sequence without re-matching or reinitializing its state.
    [[nodiscard]] model::RequestId adopt_imported_sequence(RequestSpec spec,
                                                           AdoptedPdSequence adopted,
                                                           std::uint64_t now_ns = 0);
    // Primary handles for the longest device-resident path available on every CP owner.
    [[nodiscard]] context::PrefixMatch match_export_prefix(
        std::uint32_t replica_idx, std::span<const context::PrefixKey> keys) const;
    // Import allocation never owns live-page relocations. Retry only after the
    // selected maintenance flight (or preceding compute) has retired.
    [[nodiscard]] context::RetirementFence replica_retirement_fence(std::uint32_t replica_idx) const;
    [[nodiscard]] bool compact_for_pd_import(std::uint32_t replica_idx, std::uint32_t cp_rank,
                                              context::PdImportShortfall need, std::uint64_t now_ns);
    bool cancel(model::RequestId request_id, std::uint64_t now_ns = 0);
    [[nodiscard]] std::vector<RequestDeltaEvent> poll_events();

    // Deterministic Host Tier transfer interface (driven asynchronously by EngineRuntime /
    // AsyncBackgroundPlane in production, or directly in pure-CPU unit tests).
    [[nodiscard]] std::vector<PendingHostTransfer> poll_pending_host_transfers();
    void on_host_transfer_completed(std::uint64_t transfer_id, bool ok,
                                    std::uint64_t elapsed_ns = 0);
    [[nodiscard]] std::optional<RequestStatusView> request_status(model::RequestId id) const;

    // Deterministic single-step real-time advance. Returns true if progress was made.
    bool tick(std::uint64_t now_ns);

    // Hot-switchable serving role (drains in-flight & incompatible active work before flipping).
    void request_role_switch(ServingRole new_role);
    [[nodiscard]] ServingRole serving_role() const noexcept;
    [[nodiscard]] std::optional<ServingRole> pending_role_switch() const noexcept;

    // Control hooks for weight refit / RL update: pause_drain() -> refit_weights() -> resume().
    void pause_drain();
    [[nodiscard]] bool is_drained() const noexcept;
    void refit_weights(std::uint64_t new_weight_epoch);
    void resume();

    // Inspection & telemetry.
    [[nodiscard]] bool healthy() const noexcept;
    [[nodiscard]] std::string fatal_error() const;
    [[nodiscard]] EngineStats stats() const noexcept;
    // Optional output lets the runtime reuse storage and sample each store just once.
    [[nodiscard]] KvPressureSummary
    kv_pressure(std::vector<obs::ContextShardSnapshot>* shards = nullptr) const;
    [[nodiscard]] std::vector<obs::ContextShardSnapshot> context_shards() const;
    void set_step_timing_enabled(bool enabled);
    [[nodiscard]] bool step_timing_enabled() const noexcept;
    [[nodiscard]] FlightMode flight_mode() const noexcept;
    [[nodiscard]] bool has_in_flight() const noexcept;
    [[nodiscard]] std::uint32_t replica_count() const noexcept;
    [[nodiscard]] std::uint32_t cp_size() const noexcept;
    [[nodiscard]] const context::ContextStore&
    context_store(std::uint32_t local_replica_idx, std::uint32_t cp_rank = 0) const;
    [[nodiscard]] context::ContextStore&
    context_store(std::uint32_t local_replica_idx, std::uint32_t cp_rank = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::engine
