#pragma once

#include "distributed/bootstrap.h"
#include "runtime/engine/context_capacity.h"
#include <functional>

namespace ninfer::runtime {

struct PreparationMemory {
    std::size_t weight_bytes, host_weight_bytes, host_reservation_bytes;
};

struct RankPreparationRequest {
    std::uint64_t plan                = 0;
    std::size_t memory_headroom_bytes = 0;
    // Borrows the received message for the duration of native model preparation.
    std::span<const std::byte> model_payload;
};

struct RankPreparationReport {
    RankCapacityOffer capacity;
    std::uint64_t weight_bytes = 0, host_weight_bytes = 0, staging_bytes = 0;
    std::uint64_t read_bytes = 0, upload_bytes = 0;
    std::uint64_t free_after_weights_bytes = 0;
    double load_seconds                    = 0;
    std::uint64_t device_objects = 0, host_objects = 0;
    bool preparation_required = false;
    bool control_owner        = false;
    std::string hardware_class, cuda_sync_mode;
};

struct GroupPreparation {
    std::vector<ContextCapacityResolution> capacities;
    std::uint32_t attempt = 0;
    std::vector<RankPreparationReport> reports;
    std::vector<distributed::wire::Payload> layouts;
};

enum class PreparationAction : std::uint8_t {
    Allocate = 1,
    Release,
    Activate,
    CheckMemory,
    PrepareCommunication,
    PrepareProbe,
    Calibrate,
    PrepareRebuildProbe,
    CalibrateRebuild,
    PrepareExecution,
    // Releases Phase-2 execution/graph resources and applies an updated per-rank Phase-2 config
    // payload WITHOUT restarting workers, tearing down communicators, or reloading weights.
    Reconfigure
};

// State persisted across Phase-2 attempts and zero-restart Reconfigure passes after Phase-1
// (immutable weight materialization + CommunicationContext initialization) completes once.
struct Phase1Preparation {
    std::uint32_t attempt = 0;
    std::vector<RankPreparationReport> reports;
    bool calibrated = false;
};

struct ControlPreparation {
    std::function<void(std::span<const distributed::wire::Payload>)> prepare;
    std::function<void()> release;
};

void encode_preparation_request(distributed::wire::Encoder&, const RankPreparationRequest&);
[[nodiscard]] RankPreparationRequest decode_preparation_request(distributed::wire::Decoder&);
void encode_preparation_report(distributed::wire::Encoder&, const RankPreparationReport&);
[[nodiscard]] RankPreparationReport decode_preparation_report(distributed::wire::Decoder&);

// Phase 1 (once per worker lifetime): loads immutable weights and prepares persistent
// CommunicationContext, sampling physical memory at the unified post-weights/post-comm point.
[[nodiscard]] Phase1Preparation
prepare_group_phase1(distributed::ExecutionGroup&,
                     std::span<const distributed::wire::Bytes> rank_payloads,
                     std::size_t memory_headroom_bytes, std::chrono::milliseconds timeout);

// Releases Phase-2 runtime allocations/graphs in-place (preserving weights and communicators).
// When `reconfigure_payloads` is non-empty, applies Phase-2 reconfiguration payloads on each rank
// before taking the fresh unified memory snapshot.
void release_group_phase2(distributed::ExecutionGroup&, Phase1Preparation&,
                          std::chrono::milliseconds timeout,
                          std::span<const distributed::wire::Bytes> reconfigure_payloads = {});

// Phase 2 (zero-restart repeatable): calibrates graphs if needed, resolves context capacities
// across all ranks (including optional Host KV and headless coordinator RAM), allocates runtime
// backing, prepares execution graphs, and checks the unified startup memory budget.
[[nodiscard]] GroupPreparation
prepare_group_phase2(distributed::ExecutionGroup&, Phase1Preparation&, ContextCapacityPolicy,
                     std::chrono::milliseconds timeout, ControlPreparation = {},
                     std::optional<std::size_t> coordinator_host_available_bytes = {});

// Convenience one-shot wrapper executing Phase 1 followed by Phase 2.
[[nodiscard]] GroupPreparation
prepare_execution_group(distributed::ExecutionGroup&,
                        std::span<const distributed::wire::Bytes> rank_payloads,
                        ContextCapacityPolicy, std::size_t memory_headroom_bytes,
                        std::chrono::milliseconds timeout, ControlPreparation = {});
void activate_execution_group(distributed::ExecutionGroup&, const GroupPreparation&,
                              std::chrono::milliseconds timeout);

} // namespace ninfer::runtime
