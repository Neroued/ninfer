#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/eplb/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer {
struct DeviceContext;
class ExecutionView;
} // namespace ninfer

namespace ninfer::eplb {

enum class TransferJobStatus : std::uint8_t {
    Idle       = 0,
    InProgress = 1,
    Ready      = 2,
    Failed     = 3,
};

struct TransferChannelConfig {
    std::uint32_t ep_rank            = 0;
    std::uint32_t ep_size            = 1;
    std::int32_t device_id           = 0;
    std::size_t max_slot_bytes       = 0;
    std::size_t step_chunk_bytes     = std::size_t{2} << 20; // 2 MiB/step pacing
    std::uint32_t max_rx_slots       = 4;                    // Constant Zone-2 staging RX slots
    bool all_peers_same_node         = true;
    std::vector<Locality> ep_peer_localities;
    std::vector<std::int32_t> ep_peer_device_ids;
    std::vector<std::uint32_t> ep_peer_global_ranks;
    // Rendezvous callback matching ModelLoadOptions::EndpointExchangeFn (required when ep_size > 1).
    using EndpointExchangeFn = std::function<std::vector<std::vector<std::byte>>(
        std::uint32_t, std::uint32_t, std::uint32_t, std::span<const std::byte>, int)>;
    EndpointExchangeFn endpoint_exchange{};
    std::uint32_t transfer_group_id  = 0;
    comm::CollectiveGroup* eplb_sync_group = nullptr; // Optional Transfer-domain group for round barriers
};

namespace detail {
[[nodiscard]] std::uint32_t select_probe_peer(const TransferChannelConfig& config);
}

// Abstract L1 background expert migration data plane.
// Implementations use constant Zone-2 staging + TransferBackend (direct_ipc / rdma_gdr /
// rdma_staged / tcp) + 2 MiB/step chunk pacing. Pure-CPU tests may inject a mock implementation.
class ExpertTransferChannel {
public:
    virtual ~ExpertTransferChannel() = default;

    // Registers one MoE layer's mutable physical slot planes (immutable after startup).
    virtual void register_layer(std::uint32_t layer_id, const ExpertSlotPayload& payload) = 0;

    // Submits one single-layer migration plan. Only one plan may be in-flight at a time.
    // Returns false if a job is already active or the plan cannot be launched.
    [[nodiscard]] virtual bool submit_plan(const EplbMigrationPlan& plan) = 0;

    // Advances transfer pacing by one step budget (step_chunk_bytes) without blocking the compute stream.
    virtual void step_budget_advance() = 0;

    // Non-blocking completion poll. Once Ready is returned for plan_id, the caller may record a GPU
    // dependency event or commit on the next lockstep step.
    [[nodiscard]] virtual TransferJobStatus poll_status(std::uint64_t plan_id) = 0;

    // Ensures compute_exec waits for all local GPU unpack kernels of plan_id before committing.
    virtual void wait_unpack_on_compute(std::uint64_t plan_id, const ExecutionView& compute_exec) = 0;

    // Aborts and cleans up any pending/failed plan state.
    virtual void abort_plan(std::uint64_t plan_id) = 0;

    // Stops new submissions, drains outbound DMA reads, and closes remote peer imports while
    // keeping this rank's exported arena alive until EP peers acknowledge their own quiesce.
    virtual void quiesce_imports() noexcept {}

    // Warms up the transport (paging in staging rings / RDMA QPs) and physically measures
    // single-slot migration tax in microseconds (concurrent memory-bus contention + wire floor).
    // Returns <= 0 if no measurement was performed (e.g. ep_size == 1 or CPU mock).
    [[nodiscard]] virtual double
    warmup_and_measure_slot_tax_us(std::size_t slot_bytes,
                                   const ExecutionView* compute_exec = nullptr) {
        (void)slot_bytes;
        (void)compute_exec;
        return 0.0;
    }

    [[nodiscard]] virtual bool has_cross_node_peers() const noexcept = 0;
    [[nodiscard]] virtual std::size_t staging_device_bytes() const noexcept = 0;
    [[nodiscard]] virtual std::string last_error() const = 0;
};

// Factory for the production GPU + TransferBackend ExpertTransferChannel (available when NINFER_HAS_GPU=1).
[[nodiscard]] std::unique_ptr<ExpertTransferChannel>
make_expert_transfer_channel(const TransferChannelConfig& config, DeviceContext& device_ctx);

} // namespace ninfer::eplb
