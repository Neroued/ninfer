#pragma once

#include "ninfer/distributed/deployment.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/engine/engine.h"
#include "ninfer/engine/vision_transfer.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/pd_transfer.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/obs/types.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::distributed {

// Control-plane framing opcodes shared between DistributedExecutionDriver and rank-worker loops.
enum class ControlOp : std::uint8_t {
    Envelope        = 0x01,
    DecisionBatch   = 0x02,
    RefitWeights    = 0x03,
    ReleaseSequence = 0x05,
    ArenaTransfer       = 0x06,
    PdPrepareOffer      = 0x07,
    PdAcceptPeer        = 0x08,
    PdConnectPeer       = 0x09,
    PdSubmitTransfer    = 0x0A,
    PdDisconnectPeer    = 0x0B,
    PdDisconnectInbound = 0x0C,
    PdAbortOffer        = 0x0D,
    SetStepTiming       = 0x0E,
    EplbQuiesce         = 0x0F,
    Shutdown            = 0xFF,
};

enum class WorkerAckOp : std::uint8_t {
    StepOutcome    = 0x01,
    DecisionNeeded = 0x02,
    WorkerError    = 0x03,
    Ready          = 0x04,
    TransferDone   = 0x05,
    PdReply        = 0x06,
    PdTransferDone = 0x07,
    InboundDrain   = 0x08,
    EplbQuiesced   = 0x09,
};

struct ExternalNodeProxySpec {
    std::uint32_t node_id = 1;
    std::string host;
    std::uint16_t port = 29501;
    std::vector<std::uint32_t> global_ranks; // Empty -> assigned sequentially across nodes
};

struct WorkerRuntimeSpec {
    model::ModelLoadOptions model_options{};
    std::uint16_t media_port = 0;
    std::string log_level = "info";
};

// Fixed-width little-endian wire codec for authoritative Leader -> Worker spec distribution.
[[nodiscard]] std::vector<std::byte> encode_worker_runtime_spec(const WorkerRuntimeSpec& spec);
[[nodiscard]] WorkerRuntimeSpec decode_worker_runtime_spec(std::span<const std::byte> bytes);

inline constexpr model::GroupId kObsRankInventoryGroupId = 0x4F425352U; // OBSR

// Hardware probes are supplied by the application. The distributed library only
// combines their values with the final post-warmup descriptor.
[[nodiscard]] obs::RankInventory describe_rank(obs::RankInventory hardware,
                                               const model::RankIdentity& rank,
                                               const model::ModelRuntimeDescriptor& desc,
                                               std::string_view comm_backend, double model_load_ms,
                                               const model::ModelWarmupReport& warmup);

class BootstrapClient;

// All ranks rendezvous once. Only rank zero materializes the ordered report.
[[nodiscard]] std::vector<obs::RankInventory>
exchange_rank_inventory(BootstrapClient& client, std::uint32_t world_size,
                        const obs::RankInventory& local, int timeout_ms);

// Local model loader duration excludes bootstrap, the world barrier and warmup.
struct Rank0StartupReport {
    double model_load_ms = 0.0;
    model::ModelWarmupReport warmup{};
    std::vector<obs::RankInventory> ranks{};
};

struct DistributedDriverConfig {
    model::ModelLoadOptions rank0_options{};
    obs::RankInventory rank0_hardware{};
    std::string log_level           = "info";
    std::string bootstrap_bind_host = "0.0.0.0";
    std::string bootstrap_host      = "127.0.0.1";
    std::uint16_t bootstrap_port    = 29500;
    std::uint16_t control_mux_port  = 29501;
    int connect_timeout_ms          = 120000;
    std::string worker_binary; // Path to ninfer-worker (defaults to sibling of /proc/self/exe)
    std::optional<DeploymentConfig> deployment;
    std::vector<ExternalNodeProxySpec> external_node_proxies;
    std::vector<std::uint32_t> local_device_ids; // Optional device IDs for Node 0 ranks
};

using ModelLoaderFn =
    std::function<std::unique_ptr<model::ModelInstance>(const model::ModelLoadOptions&)>;

// Serializes ModelLoadOptions into canonical ninfer-worker CLI flags (retained for compat tools).
[[nodiscard]] std::string resolve_local_bootstrap_host(std::string_view bind_host);
[[nodiscard]] std::vector<std::string>
build_worker_model_args(const model::ModelLoadOptions& options, const std::string& bootstrap_host,
                        std::uint16_t bootstrap_port, int connect_timeout_ms);

// Unified, 100% model-agnostic two-tier L4 distributed ExecutionBackend:
//   - Rank 0 executes in-process
//   - Local Node 0 sibling ranks execute over ShmControlBus (memfd + SPSC + eventfd)
//   - Remote nodes connect via 1 persistent 12B MuxSession per node -> NodeProxy -> local SHM
class DistributedExecutionDriver final : public model::ExecutionBackend, public engine::DistributedArenaPort {
public:
    // Production constructor supporting Mode A (single-node SHM), Mode B (--deployment TOML),
    // and Mode C (--node-proxy external daemons).
    DistributedExecutionDriver(DistributedDriverConfig config, ModelLoaderFn model_loader);

    // Dependency-injected constructor for deterministic pure-CPU / ASan unit tests over any
    // ControlBus (ShmControlBus or HierarchicalControlBus + NodeProxy + Mux).
    DistributedExecutionDriver(model::ExecutionTopology topology,
                               model::ExecutionBackend& local_backend, engine::ControlBus& bus,
                               std::vector<std::uint32_t> worker_ranks);

    ~DistributedExecutionDriver() override;

    DistributedExecutionDriver(const DistributedExecutionDriver&)            = delete;
    DistributedExecutionDriver& operator=(const DistributedExecutionDriver&) = delete;

    void on_execution_thread_start() override;
    void set_step_timing_enabled(bool enabled) override;
    [[nodiscard]] bool step_timing_enabled() const noexcept override;
    void submit_envelope(const model::CollectiveEnvelope& envelope) override;
    [[nodiscard]] std::vector<model::DecisionNeeded> poll_decisions(std::uint64_t now_ns) override;
    void submit_decisions(const model::DecisionBatch& batch) override;
    [[nodiscard]] std::vector<model::StepOutcome> poll_outcomes(std::uint64_t now_ns) override;
    void on_refit_weights(std::uint64_t new_weight_epoch) override;
    void on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) override;
    [[nodiscard]] bool submit_arena_transfer(std::uint64_t transfer_id,
                                             std::span<const context::TransferCopy> copies,
                                             std::uint32_t replica_id = 0) override;
    [[nodiscard]] std::vector<std::uint64_t> poll_arena_transfers() override;
    bool submit_arena_shards(std::uint64_t transfer_id,
                             std::span<const context::TransferCopy> copies,
                             std::span<const std::uint32_t> cp_ends,
                             std::uint32_t replica_id) override;
    std::vector<engine::ArenaTransferResult> poll_arena_transfer_results() override;

    [[nodiscard]] std::optional<model::PdInstanceLayout> pd_instance_layout() const override;
    [[nodiscard]] std::vector<std::byte> pd_transport_caps() const override;
    [[nodiscard]] std::string pd_select_preferred_backend(
        context::StorageTier, std::span<const std::byte>, std::span<const std::string>) const override;
    void pd_abort_pending_offer(std::uint32_t, const model::PdPeerHandle&, context::StorageTier) override;
    [[nodiscard]] std::vector<std::byte>
    pd_prepare_connect_offer(std::uint32_t local_rank, const model::PdPeerHandle& local_peer,
                             const model::PdPeerHandle& remote_peer,
                             context::StorageTier tier, std::string_view backend_filter = {}) override;
    [[nodiscard]] std::vector<std::byte>
    pd_accept_peer(std::uint32_t local_rank, const model::PdPeerHandle& local_peer,
                   const model::PdPeerHandle& remote_peer, context::StorageTier tier,
                   std::span<const std::byte> client_offer) override;
    std::string pd_connect_peer(std::uint32_t local_rank, const model::PdPeerHandle& local_peer,
                                const model::PdPeerHandle& remote_peer, context::StorageTier tier,
                                std::span<const std::byte> server_answer) override;
    void pd_prepare_connect_offers(std::span<model::PdHandshake>) override;
    void pd_accept_peers(std::span<model::PdHandshake>) override;
    void pd_connect_peers(std::span<model::PdHandshake>) override;
    [[nodiscard]] bool pd_is_peer_connected(std::uint32_t local_rank,
                                            const model::PdPeerHandle& remote_peer,
                                            context::StorageTier tier) const override;
    [[nodiscard]] bool submit_pd_transfer(std::uint64_t transfer_id,
                                          std::span<const model::PdRankTransferJob> jobs) override;
    [[nodiscard]] std::vector<model::PdTransferResult> poll_pd_transfers() override;
    void pd_disconnect_peer(const model::PdPeerHandle& remote_peer,
                            std::uint32_t deadline_ms) override;
    [[nodiscard]] model::InboundDrainStatus
    pd_disconnect_inbound(std::uint64_t instance_id, std::uint64_t incarnation_epoch) override;

    [[nodiscard]] engine::VisionTransfer* vision_transfer() noexcept;
    [[nodiscard]] const Rank0StartupReport& rank0_startup() const noexcept;
    [[nodiscard]] model::ModelInstance* local_instance() noexcept;
    [[nodiscard]] const model::ModelInstance* local_instance() const noexcept;
    [[nodiscard]] const model::ExecutionTopology& topology() const noexcept;

private:
    void handshake(ControlOp, std::span<model::PdHandshake>);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Model-agnostic worker event loop attached to an inherited ShmControlWorker.
// Emits WorkerAckOp::Ready upon entry, services envelopes/decisions/control ops until Shutdown
// or leader disconnect, and reports exceptions immediately via WorkerAckOp::WorkerError.
int run_rank_worker_loop(engine::ShmControlWorker& shm_worker, model::ExecutionBackend& backend,
                         const std::atomic<bool>& stop_flag,
                         const model::ModelRuntimeDescriptor* descriptor = nullptr);

// Helper used by ninfer-worker to report a startup/initialization error before entering the loop.
void send_worker_startup_error(engine::ShmControlWorker& shm_worker, std::string_view message);

} // namespace ninfer::distributed
