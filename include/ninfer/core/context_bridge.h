#pragma once

#include "ninfer/context/types.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/pd_transfer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer {

// Device-visible descriptor for one batched PageOffset256 page-table update.
struct DevicePageScatterEntry {
    std::uint32_t* page_table_base = nullptr;
    std::uint32_t flat_index       = 0;
    std::uint32_t raw_offset       = context::PageOffset256::kInvalidRaw;
};

// Resolved GPU device pointers for one sequence's StateImage read/write pair.
struct ResolvedStateBinding {
    context::SequenceId seq_id   = context::kInvalidId;
    context::TableRow table_row  = context::kInvalidIndex;
    const std::byte* src_ptr     = nullptr;
    std::byte* dst_ptr           = nullptr;
    std::size_t state_bytes      = 0;
    bool zero_init_src           = false;
};

struct ContextPatchStats {
    std::uint64_t patches_applied    = 0;
    std::uint64_t relocate_ops       = 0;
    std::uint64_t promote_ops        = 0;
    std::uint64_t device_page_writes = 0;
    std::uint64_t host_page_writes   = 0;
    std::uint64_t clear_state_ops    = 0;
    std::uint64_t copy_state_ops     = 0;
};

// Initializes all DeviceResident page tables in FixedAuxPool to PageOffset256::kInvalidRaw
// (0xFFFFFFFFu) via a GPU fill kernel (no cudaMemsetAsync) and all HostDirect page tables to
// kInvalidByteOffset.
void initialize_fixed_aux_page_tables(FixedAuxPool& aux_pool, ExecutionView stream);

// Launches a graph-safe GPU zero kernel (never cudaMemsetAsync, avoiding Blackwell switchable
// memset faults).
void zero_device_bytes_kernel_async(MemorySpan destination, ExecutionView stream);

// Only oversized patches wait for a full scatter batch's host DMA to finish.
// Maintains independent per-flight_slot pinned & device scatter staging buffers so Overlap=1
// and P+2 multi-flight steps never trample each other.
class ContextPatchApplier {
public:
    ContextPatchApplier(const DeviceContext& device_ctx, std::uint32_t max_flight_slots = 4,
                        std::size_t scatter_capacity_per_slot = 8192,
                        std::size_t relocate_batch_capacity   = 512);
    ~ContextPatchApplier();

    ContextPatchApplier(const ContextPatchApplier&)            = delete;
    ContextPatchApplier& operator=(const ContextPatchApplier&) = delete;

    // Executes in strict causal order on compute_stream:
    //   1. RecordOp::RelocatePage D2D via CopyBatch
    //   2. device_page_writes batched H2D + scatter_page_table_kernel
    //   3. host_page_writes CPU updates on HostPageTable
    //   4. RecordOp::ClearState (zero kernel) / CopyState (async D2D) + StateBinding resolution
    void apply(const context::ContextStepPatch& patch, std::uint32_t flight_slot,
               ExecutionView compute_stream, const ArenaBacking& device_arena,
               const ArenaBacking* host_arena, FixedAuxPool& aux_pool,
               std::size_t state_image_bytes,
               std::vector<ResolvedStateBinding>& out_state_bindings);

    [[nodiscard]] std::size_t scatter_capacity() const noexcept {
        return slots_.front().scatter_capacity;
    }
    [[nodiscard]] const ContextPatchStats& stats() const noexcept { return stats_; }

private:
    struct FlightStaging {
        PinnedHostBuffer host_scatter;
        DeviceBuffer device_scatter;
        CopyBatch relocate_batch;
        CompletionEvent scatter_flush_event;
        const std::size_t scatter_capacity;

        FlightStaging(const DeviceContext& ctx, std::size_t scatter_cap, std::size_t relocate_cap);
    };

    std::int32_t device_id_ = 0;
    std::vector<FlightStaging> slots_;
    struct ScatterIndex;
    std::unique_ptr<ScatterIndex> scatter_index_;
    ContextPatchStats stats_{};
};

// Submission status after starting or continuing a step. Only terminal statuses close the stream work.
enum class StepSubmitStatus : std::uint8_t {
    Completed,           // Full step submitted; GpuExecutionBackend records tokens_event & retire_event.
    TokensRecordedEarly, // Executor already recorded tokens_event; backend records retire_event.
    AwaitingDecision,    // Resume through on_decision_batch().
    InProgress,          // Prefix submitted. Poll a host or I/O continuation without blocking.
};

// Each execute or progress call gets a fresh workspace scope. The command, envelope,
// state bindings and output staging are owned by the flight through retirement.
struct GpuStepContext {
    const model::StepCommand& command;
    std::uint32_t flight_slot = 0;
    ExecutionView compute_stream;
    const ArenaBacking& device_arena;
    const ArenaBacking* host_arena = nullptr;
    FixedAuxPool& aux_pool;
    WorkspaceArena& workspace;
    std::span<const ResolvedStateBinding> state_bindings;
    MemorySpan output_staging;
    // Executor may record tokens_event early once output_staging D2H completes before post-step work.
    CompletionEvent* tokens_event = nullptr;
    // Full collective envelope across coupled replicas.
    const model::CollectiveEnvelope* envelope = nullptr;
    // Flight-owned output for EplbRuntime::on_step_end, delivered once at retirement.
    eplb::EplbAckState* eplb_ack = nullptr;
};

// Context handed to GpuStepExecutor::on_decision_batch for Phase 2 completion (SplitHead / SpecDecision).
struct GpuDecisionContext {
    const model::DecisionBatch& batch;
    const model::StepCommand& command;
    std::uint32_t flight_slot = 0;
    ExecutionView compute_stream;
    const ArenaBacking& device_arena;
    const ArenaBacking* host_arena = nullptr;
    FixedAuxPool& aux_pool;
    WorkspaceArena& workspace;
    MemorySpan output_staging;
    CompletionEvent* tokens_event             = nullptr;
    const model::CollectiveEnvelope* envelope = nullptr;
    // Flight-owned output for EplbRuntime::on_step_end, delivered once at retirement.
    eplb::EplbAckState* eplb_ack = nullptr;
};

// Set once when the executor cannot establish a safe retirement boundary.
// The affected flight must remain unavailable, even during cancellation.
struct GpuStepFailure {
    std::uint32_t flight_slot = 0;
    std::exception_ptr cause;

    explicit operator bool() const noexcept { return cause != nullptr; }
};

// Narrow GPU model execution plugin driven by GpuExecutionBackend.
class GpuStepExecutor {
public:
    virtual ~GpuStepExecutor() = default;

    // Submits step GPU work asynchronously on ctx.compute_stream (zero host sync).
    virtual StepSubmitStatus execute_step(const GpuStepContext& ctx) = 0;

    // Resume an InProgress submission on the same compute stream without waiting for host work.
    virtual StepSubmitStatus poll_step_progress(const GpuStepContext& /*ctx*/) {
        throw std::logic_error(
            "GpuStepExecutor returned StepSubmitStatus::InProgress without implementing "
            "poll_step_progress()");
    }
    // On teardown or failure, stop further submissions and cancel outstanding host work for this slot.
    virtual void on_cancel_step(std::uint32_t /*flight_slot*/) noexcept {}
    // Order whole-image patches after model work that may outlive token delivery.
    virtual void sync_background_state_work(const ExecutionView& /*compute_stream*/) {}
    // True once all executor-owned readers have released the flight's resources.
    [[nodiscard]] virtual bool is_step_retired(std::uint32_t /*flight_slot*/) const noexcept {
        return true;
    }

    // A failed reader fence is distinct from a reader that is still progressing.
    [[nodiscard]] virtual const GpuStepFailure* unrecoverable_error() const noexcept {
        return failure_ && *failure_ ? failure_ : nullptr;
    }

    // Reads sampled outputs from ctx.output_staging after tokens_event is ready.
    virtual std::vector<model::SequenceStepOutput>
    decode_outputs(const model::StepCommand& command, ConstMemorySpan output_staging) = 0;

    // Optional hooks for two-phase decisions, weight refit, and sequence cleanup.
    [[nodiscard]] virtual std::optional<model::DecisionNeeded>
    poll_decision(const model::StepCommand& /*command*/, std::uint64_t /*now_ns*/) {
        return std::nullopt;
    }
    virtual StepSubmitStatus on_decision_batch(const GpuDecisionContext& /*ctx*/) {
        return StepSubmitStatus::Completed;
    }
    virtual void on_refit_weights(std::uint64_t /*new_weight_epoch*/) {}
    virtual void on_release_sequence(std::uint32_t /*replica_id*/, context::SequenceId /*seq_id*/) {}

protected:
    // Optional status borrowed from a subordinate reader through backend teardown.
    explicit GpuStepExecutor(const GpuStepFailure* failure = nullptr) noexcept
        : failure_(failure) {}

private:
    const GpuStepFailure* failure_;
};

// Step-wide work must bracket the entire submission, including host continuations and
// two-phase decisions. Both hooks run outside executor-owned graph captures.
class GpuStepLifecycle {
public:
    virtual ~GpuStepLifecycle() = default;
    virtual void on_step_begin(model::StepId id, const model::CollectiveEnvelope& envelope,
                               const ExecutionView& compute) = 0;
    // Return true to defer host processing until this flight's retirement event.
    virtual bool on_step_end(model::StepId id, const ExecutionView& compute,
                             eplb::EplbAckState* ack) = 0;
    virtual void finish_readback(eplb::EplbAckState& ack) = 0;
    virtual void quiesce_transfers() noexcept {}
};

struct GpuExecutionBackendConfig {
    std::uint32_t max_flight_slots        = 4;
    std::size_t output_staging_bytes      = std::size_t{64} * 1024;
    std::size_t scatter_capacity_per_slot = 8192;
    std::size_t state_image_bytes         = 0;
    std::uint32_t local_replica_id        = 0;
    std::uint32_t local_cp_rank           = 0;
    bool execute_zero_source              = false;
    bool enable_step_timing               = false;
    GpuStepLifecycle* lifecycle             = nullptr; // Borrowed from the model instance.
    // Distinct DP replicas sharing the local vocabulary group. Empty means local only.
    std::vector<std::uint32_t> vtp_served_replicas{};

    [[nodiscard]] bool is_served_replica(std::uint32_t replica) const noexcept {
        if (vtp_served_replicas.empty()) return replica == local_replica_id;
        for (const auto id : vtp_served_replicas) {
            if (id == replica) return true;
        }
        return false;
    }
};

struct GpuBackendStats {
    std::uint64_t envelopes_submitted  = 0;
    std::uint64_t zero_source_steps    = 0;
    std::uint64_t token_outcomes_sent  = 0;
    std::uint64_t retire_outcomes_sent = 0;
    std::uint64_t refit_calls          = 0;
    std::uint64_t sequences_released   = 0;
};

// Concrete Stage I model::ExecutionBackend managing per-flight GPU async lifecycle:
//   - Non-blocking submit_envelope() applying ContextStepPatch -> GpuStepExecutor -> events
//   - Non-blocking poll_outcomes() emitting two-stage (tokens_ready, then device_retired)
//     StepOutcomes with monotonic completed_epochs.compute_epoch
//   - Two-phase decision hooks, StepMode::Idle/ZeroSource handling, and safe teardown.
class GpuExecutionBackend final : public model::ExecutionBackend {
public:
    GpuExecutionBackend(DeviceContext& device_ctx, const ArenaBacking& device_arena,
                        const ArenaBacking* host_arena, FixedAuxPool& aux_pool,
                        WorkspaceArena& workspace, GpuStepExecutor& executor,
                        GpuExecutionBackendConfig config = {});
    ~GpuExecutionBackend() override;

    GpuExecutionBackend(const GpuExecutionBackend&)            = delete;
    GpuExecutionBackend& operator=(const GpuExecutionBackend&) = delete;

    void on_execution_thread_start() override;
    void set_step_timing_enabled(bool enabled) override;
    [[nodiscard]] bool step_timing_enabled() const noexcept override;
    // Reset retired compute_epoch watermark after warmup steps have fully retired.
    void reset_epoch_watermark();
    void submit_envelope(const model::CollectiveEnvelope& envelope) override;
    [[nodiscard]] std::vector<model::DecisionNeeded> poll_decisions(std::uint64_t now_ns) override;
    void submit_decisions(const model::DecisionBatch& batch) override;
    [[nodiscard]] std::vector<model::StepOutcome> poll_outcomes(std::uint64_t now_ns) override;

    void on_refit_weights(std::uint64_t new_weight_epoch) override;
    void on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) override;
    void quiesce_eplb_transfers() noexcept override {
        if (config_.lifecycle) config_.lifecycle->quiesce_transfers();
    }
    [[nodiscard]] bool submit_arena_transfer(std::uint64_t transfer_id,
                                             std::span<const context::TransferCopy> copies,
                                             std::uint32_t replica_id = 0) override;
    [[nodiscard]] std::vector<std::uint64_t> poll_arena_transfers() override;

    void attach_pd_port(model::PdTransferPort* port, model::ExecutionTopology topology,
                        model::PdEndpointLayout rank_layout);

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

    [[nodiscard]] const ContextPatchStats& patch_stats() const noexcept {
        return patch_applier_.stats();
    }
    [[nodiscard]] const GpuBackendStats& stats() const noexcept { return stats_; }

private:
    struct FlightState {
        CompletionEvent tokens_event;
        CompletionEvent retire_event;
        CompletionEvent timing_start_event;
        CompletionEvent timing_end_event;
        CompletionEvent timing_resume_start_event;
        CompletionEvent timing_resume_end_event;
        PinnedHostBuffer output_staging;
        std::vector<ResolvedStateBinding> resolved_states;
        model::StepCommand command{};
        model::CollectiveEnvelope envelope{};
        eplb::EplbAckState eplb_ack{};
        std::deque<model::DecisionBatch> queued_decisions;
        std::uint64_t submit_seq      = 0;
        std::uint64_t stage_launch_ns = 0;
        bool active                   = false;
        bool is_empty_step            = false;
        bool pending_submit           = false;
        bool in_progress              = false;
        bool awaiting_decision        = false;
        bool pending_readback         = false;
        bool tokens_emitted           = false;
        bool retired_emitted          = false;
        bool decision_emitted         = false;
        bool timing_active            = false;
        bool timing_end_recorded      = false;
        bool timing_resume_recorded   = false;

        FlightState(const DeviceContext& ctx, std::size_t output_bytes);

        [[nodiscard]] bool submission_open() const noexcept {
            return pending_submit || in_progress || awaiting_decision;
        }
    };

    void dispatch_flight(FlightState& flight);
    [[nodiscard]] GpuStepContext step_context(FlightState& flight);
    void handle_submit_status(FlightState& flight, StepSubmitStatus status);
    void apply_decision(FlightState& flight, const model::DecisionBatch& batch);
    void drain_queued_decisions(FlightState& flight);
    void cancel_dispatched_flights() noexcept;

    DeviceContext& device_ctx_;
    const ArenaBacking& device_arena_;
    const ArenaBacking* host_arena_ = nullptr;
    FixedAuxPool& aux_pool_;
    WorkspaceArena& workspace_;
    GpuStepExecutor& executor_;
    GpuExecutionBackendConfig config_;
    std::atomic<bool> step_timing_enabled_{false};
    ContextPatchApplier patch_applier_;
    std::vector<FlightState> flights_;
    std::vector<std::size_t> active_indices_;
    std::string fatal_error_;
    struct PendingArenaTransfer {
        std::uint64_t id = 0;
        CompletionEvent event;
    };

    std::uint64_t next_submit_seq_            = 1;
    std::uint64_t last_retired_compute_epoch_ = 0;
    GpuBackendStats stats_{};

    std::mutex arena_transfer_mu_;
    mutable std::mutex pd_mu_;
    model::PdTransferPort* pd_port_ = nullptr;
    std::optional<model::PdInstanceLayout> pd_single_layout_;
    struct PendingPdTx {
        std::size_t remaining = 0;
        bool all_ok           = true;
        bool all_retired      = true;
        std::size_t bytes     = 0;
        double max_ms         = 0.0;
        std::string backend;
        std::string error;
    };
    std::unordered_map<std::uint64_t, std::uint64_t> pd_ticket_to_tid_;
    std::unordered_map<std::uint64_t, PendingPdTx> pd_pending_txs_;
    std::vector<model::PdTransferResult> pd_immediate_done_;
    CopyBatch arena_copy_batch_;
    std::deque<PendingArenaTransfer> pending_arena_transfers_;
    std::vector<CompletionEvent> free_transfer_events_;
    std::vector<std::uint64_t> completed_arena_transfers_;
    void reclaim_arena_transfers(std::vector<std::uint64_t>& done, bool need_event);
};

} // namespace ninfer
