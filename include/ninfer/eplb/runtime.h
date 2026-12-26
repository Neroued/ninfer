#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/eplb/planner.h"
#include "ninfer/eplb/transfer_channel.h"
#include "ninfer/eplb/types.h"
#include "ninfer/ops/moe/types.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer {
struct DeviceContext;
class ExecutionView;
} // namespace ninfer

namespace ninfer::eplb {

// Per-layer registration bundle produced by ParallelWeightLoader::bind_expert_bank_for_eplb().
struct EplbLayerRegistration {
    std::uint32_t layer_id = 0;
    MoeLayerSignature signature{};
    ExpertSlotPayload slot_payload{};
    ExpertBankDeviceView bank_view{};
    // Mutable Device U32[E] buffer referenced by bank_view.*.expert_indices.
    MemorySpan logical_to_physical_dev{};
    // Optional MoE activation spec & policies needed by cold self-calibration.
    ops::MoeFfnSpec ffn_spec{};
    ops::ExpertActivationCalibration calibration{};
    // Initial host logical -> physical mapping [E] (kInvalidSlot if absent on this rank).
    std::vector<std::uint32_t> initial_logical_to_physical;
    // Optional routing group hint for Phase 2 hierarchical packing (0 = ungrouped).
    std::uint32_t routing_group_count = 0;
};

struct EplbRuntimeConfig {
    EplbConfig config{};
    ServingRole serving_role       = ServingRole::Unified;
    std::uint32_t ep_rank          = 0;
    std::uint32_t ep_size          = 1;
    std::uint32_t etp_size         = 1;
    std::uint32_t ep_group_id      = 0;
    std::int32_t device_id         = 0;
    std::string moe_backend_name   = "auto";
    std::string gpu_sku_fingerprint;
    std::string kernel_build_fingerprint;
    bool has_cross_node_peers      = false;
    std::uint32_t max_routed_tokens_per_call = 0; // Zero means full step.
    TransferChannelConfig::EndpointExchangeFn endpoint_exchange; // Optional host rendezvous for silent startup calibration.
};

// Calibration backend hook (production GPU 3-probe cold calibrator or mock in pure-CPU unit tests).
class LayerCurveCalibrator {
public:
    virtual ~LayerCurveCalibrator() = default;

    [[nodiscard]] virtual CalibratedCurve
    calibrate(const EplbLayerRegistration& sample_layer, std::uint32_t ep_size) = 0;
};

// Production GPU 3-probe cold calibrator invoking real ops::routed_moe with 2.5-3x LLC flush.
[[nodiscard]] std::unique_ptr<LayerCurveCalibrator>
make_gpu_layer_curve_calibrator(DeviceContext& device_ctx);

// L2 Unified Cross-Model MoE EPLB Runtime (one instance per EP group on each rank).
// Owns:
//   - Constant device buffers for ReplicaGated / VarlenA2A routing views & effective routed tokens
//   - Per-regime per-layer hit histograms + valid_token_count + 4-token co-activation samples
//   - Startup signature deduplication + 3-probe calibration + SHA-256 disk cache
//   - Fast/slow dual-ring drift detector + bounded incremental planner (ep_rank == 0)
//   - Lockstep directive execution (launch / commit / abort) & ACK reporting
class EplbRuntime {
public:
    EplbRuntime(EplbRuntimeConfig config, comm::CollectiveGroup* ep_group,
                std::unique_ptr<ExpertTransferChannel> transfer_channel,
                std::unique_ptr<LayerCurveCalibrator> calibrator = nullptr,
                DeviceContext* device_ctx = nullptr);
    ~EplbRuntime();

    EplbRuntime(const EplbRuntime&)            = delete;
    EplbRuntime& operator=(const EplbRuntime&) = delete;

    // Registers a MoE layer during model load; returns its dense runtime layer index.
    [[nodiscard]] std::uint32_t register_layer(EplbLayerRegistration reg);

    // Finalizes device buffers, calibrates (or cache-loads) each unique MoeLayerSignature,
    // and initializes constant device routing tables (no pointer changes after finalize).
    void finalize_and_calibrate(const ExecutionView* init_exec = nullptr);

    // Zero-overhead constant pointer views for forward pass (safe for CUDA Graph capture).
    [[nodiscard]] const MoeLayerEplbView* layer_view(std::uint32_t eplb_layer_id) const noexcept;
    [[nodiscard]] ops::MoeHitCounter hit_counter(std::uint32_t eplb_layer_id) const noexcept;
    [[nodiscard]] const std::uint32_t* global_active_tokens_dev() const noexcept;

    // Step-begin hook (runs BEFORE Graph replay / forward pass):
    //   1. Writes effective routed tokens asynchronously on compute_exec.
    //   2. Applies any lockstep directive for this ep_group (commit ready plan / abort / launch new).
    void on_step_begin(std::uint64_t step_id, std::uint32_t global_active_tokens,
                       std::span<const EplbStepDirective> directives,
                       const ExecutionView* compute_exec = nullptr);

    // Step-end hook (runs AFTER forward pass enqueue):
    //   1. Advances the background transfer channel by one pacing chunk.
    //   2. Polls transfer readiness and collects co-activation samples + window hits.
    //   3. On window boundary, runs ep_group AllReduce(SUM) on the observation banks and
    //      (on ep_rank == 0) runs fast/slow drift check + bounded incremental planner.
    //   Returns EplbAckState to piggyback onto StepOutcome.
    // A host driving multiple ranks can defer window readback to avoid blocking delivery
    // of a peer's outstanding Phase 2 decision. When *window_pending is true, call
    // finish_window after the stream retires and before the next on_step_begin.
    [[nodiscard]] EplbAckState on_step_end(std::uint64_t step_id,
                                           const ExecutionView* compute_exec = nullptr,
                                           bool* window_pending = nullptr);
    void finish_window(EplbAckState& ack);

    // Clears hit histograms, valid token counts, and co-activation buffers after startup warmup
    // so synthetic warmup traffic never pollutes production placement.
    void reset_observations_after_warmup(const ExecutionView* exec = nullptr);

    // Retires outbound transfer reads and closes peer imports before shutdown frees exported arenas.
    void quiesce_transfers() noexcept;

    // Pure-CPU test helper: injects host-observed hits and tokens directly without GPU readback.
    void inject_observed_step_for_test(std::span<const std::vector<std::uint32_t>> layer_hits,
                                       std::span<const std::uint32_t> layer_valid_tokens,
                                       std::uint32_t global_active_tokens,
                                       std::span<const std::vector<std::int32_t>> coact_samples = {});

    [[nodiscard]] std::uint32_t layer_count() const noexcept;
    [[nodiscard]] std::uint32_t ep_group_id() const noexcept;
    [[nodiscard]] const EplbLayerPlacement& placement(std::uint32_t eplb_layer_id) const;
    [[nodiscard]] const CalibratedCurve& curve(std::uint32_t eplb_layer_id) const;
    [[nodiscard]] EplbRuntimeStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::eplb
