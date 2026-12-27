#pragma once

#include "common/parallel_weights.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/eplb/runtime.h"
#include "ninfer/model/registry.h"

namespace ninfer::models::common {

class EplbModelHost final : public GpuStepLifecycle {
public:
    static bool resolve_enabled(const model::ModelLoadOptions& opt, const model::RankIdentity& rid,
                                bool host_offload_active);

    static std::uint32_t resolve_extra_slots(const model::ModelLoadOptions& opt, bool enabled) {
        return enabled ? opt.eplb.resolved_extra_slots(opt.serving_role) : 0U;
    }

    [[nodiscard]] static eplb::CalibCacheKey
    calibration_key(const DeviceProperties& props, const model::RankIdentity& rank,
                    std::string_view backend, const eplb::MoeLayerSignature& signature);

    // One shared routing view across Decode and Prefill. Use the tightest bounded invocation.
    [[nodiscard]] static std::uint32_t max_routed_tokens_per_call(
        std::span<const std::unique_ptr<comm::MoeBackend>> backends);

    void initialize(const model::ModelLoadOptions& opt, const model::ExecutionTopology& topo,
                    model::RankId rank, DeviceContext& dev_ctx, comm::CollectiveGroup* ep_group,
                    std::string_view backend, std::vector<eplb::EplbLayerRegistration> layers,
                    StartupMemoryPlanner* planner = nullptr,
                    std::uint32_t max_routed_tokens_per_call = 0U);

    [[nodiscard]] bool enabled() const noexcept { return runtime_ != nullptr; }

    [[nodiscard]] eplb::EplbRuntimeStats stats() const noexcept {
        return runtime_ ? runtime_->stats() : eplb::EplbRuntimeStats{};
    }

    [[nodiscard]] const eplb::MoeLayerEplbView* layer_view(std::uint32_t layer) const noexcept {
        return runtime_->layer_view(layer);
    }

    [[nodiscard]] ops::MoeHitCounter hit_counter(std::uint32_t layer) const noexcept {
        return runtime_->hit_counter(layer);
    }

    void on_step_begin(model::StepId id, const model::CollectiveEnvelope& envelope,
                       const ExecutionView& compute) override;
    bool on_step_end(model::StepId id, const ExecutionView& compute,
                     eplb::EplbAckState* ack) override;

    void finish_readback(eplb::EplbAckState& ack) override { runtime_->finish_window(ack); }
    void quiesce_transfers() noexcept override {
        if (runtime_) runtime_->quiesce_transfers();
    }

    void begin_warmup() noexcept { warming_up_ = true; }

    void reset_after_warmup(const ExecutionView& compute);

private:
    std::unique_ptr<eplb::EplbRuntime> runtime_;
    bool warming_up_ = false;
};

// Borrowed only during load. Dense layers never enter the registration list. The optional
// MTP layer uses the same binding when its expert bank is sharded over this EP group.
struct EplbLoadPlan {
    EplbModelHost& host;
    std::uint32_t extra_slots;
    std::uint32_t top_k;
    ops::MoeActivationSpec activation{};
    std::vector<eplb::EplbLayerRegistration> layers{};
};

struct EplbLayerBinding {
    const EplbModelHost* host = nullptr;
    std::uint32_t layer_id    = 0;

    ExpertBankDeviceView bind(EplbLoadPlan* plan, ParallelWeightLoader& loader,
                              std::string_view gate_up, std::string_view down,
                              ops::ActivationPolicy gate_up_policy,
                              ops::ActivationPolicy down_policy,
                              const ops::ExpertActivationCalibration& calibration,
                              std::optional<std::uint32_t> top_k_override = std::nullopt);

    void apply(comm::MoeDispatchInput& input) const noexcept {
        if (!host) return;
        input.eplb_view                = host->layer_view(layer_id);
        input.exec_options.hit_counter = host->hit_counter(layer_id);
    }
};

} // namespace ninfer::models::common
