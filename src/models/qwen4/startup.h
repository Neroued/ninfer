#pragma once

#include "models/common/startup.h"
#include "models/qwen4/load.h"
#include "models/qwen4/runtime_types.h"
#include "models/qwen4/program/graph_preparation.h"
#include "models/registry.h"

namespace ninfer::models::qwen4 {

struct ExecutionPreparation {
    std::shared_ptr<const moe::Plan> experts;
    std::optional<ple::Placement> ple_placement;
};

class Startup {
public:
    using Types         = RuntimeTypes;
    using ExecutionPlan = models::ExecutionPlan<qwen4::ExecutionPlan, ExecutionPreparation>;
    using Calibration   = GraphCalibration;

    Startup(const artifact::Reader& definition_source, const artifact::Reader& rank_source,
            const EngineOptions&, Device);

    [[nodiscard]] Architecture architecture() const noexcept { return Architecture::Qwen4; }

    [[nodiscard]] std::optional<ExecutionPlan>
    plan(DeviceContext&, const EngineOptions&, WeightPlacement, std::size_t available,
         std::size_t available_host_bytes,
         const ExecutionPreparation* materialized = nullptr) const;
    [[nodiscard]] std::unique_ptr<ModelShard> materialize(DeviceContext&, const ExecutionPlan&,
                                                          const StartupObserver&);
    void describe_load(LoadSummary&, const ModelShard&) const;
    void check_host_weight_budget(const EngineOptions&, std::size_t weight_bytes,
                                  std::size_t available) const;
    [[nodiscard]] qwen::Frontend frontend(const EngineOptions&) const;
    [[nodiscard]] GraphPreparationPlan graph_plan(const EngineOptions&,
                                                  const ExecutionPreparation&) const;
    [[nodiscard]] Calibration calibrate(const execution::Parameters&, DeviceContext&,
                                        const EngineOptions&, const ExecutionPreparation&) const;

    [[nodiscard]] std::span<const WeightCandidate> placements() const { return placements_; }

    [[nodiscard]] std::string prefill_signature(const ExecutionPreparation&,
                                                std::uint32_t chunk) const;

    [[nodiscard]] const std::shared_ptr<const ModelDefinition>& definition() const {
        return definition_;
    }

    std::shared_ptr<const execution::ModelProfile> profile;
private:
    [[nodiscard]] const artifact::Reader& ple_reader() const noexcept {
        return ple_override_reader_ ? *ple_override_reader_ : reader_;
    }

    std::shared_ptr<const BatchExecutionPlan> batches_;
    std::vector<WeightCandidate> placements_;
    std::shared_ptr<const moe::Plan> offload_;
    const artifact::Reader& reader_;
    std::optional<artifact::Reader> ple_override_reader_;
    std::shared_ptr<const ModelDefinition> definition_;
    std::shared_ptr<const execution::ModelProfile> disk_profile_, host_profile_, device_profile_;
    mutable std::shared_ptr<const ple::disk::Table> disk_table_;
    mutable std::string ple_fallback_reason_;
    std::size_t host_table_bytes_ = 0, device_table_bytes_ = 0;
};

class ParallelStartup;
void describe_load(LoadSummary&, const ParallelStartup&);

[[nodiscard]] qwen::Frontend create_frontend(const ModelDefinition&, const EngineOptions&);

[[nodiscard]] std::unique_ptr<RankProgram>
create_rank_program(const execution::Parameters&, ExecutionPlan&&, DeviceContext&,
                    const StartupObserver&, GraphPreparationMode = GraphPreparationMode::Complete);
[[nodiscard]] std::string
prefill_signature(const ModelDefinition&, const moe::Plan*, std::uint32_t chunk,
                  std::optional<ple::Placement> ple_placement = {});

} // namespace ninfer::models::qwen4
