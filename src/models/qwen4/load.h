#pragma once

#include "models/qwen4/model.h"
#include "models/qwen4/parallel/weights.h"

namespace ninfer::models::qwen4 {

// One local materialization. The Reader remains alive until materialize_model returns;
// the definition and all resulting storage survive independently of it.
class ResolvedLoadPlan {
public:
    ResolvedLoadPlan(ResolvedLoadPlan&&) noexcept            = default;
    ResolvedLoadPlan& operator=(ResolvedLoadPlan&&) noexcept = default;
    ResolvedLoadPlan(const ResolvedLoadPlan&)                = delete;
    ResolvedLoadPlan& operator=(const ResolvedLoadPlan&)     = delete;

    [[nodiscard]] const ModelDefinition& definition() const { return *definition_; }

    [[nodiscard]] const RankPlan& rank_plan() const { return rank_; }

    [[nodiscard]] std::span<const BoundWeight> weight_data() const {
        return descriptions_.empty() ? definition_->weight_data() : descriptions_;
    }

    [[nodiscard]] std::span<const moe::ExpertDescription> expert_data() const {
        return selection_ ? std::span<const moe::ExpertDescription>(
                                selection_->weights.expert_descriptions)
                          : std::span<const moe::ExpertDescription>{};
    }

    [[nodiscard]] const artifact::MaterializationPlan& materialization() const {
        return materialization_;
    }

    [[nodiscard]] std::size_t device_capacity_bytes() const noexcept {
        return materialization_.device_capacity_bytes +
               (ple_materialization_ ? ple_materialization_->device_capacity_bytes : 0);
    }

    [[nodiscard]] std::size_t host_capacity_bytes() const noexcept {
        return materialization_.host_capacity_bytes +
               (ple_materialization_ ? ple_materialization_->host_capacity_bytes : 0);
    }

    [[nodiscard]] const ple::disk::Table& disk_ple_table();

private:
    friend ResolvedLoadPlan resolve_load(const artifact::Reader&,
                                         std::shared_ptr<const ModelDefinition>, Device,
                                         std::optional<Device>, std::optional<ple::Placement>,
                                         std::shared_ptr<const ple::disk::Table>,
                                         const artifact::Reader*);
    friend ResolvedLoadPlan resolve_rank_load(const artifact::Reader&,
                                              std::shared_ptr<const ModelDefinition>, RankPlan,
                                              Device, const artifact::Reader*);
    friend std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*);
    ResolvedLoadPlan(const artifact::Reader&, const artifact::Reader&,
                     std::shared_ptr<const ModelDefinition>, artifact::MaterializationPlan,
                     std::optional<artifact::MaterializationPlan>, std::vector<Device>,
                     std::vector<Device>, std::shared_ptr<const ple::disk::Table>);
    const artifact::Reader* reader_;
    const artifact::Reader* ple_reader_;
    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializationPlan materialization_;
    std::optional<artifact::MaterializationPlan> ple_materialization_;
    std::vector<Device> devices_, bank_devices_;
    std::shared_ptr<const ple::disk::Table> disk_ple_;
    RankPlan rank_;
    std::vector<std::size_t> device_ple_requests_;
    std::optional<WeightSelection> selection_;
    std::vector<WeightParent> parents_;
    std::vector<BoundWeight> descriptions_;
};

[[nodiscard]] ResolvedLoadPlan
resolve_load(const artifact::Reader&, std::shared_ptr<const ModelDefinition>, Device,
             std::optional<Device> main_experts            = {},
             std::optional<ple::Placement> placement       = ple::Placement::Disk,
             std::shared_ptr<const ple::disk::Table> table = {},
             const artifact::Reader* ple_reader            = nullptr);
[[nodiscard]] std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                            const StartupObserver* = nullptr);
[[nodiscard]] ResolvedLoadPlan resolve_rank_load(const artifact::Reader&,
                                                 std::shared_ptr<const ModelDefinition>, RankPlan,
                                                 Device, const artifact::Reader* ple_reader = nullptr);

} // namespace ninfer::models::qwen4
