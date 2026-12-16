#pragma once

#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::common {

struct ProjWeight {
    Weight weight{};
    ops::ActivationPolicy policy = ops::ActivationPolicy::A16Only;
};

struct DenseMlpWeights {
    ProjWeight gate_up; // [2*local_I, H]
    ProjWeight down;    // [H, local_I]
};

// Platform-agnostic L2 parallel weight loader shared across all models (Qwen3.5/Qwen4/GLM/Inkling2).
// Chains: plan_rank_weights -> build_rank_tensor_requests (skipping Omitted) ->
//         plan_materialization -> materialize (+ target WeightStoragePreparer).
// Auto-detects logical parameters sharing a physical artifact object_id (e.g. 1-parent / 2-parent
// packed projections) and constructs logical->physical ExpertBankDeviceViews for EP/EPLB ranks.
class ParallelWeightLoader {
public:
    ParallelWeightLoader() = default;

    void load(const artifact::Reader& reader, const model::ExecutionTopology& topology,
              model::RankId rank_id, std::span<const model::WeightParamSpec> params,
              MemoryKind target_memory, std::int32_t device_id,
              const ExecutionView* upload_exec = nullptr,
              artifact::HostAccess host_access = artifact::HostAccess::CpuOnly,
              const artifact::MaterializeOptions& options = {},
              const artifact::CompositeBindingMap* composite_bindings = nullptr);

    [[nodiscard]] bool owns(std::string_view name) const noexcept;
    [[nodiscard]] const model::RankWeightAssignment& assignment(std::string_view name) const;
    [[nodiscard]] const WeightParent& parent(std::string_view name) const;
    [[nodiscard]] MappedHostView host_transfer_view(std::string_view param_name) const;
    [[nodiscard]] bool has_device(std::string_view name) const noexcept;

    // Binds the full local weight (2D/3D) as ninfer::Weight.
    [[nodiscard]] Weight bind_weight(std::string_view name, float input_scale = 0.0F) const;

    // Binds a contiguous row slice [row_begin, row_begin + rows) of a local 2D weight
    // (supports fused 1-parent/2-parent projections like qkv, in_proj_all, gate+up, router+shared_score).
    [[nodiscard]] Weight bind_weight_row_slice(std::string_view name, std::uint64_t row_begin,
                                               std::uint64_t rows, float input_scale = 0.0F) const;

    // Binds a dense (BF16/FP32/I32) local weight as a Tensor.
    [[nodiscard]] Tensor bind_tensor(std::string_view name) const;

    // Builds an ExpertBankDeviceView for (gate_up, down) expert banks, automatically uploading
    // logical->physical expert_indices to device when WeightOwnership::Expert shards experts.
    [[nodiscard]] ExpertBankDeviceView bind_expert_bank(std::string_view gate_up_name,
                                                        std::string_view down_name);

    // Returns all parameter names in this plan that share the same underlying artifact object_id.
    [[nodiscard]] std::vector<std::string> physical_group_members(std::string_view name) const;

    [[nodiscard]] const artifact::MaterializationStats& stats() const noexcept {
        return materialized_.stats();
    }
    [[nodiscard]] std::size_t aux_device_bytes() const noexcept {
        std::size_t bytes = 0;
        for (const auto& buffer : expert_index_buffers_) { bytes += buffer.size(); }
        return bytes;
    }
    [[nodiscard]] std::size_t omitted_count() const noexcept { return omitted_count_; }
    [[nodiscard]] const artifact::MaterializedArtifact& materialized() const noexcept {
        return materialized_;
    }

private:
    struct ParamEntry {
        std::size_t assignment_index = 0;
        std::optional<artifact::StorageId> storage_id;
        std::vector<std::uint64_t> global_shape;
        std::string physical_object_id;
        MemoryKind memory_kind = MemoryKind::Cpu;
        std::int32_t device_id = -1;
    };

    const ParamEntry& lookup(std::string_view name) const;

    model::RankWeightPlan rank_plan_;
    artifact::MaterializedArtifact materialized_;
    std::size_t omitted_count_ = 0;
    std::unordered_map<std::string, ParamEntry> entries_;
    std::unordered_map<std::string, std::vector<std::string>> physical_groups_;
    std::vector<DeviceBuffer> expert_index_buffers_;
};

} // namespace ninfer::models::common
