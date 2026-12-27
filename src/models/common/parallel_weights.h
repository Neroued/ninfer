#pragma once

#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/eplb/types.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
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

// Materialize an empty EP shard as distinct, writable replica slots. There are no
// primary copies, and no two empty banks may share backing even with identical shapes.
inline void reserve_empty_expert_banks(const artifact::Reader& reader,
                                       model::RankWeightPlan& weights,
                                       artifact::RankTensorPlan& plan, std::uint32_t extra_slots,
                                       std::int32_t device_id,
                                       const artifact::CompositeBindingMap* composites = nullptr) {
    if (!extra_slots) return;
    for (auto& a : weights.assignments) {
        if (a.ownership != model::WeightOwnership::Omitted || a.local_shape.size() != 3 ||
            a.local_shape[0] || a.usage != WeightUsage::ExpertBank)
            continue;
        const auto& binding = composites && composites->contains(a.name)
                                  ? composites->at(a.name)
                                  : reader.directory().bindings.at(a.name);
        const auto& g       = reader.geometry(binding.parts.at(0).object);
        if (g.layout == QuantLayout::Csf32)
            throw std::invalid_argument("EPLB requires fixed-stride experts");
        auto shape = a.local_shape;
        shape[0]   = extra_slots;
        artifact::TensorRequest request{};
        request.tensor.geometry                   = weight_geometry(g.format, g.layout, shape);
        request.memory_kind                       = MemoryKind::Device;
        request.device_id                         = device_id;
        request.usage                             = a.usage;
        request.row_slice_alignment               = a.row_slice_alignment;
        request.storage_domain                    = std::uint64_t{a.param_id} + 1;
        plan.assignment_request_index[a.param_id] = plan.requests.size();
        plan.requests.push_back(std::move(request));
        a.ownership = model::WeightOwnership::Expert;
        ++weights.expert_count;
        --weights.omitted_count;
        --plan.omitted_count;
    }
}

struct EplbBoundBank {
    ExpertBankDeviceView bank{};
    eplb::MoeLayerSignature signature{};
    eplb::ExpertSlotPayload slot_payload{};
    MemorySpan logical_to_physical_dev{};
    std::vector<std::uint32_t> initial_logical_to_physical;
};

// Bind whole physical matrices only. Their affine device strides include any target
// panel padding, but never the gap between different planes. No device access required.
[[nodiscard]] inline EplbBoundBank describe_eplb_bank(ExpertBankDeviceView bank,
                                                      std::uint32_t hidden_size,
                                                      std::uint32_t local_inter_size,
                                                      std::uint32_t top_k, MemorySpan gate,
                                                      MemorySpan up, MemorySpan down) {
    EplbBoundBank result;
    result.bank          = bank;
    auto& payload        = result.slot_payload;
    payload.device_id    = bank.device_id;
    payload.slot_count   = bank.gate_up.physical_count;
    auto& sig            = result.signature;
    sig.gate_up_format   = bank.gate_up.format;
    sig.gate_up_layout   = bank.gate_up.layout;
    sig.down_format      = bank.down.format;
    sig.down_layout      = bank.down.layout;
    sig.hidden_size      = hidden_size;
    sig.local_inter_size = local_inter_size;
    sig.global_experts   = bank.count;
    sig.top_k            = top_k;
    sig.split_gate_up    = bank.up.codes != nullptr;
    const auto append    = [&](const ExpertMatrixDeviceView& m, MemorySpan storage) {
        if (m.layout == QuantLayout::Csf32 || m.offsets || !m.codes || !m.physical_count ||
            m.physical_count != payload.slot_count) {
            throw std::invalid_argument("EPLB requires fixed-stride expert matrices");
        }
        if (m.prepared.storage_tag) {
            if (sig.prepared_storage_tag && sig.prepared_storage_tag != m.prepared.storage_tag) {
                throw std::invalid_argument("EPLB bank has incompatible prepared storage tags");
            }
            sig.prepared_storage_tag = m.prepared.storage_tag;
        }
        const auto plane = [&](const std::byte* ptr, std::uint64_t stride) {
            if (!ptr) return;
            const auto offset = reinterpret_cast<std::uintptr_t>(ptr) -
                                reinterpret_cast<std::uintptr_t>(storage.data);
            if (!stride || offset > storage.bytes ||
                stride > (storage.bytes - offset) / payload.slot_count ||
                storage.device_id != bank.device_id || storage.kind != bank.memory_kind) {
                throw std::invalid_argument("EPLB plane exceeds its mutable bank storage");
            }
            payload.planes[payload.plane_count++] = {storage.data + offset, stride, stride,
                                                     storage.kind, storage.device_id};
            payload.slot_bytes += stride;
        };
        plane(m.codes, m.code_stride);
        plane(m.high, m.high_stride);
        plane(m.scales, m.scale_stride);
        if (m.matrix_scales) {
            if (m.physical_count > 1 && m.matrix_scale_stride != 1) {
                throw std::invalid_argument("EPLB requires one matrix scalar per physical slot");
            }
            sig.has_matrix_scales = true;
            plane(reinterpret_cast<const std::byte*>(m.matrix_scales), sizeof(float));
        }
    };
    append(bank.gate_up, gate);
    if (sig.split_gate_up) append(bank.up, up);
    append(bank.down, down);
    sig.slot_bytes = payload.slot_bytes;
    return result;
}

// Platform-agnostic L2 parallel weight loader shared across all models (Qwen3.5/Qwen4/GLM/DeepSeek).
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
              const ExecutionView* upload_exec            = nullptr,
              artifact::HostAccess host_access            = artifact::HostAccess::CpuOnly,
              const artifact::MaterializeOptions& options = {},
              const artifact::CompositeBindingMap* composite_bindings = nullptr,
              std::uint32_t extra_expert_slots                        = 0);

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

    [[nodiscard]] ExpertBankDeviceView bind_expert_bank(std::string_view gate_name,
                                                        std::string_view up_name,
                                                        std::string_view down_name);
    [[nodiscard]] EplbBoundBank bind_expert_bank_for_eplb(std::string_view gate_up_name,
                                                          std::string_view down_name,
                                                          std::uint32_t top_k);
    [[nodiscard]] EplbBoundBank bind_expert_bank_for_eplb(std::string_view gate_name,
                                                          std::string_view up_name,
                                                          std::string_view down_name,
                                                          std::uint32_t top_k);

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
    [[nodiscard]] EplbBoundBank bind_bank(std::string_view gate, std::string_view up,
                                          std::string_view down,
                                          std::optional<std::uint32_t> top_k);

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
