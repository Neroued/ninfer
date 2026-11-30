#pragma once

#include "models/qwen4_exp/execution_shape.h"
#include "models/qwen4_exp/execution/workspace.h"
#include "models/qwen4_exp/state/state_image.h"
#include "models/qwen4_exp/state/kv_cache.h"
#include "models/qwen4_exp/program/buffers.h"
#include "models/qwen4_exp/ple/disk/prepare.h"
#include "models/qwen4_exp/ple/upload.h"
#include "runtime/engine/context_capacity.h"
#include "models/common/graph_preparation.h"
#include "models/common/moe/distributed_moe.h"
#include "models/common/moe/schedule.h"
#include "models/common/batch.h"
#include "models/common/speculative/round_plan.h"
#include "models/common/vocabulary.h"

namespace ninfer::models::qwen4_exp {
struct PersistentLayout {
    StateLayout state;
    QsaCacheLayout main;
    std::optional<QsaCacheLayout> mtp;
    BufferLayout buffers;
    std::size_t bytes;
};

struct ExecutionPlan {
    std::shared_ptr<const execution::ModelProfile> profile;
    ExecutionShape shape;
    std::shared_ptr<const BatchExecutionPlan> batches;
    std::shared_ptr<const speculative::DecodeGraphRoutes> decode_routes;
    PersistentLayout persistent;
    execution::WorkspacePlan workspace;
    std::shared_ptr<const moe::Plan> moe;
    std::optional<moe::DistributedMoeConfig> distributed_moe;
    moe::DistributedMoeMemory distributed_moe_memory{};
    std::optional<CoupledVocabConfig> coupled_vocab;
    std::size_t coupled_vocab_device_bytes = 0;
    ple::disk::PrepareOptions ple;
    ple::UploadMemory ple_upload{};
    std::size_t pinned_output_bytes        = 0;
    std::size_t pinned_output_slot_bytes   = 0;
    std::size_t ple_prepare_bytes          = 0;
    std::size_t host_context_bytes         = 0;
    std::size_t pinned_io_bytes            = 0;
    std::size_t pinned_io_slot_bytes       = 0;
    std::size_t pinned_sampling_bytes      = 0;
    std::size_t pinned_sampling_slot_bytes = 0;
    std::size_t pinned_ple_handoff_bytes   = 0;
    std::size_t pinned_draft_bytes         = 0;
    std::uint32_t compute_frame_slots      = 1;
    runtime::ContextCapacityResolution capacity;
    std::uint32_t checkpoint_interval = 8192;
    bool graph_probe                  = false;

    [[nodiscard]] std::size_t device_bytes() const;

    [[nodiscard]] std::size_t device_reservation_bytes() const;
    [[nodiscard]] std::size_t host_reservation_bytes() const;

    [[nodiscard]] std::size_t pinned_context_bytes() const;

    [[nodiscard]] std::size_t pinned_aux_slot_bytes() const;
    [[nodiscard]] std::size_t pinned_aux_bytes() const;

    [[nodiscard]] std::size_t pinned_context_counts_bytes() const;

    [[nodiscard]] std::size_t host_capacity_bytes() const { return host_context_bytes; }

    [[nodiscard]] std::size_t context_capacity() const { return capacity.device_bytes; }
};

[[nodiscard]] ExecutionShape describe_execution_shape(const execution::ModelProfile&,
                                                      const EngineOptions&);

[[nodiscard]] std::shared_ptr<const moe::Plan> describe_moe_plan(const execution::ModelProfile&,
                                                                 const MoeOptions&);

// Available bytes exclude immutable GPU weights and the caller's startup headroom.
// Shared-memory targets include planned Host preparation storage in the physical reservation.
[[nodiscard]] std::optional<ExecutionPlan> plan_execution(
    std::shared_ptr<const execution::ModelProfile>, ple::disk::TableGeometry, const EngineOptions&,
    std::shared_ptr<const BatchExecutionPlan>, DeviceContext&, std::size_t available_bytes,
    std::shared_ptr<const moe::Plan> prototype = {}, bool control_owner = true,
    std::size_t available_host_bytes                     = SIZE_MAX,
    const distributed::GroupFabricProfile& expert_fabric = {});

[[nodiscard]] ExecutionPlan plan_graph_probe(
    std::shared_ptr<const execution::ModelProfile>, ple::disk::TableGeometry, const EngineOptions&,
    std::shared_ptr<const BatchExecutionPlan>, DeviceContext&, std::shared_ptr<const moe::Plan>,
    GraphProbeBacking                                    = GraphProbeBacking::Inputs,
    const distributed::GroupFabricProfile& expert_fabric = {});

[[nodiscard]] runtime::ContextCapacityPlan describe_execution_capacity(
    std::shared_ptr<const execution::ModelProfile>, const EngineOptions&,
    std::shared_ptr<const BatchExecutionPlan>, DeviceContext&, ple::disk::TableGeometry = {},
    const distributed::GroupFabricProfile& expert_fabric = {});
} // namespace ninfer::models::qwen4_exp
