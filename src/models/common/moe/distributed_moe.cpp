#include "models/common/moe/distributed_moe_internal.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace ninfer::models::moe {
namespace detail {

void validate_config(const DistributedMoeConfig& cfg) {
    if (!cfg.hidden || !cfg.experts || !cfg.top_k || !cfg.max_local_tokens)
        throw std::invalid_argument("DistributedMoeConfig has zero dimension");
    if (cfg.geometry.ep_size < 2 || cfg.geometry.ep_size > ops::kEpMaxPeers)
        throw std::invalid_argument("DistributedMoeConfig ep_size must be in [2, kEpMaxPeers]");
    if (cfg.layer_placements.empty())
        throw std::invalid_argument("DistributedMoeConfig requires at least one placement table");
    for (const auto& lp : cfg.layer_placements) {
        if (lp.expert_count != cfg.experts)
            throw std::invalid_argument(
                "DistributedMoeConfig layer placement expert_count differs from cfg.experts");
    }
    if (cfg.shared == DistributedMoeSharedKind::GatedShared &&
        cfg.router != DistributedMoeRouterKind::SoftmaxGated)
        throw std::invalid_argument("DistributedMoeConfig GatedShared requires SoftmaxGated router");
}

std::size_t a2a_max_peer_bytes(const DistributedMoeConfig& cfg, std::uint32_t chunk_cap,
                               ops::EpWireFormat wire_fmt) noexcept {
    const std::size_t tok_wire = ops::ep_wire_token_bytes(cfg.hidden, wire_fmt);
    const std::size_t disp     = sizeof(ops::EpWireHeader) +
                                 ops::ep_align16(std::size_t(chunk_cap) * tok_wire) +
                                 ops::ep_align16(std::size_t(chunk_cap) * cfg.top_k *
                                                 sizeof(ops::EpWireRoute));
    const std::size_t ret = ops::ep_align16(std::size_t(chunk_cap) * cfg.hidden * 2U);
    return ops::ep_align16(std::max(disp, ret));
}

ops::MoeTokenValidity slice_chunk_validity(ops::MoeTokenValidity validity, std::uint32_t offset,
                                           std::uint32_t take) {
    if (!validity.valid_columns.data || validity.tokens_per_row <= 0) return {};
    const auto tpr = static_cast<std::uint32_t>(validity.tokens_per_row);
    if (offset % tpr != 0 || take % tpr != 0) return {};
    const auto row_off = offset / tpr;
    const auto row_cnt = take / tpr;
    return {validity.valid_columns.slice(0, static_cast<std::int32_t>(row_off),
                                         static_cast<std::int32_t>(row_cnt)),
            validity.tokens_per_row};
}

#if NINFER_ENABLE_DISTRIBUTED
bool compute_tbo_allowed(const distributed::Group& group, const DeviceContext& device) noexcept {
    const auto fabric = group.fabric_profile();
    const auto cus =
        fabric.compute_units ? fabric.compute_units
                             : static_cast<std::uint32_t>(device.multiprocessor_count());
    return cus >= kMoeTboMinComputeUnits;
}

void upload_expert_tables(const DistributedMoeConfig& cfg, MemorySpan owner_tables,
                          MemorySpan local_masks, DeviceContext& device) {
    const auto layers = cfg.layer_placements.size();
    const auto self   = static_cast<std::int32_t>(cfg.geometry.ep_rank);
    std::vector<std::int32_t> host_owners(owner_tables.data ? layers * cfg.experts : 0U, -1);
    std::vector<std::int32_t> host_masks(layers * cfg.experts, 0);
    for (std::size_t l = 0; l < layers; ++l) {
        MoeDispatchPolicy layer_policy(cfg.geometry, cfg.layer_placements[l]);
        const auto table = layer_policy.build_primary_owner_table();
        for (std::uint32_t e = 0; e < cfg.experts; ++e) {
            if (owner_tables.data) host_owners[l * cfg.experts + e] = table[e];
            host_masks[l * cfg.experts + e] = (table[e] == self) ? 1 : 0;
        }
    }
    if (owner_tables.data) {
        CUDA_CHECK(cudaMemcpyAsync(owner_tables.data, host_owners.data(),
                                   host_owners.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream()));
    }
    CUDA_CHECK(cudaMemcpyAsync(local_masks.data, host_masks.data(),
                               host_masks.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               device.stream()));
}

void run_shared_expert(const DistributedMoeConfig& cfg, const Tensor& hidden,
                       const DistributedMoeLayerInputs& inputs, float* shared_coeff_p,
                       std::byte* shared_out_p, MemoryArena& ws, CudaExecutionView exec) {
    const auto dev          = exec.device();
    const auto local_tokens = static_cast<std::uint32_t>(hidden.ne[1]);
    const auto h            = cfg.hidden;
    auto scope              = ws.scope();
    Tensor sh_out_t(MemorySpan{shared_out_p, std::size_t(local_tokens) * h * 2U, dev}, DType::BF16,
                    {static_cast<std::int32_t>(h), static_cast<std::int32_t>(local_tokens)});
    if (cfg.shared == DistributedMoeSharedKind::GatedShared) {
        Tensor sh_c_t(MemorySpan{shared_coeff_p, std::size_t(local_tokens) * sizeof(float), dev},
                      DType::FP32, {static_cast<std::int32_t>(local_tokens)});
        ops::routed_swiglu(hidden, inputs.routed_profile, ops::CudaSwiGLUExperts{},
                           ops::ExpertRoutes{}, ops::ExpertSubset{ops::ExpertSubsetKind::None, {}},
                           ops::ScaledSwiGLUTerm{inputs.shared_weights, sh_c_t},
                           ops::MoeEpilogue::Write, sh_out_t, ws, exec);
    } else if (cfg.shared == DistributedMoeSharedKind::UnscaledShared) {
        ops::swiglu(hidden, inputs.shared_profile, inputs.shared_weights, sh_out_t, ws, exec);
    }
}
#endif

} // namespace detail

ops::EpWireFormat resolve_distributed_moe_wire_format(const DistributedMoeConfig& cfg) noexcept {
    if (cfg.wire_policy == EpWirePolicy::Bf16) return ops::EpWireFormat::Bf16;
    if (cfg.wire_policy == EpWirePolicy::Fp8E4m3) return ops::EpWireFormat::Fp8E4m3;
    return cfg.routed_weights_quantized ? ops::EpWireFormat::Fp8E4m3 : ops::EpWireFormat::Bf16;
}

#if NINFER_ENABLE_DISTRIBUTED
MoeBackendKind
select_distributed_moe_backend_kind(const DistributedMoeConfig& cfg,
                                    const distributed::GroupFabricProfile& fabric) noexcept {
    if (cfg.backend_policy == MoeBackendPolicy::DeviceVarlenA2A)
        return MoeBackendKind::DeviceVarlenA2A;
    if (cfg.backend_policy == MoeBackendPolicy::DenseAgRs) return MoeBackendKind::DenseAgRs;
    if (!fabric.supports_device_varlen_a2a) return MoeBackendKind::DenseAgRs;
    if (fabric.fabric_domain_count > 1 && fabric.a2a_to_ag_bw_ratio() < 0.25 &&
        cfg.geometry.ep_size <= 8U) {
        return MoeBackendKind::DenseAgRs;
    }
    return MoeBackendKind::DeviceVarlenA2A;
}

DistributedMoeMemory distributed_moe_memory_bytes(const DistributedMoeConfig& cfg,
                                                  const distributed::GroupFabricProfile& fabric) {
    if (select_distributed_moe_backend_kind(cfg, fabric) == MoeBackendKind::DenseAgRs)
        return detail::plan_agrs_memory_bytes(cfg);
    return detail::plan_a2a_memory_bytes(cfg);
}

distributed::GroupRequirements
distributed_moe_group_requirements(distributed::GroupId group_id, const DistributedMoeConfig& cfg,
                                   const distributed::GroupFabricProfile& fabric) {
    detail::validate_config(cfg);
    const auto kind      = select_distributed_moe_backend_kind(cfg, fabric);
    const auto chunk_cap = distributed_moe_chunk_capacity(cfg);
    distributed::GroupRequirements req{group_id, {}, {}, std::nullopt};
    if (kind == MoeBackendKind::DenseAgRs) {
        const auto h = std::size_t(cfg.hidden);
        req.collectives.push_back(
            {distributed::Collective::AllGather, DType::BF16, h, h * chunk_cap, h});
        req.collectives.push_back({distributed::Collective::ReduceScatter, DType::BF16, h,
                                   h * chunk_cap, h, distributed::Reduction::Sum});
        return req;
    }
    const auto wire_fmt = resolve_distributed_moe_wire_format(cfg);
    const auto max_peer = detail::a2a_max_peer_bytes(cfg, chunk_cap, wire_fmt);
    req.variable_all_to_all = distributed::VariableAllToAllRequirement{
        .max_peer_send_bytes    = max_peer,
        .max_peer_receive_bytes = max_peer};
    return req;
}

std::unique_ptr<DistributedMoeBackend>
create_distributed_moe_backend(const DistributedMoeConfig& cfg,
                               const distributed::Group& expert_group, DeviceContext& device) {
    const auto kind = select_distributed_moe_backend_kind(cfg, expert_group.fabric_profile());
    if (kind == MoeBackendKind::DenseAgRs)
        return detail::make_dense_agrs_backend(cfg, expert_group, device);
    return detail::make_device_varlen_a2a_backend(cfg, expert_group, device);
}
#else
DistributedMoeMemory distributed_moe_memory_bytes(const DistributedMoeConfig& cfg) {
    return detail::plan_a2a_memory_bytes(cfg);
}
#endif

std::size_t distributed_moe_workspace_bytes(const DistributedMoeWorkspaceSpec& spec,
                                            std::int32_t min_local_tokens,
                                            std::int32_t max_local_tokens,
                                            std::int32_t max_recv_tokens) {
    if (spec.shared == DistributedMoeSharedKind::GatedShared &&
        spec.router != DistributedMoeRouterKind::SoftmaxGated)
        throw std::invalid_argument(
            "distributed_moe_workspace_bytes: GatedShared requires SoftmaxGated router");
    std::size_t route_bytes = 0;
    if (spec.router == DistributedMoeRouterKind::SoftmaxGated) {
        const ops::RouteProfile rprof{spec.routed.ffn.hidden, spec.routed.experts,
                                      spec.routed.top_k};
        route_bytes = ops::topk_softmax_route_workspace_capacity_bytes(rprof, min_local_tokens,
                                                                       max_recv_tokens);
    } else {
        route_bytes = ops::topk_sigmoid_route_workspace_capacity_bytes(
            spec.sigmoid_route, min_local_tokens, max_recv_tokens);
    }
    const std::size_t routed_bytes = ops::routed_swiglu_workspace_capacity_bytes(
        spec.routed, ops::ExpertSubsetKind::MaskOnes, DType::BF16, ops::MoeEpilogue::Write, 1,
        max_recv_tokens);
    std::size_t shared_bytes = 0;
    if (spec.shared == DistributedMoeSharedKind::GatedShared) {
        shared_bytes = ops::routed_swiglu_workspace_capacity_bytes(
            spec.routed, spec.shared_profile, ops::ExpertSubsetKind::None, DType::BF16,
            ops::MoeEpilogue::Write, min_local_tokens, max_local_tokens);
    } else if (spec.shared == DistributedMoeSharedKind::UnscaledShared) {
        shared_bytes = ops::swiglu_workspace_capacity_bytes(spec.shared_profile, min_local_tokens,
                                                            max_local_tokens);
    }
    return std::max({route_bytes, routed_bytes, shared_bytes});
}

} // namespace ninfer::models::moe
