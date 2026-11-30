#include "models/common/moe/distributed_moe_internal.h"

#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <iostream>
#include <mutex>
#include <optional>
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
namespace {

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}

std::vector<DistributedMoeBackendDescriptor>& backend_registry() {
    static std::vector<DistributedMoeBackendDescriptor> reg;
    return reg;
}

std::optional<DistributedMoeBackendDescriptor> find_registered(std::string_view name) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    for (const auto& d : backend_registry())
        if (d.name == name) return d;
    return std::nullopt;
}

std::optional<DistributedMoeBackendDescriptor>
find_preferred_agrs_backend(const DistributedMoeConfig& cfg,
                            const distributed::GroupFabricProfile& fabric) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    for (const auto& d : backend_registry()) {
        if (!d.auto_prefer_for_agrs) continue;
        if (!d.supports || d.supports(cfg, fabric)) return d;
    }
    return std::nullopt;
}

// Physics-based wire-time comparison between AllGather+ReduceScatter and DeviceVarlenA2A:
//   AgRs time proxy ~ (ep - 1) * agrs_wire_bytes_per_elem / ag_rs_bw
//   A2A  time proxy ~ expected_remote_peers(ep, top_k) * (disp_bytes + comb_bytes) / flat_a2a_bw
// Selects AgRs whenever its bandwidth-normalized wire time is lower than flat VarlenA2A,
// covering both single-baseboard asymmetric fabrics (8-GPU, ratio ~0.30-0.37) and dual-baseboard
// hierarchical fabrics (16-GPU, ratio ~0.14) while preserving VarlenA2A on symmetric NVSwitch/RDMA.
bool should_auto_select_agrs(const DistributedMoeConfig& cfg,
                             const distributed::GroupFabricProfile& fabric,
                             double agrs_wire_bytes_per_elem) noexcept {
    if (!fabric.supports_device_varlen_a2a) return true;
    const double ratio = fabric.a2a_to_ag_bw_ratio();
    if (ratio <= 0.0) return true;
    const auto ep = std::max<std::uint32_t>(2U, cfg.geometry.ep_size);
    const auto k  = std::max<std::uint32_t>(1U, cfg.top_k);
    const double miss_prob =
        std::pow(static_cast<double>(ep - 1U) / static_cast<double>(ep), static_cast<double>(k));
    const double expected_remote_peers = static_cast<double>(ep - 1U) * (1.0 - miss_prob);
    const auto wire_fmt                = resolve_distributed_moe_wire_format(cfg);
    // BF16 dispatch = 2 B/elem, FP8-G128 dispatch = 1 + 4/128 = 1.03125 B/elem; combine = 2 B/elem.
    const double a2a_bytes_per_elem =
        (wire_fmt == ops::EpWireFormat::Fp8E4m3 ? 1.03125 : 2.0) + 2.0;
    const double agrs_time = static_cast<double>(ep - 1U) * agrs_wire_bytes_per_elem;
    const double a2a_time  = (expected_remote_peers * a2a_bytes_per_elem) / ratio;
    return agrs_time <= a2a_time;
}

} // namespace

void register_distributed_moe_backend(DistributedMoeBackendDescriptor descriptor) {
    if (descriptor.name.empty() || descriptor.name == "auto" || descriptor.name == "varlen_a2a" ||
        descriptor.name == "dense_ag_rs") {
        throw std::invalid_argument(
            "register_distributed_moe_backend: invalid or reserved backend name '" +
            descriptor.name + "'");
    }
    if (!descriptor.memory_bytes || !descriptor.group_requirements || !descriptor.create) {
        throw std::invalid_argument(
            "register_distributed_moe_backend: memory_bytes, group_requirements, and create "
            "callbacks are required");
    }
    std::lock_guard<std::mutex> lock(registry_mutex());
    for (auto& existing : backend_registry()) {
        if (existing.name == descriptor.name) {
            existing = std::move(descriptor);
            return;
        }
    }
    backend_registry().push_back(std::move(descriptor));
}

void unregister_distributed_moe_backend(std::string_view name) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    std::erase_if(backend_registry(), [&](const auto& d) { return d.name == name; });
}

bool has_registered_distributed_moe_backend(std::string_view name) {
    return find_registered(name).has_value();
}

std::string
select_distributed_moe_backend_name(const DistributedMoeConfig& cfg,
                                    const distributed::GroupFabricProfile& fabric) {
    if (!cfg.backend_name.empty() && cfg.backend_name != "auto") {
        if (cfg.backend_name == "varlen_a2a" || cfg.backend_name == "dense_ag_rs")
            return cfg.backend_name;
        const auto custom = find_registered(cfg.backend_name);
        if (!custom) {
            throw std::invalid_argument("unknown distributed moe_backend '" + cfg.backend_name +
                                        "'");
        }
        if (custom->supports && !custom->supports(cfg, fabric)) {
            throw std::invalid_argument("distributed moe_backend '" + cfg.backend_name +
                                        "' does not support this config/fabric");
        }
        return custom->name;
    }
    if (cfg.backend_policy == MoeBackendPolicy::DeviceVarlenA2A) return "varlen_a2a";
    if (cfg.backend_policy == MoeBackendPolicy::DenseAgRs) return "dense_ag_rs";

    const auto preferred_agrs = find_preferred_agrs_backend(cfg, fabric);
    const double agrs_bytes =
        preferred_agrs ? std::max(0.5, preferred_agrs->agrs_wire_bytes_per_elem) : 4.0;
    if (should_auto_select_agrs(cfg, fabric, agrs_bytes)) {
        return preferred_agrs ? preferred_agrs->name : std::string("dense_ag_rs");
    }
    return "varlen_a2a";
}

MoeBackendKind
select_distributed_moe_backend_kind(const DistributedMoeConfig& cfg,
                                    const distributed::GroupFabricProfile& fabric) noexcept {
    try {
        const auto name = select_distributed_moe_backend_name(cfg, fabric);
        if (name == "varlen_a2a") return MoeBackendKind::DeviceVarlenA2A;
        if (name == "dense_ag_rs") return MoeBackendKind::DenseAgRs;
        return MoeBackendKind::Custom;
    } catch (...) {
        return MoeBackendKind::DeviceVarlenA2A;
    }
}

DistributedMoeMemory distributed_moe_memory_bytes(const DistributedMoeConfig& cfg,
                                                  const distributed::GroupFabricProfile& fabric) {
    const auto name = select_distributed_moe_backend_name(cfg, fabric);
    if (name == "dense_ag_rs") return detail::plan_agrs_memory_bytes(cfg);
    if (name == "varlen_a2a") return detail::plan_a2a_memory_bytes(cfg);
    const auto custom = find_registered(name);
    if (!custom) throw std::logic_error("registered distributed moe_backend disappeared: " + name);
    detail::validate_config(cfg);
    return custom->memory_bytes(cfg);
}

distributed::GroupRequirements
distributed_moe_group_requirements(distributed::GroupId group_id, const DistributedMoeConfig& cfg,
                                   const distributed::GroupFabricProfile& fabric) {
    detail::validate_config(cfg);
    const auto name = select_distributed_moe_backend_name(cfg, fabric);
    if (name != "varlen_a2a" && name != "dense_ag_rs") {
        const auto custom = find_registered(name);
        if (!custom)
            throw std::logic_error("registered distributed moe_backend disappeared: " + name);
        return custom->group_requirements(group_id, cfg);
    }
    const auto chunk_cap = distributed_moe_chunk_capacity(cfg);
    distributed::GroupRequirements req{group_id, {}, {}, std::nullopt};
    if (name == "dense_ag_rs") {
        const auto h = std::size_t(cfg.hidden);
        req.collectives.push_back(
            {distributed::Collective::AllGather, DType::BF16, h, h * chunk_cap, h});
        req.collectives.push_back({distributed::Collective::AllGather, DType::I32, 1, 1, 1});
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
    const auto& fp  = expert_group.fabric_profile();
    const auto name = select_distributed_moe_backend_name(cfg, fp);
    std::cerr << "[moe] rank=" << expert_group.rank() << " backend=" << name
              << " fabric_a2a_ratio=" << fp.a2a_to_ag_bw_ratio()
              << " policy=" << (cfg.backend_name.empty() ? "auto" : cfg.backend_name) << std::endl;
    if (name == "dense_ag_rs") return detail::make_dense_agrs_backend(cfg, expert_group, device);
    if (name == "varlen_a2a")
        return detail::make_device_varlen_a2a_backend(cfg, expert_group, device);
    const auto custom = find_registered(name);
    if (!custom) throw std::logic_error("registered distributed moe_backend disappeared: " + name);
    detail::validate_config(cfg);
    return custom->create(cfg, expert_group, device);
}
#else
DistributedMoeMemory distributed_moe_memory_bytes(const DistributedMoeConfig& cfg,
                                                  const distributed::GroupFabricProfile&) {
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
