#pragma once

#include "shared/sm12x/linear/core/sm12x_dispatch.h"
#include "shared/sm12x/linear/epilogue/swiglu_packet.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x::detail {

[[nodiscard]] const KernelDescriptor*
find_descriptor(std::span<const KernelDescriptor> pool, std::uint32_t id) noexcept;

[[nodiscard]] std::span<const KernelDescriptor>
pool_for_qtype(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout);

[[nodiscard]] ActivationPolicy
effective_policy_for_weight(QType qtype, ActivationPolicy policy,
                            float weight_input_scale) noexcept;

[[nodiscard]] bool
packet_matches_nvfp4_a4(const ActivationPacket* pkt, const Weight& w,
                        nvfp4::Nvfp4ScaleLayout needed_layout) noexcept;

[[nodiscard]] std::size_t
route_workspace_bytes(const TargetLinearConfig& cfg, QType qtype, const KernelDescriptor& desc,
                      const common::SplitKPlan& sk, const common::RasterPlan& rast, std::int32_t m,
                      std::int32_t n, std::int32_t k, bool prequantized);

[[nodiscard]] common::RouteDecision
resolve_route(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout, std::int32_t m,
              std::int32_t n, std::int32_t k, ActivationPolicy policy, bool prequantized,
              bool has_workspace);

[[nodiscard]] SwiGluPacketKind packet_kind_from_runtime_tag(std::uint32_t rt_kind) noexcept;
[[nodiscard]] double swiglu_out_bytes_per_elem(SwiGluPacketKind pkind) noexcept;
[[nodiscard]] bool swiglu_qtype_allows_generic_split_k(QType qtype) noexcept;
[[nodiscard]] bool swiglu_kernel_supports_fused(QType qtype, const KernelDescriptor& d,
                                                std::int32_t gate_up_rows, std::int32_t k,
                                                SwiGluPacketKind want_pkt) noexcept;
[[nodiscard]] std::size_t
swiglu_route_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                             const KernelDescriptor& desc, const common::SplitKPlan& sk,
                             const common::RasterPlan& rast, std::int32_t m, std::int32_t n,
                             std::int32_t k, bool prequantized);

template <class Pred>
[[nodiscard]] common::RouteDecision
resolve_swiglu_route_pred(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout,
                          std::int32_t gate_up_rows, std::int32_t t, std::int32_t k,
                          ActivationPolicy policy, bool prequantized, bool has_workspace,
                          SwiGluPacketKind want_pkt, Pred&& extra_pred) {
    const auto pool = pool_for_qtype(cfg, qtype, layout);
    const ProblemDesc prob{
        .qtype              = qtype,
        .m                  = gate_up_rows,
        .n                  = t,
        .k                  = k,
        .policy             = policy,
        .prequantized       = prequantized,
        .has_workspace      = has_workspace,
        .allow_split_k      = has_workspace && swiglu_qtype_allows_generic_split_k(qtype),
        .is_swiglu          = true,
        .out_bytes_per_elem = swiglu_out_bytes_per_elem(want_pkt),
    };
    common::RouteDecision best{};
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const auto& d = pool[i];
        if (!swiglu_kernel_supports_fused(qtype, d, gate_up_rows, k, want_pkt)) { continue; }
        if (!extra_pred(d)) { continue; }
        const auto ev = evaluate_kernel_cost(cfg.hw, d, prob);
        if (ev.eligible && (!best.found || ev.est_us < best.est_us)) {
            best.found        = true;
            best.kernel_index = i;
            best.kernel_id    = d.id;
            best.est_us       = ev.est_us;
            best.split_k      = ev.split_k;
            best.raster       = ev.raster;
        }
    }
    return best;
}

} // namespace ninfer::ops::sm12x::detail
