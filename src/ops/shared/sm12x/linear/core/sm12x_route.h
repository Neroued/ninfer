#pragma once

#include "shared/sm12x/linear/core/sm12x_dispatch.h"
#include "shared/sm12x/linear/epilogue/swiglu_packet.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x::detail {

[[nodiscard]] const BoundKernel* find_descriptor(std::span<const BoundKernel> pool,
                                                 std::uint32_t id) noexcept;

[[nodiscard]] std::span<const BoundKernel>
pool_for_qtype(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout,
               common::ProjectionKind kind = common::ProjectionKind::Linear);

[[nodiscard]] ActivationPolicy effective_policy_for_weight(QType qtype, ActivationPolicy policy,
                                                           float weight_input_scale) noexcept;

[[nodiscard]] bool packet_matches_nvfp4_a4(const ActivationPacket* pkt, const Weight& w,
                                           nvfp4::Nvfp4ScaleLayout needed_layout) noexcept;

[[nodiscard]] common::RouteDecision
resolve_route(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout, std::int32_t m,
              std::int32_t n, std::int32_t k, ActivationPolicy policy, bool prequantized,
              std::size_t workspace_limit,
              common::ProjectionKind kind = common::ProjectionKind::Linear, bool has_bias = false,
              bool has_residual = false, bool has_bf16_input = true, int split_bm_gcd = 0,
              common::ScaleLayout packet_layout = common::ScaleLayout::None,
              SwiGluPacketKind output           = SwiGluPacketKind::None,
              bool throw_on_miss                = true);

[[nodiscard]] SwiGluPacketKind packet_kind_from_runtime_tag(std::uint32_t rt_kind) noexcept;
[[nodiscard]] candidates::LinearRouteEstimate
estimate_linear(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout, int m, int n, int k,
                ActivationPolicy policy, bool has_bias);

} // namespace ninfer::ops::sm12x::detail
