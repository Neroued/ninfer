#include "ninfer/ops/linear/grouped_linear.h"

#include "common/activation_packet_encoding.h"
#include "common/linear/operands.h"
#include "common/target_hardware.h"
#include "cuda_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"
#include "shared/sm12x/linear/grouped/grouped_common.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

std::size_t grouped_linear_workspace_capacity_bytes(
    QType qtype, QuantLayout layout, std::int32_t groups, std::int32_t n_per_group,
    std::int32_t k_per_group, ActivationPolicy policy, std::int32_t min_tokens,
    std::int32_t max_tokens) {
    common::validate_grouped_linear_workspace_args(qtype, layout, groups, n_per_group, k_per_group,
                                                   policy, min_tokens, max_tokens);
    const int sm_count = common::target_chip_profile().sm_count;
    switch (qtype) {
    case QType::BF16:
        return sm12x::grouped::grouped_bf16_workspace_bytes(groups, n_per_group, k_per_group,
                                                            min_tokens, max_tokens, sm_count);
    case QType::FP8_E4M3FN_ROW_BF16:
        return sm12x::grouped::grouped_fp8_row_workspace_bytes(
            groups, n_per_group, k_per_group, policy, min_tokens, max_tokens, sm_count);
    case QType::MXFP8:
        return sm12x::grouped::grouped_mxfp8_workspace_bytes(
            groups, n_per_group, k_per_group, policy, min_tokens, max_tokens, sm_count);
    default:
        throw std::invalid_argument("grouped_linear_workspace_capacity_bytes: unsupported QType");
    }
}

void grouped_linear(const Tensor& x, const Weight& w, Tensor& out, ActivationPolicy policy,
                    WorkspaceArena& workspace, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("grouped_linear: invalid ExecutionView"); }
    common::validate_grouped_linear_operands(x, w, out, exec.device_id());
    if (x.data == nullptr) { return; }
    if (policy != ActivationPolicy::A16Only && policy != ActivationPolicy::AllowA8 &&
        policy != ActivationPolicy::AllowA4) {
        throw std::invalid_argument("grouped_linear: invalid ActivationPolicy");
    }

    auto ws_scope = workspace.scope();
    const sm12x::grouped::GroupedLaunchCommon c{
        .groups    = w.shape[0],
        .n_g       = w.shape[1],
        .k_g       = w.shape[2],
        .tokens    = x.ne[2],
        .sm_count  = common::cached_sm_count(exec.device_id()),
        .device_id = exec.device_id(),
        .stream    = cuda_stream_of(exec),
        .out       = static_cast<__nv_bfloat16*>(out.data),
        .ws        = &workspace,
    };

    const auto* x_bf16 = static_cast<const __nv_bfloat16*>(x.data);
    switch (w.qtype) {
    case QType::BF16:
        sm12x::grouped::launch_grouped_bf16(x_bf16, static_cast<const __nv_bfloat16*>(w.qdata), c);
        return;
    case QType::FP8_E4M3FN_ROW_BF16:
        sm12x::grouped::launch_grouped_fp8_row_bf16(x_bf16,
                                                    static_cast<const std::uint8_t*>(w.qdata),
                                                    static_cast<const __nv_bfloat16*>(w.scales),
                                                    policy, c);
        return;
    case QType::MXFP8:
        sm12x::grouped::launch_grouped_mxfp8_bf16(x_bf16,
                                                  static_cast<const std::uint8_t*>(w.qdata),
                                                  static_cast<const std::uint8_t*>(w.scales),
                                                  policy, c);
        return;
    default:
        throw std::invalid_argument("grouped_linear: unsupported weight QType");
    }
}

void grouped_linear(const ActivationPacket& x, const Weight& w, Tensor& out,
                    ActivationPolicy policy, WorkspaceArena& workspace,
                    const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("grouped_linear: invalid ExecutionView"); }
    common::validate_grouped_linear_packet_operands(x, w, out, exec.device_id());
    if (x.tokens == 0 || out.data == nullptr) { return; }
    if (policy != ActivationPolicy::A16Only && policy != ActivationPolicy::AllowA8 &&
        policy != ActivationPolicy::AllowA4) {
        throw std::invalid_argument("grouped_linear: invalid ActivationPolicy");
    }

    auto ws_scope = workspace.scope();
    const sm12x::grouped::GroupedLaunchCommon c{
        .groups    = w.shape[0],
        .n_g       = w.shape[1],
        .k_g       = w.shape[2],
        .tokens    = out.ne[2],
        .sm_count  = common::cached_sm_count(exec.device_id()),
        .device_id = exec.device_id(),
        .stream    = cuda_stream_of(exec),
        .out       = static_cast<__nv_bfloat16*>(out.data),
        .ws        = &workspace,
    };

    const bool allow_a8     = (policy != ActivationPolicy::A16Only);
    const auto pkt_kind     = common::packet_tag_kind(x.opaque_encoding_tag);
    const auto* x_bf16_view = static_cast<const __nv_bfloat16*>(x.bf16_view.data);

    switch (w.qtype) {
    case QType::BF16:
        if (x_bf16_view == nullptr) {
            throw std::invalid_argument("grouped_linear(packet): BF16 weight requires bf16_view");
        }
        sm12x::grouped::launch_grouped_bf16(x_bf16_view,
                                            static_cast<const __nv_bfloat16*>(w.qdata), c);
        return;

    case QType::FP8_E4M3FN_ROW_BF16:
        if (allow_a8 && x.opaque_storage.data != nullptr && pkt_kind == common::kPktTagFp8RowA8) {
            const auto a8_ws =
                sm12x::fp8_row::bind_fp8_a8_packet_storage(x.opaque_storage, x.tokens, x.k);
            sm12x::grouped::launch_grouped_fp8_row_a8(a8_ws.codes, a8_ws.scales,
                                                      static_cast<const std::uint8_t*>(w.qdata),
                                                      static_cast<const __nv_bfloat16*>(w.scales),
                                                      c);
            return;
        }
        if (x_bf16_view == nullptr) {
            throw std::invalid_argument(
                "grouped_linear(packet): FP8_ROW requires kPktTagFp8RowA8 opaque_storage or bf16_view");
        }
        sm12x::grouped::launch_grouped_fp8_row_bf16(x_bf16_view,
                                                    static_cast<const std::uint8_t*>(w.qdata),
                                                    static_cast<const __nv_bfloat16*>(w.scales),
                                                    policy, c);
        return;

    case QType::MXFP8:
        if (allow_a8 && x.opaque_storage.data != nullptr && pkt_kind == common::kPktTagMxfp8A8) {
            const auto a8_ws =
                sm12x::mxfp8::bind_mxfp8_a8_packet_storage(x.opaque_storage, x.tokens, x.k);
            sm12x::grouped::launch_grouped_mxfp8_a8(a8_ws.codes, a8_ws.scales,
                                                    static_cast<const std::uint8_t*>(w.qdata),
                                                    static_cast<const std::uint8_t*>(w.scales), c);
            return;
        }
        if (x_bf16_view == nullptr) {
            throw std::invalid_argument(
                "grouped_linear(packet): MXFP8 requires kPktTagMxfp8A8 opaque_storage or bf16_view");
        }
        sm12x::grouped::launch_grouped_mxfp8_bf16(x_bf16_view,
                                                  static_cast<const std::uint8_t*>(w.qdata),
                                                  static_cast<const std::uint8_t*>(w.scales),
                                                  policy, c);
        return;

    default:
        throw std::invalid_argument("grouped_linear(packet): unsupported weight QType");
    }
}

} // namespace ninfer::ops
