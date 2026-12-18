#include "shared/sm12x/linear/core/sm12x_dispatch.h"
#include "shared/sm12x/linear/core/sm12x_launch.h"
#include "shared/sm12x/linear/core/sm12x_route.h"

#include "common/linear/operands.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/candidates/candidates_pool.cuh"

#include <stdexcept>

namespace ninfer::ops::sm12x {

using detail::execute_linear_common;
using detail::execute_linear_swiglu_to_packet_common;
using detail::try_execute_fused_swiglu;

namespace {
void launch_linear(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w, Tensor& out,
                   ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                   LinearEpilogue epilogue) {
    execute_linear_common(
        cfg, static_cast<const __nv_bfloat16*>(x.data), nullptr, w,
        static_cast<__nv_bfloat16*>(out.data), false, {},
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr,
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr,
        epilogue.residual ? epilogue.residual->ne[0] : 0, x.ne[1], policy, workspace, exec);
}
} // namespace

void sm12x_linear(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w, Tensor& out,
                  ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                  LinearEpilogue epilogue) {
    if (!exec.valid()) { throw std::invalid_argument("linear: invalid ExecutionView"); }
    common::validate_linear_operands(x, w, out, epilogue, exec.device_id());
    launch_linear(cfg, x, w, out, policy, workspace, exec, epilogue);
}

void sm12x_linear_pair(const TargetLinearConfig& cfg, const Tensor& x0, const Tensor& x1,
                       const Weight& w0, const Weight& w1, Tensor& y0, Tensor& y1,
                       ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                       LinearEpilogue ep0, LinearEpilogue ep1) {
    if (!exec.valid()) { throw std::invalid_argument("linear_pair: invalid ExecutionView"); }
    common::validate_linear_pair_operands(x0, x1, w0, w1, y0, y1, ep0, ep1, exec.device_id());
    if (w0.qtype == QType::BF16 && !ep0.bias && !ep0.residual && !ep1.bias && !ep1.residual &&
        bf16::try_launch_pair(x0, x1, w0, w1, y0, y1, cuda_stream_of(exec))) {
        return;
    }
    launch_linear(cfg, x0, w0, y0, policy, workspace, exec, ep0);
    launch_linear(cfg, x1, w1, y1, policy, workspace, exec, ep1);
}

void sm12x_linear_packet(const TargetLinearConfig& cfg, const ActivationPacket& x, const Weight& w,
                         Tensor& out, ActivationPolicy policy, WorkspaceArena& workspace,
                         const ExecutionView& exec, LinearEpilogue epilogue) {
    if (!exec.valid()) { throw std::invalid_argument("linear: invalid ExecutionView"); }
    common::validate_linear_packet_operands(x, w, out, epilogue, exec.device_id());
    execute_linear_common(
        cfg,
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr, &x, w,
        static_cast<__nv_bfloat16*>(out.data), false, {},
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr,
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr,
        epilogue.residual ? epilogue.residual->ne[0] : 0, x.tokens, policy, workspace, exec);
}

void sm12x_linear_split(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w,
                        std::span<const SplitOutputSlice> outputs, ActivationPolicy policy,
                        WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_split: invalid ExecutionView"); }
    const auto split_plan =
        common::validate_linear_split_operands(x, w, outputs, bias, exec.device_id());
    execute_linear_common(
        cfg, static_cast<const __nv_bfloat16*>(x.data), nullptr, w, nullptr,
        true, split_plan, bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, nullptr,
        0, x.ne[1], policy, workspace, exec);
}

void sm12x_linear_split_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                               const Weight& w, std::span<const SplitOutputSlice> outputs,
                               ActivationPolicy policy, WorkspaceArena& workspace,
                               const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_split: invalid ExecutionView"); }
    const auto split_plan =
        common::validate_linear_split_packet_operands(x, w, outputs, bias, exec.device_id());
    execute_linear_common(
        cfg,
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr, &x, w,
        nullptr, true, split_plan, bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr,
        nullptr, 0, x.tokens, policy, workspace, exec);
}

void sm12x_linear_swiglu(const TargetLinearConfig& cfg, const Tensor& x, const Weight& gate_up_w,
                         Tensor& out, ActivationPolicy policy, WorkspaceArena& workspace,
                         const ExecutionView& exec, const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu: invalid ExecutionView"); }
    common::validate_linear_swiglu_operands(x, gate_up_w, out, bias, clamp_limit, exec.device_id());
    const std::int32_t t      = x.ne[1];
    const std::int32_t half_n = gate_up_w.n / 2;
    if (try_execute_fused_swiglu(cfg, static_cast<const __nv_bfloat16*>(x.data), nullptr, gate_up_w,
                                 static_cast<__nv_bfloat16*>(out.data), nullptr, t, policy,
                                 workspace, exec, bias, clamp_limit)) {
        return;
    }
    auto ws_scope = workspace.scope();
    Tensor tmp    = workspace.alloc_tensor(DType::BF16, {gate_up_w.n, t}, 256);
    LinearEpilogue ep{.bias = bias, .residual = nullptr};
    sm12x_linear(cfg, x, gate_up_w, tmp, policy, workspace, exec, ep);
    bf16::launch_bf16_swiglu_post(static_cast<const __nv_bfloat16*>(tmp.data),
                                  static_cast<__nv_bfloat16*>(out.data), half_n, t, clamp_limit,
                                  cuda_stream_of(exec));
}

void sm12x_linear_swiglu_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                const Weight& gate_up_w, Tensor& out, ActivationPolicy policy,
                                WorkspaceArena& workspace, const ExecutionView& exec,
                                const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu: invalid ExecutionView"); }
    common::validate_linear_swiglu_packet_operands(x, gate_up_w, out, bias, clamp_limit,
                                                   exec.device_id());
    const std::int32_t t      = x.tokens;
    const std::int32_t half_n = gate_up_w.n / 2;
    const auto* x_bf16 =
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr;
    if (try_execute_fused_swiglu(cfg, x_bf16, &x, gate_up_w, static_cast<__nv_bfloat16*>(out.data),
                                 nullptr, t, policy, workspace, exec, bias, clamp_limit)) {
        return;
    }
    auto ws_scope = workspace.scope();
    Tensor tmp    = workspace.alloc_tensor(DType::BF16, {gate_up_w.n, t}, 256);
    LinearEpilogue ep{.bias = bias, .residual = nullptr};
    sm12x_linear_packet(cfg, x, gate_up_w, tmp, policy, workspace, exec, ep);
    bf16::launch_bf16_swiglu_post(static_cast<const __nv_bfloat16*>(tmp.data),
                                  static_cast<__nv_bfloat16*>(out.data), half_n, t, clamp_limit,
                                  cuda_stream_of(exec));
}

void sm12x_linear_swiglu_to_packet(const TargetLinearConfig& cfg, const Tensor& x,
                                   const Weight& gate_up_w, const ActivationPacketPlan& out_plan,
                                   ActivationPacket& out_packet, ActivationPolicy policy,
                                   WorkspaceArena& workspace, const ExecutionView& exec,
                                   const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu_to_packet: invalid ExecutionView"); }
    common::validate_linear_swiglu_to_packet_operands(x, gate_up_w, out_plan, out_packet, bias,
                                                      clamp_limit, exec.device_id());
    execute_linear_swiglu_to_packet_common(cfg, static_cast<const __nv_bfloat16*>(x.data), nullptr,
                                           gate_up_w, out_plan, out_packet, x.ne[1], policy,
                                           workspace, exec, bias, clamp_limit);
}

void sm12x_linear_swiglu_packet_to_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                          const Weight& gate_up_w,
                                          const ActivationPacketPlan& out_plan,
                                          ActivationPacket& out_packet, ActivationPolicy policy,
                                          WorkspaceArena& workspace, const ExecutionView& exec,
                                          const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu_to_packet: invalid ExecutionView"); }
    common::validate_linear_swiglu_packet_to_packet_operands(x, gate_up_w, out_plan, out_packet,
                                                             bias, clamp_limit, exec.device_id());
    const auto* x_bf16 =
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr;
    execute_linear_swiglu_to_packet_common(cfg, x_bf16, &x, gate_up_w, out_plan, out_packet,
                                           x.tokens, policy, workspace, exec, bias, clamp_limit);
}

namespace {

bool try_launch_fused_candidates(const __nv_bfloat16* x_bf16, const Weight& w,
                                 std::int64_t* out_keys, const CandidateSpec& spec,
                                 ActivationPolicy policy, std::int32_t t,
                                 WorkspaceArena& workspace, const ExecutionView& exec,
                                 const Tensor* bias) {
    if (!x_bf16 ||
        !candidates::can_fuse_linear_candidates(w.qtype, w.layout, w.n, w.k, spec, policy, t)) {
        return false;
    }
    const std::size_t ws_bytes = candidates::fused_candidates_workspace_bytes(w.qtype, w.k, w.n, t, spec);
    if (ws_bytes > workspace.remaining_bytes()) { return false; }
    void* ws_ptr            = ws_bytes ? workspace.alloc_bytes(ws_bytes, 256).data : nullptr;
    const auto* bias_ptr    = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;
    const cudaStream_t strm = cuda_stream_of(exec);
    if (candidates::candidate_panel_rows(w.qtype, w.k, t, w.n, spec) !=
        candidates::kFusedCandidatesBlockRows) {
        candidates::launch_sliced_candidates(x_bf16, w, bias_ptr, out_keys, ws_ptr, t, spec,
                                             exec.device_id(), strm);
        return true;
    }
    if (w.qtype == QType::Q4_G64_FP16) {
        candidates::launch_fused_q4_candidates(
            x_bf16, static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), bias_ptr, out_keys, ws_ptr, w.n, w.k,
            w.padded_shape[1], t, spec, exec.device_id(), strm);
        return true;
    }
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        candidates::launch_fused_fp8_row_candidates(
            x_bf16, static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const __nv_bfloat16*>(w.scales), bias_ptr, out_keys, ws_ptr, w.n, w.k, t,
            spec, exec.device_id(), strm);
        return true;
    }
    if (w.qtype == QType::BF16) {
        candidates::launch_fused_bf16_candidates(
            x_bf16, static_cast<const __nv_bfloat16*>(w.qdata), bias_ptr, out_keys, ws_ptr, w.n,
            w.k, t, spec, exec.device_id(), strm);
        return true;
    }
    return false;
}

} // namespace

void sm12x_linear_candidates(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w,
                             Tensor& out_keys, const CandidateSpec& spec, ActivationPolicy policy,
                             WorkspaceArena& workspace, const ExecutionView& exec,
                             const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_candidates: invalid ExecutionView"); }
    common::validate_linear_candidates_operands(x, w, out_keys, spec, bias, exec.device_id());
    const std::int32_t t = x.ne[1];
    auto ws_scope        = workspace.scope();
    if (try_launch_fused_candidates(static_cast<const __nv_bfloat16*>(x.data), w,
                                    static_cast<std::int64_t*>(out_keys.data), spec, policy, t,
                                    workspace, exec, bias)) {
        return;
    }
    Tensor logits_tmp = workspace.alloc_tensor(DType::BF16, {w.n, t}, 256);
    LinearEpilogue ep{.bias = bias, .residual = nullptr};
    sm12x_linear(cfg, x, w, logits_tmp, policy, workspace, exec, ep);
    std::int64_t* partials = nullptr;
    if ((spec.kind == CandidateKind::TopK || spec.kind == CandidateKind::Top1) && w.n > 4096) {
        const std::size_t chunks = static_cast<std::size_t>((w.n + 2047) / 2048);
        const std::size_t eff_k  = (spec.kind == CandidateKind::Top1) ? 1ULL : static_cast<std::size_t>(spec.k);
        const std::size_t pbytes = chunks * eff_k *
                                   static_cast<std::size_t>(t) * sizeof(std::int64_t);
        partials = reinterpret_cast<std::int64_t*>(workspace.alloc_bytes(pbytes, 256).data);
    }
    bf16::launch_bf16_candidates_post(static_cast<const __nv_bfloat16*>(logits_tmp.data),
                                      static_cast<std::int64_t*>(out_keys.data), partials, w.n, t,
                                      spec, cuda_stream_of(exec));
}

void sm12x_linear_candidates_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                    const Weight& w, Tensor& out_keys, const CandidateSpec& spec,
                                    ActivationPolicy policy, WorkspaceArena& workspace,
                                    const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_candidates: invalid ExecutionView"); }
    common::validate_linear_candidates_packet_operands(x, w, out_keys, spec, bias,
                                                       exec.device_id());
    const std::int32_t t = x.tokens;
    auto ws_scope        = workspace.scope();
    const auto* x_bf16 =
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr;
    if (try_launch_fused_candidates(x_bf16, w, static_cast<std::int64_t*>(out_keys.data), spec,
                                    policy, t, workspace, exec, bias)) {
        return;
    }
    Tensor logits_tmp = workspace.alloc_tensor(DType::BF16, {w.n, t}, 256);
    LinearEpilogue ep{.bias = bias, .residual = nullptr};
    sm12x_linear_packet(cfg, x, w, logits_tmp, policy, workspace, exec, ep);
    std::int64_t* partials = nullptr;
    if ((spec.kind == CandidateKind::TopK || spec.kind == CandidateKind::Top1) && w.n > 4096) {
        const std::size_t chunks = static_cast<std::size_t>((w.n + 2047) / 2048);
        const std::size_t eff_k  = (spec.kind == CandidateKind::Top1) ? 1ULL : static_cast<std::size_t>(spec.k);
        const std::size_t pbytes = chunks * eff_k *
                                   static_cast<std::size_t>(t) * sizeof(std::int64_t);
        partials = reinterpret_cast<std::int64_t*>(workspace.alloc_bytes(pbytes, 256).data);
    }
    bf16::launch_bf16_candidates_post(static_cast<const __nv_bfloat16*>(logits_tmp.data),
                                      static_cast<std::int64_t*>(out_keys.data), partials, w.n, t,
                                      spec, cuda_stream_of(exec));
}

} // namespace ninfer::ops::sm12x
