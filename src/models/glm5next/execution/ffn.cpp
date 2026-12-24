#include "glm5next/execution/ffn.h"

#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/moe/moe.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::glm5next {

ops::MoeActivationSpec glm5next_activation(const TextConfig& tc) noexcept {
    return ops::MoeActivationSpec{
        .kind        = ops::MoeActivationKind::ClampedSwiGlu,
        .clamp_limit = tc.swiglu_limit,
    };
}

namespace {

ops::FusedMoeSpec build_fused_moe_spec(const TextConfig& tc, const MoeFfnWeights& mw,
                                       const model::RankIdentity& rank) {
    const auto act     = glm5next_activation(tc);
    const auto h       = static_cast<std::int32_t>(tc.hidden_size);
    const auto etp     = std::max<std::uint32_t>(1U, rank.etp.size);
    const auto local_i = static_cast<std::int32_t>(tc.moe.intermediate / etp);

    ops::FusedMoeSpec spec{};
    spec.routing.hidden         = h;
    spec.routing.experts        = static_cast<std::int32_t>(tc.moe.experts);
    spec.routing.top_k          = static_cast<std::int32_t>(tc.moe.top_k);
    spec.routing.kind           = (tc.moe.groups > 1U && tc.moe.selected_groups < tc.moe.groups)
                                      ? ops::MoeRoutingKind::GroupLimitedTopK
                                      : ops::MoeRoutingKind::TopKSigmoid;
    spec.routing.has_shared_gate = false;
    spec.routing.renormalize    = true;
    spec.routing.scaling_factor = tc.moe.routed_scaling_factor;
    spec.routing.normalization_epsilon = 1.0e-20F;
    spec.routing.num_groups     = static_cast<std::int32_t>(tc.moe.groups);
    spec.routing.top_k_groups   = static_cast<std::int32_t>(tc.moe.selected_groups);

    const auto& bank       = mw.device_experts;
    spec.routed.experts    = spec.routing.experts;
    spec.routed.top_k      = spec.routing.top_k;
    spec.routed.ffn        = ops::MoeFfnSpec{
        .hidden         = h,
        .intermediate   = local_i,
        .gate_up_qtype  = bank.gate_up.format,
        .down_qtype     = bank.down.format,
        .gate_up_layout = bank.gate_up.layout,
        .down_layout    = bank.down.layout,
        .gate_up_policy = mw.gate_up_policy,
        .down_policy    = mw.down_policy,
        .activation     = act,
    };

    if (tc.moe.shared_experts > 0U && mw.shared.gate_up.weight.qdata != nullptr) {
        const auto& gu = mw.shared.gate_up;
        const auto& dn = mw.shared.down;
        spec.shared    = ops::SharedExpertSpec{
            .kind = ops::SharedExpertKind::Unscaled,
            .ffn  = ops::MoeFfnSpec{
                .hidden         = h,
                .intermediate   = static_cast<std::int32_t>(tc.moe.shared_intermediate() / etp),
                .gate_up_qtype  = gu.weight.qtype,
                .down_qtype     = dn.weight.qtype,
                .gate_up_layout = gu.weight.layout,
                .down_layout    = dn.weight.layout,
                .gate_up_policy = gu.policy,
                .down_policy    = dn.policy,
                .activation     = act,
            },
        };
    }
    return spec;
}

} // namespace

comm::MoeTopologySpec make_glm5next_moe_topology_spec(const Glm5NextConfig& cfg,
                                                      const MoeFfnWeights& mw,
                                                      const model::RankIdentity& rank,
                                                      const ParallelCommBindings& comm,
                                                      std::int32_t max_tokens,
                                                      const DeviceContext* device,
                                                      ops::EpWireFormat wire, bool replicated,
                                                      comm::MoeRegime regime) {
    if (max_tokens <= 0) {
        throw std::invalid_argument("glm5next: MoE max_tokens must be positive");
    }
    const auto& tc   = cfg.text;
    const auto fused = build_fused_moe_spec(tc, mw, rank);
    const auto& ffn  = fused.routed.ffn;

    comm::MoeTopologySpec spec{};
    spec.num_global_experts   = tc.moe.experts;
    spec.top_k                = tc.moe.top_k;
    spec.hidden_size          = tc.hidden_size;
    spec.intermediate_size    = static_cast<std::uint32_t>(ffn.intermediate);
    spec.ep_rank              = rank.ep.rank;
    spec.ep_size              = rank.ep.size;
    spec.etp_rank             = rank.etp.rank;
    spec.etp_size             = rank.etp.size;
    spec.host_offload_enabled = false;
    spec.max_tokens_per_step  = static_cast<std::uint32_t>(max_tokens);
    spec.weight_qtype         = ffn.gate_up_qtype;
    spec.down_weight_qtype    = ffn.down_qtype;
    spec.weight_layout        = ffn.gate_up_layout;
    spec.down_weight_layout   = ffn.down_layout;
    spec.gate_up_policy       = ffn.gate_up_policy;
    spec.down_policy          = ffn.down_policy;
    spec.activation           = ffn.activation;
    spec.routing              = fused.routing;
    spec.shared               = fused.shared;
    spec.epilogue             = ops::MoeEpilogue::Write;
    spec.ep_wire_format       = wire;
    spec.ep_group             = (rank.ep.size > 1U) ? comm.ep_group : nullptr;
    spec.etp_group            = (rank.etp.size > 1U) ? comm.etp_group : nullptr;
    // Shared expert weights are sharded along ETP; binding shared_tp_group == etp_group
    // fuses shared + routed into one ETP AllReduce (and skips reduction when etp == 1).
    spec.shared_tp_group      = (rank.etp.size > 1U) ? comm.etp_group : nullptr;
    spec.device_context       = device;
    spec.regime               = regime;
    spec.ep_input_replicated  = replicated;
    spec.calibrated_gate_up   = mw.has_calibrated_gate_up;
    return spec;
}

std::size_t moe_backend_workspace_bytes(const Glm5NextConfig& cfg, const MoeFfnWeights& mw,
                                        const model::RankIdentity& rank,
                                        const ParallelCommBindings& comm, comm::MoeBackend* backend,
                                        std::int32_t max_tokens, bool replicated,
                                        comm::MoeRegime regime) {
    if (backend == nullptr) {
        if (rank.ep.size > 1U) {
            throw std::invalid_argument("glm5next: EP > 1 requires a prepared comm::MoeBackend");
        }
        return ops::fused_moe_workspace_capacity_bytes(
            build_fused_moe_spec(cfg.text, mw, rank), ops::ExpertSubsetKind::All, DType::BF16,
            ops::MoeEpilogue::Write, 1, max_tokens);
    }
    return backend->workspace_bytes(make_glm5next_moe_topology_spec(
        cfg, mw, rank, comm, max_tokens, nullptr, ops::EpWireFormat::Bf16, replicated, regime));
}

std::size_t dense_ffn_workspace_bytes(const TextConfig& /*cfg*/, const DenseMlpWeights& w,
                                      std::int32_t tokens) {
    SizingArena arena;
    const auto& gu   = w.gate_up.weight;
    const auto& down = w.down.weight;
    (void)arena.alloc_tensor(DType::BF16, {down.k, tokens});
    const std::size_t gu_ws = ops::linear_swiglu_workspace_capacity_bytes(
        gu.qtype, gu.layout, gu.n, gu.k, w.gate_up.policy, 1, tokens);
    const std::size_t dn_ws = ops::linear_workspace_capacity_bytes(
        down.qtype, down.layout, down.n, down.k, w.down.policy, 1, tokens);
    (void)arena.alloc_bytes(std::max(gu_ws, dn_ws));
    return arena.peak_bytes();
}

std::size_t moe_ffn_workspace_bytes(std::size_t backend_bytes) {
    SizingArena arena;
    (void)arena.alloc_bytes(std::max<std::size_t>(256U, backend_bytes));
    return arena.peak_bytes();
}

void run_dense_ffn(const TextConfig& cfg, const DenseMlpWeights& w, const Tensor& input,
                   Tensor& output, WorkspaceArena& ws, const ExecutionView& exec,
                   const ops::ActivationPacket* input_packet) {
    auto scope = ws.scope();
    Tensor mid = ws.alloc_tensor(DType::BF16, {w.down.weight.k, output.ne[1]});
    {
        auto inner = ws.scope();
        if (input_packet) {
            ops::linear_swiglu(*input_packet, w.gate_up.weight, mid, w.gate_up.policy, ws, exec,
                               nullptr, cfg.swiglu_limit);
        } else {
            ops::linear_swiglu(input, w.gate_up.weight, mid, w.gate_up.policy, ws, exec, nullptr,
                               cfg.swiglu_limit);
        }
    }
    ops::linear(mid, w.down.weight, output, w.down.policy, ws, exec);
}

void run_moe_ffn(const TextConfig& cfg, const MoeFfnWeights& mw, const MoeDispatchParams& dispatch,
                 const Tensor& input, ops::TokenValidity validity, Tensor& output,
                 WorkspaceArena& ws, const ExecutionView& exec) {
    auto scope = ws.scope();
    if (dispatch.zero_source && dispatch.rank.ep.size <= 1U) { return; }

    const ops::MoeRoutingInputs routing{mw.router, mw.correction_bias};
    const bool has_shared =
        (cfg.moe.shared_experts > 0U && mw.shared.gate_up.weight.qdata != nullptr);
    const std::optional<ops::SharedExpertWeights> shared =
        has_shared
            ? std::optional<ops::SharedExpertWeights>(
                  ops::SharedExpertWeights{mw.shared.gate_up.weight, mw.shared.down.weight})
            : std::nullopt;

    if (dispatch.backend == nullptr) {
        if (dispatch.rank.ep.size > 1U) {
            throw std::invalid_argument("glm5next: EP > 1 requires a prepared comm::MoeBackend");
        }
        ops::FusedMoeWeights weights{};
        weights.routing = routing;
        weights.routed  = ops::MoeExpertsView{mw.device_experts, mw.calibration};
        if (shared.has_value()) { weights.shared = *shared; }
        ops::fused_moe(input, build_fused_moe_spec(cfg, mw, dispatch.rank), weights, {},
                       ops::MoeEpilogue::Write, output, ws, exec, {.validity = validity});
        if (dispatch.rank.etp.size > 1U && !dispatch.skip_etp_all_reduce) {
            group_all_reduce_sum(dispatch.comm.etp_group, output, exec);
        }
        return;
    }

    const std::int32_t local_tokens =
        (dispatch.zero_source || input.data == nullptr) ? 0 : input.ne[1];
    comm::MoeDispatchInput din{};
    din.hidden                = input;
    din.hidden_packet         = dispatch.hidden_packet;
    din.split_shared_output   = dispatch.split_shared_output;
    din.routing_weights       = routing;
    din.shared_weights        = shared;
    din.calibration           = mw.calibration;
    mw.eplb.apply(din);
    din.epilogue              = ops::MoeEpilogue::Write;
    din.exec_options.validity = dispatch.zero_source ? ops::TokenValidity{} : validity;
    din.active_tokens         = static_cast<std::uint32_t>(local_tokens);
    din.owned_begin           = dispatch.zero_source ? 0U : dispatch.owned_begin;
    din.owned_count           = dispatch.zero_source ? 0U : dispatch.owned_count;
    din.slot_tokens           = static_cast<std::uint32_t>(
        std::max<std::int32_t>({1, dispatch.slot_tokens, local_tokens}));
    din.ep_input_replicated   = !dispatch.zero_source && dispatch.ep_input_replicated;
    din.graph_capture_mode    = dispatch.graph_capture_mode;
    din.skip_etp_all_reduce   = dispatch.skip_etp_all_reduce;

    const auto scratch = ws.alloc_bytes(std::max<std::size_t>(256U, dispatch.backend_bytes));
    const auto result =
        dispatch.backend->dispatch_and_compute(din, mw.device_experts, output, scratch, exec);
    if (result.overflowed) {
        throw std::runtime_error("glm5next: MoE dispatch overflow, required capacity " +
                                 std::to_string(result.required_capacity));
    }
}

} // namespace ninfer::models::glm5next
