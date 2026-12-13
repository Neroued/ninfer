#include "qwen4/execution/ffn.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/moe/moe.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4 {
namespace {

ops::FusedMoeSpec math(const TextConfig& c, const MoeFfnWeights& w, const model::RankIdentity& r) {
    ops::FusedMoeSpec s{};
    const int h = int(c.hidden_size);
    s.routing   = {
        h,   int(c.num_experts), int(c.num_experts_per_tok), ops::MoeRoutingKind::TopKSoftmax, true,
        true};
    const auto& bank = w.device_experts;
    s.routed         = {{h, int(c.moe_intermediate_size / r.etp.size), bank.gate_up.format,
                         bank.down.format, bank.gate_up.layout, bank.down.layout, w.gate_up_policy,
                         w.down_policy},
                        s.routing.experts,
                        s.routing.top_k};
    const auto& gu   = w.shared_gate_up;
    const auto& down = w.shared_down;
    s.shared         = {ops::SharedExpertKind::Scaled,
                        {h, down.weight.k, gu.weight.qtype, down.weight.qtype, gu.weight.layout,
                         down.weight.layout, gu.policy, down.policy}};
    return s;
}

int adp_lanes(const TextConfig& c, const model::RankIdentity& r) {
    // Expert-parallel ranks normally own distinct batches. When ETP crosses
    // ADP lanes, the tensor shards need all of those lanes' inputs.
    return !c.is_moe || r.ep.size == 1 || r.etp.size > r.attn_tp.size ? int(r.adp.size) : 1;
}

void dense_ffn(const DenseMlpWeights& w, const Tensor& x, Tensor out, WorkspaceArena& ws,
               const ExecutionView& exec) {
    auto mid = ws.alloc_tensor(DType::BF16, {w.down.weight.k, x.ne[1]});
    {
        auto scratch = ws.scope();
        ops::linear_swiglu(x, w.gate_up.weight, mid, w.gate_up.policy, ws, exec);
    }
    ops::linear(mid, w.down.weight, out, w.down.policy, ws, exec);
}

void moe_ffn(const TextConfig& c, const MoeFfnWeights& w, const FfnDispatch& d, const Tensor& x,
             ops::MoeTokenValidity valid, Tensor out, WorkspaceArena& ws,
             const ExecutionView& exec) {
    const ops::MoeRoutingInputs routing{w.control, {}};
    const ops::SharedExpertWeights shared{w.shared_gate_up.weight, w.shared_down.weight};
    if (!d.backend) {
        if (w.host_experts || d.rank.ep.size > 1) {
            throw std::invalid_argument(
                "Qwen4 EP and offloaded experts require a prepared MoE backend");
        }
        const ops::FusedMoeWeights weights{routing, {w.device_experts, w.calibration}, shared};
        ops::fused_moe(x, math(c, w, d.rank), weights, {}, ops::MoeEpilogue::Write, out, ws, exec,
                       {.validity = valid});
        group_all_reduce_sum(d.comm.etp_group, out, exec);
        return;
    }
    // LocalOffloadMoeBackend owns routing, ExpertCache acquisition/retirement,
    // and the GPU routed_moe / cpu_routed_moe split for each bank.
    comm::MoeDispatchInput in{};
    in.hidden                = x;
    in.routing_weights       = routing;
    in.shared_weights        = shared;
    in.calibration           = w.calibration;
    in.epilogue              = ops::MoeEpilogue::Write;
    in.exec_options.validity = valid;
    in.active_tokens         = d.zero_source ? 0U : std::uint32_t(x.ne[1]);
    in.offload_bank          = d.bank;
    in.host_experts          = w.host_experts;
    in.owned_count           = d.zero_source ? 0U : UINT32_MAX;
    in.slot_tokens           = std::uint32_t(std::max(d.slot_tokens, x.ne[1]));
    in.ep_input_replicated   = d.replicated;
    in.graph_capture_mode    = d.graph_capture;
    const auto result        = d.backend->dispatch_and_compute(in, w.device_experts, out,
                                                               ws.alloc_bytes(d.backend_bytes), exec);
    if (result.overflowed) {
        throw std::runtime_error("Qwen4 MoE dispatch overflow, required capacity " +
                                 std::to_string(result.required_capacity));
    }
}
} // namespace

comm::MoeBackend* ParallelCommBindings::moe_backend_for_layer(std::size_t i,
                                                              comm::MoeRegime regime) const {
    const auto& backends = regime == comm::MoeRegime::Decode    ? layer_moe_decode_backends
                           : regime == comm::MoeRegime::Prefill ? layer_moe_prefill_backends
                                                                : layer_moe_backends;
    if (i < backends.size() && backends[i]) return backends[i];
    return i < layer_moe_backends.size() && layer_moe_backends[i] ? layer_moe_backends[i]
                                                                  : moe_backend;
}

comm::MoeTopologySpec make_qwen4_moe_topology_spec(const Qwen4Config& cfg, const MoeFfnWeights& w,
                                                   const model::RankIdentity& rank,
                                                   const ParallelCommBindings& groups,
                                                   int max_tokens, bool offload,
                                                   const DeviceContext* device, ExpertCache* cache,
                                                   ops::EpWireFormat wire, std::atomic<bool>* busy,
                                                   bool replicated, comm::MoeRegime regime) {
    const auto& c = cfg.text;
    const auto m  = math(c, w, rank);
    const auto& f = m.routed.ffn;
    comm::MoeTopologySpec s{};
    s.num_global_experts   = c.num_experts;
    s.top_k                = c.num_experts_per_tok;
    s.hidden_size          = c.hidden_size;
    s.intermediate_size    = std::uint32_t(f.intermediate);
    s.ep_rank              = rank.ep.rank;
    s.ep_size              = rank.ep.size;
    s.etp_rank             = rank.etp.rank;
    s.etp_size             = rank.etp.size;
    s.host_offload_enabled = offload;
    s.max_tokens_per_step  = std::uint32_t(max_tokens * adp_lanes(c, rank));
    s.weight_qtype         = f.gate_up_qtype;
    s.down_weight_qtype    = f.down_qtype;
    s.weight_layout        = f.gate_up_layout;
    s.down_weight_layout   = f.down_layout;
    s.gate_up_policy       = f.gate_up_policy;
    s.down_policy          = f.down_policy;
    s.routing              = m.routing;
    s.shared               = m.shared;
    s.epilogue             = ops::MoeEpilogue::Write;
    s.ep_wire_format       = wire;
    s.ep_group             = groups.ep_group;
    s.etp_group            = groups.etp_group;
    s.shared_tp_group      = rank.ep.size > 1 ? groups.etp_group : groups.tp_group;
    s.device_context       = device;
    s.expert_cache         = cache;
    s.host_offload_busy    = busy;
    s.regime               = regime;
    s.ep_input_replicated  = replicated;
    s.calibrated_gate_up   = (w.calibration.gate_up_scales != nullptr ||
                              (w.calibration.gate_up_scalar != 0.0F &&
                               w.calibration.gate_up_scalar != 1.0F));
    return s;
}

std::size_t moe_backend_workspace_bytes(const Qwen4Config& cfg, const MoeFfnWeights& w,
                                        const model::RankIdentity& r,
                                        const ParallelCommBindings& groups,
                                        comm::MoeBackend* backend, int max_tokens, bool replicated,
                                        comm::MoeRegime regime) {
    if (!backend) {
        if (r.ep.size > 1 || w.host_experts)
            throw std::invalid_argument("Missing Qwen4 EP or expert cache backend");
        return ops::fused_moe_workspace_capacity_bytes(
            math(cfg.text, w, r), ops::ExpertSubsetKind::All, DType::BF16, ops::MoeEpilogue::Write,
            1, max_tokens * adp_lanes(cfg.text, r));
    }
    return backend->workspace_bytes(make_qwen4_moe_topology_spec(
        cfg, w, r, groups, max_tokens, w.host_experts.has_value(), nullptr, nullptr,
        ops::EpWireFormat::Bf16, nullptr, replicated, regime));
}

std::size_t ffn_workspace_bytes(const TextConfig& c, const DenseMlpWeights& dense,
                                const MoeFfnWeights& moe, const model::RankIdentity& r, int tokens,
                                std::size_t backend_bytes) {
    SizingArena a;
    const int lanes = adp_lanes(c, r), m = tokens * lanes, h = int(c.hidden_size);
    if (lanes > 1) {
        (void)a.alloc_tensor(DType::BF16, {h, tokens});
        (void)a.alloc_tensor(DType::BF16, {h, m});
        (void)a.alloc_tensor(DType::BF16, {h, m});
    }
    if (moe.control.payload) {
        (void)a.alloc_bytes(backend_bytes);
    } else {
        const auto& gu   = dense.gate_up.weight;
        const auto& down = dense.down.weight;
        (void)a.alloc_tensor(DType::BF16, {down.k, m});
        (void)a.alloc_bytes(
            std::max(ops::linear_swiglu_workspace_capacity_bytes(gu.qtype, gu.layout, gu.n, gu.k,
                                                                 dense.gate_up.policy, 1, m),
                     ops::linear_workspace_capacity_bytes(down.qtype, down.layout, down.n, down.k,
                                                          dense.down.policy, 1, m)));
    }
    return a.peak_bytes();
}

void run_ffn(const TextConfig& c, const DenseMlpWeights& dense, const MoeFfnWeights& moe,
             const FfnDispatch& dispatch, const Tensor& input, ops::MoeTokenValidity valid,
             Tensor output, WorkspaceArena& ws, const ExecutionView& exec) {
    auto scope      = ws.scope();
    auto d          = dispatch;
    const int lanes = adp_lanes(c, d.rank);
    const int h = int(c.hidden_size), slot = std::max(input.ne[1], d.slot_tokens);
    auto x = input, out = output;
    if (lanes > 1) {
        auto local = ws.alloc_tensor(DType::BF16, {h, slot});
        if (d.zero_source || input.ne[1] < slot)
            zero_device_bytes_kernel_async(local.memory_span(), exec);
        if (!d.zero_source)
            copy_bytes_async(local.memory_span().subspan(0, input.bytes()),
                             input.const_memory_span(), exec);
        x   = ws.alloc_tensor(DType::BF16, {h, slot * lanes});
        out = ws.alloc_tensor(DType::BF16, {h, slot * lanes});
        common::TokenPartition::all_gather_uniform(local, x, *d.comm.adp_group, exec);
        d.zero_source = false;
        valid         = {};
    } else if (d.zero_source && (!c.is_moe || d.rank.ep.size == 1)) {
        return;
    }
    if (moe.control.payload) {
        moe_ffn(c, moe, d, x, valid, out, ws, exec);
    } else {
        dense_ffn(dense, x, out, ws, exec);
        group_all_reduce_sum(d.comm.tp_group, out, exec);
    }
    if (lanes > 1 && !dispatch.zero_source) {
        auto local = out.slice(1, int(d.rank.adp.rank) * slot, output.ne[1]);
        copy_bytes_async(output.memory_span(), local.const_memory_span(), exec);
    }
}

} // namespace ninfer::models::qwen4
