#include "ninfer/comm/moe.h"

#if NINFER_HAS_GPU
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/moe/moe.h"
#endif

#include <stdexcept>

namespace ninfer::comm {
namespace {

#if NINFER_HAS_GPU
ops::RoutedMoeSpec make_routed_spec(const MoeTopologySpec& s) {
    ops::RoutedMoeSpec r{};
    r.experts             = static_cast<std::int32_t>(s.num_global_experts);
    r.top_k               = static_cast<std::int32_t>(s.top_k);
    r.ffn.hidden          = static_cast<std::int32_t>(s.hidden_size);
    r.ffn.intermediate    = static_cast<std::int32_t>(s.intermediate_size);
    r.ffn.gate_up_qtype   = s.weight_qtype;
    r.ffn.down_qtype      = s.down_weight_qtype;
    r.ffn.gate_up_layout  = s.weight_layout;
    r.ffn.down_layout     = s.down_weight_layout;
    r.ffn.gate_up_policy  = s.gate_up_policy;
    r.ffn.down_policy     = s.down_policy;
    r.ffn.activation      = s.activation;
    return r;
}

ops::FusedMoeSpec make_fused_spec(const MoeTopologySpec& s) {
    ops::FusedMoeSpec f{};
    f.routing = s.routing;
    if (f.routing.hidden == 0) { f.routing.hidden = static_cast<std::int32_t>(s.hidden_size); }
    if (f.routing.experts == 0) {
        f.routing.experts = static_cast<std::int32_t>(s.num_global_experts);
    }
    if (f.routing.top_k == 0) { f.routing.top_k = static_cast<std::int32_t>(s.top_k); }
    f.routed = make_routed_spec(s);
    f.shared = s.shared;
    return f;
}
#endif

class LocalResidentMoeBackend final : public MoeBackend {
public:
    explicit LocalResidentMoeBackend(MoeTopologySpec spec) : spec_(std::move(spec)) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "local_resident"; }

    [[nodiscard]] std::size_t workspace_bytes(const MoeTopologySpec& spec) const override {
#if NINFER_HAS_GPU
        const auto min_t = static_cast<std::int32_t>(spec.min_tokens_per_step ? spec.min_tokens_per_step : 1U);
        const auto max_t = static_cast<std::int32_t>(spec.max_tokens_per_step ? spec.max_tokens_per_step : 1U);
        const auto fspec = make_fused_spec(spec);
        std::size_t ws   = ops::fused_moe_workspace_capacity_bytes(
            fspec, ops::ExpertSubsetKind::All, spec.output_dtype, spec.epilogue, min_t, max_t);
        if (spec.etp_size > 1 && spec.epilogue == ops::MoeEpilogue::AddResidual) {
            // Need temporary Write buffer for AllReduce before adding residual
            ws += (static_cast<std::size_t>(max_t) * spec.hidden_size * dtype_size(spec.output_dtype) +
                   255U) &
                  ~std::size_t(255U);
        }
        return ws;
#else
        (void)spec;
        throw std::runtime_error("LocalResidentMoeBackend requires a GPU build");
#endif
    }

    void prepare(const MoeTopologySpec& spec) override {
        if (spec.ep_size != 1 || spec.host_offload_enabled) {
            throw std::invalid_argument(
                "LocalResidentMoeBackend only serves EP=1 resident (and ETP>=1) topologies");
        }
        if (spec.etp_size > 1 && !spec.etp_group) {
            throw std::invalid_argument("LocalResidentMoeBackend requires etp_group when etp_size > 1");
        }
        spec_     = spec;
        prepared_ = true;
    }

    MoeOverflowResult dispatch_and_compute(const MoeDispatchInput& input,
                                           const ExpertBankDeviceView& layer_experts, Tensor output,
                                           MemorySpan workspace,
                                           const ExecutionView& exec) override {
#if NINFER_HAS_GPU
        if (!prepared_) {
            throw std::logic_error("LocalResidentMoeBackend::dispatch_and_compute before prepare()");
        }
        WorkspaceArena arena(workspace);
        const bool etp_reduce = (spec_.etp_size > 1 && spec_.etp_group != nullptr);
        const auto inner_ep   = etp_reduce ? ops::MoeEpilogue::Write : input.epilogue;
        auto inner_opts       = input.exec_options;
        if (etp_reduce) { inner_opts.aux_residual = nullptr; }

        Tensor target_out = output;
        if (etp_reduce && input.epilogue == ops::MoeEpilogue::AddResidual) {
            target_out = arena.alloc_tensor(output.dtype, {output.ne[0], output.ne[1]});
        }

        const ops::MoeExpertsView exp_view{layer_experts, input.calibration};
        if (input.routing_weights.has_value()) {
            const auto fspec = make_fused_spec(spec_);
            ops::FusedMoeWeights w{};
            w.routing = *input.routing_weights;
            w.routed  = exp_view;
            if (input.shared_weights.has_value()) { w.shared = *input.shared_weights; }
            ops::fused_moe(input.hidden, fspec, w, input.subset, inner_ep, target_out, arena, exec,
                           inner_opts);
        } else {
            if (!input.topk_ids.has_value() || !input.topk_weights.has_value()) {
                throw std::invalid_argument(
                    "LocalResidentMoeBackend requires either routing_weights or topk_ids/topk_weights");
            }
            const auto rspec = make_routed_spec(spec_);
            ops::ExpertRoutes routes{*input.topk_ids, *input.topk_weights};
            ops::SharedExpertTerm sh{};
            sh.kind = spec_.shared.kind;
            if (input.shared_weights.has_value()) { sh.weights = *input.shared_weights; }
            if (input.shared_coefficients.has_value()) {
                sh.coefficients = *input.shared_coefficients;
            }
            ops::routed_moe(input.hidden, rspec, exp_view, routes, input.subset, sh, inner_ep,
                            target_out, arena, exec, inner_opts);
        }

        if (etp_reduce) {
            const std::size_t elems =
                static_cast<std::size_t>(target_out.ne[0]) * static_cast<std::size_t>(target_out.ne[1]);
            MemorySpan span{static_cast<std::byte*>(target_out.data),
                            elems * dtype_size(target_out.dtype), target_out.memory_kind,
                            target_out.device_id};
            CollectiveCall call{Collective::AllReduce, target_out.dtype, elems, Reduction::Sum, 0};
            spec_.etp_group->enqueue(call, span, span, &exec);
            if (input.epilogue == ops::MoeEpilogue::AddResidual) {
                const Tensor& res = input.exec_options.aux_residual ? *input.exec_options.aux_residual
                                                                    : output;
                if (res.data == output.data) {
                    ops::residual_add(target_out, output, exec);
                } else {
                    ops::residual_add(res, target_out, exec);
                    MemorySpan out_span{static_cast<std::byte*>(output.data),
                                        elems * dtype_size(output.dtype), output.memory_kind,
                                        output.device_id};
                    copy_bytes_async(out_span, span, exec);
                }
            }
        }
        return MoeOverflowResult{false, 0};
#else
        (void)input; (void)layer_experts; (void)output; (void)workspace; (void)exec;
        throw std::runtime_error("LocalResidentMoeBackend requires a GPU build");
#endif
    }

    void update_eplb(const MoeEplbTable& /*table*/, const ExecutionView& /*exec*/) override {
        // EP=1 resident holds all experts locally; epoch update is a no-op.
    }

private:
    MoeTopologySpec spec_;
    bool prepared_ = false;
};

class LocalResidentMoePlugin final : public MoeBackendPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "local_resident"; }

    [[nodiscard]] int priority(const MoeTopologySpec& spec) const noexcept override {
#if NINFER_HAS_GPU
        if (spec.ep_size == 1 && !spec.host_offload_enabled && spec.num_global_experts > 0) {
            return 100;
        }
#else
        (void)spec;
#endif
        return -1;
    }

    [[nodiscard]] std::unique_ptr<MoeBackend> create(const MoeTopologySpec& spec) const override {
        return std::make_unique<LocalResidentMoeBackend>(spec);
    }
};

} // namespace

std::shared_ptr<MoeBackendPlugin> make_local_resident_moe_plugin() {
    return std::make_shared<LocalResidentMoePlugin>();
}

} // namespace ninfer::comm
