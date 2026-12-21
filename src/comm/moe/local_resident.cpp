#include "comm/moe/moe_spec_helpers.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/moe.h"

#include <stdexcept>

namespace ninfer::comm {
namespace {

using namespace moe_detail;

class LocalResidentMoeBackend final : public MoeBackend {
public:
    explicit LocalResidentMoeBackend(const MoeTopologySpec& spec) : spec_(spec) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "local_resident"; }

    [[nodiscard]] std::size_t workspace_bytes(const MoeTopologySpec& spec) const override {
#if NINFER_HAS_GPU
        const auto [min_t, max_t] = token_range(spec);
        const auto fspec          = make_fused_spec(spec);
        const auto rspec          = make_routed_spec(spec);
        const std::size_t fused_ws = ops::fused_moe_workspace_capacity_bytes(
            fspec, ops::ExpertSubsetKind::All, spec.output_dtype, spec.epilogue, min_t, max_t);
        const std::size_t routed_ws = ops::routed_moe_workspace_capacity_bytes(
            rspec, spec.shared, ops::ExpertSubsetKind::All, spec.output_dtype, spec.epilogue,
            min_t, max_t);
        std::size_t total = std::max(fused_ws, routed_ws);
        if (spec.etp_size > 1) {
            total += align_up(static_cast<std::size_t>(spec.hidden_size) *
                                  static_cast<std::size_t>(max_t) * dtype_size(spec.output_dtype),
                              256U);
        }
        return align_up(total + 4096U, 256U);
#else
        (void)spec;
        return 0;
#endif
    }

    void prepare(const MoeTopologySpec& spec) override {
        if (spec.ep_size != 1) {
            throw std::invalid_argument("LocalResidentMoeBackend requires ep_size == 1");
        }
        if (spec.etp_size > 1 && spec.etp_group == nullptr) {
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
        const std::uint32_t local_tokens = static_cast<std::uint32_t>(input.hidden.ne[1]);
        if (local_tokens == 0U) { return MoeOverflowResult{false, 0}; }

        WorkspaceArena arena(workspace);
        if (input.skip_etp_all_reduce && spec_.etp_size > 1 &&
            input.epilogue == ops::MoeEpilogue::AddResidual) {
            throw std::invalid_argument(
                "LocalResidentMoeBackend: skip_etp_all_reduce requires MoeEpilogue::Write");
        }
        const bool etp_reduce =
            (spec_.etp_size > 1 && spec_.etp_group != nullptr && !input.skip_etp_all_reduce);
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
            const ops::SharedExpertTerm sh = make_shared_expert_term(
                spec_, input, input.shared_coefficients.value_or(Tensor{}));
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
                const void* aux_ptr =
                    input.exec_options.aux_residual ? input.exec_options.aux_residual->data : nullptr;
                ops::ep_add_shared_and_epilogue(target_out.data, nullptr, output.data,
                                                spec_.hidden_size, local_tokens,
                                                ops::MoeEpilogue::AddResidual, exec,
                                                input.exec_options.validity, aux_ptr);
            }
        }
        return MoeOverflowResult{false, 0};
#else
        (void)input; (void)layer_experts; (void)output; (void)workspace; (void)exec;
        throw std::runtime_error("LocalResidentMoeBackend requires a GPU build");
#endif
    }

    void update_eplb(const MoeEplbTable& /*table*/, const ExecutionView& /*exec*/) override {}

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
