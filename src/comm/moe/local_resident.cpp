#include "comm/internal_plugins.h"
#include "comm/moe/moe_spec_helpers.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/moe.h"

#include <optional>
#include <stdexcept>

namespace ninfer::comm {
namespace {

using namespace moe_detail;

class LocalResidentMoeBackend final : public MoeBackend {
public:
    explicit LocalResidentMoeBackend(const MoeTopologySpec& spec) : spec_(spec) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "local_resident"; }

    [[nodiscard]] MoeAdditiveOutputPlan plan_additive_output() const noexcept override {
        return {can_split(spec_) ? spec_.hidden_size : 0U};
    }

    [[nodiscard]] bool accepts_hidden_packet(std::uint32_t /*local_tokens*/ = 0U) const noexcept override {
        return can_split(spec_) && spec_.shared.ffn.gate_up_policy != ops::ActivationPolicy::A16Only;
    }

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
        if (can_split(spec)) {
            // Both arenas remain live until the shared projection rejoins the caller.
            total += shared_workspace_bytes(spec);
        }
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
#if NINFER_HAS_GPU
        shared_view_.reset();
        shared_stream_.reset();
        if (can_split(spec)) {
            shared_bytes_ = shared_workspace_bytes(spec);
            if (spec.device_context) {
                shared_stream_.emplace(*spec.device_context);
                shared_view_.emplace(
                    spec.device_context->borrowed_view(*shared_stream_, StreamDomain::Compute));
                fork_ = CompletionEvent(*spec.device_context);
                join_ = CompletionEvent(*spec.device_context);
            }
        }
#endif
        spec_     = spec;
        prepared_ = true;
    }

    MoeOverflowResult dispatch_and_compute(const MoeDispatchInput& input,
                                           const ExpertBankDeviceView& layer_experts, Tensor output,
                                           MemorySpan workspace,
                                           const ExecutionView& exec) override {
        if (input.split_shared_output && !can_split(spec_)) {
            throw std::invalid_argument(
                "local_resident split requires an unscaled shared Write topology");
        }
#if NINFER_HAS_GPU
        if (!prepared_) {
            throw std::logic_error("LocalResidentMoeBackend::dispatch_and_compute before prepare()");
        }
        if (input.split_shared_output && input.owned_count == 0U) { return {}; }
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
        if (input.split_shared_output) {
            execute_split_shared(input, exp_view, output, arena, exec);
            return {};
        }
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

private:
    static bool can_split(const MoeTopologySpec& spec) noexcept {
        return spec.ep_size == 1U && spec.etp_size == 1U &&
               spec.shared.kind == ops::SharedExpertKind::Unscaled &&
               spec.epilogue == ops::MoeEpilogue::Write;
    }

#if NINFER_HAS_GPU
    static std::size_t shared_workspace_bytes(const MoeTopologySpec& spec) {
        const auto [min_t, max_t] = token_range(spec);
        return align_up(ops::routed_moe_workspace_capacity_bytes(
                            make_routed_spec(spec), spec.shared, ops::ExpertSubsetKind::None,
                            DType::BF16, ops::MoeEpilogue::Write, min_t, max_t),
                        256U);
    }

    void execute_split_shared(const MoeDispatchInput& input, const ops::MoeExpertsView& experts,
                              Tensor routed_out, WorkspaceArena& arena, const ExecutionView& exec) {
        auto& shared_out = *input.split_shared_output;
        if (input.epilogue != ops::MoeEpilogue::Write || input.shared_coefficients ||
            input.exec_options.aux_residual || !input.shared_weights ||
            (!input.routing_weights && (!input.topk_ids || !input.topk_weights))) {
            throw std::invalid_argument(
                "local_resident split requires routes and unscaled shared Write");
        }
        if (routed_out.dtype != DType::BF16 || shared_out.dtype != DType::BF16 ||
            routed_out.data == shared_out.data || routed_out.data == input.hidden.data ||
            shared_out.data == input.hidden.data || shared_out.ne[1] != input.hidden.ne[1]) {
            throw std::invalid_argument("local_resident requires disjoint BF16 split outputs");
        }
        if (input.hidden_packet && (input.hidden_packet->tokens != input.hidden.ne[1] ||
                                    input.hidden_packet->k != input.hidden.ne[0])) {
            throw std::invalid_argument("local_resident activation packet must describe hidden");
        }

        WorkspaceArena shared_arena(arena.alloc_bytes(shared_bytes_));
        SharedExpertJoin guard(exec, join_);
        const auto& aux = shared_view_ ? *shared_view_ : exec;
        if (shared_view_) { guard.fork(fork_, aux); }

        // The shared-only Write path projects directly to the consumer's destination.
        // Keep joint activation policy resolution and packet binding in the ops layer.
        const auto rspec   = make_routed_spec(spec_);
        const auto shared  = make_shared_expert_term(spec_, input);
        const auto project = [&](const auto& hidden) {
            ops::routed_moe(hidden, rspec, experts, {}, {ops::ExpertSubsetKind::None, {}}, shared,
                            ops::MoeEpilogue::Write, shared_out, shared_arena, aux,
                            {.validity = input.exec_options.validity});
        };
        if (input.hidden_packet) {
            project(*input.hidden_packet);
        } else {
            project(input.hidden);
        }
        guard.record();

        if (input.routing_weights) {
            const ops::FusedMoeSpec routed{make_routing_spec(spec_), rspec, {}};
            const ops::FusedMoeWeights weights{*input.routing_weights, experts, {}};
            ops::fused_moe(input.hidden, routed, weights, input.subset, ops::MoeEpilogue::Write,
                           routed_out, arena, exec, input.exec_options);
        } else {
            const ops::ExpertRoutes routes{*input.topk_ids, *input.topk_weights};
            ops::routed_moe(input.hidden, rspec, experts, routes, input.subset, {},
                            ops::MoeEpilogue::Write, routed_out, arena, exec, input.exec_options);
        }
        guard.join();
    }

    std::size_t shared_bytes_ = 0;
    std::optional<DeviceStream> shared_stream_;
    std::optional<ExecutionView> shared_view_;
    CompletionEvent fork_;
    CompletionEvent join_;
#endif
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

namespace detail {

std::shared_ptr<MoeBackendPlugin> make_local_resident_moe_plugin() {
    return std::make_shared<LocalResidentMoePlugin>();
}

} // namespace detail

} // namespace ninfer::comm
