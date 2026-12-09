#include "comm/moe/moe_spec_helpers.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ninfer::comm {
namespace {

using namespace moe_detail;

class EpDenseAgRsMoeBackend final : public MoeBackend {
public:
    explicit EpDenseAgRsMoeBackend(const MoeTopologySpec& spec) : spec_(spec) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "ep_dense_agrs"; }

    [[nodiscard]] std::size_t workspace_bytes(const MoeTopologySpec& spec) const override {
#if NINFER_HAS_GPU
        const auto [min_t, max_t] = token_range(spec);
        const auto rtspec         = make_routing_spec(spec);
        const auto rspec          = make_routed_spec(spec);
        const std::int32_t max_g  = max_t * static_cast<std::int32_t>(spec.ep_size);
        const auto pkt_plan       = ops::plan_moe_token_packet(rtspec, rspec, min_t, max_g);

        const std::size_t h_sz = static_cast<std::size_t>(spec.hidden_size);
        const std::size_t k_sz = static_cast<std::size_t>(spec.top_k);
        const std::size_t t_l  = static_cast<std::size_t>(max_t);
        const std::size_t t_g  = static_cast<std::size_t>(max_g);

        std::size_t total = 0;
        // Local & global MoeTokenPacket storage + precomputed fallback AG buffers.
        total += align_up(t_l * pkt_plan.bytes_per_token, 256U);
        total += align_up(t_g * pkt_plan.bytes_per_token, 256U);
        total += align_up(t_g * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_g * k_sz * sizeof(std::int32_t), 256U);
        total += align_up(t_g * k_sz * sizeof(float), 256U);
        // Global partial + local routed + optional shared_out + shared_coeff.
        total += align_up(t_g * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_l * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_l * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_l * sizeof(float), 256U);

        const std::size_t routed_ws = ops::routed_moe_workspace_capacity_bytes(
            rspec, spec.shared, ops::ExpertSubsetKind::BucketMask32, DType::BF16,
            ops::MoeEpilogue::Write, min_t, max_g);
        const std::size_t route_ws =
            ops::route_tokens_workspace_capacity_bytes(rtspec, min_t, max_t);
        total += align_up(std::max({routed_ws, route_ws, pkt_plan.prepare_scratch_bytes}), 256U);
        return align_up(total + 8192U, 256U);
#else
        (void)spec;
        return 0;
#endif
    }

    void prepare(const MoeTopologySpec& spec) override {
#if NINFER_HAS_GPU
        if (spec.ep_size <= 1U || spec.ep_group == nullptr) {
            throw std::invalid_argument("EpDenseAgRsMoeBackend requires ep_size > 1 and ep_group");
        }
        if (spec.ep_rank >= spec.ep_size) {
            throw std::invalid_argument("EpDenseAgRsMoeBackend: ep_rank >= ep_size");
        }
        if (spec.etp_size > 1U && spec.etp_group == nullptr) {
            throw std::invalid_argument("EpDenseAgRsMoeBackend requires etp_group when etp_size > 1");
        }
        if (spec.hidden_size == 0U || spec.num_global_experts == 0U || spec.top_k == 0U) {
            throw std::invalid_argument("EpDenseAgRsMoeBackend: invalid MoE geometry");
        }
        spec_ = spec;

        const auto [min_t, max_t] = token_range(spec_);
        max_tokens_               = static_cast<std::uint32_t>(max_t);
        const auto rtspec         = make_routing_spec(spec_);
        const auto rspec          = make_routed_spec(spec_);
        const std::int32_t max_g  = max_t * static_cast<std::int32_t>(spec_.ep_size);
        packet_plan_              = ops::plan_moe_token_packet(rtspec, rspec, min_t, max_g);

        const std::int32_t dev_id =
            spec_.device_context != nullptr ? spec_.device_context->device_id() : 0;
        const auto default_owners = make_default_ep_owners(spec_.num_global_experts, spec_.ep_size);
        std::vector<std::uint32_t> mask(spec_.num_global_experts, 0U);
        for (std::uint32_t e = 0; e < spec_.num_global_experts; ++e) {
            mask[e] = (static_cast<std::uint32_t>(default_owners[e]) == spec_.ep_rank) ? 1U : 0U;
        }
        const std::size_t mask_bytes =
            static_cast<std::size_t>(spec_.num_global_experts) * sizeof(std::uint32_t);
        d_subset_mask_ = DeviceBuffer(dev_id, align_up(mask_bytes, 256U));
        d_subset_mask_.copy_from_host(mask.data(), mask_bytes);
        h_mask_stage_ = PinnedHostBuffer(align_up(mask_bytes, 256U));
        subset_kind_  = ops::ExpertSubsetKind::MaskOnes;

        prepared_ = true;
#else
        (void)spec;
        throw std::runtime_error("EpDenseAgRsMoeBackend requires a GPU build");
#endif
    }

    MoeOverflowResult dispatch_and_compute(const MoeDispatchInput& input,
                                           const ExpertBankDeviceView& layer_experts, Tensor output,
                                           MemorySpan workspace,
                                           const ExecutionView& exec) override {
#if NINFER_HAS_GPU
        if (!prepared_) {
            throw std::logic_error("EpDenseAgRsMoeBackend::dispatch_and_compute before prepare()");
        }
        const std::uint32_t local_tokens = static_cast<std::uint32_t>(input.hidden.ne[1]);
        if (local_tokens == 0U) {
            throw std::invalid_argument(
                "EpDenseAgRsMoeBackend requires uniform local_tokens > 0 (use validity mask for inactive rows)");
        }
        if (local_tokens > max_tokens_) {
            throw std::invalid_argument("EpDenseAgRsMoeBackend: local_tokens exceeds max_tokens_per_step");
        }

        WorkspaceArena arena(workspace);
        const auto rtspec = make_routing_spec(spec_);
        const auto rspec  = make_routed_spec(spec_);
        const ops::MoeExpertsView exp_view{layer_experts, input.calibration};

        Tensor d_mask_t = make_1d_tensor(d_subset_mask_.data(), DType::U32, spec_.num_global_experts, MemoryKind::Device, exec.device_id());
        const ops::ExpertSubset local_subset{subset_kind_, d_mask_t};

        Tensor shared_coeff{};
        const bool need_shared =
            (spec_.shared.kind != ops::SharedExpertKind::None && input.shared_weights.has_value());
        if (need_shared && spec_.shared.kind == ops::SharedExpertKind::Scaled) {
            if (input.shared_coefficients.has_value()) {
                shared_coeff = *input.shared_coefficients;
            } else {
                shared_coeff = alloc_1d(arena, DType::FP32, local_tokens);
            }
        }

        Tensor local_routed = alloc_2d(arena, DType::BF16, spec_.hidden_size, local_tokens);
        ops::ExpertRoutes pre_routes{};

        if (input.ep_input_replicated) {
            // Replicated input (e.g. TP+EP without SP/ADP): 0 AllGather, 1 AllReduce!
            auto r_opts         = input.exec_options;
            r_opts.aux_residual = nullptr;
            if (input.routing_weights.has_value()) {
                const std::size_t pkt_bytes =
                    static_cast<std::size_t>(local_tokens) * packet_plan_.bytes_per_token;
                ops::MoeTokenPacket local_pkt{};
                local_pkt.opaque_storage      = arena.alloc_bytes(pkt_bytes);
                local_pkt.bytes_per_token     = packet_plan_.bytes_per_token;
                local_pkt.opaque_encoding_tag = packet_plan_.opaque_encoding_tag;
                local_pkt.hidden              = static_cast<std::int32_t>(spec_.hidden_size);
                local_pkt.top_k               = static_cast<std::int32_t>(spec_.top_k);
                local_pkt.tokens              = static_cast<std::int32_t>(local_tokens);
                Tensor* sh_ptr = (need_shared && spec_.shared.kind == ops::SharedExpertKind::Scaled &&
                                  !input.shared_coefficients.has_value())
                                     ? &shared_coeff
                                     : nullptr;
                ops::route_and_pack_tokens(input.hidden, rtspec, *input.routing_weights,
                                           packet_plan_, local_pkt, sh_ptr, arena, exec, r_opts);
                ops::routed_moe(local_pkt, rspec, exp_view, local_subset, ops::SharedExpertTerm{},
                                ops::MoeEpilogue::Write, local_routed, arena, exec, r_opts);
            } else {
                if (!input.topk_ids.has_value() || !input.topk_weights.has_value()) {
                    throw std::invalid_argument(
                        "EpDenseAgRsMoeBackend requires routing_weights or topk_ids/topk_weights");
                }
                pre_routes = ops::ExpertRoutes{*input.topk_ids, *input.topk_weights};
                ops::routed_moe(input.hidden, rspec, exp_view, pre_routes, local_subset,
                                ops::SharedExpertTerm{}, ops::MoeEpilogue::Write, local_routed,
                                arena, exec, r_opts);
            }

            const std::size_t elems = static_cast<std::size_t>(spec_.hidden_size) * local_tokens;
            MemorySpan rspan{static_cast<std::byte*>(local_routed.data),
                             elems * sizeof(std::uint16_t), local_routed.memory_kind,
                             local_routed.device_id};
            spec_.ep_group->enqueue(
                {Collective::AllReduce, DType::BF16, elems, Reduction::Sum, 0}, rspan, rspan,
                &exec);
        } else {
            // Partitioned tokens: AllGather(MoeTokenPacket) -> routed_moe(local_subset) -> ReduceScatter(Sum).
            const std::uint32_t global_tokens = local_tokens * spec_.ep_size;
            Tensor global_partial =
                alloc_2d(arena, DType::BF16, spec_.hidden_size, global_tokens);
            ops::MoeExecOptions global_opts{};
            global_opts.global_token_offset = 0U;
            global_opts.hit_counter         = input.exec_options.hit_counter;

            if (input.routing_weights.has_value()) {
                const std::size_t local_pkt_bytes =
                    static_cast<std::size_t>(local_tokens) * packet_plan_.bytes_per_token;
                const std::size_t global_pkt_bytes =
                    static_cast<std::size_t>(global_tokens) * packet_plan_.bytes_per_token;

                ops::MoeTokenPacket local_pkt{};
                local_pkt.opaque_storage      = arena.alloc_bytes(local_pkt_bytes);
                local_pkt.bytes_per_token     = packet_plan_.bytes_per_token;
                local_pkt.opaque_encoding_tag = packet_plan_.opaque_encoding_tag;
                local_pkt.hidden              = static_cast<std::int32_t>(spec_.hidden_size);
                local_pkt.top_k               = static_cast<std::int32_t>(spec_.top_k);
                local_pkt.tokens              = static_cast<std::int32_t>(local_tokens);

                Tensor* sh_ptr = (need_shared && spec_.shared.kind == ops::SharedExpertKind::Scaled &&
                                  !input.shared_coefficients.has_value())
                                     ? &shared_coeff
                                     : nullptr;
                ops::route_and_pack_tokens(input.hidden, rtspec, *input.routing_weights,
                                           packet_plan_, local_pkt, sh_ptr, arena, exec,
                                           input.exec_options);

                ops::MoeTokenPacket global_pkt{};
                global_pkt.opaque_storage      = arena.alloc_bytes(global_pkt_bytes);
                global_pkt.bytes_per_token     = packet_plan_.bytes_per_token;
                global_pkt.opaque_encoding_tag = packet_plan_.opaque_encoding_tag;
                global_pkt.hidden              = static_cast<std::int32_t>(spec_.hidden_size);
                global_pkt.top_k               = static_cast<std::int32_t>(spec_.top_k);
                global_pkt.tokens              = static_cast<std::int32_t>(global_tokens);

                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::U8, local_pkt_bytes, Reduction::Sum, 0},
                    local_pkt.opaque_storage, global_pkt.opaque_storage, &exec);

                ops::routed_moe(global_pkt, rspec, exp_view, local_subset, ops::SharedExpertTerm{},
                                ops::MoeEpilogue::Write, global_partial, arena, exec, global_opts);
            } else {
                if (!input.topk_ids.has_value() || !input.topk_weights.has_value()) {
                    throw std::invalid_argument(
                        "EpDenseAgRsMoeBackend requires routing_weights or topk_ids/topk_weights");
                }
                pre_routes = ops::ExpertRoutes{*input.topk_ids, *input.topk_weights};

                Tensor global_x =
                    alloc_2d(arena, DType::BF16, spec_.hidden_size, global_tokens);
                Tensor global_ids = alloc_2d(arena, DType::I32, spec_.top_k, global_tokens);
                Tensor global_wts = alloc_2d(arena, DType::FP32, spec_.top_k, global_tokens);

                const std::size_t lx_elems =
                    static_cast<std::size_t>(spec_.hidden_size) * local_tokens;
                const std::size_t lr_elems = static_cast<std::size_t>(spec_.top_k) * local_tokens;

                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::BF16, lx_elems, Reduction::Sum, 0},
                    ConstMemorySpan{static_cast<const std::byte*>(input.hidden.data),
                                    lx_elems * sizeof(std::uint16_t), input.hidden.memory_kind,
                                    input.hidden.device_id},
                    MemorySpan{static_cast<std::byte*>(global_x.data),
                               lx_elems * spec_.ep_size * sizeof(std::uint16_t),
                               global_x.memory_kind, global_x.device_id},
                    &exec);
                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::I32, lr_elems, Reduction::Sum, 0},
                    ConstMemorySpan{static_cast<const std::byte*>(input.topk_ids->data),
                                    lr_elems * sizeof(std::int32_t), input.topk_ids->memory_kind,
                                    input.topk_ids->device_id},
                    MemorySpan{static_cast<std::byte*>(global_ids.data),
                               lr_elems * spec_.ep_size * sizeof(std::int32_t),
                               global_ids.memory_kind, global_ids.device_id},
                    &exec);
                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::FP32, lr_elems, Reduction::Sum, 0},
                    ConstMemorySpan{static_cast<const std::byte*>(input.topk_weights->data),
                                    lr_elems * sizeof(float), input.topk_weights->memory_kind,
                                    input.topk_weights->device_id},
                    MemorySpan{static_cast<std::byte*>(global_wts.data),
                               lr_elems * spec_.ep_size * sizeof(float), global_wts.memory_kind,
                               global_wts.device_id},
                    &exec);

                ops::routed_moe(global_x, rspec, exp_view,
                                ops::ExpertRoutes{global_ids, global_wts}, local_subset,
                                ops::SharedExpertTerm{}, ops::MoeEpilogue::Write, global_partial,
                                arena, exec, global_opts);
            }

            const std::size_t local_elems =
                static_cast<std::size_t>(spec_.hidden_size) * local_tokens;
            spec_.ep_group->enqueue(
                {Collective::ReduceScatter, DType::BF16, local_elems, Reduction::Sum, 0},
                ConstMemorySpan{static_cast<const std::byte*>(global_partial.data),
                                local_elems * spec_.ep_size * sizeof(std::uint16_t),
                                global_partial.memory_kind, global_partial.device_id},
                MemorySpan{static_cast<std::byte*>(local_routed.data),
                           local_elems * sizeof(std::uint16_t), local_routed.memory_kind,
                           local_routed.device_id},
                &exec);
        }

        // Optional 2D ETP AllReduce across etp_group.
        if (spec_.etp_size > 1U && spec_.etp_group != nullptr) {
            const std::size_t elems = static_cast<std::size_t>(spec_.hidden_size) * local_tokens;
            MemorySpan rspan{static_cast<std::byte*>(local_routed.data),
                             elems * sizeof(std::uint16_t), local_routed.memory_kind,
                             local_routed.device_id};
            spec_.etp_group->enqueue(
                {Collective::AllReduce, DType::BF16, elems, Reduction::Sum, 0}, rspan, rspan,
                &exec);
        }

        // Optional SharedExpert evaluated on local tokens + fused epilogue.
        Tensor shared_out{};
        if (need_shared) {
            shared_out = alloc_2d(arena, DType::BF16, spec_.hidden_size, local_tokens);
            ops::SharedExpertTerm sh{};
            sh.kind    = spec_.shared.kind;
            sh.weights = *input.shared_weights;
            if (shared_coeff.data != nullptr) { sh.coefficients = shared_coeff; }
            auto sh_opts         = input.exec_options;
            sh_opts.aux_residual = nullptr;
            ops::routed_moe(input.hidden, rspec, exp_view, pre_routes,
                            ops::ExpertSubset{ops::ExpertSubsetKind::None, {}}, sh,
                            ops::MoeEpilogue::Write, shared_out, arena, exec, sh_opts);
            if (spec_.shared_tp_group != nullptr) {
                const std::size_t sh_elems =
                    static_cast<std::size_t>(spec_.hidden_size) * local_tokens;
                MemorySpan sh_span{static_cast<std::byte*>(shared_out.data),
                                   sh_elems * sizeof(std::uint16_t), shared_out.memory_kind,
                                   shared_out.device_id};
                spec_.shared_tp_group->enqueue(
                    {Collective::AllReduce, DType::BF16, sh_elems, Reduction::Sum, 0}, sh_span,
                    sh_span, &exec);
            }
        }

        const void* aux_ptr =
            input.exec_options.aux_residual ? input.exec_options.aux_residual->data : nullptr;
        ops::ep_add_shared_and_epilogue(local_routed.data, need_shared ? shared_out.data : nullptr,
                                        output.data, spec_.hidden_size, local_tokens,
                                        input.epilogue, exec, input.exec_options.validity, aux_ptr);
        return MoeOverflowResult{false, 0};
#else
        (void)input; (void)layer_experts; (void)output; (void)workspace; (void)exec;
        throw std::runtime_error("EpDenseAgRsMoeBackend requires a GPU build");
#endif
    }

    void update_eplb(const MoeEplbTable& table, const ExecutionView& exec) override {
#if NINFER_HAS_GPU
        if (!prepared_) {
            throw std::logic_error("EpDenseAgRsMoeBackend::update_eplb before prepare()");
        }
        if (table.num_global_experts != spec_.num_global_experts ||
            table.logical_to_ep_ranks.size() != spec_.num_global_experts) {
            throw std::invalid_argument("EpDenseAgRsMoeBackend::update_eplb expert count mismatch");
        }
        bool multi = false;
        for (const auto& r : table.logical_to_ep_ranks) {
            if (r.empty()) {
                throw std::invalid_argument("EpDenseAgRsMoeBackend::update_eplb empty owner list");
            }
            if (r.size() > 1U) { multi = true; }
        }
        std::vector<std::uint32_t> mask(spec_.num_global_experts, 0U);
        for (std::uint32_t e = 0; e < spec_.num_global_experts; ++e) {
            const auto& r = table.logical_to_ep_ranks[e];
            if (!multi) {
                mask[e] = (r[0] == spec_.ep_rank) ? 1U : 0U;
            } else {
                std::uint32_t bits = 0U;
                for (std::uint32_t b = 0; b < 32U; ++b) {
                    if (r[b % r.size()] == spec_.ep_rank) { bits |= (1U << b); }
                }
                mask[e] = bits;
            }
        }
        const std::size_t mask_bytes =
            static_cast<std::size_t>(spec_.num_global_experts) * sizeof(std::uint32_t);
        std::memcpy(h_mask_stage_.data(), mask.data(), mask_bytes);
        copy_bytes_async(
            MemorySpan{d_subset_mask_.data(), mask_bytes, MemoryKind::Device, exec.device_id()},
            ConstMemorySpan{h_mask_stage_.data(), mask_bytes, MemoryKind::HostPinned, -1}, exec);
        subset_kind_ = multi ? ops::ExpertSubsetKind::BucketMask32 : ops::ExpertSubsetKind::MaskOnes;
#else
        (void)table; (void)exec;
#endif
    }

private:
    MoeTopologySpec spec_;
    bool prepared_                   = false;
    std::uint32_t max_tokens_        = 1U;
    ops::MoeTokenPacketPlan packet_plan_{};
    ops::ExpertSubsetKind subset_kind_ = ops::ExpertSubsetKind::MaskOnes;
#if NINFER_HAS_GPU
    DeviceBuffer d_subset_mask_;
    PinnedHostBuffer h_mask_stage_;
#endif
};

class EpDenseAgRsMoePlugin final : public MoeBackendPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "ep_dense_agrs"; }

    [[nodiscard]] int priority(const MoeTopologySpec& spec) const noexcept override {
#if NINFER_HAS_GPU
        if (spec.ep_size > 1U && spec.ep_group != nullptr && spec.num_global_experts > 0U) {
            return 100;
        }
#else
        (void)spec;
#endif
        return -1;
    }

    [[nodiscard]] std::unique_ptr<MoeBackend> create(const MoeTopologySpec& spec) const override {
        return std::make_unique<EpDenseAgRsMoeBackend>(spec);
    }
};

} // namespace

std::shared_ptr<MoeBackendPlugin> make_ep_dense_agrs_moe_plugin() {
    return std::make_shared<EpDenseAgRsMoePlugin>();
}

} // namespace ninfer::comm
