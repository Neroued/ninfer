#include "comm/internal_plugins.h"
#include "comm/moe/moe_spec_helpers.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::comm {
namespace {

using namespace moe_detail;

constexpr std::uint32_t kDefaultAgRsChunkCap = 1024U;

[[nodiscard]] std::uint32_t resolve_agrs_chunk_cap(std::uint32_t max_t,
                                                   std::uint32_t ep_size) noexcept {
    if (ep_size <= 2U) { return std::max<std::uint32_t>(1U, max_t); }
    return std::max<std::uint32_t>(1U, std::min<std::uint32_t>(max_t, kDefaultAgRsChunkCap));
}

// Keep mixed activation policies on routed_moe's joint policy resolution path.
bool use_shared_swiglu(const MoeTopologySpec& spec) noexcept {
    const auto& ffn = spec.shared.ffn;
    return spec.shared.kind == ops::SharedExpertKind::Unscaled &&
           ffn.gate_up_policy == ffn.down_policy &&
           (spec.activation.kind == ops::MoeActivationKind::SwiGlu ||
            spec.activation.kind == ops::MoeActivationKind::ClampedSwiGlu);
}

#if NINFER_HAS_GPU
[[nodiscard]] ops::MoeTokenPacketPlan plan_ep_packet(const MoeTopologySpec& spec,
                                                     const ops::MoeRoutingSpec& routing,
                                                     ops::RoutedMoeSpec consumer,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (spec.calibrated_gate_up) {
        // Keep the original BF16 token for post-routing quantization so every EP peer agrees on
        // the exact packet encoding regardless of scalar vs device-table representation.
        consumer.ffn.gate_up_policy = ops::ActivationPolicy::A16Only;
    }
    return ops::plan_moe_token_packet(routing, consumer, min_tokens, max_tokens);
}

[[nodiscard]] ops::ActivationPacketPlan plan_shared_mid_packet(const MoeTopologySpec& spec,
                                                               std::int32_t min_t,
                                                               std::int32_t max_t) {
    if (!use_shared_swiglu(spec) || spec.shared.ffn.down_policy == ops::ActivationPolicy::A16Only) {
        return {};
    }
    const auto& ffn = spec.shared.ffn;
    const ops::ActivationConsumerDesc down_c[] = {
        {ffn.down_qtype, ffn.down_layout, ffn.down_policy, ffn.intermediate, 1.0F, ffn.hidden},
    };
    const ops::ActivationPacketPlanOptions opts{.allow_alias_bf16 = false, .require_bf16 = false};
    return ops::plan_activation_packet(down_c, min_t, max_t, opts);
}

[[nodiscard]] bool use_shared_mid_packet(const MoeTopologySpec& spec,
                                         const ops::ActivationPacketPlan& plan) noexcept {
    return use_shared_swiglu(spec) &&
           spec.shared.ffn.down_policy != ops::ActivationPolicy::A16Only &&
           plan.packet_bytes > 0U && plan.opaque_encoding_tag != 0ULL;
}

std::size_t shared_workspace_bytes(const MoeTopologySpec& spec, std::int32_t min_t,
                                   std::int32_t max_t) {
    if (spec.shared.kind == ops::SharedExpertKind::None) { return 0; }
    if (!use_shared_swiglu(spec)) {
        return align_up(ops::routed_moe_workspace_capacity_bytes(
                            make_routed_spec(spec), spec.shared, ops::ExpertSubsetKind::None,
                            DType::BF16, ops::MoeEpilogue::Write, min_t, max_t),
                        256U);
    }
    const auto& ffn = spec.shared.ffn;
    const auto gate = ops::linear_swiglu_workspace_capacity_bytes(
        ffn.gate_up_qtype, ffn.gate_up_layout, 2 * ffn.intermediate, ffn.hidden, ffn.gate_up_policy,
        min_t, max_t);
    const auto down =
        ops::linear_workspace_capacity_bytes(ffn.down_qtype, ffn.down_layout, ffn.hidden,
                                             ffn.intermediate, ffn.down_policy, min_t, max_t);
    const auto mid = static_cast<std::size_t>(ffn.intermediate) * max_t * sizeof(std::uint16_t);
    std::size_t need = align_up(mid, 256U) + align_up(std::max(gate, down), 256U);
    const auto mid_plan = plan_shared_mid_packet(spec, min_t, max_t);
    if (use_shared_mid_packet(spec, mid_plan)) {
        const auto gate_pkt = ops::linear_swiglu_to_packet_workspace_capacity_bytes(
            ffn.gate_up_qtype, ffn.gate_up_layout, 2 * ffn.intermediate, ffn.hidden, mid_plan,
            ffn.gate_up_policy, min_t, max_t);
        const std::size_t pkt_need =
            align_up(mid_plan.packet_bytes, 256U) +
            align_up(std::max({gate_pkt, down, mid_plan.prepare_scratch_bytes}), 256U);
        need = std::max(need, pkt_need);
    }
    return need;
}
#endif

class EpDenseAgRsMoeBackend final : public MoeBackend {
public:
    explicit EpDenseAgRsMoeBackend(const MoeTopologySpec& spec) : spec_(spec) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "ep_dense_agrs"; }

    [[nodiscard]] std::uint32_t max_routed_tokens_per_call() const noexcept override {
        return prepared_ ? chunk_cap_ * spec_.ep_size : 0U;
    }

    [[nodiscard]] MoeAdditiveOutputPlan plan_additive_output() const noexcept override {
        const bool split = spec_.ep_size > 1U && spec_.etp_size == 1U &&
               spec_.shared.kind == ops::SharedExpertKind::Unscaled &&
               spec_.epilogue == ops::MoeEpilogue::Write;
        return {split ? spec_.hidden_size : 0U};
    }

    [[nodiscard]] bool accepts_hidden_packet(std::uint32_t local_tokens = 0U) const noexcept override {
        if (!use_shared_swiglu(spec_) ||
            spec_.shared.ffn.gate_up_policy == ops::ActivationPolicy::A16Only) {
            return false;
        }
        if (local_tokens > 0U) {
            const auto max_t = static_cast<std::uint32_t>(token_range(spec_).second);
            const std::uint32_t cap =
                prepared_ ? chunk_cap_ : resolve_agrs_chunk_cap(max_t, spec_.ep_size);
            if (local_tokens > cap) { return false; }
        }
        return true;
    }

    [[nodiscard]] std::size_t workspace_bytes(const MoeTopologySpec& spec) const override {
#if NINFER_HAS_GPU
        const auto [min_t, max_t] = token_range(spec);
        const auto rtspec         = make_routing_spec(spec);
        const auto rspec          = make_routed_spec(spec);
        const std::uint32_t ccap =
            resolve_agrs_chunk_cap(static_cast<std::uint32_t>(max_t), spec.ep_size);
        const std::int32_t max_c = static_cast<std::int32_t>(ccap);
        const std::int32_t max_g = max_c * static_cast<std::int32_t>(spec.ep_size);
        const auto packet_plan   = plan_ep_packet(spec, rtspec, rspec, min_t, max_g);

        const std::size_t h_sz = static_cast<std::size_t>(spec.hidden_size);
        const std::size_t k_sz = static_cast<std::size_t>(spec.top_k);
        const std::size_t t_c  = static_cast<std::size_t>(ccap);
        const std::size_t t_g  = static_cast<std::size_t>(max_g);

        std::size_t total = 0;
        // Padding / direct-route scratch (pad_x, live_vcol, pad_vcol, pad_img_mask, pad_ids/route_ids, pad_wts/route_weights).
        total += align_up(t_c * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_c * sizeof(std::int32_t), 256U);
        total += align_up(t_c * sizeof(std::int32_t), 256U);
        total += align_up(t_c * sizeof(std::uint8_t), 256U);
        total += align_up(t_c * k_sz * sizeof(std::int32_t), 256U);
        total += align_up(t_c * k_sz * sizeof(float), 256U);
        // Packed and precomputed routes have mutually exclusive AllGather buffers.
        const auto packet_bytes = packet_plan.bytes_per_token;
        const auto packed = align_up(t_c * packet_bytes, 256U) + align_up(t_g * packet_bytes, 256U);
        const auto precomputed = align_up(t_g * h_sz * sizeof(std::uint16_t), 256U) +
                                 align_up(t_g * k_sz * sizeof(std::int32_t), 256U) +
                                 align_up(t_g * k_sz * sizeof(float), 256U);
        total += std::max(packed, precomputed);
        // Global partial + local routed + optional shared_out + shared_coeff + disjoint shared ws.
        total += align_up(t_g * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_c * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_c * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_c * sizeof(float), 256U);
        total += shared_workspace_bytes(spec, min_t, max_c);

        const std::size_t routed_ws = ops::routed_moe_workspace_capacity_bytes(
            rspec, ops::SharedExpertSpec{}, ops::ExpertSubsetKind::ReplicaGated, DType::BF16,
            ops::MoeEpilogue::Write, min_t, max_g);
        const std::size_t route_ws =
            ops::route_tokens_workspace_capacity_bytes(rtspec, min_t, max_c);
        const auto packet_ws = packet_plan.prepare_scratch_bytes;
        total += align_up(std::max({routed_ws, route_ws, packet_ws}), 256U);
        return align_up(total + 16384U, 256U);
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
        chunk_cap_                = resolve_agrs_chunk_cap(max_tokens_, spec_.ep_size);
        const auto rtspec         = make_routing_spec(spec_);
        const auto rspec          = make_routed_spec(spec_);
        const std::int32_t max_c  = static_cast<std::int32_t>(chunk_cap_);
        const std::int32_t max_g  = max_c * static_cast<std::int32_t>(spec_.ep_size);
        packet_plan_              = plan_ep_packet(spec_, rtspec, rspec, min_t, max_g);
        auto bf16_spec = rspec;
        bf16_spec.ffn.gate_up_policy = ops::ActivationPolicy::A16Only;
        uses_compressed_packet_ = !spec_.calibrated_gate_up &&
            packet_plan_.opaque_encoding_tag !=
                ops::plan_moe_token_packet(rtspec, bf16_spec, min_t, max_g).opaque_encoding_tag;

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

        // Pre-populated zero buffers & [0..chunk_cap_] count table for zero-memset ZeroSource/padding.
        const std::size_t zero_x_bytes =
            static_cast<std::size_t>(chunk_cap_) * spec_.hidden_size * sizeof(std::uint16_t);
        d_zero_x_ = DeviceBuffer(dev_id, align_up(zero_x_bytes, 256U));
        d_zero_x_.fill(0);

        const std::size_t zero_vcol_bytes =
            static_cast<std::size_t>(chunk_cap_) * sizeof(std::int32_t);
        d_zero_vcol_ = DeviceBuffer(dev_id, align_up(zero_vcol_bytes, 256U));
        d_zero_vcol_.fill(0);

        std::vector<std::int32_t> ones_vcol(chunk_cap_, 1);
        d_ones_vcol_ = DeviceBuffer(dev_id, align_up(zero_vcol_bytes, 256U));
        d_ones_vcol_.copy_from_host(ones_vcol.data(), zero_vcol_bytes);

        const std::size_t neg1_ids_elems =
            static_cast<std::size_t>(chunk_cap_) * spec_.top_k;
        std::vector<std::int32_t> neg1_host(neg1_ids_elems, -1);
        d_neg1_ids_ = DeviceBuffer(dev_id, align_up(neg1_ids_elems * sizeof(std::int32_t), 256U));
        d_neg1_ids_.copy_from_host(neg1_host.data(), neg1_ids_elems * sizeof(std::int32_t));

        const std::size_t zero_wts_bytes =
            static_cast<std::size_t>(chunk_cap_) * spec_.top_k * sizeof(float);
        d_zero_wts_ = DeviceBuffer(dev_id, align_up(zero_wts_bytes, 256U));
        d_zero_wts_.fill(0);

        std::vector<std::int32_t> counts(chunk_cap_ + 1U);
        std::iota(counts.begin(), counts.end(), 0);
        d_count_table_ = DeviceBuffer(dev_id, align_up(counts.size() * sizeof(std::int32_t), 256U));
        d_count_table_.copy_from_host(counts.data(), counts.size() * sizeof(std::int32_t));

        shared_mid_plan_     = plan_shared_mid_packet(spec_, min_t, max_c);
        use_shared_mid_pkt_  = use_shared_mid_packet(spec_, shared_mid_plan_);
        shared_ws_bytes_     = shared_workspace_bytes(spec_, min_t, max_c);
        if (spec_.shared.kind != ops::SharedExpertKind::None && spec_.device_context != nullptr) {
            shared_stream_.emplace(*spec_.device_context);
            shared_view_.emplace(spec_.device_context->borrowed_view(
                *shared_stream_, StreamDomain::Compute));
            shared_fork_ev_ = CompletionEvent(*spec_.device_context);
            shared_join_ev_ = CompletionEvent(*spec_.device_context);
        }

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
        if (uses_compressed_packet_ && input.routing_weights.has_value() &&
            (input.calibration.gate_up_scales != nullptr ||
             (input.calibration.gate_up_scalar != 0.0F &&
              input.calibration.gate_up_scalar != 1.0F))) {
            throw std::invalid_argument(
                "EpDenseAgRsMoeBackend: non-unit or device-table gate_up calibration requires "
                "MoeTopologySpec::calibrated_gate_up = true");
        }
        const std::uint32_t raw_local =
            input.hidden.data != nullptr ? static_cast<std::uint32_t>(input.hidden.ne[1]) : 0U;
        const std::uint32_t local_tokens = input.owned_count == 0U ? 0U : raw_local;
        if (const auto* split = input.split_shared_output) {
            if (!plan_additive_output().shared_width || input.epilogue != ops::MoeEpilogue::Write ||
                input.shared_coefficients || input.exec_options.aux_residual != nullptr ||
                (local_tokens && !input.shared_weights)) {
                throw std::invalid_argument("EpDenseAgRs: split requires unscaled shared Write");
            }
            if (local_tokens &&
                (split->dtype != DType::BF16 || split->ne[0] != input.hidden.ne[0] ||
                 split->ne[1] != input.hidden.ne[1] || !split->is_contiguous() ||
                 !is_device_memory(split->memory_kind) || split->device_id != exec.device_id() ||
                 split->data == output.data || split->data == input.hidden.data ||
                 output.dtype != DType::BF16 || output.data == input.hidden.data)) {
                throw std::invalid_argument("EpDenseAgRs: expected disjoint BF16 split outputs");
            }
        }
        if (local_tokens && input.hidden_packet &&
            (input.hidden_packet->tokens != input.hidden.ne[1] ||
             input.hidden_packet->k != input.hidden.ne[0])) {
            throw std::invalid_argument("EpDenseAgRs: hidden_packet must describe hidden");
        }
        const std::uint32_t slot_total =
            std::max<std::uint32_t>({1U, local_tokens, input.slot_tokens});
        if (slot_total > max_tokens_) {
            throw std::invalid_argument(
                "EpDenseAgRsMoeBackend: slot_tokens exceeds max_tokens_per_step");
        }

        for (std::uint32_t off = 0U; off < slot_total; off += chunk_cap_) {
            const std::uint32_t chunk_slot = std::min(chunk_cap_, slot_total - off);
            const std::uint32_t take_local =
                (off < local_tokens) ? std::min(chunk_slot, local_tokens - off) : 0U;
            run_chunk(input, layer_experts, output, workspace, exec, off, slot_total, chunk_slot,
                      take_local);
        }
        return MoeOverflowResult{false, 0};
#else
        (void)input; (void)layer_experts; (void)output; (void)workspace; (void)exec;
        throw std::runtime_error("EpDenseAgRsMoeBackend requires a GPU build");
#endif
    }

private:
#if NINFER_HAS_GPU
    void run_chunk(const MoeDispatchInput& input, const ExpertBankDeviceView& layer_experts,
                   Tensor& output, MemorySpan workspace, const ExecutionView& exec,
                   std::uint32_t off, std::uint32_t slot_total, std::uint32_t chunk_slot,
                   std::uint32_t take_local) {
        const auto& packet_plan = packet_plan_;
        WorkspaceArena arena(workspace);
        const auto rtspec = make_routing_spec(spec_);
        const auto rspec  = make_routed_spec(spec_);
        const ops::MoeExpertsView exp_view{layer_experts, input.calibration};
        const std::size_t col_bytes = static_cast<std::size_t>(spec_.hidden_size) * sizeof(std::uint16_t);

        const auto* view = input.eplb_view;
        void* mask = view ? static_cast<void*>(const_cast<std::uint32_t*>(view->local_replica_meta_dev))
                          : d_subset_mask_.data();
        const ops::ExpertSubset local_subset{
            view ? ops::ExpertSubsetKind::ReplicaGated : ops::ExpertSubsetKind::MaskOnes,
            make_1d_tensor(mask, DType::U32, spec_.num_global_experts, MemoryKind::Device,
                           exec.device_id()),
            view ? view->global_active_tokens_dev : nullptr,
            chunk_slot, input.ep_input_replicated ? 0U : slot_total - chunk_slot};

        // Slice chunk views for active tokens [off, off + take_local).
        Tensor x_live{};
        Tensor out_live{};
        Tensor aux_res_live{};
        const void* aux_res_ptr = nullptr;
        if (take_local > 0U) {
            const std::size_t byte_off = static_cast<std::size_t>(off) * col_bytes;
            const std::size_t byte_len = static_cast<std::size_t>(take_local) * col_bytes;
            x_live = Tensor(input.hidden.memory_span().subspan(byte_off, byte_len), DType::BF16,
                            {static_cast<std::int32_t>(spec_.hidden_size),
                             static_cast<std::int32_t>(take_local)});
            out_live = Tensor(output.memory_span().subspan(byte_off, byte_len), output.dtype,
                              {static_cast<std::int32_t>(spec_.hidden_size),
                               static_cast<std::int32_t>(take_local)});
            if (input.exec_options.aux_residual != nullptr &&
                input.exec_options.aux_residual->data != nullptr) {
                aux_res_live = Tensor(
                    input.exec_options.aux_residual->memory_span().subspan(byte_off, byte_len),
                    input.exec_options.aux_residual->dtype,
                    {static_cast<std::int32_t>(spec_.hidden_size),
                     static_cast<std::int32_t>(take_local)});
                aux_res_ptr = aux_res_live.data;
            }
        }

        const ops::TokenValidity live_val =
            (take_local > 0U)
                ? ops::slice_token_validity(input.exec_options.validity, off, take_local, arena, exec)
                : ops::TokenValidity{};

        // Build slot-sized input x_slot [H, chunk_slot] & routing options with exact inactive masking.
        Tensor x_slot{};
        ops::MoeExecOptions route_opts{};
        route_opts.global_token_offset = input.exec_options.global_token_offset + off;
        // Observe intact top-k tuples once at the source. Every later consumer sees
        // empty counters, including the replicated compute and shared expert paths.
        auto counter = input.exec_options.hit_counter;
        if (off != 0U) { counter.coact_sample_dev = nullptr; }
        if (input.ep_input_replicated && spec_.ep_rank != 0U) { counter = {}; }
        auto observe = [&](const ops::ExpertRoutes& routes) {
            ops::observe_moe_routes(static_cast<const std::int32_t*>(routes.ids.data), take_local,
                                    spec_.top_k, spec_.num_global_experts, live_val, counter, exec);
        };

        auto count_limit_tensor = [&](std::uint32_t count) {
            return Tensor(d_count_table_.span().subspan(
                              static_cast<std::size_t>(count) * sizeof(std::int32_t),
                              sizeof(std::int32_t)),
                          DType::I32, {1});
        };

        if (take_local == 0U) {
            x_slot = make_2d_tensor(d_zero_x_.data(), DType::BF16, spec_.hidden_size, chunk_slot,
                                    MemoryKind::Device, exec.device_id());
            route_opts.validity.active_limit  = count_limit_tensor(0U);
            route_opts.validity.active_offset = 0U;
        } else if (take_local == chunk_slot) {
            x_slot              = x_live;
            route_opts.validity = live_val;
        } else {
            x_slot = alloc_2d(arena, DType::BF16, spec_.hidden_size, chunk_slot);
            const auto slot = x_slot.memory_span();
            const auto live = x_live.const_memory_span();
            const auto tail = slot.subspan(live.bytes, slot.bytes - live.bytes);
            copy_bytes_async(slot.subspan(0U, live.bytes), live, exec);
            if (input.routing_weights) {
                // Router GEMM reads every column before TopK applies TokenValidity.
                // Clear only the missing columns without reading a second buffer.
                zero_device_bytes_kernel_async(tail, exec);
            } else {
                copy_bytes_async(tail, d_zero_x_.span().subspan(0U, tail.bytes), exec);
            }
            if (live_val.active_limit.data != nullptr) {
                route_opts.validity.active_limit  = live_val.active_limit;
                route_opts.validity.active_offset = live_val.active_offset;
            } else {
                route_opts.validity.active_limit  = count_limit_tensor(take_local);
                route_opts.validity.active_offset = 0U;
            }
            if (live_val.valid_columns.data != nullptr && live_val.stride_per_row > 0) {
                const auto spr = static_cast<std::uint32_t>(live_val.stride_per_row);
                if (chunk_slot % spr == 0U) {
                    const std::uint32_t pad_rows = chunk_slot / spr;
                    Tensor pad_vcol              = alloc_1d(arena, DType::I32, pad_rows);
                    copy_bytes_async(
                        pad_vcol.memory_span().subspan(0U, live_val.valid_columns.bytes()),
                        live_val.valid_columns.const_memory_span(), exec);
                    const std::size_t tail_b = pad_vcol.bytes() - live_val.valid_columns.bytes();
                    if (tail_b > 0U) {
                        copy_bytes_async(
                            pad_vcol.memory_span().subspan(live_val.valid_columns.bytes(), tail_b),
                            ConstMemorySpan{d_zero_vcol_.data(), tail_b, MemoryKind::Device,
                                            exec.device_id()},
                            exec);
                    }
                    route_opts.validity.valid_columns  = pad_vcol;
                    route_opts.validity.stride_per_row = live_val.stride_per_row;
                } else {
                    Tensor pad_vcol = alloc_1d(arena, DType::I32, chunk_slot);
                    const std::size_t live_b =
                        static_cast<std::size_t>(take_local) * sizeof(std::int32_t);
                    Tensor pad_live(pad_vcol.memory_span().subspan(0U, live_b), DType::I32,
                                    {static_cast<std::int32_t>(take_local)});
                    ops::slice_token_validity(live_val.valid_columns, live_val.stride_per_row, 0,
                                              pad_live, exec);
                    const std::size_t tail_b = pad_vcol.bytes() - live_b;
                    if (tail_b > 0U) {
                        copy_bytes_async(
                            pad_vcol.memory_span().subspan(live_b, tail_b),
                            ConstMemorySpan{d_zero_vcol_.data(), tail_b, MemoryKind::Device,
                                            exec.device_id()},
                            exec);
                    }
                    route_opts.validity.valid_columns  = pad_vcol;
                    route_opts.validity.stride_per_row = 1;
                }
            } else if (live_val.active_limit.data != nullptr) {
                // Caller supplied an active_limit AND chunk is tail-padded: intersect active_limit
                // with [0, take_local) via pre-filled ones/zeros valid_columns (zero extra kernel).
                Tensor pad_vcol = alloc_1d(arena, DType::I32, chunk_slot);
                const std::size_t live_b =
                    static_cast<std::size_t>(take_local) * sizeof(std::int32_t);
                const std::size_t tail_b = pad_vcol.bytes() - live_b;
                copy_bytes_async(pad_vcol.memory_span().subspan(0U, live_b),
                                 ConstMemorySpan{d_ones_vcol_.data(), live_b, MemoryKind::Device,
                                                 exec.device_id()},
                                 exec);
                if (tail_b > 0U) {
                    copy_bytes_async(pad_vcol.memory_span().subspan(live_b, tail_b),
                                     ConstMemorySpan{d_zero_vcol_.data(), tail_b, MemoryKind::Device,
                                                     exec.device_id()},
                                     exec);
                }
                route_opts.validity.valid_columns  = pad_vcol;
                route_opts.validity.stride_per_row = 1;
            }
        }

        const bool need_shared =
            (take_local > 0U && spec_.shared.kind != ops::SharedExpertKind::None &&
             input.shared_weights.has_value());
        const bool need_router_sh_coeff =
            (input.routing_weights.has_value() && rtspec.has_shared_gate);

        Tensor shared_coeff_slot{};
        Tensor shared_coeff_live{};
        if (need_router_sh_coeff) {
            shared_coeff_slot = alloc_1d(arena, DType::FP32, chunk_slot);
            if (take_local > 0U) {
                shared_coeff_live = Tensor(
                    shared_coeff_slot.memory_span().subspan(
                        0U, static_cast<std::size_t>(take_local) * sizeof(float)),
                    DType::FP32, {static_cast<std::int32_t>(take_local)});
            }
        } else if (need_shared && spec_.shared.kind == ops::SharedExpertKind::Scaled) {
            if (!input.shared_coefficients.has_value()) {
                throw std::invalid_argument(
                    "EpDenseAgRsMoeBackend: precomputed routes with Scaled shared require shared_coefficients");
            }
            shared_coeff_live = Tensor(
                input.shared_coefficients->memory_span().subspan(
                    static_cast<std::size_t>(off) * sizeof(float),
                    static_cast<std::size_t>(take_local) * sizeof(float)),
                DType::FP32, {static_cast<std::int32_t>(take_local)});
        }

        // Choose the collective protocol uniformly, even on ZeroSource ranks.
        const CommExecutionHint ag_hint{.graph_captured = input.graph_capture_mode,
                                        .overlap = shared_view_ ? CommOverlapMode::ConcurrentCompute
                                                                : CommOverlapMode::Exclusive};
        const bool split = input.split_shared_output != nullptr;
        Tensor shared_out{};
        MemorySpan sh_ws_span{};
        if (need_shared) {
            shared_out = split ? input.split_shared_output->slice(1, off, take_local)
                               : alloc_2d(arena, DType::BF16, spec_.hidden_size, take_local);
            sh_ws_span = arena.alloc_bytes(shared_ws_bytes_);
        }

        // The packet storage is opaque and only reusable as a whole. Chunked
        // prefill keeps using the corresponding slice of the BF16 hidden state.
        const bool direct_shared = need_shared && use_shared_swiglu(spec_);
        const bool reuse_packet = direct_shared && input.hidden_packet &&
                                  input.hidden_packet->tokens == x_live.ne[1] &&
                                  spec_.shared.ffn.gate_up_policy != ops::ActivationPolicy::A16Only;
        SharedExpertJoin shared_join(exec, shared_join_ev_);
        auto launch_shared_expert = [&]() {
            if (!need_shared) { return; }
            const auto& view = shared_view_ ? *shared_view_ : exec;
            if (shared_view_) { shared_join.fork(shared_fork_ev_, view); }
            WorkspaceArena sh_arena(sh_ws_span);
            if (direct_shared) {
                // Projection is column-local. The final consumer owns validity masking,
                // including for split output consumed by a fused residual epilogue.
                const auto& w     = *input.shared_weights;
                const auto& ffn   = spec_.shared.ffn;
                const float clamp = spec_.activation.kind == ops::MoeActivationKind::ClampedSwiGlu
                                        ? spec_.activation.clamp_limit
                                        : 0.0F;
                const bool use_mid_pkt =
                    use_shared_mid_pkt_ && (w.down.input_scale <= 0.0F || w.down.input_scale == 1.0F);
                if (use_mid_pkt) {
                    ops::ActivationPacket mid_pkt{};
                    mid_pkt.opaque_storage =
                        sh_arena.alloc_bytes(shared_mid_plan_.packet_bytes, 256U);
                    {
                        auto gsc = sh_arena.scope();
                        if (reuse_packet) {
                            ops::linear_swiglu_to_packet(*input.hidden_packet, w.gate_up,
                                                         shared_mid_plan_, mid_pkt,
                                                         ffn.gate_up_policy, sh_arena, view,
                                                         nullptr, clamp);
                        } else {
                            ops::linear_swiglu_to_packet(x_live, w.gate_up, shared_mid_plan_,
                                                         mid_pkt, ffn.gate_up_policy, sh_arena,
                                                         view, nullptr, clamp);
                        }
                    }
                    ops::linear(mid_pkt, w.down, shared_out, ffn.down_policy, sh_arena, view);
                } else {
                    auto mid = alloc_2d(sh_arena, DType::BF16, ffn.intermediate, take_local);
                    {
                        auto gsc = sh_arena.scope();
                        if (reuse_packet) {
                            ops::linear_swiglu(*input.hidden_packet, w.gate_up, mid,
                                               ffn.gate_up_policy, sh_arena, view, nullptr, clamp);
                        } else {
                            ops::linear_swiglu(x_live, w.gate_up, mid, ffn.gate_up_policy, sh_arena,
                                               view, nullptr, clamp);
                        }
                    }
                    ops::linear(mid, w.down, shared_out, ffn.down_policy, sh_arena, view);
                }
            } else {
                const auto sh = make_shared_expert_term(spec_, input, shared_coeff_live);
                ops::routed_moe(x_live, rspec, exp_view, ops::ExpertRoutes{},
                                ops::ExpertSubset{ops::ExpertSubsetKind::None, {}}, sh,
                                ops::MoeEpilogue::Write, shared_out, sh_arena, view,
                                {.validity = live_val});
            }
            shared_join.record();
        };

        // Helper to build slot-padded precomputed routes when routing_weights is absent.
        auto make_padded_pre_routes = [&]() -> ops::ExpertRoutes {
            const std::size_t id_col_b = static_cast<std::size_t>(spec_.top_k) * sizeof(std::int32_t);
            const std::size_t wt_col_b = static_cast<std::size_t>(spec_.top_k) * sizeof(float);
            if (take_local == 0U) {
                return ops::ExpertRoutes{
                    make_2d_tensor(d_neg1_ids_.data(), DType::I32, spec_.top_k, chunk_slot,
                                   MemoryKind::Device, exec.device_id()),
                    make_2d_tensor(d_zero_wts_.data(), DType::FP32, spec_.top_k, chunk_slot,
                                   MemoryKind::Device, exec.device_id()),
                };
            }
            if (!input.topk_ids.has_value() || !input.topk_weights.has_value()) {
                throw std::invalid_argument(
                    "EpDenseAgRsMoeBackend requires routing_weights or topk_ids/topk_weights");
            }
            const Tensor ids_live(
                input.topk_ids->memory_span().subspan(static_cast<std::size_t>(off) * id_col_b,
                                                      static_cast<std::size_t>(take_local) * id_col_b),
                DType::I32, {static_cast<std::int32_t>(spec_.top_k), static_cast<std::int32_t>(take_local)});
            const Tensor wts_live(
                input.topk_weights->memory_span().subspan(static_cast<std::size_t>(off) * wt_col_b,
                                                          static_cast<std::size_t>(take_local) * wt_col_b),
                DType::FP32, {static_cast<std::int32_t>(spec_.top_k), static_cast<std::int32_t>(take_local)});
            if (take_local == chunk_slot) { return ops::ExpertRoutes{ids_live, wts_live}; }

            Tensor ids_pad = alloc_2d(arena, DType::I32, spec_.top_k, chunk_slot);
            Tensor wts_pad = alloc_2d(arena, DType::FP32, spec_.top_k, chunk_slot);
            copy_bytes_async(ids_pad.memory_span().subspan(0U, ids_live.bytes()),
                             ids_live.const_memory_span(), exec);
            copy_bytes_async(
                ids_pad.memory_span().subspan(ids_live.bytes(), ids_pad.bytes() - ids_live.bytes()),
                ConstMemorySpan{d_neg1_ids_.data(), ids_pad.bytes() - ids_live.bytes(),
                                MemoryKind::Device, exec.device_id()},
                exec);
            copy_bytes_async(wts_pad.memory_span().subspan(0U, wts_live.bytes()),
                             wts_live.const_memory_span(), exec);
            copy_bytes_async(
                wts_pad.memory_span().subspan(wts_live.bytes(), wts_pad.bytes() - wts_live.bytes()),
                ConstMemorySpan{d_zero_wts_.data(), wts_pad.bytes() - wts_live.bytes(),
                                MemoryKind::Device, exec.device_id()},
                exec);
            return ops::ExpertRoutes{ids_pad, wts_pad};
        };

        // Slice and zero-pad optional routing image_token_mask to match chunk_slot.
        std::optional<ops::MoeRoutingInputs> chunk_routing;
        if (input.routing_weights.has_value()) {
            chunk_routing.emplace(*input.routing_weights);
            if (chunk_routing->image_token_mask.data != nullptr) {
                if (take_local == 0U) {
                    chunk_routing->image_token_mask = make_1d_tensor(
                        d_zero_vcol_.data(), DType::U8, chunk_slot, MemoryKind::Device,
                        exec.device_id());
                } else if (take_local == chunk_slot) {
                    chunk_routing->image_token_mask = Tensor(
                        chunk_routing->image_token_mask.memory_span().subspan(
                            static_cast<std::size_t>(off), static_cast<std::size_t>(chunk_slot)),
                        DType::U8, {static_cast<std::int32_t>(chunk_slot)});
                } else {
                    Tensor mask_slot = alloc_1d(arena, DType::U8, chunk_slot);
                    const std::size_t live_b = static_cast<std::size_t>(take_local);
                    const std::size_t tail_b = static_cast<std::size_t>(chunk_slot - take_local);
                    copy_bytes_async(mask_slot.memory_span().subspan(0U, live_b),
                                     chunk_routing->image_token_mask.const_memory_span().subspan(
                                         static_cast<std::size_t>(off), live_b),
                                     exec);
                    copy_bytes_async(mask_slot.memory_span().subspan(live_b, tail_b),
                                     ConstMemorySpan{d_zero_vcol_.data(), tail_b,
                                                     MemoryKind::Device, exec.device_id()},
                                     exec);
                    chunk_routing->image_token_mask = mask_slot;
                }
            }
        }

        // RS consumes a uniform slot on every rank. A short local output cannot hold
        // the padded suffix, so stage that slot and copy just the live prefix below.
        const bool direct_routed = split && take_local == chunk_slot;
        Tensor local_routed =
            direct_routed ? out_live : alloc_2d(arena, DType::BF16, spec_.hidden_size, chunk_slot);

        if (input.ep_input_replicated) {
            // Replicated input (single-replica TP x EP without SP): 0 AllGather, 1 AllReduce!
            if (chunk_routing.has_value()) {
                Tensor route_ids     = alloc_2d(arena, DType::I32, spec_.top_k, chunk_slot);
                Tensor route_weights = alloc_2d(arena, DType::FP32, spec_.top_k, chunk_slot);
                ops::ExpertRoutes routes{route_ids, route_weights};
                Tensor* sh_ptr = need_router_sh_coeff ? &shared_coeff_slot : nullptr;
                {
                    auto rt_scope = arena.scope();
                    ops::route_tokens(x_slot, rtspec, *chunk_routing, routes, sh_ptr, arena,
                                      exec, route_opts);
                }
                observe(routes);
                launch_shared_expert();
                {
                    auto moe_scope = arena.scope();
                    ops::routed_moe(x_slot, rspec, exp_view, routes, local_subset,
                                    ops::SharedExpertTerm{}, ops::MoeEpilogue::Write, local_routed,
                                    arena, exec, route_opts);
                }
            } else {
                const auto pre_routes = make_padded_pre_routes();
                observe(pre_routes);
                launch_shared_expert();
                ops::routed_moe(x_slot, rspec, exp_view, pre_routes, local_subset,
                                ops::SharedExpertTerm{}, ops::MoeEpilogue::Write, local_routed,
                                arena, exec, route_opts);
            }

            const std::size_t elems = static_cast<std::size_t>(spec_.hidden_size) * chunk_slot;
            MemorySpan rspan{static_cast<std::byte*>(local_routed.data),
                             elems * sizeof(std::uint16_t), local_routed.memory_kind,
                             local_routed.device_id};
            spec_.ep_group->enqueue(
                {Collective::AllReduce, DType::BF16, elems, Reduction::Sum, 0}, rspan, rspan,
                &exec);
        } else {
            // Partitioned tokens: route, gather, compute and reduce-scatter on the main stream.
            const std::uint32_t global_tokens = chunk_slot * spec_.ep_size;
            Tensor global_partial =
                alloc_2d(arena, DType::BF16, spec_.hidden_size, global_tokens);
            ops::MoeExecOptions global_opts{};
            global_opts.global_token_offset = input.exec_options.global_token_offset + off;

            if (chunk_routing.has_value()) {
                const std::size_t local_pkt_bytes =
                    static_cast<std::size_t>(chunk_slot) * packet_plan.bytes_per_token;
                const std::size_t global_pkt_bytes =
                    static_cast<std::size_t>(global_tokens) * packet_plan.bytes_per_token;

                ops::MoeTokenPacket local_pkt{};
                local_pkt.opaque_storage      = arena.alloc_bytes(local_pkt_bytes);
                local_pkt.bytes_per_token     = packet_plan.bytes_per_token;
                local_pkt.opaque_encoding_tag = packet_plan.opaque_encoding_tag;
                local_pkt.hidden              = static_cast<std::int32_t>(spec_.hidden_size);
                local_pkt.top_k               = static_cast<std::int32_t>(spec_.top_k);
                local_pkt.tokens              = static_cast<std::int32_t>(chunk_slot);

                Tensor* sh_ptr = need_router_sh_coeff ? &shared_coeff_slot : nullptr;
                // Start the packet GEMM alongside routing. For BF16, overlap the
                // input quantization with the gather instead of the router.
                const bool early_shared = reuse_packet && !need_router_sh_coeff && shared_view_;
                if (early_shared) { launch_shared_expert(); }
                ops::route_and_pack_tokens(x_slot, rtspec, *chunk_routing, packet_plan,
                                           local_pkt, sh_ptr, arena, exec, route_opts);
                ops::observe_moe_routes(local_pkt, take_local, spec_.num_global_experts, live_val,
                                        counter, exec);
                if (!early_shared) { launch_shared_expert(); }

                ops::MoeTokenPacket global_pkt{};
                global_pkt.opaque_storage      = arena.alloc_bytes(global_pkt_bytes);
                global_pkt.bytes_per_token     = packet_plan.bytes_per_token;
                global_pkt.opaque_encoding_tag = packet_plan.opaque_encoding_tag;
                global_pkt.hidden              = static_cast<std::int32_t>(spec_.hidden_size);
                global_pkt.top_k               = static_cast<std::int32_t>(spec_.top_k);
                global_pkt.tokens              = static_cast<std::int32_t>(global_tokens);

                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::U8, local_pkt_bytes, Reduction::Sum, 0},
                    local_pkt.opaque_storage, global_pkt.opaque_storage, &exec, ag_hint);

                ops::routed_moe(global_pkt, rspec, exp_view, local_subset, ops::SharedExpertTerm{},
                                ops::MoeEpilogue::Write, global_partial, arena, exec, global_opts);
            } else {
                const auto pre_routes = make_padded_pre_routes();
                observe(pre_routes);
                launch_shared_expert();

                Tensor global_x   = alloc_2d(arena, DType::BF16, spec_.hidden_size, global_tokens);
                Tensor global_ids = alloc_2d(arena, DType::I32, spec_.top_k, global_tokens);
                Tensor global_wts = alloc_2d(arena, DType::FP32, spec_.top_k, global_tokens);

                const std::size_t lx_elems =
                    static_cast<std::size_t>(spec_.hidden_size) * chunk_slot;
                const std::size_t lr_elems = static_cast<std::size_t>(spec_.top_k) * chunk_slot;

                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::BF16, lx_elems, Reduction::Sum, 0},
                    x_slot.const_memory_span(), global_x.memory_span(), &exec, ag_hint);
                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::I32, lr_elems, Reduction::Sum, 0},
                    pre_routes.ids.const_memory_span(), global_ids.memory_span(), &exec, ag_hint);
                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::FP32, lr_elems, Reduction::Sum, 0},
                    pre_routes.coefficients.const_memory_span(), global_wts.memory_span(), &exec, ag_hint);

                ops::routed_moe(global_x, rspec, exp_view,
                                ops::ExpertRoutes{global_ids, global_wts}, local_subset,
                                ops::SharedExpertTerm{}, ops::MoeEpilogue::Write, global_partial,
                                arena, exec, global_opts);
            }

            const std::size_t local_elems =
                static_cast<std::size_t>(spec_.hidden_size) * chunk_slot;
            spec_.ep_group->enqueue(
                {Collective::ReduceScatter, DType::BF16, local_elems, Reduction::Sum, 0},
                global_partial.const_memory_span(), local_routed.memory_span(), &exec);
        }

        shared_join.join();

        // ZeroSource chunk has no local outputs to reduce or write.
        if (take_local == 0U) { return; }

        // Optional 2D ETP AllReduce (fused with SharedExpert when shared_tp_group == etp_group,
        // halving ETP communication & avoiding concurrent-stream communicator calls).
        const bool fuse_shared_into_etp =
            (spec_.etp_size > 1U && spec_.etp_group != nullptr && need_shared &&
             spec_.shared_tp_group == spec_.etp_group);
        if (fuse_shared_into_etp) {
            ops::ep_add_shared_and_epilogue(local_routed.data, shared_out.data, local_routed.data,
                                            spec_.hidden_size, take_local, ops::MoeEpilogue::Write,
                                            exec, live_val, nullptr);
            const std::size_t elems = static_cast<std::size_t>(spec_.hidden_size) * take_local;
            MemorySpan rspan{static_cast<std::byte*>(local_routed.data),
                             elems * sizeof(std::uint16_t), local_routed.memory_kind,
                             local_routed.device_id};
            spec_.etp_group->enqueue(
                {Collective::AllReduce, DType::BF16, elems, Reduction::Sum, 0}, rspan, rspan,
                &exec);
            ops::ep_add_shared_and_epilogue(local_routed.data, nullptr, out_live.data,
                                            spec_.hidden_size, take_local, input.epilogue, exec,
                                            live_val, aux_res_ptr);
            return;
        }

        if (spec_.etp_size > 1U && spec_.etp_group != nullptr) {
            const std::size_t elems = static_cast<std::size_t>(spec_.hidden_size) * take_local;
            MemorySpan rspan{static_cast<std::byte*>(local_routed.data),
                             elems * sizeof(std::uint16_t), local_routed.memory_kind,
                             local_routed.device_id};
            spec_.etp_group->enqueue(
                {Collective::AllReduce, DType::BF16, elems, Reduction::Sum, 0}, rspan, rspan,
                &exec);
        }
        if (need_shared && spec_.shared_tp_group != nullptr) {
            const std::size_t sh_elems = static_cast<std::size_t>(spec_.hidden_size) * take_local;
            MemorySpan sh_span{static_cast<std::byte*>(shared_out.data),
                               sh_elems * sizeof(std::uint16_t), shared_out.memory_kind,
                               shared_out.device_id};
            spec_.shared_tp_group->enqueue(
                {Collective::AllReduce, DType::BF16, sh_elems, Reduction::Sum, 0}, sh_span,
                sh_span, &exec);
        }
        if (split) {
            if (!direct_routed) {
                copy_bytes_async(out_live.memory_span(),
                                 local_routed.const_memory_span().subspan(0, out_live.bytes()), exec);
            }
            return;
        }
        ops::ep_add_shared_and_epilogue(local_routed.data, need_shared ? shared_out.data : nullptr,
                                        out_live.data, spec_.hidden_size, take_local,
                                        input.epilogue, exec, live_val, aux_res_ptr);
    }
#endif

    MoeTopologySpec spec_;
    bool prepared_                     = false;
    std::uint32_t max_tokens_          = 1U;
    std::uint32_t chunk_cap_           = 1U;
    std::size_t shared_ws_bytes_       = 0U;
#if NINFER_HAS_GPU
    ops::MoeTokenPacketPlan packet_plan_{};
    bool uses_compressed_packet_ = false;
    ops::ActivationPacketPlan shared_mid_plan_{};
    bool use_shared_mid_pkt_     = false;
    DeviceBuffer d_subset_mask_;
    DeviceBuffer d_zero_x_;
    DeviceBuffer d_zero_vcol_;
    DeviceBuffer d_ones_vcol_;
    DeviceBuffer d_neg1_ids_;
    DeviceBuffer d_zero_wts_;
    DeviceBuffer d_count_table_;
    std::optional<DeviceStream> shared_stream_;
    std::optional<ExecutionView> shared_view_;
    CompletionEvent shared_fork_ev_;
    CompletionEvent shared_join_ev_;
#endif
};

class EpDenseAgRsMoePlugin final : public MoeBackendPlugin {
public:
    explicit EpDenseAgRsMoePlugin(int default_priority) : default_priority_(default_priority) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "ep_dense_agrs"; }

    [[nodiscard]] int priority(const MoeTopologySpec& spec) const noexcept override {
#if NINFER_HAS_GPU
        if (spec.ep_size > 1U && spec.ep_group != nullptr && spec.num_global_experts > 0U) {
            // Replicated input (single-replica TP x EP without SP): 0-AG + 1-AR strictly wins.
            return spec.ep_input_replicated ? (default_priority_ + 200) : default_priority_;
        }
#else
        (void)spec;
#endif
        return -1;
    }

    [[nodiscard]] std::unique_ptr<MoeBackend> create(const MoeTopologySpec& spec) const override {
        return std::make_unique<EpDenseAgRsMoeBackend>(spec);
    }

private:
    int default_priority_ = 100;
};

} // namespace

namespace detail {

std::shared_ptr<MoeBackendPlugin> make_ep_dense_agrs_moe_plugin(int default_priority) {
    return std::make_shared<EpDenseAgRsMoePlugin>(default_priority);
}

} // namespace detail

} // namespace ninfer::comm
