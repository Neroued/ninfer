#include "comm/moe/moe_spec_helpers.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"

#if NINFER_HAS_GPU
#include "cuda_bridge.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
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

#if NINFER_HAS_GPU
[[nodiscard]] ops::MoeTokenValidity slice_chunk_validity(const ops::MoeTokenValidity& val,
                                                         std::uint32_t offset, std::uint32_t take,
                                                         WorkspaceArena& arena,
                                                         const ExecutionView& exec) {
    if (val.valid_columns.data == nullptr || val.tokens_per_row <= 0 || take == 0U) { return {}; }
    const auto tpr = static_cast<std::uint32_t>(val.tokens_per_row);
    if (offset % tpr == 0U && take % tpr == 0U) {
        const std::uint32_t row_off = offset / tpr;
        const std::uint32_t row_cnt = take / tpr;
        const std::size_t off_bytes = static_cast<std::size_t>(row_off) * sizeof(std::int32_t);
        const std::size_t cnt_bytes = static_cast<std::size_t>(row_cnt) * sizeof(std::int32_t);
        Tensor sub(val.valid_columns.memory_span().subspan(off_bytes, cnt_bytes), DType::I32,
                   {static_cast<std::int32_t>(row_cnt)});
        return ops::MoeTokenValidity{sub, val.tokens_per_row};
    }
    Tensor local_mask = arena.alloc_tensor(DType::I32, {static_cast<std::int32_t>(take)});
    ops::slice_token_validity(val.valid_columns, val.tokens_per_row,
                              static_cast<std::int32_t>(offset), local_mask, exec);
    return ops::MoeTokenValidity{local_mask, 1};
}

struct TokenPacketPlans {
    ops::MoeTokenPacketPlan preferred;
    ops::MoeTokenPacketPlan bf16;

    TokenPacketPlans() = default;
    TokenPacketPlans(const ops::MoeRoutingSpec& routing, ops::RoutedMoeSpec consumer,
                     std::int32_t min_tokens, std::int32_t max_tokens) {
        preferred = ops::plan_moe_token_packet(routing, consumer, min_tokens, max_tokens);
        // Keep the original token for quantization after routing, once the expert is known.
        // This only constrains transport. The actual FFN keeps its projection policies.
        consumer.ffn.gate_up_policy = ops::ActivationPolicy::A16Only;
        bf16 = ops::plan_moe_token_packet(routing, consumer, min_tokens, max_tokens);
    }

    const ops::MoeTokenPacketPlan& select(const ops::ExpertActivationCalibration& cal) const {
        // Compressed NVFP4 packets always encode with unit divisor (1.0F). Preserve any
        // non-unit uniform scalar or device calibration table by transporting BF16 tokens.
        const bool non_unit_scalar = (cal.gate_up_scalar != 0.0F && cal.gate_up_scalar != 1.0F);
        return (cal.gate_up_scales != nullptr || non_unit_scalar) ? bf16 : preferred;
    }
};

// The caller may reuse the chunk's scratch on the main stream as soon as we return
// or throw, including after a partially submitted shared expert.
class SharedExpertJoin {
public:
    SharedExpertJoin(const ExecutionView& main, CompletionEvent& done) : main_(main), done_(done) {}
    SharedExpertJoin(const SharedExpertJoin&) = delete;
    SharedExpertJoin& operator=(const SharedExpertJoin&) = delete;

    void fork(CompletionEvent& ready, const ExecutionView& aux) {
        ready.record(main_);
        ready.wait(aux);
        aux_ = &aux;
    }

    void record() {
        done_.record(*aux_);
        recorded_ = true;
    }

    void join() {
        if (!aux_) { return; }
        if (!recorded_) { record(); }
        done_.wait(main_);
        aux_ = nullptr;
    }

    ~SharedExpertJoin() {
        try {
            join();
        } catch (...) {
            // Preserve the original failure. A captured stream has no eager work to drain.
            const auto stream = cuda_stream_of(*aux_);
            cudaStreamCaptureStatus capture{};
            if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
                capture == cudaStreamCaptureStatusNone) {
                (void)cudaStreamSynchronize(stream);
            }
        }
    }

private:
    const ExecutionView& main_;
    CompletionEvent& done_;
    const ExecutionView* aux_ = nullptr;
    bool recorded_ = false;
};
#endif

class EpDenseAgRsMoeBackend final : public MoeBackend {
public:
    explicit EpDenseAgRsMoeBackend(const MoeTopologySpec& spec) : spec_(spec) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "ep_dense_agrs"; }

    [[nodiscard]] std::size_t workspace_bytes(const MoeTopologySpec& spec) const override {
#if NINFER_HAS_GPU
        const auto [min_t, max_t] = token_range(spec);
        const auto rtspec         = make_routing_spec(spec);
        const auto rspec          = make_routed_spec(spec);
        const std::uint32_t ccap =
            resolve_agrs_chunk_cap(static_cast<std::uint32_t>(max_t), spec.ep_size);
        const std::int32_t max_c = static_cast<std::int32_t>(ccap);
        const std::int32_t max_g = max_c * static_cast<std::int32_t>(spec.ep_size);
        const TokenPacketPlans plans(rtspec, rspec, min_t, max_g);

        const std::size_t h_sz = static_cast<std::size_t>(spec.hidden_size);
        const std::size_t k_sz = static_cast<std::size_t>(spec.top_k);
        const std::size_t t_c  = static_cast<std::size_t>(ccap);
        const std::size_t t_g  = static_cast<std::size_t>(max_g);

        std::size_t total = 0;
        // Padding scratch (pad_x, live_vcol, pad_vcol, pad_ids, pad_wts).
        total += align_up(t_c * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(t_c * sizeof(std::int32_t), 256U);
        total += align_up(t_c * sizeof(std::int32_t), 256U);
        total += align_up(t_c * k_sz * sizeof(std::int32_t), 256U);
        total += align_up(t_c * k_sz * sizeof(float), 256U);
        // Packed and precomputed routes have mutually exclusive AllGather buffers.
        const auto packet_bytes = std::max(plans.preferred.bytes_per_token, plans.bf16.bytes_per_token);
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
        if (spec.shared.kind != ops::SharedExpertKind::None) {
            const std::size_t sh_ws = ops::routed_moe_workspace_capacity_bytes(
                rspec, spec.shared, ops::ExpertSubsetKind::None, DType::BF16,
                ops::MoeEpilogue::Write, min_t, max_c);
            total += align_up(sh_ws + 4096U, 256U);
        }

        const std::size_t routed_ws = ops::routed_moe_workspace_capacity_bytes(
            rspec, ops::SharedExpertSpec{}, ops::ExpertSubsetKind::BucketMask32, DType::BF16,
            ops::MoeEpilogue::Write, min_t, max_g);
        const std::size_t route_ws =
            ops::route_tokens_workspace_capacity_bytes(rtspec, min_t, max_c);
        const auto packet_ws = std::max(plans.preferred.prepare_scratch_bytes,
                                        plans.bf16.prepare_scratch_bytes);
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
        packet_plans_             = TokenPacketPlans(rtspec, rspec, min_t, max_g);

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

        // Pre-populated zero buffers & [0..chunk_cap_] count table for zero-memset ZeroSource/padding.
        const std::size_t zero_x_bytes =
            static_cast<std::size_t>(chunk_cap_) * spec_.hidden_size * sizeof(std::uint16_t);
        d_zero_x_ = DeviceBuffer(dev_id, align_up(zero_x_bytes, 256U));
        d_zero_x_.fill(0);

        const std::size_t zero_vcol_bytes =
            static_cast<std::size_t>(chunk_cap_) * sizeof(std::int32_t);
        d_zero_vcol_ = DeviceBuffer(dev_id, align_up(zero_vcol_bytes, 256U));
        d_zero_vcol_.fill(0);

        const std::size_t neg1_ids_elems =
            static_cast<std::size_t>(chunk_cap_) * spec_.top_k;
        std::vector<std::int32_t> neg1_host(neg1_ids_elems, -1);
        d_neg1_ids_ = DeviceBuffer(dev_id, align_up(neg1_ids_elems * sizeof(std::int32_t), 256U));
        d_neg1_ids_.copy_from_host(neg1_host.data(), neg1_ids_elems * sizeof(std::int32_t));

        const std::size_t zero_wts_bytes =
            static_cast<std::size_t>(chunk_cap_) * spec_.top_k * sizeof(float);
        d_zero_wts_ = DeviceBuffer(dev_id, align_up(zero_wts_bytes, 256U));
        d_zero_wts_.fill(0);

        std::vector<std::uint32_t> counts(chunk_cap_ + 1U);
        std::iota(counts.begin(), counts.end(), 0U);
        d_count_table_ = DeviceBuffer(dev_id, align_up(counts.size() * sizeof(std::uint32_t), 256U));
        d_count_table_.copy_from_host(counts.data(), counts.size() * sizeof(std::uint32_t));

        shared_ws_bytes_ = 0U;
        if (spec_.shared.kind != ops::SharedExpertKind::None) {
            shared_ws_bytes_ = align_up(
                ops::routed_moe_workspace_capacity_bytes(
                    rspec, spec_.shared, ops::ExpertSubsetKind::None, DType::BF16,
                    ops::MoeEpilogue::Write, min_t, max_c) +
                    4096U,
                256U);
            if (spec_.device_context != nullptr) {
                shared_stream_.emplace(*spec_.device_context);
                shared_view_.emplace(spec_.device_context->borrowed_view(
                    *shared_stream_, StreamDomain::Compute));
                shared_fork_ev_ = CompletionEvent(*spec_.device_context);
                shared_join_ev_ = CompletionEvent(*spec_.device_context);
            }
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
        const std::uint32_t raw_local =
            input.hidden.data != nullptr ? static_cast<std::uint32_t>(input.hidden.ne[1]) : 0U;
        const bool is_zero_src = (raw_local == 0U || input.owned_count == 0U ||
                                  (input.active_tokens == 0U && input.owned_count == 0U));
        const std::uint32_t local_tokens = is_zero_src ? 0U : raw_local;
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
            run_chunk(input, layer_experts, output, workspace, exec, off, chunk_slot, take_local);
        }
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
#if NINFER_HAS_GPU
    void run_chunk(const MoeDispatchInput& input, const ExpertBankDeviceView& layer_experts,
                   Tensor& output, MemorySpan workspace, const ExecutionView& exec,
                   std::uint32_t off, std::uint32_t chunk_slot, std::uint32_t take_local) {
        const auto& packet_plan = packet_plans_.select(input.calibration);
        WorkspaceArena arena(workspace);
        const auto rtspec = make_routing_spec(spec_);
        const auto rspec  = make_routed_spec(spec_);
        const ops::MoeExpertsView exp_view{layer_experts, input.calibration};
        const std::size_t col_bytes = static_cast<std::size_t>(spec_.hidden_size) * sizeof(std::uint16_t);

        Tensor d_mask_t = make_1d_tensor(d_subset_mask_.data(), DType::U32,
                                         spec_.num_global_experts, MemoryKind::Device,
                                         exec.device_id());
        const ops::ExpertSubset local_subset{subset_kind_, d_mask_t};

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

        const ops::MoeTokenValidity live_val =
            (take_local > 0U)
                ? slice_chunk_validity(input.exec_options.validity, off, take_local, arena, exec)
                : ops::MoeTokenValidity{};

        // Build slot-sized input x_slot [H, chunk_slot] & routing options with exact inactive masking.
        Tensor x_slot{};
        ops::MoeExecOptions route_opts{};
        route_opts.global_token_offset = input.exec_options.global_token_offset + off;
        route_opts.hit_counter         = input.exec_options.hit_counter;
        const auto* count_table_dev =
            reinterpret_cast<const std::uint32_t*>(d_count_table_.data());

        if (take_local == 0U) {
            x_slot = make_2d_tensor(d_zero_x_.data(), DType::BF16, spec_.hidden_size, chunk_slot,
                                    MemoryKind::Device, exec.device_id());
            route_opts.active_tokens_dev = &count_table_dev[0];
        } else if (take_local == chunk_slot) {
            x_slot              = x_live;
            route_opts.validity = live_val;
        } else {
            x_slot = alloc_2d(arena, DType::BF16, spec_.hidden_size, chunk_slot);
            copy_bytes_async(x_slot.memory_span().subspan(0U, x_live.bytes()),
                             x_live.const_memory_span(), exec);
            copy_bytes_async(x_slot.memory_span().subspan(x_live.bytes(), x_slot.bytes() - x_live.bytes()),
                             ConstMemorySpan{d_zero_x_.data(), x_slot.bytes() - x_live.bytes(),
                                             MemoryKind::Device, exec.device_id()},
                             exec);
            route_opts.active_tokens_dev = &count_table_dev[take_local];
            if (live_val.valid_columns.data != nullptr && live_val.tokens_per_row > 0) {
                const auto tpr = static_cast<std::uint32_t>(live_val.tokens_per_row);
                if (chunk_slot % tpr == 0U) {
                    const std::uint32_t pad_rows = chunk_slot / tpr;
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
                    route_opts.validity = ops::MoeTokenValidity{pad_vcol, live_val.tokens_per_row};
                } else {
                    Tensor pad_vcol = alloc_1d(arena, DType::I32, chunk_slot);
                    const std::size_t live_b =
                        static_cast<std::size_t>(take_local) * sizeof(std::int32_t);
                    Tensor pad_live(pad_vcol.memory_span().subspan(0U, live_b), DType::I32,
                                    {static_cast<std::int32_t>(take_local)});
                    ops::slice_token_validity(live_val.valid_columns, live_val.tokens_per_row, 0,
                                              pad_live, exec);
                    const std::size_t tail_b = pad_vcol.bytes() - live_b;
                    if (tail_b > 0U) {
                        copy_bytes_async(
                            pad_vcol.memory_span().subspan(live_b, tail_b),
                            ConstMemorySpan{d_zero_vcol_.data(), tail_b, MemoryKind::Device,
                                            exec.device_id()},
                            exec);
                    }
                    route_opts.validity = ops::MoeTokenValidity{pad_vcol, 1};
                }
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

        // Pre-reserve disjoint SharedExpert output & workspace BEFORE main-stream collective scopes.
        Tensor shared_out{};
        MemorySpan sh_ws_span{};
        if (need_shared) {
            shared_out = alloc_2d(arena, DType::BF16, spec_.hidden_size, take_local);
            sh_ws_span = arena.alloc_bytes(shared_ws_bytes_);
        }

        SharedExpertJoin shared_join(exec, shared_join_ev_);
        auto launch_shared_expert = [&]() {
            if (!need_shared) { return; }
            ops::SharedExpertTerm sh{};
            sh.kind    = spec_.shared.kind;
            sh.weights = *input.shared_weights;
            if (shared_coeff_live.data != nullptr) { sh.coefficients = shared_coeff_live; }
            ops::MoeExecOptions sh_opts{};
            sh_opts.validity = live_val;
            WorkspaceArena sh_arena(sh_ws_span);
            if (shared_view_.has_value()) {
                const ExecutionView& sh_view = *shared_view_;
                shared_join.fork(shared_fork_ev_, sh_view);
                ops::routed_moe(x_live, rspec, exp_view, ops::ExpertRoutes{},
                                ops::ExpertSubset{ops::ExpertSubsetKind::None, {}}, sh,
                                ops::MoeEpilogue::Write, shared_out, sh_arena, sh_view, sh_opts);
                shared_join.record();
            } else {
                ops::routed_moe(x_live, rspec, exp_view, ops::ExpertRoutes{},
                                ops::ExpertSubset{ops::ExpertSubsetKind::None, {}}, sh,
                                ops::MoeEpilogue::Write, shared_out, sh_arena, exec, sh_opts);
            }
        };

        // Helper to build slot-padded precomputed routes when routing_weights is absent.
        auto make_padded_pre_routes = [&]() -> ops::ExpertRoutes {
            if (!input.topk_ids.has_value() || !input.topk_weights.has_value()) {
                throw std::invalid_argument(
                    "EpDenseAgRsMoeBackend requires routing_weights or topk_ids/topk_weights");
            }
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

        Tensor local_routed = alloc_2d(arena, DType::BF16, spec_.hidden_size, chunk_slot);

        if (input.ep_input_replicated) {
            // Replicated input (single-replica TP x EP without SP/ADP): 0 AllGather, 1 AllReduce!
            if (input.routing_weights.has_value()) {
                const std::size_t pkt_bytes =
                    static_cast<std::size_t>(chunk_slot) * packet_plan.bytes_per_token;
                ops::MoeTokenPacket local_pkt{};
                local_pkt.opaque_storage      = arena.alloc_bytes(pkt_bytes);
                local_pkt.bytes_per_token     = packet_plan.bytes_per_token;
                local_pkt.opaque_encoding_tag = packet_plan.opaque_encoding_tag;
                local_pkt.hidden              = static_cast<std::int32_t>(spec_.hidden_size);
                local_pkt.top_k               = static_cast<std::int32_t>(spec_.top_k);
                local_pkt.tokens              = static_cast<std::int32_t>(chunk_slot);
                Tensor* sh_ptr                = need_router_sh_coeff ? &shared_coeff_slot : nullptr;
                ops::route_and_pack_tokens(x_slot, rtspec, *input.routing_weights, packet_plan,
                                           local_pkt, sh_ptr, arena, exec, route_opts);
                launch_shared_expert();
                ops::routed_moe(local_pkt, rspec, exp_view, local_subset, ops::SharedExpertTerm{},
                                ops::MoeEpilogue::Write, local_routed, arena, exec, route_opts);
            } else {
                const auto pre_routes = make_padded_pre_routes();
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
            // Partitioned tokens: Route -> (SharedExpert || AllGather -> RoutedMoE -> ReduceScatter).
            const std::uint32_t global_tokens = chunk_slot * spec_.ep_size;
            Tensor global_partial =
                alloc_2d(arena, DType::BF16, spec_.hidden_size, global_tokens);
            ops::MoeExecOptions global_opts{};
            global_opts.global_token_offset = input.exec_options.global_token_offset + off;
            global_opts.hit_counter         = input.exec_options.hit_counter;

            if (input.routing_weights.has_value()) {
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
                ops::route_and_pack_tokens(x_slot, rtspec, *input.routing_weights, packet_plan,
                                           local_pkt, sh_ptr, arena, exec, route_opts);
                // Fork SharedExpert on aux stream right after routing produces shared_coeff!
                launch_shared_expert();

                ops::MoeTokenPacket global_pkt{};
                global_pkt.opaque_storage      = arena.alloc_bytes(global_pkt_bytes);
                global_pkt.bytes_per_token     = packet_plan.bytes_per_token;
                global_pkt.opaque_encoding_tag = packet_plan.opaque_encoding_tag;
                global_pkt.hidden              = static_cast<std::int32_t>(spec_.hidden_size);
                global_pkt.top_k               = static_cast<std::int32_t>(spec_.top_k);
                global_pkt.tokens              = static_cast<std::int32_t>(global_tokens);

                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::U8, local_pkt_bytes, Reduction::Sum, 0},
                    local_pkt.opaque_storage, global_pkt.opaque_storage, &exec);

                ops::routed_moe(global_pkt, rspec, exp_view, local_subset, ops::SharedExpertTerm{},
                                ops::MoeEpilogue::Write, global_partial, arena, exec, global_opts);
            } else {
                const auto pre_routes = make_padded_pre_routes();
                launch_shared_expert();

                Tensor global_x   = alloc_2d(arena, DType::BF16, spec_.hidden_size, global_tokens);
                Tensor global_ids = alloc_2d(arena, DType::I32, spec_.top_k, global_tokens);
                Tensor global_wts = alloc_2d(arena, DType::FP32, spec_.top_k, global_tokens);

                const std::size_t lx_elems =
                    static_cast<std::size_t>(spec_.hidden_size) * chunk_slot;
                const std::size_t lr_elems = static_cast<std::size_t>(spec_.top_k) * chunk_slot;

                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::BF16, lx_elems, Reduction::Sum, 0},
                    x_slot.const_memory_span(), global_x.memory_span(), &exec);
                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::I32, lr_elems, Reduction::Sum, 0},
                    pre_routes.ids.const_memory_span(), global_ids.memory_span(), &exec);
                spec_.ep_group->enqueue(
                    {Collective::AllGather, DType::FP32, lr_elems, Reduction::Sum, 0},
                    pre_routes.coefficients.const_memory_span(), global_wts.memory_span(), &exec);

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
    ops::ExpertSubsetKind subset_kind_ = ops::ExpertSubsetKind::MaskOnes;
#if NINFER_HAS_GPU
    TokenPacketPlans packet_plans_;
    DeviceBuffer d_subset_mask_;
    PinnedHostBuffer h_mask_stage_;
    DeviceBuffer d_zero_x_;
    DeviceBuffer d_zero_vcol_;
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
            // Replicated input (single-replica TP x EP without SP/ADP): 0-AG + 1-AR strictly wins.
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

std::shared_ptr<MoeBackendPlugin> make_ep_dense_agrs_moe_plugin(int default_priority) {
    return std::make_shared<EpDenseAgRsMoePlugin>(default_priority);
}

} // namespace ninfer::comm
