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
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::comm {
namespace {

using namespace moe_detail;

class EpVarlenA2aMoeBackend final : public MoeBackend {
public:
    explicit EpVarlenA2aMoeBackend(const MoeTopologySpec& spec) : spec_(spec) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "ep_varlen_a2a"; }

    [[nodiscard]] std::size_t workspace_bytes(const MoeTopologySpec& spec) const override {
#if NINFER_HAS_GPU
        const auto [min_t, max_t] = token_range(spec);
        const std::uint32_t max_u = static_cast<std::uint32_t>(max_t);
        const std::uint32_t rcap =
            spec.max_ep_recv_tokens > 0U ? spec.max_ep_recv_tokens : (max_u * spec.ep_size);
        const auto rtspec = make_routing_spec(spec);
        const auto rspec  = make_routed_spec(spec);

        const std::size_t h_sz = static_cast<std::size_t>(spec.hidden_size);
        const std::size_t k_sz = static_cast<std::size_t>(spec.top_k);
        const std::size_t p_sz = static_cast<std::size_t>(spec.ep_size);

        std::size_t total = 0;
        // Routing outputs + shared coeff + shared_out + shared sub-workspace (non-overlapping for stream overlap).
        total += align_up(static_cast<std::size_t>(max_u) * k_sz * sizeof(std::int32_t), 256U);
        total += align_up(static_cast<std::size_t>(max_u) * k_sz * sizeof(float), 256U);
        total += align_up(static_cast<std::size_t>(max_u) * sizeof(float), 256U);
        total += align_up(static_cast<std::size_t>(max_u) * h_sz * sizeof(std::uint16_t), 256U);
        if (spec.shared.kind != ops::SharedExpertKind::None) {
            const std::size_t sh_ws = ops::routed_moe_workspace_capacity_bytes(
                rspec, spec.shared, ops::ExpertSubsetKind::None, DType::BF16,
                ops::MoeEpilogue::Write, min_t, max_t);
            total += align_up(sh_ws + 4096U, 256U);
        }
        // Dispatch index tables: peer_token_index + unique_to_token.
        total += align_up(p_sz * max_u * sizeof(std::int32_t), 256U);
        total += align_up(p_sz * max_u * sizeof(std::int32_t), 256U);
        // Unpack buffers: token_route_cursor + x_recv_bf16 + recv_route_ids + recv_route_weights + local_partial_bf16.
        total += align_up(static_cast<std::size_t>(rcap) * sizeof(std::uint32_t), 256U);
        total += align_up(static_cast<std::size_t>(rcap) * h_sz * sizeof(std::uint16_t), 256U);
        total += align_up(static_cast<std::size_t>(rcap) * k_sz * sizeof(std::int32_t), 256U);
        total += align_up(static_cast<std::size_t>(rcap) * k_sz * sizeof(float), 256U);
        // local_partial resides in combine_send_win_ (zero extra workspace).
        // Optional replicated-input / ETP staging buffer.
        total += align_up(static_cast<std::size_t>(max_u) * h_sz * sizeof(std::uint16_t), 256U);

        const std::size_t route_ws =
            ops::route_tokens_workspace_capacity_bytes(rtspec, min_t, max_t);
        const std::size_t routed_ws = ops::routed_moe_workspace_capacity_bytes(
            rspec, ops::SharedExpertSpec{}, ops::ExpertSubsetKind::All, DType::BF16,
            ops::MoeEpilogue::Write, 1, static_cast<std::int32_t>(std::max<std::uint32_t>(1U, rcap)));
        total += align_up(std::max(route_ws, routed_ws), 256U);
        return align_up(total + 8192U, 256U);
#else
        (void)spec;
        return 0;
#endif
    }

    void prepare(const MoeTopologySpec& spec) override {
#if NINFER_HAS_GPU
        if (spec.ep_size <= 1U || spec.ep_group == nullptr) {
            throw std::invalid_argument("EpVarlenA2aMoeBackend requires ep_size > 1 and ep_group");
        }
        if (spec.ep_rank >= spec.ep_size) {
            throw std::invalid_argument("EpVarlenA2aMoeBackend: ep_rank >= ep_size");
        }
        if (spec.etp_size > 1U && spec.etp_group == nullptr) {
            throw std::invalid_argument("EpVarlenA2aMoeBackend requires etp_group when etp_size > 1");
        }
        if (spec.hidden_size == 0U || spec.num_global_experts == 0U || spec.top_k == 0U) {
            throw std::invalid_argument("EpVarlenA2aMoeBackend: invalid MoE geometry");
        }
        spec_ = spec;

        const auto [min_t, max_t] = token_range(spec_);
        max_tokens_               = static_cast<std::uint32_t>(max_t);
        recv_cap_                 = spec_.max_ep_recv_tokens > 0U ? spec_.max_ep_recv_tokens
                                                                  : (max_tokens_ * spec_.ep_size);
        meta_layout_              = ops::plan_ep_dispatch_meta(spec_.ep_size);

        const std::size_t tok_wire  = ops::ep_wire_token_bytes(spec_.hidden_size, spec_.ep_wire_format);
        const std::size_t disp_peer =
            sizeof(ops::EpWireHeader) +
            ops::ep_align16(static_cast<std::size_t>(max_tokens_) * tok_wire) +
            ops::ep_align16(static_cast<std::size_t>(max_tokens_) * spec_.top_k *
                            sizeof(ops::EpWireRoute));
        const std::size_t comb_peer =
            static_cast<std::size_t>(max_tokens_) * spec_.hidden_size * sizeof(std::uint16_t);
        peer_stride_ = align_up(std::max<std::size_t>({disp_peer, comb_peer, 256U}), 256U);

        const std::int32_t dev_id =
            spec_.device_context != nullptr ? spec_.device_context->device_id() : 0;
        const std::size_t total_wire = static_cast<std::size_t>(spec_.ep_size) * peer_stride_;

        const std::size_t combine_send_bytes =
            align_up(static_cast<std::size_t>(recv_cap_) * spec_.hidden_size * sizeof(std::uint16_t),
                     256U);
        dispatch_send_win_ = OwnedSymmetricWindow(*spec_.ep_group, total_wire, dev_id);
        dispatch_recv_win_ = OwnedSymmetricWindow(*spec_.ep_group, total_wire, dev_id);
        combine_send_win_  = OwnedSymmetricWindow(*spec_.ep_group, combine_send_bytes, dev_id);
        combine_recv_win_  = OwnedSymmetricWindow(*spec_.ep_group, total_wire, dev_id);

        meta_buf_ = DeviceBuffer(dev_id, meta_layout_.total_bytes);
        meta_buf_.fill(0);
        meta_view_ = ops::bind_ep_dispatch_meta(meta_buf_.data(), meta_layout_);

        // Default contiguous owner map matching model_contract::ExpertSharded.
        const auto default_owners = make_default_ep_owners(spec_.num_global_experts, spec_.ep_size);
        const std::size_t owner_bytes =
            static_cast<std::size_t>(spec_.num_global_experts) * sizeof(std::int32_t);
        d_primary_owner_ = DeviceBuffer(dev_id, align_up(owner_bytes, 256U));
        d_primary_owner_.copy_from_host(default_owners.data(), owner_bytes);
        h_eplb_stage_    = PinnedHostBuffer(align_up(owner_bytes, 256U));
        h_overflow_host_ = PinnedHostBuffer(256U);
        has_multi_replica_ = false;

        shared_ws_bytes_ = 0U;
        if (spec_.shared.kind != ops::SharedExpertKind::None) {
            const auto rspec = make_routed_spec(spec_);
            shared_ws_bytes_ = align_up(
                ops::routed_moe_workspace_capacity_bytes(
                    rspec, spec_.shared, ops::ExpertSubsetKind::None, DType::BF16,
                    ops::MoeEpilogue::Write, min_t, max_t) +
                    4096U,
                256U);
        }

        if (spec_.device_context != nullptr) {
            overflow_event_ = CompletionEvent(*spec_.device_context);
            if (spec_.shared.kind != ops::SharedExpertKind::None) {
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
        throw std::runtime_error("EpVarlenA2aMoeBackend requires a GPU build");
#endif
    }

    MoeOverflowResult dispatch_and_compute(const MoeDispatchInput& input,
                                           const ExpertBankDeviceView& layer_experts, Tensor output,
                                           MemorySpan workspace,
                                           const ExecutionView& exec) override {
#if NINFER_HAS_GPU
        if (!prepared_) {
            throw std::logic_error("EpVarlenA2aMoeBackend::dispatch_and_compute before prepare()");
        }
        const std::uint32_t local_tokens =
            input.hidden.data != nullptr ? static_cast<std::uint32_t>(input.hidden.ne[1]) : 0U;
        if (local_tokens > max_tokens_) {
            throw std::invalid_argument("EpVarlenA2aMoeBackend: local_tokens exceeds max_tokens_per_step");
        }

        std::uint32_t owned_begin = input.owned_begin;
        std::uint32_t owned_count = input.owned_count;
        if (input.ep_input_replicated && owned_count == UINT32_MAX) {
            const auto [b, c] = partition_replicated_tokens(local_tokens, spec_.ep_rank, spec_.ep_size);
            owned_begin       = b;
            owned_count       = c;
        } else if (owned_count == UINT32_MAX) {
            owned_count = local_tokens >= owned_begin ? (local_tokens - owned_begin) : 0U;
        }
        if (owned_count > 0U && owned_begin + owned_count > local_tokens) {
            throw std::invalid_argument("EpVarlenA2aMoeBackend: owned range exceeds local_tokens");
        }

        WorkspaceArena arena(workspace);
        const auto rtspec = make_routing_spec(spec_);
        const auto rspec  = make_routed_spec(spec_);
        const ops::MoeExpertsView exp_view{layer_experts, input.calibration};

        // 1. Route local tokens (skipped cleanly on ZeroSource when local_tokens == 0 or owned_count == 0
        //    and no replicated shared expert needs routing coefficients).
        const bool need_shared =
            (spec_.shared.kind != ops::SharedExpertKind::None && input.shared_weights.has_value() &&
             local_tokens > 0U && (owned_count > 0U || input.ep_input_replicated));
        const bool need_routes = (owned_count > 0U) ||
                                 (need_shared && spec_.shared.kind == ops::SharedExpertKind::Scaled &&
                                  !input.shared_coefficients.has_value());

        ops::ExpertRoutes routes{};
        Tensor shared_coeff{};
        if (need_routes) {
            if (input.routing_weights.has_value()) {
                routes.ids          = alloc_2d(arena, DType::I32, spec_.top_k, local_tokens);
                routes.coefficients = alloc_2d(arena, DType::FP32, spec_.top_k, local_tokens);
                Tensor* sh_ptr      = nullptr;
                if (spec_.shared.kind == ops::SharedExpertKind::Scaled) {
                    shared_coeff = alloc_1d(arena, DType::FP32, local_tokens);
                    sh_ptr       = &shared_coeff;
                }
                ops::route_tokens(input.hidden, rtspec, *input.routing_weights, routes, sh_ptr,
                                  arena, exec, input.exec_options);
            } else {
                if (owned_count > 0U &&
                    (!input.topk_ids.has_value() || !input.topk_weights.has_value())) {
                    throw std::invalid_argument(
                        "EpVarlenA2aMoeBackend requires routing_weights or topk_ids/topk_weights");
                }
                if (input.topk_ids.has_value()) { routes.ids = *input.topk_ids; }
                if (input.topk_weights.has_value()) { routes.coefficients = *input.topk_weights; }
                if (input.shared_coefficients.has_value()) {
                    shared_coeff = *input.shared_coefficients;
                }
            }
        } else if (input.shared_coefficients.has_value()) {
            shared_coeff = *input.shared_coefficients;
        }

        // 2. Launch SharedExpert on secondary stream overlapped with Dispatch A2A (or inline if no aux stream).
        Tensor shared_out{};
        SharedExpertJoin shared_join(exec, shared_join_ev_);
        if (need_shared) {
            shared_out = alloc_2d(arena, DType::BF16, spec_.hidden_size, local_tokens);
            ops::SharedExpertTerm sh{};
            sh.kind           = spec_.shared.kind;
            sh.weights        = *input.shared_weights;
            sh.gate_up_policy = spec_.shared.ffn.gate_up_policy;
            sh.down_policy    = spec_.shared.ffn.down_policy;
            if (shared_coeff.data != nullptr) { sh.coefficients = shared_coeff; }
            auto sh_opts         = input.exec_options;
            sh_opts.aux_residual = nullptr;

            MemorySpan sh_ws_span = arena.alloc_bytes(shared_ws_bytes_);
            WorkspaceArena sh_arena(sh_ws_span);

            if (shared_view_.has_value()) {
                const ExecutionView& sh_view = *shared_view_;
                shared_join.fork(shared_fork_ev_, sh_view);
                ops::routed_moe(input.hidden, rspec, exp_view, routes,
                                ops::ExpertSubset{ops::ExpertSubsetKind::None, {}}, sh,
                                ops::MoeEpilogue::Write, shared_out, sh_arena, sh_view, sh_opts);
                shared_join.record();
            } else {
                ops::routed_moe(input.hidden, rspec, exp_view, routes,
                                ops::ExpertSubset{ops::ExpertSubsetKind::None, {}}, sh,
                                ops::MoeEpilogue::Write, shared_out, sh_arena, exec, sh_opts);
            }
        }

        // 3. Prepare device-driven dispatch packets (handles owned_count == 0 ZeroSource safely).
        std::int32_t* peer_token_idx = nullptr;
        std::int32_t* unique_to_tok  = nullptr;
        if (owned_count > 0U) {
            const std::size_t idx_bytes =
                static_cast<std::size_t>(spec_.ep_size) * owned_count * sizeof(std::int32_t);
            peer_token_idx = reinterpret_cast<std::int32_t*>(arena.alloc_bytes(idx_bytes).data);
            unique_to_tok  = reinterpret_cast<std::int32_t*>(arena.alloc_bytes(idx_bytes).data);
        }

        ops::EpOwnerMap owner_map{};
        owner_map.primary_owner = reinterpret_cast<const std::int32_t*>(d_primary_owner_.data());
        if (has_multi_replica_) {
            owner_map.replica_offsets =
                reinterpret_cast<const std::uint32_t*>(d_replica_offsets_.data());
            owner_map.replica_peers =
                reinterpret_cast<const std::int32_t*>(d_replica_peers_.data());
        }
        owner_map.global_token_offset = input.exec_options.global_token_offset;

        ops::ep_prepare_dispatch(
            owned_count > 0U ? input.hidden.data : nullptr,
            owned_count > 0U ? static_cast<const std::int32_t*>(routes.ids.data) : nullptr,
            owned_count > 0U ? static_cast<const float*>(routes.coefficients.data) : nullptr,
            owner_map, peer_token_idx, unique_to_tok, dispatch_send_win_.data(),
            dispatch_recv_win_.data(), peer_stride_, meta_view_, spec_.hidden_size, owned_begin,
            owned_count, spec_.top_k, spec_.ep_rank, exec, spec_.ep_wire_format);

        // 4. Dispatch Variable All-to-All across ep_group.
        DeviceVarlenAllToAll dispatch_desc{};
        dispatch_desc.send_base              = dispatch_send_win_.data();
        dispatch_desc.recv_base              = dispatch_recv_win_.data();
        dispatch_desc.send_bytes_dev         = meta_view_.dispatch_send_bytes;
        dispatch_desc.recv_bytes_dev         = meta_view_.dispatch_recv_bytes;
        dispatch_desc.send_peer_stride       = peer_stride_;
        dispatch_desc.recv_peer_stride       = peer_stride_;
        dispatch_desc.max_peer_send_bytes    = peer_stride_;
        dispatch_desc.max_peer_receive_bytes = peer_stride_;
        spec_.ep_group->variable_all_to_all(dispatch_desc, &exec);

        // 5. Unpack received tokens & routes into contiguous [H, recv_cap] buffer with live_recv_tokens.
        auto* tok_route_cursor = reinterpret_cast<std::uint32_t*>(
            arena.alloc_bytes(static_cast<std::size_t>(recv_cap_) * sizeof(std::uint32_t)).data);
        Tensor x_recv = alloc_2d(arena, DType::BF16, spec_.hidden_size, recv_cap_);
        Tensor recv_ids = alloc_2d(arena, DType::I32, spec_.top_k, recv_cap_);
        Tensor recv_wts = alloc_2d(arena, DType::FP32, spec_.top_k, recv_cap_);

        ops::ep_unpack_recv(dispatch_recv_win_.data(), peer_stride_, meta_view_, spec_.hidden_size,
                            spec_.top_k, recv_cap_, tok_route_cursor, x_recv.data,
                            static_cast<std::int32_t*>(recv_ids.data),
                            static_cast<float*>(recv_wts.data), exec, spec_.ep_wire_format);

        // 6. Execute locally owned routed experts directly into combine_send_win_ (zero repack copy!).
        Tensor local_partial = make_2d_tensor(combine_send_win_.data(), DType::BF16,
                                              spec_.hidden_size, recv_cap_, MemoryKind::Device,
                                              exec.device_id());
        ops::MoeExecOptions routed_opts{};
        routed_opts.active_tokens_dev   = meta_view_.live_recv_tokens;
        routed_opts.global_token_offset = input.exec_options.global_token_offset;
        routed_opts.hit_counter         = input.exec_options.hit_counter;

        ops::routed_moe(x_recv, rspec, exp_view, ops::ExpertRoutes{recv_ids, recv_wts},
                        ops::ExpertSubset{ops::ExpertSubsetKind::All, {}}, ops::SharedExpertTerm{},
                        ops::MoeEpilogue::Write, local_partial, arena, exec, routed_opts);

        // 7. Combine Variable All-to-All directly from combine_send_win_ (symmetric window!).
        DeviceVarlenAllToAll combine_desc{};
        combine_desc.send_base              = combine_send_win_.data();
        combine_desc.recv_base              = combine_recv_win_.data();
        combine_desc.send_offsets_dev       = meta_view_.combine_send_offsets;
        combine_desc.send_bytes_dev         = meta_view_.combine_send_bytes;
        combine_desc.recv_bytes_dev         = meta_view_.combine_recv_bytes;
        combine_desc.recv_peer_stride       = peer_stride_;
        combine_desc.max_peer_send_bytes    = peer_stride_;
        combine_desc.max_peer_receive_bytes = peer_stride_;
        spec_.ep_group->variable_all_to_all(combine_desc, &exec);

        shared_join.join();

        // 8. Combine local + remote partials, run tight [H, local_tokens] ETP/Shared AllReduce
        //    (fusing routed + shared into ONE single ETP AllReduce when shared_tp_group == etp_group),
        //    and apply final epilogue.
        if (local_tokens > 0U) {
            const void* aux_ptr =
                input.exec_options.aux_residual ? input.exec_options.aux_residual->data : nullptr;
            const bool has_etp = (spec_.etp_size > 1U && spec_.etp_group != nullptr);
            const bool fuse_shared_into_etp =
                (has_etp && need_shared && spec_.shared_tp_group == spec_.etp_group);
            const bool separate_shared_ar =
                (need_shared && spec_.shared_tp_group != nullptr && !fuse_shared_into_etp);
            if (separate_shared_ar) {
                const std::size_t sh_elems =
                    static_cast<std::size_t>(spec_.hidden_size) * local_tokens;
                MemorySpan sh_span{static_cast<std::byte*>(shared_out.data),
                                   sh_elems * sizeof(std::uint16_t), shared_out.memory_kind,
                                   shared_out.device_id};
                spec_.shared_tp_group->enqueue(
                    {Collective::AllReduce, DType::BF16, sh_elems, Reduction::Sum, 0}, sh_span,
                    sh_span, &exec);
            }

            if (input.ep_input_replicated || has_etp) {
                Tensor routed_full =
                    alloc_2d(arena, DType::BF16, spec_.hidden_size, local_tokens);
                const void* inline_sh =
                    (!input.ep_input_replicated && fuse_shared_into_etp) ? shared_out.data : nullptr;
                ops::ep_combine_outputs(inline_sh, local_partial.data, meta_view_,
                                        combine_recv_win_.data(), peer_stride_, peer_token_idx,
                                        routed_full.data, spec_.hidden_size, local_tokens,
                                        owned_begin, owned_count, spec_.ep_rank,
                                        ops::MoeEpilogue::Write, exec, input.exec_options.validity,
                                        nullptr);
                const std::size_t elems =
                    static_cast<std::size_t>(spec_.hidden_size) * local_tokens;
                MemorySpan rspan{static_cast<std::byte*>(routed_full.data),
                                 elems * sizeof(std::uint16_t), routed_full.memory_kind,
                                 routed_full.device_id};
                if (input.ep_input_replicated) {
                    spec_.ep_group->enqueue(
                        {Collective::AllReduce, DType::BF16, elems, Reduction::Sum, 0}, rspan,
                        rspan, &exec);
                    if (fuse_shared_into_etp) {
                        ops::ep_add_shared_and_epilogue(
                            routed_full.data, shared_out.data, routed_full.data, spec_.hidden_size,
                            local_tokens, ops::MoeEpilogue::Write, exec,
                            input.exec_options.validity, nullptr);
                    }
                }
                if (has_etp) {
                    spec_.etp_group->enqueue(
                        {Collective::AllReduce, DType::BF16, elems, Reduction::Sum, 0}, rspan,
                        rspan, &exec);
                }
                const void* final_sh =
                    (need_shared && !fuse_shared_into_etp) ? shared_out.data : nullptr;
                ops::ep_add_shared_and_epilogue(
                    routed_full.data, final_sh, output.data, spec_.hidden_size, local_tokens,
                    input.epilogue, exec, input.exec_options.validity, aux_ptr);
            } else {
                ops::ep_combine_outputs(need_shared ? shared_out.data : nullptr,
                                        local_partial.data, meta_view_, combine_recv_win_.data(),
                                        peer_stride_, peer_token_idx, output.data,
                                        spec_.hidden_size, local_tokens, owned_begin, owned_count,
                                        spec_.ep_rank, input.epilogue, exec,
                                        input.exec_options.validity, aux_ptr);
            }
        }

        // Only perform eager overflow readback if caller explicitly chose tight recv_cap_ < ep_size * max_tokens_.
        if (!input.graph_capture_mode && recv_cap_ < max_tokens_ * spec_.ep_size) {
            return check_last_overflow(exec);
        }
        return MoeOverflowResult{false, 0};
#else
        (void)input; (void)layer_experts; (void)output; (void)workspace; (void)exec;
        throw std::runtime_error("EpVarlenA2aMoeBackend requires a GPU build");
#endif
    }

    void update_eplb(const MoeEplbTable& table, const ExecutionView& exec) override {
#if NINFER_HAS_GPU
        if (!prepared_) {
            throw std::logic_error("EpVarlenA2aMoeBackend::update_eplb before prepare()");
        }
        if (table.num_global_experts != spec_.num_global_experts ||
            table.logical_to_ep_ranks.size() != spec_.num_global_experts) {
            throw std::invalid_argument("EpVarlenA2aMoeBackend::update_eplb expert count mismatch");
        }
        const std::uint32_t E = spec_.num_global_experts;
        std::vector<std::int32_t> primary(E, 0);
        std::vector<std::uint32_t> offsets(E + 1U, 0U);
        std::vector<std::int32_t> peers;
        bool multi = false;

        for (std::uint32_t e = 0; e < E; ++e) {
            const auto& r = table.logical_to_ep_ranks[e];
            if (r.empty()) {
                throw std::invalid_argument("EpVarlenA2aMoeBackend::update_eplb empty owner list");
            }
            if (r.size() > 1U) { multi = true; }
            for (std::uint32_t p : r) {
                if (p >= spec_.ep_size) {
                    throw std::invalid_argument("EpVarlenA2aMoeBackend::update_eplb rank out of range");
                }
                peers.push_back(static_cast<std::int32_t>(p));
            }
            primary[e]     = static_cast<std::int32_t>(r[0]);
            offsets[e + 1] = static_cast<std::uint32_t>(peers.size());
        }

        const std::size_t primary_bytes = static_cast<std::size_t>(E) * sizeof(std::int32_t);
        const std::size_t off_bytes     = static_cast<std::size_t>(E + 1U) * sizeof(std::uint32_t);
        const std::size_t peer_bytes    = peers.size() * sizeof(std::int32_t);
        const std::size_t need_stage =
            align_up(primary_bytes, 64U) + align_up(off_bytes, 64U) + align_up(peer_bytes, 64U);
        if (h_eplb_stage_.size() < need_stage) {
            h_eplb_stage_ = PinnedHostBuffer(align_up(need_stage, 256U));
        }

        const std::size_t off_pos  = align_up(primary_bytes, 64U);
        const std::size_t peer_pos = off_pos + align_up(off_bytes, 64U);
        std::memcpy(h_eplb_stage_.data(), primary.data(), primary_bytes);

        copy_bytes_async(
            MemorySpan{d_primary_owner_.data(), primary_bytes, MemoryKind::Device, exec.device_id()},
            ConstMemorySpan{h_eplb_stage_.data(), primary_bytes, MemoryKind::HostPinned, -1}, exec);

        if (multi) {
            if (d_replica_offsets_.size() < off_bytes) {
                d_replica_offsets_ = DeviceBuffer(exec.device_id(), align_up(off_bytes, 256U));
            }
            if (d_replica_peers_.size() < peer_bytes) {
                d_replica_peers_ = DeviceBuffer(exec.device_id(), align_up(peer_bytes, 256U));
            }
            std::memcpy(h_eplb_stage_.data() + off_pos, offsets.data(), off_bytes);
            std::memcpy(h_eplb_stage_.data() + peer_pos, peers.data(), peer_bytes);
            copy_bytes_async(
                MemorySpan{d_replica_offsets_.data(), off_bytes, MemoryKind::Device, exec.device_id()},
                ConstMemorySpan{h_eplb_stage_.data() + off_pos, off_bytes, MemoryKind::HostPinned, -1},
                exec);
            copy_bytes_async(
                MemorySpan{d_replica_peers_.data(), peer_bytes, MemoryKind::Device, exec.device_id()},
                ConstMemorySpan{h_eplb_stage_.data() + peer_pos, peer_bytes, MemoryKind::HostPinned, -1},
                exec);
        }
        has_multi_replica_ = multi;
#else
        (void)table; (void)exec;
#endif
    }

    [[nodiscard]] MoeOverflowResult check_last_overflow(const ExecutionView& exec) const override {
#if NINFER_HAS_GPU
        if (!prepared_) { return {}; }
        if (!overflow_event_) {
            owned_dev_ctx_.emplace(exec.device_id());
            overflow_event_ = CompletionEvent(*owned_dev_ctx_);
        }
        copy_bytes_async(
            MemorySpan{h_overflow_host_.data(), sizeof(std::uint32_t), MemoryKind::HostPinned, -1},
            ConstMemorySpan{reinterpret_cast<const std::byte*>(meta_view_.overflow_flag),
                            sizeof(std::uint32_t), MemoryKind::Device, exec.device_id()},
            exec);
        copy_bytes_async(
            MemorySpan{h_overflow_host_.data() + sizeof(std::uint32_t), sizeof(std::uint32_t),
                       MemoryKind::HostPinned, -1},
            ConstMemorySpan{reinterpret_cast<const std::byte*>(meta_view_.live_recv_tokens),
                            sizeof(std::uint32_t), MemoryKind::Device, exec.device_id()},
            exec);
        overflow_event_.record(exec);
        overflow_event_.synchronize();

        std::uint32_t flag = 0U;
        std::uint32_t live = 0U;
        std::memcpy(&flag, h_overflow_host_.data(), sizeof(flag));
        std::memcpy(&live, h_overflow_host_.data() + sizeof(flag), sizeof(live));
        return MoeOverflowResult{flag != 0U, flag != 0U ? live : 0U};
#else
        (void)exec;
        return {};
#endif
    }

private:
    MoeTopologySpec spec_;
    bool prepared_            = false;
    std::uint32_t max_tokens_ = 1U;
    std::uint32_t recv_cap_   = 1U;
    std::size_t peer_stride_  = 0U;
    std::size_t shared_ws_bytes_ = 0U;
    bool has_multi_replica_   = false;
#if NINFER_HAS_GPU
    ops::EpDispatchMetaLayout meta_layout_{};
    ops::EpDispatchMetaView meta_view_{};
    OwnedSymmetricWindow dispatch_send_win_;
    OwnedSymmetricWindow dispatch_recv_win_;
    OwnedSymmetricWindow combine_send_win_;
    OwnedSymmetricWindow combine_recv_win_;
    DeviceBuffer meta_buf_;
    DeviceBuffer d_primary_owner_;
    DeviceBuffer d_replica_offsets_;
    DeviceBuffer d_replica_peers_;
    PinnedHostBuffer h_eplb_stage_;
    mutable PinnedHostBuffer h_overflow_host_;
    mutable std::optional<DeviceContext> owned_dev_ctx_;
    mutable CompletionEvent overflow_event_;
    std::optional<DeviceStream> shared_stream_;
    std::optional<ExecutionView> shared_view_;
    CompletionEvent shared_fork_ev_;
    CompletionEvent shared_join_ev_;
#endif
};

class EpVarlenA2aMoePlugin final : public MoeBackendPlugin {
public:
    explicit EpVarlenA2aMoePlugin(int default_priority) : default_priority_(default_priority) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "ep_varlen_a2a"; }

    [[nodiscard]] int priority(const MoeTopologySpec& spec) const noexcept override {
#if NINFER_HAS_GPU
        if (spec.ep_size > 1U && spec.ep_group != nullptr && spec.num_global_experts > 0U) {
            GroupRequirements req{};
            req.group               = spec.ep_group->group_id();
            req.variable_all_to_all = VariableAllToAllRequirement{1U, 1U};
            if (!spec.ep_group->accepts_requirement(req)) { return -1; }
            return default_priority_;
        }
#else
        (void)spec;
#endif
        return -1;
    }

    [[nodiscard]] std::unique_ptr<MoeBackend> create(const MoeTopologySpec& spec) const override {
        return std::make_unique<EpVarlenA2aMoeBackend>(spec);
    }

private:
    int default_priority_ = 150;
};

} // namespace

std::shared_ptr<MoeBackendPlugin> make_ep_varlen_a2a_moe_plugin(int default_priority) {
    return std::make_shared<EpVarlenA2aMoePlugin>(default_priority);
}

} // namespace ninfer::comm
