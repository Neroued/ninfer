#include "models/common/moe/distributed_moe_internal.h"

#include "core/buffer.h"
#include "core/layout.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>

namespace ninfer::models::moe::detail {
namespace {

struct A2ABufferPlan {
    LayoutRegion owner_tables;
    LayoutRegion local_masks;
    LayoutRegion device_meta;
    LayoutRegion route_ids;
    LayoutRegion route_weights;
    LayoutRegion shared_coeff;
    LayoutRegion shared_out;
    LayoutRegion shared_workspace;
    LayoutRegion peer_token_index;
    LayoutRegion unique_to_token;
    LayoutRegion send_buf;
    LayoutRegion recv_buf;
    LayoutRegion token_route_cursor;
    LayoutRegion recv_route_ids;
    LayoutRegion recv_route_weights;
    LayoutRegion x_recv;
    LayoutRegion y_recv;
    std::size_t device_bytes   = 0;
    std::size_t host_bytes     = 0;
    std::size_t peer_stride    = 0;
    std::uint32_t chunk_cap    = 0;
    ops::EpWireFormat wire_fmt = ops::EpWireFormat::Bf16;
};

A2ABufferPlan plan_a2a_buffers(const DistributedMoeConfig& cfg) {
    validate_config(cfg);
    A2ABufferPlan p;
    const auto ep       = cfg.geometry.ep_size;
    const auto layers   = static_cast<std::uint32_t>(cfg.layer_placements.size());
    p.chunk_cap         = distributed_moe_chunk_capacity(cfg);
    p.wire_fmt          = resolve_distributed_moe_wire_format(cfg);
    const auto max_recv = ep * p.chunk_cap;
    p.peer_stride       = a2a_max_peer_bytes(cfg, p.chunk_cap, p.wire_fmt);

    LayoutBuilder b;
    p.owner_tables =
        b.add(std::size_t(layers) * cfg.experts * sizeof(std::int32_t), 256, "ep owner tables");
    p.local_masks =
        b.add(std::size_t(layers) * cfg.experts * sizeof(std::int32_t), 256, "ep local masks");
    p.device_meta = b.add(sizeof(ops::EpDeviceMeta), 256, "ep device meta");
    p.route_ids =
        b.add(std::size_t(p.chunk_cap) * cfg.top_k * sizeof(std::int32_t), 256, "ep route ids");
    p.route_weights =
        b.add(std::size_t(p.chunk_cap) * cfg.top_k * sizeof(float), 256, "ep route weights");
    if (cfg.router == DistributedMoeRouterKind::SoftmaxGated)
        p.shared_coeff = b.add(std::size_t(p.chunk_cap) * sizeof(float), 256, "ep shared coeff");
    if (cfg.shared != DistributedMoeSharedKind::None) {
        p.shared_out = b.add(std::size_t(p.chunk_cap) * cfg.hidden * 2U, 256, "ep shared out");
        if (cfg.shared_workspace_bytes > 0)
            p.shared_workspace = b.add(cfg.shared_workspace_bytes, 256, "ep shared overlap ws");
    }
    p.peer_token_index =
        b.add(std::size_t(ep) * p.chunk_cap * sizeof(std::int32_t), 256, "ep peer tok idx");
    p.unique_to_token =
        b.add(std::size_t(ep) * p.chunk_cap * sizeof(std::int32_t), 256, "ep uniq to tok");
    p.send_buf = b.add(std::size_t(ep) * p.peer_stride, 256, "ep send buf");
    p.recv_buf = b.add(std::size_t(ep) * p.peer_stride, 256, "ep recv buf");
    p.token_route_cursor =
        b.add(std::size_t(max_recv) * sizeof(std::uint32_t), 256, "ep tok route cur");
    p.recv_route_ids =
        b.add(std::size_t(max_recv) * cfg.top_k * sizeof(std::int32_t), 256, "ep recv route ids");
    p.recv_route_weights =
        b.add(std::size_t(max_recv) * cfg.top_k * sizeof(float), 256, "ep recv route weights");
    p.x_recv       = b.add(std::size_t(max_recv) * cfg.hidden * 2U, 256, "ep x recv bf16");
    p.y_recv       = b.add(std::size_t(max_recv) * cfg.hidden * 2U, 256, "ep y recv bf16");
    p.device_bytes = b.finish(256);
    p.host_bytes   = 0;
    return p;
}

#if NINFER_ENABLE_DISTRIBUTED
// Fused Device-Driven Variable-Length All-to-All MoE Backend.
// Features:
//  - Bounded chunking (caps VRAM to O(EP * chunk_cap) even for long Prefill chunks)
//  - Per-128-group FP8 E4M3 or BF16 Dispatch wire encoding
//  - Trap-free parallel warp prefix scan + device-side active_tokens_dev compaction in routed_swiglu
//  - SymmetricWindow pre-registration on send_buf / recv_buf
//  - Optional fork-join Shared Expert || Comm stream overlap (Graph-capturable)
//  - SM-gated TBO check (strictly off for CU < 48)
class DeviceVarlenA2ABackend final : public DistributedMoeBackend {
public:
    DeviceVarlenA2ABackend(const DistributedMoeConfig& cfg, const distributed::Group& group,
                           DeviceContext& device)
        : cfg_(cfg), plan_(plan_a2a_buffers(cfg)), group_(group),
          storage_(device.device(), plan_.device_bytes),
          policy_(cfg.geometry, cfg.layer_placements.front()), shared_stream_(device),
          shared_view_(device.execution_view(shared_stream_.stream())),
          shared_start_(device), shared_done_(device) {
        if (group_.size() != cfg_.geometry.ep_size || group_.rank() != cfg_.geometry.ep_rank)
            throw std::invalid_argument("DeviceVarlenA2ABackend group disagrees with rank geometry");
        tbo_allowed_ = compute_tbo_allowed(group_, device);

        CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0, storage_.size(), device.stream()));
        upload_expert_tables(cfg_, plan_.owner_tables.bind(storage_.span()),
                             plan_.local_masks.bind(storage_.span()), device);
        send_window_ =
            distributed::ScopedSymmetricWindow(group_, plan_.send_buf.bind(storage_.span()));
        recv_window_ =
            distributed::ScopedSymmetricWindow(group_, plan_.recv_buf.bind(storage_.span()));
        device.synchronize();
    }

    ~DeviceVarlenA2ABackend() override {
        try {
            (void)cudaStreamSynchronize(shared_stream_.stream());
        } catch (...) {}
    }

    MoeBackendKind backend_kind() const noexcept override { return MoeBackendKind::DeviceVarlenA2A; }
    ops::EpWireFormat wire_format() const noexcept override { return plan_.wire_fmt; }
    std::uint32_t chunk_capacity() const noexcept override { return plan_.chunk_cap; }
    bool tbo_allowed() const noexcept override { return tbo_allowed_; }
    DistributedMoeMemory memory() const noexcept override {
        return {plan_.device_bytes, plan_.host_bytes};
    }

    void execute(std::uint32_t local_layer, const Tensor& hidden,
                 const DistributedMoeLayerInputs& inputs, ops::MoeEpilogue epilogue, Tensor& output,
                 ops::MoeTokenValidity validity, MemoryArena& workspace, CudaExecutionView cuda,
                 std::uint32_t max_peer_tokens) override {
        const auto local_tokens = static_cast<std::uint32_t>(hidden.ne[1]);
        if (local_tokens > cfg_.max_local_tokens)
            throw std::invalid_argument("DeviceVarlenA2ABackend token count exceeds capacity");
        run_chunked(local_layer, &hidden, inputs, epilogue, &output, validity, local_tokens,
                    max_peer_tokens, workspace, cuda);
    }

    void execute_zero_source(std::uint32_t local_layer, const DistributedMoeLayerInputs& inputs,
                             MemoryArena& workspace, CudaExecutionView cuda,
                             std::uint32_t max_peer_tokens) override {
        run_chunked(local_layer, nullptr, inputs, ops::MoeEpilogue::Write, nullptr, {}, 0U,
                    max_peer_tokens, workspace, cuda);
    }

private:
    template <typename T>
    T* ptr(const LayoutRegion& r) noexcept {
        return static_cast<T*>(r.bind(storage_.span()).data);
    }

    void run_chunked(std::uint32_t local_layer, const Tensor* hidden,
                     const DistributedMoeLayerInputs& inputs, ops::MoeEpilogue epilogue,
                     Tensor* output, ops::MoeTokenValidity validity, std::uint32_t local_tokens,
                     std::uint32_t max_peer_tokens, MemoryArena& workspace,
                     CudaExecutionView cuda) {
        const std::uint32_t peer_bound =
            max_peer_tokens ? std::min(max_peer_tokens, cfg_.max_local_tokens)
                            : cfg_.max_local_tokens;
        const std::uint32_t global_bound = std::max(local_tokens, peer_bound);
        if (global_bound <= plan_.chunk_cap) {
            run_single_chunk(local_layer, hidden, inputs, epilogue, output, validity, local_tokens,
                             peer_bound, workspace, cuda);
            return;
        }
        const std::uint32_t num_chunks = (global_bound + plan_.chunk_cap - 1U) / plan_.chunk_cap;
        for (std::uint32_t c = 0; c < num_chunks; ++c) {
            const std::uint32_t offset = c * plan_.chunk_cap;
            const std::uint32_t chunk_peer =
                (offset < peer_bound) ? std::min(plan_.chunk_cap, peer_bound - offset) : 0U;
            if (hidden && offset < local_tokens) {
                const std::uint32_t take = std::min(plan_.chunk_cap, local_tokens - offset);
                const Tensor h_slice     = hidden->slice(1, static_cast<std::int32_t>(offset),
                                                         static_cast<std::int32_t>(take));
                Tensor o_slice           = output->slice(1, static_cast<std::int32_t>(offset),
                                                         static_cast<std::int32_t>(take));
                const auto chunk_val     = slice_chunk_validity(validity, offset, take);
                run_single_chunk(local_layer, &h_slice, inputs, epilogue, &o_slice, chunk_val, take,
                                 std::max(chunk_peer, take), workspace, cuda);
            } else {
                run_single_chunk(local_layer, nullptr, inputs, ops::MoeEpilogue::Write, nullptr, {},
                                 0U, std::max(1U, chunk_peer), workspace, cuda);
            }
        }
    }

    void run_single_chunk(std::uint32_t local_layer, const Tensor* hidden,
                          const DistributedMoeLayerInputs& inputs, ops::MoeEpilogue epilogue,
                          Tensor* output, ops::MoeTokenValidity validity,
                          std::uint32_t local_tokens, std::uint32_t peer_cap,
                          MemoryArena& workspace, CudaExecutionView cuda) {
        const auto ep        = cfg_.geometry.ep_size;
        const auto self      = cfg_.geometry.ep_rank;
        const auto h         = cfg_.hidden;
        const auto e_cnt     = cfg_.experts;
        const auto k         = cfg_.top_k;
        const auto layer_idx = cfg_.layer_placements.size() == 1 ? 0U : local_layer;
        if (layer_idx >= cfg_.layer_placements.size())
            throw std::out_of_range("DeviceVarlenA2ABackend local layer out of range");
        if (inputs.routed_profile.ffn.hidden != static_cast<std::int32_t>(h) ||
            inputs.routed_profile.experts != static_cast<std::int32_t>(e_cnt) ||
            inputs.routed_profile.top_k != static_cast<std::int32_t>(k))
            throw std::invalid_argument("DeviceVarlenA2ABackend layer profile differs from config");

        const auto* owner_table =
            ptr<std::int32_t>(plan_.owner_tables) + std::size_t(layer_idx) * e_cnt;
        const auto owned = policy_.owned_tokens(local_tokens);
        const auto dev   = cuda.device();

        auto* meta_p          = ptr<ops::EpDeviceMeta>(plan_.device_meta);
        auto* route_ids_p     = ptr<std::int32_t>(plan_.route_ids);
        auto* route_weights_p = ptr<float>(plan_.route_weights);
        auto* peer_tok_idx_p  = ptr<std::int32_t>(plan_.peer_token_index);
        auto* unique_to_tok_p = ptr<std::int32_t>(plan_.unique_to_token);
        auto* send_base       = ptr<std::byte>(plan_.send_buf);
        auto* recv_base       = ptr<std::byte>(plan_.recv_buf);

        // Step 1: Local top-k routing (skipped cleanly for T == 0 ZeroSource).
        if (local_tokens > 0) {
            auto scope = workspace.scope();
            Tensor ids_t(
                MemorySpan{route_ids_p, std::size_t(local_tokens) * k * sizeof(std::int32_t), dev},
                DType::I32, {static_cast<std::int32_t>(k), static_cast<std::int32_t>(local_tokens)});
            Tensor coef_t(
                MemorySpan{route_weights_p, std::size_t(local_tokens) * k * sizeof(float), dev},
                DType::FP32,
                {static_cast<std::int32_t>(k), static_cast<std::int32_t>(local_tokens)});
            ops::ExpertRoutes routes{ids_t, coef_t};
            if (cfg_.router == DistributedMoeRouterKind::SoftmaxGated) {
                auto* shared_coeff_p = ptr<float>(plan_.shared_coeff);
                Tensor sh_c_t(
                    MemorySpan{shared_coeff_p, std::size_t(local_tokens) * sizeof(float), dev},
                    DType::FP32, {static_cast<std::int32_t>(local_tokens)});
                const ops::RouteProfile rprof{static_cast<std::int32_t>(h),
                                              static_cast<std::int32_t>(e_cnt),
                                              static_cast<std::int32_t>(k)};
                ops::topk_softmax_route(*hidden, rprof, inputs.control, routes, sh_c_t, validity,
                                        workspace, cuda);
            } else {
                ops::topk_sigmoid_route(*hidden, inputs.sigmoid_route, inputs.control,
                                        inputs.correction_bias, routes, validity, workspace, cuda);
            }
        }

        // Optional Shared || Comm fork-join overlap (Graph-capturable!).
        const bool overlap_shared = local_tokens > 0 &&
                                    cfg_.shared != DistributedMoeSharedKind::None &&
                                    plan_.shared_workspace.bytes > 0;
        std::byte* shared_out_p = nullptr;
        if (overlap_shared) {
            shared_out_p = ptr<std::byte>(plan_.shared_out);
            shared_start_.record(cuda.stream());
            shared_start_.wait(shared_stream_.stream());
            MemoryArena sh_ws(plan_.shared_workspace.bind(storage_.span()));
            auto* sh_coeff_p = (cfg_.router == DistributedMoeRouterKind::SoftmaxGated)
                                   ? ptr<float>(plan_.shared_coeff)
                                   : nullptr;
            run_shared_expert(cfg_, *hidden, inputs, sh_coeff_p, shared_out_p, sh_ws, shared_view_);
            shared_done_.record(shared_stream_.stream());
        }

        // Step 2: Fused count + header + BF16/FP8-Group128 token & route pack (zero Host sync).
        ops::ep_prepare_dispatch_device(hidden ? hidden->data : nullptr, route_ids_p,
                                        route_weights_p, owner_table, peer_tok_idx_p,
                                        unique_to_tok_p, send_base, recv_base, plan_.peer_stride,
                                        meta_p, h, owned.begin, owned.count, k, self, ep, cuda,
                                        plan_.wire_fmt);

        // Step 3: Device-driven variable All-to-All Dispatch.
        distributed::DeviceVarlenAllToAll dispatch_desc;
        dispatch_desc.send_base              = send_base;
        dispatch_desc.recv_base              = recv_base;
        dispatch_desc.send_peer_stride       = plan_.peer_stride;
        dispatch_desc.recv_peer_stride       = plan_.peer_stride;
        dispatch_desc.send_bytes_dev         = meta_p->dispatch_send_bytes;
        dispatch_desc.recv_bytes_dev         = meta_p->dispatch_recv_bytes;
        dispatch_desc.max_peer_send_bytes    = plan_.peer_stride;
        dispatch_desc.max_peer_receive_bytes = plan_.peer_stride;
        group_.variable_all_to_all(dispatch_desc, cuda);

        // Step 4: Trap-free warp-scan unpack + device-compact ops::routed_swiglu (active_tokens_dev).
        const std::uint32_t eff_peer = std::min(peer_cap, plan_.chunk_cap);
        const std::uint32_t recv_cap = std::min<std::uint32_t>(
            ep * plan_.chunk_cap, owned.count + (ep - 1U) * eff_peer);

        auto* x_recv_p       = ptr<std::byte>(plan_.x_recv);
        auto* y_recv_p       = ptr<std::byte>(plan_.y_recv);
        auto* recv_ids_p     = ptr<std::int32_t>(plan_.recv_route_ids);
        auto* recv_weights_p = ptr<float>(plan_.recv_route_weights);

        ops::ep_unpack_recv_device(recv_base, plan_.peer_stride, meta_p, ep, h, k, recv_cap,
                                   ptr<std::uint32_t>(plan_.token_route_cursor), x_recv_p,
                                   recv_ids_p, recv_weights_p, cuda, plan_.wire_fmt);

        if (recv_cap > 0) {
            auto scope = workspace.scope();
            Tensor x_t(MemorySpan{x_recv_p, std::size_t(recv_cap) * h * 2U, dev}, DType::BF16,
                       {static_cast<std::int32_t>(h), static_cast<std::int32_t>(recv_cap)});
            Tensor y_t(MemorySpan{y_recv_p, std::size_t(recv_cap) * h * 2U, dev}, DType::BF16,
                       {static_cast<std::int32_t>(h), static_cast<std::int32_t>(recv_cap)});
            Tensor r_ids_t(
                MemorySpan{recv_ids_p, std::size_t(recv_cap) * k * sizeof(std::int32_t), dev},
                DType::I32, {static_cast<std::int32_t>(k), static_cast<std::int32_t>(recv_cap)});
            Tensor r_w_t(
                MemorySpan{recv_weights_p, std::size_t(recv_cap) * k * sizeof(float), dev},
                DType::FP32, {static_cast<std::int32_t>(k), static_cast<std::int32_t>(recv_cap)});
            auto* local_mask_p =
                ptr<std::int32_t>(plan_.local_masks) + std::size_t(layer_idx) * e_cnt;
            Tensor mask_t(MemorySpan{local_mask_p, std::size_t(e_cnt) * sizeof(std::int32_t), dev},
                          DType::I32, {static_cast<std::int32_t>(e_cnt)});
            ops::routed_swiglu(x_t, inputs.routed_profile, inputs.experts, {r_ids_t, r_w_t},
                               ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, mask_t},
                               ops::MoeEpilogue::Write, y_t, workspace, cuda,
                               &meta_p->live_recv_tokens);
        }

        // Step 5: Zero-copy variable All-to-All Combine directly from y_recv.
        distributed::DeviceVarlenAllToAll combine_desc;
        combine_desc.send_base              = y_recv_p;
        combine_desc.recv_base              = recv_base;
        combine_desc.send_peer_stride       = 0;
        combine_desc.recv_peer_stride       = plan_.peer_stride;
        combine_desc.send_offsets_dev       = meta_p->combine_send_offsets;
        combine_desc.recv_offsets_dev       = nullptr;
        combine_desc.send_bytes_dev         = meta_p->combine_send_bytes;
        combine_desc.recv_bytes_dev         = meta_p->combine_recv_bytes;
        combine_desc.max_peer_send_bytes    = plan_.peer_stride;
        combine_desc.max_peer_receive_bytes = plan_.peer_stride;
        group_.variable_all_to_all(combine_desc, cuda);

        // Step 6: Join Shared Expert (or run inline) + vectorized FP32 combine into output.
        if (local_tokens == 0) return;
        if (overlap_shared) {
            shared_done_.wait(cuda.stream());
        } else if (cfg_.shared != DistributedMoeSharedKind::None) {
            shared_out_p     = ptr<std::byte>(plan_.shared_out);
            auto* sh_coeff_p = (cfg_.router == DistributedMoeRouterKind::SoftmaxGated)
                                   ? ptr<float>(plan_.shared_coeff)
                                   : nullptr;
            run_shared_expert(cfg_, *hidden, inputs, sh_coeff_p, shared_out_p, workspace, cuda);
        }
        ops::ep_combine_outputs_bf16_device(shared_out_p, y_recv_p, meta_p, recv_base,
                                            plan_.peer_stride, peer_tok_idx_p, output->data, h,
                                            local_tokens, owned.begin, owned.count, self, ep,
                                            epilogue, cuda, validity);
    }

    DistributedMoeConfig cfg_;
    A2ABufferPlan plan_;
    const distributed::Group& group_;
    DeviceBuffer storage_;
    distributed::ScopedSymmetricWindow send_window_;
    distributed::ScopedSymmetricWindow recv_window_;
    MoeDispatchPolicy policy_;
    CudaStream shared_stream_;
    CudaExecutionView shared_view_;
    CudaCompletionEvent shared_start_;
    CudaCompletionEvent shared_done_;
    bool tbo_allowed_ = false;
};
#endif

} // namespace

DistributedMoeMemory plan_a2a_memory_bytes(const DistributedMoeConfig& cfg) {
    const auto p = plan_a2a_buffers(cfg);
    return {p.device_bytes, p.host_bytes};
}

#if NINFER_ENABLE_DISTRIBUTED
std::unique_ptr<DistributedMoeBackend>
make_device_varlen_a2a_backend(const DistributedMoeConfig& cfg, const distributed::Group& group,
                               DeviceContext& device) {
    return std::make_unique<DeviceVarlenA2ABackend>(cfg, group, device);
}
#endif

} // namespace ninfer::models::moe::detail
