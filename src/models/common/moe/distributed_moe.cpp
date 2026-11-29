#include "models/common/moe/distributed_moe.h"

#include "core/buffer.h"
#include "core/layout.h"
#include "core/transfer.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace ninfer::models::moe {
namespace {

void validate_config(const DistributedMoeConfig& cfg) {
    if (!cfg.hidden || !cfg.experts || !cfg.top_k || !cfg.max_local_tokens)
        throw std::invalid_argument("DistributedMoeConfig has zero dimension");
    if (cfg.geometry.ep_size < 2 || cfg.geometry.ep_size > ops::kEpMaxPeers)
        throw std::invalid_argument("DistributedMoeConfig ep_size must be in [2, kEpMaxPeers]");
    if (cfg.layer_placements.empty())
        throw std::invalid_argument("DistributedMoeConfig requires at least one placement table");
    for (const auto& lp : cfg.layer_placements) {
        if (lp.expert_count != cfg.experts)
            throw std::invalid_argument(
                "DistributedMoeConfig layer placement expert_count differs from cfg.experts");
    }
    if (cfg.shared == DistributedMoeSharedKind::GatedShared &&
        cfg.router != DistributedMoeRouterKind::SoftmaxGated)
        throw std::invalid_argument("DistributedMoeConfig GatedShared requires SoftmaxGated router");
}

std::size_t a2a_max_peer_bytes(const DistributedMoeConfig& cfg, std::uint32_t chunk_cap,
                               ops::EpWireFormat wire_fmt) {
    const std::size_t tok_wire = ops::ep_wire_token_bytes(cfg.hidden, wire_fmt);
    const std::size_t disp     = sizeof(ops::EpWireHeader) +
                                 ops::ep_align16(std::size_t(chunk_cap) * tok_wire) +
                                 ops::ep_align16(std::size_t(chunk_cap) * cfg.top_k *
                                                 sizeof(ops::EpWireRoute));
    const std::size_t ret = ops::ep_align16(std::size_t(chunk_cap) * cfg.hidden * 2U);
    return ops::ep_align16(std::max(disp, ret));
}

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
    std::size_t device_bytes  = 0;
    std::size_t host_bytes    = 0;
    std::size_t peer_stride   = 0;
    std::uint32_t chunk_cap   = 0;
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

struct AgRsBufferPlan {
    LayoutRegion local_masks;
    LayoutRegion pad_x;
    LayoutRegion gathered_x;
    LayoutRegion gathered_y;
    LayoutRegion reduced_y;
    LayoutRegion route_ids;
    LayoutRegion route_weights;
    LayoutRegion shared_coeff;
    LayoutRegion gathered_shared_coeff;
    LayoutRegion shared_out;
    LayoutRegion shared_workspace;
    std::size_t device_bytes = 0;
    std::size_t host_bytes   = 0;
    std::uint32_t chunk_cap  = 0;
};

AgRsBufferPlan plan_agrs_buffers(const DistributedMoeConfig& cfg) {
    validate_config(cfg);
    AgRsBufferPlan p;
    const auto ep       = cfg.geometry.ep_size;
    const auto layers   = static_cast<std::uint32_t>(cfg.layer_placements.size());
    p.chunk_cap         = distributed_moe_chunk_capacity(cfg);
    const auto total_t  = ep * p.chunk_cap;
    const auto elem_b   = std::size_t(2U);

    LayoutBuilder b;
    p.local_masks =
        b.add(std::size_t(layers) * cfg.experts * sizeof(std::int32_t), 256, "agrs local masks");
    p.pad_x      = b.add(std::size_t(p.chunk_cap) * cfg.hidden * elem_b, 256, "agrs pad x");
    p.gathered_x = b.add(std::size_t(total_t) * cfg.hidden * elem_b, 256, "agrs gathered x");
    p.gathered_y = b.add(std::size_t(total_t) * cfg.hidden * elem_b, 256, "agrs gathered y");
    p.reduced_y  = b.add(std::size_t(p.chunk_cap) * cfg.hidden * elem_b, 256, "agrs reduced y");
    p.route_ids  = b.add(std::size_t(total_t) * cfg.top_k * sizeof(std::int32_t), 256, "agrs rids");
    p.route_weights =
        b.add(std::size_t(total_t) * cfg.top_k * sizeof(float), 256, "agrs rweights");
    if (cfg.router == DistributedMoeRouterKind::SoftmaxGated) {
        p.shared_coeff = b.add(std::size_t(p.chunk_cap) * sizeof(float), 256, "agrs sh coeff");
        p.gathered_shared_coeff =
            b.add(std::size_t(total_t) * sizeof(float), 256, "agrs gathered sh coeff");
    }
    if (cfg.shared != DistributedMoeSharedKind::None) {
        p.shared_out = b.add(std::size_t(p.chunk_cap) * cfg.hidden * elem_b, 256, "agrs sh out");
        if (cfg.shared_workspace_bytes > 0)
            p.shared_workspace = b.add(cfg.shared_workspace_bytes, 256, "agrs sh overlap ws");
    }
    p.device_bytes = b.finish(256);
    p.host_bytes   = 0;
    return p;
}

#if NINFER_ENABLE_DISTRIBUTED
void run_shared_expert(const DistributedMoeConfig& cfg, const Tensor& hidden,
                       const DistributedMoeLayerInputs& inputs, float* shared_coeff_p,
                       std::byte* shared_out_p, MemoryArena& ws, CudaExecutionView exec) {
    const auto dev          = exec.device();
    const auto local_tokens = static_cast<std::uint32_t>(hidden.ne[1]);
    const auto h            = cfg.hidden;
    auto scope              = ws.scope();
    Tensor sh_out_t(MemorySpan{shared_out_p, std::size_t(local_tokens) * h * 2U, dev}, DType::BF16,
                    {static_cast<std::int32_t>(h), static_cast<std::int32_t>(local_tokens)});
    if (cfg.shared == DistributedMoeSharedKind::GatedShared) {
        Tensor sh_c_t(MemorySpan{shared_coeff_p, std::size_t(local_tokens) * sizeof(float), dev},
                      DType::FP32, {static_cast<std::int32_t>(local_tokens)});
        ops::routed_swiglu(hidden, inputs.routed_profile, ops::CudaSwiGLUExperts{},
                           ops::ExpertRoutes{}, ops::ExpertSubset{ops::ExpertSubsetKind::None, {}},
                           ops::ScaledSwiGLUTerm{inputs.shared_weights, sh_c_t},
                           ops::MoeEpilogue::Write, sh_out_t, ws, exec);
    } else if (cfg.shared == DistributedMoeSharedKind::UnscaledShared) {
        ops::swiglu(hidden, inputs.shared_profile, inputs.shared_weights, sh_out_t, ws, exec);
    }
}

// === Backend 1: Fused Device-Driven Variable-Length All-to-All Backend ===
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
        const auto fabric = group_.fabric_profile();
        const auto cus    = fabric.compute_units ? fabric.compute_units
                                                 : static_cast<std::uint32_t>(device.multiprocessor_count());
        tbo_allowed_      = (cus >= kMoeTboMinComputeUnits);

        CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0, storage_.size(), device.stream()));
        const auto layers = cfg_.layer_placements.size();
        const auto self   = static_cast<std::int32_t>(cfg_.geometry.ep_rank);
        std::vector<std::int32_t> host_owners(layers * cfg_.experts, -1);
        std::vector<std::int32_t> host_masks(layers * cfg_.experts, 0);
        for (std::size_t l = 0; l < layers; ++l) {
            MoeDispatchPolicy layer_policy(cfg_.geometry, cfg_.layer_placements[l]);
            const auto table = layer_policy.build_primary_owner_table();
            for (std::uint32_t e = 0; e < cfg_.experts; ++e) {
                host_owners[l * cfg_.experts + e] = table[e];
                host_masks[l * cfg_.experts + e]  = (table[e] == self) ? 1 : 0;
            }
        }
        auto owner_span = plan_.owner_tables.bind(storage_.span());
        CUDA_CHECK(cudaMemcpyAsync(owner_span.data, host_owners.data(),
                                   host_owners.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream()));
        auto mask_span = plan_.local_masks.bind(storage_.span());
        CUDA_CHECK(cudaMemcpyAsync(mask_span.data, host_masks.data(),
                                   host_masks.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream()));
        send_window_ = distributed::ScopedSymmetricWindow(group_, plan_.send_buf.bind(storage_.span()));
        recv_window_ = distributed::ScopedSymmetricWindow(group_, plan_.recv_buf.bind(storage_.span()));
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
        // Deterministic lockstep chunking across all ranks in the EP group.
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
                // Multi-chunk path is used by long Prefill chunks (all tokens valid).
                ops::MoeTokenValidity chunk_val{};
                if (validity.valid_columns.data && validity.tokens_per_row > 0 &&
                    offset % static_cast<std::uint32_t>(validity.tokens_per_row) == 0 &&
                    take % static_cast<std::uint32_t>(validity.tokens_per_row) == 0) {
                    const auto row_off = offset / static_cast<std::uint32_t>(validity.tokens_per_row);
                    const auto row_cnt = take / static_cast<std::uint32_t>(validity.tokens_per_row);
                    chunk_val = {validity.valid_columns.slice(0, static_cast<std::int32_t>(row_off),
                                                              static_cast<std::int32_t>(row_cnt)),
                                 validity.tokens_per_row};
                }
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

// === Backend 2: Dense AllGather / ReduceScatter Reference Backend ===
// Implements the EXACT same black-box DistributedMoeBackend contract via
// AllGather(hidden) || Shared -> local MaskOnes routed_swiglu -> ReduceScatter(Sum) + epilogue.
// Selected automatically when flat A2A bandwidth is degraded relative to AG/RS or when
// DeviceVarlenA2A is unavailable on the fabric, and usable as an independent cross-check oracle.
class DenseAgRsReferenceBackend final : public DistributedMoeBackend {
public:
    DenseAgRsReferenceBackend(const DistributedMoeConfig& cfg, const distributed::Group& group,
                              DeviceContext& device)
        : cfg_(cfg), plan_(plan_agrs_buffers(cfg)), group_(group),
          storage_(device.device(), plan_.device_bytes), shared_stream_(device),
          shared_view_(device.execution_view(shared_stream_.stream())),
          shared_start_(device), shared_done_(device) {
        if (group_.size() != cfg_.geometry.ep_size || group_.rank() != cfg_.geometry.ep_rank)
            throw std::invalid_argument(
                "DenseAgRsReferenceBackend group disagrees with rank geometry");
        const auto fabric = group_.fabric_profile();
        const auto cus    = fabric.compute_units ? fabric.compute_units
                                                 : static_cast<std::uint32_t>(device.multiprocessor_count());
        tbo_allowed_      = (cus >= kMoeTboMinComputeUnits);

        CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0, storage_.size(), device.stream()));
        const auto layers = cfg_.layer_placements.size();
        const auto self   = static_cast<std::int32_t>(cfg_.geometry.ep_rank);
        std::vector<std::int32_t> host_masks(layers * cfg_.experts, 0);
        for (std::size_t l = 0; l < layers; ++l) {
            MoeDispatchPolicy layer_policy(cfg_.geometry, cfg_.layer_placements[l]);
            const auto table = layer_policy.build_primary_owner_table();
            for (std::uint32_t e = 0; e < cfg_.experts; ++e)
                host_masks[l * cfg_.experts + e] = (table[e] == self) ? 1 : 0;
        }
        auto mask_span = plan_.local_masks.bind(storage_.span());
        CUDA_CHECK(cudaMemcpyAsync(mask_span.data, host_masks.data(),
                                   host_masks.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream()));
        gather_window_ =
            distributed::ScopedSymmetricWindow(group_, plan_.gathered_x.bind(storage_.span()));
        reduce_window_ =
            distributed::ScopedSymmetricWindow(group_, plan_.gathered_y.bind(storage_.span()));
        device.synchronize();
    }

    ~DenseAgRsReferenceBackend() override {
        try {
            (void)cudaStreamSynchronize(shared_stream_.stream());
        } catch (...) {}
    }

    MoeBackendKind backend_kind() const noexcept override { return MoeBackendKind::DenseAgRs; }
    ops::EpWireFormat wire_format() const noexcept override { return ops::EpWireFormat::Bf16; }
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
            throw std::invalid_argument("DenseAgRsReferenceBackend token count exceeds capacity");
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
                             std::max(1U, global_bound), workspace, cuda);
            return;
        }
        const std::uint32_t num_chunks = (global_bound + plan_.chunk_cap - 1U) / plan_.chunk_cap;
        for (std::uint32_t c = 0; c < num_chunks; ++c) {
            const std::uint32_t offset    = c * plan_.chunk_cap;
            const std::uint32_t slot_toks = std::min(plan_.chunk_cap, global_bound - offset);
            if (hidden && offset < local_tokens) {
                const std::uint32_t take = std::min(slot_toks, local_tokens - offset);
                const Tensor h_slice     = hidden->slice(1, static_cast<std::int32_t>(offset),
                                                         static_cast<std::int32_t>(take));
                Tensor o_slice           = output->slice(1, static_cast<std::int32_t>(offset),
                                                         static_cast<std::int32_t>(take));
                ops::MoeTokenValidity chunk_val{};
                if (validity.valid_columns.data && validity.tokens_per_row > 0 &&
                    offset % static_cast<std::uint32_t>(validity.tokens_per_row) == 0 &&
                    take % static_cast<std::uint32_t>(validity.tokens_per_row) == 0) {
                    const auto row_off = offset / static_cast<std::uint32_t>(validity.tokens_per_row);
                    const auto row_cnt = take / static_cast<std::uint32_t>(validity.tokens_per_row);
                    chunk_val = {validity.valid_columns.slice(0, static_cast<std::int32_t>(row_off),
                                                              static_cast<std::int32_t>(row_cnt)),
                                 validity.tokens_per_row};
                }
                run_single_chunk(local_layer, &h_slice, inputs, epilogue, &o_slice, chunk_val, take,
                                 slot_toks, workspace, cuda);
            } else {
                run_single_chunk(local_layer, nullptr, inputs, ops::MoeEpilogue::Write, nullptr, {},
                                 0U, slot_toks, workspace, cuda);
            }
        }
    }

    void run_single_chunk(std::uint32_t local_layer, const Tensor* hidden,
                          const DistributedMoeLayerInputs& inputs, ops::MoeEpilogue epilogue,
                          Tensor* output, ops::MoeTokenValidity validity,
                          std::uint32_t local_tokens, std::uint32_t slot_tokens,
                          MemoryArena& workspace, CudaExecutionView cuda) {
        const auto ep        = cfg_.geometry.ep_size;
        const auto h         = cfg_.hidden;
        const auto e_cnt     = cfg_.experts;
        const auto k         = cfg_.top_k;
        const auto layer_idx = cfg_.layer_placements.size() == 1 ? 0U : local_layer;
        if (layer_idx >= cfg_.layer_placements.size())
            throw std::out_of_range("DenseAgRsReferenceBackend local layer out of range");

        const auto dev        = cuda.device();
        const auto slot_elems = std::size_t(slot_tokens) * h;
        const auto slot_bytes = slot_elems * 2U;
        const auto tot_tokens = ep * slot_tokens;
        const auto tot_bytes  = std::size_t(tot_tokens) * h * 2U;

        auto* pad_x_p      = ptr<std::byte>(plan_.pad_x);
        auto* gathered_x_p = ptr<std::byte>(plan_.gathered_x);
        auto* gathered_y_p = ptr<std::byte>(plan_.gathered_y);
        auto* reduced_y_p  = ptr<std::byte>(plan_.reduced_y);

        // 1. Pad local hidden [H, local_tokens] -> [H, slot_tokens] and AllGather across EP group.
        const void* gather_src = pad_x_p;
        if (!hidden || local_tokens == 0U) {
            CUDA_CHECK(cudaMemsetAsync(pad_x_p, 0, slot_bytes, cuda.stream()));
        } else if (local_tokens == slot_tokens) {
            gather_src = hidden->data;
        } else {
            const auto live_bytes = std::size_t(local_tokens) * h * 2U;
            copy_bytes_async(MemorySpan{pad_x_p, live_bytes, dev},
                             ConstMemorySpan{hidden->data, live_bytes, dev}, cuda);
            CUDA_CHECK(cudaMemsetAsync(pad_x_p + live_bytes, 0, slot_bytes - live_bytes,
                                       cuda.stream()));
        }

        // Optional overlap for UnscaledShared (can start immediately without waiting for router).
        const bool overlap_unscaled = local_tokens > 0 &&
                                      cfg_.shared == DistributedMoeSharedKind::UnscaledShared &&
                                      plan_.shared_workspace.bytes > 0;
        std::byte* shared_out_p = nullptr;
        if (overlap_unscaled) {
            shared_out_p = ptr<std::byte>(plan_.shared_out);
            shared_start_.record(cuda.stream());
            shared_start_.wait(shared_stream_.stream());
            MemoryArena sh_ws(plan_.shared_workspace.bind(storage_.span()));
            run_shared_expert(cfg_, *hidden, inputs, nullptr, shared_out_p, sh_ws, shared_view_);
            shared_done_.record(shared_stream_.stream());
        }

        group_.enqueue({distributed::Collective::AllGather, DType::BF16, slot_elems}, gather_src,
                       gathered_x_p, cuda);

        // 2. Route all gathered tokens [H, ep * slot_tokens] locally.
        auto* rids_p = ptr<std::int32_t>(plan_.route_ids);
        auto* rw_p   = ptr<float>(plan_.route_weights);
        Tensor gx_t(MemorySpan{gathered_x_p, tot_bytes, dev}, DType::BF16,
                    {static_cast<std::int32_t>(h), static_cast<std::int32_t>(tot_tokens)});
        Tensor rids_t(MemorySpan{rids_p, std::size_t(tot_tokens) * k * sizeof(std::int32_t), dev},
                      DType::I32,
                      {static_cast<std::int32_t>(k), static_cast<std::int32_t>(tot_tokens)});
        Tensor rw_t(MemorySpan{rw_p, std::size_t(tot_tokens) * k * sizeof(float), dev}, DType::FP32,
                    {static_cast<std::int32_t>(k), static_cast<std::int32_t>(tot_tokens)});
        {
            auto scope = workspace.scope();
            ops::ExpertRoutes routes{rids_t, rw_t};
            if (cfg_.router == DistributedMoeRouterKind::SoftmaxGated) {
                auto* g_sh_c_p = ptr<float>(plan_.gathered_shared_coeff);
                Tensor g_sh_t(MemorySpan{g_sh_c_p, std::size_t(tot_tokens) * sizeof(float), dev},
                              DType::FP32, {static_cast<std::int32_t>(tot_tokens)});
                const ops::RouteProfile rprof{static_cast<std::int32_t>(h),
                                              static_cast<std::int32_t>(e_cnt),
                                              static_cast<std::int32_t>(k)};
                ops::topk_softmax_route(gx_t, rprof, inputs.control, routes, g_sh_t, {}, workspace,
                                        cuda);
            } else {
                ops::topk_sigmoid_route(gx_t, inputs.sigmoid_route, inputs.control,
                                        inputs.correction_bias, routes, {}, workspace, cuda);
            }
        }

        // 3. Execute local experts ONLY (MaskOnes) over gathered tokens -> gathered_y.
        Tensor gy_t(MemorySpan{gathered_y_p, tot_bytes, dev}, DType::BF16,
                    {static_cast<std::int32_t>(h), static_cast<std::int32_t>(tot_tokens)});
        {
            auto scope = workspace.scope();
            auto* local_mask_p =
                ptr<std::int32_t>(plan_.local_masks) + std::size_t(layer_idx) * e_cnt;
            Tensor mask_t(MemorySpan{local_mask_p, std::size_t(e_cnt) * sizeof(std::int32_t), dev},
                          DType::I32, {static_cast<std::int32_t>(e_cnt)});
            ops::routed_swiglu(gx_t, inputs.routed_profile, inputs.experts, {rids_t, rw_t},
                               ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, mask_t},
                               ops::MoeEpilogue::Write, gy_t, workspace, cuda);
        }

        // 4. ReduceScatter(Sum) gathered_y -> local reduced_y [H, slot_tokens].
        group_.enqueue({distributed::Collective::ReduceScatter, DType::BF16, slot_elems,
                        distributed::Reduction::Sum},
                       gathered_y_p, reduced_y_p, cuda);

        // 5. Optional Shared Expert + Epilogue + Validity masking into local output.
        if (local_tokens == 0U) return;
        if (overlap_unscaled) {
            shared_done_.wait(cuda.stream());
        } else if (cfg_.shared != DistributedMoeSharedKind::None) {
            shared_out_p = ptr<std::byte>(plan_.shared_out);
            float* sh_coeff_p = nullptr;
            if (cfg_.router == DistributedMoeRouterKind::SoftmaxGated) {
                // Our rank's slice of gathered_shared_coeff starts at self * slot_tokens!
                sh_coeff_p = ptr<float>(plan_.gathered_shared_coeff) +
                             std::size_t(cfg_.geometry.ep_rank) * slot_tokens;
            }
            run_shared_expert(cfg_, *hidden, inputs, sh_coeff_p, shared_out_p, workspace, cuda);
        }
        ops::ep_add_shared_and_epilogue_bf16_device(reduced_y_p, shared_out_p, output->data, h,
                                                    local_tokens, epilogue, cuda, validity);
    }

    DistributedMoeConfig cfg_;
    AgRsBufferPlan plan_;
    const distributed::Group& group_;
    DeviceBuffer storage_;
    distributed::ScopedSymmetricWindow gather_window_;
    distributed::ScopedSymmetricWindow reduce_window_;
    CudaStream shared_stream_;
    CudaExecutionView shared_view_;
    CudaCompletionEvent shared_start_;
    CudaCompletionEvent shared_done_;
    bool tbo_allowed_ = false;
};
#endif

} // namespace

std::uint32_t distributed_moe_chunk_capacity(const DistributedMoeConfig& cfg) noexcept {
    if (!cfg.max_local_tokens) return 0U;
    if (!cfg.max_chunk_tokens) return cfg.max_local_tokens;
    return std::min(cfg.max_local_tokens, cfg.max_chunk_tokens);
}

ops::EpWireFormat resolve_distributed_moe_wire_format(const DistributedMoeConfig& cfg) noexcept {
    if (cfg.wire_policy == EpWirePolicy::Bf16) return ops::EpWireFormat::Bf16;
    if (cfg.wire_policy == EpWirePolicy::Fp8E4m3) return ops::EpWireFormat::Fp8E4m3;
    return cfg.routed_weights_quantized ? ops::EpWireFormat::Fp8E4m3 : ops::EpWireFormat::Bf16;
}

#if NINFER_ENABLE_DISTRIBUTED
MoeBackendKind
select_distributed_moe_backend_kind(const DistributedMoeConfig& cfg,
                                    const distributed::GroupFabricProfile& fabric) noexcept {
    if (cfg.backend_policy == MoeBackendPolicy::DeviceVarlenA2A)
        return MoeBackendKind::DeviceVarlenA2A;
    if (cfg.backend_policy == MoeBackendPolicy::DenseAgRs) return MoeBackendKind::DenseAgRs;
    if (!fabric.supports_device_varlen_a2a) return MoeBackendKind::DenseAgRs;
    // When flat AllToAll bandwidth degrades sharply relative to AllGather/ReduceScatter
    // across hierarchical fabric domains (e.g. switch/ring-heavy dual baseboards), select DenseAgRs.
    if (fabric.fabric_domain_count > 1 && fabric.a2a_to_ag_bw_ratio() < 0.25 &&
        cfg.geometry.ep_size <= 8U) {
        return MoeBackendKind::DenseAgRs;
    }
    return MoeBackendKind::DeviceVarlenA2A;
}

DistributedMoeMemory distributed_moe_memory_bytes(const DistributedMoeConfig& cfg,
                                                  const distributed::GroupFabricProfile& fabric) {
    if (select_distributed_moe_backend_kind(cfg, fabric) == MoeBackendKind::DenseAgRs) {
        const auto p = plan_agrs_buffers(cfg);
        return {p.device_bytes, p.host_bytes};
    }
    const auto p = plan_a2a_buffers(cfg);
    return {p.device_bytes, p.host_bytes};
}

distributed::GroupRequirements
distributed_moe_group_requirements(distributed::GroupId group_id, const DistributedMoeConfig& cfg,
                                   const distributed::GroupFabricProfile& fabric) {
    validate_config(cfg);
    const auto kind      = select_distributed_moe_backend_kind(cfg, fabric);
    const auto chunk_cap = distributed_moe_chunk_capacity(cfg);
    distributed::GroupRequirements req{group_id, {}, {}, std::nullopt};
    if (kind == MoeBackendKind::DenseAgRs) {
        const auto h = std::size_t(cfg.hidden);
        req.collectives.push_back(
            {distributed::Collective::AllGather, DType::BF16, h, h * chunk_cap, h});
        req.collectives.push_back({distributed::Collective::ReduceScatter, DType::BF16, h,
                                   h * chunk_cap, h, distributed::Reduction::Sum});
        return req;
    }
    const auto wire_fmt = resolve_distributed_moe_wire_format(cfg);
    const auto max_peer = a2a_max_peer_bytes(cfg, chunk_cap, wire_fmt);
    req.variable_all_to_all = distributed::VariableAllToAllRequirement{
        .max_peer_send_bytes    = max_peer,
        .max_peer_receive_bytes = max_peer};
    return req;
}

std::unique_ptr<DistributedMoeBackend>
create_distributed_moe_backend(const DistributedMoeConfig& cfg,
                               const distributed::Group& expert_group, DeviceContext& device) {
    const auto kind = select_distributed_moe_backend_kind(cfg, expert_group.fabric_profile());
    if (kind == MoeBackendKind::DenseAgRs)
        return std::make_unique<DenseAgRsReferenceBackend>(cfg, expert_group, device);
    return std::make_unique<DeviceVarlenA2ABackend>(cfg, expert_group, device);
}
#else
DistributedMoeMemory distributed_moe_memory_bytes(const DistributedMoeConfig& cfg) {
    const auto p = plan_a2a_buffers(cfg);
    return {p.device_bytes, p.host_bytes};
}
#endif

std::size_t distributed_moe_workspace_bytes(const DistributedMoeWorkspaceSpec& spec,
                                            std::int32_t min_local_tokens,
                                            std::int32_t max_local_tokens,
                                            std::int32_t max_recv_tokens) {
    if (spec.shared == DistributedMoeSharedKind::GatedShared &&
        spec.router != DistributedMoeRouterKind::SoftmaxGated)
        throw std::invalid_argument(
            "distributed_moe_workspace_bytes: GatedShared requires SoftmaxGated router");
    std::size_t route_bytes = 0;
    if (spec.router == DistributedMoeRouterKind::SoftmaxGated) {
        const ops::RouteProfile rprof{spec.routed.ffn.hidden, spec.routed.experts,
                                      spec.routed.top_k};
        route_bytes = ops::topk_softmax_route_workspace_capacity_bytes(rprof, min_local_tokens,
                                                                       max_recv_tokens);
    } else {
        route_bytes = ops::topk_sigmoid_route_workspace_capacity_bytes(
            spec.sigmoid_route, min_local_tokens, max_recv_tokens);
    }
    const std::size_t routed_bytes = ops::routed_swiglu_workspace_capacity_bytes(
        spec.routed, ops::ExpertSubsetKind::MaskOnes, DType::BF16, ops::MoeEpilogue::Write, 1,
        max_recv_tokens);
    std::size_t shared_bytes = 0;
    if (spec.shared == DistributedMoeSharedKind::GatedShared) {
        shared_bytes = ops::routed_swiglu_workspace_capacity_bytes(
            spec.routed, spec.shared_profile, ops::ExpertSubsetKind::None, DType::BF16,
            ops::MoeEpilogue::Write, min_local_tokens, max_local_tokens);
    } else if (spec.shared == DistributedMoeSharedKind::UnscaledShared) {
        shared_bytes = ops::swiglu_workspace_capacity_bytes(spec.shared_profile, min_local_tokens,
                                                            max_local_tokens);
    }
    return std::max({route_bytes, routed_bytes, shared_bytes});
}

} // namespace ninfer::models::moe
