#include "models/common/moe/distributed_moe.h"

#include "core/buffer.h"
#include "core/layout.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::models::moe {
namespace {

struct BufferPlan {
    LayoutRegion owner_tables;
    LayoutRegion local_masks;
    LayoutRegion meta_local;
    LayoutRegion meta_all;
    LayoutRegion route_ids;
    LayoutRegion route_weights;
    LayoutRegion shared_coeff;
    LayoutRegion shared_out;
    LayoutRegion peer_token_index;
    LayoutRegion unique_to_token;
    LayoutRegion peer_route_cursor;
    LayoutRegion send_buf;
    LayoutRegion recv_buf;
    LayoutRegion token_route_cursor;
    LayoutRegion recv_route_ids;
    LayoutRegion recv_route_weights;
    LayoutRegion x_recv;
    LayoutRegion y_recv;
    LayoutRegion routed_ws;
    std::size_t device_bytes = 0;
    std::size_t host_bytes   = 0;
    std::size_t peer_stride  = 0;
};

void validate_config(const DistributedMoeConfig& cfg) {
    if (!cfg.hidden || !cfg.experts || !cfg.top_k || !cfg.max_local_tokens || !cfg.chunk_routes)
        throw std::invalid_argument("DistributedMoeConfig has zero dimension");
    if (cfg.geometry.ep_size < 2 || cfg.geometry.ep_size > ops::kEpMaxPeers)
        throw std::invalid_argument("DistributedMoeConfig ep_size must be in [2, kEpMaxPeers]");
    if (cfg.layer_placements.empty())
        throw std::invalid_argument("DistributedMoeConfig requires at least one placement table");
    if (cfg.compression == ops::EpWireCompression::Fp8Group128 && (cfg.hidden % 128U != 0))
        throw std::invalid_argument("Fp8Group128 wire compression requires hidden % 128 == 0");
}

BufferPlan plan_buffers(const DistributedMoeConfig& cfg, const ops::RoutedSwiGLUProfile& routed) {
    validate_config(cfg);
    BufferPlan p;
    const auto ep        = cfg.geometry.ep_size;
    const auto layers    = static_cast<std::uint32_t>(cfg.layer_placements.size());
    const auto max_tok   = cfg.max_local_tokens;
    const auto max_recv  = ep * max_tok;
    p.peer_stride        = distributed_moe_max_peer_bytes(cfg);

    LayoutBuilder b;
    p.owner_tables       = b.add(std::size_t(layers) * cfg.experts * sizeof(std::int32_t), 256, "ep owner tables");
    p.local_masks        = b.add(std::size_t(layers) * cfg.experts * sizeof(std::int32_t), 256, "ep local masks");
    p.meta_local         = b.add(std::size_t(2U) * ep * sizeof(std::uint32_t), 256, "ep meta local");
    p.meta_all           = b.add(std::size_t(ep) * 2U * ep * sizeof(std::uint32_t), 256, "ep meta all");
    p.route_ids          = b.add(std::size_t(max_tok) * cfg.top_k * sizeof(std::int32_t), 256, "ep route ids");
    p.route_weights      = b.add(std::size_t(max_tok) * cfg.top_k * sizeof(float), 256, "ep route weights");
    p.shared_coeff       = b.add(std::size_t(max_tok) * sizeof(float), 256, "ep shared coeff");
    p.shared_out         = b.add(std::size_t(max_tok) * cfg.hidden * 2U, 256, "ep shared out");
    p.peer_token_index   = b.add(std::size_t(ep) * max_tok * sizeof(std::int32_t), 256, "ep peer tok idx");
    p.unique_to_token    = b.add(std::size_t(ep) * max_tok * sizeof(std::int32_t), 256, "ep uniq to tok");
    p.peer_route_cursor  = b.add(std::size_t(ep) * sizeof(std::uint32_t), 256, "ep peer route cur");
    p.send_buf           = b.add(std::size_t(ep) * p.peer_stride, 256, "ep send buf");
    p.recv_buf           = b.add(std::size_t(ep) * p.peer_stride, 256, "ep recv buf");
    p.token_route_cursor = b.add(std::size_t(max_recv) * sizeof(std::uint32_t), 256, "ep tok route cur");
    p.recv_route_ids     = b.add(std::size_t(max_recv) * cfg.top_k * sizeof(std::int32_t), 256, "ep recv route ids");
    p.recv_route_weights = b.add(std::size_t(max_recv) * cfg.top_k * sizeof(float), 256, "ep recv route weights");
    p.x_recv             = b.add(std::size_t(max_recv) * cfg.hidden * 2U, 256, "ep x recv bf16");
    p.y_recv             = b.add(std::size_t(max_recv) * cfg.hidden * 2U, 256, "ep y recv bf16");
    const auto rws       = ops::routed_swiglu_workspace_capacity_bytes(
        routed, ops::ExpertSubsetKind::MaskOnes, DType::BF16, ops::MoeEpilogue::Write, 1,
        static_cast<std::int32_t>(max_recv));
    p.routed_ws          = b.add(std::max<std::size_t>(rws, 256U), 256, "ep routed ws");
    p.device_bytes       = b.finish(256);
    p.host_bytes         = ops::ep_align16(std::size_t(ep) * 2U * ep * sizeof(std::uint32_t));
    return p;
}

#if NINFER_ENABLE_DISTRIBUTED
class EagerVarlenMoeBackend final : public DistributedMoeBackend {
public:
    EagerVarlenMoeBackend(const DistributedMoeConfig& cfg, const ops::RoutedSwiGLUProfile& routed,
                          const distributed::Group& group, DeviceContext& device)
        : cfg_(cfg), plan_(plan_buffers(cfg, routed)), group_(group),
          storage_(device.device(), plan_.device_bytes), meta_host_(plan_.host_bytes),
          policy_(cfg.geometry, cfg.layer_placements.front()) {
        if (group_.size() != cfg_.geometry.ep_size || group_.rank() != cfg_.geometry.ep_rank)
            throw std::invalid_argument("EagerVarlenMoeBackend group disagrees with rank geometry");
        // Upload per-layer owner lookup tables & local binary masks [layers, experts] once at startup.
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
        device.synchronize();
    }

    bool supports_cuda_graph() const noexcept override { return false; }

    DistributedMoeMemory memory() const noexcept override {
        return {plan_.device_bytes, plan_.host_bytes};
    }

    void execute(std::uint32_t local_layer, const Tensor& hidden, const Parameters& parameters,
                 ops::MoeEpilogue epilogue, Tensor& output, ops::MoeTokenValidity validity,
                 MemoryArena& workspace, CudaExecutionView cuda) override {
        const auto local_tokens = static_cast<std::uint32_t>(hidden.ne[1]);
        if (local_tokens > cfg_.max_local_tokens)
            throw std::invalid_argument("EagerVarlenMoeBackend token count exceeds capacity");
        run_layer(local_layer, &hidden, parameters, epilogue, &output, validity, local_tokens,
                  workspace, cuda);
    }

    void execute_zero_source(std::uint32_t local_layer, const Parameters& parameters,
                             MemoryArena& workspace, CudaExecutionView cuda) override {
        run_layer(local_layer, nullptr, parameters, ops::MoeEpilogue::Write, nullptr, {}, 0U,
                  workspace, cuda);
    }

private:
    template <typename T>
    T* ptr(const LayoutRegion& r) noexcept {
        return static_cast<T*>(r.bind(storage_.span()).data);
    }

    void run_layer(std::uint32_t local_layer, const Tensor* hidden, const Parameters& parameters,
                   ops::MoeEpilogue epilogue, Tensor* output, ops::MoeTokenValidity validity,
                   std::uint32_t local_tokens, MemoryArena& workspace, CudaExecutionView cuda) {
        const auto ep        = cfg_.geometry.ep_size;
        const auto self      = cfg_.geometry.ep_rank;
        const auto h         = cfg_.hidden;
        const auto e_cnt     = cfg_.experts;
        const auto k         = cfg_.top_k;
        const auto layer_idx = cfg_.layer_placements.size() == 1 ? 0U : local_layer;
        if (layer_idx >= cfg_.layer_placements.size())
            throw std::out_of_range("EagerVarlenMoeBackend local layer out of range");
        const auto* owner_table = ptr<std::int32_t>(plan_.owner_tables) + std::size_t(layer_idx) * e_cnt;
        const auto owned        = policy_.owned_tokens(local_tokens);
        const auto dev          = cuda.device();
        const auto stream       = cuda.stream();

        auto* route_ids_p     = ptr<std::int32_t>(plan_.route_ids);
        auto* route_weights_p = ptr<float>(plan_.route_weights);
        auto* shared_coeff_p  = ptr<float>(plan_.shared_coeff);

        // Step 1: Local top-k softmax routing (skipped cleanly for T == 0 ZeroSource!).
        if (local_tokens > 0) {
            auto scope = workspace.scope();
            Tensor ids_t(MemorySpan{route_ids_p, std::size_t(local_tokens) * k * sizeof(std::int32_t), dev},
                         DType::I32, {static_cast<std::int32_t>(k), static_cast<std::int32_t>(local_tokens)});
            Tensor coef_t(MemorySpan{route_weights_p, std::size_t(local_tokens) * k * sizeof(float), dev},
                          DType::FP32, {static_cast<std::int32_t>(k), static_cast<std::int32_t>(local_tokens)});
            Tensor sh_c_t(MemorySpan{shared_coeff_p, std::size_t(local_tokens) * sizeof(float), dev},
                          DType::FP32, {static_cast<std::int32_t>(local_tokens)});
            ops::ExpertRoutes routes{ids_t, coef_t};
            const ops::RouteProfile rprof{static_cast<std::int32_t>(h), static_cast<std::int32_t>(e_cnt),
                                          static_cast<std::int32_t>(k)};
            ops::topk_softmax_route(*hidden, rprof, parameters.control, routes, sh_c_t, validity,
                                    workspace, cuda);
        }

        // Step 2: Count deduplicated unique tokens & total routes per peer.
        auto* meta_local_p       = ptr<std::uint32_t>(plan_.meta_local);
        auto* meta_all_p         = ptr<std::uint32_t>(plan_.meta_all);
        auto* peer_tok_idx_p     = ptr<std::int32_t>(plan_.peer_token_index);
        auto* unique_to_tok_p    = ptr<std::int32_t>(plan_.unique_to_token);
        ops::ep_count_dispatch(route_ids_p, owner_table, owned.begin, owned.count, k, ep,
                               meta_local_p, peer_tok_idx_p, unique_to_tok_p, cuda);

        // Step 3: Lightweight AllGather (2 * ep U32s) + Host readback.
        group_.enqueue({distributed::Collective::AllGather, DType::U32, std::size_t(2U) * ep},
                       meta_local_p, meta_all_p, cuda);
        auto* meta_h = static_cast<std::uint32_t*>(meta_host_.data());
        CUDA_CHECK(cudaMemcpyAsync(meta_h, meta_all_p,
                                   std::size_t(ep) * 2U * ep * sizeof(std::uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const std::size_t tok_wire = ops::ep_wire_token_bytes(h, cfg_.compression);
        std::array<std::uint32_t, ops::kEpMaxPeers> send_u{}, send_r{}, recv_u{}, recv_r{};
        std::array<std::size_t, ops::kEpMaxPeers> send_bytes{}, recv_bytes{};
        auto* send_base = ptr<std::byte>(plan_.send_buf);
        auto* recv_base = ptr<std::byte>(plan_.recv_buf);

        ops::EpPeerPackTable pack_table{};
        ops::EpPeerRecvTable recv_table{};
        std::uint32_t total_recv_u = 0, total_recv_r = 0;

        for (std::uint32_t p = 0; p < ep; ++p) {
            send_u[p] = meta_h[self * 2U * ep + p];
            send_r[p] = meta_h[self * 2U * ep + ep + p];
            recv_u[p] = meta_h[p * 2U * ep + self];
            recv_r[p] = meta_h[p * 2U * ep + ep + self];

            const std::size_t st_b = ops::ep_align16(std::size_t(send_u[p]) * tok_wire);
            const std::size_t sr_b = ops::ep_align16(std::size_t(send_r[p]) * sizeof(ops::EpWireRoute));
            send_bytes[p]          = send_u[p] ? (st_b + sr_b) : 0U;

            const std::size_t rt_b = ops::ep_align16(std::size_t(recv_u[p]) * tok_wire);
            const std::size_t rr_b = ops::ep_align16(std::size_t(recv_r[p]) * sizeof(ops::EpWireRoute));
            recv_bytes[p]          = recv_u[p] ? (rt_b + rr_b) : 0U;

            // Self peer packs directly into recv_buf (zero wire transfer!); remote peers pack into send_buf.
            std::byte* pack_dst = (p == self) ? (recv_base + std::size_t(p) * plan_.peer_stride)
                                              : (send_base + std::size_t(p) * plan_.peer_stride);
            pack_table.token_dst[p]   = pack_dst;
            pack_table.route_dst[p]   = pack_dst + st_b;
            pack_table.send_unique[p] = send_u[p];

            std::byte* rx_src          = recv_base + std::size_t(p) * plan_.peer_stride;
            recv_table.token_src[p]    = rx_src;
            recv_table.route_src[p]    = rx_src + rt_b;
            recv_table.unique_offsets[p] = total_recv_u;
            recv_table.route_offsets[p]  = total_recv_r;
            total_recv_u += recv_u[p];
            total_recv_r += recv_r[p];
        }
        recv_table.unique_offsets[ep] = total_recv_u;
        recv_table.route_offsets[ep]  = total_recv_r;

        // Step 4: Pack unique tokens & routes + variable_all_to_all dispatch (zero dummy bytes!).
        if (owned.count > 0) {
            ops::ep_pack_dispatch(hidden->data, route_ids_p, route_weights_p, owner_table,
                                  peer_tok_idx_p, unique_to_tok_p,
                                  ptr<std::uint32_t>(plan_.peer_route_cursor), pack_table, h,
                                  owned.begin, owned.count, k, ep, cfg_.compression, cuda);
        }

        std::vector<distributed::PeerTransfer> transfers;
        transfers.reserve(ep - 1U);
        for (std::uint32_t p = 0; p < ep; ++p) {
            if (p == self) continue;
            if (!send_bytes[p] && !recv_bytes[p]) continue;
            distributed::PeerTransfer xfer;
            xfer.peer = p;
            if (send_bytes[p])
                xfer.send = ConstMemorySpan{send_base + std::size_t(p) * plan_.peer_stride,
                                            send_bytes[p], dev};
            if (recv_bytes[p])
                xfer.receive = MemorySpan{recv_base + std::size_t(p) * plan_.peer_stride,
                                          recv_bytes[p], dev};
            transfers.push_back(xfer);
        }
        if (!transfers.empty()) group_.variable_all_to_all(transfers, cuda);

        // Step 5: Unpack deduplicated unique tokens + local routes -> single-pass native tuned
        // ops::routed_swiglu (zero multi-chunk weight reloads, direct BF16 partial output).
        auto* y_recv_p = ptr<std::byte>(plan_.y_recv);
        if (total_recv_u > 0) {
            auto* x_recv_p       = ptr<std::byte>(plan_.x_recv);
            auto* recv_ids_p     = ptr<std::int32_t>(plan_.recv_route_ids);
            auto* recv_weights_p = ptr<float>(plan_.recv_route_weights);
            ops::ep_unpack_routed_tokens(recv_table, ep, h, k, total_recv_u, total_recv_r,
                                         cfg_.compression,
                                         ptr<std::uint32_t>(plan_.token_route_cursor), x_recv_p,
                                         recv_ids_p, recv_weights_p, cuda);

            Tensor x_t(MemorySpan{x_recv_p, std::size_t(total_recv_u) * h * 2U, dev}, DType::BF16,
                       {static_cast<std::int32_t>(h), static_cast<std::int32_t>(total_recv_u)});
            Tensor y_t(MemorySpan{y_recv_p, std::size_t(total_recv_u) * h * 2U, dev}, DType::BF16,
                       {static_cast<std::int32_t>(h), static_cast<std::int32_t>(total_recv_u)});
            Tensor r_ids_t(
                MemorySpan{recv_ids_p, std::size_t(total_recv_u) * k * sizeof(std::int32_t), dev},
                DType::I32,
                {static_cast<std::int32_t>(k), static_cast<std::int32_t>(total_recv_u)});
            Tensor r_w_t(
                MemorySpan{recv_weights_p, std::size_t(total_recv_u) * k * sizeof(float), dev},
                DType::FP32,
                {static_cast<std::int32_t>(k), static_cast<std::int32_t>(total_recv_u)});
            auto* local_mask_p =
                ptr<std::int32_t>(plan_.local_masks) + std::size_t(layer_idx) * e_cnt;
            Tensor mask_t(MemorySpan{local_mask_p, std::size_t(e_cnt) * sizeof(std::int32_t), dev},
                          DType::I32, {static_cast<std::int32_t>(e_cnt)});
            const ops::CudaSwiGLUExperts experts_view{parameters.resident,
                                                      parameters.activation_calibration};
            MemoryArena routed_ws(plan_.routed_ws.bind(storage_.span()));
            ops::routed_swiglu(x_t, parameters.profile.routed, experts_view, {r_ids_t, r_w_t},
                               ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, mask_t},
                               ops::MoeEpilogue::Write, y_t, routed_ws, cuda);
        }

        // Step 6: Zero-copy return of remote peers' contiguous BF16 partial sums via variable_all_to_all.
        transfers.clear();
        ops::EpPeerReturnTable ret_table{};
        for (std::uint32_t p = 0; p < ep; ++p) {
            ret_table.send_unique[p] = send_u[p];
            if (p == self) continue;
            const std::size_t ret_tx_bytes = std::size_t(recv_u[p]) * h * 2U;
            const std::size_t ret_rx_bytes = std::size_t(send_u[p]) * h * 2U;
            const auto* tx_src =
                y_recv_p + std::size_t(recv_table.unique_offsets[p]) * h * 2U;
            auto* rx_dst           = recv_base + std::size_t(p) * plan_.peer_stride;
            ret_table.recv_bf16[p] = rx_dst;
            if (!ret_tx_bytes && !ret_rx_bytes) continue;
            distributed::PeerTransfer xfer;
            xfer.peer = p;
            if (ret_tx_bytes) xfer.send = ConstMemorySpan{tx_src, ret_tx_bytes, dev};
            if (ret_rx_bytes) xfer.receive = MemorySpan{rx_dst, ret_rx_bytes, dev};
            transfers.push_back(xfer);
        }
        if (!transfers.empty()) group_.variable_all_to_all(transfers, cuda);

        // Step 7: Shared expert + final FP32 accumulation into output (skipped for ZeroSource!).
        if (local_tokens == 0) return;

        auto* shared_out_p = ptr<std::byte>(plan_.shared_out);
        {
            auto scope = workspace.scope();
            Tensor sh_out_t(MemorySpan{shared_out_p, std::size_t(local_tokens) * h * 2U, dev},
                            DType::BF16,
                            {static_cast<std::int32_t>(h), static_cast<std::int32_t>(local_tokens)});
            if (parameters.profile.shared.clamp_limit.has_value()) {
                ops::swiglu(*hidden, parameters.profile.shared, parameters.shared, sh_out_t,
                            workspace, cuda);
            } else {
                Tensor sh_c_t(MemorySpan{shared_coeff_p,
                                         std::size_t(local_tokens) * sizeof(float), dev},
                              DType::FP32, {static_cast<std::int32_t>(local_tokens)});
                ops::routed_swiglu(*hidden, parameters.profile.routed, ops::CudaSwiGLUExperts{},
                                   ops::ExpertRoutes{},
                                   ops::ExpertSubset{ops::ExpertSubsetKind::None, {}},
                                   ops::ScaledSwiGLUTerm{parameters.shared, sh_c_t},
                                   ops::MoeEpilogue::Write, sh_out_t, workspace, cuda);
            }
        }
        // Scaled shared terms are already multiplied by sigmoid(shared_gate) inside routed_swiglu;
        // clamped shared terms are unscaled. In both cases pass nullptr for shared_coeff here.
        ops::ep_combine_outputs_bf16(shared_out_p, nullptr, y_recv_p,
                                     recv_table.unique_offsets[self], ret_table, peer_tok_idx_p,
                                     output->data, h, local_tokens, owned.begin, owned.count, self,
                                     ep, epilogue, cuda);
    }

    DistributedMoeConfig cfg_;
    BufferPlan plan_;
    const distributed::Group& group_;
    DeviceBuffer storage_;
    PinnedHostBuffer meta_host_;
    MoeDispatchPolicy policy_;
};
#endif

} // namespace

std::size_t distributed_moe_max_peer_bytes(const DistributedMoeConfig& cfg) {
    validate_config(cfg);
    const std::size_t tok_wire  = ops::ep_wire_token_bytes(cfg.hidden, cfg.compression);
    const std::size_t disp      = ops::ep_align16(std::size_t(cfg.max_local_tokens) * tok_wire) +
                                  ops::ep_align16(std::size_t(cfg.max_local_tokens) * cfg.top_k *
                                                  sizeof(ops::EpWireRoute));
    const std::size_t ret       = ops::ep_align16(std::size_t(cfg.max_local_tokens) * cfg.hidden * 2U);
    return ops::ep_align16(std::max(disp, ret));
}

DistributedMoeMemory distributed_moe_memory_bytes(const DistributedMoeConfig& cfg,
                                                  const ops::RoutedSwiGLUProfile& routed) {
    const auto p = plan_buffers(cfg, routed);
    return {p.device_bytes, p.host_bytes};
}

std::size_t distributed_moe_shared_workspace_bytes(const ops::RoutedSwiGLUProfile& routed,
                                                   const ops::SwiGLUProfile& shared,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    if (shared.clamp_limit.has_value())
        return ops::swiglu_workspace_capacity_bytes(shared, min_tokens, max_tokens);
    return ops::routed_swiglu_workspace_capacity_bytes(routed, shared, ops::ExpertSubsetKind::None,
                                                       DType::BF16, ops::MoeEpilogue::Write,
                                                       min_tokens, max_tokens);
}

#if NINFER_ENABLE_DISTRIBUTED
distributed::GroupRequirements
distributed_moe_group_requirements(distributed::GroupId group_id, const DistributedMoeConfig& cfg) {
    validate_config(cfg);
    const auto ep       = cfg.geometry.ep_size;
    const auto max_peer = distributed_moe_max_peer_bytes(cfg);
    distributed::GroupRequirements req{group_id, {}, {}, std::nullopt};
    req.collectives.push_back({distributed::Collective::AllGather, DType::U32,
                               std::size_t(2U) * ep, std::size_t(2U) * ep, 1U});
    req.variable_all_to_all = distributed::VariableAllToAllRequirement{
        .max_peer_send_bytes    = max_peer,
        .max_peer_receive_bytes = max_peer,
        .device_driven          = false};
    return req;
}

std::unique_ptr<DistributedMoeBackend>
create_distributed_moe_backend(const DistributedMoeConfig& cfg,
                               const ops::RoutedSwiGLUProfile& routed,
                               const distributed::Group& expert_group, DeviceContext& device) {
    // L2 hook: when a communication backend reports `device_driven_graph == true` (e.g.,
    // symmetric-heap DeepEP / NVSHMEM), dispatch to the L2 backend here without touching callers.
    const auto caps = expert_group.variable_all_to_all_capabilities();
    if (!caps.host_varlen && !caps.device_driven_graph)
        throw std::runtime_error(
            "DistributedMoeBackend requires a variable_all_to_all capable communication group");
    return std::make_unique<EagerVarlenMoeBackend>(cfg, routed, expert_group, device);
}
#endif

} // namespace ninfer::models::moe
