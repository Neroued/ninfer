#include "models/common/moe/distributed_moe_internal.h"

#include "core/buffer.h"
#include "core/layout.h"
#include "core/transfer.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ninfer::models::moe::detail {
namespace {

struct AgRsBufferPlan {
    LayoutRegion local_masks;
    LayoutRegion zero_slot_x;
    LayoutRegion rank_count_table;
    LayoutRegion gathered_valid_counts;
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
    const auto ep      = cfg.geometry.ep_size;
    const auto layers  = static_cast<std::uint32_t>(cfg.layer_placements.size());
    p.chunk_cap        = distributed_moe_chunk_capacity(cfg);
    const auto total_t = ep * p.chunk_cap;
    const auto elem_b  = std::size_t(2U);

    LayoutBuilder b;
    p.local_masks =
        b.add(std::size_t(layers) * cfg.experts * sizeof(std::int32_t), 256, "agrs local masks");
    p.zero_slot_x = b.add(std::size_t(p.chunk_cap) * cfg.hidden * elem_b, 256, "agrs zero slot x");
    p.rank_count_table =
        b.add(std::size_t(p.chunk_cap + 1U) * sizeof(std::int32_t), 256, "agrs count table");
    p.gathered_valid_counts =
        b.add(std::size_t(ep) * sizeof(std::int32_t), 256, "agrs gathered valid counts");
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
// Dense AllGather / ReduceScatter Reference Backend.
// Implements the black-box DistributedMoeBackend contract via:
//   AllGather(hidden + valid_count) || Shared(CommExecutionHint)
//   -> topk_*_route(..., MoeTokenValidity) (zero/padded/ZeroSource rows get route_ids=-1)
//   -> local MaskOnes routed_swiglu -> ReduceScatter(Sum) + epilogue.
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
        tbo_allowed_ = compute_tbo_allowed(group_, device);

        CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0, storage_.size(), device.stream()));
        upload_expert_tables(cfg_, {}, plan_.local_masks.bind(storage_.span()), device);

        std::vector<std::int32_t> counts(plan_.chunk_cap + 1U);
        std::iota(counts.begin(), counts.end(), 0);
        auto count_span = plan_.rank_count_table.bind(storage_.span());
        CUDA_CHECK(cudaMemcpyAsync(count_span.data, counts.data(),
                                   counts.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   device.stream()));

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
                const auto chunk_val     = slice_chunk_validity(validity, offset, take);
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

        auto* zero_slot_p      = ptr<std::byte>(plan_.zero_slot_x);
        auto* count_table_p    = ptr<std::int32_t>(plan_.rank_count_table);
        auto* gathered_valid_p = ptr<std::int32_t>(plan_.gathered_valid_counts);
        auto* pad_x_p          = ptr<std::byte>(plan_.pad_x);
        auto* gathered_x_p     = ptr<std::byte>(plan_.gathered_x);
        auto* gathered_y_p     = ptr<std::byte>(plan_.gathered_y);
        auto* reduced_y_p      = ptr<std::byte>(plan_.reduced_y);

        // 1. Select AllGather source with zero cudaMemsetAsync on Graph / ZeroSource hot paths.
        const void* gather_src = zero_slot_p;
        if (!hidden || local_tokens == 0U) {
            gather_src = zero_slot_p;
        } else if (local_tokens == slot_tokens) {
            gather_src = hidden->data;
        } else {
            const auto live_bytes = std::size_t(local_tokens) * h * 2U;
            copy_bytes_async(MemorySpan{pad_x_p, live_bytes, dev},
                             ConstMemorySpan{hidden->data, live_bytes, dev}, cuda);
            copy_bytes_async(MemorySpan{pad_x_p + live_bytes, slot_bytes - live_bytes, dev},
                             ConstMemorySpan{zero_slot_p, slot_bytes - live_bytes, dev}, cuda);
            gather_src = pad_x_p;
        }

        // Optional overlap for UnscaledShared (can start immediately without waiting for router).
        const bool overlap_unscaled = local_tokens > 0 &&
                                      cfg_.shared == DistributedMoeSharedKind::UnscaledShared &&
                                      plan_.shared_workspace.bytes > 0;
        std::byte* shared_out_p = nullptr;
        distributed::CommExecutionHint ag_hint{};
        if (overlap_unscaled) {
            const auto cus   = group_.fabric_profile().compute_units;
            ag_hint.max_ctas = cus ? std::max<std::uint32_t>(1U, cus / 4U) : 4U;
            shared_out_p     = ptr<std::byte>(plan_.shared_out);
            shared_start_.record(cuda.stream());
            shared_start_.wait(shared_stream_.stream());
            MemoryArena sh_ws(plan_.shared_workspace.bind(storage_.span()));
            run_shared_expert(cfg_, *hidden, inputs, nullptr, shared_out_p, sh_ws, shared_view_);
            shared_done_.record(shared_stream_.stream());
        }

        // Gather local hidden AND per-rank valid token count (4 B/rank) so padded & ZeroSource
        // tokens receive route_id = -1 via MoeTokenValidity and never invoke routed expert GEMM.
        group_.enqueue({distributed::Collective::AllGather, DType::BF16, slot_elems}, gather_src,
                       gathered_x_p, cuda, ag_hint);
        group_.enqueue({distributed::Collective::AllGather, DType::I32, 1},
                       count_table_p + local_tokens, gathered_valid_p, cuda, ag_hint);

        // 2. Route all gathered tokens [H, ep * slot_tokens] with per-rank validity masking.
        auto* rids_p = ptr<std::int32_t>(plan_.route_ids);
        auto* rw_p   = ptr<float>(plan_.route_weights);
        Tensor gx_t(MemorySpan{gathered_x_p, tot_bytes, dev}, DType::BF16,
                    {static_cast<std::int32_t>(h), static_cast<std::int32_t>(tot_tokens)});
        Tensor rids_t(MemorySpan{rids_p, std::size_t(tot_tokens) * k * sizeof(std::int32_t), dev},
                      DType::I32,
                      {static_cast<std::int32_t>(k), static_cast<std::int32_t>(tot_tokens)});
        Tensor rw_t(MemorySpan{rw_p, std::size_t(tot_tokens) * k * sizeof(float), dev}, DType::FP32,
                    {static_cast<std::int32_t>(k), static_cast<std::int32_t>(tot_tokens)});
        Tensor valid_counts_t(MemorySpan{gathered_valid_p, std::size_t(ep) * sizeof(std::int32_t), dev},
                              DType::I32, {static_cast<std::int32_t>(ep)});
        const ops::MoeTokenValidity gathered_validity{valid_counts_t,
                                                      static_cast<std::int32_t>(slot_tokens)};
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
                ops::topk_softmax_route(gx_t, rprof, inputs.control, routes, g_sh_t,
                                        gathered_validity, workspace, cuda);
            } else {
                ops::topk_sigmoid_route(gx_t, inputs.sigmoid_route, inputs.control,
                                        inputs.correction_bias, routes, gathered_validity,
                                        workspace, cuda);
            }
        }

        // 3. Execute local experts ONLY (MaskOnes) over gathered tokens -> gathered_y.
        //    Inactive/padded/ZeroSource rows carry route_ids == -1 and incur zero expert GEMM.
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
            shared_out_p      = ptr<std::byte>(plan_.shared_out);
            float* sh_coeff_p = nullptr;
            if (cfg_.router == DistributedMoeRouterKind::SoftmaxGated) {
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

DistributedMoeMemory plan_agrs_memory_bytes(const DistributedMoeConfig& cfg) {
    const auto p = plan_agrs_buffers(cfg);
    return {p.device_bytes, p.host_bytes};
}

#if NINFER_ENABLE_DISTRIBUTED
std::unique_ptr<DistributedMoeBackend>
make_dense_agrs_backend(const DistributedMoeConfig& cfg, const distributed::Group& group,
                        DeviceContext& device) {
    return std::make_unique<DenseAgRsReferenceBackend>(cfg, group, device);
}
#endif

} // namespace ninfer::models::moe::detail
