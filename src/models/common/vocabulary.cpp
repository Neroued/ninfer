#include "models/common/vocabulary.h"

#include "core/layout.h"
#include "core/transfer.h"

#include <cuda_runtime.h>
#include <stdexcept>

namespace ninfer::models {

std::size_t Vocabulary::workspace_bytes(std::int32_t physical_rows, std::int64_t max_columns,
                                        std::int32_t k, ops::CandidateFormat format,
                                        bool distributed) {
    const auto stage1 =
        ops::vocabulary_candidates_workspace_capacity_bytes(physical_rows, max_columns, k, format);
    if (distributed) return stage1;
    WorkspaceLayoutBuilder layout;
    const int width = k + (format == ops::CandidateFormat::KeysWithLse ? 1 : 0);
    (void)layout.alloc_bytes(
        static_cast<std::size_t>(width) * static_cast<std::size_t>(max_columns) *
            sizeof(std::int64_t),
        256);
    if (stage1) {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(stage1);
    }
    return layout.peak_bytes();
}

Tensor Vocabulary::collect(const Tensor& logits, const ops::SamplingConfig* configs,
                           const Tensor& valid, const Tensor& drafts, int k,
                           ops::CandidateFormat format) const {
    const int t     = logits.ne[1];
    const int b     = logits.ne[2];
    const int width = k + (format == ops::CandidateFormat::KeysWithLse ? 1 : 0);
    if (peer) {
        Tensor keys(local, DType::I64, {width, t, b});
        Tensor combined(gathered, DType::I64, {width, t, b, static_cast<int>(peer->size())});
        ops::vocabulary_candidates(logits, static_cast<std::int32_t>(begin),
                                   static_cast<std::int32_t>(domain), configs, valid, drafts,
                                   format, keys, workspace, cuda);
        if (format == ops::CandidateFormat::KeysWithLse)
            peer->gather_unsigned_words(keys, combined, cuda);
        else
            peer->gather(keys, combined, cuda);
        return combined;
    }
    Tensor keys = workspace.alloc(DType::I64, {width, t, b});
    ops::vocabulary_candidates(logits, static_cast<std::int32_t>(begin),
                               static_cast<std::int32_t>(domain), configs, valid, drafts, format,
                               keys, workspace, cuda);
    return keys.view({width, t, b, 1});
}

void Vocabulary::sample(const Tensor& logits, const ops::SamplingConfig* configs,
                        const Tensor& valid, const Tensor& live_rows, const Tensor& positions,
                        int purpose, Tensor& ids, Tensor top1_probabilities) const {
    auto scope        = workspace.scope();
    const auto format = top1_probabilities.data ? ops::CandidateFormat::KeysWithLse
                                                : ops::CandidateFormat::Keys;
    const auto combined = collect(logits, configs, valid, {}, candidates, format);
    ops::sample_vocabulary_candidates(combined, configs, positions, purpose, ids,
                                      top1_probabilities, live_rows, cuda);
}

void Vocabulary::propose_greedy(const Tensor& logits, const Tensor& valid, Tensor& ids,
                                Tensor& confidences) const {
    auto scope          = workspace.scope();
    const auto combined = collect(logits, nullptr, valid, {}, greedy_candidates,
                                  ops::CandidateFormat::KeysWithLse);
    ops::sample_vocabulary_candidates(combined, nullptr, {}, 0, ids, confidences, valid, cuda);
}

void Vocabulary::accept(const Tensor& logits, const ops::SamplingConfig* configs,
                        const Tensor& valid, const Tensor& live_rows, const Tensor& drafts,
                        const Tensor& extents, const Tensor& positions, Tensor& licensed,
                        Tensor& counts) const {
    auto scope = workspace.scope();
    const auto combined =
        collect(logits, configs, valid, drafts, candidates, ops::CandidateFormat::Keys);
    ops::accept_vocabulary_candidates(combined, configs, drafts, extents, positions, licensed,
                                      counts, live_rows, cuda);
}

void Vocabulary::accept_sparse(const Tensor& logits, const ops::SamplingConfig* configs,
                               const Tensor& valid, const Tensor& live_rows, const Tensor& drafts,
                               const Tensor& candidate_ids, const Tensor& q, const Tensor& extents,
                               const Tensor& positions, Tensor& licensed, Tensor& counts) const {
    auto scope = workspace.scope();
    const auto combined =
        collect(logits, configs, valid, drafts, candidates, ops::CandidateFormat::Keys);
    ops::accept_vocabulary_candidates_sparse(combined, configs, drafts, candidate_ids, q, extents,
                                             positions, licensed, counts, live_rows, cuda);
}

#if NINFER_ENABLE_DISTRIBUTED
namespace {

struct CoupledVocabLayout {
    LayoutRegion hidden_pad;
    LayoutRegion hidden_gather;
    LayoutRegion local_logits;
    LayoutRegion recv_logits;
    std::size_t total_bytes = 0;
};

void validate_coupled_vocab_config(std::uint32_t self_rank,
                                   const CoupledVocabExecutor::Config& cfg) {
    if (!cfg.hidden || !cfg.total_vocabulary || !cfg.max_slot_columns)
        throw std::invalid_argument("CoupledVocabExecutor requires non-zero dimensions");
    if (cfg.shard_ranges.size() < 2)
        throw std::invalid_argument("CoupledVocabExecutor requires vocab_tp >= 2");
    if (self_rank >= cfg.shard_ranges.size())
        throw std::invalid_argument("CoupledVocabExecutor self_rank out of range");
    std::uint64_t covered = 0;
    for (const auto& r : cfg.shard_ranges) {
        if (r.begin != covered || !r.size)
            throw std::invalid_argument(
                "CoupledVocabExecutor shard_ranges must contiguously cover total_vocabulary");
        covered += r.size;
    }
    if (covered != cfg.total_vocabulary)
        throw std::invalid_argument("CoupledVocabExecutor shard_ranges sum != total_vocabulary");
}

CoupledVocabLayout plan_coupled_vocab_layout(std::uint32_t self_rank,
                                             const CoupledVocabExecutor::Config& cfg) {
    validate_coupled_vocab_config(self_rank, cfg);
    const auto vtp        = cfg.shard_ranges.size();
    const auto self_vocab = std::size_t(cfg.shard_ranges[self_rank].size);
    const auto slot_cols  = std::size_t(cfg.max_slot_columns);
    LayoutBuilder b;
    CoupledVocabLayout out;
    out.hidden_pad    = b.add(std::size_t(cfg.hidden) * slot_cols * sizeof(std::uint16_t), 256,
                              "coupled vocab hidden pad");
    out.hidden_gather = b.add(std::size_t(cfg.hidden) * slot_cols * vtp * sizeof(std::uint16_t),
                              256, "coupled vocab hidden gather");
    out.local_logits  = b.add(self_vocab * slot_cols * vtp * sizeof(std::uint16_t), 256,
                              "coupled vocab local logits");
    out.recv_logits   = b.add(std::size_t(cfg.total_vocabulary) * slot_cols * sizeof(std::uint16_t),
                              256, "coupled vocab recv logits");
    out.total_bytes   = b.finish(256);
    return out;
}

} // namespace

CoupledVocabExecutor::Config CoupledVocabExecutor::make_config(std::uint32_t hidden,
                                                               std::uint32_t total_vocabulary,
                                                               std::uint32_t max_slot_columns,
                                                               std::uint32_t vocab_tp_size) {
    const auto align =
        (total_vocabulary >= 128U * vocab_tp_size && total_vocabulary % 128U == 0) ? 128U : 1U;
    Config cfg;
    cfg.hidden           = hidden;
    cfg.total_vocabulary = total_vocabulary;
    cfg.max_slot_columns = max_slot_columns;
    cfg.shard_ranges.reserve(vocab_tp_size);
    for (std::uint32_t r = 0; r < vocab_tp_size; ++r)
        cfg.shard_ranges.push_back(partition_vocabulary_range(total_vocabulary, vocab_tp_size, r, align));
    return cfg;
}

distributed::GroupRequirements
CoupledVocabExecutor::group_requirements(distributed::GroupId group_id, std::uint32_t self_rank,
                                         const Config& cfg) {
    validate_coupled_vocab_config(self_rank, cfg);
    distributed::GroupRequirements req;
    req.group = group_id;
    const auto hidden    = std::size_t(cfg.hidden);
    const auto slot_cols = std::size_t(cfg.max_slot_columns);
    req.collectives.push_back(
        {distributed::Collective::AllGather, DType::BF16, hidden, hidden * slot_cols, hidden});
    const auto self_send_bytes =
        std::size_t(cfg.shard_ranges[self_rank].size) * slot_cols * sizeof(std::uint16_t);
    for (std::uint32_t p = 0; p < cfg.shard_ranges.size(); ++p) {
        if (p == self_rank) continue;
        const auto peer_recv_bytes =
            std::size_t(cfg.shard_ranges[p].size) * slot_cols * sizeof(std::uint16_t);
        req.peers.push_back({p, self_send_bytes, peer_recv_bytes});
    }
    return req;
}

std::size_t CoupledVocabExecutor::device_memory_bytes(std::uint32_t self_rank, const Config& cfg) {
    return plan_coupled_vocab_layout(self_rank, cfg).total_bytes;
}

CoupledVocabExecutor::CoupledVocabExecutor(Config cfg, const distributed::Group& vocab_group,
                                           DeviceContext& device)
    : cfg_(std::move(cfg)), group_(vocab_group), self_rank_(vocab_group.rank()) {
    if (cfg_.shard_ranges.size() != group_.size())
        throw std::invalid_argument("CoupledVocabExecutor group size differs from shard_ranges");
    const auto layout     = plan_coupled_vocab_layout(self_rank_, cfg_);
    hidden_pad_offset_    = layout.hidden_pad.offset;
    hidden_gather_offset_ = layout.hidden_gather.offset;
    local_logits_offset_  = layout.local_logits.offset;
    recv_logits_offset_   = layout.recv_logits.offset;
    storage_              = DeviceBuffer(device.device(), layout.total_bytes);
    CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0, storage_.size(), device.stream()));
    recv_window_ = distributed::ScopedSymmetricWindow(
        group_, storage_.span().subspan(recv_logits_offset_, layout.recv_logits.bytes));
    device.synchronize();
}

void CoupledVocabExecutor::project(const Tensor& local_hidden, std::uint32_t slot_cols,
                                   const Weight& head_weight, ops::LinearPolicy head_policy,
                                   Tensor& full_logits_out, MemoryArena& workspace,
                                   CudaExecutionView cuda) {
    if (local_hidden.ne[0] != static_cast<std::int32_t>(cfg_.hidden))
        throw std::invalid_argument("CoupledVocabExecutor hidden width mismatch");
    if (full_logits_out.ne[0] != static_cast<std::int32_t>(cfg_.total_vocabulary) ||
        full_logits_out.ne[1] != static_cast<std::int32_t>(slot_cols))
        throw std::invalid_argument("CoupledVocabExecutor output logits shape mismatch");
    execute_impl(&local_hidden, slot_cols, head_weight, head_policy, &full_logits_out, workspace,
                 cuda);
}

void CoupledVocabExecutor::project_zero_source(std::uint32_t slot_cols, const Weight& head_weight,
                                               ops::LinearPolicy head_policy,
                                               MemoryArena& workspace, CudaExecutionView cuda) {
    execute_impl(nullptr, slot_cols, head_weight, head_policy, nullptr, workspace, cuda);
}

void CoupledVocabExecutor::execute_impl(const Tensor* local_hidden, std::uint32_t slot_cols,
                                        const Weight& head_weight, ops::LinearPolicy head_policy,
                                        Tensor* full_logits_out, MemoryArena& workspace,
                                        CudaExecutionView cuda) {
    if (!slot_cols || slot_cols > cfg_.max_slot_columns)
        throw std::invalid_argument("CoupledVocabExecutor slot_cols out of bounds");
    const auto vtp        = static_cast<std::uint32_t>(cfg_.shard_ranges.size());
    const auto hidden     = cfg_.hidden;
    const auto elem_bytes = sizeof(std::uint16_t);
    const auto slot_elems = std::size_t(hidden) * slot_cols;
    const auto slot_bytes = slot_elems * elem_bytes;

    auto base          = storage_.span();
    auto pad_span      = base.subspan(hidden_pad_offset_, slot_bytes);
    auto gather_span   = base.subspan(hidden_gather_offset_, slot_bytes * vtp);
    const auto v_self  = std::size_t(cfg_.shard_ranges[self_rank_].size);
    auto local_l_span  = base.subspan(local_logits_offset_, v_self * slot_cols * vtp * elem_bytes);
    auto recv_l_span   = base.subspan(recv_logits_offset_,
                                      std::size_t(cfg_.total_vocabulary) * slot_cols * elem_bytes);

    // 1. Prepare padded local hidden [H, slot_cols] and AllGather across the vocab group.
    const void* gather_src = pad_span.data;
    if (!local_hidden || local_hidden->ne[1] == 0) {
        CUDA_CHECK(cudaMemsetAsync(pad_span.data, 0, slot_bytes, cuda.stream()));
    } else if (static_cast<std::uint32_t>(local_hidden->ne[1]) == slot_cols) {
        gather_src = local_hidden->data;
    } else if (static_cast<std::uint32_t>(local_hidden->ne[1]) < slot_cols) {
        const auto active_bytes =
            std::size_t(hidden) * std::size_t(local_hidden->ne[1]) * elem_bytes;
        copy_bytes_async(pad_span.subspan(0, active_bytes),
                         ConstMemorySpan{local_hidden->data, active_bytes, cuda.device()}, cuda);
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(pad_span.data) + active_bytes, 0,
                                   slot_bytes - active_bytes, cuda.stream()));
    } else {
        throw std::invalid_argument("CoupledVocabExecutor local_hidden exceeds slot_cols");
    }

    group_.enqueue({distributed::Collective::AllGather, DType::BF16, slot_elems}, gather_src,
                   gather_span.data, cuda);

    // 2. Local sharded lm_head GEMM over gathered hidden [H, slot_cols * vtp].
    Tensor gathered_hidden(gather_span, DType::BF16,
                           {static_cast<std::int32_t>(hidden),
                            static_cast<std::int32_t>(slot_cols * vtp)});
    Tensor local_logits(local_l_span, DType::BF16,
                        {static_cast<std::int32_t>(v_self),
                         static_cast<std::int32_t>(slot_cols * vtp)});
    {
        auto scope = workspace.scope();
        ops::linear(gathered_hidden, head_weight, local_logits, head_policy, workspace, cuda);
    }

    // 3. Peer AllToAll: send each peer p its [v_self, slot_cols] slice and receive peer p's
    //    [v_p, slot_cols] slice into recv_l_span at peer p's disjoint offset.
    std::vector<distributed::PeerTransfer> transfers;
    transfers.reserve(vtp - 1U);
    const auto send_bytes_per_peer = v_self * slot_cols * elem_bytes;
    for (std::uint32_t p = 0; p < vtp; ++p) {
        if (p == self_rank_) continue;
        const auto& pr           = cfg_.shard_ranges[p];
        const auto send_offset   = std::size_t(p) * send_bytes_per_peer;
        const auto recv_offset   = std::size_t(pr.begin) * slot_cols * elem_bytes;
        const auto recv_bytes    = std::size_t(pr.size) * slot_cols * elem_bytes;
        transfers.push_back(
            {p,
             ConstMemorySpan{static_cast<const std::byte*>(local_l_span.data) + send_offset,
                             send_bytes_per_peer, cuda.device()},
             recv_l_span.subspan(recv_offset, recv_bytes)});
    }
    group_.exchange(transfers, cuda);

    // 4. Assemble complete [V_total, slot_cols] logits for this replica (if active).
    if (!full_logits_out) return;
    const auto dpitch = std::size_t(cfg_.total_vocabulary) * elem_bytes;
    for (std::uint32_t p = 0; p < vtp; ++p) {
        const auto& pr      = cfg_.shard_ranges[p];
        const auto width    = std::size_t(pr.size) * elem_bytes;
        const void* src_ptr = (p == self_rank_)
                                  ? static_cast<const std::byte*>(local_l_span.data) +
                                        std::size_t(self_rank_) * send_bytes_per_peer
                                  : static_cast<const std::byte*>(recv_l_span.data) +
                                        std::size_t(pr.begin) * slot_cols * elem_bytes;
        void* dst_ptr =
            static_cast<std::byte*>(full_logits_out->data) + std::size_t(pr.begin) * elem_bytes;
        CUDA_CHECK(cudaMemcpy2DAsync(dst_ptr, dpitch, src_ptr, width, width, slot_cols,
                                     cudaMemcpyDeviceToDevice, cuda.stream()));
    }
}
#endif

} // namespace ninfer::models
