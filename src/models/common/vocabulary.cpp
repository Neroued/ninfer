#include "models/common/vocabulary.h"

#include "core/layout.h"
#include "core/transfer.h"

#include <cuda_runtime.h>
#include <iostream>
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

static_assert(sizeof(ops::SamplingConfig) % sizeof(std::uint64_t) == 0,
              "ops::SamplingConfig must be a whole number of 64-bit words");
constexpr std::size_t kSamplingConfigU64Words =
    sizeof(ops::SamplingConfig) / sizeof(std::uint64_t);

struct CoupledVocabLayout {
    LayoutRegion zero_hidden;
    LayoutRegion hidden_pad;
    LayoutRegion hidden_gather;
    LayoutRegion local_logits;
    LayoutRegion local_candidates;
    LayoutRegion gathered_candidates;
    LayoutRegion default_configs;
    LayoutRegion sanitized_configs_pad;
    LayoutRegion sanitized_configs_gather;
    std::size_t total_bytes = 0;
};

void validate_coupled_vocab_config(std::uint32_t self_rank,
                                   const CoupledVocabExecutor::Config& cfg) {
    if (!cfg.hidden || !cfg.total_vocabulary || !cfg.max_slot_columns)
        throw std::invalid_argument("CoupledVocabExecutor requires non-zero dimensions");
    if (cfg.token_domain > cfg.total_vocabulary)
        throw std::invalid_argument("CoupledVocabExecutor token_domain exceeds total_vocabulary");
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
    const auto max_cand_w = std::size_t(Vocabulary::candidates_with_lse);
    LayoutBuilder b;
    CoupledVocabLayout out;
    out.zero_hidden   = b.add(std::size_t(cfg.hidden) * slot_cols * sizeof(std::uint16_t), 256,
                              "coupled vocab zero hidden");
    out.hidden_pad    = b.add(std::size_t(cfg.hidden) * slot_cols * sizeof(std::uint16_t), 256,
                              "coupled vocab hidden pad");
    out.hidden_gather = b.add(std::size_t(cfg.hidden) * slot_cols * vtp * sizeof(std::uint16_t),
                              256, "coupled vocab hidden gather");
    out.local_logits  = b.add(self_vocab * slot_cols * vtp * sizeof(std::uint16_t), 256,
                              "coupled vocab local logits");
    out.local_candidates =
        b.add(max_cand_w * slot_cols * vtp * sizeof(std::int64_t), 256, "coupled vocab local cand");
    out.gathered_candidates = b.add(max_cand_w * slot_cols * vtp * sizeof(std::int64_t), 256,
                                    "coupled vocab gathered cand");
    out.default_configs = b.add(slot_cols * vtp * sizeof(ops::SamplingConfig), 256,
                                "coupled vocab default configs");
    out.sanitized_configs_pad = b.add(slot_cols * sizeof(ops::SamplingConfig), 256,
                                      "coupled vocab sanitized configs pad");
    out.sanitized_configs_gather = b.add(slot_cols * vtp * sizeof(ops::SamplingConfig), 256,
                                         "coupled vocab sanitized configs gather");
    out.total_bytes = b.finish(256);
    return out;
}

} // namespace

CoupledVocabExecutor::Config CoupledVocabExecutor::make_config(std::uint32_t hidden,
                                                               std::uint32_t total_vocabulary,
                                                               std::uint32_t max_slot_columns,
                                                               std::uint32_t vocab_tp_size,
                                                               std::uint32_t token_domain) {
    const auto align =
        (total_vocabulary >= 128U * vocab_tp_size && total_vocabulary % 128U == 0) ? 128U : 1U;
    Config cfg;
    cfg.hidden           = hidden;
    cfg.total_vocabulary = total_vocabulary;
    cfg.token_domain     = token_domain ? token_domain : total_vocabulary;
    cfg.max_slot_columns = max_slot_columns;
    cfg.shard_ranges.reserve(vocab_tp_size);
    for (std::uint32_t r = 0; r < vocab_tp_size; ++r)
        cfg.shard_ranges.push_back(
            partition_vocabulary_range(total_vocabulary, vocab_tp_size, r, align));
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
    req.collectives.push_back({distributed::Collective::AllGather, DType::U64,
                               kSamplingConfigU64Words, kSamplingConfigU64Words * slot_cols,
                               kSamplingConfigU64Words});
    const auto max_cand_bytes =
        std::size_t(Vocabulary::candidates_with_lse) * slot_cols * sizeof(std::int64_t);
    // Optional slow-path exchanges at most 1 column at a time (zero full-batch logits A2A).
    const auto slow_col_send =
        std::size_t(cfg.shard_ranges[self_rank].size) * sizeof(std::uint16_t);
    for (std::uint32_t p = 0; p < cfg.shard_ranges.size(); ++p) {
        if (p == self_rank) continue;
        const auto slow_col_recv =
            std::size_t(cfg.shard_ranges[p].size) * sizeof(std::uint16_t);
        req.peers.push_back(
            {p, std::max(max_cand_bytes, slow_col_send), std::max(max_cand_bytes, slow_col_recv)});
    }
    return req;
}

std::size_t CoupledVocabExecutor::device_memory_bytes(std::uint32_t self_rank, const Config& cfg) {
    return plan_coupled_vocab_layout(self_rank, cfg).total_bytes;
}

std::size_t CoupledVocabExecutor::workspace_bytes(std::uint32_t self_rank, const Config& cfg) {
    validate_coupled_vocab_config(self_rank, cfg);
    const auto vtp        = std::int64_t(cfg.shard_ranges.size());
    const auto self_vocab = static_cast<std::int32_t>(cfg.shard_ranges[self_rank].size);
    const auto max_cols   = std::int64_t(cfg.max_slot_columns) * vtp;
    const auto cand_lse   = ops::vocabulary_candidates_workspace_capacity_bytes(
        self_vocab, max_cols, Vocabulary::candidates, ops::CandidateFormat::KeysWithLse);
    const auto cand_keys = ops::vocabulary_candidates_workspace_capacity_bytes(
        self_vocab, max_cols, Vocabulary::candidates, ops::CandidateFormat::Keys);
    const auto greedy_lse = ops::vocabulary_candidates_workspace_capacity_bytes(
        self_vocab, max_cols, Vocabulary::greedy_candidates, ops::CandidateFormat::KeysWithLse);
    const auto slow_col_bytes = std::size_t(cfg.total_vocabulary) * sizeof(std::uint16_t) + 256U;
    return std::max({cand_lse, cand_keys, greedy_lse, slow_col_bytes});
}

CoupledVocabExecutor::CoupledVocabExecutor(Config cfg, const distributed::Group& vocab_group,
                                           DeviceContext& device)
    : cfg_(std::move(cfg)), group_(vocab_group), self_rank_(vocab_group.rank()) {
    if (!cfg_.token_domain) cfg_.token_domain = cfg_.total_vocabulary;
    if (cfg_.shard_ranges.size() != group_.size())
        throw std::invalid_argument("CoupledVocabExecutor group size differs from shard_ranges");
    const auto layout                = plan_coupled_vocab_layout(self_rank_, cfg_);
    zero_hidden_offset_              = layout.zero_hidden.offset;
    hidden_pad_offset_               = layout.hidden_pad.offset;
    hidden_gather_offset_            = layout.hidden_gather.offset;
    local_logits_offset_             = layout.local_logits.offset;
    local_candidates_offset_         = layout.local_candidates.offset;
    gathered_candidates_offset_      = layout.gathered_candidates.offset;
    default_configs_offset_          = layout.default_configs.offset;
    sanitized_configs_pad_offset_    = layout.sanitized_configs_pad.offset;
    sanitized_configs_gather_offset_ = layout.sanitized_configs_gather.offset;
    storage_                         = DeviceBuffer(device.device(), layout.total_bytes);
    CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0, storage_.size(), device.stream()));

    const std::size_t total_cfg_count =
        std::size_t(cfg_.max_slot_columns) * cfg_.shard_ranges.size();
    std::vector<ops::SamplingConfig> default_cfgs(
        total_cfg_count, ops::SamplingConfig{.temperature       = 1.0f,
                                             .top_k             = Vocabulary::candidates,
                                             .top_p             = 1.0f,
                                             .min_p             = 0.0f,
                                             .presence_penalty  = 0.0f,
                                             .frequency_penalty = 0.0f,
                                             .seed              = 0,
                                             .token_counts      = nullptr,
                                             .mask              = {}});
    CUDA_CHECK(cudaMemcpyAsync(
        storage_.span().subspan(default_configs_offset_, layout.default_configs.bytes).data,
        default_cfgs.data(), default_cfgs.size() * sizeof(ops::SamplingConfig),
        cudaMemcpyHostToDevice, device.stream()));

    recv_window_ = distributed::ScopedSymmetricWindow(
        group_,
        storage_.span().subspan(gathered_candidates_offset_, layout.gathered_candidates.bytes));
    device.synchronize();
}

CoupledVocabExecutor::~CoupledVocabExecutor() {
    if (candidate_exchanges_ > 0 || full_logits_fallbacks_ > 0) {
        std::cerr << "[vocab] rank=" << self_rank_
                  << " coupled_vocab candidate_exchanges=" << candidate_exchanges_
                  << " full_logits_fallbacks=" << full_logits_fallbacks_ << std::endl;
    }
}

void CoupledVocabExecutor::gather_and_gemm(const Tensor* local_hidden, std::uint32_t slot_cols,
                                           const Weight& head_weight, ops::LinearPolicy head_policy,
                                           MemoryArena& workspace, CudaExecutionView cuda) {
    if (!slot_cols || slot_cols > cfg_.max_slot_columns)
        throw std::invalid_argument("CoupledVocabExecutor slot_cols out of bounds");
    const auto vtp        = static_cast<std::uint32_t>(cfg_.shard_ranges.size());
    const auto hidden     = cfg_.hidden;
    const auto elem_bytes = sizeof(std::uint16_t);
    const auto slot_elems = std::size_t(hidden) * slot_cols;
    const auto slot_bytes = slot_elems * elem_bytes;

    auto base        = storage_.span();
    auto zero_span   = base.subspan(zero_hidden_offset_, slot_bytes);
    auto pad_span    = base.subspan(hidden_pad_offset_, slot_bytes);
    auto gather_span = base.subspan(hidden_gather_offset_, slot_bytes * vtp);
    const auto v_self = std::size_t(cfg_.shard_ranges[self_rank_].size);
    auto local_l_span = base.subspan(local_logits_offset_, v_self * slot_cols * vtp * elem_bytes);

    // 1. AllGather padded local hidden [H, slot_cols] with ZERO cudaMemsetAsync on hot paths.
    const void* gather_src = zero_span.data;
    if (!local_hidden || local_hidden->ne[1] == 0) {
        gather_src = zero_span.data;
    } else if (static_cast<std::uint32_t>(local_hidden->ne[1]) == slot_cols) {
        gather_src = local_hidden->data;
    } else if (static_cast<std::uint32_t>(local_hidden->ne[1]) < slot_cols) {
        const auto active_bytes =
            std::size_t(hidden) * std::size_t(local_hidden->ne[1]) * elem_bytes;
        copy_bytes_async(pad_span.subspan(0, active_bytes),
                         ConstMemorySpan{local_hidden->data, active_bytes, cuda.device()}, cuda);
        copy_bytes_async(pad_span.subspan(active_bytes, slot_bytes - active_bytes),
                         zero_span.subspan(0, slot_bytes - active_bytes), cuda);
        gather_src = pad_span.data;
    } else {
        throw std::invalid_argument("CoupledVocabExecutor local_hidden exceeds slot_cols");
    }

    group_.enqueue({distributed::Collective::AllGather, DType::BF16, slot_elems}, gather_src,
                   gather_span.data, cuda);

    // 2. Local sharded lm_head GEMM: [V_self, H] x [H, slot_cols * vtp] -> local_logits.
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
}

void CoupledVocabExecutor::collect_candidates(
    const Tensor& local_hidden, std::uint32_t slot_cols, std::int32_t width, std::int32_t rows,
    const Weight& head_weight, ops::LinearPolicy head_policy, std::int32_t k,
    ops::CandidateFormat format, const ops::SamplingConfig* local_sanitized_configs_dev,
    Tensor& gathered_candidates_out, MemoryArena& workspace, CudaExecutionView cuda) {
    if (local_hidden.ne[0] != static_cast<std::int32_t>(cfg_.hidden))
        throw std::invalid_argument("CoupledVocabExecutor hidden width mismatch");
    const auto active_cols = static_cast<std::uint32_t>(width * rows);
    if (static_cast<std::uint32_t>(local_hidden.ne[1]) != active_cols)
        throw std::invalid_argument("CoupledVocabExecutor hidden columns != width * rows");
    const int cand_w = k + (format == ops::CandidateFormat::KeysWithLse ? 1 : 0);
    if (gathered_candidates_out.dtype != DType::I64 || gathered_candidates_out.ne[0] != cand_w ||
        gathered_candidates_out.ne[1] != width || gathered_candidates_out.ne[2] != rows ||
        gathered_candidates_out.ne[3] != static_cast<std::int32_t>(cfg_.shard_ranges.size()))
        throw std::invalid_argument("CoupledVocabExecutor gathered_candidates_out shape mismatch");
    collect_candidates_impl(&local_hidden, slot_cols, width, rows, head_weight, head_policy, k,
                            format, local_sanitized_configs_dev, &gathered_candidates_out,
                            workspace, cuda);
}

void CoupledVocabExecutor::collect_candidates_zero_source(std::uint32_t slot_cols,
                                                          const Weight& head_weight,
                                                          ops::LinearPolicy head_policy,
                                                          std::int32_t k,
                                                          ops::CandidateFormat format,
                                                          MemoryArena& workspace,
                                                          CudaExecutionView cuda) {
    collect_candidates_impl(nullptr, slot_cols, 0, 0, head_weight, head_policy, k, format, nullptr,
                            nullptr, workspace, cuda);
}

void CoupledVocabExecutor::propose_greedy(const Tensor& local_hidden, std::uint32_t slot_cols,
                                          const Weight& head_weight, ops::LinearPolicy head_policy,
                                          const Tensor& valid, Tensor& ids, Tensor& confidences,
                                          MemoryArena& workspace, CudaExecutionView cuda) {
    if (local_hidden.ne[0] != static_cast<std::int32_t>(cfg_.hidden))
        throw std::invalid_argument("CoupledVocabExecutor propose_greedy hidden width mismatch");
    const auto rows = static_cast<std::int32_t>(local_hidden.ne[1]);
    if (rows <= 0 || static_cast<std::uint32_t>(rows) > slot_cols)
        throw std::invalid_argument("CoupledVocabExecutor propose_greedy rows out of bounds");
    collect_candidates_impl(&local_hidden, slot_cols, 1, rows, head_weight, head_policy,
                            Vocabulary::greedy_candidates, ops::CandidateFormat::KeysWithLse,
                            nullptr, nullptr, workspace, cuda);

    const auto vtp = static_cast<std::uint32_t>(cfg_.shard_ranges.size());
    constexpr int cand_w = Vocabulary::greedy_with_lse;
    auto base = storage_.span();
    const auto slot_slice_bytes   = std::size_t(cand_w) * slot_cols * sizeof(std::int64_t);
    const auto active_slice_bytes = std::size_t(cand_w) * rows * sizeof(std::int64_t);
    auto recv_span = base.subspan(gathered_candidates_offset_, slot_slice_bytes * vtp);

    Tensor combined;
    if (static_cast<std::uint32_t>(rows) == slot_cols) {
        combined = Tensor(recv_span, DType::I64, {cand_w, 1, rows, static_cast<int>(vtp)});
    } else {
        auto compact_span = base.subspan(local_candidates_offset_, active_slice_bytes * vtp);
        for (std::uint32_t p = 0; p < vtp; ++p) {
            copy_bytes_async(compact_span.subspan(std::size_t(p) * active_slice_bytes,
                                                  active_slice_bytes),
                             recv_span.subspan(std::size_t(p) * slot_slice_bytes,
                                               active_slice_bytes),
                             cuda);
        }
        combined = Tensor(compact_span, DType::I64, {cand_w, 1, rows, static_cast<int>(vtp)});
    }
    ops::sample_vocabulary_candidates(combined, nullptr, {}, 0, ids, confidences, valid, cuda);
}

void CoupledVocabExecutor::propose_greedy_zero_source(std::uint32_t slot_cols,
                                                      const Weight& head_weight,
                                                      ops::LinearPolicy head_policy,
                                                      MemoryArena& workspace,
                                                      CudaExecutionView cuda) {
    collect_candidates_impl(nullptr, slot_cols, 0, 0, head_weight, head_policy,
                            Vocabulary::greedy_candidates, ops::CandidateFormat::KeysWithLse,
                            nullptr, nullptr, workspace, cuda);
}

void CoupledVocabExecutor::collect_candidates_impl(
    const Tensor* local_hidden, std::uint32_t slot_cols, std::int32_t width, std::int32_t rows,
    const Weight& head_weight, ops::LinearPolicy head_policy, std::int32_t k,
    ops::CandidateFormat format, const ops::SamplingConfig* local_sanitized_configs_dev,
    Tensor* gathered_candidates_out, MemoryArena& workspace, CudaExecutionView cuda) {
    gather_and_gemm(local_hidden, slot_cols, head_weight, head_policy, workspace, cuda);

    const auto vtp         = static_cast<std::uint32_t>(cfg_.shard_ranges.size());
    const auto total_cols  = slot_cols * vtp;
    const auto active_cols = local_hidden ? static_cast<std::uint32_t>(width * rows) : 0U;
    const auto& self_range = cfg_.shard_ranges[self_rank_];
    const auto v_self      = std::size_t(self_range.size);
    const int cand_w       = k + (format == ops::CandidateFormat::KeysWithLse ? 1 : 0);

    auto base          = storage_.span();
    auto local_l_span  = base.subspan(local_logits_offset_, v_self * total_cols * sizeof(std::uint16_t));
    const auto slice_bytes = std::size_t(cand_w) * slot_cols * sizeof(std::int64_t);
    auto local_c_span  = base.subspan(local_candidates_offset_, slice_bytes * vtp);
    auto gather_c_span = base.subspan(gathered_candidates_offset_, slice_bytes * vtp);

    // 3. Resolve local sanitized SamplingConfig pointer for ops::vocabulary_candidates.
    const ops::SamplingConfig* cfgs = nullptr;
    if (k == Vocabulary::greedy_candidates && format == ops::CandidateFormat::KeysWithLse) {
        cfgs = nullptr; // Raw greedy MTP proposal: tau=1.0f, zero config comm!
    } else if (format == ops::CandidateFormat::KeysWithLse) {
        const auto slot_cfg_bytes = std::size_t(slot_cols) * sizeof(ops::SamplingConfig);
        auto def_span             = base.subspan(default_configs_offset_, slot_cfg_bytes);
        auto cfg_pad_span         = base.subspan(sanitized_configs_pad_offset_, slot_cfg_bytes);
        auto cfg_gather_span =
            base.subspan(sanitized_configs_gather_offset_, slot_cfg_bytes * vtp);
        const void* cfg_src = def_span.data;
        if (local_sanitized_configs_dev && active_cols > 0) {
            if (active_cols == slot_cols) {
                cfg_src = local_sanitized_configs_dev;
            } else {
                const auto live_cfg_bytes = std::size_t(active_cols) * sizeof(ops::SamplingConfig);
                copy_bytes_async(
                    cfg_pad_span.subspan(0, live_cfg_bytes),
                    ConstMemorySpan{local_sanitized_configs_dev, live_cfg_bytes, cuda.device()},
                    cuda);
                copy_bytes_async(
                    cfg_pad_span.subspan(live_cfg_bytes, slot_cfg_bytes - live_cfg_bytes),
                    def_span.subspan(0, slot_cfg_bytes - live_cfg_bytes), cuda);
                cfg_src = cfg_pad_span.data;
            }
        }
        group_.enqueue({distributed::Collective::AllGather, DType::U64,
                        std::size_t(slot_cols) * kSamplingConfigU64Words},
                       cfg_src, cfg_gather_span.data, cuda);
        cfgs = static_cast<const ops::SamplingConfig*>(cfg_gather_span.data);
    } else {
        cfgs = static_cast<const ops::SamplingConfig*>(
            base.subspan(default_configs_offset_,
                         std::size_t(total_cols) * sizeof(ops::SamplingConfig))
                .data);
    }

    // 4. Local sharded O(V_local) reduction into compact candidate keys.
    Tensor local_logits_3d(local_l_span, DType::BF16,
                           {static_cast<std::int32_t>(v_self), 1,
                            static_cast<std::int32_t>(total_cols)});
    Tensor local_cands_3d(local_c_span, DType::I64,
                          {cand_w, 1, static_cast<std::int32_t>(total_cols)});
    {
        auto scope = workspace.scope();
        ops::vocabulary_candidates(local_logits_3d, static_cast<std::int32_t>(self_range.begin),
                                   static_cast<std::int32_t>(cfg_.token_domain), cfgs, {}, {},
                                   format, local_cands_3d, workspace, cuda);
    }

    // 5. Compact Peer AllToAll of candidates (16 B/tok MTP, 160-168 B/tok Main/Verify).
    std::vector<distributed::PeerTransfer> transfers;
    transfers.reserve(vtp - 1U);
    for (std::uint32_t p = 0; p < vtp; ++p) {
        if (p == self_rank_) continue;
        const auto off = std::size_t(p) * slice_bytes;
        transfers.push_back({p,
                             ConstMemorySpan{static_cast<const std::byte*>(local_c_span.data) + off,
                                             slice_bytes, cuda.device()},
                             gather_c_span.subspan(off, slice_bytes)});
    }
    group_.exchange(transfers, cuda);
    const auto self_off = std::size_t(self_rank_) * slice_bytes;
    copy_bytes_async(gather_c_span.subspan(self_off, slice_bytes),
                     local_c_span.subspan(self_off, slice_bytes), cuda);
    ++candidate_exchanges_;

    // 6. Publish into caller's gathered_candidates [cand_w, width, rows, vtp] with 1D copies only.
    if (!gathered_candidates_out) return;
    const auto active_slice_bytes = std::size_t(cand_w) * active_cols * sizeof(std::int64_t);
    auto dst_span =
        MemorySpan{gathered_candidates_out->data, active_slice_bytes * vtp, cuda.device()};
    if (active_cols == slot_cols) {
        copy_bytes_async(dst_span, gather_c_span, cuda);
    } else {
        for (std::uint32_t p = 0; p < vtp; ++p) {
            copy_bytes_async(dst_span.subspan(std::size_t(p) * active_slice_bytes,
                                              active_slice_bytes),
                             gather_c_span.subspan(std::size_t(p) * slice_bytes,
                                                   active_slice_bytes),
                             cuda);
        }
    }
}

Tensor CoupledVocabExecutor::project_full_logits_slow(const Tensor& local_hidden,
                                                      std::uint32_t slot_cols,
                                                      const Weight& head_weight,
                                                      ops::LinearPolicy head_policy,
                                                      MemoryArena& workspace,
                                                      CudaExecutionView cuda) {
    if (local_hidden.ne[0] != static_cast<std::int32_t>(cfg_.hidden))
        throw std::invalid_argument("CoupledVocabExecutor slow path hidden width mismatch");
    const auto active_cols = static_cast<std::uint32_t>(local_hidden.ne[1]);
    if (!active_cols || active_cols > slot_cols)
        throw std::invalid_argument("CoupledVocabExecutor slow path active_cols out of bounds");
    const auto needed_bytes =
        std::size_t(cfg_.total_vocabulary) * active_cols * sizeof(std::uint16_t);
    if (slow_full_logits_.size() < needed_bytes)
        slow_full_logits_ = DeviceBuffer(cuda.device(), needed_bytes);
    Tensor out(slow_full_logits_.span().subspan(0, needed_bytes), DType::BF16,
               {static_cast<std::int32_t>(cfg_.total_vocabulary),
                static_cast<std::int32_t>(active_cols)});
    full_logits_slow_impl(&local_hidden, slot_cols, head_weight, head_policy, &out, workspace,
                          cuda);
    return out;
}

void CoupledVocabExecutor::project_full_logits_slow_zero_source(std::uint32_t slot_cols,
                                                                const Weight& head_weight,
                                                                ops::LinearPolicy head_policy,
                                                                MemoryArena& workspace,
                                                                CudaExecutionView cuda) {
    full_logits_slow_impl(nullptr, slot_cols, head_weight, head_policy, nullptr, workspace, cuda);
}

void CoupledVocabExecutor::full_logits_slow_impl(const Tensor* local_hidden,
                                                 std::uint32_t slot_cols, const Weight& head_weight,
                                                 ops::LinearPolicy head_policy,
                                                 Tensor* full_logits_out, MemoryArena& workspace,
                                                 CudaExecutionView cuda) {
    gather_and_gemm(local_hidden, slot_cols, head_weight, head_policy, workspace, cuda);
    ++full_logits_fallbacks_;

    const auto vtp         = static_cast<std::uint32_t>(cfg_.shard_ranges.size());
    const auto active_cols = local_hidden ? static_cast<std::uint32_t>(local_hidden->ne[1]) : 0U;
    const auto v_self      = std::size_t(cfg_.shard_ranges[self_rank_].size);
    const auto elem_bytes  = sizeof(std::uint16_t);
    const auto self_col_bytes  = v_self * elem_bytes;
    const auto full_col_bytes  = std::size_t(cfg_.total_vocabulary) * elem_bytes;
    auto local_l_span =
        storage_.span().subspan(local_logits_offset_, v_self * slot_cols * vtp * elem_bytes);

    auto scope         = workspace.scope();
    auto scratch_col   = workspace.alloc(DType::BF16, {static_cast<std::int32_t>(cfg_.total_vocabulary)});
    auto scratch_span  = MemorySpan{scratch_col.data, full_col_bytes, cuda.device()};
    std::vector<distributed::PeerTransfer> transfers;
    transfers.reserve(vtp - 1U);

    // Exchange 1 column at a time: contiguous slices, zero persistent recv_logits, zero cudaMemcpy2DAsync.
    for (std::uint32_t c = 0; c < slot_cols; ++c) {
        const bool store_col = (full_logits_out != nullptr && c < active_cols);
        MemorySpan dst_col =
            store_col ? MemorySpan{static_cast<std::byte*>(full_logits_out->data) +
                                       std::size_t(c) * full_col_bytes,
                                   full_col_bytes, cuda.device()}
                      : scratch_span;
        transfers.clear();
        for (std::uint32_t p = 0; p < vtp; ++p) {
            if (p == self_rank_) continue;
            const auto& pr      = cfg_.shard_ranges[p];
            const auto send_off = (std::size_t(p) * slot_cols + c) * self_col_bytes;
            const auto recv_off = std::size_t(pr.begin) * elem_bytes;
            const auto recv_len = std::size_t(pr.size) * elem_bytes;
            transfers.push_back(
                {p,
                 ConstMemorySpan{static_cast<const std::byte*>(local_l_span.data) + send_off,
                                 self_col_bytes, cuda.device()},
                 dst_col.subspan(recv_off, recv_len)});
        }
        group_.exchange(transfers, cuda);
        if (store_col) {
            const auto& sr      = cfg_.shard_ranges[self_rank_];
            const auto send_off = (std::size_t(self_rank_) * slot_cols + c) * self_col_bytes;
            copy_bytes_async(dst_col.subspan(std::size_t(sr.begin) * elem_bytes, self_col_bytes),
                             local_l_span.subspan(send_off, self_col_bytes), cuda);
        }
    }
}
#endif

} // namespace ninfer::models
