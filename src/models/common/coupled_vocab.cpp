#include "common/coupled_vocab.h"

#include "ninfer/core/device.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::common {
namespace {

constexpr auto kWords = ops::kShardSummaryI64Words;
constexpr ops::LogprobOutputs kNoLogprobs{};

void gather(comm::CollectiveGroup& group, const Tensor& src, Tensor& dst,
            const ExecutionView& exec) {
    group.enqueue({comm::Collective::AllGather, src.dtype, static_cast<std::size_t>(src.numel())},
                  src.const_memory_span(), dst.memory_span(), &exec);
}

// The receive tensor has one contiguous slice per vocabulary shard. In a
// cross-replica group each sender computed a different slice for each peer.
void exchange(const CoupledVocabConfig& cfg, const Tensor& local, Tensor& result,
              const ExecutionView& exec) {
    const auto op = cfg.vtp_replicas > 1 ? comm::Collective::AllToAll : comm::Collective::AllGather;
    const auto count = static_cast<std::size_t>(result.numel()) / cfg.vtp_size;
    cfg.vtp_group->enqueue({op, result.dtype, count}, local.const_memory_span(),
                           result.memory_span(), &exec);
}

Tensor gather_hidden(const CoupledVocabConfig& cfg, const Tensor& hidden, WorkspaceArena& ws,
                     const ExecutionView& exec) {
    if (cfg.vtp_replicas == 1) return hidden;
    auto input =
        ws.alloc_tensor(DType::BF16, {hidden.ne[0], hidden.ne[1] * static_cast<int>(cfg.vtp_size)});
    gather(*cfg.vtp_group, hidden, input, exec);
    return input;
}

Tensor gather_drafts(const CoupledVocabConfig& cfg, const Tensor& drafts, WorkspaceArena& ws,
                     const ExecutionView& exec) {
    if (cfg.vtp_replicas == 1 || !drafts.data) return drafts;
    const auto depth = drafts.ne[0], batch = drafts.ne[1];
    auto all     = ws.alloc_tensor(DType::I32, {depth, batch * static_cast<int>(cfg.vtp_size)});
    auto scratch = ws.scope();
    auto local   = drafts;
    if (!drafts.is_contiguous()) {
        local            = ws.alloc_tensor(DType::I32, {depth, batch});
        const auto bytes = depth * sizeof(std::int32_t);
        const auto pitch = static_cast<std::size_t>(drafts.nb[1]);
        const ConstMemorySpan src{static_cast<const std::byte*>(drafts.data),
                                  pitch * (batch - 1) + bytes, drafts.memory_kind,
                                  drafts.device_id};
        copy_rows_async(local.memory_span(), bytes, src, pitch, bytes, batch, exec);
    }
    gather(*cfg.vtp_group, local, all, exec);
    return all;
}

ops::CandidateSpec top1_spec(const CoupledVocabConfig& cfg) {
    return {.kind         = ops::CandidateKind::Top1,
            .k            = 1,
            .token_begin  = cfg.shard_begin,
            .token_domain = cfg.vocab_size};
}

std::size_t linear_scratch(const CoupledVocabConfig& cfg, int columns) {
    return ops::linear_workspace_capacity_bytes(cfg.lm_head_qtype, cfg.lm_head_layout,
                                                cfg.shard_rows, cfg.hidden_size, cfg.policy, 1,
                                                columns);
}

} // namespace

CoupledVocabExecutor::CoupledVocabExecutor(const CoupledVocabConfig& cfg) : cfg_(cfg) {
    if (cfg_.vocab_size <= 0 || cfg_.shard_rows <= 0 || cfg_.hidden_size <= 0) {
        throw std::invalid_argument("CoupledVocabExecutor: invalid vocab/hidden geometry");
    }
    if (cfg_.vtp_size > 1U && cfg_.vtp_group == nullptr) {
        throw std::invalid_argument("CoupledVocabExecutor: vtp_group required when vtp_size > 1");
    }
    if (cfg_.vtp_rank >= cfg_.vtp_size || cfg_.vtp_replicas == 0 ||
        cfg_.vtp_size % cfg_.vtp_replicas != 0) {
        throw std::invalid_argument("CoupledVocabExecutor: invalid vocabulary group geometry");
    }
}

std::size_t CoupledVocabExecutor::workspace_bytes(const CoupledVocabConfig& cfg) {
    const int batch  = std::max(1, cfg.max_batch);
    const int width  = std::max(1, cfg.max_width);
    const int ranks  = static_cast<int>(cfg.vtp_size);
    const bool cross = cfg.vtp_replicas > 1;
    const int eff    = cross ? batch * ranks : batch;
    const int cols   = width * eff;
    SizingArena arena;
    {
        auto main = arena.scope();
        (void)arena.alloc_tensor(DType::I64, {kWords, width, eff});
        {
            auto reduce = arena.scope();
            (void)arena.alloc_tensor(DType::BF16, {cfg.shard_rows, cols});
            {
                auto projection = arena.scope();
                if (cross) (void)arena.alloc_tensor(DType::BF16, {cfg.hidden_size, cols});
                (void)arena.alloc_bytes(linear_scratch(cfg, cols));
            }
            {
                auto summaries = arena.scope();
                if (cross) {
                    const auto depth = std::max(1, width - 1);
                    (void)arena.alloc_tensor(DType::I32, {depth, eff});
                    auto compact = arena.scope();
                    (void)arena.alloc_tensor(DType::I32, {depth, batch});
                }
                (void)arena.alloc_bytes(
                    ops::vocab_reduce_shards_workspace_bytes(cfg.shard_rows, cols));
            }
            if (ranks == 1) (void)arena.alloc_tensor(DType::U8, {width, batch});
        }
        if (ranks > 1) (void)arena.alloc_tensor(DType::I64, {kWords, width, batch, ranks});
    }
    if (cross) {
        auto commit = arena.scope();
        (void)arena.alloc_tensor(DType::I32, {width + 2, batch});
        (void)arena.alloc_tensor(DType::I32, {width + 2, batch, ranks});
    }
    {
        auto proposal = arena.scope();
        (void)arena.alloc_tensor(DType::I64, {1, 1, batch, ranks});
        if (cross) (void)arena.alloc_tensor(DType::BF16, {cfg.hidden_size, eff});
        if (ranks > 1) (void)arena.alloc_tensor(DType::I64, {1, eff});
        (void)arena.alloc_bytes(ops::linear_candidates_workspace_capacity_bytes(
            cfg.lm_head_qtype, cfg.lm_head_layout, cfg.shard_rows, cfg.hidden_size, top1_spec(cfg),
            cfg.policy, 1, eff));
    }
    return arena.peak_bytes();
}

CoupledVocabExecutor::Reduction
CoupledVocabExecutor::reduce(const Tensor& hidden, const Weight& head,
                             const SamplingBatchView& batch, std::int32_t width,
                             const Tensor& drafts_local, ops::SamplePurpose purpose,
                             WorkspaceArena& workspace, const ExecutionView& exec) const {
    const int ranks               = static_cast<int>(cfg_.vtp_size);
    const int b                   = hidden.ne[1] / width;
    const int eff                 = cfg_.vtp_replicas > 1 ? b * ranks : b;
    auto local                    = workspace.alloc_tensor(DType::I64, {kWords, width, eff});
    const auto project_and_reduce = [&] {
        auto logits = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, width, eff});
        {
            auto projection  = workspace.scope();
            const auto input = gather_hidden(cfg_, hidden, workspace, exec);
            auto flat        = logits.view({cfg_.shard_rows, width * eff});
            ops::linear(input, head, flat, cfg_.policy, workspace, exec);
        }
        auto scratch      = workspace.scope();
        const auto drafts = gather_drafts(cfg_, drafts_local, workspace, exec);
        ops::vocab_reduce_shards(logits, cfg_.shard_begin, cfg_.vocab_size, batch.rows_all_dev,
                                 batch.valid_columns_all, drafts, batch.positions_all,
                                 batch.nonces_all, purpose, batch.penalties, batch.masks, local,
                                 workspace, exec);
        return logits;
    };

    if (ranks == 1) { return {local.view({kWords, width, b, 1}), project_and_reduce()}; }
    {
        auto scratch = workspace.scope();
        project_and_reduce();
    }
    auto gathered = workspace.alloc_tensor(DType::I64, {kWords, width, b, ranks});
    exchange(cfg_, local, gathered, exec);
    return {gathered, {}};
}

void CoupledVocabExecutor::sample_step(const Tensor& hidden, const Weight& lm_head,
                                       const SamplingBatchView& batch, ops::SamplePurpose purpose,
                                       Tensor& out_tokens, Tensor top1_probabilities,
                                       WorkspaceArena& workspace, const ExecutionView& exec,
                                       const ops::LogprobOutputs* logprobs,
                                       const Tensor& drafts_local) const {
    const auto b = hidden.ne[1];
    if (b <= 0) return;
    auto scope = workspace.scope();
    const auto drafts =
        drafts_local.data && drafts_local.ne[1] != b ? drafts_local.view({1, b}) : drafts_local;
    const auto result = reduce(hidden, lm_head, batch, 1, drafts, purpose, workspace, exec);
    const auto& lp    = logprobs ? *logprobs : kNoLogprobs;
    auto flags        = cfg_.vtp_size == 1 ? workspace.alloc_tensor(DType::U8, {b}) : Tensor{};
    ops::sample_from_summaries(result.summaries, batch.rows_local_dev, batch.positions_local,
                               batch.nonces_local, purpose, out_tokens, top1_probabilities, lp,
                               batch.live_rows_local, flags, exec);
    if (cfg_.vtp_size == 1) {
        ops::local_exact_tail_sample(result.logits, cfg_.shard_begin, cfg_.vocab_size,
                                     batch.rows_local_dev, batch.positions_local,
                                     batch.nonces_local, purpose, batch.penalties, batch.masks,
                                     result.summaries, flags, out_tokens, lp, exec);
    }
}

void CoupledVocabExecutor::verify_and_accept(const Tensor& hidden, const Weight& lm_head,
                                             const SamplingBatchView& batch,
                                             const Tensor& drafts_local,
                                             const Tensor& current_extents, Tensor& licensed_tokens,
                                             Tensor& licensed_counts, WorkspaceArena& workspace,
                                             const ExecutionView& exec, const Tensor& proposal_ids,
                                             const Tensor& proposal_probs,
                                             const ops::LogprobOutputs* logprobs) const {
    const auto width = drafts_local.ne[0] + 1;
    const auto b     = drafts_local.ne[1];
    if (b <= 0) return;
    auto scope        = workspace.scope();
    const auto result = reduce(hidden, lm_head, batch, width, drafts_local,
                               ops::SamplePurpose::SpeculativeBonus, workspace, exec);
    const auto& lp    = logprobs ? *logprobs : kNoLogprobs;
    auto flags = cfg_.vtp_size == 1 ? workspace.alloc_tensor(DType::U8, {width, b}) : Tensor{};
    ops::verify_accept_from_summaries(result.summaries, batch.rows_local_dev, drafts_local,
                                      proposal_ids, proposal_probs, current_extents,
                                      batch.positions_local, batch.nonces_local, licensed_tokens,
                                      licensed_counts, lp, batch.live_rows_local, flags, exec);
    if (cfg_.vtp_size == 1) {
        ops::local_exact_tail_verify(
            result.logits, cfg_.shard_begin, cfg_.vocab_size, batch.rows_local_dev, drafts_local,
            proposal_ids, proposal_probs, current_extents, batch.positions_local,
            batch.nonces_local, batch.penalties, batch.masks, result.summaries, flags,
            licensed_tokens, licensed_counts, lp, exec);
    }
}

void CoupledVocabExecutor::commit_and_sync_penalties(
    const Tensor& licensed_tokens, const Tensor& licensed_counts, const Tensor& table_rows,
    const SamplingBatchView& batch, bool is_token_authority, Tensor& last_tokens,
    Tensor commit_col_out, Tensor accept_count_out, WorkspaceArena& workspace,
    const ExecutionView& exec) const {
    auto scope       = workspace.scope();
    const bool cross = cfg_.vtp_replicas > 1;
    const auto b     = table_rows.ne[0];
    const auto width = licensed_counts.data ? licensed_tokens.ne[0] : 1;
    auto record      = cross ? workspace.alloc_tensor(DType::I32, {width + 2, b}) : Tensor{};
    const auto* rows = (!cross || is_token_authority) ? batch.rows_local_dev : nullptr;
    ops::commit_tokens_and_penalties(licensed_tokens, licensed_counts, table_rows,
                                     batch.live_rows_local, rows, last_tokens, batch.penalties,
                                     commit_col_out, accept_count_out, record, exec);
    if (cross) {
        auto all =
            workspace.alloc_tensor(DType::I32, {width + 2, b, static_cast<int>(cfg_.vtp_size)});
        gather(*cfg_.vtp_group, record, all, exec);
        ops::update_sharded_penalties_from_gathered(all, batch.penalties, exec);
    }
}

void CoupledVocabExecutor::propose_top1(const Tensor& hidden, const Weight& lm_head,
                                        const Tensor& live_rows, Tensor& out_tokens,
                                        WorkspaceArena& workspace,
                                        const ExecutionView& exec) const {
    auto scope       = workspace.scope();
    const auto b     = hidden.ne[1];
    const auto ranks = static_cast<int>(cfg_.vtp_size);
    auto keys        = workspace.alloc_tensor(DType::I64, {1, 1, b, ranks});
    const auto input = gather_hidden(cfg_, hidden, workspace, exec);
    auto local =
        ranks > 1 ? workspace.alloc_tensor(DType::I64, {1, input.ne[1]}) : keys.view({1, b});
    ops::linear_candidates(input, lm_head, local, top1_spec(cfg_), cfg_.policy, workspace, exec);
    if (ranks > 1) exchange(cfg_, local, keys, exec);
    ops::reduce_top1_candidates(keys, live_rows, out_tokens, exec);
}

std::size_t CoupledVocabExecutor::markov_workspace_bytes(const CoupledVocabConfig& cfg) {
    constexpr auto k = ops::kMarkovProposalCandidates;
    const auto ranks = static_cast<int>(cfg.vtp_size);
    const bool cross = cfg.vtp_replicas > 1;
    const auto batch = std::max(1, cfg.max_batch);
    const auto eff   = cross ? batch * ranks : batch;
    const auto cols  = eff * kMarkovSteps;
    SizingArena arena;
    (void)arena.alloc_tensor(DType::BF16, {cfg.shard_rows, kMarkovSteps, eff});
    {
        auto projection = arena.scope();
        if (cross) (void)arena.alloc_tensor(DType::BF16, {cfg.hidden_size, cols});
        (void)arena.alloc_bytes(linear_scratch(cfg, cols));
    }
    if (cross) {
        (void)arena.alloc_tensor(DType::I32, {eff});                   // gathered anchors
        (void)arena.alloc_tensor(DType::I32, {eff, kMarkovSteps - 1}); // step-major all drafts
        (void)arena.alloc_tensor(DType::I32, {batch});                 // local step draft
    }
    (void)arena.alloc_tensor(DType::I64, {k, 1, batch, ranks});
    if (ranks > 1) (void)arena.alloc_tensor(DType::I64, {k, 1, eff});
    {
        auto scratch = arena.scope();
        (void)arena.alloc_bytes(
            ops::markov_logits_candidates_workspace_capacity_bytes(cfg.shard_rows, eff, k));
    }
    return arena.peak_bytes();
}

void CoupledVocabExecutor::propose_markov_block(
    const Tensor& hidden, const Weight& proposal_head, const Weight& markov_embed,
    const Weight& markov_head, const SamplingBatchView& batch, const Tensor& anchors,
    Tensor& drafts_local, Tensor& proposal_ids_local, Tensor& proposal_probs_local,
    WorkspaceArena& workspace, const ExecutionView& exec) const {
    constexpr auto k      = ops::kMarkovProposalCandidates;
    constexpr auto format = ops::CandidateFormat::Keys;
    const auto ranks      = static_cast<int>(cfg_.vtp_size);
    const bool cross      = cfg_.vtp_replicas > 1;
    const int b           = hidden.ne[2];
    const int eff         = cross ? b * ranks : b;
    if (!batch.rows_all_dev || !batch.rows_local_dev || hidden.ne[0] != cfg_.hidden_size ||
        hidden.ne[1] != kMarkovSteps || b <= 0 || hidden.ne[3] != 1 || !hidden.is_contiguous() ||
        anchors.dtype != DType::I32 || anchors.ne[0] != b || anchors.numel() != b ||
        !anchors.is_contiguous() || drafts_local.ne[0] != kMarkovSteps ||
        drafts_local.ne[1] != b || proposal_ids_local.ne[0] != k ||
        proposal_ids_local.ne[1] != kMarkovSteps || proposal_ids_local.ne[2] != b ||
        proposal_probs_local.ne[0] != k || proposal_probs_local.ne[1] != kMarkovSteps ||
        proposal_probs_local.ne[2] != b) {
        throw std::invalid_argument(
            "Markov block expects [H, 5, B] hidden, local [B] anchors, and [5, B] / [20, 5, B] "
            "outputs");
    }
    auto scope     = workspace.scope();
    auto logits_3d = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, kMarkovSteps, eff});
    {
        auto projection  = workspace.scope();
        const auto input = gather_hidden(cfg_, hidden.view({cfg_.hidden_size, kMarkovSteps * b}),
                                         workspace, exec);
        auto flat        = logits_3d.view({cfg_.shard_rows, kMarkovSteps * eff});
        ops::linear(input, proposal_head, flat, cfg_.policy, workspace, exec);
    }

    auto prev = anchors;
    if (cross) {
        prev = workspace.alloc_tensor(DType::I32, {eff});
        gather(*cfg_.vtp_group, anchors, prev, exec);
    }
    Tensor all_drafts_sm =
        cross ? workspace.alloc_tensor(DType::I32, {eff, kMarkovSteps - 1}) : Tensor{};
    Tensor local_step_draft = cross ? workspace.alloc_tensor(DType::I32, {b}) : Tensor{};
    const Tensor history    = cross ? all_drafts_sm.permute({1, 0, 2, 3}) : drafts_local;

    auto keys = workspace.alloc_tensor(DType::I64, {k, 1, b, ranks});
    auto local =
        ranks > 1 ? workspace.alloc_tensor(DType::I64, {k, 1, eff}) : keys.view({k, 1, b});
    for (int step = 0; step < kMarkovSteps; ++step) {
        auto scratch             = workspace.scope();
        const Tensor step_logits = logits_3d.slice(1, step, 1).permute({0, 2, 1, 3});
        ops::markov_logits_candidates(step_logits, prev, markov_embed, markov_head,
                                      cfg_.shard_begin, cfg_.vocab_size, batch.rows_all_dev,
                                      batch.masks, history, step, batch.live_rows_all, format,
                                      local, nullptr, workspace, exec);
        if (ranks > 1) exchange(cfg_, local, keys, exec);
        const bool need_sync = cross && (step + 1 < kMarkovSteps);
        ops::sample_proposal_candidates(keys, format, batch.rows_local_dev, batch.positions_local,
                                        batch.nonces_local, step, batch.live_rows_local,
                                        drafts_local, proposal_ids_local, proposal_probs_local,
                                        need_sync ? local_step_draft : Tensor{}, exec);
        if (step + 1 < kMarkovSteps) {
            if (cross) {
                auto step_all = all_drafts_sm.slice(1, step, 1).view({eff});
                gather(*cfg_.vtp_group, local_step_draft, step_all, exec);
                prev = step_all;
            } else {
                prev = drafts_local.slice(0, step, 1).permute({1, 0, 2, 3});
            }
        }
    }
}

} // namespace ninfer::models::common
