#include "models/qwen4_exp/execution/workspace.h"
#include "models/common/moe/distributed_moe.h"
#include "models/common/vocabulary.h"
#include "core/platform.h"
#include "ninfer/ops/gdn_control.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_split.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/target_logprobs.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp::execution {
SequenceParallelPolicy sequence_parallel_policy(std::uint32_t ranks) {
    return NINFER_TARGET_SPARK && ranks == 2 ? SequenceParallelPolicy{2, 129}
                                             : SequenceParallelPolicy{};
}

namespace {
std::size_t linear(const ops::LinearProfile& p, int first, int last) {
    return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last);
}

std::size_t body(const ModelProfile& p, const EngineOptions& options, std::uint32_t max_local_tokens,
                 int first, int last, int batch, bool prefill, bool mtp, int sm_count,
                 const moe::Plan* offload, bool ragged = false) {
    const auto policy = p.local.pp_size == 1 ? sequence_parallel_policy(p.local.size)
                                             : SequenceParallelPolicy{};
    if (prefill && !mtp && policy.minimum_columns && first < policy.minimum_columns &&
        last >= policy.minimum_columns)
        return std::max(body(p, options, max_local_tokens, first, policy.minimum_columns - 1, batch,
                             prefill, mtp, sm_count, offload, ragged),
                        body(p, options, max_local_tokens, policy.minimum_columns, last, batch,
                             prefill, mtp, sm_count, offload, ragged));
    WorkspaceLayoutBuilder a;
    const auto columns = dimension(std::uint64_t(last) * batch),
               minimum = dimension(std::uint64_t(first) * batch);
    const auto partition =
        prefill && !mtp ? policy.partition(columns, p.local.tp_rank) : TokenPartition(columns);
    const auto local_minimum =
        partition.split() ? policy.partition(minimum, p.local.tp_rank).count : minimum;
    (void)workspace::roots(a, p.config.text, columns, partition.padded);
    const auto scratch = [&](std::size_t bytes) {
        auto scope = a.scope();
        (void)a.alloc_bytes(bytes);
    };
    if (mtp) {
        auto scope = a.scope();
        (void)workspace::mtp_stem(a, p.config.text, columns);
        scratch(linear(p.mtp->fc_embedding, minimum, columns));
        scratch(linear(p.mtp->fc_hidden,
                       dimension(std::uint64_t(p.config.text.hc.streams) * minimum),
                       dimension(std::uint64_t(p.config.text.hc.streams) * columns)));
    } else if (p.text.ple) {
        auto scope = a.scope();
        (void)workspace::ple(a, p.config.text, columns, prefill);
        scratch(linear(*p.text.ple, minimum, columns));
    }
    const auto layer = [&](const BlockProfile& layer, bool local) {
        const int lo = local ? local_minimum : minimum;
        const int hi = local ? partition.count : columns;
        scratch(ops::hc_mix_workspace_capacity_bytes(layer.attention_hc, lo, hi));
        {
            auto scope = a.scope();
            if (const auto* g = std::get_if<GdnProfile>(&layer.mixer)) {
                (void)workspace::gdn(a, p.local.gdn, columns, prefill);
                scratch(
                    ops::gdn_control_proj_workspace_capacity_bytes(g->control, minimum, columns));
                if (prefill) {
                    scratch(ops::linear_split_workspace_capacity_bytes(g->input, g->input_rows,
                                                                       first, last));
                    const auto kh = dimension(p.local.gdn.key_heads);
                    const auto vh = dimension(p.local.gdn.value_heads);
                    scratch(ragged ? ops::gated_delta_net_ragged_workspace_capacity_bytes(
                                         kh, vh, 1, last, 1, options.max_concurrency)
                                   : ops::gated_delta_net_workspace_capacity_bytes(kh, vh, first,
                                                                                   last));
                } else if (last == 1) {
                    scratch(ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                        g->input, batch, 1, 1));
                } else {
                    scratch(ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
                        g->input, batch, first, last));
                }
                scratch(linear(g->output, minimum, columns));
            } else {
                const auto& q = std::get<QsaProfile>(layer.mixer);
                (void)workspace::qsa(a, p.local.qsa, columns, (prefill || mtp) && !ragged);
                scratch(qsa_projection_workspace_bytes(q, minimum, columns));
                const auto buckets = ops::ContextBucketRange::through(options.max_context);
                const auto qh      = dimension(p.local.qsa.query_heads);
                const auto kh      = dimension(p.local.qsa.kv_heads);
                if (ragged) {
                    const auto segments = dimension(options.max_concurrency);
                    scratch(ops::qsa_prepare_update_ragged_workspace_capacity_bytes(1, last, 1,
                                                                                    segments));
                    scratch(ops::qsa_indexer_ragged_workspace_capacity_bytes(buckets, 1, last, 1,
                                                                             segments));
                    scratch(ops::qsa_sparse_gqa_ragged_workspace_capacity_bytes(
                        options.kv_cache, qh, kh, buckets, 1, last, 1, segments, sm_count));
                } else {
                    scratch(ops::qsa_indexer_workspace_capacity_bytes(buckets, batch, first, last));
                    scratch(ops::qsa_sparse_gqa_workspace_capacity_bytes(
                        options.kv_cache, qh, kh, buckets, batch, first, last, sm_count));
                }
                scratch(linear(q.output, minimum, columns));
            }
        }
        scratch(ops::hc_mix_workspace_capacity_bytes(layer.moe_hc, lo, hi));
        const bool use_dist_moe =
            mtp ? (p.local.mtp_ep_size > p.local.size) : (p.local.ep_size > p.local.size);
        if (use_dist_moe) {
            const auto ep_sz     = mtp ? p.local.mtp_ep_size : p.local.ep_size;
            const auto chunk_cap = moe::distributed_moe_chunk_capacity(max_local_tokens);
            const auto max_recv = dimension(std::uint64_t(ep_sz) * chunk_cap);
            const int local_hi  = std::min<int>(columns, dimension(chunk_cap));
            const int local_lo  = std::min<int>(minimum, local_hi);
            const moe::DistributedMoeWorkspaceSpec spec{
                .router         = moe::DistributedMoeRouterKind::SoftmaxGated,
                .shared         = moe::DistributedMoeSharedKind::GatedShared,
                .routed         = layer.moe.math.routed,
                .shared_profile = layer.moe.math.shared};
            scratch(moe::distributed_moe_workspace_bytes(spec, local_lo, local_hi, max_recv));
        } else {
            scratch(moe::softmax_workspace_bytes(layer.moe.math, ops::MoeEpilogue::Write, minimum,
                                                 columns, layer.moe.subset));
        }
        if (!mtp && offload) {
            scratch(offload->workspace_bytes(layer.moe.bank, minimum, columns, !prefill));
        }
    };
    if (mtp)
        layer(p.mtp->layer, false);
    else
        for (std::size_t i = 0; i < p.text.layers.size(); ++i)
            layer(p.text.layers[i],
                  partition.split() && p.local.layer_begin + i >= p.config.text.ple.layer);
    if (mtp) {
        scratch(ops::hc_mix_workspace_capacity_bytes(p.mtp->final_hc, local_minimum,
                                                     partition.count));
    } else if (p.text.final_hc) {
        scratch(ops::hc_mix_workspace_capacity_bytes(*p.text.final_hc, local_minimum,
                                                     partition.count));
    }
    if (!mtp && !prefill && options.purpose == EnginePurpose::Generation && p.text.head)
        scratch(linear(*p.text.head, minimum, columns));
    return a.peak_bytes();
}

std::size_t history(const ModelProfile& p, int first, int last, int batch, bool partitioned = false,
                    int ragged_segments = 0) {
    WorkspaceLayoutBuilder a;
    const auto columns = dimension(std::uint64_t(last) * batch),
               minimum = dimension(std::uint64_t(first) * batch);
    const auto& mtp    = *p.mtp;
    const TokenPartition partition(columns, partitioned ? p.local.size : 1,
                                   partitioned ? p.local.tp_rank : 0);
    const int local_minimum = TokenPartition(minimum, partition.ranks, partition.rank).count;
    (void)workspace::history_roots(a, p.config.text, partition.count, partition.padded);
    const auto scratch = [&](std::size_t bytes) {
        auto scope = a.scope();
        (void)a.alloc_bytes(bytes);
    };
    {
        auto scope = a.scope();
        (void)workspace::mtp_stem(a, p.config.text, partition.count, columns);
        scratch(linear(mtp.fc_embedding, local_minimum, partition.count));
        scratch(linear(mtp.fc_hidden,
                       dimension(std::uint64_t(p.config.text.hc.streams) * local_minimum),
                       dimension(std::uint64_t(p.config.text.hc.streams) * partition.count)));
    }
    scratch(ops::hc_mix_workspace_capacity_bytes(mtp.history.mix, local_minimum, partition.count));
    {
        auto scope = a.scope();
        (void)workspace::qsa_history(a, p.local.qsa, columns, !ragged_segments);
        scratch(ops::linear_split_workspace_capacity_bytes(
            {mtp.history.input, {}}, mtp.history.output_rows, minimum, columns));
        if (ragged_segments)
            scratch(ops::qsa_prepare_kv_update_ragged_workspace_capacity_bytes(1, last, 1,
                                                                               ragged_segments));
    }
    return a.peak_bytes();
}
} // namespace

WorkspacePlan plan_workspace(const ModelProfile& p, const EngineOptions& o, std::uint32_t chunk,
                             std::int32_t sm_count, const moe::Plan* offload) {
    WorkspacePlan out;
    const auto max_local_tokens = static_cast<std::uint32_t>(std::max<std::uint64_t>(
        chunk, std::uint64_t(o.max_concurrency) * (o.speculative.draft_tokens + 1ULL)));
    out.prefill = body(p, o, max_local_tokens, 1, chunk, 1, true, false, sm_count, offload);
    if (o.purpose == EnginePurpose::Generation)
        out.prefill = std::max(
            out.prefill, body(p, o, max_local_tokens, 1, chunk, 1, true, false, sm_count, offload, true));
    for (std::uint32_t b = 1; b <= o.max_concurrency; ++b) {
        out.ordinary = std::max(
            out.ordinary, body(p, o, max_local_tokens, 1, 1, b, false, false, sm_count, offload));
        if (p.mtp) {
            out.verify = std::max(
                out.verify, body(p, o, max_local_tokens, 2, o.speculative.draft_tokens + 1, b,
                                 false, false, sm_count, offload));
            out.mtp = std::max(
                out.mtp, body(p, o, max_local_tokens, 1, 1, b, false, true, sm_count, nullptr));
            out.history = std::max(out.history, history(p, 1, o.speculative.draft_tokens, b));
        }
    }
    if (p.mtp) {
        const auto policy    = sequence_parallel_policy(p.local.size);
        const int replicated = policy.minimum_columns
                                   ? std::min(dimension(chunk), policy.minimum_columns - 1)
                                   : dimension(chunk);
        out.history          = std::max(out.history, history(p, 1, replicated, 1));
        const auto segments  = dimension(o.max_concurrency);
        out.history          = std::max(out.history, history(p, 1, replicated, 1, false, segments));
        if (policy.minimum_columns && chunk >= std::uint32_t(policy.minimum_columns))
            out.history =
                std::max(out.history, history(p, policy.minimum_columns - 1, chunk, 1, true));
        if (policy.minimum_columns && chunk >= std::uint32_t(policy.minimum_columns))
            out.history =
                std::max(out.history, history(p, policy.minimum_columns, chunk, 1, true, segments));
    }
    const auto head_columns =
        o.purpose == EnginePurpose::CausalScoring
            ? std::min(chunk, 1024U)
            : dimension(std::uint64_t(o.max_concurrency) * (o.speculative.draft_tokens + 1));
    const bool coupled_vocab =
        o.purpose == EnginePurpose::Generation && p.text.head &&
        p.local.vocab_tp_size > p.local.size;
    const int head_linear_cols =
        coupled_vocab ? dimension(std::uint64_t(head_columns) * p.local.vocab_tp_size)
                      : static_cast<int>(head_columns);
    const int mtp_linear_cols =
        coupled_vocab ? dimension(std::uint64_t(o.max_concurrency) * p.local.vocab_tp_size)
                      : static_cast<int>(o.max_concurrency);
    if (p.text.head) out.finish = linear(*p.text.head, 1, head_linear_cols);
    if (p.mtp) out.finish = std::max(out.finish, linear(p.mtp->head, 1, mtp_linear_cols));
    if (o.purpose == EnginePurpose::Generation && p.text.head) {
        const bool distributed = p.local.vocab_tp_size > 1;
        const int vocab        = dimension(p.local.vocabulary);
        if (o.speculative.draft_tokens) {
            out.finish = std::max(
                out.finish,
                Vocabulary::workspace_bytes(vocab, o.max_concurrency, Vocabulary::candidates,
                                            ops::CandidateFormat::KeysWithLse, distributed));
            if (p.mtp)
                out.finish = std::max(
                    out.finish,
                    Vocabulary::workspace_bytes(vocab, o.max_concurrency,
                                                Vocabulary::greedy_candidates,
                                                ops::CandidateFormat::KeysWithLse, distributed));
        }
        out.finish =
            std::max(out.finish,
                     Vocabulary::workspace_bytes(vocab, head_columns, Vocabulary::candidates,
                                                 ops::CandidateFormat::Keys, distributed));
#if NINFER_ENABLE_DISTRIBUTED
        if (coupled_vocab) {
            const auto vcfg = CoupledVocabExecutor::make_config(
                p.config.text.hidden, p.config.text.vocabulary,
                static_cast<std::uint32_t>(head_columns), p.local.vocab_tp_size, p.public_tokens);
            out.finish = std::max(
                out.finish, CoupledVocabExecutor::workspace_bytes(p.local.vocab_tp_rank, vcfg));
            out.finish = std::max(
                out.finish,
                Vocabulary::workspace_bytes(dimension(p.config.text.vocabulary), head_columns,
                                            Vocabulary::candidates,
                                            ops::CandidateFormat::KeysWithLse, false));
        }
#endif
    }
    if (o.purpose == EnginePurpose::CausalScoring && p.text.head) {
        WorkspaceLayoutBuilder a;
        (void)workspace::score(a, p.local.vocabulary, head_columns);
        if (p.local.vocab_tp_size > 1) {
            (void)a.alloc(DType::FP32, {3, static_cast<int>(head_columns)});
            (void)a.alloc(DType::FP32,
                          {3, static_cast<int>(head_columns), dimension(p.local.vocab_tp_size)});
            out.finish =
                std::max(out.finish, ops::vocabulary_logprob_stats_workspace_capacity_bytes(
                                         p.local.vocabulary, head_columns));
        }
        (void)a.alloc_bytes(out.finish);
        out.finish = a.peak_bytes();
    }
    out.general_bytes =
        std::max({out.prefill, out.ordinary, out.verify, out.mtp, out.history, out.finish});
    out.bytes = out.general_bytes;
    if (p.vision) {
        out.vision = qwen::VisionContext::plan_resources(*p.config.vision, *p.vision, o.max_context,
                                                         o.vision_memory_budget_bytes);
        out.bytes  = std::max(out.bytes, out.vision->encoder.workspace_bytes);
    }
    return out;
}
} // namespace ninfer::models::qwen4_exp::execution
