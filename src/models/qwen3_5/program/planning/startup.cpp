#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/dense_mlp.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/common/moe/execution.h"
#include "models/common/context/storage.h"
#include "models/common/vocabulary.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/planning.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/work.h"
#include "models/common/qwen/vision/vision.h"
#include "models/qwen3_5/execution/workspace.h"
#include "core/device.h"
#include "core/platform.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/gdn_control.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::detail {
namespace {

using execution::dimension;
namespace workspace = execution::workspace;

enum class GdnWorkspacePath : std::uint8_t {
    Prefill,
    Snapshot,
    ReplayRecord,
};

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

ResourceLayout persistent_layout(const SequencePlanImpl& plan) {
    const auto& profile = *plan.profile;
    const auto& config  = profile.config.text;
    ResourceSpec spec;
    spec.decoder = {
        .full_attention_layers = config.full_attention_layers,
        .mtp_layers            = 1,
        .capacity              = plan.capacity,
        .kv_heads              = dimension(config.attention->num_key_value_heads),
        .attention_head_dim    = dimension(config.attention->head_dim),
        .kv_storage            = plan.kv_storage,
        .enable_mtp            = plan.features.mtp(),
        .kv_table_rows         = dimension(plan.max_concurrency),
    };
    spec.state_images = {
        .linear =
            {
                .layers        = config.linear_attention_layers,
                .conv_channels = config.gdn ? dimension(config.gdn->conv_channels()) : 0,
                .conv_width    = config.gdn ? dimension(config.gdn->linear_conv_kernel_dim - 1) : 0,
                .value_heads   = config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0,
                .value_head_dim = config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0,
                .key_head_dim    = config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0,
                .conv_dtype      = DType::BF16,
                .recurrent_dtype = to_dtype(plan.linear_state_dtype),
            },
        .hidden = dimension(config.hidden_size),
    };
    if (plan.speculative_backend != SpeculativeBackend::None) {
        spec.replay_records = GdnReplayRecordSpec{
            .layers          = dimension(config.linear_attention_layers),
            .record_capacity = dimension(plan.max_concurrency),
            .width           = static_cast<std::int32_t>(plan.draft_window + 1),
            .conv_channels   = config.gdn ? dimension(config.gdn->conv_channels()) : 0,
            .qk_heads        = config.gdn ? dimension(config.gdn->linear_num_key_heads) : 0,
            .value_heads     = config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0,
            .key_dim         = config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0,
            .value_dim       = config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0,
        };
    }
    if (plan.features.masked_draft()) {
        const auto& draft              = *profile.config.draft;
        spec.state_images.dflash_local = DFlashLocalStateSpec{
            .layers   = draft.local_layer_count(),
            .capacity = draft.sliding_window.value_or(0),
            .kv_heads = dimension(draft.attention.num_key_value_heads),
            .head_dim = dimension(draft.attention.head_dim),
        };
        spec.dflash = DFlashPersistentSpec{
            .full_layers  = draft.full_layer_count(),
            .kv_heads     = dimension(draft.attention.num_key_value_heads),
            .head_dim     = dimension(draft.attention.head_dim),
            .feature_rows = dimension(config.hidden_size *
                                      static_cast<std::uint64_t>(draft.target_layer_ids.size())),
        };
    }
    spec.frame = {
        .hidden              = dimension(config.hidden_size),
        .output_rows         = dimension(config.vocab_size),
        .public_tokens       = dimension(profile.public_tokens),
        .prefill_chunk       = std::min(plan.prefill_chunk, plan.capacity),
        .batch_capacity      = plan.max_concurrency,
        .draft_window        = plan.draft_window,
        .backend             = plan.speculative_backend,
        .causal_scoring      = plan.causal_scoring,
        .vision              = plan.features.vision,
        .control_token_limit = profile.control_token_limit,
    };
    spec.context_bytes      = plan.context_bytes;
    spec.host_context_bytes = plan.context_cache.host_capacity_bytes.value_or(0);
    return plan_resources(spec);
}

WorkspaceSpec build_workspace_plan(const SequencePlanImpl& plan) {
    const auto& profile = *plan.profile;
    const auto& config  = profile.config.text;

    const std::uint32_t chunk_u32 = std::min(plan.prefill_chunk, plan.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        plan.draft_window >= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const auto chunk        = static_cast<std::int32_t>(chunk_u32);
    const auto batch_max    = dimension(plan.max_concurrency);
    const auto drafts       = static_cast<std::int32_t>(plan.draft_window);
    const auto verify       = drafts + 1;
    const auto text_buckets = ops::ContextBucketRange::through(plan.capacity);

    const auto matrix  = [](WorkspaceLayoutBuilder& layout, DType dtype, std::int32_t rows,
                           std::int32_t tokens) { (void)layout.alloc(dtype, {rows, tokens}); };
    const auto scratch = [](WorkspaceLayoutBuilder& layout, std::size_t bytes) {
        if (bytes == 0) { return; }
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    const auto finish = [](const WorkspaceLayoutBuilder& layout) { return layout.peak_bytes(1); };

    const auto text_common_root = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens) {
        (void)workspace::text_prefill_roots(layout, config, tokens, plan.features.vision ? 3 : 0,
                                            plan.features.vision ? tokens : 0);
    };
    const auto linear_scratch = [&](WorkspaceLayoutBuilder& layout, const ops::LinearProfile& p,
                                    int first, int last) {
        scratch(layout,
                ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last));
    };
    const auto add_scratch = [&](WorkspaceLayoutBuilder& layout, const ops::LinearProfile& p,
                                 int first, int last) {
        scratch(layout,
                ops::linear_add_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last));
    };
    const auto target_body = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                 std::int32_t last, TextPhase phase, GdnWorkspacePath path,
                                 std::int32_t batch_size, std::int32_t min_width,
                                 std::int32_t max_width, ops::ContextBucketRange buckets,
                                 bool packed_prefill = false) {
        for (const auto& block : profile.text.layers) {
            {
                auto stage = layout.scope();
                if (const auto* attention =
                        std::get_if<execution::AttentionProfile>(&block.mixer)) {
                    (void)workspace::text_attention_projection(layout, config, last);
                    scratch(layout, execution::attention_projection_workspace_bytes(*attention,
                                                                                    first, last));
                    (void)workspace::text_attention_results(layout, config, last);
                    const ops::AttentionHeadGeometry geometry{
                        dimension(config.attention->head_dim),
                        dimension(config.attention->num_attention_heads),
                        dimension(config.attention->num_key_value_heads)};
                    auto bytes = ops::causal_softmax_attention_workspace_capacity_bytes(
                        geometry, plan.kv_storage, buckets, batch_size, min_width, max_width,
                        plan.multiprocessor_count);
                    if (packed_prefill)
                        bytes = std::max(
                            bytes, ops::causal_softmax_attention_ragged_workspace_capacity_bytes(
                                       geometry, plan.kv_storage, buckets, first, last, 1,
                                       batch_max, plan.multiprocessor_count));
                    scratch(layout, bytes);
                    add_scratch(layout, attention->output, first, last);
                } else {
                    const auto& gdn = std::get<execution::GdnProfile>(block.mixer);
                    (void)workspace::gdn_control(layout, config, last);
                    scratch(layout, ops::gdn_norm_control_proj_workspace_capacity_bytes(
                                        gdn.control, first, last));
                    (void)workspace::gdn_projection(layout, config, last);
                    if (path == GdnWorkspacePath::Snapshot) {
                        scratch(layout, execution::gdn_snapshot_workspace_bytes(
                                            gdn, batch_size, min_width, max_width));
                    } else if (path == GdnWorkspacePath::ReplayRecord) {
                        scratch(layout, execution::gdn_record_workspace_bytes(
                                            gdn, batch_size, min_width, max_width));
                    } else {
                        (void)workspace::gdn_prefill_conv(layout, config, last);
                        scratch(layout,
                                execution::gdn_projection_workspace_bytes(gdn, first, last));
                    }
                    (void)workspace::gdn_recurrent_output(layout, config, last);
                    if (path == GdnWorkspacePath::Prefill) {
                        const auto qk = dimension(config.gdn->linear_num_key_heads);
                        const auto v  = dimension(config.gdn->linear_num_value_heads);
                        auto bytes =
                            ops::gated_delta_net_workspace_capacity_bytes(qk, v, first, last);
                        if (packed_prefill)
                            bytes = std::max(bytes,
                                             ops::gated_delta_net_ragged_workspace_capacity_bytes(
                                                 qk, v, first, last, 1, batch_max));
                        scratch(layout, bytes);
                    }
                    (void)workspace::gdn_normalized_output(layout, config, last);
                    add_scratch(layout, gdn.output, first, last);
                }
            }
            auto stage = layout.scope();
            (void)workspace::post_mixer_hidden(layout, config, last);
            if (const auto* dense = std::get_if<execution::DenseProfile>(&block.ffn)) {
                scratch(layout, execution::dense_mlp_workspace_bytes(*dense, first, last,
                                                                     execution::DenseMlpUse::Text));
            } else {
                const auto& p = std::get<execution::MoeLayerProfile>(block.ffn);
                auto bytes =
                    moe::workspace_bytes(p.math, ops::MoeEpilogue::AddResidual, first, last);
                if (plan.moe) {
                    bytes = std::max(bytes,
                                     plan.moe->workspace_bytes(p.bank, first, last,
                                                               path != GdnWorkspacePath::Prefill));
                }
                scratch(layout, bytes);
            }
        }
        if (!plan.causal_scoring) { linear_scratch(layout, profile.text.output_head, first, last); }
    };
    const auto verify_workspace = [&](std::int32_t batch) {
        std::size_t peak = 0;
        for (std::int32_t width = 2; width <= verify; ++width) {
            const auto columns = batch * width;
            WorkspaceLayoutBuilder target;
            matrix(target, DType::BF16, dimension(config.hidden_size), columns);
            target_body(target, columns, columns, TextPhase::Verify, GdnWorkspacePath::ReplayRecord,
                        batch, width, width, text_buckets);
            peak = std::max(peak, finish(target));
        }
        return peak;
    };
    const auto mtp_post_mixer = [&](WorkspaceLayoutBuilder& layout, int first, int last) {
        linear_scratch(layout, profile.mtp->output, first, last);
        if (const auto* dense = std::get_if<execution::DenseProfile>(&profile.mtp->ffn)) {
            scratch(layout, execution::dense_mlp_workspace_bytes(*dense, first, last,
                                                                 execution::DenseMlpUse::Mtp));
        } else {
            scratch(layout, moe::workspace_bytes(
                                std::get<execution::MoeLayerProfile>(profile.mtp->ffn).math,
                                ops::MoeEpilogue::AddResidual, first, last));
        }
    };
    const auto proposal_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t columns) {
        auto physical = config.vocab_size;
        if (plan.proposal_head == ProposalHead::Optimized) {
            matrix(layout, DType::BF16, dimension(profile.proposal->rows), columns);
            linear_scratch(layout, profile.proposal->head, columns, columns);
            physical = profile.proposal->rows;
        } else {
            linear_scratch(layout, profile.mtp->output_head, columns, columns);
        }
        scratch(layout, Vocabulary::workspace_bytes(dimension(physical), columns,
                                                    Vocabulary::greedy_candidates,
                                                    ops::CandidateFormat::KeysWithLse, false));
    };

    WorkspaceSpec out;
    WorkspaceLayoutBuilder text_prefill;
    text_common_root(text_prefill, chunk);
    target_body(text_prefill, 1, chunk, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                1, chunk, text_buckets, !plan.causal_scoring);
    if (!plan.causal_scoring) {
        scratch(text_prefill, Vocabulary::workspace_bytes(
                                  dimension(config.vocab_size), batch_max, Vocabulary::candidates,
                                  ops::CandidateFormat::Keys, false));
        linear_scratch(text_prefill, profile.text.output_head, 1, batch_max);
    }
    out.text_prefill = finish(text_prefill);

    if (plan.causal_scoring) {
        WorkspaceLayoutBuilder causal_score;
        matrix(causal_score, DType::BF16, dimension(config.vocab_size),
               static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::I32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::FP32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        linear_scratch(causal_score, profile.text.output_head, 1, kCausalScoreTile);
        out.causal_score = finish(causal_score);
    }

    if (!plan.causal_scoring) {
        for (std::int32_t batch = 1; batch <= dimension(plan.max_concurrency); ++batch) {
            WorkspaceLayoutBuilder ordinary;
            matrix(ordinary, DType::BF16, dimension(config.hidden_size), batch);
            target_body(ordinary, batch, batch, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::Snapshot, batch, 1, 1, text_buckets);
            scratch(ordinary,
                    Vocabulary::workspace_bytes(dimension(config.vocab_size), batch,
                                                Vocabulary::candidates,
                                                drafts ? ops::CandidateFormat::KeysWithLse
                                                       : ops::CandidateFormat::Keys,
                                                false));
            out.ordinary_round = std::max(out.ordinary_round, finish(ordinary));
        }
    }

    if (plan.features.mtp()) {
        const auto mtp_stem = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                  std::int32_t last) {
            (void)workspace::mtp_stem(layout, config, last, true);
            linear_scratch(layout, profile.mtp->input_projection, first, last);
        };
        const auto mtp_history = [&](std::int32_t first, std::int32_t last) {
            WorkspaceLayoutBuilder layout;
            mtp_stem(layout, first, last);
            const auto key_width = dimension(config.attention->key_width());
            matrix(layout, DType::BF16, key_width, last);
            matrix(layout, DType::BF16, key_width, last);
            scratch(layout, execution::mtp_kv_workspace_bytes(profile.mtp->projection,
                                                              *config.attention, first, last));
            matrix(layout, DType::BF16, key_width, last);
            return finish(layout);
        };
        const auto mtp_draft = [&](std::int32_t batch) {
            WorkspaceLayoutBuilder layout;
            mtp_stem(layout, batch, batch);
            (void)workspace::mtp_attention_projection(layout, config, batch);
            scratch(layout, execution::mtp_projection_workspace_bytes(profile.mtp->projection,
                                                                      batch, batch));
            (void)workspace::mtp_attention_results(layout, config, batch);
            scratch(layout,
                    ops::causal_softmax_attention_workspace_capacity_bytes(
                        {dimension(config.attention->head_dim),
                         dimension(config.attention->num_attention_heads),
                         dimension(config.attention->num_key_value_heads)},
                        plan.kv_storage, text_buckets, batch, 1, 1, plan.multiprocessor_count));
            (void)workspace::mtp_post_attention(layout, config, batch);
            mtp_post_mixer(layout, batch, batch);
            return finish(layout);
        };

        // Main, history writes, and draft steps reuse the workspace in sequence. Their inputs,
        // conditioning, and outputs live in the execution frame.
        out.mtp_prefill = std::max(out.text_prefill, mtp_history(1, chunk));
        for (std::int32_t batch = 1; batch <= dimension(plan.max_concurrency); ++batch) {
            out.ordinary_round = std::max(out.ordinary_round, mtp_history(batch, batch));
            for (std::int32_t width = 1; width <= drafts; ++width) {
                const auto columns = batch * width;
                out.mtp_round      = std::max(out.mtp_round, mtp_history(columns, columns));
            }
            WorkspaceLayoutBuilder proposal;
            proposal_scratch(proposal, batch);
            const auto accept = Vocabulary::workspace_bytes(
                dimension(config.vocab_size), std::int64_t(drafts + 1) * batch,
                Vocabulary::candidates, ops::CandidateFormat::Keys, false);
            out.mtp_round = std::max({out.mtp_round, verify_workspace(batch), mtp_draft(batch),
                                      finish(proposal), accept});
        }
    }

    if (plan.features.masked_draft()) {
        {
            const auto* draft                  = &*profile.config.draft;
            const auto dflash_context_capacity = [&](std::int32_t width, std::int32_t batch,
                                                     bool compact_input) {
                const auto tokens = width * batch;
                WorkspaceLayoutBuilder layout;
                if (batch == 1 && width > dimension(draft->sliding_window.value_or(0)))
                    matrix(layout, DType::I32, 1, 1);
                if (compact_input) {
                    matrix(layout, DType::BF16,
                           dimension(config.hidden_size *
                                     std::uint64_t(draft->target_layer_ids.size())),
                           tokens);
                }
                if (draft->dflash2.has_value()) {
                    const auto local_width =
                        std::min(width, dimension(draft->sliding_window.value_or(0)));
                    (void)workspace::dflash_context(layout, config, *draft, local_width * batch);
                    linear_scratch(layout, profile.draft->feature_projection, local_width * batch,
                                   local_width * batch);
                    scratch(layout, ops::context_kv_materialize_workspace_capacity_bytes(
                                        *profile.draft->context_materialization, batch, local_width,
                                        local_width));
                    return finish(layout);
                }
                (void)workspace::dflash_context(layout, config, *draft, tokens);
                linear_scratch(layout, profile.draft->feature_projection, tokens, tokens);
                {
                    auto layer = layout.scope();
                    (void)workspace::dflash_context_layer(layout, config, *draft, tokens);
                }
                return finish(layout);
            };
            const auto dflash_proposal_capacity = [&](std::int32_t width, std::int32_t batch) {
                WorkspaceLayoutBuilder layout;
                const std::int32_t tokens = width * batch;
                matrix(layout, DType::BF16, dimension(config.hidden_size), tokens);
                if (draft->dflash2.has_value()) {
                    const auto prepare = [&] {
                        (void)workspace::dflash2_branch(layout, config, *draft, width, batch);
                        scratch(layout,
                                ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                                    dimension(config.hidden_size), width, width, batch, batch));
                    };
                    {
                        auto attention = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        scratch(layout, ops::sliding_window_attention_workspace_capacity_bytes(
                                            {dimension(draft->attention.head_dim),
                                             dimension(draft->attention.num_attention_heads),
                                             dimension(draft->attention.num_key_value_heads)},
                                            dimension(draft->sliding_window.value_or(0)),
                                            text_buckets, batch, width, width));
                        scratch(layout,
                                ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                    dimension(config.hidden_size),
                                    dimension(draft->attention.query_width()), width, width, batch,
                                    batch));
                    }
                    {
                        auto mlp = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->intermediate_size), tokens);
                        for (const auto& block : profile.draft->layers) {
                            const auto& p = block.mlp.gate_up;
                            scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                                p.qtype, p.n, p.k, p.policy, tokens, tokens));
                        }
                        scratch(layout,
                                ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                    dimension(config.hidden_size),
                                    dimension(draft->intermediate_size), width, width, batch,
                                    batch));
                    }
                    const auto mask_columns = drafts * batch;
                    matrix(layout, DType::BF16, dimension(config.hidden_size), mask_columns);
                    matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                           mask_columns);
                    const auto& head = plan.proposal_head == ProposalHead::Optimized
                                           ? profile.proposal->head
                                           : profile.draft->output_head;
                    scratch(layout, ops::linear_topk_workspace_capacity_bytes(
                                        head.qtype, head.n, head.k, mask_columns, mask_columns));
                    matrix(layout, DType::BF16, dimension(draft->dflash2->selector_rank),
                           mask_columns);
                    linear_scratch(layout, profile.draft->selector->hidden_projection, mask_columns,
                                   mask_columns);
                    scratch(layout, ops::candidate_selector_path_workspace_capacity_bytes(
                                        ops::CandidateSelectorInput::Candidates, drafts, drafts,
                                        batch, batch));
                    return finish(layout);
                }
                {
                    auto attention = layout.scope();
                    (void)workspace::dflash_attention(layout, config, *draft, tokens);
                    scratch(layout,
                            std::max(ops::sliding_window_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         dimension(draft->sliding_window.value_or(0)), text_buckets,
                                         batch, width, width),
                                     ops::context_softmax_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         text_buckets, batch, width, width)));
                    for (const auto& block : profile.draft->layers) {
                        add_scratch(layout, block.output, tokens, tokens);
                    }
                }
                {
                    auto mlp = layout.scope();
                    (void)workspace::dflash_mlp(layout, config, *draft, tokens);
                    for (const auto& block : profile.draft->layers) {
                        const auto& p = block.mlp.gate_up;
                        scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                            p.qtype, p.n, p.k, p.policy, tokens, tokens));
                    }
                    for (const auto& block : profile.draft->layers) {
                        add_scratch(layout, block.mlp.down, tokens, tokens);
                    }
                }
                matrix(layout, DType::BF16, dimension(config.hidden_size), drafts * batch);
                matrix(layout, DType::BF16, dimension(config.hidden_size), drafts * batch);
                if (plan.proposal_head == ProposalHead::Optimized) {
                    matrix(layout, DType::BF16, dimension(profile.proposal->rows), drafts * batch);
                } else {
                    matrix(layout, DType::BF16, dimension(config.vocab_size), drafts * batch);
                }
                const auto& head = plan.proposal_head == ProposalHead::Optimized
                                       ? profile.proposal->head
                                       : profile.draft->output_head;
                linear_scratch(layout, head, drafts * batch, drafts * batch);
                const auto physical = plan.proposal_head == ProposalHead::Optimized
                                          ? profile.proposal->rows
                                          : config.vocab_size;
                scratch(layout, Vocabulary::workspace_bytes(
                                    dimension(physical), std::int64_t(drafts) * batch,
                                    Vocabulary::greedy_candidates,
                                    ops::CandidateFormat::KeysWithLse, false));
                return finish(layout);
            };

            const auto dflash_packed_context_capacity = [&] {
                WorkspaceLayoutBuilder layout;
                const auto window    = dimension(draft->sliding_window.value_or(0));
                const auto max_local = dimension(std::min<std::uint64_t>(
                    chunk, std::uint64_t(plan.max_concurrency) * std::uint64_t(window)));
                const bool may_truncate = chunk > window;
                if (draft->dflash2.has_value()) {
                    if (may_truncate) {
                        matrix(layout, DType::BF16,
                               dimension(config.hidden_size *
                                         std::uint64_t(draft->target_layer_ids.size())),
                               max_local);
                        matrix(layout, DType::I32, max_local, 1);
                    }
                    (void)workspace::dflash_context(layout, config, *draft, max_local);
                    linear_scratch(layout, profile.draft->feature_projection, 1, max_local);
                    scratch(layout, ops::context_kv_materialize_workspace_capacity_bytes(
                                        *profile.draft->context_materialization, 1, max_local, 1,
                                        dimension(plan.max_concurrency)));
                    return finish(layout);
                }
                (void)workspace::dflash_context(layout, config, *draft, chunk);
                linear_scratch(layout, profile.draft->feature_projection, 1, chunk);
                if (may_truncate) {
                    matrix(layout, DType::BF16, dimension(config.hidden_size), max_local);
                    matrix(layout, DType::I32, max_local, 1);
                }
                {
                    auto layer = layout.scope();
                    (void)workspace::dflash_context_layer(layout, config, *draft, chunk);
                }
                return finish(layout);
            };
            out.dflash_context =
                std::max(dflash_context_capacity(chunk, 1, false), dflash_packed_context_capacity());
            for (std::int32_t batch = 1; batch <= dimension(plan.max_concurrency); ++batch) {
                const std::size_t accept = Vocabulary::workspace_bytes(
                    dimension(config.vocab_size), std::int64_t(drafts + 1) * batch,
                    Vocabulary::candidates, ops::CandidateFormat::Keys, false);
                const std::size_t proposal = dflash_proposal_capacity(verify, batch);
                WorkspaceLayoutBuilder accepted_hidden;
                matrix(accepted_hidden, DType::BF16, dimension(config.hidden_size), batch);
                out.dflash_round = std::max({out.dflash_round, verify_workspace(batch), accept,
                                             finish(accepted_hidden), proposal});
                for (int w = 1; w <= verify; ++w)
                    out.dflash_round =
                        std::max(out.dflash_round, dflash_context_capacity(w, batch, true));
            }
        }
    }

    out.general_capacity =
        std::max({out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round,
                  out.dflash_context, out.dflash_round, out.causal_score});
    if (plan.decision_scoring) {
        // Fit both traversal paths and their persistent-between-frames mappings into the
        // existing native workspace. Reduce the root chunk before reducing branch width.
        for (int batch = 1; batch <= static_cast<int>(kBranchBatch); ++batch) {
            for (int root_chunk = chunk; root_chunk; root_chunk /= 2) {
                BranchLayout branch;
                branch.batch_capacity = batch;
                branch.prefill_chunk  = root_chunk;
                LayoutBuilder layout;
                branch.tables = plan_kv_execution_tables(
                    layout,
                    {
                        .logical_page_capacity = page_count(plan.capacity),
                        .table_rows = static_cast<int>(plan.max_concurrency + 1 + 2 * kBranchBatch),
                    });
                const auto tensor = [&](DType type, std::initializer_list<std::int32_t> shape) {
                    return layout.add_tensor(type, shape, 256, "decision overlay");
                };
                branch.ids       = tensor(DType::I32, {static_cast<int>(kBranchWidth), batch});
                branch.positions = tensor(DType::I32, {static_cast<int>(kBranchWidth), batch});
                branch.rope_positions =
                    plan.features.vision
                        ? tensor(DType::I32, {static_cast<int>(kBranchWidth), batch})
                        : branch.positions;
                branch.counts    = tensor(DType::I32, {batch});
                branch.rows      = tensor(DType::I32, {batch});
                branch.offsets   = tensor(DType::I64, {batch});
                branch.hidden    = tensor(DType::BF16, {dimension(config.hidden_size),
                                                        static_cast<int>(kBranchWidth), batch});
                branch.tails     = tensor(DType::BF16, {dimension(config.hidden_size), batch});
                branch.logits    = tensor(DType::BF16, {dimension(config.vocab_size), batch});
                if (config.gdn) {
                    branch.records = plan_gdn_replay_records(
                        layout, {
                                    .layers          = dimension(config.linear_attention_layers),
                                    .record_capacity = batch,
                                    .width           = static_cast<int>(kBranchWidth),
                                    .conv_channels   = dimension(config.gdn->conv_channels()),
                                    .qk_heads        = dimension(config.gdn->linear_num_key_heads),
                                    .value_heads = dimension(config.gdn->linear_num_value_heads),
                                    .key_dim     = dimension(config.gdn->linear_key_head_dim),
                                    .value_dim   = dimension(config.gdn->linear_value_head_dim),
                                });
                }
                WorkspaceLayoutBuilder body;
                matrix(body, DType::BF16, dimension(config.hidden_size), kBranchWidth * batch);
                target_body(body, 1, kBranchWidth * batch, TextPhase::Verify,
                            GdnWorkspacePath::ReplayRecord, batch, 1, kBranchWidth, text_buckets);
                WorkspaceLayoutBuilder root;
                matrix(root, DType::BF16, dimension(config.hidden_size), root_chunk);
                target_body(root, 1, root_chunk, TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                            1, root_chunk, text_buckets);
                WorkspaceLayoutBuilder projection;
                linear_scratch(projection, profile.text.output_head, 1, batch);
                branch.scratch =
                    layout.add(std::max({finish(body), finish(root), finish(projection)}), 256,
                               "decision scratch");
                branch.bytes = layout.finish(256);
                if (branch.bytes <= out.general_capacity) {
                    out.branches = branch;
                    break;
                }
            }
        }
    }
    out.capacity = out.general_capacity;
    if (plan.features.vision) {
        out.vision =
            qwen::VisionContext::plan_resources(*profile.config.vision, *profile.vision,
                                                plan.capacity, plan.vision_memory_budget_bytes);
        out.capacity = std::max(out.capacity, out.vision->encoder.workspace_bytes);
        if (out.branches) {
            // The branch KV tables survive encoder calls. Everything after those tables
            // is dead until text traversal starts and can share the encoder's scratch.
            out.capacity =
                std::max(out.capacity, checked_add(out.branches->ids.region.offset,
                                                   out.vision->encoder.workspace_bytes,
                                                   "decision Vision workspace exceeds size_t"));
        }
    }
    return out;
}

void validate_target_options(const execution::ModelProfile& profile, DeviceContext& device,
                             const EngineOptions& options) {
    if (!profile.config.text.attention || profile.config.text.full_attention_layers == 0) {
        throw std::invalid_argument("Qwen3.5 Program requires at least one full-attention layer");
    }
    if (profile.options != models::load_options(options)) {
        throw std::invalid_argument(
            "loaded components do not match the requested execution options");
    }
    if (profile.draft && options.max_context > profile.config.draft->max_position_embeddings) {
        throw std::invalid_argument("max_context exceeds the selected draft position capacity");
    }
    if (options.max_context == 0 ||
        options.max_context > profile.config.text.max_position_embeddings) {
        throw std::invalid_argument("max_context exceeds the configured position capacity");
    }
    if (options.prefill_chunk % kPrefillChunkAlignment != 0) {
        throw std::invalid_argument("prefill_chunk must be a nonzero multiple of 128");
    }
    if (options.max_concurrency == 0) {
        throw std::invalid_argument("max_concurrency must be positive");
    }
    switch (options.speculative.backend) {
    case SpeculativeBackend::None:
        if (options.speculative.draft_tokens != 0 ||
            options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "disabled speculative decoding requires draft_tokens=0 and the full proposal head");
        }
        break;
    case SpeculativeBackend::Mtp:
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kMtpDecodeMaximumDrafts) {
            throw std::invalid_argument("MTP draft window must be in [1," +
                                        std::to_string(kMtpDecodeMaximumDrafts) + "]");
        }
        break;
    case SpeculativeBackend::DFlash:
    case SpeculativeBackend::DFlash2:
        if (!profile.draft || (options.speculative.backend == SpeculativeBackend::DFlash2) !=
                                  profile.config.draft->dflash2.has_value()) {
            throw std::invalid_argument(
                "selected masked draft backend is not supported by this target");
        }
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kDFlashDecodeMaximumDrafts) {
            throw std::invalid_argument("masked draft window must be in [1," +
                                        std::to_string(kDFlashDecodeMaximumDrafts) + "]");
        }
        break;
    case SpeculativeBackend::DSpark:
        throw std::invalid_argument("DSpark speculative backend is not supported by Qwen3.5");
    }
    if (device.compute_capability() != 120) {
        throw std::invalid_argument("Qwen3.5 family runtime requires compute capability 12.0");
    }
}

std::unique_ptr<SequencePlanImpl> build_sequence_candidate(const SequencePlanningInputs& inputs,
                                                           std::size_t context_bytes) {
    auto impl                 = std::make_unique<SequencePlanImpl>();
    impl->batch_execution     = inputs.batch_execution;
    impl->profile             = inputs.profile;
    impl->moe                 = inputs.moe;
    impl->capacity            = inputs.capacity;
    impl->context_bytes       = context_bytes;
    impl->max_concurrency     = inputs.max_concurrency;
    impl->prefill_chunk       = inputs.prefill_chunk;
    impl->draft_window        = inputs.draft_window;
    impl->speculative_backend = inputs.speculative_backend;
    impl->length_policy       = inputs.length_policy;
    impl->decode_routes       = std::make_shared<const speculative::DecodeGraphRoutes>(
        *impl->batch_execution, impl->speculative_backend, impl->draft_window,
        inputs.target_widths);
    impl->proposal_head                     = inputs.proposal_head;
    impl->features                          = inputs.features;
    impl->gpu_timing                        = inputs.gpu_timing;
    impl->use_cuda_graph                    = inputs.use_cuda_graph;
    impl->causal_scoring                    = inputs.causal_scoring;
    impl->decision_scoring                  = inputs.decision_scoring;
    impl->multiprocessor_count              = inputs.multiprocessor_count;
    impl->context_cache                     = inputs.context_cache;
    impl->vision_memory_budget_bytes        = inputs.vision_memory_budget_bytes;
    impl->kv_storage                        = inputs.kv_storage;
    impl->linear_state_dtype                = inputs.linear_state_dtype;
    impl->persistent                        = persistent_layout(*impl);
    impl->context_cache.host_capacity_bytes = context::host_context_capacity(
        impl->context_cache.host_capacity_bytes, impl->persistent.state_images.images.image_bytes);
    impl->persistent.host_context_bytes = impl->context_cache.host_capacity_bytes.value();
    impl->workspace                     = build_workspace_plan(*impl);
    impl->device_reservation_bytes      = checked_add(
        checked_add(impl->persistent.bytes, impl->context_bytes, "Context arena capacity"),
        impl->workspace.capacity, "sequence device capacity");
    if (impl->workspace.vision)
        impl->device_reservation_bytes +=
            impl->workspace.vision->output_bytes +
            (NINFER_SHARED_PHYSICAL_MEMORY ? impl->workspace.vision->encoder.host_staging_bytes
                                           : 0);
    if constexpr (NINFER_SHARED_PHYSICAL_MEMORY != 0)
        impl->device_reservation_bytes =
            checked_add(impl->device_reservation_bytes, impl->persistent.pinned_bytes(),
                        "sequence unified memory capacity");
    if (impl->moe) {
        impl->device_reservation_bytes =
            checked_add(impl->device_reservation_bytes, impl->moe->description().device_bytes,
                        "MoE device capacity");
    }
    return impl;
}

} // namespace

std::unique_ptr<qwen3_5::detail::SequencePlannerImpl>
make_sequence_planner_impl(std::shared_ptr<const execution::ModelProfile> profile,
                           DeviceContext& device, const EngineOptions& options,
                           std::shared_ptr<const moe::Plan> moe,
                           std::span<const std::uint32_t> target_widths) {
    validate_target_options(*profile, device, options);
    SequencePlanningInputs inputs{
        .batch_execution = std::make_shared<const BatchExecutionPlan>(make_batch_execution_spec(
            options.max_concurrency, 1,
            options.use_cuda_graph && options.purpose == EnginePurpose::Generation)),
        .target_widths   = {target_widths.begin(), target_widths.end()},
        .profile         = std::move(profile),
        .moe             = std::move(moe),
        .capacity        = options.max_context,
        .max_concurrency = options.max_concurrency,
        .prefill_chunk =
            std::min(options.prefill_chunk ? options.prefill_chunk : 1024U, options.max_context),
        .draft_window               = options.speculative.draft_tokens,
        .speculative_backend        = options.speculative.backend,
        .length_policy              = options.speculative.length_policy,
        .kv_storage                 = options.kv_cache,
        .linear_state_dtype         = options.linear_state_dtype,
        .proposal_head              = options.speculative.proposal_head,
        .features                   = models::load_options(options),
        .gpu_timing                 = options.observability.gpu_timing,
        .use_cuda_graph             = options.use_cuda_graph,
        .causal_scoring             = options.purpose == EnginePurpose::CausalScoring,
        .decision_scoring           = options.enable_decisions,
        .multiprocessor_count       = device.multiprocessor_count(),
        .context_cache              = options.context_cache,
        .vision_memory_budget_bytes = options.vision_memory_budget_bytes,
    };
    auto planner           = std::make_unique<SequencePlannerImpl>();
    planner->inputs        = inputs;
    auto base              = build_sequence_candidate(inputs, 0);
    auto& capacity         = planner->capacity_plan;
    capacity.records       = base->persistent.context_records();
    const auto geometry    = describe_context_pool(capacity.records);
    const auto working_set = [&](std::string name, std::uint32_t states, std::uint32_t main,
                                 std::uint32_t backend) {
        runtime::ContextStartupWorkingSet set{std::move(name)};
        set.records.push_back({geometry.spec_classes[0], states});
        set.records.push_back({geometry.spec_classes[1], main});
        if (capacity.records.size() > 2) set.records.push_back({geometry.spec_classes[2], backend});
        return set;
    };
    const auto transition    = inputs.speculative_backend == SpeculativeBackend::None ? 0U : 1U;
    const auto maximum_pages = page_count(inputs.capacity);
    auto maximum       = working_set("maximum context", 1 + transition, maximum_pages + transition,
                                     maximum_pages + transition);
    capacity.reference = {inputs.capacity, 1, maximum.records};
    capacity.working_sets.push_back(std::move(maximum));
    if (!inputs.causal_scoring) {
        const auto short_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            inputs.capacity, std::uint64_t(inputs.prefill_chunk) + inputs.draft_window + 1));
        const auto short_pages  = page_count(short_tokens) + transition;
        capacity.working_sets.push_back(working_set(
            "concurrent requests", inputs.max_concurrency * (1 + transition),
            inputs.max_concurrency * short_pages, inputs.max_concurrency * short_pages));
        if (inputs.context_cache.enabled)
            capacity.working_sets.push_back(working_set(
                "checkpoint handover", inputs.max_concurrency + 1 + transition,
                maximum_pages + inputs.max_concurrency, maximum_pages + inputs.max_concurrency));
    }
    capacity.fixed_device_bytes = base->device_reservation_bytes;
    capacity.fixed_host_bytes =
        base->persistent.host_context_bytes + base->persistent.pinned_bytes();
    if (base->workspace.branches)
        capacity.fixed_host_bytes += base->workspace.branches->pinned_bytes();
    if (base->workspace.vision)
        capacity.fixed_host_bytes += base->workspace.vision->encoder.host_staging_bytes;
    if (base->moe)
        capacity.fixed_host_bytes += base->moe->description().bridge_pinned_bytes +
                                     base->moe->description().cpu_workspace_bytes;
    planner->minimum = build_sequence_candidate(inputs, capacity.minimum_capacity().device_bytes);

    return planner;
}

std::unique_ptr<SequencePlanImpl>
make_graph_probe_plan(std::shared_ptr<const execution::ModelProfile> profile, DeviceContext& device,
                      const EngineOptions& options, std::shared_ptr<const moe::Plan> moe,
                      std::span<const std::uint32_t> target_widths, GraphProbeBacking backing) {
    auto planner = make_sequence_planner_impl(std::move(profile), device, options, std::move(moe),
                                              target_widths);
    auto inputs  = std::move(planner->inputs);
    inputs.context_cache.host_capacity_bytes = 0;
    const auto& records                      = planner->capacity_plan.records;
    const auto geometry                      = describe_context_pool(records);
    std::vector<RecordRequest> demand;
    for (const auto id : geometry.spec_classes) demand.push_back({id, inputs.max_concurrency});
    const auto bytes  = backing == GraphProbeBacking::Inputs
                            ? geometry.required_bytes(demand)
                            : planner->capacity_plan.minimum_capacity().device_bytes;
    auto plan         = build_sequence_candidate(inputs, bytes);
    plan->graph_probe = true;
    return plan;
}

std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen3_5::detail::SequencePlannerImpl> planner,
                            runtime::ContextCapacity capacity) {
    if (planner == nullptr || planner->minimum == nullptr) {
        throw std::invalid_argument("Qwen3.5 sequence planner is empty");
    }
    (void)planner->capacity_plan.reservation_bytes(capacity);
    auto plan                    = capacity.device_bytes == planner->minimum->context_bytes
                                       ? std::move(planner->minimum)
                                       : build_sequence_candidate(planner->inputs, capacity.device_bytes);
    plan->context_metadata_bytes = planner->capacity_plan.control_bytes(capacity);
    return plan;
}

} // namespace ninfer::models::qwen3_5::detail
