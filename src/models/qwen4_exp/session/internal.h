#pragma once

#include "models/common/session/core.h"
#include "models/qwen4_exp/definition.h"
#include "models/qwen4_exp/session/session.h"
#include "models/qwen4_exp/state/continuation.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4_exp::detail {

struct Qwen4RequestPlan final : session::RequestPlanBase {
    qwen::PreparedPromptData prompt;
    std::shared_ptr<const qwen::VisionExecutionInput> vision;

    [[nodiscard]] const models::frontend::PreparedContextCache&
    context_cache() const noexcept override {
        return prompt.context_cache;
    }

    [[nodiscard]] std::span<const TokenId> prompt_token_ids() const noexcept override {
        return prompt.token_ids;
    }

    [[nodiscard]] bool can_checkpoint(std::uint32_t frontier) const override {
        if (!frontier) return false;
        if (vision && !vision->can_checkpoint(frontier)) return false;
        return true;
    }

    using session::RequestPlanBase::identity_view;

    [[nodiscard]] context::InputIdentityView
    identity_view(context::TokenView tokens) const override {
        context::InputIdentityView out{.tokens = tokens, .media = media};
        out.types           = prompt.token_types;
        out.generated_delta = prompt.rope_delta;
        const auto count    = prompt.token_ids.size();
        for (std::size_t axis = 0; axis < 3; ++axis)
            out.positions[axis] =
                std::span<const std::int32_t>(prompt.positions).subspan(axis * count, count);
        return out;
    }

    [[nodiscard]] runtime::PrefillWork
    remaining_work(std::uint32_t begin, std::uint32_t end, std::uint32_t prefill_chunk,
                   std::uint32_t vision_max_features) const override {
        return models::vision::recovery_work(
            prompt.vision_items, [](const auto& item) -> const auto& { return item; }, begin, end,
            prefill_chunk, vision_max_features);
    }
};

struct Qwen4SessionTraits {
    using ExecutionTypes       = qwen4_exp::ExecutionTypes;
    using Work                 = qwen4_exp::Work;
    using WorkRow              = qwen4_exp::WorkRow;
    using ForwardWork          = qwen4_exp::ForwardWork;
    using ContextWork          = qwen4_exp::ContextWork;
    using ResidencyBinding     = qwen4_exp::ResidencyBinding;
    using ScoreWork            = qwen4_exp::ScoreWork;
    using VisionWork           = qwen::VisionWork;
    using SessionPlan          = qwen4_exp::SessionPlan;
    using ExecutionShape       = qwen4_exp::ExecutionShape;
    using ContinuationMetadata = qwen4_exp::ContinuationMetadata;
    using RequestPlan          = Qwen4RequestPlan;
    using PreparedPrompt       = qwen::PreparedPrompt;
    using ModelContext         = std::shared_ptr<const ModelDefinition>;

    static constexpr const char* kModelName            = "Qwen4Exp";
    static constexpr const char* kPool1Name            = "mtp";
    static constexpr bool kSupportsPlacementConversion = false;
    static constexpr bool kSupportsHostDemotion        = true;
    static constexpr bool kSupportsZeroSource          = true;

    static speculative::CostModelConfig cost_model_config(const ModelContext& def,
                                                          const SessionPlan& plan) {
        return {def ? def->options().speculative : SpeculativeBackend::None,
                plan.shape.draft_tokens,
                1,
                def ? def->config().text.moe.experts : 0U,
                def ? def->config().text.moe.top_k : 0U,
                0};
    }

    static std::uint32_t rank_count(const SessionPlan& plan) noexcept {
        return static_cast<std::uint32_t>(plan.context.ranks.size());
    }

    static std::uint32_t placement_count(const SessionPlan&) noexcept { return 1; }

    static std::uint32_t public_tokens(const ModelContext& def, const SessionPlan&) noexcept {
        return def->resources().text.public_token_count;
    }

    static std::uint32_t control_token_limit(const ModelContext& def, const SessionPlan&) noexcept {
        return static_cast<std::uint32_t>(def->resources().text.control_tokens->size());
    }

    static std::vector<PlacementDescriptor>
    placement_descriptions(const SessionPlan& plan,
                           const std::vector<runtime::PlacementId>&) {
        PlacementDescriptor placement;
        for (const auto& rank : plan.context.ranks) placement.attention_ranks.push_back(rank.rank);
        return {std::move(placement)};
    }

    static runtime::PlacementId placement_of(const ContinuationMetadata&) noexcept { return {}; }

    static void set_placement(ContinuationMetadata&, runtime::PlacementId) noexcept {}

    static std::uint32_t state_variant(const ContinuationMetadata&) noexcept { return 0; }

    static std::uint32_t pool_frontier(const ContinuationMetadata& m, std::uint32_t pool) {
        return pool == 0 ? m.main_frontier : m.mtp_frontier.value();
    }

    static std::uint32_t pool_end(std::uint32_t main_end, std::uint32_t pool) noexcept {
        return pool == 0 ? main_end : mtp_history_frontier(main_end);
    }

    static std::uint32_t prefix_domain(const ExecutionShape& shape) noexcept {
        return (static_cast<std::uint32_t>(shape.kv_storage) << 16U) |
               (static_cast<std::uint32_t>(shape.linear_state_dtype) << 24U);
    }

    static ExecutionPath decode_path(const SessionPlan& plan) noexcept { return plan.decode_path; }

    static std::span<const std::uint32_t> decode_graph_rows(const SessionPlan& plan) noexcept {
        if (!plan.shape.cuda_graph || !plan.batches) return {};
        return plan.batches->graph_rows();
    }

    static bool use_decode_graph(const SessionPlan& plan,
                                 const speculative::DecodeRoundRequest& selection) noexcept {
        return plan.shape.cuda_graph && !selection.force_eager;
    }

    static void init_metadata(const ModelContext& def, ContinuationMetadata& m, bool is_root,
                              bool has_pool1, runtime::PlacementId,
                              const RequestPlan& req) noexcept {
        if (!is_root) {
            m.rope_delta = req.prompt.rope_delta;
        } else {
            const auto eos = def->config().text.ple.eos;
            m              = {0, req.prompt.rope_delta, {eos, eos},
                              has_pool1 ? std::optional<std::uint32_t>{0} : std::nullopt};
        }
    }

    template <class Core>
    static void limit_binding_peak(const Core& p, const RequestBasePlan& base, bool is_resume,
                                   ExecutionUnitKind resume_kind, std::uint32_t target,
                                   std::uint32_t& peak) {
        const auto& req = Core::req_plan(base);
        if ((!is_resume || resume_kind == ExecutionUnitKind::Prefill) && req.vision)
            peak = vision::Window{}.limit({}, req.vision->units, target, peak,
                                          p.plan.vision_max_features);
    }

    static bool vision_window_complete(const ContinuationMetadata& m,
                                       std::uint32_t consume_end) noexcept {
        return m.main_frontier >= consume_end &&
               (!m.mtp_frontier || m.mtp_frontier.value_or(0) >= consume_end - 1);
    }

    static bool validate_speculative_result_row(const RowResult& row,
                                                std::uint32_t verify_drafts) noexcept {
        return row.drafts == verify_drafts && row.accepted_drafts <= row.drafts &&
               row.tokens.size() == row.accepted_drafts + 1;
    }

    static ResidencyBinding make_residency_binding(runtime::ExecutionMember member,
                                                   const ResolvedSamplingParameters& sampling,
                                                   TokenCounts counts) {
        return {member, sampling, std::move(counts)};
    }

    template <class Core>
    static RequestBasePlan plan_request(Core& p, PreparedPrompt&& prompt,
                                        const runtime::ResolvedExecutionOptions& options) {
        auto plan         = std::make_shared<Qwen4RequestPlan>();
        plan->prompt      = qwen::PreparedPromptAccess::take(std::move(prompt));
        const auto& input = plan->prompt;
        const auto count  = input.token_ids.size();
        if (!count || count > p.shape.max_context || input.token_types.size() != count ||
            input.positions.size() != 3 * count)
            throw std::invalid_argument(
                "Qwen4Exp requires a nonempty prepared prompt within capacity");
        if (input.media_payloads.size() != input.vision_items.size())
            throw std::invalid_argument("prepared prompt media payload is incomplete");
        if (input.has_media()) {
            if (!p.model->options().vision || !p.model->config().vision)
                throw std::invalid_argument("Vision is disabled for this Engine");
            plan->vision = qwen::prepare_vision_input(input, *p.model->config().vision,
                                                      p.plan.vision_max_features);
        }
        for (const auto id : input.token_ids)
            if (id < 0 || std::uint32_t(id) >= p.model->resources().text.public_token_count)
                throw std::invalid_argument("prompt token is outside the public vocabulary");
        if (const auto& r = input.identity.rewrite_checkpoint;
            r && (!r->recovery_frontier || r->recovery_frontier > r->frontier ||
                  r->frontier > count))
            throw std::invalid_argument("invalid input recovery point");
        plan->reuse    = options.allow_prefix_reuse && input.identity.reusable &&
                         p.shape.context_cache;
        plan->summary  = {static_cast<std::uint32_t>(count), options.requested_output_tokens,
                          std::min(options.requested_output_tokens,
                                   p.shape.max_context - static_cast<std::uint32_t>(count) + 1),
                          options.requested_output_tokens <= p.shape.max_context - count + 1
                              ? FinishReason::OutputLimit
                              : FinishReason::ContextCapacity,
                          plan->reuse};
        plan->sampling = options.sampling;
        plan->domain   = prefix_domain(p.shape);
        for (const auto& item : input.vision_items) plan->media.push_back({&item});
        plan->query = context::PrefixQuery(p.prefixes, plan->domain, plan->identity_view());
        session::populate_request_captures(*plan, input.identity.rewrite_checkpoint,
                                           input.context_cache, static_cast<std::uint32_t>(count));
        return RequestBasePlan(std::move(plan));
    }

    template <class Sequence>
    static void update_metadata_on_commit(ContinuationMetadata& metadata, const Sequence&,
                                          const WorkRow& row, std::span<const TokenId> inputs,
                                          bool has_pool1) noexcept {
        const auto tokens = inputs.size();
        if (tokens) {
            metadata.ple_raw_tail = {tokens > 1 ? inputs[tokens - 2] : metadata.ple_raw_tail[1],
                                     inputs[tokens - 1]};
            metadata.main_frontier = row.main_frontier + static_cast<std::uint32_t>(tokens);
            if (has_pool1) metadata.mtp_frontier = mtp_history_frontier(metadata.main_frontier);
        }
    }

    static void finalize_work_batch(Work& work, const BatchExecutionPlan& batches) {
        plan_work_batch(work, batches);
    }

    template <class Core, class Sequence>
    static WorkRow build_work_row(const Core& p, const Sequence& s, std::uint32_t tokens) {
        WorkRow row;
        row.member     = p.member(s);
        row.states     = p.selectors(s);
        row.main_table =
            p.directory.pool(0).histories().execution_row(s.histories[0].handle()).handle();
        if (p.pool_count() > 1)
            row.mtp_table =
                p.directory.pool(1).histories().execution_row(s.histories[1].handle()).handle();
        const auto& m         = s.continuation.metadata;
        row.main_frontier     = m.main_frontier;
        row.mtp_frontier      = m.mtp_frontier.value_or(0);
        row.rope_delta        = m.rope_delta;
        row.ple_raw_tail      = m.ple_raw_tail;
        row.sampling          = s.request->sampling;
        row.sampling_position = m.main_frontier;
        const auto start      = m.main_frontier;
        if (start > s.ledger.size() || tokens > s.ledger.size() - start)
            throw std::logic_error("execution input exceeds committed identity");
        s.ledger.copy(start, start + tokens, row.ids);
        row.rope_positions.resize(3ULL * tokens);
        const auto position = [&](std::uint32_t pos, std::uint32_t axis) {
            return pos < s.request->prompt.token_ids.size()
                       ? s.request->prompt.position_axis(axis)[pos]
                       : static_cast<std::int32_t>(pos) + m.rope_delta;
        };
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
            row.previous_rope[axis] = start ? position(start - 1, axis) : 0;
            for (std::uint32_t j = 0; j < tokens; ++j)
                row.rope_positions[axis * tokens + j] = position(start + j, axis);
        }
        bool linear = true;
        for (std::uint32_t axis = 0; axis < 3; ++axis)
            for (std::uint32_t j = 0; j < tokens; ++j)
                linear &= row.rope_positions[axis * tokens + j] ==
                          static_cast<std::int32_t>(start + j) + m.rope_delta;
        if (linear) row.rope_positions.clear();
        return row;
    }

    template <class Core, class Sequence>
    static std::optional<VisionWork> prepare_visual(Core& p, const Sequence& s, std::uint32_t begin,
                                                    std::uint32_t end) {
        if (!s.request->vision || begin >= end) return {};
        const auto ranks = p.plan.vision_ranks
                               ? p.plan.vision_ranks
                               : static_cast<std::uint32_t>(p.plan.context.ranks.size());
        const auto* active = p.vision_window.current();
        if (active && active->owner.sequence == p.member(s).sequence &&
            active->owner.residency == p.member(s).residency)
            return qwen::prepare_vision_work(p.vision_window.reserve(active->owner, {}),
                                             s.request->vision, ranks);
        auto planned = vision::plan_window(s.request->vision->units, begin, end,
                                           p.plan.vision_max_features, ranks);
        if (!planned) return {};
        return qwen::prepare_vision_work(p.vision_window.reserve(p.member(s), std::move(planned)),
                                         s.request->vision, ranks);
    }

    template <class Core, class Sequence>
    static std::optional<PlePrefetch> ple_prefetch(const Core& p, const Sequence& s,
                                                   std::uint32_t begin, std::uint32_t limit) {
        const auto end = p.window_end(s, begin, limit);
        if (end == begin) return {};
        const auto eos = p.model->config().text.ple.eos;
        std::vector<TokenId> tokens;
        s.ledger.copy(begin, end, tokens);
        return PlePrefetch{p.member(s),
                           begin,
                           {begin >= 2 ? s.ledger[begin - 2] : eos,
                            begin ? s.ledger[begin - 1] : eos},
                           std::move(tokens)};
    }

    template <class Core, class Sequence>
    static Work make_prefill_work(const Core& p, const std::vector<WorkRow>& rows,
                                  SampleKind sample, std::optional<VisionWork> visual,
                                  const Sequence* single_seq, std::uint32_t end,
                                  const runtime::PrefillStepHints& hints) {
        ForwardWork forward;
        forward.kind              = ForwardKind::Prefill;
        forward.sample            = sample;
        forward.rows              = rows;
        forward.visual            = std::move(visual);
        forward.domain_max_tokens = hints.domain_max_tokens;
        forward.mtp_rounds        = hints.mtp_rounds;
        forward.mtp_max_tokens    = hints.mtp_max_tokens;
        forward.vocab_slot_cols   = hints.vocab_slot_cols;
        forward.vocab_mode        = hints.vocab_mode;
        if (single_seq)
            forward.prefetch =
                ple_prefetch(p, *single_seq, end, single_seq->request->summary.prompt_tokens);
        return {{}, std::move(forward)};
    }

    template <class Core, class Sequence>
    static Work make_replay_work(const Core& p, const std::vector<WorkRow>& rows,
                                 std::optional<VisionWork> visual, const Sequence& s,
                                 std::uint32_t end) {
        ForwardWork forward;
        forward.kind     = ForwardKind::Replay;
        forward.rows     = rows;
        forward.visual   = std::move(visual);
        forward.prefetch = ple_prefetch(p, s, end, s.replay_target);
        return {{}, std::move(forward)};
    }

    template <class Core>
    static bool can_propose_speculative(const Core& p, std::uint32_t f, std::uint32_t,
                                        ExecutionPath) noexcept {
        return p.model->options().mtp() && f != 0;
    }

    template <class Core>
    static bool has_backend_growth(const Core& p) noexcept {
        return p.model->options().mtp();
    }

    template <class Core>
    static PhysicalBatchShape plan_decode_batch(const Core& p, const std::vector<WorkRow>& rows,
                                                bool use_graph, std::uint32_t bucket_rows) {
        const auto n = static_cast<std::uint32_t>(rows.size());
        return use_graph
                   ? (bucket_rows ? p.plan.batches->decode(std::max(n, bucket_rows),
                                                           std::max(n, bucket_rows))
                                  : p.plan.batches->decode(n, n))
                   : p.plan.batches->exact(n, n);
    }

    static const PhysicalBatchShape& batch_shape_of(const PhysicalBatchShape& s) noexcept {
        return s;
    }

    static Work make_decode_work(const std::vector<WorkRow>& rows, bool is_speculative,
                                 std::span<const std::uint32_t> extents, PhysicalBatchShape&& shape,
                                 std::shared_ptr<const SpeculativeExecutionGeometry> geometry,
                                 bool use_graph,
                                 const speculative::DecodeRoundRequest& selection) {
        Work work;
        if (is_speculative) {
            MtpWork mtp{rows, {extents.begin(), extents.end()}, shape, std::move(geometry)};
            mtp.allow_graph       = use_graph;
            mtp.domain_max_tokens = selection.domain_max_tokens;
            mtp.mtp_rounds        = selection.mtp_rounds;
            mtp.mtp_max_tokens    = selection.mtp_max_tokens;
            mtp.vocab_slot_cols   = selection.vocab_slot_cols;
            mtp.vocab_mode        = selection.vocab_mode;
            work.operation        = std::move(mtp);
        } else {
            ForwardWork ordinary;
            ordinary.kind              = ForwardKind::Ordinary;
            ordinary.sample            = SampleKind::NextToken;
            ordinary.rows              = rows;
            ordinary.shape             = shape;
            ordinary.speculative       = std::move(geometry);
            ordinary.allow_graph       = use_graph;
            ordinary.domain_max_tokens = selection.domain_max_tokens;
            ordinary.mtp_rounds        = selection.mtp_rounds;
            ordinary.mtp_max_tokens    = selection.mtp_max_tokens;
            ordinary.vocab_slot_cols   = selection.vocab_slot_cols;
            ordinary.vocab_mode        = selection.vocab_mode;
            work.operation             = std::move(ordinary);
        }
        return work;
    }

    static void clear_control_row_extras(WorkRow& row) noexcept { row.rope_positions.clear(); }

    static Work make_control_work(const std::vector<WorkRow>& rows) {
        ForwardWork control;
        control.kind   = ForwardKind::Control;
        control.sample = SampleKind::None;
        control.rows   = rows;
        return {{}, std::move(control)};
    }

    static Work make_zero_source_work(bool auto_retire, std::uint32_t domain_max_tokens,
                                      std::uint32_t rounds = 1, std::uint32_t mtp_rounds = 0,
                                      std::uint32_t mtp_max_tokens = 0,
                                      std::uint32_t vocab_slot_cols = 0,
                                      std::uint8_t vocab_mode = 0) {
        Work work;
        work.operation = ZeroSourceWork{auto_retire,     {},         domain_max_tokens,
                                        rounds,          mtp_rounds, mtp_max_tokens,
                                        vocab_slot_cols, vocab_mode};
        return work;
    }

    template <class Core>
    static Work make_score_work(const Core& p, WorkRow&& row, std::vector<TokenId>&& targets,
                                std::uint32_t first_target_column,
                                const std::vector<WorkRow>&) {
        ScoreWork work;
        work.row                 = std::move(row);
        work.first_target_column = first_target_column;
        work.targets             = std::move(targets);
        work.shape               = p.plan.batches->exact(1, 1);
        return {{}, std::move(work)};
    }
};

class SessionImpl final : public session::SessionCore<Qwen4SessionTraits> {
    struct Validated {
        std::shared_ptr<const ModelDefinition> model;
        SessionPlan plan;
        std::unique_ptr<context::ContextDirectory> directory;
    };

    static Validated validate(std::shared_ptr<const ModelDefinition> model, SessionPlan prepared) {
        if (!model) throw std::invalid_argument("invalid Qwen4Exp session definition");
        if (!prepared.batches ||
            prepared.batches->resident_capacity() != prepared.shape.max_concurrency ||
            prepared.batches->attention_owners() != 1)
            throw std::invalid_argument("Qwen4Exp session has no matching batch plan");
        auto dir = std::make_unique<context::ContextDirectory>(prepared.context);
        return {std::move(model), std::move(prepared), std::move(dir)};
    }

    explicit SessionImpl(Validated&& v)
        : session::SessionCore<Qwen4SessionTraits>(std::move(v.model), std::move(v.plan),
                                                   std::move(v.directory)) {}

public:
    SessionImpl(std::shared_ptr<const ModelDefinition> model, SessionPlan prepared)
        : SessionImpl(validate(std::move(model), std::move(prepared))) {}
};

using Checkpoints     = SessionImpl::Checkpoints;
using Snapshot        = SessionImpl::Snapshot;
using DemoteOperation = SessionImpl::DemoteOperation;

} // namespace ninfer::models::qwen4_exp::detail
