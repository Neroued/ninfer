#include "models/glm5next/session/session.h"

#include "models/common/session/facade_impl.inl"
#include "models/glm5next/definition.h"
#include "models/glm5next/state/continuation.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::glm5next::detail {

struct Glm5RequestPlan final : session::RequestPlanBase {
    PreparedPromptData prompt;
    std::shared_ptr<const vision::ExecutionInput> vision;

    [[nodiscard]] const models::frontend::PreparedContextCache&
    context_cache() const noexcept override {
        return prompt.context_cache;
    }

    [[nodiscard]] std::span<const TokenId> prompt_token_ids() const noexcept override {
        return prompt.token_ids;
    }

    [[nodiscard]] bool can_checkpoint(std::uint32_t frontier) const override {
        if (!frontier) return false;
        return complete_input_frontier(prompt.prefix_view(),
                                       std::min<std::size_t>(frontier, prompt.token_ids.size()));
    }

    using session::RequestPlanBase::identity_view;

    [[nodiscard]] context::InputIdentityView
    identity_view(context::TokenView tokens) const override {
        return {.tokens = tokens, .media = media};
    }

    [[nodiscard]] runtime::PrefillWork
    remaining_work(std::uint32_t begin, std::uint32_t end, std::uint32_t prefill_chunk,
                   std::uint32_t vision_max_features) const override {
        return models::vision::recovery_work(
            prompt.identity.media, [](const auto& m) -> const auto& { return m.item; }, begin, end,
            prefill_chunk, vision_max_features);
    }
};

struct Glm5SessionTraits {
    using ExecutionTypes       = glm5next::ExecutionTypes;
    using Work                 = glm5next::Work;
    using WorkRow              = glm5next::WorkRow;
    using ForwardWork          = glm5next::ForwardWork;
    using ContextWork          = glm5next::ContextWork;
    using ResidencyBinding     = glm5next::ResidencyBinding;
    using ScoreWork            = glm5next::ScoreWork;
    using VisionWork           = vision::Work;
    using SessionPlan          = glm5next::SessionPlan;
    using ExecutionShape       = glm5next::ExecutionShape;
    using ContinuationMetadata = glm5next::ContinuationMetadata;
    using RequestPlan          = Glm5RequestPlan;
    using PreparedPrompt       = glm5next::PreparedPrompt;
    using ModelContext         = std::shared_ptr<const ModelDefinition>;

    static constexpr const char* kModelName         = "GLM5Next";
    static constexpr const char* kPool1Name         = "mtp";
    static constexpr bool kSupportsPlacementConversion = true;
    static constexpr bool kSupportsHostDemotion        = false;
    static constexpr bool kSupportsZeroSource          = true;

    static speculative::CostModelConfig cost_model_config(const ModelContext& def,
                                                          const SessionPlan& plan) {
        return {plan.shape.speculative, plan.shape.draft_tokens, plan.batches->attention_owners(),
                def->config().text.moe.experts, def->config().text.moe.top_k, 0};
    }

    static std::uint32_t rank_count(const SessionPlan& plan) noexcept {
        return static_cast<std::uint32_t>(plan.states.size());
    }

    static std::uint32_t placement_count(const SessionPlan& plan) noexcept {
        return static_cast<std::uint32_t>(plan.states.size());
    }

    static std::uint32_t public_tokens(const ModelContext& def, const SessionPlan&) noexcept {
        return def->resources().text.public_token_count;
    }

    static std::uint32_t control_token_limit(const ModelContext& def, const SessionPlan&) noexcept {
        return static_cast<std::uint32_t>(def->resources().text.control_tokens->size());
    }

    static std::vector<PlacementDescriptor>
    placement_descriptions(const SessionPlan&,
                           const std::vector<runtime::PlacementId>& placements) {
        std::vector<PlacementDescriptor> result;
        result.reserve(placements.size());
        for (const auto id : placements) result.push_back({id.value, {id.value}});
        return result;
    }

    static runtime::PlacementId placement_of(const ContinuationMetadata& m) noexcept {
        return m.placement;
    }

    static void set_placement(ContinuationMetadata& m, runtime::PlacementId p) noexcept {
        m.placement = p;
    }

    static std::uint32_t state_variant(const ContinuationMetadata& m) noexcept {
        return m.placement.value;
    }

    static std::uint32_t pool_frontier(const ContinuationMetadata& m, std::uint32_t pool) {
        return pool == 0 ? m.main_frontier : m.mtp_frontier.value();
    }

    static std::uint32_t pool_end(std::uint32_t main_end, std::uint32_t pool) noexcept {
        return pool == 0 ? main_end : mtp_history_frontier(main_end);
    }

    static std::uint32_t prefix_domain(const ExecutionShape& shape) noexcept {
        return static_cast<std::uint32_t>(shape.kv_storage) |
               (static_cast<std::uint32_t>(shape.linear_state_dtype) << 24U);
    }

    static ExecutionPath decode_path(const SessionPlan& plan) noexcept {
        return plan.decode_routes ? ExecutionPath::Graph : ExecutionPath::Eager;
    }

    static std::span<const std::uint32_t> decode_graph_rows(const SessionPlan& plan) noexcept {
        return plan.batches ? plan.batches->graph_rows() : std::span<const std::uint32_t>{};
    }

    static bool use_decode_graph(const SessionPlan& plan,
                                 const speculative::DecodeRoundRequest& selection) noexcept {
        return plan.decode_routes && !selection.force_eager;
    }

    static auto state_conversion(const SessionPlan& plan, std::uint32_t from, std::uint32_t to) {
        return glm5next::state_conversion(plan.states, from, to);
    }

    static auto history_conversion(const SessionPlan& plan, std::uint32_t pool, std::uint32_t from,
                                   std::uint32_t to, std::uint32_t partial_tokens) {
        return glm5next::history_conversion(plan.caches[pool], from, to, partial_tokens);
    }

    static void append_fork_state_transfers(const SessionPlan& plan,
                                            std::vector<runtime::ContextTransferRequirement>& out) {
        for (std::uint32_t rank = 0; rank < plan.states.size(); ++rank)
            if (const auto& field = plan.states[rank].draft_context) {
                runtime::ContextTransferRequirement transfer;
                transfer.direction   = runtime::ContextTransferDirection::DeviceToDevice;
                transfer.rank        = rank;
                transfer.image_count = 1;
                transfer.work        = {field->bytes, 1};
                out.push_back(transfer);
            }
    }

    static void add_fork_state_groups(const SessionPlan& plan,
                                      context::ContextTransaction& migration,
                                      context::StateId source_image) {
        for (std::uint32_t rank = 0; rank < plan.states.size(); ++rank)
            if (const auto& field = plan.states[rank].draft_context)
                migration.add_state_group(source_image, field->offset, field->bytes, rank);
    }

    static void init_metadata(const ModelContext&, ContinuationMetadata& m, bool is_root,
                              bool has_pool1, runtime::PlacementId placement,
                              const RequestPlan&) noexcept {
        if (is_root && has_pool1) m.mtp_frontier = 0;
        m.placement = placement;
    }

    template <class Core>
    static void limit_binding_peak(const Core&, const RequestBasePlan&, bool, ExecutionUnitKind,
                                   std::uint32_t, std::uint32_t&) noexcept {}

    static bool vision_window_complete(const ContinuationMetadata& m,
                                       std::uint32_t consume_end) noexcept {
        return m.main_frontier >= consume_end;
    }

    static bool validate_speculative_result_row(const RowResult& row,
                                                std::uint32_t verify_drafts) noexcept {
        return row.drafts == verify_drafts && row.processed == verify_drafts + 1 &&
               row.accepted_drafts <= row.drafts && row.tokens.size() == row.accepted_drafts + 1;
    }

    static ResidencyBinding make_residency_binding(runtime::ExecutionMember member,
                                                   const ResolvedSamplingParameters&,
                                                   TokenCounts counts) {
        return {member, std::move(counts)};
    }

    template <class Core>
    static RequestBasePlan plan_request(Core& p, PreparedPrompt&& prompt,
                                        const runtime::ResolvedExecutionOptions& options) {
        auto plan         = std::make_shared<Glm5RequestPlan>();
        plan->prompt      = PreparedPromptAccess::take(std::move(prompt));
        const auto& input = plan->prompt;
        const auto count  = input.token_ids.size();
        if (!count || count > p.shape.max_context)
            throw std::invalid_argument(
                "GLM5Next requires a nonempty prepared prompt within capacity");
        if (input.media_payloads.size() != input.identity.media.size())
            throw std::invalid_argument("prepared prompt media payload is incomplete");
        if (!input.identity.media.empty()) {
            if (!p.plan.vision_max_features || !p.model->config().vision)
                throw std::invalid_argument("GLM5Next Vision was not prepared for this instance");
            plan->vision = vision::prepare_input(input, *p.model->config().vision,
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
        for (const auto& media : input.identity.media)
            plan->media.push_back({&media.item, &media.preparation_digest});
        plan->query = context::PrefixQuery(p.prefixes, plan->domain, plan->identity_view());
        session::populate_request_captures(*plan, input.identity.rewrite_checkpoint,
                                           input.context_cache, static_cast<std::uint32_t>(count));
        return RequestBasePlan(std::move(plan));
    }

    template <class Sequence>
    static void update_metadata_on_commit(ContinuationMetadata& metadata, const Sequence&,
                                          const WorkRow& row, std::span<const TokenId> inputs,
                                          bool has_pool1) noexcept {
        if (!inputs.empty()) {
            metadata.main_frontier =
                row.main_frontier + static_cast<std::uint32_t>(inputs.size());
            if (has_pool1) metadata.mtp_frontier = mtp_history_frontier(metadata.main_frontier);
        }
    }

    static void finalize_work_batch(Work& work, const BatchExecutionPlan& batches) {
        if (work_batch(work).members.empty()) prepare_batch(work, batches);
    }

    template <class Core, class Sequence>
    static WorkRow build_work_row(const Core& p, const Sequence& s, std::uint32_t tokens) {
        WorkRow row;
        row.member     = p.member(s);
        row.states     = p.selectors(s);
        row.main_table =
            p.directory.pool(0).histories().execution_row(s.histories[0].handle()).handle();
        const auto& m = s.continuation.metadata;
        if (p.pool_count() > 1) {
            row.mtp_table =
                p.directory.pool(1).histories().execution_row(s.histories[1].handle()).handle();
            row.mtp_frontier = m.mtp_frontier.value();
        }
        row.main_frontier     = m.main_frontier;
        row.attention_rank    = m.placement.value;
        row.sampling          = s.request->sampling;
        row.sampling_position = m.main_frontier;
        const auto start      = m.main_frontier;
        if (start > s.ledger.size() || tokens > s.ledger.size() - start)
            throw std::logic_error("execution input exceeds committed identity");
        s.ledger.copy(start, start + tokens, row.ids);
        return row;
    }

    template <class Core, class Sequence>
    static std::optional<VisionWork> prepare_visual(Core& p, const Sequence& s, std::uint32_t begin,
                                                    std::uint32_t end) {
        if (!s.request->vision || begin == end) return {};
        if (const auto* active = p.vision_window.current();
            active && p.vision_window.available(p.member(s))) {
            if (models::vision::embedding_slices(*active->plan, begin, end - begin).empty())
                return {};
            return vision::prepare_work(p.vision_window.reserve(p.member(s), active->plan),
                                        s.request->vision, p.plan.states.size());
        }
        auto window = models::vision::plan_window(
            s.request->vision->units, begin, end, p.plan.vision_max_features, p.plan.states.size());
        if (!window) return {};
        return vision::prepare_work(p.vision_window.reserve(p.member(s), std::move(window)),
                                    s.request->vision, p.plan.states.size());
    }

    template <class Core, class Sequence>
    static Work make_prefill_work(const Core&, const std::vector<WorkRow>& rows, SampleKind sample,
                                  std::optional<VisionWork> visual, const Sequence*, std::uint32_t,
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
        return {{}, std::move(forward)};
    }

    template <class Core, class Sequence>
    static Work make_replay_work(const Core&, const std::vector<WorkRow>& rows,
                                 std::optional<VisionWork> visual, const Sequence&, std::uint32_t) {
        ForwardWork forward;
        forward.kind   = ForwardKind::Replay;
        forward.rows   = rows;
        forward.visual = std::move(visual);
        return {{}, std::move(forward)};
    }

    template <class Core>
    static bool can_propose_speculative(const Core& p, std::uint32_t f, std::uint32_t room,
                                        ExecutionPath) noexcept {
        return p.model->options().mtp() ? f != 0 : p.shape.draft_tokens <= room;
    }

    template <class Core>
    static bool has_backend_growth(const Core& p) noexcept {
        return p.model->options().mtp();
    }

    template <class Core>
    static BatchPlan plan_decode_batch(const Core& p, const std::vector<WorkRow>& rows,
                                       bool use_graph, std::uint32_t bucket_rows) {
        return plan_batch(rows, *p.plan.batches, use_graph, bucket_rows);
    }

    static const PhysicalBatchShape& batch_shape_of(const BatchPlan& batch) noexcept {
        return batch.shape;
    }

    static Work make_decode_work(const std::vector<WorkRow>& rows, bool is_speculative,
                                 std::span<const std::uint32_t> extents, BatchPlan&& batch,
                                 std::shared_ptr<const SpeculativeExecutionGeometry> geometry,
                                 bool use_graph,
                                 const speculative::DecodeRoundRequest& selection) {
        Work work;
        if (is_speculative) {
            SpeculativeWork spec{rows, {extents.begin(), extents.end()}, std::move(batch),
                                 std::move(geometry)};
            spec.allow_graph       = use_graph;
            spec.domain_max_tokens = selection.domain_max_tokens;
            spec.mtp_rounds        = selection.mtp_rounds;
            spec.mtp_max_tokens    = selection.mtp_max_tokens;
            spec.vocab_slot_cols   = selection.vocab_slot_cols;
            spec.vocab_mode        = selection.vocab_mode;
            work.operation         = std::move(spec);
        } else {
            ForwardWork ordinary{ForwardKind::Ordinary, SampleKind::NextToken, rows, {},
                                 std::move(batch),      std::move(geometry)};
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

    static void clear_control_row_extras(WorkRow&) noexcept {}

    static Work make_control_work(const std::vector<WorkRow>& rows) {
        return {{}, ForwardWork{ForwardKind::Control, SampleKind::None, rows}};
    }

    static Work make_zero_source_work(bool auto_retire, std::uint32_t domain_max_tokens,
                                      std::uint32_t rounds = 1, std::uint32_t mtp_rounds = 0,
                                      std::uint32_t mtp_max_tokens = 0,
                                      std::uint32_t vocab_slot_cols = 0,
                                      std::uint8_t vocab_mode = 0) {
        Work work;
        work.operation = ZeroSourceWork{.auto_retire       = auto_retire,
                                        .domain_max_tokens = domain_max_tokens,
                                        .rounds            = rounds,
                                        .mtp_rounds        = mtp_rounds,
                                        .mtp_max_tokens    = mtp_max_tokens,
                                        .vocab_slot_cols   = vocab_slot_cols,
                                        .vocab_mode        = vocab_mode};
        return work;
    }

    template <class Core>
    static Work make_score_work(const Core& p, WorkRow&& row, std::vector<TokenId>&& targets,
                                std::uint32_t first_target_column,
                                const std::vector<WorkRow>& rows) {
        ScoreWork work;
        work.row                 = std::move(row);
        work.first_target_column = first_target_column;
        work.targets             = std::move(targets);
        work.batch               = plan_batch(rows, *p.plan.batches, false);
        return {{}, std::move(work)};
    }
};

class SessionImpl final : public session::SessionCore<Glm5SessionTraits> {
public:
    using session::SessionCore<Glm5SessionTraits>::SessionCore;
};

} // namespace ninfer::models::glm5next::detail

namespace ninfer::models::session {
template class PreparedSessionFacade<glm5next::detail::SessionImpl>;
template class SessionFacade<glm5next::ExecutionTypes, glm5next::PreparedPrompt,
                             glm5next::detail::SessionImpl>;
} // namespace ninfer::models::session

namespace ninfer::models::glm5next {

PreparedSession prepare_session(std::shared_ptr<const ModelDefinition> definition, SessionPlan plan,
                                std::unique_ptr<context::ContextDirectory> directory) {
    if (!definition) throw std::invalid_argument("invalid GLM5Next session definition");
    if (!directory) throw std::invalid_argument("GLM Session requires its prepared directory");
    if (!plan.batches || plan.batches->resident_capacity() != plan.shape.max_concurrency ||
        plan.batches->attention_owners() != plan.states.size())
        throw std::invalid_argument("GLM Session batch plan differs from prepared state");
    plan.decode_routes = make_decode_routes(plan.shape, *plan.batches);
    return PreparedSession(std::make_unique<detail::SessionImpl>(
        std::move(definition), std::move(plan), std::move(directory)));
}

} // namespace ninfer::models::glm5next
