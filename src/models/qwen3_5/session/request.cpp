#include "models/qwen3_5/session/internal.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace ninfer::models::qwen3_5::detail {
namespace {

void validate_sampling(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        throw std::invalid_argument("top_p must be in [0,1]");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        throw std::invalid_argument("min_p must be in [0,1]");
    }
}

} // namespace

std::vector<context::MediaIdentityView>
prompt_media_identity(const qwen::PreparedPromptData& prompt) {
    std::vector<context::MediaIdentityView> media;
    media.reserve(prompt.vision_items.size());
    for (const auto& item : prompt.vision_items) media.push_back({&item});
    return media;
}

context::InputIdentityView prompt_identity(const qwen::PreparedPromptData& prompt,
                                           context::TokenView tokens,
                                           std::span<const context::MediaIdentityView> media) {
    context::InputIdentityView out{.tokens          = tokens,
                                   .types           = prompt.token_types,
                                   .generated_delta = prompt.rope_delta,
                                   .media           = media};
    for (int axis = 0; axis < 3; ++axis) out.positions[axis] = prompt.position_axis(axis);
    return out;
}

context::InputIdentityView RequestBasePlanImpl::identity_view(context::TokenView tokens) const {
    return prompt_identity(*prompt, tokens, media);
}

bool RequestBasePlanImpl::accepts_capture(std::uint32_t frontier) const noexcept {
    if (frontier == 0 || frontier > summary.prompt_tokens) { return false; }
    if (vision && !vision->can_checkpoint(frontier)) return false;
    return true;
}

CaptureGroup RequestBasePlanImpl::capture_group(std::uint32_t frontier) const {
    if (!accepts_capture(frontier)) {
        throw std::logic_error("capture identity requires a legal prompt frontier");
    }
    return {.frontier = frontier};
}

RequestBasePlan SessionImpl::plan_request(qwen::PreparedPromptData&& prompt,
                                          const runtime::ResolvedExecutionOptions& options) {
    if (prompt.token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    if (prompt.token_ids.size() > capacity) {
        throw std::invalid_argument("prompt exceeds configured context capacity");
    }
    if (prompt.token_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("prompt token count exceeds uint32");
    }
    for (const TokenId id : prompt.token_ids) {
        if (id < 0 || id >= static_cast<std::int32_t>(plan.profile->public_tokens)) {
            throw std::invalid_argument("prompt contains token outside the public token domain");
        }
    }
    if (prompt.token_types.size() != prompt.token_ids.size() ||
        prompt.positions.size() != 3ULL * prompt.token_ids.size()) {
        throw std::invalid_argument("prepared prompt token metadata has an invalid shape");
    }
    if (prompt.has_media() != !prompt.media_payloads.empty() ||
        prompt.media_payloads.size() != prompt.vision_items.size()) {
        throw std::invalid_argument("prepared prompt media payload is incomplete");
    }
    for (std::size_t i = 0; i < prompt.media_payloads.size(); ++i) {
        if (!prompt.media_payloads[i] ||
            prompt.media_payloads[i]->features_per_patch != qwen::kPreparedVisionPatchFeatures ||
            prompt.media_payloads[i]->patch_elements !=
                prompt.vision_items[i].patch_count * qwen::kPreparedVisionPatchFeatures) {
            throw std::invalid_argument("prepared prompt media item payload has an invalid shape");
        }
    }
    if (prompt.has_media() && !vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    validate_sampling(options.sampling);
    if (const auto& rewrite = prompt.identity.rewrite_checkpoint;
        rewrite &&
        (rewrite->recovery_frontier == 0 || rewrite->recovery_frontier > rewrite->frontier ||
         rewrite->frontier > prompt.token_ids.size())) {
        throw std::invalid_argument("input recovery is outside its typed rewrite prefix");
    }

    auto base                             = std::make_shared<RequestBasePlanImpl>();
    base->context_cache                   = prompt.context_cache;
    base->summary.prompt_tokens           = static_cast<std::uint32_t>(prompt.token_ids.size());
    base->summary.requested_output_tokens = options.requested_output_tokens;
    const std::uint32_t capacity_output =
        capacity - base->summary.prompt_tokens + static_cast<std::uint32_t>(1);
    base->summary.effective_output_tokens =
        std::min(options.requested_output_tokens, capacity_output);
    base->summary.effective_limit_reason = options.requested_output_tokens <= capacity_output
                                               ? FinishReason::OutputLimit
                                               : FinishReason::ContextCapacity;
    base->sampling                       = options.sampling;
    base->allow_prefix_reuse             = options.allow_prefix_reuse && prompt.identity.reusable;
    base->summary.publish_continuation =
        options.allow_prefix_reuse && prompt.identity.reusable && context_cache.enabled;
    if (prompt.has_media()) {
        if (!plan.vision_max_features) {
            throw std::logic_error("Vision prompt has no startup workspace plan");
        }
        base->vision = qwen::prepare_vision_input(prompt, *plan.profile->config.vision,
                                                  plan.vision_max_features);
    }

    base->prefix_identity_tag = static_cast<std::uint32_t>(speculative_backend) |
                                (static_cast<std::uint32_t>(plan.proposal_head) << 8U) |
                                (static_cast<std::uint32_t>(plan.kv_storage) << 16U) |
                                (static_cast<std::uint32_t>(plan.linear_state_dtype) << 24U);
    base->prompt = std::make_shared<const qwen::PreparedPromptData>(std::move(prompt));
    base->media  = prompt_media_identity(*base->prompt);
    base->query  = context::PrefixQuery(prefixes, base->prefix_identity_tag, base->identity_view());
    if (base->summary.publish_continuation) {
        const auto& prepared = *base->prompt;
        const auto add       = [&](std::uint32_t frontier, runtime::CheckpointRole role,
                             SharedCandidateEvidence evidence = SharedCandidateEvidence::None) {
            if (!base->accepts_capture(frontier)) { return; }
            auto it =
                std::find_if(base->capture_groups.begin(), base->capture_groups.end(),
                                   [frontier](const auto& group) { return group.frontier == frontier; });
            if (it == base->capture_groups.end()) {
                base->capture_groups.push_back(base->capture_group(frontier));
                it = std::prev(base->capture_groups.end());
            }
            it->evidence |= evidence;
            if (std::find(it->roles.begin(), it->roles.end(), role) == it->roles.end()) {
                it->roles.push_back(role);
            }
        };
        const auto& rewrite = prepared.identity.rewrite_checkpoint;
        add(rewrite ? rewrite->recovery_frontier : base->summary.prompt_tokens,
            runtime::CheckpointRole::InputReplay);
        for (const auto& opportunity : prepared.context_cache.opportunities) {
            add(opportunity.frontier,
                opportunity.kind == PromptCacheMarkerKind::PrivateLongAnchor
                    ? runtime::CheckpointRole::LongAnchor
                    : runtime::CheckpointRole::SharedPrefix,
                opportunity.evidence);
        }
        std::sort(base->capture_groups.begin(), base->capture_groups.end(),
                  [](const auto& a, const auto& b) { return a.frontier < b.frontier; });
    }
    return RequestBasePlan(std::move(base));
}

UnitDemand SessionImpl::prefill_unit(std::uint32_t prompt, std::uint32_t cursor) const {
    UnitDemand out{.kind = ExecutionUnitKind::Prefill};
    out.main_frontier    = std::min(prompt, cursor + prefill_chunk);
    out.backend_frontier = speculative_backend == SpeculativeBackend::Mtp
                               ? (out.main_frontier ? out.main_frontier - 1 : 0)
                           : has_backend_pool() ? out.main_frontier
                                                : 0;
    return out;
}

UnitDemand SessionImpl::next_unit(const SequenceState& state, const RequestControl& request,
                                  ExecutionUnitKind kind, std::uint32_t tokens) const {
    UnitDemand out{.kind = kind, .tokens = tokens};
    const auto f = state.continuation.metadata.execution_frontier;
    switch (kind) {
    case ExecutionUnitKind::Prefill: {
        if (request.lifecycle != Lifecycle::Prefilling || !request.prefill)
            throw std::logic_error("prefill demand requires a prefill cursor");
        const auto prompt = request.prefill->prompt_tokens;
        const auto limit  = tokens ? f + std::min(tokens, prompt - f) : prompt;
        out.main_frontier = window_end(state, request, f, limit, vision::Window{});
        break;
    }
    case ExecutionUnitKind::Replay:
        if (request.lifecycle != Lifecycle::Replaying)
            throw std::logic_error("request is not replaying");
        out.main_frontier = window_end(state, request, request.replay_cursor, request.replay_target,
                                       vision::Window{});
        break;
    case ExecutionUnitKind::Decode:
        if (request.lifecycle != Lifecycle::Active || tokens != 1 || f >= capacity)
            throw std::logic_error("decode requires one active anchor within context");
        out.main_frontier = f + 1;
        break;
    case ExecutionUnitKind::Control:
        if (request.lifecycle != Lifecycle::Active || !tokens || tokens > capacity - f)
            throw std::logic_error("control demand is outside the available context");
        out.main_frontier = f + tokens;
        break;
    case ExecutionUnitKind::Normalize:
        out.main_frontier = f;
        break;
    }
    out.backend_frontier = speculative_backend == SpeculativeBackend::Mtp
                               ? (out.main_frontier ? out.main_frontier - 1 : 0)
                           : has_backend_pool() ? out.main_frontier
                                                : 0;
    return out;
}

ResourceReservation SessionImpl::reserve_units(std::span<const ExecutionUnit> units) {
    struct Need {
        std::uint32_t lane = 0;
        UnitDemand demand{}, coverage{};
        std::uint32_t old_main = 0, old_backend = 0, add_main = 0, add_backend = 0;
        context::ContextDemandId main_id{}, backend_id{};
        bool added = false;
    };

    std::vector<Need> needs;
    needs.reserve(units.size());
    const auto mark = next_lane_mark();
    for (std::size_t index = 0; index < units.size(); ++index) {
        const auto& unit = units[index];
        if (!valid_sequence(unit.sequence)) {
            throw std::logic_error("execution unit has a stale lane");
        }
        const auto lane = this->lane(unit.sequence);
        if (lane_marks[lane] == mark) throw std::logic_error("duplicate lane in unit reservation");
        lane_marks[lane]  = mark;
        auto& need        = needs.emplace_back();
        need.lane         = lane;
        auto& request     = requests[lane];
        const auto& state = active_sequence(lane);
        need.demand       = next_unit(state, request, unit.kind, unit.tokens);
        if (unit.kind == ExecutionUnitKind::Prefill || unit.kind == ExecutionUnitKind::Replay) {
            auto& demand = need.demand;
            demand.main_frontier =
                window_end(state, request, state.continuation.metadata.execution_frontier,
                           demand.main_frontier, vision_window);
            demand.backend_frontier = speculative_backend == SpeculativeBackend::Mtp
                                          ? (demand.main_frontier ? demand.main_frontier - 1 : 0)
                                      : has_backend_pool() ? demand.main_frontier
                                                           : 0;
        }
        if ((unit.kind == ExecutionUnitKind::Prefill || unit.kind == ExecutionUnitKind::Replay) &&
            need.demand.main_frontier == state.continuation.metadata.execution_frontier &&
            state.continuation.metadata.execution_frontier < request.base->summary.prompt_tokens)
            return {.status = runtime::UnitReservationStatus::ExecutionUnavailable};
        if (request.permit && unit.kind == ExecutionUnitKind::Prefill &&
            request.permit->kind != unit.kind)
            throw std::logic_error("an existing execution permit cannot change its operation");
        if (request.permit && unit.kind != ExecutionUnitKind::Prefill) {
            const auto& permit = *request.permit;
            if (permit.kind != unit.kind || permit.tokens != unit.tokens)
                throw std::logic_error("an existing execution permit cannot change its operation");
            if (unit.kind == ExecutionUnitKind::Prefill || unit.kind == ExecutionUnitKind::Replay) {
                // A permit retains capacity through its frontier. A checkpoint or an execution
                // window may shorten the next prefix, but cannot enlarge that retained grant.
                need.demand.main_frontier =
                    std::min(need.demand.main_frontier, permit.main_frontier);
                need.demand.backend_frontier =
                    std::min(need.demand.backend_frontier, permit.backend_frontier);
            } else if (permit.main_frontier != need.demand.main_frontier ||
                       permit.backend_frontier != need.demand.backend_frontier)
                throw std::logic_error("an existing execution permit cannot change its frontier");
        }
        need.coverage = request.recovery ? request.recovery->coverage : need.demand;
        if (need.demand.main_frontier > need.coverage.main_frontier ||
            need.demand.backend_frontier > need.coverage.backend_frontier)
            throw std::logic_error("execution exceeds the retained recovery capacity");
        if (request.permit && unit.kind != ExecutionUnitKind::Prefill) continue;
        const auto main = text_kv_histories->write_pages(state.kv->text.handle(),
                                                         state.continuation.metadata.text_kv_valid,
                                                         need.coverage.main_frontier);
        need.old_main   = text_kv_histories->reserved_growth_pages(state.kv->text.handle());
        need.add_main   = main > need.old_main ? main - need.old_main : 0;
        if (state.kv->backend) {
            const auto backend = backend_kv_histories->write_pages(state.kv->backend->handle(),
                                                                   backend_kv_valid(state),
                                                                   need.coverage.backend_frontier);
            need.old_backend =
                backend_kv_histories->reserved_growth_pages(state.kv->backend->handle());
            need.add_backend = backend > need.old_backend ? backend - need.old_backend : 0;
        }
    }
    ContextDemand bundle;
    for (auto& need : needs) {
        const auto lane = need.lane;
        if (requests[lane].permit && !need.add_main && !need.add_backend) continue;
        const auto& state = active_sequence(lane);
        need.main_id =
            bundle.add_growth(*text_kv_histories, state.kv->text.handle(), need.add_main);
        if (state.kv->backend)
            need.backend_id = bundle.add_growth(*backend_kv_histories, state.kv->backend->handle(),
                                                need.add_backend);
    }
    auto assessment = directory.assess(bundle);
    if (!assessment.ready()) return {.assessment = std::move(assessment)};
    auto reserved = directory.reserve(bundle);
    if (!reserved) return {.assessment = std::move(reserved.assessment)};
    try {
        for (auto& need : needs) {
            const auto lane = need.lane;
            if (requests[lane].permit && !need.add_main && !need.add_backend) continue;
            auto& state = active_sequence(lane);
            need.added  = true;
            auto main   = reserved.reservation->take(need.main_id);
            text_kv_histories->prepare_growth(state.kv->text.handle(), main);
            text_kv_histories->adopt_growth(state.kv->text.handle(), std::move(main));
            if (state.kv->backend) {
                auto backend = reserved.reservation->take(need.backend_id);
                backend_kv_histories->prepare_growth(state.kv->backend->handle(), backend);
                backend_kv_histories->adopt_growth(state.kv->backend->handle(), std::move(backend));
            }
        }
    } catch (...) {
        for (const auto& need : needs) {
            const auto lane = need.lane;
            if (!need.added) { continue; }
            auto& state = active_sequence(lane);
            text_kv_histories->shrink_growth(state.kv->text.handle(), need.old_main);
            if (state.kv->backend) {
                backend_kv_histories->shrink_growth(state.kv->backend->handle(), need.old_backend);
            }
        }
        throw;
    }
    for (const auto& need : needs)
        if (!requests[need.lane].permit || need.demand.kind == ExecutionUnitKind::Prefill)
            requests[need.lane].permit = need.demand;
    return {.status = runtime::UnitReservationStatus::Granted};
}

void SessionImpl::release_units(std::span<const SequenceHandle> handles) noexcept {
    try {
        for (const auto handle : handles) {
            if (!valid_sequence(handle) || execution_pending(handle)) continue;
            const auto l  = lane(handle);
            auto& state   = sequences[l];
            auto& request = requests[l];
            if (state.kv) {
                text_kv_histories->shrink_growth(
                    state.kv->text.handle(),
                    request.recovery
                        ? text_kv_histories->write_pages(state.kv->text.handle(),
                                                         state.continuation.metadata.text_kv_valid,
                                                         request.recovery->coverage.main_frontier)
                        : 0);
                if (state.kv->backend)
                    backend_kv_histories->shrink_growth(
                        state.kv->backend->handle(),
                        request.recovery ? backend_kv_histories->write_pages(
                                               state.kv->backend->handle(), backend_kv_valid(state),
                                               request.recovery->coverage.backend_frontier)
                                         : 0);
            }
            request.permit.reset();
        }
    } catch (...) { std::terminate(); }
}

void SessionImpl::require_unit(std::uint32_t lane, ExecutionUnitKind kind,
                               std::uint32_t tokens) const {
    if (!requests[lane].permit || requests[lane].permit->kind != kind ||
        requests[lane].permit->tokens != tokens)
        throw std::logic_error("execution does not match its reserved unit");
}

bool SessionImpl::prepare_settlement(std::uint32_t lane, const ContinuationMetadata& continuation,
                                     Lifecycle lifecycle, std::size_t ledger_tokens,
                                     context::ContextTransaction& transaction) {
    auto& state   = sequences[lane];
    auto& request = requests[lane];
    const bool retain =
        request.recovery && (lifecycle == Lifecycle::Replaying || lifecycle == Lifecycle::Pending ||
                             (lifecycle != Lifecycle::Finishable &&
                              continuation.execution_frontier <= request.recovery->frontier &&
                              ledger_tokens <= request.recovery->ledger_tokens));
    if (state.kv) {
        text_kv_histories->prepare_commit(state.kv->text, continuation.text_kv_valid,
                                          retain ? request.recovery->coverage.main_frontier : 0,
                                          transaction);
        if (state.kv->backend)
            backend_kv_histories->prepare_commit(
                *state.kv->backend, continuation.backend_kv_valid,
                retain ? request.recovery->coverage.backend_frontier : 0, transaction);
    }
    return retain;
}

void SessionImpl::adopt_unit(std::uint32_t lane, const ContinuationMetadata& continuation,
                             bool state_written, bool retain_recovery) noexcept {
    auto& state   = sequences[lane];
    auto& request = requests[lane];
    if (state_written) complete_state_write(state);
    state.continuation.metadata = continuation;
    if (!retain_recovery) request.recovery.reset();
    request.permit.reset();
}

} // namespace ninfer::models::qwen3_5::detail
