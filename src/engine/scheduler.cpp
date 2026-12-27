#include "ninfer/engine/scheduler.h"

#include <algorithm>
#include <cmath>

namespace ninfer::engine {

std::uint32_t SchedulableSeq::vision_chunk(std::uint32_t begin, std::uint32_t end,
                                            std::uint32_t budget) const noexcept {
    // A few tail columns can bring an entire additional encoder invocation onto
    // the stream. Only defer it if the step keeps at least 3/4 of its text work.
    const auto length = end - begin;
    const auto after = std::ranges::lower_bound(multimodal_slices, end, {},
                                                &model::MultimodalSliceRef::token_position);
    if (after == multimodal_slices.begin()) return length;
    const auto tail = after - 1;
    if (tail->token_position <= begin || tail->token_position + tail->token_count <= end ||
        (tail->token_position - begin) * 4 < length * 3)
        return length;

    std::uint32_t vit_tokens = 0;
    for (auto it = tail; it != multimodal_slices.begin();) {
        --it;
        if (it->token_position + it->token_count <= begin) break;
        const auto key = it->unit_key();
        if (key == tail->unit_key()) return length;
        if (std::ranges::find(it + 1, tail, key, &model::MultimodalSliceRef::unit_key) == tail)
            vit_tokens += it->token_count;
    }
    return vit_tokens && vit_tokens + tail->token_count > budget ? tail->token_position - begin
                                                                  : length;
}

namespace {

std::uint32_t compute_decode_credit(std::uint32_t prefill_tokens,
                                    const SchedulerPolicy& policy) noexcept {
    const auto quantum = policy.prefill_decode_credit_tokens;
    if (quantum == 0U || prefill_tokens == 0U) return policy.max_prefill_wait_steps;
    const auto credit = 1U + (prefill_tokens - 1U) / quantum;
    const auto cap =
        std::max(policy.max_prefill_wait_steps, policy.max_prefill_decode_credit_steps);
    return std::clamp(credit, policy.max_prefill_wait_steps, cap);
}

std::uint32_t prefill_token_count(const model::StepCommand& cmd) noexcept {
    std::uint32_t tokens = 0;
    for (const auto& w : cmd.work) tokens += w.token_count;
    return tokens;
}

bool is_prefill_higher_priority(const SchedulableSeq& a, const SchedulableSeq& b,
                                OrderPolicy order, std::uint64_t aging_ns_per_token,
                                std::uint64_t now_ns) noexcept {
    // Recompute-preempted victims always recover first (anti-starvation).
    if (a.high_priority_recovery != b.high_priority_recovery) { return a.high_priority_recovery; }
    if (order == OrderPolicy::SrptAging) {
        const auto effective_remaining = [&](const SchedulableSeq& s) noexcept -> std::uint64_t {
            const std::uint64_t rem    = s.remaining_prefill();
            const std::uint64_t waited = now_ns > s.arrival_ns ? (now_ns - s.arrival_ns) : 0ULL;
            const std::uint64_t credit =
                aging_ns_per_token > 0 ? (waited / aging_ns_per_token) : 0;
            return rem > credit ? rem - credit : 0ULL;
        };
        const std::uint64_t ea = effective_remaining(a);
        const std::uint64_t eb = effective_remaining(b);
        if (ea != eb) return ea < eb;
    }
    if (a.arrival_ns != b.arrival_ns) return a.arrival_ns < b.arrival_ns;
    return a.request_id < b.request_id;
}

model::StepCommand
build_decode_command(model::StepId step_id, std::uint32_t flight_slot, const ReplicaOffer& offer,
                     const model::ModelSpec& model_spec, const SchedulerPolicy& policy,
                     std::uint64_t weight_epoch, std::uint32_t forced_graph_bucket = 0,
                     bool force_eager = false, bool allow_mixed_pack = true) {
    model::StepCommand cmd;
    cmd.step_id      = step_id;
    cmd.flight_slot  = flight_slot;
    cmd.replica_id   = offer.replica_id;
    cmd.weight_epoch = weight_epoch;

    const std::uint32_t max_batch =
        std::min(policy.max_batch_size,
                 model_spec.max_batch_size > 0 ? model_spec.max_batch_size : policy.max_batch_size);
    const std::uint32_t limit = std::min<std::uint32_t>(
        max_batch, static_cast<std::uint32_t>(offer.decode_candidates.size()));

    bool any_spec           = false;
    std::uint32_t max_draft = 0;

    cmd.work.reserve(limit);
    for (std::uint32_t i = 0; i < limit; ++i) {
        const auto& s = offer.decode_candidates[i];
        model::SequenceStepWork w;
        w.request_id        = s.request_id;
        w.seq_id            = s.seq_id;
        std::uint32_t eff_draft =
            offer.speculative_enabled
                ? (limit > kAdaptiveSpecBatchLimit ? s.max_draft_budget : s.draft_budget)
                : 0U;
        if (eff_draft > 0) {
            if (s.max_output_tokens > 0) {
                const std::uint32_t rem_out =
                    s.max_output_tokens > s.generated_tokens
                        ? (s.max_output_tokens - s.generated_tokens)
                        : 0U;
                eff_draft = rem_out > 1U ? std::min(eff_draft, rem_out - 1U) : 0U;
            }
            if (model_spec.max_context_tokens > 0) {
                const std::uint32_t rem_ctx =
                    model_spec.max_context_tokens > s.computed_tokens
                        ? (model_spec.max_context_tokens - s.computed_tokens)
                        : 0U;
                eff_draft = rem_ctx > 1U ? std::min(eff_draft, rem_ctx - 1U) : 0U;
            }
            if (s.has_grammar) {
                // GrammarSession::kMaxLookahead == 32 (1 base + up to 31 drafts).
                eff_draft = std::min<std::uint32_t>(eff_draft, 31U);
            }
        }
        w.kind             = eff_draft > 0 ? model::SequenceWorkKind::SpecVerify
                                           : model::SequenceWorkKind::Decode;
        w.token_offset     = s.computed_tokens;
        w.token_count      = 1;
        w.sample           = true;
        w.table_row        = s.table_row;
        w.has_grammar_mask = s.has_grammar;
        if (eff_draft > 0) {
            w.draft_budget = eff_draft;
            any_spec       = true;
            max_draft      = std::max(max_draft, eff_draft);
        }
        cmd.work.push_back(std::move(w));
    }

    cmd.mode         = any_spec ? model::StepMode::SpeculativeVerify : model::StepMode::Decode;
    cmd.verify_width = any_spec ? (max_draft + 1) : 1;

    // MixedPacked: pack remaining token budget with prefill chunks if non-speculative & allowed.
    if (allow_mixed_pack && !any_spec && policy.batch_shape == BatchShapePolicy::MixedPacked &&
        offer.can_accept_prefill && !offer.prefill_candidates.empty()) {
        const std::uint32_t cap =
            (force_eager && policy.domain_hybrid_prefill_cap > 0)
                ? std::min(offer.prefill_budget, policy.domain_hybrid_prefill_cap)
                : offer.prefill_budget;
        std::uint32_t budget = cap > limit ? cap - limit : 0;
        for (const auto& s : offer.prefill_candidates) {
            if (budget == 0 || cmd.work.size() >= max_batch) break;
            const auto chunk = s.prefill_chunk(budget);
            if (chunk == 0) continue;
            model::SequenceStepWork w;
            w.request_id = s.request_id;
            w.seq_id     = s.seq_id;
            w.kind       = model::SequenceWorkKind::Prefill;
            if (s.replay_tokens > 0) {
                w.token_offset =
                    s.computed_tokens >= s.replay_tokens ? (s.computed_tokens - s.replay_tokens) : 0;
                w.token_count = chunk;
                w.sample      = false;
            } else {
                w.token_offset = s.computed_tokens;
                w.token_count  = chunk;
                w.sample       = (s.computed_tokens + chunk >= s.total_tokens);
            }
            w.table_row        = s.table_row;
            w.has_grammar_mask = s.has_grammar && w.sample;
            cmd.work.push_back(std::move(w));
            budget -= chunk;
        }
    }

    const bool pure_decode =
        (cmd.mode == model::StepMode::Decode || cmd.mode == model::StepMode::SpeculativeVerify) &&
        (cmd.work.size() == limit);
    if (pure_decode && !force_eager) {
        const std::uint32_t bucket =
            forced_graph_bucket > 0
                ? forced_graph_bucket
                : StepScheduler::select_graph_bucket(static_cast<std::uint32_t>(cmd.work.size()),
                                                     model_spec.graph_buckets);
        if (bucket > 0) {
            cmd.use_graph         = true;
            cmd.graph_bucket_rows = bucket;
        }
    }
    // split_head_decision is set by EngineCore::prepare_and_launch_envelope on optimistic Overlap k+1 steps.
    return cmd;
}

model::StepCommand build_prefill_command(model::StepId step_id, std::uint32_t flight_slot,
                                         const ReplicaOffer& offer, std::uint32_t token_cap,
                                         const model::ModelSpec& model_spec,
                                         const SchedulerPolicy& policy,
                                         std::uint64_t weight_epoch) {
    model::StepCommand cmd;
    cmd.step_id      = step_id;
    cmd.flight_slot  = flight_slot;
    cmd.replica_id   = offer.replica_id;
    cmd.mode         = model::StepMode::Prefill;
    cmd.verify_width = 1;
    cmd.weight_epoch = weight_epoch;

    const std::uint32_t max_batch =
        std::min(policy.max_batch_size,
                 model_spec.max_batch_size > 0 ? model_spec.max_batch_size : policy.max_batch_size);
    auto budget = std::min(offer.prefill_budget, token_cap);
    if (!offer.prefill_candidates.empty() && offer.prefill_candidates.front().indivisible_prefill)
        budget = std::max(budget, offer.prefill_candidates.front().remaining_prefill());
    bool batch_is_replay = false;
    for (const auto& s : offer.prefill_candidates) {
        if (budget == 0 || cmd.work.size() >= max_batch) break;
        const bool is_replay = (s.replay_tokens > 0U);
        if (!cmd.work.empty() && is_replay != batch_is_replay) continue;
        const auto chunk = s.prefill_chunk(budget);
        if (chunk == 0) continue;
        if (cmd.work.empty()) batch_is_replay = is_replay;
        model::SequenceStepWork w;
        w.request_id = s.request_id;
        w.seq_id     = s.seq_id;
        w.kind       = model::SequenceWorkKind::Prefill;
        if (s.replay_tokens > 0) {
            w.token_offset =
                s.computed_tokens >= s.replay_tokens ? (s.computed_tokens - s.replay_tokens) : 0;
            w.token_count           = chunk;
            w.sample                = false;
            w.is_kv_readonly_replay = true;
        } else {
            w.token_offset = s.computed_tokens;
            w.token_count  = chunk;
            w.sample       = (s.computed_tokens + chunk >= s.total_tokens);
        }
        w.table_row        = s.table_row;
        w.has_grammar_mask = s.has_grammar && w.sample;
        cmd.work.push_back(std::move(w));
        budget -= chunk;
    }
    return cmd;
}

model::StepCommand build_zero_source_command(model::StepId step_id, std::uint32_t flight_slot,
                                             std::uint32_t replica_id, std::uint32_t verify_width,
                                             std::uint64_t weight_epoch) {
    model::StepCommand cmd;
    cmd.step_id      = step_id;
    cmd.flight_slot  = flight_slot;
    cmd.replica_id   = replica_id;
    cmd.mode         = model::StepMode::ZeroSource;
    cmd.verify_width = verify_width;
    cmd.weight_epoch = weight_epoch;
    return cmd;
}

} // namespace

void AdaptiveSpecState::reset(std::uint32_t max_draft_tokens) noexcept {
    ewma_accept_rate = 0.70;
    max_budget       = max_draft_tokens;
    current_budget   = max_draft_tokens;
    non_spec_steps   = 0;
}

void AdaptiveSpecState::observe_non_spec_step(const SpeculativePolicy& policy) noexcept {
    if (!current_budget && max_budget && ++non_spec_steps >= policy.probe_interval_steps) {
        current_budget = (max_budget + 1U) / 2U;
        non_spec_steps = 0;
    }
}

void AdaptiveSpecState::observe(std::uint32_t proposed, std::uint32_t accepted,
                                const SpeculativePolicy& policy) noexcept {
    if (proposed == 0 || max_budget == 0) return;
    non_spec_steps = 0;
    const double rate =
        static_cast<double>(std::min(accepted, proposed)) / static_cast<double>(proposed);
    ewma_accept_rate = policy.ewma_alpha * rate + (1.0 - policy.ewma_alpha) * ewma_accept_rate;
    if (ewma_accept_rate < policy.max_accept_to_shrink && current_budget > 0) {
        --current_budget;
    } else if (ewma_accept_rate >= policy.min_accept_to_expand && current_budget < max_budget) {
        ++current_budget;
    }
}

std::uint32_t StepScheduler::select_graph_bucket(std::uint32_t rows,
                                                 std::span<const std::uint32_t> buckets) noexcept {
    if (rows == 0 || buckets.empty()) return 0;
    for (std::uint32_t b : buckets) {
        if (b >= rows) return b;
    }
    return 0;
}

ReplicaOffer StepScheduler::build_offer(std::uint32_t replica_id, std::uint32_t free_flight_slots,
                                        ServingRole role, bool prefill_frozen,
                                        bool enable_decode_overlap,
                                        std::span<const SchedulableSeq> active_seqs,
                                        const model::ModelSpec& model_spec,
                                        std::uint64_t now_ns, std::uint32_t pp_size,
                                        std::uint32_t block_tokens,
                                        std::uint64_t in_flight_prefill_tokens,
                                        bool pp_steady_saturated) const {
    ReplicaOffer offer;
    offer.replica_id               = replica_id;
    offer.free_flight_slots        = free_flight_slots;
    offer.pp_size                  = std::max<std::uint32_t>(1U, pp_size);
    offer.block_tokens             = std::max<std::uint32_t>(1U, block_tokens);
    offer.in_flight_prefill_tokens = in_flight_prefill_tokens;
    offer.can_accept_decode        = (role != ServingRole::PrefillOnly);
    offer.speculative_enabled    = policy_.speculative.enabled &&
                                   policy_.speculative.max_draft_tokens > 0 &&
                                   model_spec.max_draft_tokens > 0;
    offer.decode_overlap_enabled = enable_decode_overlap;

    std::uint64_t pending_tokens = in_flight_prefill_tokens;
    for (const auto& s : active_seqs) {
        if (s.needs_prefill()) {
            pending_tokens += s.remaining_prefill();
            offer.prefill_candidates.push_back(s);
        } else {
            offer.decode_candidates.push_back(s);
            if (s.has_grammar) offer.has_constrained_decode = true;
        }
    }
    // On DecodeOnly, admission only admits PD-imported sequences; allow their partial tail
    // (< block_tokens) or ExactBoundedReplay suffix to complete rather than deadlocking!
    offer.can_accept_prefill =
        !prefill_frozen && (role != ServingRole::DecodeOnly || !offer.prefill_candidates.empty());

    // Order prefill candidates by recovery priority + OrderPolicy.
    const auto order = policy_.order == OrderPolicy::Auto
                           ? (offer.pp_size > 1 ? policy_.pipeline_order : OrderPolicy::Fcfs)
                           : policy_.order;
    std::ranges::sort(offer.prefill_candidates,
                      [&](const SchedulableSeq& a, const SchedulableSeq& b) {
                          return is_prefill_higher_priority(a, b, order,
                                                            policy_.srpt_aging_ns_per_token, now_ns);
                      });

    // Order decode candidates deterministically by arrival/id.
    std::ranges::sort(offer.decode_candidates,
                      [](const SchedulableSeq& a, const SchedulableSeq& b) {
                          if (a.arrival_ns != b.arrival_ns) return a.arrival_ns < b.arrival_ns;
                          return a.request_id < b.request_id;
                      });

    // Compute prefill token budget according to BudgetPolicy.
    std::uint32_t budget = policy_.max_prefill_tokens_per_step;
    switch (policy_.budget) {
    case BudgetPolicy::Fixed:
        break;
    case BudgetPolicy::WaveAdaptive: {
        const std::uint32_t decode_n = static_cast<std::uint32_t>(offer.decode_candidates.size());
        budget                       = std::max<std::uint32_t>(64U, budget / (1U + decode_n / 8U));
        break;
    }
    case BudgetPolicy::ItlSloGuard:
        if (!offer.decode_candidates.empty() && policy_.itl_prefill_chunk_cap > 0) {
            budget = std::min(budget, policy_.itl_prefill_chunk_cap);
        }
        break;
    }

    if (offer.pp_size > 1 && policy_.min_pp_chunk_tokens && offer.can_accept_prefill &&
        !offer.prefill_candidates.empty()) {
        const auto cap = budget;
        double ideal   = 0.0;
        if (pp_steady_saturated) {
            // Sustained stream filling all PP stages: no cold fill/drain bubble, so size to
            // keep every stage busy at full whole-request or steady per-stage throughput.
            std::uint32_t longest = 0;
            for (const auto& seq : offer.prefill_candidates) {
                longest = std::max(longest, seq.remaining_prefill());
            }
            ideal = std::max(static_cast<double>(pending_tokens) / offer.pp_size,
                             static_cast<double>(longest));
        } else {
            // Cold wave: minimize (W / c + P - 1) * (c + T0) over work pending in this pipeline.
            ideal = std::sqrt(static_cast<double>(pending_tokens) *
                              policy_.pp_stage_overhead_tokens / (offer.pp_size - 1U));
        }
        const auto aligned = std::ceil(ideal / offer.block_tokens) * offer.block_tokens;
        budget = static_cast<std::uint32_t>(std::clamp<double>(
            aligned, std::min(policy_.min_pp_chunk_tokens, cap), cap));

        // Finish a near-sized head request in one step without breaching the policy cap.
        const auto remaining = offer.prefill_candidates.front().remaining_prefill();
        if (remaining <= cap && remaining >= 0.75 * budget && remaining <= 1.25 * budget)
            budget = remaining;
    }
    if (!offer.prefill_candidates.empty() && offer.prefill_candidates.front().indivisible_prefill)
        budget = std::max(budget, offer.prefill_candidates.front().remaining_prefill());
    offer.prefill_budget = budget;
    return offer;
}

std::uint32_t
DomainPlanner::effective_prefill_wait_steps(const SchedulerPolicy& policy) const noexcept {
    return std::max(policy.max_prefill_wait_steps, required_decode_steps_);
}

std::optional<model::CollectiveEnvelope>
DomainPlanner::plan_step(model::StepId step_id, std::uint32_t flight_slot,
                         std::span<const ReplicaOffer> offers, const model::ModelSpec& model_spec,
                         const SchedulerPolicy& policy, std::uint64_t weight_epoch,
                         bool coupled_domain) {
    if (offers.empty()) return std::nullopt;

    bool any_work    = false;
    bool any_decode  = false;
    bool any_prefill = false;
    for (const auto& o : offers) {
        if (o.free_flight_slots == 0) return std::nullopt;
        if (!o.decode_candidates.empty() && o.can_accept_decode) any_decode = true;
        if (!o.prefill_candidates.empty() && o.can_accept_prefill) any_prefill = true;
        if (o.has_work()) any_work = true;
    }
    if (!any_work) return std::nullopt;

    // Bidirectional fairness gate.
    const auto eff_wait      = effective_prefill_wait_steps(policy);
    const bool force_prefill = any_prefill && (prefill_wait_steps_ >= eff_wait);
    const bool force_decode =
        any_decode && (consecutive_prefill_steps_ >= policy.max_consecutive_prefill_steps);

    model::CollectiveEnvelope env;
    env.step_id     = step_id;
    env.flight_slot = flight_slot;
    env.replica_commands.reserve(offers.size());

    if (!coupled_domain || offers.size() == 1) {
        const auto& o    = offers[0];
        const bool can_d = o.can_accept_decode && !o.decode_candidates.empty();
        const bool can_p = o.can_accept_prefill && !o.prefill_candidates.empty();

        bool run_prefill = false;
        if (can_p && !can_d) {
            run_prefill = true;
        } else if (can_p && can_d) {
            if (force_prefill && !force_decode) {
                run_prefill = true;
            } else if (force_decode) {
                run_prefill = false;
            } else {
                // Default low-ITL behavior: run Decode unless prefill waited enough.
                run_prefill = false;
            }
        }

        if (run_prefill) {
            env.replica_commands.push_back(build_prefill_command(
                step_id, flight_slot, o, o.prefill_budget, model_spec, policy, weight_epoch));
            required_decode_steps_ =
                compute_decode_credit(prefill_token_count(env.replica_commands.back()), policy);
            ++consecutive_prefill_steps_;
            prefill_wait_steps_ = 0;
        } else {
            auto cmd = build_decode_command(step_id, flight_slot, o, model_spec, policy,
                                            weight_epoch);
            bool any_packed_prefill  = false;
            std::uint32_t seq_tokens = 0;
            for (const auto& w : cmd.work) {
                if (w.kind == model::SequenceWorkKind::Prefill) {
                    any_packed_prefill = true;
                    seq_tokens += w.token_count;
                } else {
                    seq_tokens += cmd.verify_width;
                }
            }
            if (any_packed_prefill) {
                cmd.use_graph         = false;
                cmd.graph_bucket_rows = 0;
            }
            env.is_hybrid_step = any_packed_prefill;
            cmd.is_decode_step = !any_packed_prefill;
            const std::uint32_t total_tokens =
                (cmd.use_graph && !any_packed_prefill)
                    ? (cmd.graph_bucket_rows * cmd.verify_width)
                    : seq_tokens;
            cmd.collective.domain_max_tokens = total_tokens;
            cmd.collective.verify_width      = cmd.verify_width;
            cmd.collective.vocab_slot_cols   = total_tokens;
            env.replica_commands.push_back(std::move(cmd));
            consecutive_prefill_steps_ = 0;
            const bool wanted_p = o.has_waiting_prefill || can_p;
            if (wanted_p && !any_packed_prefill) {
                ++prefill_wait_steps_;
            } else {
                prefill_wait_steps_    = 0;
                required_decode_steps_ = 0;
            }
        }
        return env;
    }

    // Multi-replica coupled execution domain (e.g. DP8 x EP8).
    const std::uint32_t max_consec_p =
        (policy.coupled_prefill_steps_when_decoding > 0U)
            ? std::min(policy.max_consecutive_prefill_steps,
                       policy.coupled_prefill_steps_when_decoding)
            : policy.max_consecutive_prefill_steps;
    const bool coupled_force_decode = any_decode && (consecutive_prefill_steps_ >= max_consec_p);

    enum class Choice : std::uint8_t { Zero, Decode, Prefill };
    std::vector<Choice> choices(offers.size(), Choice::Zero);
    std::uint32_t decode_replicas  = 0;
    std::uint32_t prefill_replicas = 0;

    const bool adaptive = policy.coupled_step_mode == CoupledStepMode::AdaptiveHybrid;
    replica_prefill_wait_steps_.resize(offers.size());
    if (adaptive) replica_required_decode_steps_.resize(offers.size());

    const bool domain_prefill =
        (any_prefill && !any_decode) || (force_prefill && !coupled_force_decode);
    for (std::size_t i = 0; i < offers.size(); ++i) {
        const auto& o    = offers[i];
        const bool can_d = o.can_accept_decode && !o.decode_candidates.empty();
        const bool can_p = o.can_accept_prefill && !o.prefill_candidates.empty();

        if (!can_d && !can_p) {
            choices[i] = Choice::Zero;
            continue;
        }
        if (adaptive) {
            // A short chunk on another replica must not cut this replica's Decode run short.
            const auto rep_wait =
                std::max(policy.max_prefill_wait_steps, replica_required_decode_steps_[i]);
            const bool rep_force_prefill = replica_prefill_wait_steps_[i] >= rep_wait;
            if (can_d && can_p) {
                choices[i] =
                    (rep_force_prefill && !coupled_force_decode) ? Choice::Prefill : Choice::Decode;
            } else if (can_d) {
                choices[i] = Choice::Decode;
            } else {
                choices[i] = Choice::Prefill;
            }
        } else {
            // Homogeneous domain wave.
            if (domain_prefill) {
                choices[i] = can_p ? Choice::Prefill : Choice::Zero;
            } else {
                choices[i] = can_d ? Choice::Decode : Choice::Zero;
            }
        }

        if (choices[i] == Choice::Decode) ++decode_replicas;
        if (choices[i] == Choice::Prefill) ++prefill_replicas;
    }

    // If bidirectional fairness forced decode and somehow only prefill was picked while decode
    // exists, prioritize decode replicas.
    if (coupled_force_decode && decode_replicas == 0 && any_decode) {
        for (std::size_t i = 0; i < offers.size(); ++i) {
            if (offers[i].can_accept_decode && !offers[i].decode_candidates.empty()) {
                if (choices[i] == Choice::Prefill) --prefill_replicas;
                choices[i] = Choice::Decode;
                ++decode_replicas;
            }
        }
    }

    env.is_hybrid_step = (decode_replicas > 0 && prefill_replicas > 0);

    // Determine aligned CUDA Graph bucket for pure-Decode coupled steps.
    std::uint32_t aligned_bucket = 0;
    bool force_eager             = env.is_hybrid_step;
    if (!force_eager && decode_replicas > 0) {
        std::uint32_t max_rows = 0;
        for (std::size_t i = 0; i < offers.size(); ++i) {
            if (choices[i] == Choice::Decode) {
                const std::uint32_t rows = std::min<std::uint32_t>(
                    policy.max_batch_size,
                    static_cast<std::uint32_t>(offers[i].decode_candidates.size()));
                max_rows = std::max(max_rows, rows);
            }
        }
        aligned_bucket = StepScheduler::select_graph_bucket(max_rows, model_spec.graph_buckets);
        if (aligned_bucket == 0) force_eager = true;
    }

    // First pass: construct Decode and Prefill commands to discover collective verify_width.
    // Under Homogeneous:
    // - Pure Prefill (!any_decode) uses full max_prefill_tokens_per_step (never shrinks busy chunks).
    // - Mixed arrival (any_decode) caps aligned Prefill wave at itl_prefill_chunk_cap to guard ITL.
    // - MixedPacked smuggling into pure-Decode waves is disabled so Graph+Spec stay intact.
    std::uint32_t collective_verify_width = 1;
    std::vector<std::optional<model::StepCommand>> built(offers.size());
    std::uint32_t prefill_cap = policy.max_prefill_tokens_per_step;
    if (env.is_hybrid_step) {
        prefill_cap = policy.domain_hybrid_prefill_cap;
    } else if (any_decode && policy.itl_prefill_chunk_cap > 0U) {
        prefill_cap = std::min(prefill_cap, policy.itl_prefill_chunk_cap);
    }
    bool any_packed_prefill = false;
    for (std::size_t i = 0; i < offers.size(); ++i) {
        if (choices[i] == Choice::Decode) {
            const bool will_pack =
                adaptive && !offers[i].speculative_enabled &&
                policy.batch_shape == BatchShapePolicy::MixedPacked &&
                offers[i].can_accept_prefill && !offers[i].prefill_candidates.empty();
            built[i] = build_decode_command(step_id, flight_slot, offers[i], model_spec, policy,
                                            weight_epoch, aligned_bucket, force_eager || will_pack,
                                            adaptive);
            collective_verify_width = std::max(collective_verify_width, built[i]->verify_width);
            for (const auto& w : built[i]->work) {
                if (w.kind == model::SequenceWorkKind::Prefill) any_packed_prefill = true;
            }
        } else if (choices[i] == Choice::Prefill) {
            built[i] = build_prefill_command(step_id, flight_slot, offers[i], prefill_cap,
                                             model_spec, policy, weight_epoch);
        }
    }

    if (any_packed_prefill) {
        env.is_hybrid_step = true;
        force_eager        = true;
    }

    const bool domain_is_decode = (decode_replicas > 0 && prefill_replicas == 0 && !any_packed_prefill);

    // Unify speculative verify width across all active Decode replicas in a pure-Decode coupled wave.
    // Replicas whose sequences all have draft_budget == 0 (e.g., final output token) are promoted to
    // StepMode::SpeculativeVerify(verify_width = collective_verify_width) while keeping each sequence's
    // w.kind == Decode and w.draft_budget == 0 (h_ext=0, h_vcol=1 -> commits exactly 1 token).
    // This eliminates cross-replica MTP MoE collective mismatch deadlocks and preserves CUDA Graphs.
    if (domain_is_decode && collective_verify_width > 1U) {
        for (auto& cmd_opt : built) {
            if (!cmd_opt.has_value()) continue;
            if (cmd_opt->mode == model::StepMode::Decode ||
                cmd_opt->mode == model::StepMode::SpeculativeVerify) {
                cmd_opt->mode         = model::StepMode::SpeculativeVerify;
                cmd_opt->verify_width = collective_verify_width;
            }
        }
    }

    std::uint32_t max_prefill_tokens = 0;
    std::uint32_t domain_max_tokens  = 0;
    bool any_speculative_replica     = false;
    bool all_decode_same_width       = true;
    for (std::size_t i = 0; i < built.size(); ++i) {
        const auto& cmd_opt = built[i];
        if (!cmd_opt.has_value()) continue;
        std::uint32_t tokens = 0;
        if (cmd_opt->mode == model::StepMode::Prefill) {
            tokens             = prefill_token_count(*cmd_opt);
            max_prefill_tokens = std::max(max_prefill_tokens, tokens);
            if (adaptive) replica_required_decode_steps_[i] = compute_decode_credit(tokens, policy);
        } else {
            if (cmd_opt->mode == model::StepMode::SpeculativeVerify) any_speculative_replica = true;
            if (cmd_opt->verify_width != collective_verify_width) all_decode_same_width = false;
            const std::uint32_t eff_w =
                (cmd_opt->mode == model::StepMode::SpeculativeVerify) ? collective_verify_width : 1U;
            std::uint32_t seq_tokens = 0;
            for (const auto& w : cmd_opt->work) {
                seq_tokens += (w.kind == model::SequenceWorkKind::Prefill) ? w.token_count : eff_w;
            }
            const std::uint32_t rows = (cmd_opt->use_graph && !force_eager)
                                           ? (cmd_opt->graph_bucket_rows * eff_w)
                                           : seq_tokens;
            tokens = rows;
        }
        domain_max_tokens = std::max(domain_max_tokens, tokens);
    }

    const bool graph_geometry_safe =
        domain_is_decode && !force_eager && aligned_bucket > 0 && all_decode_same_width &&
        (!any_speculative_replica || domain_max_tokens == aligned_bucket * collective_verify_width);

    model::CollectiveGeometry geom;
    geom.domain_max_tokens = domain_max_tokens;
    geom.verify_width      = collective_verify_width;
    geom.vocab_slot_cols   = domain_max_tokens;

    // Second pass: emit ZeroSource with aligned verify_width, shared CollectiveGeometry, and
    // dedicated lightweight ZeroSource Graph flags whenever the pure-Decode wave is Graph-safe.
    for (std::size_t i = 0; i < offers.size(); ++i) {
        model::StepCommand cmd =
            built[i].has_value()
                ? std::move(*built[i])
                : build_zero_source_command(step_id, flight_slot, offers[i].replica_id,
                                            collective_verify_width, weight_epoch);
        cmd.is_decode_step = domain_is_decode;
        cmd.collective     = geom;
        if (!graph_geometry_safe) {
            cmd.use_graph         = false;
            cmd.graph_bucket_rows = 0;
        } else if (cmd.mode == model::StepMode::ZeroSource) {
            cmd.use_graph         = true;
            cmd.graph_bucket_rows = aligned_bucket;
        }
        env.replica_commands.push_back(std::move(cmd));
    }

    // Update fairness counters per replica so unrelated prefill on replica B never resets A!
    std::uint32_t max_rep_wait = 0;
    for (std::size_t i = 0; i < offers.size(); ++i) {
        const auto& o = offers[i];
        const bool wanted_p =
            o.has_waiting_prefill || (o.can_accept_prefill && !o.prefill_candidates.empty());
        const bool packed = any_packed_prefill && choices[i] == Choice::Decode &&
                            std::ranges::any_of(env.replica_commands[i].work, [](const auto& w) {
                                return w.kind == model::SequenceWorkKind::Prefill;
                            });
        if (choices[i] == Choice::Prefill) {
            replica_prefill_wait_steps_[i] = 0;
        } else if (packed || !wanted_p) {
            replica_prefill_wait_steps_[i] = 0;
            if (adaptive) replica_required_decode_steps_[i] = 0;
        } else {
            ++replica_prefill_wait_steps_[i];
            max_rep_wait = std::max(max_rep_wait, replica_prefill_wait_steps_[i]);
        }
    }
    if (prefill_replicas > 0) {
        required_decode_steps_ = compute_decode_credit(max_prefill_tokens, policy);
    } else if (max_rep_wait == 0) {
        // Frozen offers can still have waiting Prefill during Decode overlap.
        required_decode_steps_ = 0;
    }
    if (prefill_replicas > 0 && decode_replicas == 0) {
        ++consecutive_prefill_steps_;
    } else {
        consecutive_prefill_steps_ = 0;
    }
    prefill_wait_steps_ = max_rep_wait;

    return env;
}

} // namespace ninfer::engine
