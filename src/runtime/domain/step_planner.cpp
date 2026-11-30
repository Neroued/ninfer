#include "runtime/domain/step_planner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::runtime::domain {
namespace {

std::optional<std::uint32_t> smallest_covering_bucket(std::span<const std::uint32_t> buckets,
                                                      std::uint32_t rows) {
    if (!rows || buckets.empty()) return std::nullopt;
    std::optional<std::uint32_t> best;
    for (const auto b : buckets) {
        if (b >= rows && (!best || b < *best)) best = b;
    }
    return best;
}

std::optional<std::uint32_t>
common_covering_bucket(std::span<const ReplicaStepOffer> offers,
                       std::span<const std::size_t> decode_indices, std::uint32_t max_rows) {
    if (decode_indices.empty() || !max_rows) return std::nullopt;
    std::vector<std::uint32_t> intersection = offers[decode_indices.front()].decode->graph_buckets;
    std::sort(intersection.begin(), intersection.end());
    intersection.erase(std::unique(intersection.begin(), intersection.end()), intersection.end());

    for (std::size_t k = 1; k < decode_indices.size(); ++k) {
        auto next = offers[decode_indices[k]].decode->graph_buckets;
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        std::vector<std::uint32_t> common;
        std::set_intersection(intersection.begin(), intersection.end(), next.begin(), next.end(),
                              std::back_inserter(common));
        intersection = std::move(common);
        if (intersection.empty()) return std::nullopt;
    }
    return smallest_covering_bucket(intersection, max_rows);
}

std::uint32_t align_budget(std::uint32_t budget, std::uint32_t max_tokens,
                           std::uint32_t alignment) {
    const auto capped = std::min(budget, max_tokens);
    if (!alignment || capped == max_tokens) return capped;
    const auto aligned = (capped / alignment) * alignment;
    return aligned ? aligned : capped;
}

} // namespace

DomainStepPlanner::DomainStepPlanner(DomainPlannerConfig config) : config_(config) {
    if (!config_.replica_count)
        throw std::invalid_argument("DomainStepPlanner requires replica_count >= 1");
    if (!config_.pp_size)
        throw std::invalid_argument("DomainStepPlanner requires pp_size >= 1");
    if (config_.replica_count > 1 && !config_.coupled_ep)
        throw std::invalid_argument("Multi-replica DomainStepPlanner requires coupled_ep=true");
}

std::vector<MicroBatchSlice>
DomainStepPlanner::split_decode_micro_batches(const DecodeOffer& offer,
                                              std::uint32_t target_flights) {
    const std::uint32_t rows = offer.runnable_rows;
    if (!rows || !target_flights) return {};

    // Build explicit sequence list (synthesizing ordinal IDs if caller omitted explicit IDs).
    std::vector<std::uint64_t> seqs = offer.sequence_ids;
    if (seqs.size() < rows) {
        seqs.reserve(rows);
        for (std::uint32_t i = static_cast<std::uint32_t>(seqs.size()); i < rows; ++i)
            seqs.push_back(i);
    }

    const std::uint32_t flights = std::min(target_flights, rows);
    std::vector<MicroBatchSlice> slices;
    slices.reserve(flights);
    const std::uint32_t base  = rows / flights;
    const std::uint32_t extra = rows % flights;
    std::size_t cursor        = 0;
    for (std::uint32_t m = 0; m < flights; ++m) {
        const std::uint32_t take = base + (m < extra ? 1U : 0U);
        MicroBatchSlice slice;
        slice.micro_batch_index = m;
        slice.sequence_ids.assign(seqs.begin() + static_cast<std::ptrdiff_t>(cursor),
                                  seqs.begin() + static_cast<std::ptrdiff_t>(cursor + take));
        slice.token_budget = take * (offer.max_draft_tokens + 1);
        slices.push_back(std::move(slice));
        cursor += take;
    }
    return slices;
}

std::vector<MicroBatchSlice>
DomainStepPlanner::split_prefill_micro_batches(const PrefillOffer& offer,
                                               std::uint32_t target_flights,
                                               std::uint32_t token_budget_cap) {
    if (!offer.runnable_sequences || !target_flights) return {};
    const std::uint32_t alignment = std::max(1U, offer.chunk_alignment);
    const std::uint32_t total_cap =
        token_budget_cap ? std::min(token_budget_cap, offer.max_chunk_tokens)
                         : offer.max_chunk_tokens;

    std::vector<std::uint64_t> seqs = offer.sequence_ids;
    if (seqs.size() < offer.runnable_sequences) {
        seqs.reserve(offer.runnable_sequences);
        for (std::uint32_t i = static_cast<std::uint32_t>(seqs.size());
             i < offer.runnable_sequences; ++i)
            seqs.push_back(i);
    }

    // Case 1: Multiple runnable Prefill sequences -> assign sequence-disjoint micro-batches.
    if (offer.runnable_sequences > 1 && target_flights > 1) {
        const std::uint32_t flights = std::min(target_flights, offer.runnable_sequences);
        std::vector<MicroBatchSlice> slices;
        slices.reserve(flights);
        const std::uint32_t base  = offer.runnable_sequences / flights;
        const std::uint32_t extra = offer.runnable_sequences % flights;
        std::size_t cursor        = 0;
        for (std::uint32_t m = 0; m < flights; ++m) {
            const std::uint32_t take = base + (m < extra ? 1U : 0U);
            MicroBatchSlice slice;
            slice.micro_batch_index = m;
            std::uint32_t rem_sum   = 0;
            for (std::uint32_t i = 0; i < take; ++i) {
                const auto idx = cursor + i;
                slice.sequence_ids.push_back(seqs[idx]);
                if (idx < offer.sequence_remaining_tokens.size())
                    rem_sum += offer.sequence_remaining_tokens[idx];
                else
                    rem_sum += offer.total_remaining_tokens / offer.runnable_sequences;
            }
            slice.token_budget = align_budget(total_cap, std::max(1U, rem_sum), alignment);
            slices.push_back(std::move(slice));
            cursor += take;
        }
        return slices;
    }

    // Case 2: Single long Prefill sequence with PP > 1 -> split into aligned sequential
    // micro-chunks emitted back-to-back in submit_seq order so all PP stages stay busy.
    if (target_flights > 1 && offer.total_remaining_tokens > alignment) {
        const std::uint32_t raw_chunk =
            std::max(alignment, (offer.total_remaining_tokens + target_flights - 1) / target_flights);
        const std::uint32_t micro_chunk =
            std::min(total_cap, ((raw_chunk + alignment - 1) / alignment) * alignment);
        std::uint32_t remaining = offer.total_remaining_tokens;
        std::vector<MicroBatchSlice> slices;
        for (std::uint32_t m = 0; m < target_flights && remaining > 0; ++m) {
            const std::uint32_t take = std::min(remaining, micro_chunk);
            slices.push_back({m, {seqs.front()}, take});
            remaining -= take;
        }
        if (!slices.empty()) return slices;
    }

    // Default single micro-batch.
    const std::uint32_t budget =
        align_budget(total_cap, std::max(1U, offer.total_remaining_tokens), alignment);
    return {{0, std::move(seqs), budget}};
}

std::optional<DomainStepPlan>
DomainStepPlanner::plan_decoupled(const ReplicaStepOffer& offer) {
    if (!offer.stream_order_ready || !offer.free_compute_slots ||
        offer.has_context_op_blocking_compute || !offer.has_any_work())
        return std::nullopt;

    const std::uint32_t target_flights =
        config_.pp_size > 1 ? std::min(offer.free_compute_slots, config_.pp_size) : 1U;

    DomainStepPlan plan;
    plan.step_id = next_step_id_++;
    ReplicaStepDecision d;
    d.replica_id = offer.replica_id;

    // Priority matches native single-replica scheduler: Control > Decode > Prefill/Replay
    // (with bounded Prefill wait when both Decode and Prefill are runnable).
    const bool force_prefill =
        offer.prefill.has_value() && offer.decode.has_value() &&
        consecutive_decode_steps_ >= config_.max_prefill_wait_steps;

    if (offer.control) {
        d.mode          = StepMode::Control;
        d.micro_batches = {{0, offer.control->sequence_ids, offer.control->runnable_rows}};
    } else if (offer.decode && !force_prefill) {
        d.mode         = StepMode::Decode;
        d.draft_tokens = offer.decode->max_draft_tokens;
        d.micro_batches = split_decode_micro_batches(*offer.decode, target_flights);
        const std::uint32_t max_mb_rows =
            d.micro_batches.empty()
                ? offer.decode->runnable_rows
                : static_cast<std::uint32_t>(d.micro_batches.front().sequence_ids.size());
        if (const auto bucket =
                smallest_covering_bucket(offer.decode->graph_buckets, max_mb_rows)) {
            d.use_cuda_graph    = true;
            d.graph_bucket_rows = *bucket;
            d.lookahead_eligible = config_.enable_decode_lookahead && config_.pp_size == 1 &&
                                   !offer.decode->variable_speculative_acceptance;
        }
    } else if (offer.prefill) {
        d.mode                 = StepMode::Prefill;
        d.prefill_token_budget = offer.prefill->max_chunk_tokens;
        d.micro_batches =
            split_prefill_micro_batches(*offer.prefill, target_flights, offer.prefill->max_chunk_tokens);
    } else if (offer.replay) {
        d.mode          = StepMode::Replay;
        d.micro_batches = {{0, offer.replay->sequence_ids, offer.replay->runnable_rows}};
    } else {
        return std::nullopt;
    }

    plan.decisions.push_back(std::move(d));
    const std::array<ReplicaStepOffer, 1> single{offer};
    update_fairness_and_stats(plan, single);
    return plan;
}

std::optional<DomainStepPlan>
DomainStepPlanner::plan_coupled(std::span<const ReplicaStepOffer> offers) {
    // Non-lockstep gate: require only stream-order readiness and >= 1 free compute slot on each
    // replica in the coupled EP domain (NOT global Host CommitOutput / DeviceRetired lockstep).
    bool any_work                  = false;
    std::uint32_t min_free_slots   = std::numeric_limits<std::uint32_t>::max();
    for (const auto& o : offers) {
        if (!o.stream_order_ready || !o.free_compute_slots || o.has_context_op_blocking_compute)
            return std::nullopt;
        min_free_slots = std::min(min_free_slots, o.free_compute_slots);
        any_work |= o.has_any_work();
    }
    if (!any_work) return std::nullopt;

    const std::uint32_t target_flights =
        config_.pp_size > 1 ? std::min(min_free_slots, config_.pp_size) : 1U;

    std::vector<std::size_t> control_idx, decode_idx, prefill_idx, replay_idx;
    bool any_exclusive_prefill  = false;
    bool all_prefill_moe_compat = true;
    bool all_decode_eager       = true;

    for (std::size_t i = 0; i < offers.size(); ++i) {
        const auto& o = offers[i];
        if (o.control) control_idx.push_back(i);
        if (o.decode) {
            decode_idx.push_back(i);
            all_decode_eager &= o.decode->supports_eager;
        }
        if (o.prefill) {
            prefill_idx.push_back(i);
            any_exclusive_prefill |= o.prefill->exclusive_phase;
            all_prefill_moe_compat &= (o.prefill->moe_compatible && !o.prefill->exclusive_phase);
        }
        if (o.replay) replay_idx.push_back(i);
    }

    DomainStepPlan plan;
    plan.step_id = next_step_id_++;
    plan.decisions.resize(offers.size());
    for (std::size_t i = 0; i < offers.size(); ++i) {
        plan.decisions[i].replica_id  = offers[i].replica_id;
        plan.decisions[i].mode        = StepMode::ZeroSource;
        plan.decisions[i].auto_retire = true;
        plan.decisions[i].coupled_ep  = true;
    }

    const bool coupled_mtp = config_.coupled_mtp_ep || config_.coupled_vocab;
    const auto finishing_prefill_rows = [](const PrefillOffer& pf,
                                           std::uint32_t budget) -> std::uint32_t {
        if (!pf.sequence_remaining_tokens.empty()) {
            std::uint32_t count = 0;
            for (const auto rem : pf.sequence_remaining_tokens)
                if (rem <= budget) ++count;
            return count;
        }
        return pf.total_remaining_tokens <= budget ? pf.runnable_sequences : 0U;
    };

    const auto emit_pure_decode = [&]() {
        std::uint32_t max_rows  = 0;
        std::uint32_t min_rows  = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t min_draft             = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t max_draft             = 0;
        std::uint32_t max_graph_verify_w    = 0;
        bool any_full_logits                = false;
        bool any_wants_top1                 = false;
        for (const auto idx : decode_idx) {
            const auto& dec = *offers[idx].decode;
            const auto mb   = split_decode_micro_batches(dec, target_flights);
            const std::uint32_t eff_rows =
                mb.empty() ? dec.runnable_rows
                           : static_cast<std::uint32_t>(mb.front().sequence_ids.size());
            max_rows           = std::max(max_rows, eff_rows);
            min_rows           = std::min(min_rows, eff_rows);
            min_draft          = std::min(min_draft, dec.max_draft_tokens);
            max_draft          = std::max(max_draft, dec.max_draft_tokens);
            max_graph_verify_w = std::max(max_graph_verify_w, dec.graph_verify_width);
            any_full_logits |= dec.needs_full_logits;
            any_wants_top1 |= dec.wants_top1_probabilities;
        }
        const double skew =
            min_rows ? static_cast<double>(max_rows) / static_cast<double>(min_rows) : 1.0;
        const auto common_bucket = common_covering_bucket(offers, decode_idx, max_rows);
        const bool skew_disabled = (config_.graph_pad_skew_threshold <= 0.0) ||
                                   !std::isfinite(config_.graph_pad_skew_threshold);
        const bool force_eager_for_vocab = config_.coupled_vocab && any_full_logits;
        const bool use_graph =
            !force_eager_for_vocab && common_bucket.has_value() &&
            (skew_disabled || skew <= config_.graph_pad_skew_threshold || !all_decode_eager);
        const bool align_ordinary_for_top1 =
            config_.coupled_vocab && any_wants_top1 && min_draft == 0U;
        const std::uint32_t eff_draft =
            (use_graph || align_ordinary_for_top1) ? min_draft : max_draft;
        const std::uint32_t target_width =
            (use_graph && eff_draft > 0)
                ? std::max(eff_draft + 1U, max_graph_verify_w)
                : (eff_draft + 1U);
        const std::uint32_t dom_max = (use_graph ? *common_bucket : max_rows) * target_width;
        const std::uint32_t eff_mtp_rounds = coupled_mtp ? eff_draft : 0U;
        const std::uint32_t eff_mtp_max =
            eff_mtp_rounds ? (use_graph ? *common_bucket : max_rows) : 0U;
        const std::uint32_t eff_vocab_cols = config_.coupled_vocab ? dom_max : 0U;
        const std::uint8_t eff_vocab_mode  = !config_.coupled_vocab
                                                 ? 0U
                                                 : (any_full_logits
                                                        ? 3U
                                                        : ((eff_draft == 0 && any_wants_top1) ? 2U : 1U));
        bool any_var_spec = false;
        for (const auto idx : decode_idx)
            any_var_spec |= offers[idx].decode->variable_speculative_acceptance;
        const bool step_lookahead_eligible = config_.enable_decode_lookahead && use_graph &&
                                             config_.pp_size == 1 && !any_var_spec;

        for (auto& d : plan.decisions) {
            d.domain_max_tokens  = dom_max;
            d.mtp_rounds         = eff_mtp_rounds;
            d.mtp_max_tokens     = eff_mtp_max;
            d.vocab_slot_cols    = eff_vocab_cols;
            d.vocab_mode         = eff_vocab_mode;
            d.lookahead_eligible = step_lookahead_eligible;
        }
        for (const auto idx : decode_idx) {
            auto& d         = plan.decisions[idx];
            const auto& dec = *offers[idx].decode;
            d.mode          = StepMode::Decode;
            d.auto_retire   = false;
            d.use_cuda_graph = use_graph;
            d.graph_bucket_rows = use_graph ? *common_bucket : 0;
            // Under Graph (or when aligning an ordinary top1-probability step), align draft cap
            // across participating replicas; under Eager, each replica keeps its own MTP depth!
            d.draft_tokens =
                (use_graph || align_ordinary_for_top1) ? min_draft : dec.max_draft_tokens;
            d.micro_batches = split_decode_micro_batches(dec, target_flights);
        }
    };

    const auto emit_pure_prefill = [&](std::uint32_t budget_cap) {
        std::uint32_t dom_max       = 0;
        std::uint32_t max_vocab_col = 0;
        bool any_full_logits        = false;
        for (const auto idx : prefill_idx) {
            auto& d         = plan.decisions[idx];
            const auto& pf  = *offers[idx].prefill;
            const auto cap  = budget_cap ? std::min(budget_cap, pf.max_chunk_tokens)
                                         : pf.max_chunk_tokens;
            d.mode                 = StepMode::Prefill;
            d.auto_retire          = false;
            d.prefill_token_budget = align_budget(cap, std::max(1U, pf.total_remaining_tokens),
                                                  std::max(1U, pf.chunk_alignment));
            d.micro_batches        = split_prefill_micro_batches(pf, target_flights, cap);
            dom_max                = std::max(dom_max, d.prefill_token_budget);
            if (config_.coupled_vocab) {
                const auto fin = finishing_prefill_rows(pf, d.prefill_token_budget);
                max_vocab_col  = std::max(max_vocab_col, fin);
                if (fin > 0) any_full_logits |= pf.needs_full_logits;
            }
        }
        const std::uint8_t eff_vocab_mode =
            (!config_.coupled_vocab || !max_vocab_col) ? 0U : (any_full_logits ? 3U : 1U);
        for (auto& d : plan.decisions) {
            d.domain_max_tokens = dom_max;
            d.vocab_slot_cols   = config_.coupled_vocab ? max_vocab_col : 0U;
            d.vocab_mode        = eff_vocab_mode;
        }
    };

    const auto emit_cross_replica_hybrid = [&]() {
        plan.is_hybrid_step          = true;
        std::uint32_t dom_max        = 0;
        std::uint32_t max_mtp_rounds = 0;
        std::uint32_t max_mtp_rows   = 0;
        std::uint32_t max_vocab_cols = 0;
        bool any_full_logits         = false;
        bool any_spec_decode         = false;
        bool any_ordinary_top1       = false;
        bool any_replay              = false;
        // Each replica STILL executes strictly one native mode locally (zero intra-replica
        // Prefill+Decode merging). Replicas offering ONLY Prefill (or preferring Prefill when
        // Decode isn't offered) run bounded native Prefill; replicas offering Decode run native
        // Eager Decode; truly idle replicas run lightweight ZeroSource(auto_retire=true).
        for (std::size_t i = 0; i < offers.size(); ++i) {
            const auto& o = offers[i];
            auto& d       = plan.decisions[i];
            if (o.decode && (!o.prefill || consecutive_decode_steps_ < config_.max_prefill_wait_steps)) {
                d.mode           = StepMode::Decode;
                d.auto_retire    = false;
                d.use_cuda_graph = false; // Eager to meet variable-length MoE with Prefill peers
                d.draft_tokens   = o.decode->max_draft_tokens;
                d.micro_batches  = split_decode_micro_batches(*o.decode, target_flights);
                const auto dec_cols = o.decode->runnable_rows * (d.draft_tokens + 1U);
                dom_max             = std::max(dom_max, dec_cols);
                if (d.draft_tokens > 0) {
                    any_spec_decode = true;
                } else if (o.decode->wants_top1_probabilities) {
                    any_ordinary_top1 = true;
                }
                if (coupled_mtp && d.draft_tokens > 0) {
                    max_mtp_rounds = std::max(max_mtp_rounds, d.draft_tokens);
                    max_mtp_rows   = std::max(max_mtp_rows, o.decode->runnable_rows);
                }
                if (config_.coupled_vocab) {
                    max_vocab_cols = std::max(max_vocab_cols, dec_cols);
                    any_full_logits |= o.decode->needs_full_logits;
                }
            } else if (o.prefill) {
                const auto cap = std::min(config_.cross_replica_prefill_budget,
                                          o.prefill->max_chunk_tokens);
                d.mode                 = StepMode::Prefill;
                d.auto_retire          = false;
                d.prefill_token_budget = align_budget(cap,
                                                      std::max(1U, o.prefill->total_remaining_tokens),
                                                      std::max(1U, o.prefill->chunk_alignment));
                d.micro_batches = split_prefill_micro_batches(*o.prefill, target_flights, cap);
                dom_max         = std::max(dom_max, d.prefill_token_budget);
                if (config_.coupled_vocab) {
                    const auto fin = finishing_prefill_rows(*o.prefill, d.prefill_token_budget);
                    max_vocab_cols = std::max(max_vocab_cols, fin);
                    if (fin > 0) any_full_logits |= o.prefill->needs_full_logits;
                }
            } else if (o.replay && o.replay->moe_compatible && !coupled_mtp) {
                d.mode          = StepMode::Replay;
                d.auto_retire   = false;
                d.micro_batches = {{0, o.replay->sequence_ids, o.replay->runnable_rows}};
                any_replay      = true;
            }
        }
        const std::uint8_t eff_vocab_mode =
            (!config_.coupled_vocab || !max_vocab_cols)
                ? 0U
                : (any_full_logits ? 3U : ((!any_spec_decode && any_ordinary_top1) ? 2U : 1U));
        for (auto& d : plan.decisions) {
            d.domain_max_tokens = any_replay ? 0U : dom_max;
            d.mtp_rounds        = max_mtp_rounds;
            d.mtp_max_tokens    = max_mtp_rows;
            d.vocab_slot_cols   = config_.coupled_vocab ? max_vocab_cols : 0U;
            d.vocab_mode        = eff_vocab_mode;
        }
    };

    // === Arbitration Order ===
    const bool has_decode  = !decode_idx.empty();
    const bool has_prefill = !prefill_idx.empty();
    // Force a pure-Decode round only after exclusive (non-Decode) Prefill steps; cross-replica
    // hybrid steps already advance all Decode replicas alongside bounded Prefill without starving
    // either side or kicking Prefill-only replicas into ZeroSource!
    const bool must_decode_for_fairness =
        has_decode && consecutive_exclusive_prefills_ >= config_.max_consecutive_prefill_steps;
    const bool must_prefill_for_fairness =
        has_prefill && consecutive_decode_steps_ >= config_.max_prefill_wait_steps;

    if (!control_idx.empty() && !must_decode_for_fairness) {
        const std::uint32_t target_rounds =
            std::max<std::uint32_t>(1U, offers[control_idx.front()].control->traversals);
        for (auto& d : plan.decisions) d.control_rounds = target_rounds;
        for (const auto idx : control_idx) {
            const std::uint32_t my_rounds =
                std::max<std::uint32_t>(1U, offers[idx].control->traversals);
            if (my_rounds != target_rounds) continue;
            auto& d         = plan.decisions[idx];
            d.mode          = StepMode::Control;
            d.auto_retire   = false;
            d.micro_batches = {{0, offers[idx].control->sequence_ids,
                                offers[idx].control->runnable_rows}};
        }
    } else if (has_decode && !has_prefill) {
        emit_pure_decode();
    } else if (has_prefill && !has_decode) {
        emit_pure_prefill(0);
    } else if (has_decode && has_prefill) {
        if (must_decode_for_fairness) {
            // Bidirectional fairness: guarantee pure Decode round so Decode never starves!
            emit_pure_decode();
        } else if (config_.allow_cross_replica_hybrid_moe && all_prefill_moe_compat &&
                   all_decode_eager) {
            // Determine whether any replica ONLY has Prefill (or Prefill fairness triggered):
            // if so, run a bounded cross-replica hybrid step so BOTH Prefill and Decode replicas
            // make progress simultaneously with 0% ping-pong waste!
            bool any_prefill_only = false;
            for (const auto idx : prefill_idx)
                if (!offers[idx].decode) any_prefill_only = true;
            if (any_prefill_only || must_prefill_for_fairness) {
                emit_cross_replica_hybrid();
            } else {
                emit_pure_decode();
            }
        } else {
            // Non-MoE-compatible / exclusive phase (e.g., Vision): bounded alternating fairness.
            if (must_prefill_for_fairness || (any_exclusive_prefill && consecutive_decode_steps_ > 0)) {
                emit_pure_prefill(config_.cross_replica_prefill_budget);
            } else {
                emit_pure_decode();
            }
        }
    } else if (!replay_idx.empty()) {
        for (const auto idx : replay_idx) {
            auto& d         = plan.decisions[idx];
            d.mode          = StepMode::Replay;
            d.auto_retire   = false;
            d.micro_batches = {{0, offers[idx].replay->sequence_ids,
                                offers[idx].replay->runnable_rows}};
        }
    } else {
        return std::nullopt;
    }

    update_fairness_and_stats(plan, offers);
    return plan;
}

void DomainStepPlanner::update_fairness_and_stats(const DomainStepPlan& plan,
                                                  std::span<const ReplicaStepOffer> offers) {
    ++stats_.total_steps;
    bool any_decode_ran  = false;
    bool any_prefill_ran = false;
    bool any_control_ran = false;
    bool any_graph       = false;
    bool any_decode_off  = false;
    bool any_prefill_off = false;

    for (std::size_t i = 0; i < offers.size(); ++i) {
        const auto& o = offers[i];
        const auto& d = plan.decisions[i];
        if (o.decode) any_decode_off = true;
        if (o.prefill) any_prefill_off = true;
        if (o.has_any_work()) {
            ++stats_.total_active_replica_slots;
            if (d.mode == StepMode::ZeroSource || d.mode == StepMode::Idle)
                ++stats_.forced_zero_source_with_work;
        }
        if (d.mode == StepMode::Decode) {
            any_decode_ran = true;
            any_graph |= d.use_cuda_graph;
        } else if (d.mode == StepMode::Prefill) {
            any_prefill_ran = true;
        } else if (d.mode == StepMode::Control) {
            any_control_ran = true;
        }
    }

    if (any_control_ran) {
        ++stats_.control_steps;
    } else if (any_decode_ran && any_prefill_ran) {
        ++stats_.hybrid_steps;
        ++stats_.eager_decode_steps;
    } else if (any_decode_ran) {
        ++stats_.pure_decode_steps;
        if (any_graph)
            ++stats_.graph_decode_steps;
        else
            ++stats_.eager_decode_steps;
    } else if (any_prefill_ran) {
        ++stats_.pure_prefill_steps;
    }

    if (any_prefill_ran && !any_decode_ran) {
        ++consecutive_exclusive_prefills_;
        consecutive_decode_steps_ = 0;
        current_prefill_wait_     = 0;
    } else if (any_prefill_ran && any_decode_ran) {
        // Hybrid step advanced BOTH Prefill and Decode simultaneously.
        consecutive_exclusive_prefills_ = 0;
        consecutive_decode_steps_       = 0;
        current_prefill_wait_           = 0;
    } else if (any_decode_ran) {
        ++consecutive_decode_steps_;
        consecutive_exclusive_prefills_ = 0;
        if (any_prefill_off) {
            ++current_prefill_wait_;
            stats_.max_consecutive_prefill_wait =
                std::max(stats_.max_consecutive_prefill_wait, current_prefill_wait_);
        } else {
            current_prefill_wait_ = 0;
        }
    }

    if (any_decode_off && !any_decode_ran) {
        ++current_decode_starvation_;
        stats_.max_consecutive_decode_starvation =
            std::max(stats_.max_consecutive_decode_starvation, current_decode_starvation_);
    } else {
        current_decode_starvation_ = 0;
    }
}

std::optional<DomainStepPlan>
DomainStepPlanner::plan_step(std::span<const ReplicaStepOffer> offers) {
    if (offers.size() != config_.replica_count)
        throw std::invalid_argument("DomainStepPlanner offers size differs from replica_count");
    if (!config_.coupled_ep && config_.replica_count == 1) return plan_decoupled(offers.front());
    return plan_coupled(offers);
}

} // namespace ninfer::runtime::domain
