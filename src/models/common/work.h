#pragma once

#include "models/common/batch.h"
#include "models/common/context/contract.h"
#include "models/common/context/directory/history.h"
#include "models/common/context/directory/state.h"
#include "models/common/parallel.h"
#include "models/common/speculative/round_plan.h"
#include "models/common/token_input.h"
#include "ninfer/types.h"
#include "runtime/contract/resources.h"
#include "runtime/executor/contract.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace ninfer::models {

using StateBindings  = std::map<std::uint32_t, context::StateSelectors>;
using ContextActions = std::map<std::uint32_t, context::ContextActions>;

inline const context::ContextActions& local_actions(const ContextActions& actions,
                                                    std::uint32_t rank) {
    static const context::ContextActions empty;
    const auto found = actions.find(rank);
    return found == actions.end() ? empty : found->second;
}

// Physical rows are owner-contiguous; all public results and decisions retain logical order.
struct BatchPlan {
    PhysicalBatchShape shape;
    std::vector<std::uint32_t> members;
    std::vector<IndexRange> owners;
    bool operator==(const BatchPlan&) const = default;
};

enum class ForwardKind : std::uint8_t { Prefill, Replay, Ordinary, Control };
enum class SampleKind : std::uint8_t { None, FirstToken, NextToken };

struct RowResult {
    std::uint32_t processed       = 0;
    std::uint32_t drafts          = 0;
    std::uint32_t accepted_drafts = 0;
    std::vector<TokenId> tokens;
    std::uint32_t dead_positions = 0;
    std::vector<float> draft_confidences;
    std::optional<float> target_top1_probability;
};

struct ComputeResult {
    std::vector<RowResult> rows;
};

struct ContextResult {
    std::vector<runtime::ContextTransferObservation> transfers;
};

struct ScoreResult {
    std::uint32_t processed = 0;
    std::vector<float> logprobs;
};

using Result = std::variant<ComputeResult, ContextResult, ScoreResult>;

struct CommitRow {
    runtime::ExecutionMember member;
    StateBindings states;
    std::uint32_t accepted = 0;
    bool terminal          = false;
    bool cancelled         = false;
    bool failed            = false;
};

struct Commit {
    std::vector<CommitRow> rows;
    ContextActions actions;
};

namespace work_detail {

inline void require(bool value, const char* prefix, const char* message) {
    if (!value) throw std::invalid_argument(std::string(prefix) + message);
}

inline bool same_member(const runtime::ExecutionMember& a, const runtime::ExecutionMember& b) {
    return a.sequence == b.sequence && a.residency == b.residency;
}

inline void validate_member(const runtime::ExecutionMember& m, std::uint32_t lanes,
                            const char* prefix) {
    require(m.sequence.value && m.sequence.generation && m.residency.generation &&
                m.residency.lane.value < lanes,
            prefix, "invalid execution member");
}

inline void validate_tokens(std::span<const TokenId> values, std::uint32_t vocabulary,
                            const char* prefix) {
    for (const auto token : values)
        require(token >= 0 && std::uint32_t(token) < vocabulary, prefix,
                "token outside vocabulary");
}

template <class Row>
[[nodiscard]] BatchPlan plan_owner_batch(std::span<const Row> rows, const BatchExecutionPlan& plan,
                                         bool decode, std::uint32_t bucket_rows,
                                         const char* prefix) {
    require(!rows.empty() && rows.size() <= plan.resident_capacity(), prefix,
            "invalid batch membership");
    BatchPlan result;
    result.owners.resize(plan.attention_owners());
    for (const auto& row : rows) {
        require(row.attention_rank < result.owners.size(), prefix,
                "attention owner outside rank group");
        ++result.owners[row.attention_rank].size;
    }
    std::uint32_t begin = 0, maximum = 0;
    for (auto& owner : result.owners) {
        owner.begin = begin;
        begin += owner.size;
        maximum = std::max(maximum, owner.size);
    }
    const auto effective_rows =
        decode && bucket_rows ? std::max<std::uint32_t>(rows.size(), bucket_rows)
                              : static_cast<std::uint32_t>(rows.size());
    const auto effective_owner =
        std::max(maximum, (effective_rows + plan.attention_owners() - 1U) / plan.attention_owners());
    result.shape =
        decode ? plan.decode(effective_rows, effective_owner) : plan.exact(rows.size(), maximum);
    result.members.resize(rows.size());
    std::vector<std::uint32_t> offsets(result.owners.size());
    for (std::uint32_t row = 0; row < rows.size(); ++row) {
        const auto owner                                              = rows[row].attention_rank;
        result.members[result.owners[owner].begin + offsets[owner]++] = row;
    }
    return result;
}

template <class ContextOp>
void validate_context_work(const ContextOp& c, runtime::FrameKind kind,
                           std::uint32_t max_concurrency, std::uint32_t public_tokens,
                           std::uint32_t max_context, EnginePurpose purpose, const char* prefix) {
    require(kind == runtime::FrameKind::Context && c.bindings.size() <= 1 &&
                c.releases.size() <= max_concurrency,
            prefix, "invalid context frame");
    std::vector<std::uint32_t> bound, released;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> sequences;
    bound.reserve(c.bindings.size());
    released.reserve(c.releases.size());
    sequences.reserve(c.bindings.size());
    for (const auto& r : c.releases) {
        require(r.lane.value < max_concurrency && r.generation, prefix,
                "invalid residency release");
        released.push_back(r.lane.value);
    }
    for (const auto& b : c.bindings) {
        validate_member(b.member, max_concurrency, prefix);
        bound.push_back(b.member.residency.lane.value);
        sequences.emplace_back(b.member.sequence.value, b.member.sequence.generation);
        b.counts.validate(public_tokens, max_context);
        require(purpose == EnginePurpose::Generation || b.counts.empty(), prefix,
                "scoring residency has generation counts");
    }
    const auto distinct = [](auto& values) {
        std::sort(values.begin(), values.end());
        return std::adjacent_find(values.begin(), values.end()) == values.end();
    };
    require(distinct(bound) && distinct(released) && distinct(sequences), prefix,
            "duplicate context residency");
}

template <class Row>
void validate_state_overlaps(std::span<const Row> rows, bool allow_empty_prefill,
                             const char* prefix) {
    std::unordered_map<std::uint32_t, std::unordered_set<std::int64_t>> reads, writes;
    for (const auto& r : rows) {
        const bool updates = !allow_empty_prefill || !r.ids.empty();
        for (const auto& [rank, offsets] : r.states) {
            auto& rank_reads  = reads[rank];
            auto& rank_writes = writes[rank];
            require(!rank_writes.contains(offsets.source) &&
                        (!updates || (!rank_writes.contains(offsets.destination) &&
                                      !rank_reads.contains(offsets.destination))),
                    prefix, "overlapping State writes");
            rank_reads.insert(offsets.source);
            if (updates) rank_writes.insert(offsets.destination);
        }
    }
}

template <class Row>
void validate_decision_contract(std::span<const Row> rows, bool is_prefill,
                                std::span<const std::uint32_t> draft_extents,
                                const runtime::DecisionRequest& request,
                                const runtime::DecisionInput& input, std::uint32_t public_tokens,
                                const char* prefix) {
    const bool speculative = !draft_extents.empty();
    const auto needs_mask  = [&](std::size_t i) {
        return rows[i].constrained && (!is_prefill || rows[i].sample);
    };
    require(request.vocabulary == public_tokens && request.stage == input.stage, prefix,
            "decision identity");
    std::vector<std::uint8_t> requested(rows.size()), seen(rows.size());
    for (const auto& r : request.rows) {
        require(r.member < rows.size() && needs_mask(r.member) && !requested[r.member] &&
                    r.drafts.size() == (speculative ? draft_extents[r.member] : 0U),
                prefix, "decision member");
        validate_tokens(r.drafts, public_tokens, prefix);
        requested[r.member] = true;
    }
    const auto mask_words = (std::size_t(public_tokens) + 31) / 32;
    for (const auto& r : input.rows) {
        const auto positions =
            speculative && r.member < rows.size() ? draft_extents[r.member] + 1 : 1U;
        require(r.member < rows.size() && requested[r.member] && !seen[r.member] &&
                    r.positions == positions && r.words.size() == positions * mask_words &&
                    (std::uint64_t(r.dead_positions) >> positions) == 0,
                prefix, "decision mask extent");
        seen[r.member] = true;
    }
    for (std::size_t i = 0; i < rows.size(); ++i)
        require(needs_mask(i) == requested[i] && requested[i] == seen[i], prefix,
                "missing decision member");
}

struct CommitValidationOptions {
    bool is_prefill                   = false;
    bool is_scoring                   = false;
    bool sampled_step                 = false;
    bool top1_expected                = false;
    bool allow_speculative_dest_shift = false;
    bool check_commit_state_overlaps  = false;
    bool use_result_processed         = false;
};

template <class Row>
void validate_commit_contract(std::span<const Row> rows,
                              std::span<const std::uint32_t> draft_extents,
                              std::span<const RowResult> results, const Commit& commit,
                              const CommitValidationOptions& opt, const char* prefix) {
    const bool speculative = !draft_extents.empty();
    require(commit.rows.size() == rows.size() && (opt.is_scoring || results.size() == rows.size()),
            prefix, "commit membership");
    std::unordered_map<std::uint32_t, std::unordered_set<std::int64_t>> reads, writes;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& c           = commit.rows[i];
        const auto& source      = rows[i];
        const bool row_sampled  = opt.is_prefill ? source.sample : opt.sampled_step;
        require(same_member(c.member, source.member) && c.states.size() == source.states.size(),
                prefix, "commit identity");
        for (const auto& [rank, s] : c.states) {
            const auto before = source.states.at(rank);
            require(s.source == before.source &&
                        ((opt.allow_speculative_dest_shift && speculative) ||
                         s.destination == before.destination),
                    prefix, "commit changes State binding");
        }
        if (!opt.is_scoring) {
            const auto& output = results[i];
            const auto drafts  = speculative ? draft_extents[i] : 0U;
            const auto valid   = [](float p) { return p >= 0.0f && p <= 1.0f; };
            require(output.drafts == drafts && output.accepted_drafts <= drafts &&
                        (!speculative ||
                         output.tokens.size() == std::size_t(output.accepted_drafts) + 1) &&
                        output.draft_confidences.size() == drafts &&
                        std::ranges::all_of(output.draft_confidences, valid) &&
                        output.target_top1_probability.has_value() == opt.top1_expected &&
                        (!opt.top1_expected || valid(*output.target_top1_probability)),
                    prefix, "result probabilities differ from work");
        }
        require(!(c.cancelled && c.failed), prefix, "conflicting terminal disposition");
        if (opt.is_prefill && !row_sampled)
            require(results[i].tokens.empty() && !c.failed, prefix,
                    "unexpected unsampled prefill result");
        const auto produced = results[i].tokens.size();
        const auto reached  = produced >= 32 ? UINT32_MAX : (std::uint32_t{1} << produced) - 1;
        if (c.cancelled || c.failed) {
            require(c.terminal && c.accepted == 0 &&
                        (!c.failed || (row_sampled && (results[i].dead_positions & reached))),
                    prefix, "invalid rejected result");
        } else if (row_sampled) {
            require(produced && produced <= (speculative ? draft_extents[i] + 1 : 1) &&
                        c.accepted && c.accepted <= produced &&
                        (c.terminal || c.accepted == produced) &&
                        !(results[i].dead_positions & reached),
                    prefix, "invalid sampled commit");
        } else {
            const auto expected =
                opt.use_result_processed && !opt.is_scoring ? results[i].processed
                                                            : source.ids.size();
            require(!c.failed && c.accepted == expected, prefix, "invalid processed-input commit");
        }
        if (opt.check_commit_state_overlaps) {
            for (const auto& [rank, offsets] : c.states) {
                auto& rank_reads  = reads[rank];
                auto& rank_writes = writes[rank];
                require(!rank_writes.contains(offsets.destination) &&
                            !rank_writes.contains(offsets.source) &&
                            !rank_reads.contains(offsets.destination),
                        prefix, "commit rows have overlapping writes");
                rank_reads.insert(offsets.source);
                rank_writes.insert(offsets.destination);
            }
        }
    }
}

} // namespace work_detail
} // namespace ninfer::models
