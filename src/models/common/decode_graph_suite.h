#pragma once

#include "ninfer/core/graph.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::common {

enum class SamplingPathKind : std::uint8_t {
    FastGreedy       = 0, // linear_candidates(Top1), unmasked, unpenalized, no logprobs
    CandidateMasked  = 1, // linear + vocabulary_candidates(Keys), stochastic/masked/penalized
    CandidateLogprob = 2, // linear + vocabulary_candidates(KeysWithLogprobLse), logprobs enabled
};

enum class GraphPhaseKind : std::uint8_t {
    SplitBody =
        0, // Heavy trunk: Decode layers (+ MTP/DFlash prefix state), shared across sampling modes
    SplitHead    = 1, // Light head: LMHead + Sample + Commit
    SpecProposal = 2, // Light stage 1: MTP / DFlash draft proposal
    SpecTarget   = 3, // Heavy stage 2: Target layers + ReplayRecord, shared across sampling modes
    SpecDecision = 4, // Light stage 3+4: Verify/Accept + ReplayFold + Commit + Align
};

struct DecodeGraphKey {
    std::uint32_t batch_bucket     = 1; // Batched decode/verify bucket (ADP: per-lane B_slot)
    std::uint32_t verify_width     = 1;
    SamplingPathKind sampling_path = SamplingPathKind::FastGreedy;
    GraphPhaseKind phase           = GraphPhaseKind::SplitBody;
    bool adp_enabled               = false;
    std::int32_t segment_index = -1; // -1 = full phase, >= 0 = per-layer offload or PP sub-phase
    bool zero_source           = false;

    friend bool operator==(const DecodeGraphKey&, const DecodeGraphKey&) noexcept = default;
};

struct DecodeGraphKeyHash {
    std::size_t operator()(const DecodeGraphKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.batch_bucket);
        h             = (h * 1315423911ULL) ^ static_cast<std::size_t>(k.verify_width);
        h             = (h * 2654435761ULL) ^ static_cast<std::size_t>(k.sampling_path);
        h             = (h * 2246822519ULL) ^ static_cast<std::size_t>(k.phase);
        h             = (h * 3266489917ULL) ^ static_cast<std::size_t>(k.adp_enabled ? 1U : 0U);
        h             = (h * 668265263ULL) ^ static_cast<std::size_t>(k.segment_index);
        h             = (h * 2246822519ULL) ^ static_cast<std::size_t>(k.zero_source ? 1U : 0U);
        return h;
    }
};

// Fine-grained decode batch buckets: 1..8 step 1, then 25%-octave steps (10,12,14,16, 20,24,28,32,
// ...) + max_batch.
[[nodiscard]] std::vector<std::uint32_t> make_fine_graph_buckets(std::uint32_t max_batch);

// Concise power-of-2 buckets {1, 2, 4, 8, 16, 32, 64, ...} for per-layer segmented Offload MoE
// graphs so startup graph count, warmup time, and driver memory stay bounded (~3x smaller).
[[nodiscard]] std::vector<std::uint32_t> make_offload_graph_buckets(std::uint32_t max_batch);

// Manages shared heavy trunk graphs (SplitBody, SpecTarget), lightweight head/decision
// graphs (SplitHead, SpecProposal, SpecDecision), and per-layer offload segmented graphs.
class DecodeGraphSuite {
public:
    DecodeGraphSuite() = default;

    // Returns true only on a fresh capture. Hits replay and cold misses execute eagerly.
    bool run_phase(const DecodeGraphKey& key, const ExecutionView& exec,
                   const std::function<void()>& fn);

    [[nodiscard]] bool has_phase(const DecodeGraphKey& key) const noexcept;

    void freeze() noexcept { frozen_ = true; }

    void unfreeze() noexcept { frozen_ = false; }

    [[nodiscard]] bool is_frozen() const noexcept { return frozen_; }

    [[nodiscard]] std::uint64_t cold_eager_fallbacks() const noexcept {
        return cold_eager_fallbacks_;
    }

    void invalidate_all() noexcept;

    // Sets a hard ceiling on concurrently retained graph executables (0 = unbounded).
    void set_max_entries(std::size_t max_entries) noexcept { max_entries_ = max_entries; }

    [[nodiscard]] std::size_t max_entries() const noexcept { return max_entries_; }

    [[nodiscard]] std::size_t cached_entries() const noexcept { return graphs_.size(); }

    [[nodiscard]] std::uint64_t evictions() const noexcept { return 0; }

    [[nodiscard]] std::uint64_t body_hits() const noexcept { return body_hits_; }

    [[nodiscard]] std::uint64_t body_misses() const noexcept { return body_misses_; }

    [[nodiscard]] std::uint64_t head_hits() const noexcept { return head_hits_; }

    [[nodiscard]] std::uint64_t head_misses() const noexcept { return head_misses_; }

private:
    static bool is_body_phase(GraphPhaseKind phase) noexcept {
        return phase == GraphPhaseKind::SplitBody || phase == GraphPhaseKind::SpecTarget;
    }

    std::unordered_map<DecodeGraphKey, ExecutionGraph, DecodeGraphKeyHash> graphs_;
    bool frozen_                        = false;
    std::size_t max_entries_            = 0;
    std::uint64_t cold_eager_fallbacks_ = 0;
    std::uint64_t body_hits_            = 0;
    std::uint64_t body_misses_          = 0;
    std::uint64_t head_hits_            = 0;
    std::uint64_t head_misses_          = 0;
};

} // namespace ninfer::models::common
