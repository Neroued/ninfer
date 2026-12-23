#include "common/decode_graph_suite.h"

namespace ninfer::models::common {

bool DecodeGraphSuite::run_phase(const DecodeGraphKey& key, const ExecutionView& exec,
                                 const std::function<void()>& fn) {
    const bool body = is_body_phase(key.phase);
    const bool light = key.phase == GraphPhaseKind::SplitHead ||
                       key.phase == GraphPhaseKind::SpecDecision;
    if (light && (eager_light_heads_ || key.sampling_path == SamplingPathKind::CandidateLogprob)) {
        fn();
        if (key.sampling_path == SamplingPathKind::CandidateLogprob) ++cold_eager_fallbacks_;
        return false;
    }
    if (const auto it = graphs_.find(key); it != graphs_.end()) {
        it->second.launch(exec);
        ++(body ? body_hits_ : head_hits_);
        return false;
    }
    if (frozen_ || (max_entries_ && graphs_.size() >= max_entries_)) {
        fn();
        ++cold_eager_fallbacks_;
        return false;
    }

    ExecutionGraph graph;
    graph.capture(exec, fn);
    const auto it = graphs_.emplace(key, std::move(graph)).first;
    ++(body ? body_misses_ : head_misses_);
    it->second.launch(exec);
    return true;
}

bool DecodeGraphSuite::has_phase(const DecodeGraphKey& key) const noexcept {
    return graphs_.contains(key);
}

void DecodeGraphSuite::invalidate_all() noexcept {
    graphs_.clear();
    unfreeze();
}

} // namespace ninfer::models::common
