#include "common/decode_graph_suite.h"
#include "ninfer/core/device.h"

#include <doctest.h>

namespace ninfer {

// Link this target with a CPU graph recorder so a replay invokes the original
// callable and an eager miss invokes the newly supplied callable.
struct ExecutionGraph::Impl {
    std::function<void()> replay;
};

ExecutionGraph::ExecutionGraph() : impl_(std::make_unique<Impl>()) {}

ExecutionGraph::~ExecutionGraph()                         = default;
ExecutionGraph::ExecutionGraph(ExecutionGraph&&) noexcept = default;

void ExecutionGraph::capture(const ExecutionView&, const std::function<void()>& body) {
    impl_->replay = body;
}

void ExecutionGraph::launch(const ExecutionView&) const { impl_->replay(); }

TEST_CASE("Frozen and full decode graph caches replay hits and execute misses eagerly") {
    using namespace models::common;
    for (bool frozen : {true, false}) {
        DecodeGraphSuite suite;
        ExecutionView exec;
        int body = 0, eager = 0;
        const DecodeGraphKey head{.phase = GraphPhaseKind::SplitHead};
        suite.set_max_entries(frozen ? 0 : 1);
        CHECK(suite.run_phase({}, exec, [&] { ++body; }));
        if (frozen) suite.freeze();
        CHECK_FALSE(suite.run_phase(head, exec, [&] { ++eager; }));
        CHECK_FALSE(suite.run_phase({}, exec, [&] { ++eager; }));
        CHECK(body == 2);
        CHECK(eager == 1);
        CHECK(suite.cached_entries() == 1);
        CHECK(suite.has_phase({}));
        CHECK_FALSE(suite.has_phase(head));
        CHECK(suite.evictions() == 0);
        CHECK(suite.body_hits() == 1);
        CHECK(suite.body_misses() == 1);
        CHECK(suite.head_misses() == 0);
        CHECK(suite.cold_eager_fallbacks() == 1);
        suite.freeze();
        CHECK(suite.is_frozen());
        suite.invalidate_all();
        CHECK_FALSE(suite.is_frozen());
        CHECK(suite.cached_entries() == 0);
        CHECK(suite.run_phase(head, exec, [] {}));
        CHECK(suite.head_misses() == 1);
    }
}

TEST_CASE("Sampling policy bypasses cold heads even before freezing and keeps proposals") {
    using namespace models::common;
    DecodeGraphSuite suite;
    ExecutionView exec;
    int calls = 0;
    for (auto phase : {GraphPhaseKind::SplitHead, GraphPhaseKind::SpecDecision}) {
        DecodeGraphKey key{.sampling_path = SamplingPathKind::CandidateLogprob, .phase = phase};
        CHECK_FALSE(suite.run_phase(key, exec, [&] { ++calls; }));
        CHECK_FALSE(suite.has_phase(key));
    }
    CHECK(suite.cold_eager_fallbacks() == 2);
    suite.set_eager_light_heads(true);
    for (auto phase : {GraphPhaseKind::SplitHead, GraphPhaseKind::SpecDecision}) {
        CHECK_FALSE(suite.run_phase({.phase = phase}, exec, [&] { ++calls; }));
    }
    CHECK(calls == 4);
    CHECK(suite.cached_entries() == 0);
    suite.freeze();
    suite.unfreeze();
    CHECK(suite.run_phase({.phase = GraphPhaseKind::SpecProposal}, exec, [] {}));
    CHECK(suite.cached_entries() == 1);
}
} // namespace ninfer
