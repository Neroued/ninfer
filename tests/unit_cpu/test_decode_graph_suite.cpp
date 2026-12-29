#include "common/decode_graph_suite.h"
#include "ninfer/core/device.h"

#include <doctest.h>

#include <barrier>
#include <thread>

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

TEST_CASE("All warmed decode phases replay across changes to sampling inputs") {
    using namespace models::common;
    DecodeGraphSuite suite;
    ExecutionView exec;
    int input = 1, output = 0;
    const auto phases = {GraphPhaseKind::SplitBody, GraphPhaseKind::SplitHead,
                             GraphPhaseKind::SpecProposal, GraphPhaseKind::SpecTarget,
                             GraphPhaseKind::SpecDecision, GraphPhaseKind::SpecTargetWithDecision};
    for (auto phase : phases) {
        CHECK(suite.run_phase({.phase = phase}, exec, [&] { output += input; }));
    }
    CHECK(suite.cached_entries() == phases.size());
    suite.freeze();
    input = 2;
    for (auto phase : phases) {
        CHECK_FALSE(suite.run_phase({.phase = phase}, exec, [] { FAIL("unexpected eager call"); }));
    }
    CHECK(output == 3 * static_cast<int>(phases.size()));
    CHECK(suite.body_misses() == 3);
    CHECK(suite.head_misses() == 3);
    CHECK(suite.body_hits() == 3);
    CHECK(suite.head_hits() == 3);
    CHECK(suite.cold_eager_fallbacks() == 0);
}

TEST_CASE("Decode counter sampling can overlap capture and replay") {
    using namespace models::common;
    DecodeGraphSuite suite;
    ExecutionView exec;
    std::barrier start{2};
    constexpr unsigned rounds = 4096;
    std::thread writer([&] {
        start.arrive_and_wait();
        for (unsigned i = 0; i < rounds; ++i) {
            suite.run_phase({}, exec, [] {});
            suite.run_phase({.phase = GraphPhaseKind::SplitHead}, exec, [] {});
        }
    });
    start.arrive_and_wait();
    std::uint64_t previous = 0;
    bool monotone          = true;
    for (unsigned i = 0; i < rounds; ++i) {
        const auto sampled =
            suite.body_hits() + suite.head_hits() + suite.body_misses() + suite.head_misses();
        monotone &= sampled >= previous;
        previous = sampled;
    }
    writer.join();
    CHECK(monotone);
    CHECK(suite.body_hits() == rounds - 1);
    CHECK(suite.head_hits() == rounds - 1);
    CHECK(suite.body_misses() == 1);
    CHECK(suite.head_misses() == 1);
}

TEST_CASE("Eager light heads leave proposal graphs enabled") {
    using namespace models::common;
    DecodeGraphSuite suite;
    ExecutionView exec;
    int calls = 0;
    suite.set_eager_light_heads(true);
    for (auto phase : {GraphPhaseKind::SplitHead, GraphPhaseKind::SpecDecision}) {
        CHECK_FALSE(suite.run_phase({.phase = phase}, exec, [&] { ++calls; }));
    }
    CHECK(calls == 2);
    CHECK(suite.cached_entries() == 0);
    CHECK(suite.run_phase({.phase = GraphPhaseKind::SpecProposal}, exec, [] {}));
    CHECK(suite.cached_entries() == 1);
    CHECK(suite.cold_eager_fallbacks() == 0);
}
} // namespace ninfer
