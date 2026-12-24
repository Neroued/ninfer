#pragma once

#include "ninfer/eplb/types.h"
#include "ninfer/model/topology.h"

#include <map>
#include <optional>
#include <set>

namespace ninfer::eplb {

// Single execution-thread owner. Acknowledgements are idempotent across overlapping flights.
class EplbLockstepCoordinator {
public:
    explicit EplbLockstepCoordinator(const model::ExecutionTopology& topology);
    void observe_ack(std::uint32_t global_rank, const EplbAckState& ack);
    [[nodiscard]] std::vector<EplbStepDirective> take_directives();

private:
    struct Group {
        std::vector<std::uint32_t> members;
        std::optional<EplbMigrationPlan> launch;
        std::uint64_t active    = 0;
        std::uint64_t last_plan = 0;
        std::set<std::uint32_t> ready;
        bool failed = false;
    };

    std::map<std::uint32_t, Group> groups_;
};

} // namespace ninfer::eplb
