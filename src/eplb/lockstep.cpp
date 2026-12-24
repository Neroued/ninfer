#include "ninfer/eplb/lockstep.h"

#include <stdexcept>

namespace ninfer::eplb {

EplbLockstepCoordinator::EplbLockstepCoordinator(const model::ExecutionTopology& topology) {
    for (const auto& role : topology.roles) {
        if (role.role == "ep") groups_[role.group].members = topology.group(role.group).members;
    }
}

void EplbLockstepCoordinator::observe_ack(std::uint32_t rank, const EplbAckState& ack) {
    if (!ack.active) return;
    auto& group = groups_.at(ack.ep_group_id);
    if (std::ranges::find(group.members, rank) == group.members.end()) {
        throw std::invalid_argument("EPLB acknowledgement from outside EP group");
    }
    if (group.active) {
        if (ack.failed_plan_id == group.active) group.failed = true;
        if (ack.ready_plan_id == group.active) group.ready.insert(rank);
    } else if (ack.has_proposed_plan && !group.launch) {
        const auto& p = ack.proposed_plan;
        if (rank != group.members.front() || p.ep_group_id != ack.ep_group_id || !p.plan_id ||
            p.empty()) {
            throw std::invalid_argument("Invalid EPLB proposal");
        }
        if (p.plan_id > group.last_plan) group.launch = p;
    }
}

std::vector<EplbStepDirective> EplbLockstepCoordinator::take_directives() {
    std::vector<EplbStepDirective> directives;
    for (auto& [id, group] : groups_) {
        if (group.launch) {
            auto& d          = directives.emplace_back();
            d.ep_group_id    = id;
            d.launch_plan_id = group.active = group.last_plan = group.launch->plan_id;
            d.has_launch_plan                                 = true;
            d.launch_plan                                     = std::move(*group.launch);
            group.launch.reset();
        } else if (group.active && (group.failed || group.ready.size() == group.members.size())) {
            auto& d       = directives.emplace_back();
            d.ep_group_id = id;
            if (group.failed)
                d.abort_plan_id = group.active;
            else
                d.commit_plan_id = group.active;
            group.active = 0;
            group.failed = false;
            group.ready.clear();
        }
    }
    return directives;
}

} // namespace ninfer::eplb
