#pragma once

#include "models/common/context/directory/history.h"
#include "models/common/context/directory/state.h"
#include "models/common/context/directory.h"
#include "models/common/context/work.h"
#include "models/common/context/prefix.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::context {

template <class Store, class Handle>
std::uint32_t retired_state_references(const Store& checkpoints, StateId image,
                                       std::span<const Handle> retired) {
    std::uint32_t result = 0;
    for (auto it = retired.begin(); it != retired.end(); ++it)
        if (std::find(retired.begin(), it, *it) == it &&
            checkpoints.at(*it).snapshot.continuation().image == image)
            ++result;
    return result;
}

// One coherent native continuation, its physical history prefixes and exact input endpoint.
template <class Metadata>
class ContextSnapshot {
public:
    ContextSnapshot(StateDirectory& states, Continuation<Metadata> continuation,
                    std::vector<HistoryPrefix> prefixes, PrefixRef identity)
        : states_(&states), continuation_(std::move(continuation)), prefixes_(std::move(prefixes)),
          identity_(std::move(identity)) {
        if (!identity_) throw std::invalid_argument("snapshot has no input identity");
        for (const auto& prefix : prefixes_)
            if (!prefix.valid())
                throw std::invalid_argument("snapshot has an empty prefix reference");
        states_->retain_checkpoint_reference(continuation_.image);
        for (auto& prefix : prefixes_) prefix.set_use(ContextUse::Cache);
    }

    ~ContextSnapshot() { release(); }

    ContextSnapshot(const ContextSnapshot& other)
        : states_(other.states_), continuation_(other.continuation_), prefixes_(other.prefixes_),
          identity_(other.identity_) {
        if (states_) states_->retain_checkpoint_reference(continuation_.image);
        set_use(other.use_, other.memory_);
    }

    ContextSnapshot(ContextSnapshot&& other) noexcept
        : states_(std::exchange(other.states_, nullptr)),
          continuation_(std::move(other.continuation_)), prefixes_(std::move(other.prefixes_)),
          identity_(std::move(other.identity_)), use_(other.use_), memory_(other.memory_) {}

    ContextSnapshot& operator=(const ContextSnapshot& other) {
        if (this != &other) {
            ContextSnapshot copy(other);
            *this = std::move(copy);
        }
        return *this;
    }

    ContextSnapshot& operator=(ContextSnapshot&& other) noexcept {
        if (this != &other) {
            release();
            states_       = std::exchange(other.states_, nullptr);
            continuation_ = std::move(other.continuation_);
            prefixes_     = std::move(other.prefixes_);
            identity_     = std::move(other.identity_);
            use_          = other.use_;
            memory_       = other.memory_;
        }
        return *this;
    }

    [[nodiscard]] const Continuation<Metadata>& continuation() const noexcept {
        return continuation_;
    }

    [[nodiscard]] const PrefixRef& input_prefix() const noexcept { return identity_; }

    [[nodiscard]] const HistoryPrefix& prefix(std::size_t index) const {
        return prefixes_.at(index);
    }

    [[nodiscard]] std::span<const HistoryPrefix> prefixes() const noexcept { return prefixes_; }

    void set_use(ContextUse use, ContextMemory memory = ContextMemory::Device) {
        if (use == use_ && memory == memory_) return;
        if (states_ && use == ContextUse::Request)
            states_->retain_request_reference(continuation_.image, memory);
        if (states_ && use_ == ContextUse::Request)
            states_->release_request_reference(continuation_.image, memory_);
        for (auto& prefix : prefixes_) prefix.set_use(use, memory);
        use_    = use;
        memory_ = memory;
    }

    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    state_restore_requirements(const RecordReleaseLookup& removed_device) const {
        std::vector<runtime::ContextTransferRequirement> result;
        const auto state_records = states_->allocations(continuation_.image);
        for (const auto rank : states_->ranks(states_->variant(continuation_.image))) {
            if (std::any_of(state_records.begin(), state_records.end(), [&](const auto& record) {
                    return record.domain.rank == rank &&
                           record.domain.memory == ContextMemory::Device &&
                           !removed_device.contains(record);
                }))
                continue;
            const auto source =
                std::any_of(state_records.begin(), state_records.end(),
                            [&](const auto& record) {
                                return record.domain.rank == rank &&
                                       record.domain.memory == ContextMemory::Device;
                            })
                    ? states_->device_binding(continuation_.image, rank)
                    : states_->host_binding(continuation_.image, rank);
            auto requirement = state_transfer_requirement(
                {source.bytes, 1}, runtime::ContextTransferDirection::HostToDevice);
            requirement.rank = rank;
            result.push_back(requirement);
        }
        return result;
    }

    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    restore_requirements(const ContextDirectory& directory,
                         const RecordReleaseLookup& removed_device) const {
        auto result = state_restore_requirements(removed_device);
        for (const auto& prefix : prefixes_) {
            const auto pool = prefix.history().pool_id;
            const HistoryPrefix* ptr = &prefix;
            const auto missing       = directory.pool(pool).histories().missing_device_parts(
                std::span(&ptr, 1), removed_device);
            const runtime::ContextTransferResource resource{
                runtime::KvPoolId{static_cast<std::uint16_t>(pool)}};
            for (const auto& part : missing.front()) {
                auto requirement = kv_transfer_requirement(
                    resource, runtime::ContextTransferDirection::HostToDevice, part.missing_pages,
                    part.work);
                requirement.rank = part.rank;
                result.push_back(requirement);
            }
        }
        return result;
    }

    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    restore_requirements(const ContextDirectory& directory,
                         const ContextReleaseSet& removed_device = {}) const {
        return restore_requirements(directory, RecordReleaseLookup(removed_device.records));
    }

    // Resuming computation can require a private tail even when every saved byte is resident.
    // Replica demotion leaves the logical writer/reference conditions unchanged.
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    replay_requirements(const ContextDirectory& directory,
                        std::span<const ContextSnapshot* const> retired = {}) const {
        std::vector<runtime::ContextTransferRequirement> result;
        std::vector<const HistoryPrefix*> retired_prefixes;
        retired_prefixes.reserve(retired.size());
        for (std::size_t pool = 0; pool < prefixes_.size(); ++pool) {
            const auto& prefix = prefixes_[pool];
            retired_prefixes.clear();
            for (const auto* snapshot : retired)
                retired_prefixes.push_back(&snapshot->prefix(pool));
            const auto& histories = directory.pool(prefix.history().pool_id).histories();
            auto copies           = history_tail_requirements(histories, prefix, retired_prefixes);
            result.insert(result.end(), copies.begin(), copies.end());
        }
        return result;
    }

    [[nodiscard]] StateId take_mutable_image() {
        if (!states_) throw std::logic_error("snapshot image already consumed");
        states_->consume_checkpoint(continuation_.image);
        if (use_ == ContextUse::Request)
            states_->release_request_reference(continuation_.image, memory_);
        states_ = nullptr;
        return continuation_.image;
    }

private:
    void release() noexcept {
        if (states_ && use_ == ContextUse::Request)
            states_->release_request_reference(continuation_.image, memory_);
        if (states_ && !states_->release_checkpoint_owner(continuation_.image)) std::terminate();
        states_ = nullptr;
    }

    StateDirectory* states_;
    Continuation<Metadata> continuation_;
    std::vector<HistoryPrefix> prefixes_;
    PrefixRef identity_;
    ContextUse use_       = ContextUse::Cache;
    ContextMemory memory_ = ContextMemory::Device;
};

template <class Metadata>
[[nodiscard]] std::vector<std::vector<runtime::ContextTransferRequirement>>
batch_restore_requirements(const ContextDirectory& directory,
                           const std::vector<const ContextSnapshot<Metadata>*>& snapshots,
                           const RecordReleaseLookup& removed_device) {
    std::vector<std::vector<runtime::ContextTransferRequirement>> results;
    results.reserve(snapshots.size());
    for (const auto* snapshot : snapshots)
        results.push_back(snapshot->state_restore_requirements(removed_device));

    std::vector<std::vector<const HistoryPrefix*>> pool_prefixes(directory.pool_count());
    std::vector<std::vector<std::size_t>> pool_owners(directory.pool_count());
    for (std::size_t idx = 0; idx < snapshots.size(); ++idx) {
        for (const auto& prefix : snapshots[idx]->prefixes()) {
            const auto pool = prefix.history().pool_id;
            pool_prefixes.at(pool).push_back(&prefix);
            pool_owners.at(pool).push_back(idx);
        }
    }
    for (std::uint32_t pool = 0; pool < directory.pool_count(); ++pool) {
        if (pool_prefixes[pool].empty()) continue;
        const auto missing = directory.pool(pool).histories().missing_device_parts(
            pool_prefixes[pool], removed_device);
        const runtime::ContextTransferResource resource{
            runtime::KvPoolId{static_cast<std::uint16_t>(pool)}};
        for (std::size_t i = 0; i < missing.size(); ++i) {
            auto& out = results[pool_owners[pool][i]];
            for (const auto& part : missing[i]) {
                auto requirement = kv_transfer_requirement(
                    resource, runtime::ContextTransferDirection::HostToDevice, part.missing_pages,
                    part.work);
                requirement.rank = part.rank;
                out.push_back(requirement);
            }
        }
    }
    return results;
}

} // namespace ninfer::models::context
