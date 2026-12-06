#include "models/qwen3_5/session/internal.h"
#include "models/common/vision/window.h"

#include "models/common/context/physical_reclaim.h"
#include "models/common/context/recovery_store.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::models::qwen3_5::detail {
namespace {

using PhysicalFacts = context::PhysicalReclaim;

PhysicalFacts physical_facts(const SessionImpl& session, std::span<const CheckpointHandle> allowed,
                             std::span<const CheckpointHandle> excluded) {
    const std::array pools{
        context::ReclaimPool{session.text_kv_histories, session.text_kv_pages},
        context::ReclaimPool{session.backend_kv_histories, session.backend_kv_pages}};
    return PhysicalFacts(session.checkpoints, session.directory,
                         std::span(pools).first(session.directory.pool_count()), allowed, excluded);
}

struct StateDemotion {
    context::StateId handle;
    std::uint64_t content_epoch = 0;
    bool host_resident          = false;
};

struct PageDemotion {
    context::PageId handle;
    std::uint32_t position          = 0;
    std::uint64_t content_epoch     = 0;
    std::uint32_t committed_columns = 0;
    bool host_covers_prefix         = false;
};

} // namespace

struct DemotionPlan {
    const SessionImpl* owner = nullptr;
    std::vector<CheckpointHandle> allowed;
    std::vector<CheckpointHandle> excluded;
    std::vector<StateDemotion> states;
    std::array<std::vector<PageDemotion>, 2> pages;
};

struct ReclaimPlan {
    ReclaimPlan(const SessionImpl& owner, std::span<const CheckpointHandle> allowed,
                std::span<const CheckpointHandle> excluded, ContextDemand demand)
        : owner(&owner), demand(std::move(demand)),
          facts(physical_facts(owner, allowed, excluded)) {}

    const SessionImpl* owner;
    ContextDemand demand;
    PhysicalFacts facts;
};

std::uint32_t SessionImpl::checkpoint_recovery_frontier(CheckpointHandle retained,
                                                        const RequestBasePlan& base,
                                                        std::uint32_t target) const {
    if (!valid_checkpoint(retained) || checkpoint(retained).frontier() > target ||
        !checkpoint_matches(retained, base))
        return 0;
    return checkpoint(retained).frontier();
}

std::optional<ContextReleaseSet>
SessionImpl::checkpoint_release_set(std::span<const CheckpointHandle> handles) const {
    ContextReleaseSet result;
    if (handles.empty()) return result;

    struct ImageOwners {
        context::StateId image;
        std::uint32_t references = 0;
    };

    std::unordered_map<std::uint32_t, ImageOwners> images;
    images.reserve(handles.size());
    std::vector<const context::HistoryPrefix*> main, backend;
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(handles.size());
    for (const auto handle : handles) {
        if (!can_release_checkpoint(handle)) return {};
        if (!seen.insert(handle.index).second) continue;
        result.catalog.push_back(checkpoints.retirement(handle));
        const auto& record  = checkpoint(handle);
        const auto image    = record.continuation().image;
        auto [it, inserted] = images.emplace(image.index, ImageOwners{image, 0});
        ++it->second.references;
        main.push_back(&record.text_prefix());
        if (const auto* prefix = record.backend_prefix()) backend.push_back(prefix);
    }
    result.histories = text_kv_histories->released_histories(main);
    if (backend_kv_histories) {
        const auto retired = backend_kv_histories->released_histories(backend);
        result.histories.insert(result.histories.end(), retired.begin(), retired.end());
    }
    for (const auto& [_, image] : images)
        if (image.references == state_store->checkpoint_references(image.image) &&
            state_store->can_release_after_checkpoint_references(image.image, image.references))
            result.append(directory.state_release(image.image));
    for (const auto page : text_kv_histories->released_pages(main))
        directory.append_page_release(page, result);
    if (backend_kv_histories)
        for (const auto page : backend_kv_histories->released_pages(backend))
            directory.append_page_release(page, result);
    result.normalize();
    return result;
}

namespace {

void append_demotions(const SessionImpl& session, const PhysicalFacts::Group& group,
                      std::span<const CheckpointHandle> excluded, const ContextDemand& demand,
                      std::vector<ContextDemotion>& output, bool skip_kv_d2h = false) {
    const auto make_plan = [&] {
        auto plan     = std::make_shared<DemotionPlan>();
        plan->owner   = &session;
        plan->allowed = group.sources;
        plan->excluded.assign(excluded.begin(), excluded.end());
        return plan;
    };
    for (const auto image : group.states) {
        const auto& states = *session.state_store;
        if (states.role(image) != context::StateRole::CheckpointImmutable ||
            !states.can_release_after_checkpoint_references(image,
                                                            states.checkpoint_references(image)))
            continue;
        auto plan       = make_plan();
        const bool host = states.host_resident(image);
        plan->states.push_back({image, states.content_epoch(image), host});
        output.push_back(
            {group.sources, host ? 0 : states.image_bytes(),
             session.directory.state_release(image).replicas(context::ContextMemory::Device),
             std::move(plan)});
    }
    for (std::uint32_t pool = 0; pool < group.pages.size(); ++pool) {
        const auto& pages = session.directory.pool(pool).pages();
        auto plan         = make_plan();
        auto& selected    = plan->pages[pool];
        ContextDemotion candidate;
        candidate.sources = group.sources;
        std::vector<std::size_t> record_ends;
        for (const auto& entry : group.pages[pool]) {
            const auto page = entry.handle;
            if (!pages.device_resident(page) || pages.active_history_references(page) ||
                pages.source_pins(page) || !pages.can_pin_source(page))
                continue;
            const bool host = pages.host_replica_current(page);
            selected.push_back({page, entry.position, pages.content_epoch(page),
                                pages.committed_columns(page), host});
        }
        if (!selected.empty()) {
            std::stable_sort(selected.begin(), selected.end(), [](const auto& a, const auto& b) {
                return a.host_covers_prefix && !b.host_covers_prefix;
            });
            std::size_t zero_copy = 0;
            while (zero_copy < selected.size() && selected[zero_copy].host_covers_prefix)
                ++zero_copy;
            if (zero_copy > 0)
                selected.resize(zero_copy);
            else if (skip_kv_d2h)
                continue;
            for (const auto& item : selected) {
                session.directory.append_page_device_records(item.handle,
                                                             candidate.released.records);
                record_ends.push_back(candidate.released.records.size());
                if (!item.host_covers_prefix)
                    candidate.host_bytes += pages.layout().parts.front().record.bytes;
            }
            if (session.directory.assess(demand, candidate.released).feasible()) {
                std::size_t low = 1, high = selected.size();
                while (low < high) {
                    const auto middle = low + (high - low) / 2;
                    ContextReleaseSet prefix;
                    prefix.records.assign(candidate.released.records.begin(),
                                          candidate.released.records.begin() +
                                              record_ends[middle - 1]);
                    if (session.directory.assess(demand, prefix).feasible())
                        high = middle;
                    else
                        low = middle + 1;
                }
                selected.resize(low);
                candidate.released.records.resize(record_ends[low - 1]);
                candidate.host_bytes =
                    std::count_if(selected.begin(), selected.end(),
                                  [](const auto& page) { return !page.host_covers_prefix; }) *
                    pages.layout().parts.front().record.bytes;
            }
            candidate.impl = std::move(plan);
            output.push_back(std::move(candidate));
        }
    }
}

} // namespace

ContextReclaimPlan SessionImpl::plan_reclaim(std::span<const CheckpointHandle> allowed,
                                             std::span<const CheckpointHandle> excluded,
                                             const ContextDemand& demand) const {
    ContextReclaimPlan result;
    result.impl_     = std::make_shared<ReclaimPlan>(*this, allowed, excluded, demand);
    result.inventory = result.impl_->facts.inventory;
    if (has_context_operation()) return result;
    for (auto& sources : context::release_groups(result.impl_->facts))
        result.releases.push_back({std::move(sources)});
    const bool demote = host_context_enabled &&
                        (demand.empty() || demand.uses_memory(context::ContextMemory::Device));
    if (demote) {
        bool skip_kv_d2h = false;
        if (!demand.empty()) {
            ContextDemand state_only, kv_only;
            for (const auto& item : demand.items) {
                if (const auto* st = std::get_if<context::StateDemand>(&item)) {
                    if (st->memory == context::ContextMemory::Device && st->count > 0)
                        state_only.items.push_back(item);
                } else if (const auto* hd = std::get_if<context::HistoryDemand>(&item)) {
                    for (const auto& rd : hd->records) {
                        if (rd.memory == context::ContextMemory::Device && rd.count > 0) {
                            kv_only.items.push_back(item);
                            break;
                        }
                    }
                }
            }
            const bool needs_state =
                !state_only.empty() && !directory.assess(state_only).feasible();
            const bool needs_kv = !kv_only.empty() && !directory.assess(kv_only).feasible();
            if (needs_state && !needs_kv) {
                const auto& states = *state_store;
                for (const auto& group : result.impl_->facts.groups) {
                    for (const auto image : group.states) {
                        if (states.role(image) == context::StateRole::CheckpointImmutable &&
                            states.can_release_after_checkpoint_references(
                                image, states.checkpoint_references(image))) {
                            skip_kv_d2h = true;
                            break;
                        }
                    }
                    if (skip_kv_d2h) break;
                }
            }
        }
        for (const auto& group : result.impl_->facts.groups)
            append_demotions(*this, group, excluded, demand, result.demotions, skip_kv_d2h);
    }
    return result;
}

context::ReleasePlan<ContextRelease, ContextReleaseSet>
SessionImpl::plan_releases(std::span<const CheckpointHandle> allowed,
                           std::span<const CheckpointHandle> excluded,
                           const ContextDemand& demand) const {
    auto evaluation = std::make_shared<ReclaimPlan>(*this, allowed, excluded, demand);
    context::ReleasePlan<ContextRelease, ContextReleaseSet> result{{}, evaluation->facts.inventory};
    if (has_context_operation()) return result;
    for (auto& sources : context::release_groups(evaluation->facts))
        result.releases.push_back({std::move(sources)});
    return result;
}

context::HostWriteRequirements
SessionImpl::demotion_host_requirements(const ContextDemotion& quote) const {
    if (!quote.impl || quote.impl->owner != this)
        throw std::invalid_argument("demotion quote belongs to another session");
    const auto& plan = *quote.impl;
    context::HostWriteRequirements write;
    write.kv_pages.resize(directory.pool_count());
    for (const auto& state : plan.states) write.state_images += !state.host_resident;
    for (std::uint32_t pool = 0; pool < directory.pool_count(); ++pool)
        for (const auto& page : plan.pages[pool]) write.kv_pages[pool] += !page.host_covers_prefix;
    return write;
}

ContextDemotion SessionImpl::combine_demotions(std::span<const ContextDemotion> quotes) const {
    auto plan   = std::make_shared<DemotionPlan>();
    plan->owner = this;
    ContextDemotion result;
    std::unordered_set<std::uint32_t> states;
    std::array<std::unordered_set<std::uint32_t>, 2> pages;
    const auto append_sources = [](auto& target, const auto& values) {
        for (const auto handle : values)
            if (std::find(target.begin(), target.end(), handle) == target.end())
                target.push_back(handle);
    };
    for (const auto& quote : quotes) {
        if (!quote.impl || quote.impl->owner != this)
            throw std::invalid_argument("demotion quote belongs to another session");
        const auto& part = *quote.impl;
        append_sources(plan->allowed, part.allowed);
        append_sources(plan->excluded, part.excluded);
        for (const auto& state : part.states) {
            if (!states.insert(state.handle.index).second)
                throw std::invalid_argument("demotion batch contains overlapping State records");
            plan->states.push_back(state);
        }
        for (std::uint32_t pool = 0; pool < directory.pool_count(); ++pool)
            for (const auto& page : part.pages[pool]) {
                if (!pages[pool].insert(page.handle.index).second)
                    throw std::invalid_argument("demotion batch contains overlapping KV records");
                plan->pages[pool].push_back(page);
            }
        result.host_bytes += quote.host_bytes;
        result.released.merge(quote.released);
    }
    result.sources = plan->allowed;
    result.impl    = std::move(plan);
    return result;
}

runtime::ContextStart SessionImpl::start_demote(const ContextDemotion& quote,
                                                std::span<const CheckpointHandle> host_victims) {
    if (!quote.impl || quote.impl->owner != this || has_context_operation())
        return runtime::ContextStart::Stale;
    const auto& plan = *quote.impl;
    if (quote.sources != plan.allowed) return runtime::ContextStart::Stale;
    std::vector<std::uint8_t> allowed_mask(checkpoints.size(), 0);
    for (const auto source : plan.allowed) {
        if (!can_release_checkpoint(source) ||
            std::find(plan.excluded.begin(), plan.excluded.end(), source) != plan.excluded.end())
            return runtime::ContextStart::Stale;
        allowed_mask[source.index] = 1;
    }
    ContextReleaseSet actual;
    std::size_t host_bytes = 0;
    if (!plan.states.empty()) {
        std::unordered_set<std::uint32_t> allowed_states, disallowed_states;
        for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
            const auto& slot = checkpoints[i];
            if (!slot.value) continue;
            const auto img = slot.value->continuation().image.index;
            if (allowed_mask[i])
                allowed_states.insert(img);
            else
                disallowed_states.insert(img);
        }
        for (const auto& expected : plan.states) {
            if (!state_store->valid(expected.handle) ||
                !allowed_states.contains(expected.handle.index) ||
                disallowed_states.contains(expected.handle.index) ||
                state_store->role(expected.handle) != context::StateRole::CheckpointImmutable ||
                !state_store->device_resident(expected.handle) ||
                state_store->content_epoch(expected.handle) != expected.content_epoch ||
                state_store->host_resident(expected.handle) != expected.host_resident ||
                !state_store->can_release_after_checkpoint_references(
                    expected.handle, state_store->checkpoint_references(expected.handle)))
                return runtime::ContextStart::Stale;
            actual.merge(
                directory.state_release(expected.handle).replicas(context::ContextMemory::Device));
            host_bytes += expected.host_resident ? 0 : state_store->image_bytes();
        }
    }
    for (std::uint32_t pool = 0; pool < directory.pool_count(); ++pool) {
        if (plan.pages[pool].empty()) continue;
        const auto& pages     = directory.pool(pool).pages();
        const auto& histories = directory.pool(pool).histories();

        struct HistBounds {
            context::HistoryId handle;
            std::uint32_t max_allowed    = 0;
            std::uint32_t max_disallowed = 0;
        };

        std::unordered_map<std::uint32_t, HistBounds> hbounds;
        for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
            const auto& slot = checkpoints[i];
            if (!slot.value || pool >= slot.value->snapshot.prefixes().size()) continue;
            const auto& prefix = slot.value->snapshot.prefix(pool);
            const auto h       = prefix.history();
            const auto npages  = context::kv_pages_for_frontier(prefix.frontier());
            auto& entry        = hbounds[h.index];
            entry.handle       = h;
            if (allowed_mask[i])
                entry.max_allowed = std::max(entry.max_allowed, npages);
            else
                entry.max_disallowed = std::max(entry.max_disallowed, npages);
        }
        for (const auto& expected : plan.pages[pool]) {
            if (!pages.valid(expected.handle) || !pages.device_resident(expected.handle) ||
                pages.active_history_references(expected.handle) ||
                pages.source_pins(expected.handle) || !pages.can_pin_source(expected.handle) ||
                pages.content_epoch(expected.handle) != expected.content_epoch ||
                pages.committed_columns(expected.handle) != expected.committed_columns ||
                pages.host_replica_current(expected.handle) != expected.host_covers_prefix)
                return runtime::ContextStart::Stale;
            bool found_allowed = false;
            for (const auto& [_, hb] : hbounds) {
                if (hb.max_disallowed > expected.position &&
                    histories.logical_page(hb.handle, expected.position) == expected.handle)
                    return runtime::ContextStart::Stale;
                if (!found_allowed && hb.max_allowed > expected.position &&
                    histories.logical_page(hb.handle, expected.position) == expected.handle)
                    found_allowed = true;
            }
            if (!found_allowed) return runtime::ContextStart::Stale;
            directory.append_page_device_records(expected.handle, actual.records);
            if (!expected.host_covers_prefix)
                host_bytes += pages.layout().parts.front().record.bytes;
        }
    }
    if (actual != quote.released || host_bytes != quote.host_bytes)
        return runtime::ContextStart::Stale;
    for (const auto victim : host_victims)
        if (std::find(plan.allowed.begin(), plan.allowed.end(), victim) != plan.allowed.end())
            return runtime::ContextStart::Stale;
    const auto released = checkpoint_release_set(host_victims);
    if (!released) return runtime::ContextStart::Stale;
    const auto write     = demotion_host_requirements(quote);
    const auto placement = directory.plan_host(write, *released);
    if (!placement.feasible()) return runtime::ContextStart::Stale;
    if (placement.requires_maintenance() && (execution || !events.empty()))
        return runtime::ContextStart::Deferred;
    auto frame = executor().try_reserve(runtime::FrameKind::Context);
    if (!frame) return runtime::ContextStart::Deferred;
    for (const auto victim : host_victims)
        if (!release_checkpoint(victim))
            throw std::logic_error("prepared Host victim changed before demotion");
    ContextDemand demand;
    auto target_ids = demand.add_host(write);
    auto reserved   = directory.reserve(demand);
    if (!reserved) throw std::logic_error("prepared Host placement changed before demotion");
    if (!reserved.reservation->ready()) {
        return defer_demotion(quote, std::move(target_ids), std::move(*reserved.reservation),
                              reserved.assessment, std::move(*frame));
    }
    return submit_demotion(quote, std::move(target_ids), std::move(*reserved.reservation),
                           std::move(*frame));
}

runtime::ContextStart SessionImpl::defer_demotion(const ContextDemotion& quote,
                                                  context::HostDemandIds target_ids,
                                                  context::ContextReservation targets,
                                                  const ContextAssessment& assessment,
                                                  runtime::ExecutionReservation frame) {
    auto maintenance   = directory.prepare_maintenance(std::move(targets), assessment);
    context_operation_ = std::make_unique<PendingContext>(
        std::move(maintenance),
        MaintenanceOperation{.demotion = quote, .targets = std::move(target_ids)});
    context_operation_->reservation.emplace(std::move(frame));
    try {
        (void)submit_context(*context_operation_, ContextWork{});
    } catch (...) {
        abort_context();
        throw;
    }
    return runtime::ContextStart::Started;
}

runtime::ContextStart SessionImpl::submit_demotion(const ContextDemotion& quote,
                                                   context::HostDemandIds target_ids,
                                                   context::ContextReservation targets,
                                                   runtime::ExecutionReservation frame) {
    const auto& plan = *quote.impl;
    auto transaction = std::make_unique<PendingContext>(directory, DemoteOperation{});
    transaction->reservation.emplace(std::move(frame));
    auto& migration = transaction->transaction;
    auto state_targets =
        target_ids.state.valid() ? targets.take(target_ids.state) : context::RecordReservation{};
    for (const auto& state : plan.states) {
        if (state.host_resident) {
            if (!state_store->drop_device_replica(state.handle))
                throw std::logic_error("prepared State replica could not be released");
            continue;
        }
        auto transfer = state_store->reserve_device_to_host(state.handle, state_targets.split(1));
        if (!transfer) throw std::logic_error("prepared State demotion lost its destination");
        migration.add_state_copy(std::move(*transfer), false);
    }
    for (std::uint32_t pool = 0; pool < directory.pool_count(); ++pool) {
        auto& pages = directory.pool(pool).pages();
        std::vector<context::PageId> missing;
        for (auto entry = plan.pages[pool].rbegin(); entry != plan.pages[pool].rend(); ++entry)
            if (!entry->host_covers_prefix) missing.push_back(entry->handle);
        if (!missing.empty())
            migration.add_backups(pool, missing, targets.take(target_ids.histories.at(pool)), true);
        for (const auto& page : plan.pages[pool])
            if (page.host_covers_prefix && !pages.drop_device_replica(page.handle))
                throw std::logic_error("quoted redundant Device page changed during demotion");
    }
    if (quote.host_bytes == 0) return runtime::ContextStart::Started;
    context_operation_ = std::move(transaction);
    try {
        (void)submit_context(*context_operation_, ContextWork{});
    } catch (...) {
        abort_context();
        throw;
    }
    return runtime::ContextStart::Started;
}

} // namespace ninfer::models::qwen3_5::detail

namespace ninfer::models::qwen3_5 {

context::MetadataBudget& Session::recovery_budget() const {
    return impl_->recovery_metadata.budget();
}

std::vector<Session::RecoveryPoint>
Session::recovery_points(const ContextReleaseSet& removed_device,
                         std::span<const CheckpointHandle> selected) const {
    const auto& p = *impl_;
    const context::RecordReleaseLookup removed(removed_device.records);
    std::vector<CheckpointHandle> handles;
    std::vector<const detail::Snapshot*> snapshots;
    if (selected.empty()) {
        for (std::uint32_t i = 0; i < p.checkpoints.size(); ++i) {
            const auto handle = p.checkpoints.handle(i);
            if (!p.checkpoints.valid(handle)) continue;
            handles.push_back(handle);
            snapshots.push_back(&p.checkpoints.at(handle).snapshot);
        }
    } else {
        handles.reserve(selected.size());
        for (const auto handle : selected) {
            if (!p.checkpoints.valid(handle)) continue;
            if (selected.size() > 1 &&
                std::find(handles.begin(), handles.end(), handle) != handles.end())
                continue;
            handles.push_back(handle);
        }
        if (handles.size() > 1)
            std::sort(handles.begin(), handles.end(),
                      [](auto a, auto b) { return a.index < b.index; });
        snapshots.reserve(handles.size());
        for (const auto handle : handles) snapshots.push_back(&p.checkpoints.at(handle).snapshot);
    }
    auto restores = context::batch_restore_requirements(p.directory, snapshots, removed);
    std::vector<RecoveryPoint> result;
    result.reserve(handles.size());
    for (std::size_t idx = 0; idx < handles.size(); ++idx) {
        const auto handle  = handles[idx];
        const auto& record = p.checkpoints.at(handle);
        runtime::RecoveryDescription value;
        value.restores.reserve(1);
        value.prefix   = record.snapshot.input_prefix().id();
        value.frontier = record.frontier();
        value.work     = record.recovery_work_cache.lock();
        if (!value.work) {
            value.work = context::recovery_work(recovery_budget(), p.prefixes, value.prefix,
                                                p.prefill_chunk, p.plan.vision_max_features);
            record.recovery_work_cache = value.work;
        }
        auto transfers           = std::move(restores[idx]);
        const auto state_records = p.state_store->allocations(record.continuation().image);
        const bool device = std::any_of(state_records.begin(), state_records.end(), [&](auto r) {
            return r.domain.memory == context::ContextMemory::Device && !removed.contains(r);
        });
        if (device && is_masked_draft_backend(p.speculative_backend))
            transfers.push_back(context::state_transfer_requirement(
                p.plan.dflash_local_transfer.value(),
                runtime::ContextTransferDirection::DeviceToDevice));
        value.restores.push_back(
            {{}, std::move(transfers), record.snapshot.replay_requirements(p.directory)});
        result.push_back(
            {handle, context::recovery_description(recovery_budget(), std::move(value))});
    }
    return result;
}

std::shared_ptr<const runtime::RecoveryDescription>
Session::recovery_target(const RequestBasePlan& base, std::uint32_t f, runtime::PlacementId target,
                         runtime::CaptureStorage storage) const {
    if (target.value || !base.impl_ || !f || f > base.summary().prompt_tokens)
        throw std::invalid_argument("invalid Qwen recovery target");
    runtime::RecoveryDescription value;
    value.frontier = f;
    value.prefix   = base.impl_->query.endpoint(f);
    value.work     = context::recovery_work(recovery_budget(), f, base.impl_->media,
                                            impl_->prefill_chunk, impl_->plan.vision_max_features);
    value.restores.push_back({target, {}});
    if (storage == runtime::CaptureStorage::Host)
        value.restores.back().transfers.push_back(context::state_transfer_requirement(
            impl_->plan.state_transfer, runtime::ContextTransferDirection::HostToDevice));
    else if (is_masked_draft_backend(impl_->speculative_backend))
        value.restores.back().transfers.push_back(
            context::state_transfer_requirement(impl_->plan.dflash_local_transfer.value(),
                                                runtime::ContextTransferDirection::DeviceToDevice));
    return context::recovery_description(recovery_budget(), std::move(value));
}

runtime::PauseCostQuote Session::pause_cost(SequenceHandle h, const PauseOption& option,
                                            std::span<const CheckpointHandle> sources,
                                            std::span<const CheckpointHandle> victims) const {
    const auto& p       = *impl_;
    const auto lane     = p.lane(h);
    const auto& s       = p.sequences[lane];
    const auto& control = p.requests[lane];
    const auto end  = control.lifecycle == detail::Lifecycle::Prefilling ? control.prefill->cursor
                      : control.lifecycle == detail::Lifecycle::Replaying
                          ? control.replay_target
                          : s.continuation.metadata.execution_frontier;
    const auto work = [&](std::uint32_t begin) {
        return models::vision::recovery_work(
            control.base->prompt->vision_items,
            [](const auto& item) -> const auto& { return item; }, begin, end, p.prefill_chunk,
            p.plan.vision_max_features);
    };
    runtime::PauseCostQuote quote;
    const auto released = p.checkpoint_release_set(victims);
    if (!released) throw std::invalid_argument("invalid pause victims");
    quote.work = context::maintenance_work(p.directory.assess(option.demand, *released));
    if (option.action.kind == runtime::PauseKind::ReleaseAndReplay) {
        context::PrefixQuery query(p.prefixes, control.base->prefix_identity_tag,
                                   control.base->identity_view(s.ledger.view()));
        quote.recovery.push_back({work(0), {}});
        for (auto source : sources) {
            if (!p.valid_checkpoint(source)) continue;
            const auto& c = p.checkpoint(source);
            if (c.frontier() > end ||
                p.prefixes.domain(c.snapshot.input_prefix().id()) !=
                    control.base->prefix_identity_tag ||
                !query.matches(c.snapshot.input_prefix().id()))
                continue;
            const auto points   = recovery_points({}, {&source, 1});
            const auto& restore = points.front().description->restores.front();
            auto transfers      = restore.transfers;
            if (c.frontier() < end)
                transfers.insert(transfers.end(), restore.replay_transfers.begin(),
                                 restore.replay_transfers.end());
            quote.recovery.push_back({work(c.frontier()), std::move(transfers)});
        }
    } else {
        quote.unpriced_work = is_masked_draft_backend(p.speculative_backend) &&
                              s.continuation.metadata.dflash_context_frontier <
                                  s.continuation.metadata.execution_frontier;
        runtime::RecoveryRouteWork route{work(s.continuation.metadata.text_kv_valid), {}};
        if (option.host_write) {
            auto copies = context::host_write_work(p.directory, *option.host_write);
            quote.work.insert(quote.work.end(), copies.begin(), copies.end());
            std::vector<context::HistoryId> histories{s.kv->text.handle()};
            if (s.kv->backend) histories.push_back(s.kv->backend->handle());
            route.transfers = context::pause_restore_work(p.directory, s.continuation.image,
                                                          histories, option.released);
        }
        const auto state_records = p.state_store->allocations(s.continuation.image);
        const context::RecordReleaseLookup option_released(option.released.records);
        const bool device = std::any_of(state_records.begin(), state_records.end(), [&](auto r) {
            return r.domain.memory == context::ContextMemory::Device &&
                   !option_released.contains(r);
        });
        if (device && is_masked_draft_backend(p.speculative_backend) &&
            !p.state_store->can_recover_exclusively(
                s.continuation.image,
                context::retired_state_references(p.checkpoints, s.continuation.image, victims), 1,
                s.pending_write))
            route.transfers.push_back(context::state_transfer_requirement(
                p.plan.dflash_local_transfer.value(),
                runtime::ContextTransferDirection::DeviceToDevice));
        quote.recovery.push_back(std::move(route));
    }
    return quote;
}

runtime::CaptureCostQuote Session::capture_cost(SequenceHandle h, std::uint32_t frontier,
                                                runtime::CaptureStorage storage) const {
    const auto& p       = *impl_;
    const auto& request = p.requests[p.lane(h)];
    const bool host =
        storage == runtime::CaptureStorage::Host ||
        (storage == runtime::CaptureStorage::Automatic && request.capture_reservation &&
         request.capture_reservation->host.has_value());
    runtime::CaptureCostQuote quote;
    quote.retained =
        recovery_target(RequestBasePlan(request.base), frontier, {},
                        host ? runtime::CaptureStorage::Host : runtime::CaptureStorage::Device);
    quote.work = quote.retained->restores.front().transfers;
    if (host)
        for (auto& transfer : quote.work)
            transfer.direction = runtime::ContextTransferDirection::DeviceToHost;
    return quote;
}

std::vector<runtime::ContextTransferRequirement>
Session::maintenance_work(const ContextAssessment& assessment) const {
    return context::maintenance_work(assessment);
}

std::vector<runtime::ContextTransferRequirement>
Session::demotion_work(const ContextDemotion& plan, const ContextReleaseSet& host_released) const {
    if (!plan.impl || plan.impl->owner != impl_.get())
        throw std::invalid_argument("demotion quote belongs to another session");
    auto work  = context::demotion_work(impl_->directory, plan.released);
    auto moves = context::maintenance_work(
        impl_->directory.assess(host_demand(demotion_host_requirements(plan)), host_released));
    work.insert(work.end(), moves.begin(), moves.end());
    return work;
}

} // namespace ninfer::models::qwen3_5
