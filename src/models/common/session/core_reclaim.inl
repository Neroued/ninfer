#pragma once

namespace ninfer::models::session {

template <class Traits>
std::vector<typename SessionCore<Traits>::Image>
SessionCore<Traits>::checkpoint_images(std::span<const CheckpointHandle> records) const {
    std::vector<Image> images;
    std::unordered_set<std::uint32_t> seen;
    for (const auto h : records) {
        if (!checkpoints.valid(h)) continue;
        const auto image = checkpoints.at(h).snapshot.continuation().image;
        if (seen.insert(image.index).second) images.push_back(image);
    }
    return images;
}

template <class Traits>
std::vector<context::PageId>
SessionCore<Traits>::checkpoint_pages(std::span<const CheckpointHandle> records,
                                      std::uint32_t pool) const {
    std::vector<context::PageId> pages;
    std::unordered_set<std::uint32_t> seen;
    for (const auto h : records) {
        if (!checkpoints.valid(h)) continue;
        const auto& prefix    = checkpoints.at(h).snapshot.prefix(pool);
        const auto& histories = directory.pool(pool).histories();
        for (std::uint32_t i = 0; i < context::kv_pages_for_frontier(prefix.frontier()); ++i) {
            const auto page = histories.logical_page(prefix.history(), i);
            if (seen.insert(page.index).second) pages.push_back(page);
        }
    }
    return pages;
}

template <class Traits>
ContextReleaseSet SessionCore<Traits>::footprint(std::span<const CheckpointHandle> input,
                                                 bool released) const {
    if (input.empty()) return {};
    auto physical_facts = [&](std::span<const CheckpointHandle> allowed,
                              std::span<const CheckpointHandle> excluded = {}) {
        std::vector<context::ReclaimPool> reclaim_pools;
        for (std::uint16_t i = 0; i < directory.pool_count(); ++i) {
            const auto& pool = directory.pool(i);
            reclaim_pools.push_back({&pool.histories(), &pool.pages()});
        }
        return context::PhysicalReclaim(checkpoints, directory, reclaim_pools, allowed, excluded);
    };
    ContextReleaseSet result;
    if (released) {
        if (std::any_of(input.begin(), input.end(),
                        [&](auto h) { return !checkpoints.erasable(h); }))
            return result;
        const auto facts = physical_facts(input);
        auto selected    = facts.inventory->select();
        auto probe       = selected.probe(input);
        return selected.released();
    }
    for (const auto image : checkpoint_images(input)) result.merge(directory.state_release(image));
    for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
        for (const auto page : checkpoint_pages(input, pool)) {
            const auto facts = directory.page_release(page);
            result.records.insert(result.records.end(), facts.records.begin(), facts.records.end());
            result.pages.push_back(page);
        }
    }
    result.normalize();
    return result;
}

template <class Traits>
context::ReleasePlan<ContextRelease, ContextReleaseSet>
SessionCore<Traits>::plan_releases(std::span<const CheckpointHandle> allowed,
                                   std::span<const CheckpointHandle> excluded,
                                   const ContextDemand&) const {
    std::vector<context::ReclaimPool> reclaim_pools;
    for (std::uint16_t i = 0; i < directory.pool_count(); ++i) {
        const auto& pool = directory.pool(i);
        reclaim_pools.push_back({&pool.histories(), &pool.pages()});
    }
    auto facts = context::PhysicalReclaim(checkpoints, directory, reclaim_pools, allowed, excluded);
    context::ReleasePlan<ContextRelease, ContextReleaseSet> result{{}, facts.inventory};
    if (operation) return result;
    auto selected = facts.inventory->select();
    for (const auto& group : facts.groups) {
        auto probe = selected.probe(group.sources);
        if (!selected.released().empty())
            result.releases.push_back({group.sources, selected.released()});
    }
    return result;
}

template <class Traits>
ContextReclaimPlan SessionCore<Traits>::plan_reclaim(std::span<const CheckpointHandle> allowed,
                                                     std::span<const CheckpointHandle> excluded,
                                                     const ContextDemand& demand) const {
    if constexpr (Traits::kSupportsHostDemotion) {
        std::vector<context::ReclaimPool> reclaim_pools;
        for (std::uint16_t i = 0; i < directory.pool_count(); ++i) {
            const auto& pool = directory.pool(i);
            reclaim_pools.push_back({&pool.histories(), &pool.pages()});
        }
        auto facts =
            context::PhysicalReclaim(checkpoints, directory, reclaim_pools, allowed, excluded);
        ContextReclaimPlan result;
        result.inventory = facts.inventory;
        if (operation) return result;
        const bool needs_device = demand.empty() || demand.uses_memory(context::ContextMemory::Device);
        auto selected           = facts.inventory->select();
        for (const auto& group : facts.groups) {
            auto probe = selected.probe(group.sources);
            if (!selected.released().empty())
                result.releases.push_back({group.sources, selected.released()});
            if (!needs_device || !has_host()) continue;
            if (auto d = demotion_for_group(group, demand))
                result.demotions.push_back(describe_demotion(std::move(d)));
        }
        return result;
    } else {
        auto rel = plan_releases(allowed, excluded, demand);
        return {{}, std::move(rel.releases), std::move(rel.inventory)};
    }
}

template <class Traits>
runtime::ContextStart SessionCore<Traits>::try_pending_maintenance() {
    if (!pending_maintenance) return runtime::ContextStart::Stale;
    if (operation || any_compute_active() || executor->has_pending_work())
        return runtime::ContextStart::Deferred;
    auto execution = executor->try_reserve(runtime::FrameKind::Context);
    if (!execution) return runtime::ContextStart::Deferred;
    auto migration = directory.prepare_maintenance(*pending_maintenance);
    if (!migration) {
        pending_maintenance.reset();
        return runtime::ContextStart::Stale;
    }
    operation = std::make_unique<ContextOperation>(std::move(*migration), MaintenanceOperation{},
                                                   std::move(*execution));
    pending_maintenance.reset();
    try {
        submit_context();
    } catch (...) {
        cancel_operation();
        throw;
    }
    return runtime::ContextStart::Started;
}

template <class Traits>
ContextAssessment SessionCore<Traits>::assess(const ContextDemand& demand,
                                              const ContextReleaseSet& released) const {
    return directory.assess(demand, released);
}

template <class Traits>
bool SessionCore<Traits>::releases_metadata(const ContextReleaseSet& released,
                                            const ContextAssessment& assessment) const {
    return assessment.metadata_contribution(released);
}

template <class Traits>
std::uint64_t SessionCore<Traits>::released_bytes(const ContextReleaseSet& released,
                                                  const ContextAssessment& assessment) const {
    ContextReleaseSet relevant;
    for (const auto& record : released.records) {
        if (std::any_of(assessment.placement.domains.begin(), assessment.placement.domains.end(),
                        [&](const auto& domain) { return domain.domain == record.domain; })) {
            relevant.records.push_back(record);
        }
    }
    return directory.released_bytes(relevant);
}

template <class Traits>
std::uint64_t SessionCore<Traits>::useful_release_bytes(const ContextReleaseSet& released,
                                                        const ContextAssessment& assessment) const {
    return directory.useful_release_bytes(released, assessment);
}

template <class Traits>
std::vector<std::uint64_t>
SessionCore<Traits>::release_limits(const ContextAssessment& assessment) const {
    return directory.release_limits(assessment);
}

template <class Traits>
runtime::ContextReleaseMeasure
SessionCore<Traits>::release_measure(const ContextReleaseSet& released,
                                     const ContextAssessment& assessment) const {
    return directory.release_measure(released, assessment);
}

template <class Traits>
runtime::ContextStart SessionCore<Traits>::start_maintenance(const ContextAssessment& assessment) {
    if (operation || pending_maintenance || any_compute_active() || executor->has_pending_work())
        return runtime::ContextStart::Deferred;
    const auto current = directory.assess(assessment.demand);
    if (!current.requires_maintenance()) return runtime::ContextStart::Stale;
    pending_maintenance = current;
    const auto started  = try_pending_maintenance();
    if (started == runtime::ContextStart::Deferred) pending_maintenance.reset();
    return started;
}

template <class Traits>
std::size_t
SessionCore<Traits>::host_bytes_released(std::span<const CheckpointHandle> records) const {
    if constexpr (Traits::kSupportsHostDemotion)
        return directory.released_bytes(
            footprint(records, true).replicas(context::ContextMemory::Host));
    else
        return 0;
}

template <class Traits>
context::RecoveryEvaluation<>
SessionCore<Traits>::evaluate_recovery(std::span<const CheckpointHandle> advertised) const {
    recovery_index.synchronize(context::RecoveryStoreView{checkpoints, prefixes});
    return recovery_index.evaluate(advertised);
}

template <class Traits>
CheckpointSummary SessionCore<Traits>::checkpoint_summary(CheckpointHandle h) const {
    CheckpointSummary result;
    static_cast<CheckpointMetadata&>(result) = checkpoint_metadata(h);
    result.key                               = checkpoint_key(h);
    return result;
}

template <class Traits>
runtime::ContextStart
SessionCore<Traits>::start_demote(const ContextDemotion& quote,
                                  std::span<const CheckpointHandle> victims) {
    if constexpr (Traits::kSupportsHostDemotion) {
        if (operation || !quote.impl || quote.impl->owner != this || !has_host() ||
            quote.sources != quote.impl->records || !valid_demotion(*quote.impl)) {
            return runtime::ContextStart::Stale;
        }
        const auto current = describe_demotion(quote.impl);
        if (current.host_bytes != quote.host_bytes || current.released != quote.released)
            return runtime::ContextStart::Stale;
        for (const auto victim : victims) {
            if (!checkpoints.erasable(victim) ||
                std::find(quote.sources.begin(), quote.sources.end(), victim) !=
                    quote.sources.end())
                return runtime::ContextStart::Stale;
        }
        ContextDemand demand;
        const auto target_ids = demand.add_host(host_requirements(*quote.impl));
        const auto placement  = directory.assess(demand, footprint(victims, true));
        if (!placement.feasible()) return runtime::ContextStart::Stale;
        if (placement.requires_maintenance() && executor->has_pending_work())
            return runtime::ContextStart::Deferred;
        auto execution = executor->try_reserve(runtime::FrameKind::Context);
        if (!execution) return runtime::ContextStart::Deferred;
        DemoteOperation action{quote.impl, {}, target_ids};
        action.sources.reserve(quote.sources.size());
        for (const auto source : quote.sources) action.sources.push_back(checkpoints.lease(source));
        for (const auto victim : victims) {
            if (!checkpoints.erase(victim))
                throw std::logic_error("Prepared Host victim changed before demotion");
        }
        auto reserved = directory.reserve(demand);
        if (!reserved.reservation)
            throw std::logic_error("Prepared Host placement changed before demotion");
        try {
            if (!reserved.reservation->ready()) {
                auto maintenance = directory.prepare_maintenance(std::move(*reserved.reservation),
                                                                 reserved.assessment);
                operation        = std::make_unique<ContextOperation>(
                    std::move(maintenance), std::move(action), std::move(*execution));
                operation->preparing_resources = true;
            } else {
                operation = std::make_unique<ContextOperation>(directory, std::move(action),
                                                               std::move(*execution));
                if (!prepare_demotion(operation->migration, *quote.impl, *reserved.reservation,
                                      target_ids)) {
                    throw std::logic_error("Prepared demotion lost its destination");
                }
            }
            submit_context();
            return runtime::ContextStart::Started;
        } catch (...) {
            cancel_operation();
            throw;
        }
    } else {
        (void)quote;
        (void)victims;
        throw std::invalid_argument(std::string(Traits::kModelName) +
                                    " Context has no Host demotion");
    }
}

template <class Traits>
HostRequirement
SessionCore<Traits>::demotion_host_requirements(const ContextDemotion& quote) const {
    if constexpr (Traits::kSupportsHostDemotion) {
        if (!quote.impl || quote.impl->owner != this)
            throw std::invalid_argument("Demotion quote belongs to another Session");
        return host_requirements(*quote.impl);
    } else {
        (void)quote;
        throw std::invalid_argument(std::string(Traits::kModelName) +
                                    " Context has no Host demotion");
    }
}

template <class Traits>
std::size_t SessionCore<Traits>::host_write_bytes(const HostRequirement& write) const {
    return directory.host_write_bytes(write);
}

template <class Traits>
ContextDemotion
SessionCore<Traits>::combine_demotions(std::span<const ContextDemotion> quotes) const {
    if constexpr (Traits::kSupportsHostDemotion) {
        auto d   = std::make_shared<DemotionPlan>();
        d->owner = this;
        ContextDemotion result;
        std::unordered_set<std::uint32_t> images;
        std::array<std::unordered_set<std::uint32_t>, 2> pages;
        for (const auto& quote : quotes) {
            if (!quote.impl || quote.impl->owner != this)
                throw std::invalid_argument("demotion quote belongs to another session");
            const auto& part = *quote.impl;
            for (const auto source : part.records)
                if (std::find(d->records.begin(), d->records.end(), source) == d->records.end())
                    d->records.push_back(source);
            for (std::size_t i = 0; i < part.images.size(); ++i) {
                if (!images.insert(part.images[i].index).second)
                    throw std::invalid_argument("demotion batch contains overlapping State records");
                d->images.push_back(part.images[i]);
                d->image_epochs.push_back(part.image_epochs[i]);
            }
            for (std::uint32_t pool = 0; pool < directory.pool_count(); ++pool)
                for (std::size_t i = 0; i < part.pages[pool].size(); ++i) {
                    const auto page = part.pages[pool][i];
                    if (!pages[pool].insert(page.index).second)
                        throw std::invalid_argument(
                            "demotion batch contains overlapping KV records");
                    d->pages[pool].push_back(page);
                    d->page_versions[pool].push_back(part.page_versions[pool][i]);
                }
            result.host_bytes += quote.host_bytes;
            result.released.merge(quote.released);
        }
        result.sources = d->records;
        result.impl    = std::move(d);
        return result;
    } else {
        if (!quotes.empty())
            throw std::invalid_argument(std::string(Traits::kModelName) +
                                        " Context has no Host demotion");
        return {};
    }
}

template <class Traits>
ContextDemand SessionCore<Traits>::host_demand(const HostRequirement& write) const {
    return directory.host_demand(write);
}

template <class Traits>
bool SessionCore<Traits>::can_place_host(const HostRequirement& write,
                                         const ContextReleaseSet& released) const {
    return directory.plan_host(write, released).feasible();
}

template <class Traits>
std::size_t SessionCore<Traits>::release_redundant_host(std::span<const CheckpointHandle> excluded,
                                                        std::optional<SequenceHandle> keep) {
    if constexpr (Traits::kSupportsHostDemotion) {
        if (!has_host()) return 0;
        const auto protected_images = checkpoint_images(excluded);
        std::vector<CheckpointHandle> all;
        for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
            const auto h = checkpoints.handle(i);
            if (checkpoints.valid(h)) all.push_back(h);
        }
        std::size_t released = 0;
        for (const auto image : checkpoint_images(all)) {
            if (std::find(protected_images.begin(), protected_images.end(), image) !=
                    protected_images.end() ||
                (keep && valid(*keep) && sequence(*keep).continuation.image == image))
                continue;
            const auto recs =
                directory.state_release(image).replicas(context::ContextMemory::Host);
            const auto bytes = directory.released_bytes(recs);
            if (directory.states().drop_host_replica(image)) released += bytes;
        }
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
            const auto protected_pages = checkpoint_pages(excluded, pool);
            auto& pages                = directory.pool(pool).pages();
            for (const auto page : checkpoint_pages(all, pool)) {
                if (std::find(protected_pages.begin(), protected_pages.end(), page) !=
                    protected_pages.end())
                    continue;
                const auto recs = pages.records(page, context::ContextMemory::Host);
                for (const auto& record : recs) {
                    const auto size = directory.records()
                                          .pool(record.domain)
                                          .resolve(record.allocation)
                                          .bytes;
                    if (pages.drop_host_replica(page, record.domain.rank)) released += size;
                }
            }
        }
        return released;
    } else {
        (void)excluded;
        (void)keep;
        return 0;
    }
}

template <class Traits>
context::MetadataBudget& SessionCore<Traits>::recovery_budget() const {
    return recovery_metadata.budget();
}

template <class Traits>
std::vector<typename SessionCore<Traits>::RecoveryPoint>
SessionCore<Traits>::recovery_points(const ContextReleaseSet& removed_device,
                                     std::span<const CheckpointHandle> selected) const {
    if constexpr (!Traits::kSupportsHostDemotion) {
        if (!removed_device.empty())
            throw std::invalid_argument(std::string(Traits::kModelName) + " has no Host demotion");
    }
    std::vector<RecoveryPoint> result;
    const auto append_point = [&](CheckpointHandle h) {
        if (!checkpoints.valid(h)) return;
        const auto& record = checkpoints.at(h);
        runtime::RecoveryDescription value;
        value.restores.reserve(placements_.size());
        value.placement = Traits::placement_of(record.snapshot.continuation().metadata);
        value.prefix    = record.snapshot.input_prefix().id();
        value.frontier  = record.frontier();
        value.work      = record.recovery_work_cache.lock();
        if (!value.work) {
            value.work = context::recovery_work(recovery_budget(), prefixes, value.prefix,
                                                shape.prefill_chunk, plan.vision_max_features);
            record.recovery_work_cache = value.work;
        }
        if constexpr (Traits::kSupportsHostDemotion) {
            value.restores.push_back({value.placement,
                                      record.snapshot.restore_requirements(directory, removed_device),
                                      record.snapshot.replay_requirements(directory)});
        } else {
            for (auto target : placements_) {
                auto transfers = target == value.placement
                                     ? record.snapshot.restore_requirements(directory)
                                     : conversion_requirements(record.snapshot, target.value);
                if (target == value.placement)
                    Traits::append_fork_state_transfers(plan, transfers);
                auto replay = target == value.placement
                                  ? record.snapshot.replay_requirements(directory)
                                  : std::vector<runtime::ContextTransferRequirement>{};
                value.restores.push_back({target, std::move(transfers), std::move(replay)});
            }
        }
        result.push_back({h, context::recovery_description(recovery_budget(), std::move(value))});
    };
    if (!selected.empty()) {
        result.reserve(selected.size());
        for (const auto h : selected) append_point(h);
        return result;
    }
    for (std::uint32_t i = 0; i < checkpoints.size(); ++i) append_point(checkpoints.handle(i));
    return result;
}

template <class Traits>
std::shared_ptr<const runtime::RecoveryDescription>
SessionCore<Traits>::recovery_target(const RequestBasePlan& base, std::uint32_t f,
                                     runtime::PlacementId target,
                                     runtime::CaptureStorage storage) const {
    if (!base.raw() || !f || f > base.summary().prompt_tokens ||
        target.value >= placements_.size() ||
        (!Traits::kSupportsHostDemotion && storage == runtime::CaptureStorage::Host))
        throw std::invalid_argument(std::string("invalid ") + Traits::kModelName +
                                    " recovery target");
    runtime::RecoveryDescription value;
    value.placement = target;
    value.frontier  = f;
    value.prefix    = base.raw()->query.endpoint(f);
    value.work      = context::recovery_work(recovery_budget(), f, base.raw()->media,
                                             shape.prefill_chunk, plan.vision_max_features);
    value.restores.push_back({target, {}});
    if constexpr (Traits::kSupportsHostDemotion) {
        if (storage == runtime::CaptureStorage::Host) {
            for (const auto& part : plan.context.state.layouts.front().parts) {
                runtime::ContextTransferRequirement transfer;
                transfer.direction   = runtime::ContextTransferDirection::HostToDevice;
                transfer.rank        = part.rank;
                transfer.image_count = 1;
                transfer.work        = {part.image_bytes, 1};
                value.restores.back().transfers.push_back(transfer);
            }
        }
    } else {
        Traits::append_fork_state_transfers(plan, value.restores.back().transfers);
    }
    return context::recovery_description(recovery_budget(), std::move(value));
}

template <class Traits>
runtime::PauseCostQuote
SessionCore<Traits>::pause_cost(SequenceHandle h, const PauseOption& option,
                                std::span<const CheckpointHandle> sources,
                                std::span<const CheckpointHandle> victims) const {
    const auto& s  = sequence(h);
    const auto end = s.phase == Phase::Replay ? s.replay_target
                                              : s.continuation.metadata.main_frontier;
    const auto work = [&](std::uint32_t begin) {
        return s.request->remaining_work(begin, end, shape.prefill_chunk, plan.vision_max_features);
    };
    runtime::PauseCostQuote quote;
    quote.work = context::maintenance_work(directory.assess(option.demand, footprint(victims, true)));
    if (option.action.kind == runtime::PauseKind::ReleaseAndReplay) {
        context::PrefixQuery query(prefixes, s.request->domain,
                                   s.request->identity_view(s.ledger.view()));
        quote.recovery.push_back({work(0), {}});
        for (auto source : sources) {
            if (!checkpoints.valid(source)) continue;
            const auto& c = checkpoints.at(source);
            if (c.frontier() > end ||
                prefixes.domain(c.snapshot.input_prefix().id()) != s.request->domain ||
                !query.matches(c.snapshot.input_prefix().id()))
                continue;
            const auto points = recovery_points({}, {&source, 1});
            for (const auto& restore : points.front().description->restores)
                if (restore.placement == Traits::placement_of(s.continuation.metadata)) {
                    auto transfers = restore.transfers;
                    if (c.frontier() < end)
                        transfers.insert(transfers.end(), restore.replay_transfers.begin(),
                                         restore.replay_transfers.end());
                    quote.recovery.push_back({work(c.frontier()), std::move(transfers)});
                }
        }
    } else {
        if constexpr (Traits::kSupportsPlacementConversion) {
            if (option.action.kind == runtime::PauseKind::Relocate) {
                std::vector<std::uint32_t> frontiers;
                for (std::uint32_t pool = 0; pool < pool_count(); ++pool)
                    frontiers.push_back(Traits::pool_frontier(s.continuation.metadata, pool));
                auto copies = conversion_requirements(
                    Traits::placement_of(s.continuation.metadata).value,
                    option.action.placement.value, frontiers);
                quote.work.insert(quote.work.end(), copies.begin(), copies.end());
            }
        }
        if constexpr (Traits::kSupportsHostDemotion) {
            runtime::RecoveryRouteWork route{work(s.continuation.metadata.main_frontier), {}};
            if (option.host_write) {
                auto copies = context::host_write_work(directory, *option.host_write);
                quote.work.insert(quote.work.end(), copies.begin(), copies.end());
                std::vector<context::HistoryId> histories;
                for (std::uint32_t pool = 0; pool < pool_count(); ++pool)
                    histories.push_back(s.histories[pool].handle());
                route.transfers = context::pause_restore_work(directory, s.continuation.image,
                                                              histories, option.released);
            }
            quote.recovery.push_back(std::move(route));
        } else {
            runtime::RecoveryRouteWork route{work(s.continuation.metadata.main_frontier), {}};
            if (option.action.kind == runtime::PauseKind::KeepDevice &&
                !directory.states().can_recover_exclusively(
                    s.continuation.image,
                    context::retired_state_references(checkpoints, s.continuation.image, victims),
                    1, s.write_destination)) {
                Traits::append_fork_state_transfers(plan, route.transfers);
            }
            quote.recovery.push_back(std::move(route));
        }
    }
    return quote;
}

template <class Traits>
runtime::CaptureCostQuote SessionCore<Traits>::capture_cost(SequenceHandle h,
                                                            std::uint32_t frontier,
                                                            runtime::CaptureStorage storage) const {
    const auto& s = sequence(h);
    runtime::CaptureCostQuote quote;
    if constexpr (Traits::kSupportsHostDemotion) {
        const bool host = storage == runtime::CaptureStorage::Host ||
                          (storage == runtime::CaptureStorage::Automatic && s.capture &&
                           s.capture->host.has_value());
        quote.retained =
            recovery_target(RequestBasePlan(s.request), frontier,
                            Traits::placement_of(s.continuation.metadata),
                            host ? runtime::CaptureStorage::Host : runtime::CaptureStorage::Device);
        quote.work = quote.retained->restores.front().transfers;
        for (auto& transfer : quote.work)
            transfer.direction = runtime::ContextTransferDirection::DeviceToHost;
    } else {
        quote.retained = recovery_target(RequestBasePlan(s.request), frontier,
                                         Traits::placement_of(s.continuation.metadata), storage);
        quote.work     = quote.retained->restores.front().transfers;
    }
    return quote;
}

template <class Traits>
std::vector<runtime::ContextTransferRequirement>
SessionCore<Traits>::maintenance_work(const ContextAssessment& assessment) const {
    return context::maintenance_work(assessment);
}

template <class Traits>
std::vector<runtime::ContextTransferRequirement>
SessionCore<Traits>::demotion_work(const ContextDemotion& quote,
                                   std::span<const CheckpointHandle> victims) const {
    if constexpr (Traits::kSupportsHostDemotion) {
        if (!quote.impl || quote.impl->owner != this)
            throw std::invalid_argument("demotion quote belongs to another session");
        auto work  = context::demotion_work(directory, quote.released);
        auto moves = context::maintenance_work(directory.assess(
            host_demand(demotion_host_requirements(quote)), footprint(victims, true)));
        work.insert(work.end(), moves.begin(), moves.end());
        return work;
    } else {
        (void)quote;
        (void)victims;
        throw std::invalid_argument(std::string(Traits::kModelName) + " has no Host demotion");
    }
}

} // namespace ninfer::models::session
