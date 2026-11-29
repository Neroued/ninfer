#pragma once

namespace ninfer::models::session {

template <class Traits>
bool SessionCore<Traits>::has_host() const noexcept {
    if constexpr (!Traits::kSupportsHostDemotion) {
        return false;
    } else {
        const auto ranks = directory.records().ranks();
        return std::any_of(ranks.begin(), ranks.end(),
                           [](const auto& rank) { return rank.host_bytes != 0; });
    }
}

template <class Traits>
void SessionCore<Traits>::seal_demotion(DemotionPlan& d) const {
    if constexpr (Traits::kSupportsHostDemotion) {
        for (const auto image : d.images)
            d.image_epochs.push_back(directory.states().content_epoch(image));
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
            const auto& pages = directory.pool(pool).pages();
            for (const auto page : d.pages[pool])
                d.page_versions[pool].push_back(
                    {pages.content_epoch(page), pages.committed_columns(page)});
        }
    }
}

template <class Traits>
bool SessionCore<Traits>::valid_demotion(const DemotionPlan& d) const {
    if constexpr (!Traits::kSupportsHostDemotion) {
        (void)d;
        return false;
    } else {
        for (const auto h : d.records)
            if (!checkpoints.erasable(h)) return false;
        std::vector<context::ReclaimPool> reclaim_pools;
        for (std::uint16_t i = 0; i < directory.pool_count(); ++i) {
            const auto& pool = directory.pool(i);
            reclaim_pools.push_back({&pool.histories(), &pool.pages()});
        }
        const context::PhysicalReclaim facts(checkpoints, directory, reclaim_pools, d.records, {});
        std::unordered_set<std::uint32_t> images;
        std::array<std::unordered_set<std::uint32_t>, 2> pages;
        for (const auto& group : facts.groups) {
            for (const auto image : group.states) images.insert(image.index);
            for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool)
                for (const auto& page : group.pages[pool]) pages[pool].insert(page.handle.index);
        }
        const auto& states = directory.states();
        if (d.images.size() != d.image_epochs.size()) return false;
        for (std::size_t i = 0; i < d.images.size(); ++i) {
            const auto image = d.images[i];
            if (!states.valid(image) || !images.contains(image.index) ||
                !states.device_resident(image) ||
                states.content_epoch(image) != d.image_epochs[i] ||
                states.role(image) != context::StateRole::CheckpointImmutable ||
                !states.can_release_after_checkpoint_references(
                    image, states.checkpoint_references(image)))
                return false;
        }
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
            const auto& store = directory.pool(pool).pages();
            if (d.pages[pool].size() != d.page_versions[pool].size()) return false;
            for (std::size_t i = 0; i < d.pages[pool].size(); ++i) {
                const auto page    = d.pages[pool][i];
                const auto version = d.page_versions[pool][i];
                if (!store.valid(page) || !pages[pool].contains(page.index) ||
                    !store.device_resident(page) || !store.can_pin_source(page) ||
                    store.source_pins(page) || store.active_history_references(page) ||
                    store.content_epoch(page) != version.epoch ||
                    store.committed_columns(page) != version.columns)
                    return false;
            }
        }
        return true;
    }
}

template <class Traits>
std::shared_ptr<DemotionPlan>
SessionCore<Traits>::demotion_for_group(const context::PhysicalReclaim::Group& group,
                                        const ContextDemand& demand) const {
    if constexpr (!Traits::kSupportsHostDemotion) {
        (void)group;
        (void)demand;
        return {};
    } else {
        struct Candidate {
            Image image;
            context::PageId page;
            ContextReleaseSet released;
            std::size_t copy_bytes = 0;
        };
        std::vector<Candidate> candidates;
        const auto& states = directory.states();
        for (const auto image : group.states) {
            if (states.role(image) != context::StateRole::CheckpointImmutable ||
                !states.can_release_after_checkpoint_references(
                    image, states.checkpoint_references(image)))
                continue;
            auto released = directory.state_release(image).replicas(context::ContextMemory::Device);
            const auto bytes =
                states.host_resident(image) ? 0 : directory.released_bytes(released);
            candidates.push_back({image, {}, std::move(released), bytes});
        }
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
            const auto& pages = directory.pool(pool).pages();
            for (const auto& item : group.pages[pool]) {
                const auto page = item.handle;
                if (!pages.device_resident(page) || pages.source_pins(page) ||
                    pages.active_history_references(page) || !pages.can_pin_source(page))
                    continue;
                auto released =
                    directory.page_release(page).replicas(context::ContextMemory::Device);
                const auto bytes =
                    pages.host_replica_current(page) ? 0 : directory.released_bytes(released);
                candidates.push_back({{}, page, std::move(released), bytes});
            }
        }
        if (candidates.empty()) return {};
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const auto& l, const auto& r) { return l.copy_bytes < r.copy_bytes; });
        ContextReleaseSet released;
        std::vector<std::size_t> ends{0};
        for (const auto& candidate : candidates) {
            released.records.insert(released.records.end(), candidate.released.records.begin(),
                                    candidate.released.records.end());
            ends.push_back(released.records.size());
        }
        std::size_t count = candidates.size();
        if (directory.assess(demand, released).feasible()) {
            std::size_t low = 1, high = count;
            while (low < high) {
                const auto middle = low + (high - low) / 2;
                ContextReleaseSet prefix;
                prefix.records.assign(released.records.begin(),
                                      released.records.begin() + ends[middle]);
                if (directory.assess(demand, prefix).feasible())
                    high = middle;
                else
                    low = middle + 1;
            }
            count = low;
        }
        auto d     = std::make_shared<DemotionPlan>();
        d->owner   = this;
        d->records = group.sources;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& candidate = candidates[i];
            if (candidate.image.valid())
                d->images.push_back(candidate.image);
            else
                d->pages[candidate.page.pool_id].push_back(candidate.page);
        }
        seal_demotion(*d);
        return d;
    }
}

template <class Traits>
std::shared_ptr<DemotionPlan>
SessionCore<Traits>::demotion(std::span<const CheckpointHandle> records) const {
    if constexpr (!Traits::kSupportsHostDemotion) {
        (void)records;
        return {};
    } else {
        if (!has_host()) return {};
        auto d   = std::make_shared<DemotionPlan>();
        d->owner = this;
        for (const auto h : records)
            if (checkpoints.valid(h) &&
                std::find(d->records.begin(), d->records.end(), h) == d->records.end())
                d->records.push_back(h);
        for (const auto image : checkpoint_images(d->records))
            if (directory.states().device_resident(image) && !directory.states().source_pins(image))
                d->images.push_back(image);
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
            const auto& pages = directory.pool(pool).pages();
            for (const auto page : checkpoint_pages(d->records, pool))
                if (pages.device_resident(page) && !pages.source_pins(page) &&
                    !pages.active_history_references(page))
                    d->pages[pool].push_back(page);
        }
        seal_demotion(*d);
        return d->empty() ? nullptr : d;
    }
}

template <class Traits>
ContextDemotion
SessionCore<Traits>::describe_demotion(std::shared_ptr<const DemotionPlan> d) const {
    ContextDemotion result;
    if constexpr (Traits::kSupportsHostDemotion) {
        result.sources = d->records;
        for (const auto image : d->images)
            result.released.merge(
                directory.state_release(image).replicas(context::ContextMemory::Device));
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
            for (const auto page : d->pages[pool]) {
                const auto recs =
                    directory.page_release(page).replicas(context::ContextMemory::Device);
                result.released.records.insert(result.released.records.end(), recs.records.begin(),
                                               recs.records.end());
            }
        }
        result.released.normalize();
        result.host_bytes = directory.host_write_bytes(host_requirements(*d));
        result.impl       = std::move(d);
    } else {
        (void)d;
    }
    return result;
}

template <class Traits>
context::HostWriteRequirements SessionCore<Traits>::host_requirements(const DemotionPlan& d) const {
    context::HostWriteRequirements write;
    if constexpr (Traits::kSupportsHostDemotion) {
        write.kv_pages.resize(directory.pool_count());
        for (const auto image : d.images)
            write.state_images += !directory.states().host_resident(image);
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool)
            for (const auto page : d.pages[pool])
                write.kv_pages[pool] += !directory.pool(pool).pages().host_replica_current(page);
    } else {
        (void)d;
    }
    return write;
}

template <class Traits>
bool SessionCore<Traits>::prepare_demotion(context::ContextTransaction& migration,
                                           const DemotionPlan& d,
                                           context::ContextReservation& targets,
                                           const context::HostDemandIds& target_ids) {
    if constexpr (!Traits::kSupportsHostDemotion) {
        (void)migration;
        (void)d;
        (void)targets;
        (void)target_ids;
        return false;
    } else {
        std::vector<Image> redundant;
        auto state_targets =
            target_ids.state.valid() ? targets.take(target_ids.state) : context::RecordReservation{};
        for (const auto image : d.images) {
            auto& states = directory.states();
            if (!states.valid(image) || !states.device_resident(image) || states.source_pins(image))
                return false;
            if (states.host_resident(image))
                redundant.push_back(image);
            else {
                auto transfer = states.reserve_device_to_host(image, state_targets.split(1));
                if (!transfer) return false;
                migration.add_state_copy(std::move(*transfer), false);
            }
        }
        std::array<std::vector<context::PageId>, 2> redundant_pages;
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
            auto& store = directory.pool(pool).pages();
            std::vector<context::PageId> pages;
            for (const auto page : d.pages[pool]) {
                if (!store.valid(page) || !store.device_resident(page) || store.source_pins(page) ||
                    store.active_history_references(page))
                    return false;
                if (store.host_replica_current(page))
                    redundant_pages[pool].push_back(page);
                else
                    pages.push_back(page);
            }
            if (!pages.empty())
                migration.add_backups(pool, pages, targets.take(target_ids.histories.at(pool)),
                                      true);
        }
        for (const auto image : redundant)
            if (!directory.states().drop_device_replica(image))
                throw std::logic_error("State demotion lost exclusivity");
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool)
            for (const auto page : redundant_pages[pool])
                if (!directory.pool(pool).pages().drop_device_replica(page))
                    throw std::logic_error("KV demotion lost exclusivity");
        return true;
    }
}

template <class Traits>
void SessionCore<Traits>::append_host_pause_option(const Sequence& s,
                                                   const ContextReleaseSet& preparation_release,
                                                   bool abort_writer,
                                                   std::vector<PauseOption>& result) const {
    if constexpr (Traits::kSupportsHostDemotion) {
        const bool host_enabled = std::any_of(
            plan.context.ranks.begin(), plan.context.ranks.end(),
            [](const auto& rank) { return rank.host_bytes != 0; });
        if (!host_enabled) return;
        const auto& states = directory.states();
        const auto image   = s.continuation.image;
        ContextDemand checkpoint_demand;
        for (std::uint32_t pool = 0; pool < pool_count(); ++pool)
            checkpoint_demand.add_growth(directory.pool(pool).histories(),
                                         s.histories[pool].handle(), 0);
        HostRequirement write;
        write.state_images  = states.host_resident(image) ? 0 : 1;
        write.state_variant = states.variant(image);
        write.kv_pages.resize(pool_count());
        ContextReleaseSet released = preparation_release;
        if (states.source_pins(image) == static_cast<std::uint32_t>(abort_writer))
            released.merge(directory.state_release(image).replicas(context::ContextMemory::Device));
        for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
            const auto& storage = directory.pool(pool);
            const auto frontier = Traits::pool_frontier(s.continuation.metadata, pool);
            for (std::uint32_t i = 0; i < context::kv_pages_for_frontier(frontier); ++i) {
                const auto page = storage.histories().logical_page(s.histories[pool].handle(), i);
                if (storage.pages().active_history_references(page) > 1) continue;
                if (!storage.pages().host_replica_current(page)) ++write.kv_pages[pool];
                if (!storage.pages().source_pins(page) && storage.pages().can_pin_source(page))
                    released.merge(
                        directory.page_release(page).replicas(context::ContextMemory::Device));
            }
        }
        checkpoint_demand.add_host(write);
        result.push_back({.action     = {runtime::PauseKind::HostSnapshot, {}},
                          .demand     = std::move(checkpoint_demand),
                          .released   = std::move(released),
                          .host_write = std::move(write)});
    }
}

} // namespace ninfer::models::session
