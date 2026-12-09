#pragma once

#include "runtime/contract/recovery.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "core/math_util.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {

inline std::uint64_t add_recovery_cost(std::uint64_t a, std::uint64_t b) {
    return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

// UINT64_MAX denotes an unpriced/saturated ordering value, not an amount that can be
// subtracted to manufacture a zero loss or positive admission budget.
inline std::uint64_t recovery_cost_increase(std::uint64_t before, std::uint64_t after) {
    if (before == UINT64_MAX || after == UINT64_MAX) return UINT64_MAX;
    return after > before ? after - before : 0;
}

// Keep the finite sum and unpriced terms separate so component replacement never
// subtracts a saturated sentinel or loses a finite remainder. The finite part is a
// saturating 64-bit accumulator: priced components stay below UINT64_MAX, and the
// 128-bit sum upstream overflowed only beyond 2^64 accumulated nanoseconds.
struct RecoveryCostSum {
    std::uint64_t finite  = 0;
    std::size_t unpriced = 0;

    void add(std::uint64_t value) {
        if (value == UINT64_MAX)
            ++unpriced;
        else
            finite = add_recovery_cost(finite, value);
    }

    void replace(std::uint64_t before, std::uint64_t after) {
        if (before == UINT64_MAX)
            --unpriced;
        else
            finite -= before;
        add(after);
    }

    std::uint64_t value() const { return unpriced || finite == UINT64_MAX ? UINT64_MAX : finite; }
};

inline std::uint64_t recovery_restore_cost(const ContextMachineCostModel& costs,
                                           const RecoveryRestore& restore, bool replay = false) {
    const auto unpriced_peer = [&](const auto& work) {
        return !costs.prefill_measured && std::any_of(work.begin(), work.end(), [](const auto& r) {
            return r.peer.has_value();
        });
    };
    if (unpriced_peer(restore.transfers) || (replay && unpriced_peer(restore.replay_transfers)))
        return UINT64_MAX;
    if (!replay || restore.replay_transfers.empty())
        return price_context_transfer_requirements(costs, restore.transfers);
    auto work = restore.transfers;
    work.insert(work.end(), restore.replay_transfers.begin(), restore.replay_transfers.end());
    return price_context_transfer_requirements(costs, work);
}

// The static model is fixed for the policy lifetime. Decisions retain its compact prices,
// not repeated per-rank transfer inventories; immutable identity is shared by Native.
template <class Session>
struct RecoveryValue {
    typename Session::RecoveryAccount memory;
    PrefixId prefix;
    std::uint32_t frontier;
    std::shared_ptr<const RecoveryWork> work;
    PlacementId placement;
    std::vector<RecoveryRestoreCost> restores;

    RecoveryValue(Session& session, const RecoveryDescription& native,
                  const ContextMachineCostModel& costs)
        : memory(session.recovery_budget()), prefix(native.prefix), frontier(native.frontier),
          work(native.work), placement(native.placement) {
        static_assert(sizeof(RecoveryValue) <= kRecoveryPricedDescriptorLimit);
        memory.acquire(sizeof(*this));
        memory.reserve(restores, native.restores.size());
        for (const auto& restore : native.restores)
            restores.push_back({restore.placement, recovery_restore_cost(costs, restore),
                                recovery_restore_cost(costs, restore, true)});
    }
};

template <class Session, class Handle>
struct PricedRecoveryPoint {
    Handle handle;
    std::shared_ptr<const RecoveryValue<Session>> description;
    Handle equivalent;
    std::optional<Handle> parent;
};

template <class Session, class Handle>
struct RecoveryLedger {
    using Point = PricedRecoveryPoint<Session, Handle>;
    typename Session::RecoveryAccount memory;
    std::vector<Point> basis;
    std::vector<Handle> advertised;

    struct Effect {
        Handle handle;
        bool retired = false;
    };

    std::vector<Effect> effects;
    std::uint64_t loss_after = 0, paid_actions = 0, revision = 0;
    std::uint64_t catalog_revision = 0, residency_revision = 0;
    bool bounded_actions  = false;
    bool tracks_residency = false;
    std::optional<std::uint64_t> target_before, initial_gain;

    RecoveryLedger(Session& session, std::span<const Handle> visible,
                   const ContextMachineCostModel& costs)
        : memory(session.recovery_budget()) {
        if constexpr (requires(const Session& s) {
                          s.checkpoint_catalog_revision();
                          s.residency_revision();
                      }) {
            catalog_revision   = session.checkpoint_catalog_revision();
            residency_revision = session.residency_revision();
            tracks_residency   = true;
        }
        const auto native = session.recovery_points();
        memory.acquire(native.capacity() * sizeof(RecoveryPoint<Handle>));
        memory.reserve(basis, native.size());
        for (const auto& point : native)
            basis.push_back(
                {point.handle,
                 std::make_shared<RecoveryValue<Session>>(session, *point.description, costs),
                 point.handle,
                 {}});
        std::sort(basis.begin(), basis.end(),
                  [](const auto& a, const auto& b) { return a.handle.index < b.handle.index; });
        memory.reserve(advertised, visible.size());
        advertised.assign(visible.begin(), visible.end());
        project_relations(session);
        memory.reserve(effects, basis.size());
        memory.release(native.capacity() * sizeof(RecoveryPoint<Handle>));
    }

    void project_relations(Session& session) {
        typename Session::RecoveryAccount scratch(session.recovery_budget());
        std::vector<PrefixId> ids;
        scratch.reserve(ids, basis.size());
        for (const auto& point : basis) ids.push_back(point.description->prefix);
        const auto links = session.recovery_relations(ids);
        scratch.acquire(links.capacity() * sizeof(PrefixRelation));
        constexpr auto none = UINT32_MAX;
        const bool frozen   = std::any_of(basis.begin(), basis.end(), [](const auto& point) {
            return point.parent || point.equivalent != point.handle;
        });
        if (!frozen) {
            for (std::size_t i = 0; i < basis.size(); ++i) {
                if (links[i].representative != none)
                    basis[i].equivalent = basis[links[i].representative].handle;
                if (links[i].parent != none) basis[i].parent = basis[links[i].parent].handle;
            }
            return;
        }
        std::vector<std::uint32_t> representatives, parents;
        scratch.reserve(representatives, basis.size());
        scratch.reserve(parents, basis.size());
        parents.resize(basis.size(), none);
        for (std::uint32_t i = 0; i < basis.size(); ++i) representatives.push_back(i);
        const auto root = [&](std::uint32_t i) {
            while (representatives[i] != i) {
                representatives[i] = representatives[representatives[i]];
                i                  = representatives[i];
            }
            return i;
        };
        const auto depth = [&](auto i) { return basis[i].description->frontier; };
        const auto unite = [&](auto a, auto b) {
            a = root(a);
            b = root(b);
            if (depth(a) != depth(b)) throw std::logic_error("unequal recovery alias frontiers");
            representatives[std::max(a, b)] = std::min(a, b);
        };
        const auto index = [&](Handle h) -> std::uint32_t {
            const auto* point = find(h);
            if (!point) throw std::logic_error("missing frozen recovery relation");
            return point - basis.data();
        };
        for (std::uint32_t i = 0; i < basis.size(); ++i) {
            unite(i, index(basis[i].equivalent));
            if (links[i].representative != none) unite(i, links[i].representative);
        }

        struct Edge {
            std::uint32_t child, parent;
        };

        std::vector<Edge> edges;
        scratch.reserve(edges, 2 * basis.size());
        for (std::uint32_t i = 0; i < basis.size(); ++i) {
            if (basis[i].parent) edges.push_back({i, index(*basis[i].parent)});
            if (links[i].parent != none) edges.push_back({i, links[i].parent});
        }
        const auto order = [&](Edge a, Edge b) { return depth(a.child) < depth(b.child); };
        std::make_heap(edges.begin(), edges.end(), order);
        // Both sets are exact facts. Ancestors of one child form a chain even when an
        // old endpoint has retired. Process deepest children first so an inserted point
        // cannot sever its previously proved ancestry. Each pop enqueues at most one edge.
        while (!edges.empty()) {
            std::pop_heap(edges.begin(), edges.end(), order);
            const auto edge = edges.back();
            edges.pop_back();
            const auto child = root(edge.child), ancestor = root(edge.parent);
            if (depth(ancestor) >= depth(child))
                throw std::logic_error("invalid recovery ancestor frontier");
            if (parents[child] == none) {
                parents[child] = ancestor;
                continue;
            }
            const auto prior = root(parents[child]);
            if (prior == ancestor) continue;
            if (depth(prior) == depth(ancestor)) {
                unite(prior, ancestor);
                parents[child] = root(prior);
                continue;
            }
            const auto deeper    = depth(prior) > depth(ancestor) ? prior : ancestor;
            const auto shallower = deeper == prior ? ancestor : prior;
            parents[child]       = deeper;
            edges.push_back({deeper, shallower});
            std::push_heap(edges.begin(), edges.end(), order);
        }
        for (std::uint32_t i = 0; i < basis.size(); ++i) {
            const auto representative = root(i), parent = parents[representative];
            basis[i].equivalent = basis[representative].handle;
            basis[i].parent =
                parent == none ? std::nullopt : std::optional{basis[root(parent)].handle};
        }
    }

    const Point* find(Handle h) const {
        auto it =
            std::lower_bound(basis.begin(), basis.end(), h.index,
                             [](const auto& p, auto index) { return p.handle.index < index; });
        for (; it != basis.end() && it->handle.index == h.index; ++it)
            if (it->handle == h) return &*it;
        return nullptr;
    }

    bool contains(Handle h) const {
        auto it =
            std::lower_bound(basis.begin(), basis.end(), h.index,
                             [](const auto& p, auto index) { return p.handle.index < index; });
        for (; it != basis.end() && it->handle.index == h.index; ++it)
            if (it->handle == h) return true;
        return false;
    }

    const Effect* effect(Handle h) const {
        auto it = std::lower_bound(
            effects.begin(), effects.end(), h.index,
            [](const auto& value, auto index) { return value.handle.index < index; });
        for (; it != effects.end() && it->handle.index == h.index; ++it)
            if (it->handle == h) return &*it;
        return nullptr;
    }

    bool affected(Handle h) const { return effect(h) != nullptr; }

    bool retired(Handle h) const {
        const auto* e = effect(h);
        return e && e->retired;
    }

    // A required recovery may revoke a snapshot created by pausing another request after
    // the decision began. Its owner explicitly adds that recovery obligation before mutation.
    // Optional admission never invokes this; new cache publications remain ineligible victims.
    // Retired contents have no new identity evidence. Keep their proved relationships;
    // a new obligation with no surviving proof is priced independently.
    void include_required(Session& session, std::span<const RecoveryPoint<Handle>> points,
                          std::span<const Handle> visible, const ContextMachineCostModel& costs) {
        memory.reserve(basis, basis.size() + points.size());
        memory.reserve(advertised, advertised.size() + points.size());
        bool changed = false;
        for (const auto& point : points) {
            if (contains(point.handle)) continue;
            basis.push_back(
                {point.handle,
                 std::make_shared<RecoveryValue<Session>>(session, *point.description, costs),
                 point.handle,
                 {}});
            std::stable_sort(basis.begin(), basis.end(), [](const auto& a, const auto& b) {
                return a.handle.index < b.handle.index;
            });
            if (std::find(visible.begin(), visible.end(), point.handle) != visible.end())
                advertised.push_back(point.handle);
            changed = true;
        }
        memory.reserve(effects, basis.size());
        if (changed) {
            tracks_residency = false;
            project_relations(session);
            ++revision;
        }
    }

    void accept(std::span<const Handle> changed, std::span<const Handle> retired,
                std::uint64_t loss, std::uint64_t action, bool bounded = false) {
        for (auto h : changed)
            if (!contains(h))
                throw std::logic_error("reclaim action is outside its decision basis");
        for (auto h : changed) {
            const bool erased = std::find(retired.begin(), retired.end(), h) != retired.end();
            if (auto* prior = const_cast<Effect*>(effect(h))) {
                prior->retired |= erased;
            } else {
                const auto position = std::upper_bound(
                    effects.begin(), effects.end(), h.index,
                    [](auto index, const auto& value) { return index < value.handle.index; });
                effects.insert(position, {h, erased});
            }
        }
        loss_after   = loss;
        paid_actions = add_recovery_cost(paid_actions, action);
        bounded_actions |= bounded;
        ++revision;
    }
};

// A decision prices one fixed set of capabilities. The ledger preserves only their semantic
// relation projection and work geometry; deleted input payloads are immediately reclaimable.
// New publications participate in the next decision, never enlarge an in-flight action budget.
template <class Session, class Handle>
class RecoveryCostEvaluation {
    using Point    = RecoveryPoint<Handle>;
    using Value    = RecoveryValue<Session>;
    using Ledger   = RecoveryLedger<Session, Handle>;
    using Topology = typename Session::RecoveryTopology;
    using Core = decltype(std::declval<Topology&>().evaluate(std::span<const RecoveryHandle>{}));

    struct Entry {
        Handle handle;
        std::shared_ptr<const Value> reference, current, projected;
        std::uint64_t ref_cost              = 0;
        std::uint64_t scratch_value         = 0;
        std::uint32_t next_slot             = UINT32_MAX;
        mutable std::uint32_t removed_stamp = 0;
        std::uint32_t unavail_stamp         = 0;
        std::uint16_t placement_idx         = 0;
        bool reference_visible              = false;
        bool current_visible                = false;
        bool target                         = false;
        bool restored_reference             = false;
        bool externally_removed             = false;
        bool ref_cost_valid                 = false;
    };

    using NativeSlot = std::uint32_t;

    struct Component {
        std::vector<std::uint32_t> changed_nodes;
        std::uint64_t baseline       = 0;
        std::uint32_t max_frontier   = 0;
        std::uint32_t projected      = 0;
        std::uint32_t placement_mask = 0;
        bool has_targets             = false;
        bool changed                 = false;
        bool baseline_ready          = false;
        bool all_text                = true;
        bool may_saturate            = false;
        bool has_unpriced_ref        = false;
    };

    struct NodePlacement {
        std::uint64_t ref_local_ns  = UINT64_MAX;
        std::uint64_t ref_replay_ns = UINT64_MAX;
        bool ref_dominates          = false;
    };

    struct ParetoEntry {
        std::uint32_t frontier  = 0;
        std::uint32_t reserved_ = 0;
        std::uint64_t replay_ns = 0;
    };

    struct DfsFrame {
        std::uint32_t node       = 0;
        std::uint32_t next_child = UINT32_MAX;
        std::uint32_t undo_begin = 0;
        std::uint32_t pushed     = 0;
    };

    static_assert(sizeof(NodePlacement) <= kRecoveryEvaluationPlacementLimit);
    static_assert(sizeof(Entry) + sizeof(Component) + sizeof(PrefixRelation) + sizeof(NativeSlot) +
                      sizeof(std::uint64_t) + 8 * sizeof(std::uint32_t) + sizeof(RecoveryHandle) +
                      sizeof(DfsFrame) + 2 * sizeof(ParetoEntry) +
                      sizeof(std::pair<std::uint32_t, std::shared_ptr<const Value>>) <=
                  kRecoveryEvaluationEntryLimit);

    struct View {
        const RecoveryCostEvaluation& owner;

        const std::uint64_t& revision() const { return owner.revision_; }

        std::size_t capacity() const { return owner.entries_.size(); }

        RecoveryHandle handle(std::uint32_t i) const { return {i}; }

        bool valid(RecoveryHandle h) const { return h.index < capacity(); }

        std::uint32_t frontier(RecoveryHandle h) const { return owner.description(h).frontier; }

        const auto& relations() const { return owner.relations_; }
    };
public:
    RecoveryCostEvaluation(Session& session, std::span<const Handle> advertised, Ledger* ledger,
                           const ContextMachineCostModel& costs,
                           std::span<const Point> projected = {})
        : memory_(session.recovery_budget()), session_(session), ledger_(ledger), costs_(costs),
          view_{*this}, topology_(session.recovery_budget()) {
        const bool reuse_ledger = [&]() {
            if (!ledger || !ledger->tracks_residency || !ledger->effects.empty()) return false;
            if constexpr (requires(const Session& s) {
                              s.checkpoint_catalog_revision();
                              s.residency_revision();
                          }) {
                return ledger->catalog_revision == session.checkpoint_catalog_revision() &&
                       ledger->residency_revision == session.residency_revision();
            }
            return false;
        }();
        std::size_t temp_bytes = 0;
        if (reuse_ledger) {
            memory_.reserve(entries_, ledger->basis.size());
            for (const auto& old : ledger->basis) {
                entries_.push_back(Entry{.handle    = old.handle,
                                         .reference = old.description,
                                         .current   = old.description,
                                         .projected = old.description,
                                         .target    = true});
            }
        } else {
            auto current = session.recovery_points();
            temp_bytes   = current.capacity() * sizeof(Point);
            memory_.acquire(temp_bytes);
            const auto by_slot = [](const auto& a, const auto& b) {
                return a.handle.index < b.handle.index;
            };
            std::sort(current.begin(), current.end(), by_slot);
            memory_.reserve(entries_, current.size() + (ledger ? ledger->basis.size() : 0));
            for (auto& point : current) {
                if (ledger && !ledger->contains(point.handle)) continue;
                auto value = std::make_shared<Value>(session, *point.description, costs);
                Entry entry{.handle    = point.handle,
                            .reference = value,
                            .current   = value,
                            .projected = value,
                            .target    = !ledger};
                if (ledger) {
                    auto old = std::lower_bound(ledger->basis.begin(), ledger->basis.end(), point,
                                                by_slot);
                    while (old != ledger->basis.end() && old->handle.index == point.handle.index &&
                           old->handle != point.handle)
                        ++old;
                    entry.target = old != ledger->basis.end() && old->handle == point.handle;
                    if (entry.target && ledger->affected(point.handle)) {
                        entry.reference          = old->description;
                        entry.restored_reference = true;
                    }
                }
                entries_.push_back(std::move(entry));
            }
            if (ledger)
                for (const auto& old : ledger->basis) {
                    const auto live =
                        std::lower_bound(current.begin(), current.end(), old, by_slot);
                    if (live != current.end() && live->handle == old.handle) continue;
                    // External deletion is absent from both source views. Its identity remains
                    // a scoring target; only our own deletion restores a reference source.
                    const bool ours = ledger->retired(old.handle);
                    entries_.push_back(Entry{.handle             = old.handle,
                                             .reference          = old.description,
                                             .target             = true,
                                             .restored_reference = ours,
                                             .externally_removed = !ours});
                }
            memory_.release(temp_bytes);
        }
        for (const auto& entry : entries_)
            native_capacity_ = std::max<std::size_t>(native_capacity_, entry.handle.index + 1);
        memory_.reserve(native_slots_, native_capacity_);
        native_slots_.resize(native_capacity_, UINT32_MAX);
        for (std::uint32_t i = 0; i < entries_.size(); ++i) {
            auto& slot            = native_slots_[entries_[i].handle.index];
            entries_[i].next_slot = slot;
            slot                  = i;
        }
        for (auto h : advertised)
            if (const auto id = find(h)) {
                auto& entry           = entries_[id->index];
                entry.current_visible = true;
                if (!entry.restored_reference && !entry.externally_removed)
                    entry.reference_visible = true;
            }
        if (ledger)
            for (auto h : ledger->advertised)
                if (const auto id = find(h); id && entries_[id->index].restored_reference)
                    entries_[id->index].reference_visible = true;
        for (const auto& point : projected)
            if (const auto id = find(point.handle); id && entries_[id->index].current) {
                entries_[id->index].projected =
                    std::make_shared<Value>(session, *point.description, costs);
                has_projection_ = true;
            }
        memory_.reserve(relations_, entries_.size());
        if (ledger) {
            relations_.resize(entries_.size());
            for (std::uint32_t i = 0; i < entries_.size(); ++i) {
                const auto* point = ledger->find(entries_[i].handle);
                if (!point) throw std::logic_error("recovery point is outside decision topology");
                relations_[i].representative = require(point->equivalent).index;
                relations_[i].parent = point->parent ? require(*point->parent).index : UINT32_MAX;
            }
        } else {
            std::vector<PrefixId> ids;
            ids.reserve(entries_.size());
            for (std::uint32_t i = 0; i < entries_.size(); ++i)
                ids.push_back(description({i}).prefix);
            relations_ = session.recovery_relations(ids);
        }
        topology_.synchronize(view_);
        core_.emplace(topology_.evaluate({}));
        const auto nodes = core_->node_count();
        memory_.reserve(components_, nodes);
        components_.resize(nodes);
        memory_.reserve(projected_nodes_, entries_.size());
        for (std::uint32_t i = 0; i < entries_.size(); ++i) {
            auto& entry        = entries_[i];
            const auto node    = core_->node_of({i});
            const auto comp_id = core_->node_component(node);
            auto& group        = components_[comp_id];
            const auto& desc   = description({i});
            group.max_frontier = std::max(group.max_frontier, desc.frontier);
            if (!desc.work || !desc.work->text_chunk().has_value()) group.all_text = false;
            const bool changed = (entry.current != entry.reference ||
                                  entry.current_visible != entry.reference_visible) &&
                                 !entry.externally_removed;
            if (changed) {
                group.changed = true;
                group.changed_nodes.push_back(node);
            }
            if (entry.current != entry.projected) {
                ++group.projected;
                projected_nodes_.push_back(node);
            }
            if (entry.target) {
                group.has_targets    = true;
                const auto placement = desc.placement;
                auto it              = std::find(placements_.begin(), placements_.end(), placement);
                std::size_t p_idx    = 0;
                if (it == placements_.end()) {
                    p_idx = placements_.size();
                    placements_.push_back(placement);
                } else {
                    p_idx = static_cast<std::size_t>(it - placements_.begin());
                }
                entry.placement_idx = static_cast<std::uint16_t>(p_idx);
                if (p_idx < 32) group.placement_mask |= (1U << p_idx);
            }
        }
        memory_.acquire(placements_.capacity() * sizeof(PlacementId));
        for (auto& group : components_) {
            if (!group.changed_nodes.empty()) {
                std::sort(group.changed_nodes.begin(), group.changed_nodes.end());
                group.changed_nodes.erase(
                    std::unique(group.changed_nodes.begin(), group.changed_nodes.end()),
                    group.changed_nodes.end());
                memory_.acquire(group.changed_nodes.capacity() * sizeof(std::uint32_t));
            }
            if (group.has_targets && group.max_frontier > 0) {
                const auto check_work = make_prefill_work(0, group.max_frontier, 0, 0, 1);
                group.may_saturate =
                    costs_.prefill_ns(check_work) == UINT64_MAX ||
                    (!group.all_text && (costs_.prefill.vision_item_ns >= (1ULL << 48) ||
                                         costs_.prefill.vision_patch_ns_q32 >= (1ULL << 48)));
            }
        }
        memory_.reserve(component_stamps_, nodes);
        component_stamps_.resize(nodes);
        memory_.reserve(dirty_components_, nodes);
        memory_.reserve(projected_components_, nodes);
        memory_.reserve(node_mod_stamps_, nodes);
        node_mod_stamps_.resize(nodes);
        memory_.reserve(modified_nodes_, nodes);
        memory_.reserve(modified_roots_, nodes);
        memory_.reserve(anc_chain_, nodes);
        memory_.reserve(touched_handles_, entries_.size());
        memory_.reserve(dfs_stack_, nodes);
        memory_.reserve(pareto_, nodes);
        memory_.reserve(pareto_undo_, nodes);
        if (!placements_.empty()) {
            const auto np_count = nodes * placements_.size();
            memory_.reserve(node_placements_, np_count);
            node_placements_.resize(np_count);
        }
        for (std::uint32_t c = 0; c < components_.size(); ++c) {
            auto& component = components_[c];
            if (component.projected) projected_components_.push_back(c);
            component.baseline = component_loss(component, {}, {}, Mode::Current);
            baseline_sum_.add(component.baseline);
        }
        baseline_ = baseline_sum_.value();
        if (ledger_) ledger_->loss_after = baseline_;
    }

    bool contains(Handle h) const { return find(h).has_value(); }

    std::uint32_t frontier(Handle h) const { return description(require(h)).frontier; }

    std::uint32_t component(Handle h) const { return core_->component(require(h)); }

    std::size_t capacity() const { return native_capacity_; }

    std::size_t component_capacity() const { return components_.size(); }

    bool prefix(Handle a, Handle b) const { return core_->prefix(require(a), require(b)); }

    class Projection {
    public:
        Projection(RecoveryCostEvaluation& owner, std::span<const Point> points)
            : owner_(&owner), prior_projected_nodes_(owner.projected_nodes_.size()) {
            if (owner.has_projection_) throw std::logic_error("nested recovery projection");
            owner.memory_.reserve(prior_, points.size());
            for (const auto& point : points) {
                const auto id = owner.find(point.handle);
                if (!id) continue;
                auto& entry = owner.entries_[id->index];
                prior_.emplace_back(id->index, entry.projected);
                entry.projected =
                    std::make_shared<Value>(owner.session_, *point.description, owner.costs_);
                const auto node = owner.core_->node_of(*id);
                const auto c    = owner.core_->node_component(node);
                if (!owner.components_[c].projected++) owner.projected_components_.push_back(c);
                if (std::find(owner.projected_nodes_.begin(), owner.projected_nodes_.end(), node) ==
                        owner.projected_nodes_.end() &&
                    owner.projected_nodes_.size() < owner.entries_.size())
                    owner.projected_nodes_.push_back(node);
            }
            owner.has_projection_ = true;
        }

        Projection(const Projection&) = delete;

        ~Projection() {
            for (auto& [i, value] : prior_) {
                owner_->entries_[i].projected = std::move(value);
                --owner_->components_[owner_->core_->component({i})].projected;
            }
            owner_->has_projection_ = false;
            owner_->projected_components_.clear();
            owner_->projected_nodes_.resize(prior_projected_nodes_);
            owner_->memory_.release(prior_.capacity() *
                                    sizeof(typename decltype(prior_)::value_type));
        }
    private:
        RecoveryCostEvaluation* owner_;
        std::size_t prior_projected_nodes_ = 0;
        std::vector<std::pair<std::uint32_t, std::shared_ptr<const Value>>> prior_;
    };

    Projection project(std::span<const Point> points) { return Projection(*this, points); }

    class OverlapSet {
    public:
        OverlapSet(const RecoveryCostEvaluation& owner, typename Core::OverlapSet value)
            : owner_(&owner), value_(std::move(value)) {}

        bool intersects(std::span<const Handle> values) const {
            for (auto h : values) {
                const auto id = owner_->require(h);
                if (value_.intersects(std::span<const RecoveryHandle>(&id, 1))) return true;
            }
            return false;
        }
    private:
        const RecoveryCostEvaluation* owner_;
        typename Core::OverlapSet value_;
    };

    OverlapSet dependencies(std::span<const Handle> removed,
                            std::span<const Handle> additions) const {
        std::vector<RecoveryHandle> before, next;
        for (auto h : removed) before.push_back(require(h));
        for (auto h : additions) next.push_back(require(h));
        if (ledger_)
            for (const auto& effect : ledger_->effects)
                if (find(effect.handle)) before.push_back(require(effect.handle));
        return {*this, core_->dependencies(before, next)};
    }

    std::uint64_t total_loss(std::span<const Handle> removed     = {},
                             std::span<const Handle> unavailable = {}) {
        auto total = baseline_sum_;
        affected_components(removed, unavailable, true);
        for (auto c : dirty_components_)
            total.replace(components_[c].baseline,
                          component_loss(components_[c], removed, unavailable, Mode::Projected));
        return total.value();
    }

    std::uint64_t loss(std::span<const Handle> removed, std::span<const Handle> unavailable = {}) {
        auto before = baseline_sum_;
        if (!unavailable.empty()) {
            affected_components({}, unavailable, false);
            for (auto c : dirty_components_)
                before.replace(components_[c].baseline,
                               component_loss(components_[c], {}, unavailable, Mode::Current));
        }
        return recovery_cost_increase(before.value(), total_loss(removed, unavailable));
    }

    std::uint64_t recovery_cost(const RecoveryDescription& target,
                                std::span<const Handle> removed = {}) const {
        auto before = costs_.prefill_ns(target.work->rebuild(0));
        if (entries_.empty() || before == 0) return before;
        mark_removed(removed);
        // Top-down forest traversal prunes entire non-matching components and deeper subtrees.
        // Retired-only nodes have stale PrefixIds and are descended conservatively without pruning.
        std::vector<std::uint32_t> stack;
        for (auto child = core_->first_child(0); child != Core::none;
             child      = core_->next_sibling(child)) {
            if (core_->node_frontier(child) <= target.frontier) stack.push_back(child);
        }
        while (!stack.empty()) {
            const auto node = stack.back();
            stack.pop_back();
            const auto node_f        = core_->node_frontier(node);
            const Value* live_source = nullptr;
            core_->visit_aliases(node, [&](RecoveryHandle id) {
                if (!live_source && entries_[id.index].current)
                    live_source = entries_[id.index].current.get();
            });
            if (live_source && !session_.recovery_precedes(live_source->prefix, node_f,
                                                           target.prefix, target.frontier))
                continue;
            if (live_source) {
                const auto lb = min_prefill_lb(node_f, target.frontier);
                if (lb < before) {
                    const bool is_replay  = node_f < target.frontier;
                    std::uint64_t min_res = UINT64_MAX;
                    core_->visit_aliases(node, [&](RecoveryHandle id) {
                        const auto& entry = entries_[id.index];
                        if (!entry.current || !entry.current_visible || is_removed(entry)) return;
                        min_res = std::min(
                            min_res, restore_cost(*entry.current, target.placement, is_replay));
                    });
                    if (min_res != UINT64_MAX && add_recovery_cost(min_res, lb) < before) {
                        const auto prefill =
                            is_replay ? costs_.prefill_ns(target.work->rebuild(node_f)) : 0;
                        before = std::min(before, add_recovery_cost(min_res, prefill));
                        if (before == 0) return 0;
                    }
                }
            }
            for (auto child = core_->first_child(node); child != Core::none;
                 child      = core_->next_sibling(child)) {
                if (core_->node_frontier(child) <= target.frontier) stack.push_back(child);
            }
        }
        return before;
    }

    std::uint64_t gain_from(std::uint64_t before, const RecoveryDescription& target) const {
        const auto after = restore_cost(target, target.placement);
        if (before == UINT64_MAX || after == UINT64_MAX) return 0;
        return before > after ? before - after : 0;
    }

    std::uint64_t gain(const RecoveryDescription& target,
                       std::span<const Handle> removed = {}) const {
        return gain_from(recovery_cost(target, removed), target);
    }

private:
    enum class Mode { Reference, Current, Projected };

    void mark_removed(std::span<const Handle> removed) const {
        if (++removed_epoch_ == 0) {
            for (const auto& entry : entries_) entry.removed_stamp = 0;
            ++removed_epoch_;
        }
        for (const auto h : removed)
            if (const auto id = find(h)) entries_[id->index].removed_stamp = removed_epoch_;
    }

    void mark_unavail(std::span<const Handle> unavailable) {
        if (++unavail_epoch_ == 0) {
            for (auto& entry : entries_) entry.unavail_stamp = 0;
            ++unavail_epoch_;
        }
        for (const auto h : unavailable)
            if (const auto id = find(h)) entries_[id->index].unavail_stamp = unavail_epoch_;
    }

    bool is_removed(const Entry& entry) const noexcept {
        return entry.removed_stamp == removed_epoch_;
    }

    bool is_unavail(const Entry& entry) const noexcept {
        return entry.unavail_stamp == unavail_epoch_;
    }

    void affected_components(std::span<const Handle> removed, std::span<const Handle> unavailable,
                             bool projected) {
        dirty_components_.clear();
        if (!++component_epoch_) {
            std::fill(component_stamps_.begin(), component_stamps_.end(), 0);
            ++component_epoch_;
        }
        const auto include = [&](std::uint32_t c) {
            if (component_stamps_[c] == component_epoch_) return;
            component_stamps_[c] = component_epoch_;
            dirty_components_.push_back(c);
        };
        for (auto h : removed) include(component(h));
        for (auto h : unavailable) include(component(h));
        if (projected)
            for (auto c : projected_components_) include(c);
    }

    std::optional<RecoveryHandle> find(Handle h) const {
        if (h.index >= native_slots_.size()) return {};
        for (auto i = native_slots_[h.index]; i != UINT32_MAX; i = entries_[i].next_slot)
            if (entries_[i].handle == h) return RecoveryHandle{i};
        return {};
    }

    RecoveryHandle require(Handle h) const {
        const auto value = find(h);
        if (!value) throw std::logic_error("recovery quote has a foreign checkpoint");
        return *value;
    }

    const Value& description(RecoveryHandle h) const {
        const auto& entry = entries_[h.index];
        return *(entry.reference ? entry.reference : entry.current);
    }

    std::uint64_t restore_cost(const Value& source, PlacementId target, bool replay = false) const {
        for (const auto& restore : source.restores)
            if (restore.placement == target)
                return replay ? restore.replay_nanoseconds : restore.nanoseconds;
        return UINT64_MAX;
    }

    std::uint64_t restore_cost(const RecoveryDescription& source, PlacementId target) const {
        for (const auto& restore : source.restores)
            if (restore.placement == target) return recovery_restore_cost(costs_, restore);
        return UINT64_MAX;
    }

    std::uint64_t min_prefill_lb(std::uint32_t begin, std::uint32_t frontier) const noexcept {
        if (begin >= frontier) return 0;
        return costs_.prefill_ns(make_prefill_work(begin, frontier - begin, 0, 0, 0));
    }

    std::uint64_t floor_q32(std::uint64_t coeff, std::uint64_t units) const noexcept {
        if (!coeff || !units) return 0;
#if defined(_MSC_VER)
        // MSVC has no __int128: (coeff * units) >> 32 with saturation. The saturation
        // bound is 2^96 - 1, so a limb product (high, low) is at or beyond it exactly
        // when the high limb has bits above bit 31 set.
        std::uint64_t high = 0;
        const std::uint64_t low = core::u128_mul(coeff, units, &high);
        if (high >> 32U) return std::numeric_limits<std::uint64_t>::max();
        // (high * 2^64 + low) >> 32 == (high << 32) | (low >> 32)
        const std::uint64_t scaled = (high << 32U) | (low >> 32U);
        if (scaled < std::numeric_limits<std::uint64_t>::max()) return scaled;
        return scaled; // equal to max: still max
#else
        const unsigned __int128 product = static_cast<unsigned __int128>(coeff) * units;
        const unsigned __int128 max_scaled =
            static_cast<unsigned __int128>(std::numeric_limits<std::uint64_t>::max()) << 32U;
        if (product >= max_scaled) return std::numeric_limits<std::uint64_t>::max();
        return static_cast<std::uint64_t>(product >> 32U);
#endif
    }

    std::uint64_t min_prefill_saving(std::uint32_t f1, std::uint32_t f2) const noexcept {
        if (f2 <= f1) return 0;
        const std::uint64_t dt = static_cast<std::uint64_t>(f2 - f1);
#if defined(_MSC_VER)
        // dp = dt * f1 + dt * (dt + 1) / 2 (the closed-form token-pair count).
        // Saturate beyond uint64 like the u128 code below.
        std::uint64_t a_high = 0, b_high = 0;
        const auto a = core::u128_mul(dt, f1, &a_high);
        const auto triangle_up = dt & 1U ? dt * (dt + 1U) / 2U : (dt / 2U) * (dt + 1U);
        const auto b = core::u128_mul(triangle_up, 1U, &b_high);
        std::uint64_t dp = a;
        if (a_high || b_high) {
            dp = std::numeric_limits<std::uint64_t>::max();
        } else {
            dp += b;
            if (dp < b) dp = std::numeric_limits<std::uint64_t>::max();
        }
#else
        const unsigned __int128 dp128 = static_cast<unsigned __int128>(dt) * f1 +
                                        static_cast<unsigned __int128>(dt) * (dt + 1U) / 2U;
        const std::uint64_t dp = dp128 > std::numeric_limits<std::uint64_t>::max()
                                     ? std::numeric_limits<std::uint64_t>::max()
                                     : static_cast<std::uint64_t>(dp128);
#endif
        return add_recovery_cost(floor_q32(costs_.prefill.token_ns_q32, dt),
                                 floor_q32(costs_.prefill.attention_pair_ns_q32, dp));
    }

    std::uint64_t prefill_from(const Value& goal, std::uint32_t begin) const {
        if (begin >= goal.frontier) return 0;
        if (const auto chunk = goal.work->text_chunk()) {
            return costs_.prefill_ns(make_prefill_work(begin, goal.frontier - begin, 0, 0, *chunk));
        }
        return costs_.prefill_ns(goal.work->rebuild(begin));
    }

    const Value* entry_source(const Entry& entry, Mode mode, bool check_removed,
                              bool check_unavail) const noexcept {
        if (check_unavail && is_unavail(entry)) return nullptr;
        if (mode == Mode::Reference) {
            if (entry.externally_removed) return nullptr;
            return entry.reference.get();
        }
        if (check_removed && is_removed(entry)) return nullptr;
        return (mode == Mode::Current ? entry.current : entry.projected).get();
    }

    static bool entry_visible(const Entry& entry, Mode mode) noexcept {
        return mode == Mode::Reference ? entry.reference_visible : entry.current_visible;
    }

    std::pair<std::uint64_t, std::uint64_t> node_costs(std::uint32_t node, PlacementId pl,
                                                       Mode mode, bool check_removed,
                                                       bool check_unavail) const noexcept {
        std::uint64_t local_min  = UINT64_MAX;
        std::uint64_t replay_min = UINT64_MAX;
        core_->visit_aliases(node, [&](RecoveryHandle id) {
            const auto& entry = entries_[id.index];
            if (!entry_visible(entry, mode)) return;
            const auto* src = entry_source(entry, mode, check_removed, check_unavail);
            if (!src) return;
            local_min  = std::min(local_min, restore_cost(*src, pl, false));
            replay_min = std::min(replay_min, restore_cost(*src, pl, true));
        });
        return {local_min, replay_min};
    }

    std::uint64_t target_cost_from_pareto(const Entry& entry, const Value& goal, PlacementId pl,
                                          std::uint64_t local_min, Mode mode, bool check_removed,
                                          bool check_unavail) const {
        auto best = local_min;
        if (!entry_visible(entry, mode)) {
            if (const auto* src = entry_source(entry, mode, check_removed, check_unavail))
                best = std::min(best, restore_cost(*src, pl, false));
        }
        if (best == 0) return 0;
        const auto f_u = goal.frontier;
        if (min_prefill_lb(0, f_u) < best) best = std::min(best, prefill_from(goal, 0));
        for (std::size_t k = pareto_.size(); k-- > 0;) {
            const auto& anc = pareto_[k];
            const auto lb   = min_prefill_lb(anc.frontier, f_u);
            if (lb >= best) break;
            if (add_recovery_cost(anc.replay_ns, lb) >= best) continue;
            const auto cand = add_recovery_cost(anc.replay_ns, prefill_from(goal, anc.frontier));
            if (cand < best) best = cand;
        }
        return best;
    }

    std::uint32_t push_pareto(std::uint32_t frontier, std::uint64_t replay_ns, bool use_pareto,
                              bool record_undo) {
        if (replay_ns == UINT64_MAX) return 0;
        if (use_pareto) {
            while (!pareto_.empty()) {
                const auto& prev = pareto_.back();
                if (replay_ns <= add_recovery_cost(prev.replay_ns,
                                                   min_prefill_saving(prev.frontier, frontier))) {
                    if (record_undo) pareto_undo_.push_back(prev);
                    pareto_.pop_back();
                } else {
                    break;
                }
            }
        }
        pareto_.push_back({frontier, 0, replay_ns});
        return 1;
    }

    bool component_has_placement(const Component& group, std::size_t p_idx) const noexcept {
        if (!group.has_targets) return false;
        return p_idx >= 32 || (group.placement_mask & (1U << p_idx)) != 0;
    }

    void ensure_component_baseline(std::uint32_t comp_id) {
        auto& group = components_[comp_id];
        if (group.baseline_ready) return;
        const auto num_pl     = placements_.size();
        const bool use_pareto = group.all_text && !group.may_saturate;
        for (std::size_t p_idx = 0; p_idx < num_pl; ++p_idx) {
            if (!component_has_placement(group, p_idx)) continue;
            const auto pl = placements_[p_idx];
            pareto_.clear();
            pareto_undo_.clear();
            dfs_stack_.clear();

            const auto enter = [&](std::uint32_t u) {
                const auto f_u                 = core_->node_frontier(u);
                const auto [local_m, replay_m] = node_costs(u, pl, Mode::Reference, false, false);
                auto& np                       = node_placements_[u * num_pl + p_idx];
                np.ref_local_ns                = local_m;
                np.ref_replay_ns               = replay_m;
                core_->visit_aliases(u, [&](RecoveryHandle id) {
                    auto& e = entries_[id.index];
                    if (!e.target || e.placement_idx != p_idx) return;
                    const auto cost  = target_cost_from_pareto(e, description(id), pl, local_m,
                                                               Mode::Reference, false, false);
                    e.ref_cost       = cost;
                    e.ref_cost_valid = true;
                    if (cost == UINT64_MAX) group.has_unpriced_ref = true;
                });
                const auto undo_begin = static_cast<std::uint32_t>(pareto_undo_.size());
                const auto pushed     = push_pareto(f_u, replay_m, use_pareto, true);
                np.ref_dominates      = use_pareto && pareto_.size() == 1 &&
                                   pareto_[0].frontier == f_u && pareto_[0].replay_ns == replay_m;
                dfs_stack_.push_back({u, core_->first_child(u), undo_begin, pushed});
            };

            enter(comp_id);
            while (!dfs_stack_.empty()) {
                auto& top = dfs_stack_.back();
                if (top.next_child != Core::none) {
                    const auto child = top.next_child;
                    top.next_child   = core_->next_sibling(child);
                    enter(child);
                } else {
                    if (top.pushed) pareto_.pop_back();
                    while (pareto_undo_.size() > top.undo_begin) {
                        pareto_.push_back(pareto_undo_.back());
                        pareto_undo_.pop_back();
                    }
                    dfs_stack_.pop_back();
                }
            }
        }
        group.baseline_ready = true;
    }

    std::uint64_t leaf_cost_to(const Entry& entry, const Value& goal, std::uint32_t node,
                               PlacementId pl, std::uint64_t local_min, Mode mode,
                               bool check_removed) const {
        auto best = local_min;
        if (!entry_visible(entry, mode)) {
            if (const auto* src = entry_source(entry, mode, check_removed, false))
                best = std::min(best, restore_cost(*src, pl, false));
        }
        if (best == 0) return 0;
        const auto f_u = goal.frontier;
        if (min_prefill_lb(0, f_u) < best) best = std::min(best, prefill_from(goal, 0));
        for (auto a = core_->parent_node(node); a != 0; a = core_->parent_node(a)) {
            const auto f_a = core_->node_frontier(a);
            const auto lb  = min_prefill_lb(f_a, f_u);
            if (lb >= best) break;
            // Strict ancestors of a leaf-only modified root are guaranteed unmodified.
            const auto [_, replay_m] = node_costs(a, pl, Mode::Reference, false, false);
            if (replay_m == UINT64_MAX || add_recovery_cost(replay_m, lb) >= best) continue;
            const auto cand = add_recovery_cost(replay_m, prefill_from(goal, f_a));
            if (cand < best) best = cand;
        }
        return best;
    }

    std::uint64_t component_loss(Component& group, std::span<const Handle> removed,
                                 std::span<const Handle> unavailable, Mode mode) {
        const auto comp_id = static_cast<std::uint32_t>(&group - components_.data());
        if (!group.has_targets) return 0;
        // Identical source sets prove zero degradation even if their absolute price is
        // unavailable. This proof is different from subtracting two saturated estimates.
        const bool has_removed_here =
            mode != Mode::Reference && std::any_of(removed.begin(), removed.end(),
                                                   [&](auto h) { return component(h) == comp_id; });
        if (!group.changed && (mode != Mode::Projected || !group.projected) && !has_removed_here)
            return 0;

        const bool has_unavail = !unavailable.empty();
        if (mode != Mode::Reference) mark_removed(removed);
        if (has_unavail) mark_unavail(unavailable);

        if (++mod_epoch_ == 0) {
            std::fill(node_mod_stamps_.begin(), node_mod_stamps_.end(), 0);
            ++mod_epoch_;
        }
        modified_nodes_.clear();
        const auto add_mod = [&](std::uint32_t node) {
            if (node_mod_stamps_[node] == mod_epoch_) return;
            node_mod_stamps_[node] = mod_epoch_;
            modified_nodes_.push_back(node);
        };
        for (const auto node : group.changed_nodes) add_mod(node);
        if (mode == Mode::Projected && group.projected) {
            for (const auto node : projected_nodes_)
                if (core_->node_component(node) == comp_id) add_mod(node);
        }
        if (mode != Mode::Reference) {
            for (const auto h : removed) {
                const auto node = core_->node_of(require(h));
                if (core_->node_component(node) == comp_id) add_mod(node);
            }
        }
        if (modified_nodes_.empty()) return 0;

        std::sort(modified_nodes_.begin(), modified_nodes_.end(),
                  [&](auto a, auto b) { return core_->node_begin(a) < core_->node_begin(b); });
        modified_roots_.clear();
        std::uint32_t covered_end = 0;
        for (const auto node : modified_nodes_) {
            const auto b = core_->node_begin(node);
            if (b < covered_end) continue;
            modified_roots_.push_back(node);
            covered_end = core_->node_end(node);
        }

        const auto num_pl = placements_.size();
        // Fast path for leaf-only probes before baseline initialization: avoids scanning the rest
        // of the component (e.g. probing the deepest checkpoint of a 2048-node Host chain).
        if (!group.baseline_ready && !has_unavail && !group.may_saturate &&
            std::all_of(modified_roots_.begin(), modified_roots_.end(),
                        [&](auto r) { return core_->first_child(r) == Core::none; })) {
            std::uint64_t total = 0;
            for (std::size_t p_idx = 0; p_idx < num_pl; ++p_idx) {
                if (!component_has_placement(group, p_idx)) continue;
                const auto pl = placements_[p_idx];
                touched_handles_.clear();
                for (const auto r : modified_roots_) {
                    const auto [ref_local, _r] = node_costs(r, pl, Mode::Reference, false, false);
                    const auto [cur_local, _c] =
                        node_costs(r, pl, mode, mode != Mode::Reference, false);
                    core_->visit_aliases(r, [&](RecoveryHandle id) {
                        auto& e = entries_[id.index];
                        if (!e.target || e.placement_idx != p_idx) return;
                        const auto& goal = description(id);
                        const auto before =
                            e.ref_cost_valid
                                ? e.ref_cost
                                : leaf_cost_to(e, goal, r, pl, ref_local, Mode::Reference, false);
                        const auto after =
                            leaf_cost_to(e, goal, r, pl, cur_local, mode, mode != Mode::Reference);
                        const auto delta = recovery_cost_increase(before, after);
                        if (delta > 0) {
                            e.scratch_value = delta;
                            touched_handles_.push_back(id);
                        }
                    });
                }
                if (!touched_handles_.empty()) {
                    total = add_recovery_cost(
                        total, core_->aggregate(touched_handles_, [&](RecoveryHandle h) {
                            return entries_[h.index].scratch_value;
                        }));
                }
            }
            return total;
        }

        ensure_component_baseline(comp_id);
        if (group.has_unpriced_ref) return UINT64_MAX;

        const bool use_pareto      = group.all_text && !group.may_saturate;
        const auto subtree_has_mod = [&](std::uint32_t w) {
            const auto b  = core_->node_begin(w);
            const auto e  = core_->node_end(w);
            const auto it = std::upper_bound(
                modified_nodes_.begin(), modified_nodes_.end(), b,
                [&](std::uint32_t val, std::uint32_t n) { return val < core_->node_begin(n); });
            return it != modified_nodes_.end() && core_->node_begin(*it) < e;
        };

        std::uint64_t total = 0;
        for (std::size_t p_idx = 0; p_idx < num_pl; ++p_idx) {
            if (!component_has_placement(group, p_idx)) continue;
            const auto pl = placements_[p_idx];
            touched_handles_.clear();
            for (const auto r : modified_roots_) {
                pareto_.clear();
                pareto_undo_.clear();
                anc_chain_.clear();
                // Strict ancestors of minimal root r are unmodified (identical Reference & Mode),
                // differing from baseline only when unavailable is non-empty.
                if (!has_unavail && use_pareto) {
                    for (auto a = core_->parent_node(r); a != 0; a = core_->parent_node(a)) {
                        anc_chain_.push_back(a);
                        if (node_placements_[a * num_pl + p_idx].ref_dominates) break;
                    }
                    for (std::size_t k = anc_chain_.size(); k-- > 0;) {
                        const auto a = anc_chain_[k];
                        (void)push_pareto(core_->node_frontier(a),
                                          node_placements_[a * num_pl + p_idx].ref_replay_ns, true,
                                          false);
                    }
                } else {
                    for (auto a = core_->parent_node(r); a != 0; a = core_->parent_node(a)) {
                        anc_chain_.push_back(a);
                    }
                    for (std::size_t k = anc_chain_.size(); k-- > 0;) {
                        const auto a = anc_chain_[k];
                        const auto replay_m =
                            has_unavail ? node_costs(a, pl, Mode::Reference, false, true).second
                                        : node_placements_[a * num_pl + p_idx].ref_replay_ns;
                        (void)push_pareto(core_->node_frontier(a), replay_m, use_pareto, false);
                    }
                }

                // When unavailable is non-empty, compute Reference(unavailable) in subtree(r)
                // first.
                if (has_unavail) {
                    dfs_stack_.clear();
                    const auto enter_ref = [&](std::uint32_t w) {
                        const auto f_w = core_->node_frontier(w);
                        const auto [local_m, replay_m] =
                            node_costs(w, pl, Mode::Reference, false, true);
                        core_->visit_aliases(w, [&](RecoveryHandle id) {
                            auto& e = entries_[id.index];
                            if (!e.target || e.placement_idx != p_idx) return;
                            e.scratch_value = target_cost_from_pareto(
                                e, description(id), pl, local_m, Mode::Reference, false, true);
                        });
                        const auto undo_begin = static_cast<std::uint32_t>(pareto_undo_.size());
                        const auto pushed     = push_pareto(f_w, replay_m, use_pareto, true);
                        dfs_stack_.push_back({w, core_->first_child(w), undo_begin, pushed});
                    };
                    enter_ref(r);
                    while (!dfs_stack_.empty()) {
                        auto& top = dfs_stack_.back();
                        if (top.next_child != Core::none) {
                            const auto child = top.next_child;
                            top.next_child   = core_->next_sibling(child);
                            enter_ref(child);
                        } else {
                            if (top.pushed) pareto_.pop_back();
                            while (pareto_undo_.size() > top.undo_begin) {
                                pareto_.push_back(pareto_undo_.back());
                                pareto_undo_.pop_back();
                            }
                            dfs_stack_.pop_back();
                        }
                    }
                }

                // Evaluate Mode(removed, unavailable) in subtree(r) with exact fixed-point pruning.
                dfs_stack_.clear();
                const bool check_rem = mode != Mode::Reference;
                const auto enter_cur = [&](std::uint32_t w) {
                    const auto f_w         = core_->node_frontier(w);
                    const bool is_modified = node_mod_stamps_[w] == mod_epoch_;
                    const auto& np         = node_placements_[w * num_pl + p_idx];
                    std::uint64_t local_m  = np.ref_local_ns;
                    std::uint64_t replay_m = np.ref_replay_ns;
                    if (is_modified || has_unavail) {
                        std::tie(local_m, replay_m) =
                            node_costs(w, pl, mode, check_rem, has_unavail);
                    }
                    core_->visit_aliases(w, [&](RecoveryHandle id) {
                        auto& e = entries_[id.index];
                        if (!e.target || e.placement_idx != p_idx) return;
                        const auto after  = target_cost_from_pareto(e, description(id), pl, local_m,
                                                                    mode, check_rem, has_unavail);
                        const auto before = has_unavail ? e.scratch_value : e.ref_cost;
                        const auto delta  = recovery_cost_increase(before, after);
                        if (delta > 0) {
                            e.scratch_value = delta;
                            touched_handles_.push_back(id);
                        }
                    });
                    const auto undo_begin = static_cast<std::uint32_t>(pareto_undo_.size());
                    const auto pushed     = push_pareto(f_w, replay_m, use_pareto, true);
                    bool prune_children   = false;
                    if (!has_unavail && use_pareto && !is_modified && np.ref_dominates &&
                        pareto_.size() == 1 && pareto_[0].frontier == f_w &&
                        pareto_[0].replay_ns == np.ref_replay_ns && !subtree_has_mod(w)) {
                        prune_children = true;
                    }
                    dfs_stack_.push_back({w, prune_children ? Core::none : core_->first_child(w),
                                          undo_begin, pushed});
                };

                enter_cur(r);
                while (!dfs_stack_.empty()) {
                    auto& top = dfs_stack_.back();
                    if (top.next_child != Core::none) {
                        const auto child = top.next_child;
                        top.next_child   = core_->next_sibling(child);
                        enter_cur(child);
                    } else {
                        if (top.pushed) pareto_.pop_back();
                        while (pareto_undo_.size() > top.undo_begin) {
                            pareto_.push_back(pareto_undo_.back());
                            pareto_undo_.pop_back();
                        }
                        dfs_stack_.pop_back();
                    }
                }
            }
            if (!touched_handles_.empty()) {
                total = add_recovery_cost(total,
                                          core_->aggregate(touched_handles_, [&](RecoveryHandle h) {
                                              return entries_[h.index].scratch_value;
                                          }));
            }
        }
        return total;
    }

    typename Session::RecoveryAccount memory_;
    Session& session_;
    Ledger* ledger_;
    const ContextMachineCostModel& costs_;
    std::vector<Entry> entries_;
    std::vector<PrefixRelation> relations_;
    std::vector<NativeSlot> native_slots_;
    std::vector<Component> components_;
    std::vector<PlacementId> placements_;
    std::vector<NodePlacement> node_placements_;
    std::vector<std::uint64_t> component_stamps_;
    std::vector<std::uint32_t> dirty_components_, projected_components_, projected_nodes_;
    std::vector<std::uint32_t> node_mod_stamps_, modified_nodes_, modified_roots_, anc_chain_;
    std::vector<RecoveryHandle> touched_handles_;
    std::vector<DfsFrame> dfs_stack_;
    std::vector<ParetoEntry> pareto_, pareto_undo_;
    std::uint64_t component_epoch_       = 0;
    mutable std::uint32_t removed_epoch_ = 0;
    std::uint32_t unavail_epoch_         = 0;
    std::uint32_t mod_epoch_             = 0;
    RecoveryCostSum baseline_sum_;
    std::uint64_t revision_ = 1, baseline_ = 0;
    std::size_t native_capacity_ = 0;
    bool has_projection_         = false;
    View view_;
    Topology topology_;
    std::optional<Core> core_;
};

} // namespace ninfer::runtime
