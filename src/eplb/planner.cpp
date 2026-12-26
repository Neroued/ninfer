#include "ninfer/eplb/planner.h"

#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace ninfer::eplb {
namespace {
using Id            = std::uint32_t;
using Rank          = std::uint16_t;
using Placement     = EplbLayerPlacement;
using Probabilities = std::span<const double>;

struct FlatPlacement {
    Id layer_id             = 0;
    Id ep_size              = 1;
    Id num_global_experts   = 0;
    Id extra_slots_per_rank = 0;
    std::uint64_t epoch     = 0;
    // Inline storage for up to 8 owners per expert avoids 512 tiny heap allocations per layer.
    static constexpr Id kInlineOwners = 8;
    struct Owners {
        std::array<Rank, kInlineOwners> inline_buf{};
        std::uint8_t inline_n = 0;
        std::vector<Rank> spill;

        bool empty() const noexcept { return inline_n == 0 && spill.empty(); }
        std::size_t size() const noexcept { return spill.empty() ? inline_n : spill.size(); }
        Rank front() const noexcept { return spill.empty() ? inline_buf[0] : spill.front(); }
        Rank& front() noexcept { return spill.empty() ? inline_buf[0] : spill.front(); }
        Rank back() const noexcept {
            return spill.empty() ? inline_buf[inline_n - 1] : spill.back();
        }
        Rank operator[](std::size_t i) const noexcept {
            return spill.empty() ? inline_buf[i] : spill[i];
        }
        void push_back(Rank r) {
            if (!spill.empty()) {
                spill.push_back(r);
            } else if (inline_n < kInlineOwners) {
                inline_buf[inline_n++] = r;
            } else {
                spill.assign(inline_buf.begin(), inline_buf.end());
                spill.push_back(r);
                inline_n = 0;
            }
        }
        void pop_back() noexcept {
            if (!spill.empty())
                spill.pop_back();
            else if (inline_n > 0)
                --inline_n;
        }

        void erase(Rank r) {
            Rank* ptr = spill.empty() ? inline_buf.data() : spill.data();
            auto* end = ptr + size();
            auto* it  = std::find(ptr, end, r);
            std::move(it + 1, end, it);
            pop_back();
        }
        bool contains(Rank r) const noexcept {
            const std::size_t n = size();
            const Rank* ptr     = spill.empty() ? inline_buf.data() : spill.data();
            for (std::size_t i = 0; i < n; ++i)
                if (ptr[i] == r) return true;
            return false;
        }
    };
    std::vector<Owners> expert_owners;
    std::vector<Id> expert_t_wake;
    std::vector<std::vector<Id>> rank_slot_to_expert;

    explicit FlatPlacement(const Placement& src)
        : layer_id(src.layer_id), ep_size(src.ep_size),
          num_global_experts(src.num_global_experts),
          extra_slots_per_rank(src.extra_slots_per_rank), epoch(src.epoch),
          expert_owners(src.num_global_experts), expert_t_wake(src.expert_t_wake),
          rank_slot_to_expert(src.rank_slot_to_expert) {
        for (Id e = 0; e < num_global_experts; ++e) {
            for (Rank r : src.expert_owners[e]) expert_owners[e].push_back(r);
        }
    }

    std::vector<std::vector<Rank>> export_owners() const {
        std::vector<std::vector<Rank>> out(num_global_experts);
        for (Id e = 0; e < num_global_experts; ++e) {
            const auto& ow = expert_owners[e];
            out[e].resize(ow.size());
            for (std::size_t i = 0; i < ow.size(); ++i) out[e][i] = ow[i];
        }
        return out;
    }
};

template <class P>
Id primary_count(const P& p, Id r) {
    return p.num_global_experts / p.ep_size + (r < p.num_global_experts % p.ep_size);
}

bool owns(const Placement& p, Id e, Id r) {
    const auto& owners = p.expert_owners[e];
    return std::ranges::find(owners, r) != owners.end();
}

bool owns(const FlatPlacement& p, Id e, Id r) {
    return p.expert_owners[e].contains(static_cast<Rank>(r));
}

template <class P>
Id slot_of(const P& p, Id r, Id e) {
    const auto& slots = p.rank_slot_to_expert[r];
    const auto it     = std::ranges::find(slots, e);
    return it == slots.end() ? kInvalidSlot : static_cast<Id>(it - slots.begin());
}

Id wake(const CalibratedCurve& c, double prob) {
    const double threshold = std::ceil(c.n_split / std::max(prob, 1e-6));
    return decode_t_wake(encode_t_wake_div8(static_cast<Id>(std::min(threshold, 524280.))));
}

// Removing one expert only requires the largest two active costs, including multiplicities.
struct Load {
    double sum = 0, first = 0, second = 0;

    void add(double v) {
        sum += v;
        second = std::max(second, std::min(first, v));
        first  = std::max(first, v);
    }

    double cost(double beta, double remove = 0, double insert = 0) const {
        return sum - remove + insert + beta * std::max(remove == first ? second : first, insert);
    }
};

struct Objective {
    std::vector<Load> load;
    std::vector<double> cost;
    std::vector<Id> active;
    std::vector<Id> order;

    template <class P>
    Objective(const P& p, const CalibratedCurve& c, Probabilities probs, double tokens)
        : load(p.ep_size), cost(p.num_global_experts), active(cost.size()), order(p.ep_size) {
        for (Id e = 0; e < cost.size(); ++e) {
            const auto& owners = p.expert_owners[e];
            active[e] =
                active_replica_count(static_cast<Id>(tokens), owners.size(), p.expert_t_wake[e]);
            cost[e] = c.expected_expert_cost(probs[e] * tokens / active[e]);
            for (Id j = 0; j < active[e]; ++j) load[owners[j]].add(cost[e]);
        }
        std::iota(order.begin(), order.end(), 0U);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
            return load[a].cost(c.beta_tail) < load[b].cost(c.beta_tail);
        });
    }

    double makespan(double beta) const { return load[order.back()].cost(beta); }
};

template <class P>
double eval_makespan_fast(const P& p, const CalibratedCurve& c, Probabilities probs, double tokens) {
    std::array<Load, 64> stack_loads{};
    std::vector<Load> heap_loads;
    Load* loads = stack_loads.data();
    if (p.ep_size > stack_loads.size()) {
        heap_loads.resize(p.ep_size);
        loads = heap_loads.data();
    }
    const auto tok_id = static_cast<Id>(tokens);
    for (Id e = 0; e < p.num_global_experts; ++e) {
        const auto& owners = p.expert_owners[e];
        const Id act       = active_replica_count(tok_id, owners.size(), p.expert_t_wake[e]);
        const double ce    = c.expected_expert_cost(probs[e] * tokens / act);
        for (Id j = 0; j < act; ++j) loads[owners[j]].add(ce);
    }
    double best = 0.0;
    for (Id r = 0; r < p.ep_size; ++r) best = std::max(best, loads[r].cost(c.beta_tail));
    return best;
}

struct Affinity {
    const CoactivationTable& table;
    std::vector<Id> index;

    Affinity(const CoactivationTable& coact, Id experts)
        : table(coact), index(experts, kInvalidSlot) {
        for (Id i = 0; i < std::min<std::size_t>(kCoactTopExperts, table.top_experts.size()); ++i)
            index[table.top_experts[i]] = i;
    }

    template <class P>
    double penalty(const P& p, Id r, Id e, Id exclude = kInvalidSlot) const {
        if (index[e] == kInvalidSlot) return 0;
        double weight  = 0;
        const auto row = index[e] * table.top_experts.size();
        for (auto other : p.rank_slot_to_expert[r]) {
            if (other != kInvalidSlot && other != exclude && index[other] != kInvalidSlot)
                weight += table.pair_weights[row + index[other]];
        }
        return std::min(weight, 1.);
    }
};

struct Candidate {
    double makespan;
    double tie = 0;
    EplbSlotMove move{};
    Id wake    = 0;
    bool found = false;
};

template <class P>
void choose_swap(Candidate& best, const P& p, const Objective& obj, double beta,
                 const Affinity& affinity, const std::vector<bool>& reserved, Rank a,
                 const std::vector<bool>& busy) {
    struct Entry {
        Id slot;
        Id expert;
        double cost;
    };
    const Id prim_a = primary_count(p, a);
    const std::size_t top_n = affinity.table.top_experts.size();
    std::vector<Id> top_on_a;
    std::vector<double> sum_a(top_n, 0.0);
    std::vector<double> sum_b(top_n, 0.0);
    if (top_n > 0) {
        top_on_a.reserve(top_n);
        for (auto other : p.rank_slot_to_expert[a]) {
            if (other != kInvalidSlot && affinity.index[other] != kInvalidSlot)
                top_on_a.push_back(affinity.index[other]);
        }
        for (std::size_t row = 0; row < top_n; ++row) {
            double acc = 0.0;
            const std::size_t base = row * top_n;
            for (Id j : top_on_a) acc += affinity.table.pair_weights[base + j];
            sum_a[row] = acc;
        }
    }
    auto pen_fast = [&](const std::vector<double>& sr, Id e_id, Id ex_id) -> double {
        if (!top_n) return 0.0;
        const Id ie = affinity.index[e_id];
        if (ie == kInvalidSlot) return 0.0;
        double w = sr[ie];
        if (ex_id != kInvalidSlot) {
            const Id iex = affinity.index[ex_id];
            if (iex != kInvalidSlot) w -= affinity.table.pair_weights[ie * top_n + iex];
        }
        return std::min(std::max(0.0, w), 1.0);
    };
    std::vector<Id> top_on_b;
    std::vector<Entry> cand_b;
    for (Rank b : obj.order) {
        if (obj.load[b].cost(beta) >= obj.load[a].cost(beta)) break;
        if (!busy.empty() && busy[b]) continue;
        // Offline refinement must improve the complete makespan immediately.
        // Online matching can relieve other bottlenecks later in this same round.
        double other = 0;
        if (busy.empty()) {
            for (auto it = obj.order.rbegin() + 1; it != obj.order.rend(); ++it) {
                if (*it != b) {
                    other = obj.load[*it].cost(beta);
                    break;
                }
            }
        }
        const Id prim_b = primary_count(p, b);
        cand_b.clear();
        cand_b.reserve(prim_b);
        for (Id y = 0; y < prim_b; ++y) {
            const auto f = p.rank_slot_to_expert[b][y];
            if (!reserved[f] && !owns(p, f, a)) cand_b.push_back({y, f, obj.cost[f]});
        }
        if (cand_b.empty()) continue;
        std::stable_sort(cand_b.begin(), cand_b.end(),
                         [](const Entry& u, const Entry& v) { return u.cost < v.cost; });

        if (top_n > 0) {
            top_on_b.clear();
            top_on_b.reserve(top_n);
            for (auto oth : p.rank_slot_to_expert[b]) {
                if (oth != kInvalidSlot && affinity.index[oth] != kInvalidSlot)
                    top_on_b.push_back(affinity.index[oth]);
            }
            for (std::size_t row = 0; row < top_n; ++row) {
                double acc = 0.0;
                const std::size_t base = row * top_n;
                for (Id j : top_on_b) acc += affinity.table.pair_weights[base + j];
                sum_b[row] = acc;
            }
        }

        auto try_pair = [&](Id x, Id e, const Entry& eb) {
            if (obj.cost[e] <= eb.cost) return;
            const double next =
                std::max({other, obj.load[a].cost(beta, obj.cost[e], eb.cost),
                          obj.load[b].cost(beta, eb.cost, obj.cost[e])});
            if (next > best.makespan || (!best.found && next == best.makespan)) return;
            const auto tie = pen_fast(sum_a, eb.expert, e) + pen_fast(sum_b, e, eb.expert) -
                             pen_fast(sum_a, e, kInvalidSlot) -
                             pen_fast(sum_b, eb.expert, kInvalidSlot);
            if (next < best.makespan || tie < best.tie)
                best = {next, tie, {EplbMoveKind::SwapPrimary, e, a, x, eb.expert, b, eb.slot}, 0,
                        true};
        };

        for (Id x = 0; x < prim_a; ++x) {
            const auto e = p.rank_slot_to_expert[a][x];
            if (reserved[e] || owns(p, e, b)) continue;
            const double ce = obj.cost[e];
            // Only candidates with cost[f] < cost[e] can reduce rank a's load.
            const auto hi_it = std::lower_bound(
                cand_b.begin(), cand_b.end(), ce,
                [](const Entry& eb, double v) { return eb.cost < v; });
            std::size_t hi = static_cast<std::size_t>(hi_it - cand_b.begin());
            if (!hi) continue;
            // ce exceeds every outgoing cost in [0,hi), so inserting ce
            // always covers a removed maximum on b.
            auto ca = [&](std::size_t idx) {
                return obj.load[a].cost(beta, ce, cand_b[idx].cost);
            };
            auto cb = [&](std::size_t idx) {
                return obj.load[b].cost(beta, cand_b[idx].cost, ce);
            };
            // On [0, hi), ca is non-decreasing and cb is non-increasing, so max(other, ca, cb)
            // is unimodal and achieves its minimum at the crossing point lo or lo - 1.
            std::size_t lo = 0, r = hi;
            while (lo < r) {
                const auto mid = lo + (r - lo) / 2;
                if (ca(mid) < cb(mid))
                    lo = mid + 1;
                else
                    r = mid;
            }
            const auto val_at = [&](std::size_t idx) {
                return std::max({other, ca(idx), cb(idx)});
            };
            double min_val = std::numeric_limits<double>::infinity();
            if (lo < hi) min_val = std::min(min_val, val_at(lo));
            if (lo > 0) min_val = std::min(min_val, val_at(lo - 1));
            if (min_val > best.makespan || (!best.found && min_val == best.makespan)) continue;

            const std::size_t tie_scan = top_n ? 16 : 1;
            for (std::size_t step = 0; step < tie_scan && lo + step < hi; ++step) {
                const auto idx = lo + step;
                if (val_at(idx) > best.makespan + 1e-12) break;
                try_pair(x, e, cand_b[idx]);
            }
            for (std::size_t step = 0; step < tie_scan && step < lo; ++step) {
                const auto idx = lo - 1 - step;
                if (val_at(idx) > best.makespan + 1e-12) break;
                try_pair(x, e, cand_b[idx]);
            }
        }
    }
}

template <class P>
void choose_replica(Candidate& best, const P& p, const Objective& obj,
                    const CalibratedCurve& c, Probabilities probs, double tokens, double threshold,
                    const std::vector<bool>& swapped) {
    // A strict improvement must relieve a current bottleneck.
    const auto heavy = obj.order.back();
    for (auto e : p.rank_slot_to_expert[heavy]) {
        if (e == kInvalidSlot || swapped[e]) continue;
        const auto& owners = p.expert_owners[e];
        const Id m         = owners.size();
        const double hits  = probs[e] * tokens;
        if (m >= std::min(p.ep_size, 255U) || hits / m < threshold * c.n_split) continue;
        const auto next_wake = wake(c, probs[e]);
        const auto ak        = active_replica_count(static_cast<Id>(tokens), m + 1, next_wake);
        if (ak <= m) continue;
        const auto shard = c.expected_expert_cost(hits / ak);
        double fixed     = 0;
        for (Id j = 0; j < m; ++j) {
            const auto old = j < obj.active[e] ? obj.cost[e] : 0.;
            fixed          = std::max(fixed, obj.load[owners[j]].cost(c.beta_tail, old, shard));
        }
        for (auto it = obj.order.rbegin(); it != obj.order.rend(); ++it) {
            if (!owns(p, e, *it)) {
                fixed = std::max(fixed, obj.load[*it].cost(c.beta_tail));
                break;
            }
        }
        if (fixed >= best.makespan) continue;
        for (Rank b : obj.order) {
            if (owns(p, e, b)) continue;
            const auto y = slot_of(p, b, kInvalidSlot);
            if (y == kInvalidSlot) continue;
            const double next = std::max(fixed, obj.load[b].cost(c.beta_tail, 0, shard));
            const auto a      = owners.front();
            if (next < best.makespan)
                best = {next,
                        0,
                        {EplbMoveKind::Replicate, e, a, slot_of(p, a, e), 0, b, y},
                        next_wake,
                        true};
        }
    }
}

template <class P>
void apply(P& p, const Candidate& best) {
    const auto& [kind, e, a, x, f, b, y] = best.move;
    if (kind == EplbMoveKind::SwapPrimary) {
        std::swap(p.rank_slot_to_expert[a][x], p.rank_slot_to_expert[b][y]);
        std::swap(p.expert_owners[e].front(), p.expert_owners[f].front());
    } else {
        p.rank_slot_to_expert[b][y] = e;
        p.expert_owners[e].push_back(b);
        p.expert_t_wake[e] = best.wake;
    }
}

Placement pack_lpt(const Placement& shape, const CalibratedCurve& c, Probabilities probs,
                   double tokens, const Affinity& affinity, const std::vector<Id>& copies) {
    auto p  = make_initial_placement(shape.layer_id, shape.num_global_experts, shape.ep_size,
                                     shape.extra_slots_per_rank);
    p.epoch = shape.epoch;
    for (auto& slots : p.rank_slot_to_expert) std::ranges::fill(slots, kInvalidSlot);
    std::vector<double> costs(copies.size());
    std::vector<Id> order(copies.size()), used(p.ep_size);
    std::vector<Load> loads(p.ep_size);
    std::iota(order.begin(), order.end(), 0U);
    for (auto e : order) {
        p.expert_owners[e].clear();
        costs[e] = c.expected_expert_cost(probs[e] * tokens / copies[e]);
    }
    std::stable_sort(order.begin(), order.end(), [&](Id a, Id b) { return costs[a] > costs[b]; });
    auto place = [&](Id e, bool replica) {
        Id rank = kInvalidSlot;
        std::tuple<double, double, Id> best;
        for (Id r = 0; r < p.ep_size; ++r) {
            const auto cap = primary_count(p, r) + (replica ? p.extra_slots_per_rank : 0);
            if (used[r] >= cap || owns(p, e, r)) continue;
            auto score = std::tuple{loads[r].cost(c.beta_tail, 0, costs[e]),
                                    affinity.penalty(p, r, e), used[r]};
            if (rank == kInvalidSlot || score < best) {
                best = score;
                rank = r;
            }
        }
        if (rank == kInvalidSlot) return false;
        p.rank_slot_to_expert[rank][used[rank]++] = e;
        p.expert_owners[e].push_back(rank);
        loads[rank].add(costs[e]);
        if (replica) p.expert_t_wake[e] = wake(c, probs[e]);
        return true;
    };
    for (auto e : order) place(e, false);
    for (auto e : order)
        for (Id j = 1; j < copies[e]; ++j)
            if (!place(e, true)) break;

    const std::vector<bool> reserved(copies.size());
    for (int pass = 0; pass < 8; ++pass) {
        const Objective obj(p, c, probs, tokens);
        Candidate best{obj.makespan(c.beta_tail)};
        choose_swap(best, p, obj, c.beta_tail, affinity, reserved, obj.order.back(), {});
        if (!best.found) break;
        apply(p, best);
    }
    return p;
}
} // namespace

Placement make_initial_placement(Id layer, Id experts, Id ranks, Id extra) {
    if (!ranks || ranks > 65536 || !experts) throw std::invalid_argument("Invalid EPLB dimensions");
    Placement p;
    p.layer_id             = layer;
    p.num_global_experts   = experts;
    p.ep_size              = ranks;
    p.extra_slots_per_rank = extra;
    p.expert_owners.resize(experts);
    p.expert_t_wake.resize(experts);
    p.rank_slot_to_expert.resize(ranks);
    Id e = 0;
    for (Id r = 0; r < ranks; ++r) {
        auto& slots    = p.rank_slot_to_expert[r];
        const Id count = primary_count(p, r);
        slots.resize(count + extra, kInvalidSlot);
        for (Id s = 0; s < count; ++s, ++e) {
            slots[s] = e;
            p.expert_owners[e].push_back(r);
        }
    }
    return p;
}

bool validate_placement_invariants(const Placement& p, std::string* error) {
    auto fail = [&](const char* why) {
        if (error) *error = why;
        return false;
    };
    const auto count = p.num_global_experts;
    if (!count || !p.ep_size || p.ep_size > 65536 || p.expert_owners.size() != count ||
        p.expert_t_wake.size() != count || p.rank_slot_to_expert.size() != p.ep_size)
        return fail("invalid placement dimensions");
    for (Id e = 0; e < count; ++e) {
        const auto& owners = p.expert_owners[e];
        if (owners.empty() || owners.size() > 255) return fail("invalid owner count");
        if (decode_t_wake(encode_t_wake_div8(p.expert_t_wake[e])) != p.expert_t_wake[e])
            return fail("unrepresentable wake threshold");
        for (auto it = owners.begin(); it != owners.end(); ++it) {
            if (*it >= p.ep_size || std::find(owners.begin(), it, *it) != it ||
                slot_of(p, *it, e) == kInvalidSlot)
                return fail("invalid or duplicate owner");
        }
    }
    std::vector<Id> last(count, kInvalidSlot);
    for (Id r = 0; r < p.ep_size; ++r) {
        const auto& slots = p.rank_slot_to_expert[r];
        const auto prim   = primary_count(p, r);
        if (slots.size() != prim + p.extra_slots_per_rank) return fail("invalid rank capacity");
        for (Id s = 0; s < slots.size(); ++s) {
            const auto e = slots[s];
            if (s >= prim && e == kInvalidSlot) continue;
            if (e >= count || last[e] == r || !owns(p, e, r) ||
                (p.expert_owners[e].front() == r) != (s < prim))
                return fail("invalid primary or replica slot");
            last[e] = r;
        }
    }
    return true;
}

double evaluate_placement_makespan_us(const Placement& p, const CalibratedCurve& c,
                                      Probabilities probs, double tokens,
                                      std::vector<double>* costs) {
    const Objective obj(p, c, probs, tokens);
    if (costs) {
        costs->resize(p.ep_size);
        for (Id r = 0; r < p.ep_size; ++r) (*costs)[r] = obj.load[r].cost(c.beta_tail);
    }
    return obj.makespan(c.beta_tail);
}

Placement plan_unified_two_stage(const Placement& shape, const CalibratedCurve& c,
                                 Probabilities decode, double tokens, Probabilities peak,
                                 double peak_tokens, const CoactivationTable& table) {
    const Affinity affinity(table, shape.num_global_experts);
    auto p =
        pack_lpt(shape, c, decode, tokens, affinity, std::vector<Id>(shape.num_global_experts, 1));
    const std::vector<bool> swapped(p.num_global_experts);
    while (p.extra_slots_per_rank) {
        const Objective obj(p, c, peak, peak_tokens);
        Candidate best{obj.makespan(c.beta_tail)};
        choose_replica(best, p, obj, c, peak, peak_tokens, .85, swapped);
        if (!best.found) break;
        apply(p, best);
    }
    return p;
}

Placement plan_pd_prefill_verified(const Placement& shape, const CalibratedCurve& c,
                                   Probabilities probs, double tokens,
                                   const CoactivationTable& table) {
    const Affinity affinity(table, shape.num_global_experts);
    std::vector<Id> copies(shape.num_global_experts, 1);
    auto baseline    = pack_lpt(shape, c, probs, tokens, affinity, copies);
    const auto limit = evaluate_placement_makespan_us(baseline, c, probs, tokens);
    for (Id i = 0; i < shape.ep_size * shape.extra_slots_per_rank; ++i) {
        double gain = .5 * c.t_hat[0];
        Id next     = kInvalidSlot;
        for (Id e = 0; e < copies.size(); ++e) {
            const auto m      = copies[e];
            const double hits = probs[e] * tokens;
            if (m >= std::min(shape.ep_size, 255U) || hits / m < c.n_split ||
                active_replica_count(static_cast<Id>(tokens), m + 1, wake(c, probs[e])) <= m)
                continue;
            const auto g =
                c.expected_expert_cost(hits / m) - c.expected_expert_cost(hits / (m + 1));
            if (g > gain) {
                gain = g;
                next = e;
            }
        }
        if (next == kInvalidSlot) {
            if (!i) return baseline;
            break;
        }
        ++copies[next];
    }
    if (!shape.extra_slots_per_rank) return baseline;
    auto split = pack_lpt(shape, c, probs, tokens, affinity, copies);
    if (evaluate_placement_makespan_us(split, c, probs, tokens) < limit) return split;
    return baseline;
}

IncrementalPlanResult plan_incremental_bounded(const Placement& current, const CalibratedCurve& c,
                                               Probabilities probs, double tokens,
                                               const IncrementalPlanOptions& opts,
                                               const CoactivationTable& table,
                                               std::uint64_t plan_id, Id group) {
    IncrementalPlanResult result;

    struct Regime {
        Probabilities probs;
        double tokens, weight;
    };

    const double w         = opts.secondary_tokens > 0 ? opts.secondary_weight : 0.;
    const Regime regimes[] = {
        {probs, tokens, 1. - w},
        {opts.secondary_probs.empty() ? probs : opts.secondary_probs, opts.secondary_tokens, w}};
    const auto traffic = std::span(regimes).first(w > 0 ? 2 : 1);
    FlatPlacement p(current);
    auto evaluate = [&] {
        double value = 0;
        for (const auto& r : traffic)
            value += r.weight * eval_makespan_fast(p, c, r.probs, r.tokens);
        return value;
    };
    result.current_makespan_us = result.proposed_makespan_us = evaluate();
    if (!opts.max_moves) return result;

    EplbMigrationPlan plan;
    auto evict = [&](Id e, Rank b, Id y) {
        auto& owners = p.expert_owners[e];
        owners.erase(b);
        p.rank_slot_to_expert[b][y] = kInvalidSlot;
        if (owners.size() == 1) p.expert_t_wake[e] = 0;
    };
    auto record_eviction = [&](Id e, Rank b, Id y) {
        const auto a = p.expert_owners[e].front();
        plan.moves.push_back({EplbMoveKind::EvictReplica, e, a, slot_of(p, a, e), 0, b, y});
    };
    // A dormant replica can still be useful at the other regime's peak.
    double makespan = result.current_makespan_us;
    for (Id e = 0; e < p.num_global_experts; ++e) {
        auto& owners = p.expert_owners[e];
        double hits  = 0;
        for (const auto& r : traffic) hits = std::max(hits, r.probs[e] * r.tokens);
        if (opts.pool_mode == EplbPoolMode::Unified) {
            const auto& peak = traffic.back().tokens > tokens ? traffic.back() : traffic.front();
            hits             = std::max(hits, peak.probs[e] * opts.peak_tokens_for_unified);
        }
        while (owners.size() > 1 && hits / (owners.size() - 1) < .65 * c.n_split) {
            const Rank b = owners.back();
            const Id y = slot_of(p, b, e), old_wake = p.expert_t_wake[e];
            evict(e, b, y);
            const double after = evaluate();
            if (after > makespan + 1e-9) {
                owners.push_back(b);
                p.rank_slot_to_expert[b][y] = e;
                p.expert_t_wake[e]          = old_wake;
                break;
            }
            makespan = after;
            record_eviction(e, b, y);
        }
    }
    auto snapshot = [&] {
        result.accepted             = true;
        result.proposed_makespan_us = makespan;
        result.pure_gain_us         = result.current_makespan_us - makespan;
        result.evicted_count =
            std::ranges::count(plan.moves, EplbMoveKind::EvictReplica, &EplbSlotMove::kind);
        auto& out                    = result.plan;
        out.plan_id                  = plan_id;
        out.ep_group_id              = group;
        out.layer_id                 = p.layer_id;
        out.target_epoch             = p.epoch + 1;
        out.expected_gain_us         = result.pure_gain_us;
        out.moves                    = plan.moves;
        out.transfer_slots           = plan.transfer_slots;
        out.next_expert_owners       = p.export_owners();
        out.next_expert_t_wake       = p.expert_t_wake;
        out.next_rank_slot_to_expert = p.rank_slot_to_expert;
    };
    if (!plan.empty()) snapshot();

    const Affinity affinity(table, p.num_global_experts);
    std::vector<bool> reserved(p.num_global_experts), swapped(p.num_global_experts);
    std::vector<bool> busy(p.ep_size);
    std::vector<double> load(p.ep_size);
    std::vector<Objective> costs, without_victim;
    auto refresh = [&](std::vector<Objective>& dst) {
        dst.clear();
        for (const auto& r : traffic) dst.emplace_back(p, c, r.probs, r.tokens);
    };
    const double beta = c.beta_tail;

    // The two regimes can rank experts differently, so the one-dimensional
    // binary search used by choose_swap cannot discard any candidate here.
    auto joint_swap = [&](Rank a, Rank b, double old_pair, Candidate& best, double& best_gain) {
        for (Id x = 0; x < primary_count(p, a); ++x) {
            const auto e = p.rank_slot_to_expert[a][x];
            if (reserved[e] || owns(p, e, b)) continue;
            for (Id y = 0; y < primary_count(p, b); ++y) {
                const auto f = p.rank_slot_to_expert[b][y];
                if (reserved[f] || owns(p, f, a)) continue;
                double gain = old_pair;
                for (std::size_t i = 0; i < traffic.size(); ++i) {
                    const auto& o  = costs[i];
                    const double u = o.load[a].cost(beta, o.cost[e], o.cost[f]);
                    const double v = o.load[b].cost(beta, o.cost[f], o.cost[e]);
                    gain -= traffic[i].weight * std::max(u, v);
                }
                if (gain < best_gain || (gain == best_gain && !best.found)) continue;
                const auto tie = affinity.penalty(p, a, f, e) + affinity.penalty(p, b, e, f) -
                                 affinity.penalty(p, a, e) - affinity.penalty(p, b, f);
                if (gain == best_gain && tie >= best.tie) continue;
                best_gain = gain;
                best      = {0, tie, {EplbMoveKind::SwapPrimary, e, a, x, f, b, y}, 0, true};
            }
        }
    };

    auto replacement_slot = [&](Rank b) -> Id {
        const auto empty = slot_of(p, b, kInvalidSlot);
        if (empty != kInvalidSlot) return empty;
        double coldest = std::numeric_limits<double>::infinity();
        Id slot        = kInvalidSlot;
        for (Id j = primary_count(p, b); j < p.rank_slot_to_expert[b].size(); ++j) {
            const Id f = p.rank_slot_to_expert[b][j];
            if (reserved[f]) continue;
            double hits = 0;
            for (const auto& r : traffic) hits += r.weight * r.probs[f] * r.tokens;
            hits /= p.expert_owners[f].size();
            if (hits < coldest) {
                coldest = hits;
                slot    = j;
            }
        }
        return slot;
    };

    auto replica = [&](Rank a, Rank b, double old_pair, Candidate& best, double& best_gain) {
        const Id y = replacement_slot(b);
        if (y == kInvalidSlot) return;
        const Id victim = p.rank_slot_to_expert[b][y];
        // Recompute once per receiver, including the load returned to the
        // remaining owners of the old replica.
        if (victim != kInvalidSlot) {
            auto saved          = p.expert_owners[victim];
            const auto old_wake = p.expert_t_wake[victim];
            evict(victim, b, y);
            refresh(without_victim);
            p.expert_owners[victim]     = std::move(saved);
            p.expert_t_wake[victim]     = old_wake;
            p.rank_slot_to_expert[b][y] = victim;
        }
        const auto& base = victim == kInvalidSlot ? costs : without_victim;
        for (Id x = 0; x < p.rank_slot_to_expert[a].size(); ++x) {
            const Id e = p.rank_slot_to_expert[a][x];
            if (e == kInvalidSlot || swapped[e] || owns(p, e, b) ||
                current.rank_slot_to_expert[a][x] != e)
                continue;
            const auto& owners = p.expert_owners[e];
            const Id m         = owners.size();
            if (m >= std::min(p.ep_size, 255U)) continue;
            const auto& peak = traffic.back().probs[e] * traffic.back().tokens > probs[e] * tokens
                                   ? traffic.back()
                                   : traffic.front();
            if (peak.probs[e] * peak.tokens / m < c.n_split) continue;
            const Id threshold = wake(c, peak.probs[e]);
            if (active_replica_count(static_cast<Id>(peak.tokens), m + 1, threshold) <= m) continue;
            double gain = old_pair, global_gain = 0;
            for (std::size_t i = 0; i < traffic.size(); ++i) {
                const auto& r = traffic[i];
                const auto& o = base[i];
                const Id ak   = active_replica_count(static_cast<Id>(r.tokens), m + 1, threshold);
                const double shard = c.expected_expert_cost(r.probs[e] * r.tokens / ak);
                double next        = o.load[b].cost(beta, 0, ak > m ? shard : 0);
                for (Id j = 0; j < m; ++j) {
                    const double old = j < o.active[e] ? o.cost[e] : 0.;
                    next = std::max(next, o.load[owners[j]].cost(beta, old, j < ak ? shard : 0));
                }
                gain -= r.weight * next;
                if (victim != kInvalidSlot) {
                    for (auto it = o.order.rbegin(); it != o.order.rend(); ++it) {
                        if (*it == b || owns(p, e, *it)) continue;
                        next = std::max(next, o.load[*it].cost(beta));
                        break;
                    }
                    global_gain += r.weight * (costs[i].makespan(beta) - next);
                }
            }
            if (gain <= best_gain || (victim != kInvalidSlot && global_gain <= 0)) continue;
            best_gain = gain;
            best      = {0, 0, {EplbMoveKind::Replicate, e, a, x, 0, b, y}, threshold, true};
        }
    };

    double best_net = 0;
    for (Id round = 0; round < opts.max_parallel_rounds && plan.transfer_slots < opts.max_moves;
         ++round) {
        const auto before = plan.transfer_slots;
        std::fill(busy.begin(), busy.end(), false);
        while (plan.transfer_slots < opts.max_moves) {
            refresh(costs);
            double mean = 0;
            Id heavy    = kInvalidSlot;
            for (Id r = 0; r < p.ep_size; ++r) {
                load[r] = 0;
                for (std::size_t i = 0; i < traffic.size(); ++i)
                    load[r] += traffic[i].weight * costs[i].load[r].cost(beta);
                mean += load[r];
                if (!busy[r] && (heavy == kInvalidSlot || load[r] > load[heavy])) heavy = r;
            }
            mean /= p.ep_size;
            if (heavy == kInvalidSlot || load[heavy] <= 1.01 * mean) break;
            const Rank a = static_cast<Rank>(heavy);
            busy[a]      = true;
            Candidate best{};
            double best_gain    = .005 * mean;
            const bool can_swap = opts.max_moves - plan.transfer_slots >= 2;
            if (can_swap && traffic.size() == 1) {
                best.makespan = load[a] - best_gain;
                choose_swap(best, p, costs.front(), beta, affinity, reserved, a, busy);
                if (best.found) best_gain = load[a] - best.makespan;
            }
            // Score pairs locally so equal bottlenecks can all move in one round.
            // Only the global physical objective at a round boundary can authorize a plan.
            for (Id light = 0; light < p.ep_size; ++light) {
                if (busy[light] || load[light] >= load[a]) continue;
                const Rank b    = static_cast<Rank>(light);
                double old_pair = 0;
                for (std::size_t i = 0; i < traffic.size(); ++i)
                    old_pair += traffic[i].weight *
                                std::max(costs[i].load[a].cost(beta), costs[i].load[b].cost(beta));
                if (can_swap && traffic.size() == 2) joint_swap(a, b, old_pair, best, best_gain);
                if (opts.allow_replication && p.extra_slots_per_rank)
                    replica(a, b, old_pair, best, best_gain);
            }
            if (!best.found) continue;
            const auto& m                = best.move;
            busy[m.rank_b]               = true;
            reserved[m.logical_expert_a] = true;
            if (m.kind == EplbMoveKind::SwapPrimary) {
                reserved[m.logical_expert_b] = true;
                swapped[m.logical_expert_a] = swapped[m.logical_expert_b] = true;
                plan.transfer_slots += 2;
            } else {
                const auto victim = p.rank_slot_to_expert[m.rank_b][m.slot_b];
                if (victim != kInvalidSlot) {
                    record_eviction(victim, m.rank_b, m.slot_b);
                    evict(victim, m.rank_b, m.slot_b);
                    reserved[victim] = true;
                }
                ++plan.transfer_slots;
            }
            apply(p, best);
            plan.moves.push_back(m);
        }
        if (before == plan.transfer_slots) break;
        makespan          = evaluate();
        const double gain = result.current_makespan_us - makespan;
        const auto rounds = build_transfer_rounds(plan).size();
        const double tax  = rounds * opts.slot_tax_us + 15. * plan.transfer_slots;
        const double net  = gain * opts.amort_horizon - opts.roi_factor * tax;
        if (gain >= opts.min_relative_gain * result.current_makespan_us && net > best_net) {
            best_net = net;
            snapshot();
        }
    }
    return result;
}

std::vector<TransferRound> build_transfer_rounds(const EplbMigrationPlan& plan) {
    // Match the channel's ordered, pairwise dependencies. Recoloring edges can
    // reorder reads of staged slots and understate the number of wire rounds.
    std::vector<Id> last;
    std::vector<TransferRound> rounds;
    for (const auto& [kind, e, a, x, f, b, y] : plan.moves) {
        if (kind == EplbMoveKind::EvictReplica) continue;
        const auto ranks = 1U + std::max(a, b);
        if (last.size() < ranks) last.resize(ranks);
        const auto idx = std::max(last[a], last[b]);
        last[a] = last[b] = idx + 1;
        if (rounds.size() <= idx) rounds.emplace_back();
        auto& actions = rounds[idx].actions;
        actions.push_back({a, x, b, y, e, false});
        if (kind == EplbMoveKind::SwapPrimary) actions.push_back({b, y, a, x, f, true});
    }
    return rounds;
}

double compute_back_two_thirds_cosine(std::span<const std::vector<double>> prev,
                                      std::span<const std::vector<double>> cur) {
    if (prev.size() != cur.size()) throw std::invalid_argument("EPLB layer count mismatch");
    if (prev.empty()) return 1.;
    const auto begin = prev.size() / 3;
    double total     = 0;
    for (std::size_t i = begin; i < prev.size(); ++i) {
        const auto& a = prev[i];
        const auto& b = cur[i];
        if (a.size() != b.size()) throw std::invalid_argument("EPLB expert count mismatch");
        auto dot = [](const auto& x, const auto& y) {
            return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
        };
        const auto aa = dot(a, a), bb = dot(b, b);
        total += aa && bb ? dot(a, b) / std::sqrt(aa * bb) : double(aa == bb);
    }
    return total / (prev.size() - begin);
}

PackedLayerRoutingTables pack_layer_routing_tables(const Placement& p, Id rank) {
    PackedLayerRoutingTables out;
    out.logical_to_physical.resize(p.num_global_experts, kInvalidSlot);
    const auto& slots = p.rank_slot_to_expert.at(rank);
    for (Id i = 0; i < slots.size(); ++i)
        if (slots[i] != kInvalidSlot) out.logical_to_physical[slots[i]] = i;
    for (Id e = 0; e < p.num_global_experts; ++e) {
        const auto& owners = p.expert_owners[e];
        const auto it      = std::ranges::find(owners, rank);
        const auto idx =
            it == owners.end() ? kReplicaAbsent : static_cast<std::uint8_t>(it - owners.begin());
        const auto m = static_cast<std::uint8_t>(owners.size());
        const auto t = p.expert_t_wake[e];
        out.local_replica_meta.push_back(pack_replica_meta(idx, m, t));
        out.a2a_headers.push_back(
            {static_cast<Id>(out.a2a_owner_ranks.size()), m, 0, encode_t_wake_div8(t)});
        out.a2a_owner_ranks.insert(out.a2a_owner_ranks.end(), owners.begin(), owners.end());
    }
    return out;
}
} // namespace ninfer::eplb
