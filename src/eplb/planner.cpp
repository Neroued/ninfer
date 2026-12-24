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

    double penalty(const Placement& p, Id r, Id e, Id exclude = kInvalidSlot) const {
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
                 const Affinity& affinity, const std::vector<bool>& reserved) {
    struct Entry {
        Id slot;
        Id expert;
        double cost;
    };
    const Rank a    = obj.order.back();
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
    for (Id i = 0; i < std::min(3U, p.ep_size - 1); ++i) {
        const Rank b = obj.order[i];
        double other = 0;
        for (auto it = obj.order.rbegin() + 1; it != obj.order.rend(); ++it) {
            if (*it != b) {
                other = obj.load[*it].cost(beta);
                break;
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
            // When beta > 0, removing load[b].first drops b's max to second, creating a single
            // boundary discontinuity at the top of cand_b; evaluate those explicitly.
            std::size_t mono_end = hi;
            if (beta > 0.) {
                while (mono_end > 0 && cand_b[mono_end - 1].cost == obj.load[b].first) {
                    --mono_end;
                    try_pair(x, e, cand_b[mono_end]);
                }
            }
            if (!mono_end) continue;
            auto ca = [&](std::size_t idx) {
                return obj.load[a].cost(beta, ce, cand_b[idx].cost);
            };
            auto cb = [&](std::size_t idx) {
                return obj.load[b].cost(beta, cand_b[idx].cost, ce);
            };
            // On [0, mono_end), ca is non-decreasing and cb is non-increasing, so max(other, ca, cb)
            // is unimodal and achieves its minimum at the crossing point lo or lo - 1.
            std::size_t lo = 0, r = mono_end;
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
            if (lo < mono_end) min_val = std::min(min_val, val_at(lo));
            if (lo > 0) min_val = std::min(min_val, val_at(lo - 1));
            if (min_val > best.makespan || (!best.found && min_val == best.makespan)) continue;

            constexpr std::size_t kMaxTieScan = 16;
            for (std::size_t step = 0; step < kMaxTieScan && lo + step < mono_end; ++step) {
                const auto idx = lo + step;
                if (val_at(idx) > best.makespan + 1e-12) break;
                try_pair(x, e, cand_b[idx]);
            }
            for (std::size_t step = 0; step < kMaxTieScan && step < lo; ++step) {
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

template <class P>
void unapply(P& p, const EplbSlotMove& move, Id prev_wake) {
    const auto& [kind, e, a, x, f, b, y] = move;
    if (kind == EplbMoveKind::SwapPrimary) {
        std::swap(p.rank_slot_to_expert[a][x], p.rank_slot_to_expert[b][y]);
        std::swap(p.expert_owners[e].front(), p.expert_owners[f].front());
    } else if (kind == EplbMoveKind::Replicate) {
        p.rank_slot_to_expert[b][y] = kInvalidSlot;
        p.expert_owners[e].pop_back();
        p.expert_t_wake[e] = prev_wake;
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
        choose_swap(best, p, obj, c.beta_tail, affinity, reserved);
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
    FlatPlacement p(current);
    auto& plan   = result.plan;
    const bool has_secondary =
        opts.secondary_weight > 1e-6 && opts.secondary_weight < 1.0 - 1e-6 &&
        opts.secondary_tokens > 0.0;
    const double w2 = has_secondary ? opts.secondary_weight : 0.0;
    const double w1 = 1.0 - w2;
    const double t2 = has_secondary ? opts.secondary_tokens : 0.0;
    auto eval_weighted = [&](const FlatPlacement& state) -> double {
        const double m1 = eval_makespan_fast(state, c, probs, tokens);
        if (!has_secondary) return m1;
        return w1 * m1 + w2 * eval_makespan_fast(state, c, probs, t2);
    };

    result.current_makespan_us = eval_weighted(p);
    // In Unified pool mode, dormant Prefill replicas must not be evicted merely because the
    // recent window happened to be low-batch Decode; only evict if cold even at peak load.
    const double max_window_tokens = has_secondary ? std::max(tokens, t2) : tokens;
    const double evict_tokens = opts.pool_mode == EplbPoolMode::Unified
                                    ? std::max(max_window_tokens, opts.peak_tokens_for_unified)
                                    : max_window_tokens;
    double post_evict_makespan = result.current_makespan_us;
    for (Id e = 0; e < p.num_global_experts; ++e) {
        auto& owners = p.expert_owners[e];
        while (owners.size() > 1 && probs[e] * evict_tokens / (owners.size() - 1) < .65 * c.n_split) {
            const Rank b         = owners.back();
            const Id y           = slot_of(p, b, e);
            const auto prev_wake = p.expert_t_wake[e];
            p.rank_slot_to_expert[b][y] = kInvalidSlot;
            owners.pop_back();
            if (owners.size() == 1) p.expert_t_wake[e] = 0;
            const double next_makespan = eval_weighted(p);
            if (next_makespan > post_evict_makespan + 1e-9) {
                // Keep active helpful replicas whose old T_wake still reduces makespan.
                owners.push_back(b);
                p.rank_slot_to_expert[b][y] = e;
                p.expert_t_wake[e]          = prev_wake;
                break;
            }
            post_evict_makespan = next_makespan;
            plan.moves.push_back({EplbMoveKind::EvictReplica, e, owners.front(),
                                  slot_of(p, owners.front(), e), 0, b, y});
            ++result.evicted_count;
        }
    }

    // In PD-Prefill mode at high token load, consult the verified SplitFirst planner once
    // to guide bounded incremental replication toward proven high-yield splits.
    std::vector<Id> prefill_target_copies;
    if (opts.pool_mode == EplbPoolMode::PdPrefill && opts.allow_replication &&
        p.extra_slots_per_rank && max_window_tokens >= c.n_split) {
        const auto target = plan_pd_prefill_verified(current, c, probs, max_window_tokens, table);
        prefill_target_copies.resize(p.num_global_experts, 1U);
        for (Id e = 0; e < p.num_global_experts; ++e)
            prefill_target_copies[e] = static_cast<Id>(target.expert_owners[e].size());
    }

    // Every source must still name its pre-commit payload. Never read a staged RX slot.
    // Pick the move prefix maximizing net ROI so low-yield tail moves never waste transfer slots.
    const Affinity affinity(table, p.num_global_experts);
    std::vector<bool> reserved(p.num_global_experts), swapped(p.num_global_experts);
    std::vector<Id> applied_prev_wakes;
    applied_prev_wakes.reserve(opts.max_moves);
    std::size_t best_move_count = plan.moves.size();
    Id best_transfer_slots      = 0;
    double best_makespan        = post_evict_makespan;
    double best_net_roi         = -std::numeric_limits<double>::infinity();
    bool has_accepted_moves     = false;
    double cur_makespan         = post_evict_makespan;

    auto try_split_first_replica = [&](Candidate& out, const Objective& rep_obj,
                                       double rep_tokens) {
        if (prefill_target_copies.empty()) return;
        for (Id e = 0; e < p.num_global_experts; ++e) {
            if (swapped[e]) continue;
            const auto& owners = p.expert_owners[e];
            const Id m         = static_cast<Id>(owners.size());
            if (m >= prefill_target_copies[e] || m >= std::min(p.ep_size, 255U)) continue;
            const double hits    = probs[e] * rep_tokens;
            const auto next_wake = wake(c, probs[e]);
            const auto ak        = active_replica_count(static_cast<Id>(rep_tokens), m + 1, next_wake);
            if (ak <= m) continue;
            const auto shard = c.expected_expert_cost(hits / ak);
            double fixed     = 0;
            for (Id j = 0; j < m; ++j) {
                const auto old = j < rep_obj.active[e] ? rep_obj.cost[e] : 0.;
                fixed = std::max(fixed, rep_obj.load[owners[j]].cost(c.beta_tail, old, shard));
            }
            for (auto it = rep_obj.order.rbegin(); it != rep_obj.order.rend(); ++it) {
                if (!owns(p, e, *it)) {
                    fixed = std::max(fixed, rep_obj.load[*it].cost(c.beta_tail));
                    break;
                }
            }
            if (fixed >= out.makespan) continue;
            for (Rank b : rep_obj.order) {
                if (owns(p, e, b)) continue;
                const auto y = slot_of(p, b, kInvalidSlot);
                if (y == kInvalidSlot) continue;
                const double next = std::max(fixed, rep_obj.load[b].cost(c.beta_tail, 0, shard));
                const auto a      = owners.front();
                if (next < out.makespan)
                    out = {next,
                           0,
                           {EplbMoveKind::Replicate, e, a, slot_of(p, a, e), 0, b, y},
                           next_wake,
                           true};
                break;
            }
        }
    };

    while (plan.transfer_slots < opts.max_moves) {
        Candidate best{cur_makespan};
        if (!has_secondary) {
            const Objective obj(p, c, probs, tokens);
            if (opts.max_moves - plan.transfer_slots >= 2)
                choose_swap(best, p, obj, c.beta_tail, affinity, reserved);
            if (opts.allow_replication && p.extra_slots_per_rank) {
                choose_replica(best, p, obj, c, probs, tokens, 1., swapped);
                try_split_first_replica(best, obj, tokens);
            }
        } else {
            const Objective obj1(p, c, probs, tokens);
            const Objective obj2(p, c, probs, t2);
            auto score_candidate = [&](const Candidate& cand) {
                if (!cand.found) return;
                const Id prev_wake = p.expert_t_wake[cand.move.logical_expert_a];
                apply(p, cand);
                const double wm = eval_weighted(p);
                unapply(p, cand.move, prev_wake);
                if (wm + 1e-12 < best.makespan ||
                    (std::abs(wm - best.makespan) <= 1e-12 && best.found && cand.tie < best.tie)) {
                    best          = cand;
                    best.makespan = wm;
                }
            };
            if (opts.max_moves - plan.transfer_slots >= 2) {
                Candidate s1{obj1.makespan(c.beta_tail)};
                choose_swap(s1, p, obj1, c.beta_tail, affinity, reserved);
                score_candidate(s1);
                Candidate s2{obj2.makespan(c.beta_tail)};
                choose_swap(s2, p, obj2, c.beta_tail, affinity, reserved);
                score_candidate(s2);
            }
            if (opts.allow_replication && p.extra_slots_per_rank) {
                const bool t2_is_peak    = t2 >= tokens;
                const Objective& rep_obj = t2_is_peak ? obj2 : obj1;
                const double rep_tokens  = t2_is_peak ? t2 : tokens;
                Candidate rep{rep_obj.makespan(c.beta_tail)};
                choose_replica(rep, p, rep_obj, c, probs, rep_tokens, .85, swapped);
                score_candidate(rep);
            }
        }
        if (!best.found) break;
        applied_prev_wakes.push_back(p.expert_t_wake[best.move.logical_expert_a]);
        apply(p, best);
        cur_makespan                 = best.makespan;
        const auto& m                = best.move;
        reserved[m.logical_expert_a] = true;
        if (m.kind == EplbMoveKind::SwapPrimary) {
            swapped[m.logical_expert_a]      = swapped[m.logical_expert_b] =
                reserved[m.logical_expert_b] = true;
            plan.transfer_slots += 2;
        } else
            ++plan.transfer_slots;
        plan.moves.push_back(m);
        const double step_makespan = cur_makespan;
        const double step_gain     = result.current_makespan_us - step_makespan;
        const double step_net =
            step_gain * opts.amort_horizon - opts.roi_factor * plan.transfer_slots * opts.slot_tax_us;
        if (step_net >= 0.0 &&
            step_gain >= opts.min_relative_gain * result.current_makespan_us &&
            step_net > best_net_roi) {
            best_net_roi        = step_net;
            best_makespan       = step_makespan;
            best_transfer_slots = plan.transfer_slots;
            best_move_count     = plan.moves.size();
            has_accepted_moves  = true;
        }
    }
    auto rewind_to = [&](std::size_t target_moves) {
        while (plan.moves.size() > target_moves) {
            const auto mv   = plan.moves.back();
            const auto wake = applied_prev_wakes.back();
            plan.moves.pop_back();
            applied_prev_wakes.pop_back();
            unapply(p, mv, wake);
        }
    };
    if (has_accepted_moves) {
        rewind_to(best_move_count);
        plan.transfer_slots         = best_transfer_slots;
        result.proposed_makespan_us = best_makespan;
        result.pure_gain_us         = result.current_makespan_us - best_makespan;
        result.accepted             = true;
    } else if (result.evicted_count != 0) {
        rewind_to(result.evicted_count);
        plan.transfer_slots         = 0;
        result.proposed_makespan_us = eval_weighted(p);
        result.pure_gain_us         = result.current_makespan_us - result.proposed_makespan_us;
        result.accepted             = result.pure_gain_us >= -1e-9;
    } else {
        result.proposed_makespan_us = eval_weighted(p);
        result.pure_gain_us         = result.current_makespan_us - result.proposed_makespan_us;
        result.accepted             = false;
    }
    if (!result.accepted) return result;
    plan.plan_id                  = plan_id;
    plan.ep_group_id              = group;
    plan.layer_id                 = p.layer_id;
    plan.target_epoch             = p.epoch + 1;
    plan.expected_gain_us         = result.pure_gain_us;
    plan.next_expert_owners       = p.export_owners();
    plan.next_expert_t_wake       = std::move(p.expert_t_wake);
    plan.next_rank_slot_to_expert = std::move(p.rank_slot_to_expert);
    return result;
}

std::vector<TransferRound> build_transfer_rounds(const EplbMigrationPlan& plan) {
    // Exact edge coloring is small for bounded migration budgets. Start at maximum degree,
    // pruning equivalent unused colors. A swap occupies one edge in both directions.
    std::vector<const EplbSlotMove*> edges;
    Id ranks = 0;
    for (const auto& m : plan.moves) {
        if (m.kind == EplbMoveKind::EvictReplica) continue;
        edges.push_back(&m);
        ranks = std::max(ranks, 1U + std::max(m.rank_a, m.rank_b));
    }
    if (edges.empty()) return {};
    std::vector<Id> degree(ranks), color(edges.size());
    for (auto m : edges) {
        ++degree[m->rank_a];
        ++degree[m->rank_b];
    }
    std::stable_sort(edges.begin(), edges.end(), [&](auto a, auto b) {
        return degree[a->rank_a] + degree[a->rank_b] > degree[b->rank_a] + degree[b->rank_b];
    });
    Id count = std::ranges::max(degree);
    for (;; ++count) {
        std::vector<std::vector<bool>> busy(count, std::vector<bool>(ranks));
        auto assign = [&](auto& self, Id i, Id used) -> bool {
            if (i == edges.size()) return true;
            const auto a = edges[i]->rank_a, b = edges[i]->rank_b;
            for (Id j = 0; j < std::min(count, used + 1); ++j) {
                if (busy[j][a] || busy[j][b]) continue;
                busy[j][a] = busy[j][b] = true;
                color[i]                = j;
                if (self(self, i + 1, std::max(used, j + 1))) return true;
                busy[j][a] = busy[j][b] = false;
            }
            return false;
        };
        if (assign(assign, 0, 0)) break;
    }
    std::vector<TransferRound> rounds(count);
    for (Id i = 0; i < edges.size(); ++i) {
        const auto& [kind, e, a, x, f, b, y] = *edges[i];
        auto& actions                        = rounds[color[i]].actions;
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
