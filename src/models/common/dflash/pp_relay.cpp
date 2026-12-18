#include "common/dflash/pp_relay.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::common::dflash {
namespace {

model::StageLayerRange resolve_stage_range(const model::ExecutionTopology& topo,
                                           std::uint32_t pp_rank, std::uint32_t num_layers) {
    if (pp_rank < topo.config.stage_layers.size()) { return topo.config.stage_layers[pp_rank]; }
    const std::uint32_t pp  = std::max<std::uint32_t>(1U, topo.config.pp_size);
    const std::uint32_t q   = num_layers / pp;
    const std::uint32_t rem = num_layers % pp;
    const std::uint32_t beg = pp_rank * q + std::min(pp_rank, rem);
    const std::uint32_t cnt = q + (pp_rank < rem ? 1U : 0U);
    return model::StageLayerRange{beg, beg + cnt};
}

} // namespace

std::size_t DFlashPpRelayPlan::max_prefill_relay_tokens(std::size_t max_prefill_tokens,
                                                        std::size_t max_batch) const noexcept {
    if (!active || !is_swa_only || swa_capacity == 0U || max_batch == 0U) {
        return max_prefill_tokens;
    }
    const std::size_t cap = static_cast<std::size_t>(swa_capacity);
    if (max_batch <= max_prefill_tokens / cap) { return max_batch * cap; }
    return max_prefill_tokens;
}

DFlashPpRelayPlan build_dflash_pp_relay_plan(bool enable_dflash, const DFlashConfig& cfg,
                                             std::uint32_t hidden_size,
                                             std::uint32_t total_model_layers,
                                             std::uint32_t capture_layer_offset,
                                             const model::ExecutionTopology& topo,
                                             model::RankId rank, std::uint32_t swa_capacity) {
    const auto& rid           = topo.rank(rank);
    const std::uint32_t pp_sz = std::max<std::uint32_t>(1U, rid.pp.size);
    const std::uint32_t pp_rk = rid.pp.rank;

    DFlashPpRelayPlan plan{};
    plan.is_first_stage = (pp_rk == 0U);
    plan.is_last_stage  = (pp_rk + 1U >= pp_sz);
    plan.hidden_size    = hidden_size;
    plan.swa_capacity   = swa_capacity;
    plan.is_swa_only =
        (cfg.num_full_layers() == 0U && cfg.num_sliding_layers() > 0U && swa_capacity > 0U);

    if (!enable_dflash || !cfg.present || cfg.target_layer_ids.empty() || pp_sz <= 1U) {
        return plan;
    }

    if (hidden_size == 0U || total_model_layers == 0U) {
        throw std::invalid_argument("DFlash PP relay: invalid model hidden_size or layer count");
    }

    std::vector<model::StageLayerRange> ranges(pp_sz);
    for (std::uint32_t s = 0U; s < pp_sz; ++s) {
        ranges[s] = resolve_stage_range(topo, s, total_model_layers);
    }

    const std::uint32_t nt = static_cast<std::uint32_t>(cfg.target_layer_ids.size());
    std::vector<std::uint32_t> target_cap_layers(nt, 0U);
    std::vector<std::uint32_t> target_owner_stage(nt, pp_sz);
    std::vector<bool> seen_cap_layer(total_model_layers, false);
    bool any_before_last = false;

    for (std::uint32_t i = 0U; i < nt; ++i) {
        const std::uint64_t cap_u64 =
            static_cast<std::uint64_t>(cfg.target_layer_ids[i]) + capture_layer_offset;
        if (cap_u64 >= total_model_layers) {
            throw std::invalid_argument("DFlash PP relay: capture layer " +
                                        std::to_string(cap_u64) + " out of range [0, " +
                                        std::to_string(total_model_layers) + ")");
        }
        const std::uint32_t cap_lid = static_cast<std::uint32_t>(cap_u64);
        if (seen_cap_layer[cap_lid]) {
            throw std::invalid_argument("DFlash PP relay: duplicate capture layer " +
                                        std::to_string(cap_lid));
        }
        seen_cap_layer[cap_lid] = true;
        target_cap_layers[i]    = cap_lid;

        std::uint32_t owner = pp_sz;
        for (std::uint32_t s = 0U; s < pp_sz; ++s) {
            if (ranges[s].contains(cap_lid)) {
                owner = s;
                break;
            }
        }
        if (owner >= pp_sz) {
            throw std::invalid_argument("DFlash PP relay: capture layer " +
                                        std::to_string(cap_lid) +
                                        " is not owned by any PP stage");
        }
        target_owner_stage[i] = owner;
        if (owner + 1U < pp_sz) { any_before_last = true; }
    }

    if (!any_before_last) { return plan; }

    plan.active        = true;
    plan.total_targets = nt;
    plan.layer_to_relay_slot.assign(total_model_layers, -1);

    std::vector<std::uint32_t> all_plane_to_target;
    all_plane_to_target.reserve(nt);

    std::uint32_t emitted = 0U;
    for (std::uint32_t s = 0U; s < pp_sz; ++s) {
        const std::uint32_t before = emitted;
        std::uint32_t local        = 0U;
        for (std::uint32_t t_idx = 0U; t_idx < nt; ++t_idx) {
            if (target_owner_stage[t_idx] != s) { continue; }
            const std::uint32_t plane = emitted++;
            ++local;
            all_plane_to_target.push_back(t_idx);
            if (s == pp_rk) {
                plan.layer_to_relay_slot[target_cap_layers[t_idx]] =
                    static_cast<std::int32_t>(plane);
            }
        }
        if (s == pp_rk) {
            plan.incoming_slots = before;
            plan.local_slots    = local;
            plan.outgoing_slots = before + local;
        }
    }

    if (plan.is_last_stage) {
        plan.relay_plane_to_target_idx = std::move(all_plane_to_target);
        plan.relay_is_identity         = true;
        for (std::uint32_t p = 0U; p < nt; ++p) {
            if (plan.relay_plane_to_target_idx[p] != p) {
                plan.relay_is_identity = false;
                break;
            }
        }
    }

    return plan;
}

DFlashRaggedRelayWindow plan_dflash_ragged_relay_window(const DFlashPpRelayPlan& plan,
                                                        std::span<const std::int32_t> host_cu,
                                                        std::int32_t max_seqlen) {
    DFlashRaggedRelayWindow out{};
    if (host_cu.size() < 2U) { return out; }
    const std::int32_t S = static_cast<std::int32_t>(host_cu.size() - 1U);
    const std::int32_t N = host_cu.back();
    if (N <= 0) { return out; }

    std::int32_t observed_max = max_seqlen;
    if (observed_max <= 0) {
        for (std::int32_t b = 0; b < S; ++b) {
            observed_max = std::max(observed_max, host_cu[static_cast<std::size_t>(b + 1)] -
                                                      host_cu[static_cast<std::size_t>(b)]);
        }
    }

    out.src_tokens   = N;
    out.total_tokens = N;
    out.max_seqlen   = observed_max;
    out.clipped      = false;
    out.contiguous   = true;

    if (!plan.active || !plan.is_swa_only || plan.swa_capacity == 0U) { return out; }
    const std::int32_t cap = static_cast<std::int32_t>(plan.swa_capacity);
    if (N <= cap || (S > 1 && observed_max <= cap)) { return out; }

    out.clipped = true;
    out.clipped_cu.resize(static_cast<std::size_t>(S + 1), 0);
    out.src_starts.resize(static_cast<std::size_t>(S), 0);
    if (S == 1) {
        out.contiguous       = true;
        out.contiguous_begin = N - cap;
        out.total_tokens     = cap;
        out.max_seqlen       = cap;
        out.clipped_cu[0]    = 0;
        out.clipped_cu[1]    = cap;
        out.src_starts[0]    = N - cap;
        return out;
    }

    out.contiguous          = false;
    std::int32_t cursor     = 0;
    std::int32_t clipped_mx = 0;
    for (std::int32_t b = 0; b < S; ++b) {
        const std::int32_t beg  = host_cu[static_cast<std::size_t>(b)];
        const std::int32_t end  = host_cu[static_cast<std::size_t>(b + 1)];
        const std::int32_t len  = std::max<std::int32_t>(0, end - beg);
        const std::int32_t keep = std::min(cap, len);
        out.src_starts[static_cast<std::size_t>(b)]     = end - keep;
        out.clipped_cu[static_cast<std::size_t>(b)]     = cursor;
        cursor += keep;
        clipped_mx = std::max(clipped_mx, keep);
    }
    out.clipped_cu[static_cast<std::size_t>(S)] = cursor;
    out.total_tokens                            = cursor;
    out.max_seqlen                              = clipped_mx;
    return out;
}

} // namespace ninfer::models::common::dflash
