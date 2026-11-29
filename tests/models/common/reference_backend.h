#pragma once

#include "models/common/moe/dispatch_policy.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::moe {

// L0 exact FP32 reference MoE backend (math oracle for Tier 0 tests).
// Implements the exact deduplicated dispatch -> compact expert-grouped compute ->
// local partial weighted FP32 combine -> return A2A -> final FP32 combine algorithm
// across an arbitrary EP cluster, including ZeroSource ranks (T=0, nullptr/PROT_NONE x!).
class ReferenceMoeBackend {
public:
    using ExpertEvalFn = std::function<void(std::uint32_t global_expert,
                                            std::span<const float> x_token,
                                            std::span<float> y_token)>;

    struct RankInput {
        std::uint32_t tokens = 0;
        // May be nullptr / PROT_NONE when tokens == 0 (ZeroSource!).
        const float* x = nullptr; // [tokens, hidden] row-major FP32
        std::span<const std::int32_t> route_ids;     // [tokens * top_k]
        std::span<const float> route_weights;        // [tokens * top_k]
    };

    struct ExecutionReport {
        std::vector<std::vector<float>> outputs; // [ep_size][tokens * hidden]
        std::uint64_t total_wire_tokens_sent = 0;
        std::uint64_t total_wire_routes_sent = 0;
        std::uint64_t total_dummy_bytes      = 0;
        std::vector<std::uint32_t> local_expert_evals_per_rank;
    };

    // Executes one coupled EP layer across all `ep_size` ranks using the exact GPU dispatch table.
    [[nodiscard]] static ExecutionReport
    execute_cluster(std::uint32_t hidden, std::uint32_t top_k,
                    const ExpertPlacementTable& placement,
                    std::span<const MoeDispatchPolicy::RankGeometry> geometries,
                    std::span<const RankInput> inputs, const ExpertEvalFn& eval_expert) {
        const auto ep_size = placement.ep_size;
        if (geometries.size() != ep_size || inputs.size() != ep_size)
            throw std::invalid_argument("ReferenceMoeBackend requires ep_size ranks");

        struct RouteMeta {
            std::uint32_t unique_idx;
            std::int32_t expert_id;
            float weight;
        };
        struct PeerPacket {
            std::vector<std::uint32_t> orig_tokens; // origin rank token indices
            std::vector<float> unique_x;            // [unique_count * hidden]
            std::vector<RouteMeta> routes;
        };

        // 1. Dispatch phase: each rank packs deduplicated unique tokens + route metadata per peer.
        //    ZeroSource ranks (tokens == 0) NEVER dereference inputs[r].x!
        std::vector<std::vector<PeerPacket>> dispatch(ep_size, std::vector<PeerPacket>(ep_size));
        ExecutionReport report;
        report.outputs.resize(ep_size);
        report.local_expert_evals_per_rank.assign(ep_size, 0);

        for (std::uint32_t r = 0; r < ep_size; ++r) {
            const auto& in = inputs[r];
            report.outputs[r].assign(std::size_t(in.tokens) * hidden, 0.0f);
            if (in.tokens == 0) continue; // Strictly never touch in.x!
            MoeDispatchPolicy policy(geometries[r], placement);
            const auto owners = policy.build_primary_owner_table();
            const auto slice  = policy.owned_tokens(in.tokens);
            std::vector<std::int32_t> token_to_unique(ep_size, -1);

            for (std::uint32_t t = slice.begin; t < slice.begin + slice.count; ++t) {
                std::fill(token_to_unique.begin(), token_to_unique.end(), -1);
                for (std::uint32_t k = 0; k < top_k; ++k) {
                    const auto idx = std::size_t(t) * top_k + k;
                    const auto e   = in.route_ids[idx];
                    if (e < 0) continue;
                    const float w   = in.route_weights[idx];
                    const auto peer = static_cast<std::uint32_t>(owners[static_cast<std::size_t>(e)]);
                    auto& pkt       = dispatch[r][peer];
                    if (token_to_unique[peer] < 0) {
                        token_to_unique[peer] = static_cast<std::int32_t>(pkt.orig_tokens.size());
                        pkt.orig_tokens.push_back(t);
                        const float* src = in.x + std::size_t(t) * hidden;
                        pkt.unique_x.insert(pkt.unique_x.end(), src, src + hidden);
                    }
                    pkt.routes.push_back(
                        {static_cast<std::uint32_t>(token_to_unique[peer]), e, w});
                }
            }
            for (std::uint32_t peer = 0; peer < ep_size; ++peer) {
                if (peer == r) continue;
                report.total_wire_tokens_sent += dispatch[r][peer].orig_tokens.size();
                report.total_wire_routes_sent += dispatch[r][peer].routes.size();
            }
        }

        // 2. Receiving rank executes compact expert-grouped SwiGLU + local partial FP32 combine.
        std::vector<std::vector<std::vector<float>>> combine(
            ep_size, std::vector<std::vector<float>>(ep_size));
        for (std::uint32_t r = 0; r < ep_size; ++r) {
            struct GroupedItem {
                std::uint32_t src_rank;
                std::uint32_t unique_idx;
                std::int32_t expert_id;
                float weight;
            };
            std::vector<std::vector<GroupedItem>> by_expert(placement.expert_count);
            for (std::uint32_t src = 0; src < ep_size; ++src) {
                const auto& pkt = dispatch[src][r];
                combine[r][src].assign(pkt.orig_tokens.size() * hidden, 0.0f);
                for (const auto& meta : pkt.routes) {
                    by_expert[static_cast<std::size_t>(meta.expert_id)].push_back(
                        {src, meta.unique_idx, meta.expert_id, meta.weight});
                }
            }
            std::vector<float> y_tmp(hidden);
            for (std::uint32_t e = 0; e < placement.expert_count; ++e) {
                if (by_expert[e].empty()) continue;
                // Verify rank r actually owns expert e!
                const auto& owners = placement.entries[e].ep_ranks;
                bool owned         = false;
                for (auto o : owners)
                    if (o == r) owned = true;
                if (!owned) throw std::logic_error("ReferenceMoeBackend routed to non-owner rank");
                for (const auto& item : by_expert[e]) {
                    const float* x_ptr = dispatch[item.src_rank][r].unique_x.data() +
                                         std::size_t(item.unique_idx) * hidden;
                    eval_expert(e, {x_ptr, hidden}, y_tmp);
                    ++report.local_expert_evals_per_rank[r];
                    float* dst = combine[r][item.src_rank].data() +
                                 std::size_t(item.unique_idx) * hidden;
                    for (std::uint32_t h = 0; h < hidden; ++h) dst[h] += item.weight * y_tmp[h];
                }
            }
        }

        // 3. Return combine: each origin rank accumulates received per-peer partial sums in FP32.
        for (std::uint32_t src = 0; src < ep_size; ++src) {
            if (inputs[src].tokens == 0) continue;
            for (std::uint32_t peer = 0; peer < ep_size; ++peer) {
                const auto& pkt  = dispatch[src][peer];
                const auto& recv = combine[peer][src];
                for (std::size_t u = 0; u < pkt.orig_tokens.size(); ++u) {
                    const auto t = pkt.orig_tokens[u];
                    float* out   = report.outputs[src].data() + std::size_t(t) * hidden;
                    const float* in = recv.data() + u * hidden;
                    for (std::uint32_t h = 0; h < hidden; ++h) out[h] += in[h];
                }
            }
        }
        return report;
    }

    // Direct single-rank baseline oracle (no EP split, exact FP32 sum_k w_{t,k} F_{e_{t,k}}(x_t)).
    [[nodiscard]] static std::vector<float>
    execute_single_rank_oracle(std::uint32_t hidden, std::uint32_t top_k, const RankInput& in,
                               const ExpertEvalFn& eval_expert) {
        std::vector<float> out(std::size_t(in.tokens) * hidden, 0.0f);
        if (in.tokens == 0) return out;
        std::vector<float> y_tmp(hidden);
        for (std::uint32_t t = 0; t < in.tokens; ++t) {
            const float* x_ptr = in.x + std::size_t(t) * hidden;
            float* dst         = out.data() + std::size_t(t) * hidden;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const auto idx = std::size_t(t) * top_k + k;
                const auto e   = in.route_ids[idx];
                if (e < 0) continue;
                eval_expert(static_cast<std::uint32_t>(e), {x_ptr, hidden}, y_tmp);
                const float w = in.route_weights[idx];
                for (std::uint32_t h = 0; h < hidden; ++h) dst[h] += w * y_tmp[h];
            }
        }
        return out;
    }
};

} // namespace ninfer::models::moe
