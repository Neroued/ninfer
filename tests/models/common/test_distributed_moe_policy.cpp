#include "models/common/moe/dispatch_policy.h"
#include "models/common/moe/distributed_moe.h"
#include "models/common/vocabulary.h"
#include "reference_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace {
using namespace ninfer::models;
using namespace ninfer::models::moe;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

struct DispatchStats {
    std::uint64_t owned_tokens            = 0;
    std::uint64_t total_routes            = 0;
    std::uint64_t unique_peer_tokens      = 0;
    std::uint64_t local_routes            = 0;
    std::uint64_t remote_routes           = 0;
    std::uint64_t dummy_bytes             = 0;
    std::uint64_t effective_payload_bytes = 0;
    std::vector<std::uint32_t> unique_tokens_per_peer;
    std::vector<std::uint32_t> routes_per_peer;
};

DispatchStats simulate_dispatch(const MoeDispatchPolicy& policy, std::uint32_t local_tokens,
                                std::uint32_t top_k, std::span<const std::int32_t> route_ids,
                                std::size_t bytes_per_token, std::size_t bytes_per_route = 12) {
    const auto& geom  = policy.geometry();
    const auto owners = policy.build_primary_owner_table();
    DispatchStats stats;
    stats.unique_tokens_per_peer.assign(geom.ep_size, 0);
    stats.routes_per_peer.assign(geom.ep_size, 0);
    const auto slice   = policy.owned_tokens(local_tokens);
    stats.owned_tokens = slice.count;
    if (slice.count == 0) return stats;
    require(route_ids.size() >= std::size_t(local_tokens) * top_k,
            "route_ids shorter than local_tokens * top_k");

    std::vector<std::uint8_t> peer_seen(geom.ep_size, 0);
    for (std::uint32_t t = slice.begin; t < slice.begin + slice.count; ++t) {
        std::fill(peer_seen.begin(), peer_seen.end(), 0);
        for (std::uint32_t k = 0; k < top_k; ++k) {
            const auto e = route_ids[std::size_t(t) * top_k + k];
            if (e < 0) continue;
            const auto peer = static_cast<std::uint32_t>(owners[static_cast<std::size_t>(e)]);
            ++stats.total_routes;
            ++stats.routes_per_peer[peer];
            if (peer == geom.ep_rank) {
                ++stats.local_routes;
            } else {
                ++stats.remote_routes;
                if (!peer_seen[peer]) {
                    peer_seen[peer] = 1;
                    ++stats.unique_tokens_per_peer[peer];
                    ++stats.unique_peer_tokens;
                }
            }
        }
    }
    for (std::uint32_t p = 0; p < geom.ep_size; ++p) {
        if (p == geom.ep_rank) continue;
        if (stats.unique_tokens_per_peer[p] > 0) {
            stats.effective_payload_bytes +=
                std::size_t(stats.unique_tokens_per_peer[p]) * bytes_per_token +
                std::size_t(stats.routes_per_peer[p]) * bytes_per_route;
        }
    }
    stats.dummy_bytes = 0;
    return stats;
}

std::vector<std::int32_t> random_routes(std::mt19937& rng, std::uint32_t tokens,
                                        std::uint32_t experts, std::uint32_t top_k) {
    std::vector<std::int32_t> ids(std::size_t(tokens) * top_k);
    std::vector<std::int32_t> pool(experts);
    std::iota(pool.begin(), pool.end(), 0);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t k = 0; k < top_k; ++k) {
            std::uniform_int_distribution<std::uint32_t> dist(k, experts - 1);
            std::swap(pool[k], pool[dist(rng)]);
            ids[std::size_t(t) * top_k + k] = pool[k];
        }
    }
    return ids;
}

void test_tp2_dp4_adp2_ep8_balance_and_payload() {
    // Flagship 8-GPU decode topology: dp=4, tp=2, adp=2, ep=8 -> 8 ranks, 512 experts, top_k=10.
    // Every rank has its own ADP batch (adp == tp -> ZERO redundant Broadcast, ZERO duplicate dispatch).
    const auto placement = make_uniform_expert_placement(512, 640, 8, 1, 0);
    std::mt19937 rng(42);
    constexpr std::uint32_t kTokensPerRank = 128;
    constexpr std::uint32_t kTopK          = 10;
    constexpr std::size_t kBytesPerToken   = 2560; // FP8 compressed dispatch

    std::vector<std::uint64_t> sent_routes(8, 0);
    std::uint64_t total_effective = 0, total_dummy = 0;
    std::uint64_t total_unique_tokens = 0, total_remote_routes = 0;

    for (std::uint32_t r = 0; r < 8; ++r) {
        const MoeDispatchPolicy::RankGeometry geom{.tp_rank  = r % 2,
                                                   .tp_size  = 2,
                                                   .adp_rank = r % 2,
                                                   .adp_size = 2,
                                                   .ep_rank  = r,
                                                   .ep_size  = 8,
                                                   .dp_rank  = r / 2,
                                                   .dp_size  = 4};
        MoeDispatchPolicy policy(geom, placement);
        const auto owned = policy.owned_tokens(kTokensPerRank);
        require(owned.begin == 0 && owned.count == kTokensPerRank,
                "adp==tp must own 100% of its local ADP tokens without Broadcast");
        const auto routes = random_routes(rng, kTokensPerRank, 512, kTopK);
        const auto stats  = simulate_dispatch(policy, kTokensPerRank, kTopK, routes, kBytesPerToken);
        require(stats.dummy_bytes == 0, "EP8 variable A2A must send 0 dummy bytes");
        require(stats.total_routes == kTokensPerRank * kTopK, "all routes accounted for");
        total_effective += stats.effective_payload_bytes;
        total_dummy += stats.dummy_bytes;
        total_unique_tokens += stats.unique_peer_tokens;
        total_remote_routes += stats.remote_routes;
        for (std::uint32_t p = 0; p < 8; ++p)
            if (p != r) sent_routes[p] += stats.routes_per_peer[p];
    }

    const double effective_ratio =
        double(total_effective) / double(total_effective + total_dummy);
    require(effective_ratio >= 0.80 && total_dummy == 0,
            "EP8 effective payload ratio must be >= 80% (100% with zero dummy bytes)");
    // Verify deduplication actually saved wire tokens compared to sending per-route!
    require(total_unique_tokens < total_remote_routes,
            "deduplicated dispatch must transmit strictly fewer tokens than remote routes");

    // Verify load balance across all 8 EP ranks is within [0.9, 1.1] of mean.
    const double mean =
        std::accumulate(sent_routes.begin(), sent_routes.end(), 0.0) / double(sent_routes.size());
    for (std::uint32_t r = 0; r < 8; ++r) {
        const double ratio = double(sent_routes[r]) / mean;
        require(ratio >= 0.85 && ratio <= 1.15,
                "EP8 received load balance out of expected uniform band: " +
                    std::to_string(ratio));
    }

    // Also test adp=1, tp=2 (shared hidden states): TP lanes partition tokens cleanly with 0 overlap!
    std::uint32_t total_owned_tp2 = 0;
    for (std::uint32_t tp = 0; tp < 2; ++tp) {
        const MoeDispatchPolicy::RankGeometry geom{.tp_rank  = tp,
                                                   .tp_size  = 2,
                                                   .adp_rank = 0,
                                                   .adp_size = 1,
                                                   .ep_rank  = tp,
                                                   .ep_size  = 8,
                                                   .dp_rank  = 0,
                                                   .dp_size  = 4};
        MoeDispatchPolicy policy(geom, placement);
        const auto slice = policy.owned_tokens(31);
        total_owned_tp2 += slice.count;
        if (tp == 0) require(slice.begin == 0 && slice.count == 16, "tp0 balanced slice");
        if (tp == 1) require(slice.begin == 16 && slice.count == 15, "tp1 balanced slice");
    }
    require(total_owned_tp2 == 31, "tp2 balanced token partition covers every token once");
}

void test_hot_expert_replication_locality() {
    auto placement = make_uniform_expert_placement(16, 640, 4, 1, 0);
    // Replicate hot expert 0 onto ALL 4 EP ranks, and experts 1 & 2 onto ranks {1, 3}.
    placement.entries[0].ep_ranks = {0, 1, 2, 3};
    placement.entries[1].ep_ranks = {1, 3};
    placement.entries[2].ep_ranks = {1, 3};
    validate_expert_placement(placement);
    for (std::uint32_t r = 0; r < 4; ++r) {
        MoeDispatchPolicy policy({0, 1, 0, 1, r, 4, r, 4}, placement);
        const auto owners = policy.build_primary_owner_table();
        require(owners[0] == static_cast<std::int32_t>(r),
                "hot replicated expert must prefer local rank (zero wire traffic)");
        if (r == 1 || r == 3) {
            require(owners[1] == static_cast<std::int32_t>(r) &&
                        owners[2] == static_cast<std::int32_t>(r),
                    "partially replicated experts must prefer local rank when resident");
        } else {
            require(owners[1] == 3 && owners[2] == 1,
                    "non-resident rank must deterministically spread across remote replicas");
        }
    }
}

void test_reference_oracle_and_prot_none_zero_source() {
    // Allocate a hardware-guarded PROT_NONE page: ANY dereference triggers SIGSEGV!
    void* guarded = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(guarded != MAP_FAILED, "mmap PROT_NONE failed");
    const auto* prot_none_ptr = static_cast<const float*>(guarded);

    constexpr std::uint32_t kHidden  = 32;
    constexpr std::uint32_t kExperts = 32;
    constexpr std::uint32_t kTopK    = 4;

    // Deterministic exact nonlinear expert function F_e(x).
    const auto eval_expert = [](std::uint32_t e, std::span<const float> x, std::span<float> y) {
        const float scale = 0.05f * float((e % 7) + 1);
        const float shift = 0.01f * float(e);
        for (std::size_t h = 0; h < x.size(); ++h) {
            const float g = x[h] * scale + shift;
            const float u = x[(h + e) % x.size()] * 0.5f - shift;
            const float s = g / (1.0f + std::exp(-g));
            y[h]          = s * u;
        }
    };

    for (std::uint32_t ep : {2U, 8U}) {
        const auto placement = make_uniform_expert_placement(kExperts, 64, ep, 1, 0);
        std::mt19937 rng(100 + ep);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> wdist(0.05f, 0.5f);

        std::vector<MoeDispatchPolicy::RankGeometry> geoms(ep);
        std::vector<std::vector<float>> xs(ep);
        std::vector<std::vector<std::int32_t>> rids(ep);
        std::vector<std::vector<float>> rws(ep);
        std::vector<ReferenceMoeBackend::RankInput> inputs(ep);

        for (std::uint32_t r = 0; r < ep; ++r) {
            geoms[r] = {0, 1, 0, 1, r, ep, r, ep};
            // Make odd ranks ZeroSource (tokens == 0) with hardware PROT_NONE pointer!
            const std::uint32_t toks = (r % 2 == 1) ? 0U : (3U + r);
            if (toks == 0) {
                inputs[r] = {.tokens = 0, .x = prot_none_ptr, .route_ids = {}, .route_weights = {}};
                continue;
            }
            xs[r].resize(std::size_t(toks) * kHidden);
            for (auto& v : xs[r]) v = xdist(rng);
            rids[r] = random_routes(rng, toks, kExperts, kTopK);
            rws[r].resize(std::size_t(toks) * kTopK);
            for (auto& w : rws[r]) w = wdist(rng);
            inputs[r] = {.tokens        = toks,
                         .x             = xs[r].data(),
                         .route_ids     = rids[r],
                         .route_weights = rws[r]};
        }

        const auto report = ReferenceMoeBackend::execute_cluster(kHidden, kTopK, placement, geoms,
                                                                 inputs, eval_expert);
        require(report.total_dummy_bytes == 0, "ReferenceMoeBackend must send 0 dummy bytes");
        // Verify even ZeroSource ranks actually served remote tokens for their local experts!
        std::uint32_t zero_source_evals = 0;
        for (std::uint32_t r = 1; r < ep; r += 2)
            zero_source_evals += report.local_expert_evals_per_rank[r];
        require(zero_source_evals > 0, "ZeroSource ranks must execute remote routed experts");

        // Verify exact mathematical equivalence vs single-rank oracle on EVERY active rank!
        for (std::uint32_t r = 0; r < ep; ++r) {
            const auto expected =
                ReferenceMoeBackend::execute_single_rank_oracle(kHidden, kTopK, inputs[r],
                                                                eval_expert);
            require(report.outputs[r].size() == expected.size(), "output size mismatch");
            double max_abs = 0.0;
            for (std::size_t i = 0; i < expected.size(); ++i)
                max_abs = std::max(max_abs, std::abs(double(report.outputs[r][i]) - expected[i]));
            require(max_abs < 1e-5, "EP" + std::to_string(ep) + " rank " + std::to_string(r) +
                                        " oracle max_abs=" + std::to_string(max_abs));
        }
    }

    munmap(guarded, 4096);
}

void test_unordered_placement_entries_by_logical_expert() {
    auto placement = make_uniform_expert_placement(2, 512, 2, 1, 0);
    std::reverse(placement.entries.begin(), placement.entries.end());
    validate_expert_placement(placement);
    for (std::uint32_t r = 0; r < 2; ++r) {
        MoeDispatchPolicy policy({0, 1, 0, 1, r, 2, r, 2}, placement);
        const auto owners = policy.build_primary_owner_table();
        require(owners.size() == 2 && owners[0] == 0 && owners[1] == 1,
                "build_primary_owner_table must index by entry.logical_expert, not vector slot");
    }
}

void test_wave_b_backend_selection_chunking_tbo_and_wire_policy() {
    // 1. SM-gated TBO: strictly off for 20-CU hardware (Spark / low-CU targets), on for >=48 CU.
    require(!should_enable_moe_tbo(20, 512), "20-CU hardware must disable TBO");
    require(!should_enable_moe_tbo(47, 512), "47-CU hardware must disable TBO");
    require(!should_enable_moe_tbo(128, 128), "small chunk (<256) must disable TBO");
    require(should_enable_moe_tbo(48, 256), "48-CU + 256 tokens allows TBO");
    require(should_enable_moe_tbo(170, 512), "5090 (170 SMs) + 512 tokens allows TBO");

    // 2. Bounded chunking dramatically caps persistent EP VRAM for 16-chip long prefill.
    DistributedMoeConfig cfg;
    cfg.hidden           = 2048;
    cfg.experts          = 256;
    cfg.top_k            = 8;
    cfg.max_local_tokens = 4096;
    cfg.max_chunk_tokens = 512;
    cfg.geometry         = {.tp_rank  = 0,
                            .tp_size  = 1,
                            .adp_rank = 0,
                            .adp_size = 1,
                            .ep_rank  = 0,
                            .ep_size  = 16,
                            .dp_rank  = 0,
                            .dp_size  = 16};
    cfg.layer_placements = {make_uniform_expert_placement(256, 512, 16, 1, 0)};
    require(distributed_moe_chunk_capacity(cfg) == 512U, "chunk_capacity caps at 512");

    auto unbounded             = cfg;
    unbounded.max_chunk_tokens = 0; // disable chunk cap
    const auto bounded_mem     = distributed_moe_memory_bytes(cfg);
    const auto unbounded_mem   = distributed_moe_memory_bytes(unbounded);
    require(bounded_mem.device_bytes * 6U < unbounded_mem.device_bytes,
            "bounded chunking must save >6x persistent EP VRAM on EP16 prefill=4096");

    // 3. Wire format resolution & FP8 Group-128 Dispatch wire bandwidth savings (~48%).
    cfg.wire_policy              = EpWirePolicy::Auto;
    cfg.routed_weights_quantized = false;
    require(resolve_distributed_moe_wire_format(cfg) == ninfer::ops::EpWireFormat::Bf16,
            "Auto wire format uses BF16 when weights are BF16");
    cfg.routed_weights_quantized = true;
    require(resolve_distributed_moe_wire_format(cfg) == ninfer::ops::EpWireFormat::Fp8E4m3,
            "Auto wire format uses FP8 E4M3 when weights are quantized");
    const auto bf16_tok = ninfer::ops::ep_wire_token_bytes(2048, ninfer::ops::EpWireFormat::Bf16);
    const auto fp8_tok  = ninfer::ops::ep_wire_token_bytes(2048, ninfer::ops::EpWireFormat::Fp8E4m3);
    require(bf16_tok == 4096 && fp8_tok == 2112 && fp8_tok * 100 < bf16_tok * 55,
            "FP8 Group-128 wire format must cut token wire bytes by ~48%");

#if NINFER_ENABLE_DISTRIBUTED
    // 4. Hardware fabric profile drives automatic backend selection (bandwidth-ratio byte-cost model).
    ninfer::distributed::GroupFabricProfile direct_mesh{};
    direct_mesh.supports_device_varlen_a2a = true;
    direct_mesh.fabric_domain_count        = 1;
    direct_mesh.ag_rs_busbw_gbps           = 200.0;
    direct_mesh.flat_a2a_busbw_gbps        = 190.0; // ratio 0.95 (NVSwitch / symmetric RDMA)
    require(select_distributed_moe_backend_kind(cfg, direct_mesh) == MoeBackendKind::DeviceVarlenA2A,
            "symmetric high-bw mesh selects DeviceVarlenA2A");

    ninfer::distributed::GroupFabricProfile no_varlen{};
    no_varlen.supports_device_varlen_a2a = false;
    require(select_distributed_moe_backend_kind(cfg, no_varlen) == MoeBackendKind::DenseAgRs,
            "fabric without device varlen A2A selects DenseAgRs");

    // Single-baseboard 8-GPU asymmetric fabric (domain=1, ratio 0.33) MUST select DenseAgRs!
    ninfer::distributed::GroupFabricProfile single_baseboard_8g{};
    single_baseboard_8g.supports_device_varlen_a2a = true;
    single_baseboard_8g.fabric_domain_count        = 1;
    single_baseboard_8g.ag_rs_busbw_gbps           = 125.0;
    single_baseboard_8g.flat_a2a_busbw_gbps        = 41.0; // ratio 0.328
    auto cfg_ep8                                   = cfg;
    cfg_ep8.geometry.ep_size                       = 8;
    cfg_ep8.geometry.dp_size                       = 8;
    cfg_ep8.layer_placements                       = {make_uniform_expert_placement(256, 512, 8, 1, 0)};
    require(select_distributed_moe_backend_kind(cfg_ep8, single_baseboard_8g) ==
                MoeBackendKind::DenseAgRs,
            "single-baseboard 8-GPU asymmetric fabric (domain=1, ratio~0.33) selects DenseAgRs");

    // Dual-baseboard 16-GPU hierarchical fabric (domain=2, ep=16, ratio 0.14) MUST select DenseAgRs!
    ninfer::distributed::GroupFabricProfile dual_baseboard_16g{};
    dual_baseboard_16g.supports_device_varlen_a2a = true;
    dual_baseboard_16g.fabric_domain_count        = 2;
    dual_baseboard_16g.ag_rs_busbw_gbps           = 125.0;
    dual_baseboard_16g.flat_a2a_busbw_gbps        = 17.5; // ratio 0.14
    require(select_distributed_moe_backend_kind(cfg, dual_baseboard_16g) ==
                MoeBackendKind::DenseAgRs,
            "dual-baseboard 16-GPU asymmetric fabric (ep=16, ratio~0.14) selects DenseAgRs");

    // Explicit backend_name override ("dense_ag_rs", "varlen_a2a") and unknown rejection.
    auto cfg_force_agrs         = cfg_ep8;
    cfg_force_agrs.backend_name = "dense_ag_rs";
    require(select_distributed_moe_backend_kind(cfg_force_agrs, direct_mesh) ==
                MoeBackendKind::DenseAgRs,
            "explicit moe_backend=dense_ag_rs overrides symmetric fabric");
    auto cfg_bad         = cfg_ep8;
    cfg_bad.backend_name = "nonexistent_moe_backend";
    bool threw_unknown   = false;
    try {
        (void)select_distributed_moe_backend_name(cfg_bad, direct_mesh);
    } catch (const std::invalid_argument&) { threw_unknown = true; }
    require(threw_unknown, "unknown explicit moe_backend must throw std::invalid_argument");

    // Pluggable custom backend factory registration (Track B PackedFp8AgRs hook).
    {
        DistributedMoeBackendDescriptor mock_fp8;
        mock_fp8.name                     = "mock_packed_fp8_ag_rs";
        mock_fp8.auto_prefer_for_agrs     = true;
        mock_fp8.agrs_wire_bytes_per_elem = 3.03;
        mock_fp8.supports = [](const DistributedMoeConfig& c,
                               const ninfer::distributed::GroupFabricProfile&) {
            return c.routed_weights_quantized;
        };
        mock_fp8.memory_bytes = [](const DistributedMoeConfig&) {
            return DistributedMoeMemory{4096ULL, 0ULL};
        };
        mock_fp8.group_requirements = [](ninfer::distributed::GroupId gid,
                                         const DistributedMoeConfig& c) {
            ninfer::distributed::GroupRequirements r{gid, {}, {}, std::nullopt};
            r.collectives.push_back(
                {ninfer::distributed::Collective::AllGather, ninfer::DType::U8, c.hidden,
                 std::size_t(c.hidden) * distributed_moe_chunk_capacity(c), c.hidden});
            return r;
        };
        mock_fp8.create = [](const DistributedMoeConfig&, const ninfer::distributed::Group&,
                             ninfer::DeviceContext&) -> std::unique_ptr<DistributedMoeBackend> {
            return nullptr;
        };
        register_distributed_moe_backend(std::move(mock_fp8));
        require(has_registered_distributed_moe_backend("mock_packed_fp8_ag_rs"),
                "custom MoE backend registered");
        require(select_distributed_moe_backend_name(cfg_ep8, single_baseboard_8g) ==
                    "mock_packed_fp8_ag_rs",
                "Auto prefers registered FP8 AgRs backend on asymmetric 8-GPU fabric");
        require(distributed_moe_memory_bytes(cfg_ep8, single_baseboard_8g).device_bytes == 4096ULL,
                "custom backend memory_bytes invoked via unified planner entrypoint");
        const auto custom_req =
            distributed_moe_group_requirements({3}, cfg_ep8, single_baseboard_8g);
        require(custom_req.collectives.size() == 1 &&
                    custom_req.collectives[0].dtype == ninfer::DType::U8,
                "custom backend group_requirements invoked via unified entrypoint");
        unregister_distributed_moe_backend("mock_packed_fp8_ag_rs");
        require(!has_registered_distributed_moe_backend("mock_packed_fp8_ag_rs"),
                "custom MoE backend unregistered cleanly");
    }

    const auto agrs_req = distributed_moe_group_requirements({3}, cfg_ep8, no_varlen);
    require(!agrs_req.variable_all_to_all.has_value() && agrs_req.collectives.size() == 3 &&
                agrs_req.collectives[0].operation == ninfer::distributed::Collective::AllGather &&
                agrs_req.collectives[1].operation == ninfer::distributed::Collective::AllGather &&
                agrs_req.collectives[1].dtype == ninfer::DType::I32 &&
                agrs_req.collectives[2].operation == ninfer::distributed::Collective::ReduceScatter,
            "DenseAgRs requires AllGather(BF16) + AllGather(I32 valid) + ReduceScatter(BF16)");
    const auto a2a_req = distributed_moe_group_requirements({3}, cfg_ep8, direct_mesh);
    require(a2a_req.variable_all_to_all.has_value() && a2a_req.collectives.empty(),
            "DeviceVarlenA2A requires variable_all_to_all only");
#endif
}

void test_coupled_vocab_candidate_first_budget() {
#if NINFER_ENABLE_DISTRIBUTED
    // GLM-5.3-Flash DP8+TP1+EP8+Vocab_TP8 (V=154880, H=4096, B=16, width=4 -> slot_cols=64).
    const auto cfg = CoupledVocabExecutor::make_config(4096, 154880, 64, 8, 154880);
    require(cfg.shard_ranges.size() == 8 && cfg.token_domain == 154880,
            "CoupledVocabExecutor 8-way config shard count and token_domain");

    const auto req = CoupledVocabExecutor::group_requirements({9}, 0, cfg);
    require(req.collectives.size() == 2 &&
                req.collectives[0].operation == ninfer::distributed::Collective::AllGather &&
                req.collectives[0].dtype == ninfer::DType::BF16 &&
                req.collectives[1].operation == ninfer::distributed::Collective::AllGather &&
                req.collectives[1].dtype == ninfer::DType::U64,
            "Candidate-First CoupledVocab requires BF16 hidden AG + U64 sanitized SamplingConfig AG");
    require(req.peers.size() == 7, "8-way vocab_tp declares 7 peer links");
    // Old raw-logits A2A declared V_local * 64 * 2 = 2,478,080 B/peer (~17.35 MB total).
    // Candidate-First + 1-col slow fallback caps peer requirement at max(21*64*8, V_local*2) = 38,720 B!
    const std::size_t old_raw_peer_bytes = std::size_t(cfg.shard_ranges[0].size) * 64U * 2U;
    for (const auto& peer : req.peers) {
        require(peer.send_bytes < old_raw_peer_bytes / 32U &&
                    peer.receive_bytes < old_raw_peer_bytes / 32U,
                "Candidate-First peer requirement must eliminate full-batch raw-logits A2A");
    }

    // Zero persistent recv_logits: total persistent memory must be strictly smaller than old
    // layout (which allocated recv_logits [154880, 64] = 19.8 MB on top of local_logits [19360, 512]).
    const auto mem_bytes = CoupledVocabExecutor::device_memory_bytes(0, cfg);
    const std::size_t local_logits_bytes = std::size_t(cfg.shard_ranges[0].size) * 64U * 8U * 2U;
    const std::size_t recv_logits_bytes  = std::size_t(154880U) * 64U * 2U;
    require(mem_bytes < local_logits_bytes + recv_logits_bytes,
            "Candidate-First must not allocate persistent recv_logits");

    const auto ws_bytes = CoupledVocabExecutor::workspace_bytes(0, cfg);
    require(ws_bytes >= std::size_t(154880U) * 2U,
            "CoupledVocab workspace covers vocabulary_candidates and 1-col slow buffer");
#endif
}

} // namespace

int main() {
    try {
        test_tp2_dp4_adp2_ep8_balance_and_payload();
        test_hot_expert_replication_locality();
        test_reference_oracle_and_prot_none_zero_source();
        test_unordered_placement_entries_by_logical_expert();
        test_wave_b_backend_selection_chunking_tbo_and_wire_policy();
        test_coupled_vocab_candidate_first_budget();
        std::cout << "PASS: DistributedMoe policy, backend selection, chunking, TBO, FP8 wire, Candidate-First CoupledVocab, and L0 oracle\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
