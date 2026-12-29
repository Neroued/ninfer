#include "../../../bench/ops/common/bench_harness.h"
#include "common/target_hardware.h"
#include "common/testing/base/reference.h"
#include "common/testing/linear/weight_factory.h"
#include "cuda_bridge.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::bench;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

constexpr std::size_t kMinRotatingBytes = 96ULL << 20;

template <class T>
DeviceBuffer upload_vec(int dev, const std::vector<T>& v) {
    DeviceBuffer buf(dev, std::max<std::size_t>(256, v.size() * sizeof(T)));
    if (!v.empty()) { buf.copy_from_host(v.data(), v.size() * sizeof(T)); }
    return buf;
}

// Measures rotating cold buffers (>= 96 MiB total footprint) with L2 eviction before every sample.
// Each rotating slot is captured into its own GraphBody runner (calls_per_sample=1) so every
// sample executes on distinct physical DRAM addresses after full 256 MiB LLC eviction.
TimingStats measure_rotating_cold(const L2FlushContext& flush,
                                  const std::vector<CapturedGraphRunner>& runners, int warmup,
                                  int repeat) {
    flush.validate_ready();
    flush.evict_host_cache_once();
    const std::size_t n = runners.size();
    const int warm      = std::max(warmup, 3);
    for (int i = 0; i < warm; ++i) { (void)runners[static_cast<std::size_t>(i) % n].sample_once(flush); }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeat));
    for (int i = 0; i < repeat; ++i) {
        samples.push_back(runners[static_cast<std::size_t>(i + warm) % n].sample_once(flush));
    }
    return CapturedGraphRunner::summarize_samples(samples);
}

// Paired interleaved ABBA over rotating cold runners (slot s runs A then B or B then A).
std::pair<TimingStats, TimingStats> measure_rotating_paired(
    const L2FlushContext& flush, const std::vector<CapturedGraphRunner>& a_runners,
    const std::vector<CapturedGraphRunner>& b_runners, int warmup, int repeat) {
    flush.validate_ready();
    flush.evict_host_cache_once();
    const std::size_t n = a_runners.size();
    const int warm      = std::max(warmup, 3);
    std::vector<double> sa, sb;
    sa.reserve(static_cast<std::size_t>(repeat));
    sb.reserve(static_cast<std::size_t>(repeat));
    for (int j = -warm; j < repeat; ++j) {
        const std::size_t slot = static_cast<std::size_t>(j + warm) % n;
        const bool b_first     = ((j & 1) != 0);
        if (!b_first) {
            const double ta = a_runners[slot].sample_once(flush);
            const double tb = b_runners[slot].sample_once(flush);
            if (j >= 0) {
                sa.push_back(ta);
                sb.push_back(tb);
            }
        } else {
            const double tb = b_runners[slot].sample_once(flush);
            const double ta = a_runners[slot].sample_once(flush);
            if (j >= 0) {
                sa.push_back(ta);
                sb.push_back(tb);
            }
        }
    }
    return {CapturedGraphRunner::summarize_samples(sa), CapturedGraphRunner::summarize_samples(sb)};
}

struct BenchOptions {
    std::string suite    = "all";
    std::string ncu_case = "";
    int filter_v         = 0;
    int filter_b         = 0;
    int warmup           = 4;
    int repeat           = 15;
    bool quick           = false;
};

void run_markov_suite(const DeviceContext& dev, L2FlushContext& flush, const HardwareRoofline& rf,
                      const BenchOptions& opt) {
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int dev_id  = dev.device_id();
    const double peak_read = rf.sustained_read_gbs;

    constexpr int kVFull = 129280;
    constexpr int kRank  = 256;
    constexpr int kMaxB  = 64;
    constexpr int kD     = 5;
    constexpr int kStep  = 2;

    const MeasureConfig mcfg{
        .cache            = CacheProtocol::ColdPerCall,
        .timing           = TimingMode::GraphBody,
        .warmup           = opt.warmup,
        .repeat           = opt.repeat,
        .calls_per_sample = 1,
    };

    std::printf("\n=== MARKOV LOGITS CANDIDATES (Fused Lookup vs Separate Embedding+Markov, Spark SM121a) ===\n");
    std::printf("Hardware Roofline: Cold UMA Read=%.2f GB/s (live=%.2f GB/s), L2=%.0f MiB\n",
                peak_read, rf.live_read_gbs, static_cast<double>(rf.l2_bytes) / (1024.0 * 1024.0));
    std::printf("%-7s %-3s %-15s %-11s %-4s | %8s %8s %7s %6s | %8s %7s %6s | %7s %7s | %s\n",
                "V_local", "B", "Mode", "Format", "EOut", "Fus_us", "Min_us", "GB/s", "RF%",
                "Sep_us", "SepGB/s", "SepRF%", "Gain_us", "Gain%", "Status");

    // 2 rotating copies of embed_table [129280, 256] BF16 (66.2 MiB each -> 132.4 MiB > 96 MiB)
    constexpr int kSlots = 2;
    std::vector<TestWeightBundle> tables;
    tables.reserve(kSlots);
    for (int s = 0; s < kSlots; ++s) {
        tables.push_back(make_test_weight(dev, QType::BF16, kVFull, kRank, 9001ULL + s, 0.1F, false));
    }

    // Build shared drafts, prev_tokens (strided view into drafts[kStep-1, :]), live_rows, grammar
    // mask
    std::vector<int> h_drafts(kD * kMaxB);
    std::vector<int> h_prev_contig(kMaxB);
    std::vector<int> h_live(kMaxB, 1);
    for (int b = 0; b < kMaxB; ++b) {
        for (int s = 0; s < kD; ++s) {
            h_drafts[b * kD + s] = static_cast<int>((b * 1973 + s * 3571 + 17) % kVFull);
        }
        h_prev_contig[b] = h_drafts[b * kD + (kStep - 1)];
    }
    auto d_drafts      = upload_vec(dev_id, h_drafts);
    auto d_prev_contig = upload_vec(dev_id, h_prev_contig);
    auto d_live        = upload_vec(dev_id, h_live);

    // Markov proposal uses the draft prefix and a shared grammar mask.
    constexpr int kMaskStride = (kVFull + 31) / 32;
    std::vector<std::uint32_t> h_mask(static_cast<std::size_t>(kD) * kMaskStride, 0xFFFFFFFFU);
    for (std::size_t i = 0; i < h_mask.size(); ++i) {
        h_mask[i] = ((i % 7) == 0) ? 0xFEFEFEFEU : 0xFFFFFFFFU;
    }
    auto d_mask = upload_vec(dev_id, h_mask);

    std::vector<SamplingRowDesc> h_cfg_stoch(kMaxB);
    std::vector<SamplingRowDesc> h_cfg_full(kMaxB);
    for (int b = 0; b < kMaxB; ++b) {
        auto& c         = h_cfg_stoch[b];
        c.temperature   = 0.8F;
        c.top_k         = 20;
        c.top_p         = 0.95F;
        c.min_p         = 0.05F;
        c.seed          = 202601ULL + b;

        auto& f                = h_cfg_full[b];
        f                      = c;
        f.presence_penalty     = 0.2F;
        f.frequency_penalty    = 0.1F;
        f.repetition_penalty   = 1.15F;
        f.flags = SamplingRowDesc::kFlagHasMask | SamplingRowDesc::kFlagHasOutputPen |
                  SamplingRowDesc::kFlagHasFreqPen | SamplingRowDesc::kFlagHasRepPen;
        f.mask_slot            = 0;
        f.num_banned_tokens    = 2;
        f.banned_tokens[0]     = 2;
        f.banned_tokens[1]     = 129279;
        f.min_tokens_remaining = kD;
    }
    auto d_greedy    = upload_vec(dev_id, std::vector<SamplingRowDesc>(kMaxB));
    auto d_cfg_stoch = upload_vec(dev_id, h_cfg_stoch);
    auto d_cfg_full  = upload_vec(dev_id, h_cfg_full);

    struct ModeSpec {
        const char* name;
        int cap;
        bool stochastic;
        bool penalties_mask;
    };
    const std::vector<ModeSpec> modes = {
        {"Greedy_K1", 1, false, false},
        {"Stoch_K20", 20, true, false},
        {"Stoch_K20_PenM", 20, true, true},
    };
    const std::vector<CandidateFormat> fmts = {CandidateFormat::Keys, CandidateFormat::KeysWithLse};
    const std::vector<int> v_list           = {64640, 129280};
    const std::vector<int> b_list           = {1, 2, 4, 8, 16, 32, 64};

    for (const int V : v_list) {
        if (opt.filter_v > 0 && opt.filter_v != V) { continue; }
        const int token_begin = (V == 64640) ? 64640 : 0;

        // Allocate rotating heads and base_logits so total rotating set >= 96 MiB!
        const std::size_t head_bytes = static_cast<std::size_t>(V) * kRank * 2ULL;
        const int num_slots =
            std::max(2, static_cast<int>((kMinRotatingBytes + head_bytes - 1) / head_bytes));
        std::vector<TestWeightBundle> heads;
        std::vector<DeviceBuffer> bases;
        heads.reserve(num_slots);
        bases.reserve(num_slots);
        for (int s = 0; s < num_slots; ++s) {
            heads.push_back(make_test_weight(dev, QType::BF16, V, kRank, 9100ULL + V + s, 0.1F, false));
            DeviceBuffer base_buf(dev_id, static_cast<std::size_t>(V) * kMaxB * 2ULL);
            fill_bf16_uniform_kernel<<<1024, 256, 0, stream>>>(
                reinterpret_cast<__nv_bfloat16*>(base_buf.data()),
                static_cast<std::size_t>(V) * kMaxB, 9200ULL + s, -2.0F, 2.0F);
            bases.push_back(std::move(base_buf));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        DeviceBuffer d_emb_tmp(dev_id, static_cast<std::size_t>(kRank) * kMaxB * 2ULL);
        DeviceBuffer d_emb_out(dev_id, static_cast<std::size_t>(kRank) * kMaxB * 2ULL);
        DeviceBuffer d_out(dev_id, sizeof(std::int64_t) * (kMarkovProposalCandidates + 1) * kMaxB);
        const std::size_t ws_bytes = markov_logits_candidates_workspace_capacity_bytes(
            V, kMaxB, kMarkovProposalCandidates, CandidateFormat::KeysWithLse);
        DeviceBuffer d_ws(dev_id, std::max<std::size_t>(256, ws_bytes));
        WorkspaceArena ws(d_ws.span());

        for (const int B : b_list) {
            if (opt.filter_b > 0 && opt.filter_b != B) { continue; }
            for (const auto& mode : modes) {
                for (const auto fmt : fmts) {
                    const std::vector<bool> eout_list =
                        (opt.quick && (fmt == CandidateFormat::KeysWithLse || mode.penalties_mask))
                            ? std::vector<bool>{true}
                            : std::vector<bool>{false, true};
                    for (const bool eout : eout_list) {
                        // Optional NCU single-case mode
                        char case_id[128];
                        std::snprintf(case_id, sizeof(case_id), "markov_V%d_B%d_%s_%s_%s", V, B,
                                      mode.name, fmt == CandidateFormat::Keys ? "Keys" : "Lse",
                                      eout ? "eout1" : "eout0");
                        if (!opt.ncu_case.empty() && opt.ncu_case != case_id) { continue; }

                        const int width = mode.cap + (fmt != CandidateFormat::Keys ? 1 : 0);
                        Tensor drafts_t(d_drafts.span(), DType::I32, {kD, B});
                        Tensor prev_strided(
                            static_cast<std::int32_t*>(drafts_t.data) + (kStep - 1),
                            MemoryKind::Device, dev_id, DType::I32, {B});
                        prev_strided.nb[0] = static_cast<std::int64_t>(kD) * 4;
                        Tensor prev_contig(d_prev_contig.span(), DType::I32, {B});
                        Tensor live_t(d_live.span(), DType::I32, {B});
                        Tensor emb_tmp_t(d_emb_tmp.span(), DType::BF16, {kRank, B});
                        Tensor emb_out_t(d_emb_out.span(), DType::BF16, {kRank, B});
                        Tensor out_t(d_out.span(), DType::I64, {width, 1, B});
                        const auto* cfg_ptr = reinterpret_cast<const SamplingRowDesc*>(
                            mode.penalties_mask ? d_cfg_full.data()
                            : mode.stochastic   ? d_cfg_stoch.data()
                                                : d_greedy.data());
                        const ShardedGrammarMaskTable masks =
                            mode.penalties_mask
                                ? ShardedGrammarMaskTable{reinterpret_cast<const unsigned*>(
                                                              d_mask.data()),
                                                          kMaskStride, 0, kD, dev_id}
                                : ShardedGrammarMaskTable{};
                        const Tensor& draft_arg = mode.penalties_mask ? drafts_t : Tensor{};
                        const int step_arg      = mode.penalties_mask ? kStep : 0;

                        if (!opt.ncu_case.empty()) {
                            // Single cold launch for NCU capture!
                            Tensor base_t(bases[0].span(), DType::BF16, {V, B});
                            flush.evict(stream);
                            markov_logits_candidates(base_t, prev_strided, tables[0].weight,
                                                     heads[0].weight, token_begin, kVFull, cfg_ptr,
                                                     masks, draft_arg, step_arg, live_t, fmt, out_t,
                                                     eout ? &emb_out_t : nullptr, ws, exec);
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            std::printf("[NCU_CASE] %s done\n", case_id);
                            return;
                        }

                        std::vector<CapturedGraphRunner> fused_runners;
                        std::vector<CapturedGraphRunner> sep_runners;
                        fused_runners.reserve(num_slots);
                        sep_runners.reserve(num_slots);
                        for (int s = 0; s < num_slots; ++s) {
                            const int ts = s % kSlots;
                            Tensor base_t(bases[s].span(), DType::BF16, {V, B});
                            fused_runners.push_back(CapturedGraphRunner::capture(dev, mcfg, [&] {
                                markov_logits_candidates(
                                    base_t, prev_strided, tables[ts].weight, heads[s].weight,
                                    token_begin, kVFull, cfg_ptr, masks, draft_arg, step_arg,
                                    live_t, fmt, out_t, eout ? &emb_out_t : nullptr, ws, exec);
                            }));
                            sep_runners.push_back(CapturedGraphRunner::capture(dev, mcfg, [&] {
                                embedding(prev_contig, tables[ts].weight,
                                          eout ? emb_out_t : emb_tmp_t, exec);
                                markov_logits_candidates(base_t, eout ? emb_out_t : emb_tmp_t,
                                                         heads[s].weight, token_begin, kVFull,
                                                         cfg_ptr, masks, draft_arg, step_arg,
                                                         live_t, fmt, out_t, ws, exec);
                            }));
                        }

                        const auto [st_fus, st_sep] = measure_rotating_paired(
                            flush, fused_runners, sep_runners, opt.warmup, opt.repeat);

                        // Minimal algorithmic byte traffic formula:
                        //   head:         V * rank * 2 B (read once)
                        //   base_logits:  V * B * 2 B    (read once)
                        //   embed_rows:   B * rank * 2 B (gathered once from embed_table)
                        //   prev_tokens:  B * 4 B + live_rows B * 4 B
                        //   configs:      B * sizeof(SamplingRowDesc)
                        //   penalties:    penalties_mask ? (B * step * 4 B drafts + (V/8) B mask) :
                        //   0 out:          B * width * 8 B + (eout ? B * rank * 2 B : 0)
                        double read_b = 2.0 * static_cast<double>(V) * kRank +
                                        2.0 * static_cast<double>(V) * B +
                                        2.0 * static_cast<double>(kRank) * B +
                                        8.0 * B;
                        read_b += static_cast<double>(B) * sizeof(SamplingRowDesc);
                        if (mode.penalties_mask) {
                            read_b += 4.0 * step_arg * B + static_cast<double>((V + 31) / 32) * 4.0;
                        }
                        const double write_b = 8.0 * width * B + (eout ? 2.0 * kRank * B : 0.0);
                        const double tot_b   = read_b + write_b;

                        const double fus_bw  = tot_b / (st_fus.median_us * 1e3);
                        const double fus_rf  = 100.0 * fus_bw / peak_read;
                        const double sep_bw  = tot_b / (st_sep.median_us * 1e3);
                        const double sep_rf  = 100.0 * sep_bw / peak_read;
                        const double gain_us = st_sep.median_us - st_fus.median_us;
                        const double gain_p  = 100.0 * gain_us / st_sep.median_us;
                        const double target  = (B <= 8) ? 80.0 : 85.0;
                        const bool pass_rf   = fus_rf >= target;
                        const bool pass_fus  = st_fus.median_us <= st_sep.median_us;
                        const char* status =
                            (pass_rf && pass_fus) ? "PASS" : (!pass_rf ? "LAG_RF" : "LAG_SEP");

                        std::printf(
                            "%-7d %-3d %-15s %-11s %-4s | %8.2f %8.2f %7.1f %5.1f%% | %8.2f %7.1f %5.1f%% | %+7.2f %+6.1f%% | %s\n",
                            V, B, mode.name, fmt == CandidateFormat::Keys ? "Keys" : "KeysWithLse",
                            eout ? "on" : "off", st_fus.median_us, st_fus.min_us, fus_bw, fus_rf,
                            st_sep.median_us, sep_bw, sep_rf, gain_us, gain_p, status);
                    }
                }
            }
        }
    }
}

void run_proposal_suite(const DeviceContext& dev, L2FlushContext& flush, const BenchOptions& opt) {
    const int dev_id = dev.device_id();
    const auto exec  = dev.compute_view();
    constexpr int D  = 5;
    constexpr int W  = D + 1;
    constexpr int K  = kMarkovProposalCandidates;

    const MeasureConfig mcfg{
        .cache            = CacheProtocol::ColdPerCall,
        .timing           = TimingMode::GraphBody,
        .warmup           = opt.warmup,
        .repeat           = opt.repeat,
        .calls_per_sample = 1,
    };

    std::printf("\n=== SAMPLE_PROPOSAL_CANDIDATES & ACCEPT_EXACT (D=5, K=20, Spark SM121a) ===\n");
    std::printf("%-4s %-3s %-11s | %9s %9s %9s | %9s %9s | %s\n", "B", "R", "Format",
                "PropMed_u", "PropMin_u", "PropP95_u", "AccMed_u", "AccMin_u", "Status");

    for (int B : {1, 4, 16, 64}) {
        if (opt.filter_b > 0 && opt.filter_b != B) { continue; }
        for (int R : {1, 2, 4, 16}) {
            for (auto fmt : {CandidateFormat::Keys, CandidateFormat::KeysWithLse}) {
                const int k_in = K + (fmt != CandidateFormat::Keys ? 1 : 0);
                std::vector<std::uint64_t> h_pkeys(static_cast<std::size_t>(k_in) * B * R, 0ULL);
                std::vector<ShardSummary> targets(W * B * R);
                std::vector<SamplingRowDesc> h_cfgs(B);
                std::vector<int> h_pos(B, 4096), h_ext(B, D), h_live(B, 1);
                std::vector<std::uint64_t> h_nonces(B);
                for (int b = 0; b < B; ++b) {
                    h_cfgs[b].temperature = 0.8F;
                    h_cfgs[b].top_k       = 20;
                    h_cfgs[b].top_p       = 0.95F;
                    h_cfgs[b].min_p       = 0.05F;
                    h_cfgs[b].seed        = 5555ULL + b;
                    h_nonces[b]           = (static_cast<std::uint64_t>(b + 1) << 24) | 3ULL;
                    for (int r = 0; r < R; ++r) {
                        auto* prec = h_pkeys.data() + (static_cast<std::size_t>(r) * B + b) * k_in;
                        for (int i = 0; i < K; ++i) {
                            const int tok = i * R + r;
                            prec[i]       = pack_candidate_order_key(4.0F - 0.15F * float(i), tok);
                        }
                        for (int t = 0; t < W; ++t) {
                            auto& rec         = targets[(r * B + b) * W + t];
                            rec.max_temp      = 4.F / h_cfgs[b].temperature;
                            rec.allowed_count = K;
                            rec.draft_score   = -INFINITY;
                            for (int i = 0; i < K; ++i) {
                                rec.keys[i] = prec[i];
                                rec.sum_temp += std::exp(-0.15F * i / h_cfgs[b].temperature);
                            }
                        }
                    }
                }
                auto d_pkeys = upload_vec(dev_id, h_pkeys);

                auto d_cfgs  = upload_vec(dev_id, h_cfgs);
                auto d_pos   = upload_vec(dev_id, h_pos);
                auto d_ext   = upload_vec(dev_id, h_ext);
                auto d_live  = upload_vec(dev_id, h_live);
                auto d_nonce = upload_vec(dev_id, h_nonces);

                DeviceBuffer d_drafts(dev_id, sizeof(int) * D * B);
                DeviceBuffer d_ids(dev_id, sizeof(int) * K * D * B);
                DeviceBuffer d_probs(dev_id, sizeof(float) * K * D * B);
                DeviceBuffer d_lic(dev_id, sizeof(int) * W * B);
                DeviceBuffer d_cnt(dev_id, sizeof(int) * B);

                Tensor t_pkeys(d_pkeys.span(), DType::I64, {k_in, 1, B, R});

                Tensor t_pos(d_pos.span(), DType::I32, {B});
                Tensor t_ext(d_ext.span(), DType::I32, {B});
                Tensor t_live(d_live.span(), DType::I32, {B});
                Tensor t_nonce(d_nonce.span(), DType::U64, {B});
                Tensor t_drafts(d_drafts.span(), DType::I32, {D, B});
                Tensor t_ids(d_ids.span(), DType::I32, {K, D, B});
                Tensor t_probs(d_probs.span(), DType::FP32, {K, D, B});
                Tensor t_lic(d_lic.span(), DType::I32, {W, B});
                Tensor t_cnt(d_cnt.span(), DType::I32, {B});
                const auto* cfg_ptr = reinterpret_cast<const SamplingRowDesc*>(d_cfgs.data());

                // Prime all D columns so accept sees valid proposals
                for (int s = 0; s < D; ++s) {
                    sample_proposal_candidates(t_pkeys, fmt, cfg_ptr, t_pos, t_nonce, s, t_live,
                                               t_drafts, t_ids, t_probs, {}, exec);
                }
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

                std::vector<int> proposals(D * B);
                d_drafts.copy_to_host(proposals.data(), d_drafts.size());
                for (int b = 0; b < B; ++b) {
                    for (int t = 0; t < D; ++t) {
                        const int id                                    = proposals[b * D + t];
                        targets[((id % R) * B + b) * W + t].draft_score = 4.F - 0.15F * (id / R);
                    }
                }
                auto d_tkeys = upload_vec(dev_id, targets);
                Tensor t_tkeys(d_tkeys.span(), DType::I64, {kShardSummaryI64Words, W, B, R});

                char pcase[64];
                std::snprintf(pcase, sizeof(pcase), "proposal_B%d_R%d_%s", B, R,
                              fmt == CandidateFormat::Keys ? "Keys" : "Lse");
                if (!opt.ncu_case.empty()) {
                    if (opt.ncu_case != pcase) { continue; }
                    flush.evict(cuda_stream_of(exec));
                    sample_proposal_candidates(t_pkeys, fmt, cfg_ptr, t_pos, t_nonce, 2, t_live,
                                               t_drafts, t_ids, t_probs, {}, exec);
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                    std::printf("[NCU_CASE] %s done\n", pcase);
                    return;
                }

                const auto st_prop = measure_op(dev, mcfg, flush, [&] {
                    sample_proposal_candidates(t_pkeys, fmt, cfg_ptr, t_pos, t_nonce, 2, t_live,
                                               t_drafts, t_ids, t_probs, {}, exec);
                });
                const auto st_acc  = measure_op(dev, mcfg, flush, [&] {
                    verify_accept_from_summaries(t_tkeys, cfg_ptr, t_drafts, t_ids, t_probs, t_ext,
                                                  t_pos, t_nonce, t_lic, t_cnt, {}, t_live, {},
                                                  exec);
                });

                const bool gate_applies = (B <= 16 && R <= 2);
                const char* status =
                    !gate_applies ? "INFO" : (st_prop.median_us < 5.0 ? "PASS" : "LAG_LAT");
                std::printf("%-4d %-3d %-11s | %9.3f %9.3f %9.3f | %9.3f %9.3f | %s\n", B, R,
                            fmt == CandidateFormat::Keys ? "Keys" : "KeysWithLse",
                            st_prop.median_us, st_prop.min_us, st_prop.p95_us, st_acc.median_us,
                            st_acc.min_us, status);
            }
        }
    }
}

void run_unfold_suite(const DeviceContext& dev, L2FlushContext& flush,
                      const BenchOptions& opt) {
    const auto exec       = dev.compute_view();
    const auto stream     = cuda_stream_of(exec);
    const int dev_id      = dev.device_id();
    const auto& chip      = target_chip_profile(dev_id);
    const double peak_mix = chip.mixed_bw_gbps;
    const double peak_rd  = chip.hbm_bw_gbps;
    const double peak_wr  = chip.hbm_write_bw_gbps;

    const MeasureConfig mcfg{
        .cache            = CacheProtocol::ColdPerCall,
        .timing           = TimingMode::GraphBody,
        .warmup           = opt.warmup,
        .repeat           = opt.repeat,
        .calls_per_sample = 1,
    };

    struct UnfoldBenchCase {
        const char* name;
        int C;
        std::vector<std::int32_t> grid_hw;
    };

    auto repeat_grid = [](int imgs, int h, int w) {
        std::vector<std::int32_t> g;
        g.reserve(static_cast<std::size_t>(imgs) * 2);
        for (int i = 0; i < imgs; ++i) {
            g.push_back(h);
            g.push_back(w);
        }
        return g;
    };

    const std::vector<UnfoldBenchCase> cases = {
        // out_tokens = 16
        {"1img_12x12_div", 1024, {12, 12}},
        {"1img_11x11_pad", 1024, {11, 11}},
        {"4img_6x6_div", 1024, repeat_grid(4, 6, 6)},
        // out_tokens = 64
        {"1img_24x24_div", 1024, {24, 24}},
        {"1img_23x22_pad", 1024, {23, 22}},
        {"4img_12x12_div", 1024, repeat_grid(4, 12, 12)},
        {"4img_mix_pad_64", 1024, {11, 11, 10, 12, 12, 10, 11, 12}},
        // out_tokens = 256
        {"1img_48x48_div", 1024, {48, 48}},
        {"1img_47x46_pad", 1024, {47, 46}},
        {"16img_12x12_div", 1024, repeat_grid(16, 12, 12)},
        {"8img_23x11_pad", 1024, repeat_grid(8, 23, 11)},
        // single max grid 64x64 (484 out) & 63x63 (441 out)
        {"1img_63x63_div", 1024, {63, 63}},
        {"1img_64x64_pad", 1024, {64, 64}},
        // out_tokens = 1024
        {"4img_48x48_div", 1024, repeat_grid(4, 48, 48)},
        {"4img_47x46_pad", 1024, repeat_grid(4, 47, 46)},
        {"16img_24x24_div", 1024, repeat_grid(16, 24, 24)},
        {"16img_23x22_pad", 1024, repeat_grid(16, 23, 22)},
        // out_tokens = 4096
        {"16img_48x48_div", 1024, repeat_grid(16, 48, 48)},
        {"16img_47x46_pad", 1024, repeat_grid(16, 47, 46)},
        {"9img_64x64_pad", 1024, repeat_grid(9, 64, 64)},
    };

    std::printf("\n=== VISION_UNFOLD_3X3 (C=1024, Rotating >=96 MiB Cold Buffers, Spark SM121a) ===\n");
    std::printf("Hardware Roofline: Mixed R+W=%.2f GB/s, Read=%.2f GB/s, Write=%.2f GB/s\n",
                peak_mix, peak_rd, peak_wr);
    std::printf("%-18s %4s %6s %7s | %8s %8s %8s | %7s %6s %6s | %s\n", "Case", "Imgs", "OutTok",
                "IO_MiB", "Med_us", "Min_us", "P95_us", "GB/s", "MixRF%", "AsyRF%", "Status");

    for (const auto& tc : cases) {
        if (!opt.ncu_case.empty() && opt.ncu_case != tc.name) { continue; }
        const int num_images = static_cast<int>(tc.grid_hw.size() / 2);
        int total_patches = 0, total_out_tokens = 0;
        for (int i = 0; i < num_images; ++i) {
            const int gh = tc.grid_hw[i * 2];
            const int gw = tc.grid_hw[i * 2 + 1];
            total_patches += gh * gw;
            total_out_tokens += ((gh + 2) / 3) * ((gw + 2) / 3);
        }

        const std::size_t in_bytes  = static_cast<std::size_t>(total_patches) * tc.C * 2ULL;
        const std::size_t out_bytes = static_cast<std::size_t>(total_out_tokens) * 9ULL * tc.C * 2ULL;
        const std::size_t slot_io   = in_bytes + out_bytes;
        const int num_slots = std::max(
            2, std::min(16, static_cast<int>((kMinRotatingBytes + slot_io - 1) / slot_io)));
        // Space each slot so total allocated rotating pool is strictly >= 96 MiB!
        const std::size_t in_stride =
            std::max<std::size_t>((in_bytes + 4095ULL) & ~4095ULL,
                                  ((kMinRotatingBytes / 2) / num_slots + 4095ULL) & ~4095ULL);
        const std::size_t out_stride =
            std::max<std::size_t>((out_bytes + 4095ULL) & ~4095ULL,
                                  ((kMinRotatingBytes / 2) / num_slots + 4095ULL) & ~4095ULL);

        DeviceBuffer d_in_pool(dev_id, in_stride * num_slots);
        DeviceBuffer d_out_pool(dev_id, out_stride * num_slots);
        fill_bf16_uniform_kernel<<<1024, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(d_in_pool.data()), (in_stride * num_slots) / 2, 7777ULL,
            -1.0F, 1.0F);
        CUDA_CHECK(cudaMemsetAsync(d_out_pool.data(), 0x55, d_out_pool.size(), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto d_hw = upload_vec(dev_id, tc.grid_hw);
        Tensor t_hw(d_hw.span(), DType::I32, {2, num_images});

        if (!opt.ncu_case.empty()) {
            Tensor t_in(d_in_pool.span().subspan(0, in_bytes), DType::BF16, {tc.C, total_patches});
            Tensor t_out(d_out_pool.span().subspan(0, out_bytes), DType::BF16,
                         {9 * tc.C, total_out_tokens});
            flush.evict(stream);
            vision_unfold_3x3(t_in, t_hw, t_out, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::printf("[NCU_CASE] %s done\n", tc.name);
            return;
        }

        std::vector<CapturedGraphRunner> runners;
        runners.reserve(num_slots);
        for (int s = 0; s < num_slots; ++s) {
            Tensor t_in(d_in_pool.span().subspan(s * in_stride, in_bytes), DType::BF16,
                        {tc.C, total_patches});
            Tensor t_out(d_out_pool.span().subspan(s * out_stride, out_bytes), DType::BF16,
                         {9 * tc.C, total_out_tokens});
            runners.push_back(CapturedGraphRunner::capture(
                dev, mcfg, [&] { vision_unfold_3x3(t_in, t_hw, t_out, exec); }));
        }

        const auto st = measure_rotating_cold(flush, runners, opt.warmup, opt.repeat);

        // Minimal byte traffic: read unique input patches + grid_hw once, write full output once.
        const double read_b   = static_cast<double>(in_bytes) + static_cast<double>(num_images) * 8.0;
        const double write_b  = static_cast<double>(out_bytes);
        const double total_b  = read_b + write_b;
        const double bw_gbs   = total_b / (st.median_us * 1e3);
        const double mix_rf   = 100.0 * bw_gbs / peak_mix;
        const double asy_flr  = read_b / (peak_rd * 1e3) + write_b / (peak_wr * 1e3);
        const double asy_rf   = 100.0 * asy_flr / st.median_us;
        const bool is_steady  = (total_out_tokens >= 256);
        const char* status    = !is_steady ? "SMALL" : (mix_rf >= 82.0 ? "PASS" : "LAG_RF");

        std::printf("%-18s %4d %6d %7.2f | %8.2f %8.2f %8.2f | %7.1f %5.1f%% %5.1f%% | %s\n",
                    tc.name, num_images, total_out_tokens, total_b / (1024.0 * 1024.0),
                    st.median_us, st.min_us, st.p95_us, bw_gbs, mix_rf, asy_rf, status);
    }
}

} // namespace

int main(int argc, char** argv) {
    BenchOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--suite" && i + 1 < argc) { opt.suite = argv[++i]; }
        else if (a == "--ncu-case" && i + 1 < argc) { opt.ncu_case = argv[++i]; }
        else if (a == "--v" && i + 1 < argc) { opt.filter_v = std::stoi(argv[++i]); }
        else if (a == "--b" && i + 1 < argc) { opt.filter_b = std::stoi(argv[++i]); }
        else if (a == "--warmup" && i + 1 < argc) { opt.warmup = std::stoi(argv[++i]); }
        else if (a == "--repeat" && i + 1 < argc) { opt.repeat = std::stoi(argv[++i]); }
        else if (a == "--quick") { opt.quick = true; }
    }

    DeviceContext dev(0);
    L2FlushContext flush(dev);
    if (opt.ncu_case.empty()) { flush.wake_clocks(dev); }
    const auto rf = detect_roofline(dev, &flush);

    if (opt.suite == "all" || opt.suite == "markov") { run_markov_suite(dev, flush, rf, opt); }
    if (opt.suite == "all" || opt.suite == "proposal") { run_proposal_suite(dev, flush, opt); }
    if (opt.suite == "all" || opt.suite == "unfold") { run_unfold_suite(dev, flush, opt); }
    return 0;
}
