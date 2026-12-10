#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/reduction.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

unsigned long long cpu_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

float cpu_sampling_uniform(unsigned long long seed, int position, int purpose, unsigned int sub = 0U) {
    unsigned long long key = seed;
    key = cpu_splitmix64(key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
                                0xD1B54A32D192ED03ULL));
    key = cpu_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1DULL));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0F / 16777216.0F);
}

struct CpuSupport {
    std::vector<int> ids;
    std::vector<float> scores;
    std::vector<float> probs;
};

CpuSupport cpu_build_support(const std::vector<std::uint64_t>& merged_keys,
                             const SamplingConfig& cfg) {
    CpuSupport s;
    const int cap = (cfg.top_k > 0 && cfg.top_k < kSamplerCandidateCap) ? cfg.top_k
                                                                        : kSamplerCandidateCap;
    for (int i = 0; i < std::min<int>(static_cast<int>(merged_keys.size()), cap); ++i) {
        if (merged_keys[i] == 0) break;
        s.ids.push_back(unpack_candidate_id(merged_keys[i]));
        s.scores.push_back(unpack_candidate_score(merged_keys[i]));
    }
    if (s.ids.empty()) return s;
    if (!(cfg.temperature > 0.0F)) {
        s.ids.erase(s.ids.begin() + 1, s.ids.end());
        s.scores.erase(s.scores.begin() + 1, s.scores.end());
        s.probs = {1.0F};
        return s;
    }
    const float inv_t = 1.0F / cfg.temperature;
    const float m     = s.scores[0] * inv_t;
    s.probs.resize(s.ids.size());
    float sum = 0.0F;
    for (std::size_t i = 0; i < s.ids.size(); ++i) {
        s.probs[i] = std::exp(s.scores[i] * inv_t - m);
        sum += s.probs[i];
    }
    const float min_p_th = cfg.min_p > 0.0F ? cfg.min_p * s.probs[0] : -1.0F;
    const bool use_top_p = cfg.top_p < 1.0F;
    const float top_p_t  = cfg.top_p * sum;
    float cum = 0.0F;
    int sup   = 0;
    for (int i = 0; i < static_cast<int>(s.ids.size()); ++i) {
        if (min_p_th >= 0.0F && s.probs[i] < min_p_th) break;
        cum += s.probs[i];
        sup = i + 1;
        if (use_top_p && cum >= top_p_t) break;
    }
    if (sup == 0) sup = 1;
    s.ids.erase(s.ids.begin() + sup, s.ids.end());
    s.scores.erase(s.scores.begin() + sup, s.scores.end());
    s.probs.erase(s.probs.begin() + sup, s.probs.end());
    float ssum = 0.0F;
    for (float p : s.probs) ssum += p;
    for (float& p : s.probs) p /= ssum;
    return s;
}

int cpu_pick(const CpuSupport& s, int exclude, float u) {
    float mass = 0.0F;
    for (std::size_t i = 0; i < s.ids.size(); ++i) {
        if (s.ids[i] != exclude) mass += s.probs[i];
    }
    if (mass <= 0.0F) return s.ids[0];
    const float goal = u * mass;
    float acc = 0.0F;
    int picked = -1;
    for (std::size_t i = 0; i < s.ids.size(); ++i) {
        if (s.ids[i] == exclude) continue;
        acc += s.probs[i];
        picked = s.ids[i];
        if (goal < acc) return picked;
    }
    return picked;
}

} // namespace

TEST_CASE("reduction: target_logprobs + distributed vocabulary_logprob_stats/reduce (BF16 & FP32)") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // 1. target_logprobs: small odd V=513 (valid=400) AND wide V=65600 (valid=65536), BF16 & FP32
    for (bool use_fp32 : {false, true}) {
        for (const auto& [phys_v, valid_v, cols] :
             std::vector<std::tuple<int, int, int>>{{513, 400, 7}, {65600, 65536, 3}}) {
            const std::size_t n = static_cast<std::size_t>(phys_v) * cols;
            std::vector<double> vals_f64(n);
            DeviceBuffer d_logits(dev0, n * (use_fp32 ? 4 : 2));
            if (use_fp32) {
                auto h = make_host_f32(n, 101ULL ^ phys_v, 4.0F);
                for (std::size_t i = 0; i < n; ++i) vals_f64[i] = h[i];
                h2d_sync(d_logits.data(), h.data(), n * 4);
            } else {
                auto h = make_host_bf16(n, 102ULL ^ phys_v, 4.0F);
                for (std::size_t i = 0; i < n; ++i) vals_f64[i] = bf16_bits_to_float(h[i]);
                h2d_sync(d_logits.data(), h.data(), n * 2);
            }
            std::vector<std::int32_t> h_tgt(cols);
            for (int c = 0; c < cols; ++c) h_tgt[c] = (c * 137 + 19) % valid_v;
            DeviceBuffer d_tgt(dev0, cols * 4);
            h2d_sync(d_tgt.data(), h_tgt.data(), cols * 4);
            CanaryDeviceBuffer d_out(dev0, cols * 4);

            Tensor t_logits(d_logits.span(), use_fp32 ? DType::FP32 : DType::BF16, {phys_v, cols});
            Tensor t_tgt(d_tgt.span(), DType::I32, {cols});
            Tensor t_out(d_out.span(), DType::FP32, {cols});

            capture_and_replay_graph(cuda_stream_of(exec), [&]() {
                target_logprobs(t_logits, t_tgt, valid_v, t_out, exec);
            });
            CHECK(d_out.verify_guards());

            std::vector<float> got(cols);
            CUDA_CHECK(cudaMemcpy(got.data(), t_out.data, cols * 4, cudaMemcpyDeviceToHost));
            std::vector<double> ref(cols);
            for (int c = 0; c < cols; ++c) {
                double m = -1e300;
                for (int r = 0; r < valid_v; ++r) {
                    m = std::max(m, vals_f64[static_cast<std::size_t>(c) * phys_v + r]);
                }
                double s = 0.0;
                for (int r = 0; r < valid_v; ++r) {
                    s += std::exp(vals_f64[static_cast<std::size_t>(c) * phys_v + r] - m);
                }
                ref[c] = vals_f64[static_cast<std::size_t>(c) * phys_v + h_tgt[c]] - m - std::log(s);
            }
            CHECK(compare_f32_vs_f64(got, ref).max_abs < 5e-4);
        }
    }

    // 2. Distributed vocabulary_logprob_stats + reduce_vocabulary_logprobs (4 shards incl. empty shard!)
    for (bool use_fp32 : {false, true}) {
        const int shard_v = 9000, cols = 5, domain = 25000, ranks = 4;
        const std::size_t ws_cap = vocabulary_logprob_stats_workspace_capacity_bytes(shard_v, cols);
        CHECK(ws_cap > 0);
        DeviceBuffer ws_buf(dev0, ws_cap);
        WorkspaceArena ws(ws_buf.span());

        std::vector<std::int32_t> h_tgt = {0, 8999, 12345, 24999, 18001};
        DeviceBuffer d_tgt(dev0, cols * 4);
        h2d_sync(d_tgt.data(), h_tgt.data(), cols * 4);
        Tensor t_tgt(d_tgt.span(), DType::I32, {cols});

        CanaryDeviceBuffer d_stats_all(dev0, static_cast<std::size_t>(3) * cols * ranks * 4);
        std::vector<double> full_logits(static_cast<std::size_t>(domain) * cols, 0.0);
        std::vector<DeviceBuffer> shard_bufs;
        shard_bufs.reserve(ranks);

        for (int r = 0; r < ranks; ++r) {
            const int begin     = r * shard_v;
            const std::size_t n = static_cast<std::size_t>(shard_v) * cols;
            shard_bufs.emplace_back(dev0, n * (use_fp32 ? 4 : 2));
            DeviceBuffer& d_l = shard_bufs.back();
            if (use_fp32) {
                auto h = make_host_f32(n, 200ULL + r, 3.0F);
                h2d_sync(d_l.data(), h.data(), n * 4);
                for (int c = 0; c < cols; ++c) {
                    for (int v = 0; v < shard_v && begin + v < domain; ++v) {
                        full_logits[static_cast<std::size_t>(c) * domain + begin + v] =
                            h[static_cast<std::size_t>(c) * shard_v + v];
                    }
                }
            } else {
                auto h = make_host_bf16(n, 300ULL + r, 3.0F);
                h2d_sync(d_l.data(), h.data(), n * 2);
                for (int c = 0; c < cols; ++c) {
                    for (int v = 0; v < shard_v && begin + v < domain; ++v) {
                        full_logits[static_cast<std::size_t>(c) * domain + begin + v] =
                            bf16_bits_to_float(h[static_cast<std::size_t>(c) * shard_v + v]);
                    }
                }
            }
            Tensor t_l(d_l.span(), use_fp32 ? DType::FP32 : DType::BF16, {shard_v, cols});
            Tensor t_sr(d_stats_all.span().subspan(static_cast<std::size_t>(r) * 3 * cols * 4,
                                                   static_cast<std::size_t>(3) * cols * 4),
                        DType::FP32, {3, cols});
            vocabulary_logprob_stats(t_l, t_tgt, begin, domain, t_sr, ws, exec);
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_stats_all.verify_guards());

        // Check empty shard (rank 3: begin=27000 >= domain=25000) wrote (-inf, 0, 0)
        std::vector<float> h_s3(3 * cols);
        CUDA_CHECK(cudaMemcpy(h_s3.data(),
                              reinterpret_cast<const std::uint8_t*>(d_stats_all.span().data) +
                                  3 * 3 * cols * 4,
                              3 * cols * 4, cudaMemcpyDeviceToHost));
        bool empty_shard_ok = true;
        for (int c = 0; c < cols; ++c) {
            if (!std::isinf(h_s3[c * 3]) || h_s3[c * 3] > 0.0F || h_s3[c * 3 + 1] != 0.0F ||
                h_s3[c * 3 + 2] != 0.0F) {
                empty_shard_ok = false;
            }
        }
        CHECK(empty_shard_ok);

        CanaryDeviceBuffer d_out(dev0, cols * 4);
        Tensor t_all(d_stats_all.span(), DType::FP32, {3, cols, ranks});
        Tensor t_out(d_out.span(), DType::FP32, {cols});
        reduce_vocabulary_logprobs(t_all, t_out, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_out.verify_guards());

        std::vector<float> got(cols);
        CUDA_CHECK(cudaMemcpy(got.data(), t_out.data, cols * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(cols);
        for (int c = 0; c < cols; ++c) {
            double m = -1e300;
            for (int v = 0; v < domain; ++v) m = std::max(m, full_logits[c * domain + v]);
            double s = 0.0;
            for (int v = 0; v < domain; ++v) s += std::exp(full_logits[c * domain + v] - m);
            ref[c] = full_logits[c * domain + h_tgt[c]] - m - std::log(s);
        }
        CHECK(compare_f32_vs_f64(got, ref).max_abs < 5e-4);
    }
}

TEST_CASE("sampling: vocabulary_candidates (BF16/FP32, shard-local mask, penalties, drafts, LSE) + sample + accept + path + counts") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // 1. Multi-shard vocabulary_candidates (R=2, V_shard=10000 > tile, domain=19500)
    //    with shard-local SamplingMask, presence/frequency penalties, draft overlay, KeysWithLse,
    //    and exact sample_vocabulary_candidates + top1_probabilities verification (BF16 & FP32)!
    for (bool use_fp32 : {false, true}) {
        const int shard_v = 10000, domain = 19500, ranks = 2, batch = 3, tokens = 1;
        const int cap    = kSamplerCandidateCap;
        const int rec_w  = cap + 1;
        const std::size_t ws_cap = vocabulary_candidates_workspace_capacity_bytes(
            shard_v, batch * tokens, cap, CandidateFormat::KeysWithLse);
        DeviceBuffer ws_buf(dev0, std::max<std::size_t>(ws_cap, 256));
        WorkspaceArena ws(ws_buf.span());

        // Per-row committed token counts
        std::vector<std::int32_t> h_counts(domain, 0);
        h_counts[42]    = 3;
        h_counts[10050] = 2;
        DeviceBuffer d_counts(dev0, domain * 4);
        h2d_sync(d_counts.data(), h_counts.data(), domain * 4);

        // Shard-local grammar masks: shard 0 masks out token 17; shard 1 masks out local 50 (global 10050)
        const int mask_words = (shard_v + 31) / 32;
        std::vector<std::uint32_t> h_mask0(mask_words, 0xffffffffU);
        std::vector<std::uint32_t> h_mask1(mask_words, 0xffffffffU);
        h_mask0[17 / 32] &= ~(1U << (17 % 32));
        h_mask1[50 / 32] &= ~(1U << (50 % 32));
        DeviceBuffer d_mask0(dev0, mask_words * 4), d_mask1(dev0, mask_words * 4);
        h2d_sync(d_mask0.data(), h_mask0.data(), mask_words * 4);
        h2d_sync(d_mask1.data(), h_mask1.data(), mask_words * 4);

        // Row 0: greedy + mask + penalties; Row 1: stochastic (T=0.8, top_k=8, top_p=0.9, min_p=0.05);
        // Row 2: inactive via live_rows[2] = 0!
        std::vector<SamplingConfig> h_cfgs0(batch), h_cfgs1(batch);
        h_cfgs0[0] = {0.0F, 20, 1.0F, 0.0F, 0.5F, 0.4F, 111ULL,
                      reinterpret_cast<const std::int32_t*>(d_counts.data()),
                      {reinterpret_cast<const std::uint32_t*>(d_mask0.data()), mask_words, 0}};
        h_cfgs0[1] = {0.8F, 8, 0.9F, 0.05F, 0.0F, 0.0F, 222ULL, nullptr,
                      {reinterpret_cast<const std::uint32_t*>(d_mask0.data()), mask_words, 0}};
        h_cfgs0[2] = {0.0F, 20, 1.0F, 0.0F, 0.0F, 0.0F, 333ULL, nullptr, {}};
        h_cfgs1    = h_cfgs0;
        h_cfgs1[0].mask = {reinterpret_cast<const std::uint32_t*>(d_mask1.data()), mask_words, shard_v};
        h_cfgs1[1].mask = {reinterpret_cast<const std::uint32_t*>(d_mask1.data()), mask_words, shard_v};

        DeviceBuffer d_cfgs0(dev0, batch * sizeof(SamplingConfig)),
            d_cfgs1(dev0, batch * sizeof(SamplingConfig));
        h2d_sync(d_cfgs0.data(), h_cfgs0.data(), batch * sizeof(SamplingConfig));
        h2d_sync(d_cfgs1.data(), h_cfgs1.data(), batch * sizeof(SamplingConfig));

        // Build logits across 2 shards and plant spikes at masked token 17, penalized token 42, and clear winner 12345
        CanaryDeviceBuffer d_cands(dev0, static_cast<std::size_t>(rec_w) * tokens * batch * ranks * 8);
        std::vector<std::vector<float>> full_scores(batch, std::vector<float>(domain, -1e9F));
        std::vector<std::vector<bool>> full_allowed(batch, std::vector<bool>(domain, true));

        std::vector<DeviceBuffer> shard_bufs;
        shard_bufs.reserve(ranks);
        for (int r = 0; r < ranks; ++r) {
            const int begin     = r * shard_v;
            const std::size_t n = static_cast<std::size_t>(shard_v) * batch;
            shard_bufs.emplace_back(dev0, n * (use_fp32 ? 4 : 2));
            DeviceBuffer& d_l = shard_bufs.back();
            std::vector<float> h_f32 = make_host_f32(n, 400ULL + r, 2.0F);
            // Plant controlled spikes
            if (r == 0) {
                h_f32[0 * shard_v + 17] = 20.0F; // masked out!
                h_f32[0 * shard_v + 42] = 6.0F;  // penalized by 0.5 + 3*0.4 = 1.7 -> 4.3
                h_f32[0 * shard_v + 99] = 4.8F;  // should win over 42!
                h_f32[1 * shard_v + 17] = 15.0F; // masked out!
                h_f32[1 * shard_v + 77] = 5.5F;
            } else {
                h_f32[0 * shard_v + 50]   = 18.0F; // global 10050 masked out!
                h_f32[1 * shard_v + 2345] = 5.2F;  // global 12345
            }
            if (use_fp32) {
                h2d_sync(d_l.data(), h_f32.data(), n * 4);
            } else {
                std::vector<std::uint16_t> h_bf16(n);
                for (std::size_t i = 0; i < n; ++i) {
                    h_bf16[i] = float_to_bf16_bits_rn(h_f32[i]);
                    h_f32[i]  = bf16_bits_to_float(h_bf16[i]);
                }
                h2d_sync(d_l.data(), h_bf16.data(), n * 2);
            }
            for (int b = 0; b < batch; ++b) {
                const auto& mask = (r == 0) ? h_mask0 : h_mask1;
                for (int v = 0; v < shard_v && begin + v < domain; ++v) {
                    const int g = begin + v;
                    const bool ok = (b == 2) || ((mask[v / 32] >> (v % 32)) & 1U) != 0U;
                    full_allowed[b][g] = ok;
                    float sc           = h_f32[static_cast<std::size_t>(b) * shard_v + v];
                    if (b == 0) {
                        const int c = h_counts[g];
                        if (c > 0) sc -= h_cfgs0[0].presence_penalty;
                        sc -= h_cfgs0[0].frequency_penalty * c;
                    }
                    full_scores[b][g] = sc;
                }
            }
            Tensor t_l(d_l.span(), use_fp32 ? DType::FP32 : DType::BF16, {shard_v, tokens, batch});
            Tensor t_out(d_cands.span().subspan(static_cast<std::size_t>(r) * rec_w * tokens * batch * 8,
                                                static_cast<std::size_t>(rec_w) * tokens * batch * 8),
                         DType::I64, {rec_w, tokens, batch});
            vocabulary_candidates(t_l, begin, domain,
                                  reinterpret_cast<const SamplingConfig*>(r == 0 ? d_cfgs0.data()
                                                                                 : d_cfgs1.data()),
                                  {}, {}, CandidateFormat::KeysWithLse, t_out, ws, exec);
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_cands.verify_guards());

        // Now sample from gathered 2-rank candidates with live_rows = {1, 1, 0}
        const std::vector<std::int32_t> h_lpos = {7, 13, 99}, h_live = {1, 1, 0};
        DeviceBuffer d_lpos(dev0, batch * 4), d_live(dev0, batch * 4);
        h2d_sync(d_lpos.data(), h_lpos.data(), batch * 4);
        h2d_sync(d_live.data(), h_live.data(), batch * 4);
        CanaryDeviceBuffer d_sampled(dev0, batch * 4), d_top1p(dev0, batch * 4);
        Tensor t_all(d_cands.span(), DType::I64, {rec_w, 1, batch, ranks});
        Tensor t_sampled(d_sampled.span(), DType::I32, {batch});
        Tensor t_top1p(d_top1p.span(), DType::FP32, {batch});

        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            sample_vocabulary_candidates(t_all,
                                         reinterpret_cast<const SamplingConfig*>(d_cfgs0.data()),
                                         Tensor(d_lpos.span(), DType::I32, {batch}),
                                         kSamplePurposeDecode, t_sampled, t_top1p,
                                         Tensor(d_live.span(), DType::I32, {batch}), exec);
        });
        CHECK(d_sampled.verify_guards());
        CHECK(d_top1p.verify_guards());

        std::vector<std::int32_t> got_ids(batch);
        std::vector<float> got_p(batch);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), t_sampled.data, batch * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_p.data(), t_top1p.data, batch * 4, cudaMemcpyDeviceToHost));

        // Verify Row 0 greedy picked 99 (not masked 17, not masked 10050, not penalized 42!)
        CHECK(got_ids[0] == 99);
        // Verify Row 2 inactive wrote exact 0 id and 0.0 probability
        CHECK(got_ids[2] == 0);
        CHECK(got_p[2] == 0.0F);

        // Verify Row 0 and Row 1 top1_probabilities & Row 1 stochastic draw against exact CPU oracle!
        for (int b : {0, 1}) {
            std::vector<std::uint64_t> all_keys;
            double max_s = -1e300;
            for (int g = 0; g < domain; ++g) {
                if (!full_allowed[b][g]) continue;
                all_keys.push_back(pack_candidate_order_key(full_scores[b][g], g));
                max_s = std::max(max_s, static_cast<double>(full_scores[b][g]));
            }
            std::partial_sort(all_keys.begin(), all_keys.begin() + cap, all_keys.end(),
                              std::greater<std::uint64_t>{});
            const double tau = (b == 1) ? h_cfgs0[1].temperature : 1.0;
            double z         = 0.0;
            for (int g = 0; g < domain; ++g) {
                if (!full_allowed[b][g]) continue;
                z += std::exp((static_cast<double>(full_scores[b][g]) - max_s) / tau);
            }
            const double expected_top1p = 1.0 / z;
            CHECK(std::abs(got_p[b] - expected_top1p) < 2e-3);
            if (b == 1) {
                const auto sup = cpu_build_support(all_keys, h_cfgs0[1]);
                const int exp_tok =
                    cpu_pick(sup, -1, cpu_sampling_uniform(h_cfgs0[1].seed, h_lpos[1], kSamplePurposeDecode));
                CHECK(got_ids[1] == exp_tok);
            }
        }
    }

    // 2. accept_vocabulary_candidates & accept_vocabulary_candidates_sparse (W=4, B=2, R=2)
    {
        const int cap = kSamplerCandidateCap, d = 3, w = d + 1, batch = 2, ranks = 2;
        std::vector<std::uint64_t> h_keys(cap * w * batch * ranks, 0ULL);
        // Row 0: greedy (T=0); Row 1: stochastic (T=1.0)
        std::vector<SamplingConfig> h_cfgs(batch);
        h_cfgs[0] = {0.0F, 20, 1.0F, 0.0F, 0.0F, 0.0F, 777ULL, nullptr, {}};
        h_cfgs[1] = {1.0F, 4, 1.0F, 0.0F, 0.0F, 0.0F, 888ULL, nullptr, {}};

        auto set_rank_keys = [&](int r, int b, int col, std::initializer_list<std::pair<int, float>> items) {
            int idx = 0;
            for (auto [id, sc] : items) {
                h_keys[((r * batch + b) * w + col) * cap + idx++] = pack_candidate_order_key(sc, id);
            }
        };
        // Row 0 greedy: drafts = {10, 20, 30}; target top1 = {10, 20, 99, 40} -> accept 2, terminal 99!
        set_rank_keys(0, 0, 0, {{10, 5.0F}, {11, 2.0F}});
        set_rank_keys(1, 0, 0, {{12, 1.0F}});
        set_rank_keys(0, 0, 1, {{21, 1.0F}});
        set_rank_keys(1, 0, 1, {{20, 6.0F}});
        set_rank_keys(0, 0, 2, {{99, 7.0F}, {30, 3.0F}});
        set_rank_keys(1, 0, 2, {{31, 2.0F}});
        set_rank_keys(0, 0, 3, {{40, 4.0F}});

        // Row 1 stochastic: populate 4 candidates across 2 ranks for all 4 columns
        for (int c = 0; c < w; ++c) {
            set_rank_keys(0, 1, c, {{100 + c, 2.5F}, {200 + c, 2.0F}});
            set_rank_keys(1, 1, c, {{300 + c, 1.8F}, {400 + c, 1.2F}});
        }

        const std::vector<std::int32_t> h_drafts = {10, 20, 30, 100, 101, 102};
        const std::vector<std::int32_t> h_ext    = {3, 3};
        const std::vector<std::int32_t> h_bpos   = {50, 60};
        DeviceBuffer dk(dev0, h_keys.size() * 8), dc(dev0, batch * sizeof(SamplingConfig)),
            dd(dev0, h_drafts.size() * 4), de(dev0, batch * 4), dp(dev0, batch * 4);
        h2d_sync(dk.data(), h_keys.data(), h_keys.size() * 8);
        h2d_sync(dc.data(), h_cfgs.data(), batch * sizeof(SamplingConfig));
        h2d_sync(dd.data(), h_drafts.data(), h_drafts.size() * 4);
        h2d_sync(de.data(), h_ext.data(), batch * 4);
        h2d_sync(dp.data(), h_bpos.data(), batch * 4);

        CanaryDeviceBuffer d_ltok(dev0, w * batch * 4), d_lcnt(dev0, batch * 4);
        Tensor tk(dk.span(), DType::I64, {cap, w, batch, ranks});
        Tensor td(dd.span(), DType::I32, {d, batch});
        Tensor te(de.span(), DType::I32, {batch});
        Tensor tp(dp.span(), DType::I32, {batch});
        Tensor tlt(d_ltok.span(), DType::I32, {w, batch});
        Tensor tlc(d_lcnt.span(), DType::I32, {batch});

        accept_vocabulary_candidates(tk, reinterpret_cast<const SamplingConfig*>(dc.data()), td, te,
                                     tp, tlt, tlc, {}, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_ltok.verify_guards());
        CHECK(d_lcnt.verify_guards());

        std::vector<std::int32_t> got_tok(w * batch), got_cnt(batch);
        CUDA_CHECK(cudaMemcpy(got_tok.data(), tlt.data, w * batch * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), tlc.data, batch * 4, cudaMemcpyDeviceToHost));
        CHECK(got_cnt[0] == 3);
        CHECK(got_tok[0] == 10);
        CHECK(got_tok[1] == 20);
        CHECK(got_tok[2] == 99);
        CHECK(got_tok[3] == 0);
        CHECK(got_cnt[1] >= 1);
        CHECK(got_cnt[1] <= 4);

        // Sparse-proposal acceptance (identical proposal q == exact target law -> accept all 3 drafts!)
        std::vector<std::int32_t> h_cids(16 * d * batch, INT_MAX);
        std::vector<float> h_pq(16 * d * batch, 0.0F);
        for (int b = 0; b < batch; ++b) {
            for (int c = 0; c < d; ++c) {
                // Put draft token with small q = 0.05 so p(draft) > q(draft) -> guaranteed accept!
                h_cids[(b * d + c) * 16 + 0] = h_drafts[b * d + c];
                h_pq[(b * d + c) * 16 + 0]   = 0.05F;
                h_cids[(b * d + c) * 16 + 1] = 400 + c;
                h_pq[(b * d + c) * 16 + 1]   = 0.95F;
            }
        }
        DeviceBuffer dcid(dev0, h_cids.size() * 4), dpq(dev0, h_pq.size() * 4);
        h2d_sync(dcid.data(), h_cids.data(), h_cids.size() * 4);
        h2d_sync(dpq.data(), h_pq.data(), h_pq.size() * 4);
        accept_vocabulary_candidates_sparse(
            tk, reinterpret_cast<const SamplingConfig*>(dc.data()), td,
            Tensor(dcid.span(), DType::I32, {16, d, batch}),
            Tensor(dpq.span(), DType::FP32, {16, d, batch}), te, tp, tlt, tlc, {}, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_ltok.verify_guards());
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), tlc.data, batch * 4, cudaMemcpyDeviceToHost));
        CHECK(got_cnt[0] == 3);
        CHECK(got_cnt[1] == 4); // all 3 drafts accepted + 1 bonus!
    }

    // 3. candidate_selector_path (separate AND gathered R=2 with confidence + live_rows)
    {
        const int steps = 3, batch = 2, domain = 64, ranks = 2;
        CHECK(candidate_selector_path_workspace_capacity_bytes(CandidateSelectorInput::GatheredKeys,
                                                               1, steps, 1, batch) == 0);
        auto h_hidden = make_host_bf16(256 * steps * batch, 5001ULL, 0.3F);
        auto h_pred   = make_host_bf16(256 * domain, 5002ULL, 0.3F);
        auto h_succ   = make_host_bf16(256 * domain, 5003ULL, 0.3F);
        const std::vector<std::int32_t> h_anchors = {5, 9};
        const std::vector<std::int32_t> h_bpos    = {10, 20};
        const std::vector<std::int32_t> h_live    = {1, 0}; // row 1 inactive!
        std::vector<SamplingConfig> h_cfgs(batch);
        h_cfgs[0] = {0.0F, 16, 1.0F, 0.0F, 0.0F, 0.0F, 999ULL, nullptr, {}};
        h_cfgs[1] = {0.7F, 16, 1.0F, 0.0F, 0.0F, 0.0F, 1000ULL, nullptr, {}};

        std::vector<std::uint64_t> h_gkeys(16 * steps * batch * ranks, 0ULL);
        for (int s = 0; s < steps; ++s) {
            for (int c = 0; c < 8; ++c) {
                h_gkeys[(0 * batch + 0) * steps * 16 + s * 16 + c] =
                    pack_candidate_order_key(2.0F - 0.1F * c, c);
                h_gkeys[(1 * batch + 0) * steps * 16 + s * 16 + c] =
                    pack_candidate_order_key(1.95F - 0.1F * c, 32 + c);
            }
        }
        DeviceBuffer dh(dev0, h_hidden.size() * 2), dp(dev0, h_pred.size() * 2),
            ds(dev0, h_succ.size() * 2), da(dev0, batch * 4), dbp(dev0, batch * 4),
            dlv(dev0, batch * 4), dc(dev0, batch * sizeof(SamplingConfig)),
            dgk(dev0, h_gkeys.size() * 8);
        h2d_sync(dh.data(), h_hidden.data(), h_hidden.size() * 2);
        h2d_sync(dp.data(), h_pred.data(), h_pred.size() * 2);
        h2d_sync(ds.data(), h_succ.data(), h_succ.size() * 2);
        h2d_sync(da.data(), h_anchors.data(), batch * 4);
        h2d_sync(dbp.data(), h_bpos.data(), batch * 4);
        h2d_sync(dlv.data(), h_live.data(), batch * 4);
        h2d_sync(dc.data(), h_cfgs.data(), batch * sizeof(SamplingConfig));
        h2d_sync(dgk.data(), h_gkeys.data(), h_gkeys.size() * 8);

        CanaryDeviceBuffer d_mids(dev0, 16 * steps * batch * 4), d_dr(dev0, steps * batch * 4),
            d_pq(dev0, 16 * steps * batch * 4), d_conf(dev0, steps * batch * 4);
        Tensor tmids(d_mids.span(), DType::I32, {16, steps, batch});
        Tensor tdr(d_dr.span(), DType::I32, {steps, batch});
        Tensor tpq(d_pq.span(), DType::FP32, {16, steps, batch});
        Tensor tconf(d_conf.span(), DType::FP32, {steps, batch});
        WorkspaceArena ws{};

        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            candidate_selector_path(
                Tensor(dgk.span(), DType::I64, {16, steps, batch, ranks}),
                Tensor(dh.span(), DType::BF16, {256, steps, batch}),
                Tensor(da.span(), DType::I32, {batch}),
                Tensor(dp.span(), DType::BF16, {256, domain}),
                Tensor(ds.span(), DType::BF16, {256, domain}), domain,
                Tensor(dbp.span(), DType::I32, {batch}),
                reinterpret_cast<const SamplingConfig*>(dc.data()), tmids, tdr, tpq, tconf,
                Tensor(dlv.span(), DType::I32, {batch}), ws, exec);
        });
        CHECK(d_mids.verify_guards());
        CHECK(d_dr.verify_guards());
        CHECK(d_pq.verify_guards());
        CHECK(d_conf.verify_guards());

        // Verify against exact FP64 path walk for row 0 and zeroed outputs for inactive row 1
        std::vector<std::int32_t> got_dr(steps * batch), got_mids(16 * steps * batch);
        std::vector<float> got_conf(steps * batch);
        CUDA_CHECK(cudaMemcpy(got_dr.data(), tdr.data, got_dr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_mids.data(), tmids.data, got_mids.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_conf.data(), tconf.data, got_conf.size() * 4, cudaMemcpyDeviceToHost));

        CHECK(got_dr[steps] == 0);
        CHECK(got_conf[steps] == 0.0F);
        int pred = h_anchors[0];
        for (int s = 0; s < steps; ++s) {
            std::vector<std::uint64_t> merged;
            for (int r = 0; r < ranks; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const auto k = h_gkeys[(r * batch + 0) * steps * 16 + s * 16 + c];
                    if (k) merged.push_back(k);
                }
            }
            std::sort(merged.begin(), merged.end(), std::greater<std::uint64_t>{});
            double best_e = -1e300;
            int best_tok  = -1;
            for (int c = 0; c < 16; ++c) {
                const int cid   = unpack_candidate_id(merged[c]);
                const double un = unpack_candidate_score(merged[c]);
                CHECK(got_mids[s * 16 + c] == cid);
                double dot = 0.0;
                for (int r = 0; r < 256; ++r) {
                    dot += double(bf16_bits_to_float(h_pred[pred * 256 + r])) *
                           double(bf16_bits_to_float(h_hidden[s * 256 + r])) *
                           double(bf16_bits_to_float(h_succ[cid * 256 + r]));
                }
                if (un + dot > best_e) {
                    best_e   = un + dot;
                    best_tok = cid;
                }
            }
            CHECK(got_dr[s] == best_tok);
            pred = best_tok;
        }
    }

    // 4. increment_token_counts & increment_token_counts_batch
    {
        const std::vector<std::int32_t> h_ids = {3, 7, 3, 3, 12};
        DeviceBuffer di(dev0, h_ids.size() * 4);
        CanaryDeviceBuffer dc(dev0, 32 * 4);
        memset_sync(dc.span().data, 0, 32 * 4);
        h2d_sync(di.data(), h_ids.data(), h_ids.size() * 4);
        Tensor tc(dc.span(), DType::I32, {32});
        increment_token_counts(Tensor(di.span(), DType::I32, {5}), tc, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dc.verify_guards());
        std::vector<std::int32_t> got(32);
        CUDA_CHECK(cudaMemcpy(got.data(), tc.data, 32 * 4, cudaMemcpyDeviceToHost));
        CHECK(got[3] == 3);
        CHECK(got[7] == 1);
        CHECK(got[12] == 1);

        // Batch form with 2 slots and 1 zero-length row
        const std::vector<std::int32_t> b_ids = {1, 1, 2, 5, 5, 5};
        const std::vector<std::int32_t> b_len = {2, 0};
        const std::vector<std::int32_t> b_slt = {1, 0};
        DeviceBuffer dbi(dev0, 24), dbl(dev0, 8), dbs(dev0, 8);
        CanaryDeviceBuffer dbc(dev0, 16 * 2 * 4);
        memset_sync(dbc.span().data, 0, 16 * 2 * 4);
        h2d_sync(dbi.data(), b_ids.data(), 24);
        h2d_sync(dbl.data(), b_len.data(), 8);
        h2d_sync(dbs.data(), b_slt.data(), 8);
        Tensor tbc(dbc.span(), DType::I32, {16, 2});
        increment_token_counts_batch(Tensor(dbi.span(), DType::I32, {3, 2}),
                                     Tensor(dbl.span(), DType::I32, {2}),
                                     Tensor(dbs.span(), DType::I32, {2}), tbc, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dbc.verify_guards());
        std::vector<std::int32_t> got_b(32);
        CUDA_CHECK(cudaMemcpy(got_b.data(), tbc.data, 32 * 4, cudaMemcpyDeviceToHost));
        CHECK(got_b[16 + 1] == 2);
        CHECK(got_b[5] == 0);
    }
}

TEST_CASE("sequence: causal_pairs (batched+ragged), verify, ar_round (K=10), masked_block (W=24), ragged_prefix, and Graph lookahead") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // 1. prepare_causal_pairs (batched with rows permutation + -1 + 3-axis rope)
    {
        const int d = 16, w = 3, b = 2, p = 3, c = 3, axes = 3;
        auto h_hid  = make_host_bf16(d * w * b, 6001ULL, 1.0F);
        auto h_prev = make_host_bf16(d * b, 6002ULL, 1.0F);
        const std::vector<std::int32_t> h_ids  = {10, 11, 12, 20, 21, 22};
        const std::vector<std::int32_t> h_pos  = {1, 2, 3, 5, 6, 7};
        const std::vector<std::int32_t> h_pref = {3, 2}, h_skip = {1, 0}, h_rows = {1, -1, 0};
        std::vector<std::int32_t> h_rope(w * axes * b), h_prope(axes * b);
        for (std::size_t i = 0; i < h_rope.size(); ++i) h_rope[i] = static_cast<int>(100 + i);
        for (std::size_t i = 0; i < h_prope.size(); ++i) h_prope[i] = static_cast<int>(500 + i);

        DeviceBuffer d_hid(dev0, h_hid.size() * 2), d_prev(dev0, h_prev.size() * 2),
            d_ids(dev0, h_ids.size() * 4), d_pos(dev0, h_pos.size() * 4),
            d_pref(dev0, 8), d_skip(dev0, 8), d_rows(dev0, 12),
            d_rope(dev0, h_rope.size() * 4), d_prope(dev0, h_prope.size() * 4);
        h2d_sync(d_hid.data(), h_hid.data(), h_hid.size() * 2);
        h2d_sync(d_prev.data(), h_prev.data(), h_prev.size() * 2);
        h2d_sync(d_ids.data(), h_ids.data(), h_ids.size() * 4);
        h2d_sync(d_pos.data(), h_pos.data(), h_pos.size() * 4);
        h2d_sync(d_pref.data(), h_pref.data(), 8);
        h2d_sync(d_skip.data(), h_skip.data(), 8);
        h2d_sync(d_rows.data(), h_rows.data(), 12);
        h2d_sync(d_rope.data(), h_rope.data(), h_rope.size() * 4);
        h2d_sync(d_prope.data(), h_prope.data(), h_prope.size() * 4);

        CanaryDeviceBuffer o_hid(dev0, d * p * c * 2), o_ids(dev0, p * c * 4),
            o_pos(dev0, p * c * 4), o_len(dev0, c * 4), o_rope(dev0, p * axes * c * 4);
        CausalPairInputs in{
            Tensor(d_hid.span(), DType::BF16, {d, w, b}),
            Tensor(d_prev.span(), DType::BF16, {d, b}),
            Tensor(d_ids.span(), DType::I32, {w, b}),
            Tensor(d_pos.span(), DType::I32, {w, b}),
            Tensor(d_rope.span(), DType::I32, {w, axes, b}),
            Tensor(d_prope.span(), DType::I32, {axes, b}),
            Tensor(d_pref.span(), DType::I32, {b}),
            Tensor(d_skip.span(), DType::I32, {b}),
            Tensor(d_rows.span(), DType::I32, {c}),
        };
        CausalPairOutputs out{
            Tensor(o_hid.span(), DType::BF16, {d, p, c}),
            Tensor(o_ids.span(), DType::I32, {p, c}),
            Tensor(o_pos.span(), DType::I32, {p, c}),
            Tensor(o_len.span(), DType::I32, {c}),
            Tensor(o_rope.span(), DType::I32, {p, axes, c}),
        };
        prepare_causal_pairs(in, out, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(o_hid.verify_guards());
        CHECK(o_ids.verify_guards());
        CHECK(o_pos.verify_guards());
        CHECK(o_len.verify_guards());
        CHECK(o_rope.verify_guards());

        std::vector<std::int32_t> gl(c), gids(p * c), gpos(p * c);
        std::vector<std::uint16_t> ghid(d * p * c);
        CUDA_CHECK(cudaMemcpy(gl.data(), out.lengths.data, c * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gids.data(), out.ids.data, p * c * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpos.data(), out.positions.data, p * c * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ghid.data(), out.hidden.data, d * p * c * 2, cudaMemcpyDeviceToHost));
        CHECK(gl == std::vector<std::int32_t>{2, 0, 2});
        // r=0 -> b=1 (skip=0, len=2): j=0 uses previous_hidden[:,1], ids=20, pos=4
        CHECK(gids[0] == 20);
        CHECK(gpos[0] == 4);
        CHECK(ghid[0] == h_prev[d]);
        // r=1 -> b=-1: all zero
        CHECK(gids[p] == 0);
        CHECK(ghid[d * p] == 0);
        // r=2 -> b=0 (skip=1, len=2): j=0 uses hidden[:,0,0], ids=11, pos=1
        CHECK(gids[2 * p] == 11);
        CHECK(gpos[2 * p] == 1);
        CHECK(ghid[2 * p * d] == h_hid[0]);

        // Ragged causal pairs (2 segments: in {0, 3, 5}, skip {1, 0} -> out {0, 2, 4})
        const std::vector<std::int32_t> in_cu = {0, 3, 5}, out_cu = {0, 2, 4}, rskip = {1, 0};
        DeviceBuffer dicu(dev0, 12), docu(dev0, 12), drsk(dev0, 8);
        h2d_sync(dicu.data(), in_cu.data(), 12);
        h2d_sync(docu.data(), out_cu.data(), 12);
        h2d_sync(drsk.data(), rskip.data(), 8);
        CanaryDeviceBuffer rh(dev0, d * 4 * 2), ri(dev0, 4 * 4), rp(dev0, 4 * 4);
        RaggedCausalPairInputs rin{};
        rin.ragged          = {Tensor(dicu.span(), DType::I32, {3}), {}, {}, 2, 5, 3};
        rin.hidden          = Tensor(d_hid.span().subspan(0, d * 5 * 2), DType::BF16, {d, 5});
        rin.previous_hidden = Tensor(d_prev.span(), DType::BF16, {d, b});
        rin.ids             = Tensor(d_ids.span().subspan(0, 5 * 4), DType::I32, {5});
        rin.positions       = Tensor(d_pos.span().subspan(0, 5 * 4), DType::I32, {5});
        rin.skip_first      = Tensor(drsk.span(), DType::I32, {2});
        RaggedCausalPairOutputs rout{};
        rout.ragged    = {Tensor(docu.span(), DType::I32, {3}), {}, {}, 2, 4, 2};
        rout.hidden    = Tensor(rh.span(), DType::BF16, {d, 4});
        rout.ids       = Tensor(ri.span(), DType::I32, {4});
        rout.positions = Tensor(rp.span(), DType::I32, {4});
        prepare_causal_pairs(rin, rout, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(rh.verify_guards());
        std::vector<std::int32_t> rg_ids(4);
        CUDA_CHECK(cudaMemcpy(rg_ids.data(), rout.ids.data, 16, cudaMemcpyDeviceToHost));
        CHECK(rg_ids == std::vector<std::int32_t>{11, 12, 20, 21});
    }

    // 2. prepare_verify_inputs, prepare_autoregressive_round (K=10 > old cap 5!),
    //    prepare_masked_block (W=24 > old cap 16!), and prepare_ragged_prefix
    {
        const int b = 2, k = 10, t = k + 1, steps = k - 1;
        std::vector<std::int32_t> h_vids(t * b);
        for (int i = 0; i < t * b; ++i) h_vids[i] = 100 + i;
        const std::vector<std::int32_t> h_nanc = {999, 888}, h_acc = {4, 10}, h_fr = {50, 95};
        const std::vector<std::int32_t> h_bud = {20, 15}, h_lic = {5, 11}, h_rd = {2, -3};
        DeviceBuffer dv(dev0, t * b * 4), dna(dev0, 8), da(dev0, 8), dfr(dev0, 8), dbud(dev0, 8),
            dlic(dev0, 8), drd(dev0, 8);
        h2d_sync(dv.data(), h_vids.data(), t * b * 4);
        h2d_sync(dna.data(), h_nanc.data(), 8);
        h2d_sync(da.data(), h_acc.data(), 8);
        h2d_sync(dfr.data(), h_fr.data(), 8);
        h2d_sync(dbud.data(), h_bud.data(), 8);
        h2d_sync(dlic.data(), h_lic.data(), 8);
        h2d_sync(drd.data(), h_rd.data(), 8);

        const int pitch = 4; // pitched rows >= B
        CanaryDeviceBuffer d_align(dev0, t * b * 4), d_ne(dev0, b * 4),
            d_arp(dev0, pitch * steps * 4), d_arr(dev0, pitch * steps * 4),
            d_arv(dev0, pitch * steps * 4);
        Tensor t_arp(d_arp.span(), DType::I32, {b, steps});
        Tensor t_arr(d_arr.span(), DType::I32, {b, steps});
        Tensor t_arv(d_arv.span(), DType::I32, {b, steps});
        t_arp.nb[1] = t_arr.nb[1] = t_arv.nb[1] = pitch * 4;
        Tensor t_align(d_align.span(), DType::I32, {t, b});
        Tensor t_ne(d_ne.span(), DType::I32, {b});
        prepare_autoregressive_round(
            Tensor(dv.span(), DType::I32, {t, b}), Tensor(dna.span(), DType::I32, {b}),
            Tensor(da.span(), DType::I32, {b}), Tensor(dfr.span(), DType::I32, {b}),
            Tensor(dbud.span(), DType::I32, {b}), Tensor(dlic.span(), DType::I32, {b}),
            Tensor(drd.span(), DType::I32, {b}), t_align, t_ne, t_arp, t_arr, t_arv, 100, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_align.verify_guards());
        CHECK(d_ne.verify_guards());
        std::vector<std::int32_t> gne(b);
        CUDA_CHECK(cudaMemcpy(gne.data(), t_ne.data, b * 4, cudaMemcpyDeviceToHost));
        // row 0: rem=15 -> bud_ext=14, ctx_ext=49 -> min(10,14,49)=10
        // row 1: rem=4  -> bud_ext=3,  ctx_ext=4  -> min(10,3,4)=3
        CHECK(gne == std::vector<std::int32_t>{10, 3});

        // prepare_masked_block with W=24
        const int w24 = 24;
        const std::vector<std::int32_t> mb_v = {5, 0};
        DeviceBuffer dmv(dev0, 8);
        h2d_sync(dmv.data(), mb_v.data(), 8);
        CanaryDeviceBuffer dmi(dev0, w24 * b * 4), dmp(dev0, w24 * b * 4);
        Tensor tmi(dmi.span(), DType::I32, {w24, b}), tmp(dmp.span(), DType::I32, {w24, b});
        prepare_masked_block(Tensor(dna.span(), DType::I32, {b}), Tensor(dfr.span(), DType::I32, {b}),
                             Tensor(dmv.span(), DType::I32, {b}), 777, tmi, tmp, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dmi.verify_guards());
        std::vector<std::int32_t> gmi(w24 * b), gmp(w24 * b);
        CUDA_CHECK(cudaMemcpy(gmi.data(), tmi.data, w24 * b * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gmp.data(), tmp.data, w24 * b * 4, cudaMemcpyDeviceToHost));
        CHECK(gmi[0] == 999);
        CHECK(gmi[1] == 777);
        CHECK(gmp[23] == 54); // clamped at 50 + (5 - 1)
        CHECK(gmi[w24] == 0); // empty row zeroed
    }

    // 3. Single-Graph Overlap=1 Lookahead cursor (3 replays of ONE captured graph!)
    {
        const std::uint32_t B = 4, max_ctx = 102;
        CanaryDeviceBuffer d_ctrl(dev0, sizeof(LookaheadDeviceControl));
        const std::vector<std::int64_t> sa = {1000, 2000, 3000, 4000};
        const std::vector<std::int64_t> sb = {5000, 6000, 7000, 8000};
        const std::vector<std::int32_t> sids = {11, 22, 33, 44};
        const std::vector<std::int32_t> live = {1, 1, 0, 1};
        const std::vector<std::int32_t> pos0 = {10, 100, 50, 20};
        std::vector<std::int32_t> rope0(3 * B, 10);

        DeviceBuffer dsa(dev0, B * 8), dsb(dev0, B * 8), dsrc(dev0, B * 8), ddst(dev0, B * 8),
            dsid(dev0, B * 4), dlv(dev0, B * 4), dinp(dev0, B * 4), dpos(dev0, B * 4),
            drp(dev0, 3 * B * 4), degi(dev0, 2 * B * 4), degs(dev0, 2 * 4);
        h2d_sync(dsa.data(), sa.data(), B * 8);
        h2d_sync(dsb.data(), sb.data(), B * 8);
        h2d_sync(dsid.data(), sids.data(), B * 4);
        h2d_sync(dlv.data(), live.data(), B * 4);
        h2d_sync(dpos.data(), pos0.data(), B * 4);
        h2d_sync(drp.data(), rope0.data(), 3 * B * 4);
        memset_sync(dinp.data(), 0, B * 4);

        auto* ctrl = reinterpret_cast<LookaheadDeviceControl*>(d_ctrl.span().data);
        device_lookahead_init(ctrl, reinterpret_cast<const std::int64_t*>(dsa.data()),
                              reinterpret_cast<const std::int64_t*>(dsb.data()),
                              reinterpret_cast<std::int64_t*>(dsrc.data()),
                              reinterpret_cast<std::int64_t*>(ddst.data()), B, max_ctx, exec);

        cudaGraph_t g{};
        cudaGraphExec_t ge{};
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
        device_lookahead_publish_and_advance(
            ctrl, reinterpret_cast<const std::int32_t*>(dsid.data()),
            reinterpret_cast<const std::int32_t*>(dlv.data()),
            reinterpret_cast<const std::int64_t*>(dsa.data()),
            reinterpret_cast<const std::int64_t*>(dsb.data()),
            reinterpret_cast<std::int32_t*>(dinp.data()),
            reinterpret_cast<std::int32_t*>(dpos.data()),
            reinterpret_cast<std::int32_t*>(drp.data()), 3,
            reinterpret_cast<std::int64_t*>(dsrc.data()),
            reinterpret_cast<std::int64_t*>(ddst.data()),
            reinterpret_cast<std::int32_t*>(degi.data()),
            reinterpret_cast<std::uint32_t*>(degs.data()), B, exec);
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        // Replay 3 times: cursor 0->1->0->1, step 0->1->2->3
        for (int step = 0; step < 3; ++step) {
            CUDA_CHECK(cudaGraphLaunch(ge, cuda_stream_of(exec)));
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(g));
        CHECK(d_ctrl.verify_guards());

        LookaheadDeviceControl h_ctrl{};
        std::vector<std::int32_t> h_pos(B);
        std::vector<std::int64_t> h_src(B), h_dst(B);
        std::vector<std::uint32_t> h_es(2);
        CUDA_CHECK(cudaMemcpy(&h_ctrl, ctrl, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pos.data(), dpos.data(), B * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_src.data(), dsrc.data(), B * 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dst.data(), ddst.data(), B * 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_es.data(), degs.data(), 8, cudaMemcpyDeviceToHost));
        CHECK(h_ctrl.cursor == 1U);
        CHECK(h_ctrl.step_counter == 3U);
        CHECK(h_pos == std::vector<std::int32_t>{13, 101, 50, 23}); // row1 clamped at 101, row2 dead!
        CHECK(h_src == sb); // next_slot == 1 -> src = slot_b, dst = slot_a
        CHECK(h_dst == sa);
        CHECK(h_es == std::vector<std::uint32_t>{2U, 1U}); // slot 0 got step 2, slot 1 got step 1
    }
}
