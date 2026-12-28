#include "../common/test_support.h"
#include "common/testing/linear/weight_factory.h"
#include "common/testing/base/reference.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/reduction.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <bit>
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

float cpu_sampling_uniform(unsigned long long seed, int position, SamplePurpose purpose, unsigned int sub = 0U) {
    unsigned long long key = seed;
    key = cpu_splitmix64(key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
                                0xD1B54A32D192ED03ULL));
    key = cpu_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(static_cast<std::int32_t>(purpose))) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1DULL));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0F / 16777216.0F);
}

struct PenaltyShard {
    DeviceBuffer bits, counts;
    ShardedPenaltyTable view;

    PenaltyShard(std::span<const std::int32_t> history, int begin, int rows)
        : bits(0, (rows + 31) / 32 * sizeof(unsigned)), counts(0, rows * sizeof(std::uint16_t)) {
        std::vector<unsigned> seen((rows + 31) / 32);
        std::vector<std::uint16_t> frequency(rows);
        for (int i = 0; i < rows && begin + i < static_cast<int>(history.size()); ++i) {
            frequency[i] = history[begin + i];
            if (frequency[i]) seen[i / 32] |= 1U << (i % 32);
        }
        bits.copy_from_host(seen.data(), bits.size());
        counts.copy_from_host(frequency.data(), counts.size());
        view = {reinterpret_cast<unsigned*>(bits.data()),
                nullptr,
                reinterpret_cast<std::uint16_t*>(counts.data()),
                begin,
                rows,
                (rows + 31) / 32,
                1,
                0};
    }
};

struct CpuSupport {
    std::vector<int> ids;
    std::vector<float> scores;
    std::vector<float> probs;
};

CpuSupport cpu_build_support(const std::vector<std::uint64_t>& merged_keys,
                             const SamplingRowDesc& cfg, double full_mass) {
    CpuSupport s;
    const int cap = (cfg.top_k > 0 && cfg.top_k < kUnifiedShardSummaryCap)
                        ? cfg.top_k
                        : kUnifiedShardSummaryCap;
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
    for (std::size_t i = 0; i < s.ids.size(); ++i) {
        s.probs[i] = std::exp(s.scores[i] * inv_t - m);
    }
    const float min_p_th = cfg.min_p > 0.0F ? cfg.min_p * s.probs[0] : -1.0F;
    const bool use_top_p = cfg.top_p < 1.0F;
    const float top_p_t  = cfg.top_p * full_mass;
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

TEST_CASE("sampling: streaming BF16 Top-64 ties, overflow, masks and bans") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr int B = 64, V = 248320, K = kUnifiedShardSummaryCap, words = V / 32;
    // A partial final vector also exercises the append after a possible retry.
    constexpr int domain = V - 3;
    std::vector<std::uint16_t> scores(B * V);
    std::vector<SamplingRowDesc> configs(B);
    std::vector<std::uint32_t> masks(2 * words, 0);
    std::fill_n(masks.begin(), words, 0xaaaaaaaaU);
    DeviceBuffer dm(0, masks.size() * 4);
    h2d_sync(dm.data(), masks.data(), dm.size());
    std::vector<std::uint64_t> expected(B * K);
    for (int b = 0; b < B; ++b) {
        const int pattern = b % 6;
        auto& cfg = configs[b];
        cfg.temperature = 1.0F;
        cfg.top_k = K;
        if (pattern == 3 || pattern == 4) {
            cfg.flags                = SamplingRowDesc::kFlagHasMask;
            cfg.mask_slot            = pattern == 4 ? 1 : 0;
            cfg.min_tokens_remaining = 1;
            cfg.num_banned_tokens = 2;
            cfg.banned_tokens[0] = 1;
            cfg.banned_tokens[1] = 7;
        }
        std::vector<std::pair<float, int>> order;
        order.reserve(domain);
        for (int id = 0; id < V; ++id) {
            float value = -2.0F;
            switch (pattern) {
                case 0: break; // all equal
                case 1: value = id % 97 == 0 ? 1.0e30F : -1.0e30F; break;
                case 2: // Thousands of late winners displace the entire initial selection.
                    if (id >= domain - 4096) { value = 1000.0F + (id % 113); }
                    break;
                case 3:
                case 4: value = id < 10 ? 100.0F : 0.0F; break;
                case 5: value = static_cast<float>(id / 32); break;
            }
            auto& bits = scores[b * V + id];
            bits = float_to_bf16_bits_rn(value);
            if (id >= domain || pattern == 4) { continue; }
            if (pattern == 3 && (id % 2 == 0 || id == 1 || id == 7)) { continue; }
            order.emplace_back(-bf16_bits_to_float(bits), id);
        }
        const auto n = std::min<std::size_t>(K, order.size());
        std::partial_sort(order.begin(), order.begin() + n, order.end());
        for (std::size_t k = 0; k < n; ++k) {
            expected[b * K + k] = pack_candidate_order_key(-order[k].first, order[k].second);
        }
    }

    DeviceBuffer dx(0, scores.size() * 2), dc(0, B * sizeof(SamplingRowDesc)),
        dy(0, B * sizeof(ShardSummary));
    h2d_sync(dx.data(), scores.data(), dx.size());
    h2d_sync(dc.data(), configs.data(), dc.size());
    Tensor x(dx.span(), DType::BF16, {V, 1, B}),
        y(dy.span(), DType::I64, {kShardSummaryI64Words, 1, B});
    DeviceBuffer dw(0, std::max<std::size_t>(256, vocab_reduce_shards_workspace_bytes(V, B)));
    WorkspaceArena ws(dw.span());
    const ShardedGrammarMaskTable table{reinterpret_cast<const unsigned*>(dm.data()), words, 0, 2,
                                        0};
    vocab_reduce_shards(x, 0, domain, reinterpret_cast<const SamplingRowDesc*>(dc.data()), {}, {},
                        {}, {}, SamplePurpose::Decode, {}, table, y, ws, exec);
    dev.synchronize();
    std::vector<ShardSummary> got(B);
    dy.copy_to_host(got.data(), dy.size());
    for (int b = 0; b < B; ++b) {
        INFO("batch row=" << b);
        CHECK(std::equal(got[b].keys, got[b].keys + K, expected.begin() + b * K));
    }
}

TEST_CASE("sampling: sharded vocabulary reduction (BF16/FP32, shard-local mask, penalties, drafts, "
          "LSE) + sample + accept + path + counts") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // Full-domain probability and sampled IDs for two shards with independent mask slices.
    for (bool use_fp32 : {false, true}) {
        const int shard_v = 10000, domain = 19500, ranks = 2, batch = 3, tokens = 1;
        const int cap     = kUnifiedShardSummaryCap;
        const int rec_w   = kShardSummaryI64Words;
        const auto ws_cap = vocab_reduce_shards_workspace_bytes(shard_v, batch * tokens);
        DeviceBuffer ws_buf(dev0, std::max<std::size_t>(ws_cap, 256));
        WorkspaceArena ws(ws_buf.span());

        // Per-row committed token counts
        std::vector<std::int32_t> h_counts(domain, 0);
        h_counts[42]    = 3;
        h_counts[10050] = 2;
        PenaltyShard penalties[] = {{h_counts, 0, shard_v}, {h_counts, shard_v, shard_v}};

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
        std::vector<SamplingRowDesc> h_cfgs0(batch);
        constexpr auto flags = SamplingRowDesc::kFlagTop1Prob | SamplingRowDesc::kFlagHasMask;
        h_cfgs0[0]           = {.top_k             = 20,
                                .presence_penalty  = .5F,
                                .frequency_penalty = .4F,
                                .flags             = flags | SamplingRowDesc::kFlagHasOutputPen |
                                         SamplingRowDesc::kFlagHasFreqPen,
                                .seed         = 111,
                                .penalty_slot = 0,
                                .mask_slot    = 0};
        h_cfgs0[1]           = {.temperature = .8F,
                                .top_k       = 8,
                                .top_p       = .9F,
                                .min_p       = .05F,
                                .flags       = flags,
                                .seed        = 222,
                                .mask_slot   = 0};
        h_cfgs0[2].flags     = SamplingRowDesc::kFlagTop1Prob;
        DeviceBuffer d_cfgs0(dev0, batch * sizeof(SamplingRowDesc));
        d_cfgs0.copy_from_host(h_cfgs0.data(), d_cfgs0.size());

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
            ShardedGrammarMaskTable masks{
                reinterpret_cast<const unsigned*>(r ? d_mask1.data() : d_mask0.data()), mask_words,
                begin, 1, dev0};
            vocab_reduce_shards(
                t_l, begin, domain, reinterpret_cast<const SamplingRowDesc*>(d_cfgs0.data()), {},
                {}, {}, {}, SamplePurpose::Decode, penalties[r].view, masks, t_out, ws, exec);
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
            sample_from_summaries(t_all, reinterpret_cast<const SamplingRowDesc*>(d_cfgs0.data()),
                                  Tensor(d_lpos.span(), DType::I32, {batch}), {},
                                  SamplePurpose::Decode, t_sampled, t_top1p, {},
                                  Tensor(d_live.span(), DType::I32, {batch}), {}, exec);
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
                const auto sup    = cpu_build_support(all_keys, h_cfgs0[1], z);
                const int exp_tok = cpu_pick(sup, -1,
                                             reference_exact_uniform_f64(h_cfgs0[1].seed, h_lpos[1],
                                                                         SamplePurpose::Decode, 0));
                CHECK(got_ids[1] == exp_tok);
            }
        }
    }

    // Point-mass and conditional drafts over two ranks.
    {
        const int d = 3, w = d + 1, batch = 2, ranks = 2;
        std::vector<ShardSummary> h_keys(w * batch * ranks);
        // Row 0: greedy (T=0); Row 1: stochastic (T=1.0)
        std::vector<SamplingRowDesc> h_cfgs(batch);
        h_cfgs[0] = {.temperature = 0.0F, .top_k = 20, .top_p = 1.0F, .seed = 777ULL};
        h_cfgs[1] = {.temperature = 1.0F, .top_k = 4, .top_p = 1.0F, .seed = 888ULL};

        auto set_rank_keys = [&](int r, int b, int col,
                                 std::initializer_list<std::pair<int, float>> items) {
            auto& summary       = h_keys[(r * batch + b) * w + col];
            summary.max_temp    = items.begin()->second;
            summary.draft_score = -INFINITY;
            for (auto [id, sc] : items) {
                summary.keys[summary.allowed_count++] = pack_candidate_order_key(sc, id);
                summary.sum_temp += std::exp(sc - summary.max_temp);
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
        DeviceBuffer dk(dev0, h_keys.size() * sizeof(ShardSummary)),
            dc(dev0, batch * sizeof(SamplingRowDesc)), dd(dev0, h_drafts.size() * 4),
            de(dev0, batch * 4), dp(dev0, batch * 4);
        h2d_sync(dk.data(), h_keys.data(), h_keys.size() * sizeof(ShardSummary));
        h2d_sync(dc.data(), h_cfgs.data(), batch * sizeof(SamplingRowDesc));
        h2d_sync(dd.data(), h_drafts.data(), h_drafts.size() * 4);
        h2d_sync(de.data(), h_ext.data(), batch * 4);
        h2d_sync(dp.data(), h_bpos.data(), batch * 4);

        CanaryDeviceBuffer d_ltok(dev0, w * batch * 4), d_lcnt(dev0, batch * 4);
        Tensor tk(dk.span(), DType::I64, {kShardSummaryI64Words, w, batch, ranks});
        Tensor td(dd.span(), DType::I32, {d, batch});
        Tensor te(de.span(), DType::I32, {batch});
        Tensor tp(dp.span(), DType::I32, {batch});
        Tensor tlt(d_ltok.span(), DType::I32, {w, batch});
        Tensor tlc(d_lcnt.span(), DType::I32, {batch});

        verify_accept_from_summaries(tk, reinterpret_cast<const SamplingRowDesc*>(dc.data()), td,
                                     {}, {}, te, tp, {}, tlt, tlc, {}, {}, {}, exec);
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
        verify_accept_from_summaries(tk, reinterpret_cast<const SamplingRowDesc*>(dc.data()), td,
                                     Tensor(dcid.span(), DType::I32, {16, d, batch}),
                                     Tensor(dpq.span(), DType::FP32, {16, d, batch}), te, tp, {},
                                     tlt, tlc, {}, {}, {}, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_ltok.verify_guards());
        CUDA_CHECK(cudaMemcpy(got_cnt.data(), tlc.data, batch * 4, cudaMemcpyDeviceToHost));
        CHECK(got_cnt[0] == 3);
        CHECK(got_cnt[1] == 4); // all 3 drafts accepted + 1 bonus!
    }

    // 3. Conditional candidate path, raw or merged, with independently decoded codebooks.
    for (const auto qt : {QType::BF16, QType::Q8_G32_FP16}) {
        constexpr int batch = 3, domain = 64, rank = 256;
        auto pred = make_test_weight(dev, qt, domain, rank, 5002, 0.3F);
        auto succ = make_test_weight(dev, qt, domain, rank, 5003, 0.3F);
        if (qt == QType::Q8_G32_FP16) {
            // Signed FP16 scales are legal. Flip alternate groups of one matrix only.
            auto* scales = reinterpret_cast<std::uint16_t*>(pred.host_bytes.data() + domain * rank);
            for (int i = 1; i < domain * rank / 32; i += 2) { scales[i] ^= 0x8000U; }
            h2d_sync(pred.dev_buf.data(), pred.host_bytes.data(), pred.host_bytes.size());
        }
        const std::vector<int> anchors{5, 7, 9}, positions{10, 20, 30}, live{1, 1, 0};
        std::vector<SamplingRowDesc> cfgs(batch);
        cfgs[0].temperature = 0.0F;
        cfgs[1].temperature = 0.7F;
        cfgs[1].seed = 1000;
        auto upload = [&](const auto& host) {
            DeviceBuffer buffer(dev0, host.size() * sizeof(host[0]));
            h2d_sync(buffer.data(), host.data(), buffer.size());
            return buffer;
        };
        auto da = upload(anchors), dbp = upload(positions), dlv = upload(live), dc = upload(cfgs);
        struct PathCase {
            int steps, ranks;
            bool padded = false;
        };
        // Exercise identical padding rules on both sides of the parallel scoring threshold.
        constexpr PathCase cases[] = {
            {1, 0},        {3, 2},       {4, 2},       {8, 1},       {15, 0},
            {15, 3},       {17, 2},      {3, 0, true}, {4, 0, true}, {5, 0, true},
            {33, 0, true}, {3, 2, true}, {4, 2, true},
        };
        for (const auto& [steps, ranks, padded] : cases) {
            INFO("format=" << static_cast<int>(qt) << " steps=" << steps << " ranks=" << ranks
                           << " padded=" << padded);
            const int cols = steps * batch;
            const auto hidden = make_host_bf16(rank * cols, 5001, 0.3F);
            std::vector<int> ids(16 * cols);
            std::vector<float> unary(ids.size());
            std::vector<std::uint64_t> keys(ids.size() * std::max(1, ranks));
            for (int col = 0; col < cols; ++col) {
                for (int c = 0; c < 16; ++c) {
                    const int i = col * 16 + c;
                    ids[i] = (17 * col + 7 * c) % domain;
                    unary[i] = 2.0F - 0.05F * c;
                    if (padded && (c >= 11 || (!ranks && c == col % 7))) {
                        ids[i] = INT_MAX;
                        unary[i] = 10000.0F; // Must lose even when this is the largest finite bias.
                    }
                    if (ranks) {
                        keys[(c % ranks * cols + col) * 16 + c / ranks] =
                            pack_candidate_order_key(unary[i], ids[i]);
                    }
                }
            }
            auto dh = upload(hidden), di = upload(ids), du = upload(unary), dk = upload(keys);
            CanaryDeviceBuffer mids(dev0, cols * 16 * 4), dr(dev0, cols * 4),
                pq(dev0, cols * 16 * 4), conf(dev0, cols * 4);
            Tensor tmids(mids.span(), DType::I32, {16, steps, batch});
            Tensor tdr(dr.span(), DType::I32, {steps, batch});
            Tensor tpq(pq.span(), DType::FP32, {16, steps, batch});
            Tensor tconf(conf.span(), DType::FP32, {steps, batch});
            const Tensor th(dh.span(), DType::BF16, {rank, steps, batch});
            const Tensor ta(da.span(), DType::I32, {batch});
            const Tensor tpos(dbp.span(), DType::I32, {batch});
            const Tensor tlive(dlv.span(), DType::I32, {batch});
            const auto* configs = reinterpret_cast<const SamplingRowDesc*>(dc.data());
            const auto capacity = candidate_selector_path_workspace_capacity_bytes(
                ranks ? CandidateSelectorInput::GatheredKeys : CandidateSelectorInput::Candidates,
                1, steps, 1, batch);
            CanaryDeviceBuffer scratch(dev0, std::max<std::size_t>(256, capacity));
            WorkspaceArena ws(scratch.span());
            const bool with_confidence = steps != 1 && steps != 4;
            auto launch = [&](const Weight& w) {
                if (ranks) {
                    const Tensor keys(dk.span(), DType::I64, {16, steps, batch, ranks});
                    if (with_confidence) {
                        candidate_selector_path(keys, th, ta, w, succ.weight, domain, tpos, configs,
                                                tmids, tdr, tpq, tconf, tlive, ws, exec);
                    } else {
                        candidate_selector_path(keys, th, ta, w, succ.weight, domain, tpos, configs,
                                                tmids, tdr, tpq, tlive, ws, exec);
                    }
                } else {
                    const Tensor input(di.span(), DType::I32, {16, steps, batch});
                    const Tensor scores(du.span(), DType::FP32, {16, steps, batch});
                    if (with_confidence) {
                        candidate_selector_path(input, scores, th, ta, w, succ.weight, domain, tpos,
                                                configs, tdr, tpq, tconf, tlive, ws, exec);
                    } else {
                        candidate_selector_path(input, scores, th, ta, w, succ.weight, domain, tpos,
                                                configs, tdr, tpq, tlive, ws, exec);
                    }
                }
            };
            auto invalid = pred.weight;
            if (qt == QType::BF16) { invalid.layout = QuantLayout::RowSplit; }
            else { invalid.group = 64; }
            CHECK_THROWS_AS(launch(invalid), std::invalid_argument);
            capture_and_replay_graph(cuda_stream_of(exec), [&] { launch(pred.weight); });
            CHECK(scratch.verify_guards());
            CHECK(mids.verify_guards());
            CHECK(dr.verify_guards());
            CHECK(pq.verify_guards());
            CHECK(conf.verify_guards());

            std::vector<int> drafts(cols), merged(ids.size());
            std::vector<float> confidence(cols), q(ids.size());
            CUDA_CHECK(cudaMemcpy(drafts.data(), tdr.data, cols * 4, cudaMemcpyDeviceToHost));
            if (with_confidence) {
                CUDA_CHECK(cudaMemcpy(confidence.data(), tconf.data, cols * 4, cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemcpy(q.data(), tpq.data, q.size() * 4, cudaMemcpyDeviceToHost));
            if (ranks) {
                CUDA_CHECK(cudaMemcpy(merged.data(), tmids.data, ids.size() * 4, cudaMemcpyDeviceToHost));
            }
            for (int b = 0; b < batch; ++b) {
                int prev = anchors[b];
                for (int s = 0; s < steps; ++s) {
                    const int col = b * steps + s;
                    double from[rank], to[rank], scores[16];
                    decode_weight_row_f64(pred.host_view, prev, from);
                    for (int c = 0; c < 16; ++c) {
                        const int i = col * 16 + c;
                        if (ranks) { CHECK(merged[i] == (live[b] ? ids[i] : 0)); }
                        if (ids[i] == INT_MAX) {
                            CHECK(std::bit_cast<std::uint32_t>(q[i]) == 0U);
                            scores[c] = -std::numeric_limits<double>::infinity();
                            continue;
                        }
                        decode_weight_row_f64(succ.host_view, ids[i], to);
                        scores[c] = unary[i];
                        for (int r = 0; r < rank; ++r) {
                            scores[c] += from[r] * bf16_bits_to_float(hidden[col * rank + r]) * to[r];
                        }
                    }
                    int chosen = std::max_element(scores, scores + 16) - scores;
                    const double maximum = scores[chosen];
                    const bool sample = cfgs[b].temperature > 0;
                    double mass = 0;
                    for (double& score : scores) {
                        score = std::exp((score - maximum) / (sample ? cfgs[b].temperature : 1.0));
                        mass += score;
                    }
                    if (with_confidence) {
                        CHECK(std::abs(confidence[col] - (live[b] ? 1.0 / mass : 0.0)) < 2e-6);
                    }
                    double u = cpu_sampling_uniform(cfgs[b].seed, positions[b] + s,
                                                    SamplePurpose::DFlashProposal);
                    for (int c = 0; c < 16; ++c) {
                        const double prob = sample ? scores[c] / mass : double(c == chosen);
                        CHECK(std::abs(q[col * 16 + c] - (live[b] ? prob : 0.0)) < 2e-6);
                        if (sample && u >= 0 && u < prob) { chosen = c; }
                        u -= prob;
                    }
                    prev = ids[col * 16 + chosen];
                    CHECK(drafts[col] != INT_MAX);
                    CHECK(drafts[col] == (live[b] ? prev : 0));
                }
            }
        }

        // Empty-support columns (all INT_MAX with finite unary biases or all-zero gathered keys)
        // must never produce NaN, out-of-bounds reads, or sentinel drafts on either path.
        for (int steps : {3, 4}) {
            for (int ranks : {0, 2}) {
                for (int empty_step : {0, 1}) {
                    const int cols    = steps * batch;
                    const auto hidden = make_host_bf16(rank * cols, 6100 + steps * 10 + empty_step, 0.25F);
                    std::vector<int> ids(16 * cols);
                    std::vector<float> unary(ids.size());
                    std::vector<std::uint64_t> keys(ids.size() * std::max(1, ranks), 0ULL);
                    for (int b = 0; b < batch; ++b) {
                        for (int s = 0; s < steps; ++s) {
                            const int col = b * steps + s;
                            for (int c = 0; c < 16; ++c) {
                                const int i = col * 16 + c;
                                if (s == empty_step) {
                                    ids[i]   = INT_MAX;
                                    unary[i] = 5.0F;
                                } else {
                                    ids[i]   = (13 * col + 5 * c) % domain;
                                    unary[i] = 1.5F - 0.05F * c;
                                    if (ranks) {
                                        keys[(c % ranks * cols + col) * 16 + c / ranks] =
                                            pack_candidate_order_key(unary[i], ids[i]);
                                    }
                                }
                            }
                        }
                    }
                    auto dh = upload(hidden), di = upload(ids), du = upload(unary), dk = upload(keys);
                    CanaryDeviceBuffer mids(dev0, cols * 16 * 4), dr(dev0, cols * 4),
                        pq(dev0, cols * 16 * 4), conf(dev0, cols * 4);
                    Tensor tmids(mids.span(), DType::I32, {16, steps, batch});
                    Tensor tdr(dr.span(), DType::I32, {steps, batch});
                    Tensor tpq(pq.span(), DType::FP32, {16, steps, batch});
                    Tensor tconf(conf.span(), DType::FP32, {steps, batch});
                    const Tensor th(dh.span(), DType::BF16, {rank, steps, batch});
                    const Tensor ta(da.span(), DType::I32, {batch});
                    const Tensor tpos(dbp.span(), DType::I32, {batch});
                    const Tensor tlive(dlv.span(), DType::I32, {batch});
                    const auto* configs = reinterpret_cast<const SamplingRowDesc*>(dc.data());
                    const auto capacity = candidate_selector_path_workspace_capacity_bytes(
                        ranks ? CandidateSelectorInput::GatheredKeys : CandidateSelectorInput::Candidates,
                        1, steps, 1, batch);
                    CanaryDeviceBuffer scratch(dev0, std::max<std::size_t>(256, capacity));
                    WorkspaceArena ws(scratch.span());
                    if (ranks) {
                        const Tensor tkeys(dk.span(), DType::I64, {16, steps, batch, ranks});
                        candidate_selector_path(tkeys, th, ta, pred.weight, succ.weight, domain,
                                                tpos, configs, tmids, tdr, tpq, tconf, tlive, ws, exec);
                    } else {
                        const Tensor tinput(di.span(), DType::I32, {16, steps, batch});
                        const Tensor tscores(du.span(), DType::FP32, {16, steps, batch});
                        candidate_selector_path(tinput, tscores, th, ta, pred.weight, succ.weight,
                                                domain, tpos, configs, tdr, tpq, tconf, tlive, ws, exec);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                    CHECK(mids.verify_guards());
                    CHECK(dr.verify_guards());
                    CHECK(pq.verify_guards());
                    CHECK(conf.verify_guards());
                    CHECK(scratch.verify_guards());
                    std::vector<int> got_drafts(cols);
                    std::vector<float> got_q(cols * 16), got_conf(cols);
                    CUDA_CHECK(cudaMemcpy(got_drafts.data(), dr.span().data, got_drafts.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(got_q.data(), pq.span().data, got_q.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(got_conf.data(), conf.span().data, got_conf.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    for (int b = 0; b < batch; ++b) {
                        for (int s = empty_step; s < steps; ++s) {
                            const int col = b * steps + s;
                            CHECK(got_drafts[col] == 0);
                            CHECK(got_conf[col] == 0.0F);
                            for (int c = 0; c < 16; ++c) {
                                CHECK(got_q[col * 16 + c] == 0.0F);
                            }
                        }
                    }
                }
            }
        }
    }

    // Seed duplicates, commit a licensed prefix, and leave the inactive slot untouched.
    {
        const std::array<int, 5> ids{3, 7, 3, 3, 12};
        const std::array<int, 6> batch_ids{1, 1, 2, 5, 5, 5};
        const std::array<int, 2> lens{2, 1}, slots{1, 0}, live{1, 0};
        std::array<SamplingRowDesc, 2> rows{};
        for (int b = 0; b < 2; ++b) {
            rows[b].flags = SamplingRowDesc::kFlagHasOutputPen | SamplingRowDesc::kFlagHasFreqPen;
            rows[b].penalty_slot = slots[b];
        }
        auto upload = [&](const auto& host) {
            DeviceBuffer d(dev0, sizeof(host));
            d.copy_from_host(host.data(), d.size());
            return d;
        };
        auto di = upload(ids), db = upload(batch_ids), dl = upload(lens), ds = upload(slots),
             da = upload(live), dr = upload(rows);
        DeviceBuffer last(dev0, 8);
        CanaryDeviceBuffer bits(dev0, 8), counts(dev0, 32 * 2 * 2);
        memset_sync(bits.span().data, 0, 8);
        memset_sync(counts.span().data, 0, 128);
        const ShardedPenaltyTable table{reinterpret_cast<unsigned*>(bits.span().data),
                                        nullptr,
                                        reinterpret_cast<std::uint16_t*>(counts.span().data),
                                        0,
                                        32,
                                        1,
                                        2,
                                        dev0};
        seed_sharded_output_penalties(Tensor(di.span(), DType::I32, {5}), 0, table, exec);
        Tensor previous(last.span(), DType::I32, {2});
        commit_tokens_and_penalties(
            Tensor(db.span(), DType::I32, {3, 2}), Tensor(dl.span(), DType::I32, {2}),
            Tensor(ds.span(), DType::I32, {2}), Tensor(da.span(), DType::I32, {2}),
            reinterpret_cast<const SamplingRowDesc*>(dr.data()), previous, table, {}, {}, {}, exec);
        dev.synchronize();
        CHECK(bits.verify_guards());
        CHECK(counts.verify_guards());
        std::array<std::uint16_t, 64> got{}, expected{};
        CUDA_CHECK(
            cudaMemcpy(got.data(), table.output_counts, sizeof(got), cudaMemcpyDeviceToHost));
        expected[3] = 3;
        expected[7] = expected[12] = 1;
        expected[32 + 1]           = 2;
        CHECK(got == expected);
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


namespace {
Tensor wrap_dev(void* ptr, std::size_t bytes, DType dt, std::array<std::int32_t, 4> shape, int dev) {
    return Tensor(MemorySpan{static_cast<std::byte*>(ptr), bytes, MemoryKind::Device, dev}, dt, {shape[0], shape[1], shape[2], shape[3]});
}
} // namespace

TEST_CASE("DFlash2 sparse grammar rejection preserves the masked target law and logprobs") {
    DeviceContext dev(0);
    const auto exec   = dev.compute_view();
    const auto upload = [&](const auto& host) {
        DeviceBuffer buf(dev.device_id(), host.size() * sizeof(host[0]));
        buf.copy_from_host(host.data(), buf.size());
        return buf;
    };

    constexpr int batch = 10000, a = 10, b = 11, forbidden = 12, prefix = 13;
    constexpr int k = kSparseSpeculativeCandidates;
    for (const int col : {0, 1}) {
        const int d = col + 1, w = d + 1;
        std::vector<SamplingRowDesc> configs(batch);
        std::vector<int> drafts(batch * d, prefix), extents(batch), positions(batch, 9);
        std::vector<int> ids(batch * d * k, INT_MAX);
        std::vector<float> q(ids.size());
        for (int r = 0; r < batch; ++r) {
            // Stratify draws from Q=(.4, .1, .5) exactly. Legal proposals must be
            // accepted under P=(.5, .5, 0). The forbidden half needs a (.2, .8) draw.
            const int draft             = r % 10 < 4 ? a : (r % 10 == 4 ? b : forbidden);
            configs[r].temperature      = 1.F;
            configs[r].seed             = 5000ULL + r;
            configs[r].top_k            = 2;
            if (draft == forbidden) configs[r].flags |= SamplingRowDesc::kFlagRejectAtExtent;
            extents[r]                  = draft == forbidden ? col : d;
            drafts[r * d + col]         = draft;
            if (col) {
                ids[r * d * k] = prefix;
                q[r * d * k]   = 1.F;
            }
            const int first = (r * d + col) * k;
            ids[first]      = a;
            ids[first + 1]  = b;
            ids[first + 2]  = forbidden;
            q[first]        = .4F;
            q[first + 1]    = .1F;
            q[first + 2]    = .5F;
        }
        auto proposed = upload(drafts), ext = upload(extents);
        auto pos = upload(positions), candidates = upload(ids), probs = upload(q);
        DeviceBuffer tokens(0, batch * w * sizeof(int)), counts(0, batch * sizeof(int));
        Tensor licensed(tokens.span(), DType::I32, {w, batch});
        Tensor lengths(counts.span(), DType::I32, {batch});
        for (const bool emit : {false, true}) {
            CAPTURE(col);
            CAPTURE(emit);
            constexpr int width = kShardSummaryI64Words;
            std::vector<ShardSummary> keys(batch * w);
            for (int r = 0; r < batch; ++r) {
                if (emit) configs[r].flags |= SamplingRowDesc::kFlagWantLogprobs;
                for (int t = 0; t <= extents[r]; ++t) {
                    auto& rec   = keys[r * w + t];
                    rec.keys[0] = pack_candidate_order_key(0.F, t < col ? prefix : a);
                    if (t >= col) rec.keys[1] = pack_candidate_order_key(0.F, b);
                    rec.allowed_count = t < col ? 1 : 2;
                    rec.sum_temp = rec.sum_unit = rec.allowed_count;
                    rec.draft_score             = t < extents[r] ? 0.F : -INFINITY;
                }
            }
            auto cfg    = upload(configs);
            auto target = upload(keys);
            DeviceBuffer sampled(0, batch * w * sizeof(float));
            LogprobOutputs lp{};
            if (emit) lp.sampled_logprobs = Tensor(sampled.span(), DType::FP32, {w, batch});
            verify_accept_from_summaries(Tensor(target.span(), DType::I64, {width, w, batch, 1}),
                                         reinterpret_cast<const SamplingRowDesc*>(cfg.data()),
                                         Tensor(proposed.span(), DType::I32, {d, batch}),
                                         Tensor(candidates.span(), DType::I32, {k, d, batch}),
                                         Tensor(probs.span(), DType::FP32, {k, d, batch}),
                                         Tensor(ext.span(), DType::I32, {batch}),
                                         Tensor(pos.span(), DType::I32, {batch}), {}, licensed,
                                         lengths, lp, {}, {}, exec);
            dev.synchronize(StreamDomain::Compute);
            std::vector<int> out(batch * w), count(batch);
            std::vector<float> logprobs(batch * w);
            tokens.copy_to_host(out.data(), tokens.size());
            counts.copy_to_host(count.data(), counts.size());
            if (emit) sampled.copy_to_host(logprobs.data(), sampled.size());

            int observed_a = 0, corrected_a = 0, bonus_a = 0;
            for (int r = 0; r < batch; ++r) {
                const int idx = r * w + col;
                REQUIRE(count[r] == extents[r] + 1);
                if (col) REQUIRE(out[r * w] == prefix);
                REQUIRE((out[idx] == a || out[idx] == b));
                observed_a += out[idx] == a;
                if (configs[r].flags & SamplingRowDesc::kFlagRejectAtExtent) {
                    corrected_a += out[idx] == a;
                    REQUIRE(out[idx + 1] == 0);
                    if (emit) REQUIRE(logprobs[idx + 1] == -INFINITY);
                } else {
                    REQUIRE(out[idx] == drafts[r * d + col]);
                    REQUIRE((out[idx + 1] == a || out[idx + 1] == b));
                    bonus_a += out[idx + 1] == a;
                }
                if (emit) {
                    if (col) REQUIRE(std::abs(logprobs[r * w]) < 1.e-6F);
                    for (int t = col; t < count[r]; ++t)
                        REQUIRE(std::abs(logprobs[r * w + t] + std::log(2.F)) < 1.e-6F);
                }
            }
            CAPTURE(observed_a);
            CAPTURE(corrected_a);
            CAPTURE(bonus_a);
            CHECK(std::abs(observed_a / double(batch) - .5) < .015);
            CHECK(std::abs(corrected_a / double(batch / 2) - .2) < .03);
            CHECK(std::abs(bonus_a / double(batch / 2) - .5) < .04);
        }
    }
}

TEST_CASE("sampling: unit-temperature LogprobOutputs "
          "(greedy/stochastic/top_k-invariance/VTP/masked/SpecVerify)") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();
    const int dev0 = ctx.device_id();

    // 1. Sample with R = 2 VocabTP shards, V = 6500 (non-multiple of tile), B = 3:
    //    row 0: greedy T=0, logprob_top_k=5
    //    row 1: stochastic T=0.8, top_k=2, top_p=0.9, logprob_top_k=5 (verifies top_k=2 invariance + top-5 logprobs!)
    //    row 2: stochastic T=0.7, shard-local grammar mask + penalties, logprob_top_k=4
    constexpr int V       = 6500;
    constexpr int R       = 2;
    constexpr int shard_v = V / R;
    constexpr int B       = 3;
    constexpr int width   = kShardSummaryI64Words;
    constexpr int k_lp    = 5;

    std::vector<float> h_logits_f32(static_cast<std::size_t>(V) * B);
    std::vector<std::uint16_t> h_logits_bf16(h_logits_f32.size());
    std::uint32_t rng = 0x51a9e3U;
    auto next_f = [&]() -> float {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<float>(static_cast<std::int32_t>(rng >> 8) - (1 << 23)) /
               static_cast<float>(1 << 21);
    };
    for (std::size_t i = 0; i < h_logits_f32.size(); ++i) {
        h_logits_f32[i]  = next_f();
        h_logits_bf16[i] = float_to_bf16_bits_rn(h_logits_f32[i]);
    }
    // Inject sharp known peaks across both shards so top-5 crosses shard boundary.
    for (int b = 0; b < B; ++b) {
        h_logits_f32[b * V + 17]   = 11.0F;
        h_logits_f32[b * V + 3301] = 10.25F;
        h_logits_f32[b * V + 509]  = 9.5F;
        h_logits_f32[b * V + 6012] = 8.75F;
        h_logits_f32[b * V + 2200] = 8.0F;
        for (int tok : {17, 3301, 509, 6012, 2200}) {
            h_logits_bf16[b * V + tok] = float_to_bf16_bits_rn(h_logits_f32[b * V + tok]);
        }
    }

    // Grammar mask for row 2: allow tokens where (tok % 3 == 0) || tok in {17, 3301, 6012, 2200}
    const int full_words = (V + 31) / 32;
    std::vector<std::uint32_t> h_mask(static_cast<std::size_t>(full_words), 0U);
    auto set_bit = [&](int tok) { h_mask[tok >> 5] |= (1U << (tok & 31)); };
    for (int v = 0; v < V; ++v) {
        if ((v % 3) == 0 || v == 17 || v == 3301 || v == 6012 || v == 2200) { set_bit(v); }
    }
    std::vector<std::int32_t> h_counts(V, 0);
    h_counts[17]   = 2;
    h_counts[3301] = 1;

    // Per-shard masks sliced on 32-bit word boundary (matching G-02 compact shard packing)
    std::array<DeviceBuffer, R> d_shard_masks{
        DeviceBuffer(dev0, static_cast<std::size_t>(full_words) * 4),
        DeviceBuffer(dev0, static_cast<std::size_t>(full_words) * 4),
    };
    std::array<int, R> shard_wb{}, shard_mw{};
    for (int r = 0; r < R; ++r) {
        const int tb = r * shard_v;
        const int wb = tb / 32;
        const int we = (tb + shard_v + 31) / 32;
        shard_wb[r]  = wb;
        shard_mw[r]  = we - wb;
        h2d_sync(d_shard_masks[r].data(), h_mask.data() + wb, static_cast<std::size_t>(we - wb) * 4);
    }

    const auto ws_bytes = vocab_reduce_shards_workspace_bytes(shard_v, B);
    DeviceBuffer d_ws(dev0, std::max<std::size_t>(ws_bytes, 4096));
    WorkspaceArena ws(d_ws.span());

    for (bool use_bf16 : {false, true}) {
        DeviceBuffer d_gathered(dev0, static_cast<std::size_t>(width) * B * R * sizeof(std::int64_t));
        DeviceBuffer d_gathered_ref(dev0,
                                    static_cast<std::size_t>(width) * B * R * sizeof(std::int64_t));
        std::vector<SamplingRowDesc> cfgs_sample(B);

        for (int r = 0; r < R; ++r) {
            const int tb = r * shard_v;
            std::vector<SamplingRowDesc> cfgs(B);
            cfgs[0].temperature   = 0.0F;
            cfgs[0].logprob_top_k = 5;

            cfgs[1].temperature   = 0.8F;
            cfgs[1].top_k         = 2;
            cfgs[1].top_p         = 0.9F;
            cfgs[1].seed          = 777ULL;
            cfgs[1].logprob_top_k = 5;

            cfgs[2].temperature       = 0.7F;
            cfgs[2].top_k             = 10;
            cfgs[2].presence_penalty  = 1.2F;
            cfgs[2].frequency_penalty = 0.5F;
            cfgs[2].seed              = 999ULL;
            cfgs[2].flags = SamplingRowDesc::kFlagHasMask | SamplingRowDesc::kFlagHasOutputPen |
                            SamplingRowDesc::kFlagHasFreqPen;
            cfgs[2].penalty_slot = 0;
            cfgs[2].mask_slot    = 0;
            const ShardedGrammarMaskTable masks{
                reinterpret_cast<const unsigned*>(d_shard_masks[r].data()), shard_mw[r],
                shard_wb[r] * 32, 1, dev0};
            PenaltyShard penalties(h_counts, tb, shard_v);
            for (auto& row : cfgs) row.flags |= SamplingRowDesc::kFlagWantLogprobs;
            cfgs[2].logprob_top_k = 4;

            if (r == 0) { cfgs_sample = cfgs; }
            DeviceBuffer d_cfgs(dev0, B * sizeof(SamplingRowDesc));
            h2d_sync(d_cfgs.data(), cfgs.data(), B * sizeof(SamplingRowDesc));

            const std::size_t es = use_bf16 ? 2U : 4U;
            DeviceBuffer d_shard(dev0, static_cast<std::size_t>(shard_v) * B * es);
            for (int b = 0; b < B; ++b) {
                const void* src = use_bf16
                                      ? static_cast<const void*>(h_logits_bf16.data() + b * V + tb)
                                      : static_cast<const void*>(h_logits_f32.data() + b * V + tb);
                h2d_sync(d_shard.data() + static_cast<std::size_t>(b) * shard_v * es, src,
                         static_cast<std::size_t>(shard_v) * es);
            }
            Tensor t_logits(d_shard.span(), use_bf16 ? DType::BF16 : DType::FP32, {shard_v, 1, B});
            for (auto* target : {&d_gathered, &d_gathered_ref}) {
                const auto bytes = sizeof(ShardSummary) * B;
                Tensor t_out(target->span().subspan(r * bytes, bytes), DType::I64, {width, 1, B});
                if (target == &d_gathered_ref) {
                    for (auto& row : cfgs) row.flags &= ~SamplingRowDesc::kFlagWantLogprobs;
                    d_cfgs.copy_from_host(cfgs.data(), d_cfgs.size());
                }
                vocab_reduce_shards(
                    t_logits, tb, V, reinterpret_cast<const SamplingRowDesc*>(d_cfgs.data()), {},
                    {}, {}, {}, SamplePurpose::Decode, penalties.view, masks, t_out, ws, exec);
                ctx.synchronize();
            }
        }

        DeviceBuffer d_cfgs0(dev0, B * sizeof(SamplingRowDesc));
        h2d_sync(d_cfgs0.data(), cfgs_sample.data(), B * sizeof(SamplingRowDesc));
        std::vector<std::int32_t> h_pos{10, 20, 30};
        DeviceBuffer d_pos(dev0, B * 4);
        h2d_sync(d_pos.data(), h_pos.data(), B * 4);

        DeviceBuffer d_tok(dev0, B * 4), d_tok_ref(dev0, B * 4);
        DeviceBuffer d_slp(dev0, B * 4), d_tids(dev0, k_lp * B * 4), d_tlps(dev0, k_lp * B * 4);
        Tensor t_all = wrap_dev(d_gathered.data(), (static_cast<std::size_t>(width) * (1) * (B) * (R)) * dtype_size(DType::I64), DType::I64, {width, 1, B, R}, dev0);
        Tensor t_all_ref(d_gathered_ref.span(), DType::I64, {width, 1, B, R});
        Tensor t_pos     = wrap_dev(d_pos.data(), (static_cast<std::size_t>(B) * (1) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {B, 1, 1, 1}, dev0);
        Tensor t_tok     = wrap_dev(d_tok.data(), (static_cast<std::size_t>(B) * (1) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {B, 1, 1, 1}, dev0);
        Tensor t_tok_ref = wrap_dev(d_tok_ref.data(), (static_cast<std::size_t>(B) * (1) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {B, 1, 1, 1}, dev0);
        LogprobOutputs lp_out{
            wrap_dev(d_slp.data(), (static_cast<std::size_t>(B) * (1) * (1) * (1)) * dtype_size(DType::FP32), DType::FP32, {B, 1, 1, 1}, dev0),
            wrap_dev(d_tids.data(), (static_cast<std::size_t>(k_lp) * (B) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {k_lp, B, 1, 1}, dev0),
            wrap_dev(d_tlps.data(), (static_cast<std::size_t>(k_lp) * (B) * (1) * (1)) * dtype_size(DType::FP32), DType::FP32, {k_lp, B, 1, 1}, dev0),
        };
        const auto* rows = reinterpret_cast<const SamplingRowDesc*>(d_cfgs0.data());
        sample_from_summaries(t_all, rows, t_pos, {}, SamplePurpose::Decode, t_tok, {}, lp_out, {},
                              {}, exec);
        auto ref_rows = cfgs_sample;
        for (auto& row : ref_rows) row.flags &= ~SamplingRowDesc::kFlagWantLogprobs;
        DeviceBuffer d_ref(dev0, B * sizeof(SamplingRowDesc));
        d_ref.copy_from_host(ref_rows.data(), d_ref.size());
        sample_from_summaries(t_all_ref, reinterpret_cast<const SamplingRowDesc*>(d_ref.data()),
                              t_pos, {}, SamplePurpose::Decode, t_tok_ref, {}, {}, {}, {}, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::int32_t> h_tok(B), h_tok_ref(B), h_tids(k_lp * B);
        std::vector<float> h_slp(B), h_tlps(k_lp * B);
        CUDA_CHECK(cudaMemcpy(h_tok.data(), d_tok.data(), B * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tok_ref.data(), d_tok_ref.data(), B * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_slp.data(), d_slp.data(), B * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tids.data(), d_tids.data(), k_lp * B * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tlps.data(), d_tlps.data(), k_lp * B * 4, cudaMemcpyDeviceToHost));

        // Sampling invariance: the same clipped law and RNG apply with or without logprobs.
        CHECK(h_tok == h_tok_ref);

        // Verify against CPU FP64 exact log-softmax at tau = 1.0
        for (int b = 0; b < B; ++b) {
            std::vector<std::pair<double, int>> allowed;
            allowed.reserve(V);
            double max_s = -std::numeric_limits<double>::infinity();
            for (int v = 0; v < V; ++v) {
                if (b == 2 && ((h_mask[v >> 5] >> (v & 31)) & 1U) == 0U) { continue; }
                double sc = use_bf16 ? static_cast<double>(bf16_bits_to_float(h_logits_bf16[b * V + v]))
                                     : static_cast<double>(h_logits_f32[b * V + v]);
                if (b == 2 && h_counts[v] > 0) {
                    sc -= 1.2 + 0.5 * static_cast<double>(h_counts[v]);
                }
                max_s = std::max(max_s, sc);
                allowed.emplace_back(sc, v);
            }
            double sum_exp = 0.0;
            for (const auto& [sc, v] : allowed) { sum_exp += std::exp(sc - max_s); }
            const double log_z = max_s + std::log(sum_exp);
            std::sort(allowed.begin(), allowed.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });

            // Check sampled_logprob
            double expected_slp = 0.0;
            for (const auto& [sc, v] : allowed) {
                if (v == h_tok[b]) {
                    expected_slp = sc - log_z;
                    break;
                }
            }
            CHECK(std::abs(static_cast<double>(h_slp[b]) - expected_slp) < 1e-4);

            // Check top_logprobs (row 2 asked for 4 -> slot 4 must be -1 / -inf)
            const int req_k = cfgs_sample[b].logprob_top_k;
            for (int k = 0; k < k_lp; ++k) {
                if (k < req_k) {
                    CHECK(h_tids[b * k_lp + k] == allowed[k].second);
                    CHECK(std::abs(static_cast<double>(h_tlps[b * k_lp + k]) -
                                   (allowed[k].first - log_z)) < 1e-4);
                } else {
                    CHECK(h_tids[b * k_lp + k] == -1);
                    CHECK(std::isinf(h_tlps[b * k_lp + k]));
                }
            }
        }
    }

    // 2. Speculative verification with LogprobOutputs (W=4, B=2, R=2)
    {
        constexpr int W = 4;
        constexpr int D = W - 1;
        constexpr int Bs = 2;
        constexpr int k_s = 3;
        std::vector<float> l_spec(static_cast<std::size_t>(V) * W * Bs, -2.0F);
        for (int b = 0; b < Bs; ++b) {
            for (int c = 0; c < W; ++c) {
                const std::size_t off = (static_cast<std::size_t>(b) * W + c) * V;
                l_spec[off + 100 + c]  = 8.0F;
                l_spec[off + 4000 + c] = 7.0F;
                l_spec[off + 200 + c]  = 6.0F;
            }
        }
        // Row 0: greedy, draft 0 matches (100), draft 1 mismatches (999 != 101) -> accept 1 + correction = 2
        // Row 1: greedy, all 3 drafts match (100,101,102) -> accept 3 + bonus = 4
        std::vector<std::int32_t> h_drafts{100, 999, 102, 100, 101, 102};
        std::vector<std::int32_t> h_ext{D, D};
        std::vector<std::int32_t> h_pos{5, 9};
        std::vector<SamplingRowDesc> cfgs(Bs);
        for (int b = 0; b < Bs; ++b) {
            cfgs[b].temperature   = 0.0F;
            cfgs[b].logprob_top_k = k_s;
            cfgs[b].flags         = SamplingRowDesc::kFlagWantLogprobs;
        }
        DeviceBuffer d_cfgs(dev0, Bs * sizeof(SamplingRowDesc));
        h2d_sync(d_cfgs.data(), cfgs.data(), Bs * sizeof(SamplingRowDesc));
        DeviceBuffer d_keys(dev0, static_cast<std::size_t>(width) * W * Bs * R * 8);
        const auto ws_s = vocab_reduce_shards_workspace_bytes(shard_v, W * Bs);
        DeviceBuffer d_dr(dev0, D * Bs * 4);
        d_dr.copy_from_host(h_drafts.data(), d_dr.size());
        DeviceBuffer d_wss(dev0, std::max<std::size_t>(ws_s, 4096));
        WorkspaceArena wss(d_wss.span());
        for (int r = 0; r < R; ++r) {
            const int tb = r * shard_v;
            DeviceBuffer d_sh(dev0, static_cast<std::size_t>(shard_v) * W * Bs * 4);
            for (int col = 0; col < W * Bs; ++col) {
                h2d_sync(d_sh.data() + static_cast<std::size_t>(col) * shard_v * 4,
                         l_spec.data() + static_cast<std::size_t>(col) * V + tb, shard_v * 4);
            }
            Tensor t_l = wrap_dev(d_sh.data(), (static_cast<std::size_t>(shard_v) * (W) * (Bs) * (1)) * dtype_size(DType::FP32), DType::FP32, {shard_v, W, Bs, 1}, dev0);
            Tensor t_o = wrap_dev(d_keys.data() + static_cast<std::size_t>(r) * width * W * Bs * 8, (static_cast<std::size_t>(width) * (W) * (Bs) * (1)) * dtype_size(DType::I64), DType::I64, {width, W, Bs, 1}, dev0);
            vocab_reduce_shards(t_l, tb, V, reinterpret_cast<const SamplingRowDesc*>(d_cfgs.data()),
                                {}, Tensor(d_dr.span(), DType::I32, {D, Bs}), {}, {},
                                SamplePurpose::SpeculativeBonus, {}, {}, t_o, wss, exec);
            ctx.synchronize();
        }
        DeviceBuffer d_ex(dev0, Bs * 4), d_p(dev0, Bs * 4);
        DeviceBuffer d_lt(dev0, W * Bs * 4), d_lc(dev0, Bs * 4);
        DeviceBuffer d_slp(dev0, W * Bs * 4), d_ti(dev0, k_s * W * Bs * 4),
            d_tl(dev0, k_s * W * Bs * 4);
        h2d_sync(d_ex.data(), h_ext.data(), Bs * 4);
        h2d_sync(d_p.data(), h_pos.data(), Bs * 4);
        Tensor t_keys = wrap_dev(d_keys.data(), (static_cast<std::size_t>(width) * (W) * (Bs) * (R)) * dtype_size(DType::I64), DType::I64, {width, W, Bs, R}, dev0);
        Tensor t_dr   = wrap_dev(d_dr.data(), (static_cast<std::size_t>(D) * (Bs) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {D, Bs, 1, 1}, dev0);
        Tensor t_ex   = wrap_dev(d_ex.data(), (static_cast<std::size_t>(Bs) * (1) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {Bs, 1, 1, 1}, dev0);
        Tensor t_p    = wrap_dev(d_p.data(), (static_cast<std::size_t>(Bs) * (1) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {Bs, 1, 1, 1}, dev0);
        Tensor t_lt   = wrap_dev(d_lt.data(), (static_cast<std::size_t>(W) * (Bs) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {W, Bs, 1, 1}, dev0);
        Tensor t_lc   = wrap_dev(d_lc.data(), (static_cast<std::size_t>(Bs) * (1) * (1) * (1)) * dtype_size(DType::I32), DType::I32, {Bs, 1, 1, 1}, dev0);
        LogprobOutputs lp{
            wrap_dev(d_slp.data(), (static_cast<std::size_t>(W) * (Bs) * (1) * (1)) * dtype_size(DType::FP32), DType::FP32, {W, Bs, 1, 1}, dev0),
            wrap_dev(d_ti.data(), (static_cast<std::size_t>(k_s) * (W) * (Bs) * (1)) * dtype_size(DType::I32), DType::I32, {k_s, W, Bs, 1}, dev0),
            wrap_dev(d_tl.data(), (static_cast<std::size_t>(k_s) * (W) * (Bs) * (1)) * dtype_size(DType::FP32), DType::FP32, {k_s, W, Bs, 1}, dev0),
        };
        verify_accept_from_summaries(t_keys,
                                     reinterpret_cast<const SamplingRowDesc*>(d_cfgs.data()), t_dr,
                                     {}, {}, t_ex, t_p, {}, t_lt, t_lc, lp, {}, {}, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::int32_t> h_lc(Bs), h_lt(W * Bs), h_ti(k_s * W * Bs);
        std::vector<float> h_slp(W * Bs), h_tl(k_s * W * Bs);
        CUDA_CHECK(cudaMemcpy(h_lc.data(), d_lc.data(), Bs * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_lt.data(), d_lt.data(), W * Bs * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_slp.data(), d_slp.data(), W * Bs * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ti.data(), d_ti.data(), k_s * W * Bs * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tl.data(), d_tl.data(), k_s * W * Bs * 4, cudaMemcpyDeviceToHost));

        CHECK(h_lc == std::vector<std::int32_t>{2, 4});
        const double ref_lz =
            8.0 + std::log(1.0 + std::exp(-1.0) + std::exp(-2.0) + (V - 3) * std::exp(-10.0));
        // Row 0: cols 0,1 valid; cols 2,3 cleared
        for (int c = 0; c < 2; ++c) {
            CHECK(h_lt[c] == 100 + c);
            CHECK(std::abs(h_slp[c] - (8.0 - ref_lz)) < 1e-4);
            CHECK(h_ti[c * k_s + 0] == 100 + c);
            CHECK(h_ti[c * k_s + 1] == 4000 + c);
            CHECK(h_ti[c * k_s + 2] == 200 + c);
        }
        CHECK(std::isinf(h_slp[2]));
        CHECK(h_ti[2 * k_s + 0] == -1);
        // Row 1: all 4 cols valid
        for (int c = 0; c < 4; ++c) {
            CHECK(h_lt[W + c] == 100 + c);
            CHECK(std::abs(h_slp[W + c] - (8.0 - ref_lz)) < 1e-4);
        }
    }
}

TEST_CASE("indexing: concat_outer_to_inner and extract_inner_slice (BF16 & FP32)") {
    DeviceContext ctx(0);
    auto exec      = ctx.compute_view();
    const int dev0 = ctx.device_id();

    // concat_outer_to_inner: [Chunk=13, T=7, R=4] -> [Chunk*R=52, T=7]
    {
        constexpr int C = 13, T = 7, R = 4;
        std::vector<std::uint16_t> h_src(C * T * R), h_dst(C * R * T, 0);
        for (int r = 0; r < R; ++r)
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < C; ++d)
                    h_src[(r * T + t) * C + d] = static_cast<std::uint16_t>((r << 10) | (t << 5) | d);
        DeviceBuffer d_src(dev0, h_src.size() * 2), d_dst(dev0, h_dst.size() * 2);
        h2d_sync(d_src.data(), h_src.data(), h_src.size() * 2);
        Tensor ts = wrap_dev(d_src.data(), (static_cast<std::size_t>(C) * (T) * (R) * (1)) * dtype_size(DType::BF16), DType::BF16, {C, T, R, 1}, dev0);
        Tensor td = wrap_dev(d_dst.data(), (static_cast<std::size_t>(C * R) * (T) * (1) * (1)) * dtype_size(DType::BF16), DType::BF16, {C * R, T, 1, 1}, dev0);
        concat_outer_to_inner(ts, td, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst.data(), h_dst.size() * 2, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < R; ++r)
                for (int d = 0; d < C; ++d)
                    CHECK(h_dst[t * (C * R) + r * C + d] == h_src[(r * T + t) * C + d]);
    }

    // extract_inner_slice: [Full=48, T=5, C=3] offset=16 -> [Chunk=16, T=5, C=3]
    {
        constexpr int Full = 48, Chunk = 16, Off = 16, T = 5, C = 3;
        std::vector<float> h_src(Full * T * C), h_dst(Chunk * T * C, 0.0F);
        for (std::size_t i = 0; i < h_src.size(); ++i) { h_src[i] = static_cast<float>(i) * 0.25F; }
        DeviceBuffer d_src(dev0, h_src.size() * 4), d_dst(dev0, h_dst.size() * 4);
        h2d_sync(d_src.data(), h_src.data(), h_src.size() * 4);
        Tensor ts = wrap_dev(d_src.data(), (static_cast<std::size_t>(Full) * (T) * (C) * (1)) * dtype_size(DType::FP32), DType::FP32, {Full, T, C, 1}, dev0);
        Tensor td = wrap_dev(d_dst.data(), (static_cast<std::size_t>(Chunk) * (T) * (C) * (1)) * dtype_size(DType::FP32), DType::FP32, {Chunk, T, C, 1}, dev0);
        extract_inner_slice(ts, Off, td, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst.data(), h_dst.size() * 4, cudaMemcpyDeviceToHost));
        for (int c = 0; c < C; ++c)
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < Chunk; ++d)
                    CHECK(h_dst[(c * T + t) * Chunk + d] == h_src[(c * T + t) * Full + Off + d]);
    }
}

TEST_CASE("all-zero grammar mask degrades safely without device trap") {
    using namespace ninfer;
    using namespace ninfer::ops;

    DeviceContext ctx(0);
    const auto exec  = ctx.compute_view();
    const int dev0   = ctx.device_id();

    constexpr int V  = 256;
    constexpr int B  = 1;
    constexpr int W  = 2;
    constexpr int MW = (V + 31) / 32;

    std::vector<std::uint16_t> h_logits(V * W * B, 0x3C00U); // valid BF16 logits
    std::vector<std::uint32_t> h_zero_mask(MW * W, 0U);      // all tokens masked out
    std::vector<int> h_pos{0};
    std::vector<int> h_live{1};
    std::vector<int> h_ext{1};
    std::vector<int> h_drafts{5};

    DeviceBuffer d_logits(dev0, h_logits.size() * 2);
    DeviceBuffer d_mask(dev0, h_zero_mask.size() * 4);
    DeviceBuffer d_pos(dev0, 4);
    DeviceBuffer d_live(dev0, 4);
    DeviceBuffer d_ext(dev0, 4);
    DeviceBuffer d_drafts(dev0, 4);
    DeviceBuffer d_cfg(dev0, sizeof(SamplingRowDesc));
    DeviceBuffer d_out(dev0, 4);
    DeviceBuffer d_lic(dev0, W * 4);
    DeviceBuffer d_cnt(dev0, 4);
    DeviceBuffer d_cands(dev0, sizeof(ShardSummary) * W * B);
    DeviceBuffer d_ws(dev0, std::size_t{4} << 20);
    WorkspaceArena ws(d_ws.span());

    h2d_sync(d_logits.data(), h_logits.data(), h_logits.size() * 2);
    h2d_sync(d_mask.data(), h_zero_mask.data(), h_zero_mask.size() * 4);
    h2d_sync(d_pos.data(), h_pos.data(), 4);
    h2d_sync(d_live.data(), h_live.data(), 4);
    h2d_sync(d_ext.data(), h_ext.data(), 4);
    h2d_sync(d_drafts.data(), h_drafts.data(), 4);

    SamplingRowDesc sc{};
    sc.temperature      = 0.7F;
    sc.top_p            = 0.9F;
    sc.flags            = SamplingRowDesc::kFlagHasMask;
    sc.mask_slot        = 0;
    const ShardedGrammarMaskTable masks{reinterpret_cast<const unsigned*>(d_mask.data()), MW, 0, W,
                                        dev0};
    DeviceBuffer flags(dev0, W * B);
    h2d_sync(d_cfg.data(), &sc, sizeof(sc));

    Tensor t_logits_1 = wrap_dev(d_logits.data(), V * 2, DType::BF16, {V, 1, B, 1}, dev0);
    Tensor t_cands_1 = wrap_dev(d_cands.data(), static_cast<std::size_t>(kShardSummaryI64Words) * 8,
                                DType::I64, {kShardSummaryI64Words, 1, B, 1}, dev0);
    Tensor t_pos      = wrap_dev(d_pos.data(), 4, DType::I32, {B, 1, 1, 1}, dev0);
    Tensor t_live     = wrap_dev(d_live.data(), 4, DType::I32, {B, 1, 1, 1}, dev0);
    Tensor t_out      = wrap_dev(d_out.data(), 4, DType::I32, {B, 1, 1, 1}, dev0);
    const auto* cfg_p = reinterpret_cast<const SamplingRowDesc*>(d_cfg.data());

    Tensor tail(flags.span(), DType::U8, {B});
    vocab_reduce_shards(t_logits_1, 0, V, cfg_p, {}, {}, t_pos, {}, SamplePurpose::Decode, {},
                        masks, t_cands_1, ws, exec);
    sample_from_summaries(t_cands_1, cfg_p, t_pos, {}, SamplePurpose::Decode, t_out, {}, {}, t_live,
                          tail, exec);
    local_exact_tail_sample(t_logits_1, 0, V, cfg_p, t_pos, {}, SamplePurpose::Decode, {}, masks,
                            t_cands_1, tail, t_out, {}, exec);
    int got_tok = 999;
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CUDA_CHECK(cudaMemcpy(&got_tok, d_out.data(), 4, cudaMemcpyDeviceToHost));
    CHECK(got_tok == -1);

    // Speculative accept with all-zero mask also exits cleanly (counts == 0, licensed[0] == -1).
    Tensor t_logits_w = wrap_dev(d_logits.data(), V * W * 2, DType::BF16, {V, W, B, 1}, dev0);
    Tensor t_cands_w =
        wrap_dev(d_cands.data(), static_cast<std::size_t>(kShardSummaryI64Words) * W * 8,
                 DType::I64, {kShardSummaryI64Words, W, B, 1}, dev0);
    Tensor t_drafts   = wrap_dev(d_drafts.data(), 4, DType::I32, {1, B, 1, 1}, dev0);
    Tensor t_ext      = wrap_dev(d_ext.data(), 4, DType::I32, {B, 1, 1, 1}, dev0);
    Tensor t_lic      = wrap_dev(d_lic.data(), W * 4, DType::I32, {W, B, 1, 1}, dev0);
    Tensor t_cnt      = wrap_dev(d_cnt.data(), 4, DType::I32, {B, 1, 1, 1}, dev0);

    Tensor verify_tail(flags.span(), DType::U8, {W, B});
    vocab_reduce_shards(t_logits_w, 0, V, cfg_p, {}, t_drafts, t_pos, {},
                        SamplePurpose::SpeculativeBonus, {}, masks, t_cands_w, ws, exec);
    verify_accept_from_summaries(t_cands_w, cfg_p, t_drafts, {}, {}, t_ext, t_pos, {}, t_lic, t_cnt,
                                 {}, t_live, verify_tail, exec);
    local_exact_tail_verify(t_logits_w, 0, V, cfg_p, t_drafts, {}, {}, t_ext, t_pos, {}, {}, masks,
                            t_cands_w, verify_tail, t_lic, t_cnt, {}, exec);
    int got_cnt = 999, got_lic[W]{999, 999};
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CUDA_CHECK(cudaMemcpy(&got_cnt, d_cnt.data(), 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_lic, d_lic.data(), W * 4, cudaMemcpyDeviceToHost));
    CHECK(got_cnt == 0);
    CHECK(got_lic[0] == -1);
}
