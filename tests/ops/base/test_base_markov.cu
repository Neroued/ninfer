#include "../common/test_support.h"
#include "common/testing/base/reference.h"
#include "common/testing/linear/weight_factory.h"
#include "common/testing/parallel_for.h"
#include "cuda_bridge.h"
#include "decode_graph.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <span>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

template <class T>
DeviceBuffer upload(const std::vector<T>& values) {
    DeviceBuffer data(0, values.size() * sizeof(T));
    data.copy_from_host(values.data(), data.size());
    return data;
}

template <class T>
std::vector<T> download(const DeviceBuffer& data) {
    std::vector<T> values(data.size() / sizeof(T));
    data.copy_to_host(values.data(), data.size());
    return values;
}

template <class F>
void replay(const ExecutionView& exec, F launch, DeviceBuffer& output) {
    const auto stream = cuda_stream_of(exec);
    DecodeGraphDefinition def;
    def.capture(stream, launch);
    DecodeGraphExecutable graph;
    graph.instantiate(def);
    graph.launch(stream);
    CUDA_CHECK(cudaMemsetAsync(output.data(), 0xff, output.size(), stream));
    graph.launch(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void check_markov(const DeviceContext& dev, int v, int begin, int rank, int batch, int cap,
                  CandidateFormat fmt, bool fp32, bool overlay, std::size_t boosted = 8) {
    INFO("V=" << v << " begin=" << begin << " rank=" << rank << " B=" << batch << " K=" << cap
              << " fmt=" << int(fmt) << " fp32=" << fp32 << " overlay=" << overlay);
    const int domain = begin + v - (overlay ? 3 : 0), step = overlay ? 2 : 0,
              width  = cap + (fmt != CandidateFormat::Keys);
    const int stride = (v + 31) / 32;
    auto head        = make_test_weight(dev, QType::BF16, v, rank, 401);
    auto weights =
        std::span(reinterpret_cast<std::uint16_t*>(head.host_bytes.data()), std::size_t(v) * rank);
    auto emb  = make_host_bf16(rank * batch, 402);
    auto base = make_host_bf16(v * batch, 403);
    std::vector<double> logits(base.size());
    std::vector<float> fbase(base.size());
    // Dyadic data deliberately creates tied scores with an unambiguous ID order.
    for (auto& x : weights)
        x = float_to_bf16_bits_rn(std::round(bf16_bits_to_float(x) * 128) / 128);
    head.dev_buf.copy_from_host(weights.data(), weights.size_bytes());
    for (auto& x : emb) x = float_to_bf16_bits_rn(std::round(bf16_bits_to_float(x) * 32) / 32);
    for (std::size_t i = 0; i < base.size(); ++i) {
        // Concentrate winners in one list, including ranks beyond its leading entries.
        if (overlay && i % v < boosted) base[i] = float_to_bf16_bits_rn(2.F);
        fbase[i]  = bf16_bits_to_float(base[i]) + (fp32 ? 0.0001220703125F : 0.F);
        logits[i] = fbase[i];
    }
    std::vector<double> raw(logits.size());
    parallel_for_range(batch, raw.size() * rank, [&](std::size_t lo, std::size_t hi) {
        std::vector<double> result;
        reference_markov_logits_f64(std::span(logits).subspan(lo * v),
                                           std::span(emb).subspan(lo * rank), weights, v, rank,
                                           static_cast<int>(hi - lo), result);
        std::copy(result.begin(), result.end(), raw.begin() + lo * v);
    });
    std::vector<int> drafts(3 * batch), live(batch, 1);
    if (batch > 2) live[batch - 1] = 0;
    std::vector<unsigned> mask(stride * (step + 1), 0);
    std::fill(mask.begin() + stride * step, mask.end(), 0xbfbfbfbfU);
    auto dm = upload(mask);
    const ShardedGrammarMaskTable masks{reinterpret_cast<const unsigned*>(dm.data()), stride, begin,
                                        step + 1, 0};
    std::vector<SamplingRowDesc> cfg(batch);
    for (int b = 0; b < batch; ++b) {
        auto& c         = cfg[b];
        c.temperature   = cap == 1 || b % 5 == 3 ? 0.F : 0.75F;
        c.top_k         = b % 3 == 1 ? 4 : 20;
        c.logprob_top_k = 7;
        if (overlay) {
            c.repetition_penalty   = 2.F;
            c.frequency_penalty    = 0.125F;
            c.presence_penalty     = 0.25F;
            c.flags = SamplingRowDesc::kFlagHasOutputPen | SamplingRowDesc::kFlagHasFreqPen |
                      SamplingRowDesc::kFlagHasRepPen | SamplingRowDesc::kFlagHasMask;
            c.mask_slot            = 0;
            c.num_banned_tokens    = 1;
            c.banned_tokens[0]     = begin + 3;
            c.min_tokens_remaining = 3;
            drafts[3 * b] = drafts[3 * b + 1] = begin + 1;
            drafts[3 * b + 2]                 = begin + 4;
        }
    }
    auto db = fp32 ? upload(fbase) : upload(base), de = upload(emb), dd = upload(drafts),
         dl = upload(live), configs = upload(cfg);
    const auto size  = markov_logits_candidates_workspace_capacity_bytes(v, batch, cap, fmt);
    REQUIRE(size <= markov_logits_candidates_workspace_capacity_bytes(v, 64, cap, fmt));
    DeviceBuffer scratch(0, std::max<std::size_t>(256, size)), out(0, 8 * width * batch);
    Tensor base_t(db.span(), fp32 ? DType::FP32 : DType::BF16, {v, batch}),
        emb_t(de.span(), DType::BF16, {rank, batch});
    Tensor output(out.span(), DType::I64, {width, 1, batch});
    WorkspaceArena ws(scratch.span());
    auto exec = dev.compute_view();
    replay(
        exec,
        [&] {
            markov_logits_candidates(
                base_t, emb_t, head.weight, begin, domain,
                reinterpret_cast<const SamplingRowDesc*>(configs.data()), masks,
                overlay ? Tensor(dd.span(), DType::I32, {3, batch}) : Tensor{}, step,
                Tensor(dl.span(), DType::I32, {batch}), fmt, output, ws, exec);
        },
        out);
    const auto keys = download<std::uint64_t>(out);
    for (int b = 0; b < batch; ++b) {
        CAPTURE(b);
        auto* rec = keys.data() + b * width;
        if (!live[b]) {
            CHECK(std::all_of(rec, rec + width, [](auto x) { return x == 0; }));
            continue;
        }
        std::vector<std::pair<double, int>> allowed;
        for (int i = 0; i < domain - begin; ++i) {
            double score = raw[b * v + i];
            const int id = i + begin;
            if (overlay) {
                if (i == 3 || i % 8 == 6) continue;
                const int count = i == 1 ? 2 : 0;
                if (count) score = (score > 0 ? score / 2 : score * 2) - 0.25 - count * 0.125;
            }
            allowed.emplace_back(score, -id);
        }
        const int n = std::min(cap, std::max(cfg[b].temperature > 0 ? cfg[b].top_k : 1,
                                             fmt == CandidateFormat::KeysWithLogprobLse ? 7 : 1));
        std::partial_sort(allowed.begin(), allowed.begin() + n, allowed.end(), std::greater<>());
        for (int i = 0; i < n; ++i) {
            CHECK(unpack_candidate_id(rec[i]) == -allowed[i].second);
            CHECK(std::abs(unpack_candidate_score(rec[i]) - allowed[i].first) < 2e-5);
        }
        CHECK(std::all_of(rec + n, rec + cap, [](auto x) { return x == 0; }));
        if (width > cap) {
            const double tau =
                fmt == CandidateFormat::KeysWithLse && cfg[b].temperature > 0 ? 0.75 : 1.0;
            double sum = 0;
            for (auto [x, id] : allowed) sum += std::exp((x - allowed.front().first) / tau);
            CHECK((rec[cap] >> 32) == 0);
            CHECK(std::abs(std::bit_cast<float>(static_cast<unsigned>(rec[cap])) - std::log(sum)) <
                  2e-5);
        }
    }
}

// Use the actual FP32 reducer so every trial has its own draft score and
// independent full-vocabulary bonus draw. The expected marginal stays analytic.
void verify_marginal(const ExecutionView& exec, std::span<const double> p,
                     const SamplingRowDesc* rows, const Tensor& drafts, const Tensor& ids,
                     const Tensor& probs, const Tensor& extents, const Tensor& positions,
                     const Tensor& nonces, Tensor& out, Tensor& counts) {
    const int n = drafts.ne[1], v = static_cast<int>(p.size());
    std::vector<float> logits(2 * n * v);
    for (int col = 0; col < 2 * n; ++col) {
        for (int i = 0; i < v; ++i) logits[col * v + i] = std::log(p[i]);
    }
    auto x = upload(logits);
    DeviceBuffer data(0, 2 * n * sizeof(ShardSummary)), flags(0, 2 * n);
    DeviceBuffer scratch(0,
                         std::max<std::size_t>(256, vocab_reduce_shards_workspace_bytes(v, 2 * n)));
    WorkspaceArena ws(scratch.span());
    Tensor input(x.span(), DType::FP32, {v, 2, n});
    Tensor target(data.span(), DType::I64, {kShardSummaryI64Words, 2, n});
    Tensor tail(flags.span(), DType::U8, {2, n});
    vocab_reduce_shards(input, 0, v, rows, {}, drafts, positions, nonces,
                        SamplePurpose::SpeculativeBonus, {}, {}, target, ws, exec);
    verify_accept_from_summaries(target, rows, drafts, ids, probs, extents, positions, nonces, out,
                                 counts, {}, {}, tail, exec);
    local_exact_tail_verify(input, 0, v, rows, drafts, ids, probs, extents, positions, nonces, {},
                            {}, target, tail, out, counts, {}, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
}

} // namespace

TEST_CASE("DSpark Markov Top-K, shard LSE, draft overlays and graph replay") {
    DeviceContext dev(0);
    using enum CandidateFormat;
    for (auto fmt : {Keys, KeysWithLse, KeysWithLogprobLse}) {
        for (int cap : {1, 20}) { check_markov(dev, 512, 64640, 256, 4, cap, fmt, cap == 1, true); }
    }
    check_markov(dev, 127, 0, 13, 3, 20, KeysWithLse, true, true);
    check_markov(dev, 513, 0, 256, 2, 20, KeysWithLse, true, true);
    check_markov(dev, 2049, 0, 256, 9, 20, KeysWithLse, false, true, 32);
    check_markov(dev, 513, 0, 256, 19, 20, KeysWithLogprobLse, false, true);
    check_markov(dev, 131329, 0, 256, 1, 20, KeysWithLse, false, false);
    check_markov(dev, 512, 0, 256, 1, 1, Keys, false, false);
    for (int v : {64640, 129280}) {
        const int begin = v == 64640 ? 64640 : 0;
        check_markov(dev, v, begin, 256, 1, 20, KeysWithLse, false, false);
        check_markov(dev, v, begin, 256, 4, 1, KeysWithLse, true, true);
        check_markov(dev, v, begin, 256, 8, 20, KeysWithLogprobLse, false, true);
        check_markov(dev, v, begin, 256, 16, 20, Keys, true, true);
        check_markov(dev, v, begin, 256, 32, 20, KeysWithLse, false, true);
    }
}

TEST_CASE("DSpark pre-norm confidence matches FP64 for flat and grouped columns") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    for (auto [h, r] : {std::pair{5120, 256}, std::pair{79, 7}}) {
        for (int k : {1, 5})
            for (int b : {1, 8, 32, 64})
                for (bool fp32 : {false, true}) {
                    INFO("H=" << h << " rank=" << r << " K=" << k << " B=" << b
                              << " fp32=" << fp32);
                    int n       = k * b;
                    auto hidden = make_host_bf16(n * h, 101), embed = make_host_bf16(n * r, 102),
                         w = make_host_bf16(h + r, 103);
                    auto f = make_host_f32(h + r, 104);
                    std::vector<double> ref, proj(h + r);
                    for (int i = 0; i < h + r; ++i)
                        proj[i] = fp32 ? f[i] : bf16_bits_to_float(w[i]);
                    reference_markov_confidence_head_f64(hidden, embed, proj, h, r, n, ref);
                    auto x = upload(hidden), e = upload(embed), p = fp32 ? upload(f) : upload(w);
                    DeviceBuffer o(0, n * 4);
                    Tensor ht(x.span(), DType::BF16, {h, k, b}),
                        et(e.span(), DType::BF16, {r, k, b}),
                        pt(p.span(), fp32 ? DType::FP32 : DType::BF16, {h + r}),
                        out(o.span(), DType::FP32, {k, b});
                    for (bool flat : {true, false}) {
                        Tensor y = flat ? out.view({n}) : out;
                        replay(
                            exec,
                            [&] {
                                markov_confidence_head(flat ? ht.view({h, n}) : ht,
                                                       flat ? et.view({r, n}) : et, pt, y, exec);
                            },
                            o);
                        auto err = compare_f32_vs_f64(download<float>(o), ref);
                        CHECK(err.max_abs < 2e-5);
                        CHECK(err.rel_l2 < 3e-6);
                    }
                }
    }
}

TEST_CASE("DSpark exact verify uses filtered P, unit-temperature logprobs and full-width nonces") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr int d = 5, w = d + 1, batch = 49, lp = 5, v = 7;
    constexpr std::array<double, v> p{.34, .25, .17, .11, .07, .04, .02};
    constexpr std::array<double, v> q{.16, .40, .08, .10, .05, .03, .18};
    constexpr float tau = .75F;
    std::array<float, v> scores;
    double z = 0;
    for (int i = 0; i < v; ++i) {
        scores[i] = tau * std::log(p[i]);
        z += std::exp(static_cast<double>(scores[i]));
    }
    for (int ranks : {1, 2, 4, 16})
        for (bool with_lp : {false, true}) {
            const int width = kShardSummaryI64Words;
            const int kq    = ranks == 16 ? 39 : 20;
            std::vector<ShardSummary> summaries(w * batch * ranks);
            std::vector<std::uint64_t> nonces(batch);
            std::vector<int> drafts(d * batch), ext(batch), live(batch, 1), pos(batch, 92),
                ids(kq * d * batch, -1);
            std::vector<float> probs(ids.size());
            std::vector<SamplingRowDesc> configs(batch);
            std::vector<ExactAcceptResult> refs(batch);
            live.back() = 0;
            for (int b = 0; b < batch; ++b) {
                auto& c            = configs[b];
                const int mode     = (b / 6) % 4;
                c.temperature      = mode == 0 ? 0 : tau;
                c.seed             = 9876;
                c.top_k            = mode == 3 ? 4 : 6;
                c.top_p            = mode == 1 ? .75F : 1.F;
                c.min_p            = mode == 2 ? .60F : 0.F;
                c.logprob_top_k    = lp;
                if (with_lp) c.flags |= SamplingRowDesc::kFlagWantLogprobs;
                nonces[b]          = ranks == 1 ? 0 : (std::uint64_t(b + 1) << 40);
                ext[b]             = b % w;
                // Known supports: greedy, nucleus (.76 of .98), relative threshold, top-4.
                const int keep   = std::array{1, 3, 2, 4}[mode];
                const double sum = std::accumulate(p.begin(), p.begin() + keep, 0.);
                std::vector<double> target(v * w), proposal(v * d);
                for (int t = 0; t < w; ++t) {
                    for (int r = 0; r < ranks; ++r) {
                        auto& rec        = summaries[(r * batch + b) * w + t];
                        rec.max_unit     = r < v ? scores[r] : -INFINITY;
                        const float temp = c.temperature > 0 ? c.temperature : 1.F;
                        rec.max_temp     = rec.max_unit / temp;
                        rec.draft_score  = -INFINITY;
                        rec.gumbel_id    = -1;
                        rec.gumbel_max   = -INFINITY;
                        for (int i = r; i < v; i += ranks) {
                            rec.keys[rec.allowed_count++] = pack_candidate_order_key(scores[i], i);
                            rec.sum_unit += std::exp(scores[i] - rec.max_unit);
                            rec.sum_temp += std::exp(scores[i] / temp - rec.max_temp);
                        }
                    }
                    for (int i = 0; i < keep; ++i) target[t * v + i] = p[i] / sum;
                    if (t == d) continue;
                    const int index = b * d + t;
                    drafts[index]   = b < 24 ? 0 : ((b + t) % 3 == 1 ? 6 : 1);
                    summaries[((drafts[index] % ranks) * batch + b) * w + t].draft_score =
                        scores[drafts[index]];
                    for (int i = 0; i < v; ++i) {
                        const int ix        = index * kq + (kq - 1 - i);
                        ids[ix]             = i;
                        probs[ix]           = q[i];
                        proposal[t * v + i] = q[i];
                    }
                }
                refs[b] = reference_accept_exact_f64(
                    target, proposal, std::span(drafts).subspan(b * d, d), v, ext[b], pos[b],
                    c.seed, nonces[b], mode == 0);
            }
            auto tk = upload(summaries), td = upload(drafts), ti = upload(ids), tq = upload(probs),
                 te = upload(ext), tb = upload(pos), tn = upload(nonces), tl = upload(live),
                 tc = upload(configs);
            DeviceBuffer o(0, 4 * w * batch), count(0, 4 * batch), sampled(0, 4 * w * batch),
                topids(0, 4 * lp * w * batch), toplp(0, 4 * lp * w * batch);
            Tensor out(o.span(), DType::I32, {w, batch}), counts(count.span(), DType::I32, {batch});
            LogprobOutputs lps{};
            if (with_lp) {
                lps = {Tensor(sampled.span(), DType::FP32, {w, batch}),
                       Tensor(topids.span(), DType::I32, {lp, w, batch}),
                       Tensor(toplp.span(), DType::FP32, {lp, w, batch})};
            }
            replay(
                exec,
                [&] {
                    verify_accept_from_summaries(
                        Tensor(tk.span(), DType::I64, {width, w, batch, ranks}),
                        reinterpret_cast<const SamplingRowDesc*>(tc.data()),
                        Tensor(td.span(), DType::I32, {d, batch}),
                        Tensor(ti.span(), DType::I32, {kq, d, batch}),
                        Tensor(tq.span(), DType::FP32, {kq, d, batch}),
                        Tensor(te.span(), DType::I32, {batch}),
                        Tensor(tb.span(), DType::I32, {batch}),
                        ranks == 1 ? Tensor{} : Tensor(tn.span(), DType::U64, {batch}), out, counts,
                        lps, Tensor(tl.span(), DType::I32, {batch}), {}, exec);
                },
                o);
            auto got = download<int>(o), lens = download<int>(count);
            auto top  = download<int>(topids);
            auto logp = download<float>(sampled), logs = download<float>(toplp);
            for (int b = 0; b < batch; ++b) {
                INFO("R=" << ranks << " logprobs=" << with_lp << " b=" << b);
                const int valid = live[b] ? refs[b].licensed_count : 0;
                REQUIRE(lens[b] == valid);
                for (int j = 0; j < w; ++j) {
                    const int col = w * b + j;
                    const int tok = j < valid ? refs[b].licensed_tokens[j] : 0;
                    CHECK(got[col] == tok);
                    if (!with_lp) continue;
                    if (j < valid)
                        CHECK(std::abs(logp[col] - (scores[tok] - std::log(z))) < 2e-6);
                    else
                        CHECK(logp[col] == -INFINITY);
                    for (int i = 0; i < lp; ++i) {
                        CHECK(top[col * lp + i] == (j < valid ? i : -1));
                        if (j < valid)
                            CHECK(std::abs(logs[col * lp + i] - (scores[i] - std::log(z))) < 2e-6);
                        else
                            CHECK(logs[col * lp + i] == -INFINITY);
                    }
                }
            }
        }
}

TEST_CASE("DSpark exact verify handles zero proposal mass and empty residual") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    std::vector<SamplingRowDesc> cfg(2);
    for (auto& c : cfg) {
        c.temperature = 1;
        c.top_k       = 1;
    }
    std::vector<ShardSummary> keys(4);
    for (auto& rec : keys) {
        rec.keys[0]       = pack_candidate_order_key(1.F, 0);
        rec.allowed_count = 1;
        rec.max_temp      = 1;
        rec.sum_temp      = 1;
        rec.draft_score   = -INFINITY;
    }
    keys[0].draft_score = 1;
    // P is concentrated at 0. Draft 0 has Q=0 in row zero, while in row one
    // draft 1 has P=Q=0 and the residual is empty.
    auto tk = upload(keys), tc = upload(cfg), ti = upload(std::vector<int>{1, 0}),
         td = upload(std::vector<int>{0, 1}), tq = upload(std::vector<float>{1, 1}),
         te = upload(std::vector<int>{1, 1}), tb = upload(std::vector<int>{0, 0});
    DeviceBuffer o(0, 16), c(0, 8);
    Tensor out(o.span(), DType::I32, {2, 2}), counts(c.span(), DType::I32, {2});
    verify_accept_from_summaries(
        Tensor(tk.span(), DType::I64, {kShardSummaryI64Words, 2, 2, 1}),
        reinterpret_cast<const SamplingRowDesc*>(tc.data()), Tensor(td.span(), DType::I32, {1, 2}),
        Tensor(ti.span(), DType::I32, {1, 1, 2}), Tensor(tq.span(), DType::FP32, {1, 1, 2}),
        Tensor(te.span(), DType::I32, {2}), Tensor(tb.span(), DType::I32, {2}), {}, out, counts, {},
        {}, {}, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CHECK(download<int>(c) == std::vector<int>{2, 1});
    CHECK(download<int>(o) == std::vector<int>(4, 0));
}

TEST_CASE("DSpark exact verify restores the target marginal over 200000 independent nonces") {
    DeviceContext dev(0);
    auto exec            = dev.compute_view();
    constexpr int trials = 200000, v = 4;
    constexpr std::array<double, v> p{.10, .20, .30, .40}, q{.40, .30, .20, .10};
    std::vector<SamplingRowDesc> cfg(trials);
    std::vector<std::uint64_t> nonces(trials);
    std::vector<int> drafts(trials), ids(v * trials);
    std::vector<float> probs(v * trials);
    for (int b = 0; b < trials; ++b) {
        cfg[b].temperature = 1;
        cfg[b].seed        = 7777;
        nonces[b]          = static_cast<std::uint64_t>(b) << 32;
        const double u =
            reference_exact_uniform_f64(999, 0, SamplePurpose::MarkovProposal, nonces[b]);
        double cdf = 0;
        for (int i = 0; i < v; ++i) {
            ids[b * v + i]                                                      = i;
            probs[b * v + i]                                                    = q[i];
            cdf += q[i];
            if (u >= cdf && i + 1 < v) ++drafts[b];
        }
    }
    auto tc = upload(cfg), td = upload(drafts), ti = upload(ids), tq = upload(probs),
         te = upload(std::vector<int>(trials, 1)), tb = upload(std::vector<int>(trials, 10)),
         tn = upload(nonces);
    DeviceBuffer o(0, 8 * trials), c(0, 4 * trials);
    Tensor out(o.span(), DType::I32, {2, trials}), counts(c.span(), DType::I32, {trials});
    verify_marginal(
        exec, p, reinterpret_cast<const SamplingRowDesc*>(tc.data()),
        Tensor(td.span(), DType::I32, {1, trials}), Tensor(ti.span(), DType::I32, {v, 1, trials}),
        Tensor(tq.span(), DType::FP32, {v, 1, trials}), Tensor(te.span(), DType::I32, {trials}),
        Tensor(tb.span(), DType::I32, {trials}), Tensor(tn.span(), DType::U64, {trials}), out,
        counts);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    const auto got = download<int>(o), lens = download<int>(c);
    std::array<int, v> hist{};
    int accepted = 0;
    for (int b = 0; b < trials; ++b) {
        if (got[2 * b] < 0 || got[2 * b] >= v || (lens[b] != 1 && lens[b] != 2))
            FAIL("invalid draw");
        hist[got[2 * b]]++;
        accepted += lens[b] == 2;
    }
    double tv = 0, chi2 = 0;
    for (int i = 0; i < v; ++i) {
        const double delta = hist[i] - trials * p[i];
        tv += std::abs(delta) / (2 * trials);
        chi2 += delta * delta / (trials * p[i]);
    }
    MESSAGE("TV=" << tv << " chi2=" << chi2 << " accepted=" << accepted);
    CHECK(tv < .006);
    CHECK(chi2 < 24.);
    CHECK(std::abs(accepted / double(trials) - .6) < .006);
}

TEST_CASE("DSpark fused markov_logits_candidates lookup with strided prev_tokens & embed_out") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    constexpr int V_full = 2048, V_local = 1024, begin = 1024, rank = 256, B = 8, D = 5, step = 2;

    auto table = make_test_weight(dev, QType::BF16, V_full, rank, 701);
    auto head  = make_test_weight(dev, QType::BF16, V_local, rank, 702);
    auto base  = make_host_bf16(V_local * B, 703);

    // Build drafts [D, B] and zero-copy strided slice drafts[step - 1, :] -> shape {B}, nb[0] = 4 * D
    std::vector<int> h_drafts(D * B, 0);
    std::vector<int> h_live(B, 1);
    h_live[B - 1] = 0; // Inactive row: poison prev_tokens with -999 to verify zero dereference!
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < D; ++s) { h_drafts[b * D + s] = (b * 37 + s * 13) % V_full; }
        if (!h_live[b]) { h_drafts[b * D + (step - 1)] = -999; }
    }

    // Gather expected embeddings on CPU for parity comparison against existing non-fused overload
    const auto* tbl_u16 = reinterpret_cast<const std::uint16_t*>(table.host_bytes.data());
    std::vector<std::uint16_t> exp_emb(rank * B, 0U);
    for (int b = 0; b < B; ++b) {
        if (!h_live[b]) { continue; }
        const int tok = h_drafts[b * D + (step - 1)];
        std::copy_n(tbl_u16 + static_cast<std::size_t>(tok) * rank, rank, exp_emb.data() + b * rank);
    }

    std::vector<SamplingRowDesc> cfgs(B);
    for (int b = 0; b < B; ++b) {
        cfgs[b].temperature = (b % 3 == 0) ? 0.0F : 0.8F;
        cfgs[b].top_k       = 20;
    }

    auto db = upload(base), dd = upload(h_drafts), dl = upload(h_live), dc = upload(cfgs),
         de = upload(exp_emb);
    Tensor base_t(db.span(), DType::BF16, {V_local, B});
    Tensor drafts_t(dd.span(), DType::I32, {D, B});
    Tensor live_t(dl.span(), DType::I32, {B});
    Tensor emb_ref_t(de.span(), DType::BF16, {rank, B});
    // Zero-copy strided 1D view of row (step - 1) across batch B
    Tensor prev_strided(
        static_cast<std::int32_t*>(drafts_t.data) + (step - 1), MemoryKind::Device, dev.device_id(),
        DType::I32, {B});
    prev_strided.nb[0] = static_cast<std::int64_t>(D) * 4;

    constexpr int cap   = 20;
    const auto fmt      = CandidateFormat::Keys;
    const auto ws_bytes = markov_logits_candidates_workspace_capacity_bytes(V_local, B, cap, fmt);
    DeviceBuffer ws_buf(0, std::max<std::size_t>(256, ws_bytes));
    DeviceBuffer out_ref_buf(0, sizeof(std::int64_t) * cap * B);
    DeviceBuffer out_fused_buf(0, sizeof(std::int64_t) * cap * B);
    DeviceBuffer emb_out_buf(0, sizeof(std::uint16_t) * rank * B);
    memset_sync(emb_out_buf.data(), 0xEE, emb_out_buf.size());

    Tensor out_ref(out_ref_buf.span(), DType::I64, {cap, 1, B});
    Tensor out_fused(out_fused_buf.span(), DType::I64, {cap, 1, B});
    Tensor emb_out(emb_out_buf.span(), DType::BF16, {rank, B});
    WorkspaceArena ws(ws_buf.span());

    markov_logits_candidates(base_t, emb_ref_t, head.weight, begin, V_full,
                             reinterpret_cast<const SamplingRowDesc*>(dc.data()), {}, drafts_t,
                             step, live_t, fmt, out_ref, ws, exec);
    replay(
        exec,
        [&] {
            markov_logits_candidates(base_t, prev_strided, table.weight, head.weight, begin, V_full,
                                     reinterpret_cast<const SamplingRowDesc*>(dc.data()), {},
                                     drafts_t, step, live_t, fmt, out_fused, &emb_out, ws, exec);
        },
        out_fused_buf);

    CHECK(download<std::uint16_t>(emb_out_buf) == exp_emb);
    CHECK(download<std::uint64_t>(out_fused_buf) == download<std::uint64_t>(out_ref_buf));

    // Additional edge coverage: Generic rank=13, parts==1 (V_local=128), B=1/16/32 (Warp+MMA),
    // FP32 base_logits, Keys/KeysWithLse/KeysWithLogprobLse, null/empty embed_out, greedy rows,
    // and positive+negative poisoned prev_tokens on inactive rows.
    struct FusedEdgeCase {
        int v_local;
        int rank;
        int batch;
        int cap;
        CandidateFormat fmt;
        bool fp32;
        bool greedy;
        bool write_eout;
        bool pass_empty_eout;
    };
    const std::vector<FusedEdgeCase> edge_cases = {
        {128, 256, 1, 1, CandidateFormat::Keys, false, true, true, false},
        {512, 13, 4, 20, CandidateFormat::KeysWithLse, true, false, true, false},
        {512, 256, 16, 20, CandidateFormat::KeysWithLogprobLse, false, false, true, false},
        {512, 256, 32, 20, CandidateFormat::KeysWithLse, false, false, false, true},
        {512, 256, 19, 1, CandidateFormat::Keys, true, true, false, false},
    };
    for (const auto& ec : edge_cases) {
        INFO("V=" << ec.v_local << " rank=" << ec.rank << " B=" << ec.batch << " cap=" << ec.cap
                  << " fmt=" << int(ec.fmt) << " fp32=" << ec.fp32);
        const int vf = 1024;
        auto tbl     = make_test_weight(dev, QType::BF16, vf, ec.rank, 711 ^ ec.batch);
        auto hd      = make_test_weight(dev, QType::BF16, ec.v_local, ec.rank, 712 ^ ec.batch);
        auto b_bf16  = make_host_bf16(ec.v_local * ec.batch, 713 ^ ec.batch);
        auto b_f32   = make_host_f32(ec.v_local * ec.batch, 714 ^ ec.batch);
        std::vector<int> dr(D * ec.batch, 0), lv(ec.batch, 1);
        if (ec.batch > 1) { lv[0] = 0; }
        if (ec.batch > 3) { lv[ec.batch - 1] = 0; }
        for (int b = 0; b < ec.batch; ++b) {
            for (int s = 0; s < D; ++s) { dr[b * D + s] = (b * 29 + s * 17) % vf; }
            if (!lv[b]) { dr[b * D + (step - 1)] = (b == 0) ? -123456 : 99999999; }
        }
        const auto* t_u16 = reinterpret_cast<const std::uint16_t*>(tbl.host_bytes.data());
        std::vector<std::uint16_t> ee(ec.rank * ec.batch, 0U);
        for (int b = 0; b < ec.batch; ++b) {
            if (!lv[b]) { continue; }
            const int tok = dr[b * D + (step - 1)];
            std::copy_n(t_u16 + static_cast<std::size_t>(tok) * ec.rank, ec.rank,
                        ee.data() + b * ec.rank);
        }
        std::vector<SamplingRowDesc> cf(ec.batch);
        for (int b = 0; b < ec.batch; ++b) {
            cf[b].temperature   = (ec.greedy || b % 3 == 0) ? 0.0F : 0.75F;
            cf[b].top_k         = 20;
            cf[b].logprob_top_k = 5;
        }
        auto db_e = ec.fp32 ? upload(b_f32) : upload(b_bf16);
        auto dd_e = upload(dr), dl_e = upload(lv), dc_e = upload(cf), de_e = upload(ee);
        Tensor bt(db_e.span(), ec.fp32 ? DType::FP32 : DType::BF16, {ec.v_local, ec.batch});
        Tensor dt(dd_e.span(), DType::I32, {D, ec.batch});
        Tensor lt(dl_e.span(), DType::I32, {ec.batch});
        Tensor ert(de_e.span(), DType::BF16, {ec.rank, ec.batch});
        Tensor ps(static_cast<std::int32_t*>(dt.data) + (step - 1), MemoryKind::Device,
                  dev.device_id(), DType::I32, {ec.batch});
        ps.nb[0] = static_cast<std::int64_t>(D) * 4;
        const int w_e  = ec.cap + (ec.fmt != CandidateFormat::Keys ? 1 : 0);
        const auto wsb = markov_logits_candidates_workspace_capacity_bytes(ec.v_local, ec.batch,
                                                                           ec.cap, ec.fmt);
        DeviceBuffer wsb_buf(0, std::max<std::size_t>(256, wsb));
        DeviceBuffer or_buf(0, sizeof(std::int64_t) * w_e * ec.batch);
        DeviceBuffer of_buf(0, sizeof(std::int64_t) * w_e * ec.batch);
        DeviceBuffer eo_buf(0, sizeof(std::uint16_t) * ec.rank * ec.batch);
        memset_sync(eo_buf.data(), 0xCC, eo_buf.size());
        Tensor or_t(or_buf.span(), DType::I64, {w_e, 1, ec.batch});
        Tensor of_t(of_buf.span(), DType::I64, {w_e, 1, ec.batch});
        Tensor eo_t(eo_buf.span(), DType::BF16, {ec.rank, ec.batch});
        Tensor empty_t{};
        Tensor* eo_ptr = ec.write_eout ? &eo_t : (ec.pass_empty_eout ? &empty_t : nullptr);
        WorkspaceArena wsa(wsb_buf.span());
        const SamplingRowDesc* cp = reinterpret_cast<const SamplingRowDesc*>(dc_e.data());
        markov_logits_candidates(bt, ert, hd.weight, 0, vf, cp, {}, dt, step, lt, ec.fmt, or_t, wsa,
                                 exec);
        markov_logits_candidates(bt, ps, tbl.weight, hd.weight, 0, vf, cp, {}, dt, step, lt, ec.fmt,
                                 of_t, eo_ptr, wsa, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(download<std::uint64_t>(of_buf) == download<std::uint64_t>(or_buf));
        if (ec.write_eout) { CHECK(download<std::uint16_t>(eo_buf) == ee); }
    }
}

TEST_CASE("DSpark sample_proposal_candidates matches CPU reference across R=1..16 & 200K exact verify") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    // 1. Deterministic bit-exact match across R in {1, 2, 4, 16}, Keys & KeysWithLse, Greedy & Stochastic
    constexpr int B = 17, D = 5, step = 3, cap = 20, k_q = 20, v = 12;
    for (const int ranks : {1, 2, 4, 16}) {
        for (const auto fmt : {CandidateFormat::Keys, CandidateFormat::KeysWithLse}) {
            const int k_in = cap + (fmt != CandidateFormat::Keys ? 1 : 0);
            std::vector<std::uint64_t> keys(static_cast<std::size_t>(k_in) * B * ranks, 0ULL);
            std::vector<SamplingRowDesc> cfgs(B);
            std::vector<int> pos(B, 100), live(B, 1);
            std::vector<std::uint64_t> nonces(B);
            live[B - 1] = 0;

            for (int b = 0; b < B; ++b) {
                cfgs[b].temperature = (b % 4 == 0) ? 0.0F : 0.75F;
                cfgs[b].top_k       = (b % 4 == 1) ? 5 : 20;
                cfgs[b].top_p       = (b % 4 == 2) ? 0.80F : 1.0F;
                cfgs[b].min_p       = (b % 4 == 3) ? 0.25F : 0.0F;
                cfgs[b].seed        = 4242ULL + b;
                pos[b]              = 50 + b;
                nonces[b]           = (static_cast<std::uint64_t>(b + 1) << 33) | 7ULL;
                for (int r = 0; r < ranks; ++r) {
                    auto* rec = keys.data() + (static_cast<std::size_t>(r) * B + b) * k_in;
                    int idx   = 0;
                    for (int tok = r; tok < v && idx < cap; tok += ranks, ++idx) {
                        const float score = 3.0F - 0.35F * float(tok) + 0.05F * float((b + tok) % 5);
                        rec[idx]          = pack_candidate_order_key(score, tok * 3 + 1);
                    }
                }
            }

            const auto ref = reference_sample_proposal_f64(keys, k_in, B, ranks, fmt, cfgs, pos,
                                                           nonces, step, live, k_q);
            auto dk = upload(keys), dc = upload(cfgs), dp = upload(pos), dn = upload(nonces),
                 dl = upload(live);
            DeviceBuffer dd(0, sizeof(int) * D * B), di(0, sizeof(int) * k_q * D * B),
                dq(0, sizeof(float) * k_q * D * B), d_step(0, sizeof(int) * B);
            memset_sync(dd.data(), 0, dd.size());
            memset_sync(di.data(), 0, di.size());
            memset_sync(dq.data(), 0, dq.size());
            memset_sync(d_step.data(), 0x5A, d_step.size());

            Tensor t_keys(dk.span(), DType::I64, {k_in, 1, B, ranks});
            Tensor t_drafts(dd.span(), DType::I32, {D, B});
            Tensor t_ids(di.span(), DType::I32, {k_q, D, B});
            Tensor t_probs(dq.span(), DType::FP32, {k_q, D, B});
            Tensor t_step(d_step.span(), DType::I32, {B});
            replay(
                exec,
                [&] {
                    sample_proposal_candidates(
                        t_keys, fmt, reinterpret_cast<const SamplingRowDesc*>(dc.data()),
                        Tensor(dp.span(), DType::I32, {B}), Tensor(dn.span(), DType::U64, {B}),
                        step, Tensor(dl.span(), DType::I32, {B}), t_drafts, t_ids, t_probs, t_step,
                        exec);
                },
                dd);

            const auto got_d    = download<int>(dd);
            const auto got_i    = download<int>(di);
            const auto got_q    = download<float>(dq);
            const auto got_step = download<int>(d_step);
            for (int b = 0; b < B; ++b) {
                CHECK(got_d[b * D + step] == ref.drafts[b]);
                CHECK(got_step[b] == ref.drafts[b]);
                for (int k = 0; k < k_q; ++k) {
                    const std::size_t off = (static_cast<std::size_t>(b) * D + step) * k_q + k;
                    CHECK(got_i[off] == ref.candidate_ids[b * k_q + k]);
                    CHECK(std::abs(got_q[off] - ref.proposal_probs[b * k_q + k]) < 2e-5F);
                }
            }
        }
    }

    // 1b. Edge cases: configs==nullptr (pure greedy, empty base_positions), empty step_nonces & live_rows,
    // KeysWithLogprobLse, cap=1, k_q=39 (>32), all-masked empty support, and multi-step non-clobbering.
    {
        constexpr int eb = 5, ed = 4, ekq = 39;
        std::vector<std::uint64_t> keys_g(static_cast<std::size_t>(2) * eb * 2, 0ULL);
        for (int b = 0; b < eb; ++b) {
            if (b == 2) { continue; } // Empty support: all keys zero -> draft = -1
            keys_g[(0 * eb + b) * 2 + 0] = pack_candidate_order_key(1.5F + 0.1F * b, b * 10 + 1);
            keys_g[(1 * eb + b) * 2 + 0] = pack_candidate_order_key(2.0F - 0.2F * b, b * 10 + 2);
        }
        auto dk = upload(keys_g);
        DeviceBuffer dd_e(0, sizeof(int) * ed * eb), di_e(0, sizeof(int) * ekq * ed * eb),
            dq_e(0, sizeof(float) * ekq * ed * eb), ds_e(0, sizeof(int) * eb);
        std::vector<int> init_d(ed * eb, 777), init_i(ekq * ed * eb, 888);
        std::vector<float> init_q(ekq * ed * eb, 0.5F);
        dd_e.copy_from_host(init_d.data(), dd_e.size());
        di_e.copy_from_host(init_i.data(), di_e.size());
        dq_e.copy_from_host(init_q.data(), dq_e.size());
        memset_sync(ds_e.data(), 0x5A, ds_e.size());
        Tensor t_k(dk.span(), DType::I64, {2, 1, eb, 2});
        Tensor t_d(dd_e.span(), DType::I32, {ed, eb});
        Tensor t_i(di_e.span(), DType::I32, {ekq, ed, eb});
        Tensor t_q(dq_e.span(), DType::FP32, {ekq, ed, eb});
        Tensor t_s(ds_e.span(), DType::I32, {eb});
        sample_proposal_candidates(t_k, CandidateFormat::KeysWithLogprobLse,
                                   static_cast<const SamplingRowDesc*>(nullptr), {}, {}, 2, {}, t_d,
                                   t_i, t_q, t_s, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        const auto gd = download<int>(dd_e);
        const auto gi = download<int>(di_e);
        const auto gq = download<float>(dq_e);
        const auto gs = download<int>(ds_e);
        const auto ref_g = reference_sample_proposal_f64(keys_g, 2, eb, 2,
                                                         CandidateFormat::KeysWithLogprobLse, {},
                                                         {}, {}, 2, {}, ekq);
        for (int b = 0; b < eb; ++b) {
            CHECK(gs[b] == ref_g.drafts[b]);
            for (int s = 0; s < ed; ++s) {
                if (s != 2) {
                    CHECK(gd[b * ed + s] == 777);
                    CHECK(gi[(b * ed + s) * ekq] == 888);
                    CHECK(gq[(b * ed + s) * ekq] == 0.5F);
                } else {
                    CHECK(gd[b * ed + s] == ref_g.drafts[b]);
                    for (int k = 0; k < ekq; ++k) {
                        const std::size_t off = (static_cast<std::size_t>(b) * ed + s) * ekq + k;
                        CHECK(gi[off] == ref_g.candidate_ids[b * ekq + k]);
                        CHECK(gq[off] == ref_g.proposal_probs[b * ekq + k]);
                    }
                }
            }
        }
    }

    // 2. End-to-end 200K GPU sample_proposal_candidates -> verify_accept_from_summaries
    // unbiasedness
    constexpr int trials = 200000, nv = 4;
    constexpr std::array<double, nv> p{.10, .20, .30, .40}, q{.40, .30, .20, .10};
    std::vector<SamplingRowDesc> cfg(trials);
    std::vector<std::uint64_t> q_keys(cap * trials, 0ULL), nonces(trials);
    for (int b = 0; b < trials; ++b) {
        cfg[b].temperature = 1.0F;
        cfg[b].seed        = 8888ULL;
        nonces[b]          = (static_cast<std::uint64_t>(b) << 20) + 1ULL;
        for (int i = 0; i < nv; ++i) {
            const auto qk = pack_candidate_order_key(static_cast<float>(std::log(q[i])), i);
            q_keys[b * cap + i]                      = qk;
        }
    }
    auto dqk = upload(q_keys), dc = upload(cfg), tn = upload(nonces),
         te = upload(std::vector<int>(trials, 1)), tb = upload(std::vector<int>(trials, 10));
    DeviceBuffer dd(0, sizeof(int) * trials), di(0, sizeof(int) * cap * trials),
        dq(0, sizeof(float) * cap * trials), o(0, sizeof(int) * 2 * trials),
        c(0, sizeof(int) * trials);
    Tensor t_drafts(dd.span(), DType::I32, {1, trials});
    Tensor t_ids(di.span(), DType::I32, {cap, 1, trials});
    Tensor t_probs(dq.span(), DType::FP32, {cap, 1, trials});
    Tensor out(o.span(), DType::I32, {2, trials}), counts(c.span(), DType::I32, {trials});

    sample_proposal_candidates(
        Tensor(dqk.span(), DType::I64, {cap, 1, trials, 1}), CandidateFormat::Keys,
        reinterpret_cast<const SamplingRowDesc*>(dc.data()),
        Tensor(tb.span(), DType::I32, {trials}), Tensor(tn.span(), DType::U64, {trials}), 0, {},
        t_drafts, t_ids, t_probs, {}, exec);
    verify_marginal(exec, p, reinterpret_cast<const SamplingRowDesc*>(dc.data()), t_drafts, t_ids,
                    t_probs, Tensor(te.span(), DType::I32, {trials}),
                    Tensor(tb.span(), DType::I32, {trials}),
                    Tensor(tn.span(), DType::U64, {trials}), out, counts);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    const auto got = download<int>(o), lens = download<int>(c);
    std::array<int, nv> hist{};
    int accepted = 0;
    for (int b = 0; b < trials; ++b) {
        REQUIRE(got[2 * b] >= 0);
        REQUIRE(got[2 * b] < nv);
        hist[got[2 * b]]++;
        accepted += (lens[b] == 2);
    }
    double tv = 0.0, chi2 = 0.0;
    for (int i = 0; i < nv; ++i) {
        const double delta = hist[i] - trials * p[i];
        tv += std::abs(delta) / (2.0 * trials);
        chi2 += delta * delta / (trials * p[i]);
    }
    MESSAGE("TV=" << tv << " chi2=" << chi2 << " accepted=" << accepted);
    CHECK(chi2 < 24.0);
    CHECK(tv < 0.006);
    CHECK(std::abs(accepted / double(trials) - 0.6) < 0.006);
}

TEST_CASE("DSpark markov_logits_candidates strided base_logits, step-major drafts & contracts") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    struct StridedCase {
        int v_local;
        int rank;
        int batch;
        int step;
        bool fp32;
        bool fused;
    };
    const std::vector<StridedCase> cases = {
        {1024, 256, 1, 2, false, false},
        {1024, 256, 7, 4, false, true},
        {1024, 256, 17, 3, false, true},
        {1024, 256, 32, 4, false, true},
        {1024, 256, 17, 2, true, true},
        {133, 256, 9, 4, false, true},
        {133, 13, 5, 3, true, false},
    };

    constexpr int K = 5, cap = 20;
    for (const auto& c : cases) {
        INFO("V=" << c.v_local << " rank=" << c.rank << " B=" << c.batch << " step=" << c.step
                  << " fp32=" << c.fp32 << " fused=" << c.fused);
        const int v_full = std::max(c.v_local * 2, 2048);
        const int begin  = 128;
        auto tbl         = make_test_weight(dev, QType::BF16, v_full, c.rank, 911 ^ c.batch);
        auto head        = make_test_weight(dev, QType::BF16, c.v_local, c.rank, 912 ^ c.batch);

        // Interleaved 3D base logits [V_local, K=5, B], sliced at dim 1 == c.step -> strided [V_local, B].
        auto all_bf16 = make_host_bf16(c.v_local * K * c.batch, 913 ^ c.v_local);
        auto all_f32  = make_host_f32(c.v_local * K * c.batch, 914 ^ c.v_local);
        std::vector<std::uint16_t> contig_bf16(static_cast<std::size_t>(c.v_local) * c.batch);
        std::vector<float> contig_f32(static_cast<std::size_t>(c.v_local) * c.batch);
        for (int b = 0; b < c.batch; ++b) {
            const std::size_t src_off = static_cast<std::size_t>(b * K + c.step) * c.v_local;
            const std::size_t dst_off = static_cast<std::size_t>(b) * c.v_local;
            if (c.fp32) {
                std::copy_n(all_f32.data() + src_off, c.v_local, contig_f32.data() + dst_off);
            } else {
                std::copy_n(all_bf16.data() + src_off, c.v_local, contig_bf16.data() + dst_off);
            }
        }

        // Contiguous drafts [K, B] vs step-major drafts_sm [B, K - 1] permuted to [K - 1, B].
        std::vector<int> drafts_kb(K * c.batch, 0);
        std::vector<int> drafts_sm(c.batch * (K - 1), 0);
        std::vector<int> prev(c.batch, 0), live(c.batch, 1);
        if (c.batch > 2) { live[c.batch - 1] = 0; }
        for (int b = 0; b < c.batch; ++b) {
            for (int s = 0; s < K - 1; ++s) {
                const int tok = begin + ((b * 11 + s * 3) % std::min(c.v_local, 32));
                drafts_kb[b * K + s]       = tok;
                drafts_sm[s * c.batch + b] = tok;
            }
            prev[b] = live[b] ? ((b * 41 + c.step * 7) % v_full) : -777;
        }
        const auto* tbl_u16 = reinterpret_cast<const std::uint16_t*>(tbl.host_bytes.data());
        std::vector<std::uint16_t> emb(static_cast<std::size_t>(c.rank) * c.batch, 0U);
        for (int b = 0; b < c.batch; ++b) {
            if (!live[b]) { continue; }
            std::copy_n(tbl_u16 + static_cast<std::size_t>(prev[b]) * c.rank, c.rank,
                        emb.data() + static_cast<std::size_t>(b) * c.rank);
        }

        std::vector<SamplingRowDesc> cfgs(c.batch);
        for (int b = 0; b < c.batch; ++b) {
            auto& row              = cfgs[b];
            row.temperature        = (b % 3 == 0) ? 0.0F : 0.8F;
            row.top_k              = 20;
            row.presence_penalty   = 0.5F;
            row.frequency_penalty  = 0.25F;
            row.repetition_penalty = 1.5F;
            row.flags = SamplingRowDesc::kFlagHasOutputPen | SamplingRowDesc::kFlagHasFreqPen |
                        SamplingRowDesc::kFlagHasRepPen;
        }

        auto d_all    = c.fp32 ? upload(all_f32) : upload(all_bf16);
        auto d_contig = c.fp32 ? upload(contig_f32) : upload(contig_bf16);
        auto d_dkb    = upload(drafts_kb);
        auto d_dsm    = upload(drafts_sm);
        auto d_prev   = upload(prev);
        auto d_live   = upload(live);
        auto d_emb    = upload(emb);
        auto d_cfg    = upload(cfgs);

        const DType bdt = c.fp32 ? DType::FP32 : DType::BF16;
        Tensor base_3d(d_all.span(), bdt, {c.v_local, K, c.batch});
        Tensor base_strided = base_3d.slice(1, c.step, 1).permute({0, 2, 1, 3});
        Tensor base_contig(d_contig.span(), bdt, {c.v_local, c.batch});
        Tensor drafts_c(d_dkb.span(), DType::I32, {K, c.batch});
        Tensor drafts_s = Tensor(d_dsm.span(), DType::I32, {c.batch, K - 1}).permute({1, 0, 2, 3});
        Tensor prev_t(d_prev.span(), DType::I32, {c.batch});
        Tensor live_t(d_live.span(), DType::I32, {c.batch});
        Tensor emb_t(d_emb.span(), DType::BF16, {c.rank, c.batch});

        const auto fmt   = CandidateFormat::Keys;
        const auto ws_sz = markov_logits_candidates_workspace_capacity_bytes(c.v_local, c.batch,
                                                                             cap, fmt);
        DeviceBuffer ws_buf(0, std::max<std::size_t>(256, ws_sz));
        DeviceBuffer out_ref_buf(0, sizeof(std::int64_t) * cap * c.batch);
        DeviceBuffer out_str_buf(0, sizeof(std::int64_t) * cap * c.batch);
        Tensor out_ref(out_ref_buf.span(), DType::I64, {cap, 1, c.batch});
        Tensor out_str(out_str_buf.span(), DType::I64, {cap, 1, c.batch});
        WorkspaceArena ws(ws_buf.span());
        const auto* cfg_ptr = reinterpret_cast<const SamplingRowDesc*>(d_cfg.data());

        if (c.fused) {
            markov_logits_candidates(base_contig, prev_t, tbl.weight, head.weight, begin, v_full,
                                     cfg_ptr, {}, drafts_c, c.step, live_t, fmt, out_ref, nullptr,
                                     ws, exec);
            replay(
                exec,
                [&] {
                    markov_logits_candidates(base_strided, prev_t, tbl.weight, head.weight, begin,
                                             v_full, cfg_ptr, {}, drafts_s, c.step, live_t, fmt,
                                             out_str, nullptr, ws, exec);
                },
                out_str_buf);
        } else {
            markov_logits_candidates(base_contig, emb_t, head.weight, begin, v_full, cfg_ptr, {},
                                     drafts_c, c.step, live_t, fmt, out_ref, ws, exec);
            replay(
                exec,
                [&] {
                    markov_logits_candidates(base_strided, emb_t, head.weight, begin, v_full,
                                             cfg_ptr, {}, drafts_s, c.step, live_t, fmt, out_str,
                                             ws, exec);
                },
                out_str_buf);
        }
        CHECK(download<std::uint64_t>(out_str_buf) == download<std::uint64_t>(out_ref_buf));
    }

    // Contract rejection for invalid base_logits strides and invalid/overlapping step_drafts_out.
    {
        constexpr int V = 64, rank = 32, B = 2;
        auto head = make_test_weight(dev, QType::BF16, V, rank, 955);
        DeviceBuffer db(0, sizeof(std::uint16_t) * V * 4), de(0, sizeof(std::uint16_t) * rank * B),
            dc(0, sizeof(SamplingRowDesc) * B), dout(0, sizeof(std::int64_t) * cap * B),
            dws(0, std::max<std::size_t>(
                       256, markov_logits_candidates_workspace_capacity_bytes(V, B, cap)));
        memset_sync(dc.data(), 0, dc.size());
        Tensor emb_t(de.span(), DType::BF16, {rank, B});
        Tensor out_t(dout.span(), DType::I64, {cap, 1, B});
        WorkspaceArena ws(dws.span());
        const auto* cp = reinterpret_cast<const SamplingRowDesc*>(dc.data());

        Tensor bad_nb0(db.data(), MemoryKind::Device, 0, DType::BF16, {V, B});
        bad_nb0.nb[0] = 4;
        CHECK_THROWS_AS(markov_logits_candidates(bad_nb0, emb_t, head.weight, 0, V, cp, {}, {}, 0,
                                                 {}, CandidateFormat::Keys, out_t, ws, exec),
                        std::invalid_argument);

        Tensor bad_nb1_small(db.data(), MemoryKind::Device, 0, DType::BF16, {V, B});
        bad_nb1_small.nb[1] = static_cast<std::int64_t>(V - 1) * 2;
        CHECK_THROWS_AS(markov_logits_candidates(bad_nb1_small, emb_t, head.weight, 0, V, cp, {},
                                                 {}, 0, {}, CandidateFormat::Keys, out_t, ws, exec),
                        std::invalid_argument);

        Tensor bad_nb1_unaligned(db.data(), MemoryKind::Device, 0, DType::BF16, {V, B});
        bad_nb1_unaligned.nb[1] = static_cast<std::int64_t>(V) * 2 + 1;
        CHECK_THROWS_AS(markov_logits_candidates(bad_nb1_unaligned, emb_t, head.weight, 0, V, cp,
                                                 {}, {}, 0, {}, CandidateFormat::Keys, out_t, ws,
                                                 exec),
                        std::invalid_argument);

        DeviceBuffer dk(0, sizeof(std::int64_t) * cap * B), dd(0, sizeof(int) * K * B),
            di(0, sizeof(int) * cap * K * B), dq(0, sizeof(float) * cap * K * B),
            ds_bad(0, sizeof(int) * (B + 1));
        Tensor tk(dk.span(), DType::I64, {cap, 1, B, 1});
        Tensor td(dd.span(), DType::I32, {K, B});
        Tensor ti(di.span(), DType::I32, {cap, K, B});
        Tensor tq(dq.span(), DType::FP32, {cap, K, B});
        Tensor ts_wrong(ds_bad.span(), DType::I32, {B + 1});
        CHECK_THROWS_AS(sample_proposal_candidates(tk, CandidateFormat::Keys, nullptr, {}, {}, 0,
                                                   {}, td, ti, tq, ts_wrong, exec),
                        std::invalid_argument);
        Tensor ts_alias(dd.data(), MemoryKind::Device, 0, DType::I32, {B});
        CHECK_THROWS_AS(sample_proposal_candidates(tk, CandidateFormat::Keys, nullptr, {}, {}, 0,
                                                   {}, td, ti, tq, ts_alias, exec),
                        std::invalid_argument);
    }
}
