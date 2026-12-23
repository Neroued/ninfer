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
        reference_dspark_markov_logits_f64(std::span(logits).subspan(lo * v),
                                           std::span(emb).subspan(lo * rank), weights, v, rank,
                                           static_cast<int>(hi - lo), result);
        std::copy(result.begin(), result.end(), raw.begin() + lo * v);
    });
    std::vector<int> counts(domain), drafts(3 * batch), live(batch, 1);
    if (batch > 2) live[batch - 1] = 0;
    for (int i = 0; i < domain; ++i) counts[i] = (i % 13 == 0 ? 2 : 0);
    std::vector<unsigned> mask(stride * (step + 1), 0);
    std::fill(mask.begin() + stride * step, mask.end(), 0xbfbfbfbfU);
    auto dc = upload(counts), dm = upload(mask);
    std::vector<SamplingConfig> cfg(batch);
    for (int b = 0; b < batch; ++b) {
        auto& c         = cfg[b];
        c.temperature   = cap == 1 || b % 5 == 3 ? 0.F : 0.75F;
        c.top_k         = b % 3 == 1 ? 4 : 20;
        c.logprob_top_k = 7;
        if (overlay) {
            c.repetition_penalty   = 2.F;
            c.frequency_penalty    = 0.125F;
            c.presence_penalty     = 0.25F;
            c.token_counts         = reinterpret_cast<const int*>(dc.data());
            c.mask                 = {reinterpret_cast<const unsigned*>(dm.data()), stride, begin};
            c.num_banned_tokens    = 1;
            c.banned_tokens[0]     = begin + 3;
            c.min_tokens_remaining = 3;
            drafts[3 * b] = drafts[3 * b + 1] = begin + 1;
            drafts[3 * b + 2]                 = begin + 4;
        }
    }
    auto db = fp32 ? upload(fbase) : upload(base), de = upload(emb), dd = upload(drafts),
         dl = upload(live), configs = upload(cfg);
    const bool plain = !overlay && cap == 1;
    const auto size  = dspark_markov_candidates_workspace_capacity_bytes(v, batch, cap, fmt);
    REQUIRE(size <= dspark_markov_candidates_workspace_capacity_bytes(v, 64, cap, fmt));
    DeviceBuffer scratch(0, std::max<std::size_t>(256, size)), out(0, 8 * width * batch);
    Tensor base_t(db.span(), fp32 ? DType::FP32 : DType::BF16, {v, batch}),
        emb_t(de.span(), DType::BF16, {rank, batch});
    Tensor output(out.span(), DType::I64, {width, 1, batch});
    WorkspaceArena ws(scratch.span());
    auto exec = dev.compute_view();
    replay(
        exec,
        [&] {
            dspark_markov_candidates(
                base_t, emb_t, head.weight, begin, domain,
                plain ? nullptr : reinterpret_cast<const SamplingConfig*>(configs.data()),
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
                const int count = counts[id] + (i == 1 ? 2 : 0);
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
                    reference_dspark_confidence_head_f64(hidden, embed, proj, h, r, n, ref);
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
                                dspark_confidence_head(flat ? ht.view({h, n}) : ht,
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
    constexpr int d = 5, w = d + 1, batch = 49, cap = 20, lp = 5, v = 7;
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
            const int width = cap + with_lp;
            const int kq    = ranks == 16 ? 39 : 20;
            std::vector<std::uint64_t> keys(width * w * batch * ranks), nonces(batch);
            std::vector<int> drafts(d * batch), ext(batch), live(batch, 1), pos(batch, 92),
                ids(kq * d * batch, -1);
            std::vector<float> probs(ids.size());
            std::vector<SamplingConfig> configs(batch);
            std::vector<DSparkAcceptResult> refs(batch);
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
                c.reject_at_extent = true; // Only meaningful for sparse proposals.
                nonces[b]          = ranks == 1 ? 0 : (std::uint64_t(b + 1) << 40);
                ext[b]             = b % w;
                // Known supports: greedy, nucleus (.76 of .98), relative threshold, top-4.
                const int keep   = std::array{1, 3, 2, 4}[mode];
                const double sum = std::accumulate(p.begin(), p.begin() + keep, 0.);
                std::vector<double> target(v * w), proposal(v * d);
                for (int t = 0; t < w; ++t) {
                    for (int r = 0; r < ranks; ++r) {
                        auto* rec   = keys.data() + ((r * batch + b) * w + t) * width;
                        double mass = 0;
                        for (int i = r; i < v; i += ranks) {
                            rec[i / ranks] = pack_candidate_order_key(scores[i], i);
                            mass += std::exp(double(scores[i]) - scores[r]);
                        }
                        if (with_lp && mass > 0)
                            rec[cap] = std::bit_cast<unsigned>(float(std::log(mass)));
                    }
                    for (int i = 0; i < keep; ++i) target[t * v + i] = p[i] / sum;
                    if (t == d) continue;
                    const int index = b * d + t;
                    drafts[index]   = b < 24 ? 0 : ((b + t) % 3 == 1 ? 6 : 1);
                    for (int i = 0; i < v; ++i) {
                        const int ix        = index * kq + (kq - 1 - i);
                        ids[ix]             = i;
                        probs[ix]           = q[i];
                        proposal[t * v + i] = q[i];
                    }
                }
                refs[b] = reference_dspark_accept_exact_f64(
                    target, proposal, std::span(drafts).subspan(b * d, d), v, ext[b], pos[b],
                    c.seed, nonces[b], mode == 0);
            }
            auto tk = upload(keys), td = upload(drafts), ti = upload(ids), tq = upload(probs),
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
                    accept_vocabulary_candidates_exact(
                        Tensor(tk.span(), DType::I64, {width, w, batch, ranks}),
                        reinterpret_cast<const SamplingConfig*>(tc.data()),
                        Tensor(td.span(), DType::I32, {d, batch}),
                        Tensor(ti.span(), DType::I32, {kq, d, batch}),
                        Tensor(tq.span(), DType::FP32, {kq, d, batch}),
                        Tensor(te.span(), DType::I32, {batch}),
                        Tensor(tb.span(), DType::I32, {batch}),
                        ranks == 1 ? Tensor{} : Tensor(tn.span(), DType::U64, {batch}), out, counts,
                        lps, Tensor(tl.span(), DType::I32, {batch}), exec);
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
    std::vector<SamplingConfig> cfg(2);
    for (auto& c : cfg) c.temperature = 1;
    std::vector<std::uint64_t> keys(4, pack_candidate_order_key(1.F, 0));
    // P is concentrated at 0. Draft 0 has Q=0 in row zero, while in row one
    // draft 1 has P=Q=0 and the residual is empty.
    auto tk = upload(keys), tc = upload(cfg), ti = upload(std::vector<int>{1, 0}),
         td = upload(std::vector<int>{0, 1}), tq = upload(std::vector<float>{1, 1}),
         te = upload(std::vector<int>{1, 1}), tb = upload(std::vector<int>{0, 0});
    DeviceBuffer o(0, 16), c(0, 8);
    Tensor out(o.span(), DType::I32, {2, 2}), counts(c.span(), DType::I32, {2});
    accept_vocabulary_candidates_exact(
        Tensor(tk.span(), DType::I64, {1, 2, 2, 1}),
        reinterpret_cast<const SamplingConfig*>(tc.data()), Tensor(td.span(), DType::I32, {1, 2}),
        Tensor(ti.span(), DType::I32, {1, 1, 2}), Tensor(tq.span(), DType::FP32, {1, 1, 2}),
        Tensor(te.span(), DType::I32, {2}), Tensor(tb.span(), DType::I32, {2}), {}, out, counts, {},
        {}, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CHECK(download<int>(c) == std::vector<int>{2, 1});
    CHECK(download<int>(o) == std::vector<int>(4, 0));
}

TEST_CASE("DSpark exact verify restores the target marginal over 200000 independent nonces") {
    DeviceContext dev(0);
    auto exec            = dev.compute_view();
    constexpr int trials = 200000, v = 4, cap = 20;
    constexpr std::array<double, v> p{.10, .20, .30, .40}, q{.40, .30, .20, .10};
    std::vector<SamplingConfig> cfg(trials);
    std::vector<std::uint64_t> keys(cap * 2 * trials), nonces(trials);
    std::vector<int> drafts(trials), ids(v * trials);
    std::vector<float> probs(v * trials);
    for (int b = 0; b < trials; ++b) {
        cfg[b].temperature = 1;
        cfg[b].seed        = 7777;
        nonces[b]          = static_cast<std::uint64_t>(b) << 32;
        const double u =
            reference_dspark_uniform_f64(999, 0, kSamplePurposeDSparkProposal, nonces[b]);
        double cdf = 0;
        for (int i = 0; i < v; ++i) {
            const auto key                = pack_candidate_order_key(std::log(p[i]), i);
            keys[2 * b * cap + v - 1 - i] = keys[(2 * b + 1) * cap + v - 1 - i] = key;
            ids[b * v + i]                                                      = i;
            probs[b * v + i]                                                    = q[i];
            cdf += q[i];
            if (u >= cdf && i + 1 < v) ++drafts[b];
        }
    }
    auto tk = upload(keys), tc = upload(cfg), td = upload(drafts), ti = upload(ids),
         tq = upload(probs), te = upload(std::vector<int>(trials, 1)),
         tb = upload(std::vector<int>(trials, 10)), tn = upload(nonces);
    DeviceBuffer o(0, 8 * trials), c(0, 4 * trials);
    Tensor out(o.span(), DType::I32, {2, trials}), counts(c.span(), DType::I32, {trials});
    accept_vocabulary_candidates_exact(
        Tensor(tk.span(), DType::I64, {cap, 2, trials, 1}),
        reinterpret_cast<const SamplingConfig*>(tc.data()),
        Tensor(td.span(), DType::I32, {1, trials}), Tensor(ti.span(), DType::I32, {v, 1, trials}),
        Tensor(tq.span(), DType::FP32, {v, 1, trials}), Tensor(te.span(), DType::I32, {trials}),
        Tensor(tb.span(), DType::I32, {trials}), Tensor(tn.span(), DType::U64, {trials}), out,
        counts, {}, {}, exec);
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
