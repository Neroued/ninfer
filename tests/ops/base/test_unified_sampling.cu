#include "../common/test_support.h"
#include "common/testing/linear/weight_factory.h"
#include "../../../bench/ops/common/bench_harness.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string_view>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::test_util;

namespace {
using Row     = SamplingRowDesc;
using Summary = ShardSummary;
using Purpose = SamplePurpose;

template <class T>
struct Data {
    DeviceBuffer buf;

    explicit Data(std::size_t n) : buf(0, n * sizeof(T)) {}

    explicit Data(const std::vector<T>& v) : Data(v.size()) { set(v); }

    void set(const std::vector<T>& v) { h2d_sync(buf.data(), v.data(), v.size() * sizeof(T)); }

    T* ptr() { return reinterpret_cast<T*>(buf.data()); }

    Tensor view(DType type, std::initializer_list<int> shape) { return {buf.span(), type, shape}; }

    std::vector<T> get() {
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<T> v(buf.size() / sizeof(T));
        buf.copy_to_host(v.data(), buf.size());
        return v;
    }
};

struct Scratch {
    DeviceBuffer buf;
    WorkspaceArena ws;

    explicit Scratch(std::size_t bytes)
        : buf(0, std::max<std::size_t>(256, bytes)), ws(buf.span()) {}
};

TEST_CASE("Draft top-1 reduces unsigned keys in rank order and ignores inactive rows") {
    DeviceContext dev(0);
    const auto exec     = dev.compute_view();
    constexpr int batch = 37;
    Data<int> result(batch);
    auto out = result.view(DType::I32, {batch});
    for (int ranks = 1; ranks <= 16; ++ranks) {
        CAPTURE(ranks);
        std::vector<std::uint64_t> keys(batch * ranks);
        std::vector<int> expected(batch), live(batch);
        for (int b = 0; b < batch; ++b) {
            live[b]          = b % 4 != 1;
            const int winner = b % ranks;
            for (int r = 0; r < ranks; ++r) {
                // Mix negative-only columns, ties and scores spanning the sign bit.
                // On ties the smallest ID is deliberately in the final rank.
                const float score =
                    b % 3 == 0 ? 2.F : (r == winner ? (b % 3 == 1 ? 1.F : -1.F) : -4.F);
                const int id        = 100 * (ranks - r) + b;
                keys[r * batch + b] = pack_candidate_order_key(score, id);
            }
            expected[b] = 100 * (b % 3 == 0 ? 1 : ranks - winner) + b;
        }
        Data<std::uint64_t> input(keys);
        Data<int> flags(live);
        const auto candidates = input.view(DType::I64, {1, 1, batch, ranks});
        reduce_top1_candidates(candidates, {}, out, exec);
        CHECK(result.get() == expected);
        for (int b = 0; b < batch; ++b) {
            if (live[b]) continue;
            for (int r = 0; r < ranks; ++r) keys[r * batch + b] = 0;
            expected[b] = 0;
        }
        input.set(keys);
        reduce_top1_candidates(candidates, flags.view(DType::I32, {batch}), out, exec);
        CHECK(result.get() == expected);
    }
}

// Opt in with NINFER_SAMPLING_BENCH=all for cold graph timing.
TEST_CASE("Unified sampling cold roofline" * doctest::skip(!std::getenv("NINFER_SAMPLING_BENCH"))) {
    using namespace ninfer::ops::bench;
    const auto* requested         = std::getenv("NINFER_SAMPLING_BENCH");
    const std::string_view filter = requested ? requested : "all";
    const bool profile = filter == "profile" || filter == "presence" || filter == "logprobs" ||
                         filter == "frequency" || filter == "repetition" || filter == "greedy";
    const bool p95    = filter == "p95";
    const bool steady = filter == "steady";
    const bool spike  = filter == "spike" || profile || steady;
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    L2FlushContext flush(dev, 256ULL << 20);
    MeasureConfig cfg{.warmup = 5, .repeat = p95 ? 129 : spike ? 9 : 21};
    constexpr const char* modes[]{"PureGreedy",           "Kc64_NoPen",
                                  "Kc64_PresBitmap",      "Kc64_FreqBitmap",
                                  "Kc64_RepPromptOutput", "Kc64_LogprobsUnclipped"};
    const std::pair<int, int> shapes[]{{1, 1}, {1, 8}, {8, 1}, {32, 1}, {32, 6}, {32, 8}};
    for (int v : {248320, 154880, 77440, 9680}) {
        if (filter == "tail" && v != 248320 && v != 9680) { continue; }
        if ((steady && v == 9680) || (!steady && spike && v != 248320)) { continue; }
        for (auto [b, w] : shapes) {
            const int n = b * w;
            if ((steady && b != 32) || (!steady && spike && n != 1 && n != 32 && n != 256)) {
                continue;
            }
            if (filter == "tail" && n != 1 && n != 256) { continue; }
            if (profile && n != 256) { continue; }
            if (p95 && (n != 1 || v > 77440)) { continue; }
            const int words = (v + 31) / 32;
            std::mt19937 rng(457);
            std::normal_distribution<float> normal(0, 3);
            std::vector<std::uint16_t> logits(v * n);
            for (auto& x : logits) { x = common::float_to_bf16_bits_rn(normal(rng)); }
            std::vector<unsigned> bits(b * words), prompt(b * words);
            std::vector<int> drafts(b * w);
            std::vector<std::uint16_t> counts(b * v);
            for (int i = 0; i < b; ++i) {
                for (int j = 0; j < 2048; ++j) {
                    const int id = rng() % v;
                    bits[i * words + id / 32] |= 1U << (id % 32);
                    counts[i * v + id]++;
                    const int p = rng() % v;
                    prompt[i * words + p / 32] |= 1U << (p % 32);
                }
            }
            for (int& id : drafts) { id = rng() % v; }
            Data<std::uint16_t> dz(logits), dc(counts);
            Data<unsigned> db(bits), dp(prompt);
            Data<int> dd(drafts);
            Data<Summary> ds(n);
            Data<Row> dr(b);
            Tensor x         = dz.view(DType::BF16, {v, w, b});
            Tensor draft     = w == 1 ? Tensor{} : dd.view(DType::I32, {w - 1, b});
            Tensor summaries = ds.view(DType::I64, {68, w, b});
            Scratch ws(vocab_reduce_shards_workspace_bytes(v, n));
            const ShardedPenaltyTable table{db.ptr(), dp.ptr(), dc.ptr(), 0, v, words, b, 0};
            const auto read = flush.wake_clocks(dev);
            std::printf("READ,%d,%d,%d,%.2f\n", v, b, w, read);
            auto record = [&](const char* mode, double bytes, auto fn) {
                const auto s    = measure_op(dev, cfg, flush, fn);
                const double bw = bytes / s.median_us / 1000;
                std::printf("COLD,%d,%d,%d,%s,%.4f,%.3f,%.2f,%.4f,%.4f\n", v, b, w, mode,
                            s.median_us, bw, 100 * bw / read, s.min_us, s.p95_us);
                std::fflush(stdout);
            };
            for (int mode = 0; mode < 6; ++mode) {
                if (p95 && mode != 2) { continue; }
                if (filter == "presence" && mode != 2) { continue; }
                if (filter == "profile" && mode != 1) { continue; }
                if (filter == "logprobs" && mode != 5) { continue; }
                if (filter == "frequency" && mode != 3) { continue; }
                if (filter == "repetition" && mode != 4) { continue; }
                if (filter == "greedy" && mode != 0) { continue; }
                std::vector<Row> rows(b);
                for (int i = 0; i < b; ++i) {
                    auto& r        = rows[i];
                    r.temperature  = mode ? 0.8f : 0;
                    r.top_k        = mode == 5 ? 0 : 20;
                    r.penalty_slot = i;
                    r.seed         = 19 + i;
                    if (mode >= 2 && mode <= 4) {
                        r.flags |= Row::kFlagHasOutputPen;
                        r.presence_penalty = 1.5f;
                    }
                    if (mode == 3) {
                        r.flags |= Row::kFlagHasFreqPen;
                        r.frequency_penalty = 0.2f;
                    }
                    if (mode == 4) {
                        r.flags |= Row::kFlagHasRepPen;
                        r.repetition_penalty = 1.1f;
                    }
                    if (mode == 5) {
                        r.flags |= Row::kFlagWantLogprobs;
                        r.logprob_top_k = 20;
                    }
                }
                dr.set(rows);
                // Count unique cold input bytes. All W columns share one history per row.
                double bytes = 2.0 * v * n;
                if (mode >= 2 && mode <= 4) { bytes += 4.0 * words * b * (mode == 4 ? 2 : 1); }
                if (mode == 3) {
                    bytes += 2.0 * std::count_if(counts.begin(), counts.end(),
                                                 [](auto x) { return x != 0; });
                }
                record(modes[mode], bytes, [&] {
                    vocab_reduce_shards(x, 0, v, dr.ptr(), {}, draft, {}, {}, Purpose::Decode,
                                        table, {}, summaries, ws.ws, exec);
                });
            }
            if (spike || p95) { continue; }
            // The verification trigger covers one reachable correction followed by
            // an unlicensed suffix. Sampling and verification both see cold logits.
            Data<int> dpos(std::vector<int>(b, 12)), extent(std::vector<int>(b, 1)), out(n), cnt(b);
            Data<std::uint8_t> tail(n);
            auto pos = dpos.view(DType::I32, {b}), e = extent.view(DType::I32, {b});
            auto tokens   = w == 1 ? out.view(DType::I32, {b}) : out.view(DType::I32, {w, b});
            auto flags    = w == 1 ? tail.view(DType::U8, {b}) : tail.view(DType::U8, {w, b});
            auto licensed = cnt.view(DType::I32, {b});
            for (bool trigger : {false, true}) {
                Row r;
                r.temperature = 0.8f;
                r.top_k       = trigger ? 1000 : 20;
                dr.set(std::vector<Row>(b, r));
                const auto purpose = w == 1 ? Purpose::Decode : Purpose::SpeculativeBonus;
                vocab_reduce_shards(x, 0, v, dr.ptr(), {}, draft, pos, {}, purpose, {}, {},
                                    summaries, ws.ws, exec);
                if (w == 1) {
                    sample_from_summaries(summaries, dr.ptr(), pos, {}, purpose, tokens, {}, {}, {},
                                          flags, exec);
                } else {
                    verify_accept_from_summaries(summaries, dr.ptr(), draft, {}, {}, e, pos, {},
                                                 tokens, licensed, {}, {}, flags, exec);
                }
                const auto flag_values = tail.get();
                REQUIRE(std::count(flag_values.begin(), flag_values.end(), 1) ==
                        (trigger ? b * std::min(w, 2) : 0));
                record(trigger ? "TailActive" : "TailSkip", trigger ? 2.0 * v * b : 0, [&] {
                    if (w == 1) {
                        local_exact_tail_sample(x, 0, v, dr.ptr(), pos, {}, purpose, {}, {},
                                                summaries, flags, tokens, {}, exec);
                    } else {
                        local_exact_tail_verify(x, 0, v, dr.ptr(), draft, {}, {}, e, pos, {}, {},
                                                {}, summaries, flags, tokens, licensed, {}, exec);
                    }
                });
            }
        }
    }
}

using U64              = std::uint64_t;
constexpr auto neg_inf = -std::numeric_limits<double>::infinity();

U64 mix(U64 x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

U64 counter(const Row& r, U64 nonce, int pos, Purpose p) {
    return mix(mix(mix(r.seed ^ (nonce * 0xD6E8FEB86659FD93ULL)) ^ unsigned(pos)) ^ (U64(p) << 32));
}

double draw01(U64 key) { return double(key >> 11) * 0x1p-53; }

double gumbel(U64 key, int id) {
    const U64 bits = mix(key ^ (U64(id) * 0x9E3779B97F4A7C15ULL)) >> 40;
    const auto u   = std::max(double(bits), 0.5) * 0x1p-24;
    return -std::log(-std::log(u));
}

// Sort the full domain in double precision. The nucleus mass is measured before
// clipping. Grammar and min-token exclusions are supplied as -infinity.
struct Reference {
    std::vector<int> order;
    std::vector<double> z, weight;
    double high = neg_inf, sum = 0, unit = 0, kept = 0;
    int support = 0;

    Reference(const Row& r, std::vector<double> scores) : z(std::move(scores)), weight(z.size()) {
        for (int i = 0; i < int(z.size()); ++i) {
            if (std::isfinite(z[i])) { order.push_back(i); }
        }
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return z[i] > z[j]; });
        if (order.empty()) { return; }
        high             = z[order[0]];
        const double tau = r.temperature > 0 ? r.temperature : 1;
        for (int i : order) {
            weight[i] = std::exp((z[i] - high) / tau);
            sum += weight[i];
            unit += std::exp(z[i] - high);
        }
        for (int i : order) {
            if (support && (r.temperature <= 0 || (r.top_k > 0 && support >= r.top_k) ||
                            weight[i] < r.min_p || (r.top_p < 1 && kept >= r.top_p * sum)))
                break;
            kept += weight[i];
            ++support;
        }
    }

    double logprob(int token) const { return z[token] - high - std::log(unit); }

    int sample(const Row& r, U64 key, bool clamp) const {
        if (order.empty()) return -1;
        const bool race = r.is_unclipped_stochastic() || (!clamp && support > 64);
        const int n     = !race && clamp ? std::min(support, 64) : support;
        if (race) {
            int winner  = -1;
            double best = neg_inf;
            for (int j = 0; j < n; ++j) {
                const int id = order[j];
                const auto x = std::log(weight[id]) + gumbel(key, id);
                if (x > best) {
                    winner = id;
                    best   = x;
                }
            }
            return winner;
        }
        double total = 0;
        for (int j = 0; j < n; ++j) total += weight[order[j]];
        double u = draw01(key) * total;
        for (int j = 0; j < n; ++j) {
            u -= weight[order[j]];
            if (u < 0) return order[j];
        }
        return order[n - 1];
    }
};

void close_to(float value, double ref, double tol = 3e-5) {
    if (!std::isfinite(ref)) {
        CHECK(value == ref);
    } else {
        CHECK(std::abs(value - ref) <= tol * std::max(1.0, std::abs(ref)));
    }
}

void check_summary(const Summary& s, const Row& r, const Reference& ref, int begin = 0) {
    REQUIRE(s.allowed_count == int(ref.order.size()));
    const int count = std::min<int>(r.is_pure_greedy_fast() ? 1 : 64, ref.order.size());
    for (int j = 0; j < 64; ++j) {
        if (j < count) {
            const int id = ref.order[j];
            REQUIRE(unpack_candidate_id(s.keys[j]) == id + begin);
            close_to(unpack_candidate_score(s.keys[j]), ref.z[id]);
        } else {
            REQUIRE(s.keys[j] == 0);
        }
    }
    if (!r.is_pure_greedy_fast()) {
        close_to(s.max_temp, ref.high / (r.temperature > 0 ? r.temperature : 1));
        close_to(s.sum_temp, ref.sum);
    }
    if (r.flags & Row::kFlagWantLogprobs) {
        close_to(s.max_unit, ref.high);
        close_to(s.sum_unit, ref.unit);
    }
    if (!r.is_unclipped_stochastic() || ref.order.empty()) {
        CHECK(s.gumbel_id == -1);
        CHECK(s.gumbel_max == neg_inf);
    }
}

struct LP {
    Data<float> sampled, top;
    Data<int> ids;
    LogprobOutputs view;

    LP(int b, int w, int k) : sampled(b * w), top(b * w * k), ids(b * w * k) {
        if (w == 1) {
            view = {sampled.view(DType::FP32, {b}), ids.view(DType::I32, {k, b}),
                    top.view(DType::FP32, {k, b})};
        } else {
            view = {sampled.view(DType::FP32, {w, b}), ids.view(DType::I32, {k, w, b}),
                    top.view(DType::FP32, {k, w, b})};
        }
    }
};

void check_samples(const DeviceContext& dev, const std::vector<Row>& rows,
                   const std::vector<float>& x, int v, int ranks, bool bf16) {
    const int b = rows.size(), n = v / ranks;
    auto exec = dev.compute_view();
    std::vector<int> pos(b);
    std::iota(pos.begin(), pos.end(), 421);
    std::vector<U64> nonce(b);
    for (int i = 0; i < b; ++i) nonce[i] = mix(i);
    Data<int> dp(pos), out(b);
    Data<U64> dn(nonce);
    Data<Row> dr(rows);
    Data<Summary> ds(b * ranks);
    Data<std::uint8_t> df(b);
    Data<float> dt(b);
    LP lp(b, 1, 20);
    Scratch ws(vocab_reduce_shards_workspace_bytes(n, b));
    auto summaries = ds.view(DType::I64, {68, 1, b, ranks});
    auto p = dp.view(DType::I32, {b}), nc = dn.view(DType::U64, {b}),
         tok   = out.view(DType::I32, {b});
    auto flags = ranks == 1 ? df.view(DType::U8, {b}) : Tensor{};
    std::vector<float> shard(n * b);
    std::vector<std::uint16_t> packed(n * b);
    Data<float> dz(n * b);
    Data<std::uint16_t> db(n * b);
    auto logits = bf16 ? db.view(DType::BF16, {n, 1, b}) : dz.view(DType::FP32, {n, 1, b});
    for (int rank = 0; rank < ranks; ++rank) {
        for (int i = 0; i < b; ++i) {
            std::copy_n(x.begin() + i * v + rank * n, n, shard.begin() + i * n);
        }
        if (bf16) {
            std::transform(shard.begin(), shard.end(), packed.begin(),
                           common::float_to_bf16_bits_rn);
            db.set(packed);
        } else {
            dz.set(shard);
        }
        auto dst = summaries.slice(3, rank, 1);
        vocab_reduce_shards(logits, rank * n, v, dr.ptr(), {}, {}, p, nc, Purpose::Decode, {}, {},
                            dst, ws.ws, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    }
    sample_from_summaries(summaries, dr.ptr(), p, nc, Purpose::Decode, tok,
                          dt.view(DType::FP32, {b}), lp.view, {}, flags, exec);
    if (ranks == 1) {
        local_exact_tail_sample(logits, 0, v, dr.ptr(), p, nc, Purpose::Decode, {}, {}, summaries,
                                flags, tok, lp.view, exec);
    }
    const auto got     = out.get();
    const auto samples = lp.sampled.get(), top = lp.top.get(), probs = dt.get();
    const auto ids         = lp.ids.get();
    const auto summaries_h = ds.get();
    const auto tail        = df.get();
    int full_outside = 0, tail_outside = 0;
    for (int i = 0; i < b; ++i) {
        const auto& r = rows[i];
        INFO("row=" << i << " ranks=" << ranks << " v=" << v << " k=" << r.top_k << " p=" << r.top_p
                    << " min=" << r.min_p);
        const auto key = counter(r, nonce[i], pos[i], Purpose::Decode);
        Reference ref(r, std::vector<double>(x.begin() + i * v, x.begin() + (i + 1) * v));
        if (ranks == 1) {
            check_summary(summaries_h[i], r, ref);
            CHECK(summaries_h[i].draft_score == neg_inf);
            if (r.is_unclipped_stochastic()) {
                const int winner = ref.sample(r, key, false);
                CHECK(summaries_h[i].gumbel_id == winner);
                close_to(summaries_h[i].gumbel_max,
                         ref.z[winner] / r.temperature + gumbel(key, winner));
            }
            CHECK(bool(tail[i]) == (!r.is_unclipped_stochastic() && ref.support > 64));
        }
        const auto token = got[i];
        REQUIRE(token >= 0);
        REQUIRE(token < v);
        const auto expected = ref.sample(r, key, ranks > 1);
        CHECK(token == expected);
        const auto rank = std::find(ref.order.begin(), ref.order.end(), token) - ref.order.begin();
        REQUIRE(rank < ref.support);
        if (r.is_unclipped_stochastic()) {
            full_outside += rank >= 64;
        } else {
            if (ranks > 1) { CHECK(rank < 64); }
            tail_outside += rank >= 64;
        }
        if (r.flags & Row::kFlagTop1Prob) { close_to(probs[i], 1 / ref.sum); }
        if (r.flags & Row::kFlagWantLogprobs) {
            close_to(samples[i], ref.logprob(token));
            for (int j = 0; j < 20; ++j) {
                if (j < r.logprob_top_k) {
                    CHECK(ids[i * 20 + j] == ref.order[j]);
                    close_to(top[i * 20 + j], ref.logprob(ref.order[j]));
                } else {
                    CHECK(ids[i * 20 + j] == -1);
                    CHECK(top[i * 20 + j] == neg_inf);
                }
            }
        }
    }
    if (b >= 64) {
        CHECK(full_outside > 0);
        if (ranks == 1) { CHECK(tail_outside > 0); }
    }
}

TEST_CASE("Full-domain FP64 cutoffs, exact logprobs and distributed guardrail") {
    DeviceContext dev(0);
    std::vector<Row> rows(1);
    for (int k : {0, 1, 16, 20, 64, 65, 200, 1000}) {
        for (float p : {0.5f, 0.9f, 0.95f, 0.999f, 1.0f}) {
            for (float m : {0.0f, 0.05f, 0.2f}) {
                Row r;
                r.temperature   = 0.84f;
                r.top_k         = k;
                r.top_p         = p;
                r.min_p         = m;
                r.flags         = Row::kFlagWantLogprobs | Row::kFlagTop1Prob;
                r.logprob_top_k = rows.size() % 2 ? 20 : 1;
                r.seed          = mix(rows.size());
                rows.push_back(r);
            }
        }
    }
    Row flat;
    flat.temperature   = 0.73f;
    flat.flags         = Row::kFlagWantLogprobs | Row::kFlagTop1Prob;
    flat.logprob_top_k = 7;
    for (int i = 0; i < 24; ++i) {
        flat.seed  = mix(734 + i);
        flat.top_p = i % 2 ? 0.9f : 1.0f;
        rows.push_back(flat);
    }
    flat.temperature = 0;
    rows.push_back(flat);
    const int b = rows.size();
    for (bool bf16 : {false, true}) {
        const int v = bf16 ? 2048 : 1153;
        std::vector<float> x(v * b);
        for (int i = 0; i < v * (b - 25); ++i) {
            const auto u = mix(i + 319);
            x[i] = bf16 ? float(int(u % 257) - 128) / 32 : float(int(u % 65537) - 32768) / 8192;
        }
        check_samples(dev, rows, x, v, 1, bf16);
        if (bf16) {
            for (int ranks : {2, 4, 8, 16}) { check_samples(dev, rows, x, v, ranks, true); }
        }
    }
}

TEST_CASE("Tiled reduction retains 64 global ties and exact FP64 normalizers") {
    DeviceContext dev(0);
    constexpr int b = 18, v = 248320;
    std::vector<Row> rows(b);
    std::vector<float> x(b * v);
    for (int i = 0; i < b; ++i) {
        auto& r       = rows[i];
        r.temperature = i ? 0.9f : 0;
        r.top_k       = 20;
        if (i) {
            r.flags         = Row::kFlagWantLogprobs | Row::kFlagTop1Prob;
            r.logprob_top_k = 8;
        }
        for (int j = 0; j < v; ++j) {
            x[i * v + j] = i == 1 ? 0.0f : float(int(mix(i * v + j) % 256) - 128) / 16;
        }
    }
    check_samples(dev, rows, x, v, 1, true);
    // Use the same tied distribution with a full-vocabulary Gumbel race.
    // Varying the number of columns exercises the different shard partitions.
    rows[1].top_k = 0;
    rows.resize(32, rows[1]);
    x.resize(v * rows.size(), 0);
    check_samples(dev, rows, x, v, 1, true);
    rows.resize(2);
    check_samples(dev, rows, x, v, 1, true);
}

TEST_CASE("BF16 shard reductions match full-domain FP64 with mixed histories and draft prefixes") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr int v = 65544, start = 128, w = 32, b = 7, d = 5, words = (v + 31) / 32;
    constexpr auto output = Row::kFlagHasOutputPen, freq = Row::kFlagHasFreqPen,
                   rep      = Row::kFlagHasRepPen;
    const unsigned flags[b] = {0,
                               0,
                               output,
                               output | freq,
                               output | rep,
                               rep,
                               output | freq | rep | Row::kFlagWantLogprobs};
    std::vector<Row> rows(b);
    std::vector<int> drafts;
    std::vector<unsigned> bits(words), prompt(words);
    std::vector<std::uint16_t> counts(v), x(v * w * b);
    for (int j = 0; j < v; ++j) {
        if (j % 113 < 3 || j == v - 1) {
            bits[j / 32] |= 1U << (j % 32);
            counts[j] = 1 + j % 3;
        }
        if (j % 89 == 7) prompt[j / 32] |= 1U << (j % 32);
    }
    auto score = [](int j, int t) {
        if (t == 0) return 1.0;
        if (j == v - 1 || j == 7 || j < 3) return 12.0;
        if (t == 1) return double((j / 512) - 64) / 8;
        return double(int(mix(j + v * t) % 256) - 128) / 16;
    };
    for (int i = 0; i < b; ++i) {
        Row& row               = rows[i];
        row.flags              = flags[i];
        row.temperature        = i ? 0.73f : 0;
        row.top_k              = 20;
        row.penalty_slot       = 0;
        row.presence_penalty   = 0.5f;
        row.frequency_penalty  = 0.125f;
        row.repetition_penalty = 1.1f;
        for (int j : {0, 0, 7, v - 1, 9}) drafts.push_back(j + start);
        for (int t = 0; t < w; ++t)
            for (int j = 0; j < v; ++j)
                x[(i * w + t) * v + j] = common::float_to_bf16_bits_rn(float(score(j, t)));
    }
    Data<std::uint16_t> dz(x), dc(counts);
    Data<unsigned> db(bits), dp(prompt);
    Data<Row> dr(rows);
    Data<int> dd(drafts);
    Data<Summary> ds(w * b);
    ShardedPenaltyTable table{db.ptr(), dp.ptr(), dc.ptr(), start, v, words, 1, 0};
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, b * w));
    auto s = ds.view(DType::I64, {68, w, b});
    vocab_reduce_shards(dz.view(DType::BF16, {v, w, b}), start, start + v, dr.ptr(), {},
                        dd.view(DType::I32, {d, b}), {}, {}, Purpose::SpeculativeBonus, table, {},
                        s, ws.ws, exec);
    const auto result = ds.get();
    for (int i = 0; i < b; ++i) {
        auto history = counts;
        for (int t = 0; t < w; ++t) {
            INFO("row=" << i << " column=" << t);
            std::vector<double> logits(v);
            for (int j = 0; j < v; ++j) {
                double z = score(j, t);
                if ((flags[i] & rep) && (history[j] || j % 89 == 7)) {
                    const double penalty = rows[i].repetition_penalty;
                    z                    = z > 0 ? z / penalty : z * penalty;
                }
                if ((flags[i] & output) && history[j]) z -= 0.5;
                if (flags[i] & freq) z -= 0.125 * history[j];
                logits[j] = z;
            }
            const auto& rec = result[i * w + t];
            check_summary(rec, rows[i], Reference(rows[i], logits), start);
            if (t < d) {
                const int j = drafts[i * d + t] - start;
                close_to(rec.draft_score, logits[j]);
                ++history[j];
            } else {
                close_to(rec.draft_score, neg_inf);
            }
        }
    }
}

TEST_CASE("Output-only frequency and presence, prompt repetition, strided overlay and grammar") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 73, start = 32, domain = 99, b = 3, w = 4, words = 3;
    std::vector<float> x(v * b * w);
    for (int i = 0; i < int(x.size()); ++i) x[i] = float((i % v) % 13 - 6);
    std::vector<Row> rows(b);
    auto& r = rows[0];
    r.flags = Row::kFlagHasMask | Row::kFlagHasOutputPen | Row::kFlagHasFreqPen |
              Row::kFlagHasRepPen | Row::kFlagWantLogprobs;
    r.temperature          = 0.63f;
    r.top_k                = 20;
    r.presence_penalty     = 0.5f;
    r.frequency_penalty    = 0.25f;
    r.repetition_penalty   = 2;
    r.penalty_slot         = 1;
    r.mask_slot            = 1;
    r.min_tokens_remaining = 2;
    r.num_banned_tokens    = 2;
    r.banned_tokens[0]     = start + 12;
    r.banned_tokens[1]     = start + 9;
    rows[1]                = r;
    rows[1].flags &= ~Row::kFlagHasMask;
    rows[2]                      = r;
    rows[2].flags                = Row::kFlagHasRepPen;
    rows[2].min_tokens_remaining = 0;
    std::vector<int> lengths{w, 3, 2};
    std::vector<int> draft{start + 2,  start + 2,  start + 12, -1, -1,
                           start + 10, start + 9,  start + 10, -1, -1,
                           start + 2,  start + 45, start + 70, -1, -1};
    std::vector<unsigned> bits(words * 2), prompt(words * 2), mask(4 * (w + 1), ~0U);
    std::vector<std::uint16_t> counts(2 * v, 99);
    for (int id : {2, 10, 33}) {
        bits[words + id / 32] |= 1U << (id % 32);
        counts[v + id] = id;
    }
    for (int id : {1, 9, 33}) { prompt[words + id / 32] |= 1U << (id % 32); }
    mask[4 + 1] &= ~(1U << 2);
    std::fill(mask.end() - 4, mask.end(), 0);
    Data<unsigned> db(bits), dp(prompt), dm(mask);
    Data<std::uint16_t> dc(counts);
    ShardedPenaltyTable table{db.ptr(), dp.ptr(), dc.ptr(), start, v, words, 2, 0};
    ShardedGrammarMaskTable masks{dm.ptr(), 4, 0, w + 1, 0};
    Data<Row> dr(rows);
    Data<float> dz(x);
    Data<int> dl(lengths), dd(draft);
    Data<Summary> ds(w * b);
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, b * w));
    auto s       = ds.view(DType::I64, {68, w, b});
    const auto d = dd.view(DType::I32, {5, b}).slice(0, 0, w - 1);
    vocab_reduce_shards(dz.view(DType::FP32, {v, w, b}), start, domain, dr.ptr(),
                        dl.view(DType::I32, {b}), d, {}, {}, Purpose::SpeculativeBonus, table,
                        masks, s, ws.ws, exec);
    auto result = ds.get();
    for (int i = 0; i < b; ++i) {
        for (int t = 0; t < w; ++t) {
            INFO("row=" << i << " column=" << t);
            std::vector<double> logits(v, neg_inf);
            for (int j = 0; j < domain - start && t < lengths[i]; ++j) {
                const int id = start + j;
                if (i == 0 && (t == 3 || (!t && j == 2))) continue;
                if (i != 2 && t < 2 && (j == 9 || j == 12)) continue;
                double z         = x[(i * w + t) * v + j];
                const auto first = draft.begin() + 5 * i;
                int n            = std::count(first, first + t, id);
                if (j == 2 || j == 10 || j == 33) n += j;
                if (n || j == 1 || j == 9) z = z > 0 ? z / 2 : 2 * z;
                if (i != 2 && n) z -= 0.5 + 0.25 * n;
                logits[j] = z;
            }
            const auto& rec = result[i * w + t];
            check_summary(rec, rows[i], Reference(rows[i], logits), start);
            close_to(rec.draft_score, t == w - 1 ? neg_inf : logits[draft[5 * i + t] - start]);
        }
    }
}

TEST_CASE("Graph replay changes clipping and clears tail flags, dead ends and inactive rows") {
    DeviceContext dev(0);
    auto exec         = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    constexpr int v = 512, b = 4;
    std::vector<Row> rows(b);
    rows[0].flags       = Row::kFlagWantLogprobs;
    rows[0].temperature = 1;
    rows[0].top_k       = 1;
    rows[0].seed        = 16;
    rows[1].flags       = Row::kFlagHasMask;
    rows[1].mask_slot   = 0;
    rows[2].temperature = 1;
    rows[2].top_k       = 200;
    Data<Row> dr(rows);
    Data<float> dz(std::vector<float>(v * b, 0));
    Data<int> dp(std::vector<int>(b, 0)), dt(b), dl(std::vector<int>{1, 1, 0, 1});
    Data<unsigned> dm(std::vector<unsigned>(v / 32, 0));
    Data<Summary> ds(b);
    Data<std::uint8_t> df(b);
    LP lp(b, 1, 1);
    auto logits = dz.view(DType::FP32, {v, 1, b}), p = dp.view(DType::I32, {b}),
         tok = dt.view(DType::I32, {b});
    auto s = ds.view(DType::I64, {68, 1, b}), f = df.view(DType::U8, {b});
    const ShardedGrammarMaskTable masks{dm.ptr(), v / 32, 0, 1, 0};
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, b));
    cudaGraph_t graph{};
    cudaGraphExec_t instance{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    vocab_reduce_shards(logits, 0, v, dr.ptr(), {}, {}, p, {}, Purpose::Prefill, {}, masks, s,
                        ws.ws, exec);
    sample_from_summaries(s, dr.ptr(), p, {}, Purpose::Prefill, tok, {}, lp.view,
                          dl.view(DType::I32, {b}), f, exec);
    local_exact_tail_sample(logits, 0, v, dr.ptr(), p, {}, Purpose::Prefill, {}, masks, s, f, tok,
                            lp.view, exec);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
    for (int k : {1, 200, 1}) {
        rows[0].top_k = k;
        dr.set(rows);
        CUDA_CHECK(cudaGraphLaunch(instance, stream));
        const auto got   = dt.get();
        const auto flags = df.get();
        CHECK(flags == std::vector<std::uint8_t>{std::uint8_t(k == 200), 0, 0, 0});
        CHECK(got[0] == Reference(rows[0], std::vector<double>(v, 0))
                            .sample(rows[0], counter(rows[0], 0, 0, Purpose::Prefill), false));
        CHECK(got[1] == -1);
        CHECK(got[2] == 0);
        CHECK(got[3] == 0);
        close_to(lp.sampled.get()[0], -std::log(double(v)));
    }
    CUDA_CHECK(cudaGraphExecDestroy(instance));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("Sharded commit updates a live prefix once, defers peer records and saturates counts") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 35, start = 64, w = 4, b = 3;
    std::vector<unsigned> initial_bits(4);
    std::vector<std::uint16_t> initial_counts(2 * v);
    initial_counts[v + 1] = 65533;
    Data<unsigned> db(initial_bits);
    Data<std::uint16_t> dc(initial_counts);
    ShardedPenaltyTable table{db.ptr(), nullptr, dc.ptr(), start, v, 2, 2, 0};
    std::vector<Row> rows(b);
    rows[0].flags        = Row::kFlagHasRepPen;
    rows[1].flags        = Row::kFlagHasOutputPen;
    rows[0].penalty_slot = 1;
    rows[1].penalty_slot = 0;
    Data<Row> dr(rows);
    Data<int> seed(std::vector<int>{1, 1, 1, 1, 2, 2, 34});
    seed_sharded_output_penalties(seed.view(DType::I32, {7}), 1, table, exec);
    auto seeded = dc.get();
    CHECK(seeded[v + 1] == 65535);
    CHECK(seeded[v + 2] == 2);
    CHECK(seeded[v + 34] == 1);
    Data<int> dt(std::vector<int>{66, 66, 62, 67, 65, 67, 0, 0, 65, 0, 0, 0});
    Data<int> dl(std::vector<int>{1, 0, 1}), di(std::vector<int>{2, 1, 0}),
        dn(std::vector<int>{3, 2, 1});
    Data<int> last(std::vector<int>(b, -7)), col(b), acc(b), record((w + 2) * b);
    auto lt     = last.view(DType::I32, {b});
    auto commit = [&](Tensor records) {
        commit_tokens_and_penalties(dt.view(DType::I32, {w, b}), dn.view(DType::I32, {b}),
                                    di.view(DType::I32, {b}), dl.view(DType::I32, {b}), dr.ptr(),
                                    lt, table, col.view(DType::I32, {b}), acc.view(DType::I32, {b}),
                                    records, exec);
    };
    commit(record.view(DType::I32, {w + 2, b}));
    CHECK(dc.get() == seeded);
    CHECK(last.get() == std::vector<int>{65, -7, 62});
    CHECK(col.get() == std::vector<int>{2, -1, 0});
    CHECK(acc.get() == std::vector<int>{2, 0, 0});
    const auto rec = record.get();
    CHECK(rec == std::vector<int>{66, 66, 62, 67, 3, 1, 65, 67, 0, 0, 0, 0, 65, 0, 0, 0, 1, -1});
    auto peers = rec;
    peers.insert(peers.end(), {98, 65, 65, 99, 4, 0, 64, 0, 0, 0, 0, 1, 66, 0, 0, 0, 1, -1});
    Data<int> gathered(peers);
    for (bool flat : {false, true}) {
        dc.set(seeded);
        const auto records = flat ? gathered.view(DType::I32, {w + 2, b * 2})
                                  : gathered.view(DType::I32, {w + 2, b, 2});
        update_sharded_penalties_from_gathered(records, table, exec);
        auto expected = seeded;
        expected[34]  = 1;
        expected[1]   = 2;
        expected[v + 2] += 2;
        CHECK(dc.get() == expected);
        CHECK(db.get() == std::vector<unsigned>{2, 4, 6, 4});
    }
    dc.set(seeded);
    commit({});
    seeded[v + 2] += 2;
    CHECK(dc.get() == seeded);
    Data<int> single(std::vector<int>{65, 65, 68});
    commit_tokens_and_penalties(single.view(DType::I32, {b}), {}, di.view(DType::I32, {b}), {},
                                dr.ptr(), lt, table, {}, {}, {}, exec);
    seeded[1]++;
    CHECK(dc.get() == seeded);
    CHECK(last.get() == std::vector<int>{68, 65, 65});
}

TEST_CASE("Verification uses exact P for out-of-list drafts and repairs the licensed prefix") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 128, b = 9, w = 4, d = w - 1;
    std::vector<Row> rows(b);
    std::vector<int> drafts(b * w, 0), extent{3, 3, 1, 1, 1, 2, 0, 2, 0}, live(b, 1), pos(b, 75);
    std::vector<U64> nonces(b, 9);
    live[1] = 0;
    for (int i = 0; i < b; ++i) {
        auto& r         = rows[i];
        r.seed          = mix(i);
        r.flags         = Row::kFlagWantLogprobs;
        r.logprob_top_k = 3;
        if (i != 0 && i != 7) r.temperature = 0.9f;
    }
    rows[2].top_k = 1;
    rows[5].top_k = 120;
    rows[6].top_k = 2;
    rows[6].flags |= Row::kFlagRejectAtExtent;
    rows[8].flags |= Row::kFlagRejectAtExtent;
    for (int i : {2, 3, 4, 5}) drafts[w * i] = 110;
    drafts[5 * w + 1] = 123;
    drafts[7 * w + 1] = 1;
    for (int i : {2, 3, 5}) {
        while (draw01(counter(rows[i], nonces[i], pos[i], Purpose::SpeculativeAccept)) >= 1.0 / v)
            ++nonces[i];
    }
    while (draw01(counter(rows[4], nonces[4], pos[4], Purpose::SpeculativeAccept)) < 1.0 / v)
        ++nonces[4];
    Data<int> dd(drafts), dp(pos), de(extent), dl(live), dt(b * w), dc(b);
    Data<Row> dr(rows);
    Data<U64> dn(nonces);
    Data<std::uint8_t> df(w * b);
    Data<Summary> ds(w * b);
    Data<float> dz(std::vector<float>(v * w * b, 0));
    LP lp(b, w, 3);
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, b * w));
    auto p = dp.view(DType::I32, {b}), nc = dn.view(DType::U64, {b}), e = de.view(DType::I32, {b});
    auto draft  = dd.view(DType::I32, {w, b}).slice(0, 0, d);
    auto logits = dz.view(DType::FP32, {v, w, b}), s = ds.view(DType::I64, {68, w, b}),
         f   = df.view(DType::U8, {w, b});
    auto tok = dt.view(DType::I32, {w, b}), cnt = dc.view(DType::I32, {b});
    for (int k : {0, 1, 16, 20, 64}) {
        CAPTURE(k);
        std::vector<int> ids(std::max(1, k) * d * b, -1);
        std::vector<float> q(ids.size(), 0);
        if (k) {
            for (int i = 0; i < b; ++i) {
                for (int j = 0; j < d; ++j) {
                    const int base = (i * d + j) * k;
                    ids[base]      = drafts[i * w + j];
                    q[base]        = 1;
                    if (k > 1) {
                        ids[base + k - 1] = ids[base];
                        q[base + k - 1]   = 0.5f;
                        q[base]           = 0.5f;
                    }
                }
            }
        }
        Data<int> di(ids);
        Data<float> dq(q);
        const auto qi = k ? di.view(DType::I32, {k, d, b}) : Tensor{};
        const auto qp = k ? dq.view(DType::FP32, {k, d, b}) : Tensor{};
        capture_and_replay_graph(cuda_stream_of(exec), [&] {
            vocab_reduce_shards(logits, 0, v, dr.ptr(), {}, draft, p, nc, Purpose::SpeculativeBonus,
                                {}, {}, s, ws.ws, exec);
            verify_accept_from_summaries(s, dr.ptr(), draft, qi, qp, e, p, nc, tok, cnt, lp.view,
                                         dl.view(DType::I32, {b}), f, exec);
            local_exact_tail_verify(logits, 0, v, dr.ptr(), draft, qi, qp, e, p, nc, {}, {}, s, f,
                                    tok, cnt, lp.view, exec);
        });
        const auto got = dt.get(), n = dc.get();
        const auto flags = df.get();
        const auto logp  = lp.sampled.get();
        const auto top   = lp.ids.get();
        CHECK(n == std::vector<int>{4, 0, 1, 2, 1, 2, 1, 2, 1});
        CHECK(got[2 * w] == 0);
        CHECK(got[3 * w] == 110);
        CHECK(got[4 * w] != 110);
        CHECK(got[5 * w] == 110);
        CHECK(got[5 * w + 1] < 120);
        CHECK(got[7 * w + 1] == 0);
        CHECK(flags[3 * w] == 0);
        CHECK(flags[4 * w] == 1);
        CHECK(flags[5 * w] == 1);
        CHECK(flags[5 * w + 1] == 1);
        CHECK(flags[8 * w] == (k ? 1 : 0));
        if (k) {
            CHECK(got[6 * w] == 1);
            CHECK(got[8 * w] != 0);
        }
        for (int i = 0; i < b; ++i) {
            for (int j = 0; j < w; ++j) {
                const int ix = i * w + j;
                if (j < n[i]) {
                    CHECK(got[ix] >= 0);
                    CHECK(got[ix] < v);
                    close_to(logp[ix], -std::log(double(v)));
                    CHECK(top[ix * 3 + 2] == 2);
                } else {
                    CHECK(got[ix] == 0);
                    CHECK(top[ix * 3] == -1);
                    CHECK(logp[ix] == neg_inf);
                }
            }
        }
    }
}

TEST_CASE(
    "A definitive rejection clears unreachable tails and a provisional rejection retains them") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 192, b = 2, w = 2;
    Row row{};
    row.temperature = 1;
    row.top_p       = 0.9f;
    std::vector<float> x(v * w * b, 0);
    x[0] = 30; // Only the first column of the first row is fully resolved in the summary.
    Data<float> dz(x);
    Data<Row> rows(std::vector<Row>(b, row));
    Data<int> dd(std::vector<int>(b, 127)), de(std::vector<int>(b, 1)), dp(std::vector<int>(b, 0));
    Data<Summary> ds(w * b);
    Data<int> dt(w * b), dc(b);
    Data<std::uint8_t> df(w * b);
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, w * b));
    auto s = ds.view(DType::I64, {68, w, b}), p = dp.view(DType::I32, {b}),
         draft = dd.view(DType::I32, {1, b});
    auto tok = dt.view(DType::I32, {w, b}), counts = dc.view(DType::I32, {b});
    vocab_reduce_shards(dz.view(DType::FP32, {v, w, b}), 0, v, rows.ptr(), {}, draft, p, {},
                        Purpose::SpeculativeBonus, {}, {}, s, ws.ws, exec);
    verify_accept_from_summaries(s, rows.ptr(), draft, {}, {}, de.view(DType::I32, {b}), p, {}, tok,
                                 counts, {}, {}, df.view(DType::U8, {w, b}), exec);
    CHECK(dc.get() == std::vector<int>{1, 1});
    CHECK(dt.get()[0] == 0);
    CHECK(df.get() == std::vector<std::uint8_t>{0, 0, 1, 1});
}

TEST_CASE("Lossless MTP, DFlash and Markov rejection sampling against analytic target") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int b = 16384, v = 4;
    const std::vector<float> x{1.0f, 0.5f, 0.0f, -0.5f};
    Row row;
    row.seed        = 42;
    row.temperature = 0.78f;
    row.top_k       = v;
    Reference ref(row, {1, 0.5, 0, -0.5});
    Data<Row> dr(std::vector<Row>(b, row));
    std::vector<U64> nonce(b);
    std::iota(nonce.begin(), nonce.end(), 0x100000000ULL);
    Data<U64> dn(nonce);
    Data<int> dp(std::vector<int>(b, 17)), de(std::vector<int>(b, 1)), dt(2 * b), dc(b);
    // Every trial has the same target. Replicate one real GPU summary, changing only
    // the observed draft score. Nonces separate trials at identical logical positions.
    Data<float> dz(x);
    Data<Summary> one(1);
    auto single = one.view(DType::I64, {68, 1, 1});
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, 1));
    vocab_reduce_shards(dz.view(DType::FP32, {v, 1, 1}), 0, v, dr.ptr(), {}, {}, {}, {},
                        Purpose::SpeculativeBonus, {}, {}, single, ws.ws, exec);
    std::vector<Summary> summaries(b * 2, one.get()[0]);
    for (int k : {0, 16, 20}) {
        CAPTURE(k);
        std::vector<int> drafts(b), ids(std::max(1, k) * b, -1);
        std::vector<float> q(ids.size(), 0);
        constexpr double proposal[]{0.125, 0.125, 0.5, 0.25};
        std::mt19937 rng(1234 + k);
        std::discrete_distribution<int> dist(std::begin(proposal), std::end(proposal));
        for (int i = 0; i < b; ++i) {
            drafts[i]                    = k ? dist(rng) : 0;
            summaries[i * 2].draft_score = x[drafts[i]];
            if (k) {
                for (int j = 0; j < v; ++j) {
                    ids[i * k + j] = j;
                    q[i * k + j]   = float(proposal[j]);
                }
            }
        }
        Data<Summary> ds(summaries);
        Data<int> dd(drafts), di(ids);
        Data<float> dq(q);
        auto tok = dt.view(DType::I32, {2, b}), cnt = dc.view(DType::I32, {b});
        verify_accept_from_summaries(
            ds.view(DType::I64, {68, 2, b}), dr.ptr(), dd.view(DType::I32, {1, b}),
            k ? di.view(DType::I32, {k, 1, b}) : Tensor{},
            k ? dq.view(DType::FP32, {k, 1, b}) : Tensor{}, de.view(DType::I32, {b}),
            dp.view(DType::I32, {b}), dn.view(DType::U64, {b}), tok, cnt, {}, {}, {}, exec);
        const auto got = dt.get(), n = dc.get();
        int observed[v]{}, bad       = 0;
        for (int i = 0; i < b; ++i) {
            const int token = got[2 * i];
            REQUIRE(token >= 0);
            REQUIRE(token < v);
            ++observed[token];
            const double p    = ref.weight[drafts[i]] / ref.sum;
            const double mass = k ? proposal[drafts[i]] : 1;
            const bool accepted =
                draw01(counter(row, nonce[i], 17, Purpose::SpeculativeAccept)) * mass < p;
            bad += (n[i] != 1 + int(accepted)) || (accepted && token != drafts[i]);
        }
        CHECK(bad == 0);
        double chi2 = 0;
        for (int i = 0; i < v; ++i) {
            const auto mean = b * ref.weight[i] / ref.sum;
            chi2 += std::pow(observed[i] - mean, 2) / mean;
        }
        CHECK(chi2 < 21.11); // df=3, upper tail 0.0001
    }
}

TEST_CASE("Pointer-free Markov projection, mask resolution and proposal probabilities") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 512, rank = 256, b = 2, k = 20, words = v / 32;
    auto head  = make_test_weight(dev, QType::BF16, v, rank, 682);
    auto table = make_test_weight(dev, QType::BF16, v, rank, 572);
    memset_sync(head.dev_buf.data(), 0, head.dev_buf.size());
    Data<std::uint16_t> embed(std::vector<std::uint16_t>(rank * b, 0));
    std::vector<Row> rows(b);
    rows[0].temperature          = 0.8f;
    rows[0].top_k                = 3;
    rows[0].mask_slot            = 1;
    rows[0].flags                = Row::kFlagHasMask | Row::kFlagHasOutputPen;
    rows[0].presence_penalty     = 2;
    rows[0].frequency_penalty    = 3; // Disabled fields must not affect Q.
    rows[0].repetition_penalty   = 4;
    rows[1].presence_penalty     = 3;
    rows[1].frequency_penalty    = 3;
    rows[1].repetition_penalty   = 3;
    rows[0].min_tokens_remaining = 2;
    rows[0].num_banned_tokens    = 1;
    rows[0].banned_tokens[0]     = 9;
    std::vector<unsigned> mask(words * 3);
    mask[2 * words] = (1U << 3) | (1U << 5) | (1U << 7) | (1U << 9);
    std::vector<float> logits(v * b);
    for (int i = 0; i < v * b; ++i) logits[i] = float(i % v) / 2;
    Data<float> dz(logits), dq(b * k * 2);
    Data<Row> dr(rows);
    Data<unsigned> dm(mask);
    Data<int> dd(std::vector<int>{7, 0, v - 1, 0}), di(k * 2 * b), dp(std::vector<int>{0, 1});
    Data<U64> keys(k * b);
    auto x = dz.view(DType::FP32, {v, b}), e = embed.view(DType::BF16, {rank, b}),
         p = dp.view(DType::I32, {b});
    auto d = dd.view(DType::I32, {2, b}), dst = keys.view(DType::I64, {k, 1, b});
    auto ids = di.view(DType::I32, {k, 2, b}), q = dq.view(DType::FP32, {k, 2, b});
    const auto fmt = CandidateFormat::Keys;
    Scratch ws(markov_logits_candidates_workspace_capacity_bytes(v, b, k, fmt));
    const ShardedGrammarMaskTable masks{dm.ptr(), words, 0, 3, 0};
    for (bool fused : {false, true}) {
        capture_and_replay_graph(cuda_stream_of(exec), [&] {
            if (fused) {
                markov_logits_candidates(x, p, table.weight, head.weight, 0, v, dr.ptr(), masks, d,
                                         1, {}, fmt, dst, &e, ws.ws, exec);
            } else {
                markov_logits_candidates(x, e, head.weight, 0, v, dr.ptr(), masks, d, 1, {}, fmt,
                                         dst, ws.ws, exec);
            }
            sample_proposal_candidates(dst, fmt, dr.ptr(), p, {}, 1, {}, d, ids, q, {}, exec);
        });
        const auto proposals = di.get();
        const auto probs     = dq.get();
        const double m       = std::exp(-1.0 / 0.8);
        CHECK(proposals[k] == 5);
        CHECK(proposals[k + 1] == 3);
        CHECK(proposals[k + 2] == 7);
        CHECK(proposals[k + 3] == -1);
        close_to(probs[k], 1 / (1 + 2 * m));
        close_to(probs[k + 1], m / (1 + 2 * m));
        CHECK(dd.get()[3] == v - 1);
    }
}

TEST_CASE("Pointer-free candidate selector emits conditional probabilities from both input forms") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 64, h = 256, n = 16;
    auto pred = make_test_weight(dev, QType::BF16, v, h, 841);
    auto succ = make_test_weight(dev, QType::BF16, v, h, 781);
    std::vector<int> ids(n);
    std::vector<float> scores(n);
    std::vector<U64> keys(n);
    for (int i = 0; i < n; ++i) {
        ids[i]    = n - i;
        scores[i] = -0.125f * i;
        keys[i]   = pack_candidate_order_key(scores[i], ids[i]);
    }
    Row row;
    row.temperature = 0.5f;
    row.seed        = 112;
    Data<Row> dr(std::vector<Row>{row});
    Data<std::uint16_t> dz(std::vector<std::uint16_t>(h, 0));
    Data<int> di(ids), dm(n), dd(1), dp(std::vector<int>{2});
    Data<U64> dk(keys);
    Data<float> du(scores), dq(n), dc(1);
    auto p = dp.view(DType::I32, {1}), z = dz.view(DType::BF16, {h, 1, 1}),
         input = di.view(DType::I32, {n, 1, 1});
    auto d = dd.view(DType::I32, {1, 1}), m = dm.view(DType::I32, {n, 1, 1}),
         q = dq.view(DType::FP32, {n, 1, 1});
    auto u = du.view(DType::FP32, {n, 1, 1}), g = dk.view(DType::I64, {n, 1, 1, 1}),
         c = dc.view(DType::FP32, {1, 1});
    for (bool gathered : {false, true}) {
        Scratch ws(candidate_selector_path_workspace_capacity_bytes(
            gathered ? CandidateSelectorInput::GatheredKeys : CandidateSelectorInput::Candidates, 1,
            1, 1, 1));
        for (bool conf : {false, true}) {
            if (gathered && conf)
                candidate_selector_path(g, z, p, pred.weight, succ.weight, v, p, dr.ptr(), m, d, q,
                                        c, {}, ws.ws, exec);
            else if (gathered)
                candidate_selector_path(g, z, p, pred.weight, succ.weight, v, p, dr.ptr(), m, d, q,
                                        {}, ws.ws, exec);
            else if (conf)
                candidate_selector_path(input, u, z, p, pred.weight, succ.weight, v, p, dr.ptr(), d,
                                        q, c, {}, ws.ws, exec);
            else
                candidate_selector_path(input, u, z, p, pred.weight, succ.weight, v, p, dr.ptr(), d,
                                        q, {}, ws.ws, exec);
            const auto probs = dq.get();
            if (gathered) CHECK(dm.get() == ids);
            double sum = 0;
            for (float score : scores) sum += std::exp(2.0 * score);
            for (int i = 0; i < n; ++i) close_to(probs[i], std::exp(2.0 * scores[i]) / sum);
            if (conf) close_to(dc.get()[0], 1 / sum);
        }
    }
}

TEST_CASE("Distributed verification keeps full acceptance and guards the correction support") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 128, b = 5, w = 2, k = 64;
    std::vector<Row> rows(b);
    for (auto& r : rows) {
        r.temperature   = 1;
        r.flags         = Row::kFlagWantLogprobs;
        r.logprob_top_k = 2;
    }
    rows[2].top_k = 1000;
    rows[3].top_k = 20;
    rows[4].flags |= Row::kFlagRejectAtExtent;
    std::vector<int> drafts{121, 0, 120, 120, 0}, ids(k * b, -1);
    std::vector<float> probs(k * b, 0);
    std::vector<U64> nonces(b, 0);
    for (int i = 0; i < b; ++i) {
        const int n = i == 1 || i == 4 ? k : 1;
        for (int j = 0; j < n; ++j) {
            ids[i * k + j]   = n == 1 ? drafts[i] : j;
            probs[i * k + j] = 1.0f / n;
        }
    }
    while (draw01(counter(rows[0], nonces[0], 0, Purpose::SpeculativeAccept)) >= 1.0 / v)
        ++nonces[0];
    nonces[2] = nonces[3] = nonces[0];
    const Reference ref(rows[0], std::vector<double>(v, 0));
    auto winner = [&](int i, int t) {
        return ref.sample(rows[i], counter(rows[i], nonces[i], t, Purpose::SpeculativeBonus),
                          false);
    };
    while (draw01(counter(rows[1], nonces[1], 0, Purpose::SpeculativeAccept)) < 0.5 ||
           winner(1, 0) < 64)
        ++nonces[1];
    while (winner(4, 0) >= 64) ++nonces[4];
    Data<Row> dr(rows);
    Data<U64> dn(nonces);
    Data<int> dt(b * w), dc(b), di(ids), dd(drafts), de(std::vector<int>{1, 1, 1, 1, 0}),
        dp(std::vector<int>(b, 0));
    Data<float> dq(probs);
    auto pos = dp.view(DType::I32, {b}), nonce = dn.view(DType::U64, {b}),
         draft = dd.view(DType::I32, {1, b});
    auto tok = dt.view(DType::I32, {w, b}), cnt = dc.view(DType::I32, {b});
    LP lp(b, w, 2);
    for (int ranks : {1, 2, 4, 8, 16}) {
        CAPTURE(ranks);
        const int n = v / ranks;
        Data<Summary> ds(b * w * ranks);
        Data<float> dz(std::vector<float>(b * w * n, 0));
        Scratch ws(vocab_reduce_shards_workspace_bytes(n, b * w));
        auto summaries = ds.view(DType::I64, {68, w, b, ranks});
        for (int i = 0; i < ranks; ++i) {
            auto dst = summaries.slice(3, i, 1);
            vocab_reduce_shards(dz.view(DType::FP32, {n, w, b}), i * n, v, dr.ptr(), {}, draft, pos,
                                nonce, Purpose::SpeculativeBonus, {}, {}, dst, ws.ws, exec);
        }
        verify_accept_from_summaries(summaries, dr.ptr(), draft, di.view(DType::I32, {k, 1, b}),
                                     dq.view(DType::FP32, {k, 1, b}), de.view(DType::I32, {b}), pos,
                                     nonce, tok, cnt, lp.view, {}, {}, exec);
        const auto out = dt.get();
        CHECK(dc.get() == std::vector<int>{2, 1, 1, 1, 1});
        CHECK(out[0] == 121);
        CHECK(out[1] == winner(0, 1));
        CHECK(out[2] == winner(1, 0));
        CHECK(out[4] >= 0);
        CHECK(out[4] < 64);
        CHECK(out[6] >= 0);
        CHECK(out[6] < 20);
        CHECK(out[8] >= 0);
        CHECK(out[8] < 64);
        auto prob = lp.sampled.get();
        for (int i = 0; i < b; ++i) close_to(prob[2 * i], -std::log(double(v)));
    }
}

TEST_CASE("Local residual samples reach the full target beyond rank 64") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 128, b = 4096, w = 2, k = 16;
    std::vector<Row> rows(b);
    std::vector<int> drafts(b), ids(k * b, -1);
    std::vector<float> proposal(k * b, 0);
    std::mt19937 rng(9182);
    for (int i = 0; i < b; ++i) {
        rows[i].temperature = 0.7f;
        rows[i].seed        = mix(i);
        ids[i * k]          = 7;
        ids[i * k + 1]      = 98;
        proposal[i * k]     = 0.25f;
        proposal[i * k + 1] = 0.75f;
        drafts[i]           = rng() % 4 ? 98 : 7;
    }
    Data<Row> dr(rows);
    Data<int> dt(b * w), dc(b), di(ids), dd(drafts), de(std::vector<int>(b, 1)),
        dp(std::vector<int>(b, 0));
    Data<std::uint8_t> df(b * w);
    Data<float> dq(proposal), dz(std::vector<float>(v * b * w, 0));
    Data<Summary> ds(b * w);
    auto pos = dp.view(DType::I32, {b}), draft = dd.view(DType::I32, {1, b}),
         extent = de.view(DType::I32, {b});
    auto tok = dt.view(DType::I32, {w, b}), cnt = dc.view(DType::I32, {b}),
         flags = df.view(DType::U8, {w, b});
    auto qids = di.view(DType::I32, {k, 1, b}), q = dq.view(DType::FP32, {k, 1, b});
    auto x = dz.view(DType::FP32, {v, w, b}), s = ds.view(DType::I64, {68, w, b});
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, b * w));
    for (int cap : {0, 100}) {
        CAPTURE(cap);
        for (auto& r : rows) r.top_k = cap;
        dr.set(rows);
        vocab_reduce_shards(x, 0, v, dr.ptr(), {}, draft, pos, {}, Purpose::SpeculativeBonus, {},
                            {}, s, ws.ws, exec);
        verify_accept_from_summaries(s, dr.ptr(), draft, qids, q, extent, pos, {}, tok, cnt, {}, {},
                                     flags, exec);
        local_exact_tail_verify(x, 0, v, dr.ptr(), draft, qids, q, extent, pos, {}, {}, {}, s,
                                flags, tok, cnt, {}, exec);
        auto got = dt.get(), n = dc.get();
        const int support = cap ? cap : v;
        int bins[4]{};
        for (int i = 0; i < b; ++i) {
            const int id = got[2 * i];
            REQUIRE(id >= 0);
            REQUIRE(id < support);
            ++bins[4 * id / support];
            if (n[i] == 1) {
                CHECK(id != 7);
                CHECK(id != 98);
            } else {
                CHECK(id == drafts[i]);
            }
        }
        double chi2 = 0;
        for (int hits : bins) chi2 += std::pow(hits - b / 4.0, 2) / (b / 4.0);
        CHECK(chi2 < 21.11);
    }
}

TEST_CASE("Maximum speculative width handles a complete accepted prefix") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int w = 32, v = 41;
    std::vector<float> x(v * w);
    std::vector<int> drafts(w - 1);
    std::iota(drafts.begin(), drafts.end(), 0);
    for (int i = 0; i < w; ++i) x[i * v + i] = 12;
    Data<float> dz(x);
    Data<Row> dr(std::vector<Row>(1));
    Data<int> dd(drafts), de(std::vector<int>{w - 1}), pos(std::vector<int>{15}), dt(w), dc(1);
    Data<std::uint8_t> df(w);
    Data<Summary> ds(w);
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, w));
    auto logits = dz.view(DType::FP32, {v, w, 1}), s = ds.view(DType::I64, {68, w, 1});
    auto p = pos.view(DType::I32, {1}), d = dd.view(DType::I32, {w - 1, 1}),
         e     = de.view(DType::I32, {1});
    auto flags = df.view(DType::U8, {w, 1}), tok = dt.view(DType::I32, {w, 1}),
         cnt = dc.view(DType::I32, {1});
    vocab_reduce_shards(logits, 0, v, dr.ptr(), {}, d, p, {}, Purpose::SpeculativeBonus, {}, {}, s,
                        ws.ws, exec);
    verify_accept_from_summaries(s, dr.ptr(), d, {}, {}, e, p, {}, tok, cnt, {}, {}, flags, exec);
    local_exact_tail_verify(logits, 0, v, dr.ptr(), d, {}, {}, e, p, {}, {}, {}, s, flags, tok, cnt,
                            {}, exec);
    drafts.push_back(w - 1);
    CHECK(dt.get() == drafts);
    CHECK(dc.get()[0] == w);
    CHECK(df.get() == std::vector<std::uint8_t>(w, 0));
}

TEST_CASE("Tail cutoff rescans the masked and penalized score, including a non-word-aligned end") {
    DeviceContext dev(0);
    auto exec       = dev.compute_view();
    constexpr int v = 8200, domain = 8197, b = 4, words = (v + 31) / 32;
    std::vector<Row> rows(b);
    std::vector<float> x(v * b);
    std::vector<unsigned> mask(words * b), prompt(words), bits(words);
    std::vector<std::uint16_t> counts(v);
    for (int j = 0; j < v; ++j) {
        if (j % 13 == 0) prompt[j / 32] |= 1U << (j % 32);
        if (j % 7 == 0) {
            bits[j / 32] |= 1U << (j % 32);
            counts[j] = 3;
        }
    }
    for (int i = 0; i < b; ++i) {
        auto& r = rows[i];
        r.flags = Row::kFlagHasOutputPen | Row::kFlagHasFreqPen | Row::kFlagHasRepPen |
                  Row::kFlagHasMask | Row::kFlagWantLogprobs;
        r.penalty_slot         = 0;
        r.mask_slot            = i;
        r.presence_penalty     = 0.25f;
        r.frequency_penalty    = 0.125f;
        r.repetition_penalty   = 2;
        r.temperature          = 0.8f;
        r.top_p                = i % 2 ? 1 : 0.5f;
        r.top_k                = i % 2 ? 200 : 0;
        r.min_p                = i < 2 ? 0.2f : 0;
        r.seed                 = mix(i);
        r.banned_tokens[0]     = 17;
        r.min_tokens_remaining = 1;
        r.num_banned_tokens    = 1;
        r.logprob_top_k        = 3;
        for (int j = 0; j < v; ++j) {
            if ((i + j) % 5) mask[i * words + j / 32] |= 1U << (j % 32);
            x[i * v + j] = j >= domain ? 100.0f : float(int(mix(i * v + j) % 129) - 64) / 64;
        }
    }
    Data<Row> dr(rows);
    Data<unsigned> db(bits), dp(prompt), dm(mask);
    Data<std::uint16_t> dc(counts);
    ShardedPenaltyTable table{db.ptr(), dp.ptr(), dc.ptr(), 0, v, words, 1, 0};
    ShardedGrammarMaskTable masks{dm.ptr(), words, 0, b, 0};
    Data<int> dt(b), pos(std::vector<int>(b, 2));
    Data<std::uint8_t> df(b);
    Data<Summary> ds(b);
    Data<float> dz(x);
    auto p = pos.view(DType::I32, {b}), tok = dt.view(DType::I32, {b}),
         flags  = df.view(DType::U8, {b});
    auto logits = dz.view(DType::FP32, {v, 1, b}), s = ds.view(DType::I64, {68, 1, b});
    LP lp(b, 1, 3);
    Scratch ws(vocab_reduce_shards_workspace_bytes(v, b));
    vocab_reduce_shards(logits, 0, domain, dr.ptr(), {}, {}, p, {}, Purpose::Decode, table, masks,
                        s, ws.ws, exec);
    sample_from_summaries(s, dr.ptr(), p, {}, Purpose::Decode, tok, {}, lp.view, {}, flags, exec);
    local_exact_tail_sample(logits, 0, domain, dr.ptr(), p, {}, Purpose::Decode, table, masks, s,
                            flags, tok, lp.view, exec);
    const auto got = dt.get();
    const auto sum = ds.get();
    CHECK(df.get() == std::vector<std::uint8_t>(b, 1));
    const auto score = lp.sampled.get();
    for (int i = 0; i < b; ++i) {
        std::vector<double> z(v, neg_inf);
        for (int j = 0; j < domain; ++j) {
            if (j == 17 || (i + j) % 5 == 0) continue;
            z[j] = x[i * v + j];
            if (j % 7 == 0 || j % 13 == 0) z[j] = z[j] > 0 ? z[j] / 2 : 2 * z[j];
            if (j % 7 == 0) z[j] -= 0.625;
        }
        const auto& r = rows[i];
        const Reference ref(r, z);
        check_summary(sum[i], r, ref);
        REQUIRE(got[i] == ref.sample(r, counter(r, 0, 2, Purpose::Decode), false));
        close_to(score[i], ref.logprob(got[i]));
    }
}
} // namespace
