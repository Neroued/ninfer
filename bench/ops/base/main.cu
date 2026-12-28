#include "../common/bench_harness.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/kv_cache.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/reduction.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"
#include "common/testing/linear/weight_factory.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <optional>
#include <vector>

#ifdef NINFER_BENCH_DGC
#include "dgc.cuh"
#endif

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::bench;
using namespace ninfer::ops::test_util;

namespace {

void print_row(const char* family, const char* name, const char* shape, double bytes_moved,
               const TimingStats& s, const HardwareRoofline& rf, CacheProtocol cache,
               AuditSummary& audit) {
    const auto chk = evaluate_roofline_check(rf, s, WorkloadModel::total_io(bytes_moved), cache);
    audit.record(chk);
    const char* flag = chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "";
    if (rf.sustained_read_gbs > 0.0) {
        const double pct = 100.0 * chk.eff_bw_gbs / rf.sustained_read_gbs;
        std::printf("%-14s %-34s %-22s %8.2f us  %8.2f us  %8.2f us  %7.1f GB/s (%5.1f%%)%s\n",
                    family, name, shape, s.median_us, s.min_us, s.p95_us, chk.eff_bw_gbs, pct,
                    flag);
    } else {
        std::printf("%-14s %-34s %-22s %8.2f us  %8.2f us  %8.2f us  %7.1f GB/s (  N/A)%s\n",
                    family, name, shape, s.median_us, s.min_us, s.p95_us, chk.eff_bw_gbs, flag);
    }
}

std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) & ~(a - 1); }

// The candidate grid is deterministic so graph replay walks the same token rows.
void bench_selector(const DeviceContext& dev, bool dense, const MeasureConfig& cfg,
                    int rows, int domain, bool match_v1_bf16_opt,
                    const L2FlushContext& flush, const HardwareRoofline& rf, AuditSummary& audit) {
    constexpr int rank = 256, candidates = 16;
    constexpr int max_batch = 64, max_steps = 15;
    constexpr int columns = max_batch * max_steps;
    const auto exec = dev.compute_view();
    const int device = dev.device_id();
    auto upload = [&](const auto& values) {
        DeviceBuffer data(device, values.size() * sizeof(values[0]));
        CUDA_CHECK(cudaMemcpy(data.data(), values.data(), data.size(), cudaMemcpyHostToDevice));
        return data;
    };
    std::vector<int> ids(candidates * columns), anchors(max_batch), positions(max_batch);
    std::vector<float> unary(ids.size());
    std::vector<SamplingRowDesc> configs(max_batch);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = (i * 7919ULL + 17ULL) % domain;
        unary[i] = uniform_f32(i, 205, -1.0F, 1.0F);
    }
    for (int b = 0; b < max_batch; ++b) {
        anchors[b] = (220000 + b * 131) % domain;
        positions[b] = 4096 + b * 97;
        configs[b].temperature = 0.8F;
        configs[b].seed = 20260905ULL + b;
    }
    auto di = upload(ids), da = upload(anchors), dp = upload(positions), du = upload(unary);
    auto dc = upload(configs), dl = upload(std::vector<int>(max_batch, 1));
    DeviceBuffer dh(device, rank * columns * 2), dd(device, columns * 4),
        dq(device, columns * candidates * 4), df(device, columns * 4);
    fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
        reinterpret_cast<__nv_bfloat16*>(dh.data()), rank * columns, 101, -0.5F, 0.5F);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    const auto cap = candidate_selector_path_workspace_capacity_bytes(
        CandidateSelectorInput::Candidates, 1, max_steps, 1, max_batch);
    DeviceBuffer scratch(device, std::max<std::size_t>(cap, 256));
    WorkspaceArena ws(scratch.span());
    std::printf("format,K,B,median_us,min_us,p95_us,logical_GBs,roof_pct\n");
    for (auto qt : {QType::Q8_G32_FP16, QType::BF16}) {
        auto pred = make_test_weight(dev, qt, rows, rank, 201, 0.05F, false);
        auto succ = make_test_weight(dev, qt, rows, rank, 203, 0.05F, false);
        for (int k = 1; k <= max_steps; ++k) {
            if (!dense && k != 4 && k != 8 && k != 15) { continue; }
            for (int b = 1; b <= max_batch; ++b) {
                if (!dense && b != 1 && b != 8 && b != 32 && b != 64) { continue; }
                Tensor input(di.span(), DType::I32, {candidates, k, b});
                Tensor scores(du.span(), DType::FP32, {candidates, k, b});
                Tensor hidden(dh.span(), DType::BF16, {rank, k, b});
                Tensor anchor(da.span(), DType::I32, {b}), pos(dp.span(), DType::I32, {b});
                Tensor drafts(dd.span(), DType::I32, {k, b}), conf(df.span(), DType::FP32, {k, b});
                Tensor live(dl.span(), DType::I32, {b}), q(dq.span(), DType::FP32, {candidates, k, b});
                const bool omit_opt = match_v1_bf16_opt && (qt == QType::BF16);
                Tensor opt_live     = omit_opt ? Tensor{} : live;
                auto launch_sel = [&] {
                    if (omit_opt) {
                        candidate_selector_path(input, scores, hidden, anchor, pred.weight,
                                                    succ.weight, domain, pos,
                                                    reinterpret_cast<const SamplingRowDesc*>(dc.data()),
                                                    drafts, q, opt_live, ws, exec);
                    } else {
                        candidate_selector_path(input, scores, hidden, anchor, pred.weight,
                                                    succ.weight, domain, pos,
                                                    reinterpret_cast<const SamplingRowDesc*>(dc.data()),
                                                    drafts, q, conf, opt_live, ws, exec);
                    }
                };
                const auto st = measure_op(dev, cfg, flush, launch_sel);
                // Per step: 17 codebook rows, hidden, IDs/unary/q, draft and confidence.
                // Per sequence: anchor, position, live flag, temperature and seed.
                const double row_bytes = qt == QType::BF16 ? 2 * rank : rank + 2 * (rank / 32);
                const double step_bytes = (candidates + 1) * row_bytes + rank * 2 +
                                          candidates * 12 + (omit_opt ? 4 : 8);
                const double bytes = b * ((omit_opt ? 20 : 24) + k * step_bytes);
                const auto chk = evaluate_roofline_check(
                    rf, st, WorkloadModel::total_io(bytes, 0.0, 0.0, /*intra_call_reuse=*/true),
                    cfg.cache);
                audit.record(chk);
                std::printf("%s,%d,%d,%.3f,%.3f,%.3f,%.2f,%.2f\n",
                            qt == QType::BF16 ? "BF16" : "Q8", k, b, st.median_us, st.min_us,
                            st.p95_us, chk.eff_bw_gbs, 100.0 * chk.eff_bw_gbs / rf.sustained_read_gbs);
            }
        }
    }
}

void bench_dspark(const DeviceContext& dev, const MeasureConfig& cfg, L2FlushContext& flush,
                  const HardwareRoofline& rf, AuditSummary& audit, int rows, int batch) {
    const auto exec = dev.compute_view();
    const int id    = dev.device_id();
    auto upload     = [&](const auto& v) {
        DeviceBuffer buf(id, v.size() * sizeof(v[0]));
        buf.copy_from_host(v.data(), buf.size());
        return buf;
    };
    auto bf16 = [&](int count, int seed) {
        DeviceBuffer buf(id, count * 2);
        fill_bf16_uniform_kernel<<<1024, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(buf.data()), count, seed, -0.25F, 0.25F);
        return buf;
    };
    std::printf("op,V,B,read_B,write_B,flops,workspace_B,median_us,min_us,p95_us,mandatory_GBs,"
                "logical_GBs,TFLOPs\n");
    auto run = [&](const char* op, int v, int b, WorkloadModel work, std::size_t scratch, auto fn) {
        flush.wake_clocks(dev);
        auto s   = measure_op(dev, cfg, flush, fn);
        auto chk = evaluate_roofline_check(rf, s, work, cfg.cache);
        audit.record(chk);
        const double mandatory = work.read_bytes + std::max(0., work.write_bytes - rf.l2_bytes);
        std::printf("%s,%d,%d,%.0f,%.0f,%.0f,%zu,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f\n", op, v, b,
                    work.read_bytes, work.write_bytes, work.flops, scratch, s.median_us, s.min_us,
                    s.p95_us, mandatory / (1e3 * s.median_us), chk.eff_bw_gbs, chk.eff_tflops);
    };
    constexpr int h = 5120, rank = 256, k = kMarkovProposalCandidates, d = 5, w = d + 1, ranks = 2;
    std::vector<SamplingRowDesc> configs(64);
    for (int i = 0; i < 64; ++i) {
        configs[i].temperature = 0.8F;
        configs[i].top_k       = k;
        configs[i].seed        = 181 + i;
    }
    auto dc            = upload(configs);
    const auto* params = reinterpret_cast<const SamplingRowDesc*>(dc.data());
    for (int v : {64640, 129280}) {
        if (rows && rows != v) continue;
        auto head = make_test_weight(dev, QType::BF16, v, rank, 261, 0.1F, false);
        auto x = bf16(v * 64, 262), e = bf16(rank * 64, 263);
        DeviceBuffer o(id, 64 * (k + 1) * 8);
        constexpr auto fmt = CandidateFormat::KeysWithLse;
        DeviceBuffer buf(id, markov_logits_candidates_workspace_capacity_bytes(v, 64, k, fmt));
        WorkspaceArena ws(buf.span());
        for (int b : {1, 2, 4, 8, 16, 32, 64}) {
            if (batch && b != batch) continue;
            Tensor base(x.span(), DType::BF16, {v, b}), emb(e.span(), DType::BF16, {rank, b});
            Tensor out(o.span(), DType::I64, {k + 1, 1, b});
            run("markov", v, b,
                {2. * (v * rank + (v + rank) * b) + b * sizeof(SamplingRowDesc), 8. * (k + 1) * b,
                 2. * b * v * rank, rf.bf16_f32_tflops},
                markov_logits_candidates_workspace_capacity_bytes(v, b, k, fmt), [&] {
                    markov_logits_candidates(base, emb, head.weight, 0, 129280, params, {}, {}, 0,
                                             {}, fmt, out, ws, exec);
                });
        }
    }
    if (rows > 0) return;
    for (int b : {1, 4, 8, 32, 64}) {
        if (batch && b != batch) continue;
        const int n = d * b;
        auto x = bf16(n * h, 264), e = bf16(n * rank, 265);
        std::vector<float> proj(h + rank);
        for (int i = 0; i < h + rank; ++i) proj[i] = uniform_f32(i, 266, -0.125F, 0.125F);
        auto p = upload(proj);
        DeviceBuffer o(id, n * 4);
        Tensor hidden(x.span(), DType::BF16, {h, d, b}), emb(e.span(), DType::BF16, {rank, d, b});
        Tensor weights(p.span(), DType::FP32, {h + rank}), out(o.span(), DType::FP32, {d, b});
        run("confidence", 0, b, {(2. * n + 4) * (h + rank), 4. * n, 2. * n * (h + rank)}, 0,
            [&] { markov_confidence_head(hidden, emb, weights, out, exec); });
    }
    for (int b : {1, 8, 32, 64}) {
        if (batch && b != batch) continue;
        std::vector<ShardSummary> summaries(w * b * ranks);
        std::vector<std::uint64_t> nonces(b);
        std::vector<int> drafts(d * b), ids(k * d * b);
        for (int i = 0; i < k * d * b; ++i) ids[i] = i % k;
        for (int i = 0; i < d * b; ++i) drafts[i] = splitmix64(277 + i) % k;
        for (int i = 0; i < b; ++i) nonces[i] = splitmix64(278 + i);
        for (int r = 0; r < ranks; ++r) {
            for (int col = 0; col < w * b; ++col) {
                auto& rec         = summaries[r * w * b + col];
                rec.max_temp      = -.12F * r / .8F;
                rec.draft_score   = -INFINITY;
                rec.allowed_count = k;
                for (int j = 0; j < k; ++j) {
                    const int tok = j * ranks + r;
                    rec.keys[j]   = pack_candidate_order_key(-.12F * tok, tok);
                    rec.sum_temp += std::exp(-.12F * (tok - r) / .8F);
                    if (col % w < d && drafts[(col / w) * d + col % w] == tok)
                        rec.draft_score = -.12F * tok;
                }
            }
        }
        auto kt = upload(summaries), dt = upload(drafts), it = upload(ids),
             qt  = upload(std::vector<float>(ids.size(), 1.F / k));
        auto ext = upload(std::vector<int>(b, d)), pos = upload(std::vector<int>(b, 4096)),
             nn = upload(nonces);
        DeviceBuffer o(id, w * b * 4), c(id, b * 4);
        Tensor out(o.span(), DType::I32, {w, b}), counts(c.span(), DType::I32, {b});
        Tensor target(kt.span(), DType::I64, {kShardSummaryI64Words, w, b, ranks}),
            draft(dt.span(), DType::I32, {d, b});
        Tensor support(it.span(), DType::I32, {k, d, b}), q(qt.span(), DType::FP32, {k, d, b});
        Tensor extent(ext.span(), DType::I32, {b}), base(pos.span(), DType::I32, {b}),
            nonce(nn.span(), DType::U64, {b});
        run("exact", 0, b,
            {double(b * (sizeof(ShardSummary) * w * ranks + 4 * d + 8 * k * d + 16 +
                         sizeof(SamplingRowDesc))),
             4. * b * (w + 1)},
            0, [&] {
                verify_accept_from_summaries(target, params, draft, support, q, extent, base, nonce,
                                             out, counts, {}, {}, {}, exec);
            });
    }
}

} // namespace

int main(int argc, char** argv) {
    bool dspark = false;
    int dspark_rows = 0, dspark_batch = 0;
    bool dsv41_rope = false;
    std::string rope_case;
    int rope_tokens = 0;
    bool cold_cache       = true;
    bool body_timing      = false;
    bool residual_inplace = false;
    bool match_v1_bf16    = true;
    bool selector = false, dense = false, glm5next = false, dgc = false;
    int graph_batch       = 1;
    int warmup            = 5;
    int repeat            = 25;
    std::size_t flush_mib = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--selector") selector = true;
        else if (a == "--dsv41-dspark") dspark = body_timing = true;
        else if (a == "--dspark-rows" && i + 1 < argc) dspark_rows = std::stoi(argv[++i]);
        else if (a == "--dspark-batch" && i + 1 < argc) dspark_batch = std::stoi(argv[++i]);
        else if (a == "--selector-grid") selector = dense = true;
        else if (a == "--glm5next") glm5next = true;
        else if (a == "--dsv41-rope") dsv41_rope = body_timing = true;
        else if (a == "--rope-case" && i + 1 < argc) rope_case = argv[++i];
        else if (a == "--rope-tokens" && i + 1 < argc) rope_tokens = std::stoi(argv[++i]);
        else if (a == "--dgc") dgc = true;
        else if (a == "--graph-batch" && i + 1 < argc) graph_batch = std::stoi(argv[++i]);
        else if (a == "--flush-mib" && i + 1 < argc) flush_mib = std::stoull(argv[++i]);
        else if (a == "--warm") cold_cache = false;
        else if (a == "--cold") cold_cache = true;
        else if (a == "--body-timing") body_timing = true;
        else if (a == "--residual-inplace") residual_inplace = true;
        else if (a == "--selector-full-opt") match_v1_bf16 = false;
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }

    const MeasureConfig mcfg{
        .cache            = cold_cache ? CacheProtocol::ColdPerCall : CacheProtocol::WarmUpperBound,
        .timing           = body_timing ? TimingMode::GraphBody : TimingMode::GraphLaunch,
        .warmup           = warmup,
        .repeat           = repeat,
        .calls_per_sample = graph_batch,
    };
    validate_unindexed_measure_config(mcfg);

    DeviceContext dev(0);
    auto exec             = dev.compute_view();
    const int dev0        = dev.device_id();
    L2FlushContext flush(dev, flush_mib << 20);
    flush.wake_clocks(dev);
    const auto rf         = detect_roofline(dev, &flush);
    AuditSummary audit{};

    if (dspark) {
        bench_dspark(dev, mcfg, flush, rf, audit, dspark_rows, dspark_batch);
        print_audit_footer(flush, mcfg, rf, audit);
        return 0;
    }
    if (dgc) {
#ifdef NINFER_BENCH_DGC
        bench_dgc(dev, mcfg, flush, rf, audit);
        print_audit_footer(flush, mcfg, rf, audit);
        return 0;
#else
        throw std::invalid_argument("--dgc requires CMAKE_PROJECT_INCLUDE=bench/ops/base/dgc.cmake");
#endif
    }
    if (selector) {
        bench_selector(dev, dense, mcfg, glm5next ? 154880 : 248320,
                       glm5next ? 154880 : 248077, match_v1_bf16, flush, rf, audit);
        print_audit_footer(flush, mcfg, rf, audit);
        return 0;
    }

    std::printf("ninfer_bench_base | GPU=%s (%s, SM=%d.%d, MPs=%d, live=%.1f GB/s, profile=%.1f GB/s) | %s%s%s %s\n",
                dev.properties().name.c_str(), rf.name, dev.properties().compute_capability_major,
                dev.properties().compute_capability_minor, dev.multiprocessor_count(),
                rf.live_read_gbs, rf.sustained_read_gbs, protocol_name(mcfg.cache),
                mcfg.cache == CacheProtocol::WarmUpperBound ? " " : "", warm_marker(mcfg.cache),
                timing_name(mcfg.timing));
    std::printf("%-14s %-34s %-22s %11s %11s %11s %19s\n", "Family", "Op", "Shape", "Median",
                "Min", "P95", "EffBW (%Sustained)");
    std::printf("----------------------------------------------------------------------------------------------------------------\n");

    auto run_case = [&]<class Fn, class Restore = NoopRestore>(
                        const char* fam, const char* name, const char* shape, double bytes,
                        Fn&& fn, Restore&& restore = {}) {
        const auto s = measure_op(dev, mcfg, flush, fn, restore);
        print_row(fam, name, shape, bytes, s, rf, mcfg.cache, audit);
    };

    // Snapshot once on the compute stream and restore before each eviction.
    auto snapshot = [&](DeviceBuffer& buf) {
        DeviceBuffer initial(dev0, buf.size());
        const auto stream = cuda_stream_of(exec);
        CUDA_CHECK(cudaMemcpyAsync(initial.data(), buf.data(), buf.size(),
                                   cudaMemcpyDeviceToDevice, stream));
        return [initial = std::move(initial), &buf, stream] {
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), initial.data(), buf.size(),
                                       cudaMemcpyDeviceToDevice, stream));
        };
    };

    if (dsv41_rope) {
        const auto stream = cuda_stream_of(exec);
        std::printf("case,T,activation_B,median_us,min_us,p95_us,activation_GBs,read_B,write_B,"
                    "mandatory_GBs\n");
        auto measure = [&](const char* name, int d, int h, int k, int r, int off, bool norm,
                           int axes = 1, bool inverse = false) {
            if (!rope_case.empty() && rope_case != name) return;
            const bool vision = axes == 2 && d == 72;
            const std::vector<int> tokens =
                vision ? std::vector<int>{576, 2304, 9216}
                       : std::vector<int>{1, 6, 8, 48, 64, 256, 1024, 2048, 4096};
            for (int t : tokens) {
                if (rope_tokens && t != rope_tokens) continue;
                auto make = [&](int n, int seed) {
                    DeviceBuffer buf(dev0, n * 2);
                    fill_bf16_uniform_kernel<<<1024, 256, 0, stream>>>(
                        reinterpret_cast<__nv_bfloat16*>(buf.data()), n, seed, -1.0F, 1.0F);
                    return buf;
                };
                auto x = make(d * (h + k) * t, 41), w = make(d * 2, 42);
                std::vector<int> pos(t * axes);
                for (int i = 0; i < t * axes; ++i)
                    pos[i] = axes == 1 ? 131072 + i : (i < t ? i / 48 : (i - t) % 48);
                DeviceBuffer dp(dev0, pos.size() * 4);
                CUDA_CHECK(cudaMemcpyAsync(dp.data(), pos.data(), dp.size(), cudaMemcpyHostToDevice,
                                           stream));
                Tensor tp(dp.span(), DType::I32, {t, axes}), q(x.span(), DType::BF16, {d, h, t});
                Tensor qw(w.span(), DType::BF16, {d}),
                    kw(w.span().subspan(d * 2, d * 2), DType::BF16, {d});
                Tensor key;
                if (k)
                    key = Tensor(x.span().subspan(d * h * t * 2, d * k * t * 2), DType::BF16,
                                 {d, k, t});
                RopeSpec spec{.layout = axes == 1 ? RopeLayout::Interleaved : RopeLayout::SplitHalf,
                              .rotary_dim    = r,
                              .theta         = axes == 1 ? 160000.F : 10000.F,
                              .rotary_offset = off,
                              .inverse       = inverse};
                const auto st = measure_op(
                    dev, mcfg, flush,
                    [&] {
                        if (!norm)
                            rope(tp, spec, q, exec);
                        else if (k)
                            rmsnorm_rope(tp, qw, kw, 1e-6F, spec, q, key, exec);
                        else
                            rmsnorm_rope(tp, qw, 1e-6F, spec, q, exec);
                    },
                    snapshot(x));
                // Count read + write of the active BF16 features only, even on sparse tails.
                const auto bytes   = 4ULL * t * (h + k) * (norm ? d : r);
                const double write = bytes / 2;
                const double read  = write + dp.size() + (norm ? 2 * d * (k ? 2 : 1) : 0);
                const WorkloadModel work{.read_bytes = read, .write_bytes = write};
                audit.record(evaluate_roofline_check(rf, st, work, mcfg.cache));
                const double mandatory = read + std::max(0., write - rf.l2_bytes);
                std::printf("%s,%d,%llu,%.3f,%.3f,%.3f,%.3f,%.0f,%.0f,%.3f\n", name, t, bytes,
                            st.median_us, st.min_us, st.p95_us, bytes / (1000.0 * st.median_us),
                            read, write, mandatory / (1000.0 * st.median_us));
            }
        };
        if (rope_case == "controls") {
            rope_case.clear();
            measure("pure64", 64, 32, 0, 64, 0, false);
            measure("norm256", 256, 32, 8, 256, 0, true);
            measure("mrope", 128, 32, 0, 128, 0, false, 3);
            measure("axial64", 64, 16, 16, 64, 0, true, 2);
        } else {
            measure("inverse", 512, 32, 0, 64, 448, false, 1, true);
            measure("qk", 512, 32, 1, 64, 448, true);
            measure("q", 512, 64, 0, 64, 448, true);
            measure("index-tail", 128, 32, 1, 64, 64, true);
        }
        measure("index", 128, 32, 1, 64, 0, true);
        measure("vision", 72, 16, 0, 72, 0, false, 2);
        if (!audit.points) throw std::invalid_argument("no matching RoPE benchmark shape");
        print_audit_footer(flush, mcfg, rf, audit);
        return 0;
    }

    if (glm5next) {
        constexpr int d = 4096, max_t = 4096;
        DeviceBuffer input(dev0, 4ULL * d * max_t), output(dev0, 4ULL * d * max_t);
        DeviceBuffer weights(dev0, 4ULL * d), enabled(dev0, 4ULL * max_t);
        fill_bf16_uniform_kernel<<<512, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(input.data()), 2ULL * d * max_t, 31, -0.5F, 0.5F);
        fill_bf16_uniform_kernel<<<64, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(weights.data()), 2 * d, 33, 0.5F, 1.5F);
        std::vector<int> live(max_t, 1);
        CUDA_CHECK(cudaMemcpy(enabled.data(), live.data(), enabled.size(), cudaMemcpyHostToDevice));
        Tensor ew(weights.span().subspan(0, d * 2), DType::BF16, {d});
        Tensor hw(weights.span().subspan(d * 2, d * 2), DType::BF16, {d});
        for (int t : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
                      512, 768, 1024, 1536, 2048, 3072, 4096}) {
            const auto size = 2ULL * d * t;
            Tensor e(input.span().subspan(0, size), DType::BF16, {d, t});
            Tensor h(input.span().subspan(size, size), DType::BF16, {d, t});
            Tensor mask(enabled.span(), DType::I32, {t});
            Tensor out(output.span(), DType::BF16, {2 * d, t});
            char shape[64];
            std::snprintf(shape, sizeof(shape), "D=%d,T=%d", d, t);
            run_case("norm", "paired_rmsnorm_concat", shape, 4.0 * size + 4.0 * (d + t), [&] {
                paired_rmsnorm_concat(e, h, ew, hw, mask, 1e-6F, out, exec);
            });
        }
    }

    // -------------------------------------------------------------------------
    // 1. Normalization: rmsnorm, residual_add_rmsnorm, and fused rmsnorm_to_packet vs separate!
    // -------------------------------------------------------------------------
    for (const auto& [d, t] : std::vector<std::pair<int, int>>{
             {4096, 1}, {4096, 16}, {4096, 128}, {4096, 1024}, {4096, 4096}, {5120, 1024}, {5120, 4096}, {20480, 1024}}) {
        const std::size_t n = static_cast<std::size_t>(d) * t;
        DeviceBuffer dx(dev0, n * 2), dy(dev0, n * 2), dr(dev0, n * 2), dr_out(dev0, n * 2),
            dw(dev0, std::size_t(d) * 2);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dx.data()), n, 1, -1.0F, 1.0F);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dr.data()), n, 2, -1.0F, 1.0F);
        fill_bf16_uniform_kernel<<<64, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dw.data()), d, 3, 0.5F, 1.5F);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        Tensor tx(dx.span(), DType::BF16, {d, t});
        Tensor ty(dy.span(), DType::BF16, {d, t});
        Tensor tr(dr.span(), DType::BF16, {d, t});
        Tensor tr_out(dr_out.span(), DType::BF16, {d, t});
        Tensor tw(dw.span(), DType::BF16, {d});

        char shp[64];
        std::snprintf(shp, sizeof(shp), "D=%d,T=%d", d, t);
        run_case("normalization", "rmsnorm", shp, double(n * 4 + d * 2),
                 [&]() { rmsnorm(tx, tw, ty, exec); });

        RmsNormOptions ropts{};
        ropts.residual     = &tr;
        ropts.residual_out = residual_inplace ? &tr : &tr_out;
        auto add_norm = [&] { rmsnorm(tx, tw, ty, exec, ropts); };
        if (residual_inplace) {
            run_case("normalization", "residual_add_rmsnorm", shp, double(n * 8 + d * 2),
                     add_norm, snapshot(dr));
        } else {
            run_case("normalization", "residual_add_rmsnorm", shp, double(n * 8 + d * 2), add_norm);
        }
        run_case("normalization", "gated_rmsnorm(SiLU)", shp, double(n * 6 + d * 2),
                 [&]() { gated_rmsnorm(tx, tw, tr, ty, NormGateKind::SiLU, exec); });
    }

    // Compare separate rmsnorm + prepare_activation_packet vs FUSED rmsnorm_to_packet (NVFP4 & FP8_ROW)
    for (int t : {1, 16, 64, 1024, 4096}) {
        const int d = 4096, n_out = 4096;
        const std::size_t n = static_cast<std::size_t>(d) * t;
        DeviceBuffer dx(dev0, n * 2), dy(dev0, n * 2), dw(dev0, d * 2);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dx.data()), n, 11, -1.0F, 1.0F);
        fill_bf16_uniform_kernel<<<64, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dw.data()), d, 12, 0.5F, 1.5F);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        Tensor tx(dx.span(), DType::BF16, {d, t}), ty(dy.span(), DType::BF16, {d, t}),
            tw(dw.span(), DType::BF16, {d});
        char pshp[64];
        std::snprintf(pshp, sizeof(pshp), "D=4096,T=%d", t);

        struct PktBenchCase {
            const char* tag;
            QType qtype;
            QuantLayout layout;
            ActivationPolicy policy;
            float act_scale;
        };
        const PktBenchCase pkt_cases[] = {
            {"FP8_ROW", QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, ActivationPolicy::AllowA8, 1.0F},
            {"NVFP4", QType::NVFP4, QuantLayout::BlockScaleK16M128x4, ActivationPolicy::AllowA4, 16.0F},
            {"INT4_ROW", QType::INT4_ROW_FP32, QuantLayout::RowScale, ActivationPolicy::AllowA8, 1.0F},
        };
        const auto& caps = common::target_capabilities();
        for (const auto& pc : pkt_cases) {
            if (!caps.supports_linear(pc.qtype, pc.layout)) { continue; }
            const ActivationConsumerDesc cons[1] = {{
                .weight_qtype     = pc.qtype,
                .weight_layout    = pc.layout,
                .policy           = pc.policy,
                .k                = d,
                .activation_scale = pc.act_scale,
                .n                = n_out,
            }};
            const auto plan = plan_activation_packet(cons, t, t, {.allow_alias_bf16 = false, .require_bf16 = false});
            DeviceBuffer pkt_buf(dev0, std::max<std::size_t>(plan.packet_bytes, 256));
            DeviceBuffer scratch_buf(dev0, std::max<std::size_t>(plan.prepare_scratch_bytes, 256));
            WorkspaceArena scratch_ws(scratch_buf.span());
            ActivationPacket pkt{};
            pkt.opaque_storage = pkt_buf.span();
            const double bytes_sep   = double(n * 2 + d * 2 + n * 2 + n * 2 + plan.packet_bytes);
            const double bytes_fused = double(n * 2 + d * 2 + plan.packet_bytes);
            const char* tag          = pc.tag;
            char n_sep[64], n_fus[64];
            std::snprintf(n_sep, sizeof(n_sep), "rmsnorm+prep_pkt(%s)", tag);
            std::snprintf(n_fus, sizeof(n_fus), "rmsnorm_to_packet(%s)", tag);

            run_case("norm->packet", n_sep, pshp, bytes_sep, [&]() {
                rmsnorm(tx, tw, ty, exec);
                prepare_activation_packet(ty, plan, pkt, scratch_ws, exec);
            });
            RmsNormOptions opts{};
            opts.write_bf16 = false;
            run_case("norm->packet", n_fus, pshp, bytes_fused, [&]() {
                rmsnorm_to_packet(tx, tw, plan, pkt, exec, opts);
            });
        }
    }

    // -------------------------------------------------------------------------
    // 2. Elementwise: residual_add, silu_mul, and fused silu_mul_to_packet (NVFP4)
    // -------------------------------------------------------------------------
    for (int t : {1, 16, 64, 1024, 4096}) {
        const int d = 14336;
        const std::size_t n = static_cast<std::size_t>(d) * t;
        DeviceBuffer da(dev0, n * 2), db(dev0, n * 2), dc(dev0, n * 2);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(da.data()), n, 21, -1.0F, 1.0F);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(db.data()), n, 22, -1.0F, 1.0F);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        Tensor ta(da.span(), DType::BF16, {d, t}), tb(db.span(), DType::BF16, {d, t}),
            tc(dc.span(), DType::BF16, {d, t});
        char eshp[64];
        std::snprintf(eshp, sizeof(eshp), "D=14336,T=%d", t);

        run_case("elementwise", "residual_add", eshp, double(n * 6),
                 [&]() { residual_add(ta, tb, exec, 1.0F); }, snapshot(db));
        run_case("elementwise", "silu_mul", eshp, double(n * 6),
                 [&]() { silu_mul(ta, tb, tc, exec); });

        struct SiluPktCase {
            const char* tag;
            QType qtype;
            QuantLayout layout;
            ActivationPolicy policy;
            float act_scale;
        };
        const SiluPktCase silu_cases[] = {
            {"NVFP4", QType::NVFP4, QuantLayout::BlockScaleK16M128x4, ActivationPolicy::AllowA4, 16.0F},
            {"FP8_ROW", QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, ActivationPolicy::AllowA8, 1.0F},
            {"INT4_ROW", QType::INT4_ROW_FP32, QuantLayout::RowScale, ActivationPolicy::AllowA8, 1.0F},
        };
        const auto& caps = common::target_capabilities();
        for (const auto& sc : silu_cases) {
            if (!caps.supports_linear(sc.qtype, sc.layout)) { continue; }
            const ActivationConsumerDesc cons[1] = {{
                .weight_qtype     = sc.qtype,
                .weight_layout    = sc.layout,
                .policy           = sc.policy,
                .k                = d,
                .activation_scale = sc.act_scale,
                .n                = 4096,
            }};
            const auto plan = plan_activation_packet(cons, t, t, {.allow_alias_bf16 = false, .require_bf16 = false});
            DeviceBuffer pkt_buf(dev0, std::max<std::size_t>(plan.packet_bytes, 256));
            DeviceBuffer scratch_buf(dev0, std::max<std::size_t>(plan.prepare_scratch_bytes, 256));
            WorkspaceArena scratch_ws(scratch_buf.span());
            ActivationPacket pkt{};
            pkt.opaque_storage = pkt_buf.span();
            char n_sep[64], n_fus[64];
            std::snprintf(n_sep, sizeof(n_sep), "silu_mul+prep_pkt(%s)", sc.tag);
            std::snprintf(n_fus, sizeof(n_fus), "silu_mul_to_packet(%s)", sc.tag);
            run_case("elementwise", n_sep, eshp,
                     double(n * 8 + plan.packet_bytes), [&]() {
                         silu_mul(ta, tb, tc, exec);
                         prepare_activation_packet(tc, plan, pkt, scratch_ws, exec);
                     });
            run_case("elementwise", n_fus, eshp,
                     double(n * 4 + plan.packet_bytes), [&]() {
                         silu_mul_to_packet(ta, tb, plan, pkt, exec,
                                            {.clamp_limit = 0.0F, .write_bf16 = false});
                     });
            break;
        }
    }

    // -------------------------------------------------------------------------
    // 3. Embedding (BF16 & Q8_G32_FP16 / FP8_ROW, D=4096, T=1..4096)
    // -------------------------------------------------------------------------
    {
        const int vocab = 16384, d = 4096;
        auto w_bf16 = make_test_weight(dev, QType::BF16, vocab, d, 31, 0.2F, false);
        const auto& caps = common::target_capabilities();
        const bool has_q8 = caps.supports_embedding(QType::Q8_G32_FP16);
        const bool has_fp8 = !has_q8 && caps.supports_embedding(QType::FP8_E4M3FN_ROW_BF16);
        std::optional<TestWeightBundle> w_q;
        if (has_q8) { w_q.emplace(make_test_weight(dev, QType::Q8_G32_FP16, vocab, d, 32, 0.2F, false)); }
        else if (has_fp8) { w_q.emplace(make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, vocab, d, 32, 0.2F, false)); }
        for (int t : {1, 16, 64, 1024, 4096}) {
            std::vector<std::int32_t> h_ids(t);
            for (int i = 0; i < t; ++i) h_ids[i] = (i * 131 + 7) % vocab;
            DeviceBuffer dids(dev0, std::size_t(t) * 4), dout(dev0, std::size_t(d) * t * 2);
            CUDA_CHECK(cudaMemcpy(dids.data(), h_ids.data(), std::size_t(t) * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            Tensor tids(dids.span(), DType::I32, {t}), tout(dout.span(), DType::BF16, {d, t});
            char mshp[64];
            std::snprintf(mshp, sizeof(mshp), "V=16K,D=4096,T=%d", t);
            run_case("embedding", "embedding(BF16)", mshp, double(std::size_t(d) * t * 4),
                     [&]() { embedding(tids, w_bf16.weight, tout, exec); });
            if (has_q8) {
                run_case("embedding", "embedding(Q8_G32_FP16)", mshp,
                         double(std::size_t(d) * t * (1.0625 + 2.0)),
                         [&]() { embedding(tids, w_q->weight, tout, exec); });
            } else if (has_fp8) {
                run_case("embedding", "embedding(FP8_ROW)", mshp,
                         double(std::size_t(d) * t * 3.0),
                         [&]() { embedding(tids, w_q->weight, tout, exec); });
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. RoPE & Fused rmsnorm_rope (D=128, Hq=32, Hkv=8, T=1..4096)
    // -------------------------------------------------------------------------
    for (int t : {1, 16, 64, 1024, 4096}) {
        const int d = 128, hq = 32, hk = 8;
        const std::size_t nq = std::size_t(d) * hq * t, nk = std::size_t(d) * hk * t;
        DeviceBuffer dq(dev0, nq * 2), dk(dev0, nk * 2), dp(dev0, t * 4), dqw(dev0, d * 2),
            dkw(dev0, d * 2);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dq.data()), nq, 41, -1.0F, 1.0F);
        fill_bf16_uniform_kernel<<<128, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dk.data()), nk, 42, -1.0F, 1.0F);
        fill_bf16_uniform_kernel<<<4, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dqw.data()), d, 43, 0.5F, 1.5F);
        fill_bf16_uniform_kernel<<<4, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dkw.data()), d, 44, 0.5F, 1.5F);
        std::vector<std::int32_t> hp(t);
        for (int i = 0; i < t; ++i) hp[i] = i;
        CUDA_CHECK(cudaMemcpy(dp.data(), hp.data(), t * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor tq(dq.span(), DType::BF16, {d, hq, t}), tk(dk.span(), DType::BF16, {d, hk, t}),
            tp(dp.span(), DType::I32, {t}), tqw(dqw.span(), DType::BF16, {d}),
            tkw(dkw.span(), DType::BF16, {d});
        RopeSpec spec{};
        char rshp[64];
        std::snprintf(rshp, sizeof(rshp), "D=128,H=32+8,T=%d", t);
        auto restore = [q = snapshot(dq), k = snapshot(dk)] {
            q();
            k();
        };
        run_case("rope", "rope(Q+K)", rshp, double((nq + nk) * 4),
                 [&]() { rope(tp, spec, tq, tk, exec); }, restore);
        run_case("rope", "rmsnorm_rope(Q+K)", rshp, double((nq + nk) * 4),
                 [&]() { rmsnorm_rope(tp, tqw, tkw, 1e-6F, spec, tq, tk, exec, true); }, restore);
    }

    // -------------------------------------------------------------------------
    // 5. KV Cache Append (BF16, FP8+Hadamard, NVFP4+Hadamard, D=256, Hkv=8, T=1..4096)
    // -------------------------------------------------------------------------
    for (int t : {1, 16, 64, 1024, 4096}) {
        const int d = 256, hkv = 8, bt = 64, pages = (t + bt - 1) / bt;
        const std::size_t n = std::size_t(d) * hkv * t;
        DeviceBuffer dk(dev0, n * 2), dv(dev0, n * 2), dcu(dev0, 8), drw(dev0, 4), dp(dev0, t * 4),
            dpt(dev0, pages * 4);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dk.data()), n, 51, -1.0F, 1.0F);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(dv.data()), n, 52, -1.0F, 1.0F);
        const std::int32_t hcu[2] = {0, t}, hrw[1] = {0};
        std::vector<std::int32_t> hp(t);
        for (int i = 0; i < t; ++i) hp[i] = i;
        CUDA_CHECK(cudaMemcpy(dcu.data(), hcu, 8, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(drw.data(), hrw, 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(dp.data(), hp.data(), t * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaStreamSynchronize(nullptr));
        RaggedBatchView rb{Tensor(dcu.span(), DType::I32, {2}), Tensor(drw.span(), DType::I32, {1}),
                           Tensor(dp.span(), DType::I32, {t}), 1, t, t};
        Tensor tk(dk.span(), DType::BF16, {d, hkv, t}), tv(dv.span(), DType::BF16, {d, hkv, t});

        struct KvBenchCase {
            const char* label;
            context::KvQuantFormat q;
            bool had;
            double out_bytes_per_elem;
        };
        const KvBenchCase kcases[] = {
            {"kv_append(BF16/FP16)", context::KvQuantFormat::None, false, 2.0},
            {"kv_append(FP8+Had256)", context::KvQuantFormat::Fp8Group128Ue8m0, true, 1.0078125},
            {"kv_append(NVFP4+Had256)", context::KvQuantFormat::Nvfp4Group16Ue4m3, true, 0.5625},
        };
        for (const auto& kc : kcases) {
            const std::size_t rows = std::size_t(hkv) * bt;
            const std::size_t d_sz =
                kc.q == context::KvQuantFormat::None
                    ? rows * d * 2
                    : (kc.q == context::KvQuantFormat::Fp8Group128Ue8m0 ? rows * d : rows * (d / 2));
            const std::size_t s_sz =
                kc.q == context::KvQuantFormat::None
                    ? 0
                    : (kc.q == context::KvQuantFormat::Fp8Group128Ue8m0 ? rows * (d / 128)
                                                                        : rows * (d / 16));
            PagedKvTrackView tr{};
            tr.residency         = context::TrackResidency::DeviceResident;
            tr.block_tokens      = bt;
            tr.max_pages_per_seq = pages;
            tr.page_table        = Tensor(dpt.span(), DType::I32, {pages, 1});
            std::size_t off      = 0;
            tr.planes[0] = {off, align_up(d_sz, 256), DType::BF16, kc.q, d, hkv, bt, 1};
            off += tr.planes[0].layer_stride_bytes;
            tr.planes[1] = {off, align_up(d_sz, 256), DType::BF16, kc.q, d, hkv, bt, 1};
            off += tr.planes[1].layer_stride_bytes;
            tr.num_planes = 2;
            if (s_sz > 0) {
                tr.planes[2] = {off, align_up(s_sz, 256), DType::U8, context::KvQuantFormat::None, d, hkv, bt, 1};
                off += tr.planes[2].layer_stride_bytes;
                tr.planes[3] = {off, align_up(s_sz, 256), DType::U8, context::KvQuantFormat::None, d, hkv, bt, 1};
                off += tr.planes[3].layer_stride_bytes;
                tr.num_planes = 4;
            }
            tr.record_bytes = align_up(off, 256);
            DeviceBuffer arena(dev0, tr.record_bytes * pages);
            tr.arena_base = arena.span();
            std::vector<std::uint32_t> hpt(pages);
            for (int p = 0; p < pages; ++p) {
                hpt[p] = context::PageOffset256::from_bytes_checked(std::uint64_t(p) * tr.record_bytes).raw;
            }
            CUDA_CHECK(cudaMemcpy(dpt.data(), hpt.data(), pages * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaStreamSynchronize(nullptr));
            const double bytes = double(n) * 2.0 * (2.0 + kc.out_bytes_per_elem);
            char kshp[64];
            std::snprintf(kshp, sizeof(kshp), "D=256,Hkv=8,T=%d", t);
            run_case("kv_cache", kc.label, kshp, bytes, [&]() {
                kv_cache_append(tk, tv, tr, 0, rb, exec,
                                {.hadamard_k = kc.had, .hadamard_v = kc.had, .store_v_as_f16 = true});
            });
        }
    }

    // -------------------------------------------------------------------------
    // 6. Unified vocabulary reduction (greedy and clipped stochastic)
    // -------------------------------------------------------------------------
    const auto vocabs = glm5next ? std::vector<int>{154880, 77440} : std::vector<int>{248320};
    for (int vocab : vocabs) {
        for (int b : {1, 16, 64, 128, 256}) {
            const std::size_t n = std::size_t(vocab) * b;
            DeviceBuffer dl(dev0, n * 2), dcfgs(dev0, b * sizeof(SamplingRowDesc)),
                greedy(dev0, b * sizeof(SamplingRowDesc)), output(dev0, b * sizeof(ShardSummary));
            fill_bf16_uniform_kernel<<<512, 256, 0, cuda_stream_of(exec)>>>(
                reinterpret_cast<__nv_bfloat16*>(dl.data()), n, 177U, -8.0F, 8.0F);
            std::vector<SamplingRowDesc> hcfgs(b);
            greedy.copy_from_host(hcfgs.data(), greedy.size());
            for (int i = 0; i < b; ++i) {
                hcfgs[i] = {.temperature = 0.8F, .top_k = 20, .top_p = 0.95F, .seed = 42ULL + i};
            }
            CUDA_CHECK(cudaMemcpy(dcfgs.data(), hcfgs.data(), b * sizeof(SamplingRowDesc),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            const auto ws_cap = vocab_reduce_shards_workspace_bytes(vocab, b);
            DeviceBuffer ws_buf(dev0, std::max<std::size_t>(ws_cap, 256));
            WorkspaceArena ws(ws_buf.span());

            Tensor tl(dl.span(), DType::BF16, {vocab, 1, b});
            Tensor summaries(output.span(), DType::I64, {kShardSummaryI64Words, 1, b});
            char shp[64];
            std::snprintf(shp, sizeof(shp), "V=%d,B=%d", vocab, b);
            const double bytes = n * 2 + b * (sizeof(ShardSummary) + sizeof(SamplingRowDesc));
            for (bool stochastic : {false, true}) {
                auto* rows = reinterpret_cast<const SamplingRowDesc*>(stochastic ? dcfgs.data()
                                                                                 : greedy.data());
                run_case(
                    "sampling",
                    stochastic ? "vocab_reduce_shards(top20 T=0.8)" : "vocab_reduce_shards(greedy)",
                    shp, bytes, [&] {
                        vocab_reduce_shards(tl, 0, vocab, rows, {}, {}, {}, {},
                                            SamplePurpose::Decode, {}, {}, summaries, ws, exec);
                    });
            }
        }
    }

    // -------------------------------------------------------------------------
    // 7. context_kv_materialize (SIMT T<=16 vs Prefill MMA T=64/256/512)
    // -------------------------------------------------------------------------
    {
        const int hidden = 4096, hkv = 8, head_dim = 128, kv_rows = hkv * head_dim;
        const int max_t = 4096;
        const int cap   = 4096;
        const std::size_t plane_bytes = static_cast<std::size_t>(head_dim) * cap * hkv * 2ULL;
        const std::size_t layer_str   = align_up(plane_bytes, 256);
        const std::size_t img_bytes   = layer_str * 2ULL;
        DeviceBuffer d_arena(dev0, img_bytes), d_offs(dev0, 8), d_ctx(dev0, std::size_t(hidden) * max_t * 2ULL),
            d_nw(dev0, std::size_t(head_dim) * 2ULL), d_cu(dev0, 8), d_pos(dev0, std::size_t(max_t) * 4ULL);
        const std::int64_t zero_off = 0;
        CUDA_CHECK(cudaMemcpy(d_offs.data(), &zero_off, 8, cudaMemcpyHostToDevice));
        fill_bf16_uniform_kernel<<<512, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(d_ctx.data()), std::size_t(hidden) * max_t, 71, -0.5F, 0.5F);
        fill_bf16_uniform_kernel<<<16, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(d_nw.data()), head_dim, 72, 0.5F, 1.5F);
        std::vector<std::int32_t> h_pos(max_t);
        for (int t = 0; t < max_t; ++t) h_pos[t] = t;
        CUDA_CHECK(cudaMemcpy(d_pos.data(), h_pos.data(), std::size_t(max_t) * 4ULL, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        StateImageBatchView state{d_arena.span(), Tensor(d_offs.span(), DType::I64, {1}),
                                  Tensor(d_offs.span(), DType::I64, {1}), img_bytes, 1};
        StateFieldSlice kf{0, layer_str, plane_bytes, DType::BF16, 1};
        StateFieldSlice vf{layer_str, layer_str, plane_bytes, DType::FP16, 1};
        Tensor t_nw(d_nw.span(), DType::BF16, {head_dim});
        KvMaterializeSpec spec{};
        spec.hidden_size    = hidden;
        spec.head_dim       = head_dim;
        spec.kv_heads       = hkv;
        spec.epsilon        = 1e-6F;
        spec.rope.theta     = 100000.0F;
        spec.rope.rotary_dim = 64;
        spec.store_v_as_f16 = true;
        DeviceBuffer d_ws(dev0, context_kv_materialize_workspace_capacity_bytes(spec, max_t, 1));
        WorkspaceArena ws(d_ws.span());

        struct MatCase { const char* name; QType qt; };
        const MatCase mcases[] = {
            {"ctx_kv_mat(BF16)", QType::BF16},
            {"ctx_kv_mat(Q8_G32)", QType::Q8_G32_FP16},
            {"ctx_kv_mat(FP8_ROW)", QType::FP8_E4M3FN_ROW_BF16},
        };
        for (const auto& mc : mcases) {
            if (glm5next) { continue; }
            auto wk = test_util::make_test_weight(dev, mc.qt, kv_rows, hidden, 710ULL, 0.1F, false);
            auto wv = test_util::make_test_weight(dev, mc.qt, kv_rows, hidden, 720ULL, 0.1F, false);
            KvMaterializeLayer layer{wk.weight, wv.weight, t_nw, state, kf, vf, 0, cap, cap};
            KvMaterializeLayer layers[1] = {layer};
            flush.wake_clocks(dev);
            for (int T : {1, 16, 64, 256, 512, 1024, 2048, 4096}) {
                const std::int32_t h_cu[2] = {0, T};
                CUDA_CHECK(cudaMemcpy(d_cu.data(), h_cu, 8, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaStreamSynchronize(nullptr));
                Tensor t_ctx(d_ctx.span().subspan(0, std::size_t(hidden) * T * 2ULL), DType::BF16,
                             {hidden, T});
                RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {2}), {},
                                   Tensor(d_pos.span().subspan(0, std::size_t(T) * 4ULL), DType::I32, {T}),
                                   1, T, T};
                const double bytes = double(wk.model_weight_bytes + wv.model_weight_bytes) +
                                     double(T) * (double(hidden) * 2.0 + double(kv_rows) * 4.0);
                char shp[64];
                std::snprintf(shp, sizeof(shp), "H=4096,KV=8x128,T=%d", T);
                run_case("kv_mat", mc.name, shp, bytes, [&]() {
                    context_kv_materialize(t_ctx, rb, layers, spec, ws, exec);
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // 8. context_kv_materialize 5-layer (exact match to v1 BF16 & Q8 benches!)
    // -------------------------------------------------------------------------
    {
        struct MultiCase { const char* name; QType qt; int hidden; int hkv; int layers; };
        const MultiCase cases[] = {
            {"ctx_kv_mat_5L(BF16-H8)", QType::BF16, 4096, 8, 5},
            {"ctx_kv_mat_5L(BF16)", QType::BF16, 4096, 4, 5},
            {"ctx_kv_mat_5L(Q8_G32)", QType::Q8_G32_FP16, 5120, 4, 5},
            {"ctx_kv_mat_5L(FP8_ROW)", QType::FP8_E4M3FN_ROW_BF16, 4096, 4, 5},
        };
        const int head_dim = 128, max_t = 4096, cap = 4096;
        for (const auto& mc : cases) {
            if (glm5next ? mc.qt != QType::BF16 : mc.hkv == 8) { continue; }
            const int kv_rows             = mc.hkv * head_dim;
            const std::size_t plane_bytes = static_cast<std::size_t>(head_dim) * cap * mc.hkv * 2ULL;
            const std::size_t layer_str   = align_up(plane_bytes, 256);
            const std::size_t v_base_off  = layer_str * mc.layers;
            const std::size_t img_bytes   = v_base_off + layer_str * mc.layers;
            DeviceBuffer d_arena(dev0, img_bytes), d_offs(dev0, 8),
                d_ctx(dev0, std::size_t(mc.hidden) * max_t * 2ULL),
                d_nw(dev0, std::size_t(head_dim) * 2ULL), d_cu(dev0, 8),
                d_pos(dev0, std::size_t(max_t) * 4ULL);
            const std::int64_t zero_off = 0;
            CUDA_CHECK(cudaMemcpy(d_offs.data(), &zero_off, 8, cudaMemcpyHostToDevice));
            fill_bf16_uniform_kernel<<<512, 256, 0, cuda_stream_of(exec)>>>(
                reinterpret_cast<__nv_bfloat16*>(d_ctx.data()), std::size_t(mc.hidden) * max_t, 81,
                -0.5F, 0.5F);
            fill_bf16_uniform_kernel<<<16, 256, 0, cuda_stream_of(exec)>>>(
                reinterpret_cast<__nv_bfloat16*>(d_nw.data()), head_dim, 82, 0.5F, 1.5F);
            std::vector<std::int32_t> h_pos(max_t);
            for (int t = 0; t < max_t; ++t) h_pos[t] = t;
            CUDA_CHECK(cudaMemcpy(d_pos.data(), h_pos.data(), std::size_t(max_t) * 4ULL,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            StateImageBatchView state{d_arena.span(), Tensor(d_offs.span(), DType::I64, {1}),
                                      Tensor(d_offs.span(), DType::I64, {1}), img_bytes, 1};
            StateFieldSlice kf{0, layer_str, plane_bytes, DType::BF16,
                               static_cast<std::uint32_t>(mc.layers)};
            StateFieldSlice vf{v_base_off, layer_str, plane_bytes, DType::FP16,
                               static_cast<std::uint32_t>(mc.layers)};
            Tensor t_nw(d_nw.span(), DType::BF16, {head_dim});
            KvMaterializeSpec spec{};
            spec.hidden_size    = mc.hidden;
            spec.head_dim       = head_dim;
            spec.kv_heads       = mc.hkv;
            spec.epsilon        = 1e-6F;
            spec.rope.theta     = 100000.0F;
            spec.rope.rotary_dim = 128;
            spec.store_v_as_f16 = true;
            DeviceBuffer d_ws(
                dev0, context_kv_materialize_workspace_capacity_bytes(spec, max_t, mc.layers));
            WorkspaceArena ws(d_ws.span());

            std::vector<test_util::TestWeightBundle> wks, wvs;
            std::vector<KvMaterializeLayer> layers(mc.layers);
            double weight_bytes = 0.0;
            for (int l = 0; l < mc.layers; ++l) {
                wks.push_back(
                    test_util::make_test_weight(dev, mc.qt, kv_rows, mc.hidden, 810ULL + l, 0.1F, false));
                wvs.push_back(
                    test_util::make_test_weight(dev, mc.qt, kv_rows, mc.hidden, 820ULL + l, 0.1F, false));
                weight_bytes += double(wks.back().model_weight_bytes + wvs.back().model_weight_bytes);
                layers[l] = {wks.back().weight, wvs.back().weight, t_nw, state, kf, vf,
                             static_cast<std::uint32_t>(l), cap, cap};
            }
            flush.wake_clocks(dev);
            const auto widths = glm5next
                ? std::vector<int>{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256,
                                   384, 512, 768, 1024, 1536, 2048, 3072, 4096}
                : std::vector<int>{1, 16, 64, 256, 512, 1024, 2048, 4096};
            for (int T : widths) {
                const std::int32_t h_cu[2] = {0, T};
                CUDA_CHECK(cudaMemcpy(d_cu.data(), h_cu, 8, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaStreamSynchronize(nullptr));
                Tensor t_ctx(d_ctx.span().subspan(0, std::size_t(mc.hidden) * T * 2ULL), DType::BF16,
                             {mc.hidden, T});
                RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {2}), {},
                                   Tensor(d_pos.span().subspan(0, std::size_t(T) * 4ULL), DType::I32,
                                          {T}),
                                   1, T, T};
                const double bytes = weight_bytes + double(T) * (double(mc.hidden) * 2.0 +
                                                                 double(mc.layers * kv_rows) * 4.0);
                char shp[64];
                std::snprintf(shp, sizeof(shp), "L%d,H=%d,KV=%dx128,T=%d", mc.layers, mc.hidden,
                              mc.hkv, T);
                run_case("kv_mat_5L", mc.name, shp, bytes, [&]() {
                    context_kv_materialize(t_ctx, rb, layers, spec, ws, exec);
                });
            }
        }
    }

    print_audit_footer(flush, mcfg, rf, audit);
    return 0;
}
