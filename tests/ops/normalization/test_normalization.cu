#include "../common/test_support.h"
#include "bench_harness.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/normalization.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::test_util;

constexpr int kMaxTokens = 256;
constexpr int kVocab     = 521;
constexpr float kEps     = 1e-6F;

struct Stem {
    int d;
    DeviceBuffer table, hidden, ew, hw, ids, pos, emb, baseline;
    CanaryDeviceBuffer fused;
    Weight w{};
    Tensor x, a, b, tokens, positions, scratch, ref, out;

    Stem(int device, int width, bool edges, bool fp32_e = false, bool fp32_h = false)
        : d(width), table(device, kVocab * d * 2), hidden(device, kMaxTokens * d * 2),
          ew(device, d * 4), hw(device, d * 4), ids(device, kMaxTokens * 4),
          pos(device, kMaxTokens * 4), emb(device, hidden.size()),
          baseline(device, 2 * hidden.size()), fused(device, baseline.size()) {
        auto init = [](DeviceBuffer& buf, unsigned seed, bool fp32 = false) {
            if (fp32) {
                auto v = make_host_f32(buf.size() / 4, seed);
                h2d_sync(buf.data(), v.data(), buf.size());
            } else {
                auto v = make_host_bf16(buf.size() / 2, seed);
                h2d_sync(buf.data(), v.data(), buf.size());
            }
        };
        init(table, 9101);
        init(hidden, 9102);
        init(ew, 9103, fp32_e);
        init(hw, 9104, fp32_h);
        std::vector<int> id(kMaxTokens), p(kMaxTokens);
        for (int i = 0; i < kMaxTokens; ++i) {
            id[i] = (i * 137 + 73) % kVocab;
            p[i]  = i + 1;
        }
        if (edges) {
            id[0] = kVocab - 1;
            id[1] = 0;
            id[2] = -1;
            id[3] = kVocab;
            id[4] = id[0];
            p[5]  = 0;
        }
        h2d_sync(ids.data(), id.data(), ids.size());
        h2d_sync(pos.data(), p.data(), pos.size());
        w.memory_kind = MemoryKind::Device;
        w.device_id   = device;
        w.payload = w.qdata = table.data();
        w.payload_bytes     = table.size();
        w.n = w.shape[0] = w.padded_shape[0] = kVocab;
        w.k = w.shape[1] = w.padded_shape[1] = d;
        w.ndim                               = 2;
        w.qtype                              = QType::BF16;
        w.layout                             = QuantLayout::Contiguous;
        a = Tensor(ew.span(), fp32_e ? DType::FP32 : DType::BF16, {d});
        b = Tensor(hw.span(), fp32_h ? DType::FP32 : DType::BF16, {d});
    }

    void bind(int t) {
        x         = Tensor(hidden.span(), DType::BF16, {d, t});
        tokens    = Tensor(ids.span(), DType::I32, {t});
        positions = Tensor(pos.span(), DType::I32, {t});
        scratch   = Tensor(emb.span(), DType::BF16, {d, t});
        ref       = Tensor(baseline.span(), DType::BF16, {2 * d, t});
        out       = Tensor(fused.span(), DType::BF16, {2 * d, t});
    }

    void separate(const ExecutionView& exec, bool offset) {
        embedding(tokens, w, scratch, exec);
        paired_rmsnorm_concat(scratch, x, a, b, positions, kEps, ref, exec, offset);
    }

    void combined(const ExecutionView& exec, bool offset) {
        embedding_paired_rmsnorm_concat(tokens, w, x, a, b, positions, kEps, out, exec, offset);
    }
};

TEST_CASE("Gathered paired RMSNorm preserves both halves across masks and vocabulary bounds") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    double max_abs  = 0;
    for (int d : {77, 512, 4096}) {
        for (int mask = 0; mask < 4; ++mask) {
            Stem s(dev.device_id(), d, true, mask & 1, mask & 2);
            for (bool offset : {false, true}) {
                const bool sweep = d == 4096 && mask == 0 && !offset;
                for (int t = 1; t <= kMaxTokens; ++t) {
                    if (!sweep && t != 1 && t != 7 && t != kMaxTokens) continue;
                    CAPTURE(d);
                    CAPTURE(t);
                    CAPTURE(mask);
                    CAPTURE(offset);
                    s.bind(t);
                    s.separate(exec, offset);
                    s.combined(exec, offset);
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                    REQUIRE(s.fused.verify_guards());
                    std::vector<std::uint16_t> x(s.ref.numel()), y(s.out.numel());
                    CUDA_CHECK(
                        cudaMemcpy(x.data(), s.ref.data, s.ref.bytes(), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(
                        cudaMemcpy(y.data(), s.out.data, s.out.bytes(), cudaMemcpyDeviceToHost));
                    double error = 0, power = 0;
                    for (std::size_t i = 0; i < x.size(); ++i) {
                        const double r    = common::bf16_bits_to_float(x[i]);
                        const double diff = common::bf16_bits_to_float(y[i]) - r;
                        max_abs           = std::max(max_abs, std::abs(diff));
                        error += diff * diff;
                        power += r * r;
                    }
                    CHECK(std::sqrt(error / power) < 0.004);
                    for (int col : {2, 3, 5}) {
                        if (col >= t) continue;
                        auto first = y.begin() + 2 * d * col;
                        CHECK(std::all_of(first, first + d,
                                          [](auto word) { return (word & 0x7fff) == 0; }));
                    }
                }
            }
        }
    }
    std::printf("paired RMSNorm max_abs=%g\n", max_abs);
}

TEST_CASE("Gathered paired RMSNorm cold graph latency against the two-kernel chain") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    Stem s(dev.device_id(), 4096, false);
    bench::L2FlushContext flush(dev);
    const bench::MeasureConfig cfg{};
    const double read = flush.wake_clocks(dev);
    std::printf("flush=%zu l2=%zu read_GBs=%.3f warmup=%d repeat=%d\n", flush.bytes(),
                flush.plan().device_l2_bytes, read, cfg.warmup, cfg.repeat);
    for (int t = 1; t <= kMaxTokens; ++t) {
        s.bind(t);
        auto a = bench::CapturedGraphRunner::capture(dev, cfg, [&] { s.separate(exec, false); });
        auto b = bench::CapturedGraphRunner::capture(dev, cfg, [&] { s.combined(exec, false); });
        REQUIRE(a.kernel_node_count() == 2);
        REQUIRE(b.kernel_node_count() == 1);
        auto [base, fused] = bench::measure_paired_interleaved(a, b, flush, cfg.warmup, cfg.repeat);
        std::printf("stem %d %.6f %.6f %.6f %.6f %.6f %.6f\n", t, base.min_us, base.median_us,
                    base.p95_us, fused.min_us, fused.median_us, fused.p95_us);
    }
}

} // namespace
