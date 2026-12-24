#include "../common/bench_harness.h"
#include "common/testing/linear/reference.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/normalization.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::ops;

constexpr int kMaxTokens = 256;
constexpr int kVocab     = 521;
constexpr float kEps     = 1e-6F;

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::vector<std::uint16_t> make_host_bf16(std::size_t count, std::uint64_t seed) {
    std::vector<std::uint16_t> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t x = splitmix64(seed + i);
        const float v = (static_cast<float>(x & 0xFFFFFFU) / static_cast<float>(0x1000000U)) * 2.0F - 1.0F;
        out[i]        = common::float_to_bf16_bits_rn(v * 0.25F);
    }
    return out;
}

struct Stem {
    int d;
    DeviceBuffer table, hidden, ew, hw, ids, pos, emb, baseline, fused;
    Weight w{};
    Tensor x, a, b, tokens, positions, scratch, ref, out;

    Stem(int device, int width)
        : d(width), table(device, kVocab * d * 2), hidden(device, kMaxTokens * d * 2),
          ew(device, d * 2), hw(device, d * 2), ids(device, kMaxTokens * 4),
          pos(device, kMaxTokens * 4), emb(device, hidden.size()),
          baseline(device, 2 * hidden.size()), fused(device, baseline.size()) {
        auto init_bf16 = [](DeviceBuffer& buf, std::uint64_t seed) {
            const auto v = make_host_bf16(buf.size() / 2, seed);
            buf.copy_from_host(v.data(), buf.size());
        };
        init_bf16(table, 9101);
        init_bf16(hidden, 9102);
        init_bf16(ew, 9103);
        init_bf16(hw, 9104);
        std::vector<int> id(kMaxTokens), p(kMaxTokens);
        for (int i = 0; i < kMaxTokens; ++i) {
            id[i] = (i * 137 + 73) % kVocab;
            p[i]  = i + 1;
        }
        ids.copy_from_host(id.data(), ids.size());
        pos.copy_from_host(p.data(), pos.size());
        w.memory_kind = MemoryKind::Device;
        w.device_id   = device;
        w.payload = w.qdata = table.data();
        w.payload_bytes     = table.size();
        w.n = w.shape[0] = w.padded_shape[0] = kVocab;
        w.k = w.shape[1] = w.padded_shape[1] = d;
        w.ndim                               = 2;
        w.qtype                              = QType::BF16;
        w.layout                             = QuantLayout::Contiguous;
        a = Tensor(ew.span(), DType::BF16, {d});
        b = Tensor(hw.span(), DType::BF16, {d});
    }

    void bind(int t) {
        x         = Tensor(hidden.span(), DType::BF16, {d, t});
        tokens    = Tensor(ids.span(), DType::I32, {t});
        positions = Tensor(pos.span(), DType::I32, {t});
        scratch   = Tensor(emb.span(), DType::BF16, {d, t});
        ref       = Tensor(baseline.span(), DType::BF16, {2 * d, t});
        out       = Tensor(fused.span(), DType::BF16, {2 * d, t});
    }

    void separate(const ExecutionView& exec) {
        embedding(tokens, w, scratch, exec);
        paired_rmsnorm_concat(scratch, x, a, b, positions, kEps, ref, exec, false);
    }

    void combined(const ExecutionView& exec) {
        embedding_paired_rmsnorm_concat(tokens, w, x, a, b, positions, kEps, out, exec, false);
    }
};

} // namespace

int main(int argc, char** argv) {
    using namespace ninfer;
    using namespace ninfer::ops;
    int max_tokens = kMaxTokens;
    int warmup     = 5;
    int repeat     = 25;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::atoi(argv[++i]);
        } else if (a == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (a == "--repeat" && i + 1 < argc) {
            repeat = std::atoi(argv[++i]);
        }
    }
    if (max_tokens < 1 || max_tokens > kMaxTokens) {
        throw std::invalid_argument("--max-tokens must be in [1, 256]");
    }

    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    Stem s(dev.device_id(), 4096);
    bench::L2FlushContext flush(dev);
    const bench::MeasureConfig cfg{
        .cache            = bench::CacheProtocol::ColdPerCall,
        .timing           = bench::TimingMode::GraphBody,
        .warmup           = warmup,
        .repeat           = repeat,
        .calls_per_sample = 1,
    };
    const double read = flush.wake_clocks(dev);
    std::printf("flush=%zu l2=%zu read_GBs=%.3f warmup=%d repeat=%d\n", flush.bytes(),
                flush.plan().device_l2_bytes, read, cfg.warmup, cfg.repeat);
    for (int t = 1; t <= max_tokens; ++t) {
        s.bind(t);
        auto a = bench::CapturedGraphRunner::capture(dev, cfg, [&] { s.separate(exec); });
        auto b = bench::CapturedGraphRunner::capture(dev, cfg, [&] { s.combined(exec); });
        if (a.kernel_node_count() != 2 || b.kernel_node_count() != 1) {
            throw std::runtime_error("unexpected captured graph kernel node count");
        }
        auto [base, fused] = bench::measure_paired_interleaved(a, b, flush, cfg.warmup, cfg.repeat);
        std::printf("stem %d %.6f %.6f %.6f %.6f %.6f %.6f\n", t, base.min_us, base.median_us,
                    base.p95_us, fused.min_us, fused.median_us, fused.p95_us);
    }
    return 0;
}
