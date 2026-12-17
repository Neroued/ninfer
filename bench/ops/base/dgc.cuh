#pragma once

#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/residual/dynamic_grouped_conv.h"

namespace ninfer::ops::bench {

// TP2 measures the local contribution up to the collective and a separate
// post-reduction path. No communication is included in the chain cost.
inline void bench_dgc(const DeviceContext& dev, bool cold, bool body, int batch, int warmup,
                      int repeat, std::size_t flush_bytes, std::uint64_t* flush) {
    constexpr int h = 4096, g = h / 16, max_tokens = 16 * 8;
    const auto exec = dev.compute_view();
    const auto id   = dev.device_id();
    auto bf16       = [&](std::size_t n, unsigned seed) {
        DeviceBuffer buf(id, 2 * n);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(buf.data()), n, seed, -0.1F, 0.1F);
        return buf;
    };
    auto gamma = bf16(h, 103), base = bf16(4 * h, 105), res = bf16(h * max_tokens, 107);
    auto delta = bf16(4 * g * max_tokens, 109);
    DeviceBuffer tmp(id, 2 * h * max_tokens), out(id, 2 * h * max_tokens);
    Tensor norm(gamma.span(), DType::BF16, {h}), kernel(base.span(), DType::BF16, {h, 2, 2});
    constexpr auto policy = ActivationPolicy::A16Only;
    std::puts("op,K,W,B,median_us,min_us,p95_us,bytes,flops,ring");
    for (int k : {0, 2048, 4096, 6144, 12288}) {
        const bool prepare = k == 0;
        const int cols = prepare ? h : k, rows = prepare ? 4 * g : h;
        auto x         = bf16(cols * max_tokens, 101);
        const auto cap = linear_workspace_capacity_bytes(QType::BF16, QuantLayout::Contiguous, rows,
                                                         cols, policy, 1, max_tokens);
        DeviceBuffer scratch(id, std::max<std::size_t>(cap, 256));
        WorkspaceArena ws(scratch.span());
        std::vector<test_util::TestWeightBundle> weights;
        const std::size_t weight_bytes = 2ULL * cols * rows;
        const auto ring =
            cold && body
                ? std::min<std::size_t>(batch, (flush_bytes + weight_bytes - 1) / weight_bytes)
                : 1;
        for (std::size_t i = 0; i < ring; ++i) {
            weights.push_back(
                test_util::make_test_weight(dev, QType::BF16, rows, cols, 117 + i, 0.05F, false));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int w = 2; w <= 16; ++w) {
            for (int b = 1; b <= 8; ++b) {
                const int m = w * b;
                Tensor input(x.span(), DType::BF16, {cols, m});
                Tensor proj(tmp.span(), DType::BF16, {h, m});
                Tensor d(delta.span(), DType::BF16, {4 * g, m});
                Tensor r(res.span(), DType::BF16, {h, w, b});
                Tensor y(out.span(), DType::BF16, {h, w, b});
                for (int add = 0; add <= int(!prepare); ++add) {
                    auto launch = [&](int i) {
                        ws.reset();
                        const auto& weight = weights[i % ring].weight;
                        if (prepare) {
                            rmsnorm(input, norm, proj, exec, {.epsilon = 1e-6F});
                            linear(proj, weight, d, policy, ws, exec);
                        } else {
                            linear(input, weight, proj, policy, ws, exec);
                        }
                        dynamic_grouped_conv(
                            proj.view({h, w, b}), kernel, d.view({4 * g, w, b}), y, exec,
                            {.side = prepare ? 0 : 1, .residual = add ? &r : nullptr});
                    };
                    const auto st    = body
                                           ? measure_op_body_indexed(dev, true, cold, warmup, repeat,
                                                                     flush_bytes, flush, batch, launch)
                                           : measure_op(dev, true, cold, warmup, repeat, flush_bytes,
                                                        flush, [&] { launch(0); });
                    const auto bytes = weight_bytes + 2ULL * (cols + h + add * h) * m +
                                       (prepare ? 6ULL : 4ULL) * h + 4ULL * g * m -
                                       (prepare ? 0ULL : 2ULL * g * b);
                    std::printf("%s,%d,%d,%d,%.4f,%.4f,%.4f,%zu,%llu,%zu\n",
                                prepare ? "prepare"
                                : add   ? "finish"
                                        : "contribution",
                                cols, w, b, st.median_us, st.min_us, st.p95_us, std::size_t(bytes),
                                2ULL * rows * cols * m, ring);
                }
            }
        }
    }
}
} // namespace ninfer::ops::bench
