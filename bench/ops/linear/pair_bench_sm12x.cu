#include "backend.h"
#include "ninfer/ops/linear/linear.h"
#include "common/testing/linear/weight_factory.h"

namespace ninfer::ops::bench {
std::size_t pair_capacity(const Weight& w, ActivationPolicy policy, int first, int last) {
    return linear_pair_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, policy, first, last);
}

std::vector<PairSample> measure_pair(DeviceContext& dev, const Weight& weight, DeviceBuffer& input,
                                      DeviceBuffer& output, const std::vector<int>& tokens,
                                      ActivationPolicy policy, WorkspaceArena& ws,
                                      const MeasureConfig& cfg, L2FlushContext& flush) {
    const auto exec = dev.compute_view();
    const int k = weight.k, n = weight.n;
    DeviceBuffer x2(dev.device_id(), input.size()), y2(dev.device_id(), output.size());
    fill_bf16_uniform_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(x2.data()),
                                            x2.size() / 2, 397ULL, -0.5F, 0.5F);
    auto second = test_util::make_test_weight(dev, weight.qtype, n, k, 723ULL, 0.05F, false);
    test_util::prepare_test_weight(second, exec);
    CUDA_CHECK(cudaDeviceSynchronize());
    flush.wake_clocks(dev, 1300);
    std::vector<PairSample> samples;
    for (int t : tokens) {
        Tensor a(input.span(), DType::BF16, {k, t}), b(x2.span(), DType::BF16, {k, t});
        Tensor u(output.span(), DType::BF16, {n, t}), v(y2.span(), DType::BF16, {n, t});
        const auto stats = measure_op(dev, cfg, flush, [&] {
            ws.reset();
            linear_pair(a, b, weight, second.weight, u, v, policy, ws, exec);
        });
        samples.push_back({stats, loaded_clock_mhz()});
    }
    return samples;
}
} // namespace ninfer::ops::bench
