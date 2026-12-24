#include "ninfer/eplb/runtime.h"

#include "cuda_bridge.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/graph.h"
#include "ninfer/ops/moe/moe.h"

#include <numeric>
#include <stdexcept>

namespace ninfer::eplb {
CalibratedCurve fit_three_probe_curve(const ThreeProbeMeasurements&, std::uint32_t top_k);

namespace {
using U32 = std::uint32_t;

// Read every cache line on the compute stream. A memset alone can bypass the LLC.
__global__ void evict_llc(const uint4* data, std::size_t count, unsigned* sink) {
    const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned value = 0;
    for (std::size_t i = tid; i < count; i += blockDim.x * gridDim.x) {
        const auto v = data[i];
        value ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    sink[tid] = value;
}

class Calibrator final : public LayerCurveCalibrator {
public:
    explicit Calibrator(DeviceContext& ctx) : ctx_(ctx) {}

    CalibratedCurve calibrate(const EplbLayerRegistration& layer, U32 ep) override {
        const auto exec = ctx_.compute_view();
        const int dev   = exec.device_id();
        const auto& sig = layer.signature;
        const U32 k = sig.top_k, experts = sig.global_experts;
        if (!ep || !k || k > experts) throw std::invalid_argument("Invalid EPLB calibration shape");
        std::vector<int> local, remote;
        std::vector<U32> mask(experts);
        for (U32 i = 0; i < experts; ++i) {
            const bool present = layer.initial_logical_to_physical.empty()
                                     ? i < (experts + ep - 1) / ep
                                     : layer.initial_logical_to_physical.at(i) != kInvalidSlot;
            (present ? local : remote).push_back(i);
            mask[i] = present;
        }
        if (local.empty()) throw std::invalid_argument("EPLB calibration has no local experts");
        ops::RoutedMoeSpec spec{layer.ffn_spec, static_cast<int>(experts), static_cast<int>(k)};
        auto& ffn          = spec.ffn;
        ffn.hidden         = sig.hidden_size;
        ffn.intermediate   = sig.local_inter_size;
        ffn.gate_up_qtype  = sig.gate_up_format;
        ffn.down_qtype     = sig.down_format;
        ffn.gate_up_layout = sig.gate_up_layout;
        ffn.down_layout    = sig.down_layout;
        ops::MoeExpertsView weights{layer.bank_view, layer.calibration};
        DeviceBuffer subset_mask(dev, mask.size() * 4);
        subset_mask.copy_from_host(mask.data(), subset_mask.size());
        ops::ExpertSubset subset{ops::ExpertSubsetKind::MaskOnes,
                                 Tensor(subset_mask.span(), DType::U32, {spec.experts})};

        int l2 = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
        const auto blocks     = ctx_.multiprocessor_count() * 8;
        constexpr int threads = 256;
        const auto bytes      = std::max<std::size_t>(32ULL << 20, 3ULL * l2);
        DeviceBuffer eviction(dev, bytes), sink(dev, blocks * threads * 4);
        eviction.fill(0x5a);

        // Reduce the grid as a whole if the largest anchor would exhaust startup scratch.
        // Each row still has the same active count at every n, including n=512.
        const auto available = device_memory_snapshot(dev).available_bytes();
        U32 cap              = local.size();
        std::size_t ws_bytes;
        U32 max_t;
        for (;;) {
            max_t    = std::max(512U, (cap * 512 + k - 1) / k);
            ws_bytes = ops::routed_moe_workspace_capacity_bytes(spec, {}, subset.kind, DType::BF16,
                                                                ops::MoeEpilogue::Write, 1, max_t);
            const auto needed = ws_bytes + std::size_t(max_t) * (4 * sig.hidden_size + 8 * k);
            if (needed <= available || cap <= std::min<std::size_t>(5, local.size())) break;
            cap = std::max(5U, cap / 2);
        }
        DeviceBuffer scratch(dev, ws_bytes);
        const std::size_t rows = std::size_t(max_t) * sig.hidden_size;
        DeviceBuffer x(dev, 2 * rows), out(dev, 2 * rows), ids(dev, max_t * k * 4),
            coeff(dev, max_t * k * 4);
        std::vector<std::uint16_t> input(rows);
        U32 seed = 123;
        for (auto& v : input) {
            seed = 1664525U * seed + 1013904223U;
            v    = static_cast<std::uint16_t>(0x3e00U | (seed >> 24) | (seed & 0x8000U));
        }
        x.copy_from_host(input.data(), x.size());
        const std::vector<float> coeffs(max_t * k, 1.f / k);
        coeff.copy_from_host(coeffs.data(), coeff.size());
        EventTimer timer(ctx_, exec);
        auto measure = [&](const std::vector<U32>& counts, U32 t) {
            // Consecutive cyclic runs give distinct rows for every expert and balance row
            // occupancy to within one. Fill unused lanes with nonresident global routes.
            std::vector<int> routes(k * t, -1);
            U32 position = 0;
            for (U32 e = 0; e < counts.size(); ++e)
                for (U32 j = 0; j < counts[e]; ++j, ++position)
                    routes[(position % t) * k + position / t] = local[e];
            for (U32 row = 0; row < t; ++row) {
                U32 r = 0;
                for (U32 col = 0; col < k && r < remote.size(); ++col) {
                    auto& id = routes[row * k + col];
                    if (id < 0) id = remote[r++];
                }
            }
            ids.copy_from_host(routes.data(), routes.size() * 4);
            const auto tokens             = static_cast<int>(t);
            const std::size_t activ_bytes = std::size_t(t) * sig.hidden_size * 2;
            Tensor tx(x.span().subspan(0, activ_bytes), DType::BF16, {ffn.hidden, tokens});
            Tensor ty(out.span().subspan(0, activ_bytes), DType::BF16, {ffn.hidden, tokens});
            ops::ExpertRoutes route{
                Tensor(ids.span().subspan(0, k * t * 4), DType::I32, {spec.top_k, tokens}),
                Tensor(coeff.span().subspan(0, k * t * 4), DType::FP32, {spec.top_k, tokens})};
            WorkspaceArena ws(scratch.span());
            ExecutionGraph graph;
            graph.capture(exec, [&] {
                ops::routed_moe(tx, spec, weights, route, subset, {}, ops::MoeEpilogue::Write, ty,
                                ws, exec);
            });
            graph.launch(exec);
            std::array<double, 3> times{};
            for (auto& us : times) {
                evict_llc<<<blocks, threads, 0, cuda_stream_of(exec)>>>(
                    reinterpret_cast<const uint4*>(eviction.data()), bytes / sizeof(uint4),
                    reinterpret_cast<unsigned*>(sink.data()));
                CUDA_CHECK(cudaGetLastError());
                timer.start();
                graph.launch(exec);
                us = timer.stop_ms() * 1000.;
            }
            std::sort(times.begin(), times.end());
            return times[1];
        };
        ThreeProbeMeasurements data;
        data.probe_a.e_grid = build_probe_a_expert_grid(cap, k);
        for (auto e : data.probe_a.e_grid) {
            for (auto n : kProbeAnchors) {
                const auto t = std::max({8U, n, (e * n + k - 1) / k});
                data.probe_a.latency_us.push_back(measure(std::vector<U32>(e, n), t));
            }
        }
        for (auto m : {16U, 32U, 64U, 128U}) {
            U32 last = 0;
            for (auto width : {4U, 8U, 16U, 32U}) {
                const auto e = std::min(cap, width);
                if (e > m || e == last) continue;
                last = e;
                std::vector<U32> counts(e, m / e);
                for (U32 i = 0; i < m % e; ++i) ++counts[i];
                data.probe_b.push_back({m, e, measure(counts, m)});
            }
        }
        for (auto bg : {4U, 16U, 32U}) {
            for (auto hot : {64U, 128U, 256U, 512U}) {
                std::vector<U32> counts(cap, bg);
                counts[0]    = hot;
                const auto t = std::max(hot, ((cap - 1) * bg + hot + k - 1) / k);
                data.probe_c.push_back({cap - 1, bg, hot, measure(counts, t)});
            }
        }
        return fit_three_probe_curve(data, k);
    }
private:
    DeviceContext& ctx_;
};
} // namespace

std::unique_ptr<LayerCurveCalibrator> make_gpu_layer_curve_calibrator(DeviceContext& ctx) {
    return std::make_unique<Calibrator>(ctx);
}
} // namespace ninfer::eplb
