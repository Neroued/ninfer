#include "ninfer/eplb/runtime.h"

#include "cuda_bridge.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/graph.h"
#include "ninfer/core/log.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/moe/moe.h"

#include <numeric>
#include <stdexcept>

namespace ninfer::eplb {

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

        const std::size_t l2  = ctx_.properties().l2_cache_bytes;
        const auto blocks     = ctx_.multiprocessor_count() * 8;
        constexpr int threads = 256;
        const auto bytes      = std::max<std::size_t>(32ULL << 20, 3ULL * l2);
        DeviceBuffer eviction(dev, bytes), sink(dev, blocks * threads * 4);
        eviction.fill(0x5a);

        // The public token packer computes routes itself. Give each resident expert a
        // selector column: +1 for a requested hit, -1 otherwise. Remote logits are
        // zero, so spare top-k lanes never change the measured local histogram.
        const ops::MoeRoutingSpec routing{ffn.hidden, spec.experts, spec.top_k};
        const auto& cal     = layer.calibration;
        const bool quantize = ffn.gate_up_policy != ops::ActivationPolicy::A16Only &&
                              !cal.gate_up_scales &&
                              (cal.gate_up_scalar == 0.f || cal.gate_up_scalar == 1.f);
        const bool routed_packet =
            quantize && remote.size() >= k && local.size() <= sig.hidden_size;
        const std::size_t control_bytes = routed_packet ? 2ULL * experts * sig.hidden_size : 0;
        ops::MoeTokenPacketPlan packet_plan{};
        ops::ActivationPacketPlan activation_plan{};
        const auto available = device_memory_snapshot(dev).available_bytes();
        U32 cap              = local.size();
        U32 t_cap            = std::max<U32>(4096U, (cap * kProbeAnchors.back() + k - 1) / k);
        std::size_t ws_bytes;
        // Hold T fixed across the expert grid at each anchor n, sized to the global
        // batch ceil(E * n / K) so T-aware MoE dispatchers select the same kernel
        // bucket as live EP execution (bounded by t_cap).
        auto probe_tokens = [&](U32 n) {
            const U32 min_t = std::max({8U, (experts + k - 1) / k, n, (cap * n + k - 1) / k});
            const U32 ideal = static_cast<U32>((std::uint64_t{experts} * n + k - 1) / k);
            return std::max(min_t, std::min(ideal, t_cap));
        };
        U32 max_t;
        // Reduce t_cap first, then the expert grid, if the largest anchor would exhaust scratch.
        for (;;) {
            max_t    = probe_tokens(kProbeAnchors.back());
            ws_bytes = ops::routed_moe_workspace_capacity_bytes(spec, {}, subset.kind, DType::BF16,
                                                                ops::MoeEpilogue::Write, 1, max_t);
            if (routed_packet) {
                packet_plan = ops::plan_moe_token_packet(routing, spec, 1, max_t);
                ws_bytes    = std::max(ws_bytes, packet_plan.prepare_scratch_bytes);
            } else if (quantize) {
                // With too few remote IDs to pad top-k, keep explicit (possibly -1)
                // routes and prepack the activations independently.
                const ops::ActivationConsumerDesc consumer{
                    ffn.gate_up_qtype,   ffn.gate_up_layout, ffn.gate_up_policy, ffn.hidden, 1.f,
                    2 * ffn.intermediate};
                activation_plan = ops::plan_activation_packet(std::span(&consumer, 1), 1, max_t);
                ws_bytes        = std::max(ws_bytes, activation_plan.prepare_scratch_bytes);
            }
            const auto needed =
                ws_bytes + control_bytes + activation_plan.packet_bytes +
                std::size_t(max_t) *
                    (4 * sig.hidden_size + (routed_packet ? packet_plan.bytes_per_token : 8 * k));
            if (needed <= available) break;
            const U32 min_max_t =
                std::max({8U, (experts + k - 1) / k, kProbeAnchors.back(),
                          (cap * kProbeAnchors.back() + k - 1) / k});
            if (t_cap > min_max_t) {
                t_cap = std::max(min_max_t, t_cap / 2);
                continue;
            }
            if (cap <= std::min<std::size_t>(5, local.size())) break;
            cap = std::max(5U, cap / 2);
        }
        DeviceBuffer scratch(dev, ws_bytes);
        const std::size_t rows = std::size_t(max_t) * sig.hidden_size;
        DeviceBuffer x(dev, 2 * rows), out(dev, 2 * rows), ids, coeff, control, packed;
        ops::MoeRoutingInputs router{};
        if (routed_packet) {
            control = DeviceBuffer(dev, control_bytes);
            std::vector<std::uint16_t> matrix(control_bytes / 2);
            for (std::size_t i = 0; i < local.size(); ++i)
                matrix[std::size_t(local[i]) * sig.hidden_size + i] = 0x3f80;
            control.copy_from_host(matrix.data(), control.size());
            auto& w       = router.control;
            w.memory_kind = MemoryKind::Device;
            w.device_id   = dev;
            w.qdata = w.payload = control.data();
            w.payload_bytes     = control.size();
            w.qtype             = QType::BF16;
            w.layout            = QuantLayout::Contiguous;
            w.k                 = ffn.hidden;
            w.n                 = spec.experts;
            packed              = DeviceBuffer(dev, max_t * packet_plan.bytes_per_token);
        } else {
            ids   = DeviceBuffer(dev, max_t * k * 4);
            coeff = DeviceBuffer(dev, max_t * k * 4);
            const std::vector<float> coeffs(max_t * k, 1.f / k);
            coeff.copy_from_host(coeffs.data(), coeff.size());
            if (activation_plan.packet_bytes)
                packed = DeviceBuffer(dev, activation_plan.packet_bytes);
        }
        std::vector<std::uint16_t> input(rows);
        U32 seed = 123;
        for (auto& v : input) {
            seed = 1664525U * seed + 1013904223U;
            v    = static_cast<std::uint16_t>(0x3e00U | (seed >> 24) | (seed & 0x8000U));
        }
        if (!routed_packet) x.copy_from_host(input.data(), x.size());
        EventTimer timer(ctx_, exec);
        auto measure = [&](const std::vector<U32>& counts, U32 t) {
            const auto tokens             = static_cast<int>(t);
            const std::size_t activ_bytes = std::size_t(t) * sig.hidden_size * 2;
            Tensor tx(x.span().subspan(0, activ_bytes), DType::BF16, {ffn.hidden, tokens});
            Tensor ty(out.span().subspan(0, activ_bytes), DType::BF16, {ffn.hidden, tokens});
            WorkspaceArena ws(scratch.span());
            ops::MoeTokenPacket packet{};
            ops::ActivationPacket activation{};
            ops::ExpertRoutes route{};
            // Consecutive cyclic runs select distinct rows and balance row occupancy.
            U32 position = 0;
            if (routed_packet) {
                for (U32 row = 0; row < t; ++row)
                    std::fill_n(input.data() + row * sig.hidden_size, local.size(), 0xbf80);
                for (U32 e = 0; e < counts.size(); ++e)
                    for (U32 j = 0; j < counts[e]; ++j, ++position)
                        input[(position % t) * sig.hidden_size + e] = 0x3f80;
                x.copy_from_host(input.data(), activ_bytes);
                packet.opaque_storage = packed.span();
                ops::route_and_pack_tokens(tx, routing, router, packet_plan, packet, nullptr, ws,
                                           exec);
            } else {
                std::vector<int> routes(k * t, -1);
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
                route = {
                    Tensor(ids.span().subspan(0, k * t * 4), DType::I32, {spec.top_k, tokens}),
                    Tensor(coeff.span().subspan(0, k * t * 4), DType::FP32, {spec.top_k, tokens})};
                if (activation_plan.packet_bytes) {
                    activation.opaque_storage = packed.span();
                    ops::prepare_activation_packet(tx, activation_plan, activation, ws, exec);
                }
            }
            ExecutionGraph graph;
            graph.capture(exec, [&] {
                timer.start_external();
                if (routed_packet)
                    ops::routed_moe(packet, spec, weights, subset, {}, ops::MoeEpilogue::Write, ty,
                                    ws, exec);
                else if (activation_plan.packet_bytes)
                    ops::routed_moe(activation, spec, weights, route, subset, {},
                                    ops::MoeEpilogue::Write, ty, ws, exec);
                else
                    ops::routed_moe(tx, spec, weights, route, subset, {}, ops::MoeEpilogue::Write,
                                    ty, ws, exec);
                timer.record_stop_external();
            });
            graph.launch(exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            // A noisy anchor can move the 1.6x split across an entire plateau.
            std::array<double, 7> times{};
            for (auto& us : times) {
                evict_llc<<<blocks, threads, 0, cuda_stream_of(exec)>>>(
                    reinterpret_cast<const uint4*>(eviction.data()), bytes / sizeof(uint4),
                    reinterpret_cast<unsigned*>(sink.data()));
                CUDA_CHECK(cudaGetLastError());
                graph.launch(exec);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                us = timer.elapsed_ms() * 1000.;
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };
        ThreeProbeMeasurements data;
        data.probe_a.e_grid = build_probe_a_expert_grid(cap, k);
        std::transform(kProbeAnchors.begin(), kProbeAnchors.end(), data.probe_a_tokens.begin(),
                       probe_tokens);
        data.top_k = k;
        data.probe_a.latency_us.resize(data.probe_a.e_grid.size() * kProbeAnchorCount);
        // Sweep adjacent measurements at the same anchor to limit clock drift.
        for (std::size_t j = 0; j < kProbeAnchorCount; ++j) {
            for (std::size_t i = 0; i < data.probe_a.e_grid.size(); ++i) {
                const auto e = data.probe_a.e_grid[i];
                data.probe_a.latency_us[i * kProbeAnchorCount + j] =
                    measure(std::vector<U32>(e, kProbeAnchors[j]), data.probe_a_tokens[j]);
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
        const auto curve = fit_three_probe_curve(data);
        if (log::level() <= log::Level::Debug) {
            double sum = 0, worst = 0;
            std::size_t idx = 0;
            U32 worst_n = 0, worst_e = 0;
            double observed = 0, prediction = 0, monotone_floor = 0;
            for (auto e : data.probe_a.e_grid) {
                double peak = 0;
                for (auto n : kProbeAnchors) {
                    const auto t  = probe_tokens(n);
                    const auto us = curve.t_fixed_0 + t * curve.alpha_T +
                                    (e + curve.beta_tail) * curve.eval_expert(n);
                    const auto actual = data.probe_a.latency_us[idx++];
                    const auto err    = std::abs(us / actual - 1.);
                    // For a decreasing pair x > y, any monotone prediction has
                    // maximum relative error >= (x - y) / (x + y).
                    peak           = std::max(peak, actual);
                    monotone_floor = std::max(monotone_floor, (peak - actual) / (peak + actual));
                    sum += err;
                    if (err > worst) {
                        observed   = actual;
                        prediction = us;
                        worst   = err;
                        worst_n = n;
                        worst_e = e;
                    }
                }
            }
            log::debug("eplb", std::string("Probe A input=") +
                                   (routed_packet                  ? "token_packet"
                                    : activation_plan.packet_bytes ? "activation_packet"
                                                                   : "bf16") +
                                   " mean_relative_error=" + std::to_string(sum / idx) +
                                   " max_relative_error=" + std::to_string(worst) + " at_e=" +
                                   std::to_string(worst_e) + " n=" + std::to_string(worst_n) +
                                   " observed_us=" + std::to_string(observed) +
                                   " predicted_us=" + std::to_string(prediction) +
                                   " monotone_max_error_floor=" + std::to_string(monotone_floor));
        }
        return curve;
    }
private:
    DeviceContext& ctx_;
};
} // namespace

std::unique_ptr<LayerCurveCalibrator> make_gpu_layer_curve_calibrator(DeviceContext& ctx) {
    return std::make_unique<Calibrator>(ctx);
}
} // namespace ninfer::eplb
