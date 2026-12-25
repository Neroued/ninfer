#pragma once

#include "../common/poison_arena.cuh"

#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/weight_preparer.h"
#include "common/testing/linear/reference.h"
#include "common/testing/moe/reference.h"
#include "common/testing/moe/weight_factory.h"
#include "common/testing/prng.h"

#include <cuda_runtime.h>
#include <doctest.h>

#include <algorithm>
#include <bit>
#include <limits>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ninfer::test::moe_util {


inline Tensor make_dev_tensor(DeviceBuffer& buf, DType dtype,
                              std::initializer_list<std::int32_t> shape) {
    std::size_t elems = 1;
    for (std::int32_t d : shape) { elems *= static_cast<std::size_t>(d); }
    return Tensor(buf.span().subspan(0, elems * dtype_size(dtype)), dtype, shape);
}

struct DeviceSyntheticBank {
    ops::common::SyntheticWeightBank host;
    DeviceBuffer dev_buf;
    DeviceBuffer dev_matrix_scales;
    WeightParent dev_parent{};
    WeightBankView dev_bank_view{};
    ExpertMatrixDeviceView dev_matrix_view{};
    Weight dev_single_weight{};

    WeightBankView host_bank_view() const {
        return bind_weight_bank(host.parent, host.bank_layout);
    }

    static DeviceSyntheticBank create(DeviceContext& ctx, QType format, QuantLayout layout,
                                      std::uint64_t matrices, std::uint64_t rows,
                                      std::uint64_t cols, std::uint64_t seed,
                                      float amp = 0.22F) {
        DeviceSyntheticBank out;
        out.host = ops::common::make_synthetic_moe_bank(format, layout, matrices, rows, cols, seed,
                                                        amp);
        const WeightUsage usage =
            (matrices == 1U) ? WeightUsage::LinearMatrix : WeightUsage::ExpertBank;
        auto preparer = ops::make_weight_preparer();
        const artifact::WeightPrepRequest req{out.host.parent.geometry, usage, 0U};
        artifact::WeightPrepPlan prep{};
        if (preparer) { prep = preparer->plan_device_weight(req); }
        const std::size_t alloc_bytes = std::max<std::size_t>(
            out.host.storage.size(), static_cast<std::size_t>(prep.total_bytes));
        out.dev_buf = DeviceBuffer(ctx.device_id(), alloc_bytes);
        // In-place layout preparation and its upload must share the nonblocking stream.
        const auto exec = ctx.compute_view();
        CUDA_CHECK(cudaMemcpyAsync(out.dev_buf.data(), out.host.storage.data(),
                                   out.host.storage.size(), cudaMemcpyHostToDevice,
                                   cuda_stream_of(exec)));
        out.dev_parent             = out.host.parent;
        out.dev_parent.memory_kind = MemoryKind::Device;
        out.dev_parent.device_id   = ctx.device_id();
        out.dev_parent.data        = out.dev_buf.data();
        if (preparer) {
            DeviceBuffer scratch;
            if (prep.scratch_bytes > 0U) {
                scratch = DeviceBuffer(ctx.device_id(), static_cast<std::size_t>(prep.scratch_bytes));
            }
            preparer->prepare_device_weight(
                out.dev_parent, req, out.dev_buf.span(),
                prep.scratch_bytes > 0U ? scratch.span() : MemorySpan{}, exec);
            out.dev_parent.prepared = prep.meta;
            ctx.synchronize();
        } else {
            ctx.synchronize();
        }
        if (!out.host.matrix_scales.empty()) {
            out.dev_matrix_scales =
                DeviceBuffer(ctx.device_id(), out.host.matrix_scales.size() * sizeof(float));
            CUDA_CHECK(cudaMemcpy(out.dev_matrix_scales.data(), out.host.matrix_scales.data(),
                                  out.host.matrix_scales.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }

        if (matrices >= 1) {
            out.dev_bank_view   = bind_weight_bank(out.dev_parent, out.host.bank_layout);
            out.dev_matrix_view = device_weight_bank(out.dev_bank_view);
            if (!out.host.matrix_scales.empty()) {
                out.dev_matrix_view.matrix_scales =
                    reinterpret_cast<const float*>(out.dev_matrix_scales.data());
            }
        }

        if (matrices == 1) {
            WeightView wv;
            wv.shape = {rows, cols};
            wv.parts = {{&out.dev_parent, 0, out.dev_parent.geometry.elements}};
            out.dev_single_weight = native_weight(wv, 1.0F);
        }
        return out;
    }
};

struct CompareMetrics {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cosine  = 1.0;
    int nonfinite  = 0;
};

inline CompareMetrics compare_f64_vs_bf16(const std::vector<double>& ref,
                                          const std::vector<std::uint16_t>& got) {
    CompareMetrics m{};
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(ops::common::bf16_bits_to_float(got[i]));
        const double r = ref[i];
        if (!std::isfinite(g)) {
            ++m.nonfinite;
            continue;
        }
        const double d = std::fabs(g - r);
        if (d > m.max_abs) { m.max_abs = d; }
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += g * r;
    }
    m.rel_l2 = (ref2 > 1e-18) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    m.cosine = (ref2 > 1e-18 && got2 > 1e-18) ? (dot / (std::sqrt(ref2) * std::sqrt(got2))) : 1.0;
    return m;
}

inline CompareMetrics compare_f64_vs_fp32(const std::vector<double>& ref,
                                          const std::vector<float>& got) {
    CompareMetrics m{};
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        if (!std::isfinite(g)) {
            ++m.nonfinite;
            continue;
        }
        const double d = std::fabs(g - r);
        if (d > m.max_abs) { m.max_abs = d; }
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += g * r;
    }
    m.rel_l2 = (ref2 > 1e-18) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    m.cosine = (ref2 > 1e-18 && got2 > 1e-18) ? (dot / (std::sqrt(ref2) * std::sqrt(got2))) : 1.0;
    return m;
}

// A4 quantization error is measured over the live sample, excluding padding.
inline double nvfp4_a4_l2_limit(int live_tokens) {
    return live_tokens <= 2 ? 0.22 : 0.20;
}

// Exercise the public routed API with valid-looking routes on poisoned inactive
// rows, and a bad route paired with a good one on live rows. The independent
// FP64 oracle receives the canonical -1 representation of missing experts.
inline void check_poisoned_routes(DeviceContext& ctx, const ops::MoeFfnSpec& ffn,
                                  const ops::MoeFfnSpec& shared, int tokens, int live_prefix,
                                  ops::ExpertActivationCalibration calibration = {},
                                  bool graph_replay                            = false) {
    using namespace ops;
    using namespace ops::common;
    using namespace test_poison;
    constexpr int E = 4, K = 2, offset = 7;
    const int H = ffn.hidden, I = ffn.intermediate;
    const int dev = ctx.device_id();
    const auto exec = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    const RoutedMoeSpec spec{ffn, E, K};
    auto gu = DeviceSyntheticBank::create(ctx, ffn.gate_up_qtype, ffn.gate_up_layout, E, 2 * I, H, 521);
    auto dn = DeviceSyntheticBank::create(ctx, ffn.down_qtype, ffn.down_layout, E, H, I, 522);
    DeviceSyntheticBank sg, sd;
    if (shared.hidden) {
        sg = DeviceSyntheticBank::create(ctx, shared.gate_up_qtype, shared.gate_up_layout, 1,
                                         2 * shared.intermediate, H, 523);
        sd = DeviceSyntheticBank::create(ctx, shared.down_qtype, shared.down_layout, 1,
                                         H, shared.intermediate, 524);
    }
    MoeExpertsView experts{};
    experts.bank = {gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, dev};
    experts.calibration = calibration;
    const HostMoeBankRef hbank{&gu.host.parent, &dn.host.parent, nullptr, E};
    const std::size_t n = static_cast<std::size_t>(tokens) * H;
    const float nan = std::bit_cast<float>(kF32QuietNaN);
    const int stride    = tokens == 1 ? 1 : 2;
    std::vector<std::int32_t> columns(tokens / stride, stride), ids(tokens * K);
    std::vector<float> weights(tokens * K, nan), coeff(tokens, nan);
    std::vector<std::uint16_t> x(n, kBf16QuietNaN);
    int active_rows = 0;
    for (int t = 0; t < tokens; ++t) {
        if (t % 4 == 0) { columns[t / stride] = 1; }
        ids[t * K] = t % E;
        ids[t * K + 1] = t % 4 == 0 ? -1 : (t % 4 == 2 ? E : (t + 1) % E);
        if (t % 4 == 1 || t >= live_prefix) { continue; }
        ++active_rows;
        coeff[t] = 0.625F;
        weights[t * K] = 0.75F;
        if (t % 4 == 3) { weights[t * K + 1] = 0.25F; }
        for (int h = 0; h < H; ++h) {
            x[t * H + h] = float_to_bf16_bits_rn(test_util::uniform_f32(t * H + h, 525, -0.75F, 0.75F));
        }
    }
    auto upload = [&](const auto& v) {
        DeviceBuffer buf(dev, v.size() * sizeof(v[0]));
        CUDA_CHECK(cudaMemcpy(buf.data(), v.data(), buf.size(), cudaMemcpyHostToDevice));
        return buf;
    };
    const double tolerance = ffn.gate_up_policy == ActivationPolicy::AllowA4
                                 ? nvfp4_a4_l2_limit(active_rows)
                                 : (ffn.gate_up_policy == ActivationPolicy::AllowA8 ? 0.08 : 0.015);
    DeviceBuffer dx(dev, n * 2);
    auto di = upload(ids), dw = upload(weights), dc = upload(coeff), dv = upload(columns);
    std::replace(ids.begin(), ids.end(), E, -1);
    auto tx = make_dev_tensor(dx, DType::BF16, {H, tokens});
    ExpertRoutes routes{make_dev_tensor(di, DType::I32, {K, tokens}),
                        make_dev_tensor(dw, DType::FP32, {K, tokens})};
    DeviceBuffer hits(dev, 2 * E * sizeof(std::uint32_t)), bank(dev, 4), limit(dev, 4);
    MoeExecOptions opts{};
    opts.validity                     = {make_dev_tensor(dv, DType::I32, {tokens / stride}), stride,
                                         make_dev_tensor(limit, DType::I32, {1}), offset};
    opts.hit_counter = {reinterpret_cast<std::uint32_t*>(hits.data()),
                        reinterpret_cast<const std::uint32_t*>(bank.data()), E};
    const std::uint32_t selected_bank = 1;
    CUDA_CHECK(cudaMemcpy(bank.data(), &selected_bank, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    for (auto dtype : {DType::BF16, DType::FP32}) {
        const bool bf16 = dtype == DType::BF16;
        const auto kind = !shared.hidden ? SharedExpertKind::None :
                          bf16 ? SharedExpertKind::Scaled : SharedExpertKind::Unscaled;
        SharedExpertTerm term{kind, {sg.dev_single_weight, sd.dev_single_weight},
                              kind == SharedExpertKind::Scaled
                                  ? make_dev_tensor(dc, DType::FP32, {tokens}) : Tensor{},
                              shared.gate_up_policy, shared.down_policy};
        const HostSharedExpertRef href{kind, &sg.host.parent, &sd.host.parent, coeff.data(), {}};
        std::vector<double> ref;
        std::vector<std::uint32_t> expected;
        reference_routed_moe_f64(x.data(), live_prefix, spec, hbank, ids.data(), weights.data(),
                                 ExpertSubsetKind::All, nullptr, href, MoeEpilogue::Write, nullptr,
                                 columns.data(), stride, live_prefix, 0, ref, &expected);
        DeviceBuffer out(dev, n * dtype_size(dtype)), aux(dev, out.size());
        auto y = make_dev_tensor(out, dtype, {H, tokens});
        auto residual = make_dev_tensor(aux, dtype, {H, tokens});
        for (auto ep : {MoeEpilogue::Write, MoeEpilogue::AddResidual}) {
            const bool add = ep == MoeEpilogue::AddResidual;
            opts.aux_residual = add ? &residual : nullptr;
            DeviceBuffer arena(dev, routed_moe_workspace_capacity_bytes(
                spec, {kind, shared}, ExpertSubsetKind::All, dtype, ep, 1, tokens));
            WorkspaceArena ws(arena.span());
            cudaGraph_t graph{};
            cudaGraphExec_t instance{};
            if (graph_replay) {
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                routed_moe(tx, spec, experts, routes, {}, term, ep, y, ws, exec, opts);
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
            }
            for (int live : {live_prefix, 0}) {
                const auto poison_index = live ? H : 0;
                INFO("T=" << tokens << " active=" << live << " bf16=" << bf16 << " add=" << add
                          << " format=" << static_cast<int>(ffn.gate_up_qtype));
                const int end = live ? offset + live : offset - static_cast<int>(add);
                CUDA_CHECK(cudaMemcpyAsync(limit.data(), &end, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(hits.data(), 0, hits.size(), stream));
                if (!live) { poison_bf16_qnan(dx, stream); }
                else {
                    CUDA_CHECK(cudaMemcpyAsync(dx.data(), x.data(), dx.size(), cudaMemcpyHostToDevice, stream));
                }
                if (bf16) { poison_bf16_qnan(out, stream); }
                else { poison_f32_qnan(out, stream); }
                if (add) {
                    // 0x3f3f... is finite. The NaN payload on
                    // the first inactive row must survive as raw storage, even for BF16.
                    CUDA_CHECK(cudaMemsetAsync(aux.data(), 0x3f, aux.size(), stream));
                    if (live < tokens) {
                        auto* payload =
                            static_cast<std::byte*>(aux.data()) + poison_index * dtype_size(dtype);
                        CUDA_CHECK(cudaMemsetAsync(payload, 0xff, dtype_size(dtype), stream));
                    }
                }
                if (!live || !bf16) { poison_u8_ff(arena, stream); }
                else if (add) { poison_f32_qnan(arena, stream); }
                else { poison_bf16_qnan(arena, stream); }
                if (graph_replay) {
                    CUDA_CHECK(cudaGraphLaunch(instance, stream));
                } else {
                    routed_moe(tx, spec, experts, routes, {}, term, ep, y, ws, exec, opts);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<std::uint32_t> got_hits(2 * E);
                CUDA_CHECK(cudaMemcpy(got_hits.data(), hits.data(), hits.size(), cudaMemcpyDeviceToHost));
                for (int e = 0; e < E; ++e) {
                    CHECK(got_hits[e] == 0U);
                    CHECK(got_hits[E + e] == (live ? expected[e] : 0U));
                }
                auto check = [&]<class Bits>() {
                    std::vector<Bits> got(n);
                    CUDA_CHECK(cudaMemcpy(got.data(), out.data(), out.size(), cudaMemcpyDeviceToHost));
                    // Isolate workspace dependence from the quantization error
                    // against the FP64 model. Compare only the active prefix.
                    std::vector<Bits> clean(static_cast<std::size_t>(live) * H);
                    if (live) {
                        CUDA_CHECK(cudaMemsetAsync(arena.data(), 0, arena.size(), stream));
                        CUDA_CHECK(cudaMemsetAsync(out.data(), 0, out.size(), stream));
                        auto clean_opts = opts;
                        clean_opts.hit_counter = {};
                        routed_moe(tx, spec, experts, routes, {}, term, ep, y, ws, exec, clean_opts);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        CUDA_CHECK(cudaMemcpy(clean.data(), out.data(), clean.size() * sizeof(Bits),
                                              cudaMemcpyDeviceToHost));
                    }
                    auto as_float = [](Bits bits) {
                        if constexpr (sizeof(Bits) == 2) { return bf16_bits_to_float(bits); }
                        else { return std::bit_cast<float>(bits); }
                    };
                    const Bits residual_bits = static_cast<Bits>(0x3f3f3f3fU);
                    const float r = bf16 ? bf16_bits_to_float(0x3f3fU) : std::bit_cast<float>(0x3f3f3f3fU);
                    double err2 = 0.0, ref2 = 0.0, arena_err2 = 0.0;
                    int invalid_mismatches = 0;
                    for (int t = 0; t < tokens; ++t) {
                        for (int h = 0; h < H; ++h) {
                            const int i = t * H + h;
                            if (t >= live || t % 4 == 1) {
                                const Bits bits = i == poison_index
                                                      ? std::numeric_limits<Bits>::max()
                                                      : residual_bits;
                                if (got[i] != (add ? bits : 0U)) { ++invalid_mismatches; }
                                continue;
                            }
                            const float v = as_float(got[i]);
                            const double drift = v - as_float(clean[i]);
                            arena_err2 += drift * drift;
                            const double d = v - ref[i] - (add ? r : 0.0F);
                            err2 += d * d;
                            ref2 += ref[i] * ref[i];
                        }
                    }
                    CHECK(invalid_mismatches == 0);
                    CHECK(std::isfinite(err2));
                    const double arena_limit = bf16 ? 0.015 : 1e-5;
                    CHECK(arena_err2 <= arena_limit * arena_limit * ref2);
                    CHECK(err2 <= tolerance * tolerance * ref2);
                };
                if (bf16) { check.template operator()<std::uint16_t>(); }
                else { check.template operator()<std::uint32_t>(); }
                if (graph_replay && add && !live) {
                    auto in_place         = opts;
                    in_place.aux_residual = nullptr;
                    poison_u8_ff(arena, stream);
                    CUDA_CHECK(cudaMemcpyAsync(out.data(), aux.data(), out.size(),
                                               cudaMemcpyDeviceToDevice, stream));
                    routed_moe(tx, spec, experts, routes, {}, term, ep, y, ws, exec, in_place);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (bf16) {
                        check.template operator()<std::uint16_t>();
                    } else {
                        check.template operator()<std::uint32_t>();
                    }
                }
            }
            if (graph_replay) {
                CUDA_CHECK(cudaGraphExecDestroy(instance));
                CUDA_CHECK(cudaGraphDestroy(graph));
            }
        }
    }
}

} // namespace ninfer::test::moe_util
