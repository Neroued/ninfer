#include "ninfer/ops/residual/gated_residual.h"
#include "common/target_hardware.h"

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "common/testing/residual/reference.h"
#include "common/testing/linear/weight_factory.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "../common/test_support.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

struct OwnedTensor {
    DeviceBuffer buf;
    Tensor tensor;
};

__global__ void pdl_delayed_copy_bf16_kernel(const std::uint16_t* src, std::uint16_t* dst,
                                             std::size_t count) {
    if (threadIdx.x == 0) {
#if defined(NINFER_HAS_PDL) && NINFER_HAS_PDL && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
    const unsigned long long start = clock64();
    while (clock64() - start < 8000ULL) {}
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = src[i];
    }
}

OwnedTensor alloc_tensor(const DeviceContext& dev, DType dt,
                         std::initializer_list<std::int32_t> dims) {
    std::size_t elems = 1;
    for (auto d : dims) { elems *= static_cast<std::size_t>(d); }
    DeviceBuffer buf(dev.device_id(), std::max<std::size_t>(256, elems * dtype_size(dt)));
    Tensor t(buf.span(), dt, dims);
    return {std::move(buf), t};
}

OwnedTensor upload_bf16(const DeviceContext& dev, std::initializer_list<std::int32_t> dims,
                        const std::vector<std::uint16_t>& h) {
    auto o = alloc_tensor(dev, DType::BF16, dims);
    h2d_sync(o.tensor.data, h.data(), h.size() * 2ULL);
    return o;
}

OwnedTensor upload_f32(const DeviceContext& dev, std::initializer_list<std::int32_t> dims,
                       const std::vector<float>& h) {
    auto o = alloc_tensor(dev, DType::FP32, dims);
    h2d_sync(o.tensor.data, h.data(), h.size() * sizeof(float));
    return o;
}

struct OwnedWeight {
    DeviceBuffer qbuf;
    DeviceBuffer sbuf;
    std::vector<std::uint8_t> h_qdata;
    std::vector<std::uint16_t> h_scales;
    Weight dev_w{};
    HostWeightView host_w{};
};

OwnedWeight make_bf16_weight(const DeviceContext& dev, std::int32_t N, std::int32_t K,
                             std::uint64_t seed, float scale) {
    OwnedWeight ow;
    auto h = make_host_bf16(static_cast<std::size_t>(N) * K, seed, scale);
    ow.h_qdata.resize(h.size() * 2U);
    std::memcpy(ow.h_qdata.data(), h.data(), ow.h_qdata.size());
    ow.qbuf = DeviceBuffer(dev.device_id(), std::max<std::size_t>(256, ow.h_qdata.size()));
    h2d_sync(ow.qbuf.data(), ow.h_qdata.data(), ow.h_qdata.size());

    ow.dev_w.memory_kind   = MemoryKind::Device;
    ow.dev_w.device_id     = dev.device_id();
    ow.dev_w.payload       = ow.qbuf.data();
    ow.dev_w.payload_bytes = ow.h_qdata.size();
    ow.dev_w.qdata         = ow.qbuf.data();
    ow.dev_w.ndim          = 2;
    ow.dev_w.shape[0]      = N;
    ow.dev_w.shape[1]      = K;
    ow.dev_w.padded_shape[0] = N;
    ow.dev_w.padded_shape[1] = K;
    ow.dev_w.n             = N;
    ow.dev_w.k             = K;
    ow.dev_w.qtype         = QType::BF16;
    ow.dev_w.layout        = QuantLayout::Contiguous;

    ow.host_w.qtype    = QType::BF16;
    ow.host_w.layout   = QuantLayout::Contiguous;
    ow.host_w.n        = N;
    ow.host_w.k        = K;
    ow.host_w.padded_k = K;
    ow.host_w.qdata    = ow.h_qdata.data();
    return ow;
}

OwnedWeight make_fp8_row_weight(const DeviceContext& dev, std::int32_t N, std::int32_t K,
                                std::uint64_t seed, float scale) {
    OwnedWeight ow;
    ow.h_qdata.resize(static_cast<std::size_t>(N) * K);
    ow.h_scales.resize(static_cast<std::size_t>(N));
    for (std::int32_t r = 0; r < N; ++r) {
        const float rsc = scale * (0.5F + 0.5F * uniform_f32(static_cast<std::uint64_t>(r), seed + 99, 0.2F, 1.0F));
        ow.h_scales[static_cast<std::size_t>(r)] = float_to_bf16_bits_rn(rsc / 16.0F);
        for (std::int32_t c = 0; c < K; ++c) {
            const float v = uniform_f32(static_cast<std::uint64_t>(r) * K + c, seed, -16.0F, 16.0F);
            ow.h_qdata[static_cast<std::size_t>(r) * K + c] =
                static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
    }
    ow.qbuf = DeviceBuffer(dev.device_id(), std::max<std::size_t>(256, ow.h_qdata.size()));
    ow.sbuf = DeviceBuffer(dev.device_id(), std::max<std::size_t>(256, ow.h_scales.size() * 2U));
    h2d_sync(ow.qbuf.data(), ow.h_qdata.data(), ow.h_qdata.size());
    h2d_sync(ow.sbuf.data(), ow.h_scales.data(), ow.h_scales.size() * 2U);

    ow.dev_w.memory_kind   = MemoryKind::Device;
    ow.dev_w.device_id     = dev.device_id();
    ow.dev_w.payload       = ow.qbuf.data();
    ow.dev_w.payload_bytes = ow.h_qdata.size();
    ow.dev_w.qdata         = ow.qbuf.data();
    ow.dev_w.scales        = ow.sbuf.data();
    ow.dev_w.ndim          = 2;
    ow.dev_w.shape[0]      = N;
    ow.dev_w.shape[1]      = K;
    ow.dev_w.padded_shape[0] = N;
    ow.dev_w.padded_shape[1] = K;
    ow.dev_w.n             = N;
    ow.dev_w.k             = K;
    ow.dev_w.qtype         = QType::FP8_E4M3FN_ROW_BF16;
    ow.dev_w.layout        = QuantLayout::RowScale;
    ow.dev_w.scale_dtype   = DType::BF16;

    ow.host_w.qtype    = QType::FP8_E4M3FN_ROW_BF16;
    ow.host_w.layout   = QuantLayout::RowScale;
    ow.host_w.n        = N;
    ow.host_w.k        = K;
    ow.host_w.padded_k = K;
    ow.host_w.qdata    = ow.h_qdata.data();
    ow.host_w.scales   = ow.h_scales.data();
    return ow;
}

void poison_mix(DeviceBuffer& scratch, OwnedTensor& output, OwnedTensor& injection,
                const ExecutionView& exec) {
    const auto stream = cuda_stream_of(exec);
    test_poison::poison_u8_ff(scratch, stream);
    test_poison::poison_bf16_qnan(output.buf, stream);
    test_poison::poison_f32_qnan(injection.buf, stream);
}

double rel_l2_f32_vs_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

} // namespace

TEST_SUITE("ops_residual_gated_residual") {

TEST_CASE("hc_expand_norm, grouped_rmsnorm, combine, stream_mean, combine_norm (all H)") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    for (int H : {2048, 2560, 5120, 3072, 64}) {
        for (int M : {1, 7, 33}) {
            const std::uint64_t seed = static_cast<std::uint64_t>(H) * 131 + M;
            const auto hemb = make_host_bf16(static_cast<std::size_t>(H) * M, seed + 1, 1.0F);
            const auto hnw  = make_host_bf16(static_cast<std::size_t>(H) * 4, seed + 2, 0.3F);
            const auto hblk = make_host_bf16(static_cast<std::size_t>(H) * M, seed + 3, 0.7F);
            const auto hinj = make_host_f32(static_cast<std::size_t>(4) * M, seed + 4, 1.0F);
            constexpr float kEps = 1e-6F;

            // 1. expand_norm
            std::vector<std::uint16_t> ref_res;
            std::vector<double> ref_norm;
            reference_hc_expand_norm_f64(hemb, hnw, H, M, kEps, ref_res, ref_norm);

            auto demb  = upload_bf16(dev, {H, M}, hemb);
            auto dnw   = upload_bf16(dev, {H, 4}, hnw);
            auto dres  = alloc_tensor(dev, DType::BF16, {H, 4, M});
            auto dnorm = alloc_tensor(dev, DType::BF16, {H, 4, M});
            test_poison::poison_bf16_qnan(dres.buf, cuda_stream_of(exec));
            test_poison::poison_bf16_qnan(dnorm.buf, cuda_stream_of(exec));
            hc_expand_norm(demb.tensor, dnw.tensor, kEps, dres.tensor, dnorm.tensor, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            std::vector<std::uint16_t> got_res(ref_res.size());
            std::vector<std::uint16_t> got_norm(ref_norm.size());
            CUDA_CHECK(cudaMemcpy(got_res.data(), dres.tensor.data, got_res.size() * 2U, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_norm.data(), dnorm.tensor.data, got_norm.size() * 2U, cudaMemcpyDeviceToHost));
            CHECK(got_res == ref_res);
            CHECK(compare_bf16_vs_f64(got_norm, ref_norm).rel_l2 < 3e-3);

            // 2. grouped_rmsnorm
            const auto hres2 = make_host_bf16(static_cast<std::size_t>(H) * 4 * M, seed + 5, 1.0F);
            reference_hc_grouped_rmsnorm_f64(hres2, hnw, H, M, kEps, ref_norm);
            auto dres2 = upload_bf16(dev, {H, 4, M}, hres2);
            test_poison::poison_bf16_qnan(dnorm.buf, cuda_stream_of(exec));
            hc_grouped_rmsnorm(dres2.tensor, dnw.tensor, kEps, dnorm.tensor, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaMemcpy(got_norm.data(), dnorm.tensor.data, got_norm.size() * 2U, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got_norm, ref_norm).rel_l2 < 3e-3);

            // 3. combine (in-place & out-of-place)
            reference_hc_combine_f64(hres2, hblk, hinj, H, M, ref_res);
            auto dblk = upload_bf16(dev, {H, M}, hblk);
            auto dinj = upload_f32(dev, {4, M}, hinj);
            auto dupd = alloc_tensor(dev, DType::BF16, {H, 4, M});
            test_poison::poison_bf16_qnan(dupd.buf, cuda_stream_of(exec));
            hc_combine(dres2.tensor, dblk.tensor, dinj.tensor, dupd.tensor, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaMemcpy(got_res.data(), dupd.tensor.data, got_res.size() * 2U, cudaMemcpyDeviceToHost));
            CHECK(got_res == ref_res);

            // 4. stream_mean
            std::vector<double> ref_mean;
            reference_hc_stream_mean_f64(ref_res, H, M, ref_mean);
            auto dmean = alloc_tensor(dev, DType::BF16, {H, M});
            test_poison::poison_bf16_qnan(dmean.buf, cuda_stream_of(exec));
            hc_stream_mean(dupd.tensor, dmean.tensor, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            std::vector<std::uint16_t> got_mean(ref_mean.size());
            CUDA_CHECK(cudaMemcpy(got_mean.data(), dmean.tensor.data, got_mean.size() * 2U, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got_mean, ref_mean).rel_l2 < 3e-3);

            // 5. combine_norm (weighted in-place & unit out-of-place)
            reference_hc_grouped_rmsnorm_f64(ref_res, hnw, H, M, kEps, ref_norm);
            test_poison::poison_bf16_qnan(dnorm.buf, cuda_stream_of(exec));
            hc_combine_norm(dres2.tensor, dblk.tensor, dinj.tensor, dnw.tensor, kEps, dres2.tensor,
                            dnorm.tensor, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaMemcpy(got_res.data(), dres2.tensor.data, got_res.size() * 2U, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_norm.data(), dnorm.tensor.data, got_norm.size() * 2U, cudaMemcpyDeviceToHost));
            CHECK(got_res == ref_res);
            CHECK(compare_bf16_vs_f64(got_norm, ref_norm).rel_l2 < 3e-3);
        }
    }
}

TEST_CASE("hc_mix & hc_combine_mix FP8 (Qwen4-35B H=2048 R=256 & 27B H=5120 R=640) all regimes + Graph") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    auto test_fp8_geometry = [&](int H, int R, const std::vector<int>& ms, bool inj_fp8) {
        const int D = H * 4;
        const float w_scale = 1.0F / std::sqrt(static_cast<float>(D));
        auto wd = make_fp8_row_weight(dev, R, D, 1001 + H, w_scale * 2.0F);
        auto wu = make_fp8_row_weight(dev, D, R, 2002 + H, 1.0F / std::sqrt(static_cast<float>(R)));
        auto wi = inj_fp8 ? make_fp8_row_weight(dev, 4, D, 3003 + H, w_scale * 2.0F)
                          : make_bf16_weight(dev, 4, D, 3003 + H, w_scale * 2.0F);
        HcMixWeights w{wd.dev_w, wu.dev_w, wi.dev_w};

        const int max_m = *std::max_element(ms.begin(), ms.end());
        HcMixOptions opts_a8{ActivationPolicy::AllowA8, false};
        HcMixOptions opts_a16{ActivationPolicy::A16Only, false};
        const std::size_t ws_bytes = std::max({
            hc_mix_workspace_capacity_bytes(w, H, 1, max_m, opts_a8),
            hc_combine_mix_workspace_capacity_bytes(w, H, 1, max_m, opts_a8),
            hc_combine_mix_workspace_capacity_bytes(w, H, 1, max_m, opts_a16),
        });
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(4096, ws_bytes));
        WorkspaceArena ws(ws_buf.span());

        const auto hnw = make_host_bf16(static_cast<std::size_t>(H) * 4, 4004 + H, 0.25F);
        auto dnw       = upload_bf16(dev, {H, 4}, hnw);

        for (int M : ms) {
            const auto hres = make_host_bf16(static_cast<std::size_t>(D) * M, 5000 + H + M, 0.8F);
            const auto hblk = make_host_bf16(static_cast<std::size_t>(H) * M, 6000 + H + M, 0.5F);
            const auto hinj = make_host_f32(static_cast<std::size_t>(4) * M, 7000 + H + M, 1.0F);

            // A) hc_combine_mix (weighted, in-place, AllowA8; also Graph on M==1, 16, 64)
            {
                std::vector<std::uint16_t> ref_upd;
                std::vector<double> ref_x, ref_next;
                reference_hc_combine_mix_f64(hres, hblk, hinj, hnw, 1e-6F, wd.host_w, wu.host_w,
                                             wi.host_w, H, M, ref_upd, ref_x, ref_next);
                auto dres  = upload_bf16(dev, {H, 4, M}, hres);
                auto dblk  = upload_bf16(dev, {H, M}, hblk);
                auto dinj  = upload_f32(dev, {4, M}, hinj);
                auto dx    = alloc_tensor(dev, DType::BF16, {H, M});
                auto dnext = alloc_tensor(dev, DType::FP32, {4, M});

                poison_mix(ws_buf, dx, dnext, exec);
                const bool use_graph = (M == 1 || M == 16 || M == 64);
                if (use_graph) {
                    // Run eager once for warmup (sets dynamic SMEM attributes before capture!)
                    auto dres_w = upload_bf16(dev, {H, 4, M}, hres);
                    hc_combine_mix(dres_w.tensor, dblk.tensor, dinj.tensor, dnw.tensor, 1e-6F, w,
                                   ws, dres_w.tensor, dx.tensor, dnext.tensor, exec, opts_a8);
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

                    poison_mix(ws_buf, dx, dnext, exec);
                    cudaGraph_t graph{};
                    cudaGraphExec_t ge{};
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeGlobal));
                    hc_combine_mix(dres.tensor, dblk.tensor, dinj.tensor, dnw.tensor, 1e-6F, w, ws,
                                   dres.tensor, dx.tensor, dnext.tensor, exec, opts_a8);
                    CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(ge, cuda_stream_of(exec)));
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                    CUDA_CHECK(cudaGraphExecDestroy(ge));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                } else {
                    hc_combine_mix(dres.tensor, dblk.tensor, dinj.tensor, dnw.tensor, 1e-6F, w, ws,
                                   dres.tensor, dx.tensor, dnext.tensor, exec, opts_a8);
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                }

                std::vector<std::uint16_t> got_upd(ref_upd.size());
                std::vector<std::uint16_t> got_x(ref_x.size());
                std::vector<float> got_next(ref_next.size());
                CUDA_CHECK(cudaMemcpy(got_upd.data(), dres.tensor.data, got_upd.size() * 2U, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_x.data(), dx.tensor.data, got_x.size() * 2U, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_next.data(), dnext.tensor.data, got_next.size() * 4U, cudaMemcpyDeviceToHost));

                CHECK(got_upd == ref_upd);
                const double tol_x = (M >= 48) ? 2.5e-2 : 8.0e-3;
                CHECK(compare_bf16_vs_f64(got_x, ref_x).rel_l2 < tol_x);
                CHECK(rel_l2_f32_vs_f64(got_next, ref_next) < 8.0e-3);
            }

            // B) hc_combine_mix (unit, out-of-place, A16Only on selected M)
            if (M == 1 || M == 4 || M == 16 || M == 64) {
                std::vector<std::uint16_t> ref_upd;
                std::vector<double> ref_x, ref_next;
                reference_hc_combine_mix_f64(hres, hblk, {}, hnw, 1e-6F, wd.host_w, wu.host_w,
                                             wi.host_w, H, M, ref_upd, ref_x, ref_next);
                auto dres  = upload_bf16(dev, {H, 4, M}, hres);
                auto dblk  = upload_bf16(dev, {H, M}, hblk);
                auto dupd  = alloc_tensor(dev, DType::BF16, {H, 4, M});
                auto dx    = alloc_tensor(dev, DType::BF16, {H, M});
                auto dnext = alloc_tensor(dev, DType::FP32, {4, M});
                poison_mix(ws_buf, dx, dnext, exec);
                test_poison::poison_bf16_qnan(dupd.buf, cuda_stream_of(exec));
                Tensor empty_inj{};
                hc_combine_mix(dres.tensor, dblk.tensor, empty_inj, dnw.tensor, 1e-6F, w, ws,
                               dupd.tensor, dx.tensor, dnext.tensor, exec, opts_a16);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

                std::vector<std::uint16_t> got_upd(ref_upd.size());
                std::vector<std::uint16_t> got_x(ref_x.size());
                std::vector<float> got_next(ref_next.size());
                CUDA_CHECK(cudaMemcpy(got_upd.data(), dupd.tensor.data, got_upd.size() * 2U, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_x.data(), dx.tensor.data, got_x.size() * 2U, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_next.data(), dnext.tensor.data, got_next.size() * 4U, cudaMemcpyDeviceToHost));
                CHECK(got_upd == ref_upd);
                CHECK(compare_bf16_vs_f64(got_x, ref_x).rel_l2 < 8.0e-3);
                CHECK(rel_l2_f32_vs_f64(got_next, ref_next) < 8.0e-3);
            }

            // C) standalone hc_mix on selected M
            if (M == 1 || M == 16 || M == 64 || M == max_m) {
                std::vector<double> ref_x, ref_next;
                reference_hc_mix_f64(hres, wd.host_w, wu.host_w, wi.host_w, H, M, ref_x, ref_next);
                auto dz    = upload_bf16(dev, {H, 4, M}, hres);
                auto dx    = alloc_tensor(dev, DType::BF16, {H, M});
                auto dnext = alloc_tensor(dev, DType::FP32, {4, M});
                poison_mix(ws_buf, dx, dnext, exec);
                hc_mix(dz.tensor, w, ws, dx.tensor, dnext.tensor, exec, opts_a8);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                std::vector<std::uint16_t> got_x(ref_x.size());
                std::vector<float> got_next(ref_next.size());
                CUDA_CHECK(cudaMemcpy(got_x.data(), dx.tensor.data, got_x.size() * 2U, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_next.data(), dnext.tensor.data, got_next.size() * 4U, cudaMemcpyDeviceToHost));
                const double tol_x = (M >= 48) ? 2.5e-2 : 8.0e-3;
                CHECK(compare_bf16_vs_f64(got_x, ref_x).rel_l2 < tol_x);
                CHECK(rel_l2_f32_vs_f64(got_next, ref_next) < 8.0e-3);
            }
        }
    };

    // Qwen4-35B-A3B FP8 (H=2048, R=256) spanning all 3 regimes + multi-slab (1200 > 1024 / 384)
    test_fp8_geometry(2048, 256, {1, 2, 3, 4, 8, 16, 32, 47, 48, 64, 128, 384, 1200}, false);
    // FP8 inject weight path too
    test_fp8_geometry(2048, 256, {1, 16, 64}, true);
    // Qwen3.8-Flash-Next FP8 (H=2560, R=320, BK=64 up ring + BR=160 cluster=2 down!)
    test_fp8_geometry(2560, 320, {1, 4, 16, 64, 192}, false);
    // Qwen4-27B Dense FP8 (H=5120, R=640, BR=160 cluster=4 down + 5-step BK=128 up ring!)
    test_fp8_geometry(5120, 640, {1, 4, 16, 48, 128, 600}, false);
}

TEST_CASE("hc_mix & hc_combine_mix BF16 (Flash-Next H=2560 R=320) & Generic Regime D (H=3072 R=192)") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    auto test_bf16_geometry = [&](int H, int R, const std::vector<int>& ms) {
        const int D = H * 4;
        const float w_scale = 1.0F / std::sqrt(static_cast<float>(D));
        auto wd = make_bf16_weight(dev, R, D, 8001 + H, w_scale * 2.0F);
        auto wu = make_bf16_weight(dev, D, R, 8102 + H, 1.0F / std::sqrt(static_cast<float>(R)));
        auto wi = make_bf16_weight(dev, 4, D, 8203 + H, w_scale * 2.0F);
        HcMixWeights w{wd.dev_w, wu.dev_w, wi.dev_w};

        const int max_m = *std::max_element(ms.begin(), ms.end());
        const std::size_t ws_bytes = std::max(
            hc_mix_workspace_capacity_bytes(w, H, 1, max_m),
            hc_combine_mix_workspace_capacity_bytes(w, H, 1, max_m));
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(4096, ws_bytes));
        WorkspaceArena ws(ws_buf.span());

        const auto hnw = make_host_bf16(static_cast<std::size_t>(H) * 4, 8304 + H, 0.25F);
        auto dnw       = upload_bf16(dev, {H, 4}, hnw);

        for (int M : ms) {
            const auto hres = make_host_bf16(static_cast<std::size_t>(D) * M, 8400 + H + M, 0.8F);
            const auto hblk = make_host_bf16(static_cast<std::size_t>(H) * M, 8500 + H + M, 0.5F);
            const auto hinj = make_host_f32(static_cast<std::size_t>(4) * M, 8600 + H + M, 1.0F);

            std::vector<std::uint16_t> ref_upd;
            std::vector<double> ref_x, ref_next;
            reference_hc_combine_mix_f64(hres, hblk, hinj, hnw, 1e-6F, wd.host_w, wu.host_w,
                                         wi.host_w, H, M, ref_upd, ref_x, ref_next);
            auto dres  = upload_bf16(dev, {H, 4, M}, hres);
            auto dblk  = upload_bf16(dev, {H, M}, hblk);
            auto dinj  = upload_f32(dev, {4, M}, hinj);
            auto dx    = alloc_tensor(dev, DType::BF16, {H, M});
            auto dnext = alloc_tensor(dev, DType::FP32, {4, M});
            poison_mix(ws_buf, dx, dnext, exec);
            hc_combine_mix(dres.tensor, dblk.tensor, dinj.tensor, dnw.tensor, 1e-6F, w, ws,
                           dres.tensor, dx.tensor, dnext.tensor, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            std::vector<std::uint16_t> got_upd(ref_upd.size());
            std::vector<std::uint16_t> got_x(ref_x.size());
            std::vector<float> got_next(ref_next.size());
            CUDA_CHECK(cudaMemcpy(got_upd.data(), dres.tensor.data, got_upd.size() * 2U, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_x.data(), dx.tensor.data, got_x.size() * 2U, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_next.data(), dnext.tensor.data, got_next.size() * 4U, cudaMemcpyDeviceToHost));
            CHECK(got_upd == ref_upd);
            CHECK(compare_bf16_vs_f64(got_x, ref_x).rel_l2 < 8.0e-3);
            CHECK(rel_l2_f32_vs_f64(got_next, ref_next) < 8.0e-3);

            // Also standalone hc_mix
            std::vector<double> ref_x2, ref_next2;
            reference_hc_mix_f64(hres, wd.host_w, wu.host_w, wi.host_w, H, M, ref_x2, ref_next2);
            auto dz = upload_bf16(dev, {H, 4, M}, hres);
            poison_mix(ws_buf, dx, dnext, exec);
            hc_mix(dz.tensor, w, ws, dx.tensor, dnext.tensor, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaMemcpy(got_x.data(), dx.tensor.data, got_x.size() * 2U, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_next.data(), dnext.tensor.data, got_next.size() * 4U, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got_x, ref_x2).rel_l2 < 8.0e-3);
            CHECK(rel_l2_f32_vs_f64(got_next, ref_next2) < 8.0e-3);
        }
    };

    // Qwen3.8-Flash-Next BF16 (H=2560, R=320) across all 3 regimes + multi-slab
    test_bf16_geometry(2560, 320, {1, 2, 4, 16, 47, 48, 64, 192, 512});
    // Generalized Regime D fallback (H=3072, R=192, arbitrary non-hardcoded geometry!)
    test_bf16_geometry(3072, 192, {1, 17, 64});
}

TEST_CASE("Final HC mix uses down/up only, standalone and fused with weighted or unit add") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    struct Case {
        QType qtype;
        int H, R, M;
        ActivationPolicy policy;
        bool unit;
    };
    constexpr auto fp8 = QType::FP8_E4M3FN_ROW_BF16;
    constexpr auto a8 = ActivationPolicy::AllowA8;
    constexpr auto a16 = ActivationPolicy::A16Only;
    const Case cases[] = {
        {QType::BF16, 2560, 320, 1, a16, false},
        {QType::BF16, 2560, 320, 17, a16, true},
        {fp8, 2048, 256, 4, a8, true},
        {fp8, 2048, 256, 16, a16, false},
        {fp8, 2048, 256, 65, a8, false},
        {fp8, 5120, 640, 1, a8, false},
        {QType::BF16, 128, 64, 7, a16, true},
        {QType::Q8_G32_FP16, 128, 64, 3, a16, false},
        {QType::NVFP4, 128, 128, 7, ActivationPolicy::AllowA4, true},
    };
    for (auto [qt, H, R, M, policy, unit] : cases) {
        INFO("H=" << H << " R=" << R << " M=" << M << " unit=" << unit);
        const int D = kHcStreams * H;
        auto wd = make_test_weight(dev, qt, R, D, 103, 0.035F);
        auto wu = make_test_weight(dev, qt, D, R, 105, 0.045F);
        prepare_test_weight(wd, exec);
        prepare_test_weight(wu, exec);
        const HcFinalMixWeights weights{wd.weight, wu.weight};
        const HcMixOptions opts{policy};
        const auto res = make_host_bf16(D * M, 13, 0.9F);
        const auto blk = make_host_bf16(H * M, 14, 0.5F);
        const auto nw = make_host_bf16(D, 15, 0.2F);
        const auto inj = make_host_f32(kHcStreams * M, 16, 1.0F);
        auto dr = upload_bf16(dev, {H, kHcStreams, M}, res);
        auto db = upload_bf16(dev, {H, M}, blk);
        auto dn = upload_bf16(dev, {H, kHcStreams}, nw);
        auto di = upload_f32(dev, {kHcStreams, M}, inj);
        auto dx = alloc_tensor(dev, DType::BF16, {H, M});
        auto du = alloc_tensor(dev, DType::BF16, {H, kHcStreams, M});
        const Tensor prev = unit ? Tensor{} : di.tensor;
        for (bool combine : {false, true}) {
            const auto capacity = combine
                ? hc_combine_mix_workspace_capacity_bytes(weights, H, 1, M, opts)
                : hc_mix_workspace_capacity_bytes(weights, H, 1, M, opts);
            CanaryDeviceBuffer scratch(dev.device_id(), capacity);
            test_poison::poison_u8_ff(scratch.span(), cuda_stream_of(exec));
            test_poison::poison_bf16_qnan(dx.buf, cuda_stream_of(exec));
            if (combine && unit) { test_poison::poison_bf16_qnan(du.buf, cuda_stream_of(exec)); }
            WorkspaceArena ws(scratch.span());
            std::vector<double> ref;
            std::vector<std::uint16_t> updated;
            Tensor& dst = unit ? du.tensor : dr.tensor;
            if (combine) {
                reference_hc_combine_mix_f64(res, blk, unit ? std::span<const float>{} : inj, nw,
                                             1e-6F, wd.host_view, wu.host_view, H, M, updated, ref);
            } else {
                reference_hc_mix_f64(res, wd.host_view, wu.host_view, H, M, ref);
            }
            auto launch = [&] {
                if (combine) {
                    hc_combine_mix(dr.tensor, db.tensor, prev, dn.tensor, 1e-6F, weights, ws,
                                   dst, dx.tensor, exec, opts);
                } else {
                    hc_mix(dr.tensor, weights, ws, dx.tensor, exec, opts);
                }
            };
            if (M == 4) {
                cudaGraph_t graph{};
                cudaGraphExec_t instance{};
                CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeGlobal));
                launch();
                CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
                CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(instance, cuda_stream_of(exec)));
                dev.synchronize();
                CUDA_CHECK(cudaGraphExecDestroy(instance));
                CUDA_CHECK(cudaGraphDestroy(graph));
            } else {
                launch();
                dev.synchronize();
            }
            CHECK(scratch.verify_guards());
            if (combine) {
                std::vector<std::uint16_t> got(updated.size());
                CUDA_CHECK(cudaMemcpy(got.data(), dst.data, got.size() * 2, cudaMemcpyDeviceToHost));
                CHECK(got == updated);
            }
            std::vector<std::uint16_t> got(ref.size());
            CUDA_CHECK(cudaMemcpy(got.data(), dx.tensor.data, got.size() * 2, cudaMemcpyDeviceToHost));
            const double tol = qt == QType::NVFP4 ? 0.05 : (qt == fp8 && M >= 48 ? 0.025 : 0.008);
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < tol);
        }
    }
}

TEST_CASE("FP8 HC combine_mix H=5120 PDL CUDA Graph replay respects ACQBULK under poisoned producer") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    constexpr int H = 5120, R = 640, D = H * 4;
    constexpr int kReplays = 8;
    const float w_scale = 1.0F / std::sqrt(static_cast<float>(D));
    auto wd = make_fp8_row_weight(dev, R, D, 11001, w_scale * 2.0F);
    auto wu = make_fp8_row_weight(dev, D, R, 12002, 1.0F / std::sqrt(static_cast<float>(R)));
    auto wi = make_fp8_row_weight(dev, 4, D, 13003, w_scale * 2.0F);
    HcMixWeights w{wd.dev_w, wu.dev_w, wi.dev_w};

    HcMixOptions opts_pdl{ActivationPolicy::AllowA8, true};
    const std::size_t ws_bytes = hc_combine_mix_workspace_capacity_bytes(w, H, 1, 4, opts_pdl);
    DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(4096, ws_bytes));
    WorkspaceArena ws(ws_buf.span());
    const auto hnw = make_host_bf16(static_cast<std::size_t>(D), 14004, 0.25F);
    auto dnw       = upload_bf16(dev, {H, 4}, hnw);

    for (int M : {1, 4}) {
        const auto hres = make_host_bf16(static_cast<std::size_t>(D) * M, 15000 + M, 0.8F);
        const auto hblk = make_host_bf16(static_cast<std::size_t>(H) * M, 16000 + M, 0.5F);
        const auto hinj = make_host_f32(static_cast<std::size_t>(4) * M, 17000 + M, 1.0F);

        std::vector<std::uint16_t> ref_upd;
        std::vector<double> ref_x, ref_next;
        reference_hc_combine_mix_f64(hres, hblk, hinj, hnw, 1e-6F, wd.host_w, wu.host_w, wi.host_w,
                                     H, M, ref_upd, ref_x, ref_next);

        auto dres0    = upload_bf16(dev, {H, 4, M}, hres);
        auto dres     = upload_bf16(dev, {H, 4, M}, hres);
        auto dblk_src = upload_bf16(dev, {H, M}, hblk);
        auto dblk_dst = alloc_tensor(dev, DType::BF16, {H, M});
        auto dinj     = upload_f32(dev, {4, M}, hinj);
        auto dx       = alloc_tensor(dev, DType::BF16, {H, M});
        auto dnext    = alloc_tensor(dev, DType::FP32, {4, M});

        const std::size_t blk_elems = static_cast<std::size_t>(H) * M;
        const unsigned grid         = static_cast<unsigned>((blk_elems + 255) / 256);

        cudaGraph_t graph{};
        cudaGraphExec_t gexec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        pdl_delayed_copy_bf16_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const std::uint16_t*>(dblk_src.tensor.data),
            static_cast<std::uint16_t*>(dblk_dst.tensor.data), blk_elems);
        hc_combine_mix(dres.tensor, dblk_dst.tensor, dinj.tensor, dnw.tensor, 1e-6F, w, ws,
                       dres.tensor, dx.tensor, dnext.tensor, exec, opts_pdl);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));

        std::vector<std::uint16_t> got_upd(ref_upd.size());
        std::vector<std::uint16_t> got_x(ref_x.size());
        std::vector<float> got_next(ref_next.size());
        for (int r = 0; r < kReplays; ++r) {
            CUDA_CHECK(cudaMemcpyAsync(dres.tensor.data, dres0.tensor.data, ref_upd.size() * 2U,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(dblk_dst.tensor.data, 0x5A, blk_elems * 2U, stream));
            poison_mix(ws_buf, dx, dnext, exec);
            CUDA_CHECK(cudaGraphLaunch(gexec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(got_upd.data(), dres.tensor.data, got_upd.size() * 2U, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_x.data(), dx.tensor.data, got_x.size() * 2U, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_next.data(), dnext.tensor.data, got_next.size() * 4U, cudaMemcpyDeviceToHost));
            INFO("H=5120 M=" << M << " replay=" << r);
            CHECK(got_upd == ref_upd);
            CHECK(compare_bf16_vs_f64(got_x, ref_x).rel_l2 < 8.0e-3);
            CHECK(rel_l2_f32_vs_f64(got_next, ref_next) < 8.0e-3);
        }
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
    }
}

} // TEST_SUITE
