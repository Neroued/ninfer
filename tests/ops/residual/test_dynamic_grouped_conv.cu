#include "ninfer/ops/residual/dynamic_grouped_conv.h"

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/tensor.h"
#include "common/testing/residual/reference.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "../common/test_support.h"

#include <cuda_runtime.h>
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

OwnedTensor alloc_tensor(const DeviceContext& dev, DType dt, std::initializer_list<std::int32_t> dims) {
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

} // namespace

TEST_SUITE("ops_residual_dynamic_grouped_conv") {

TEST_CASE("dynamic_grouped_conv side 0/1, residual in/out-of-place, valid_columns, PDL + Graph") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    auto run_case = [&](int H, int W, int B, int group_size, int side, bool combined_delta,
                        bool with_res, bool inplace_res, bool with_valid, bool pdl_dep,
                        bool use_graph) {
        const int G      = H / group_size;
        const int d_rows = combined_delta ? (4 * G) : (2 * G);
        const std::uint64_t seed =
            static_cast<std::uint64_t>(H) * 31 + static_cast<std::uint64_t>(W) * 17 +
            static_cast<std::uint64_t>(B) * 13 + static_cast<std::uint64_t>(side) * 7;
        auto hx    = make_host_bf16(static_cast<std::size_t>(H) * W * B, seed + 1, 0.8F);
        auto hbase = make_host_bf16(static_cast<std::size_t>(H) * 2 * 2, seed + 2, 0.4F);
        auto hdel  = make_host_bf16(static_cast<std::size_t>(d_rows) * W * B, seed + 3, 0.3F);
        auto hres  = make_host_bf16(static_cast<std::size_t>(H) * W * B, seed + 4, 0.5F);
        std::vector<std::int32_t> hvalid(static_cast<std::size_t>(B));
        for (int b = 0; b < B; ++b) {
            const int count = with_valid ? b % (W + 1) : W;
            hvalid[b] = count;
            const int first = b * W + count;
            std::fill_n(hx.begin() + first * H, (W - count) * H, test_poison::kBf16QuietNaN);
            std::fill_n(hdel.begin() + first * d_rows, (W - count) * d_rows,
                        test_poison::kBf16QuietNaN);
            if (with_res) {
                // Inactive residual bytes include signed zero and noncanonical NaN payloads.
                constexpr std::uint16_t payloads[] = {0xFFC1U, 0x8000U, 0x7FC5U};
                for (int i = first * H; i < (b + 1) * W * H; ++i) {
                    if (i % 4 != 3) { hres[i] = payloads[i % 4]; }
                }
            }
        }

        std::vector<double> ref;
        reference_dynamic_grouped_conv_f64(
            hx, hbase, true, hdel, d_rows, combined_delta ? (side * 2 * G) : 0,
            with_res ? std::span<const std::uint16_t>(hres) : std::span<const std::uint16_t>{},
            with_valid ? std::span<const std::int32_t>(hvalid) : std::span<const std::int32_t>{},
            H, W, B, group_size, side, ref);
        auto dx    = upload_bf16(dev, {H, W, B}, hx);
        auto dbase = upload_bf16(dev, {H, 2, 2}, hbase);
        auto ddel  = upload_bf16(dev, {d_rows, W, B}, hdel);
        auto dres  = upload_bf16(dev, {H, W, B}, hres);
        auto dout  = alloc_tensor(dev, DType::BF16, {H, W, B});
        auto dval  = alloc_tensor(dev, DType::I32, {B});
        h2d_sync(dval.tensor.data, hvalid.data(),
                 static_cast<std::size_t>(B) * sizeof(std::int32_t));

        Tensor& out_ref = (with_res && inplace_res) ? dres.tensor : dout.tensor;
        if (!inplace_res) { test_poison::poison_bf16_qnan(dout.buf, cuda_stream_of(exec)); }
        DynamicGroupedConvOptions opts{};
        opts.group_size    = group_size;
        opts.side          = side;
        opts.residual      = with_res ? &dres.tensor : nullptr;
        opts.valid_columns = with_valid ? &dval.tensor : nullptr;
        opts.pdl_dependent = pdl_dep;

        if (use_graph) {
            cudaGraph_t graph{};
            cudaGraphExec_t graph_exec{};
            CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeGlobal));
            dynamic_grouped_conv(dx.tensor, dbase.tensor, ddel.tensor, out_ref, exec, opts);
            CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(graph_exec, cuda_stream_of(exec)));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            dynamic_grouped_conv(dx.tensor, dbase.tensor, ddel.tensor, out_ref, exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        }

        std::vector<std::uint16_t> got(static_cast<std::size_t>(H) * W * B);
        CUDA_CHECK(cudaMemcpy(got.data(), out_ref.data, got.size() * 2ULL, cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            for (int i = (b * W + hvalid[b]) * H; i < (b + 1) * W * H; ++i) {
                CHECK(got[i] == (with_res ? hres[i] : 0x0000U));
                // Exclude the byte-copy contract from the live floating-point error.
                got[i] = 0;
            }
        }
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 5.0e-3);
    };

    run_case(5120, 8, 4, 16, 0, true, false, false, false, false, false);
    run_case(5120, 8, 4, 16, 1, true, true, false, false, true, false);
    run_case(5120, 8, 4, 16, 1, false, true, true, true, true, true);
    for (bool residual : {false, true}) {
        run_case(5120, 1, 4, 16, 0, true, residual, false, true, false, true);
        run_case(60, 4, 5, 4, 0, true, residual, false, true, false, false);
        run_case(64, 4, 5, 4, 1, false, residual, false, true, true, true);
        run_case(5120, 4, 5, 16, 1, true, residual, false, true, false, false);
    }
    run_case(5120, 1, 4, 16, 0, true, true, true, true, false, true);
    run_case(60, 4, 6, 4, 0, true, true, true, true, false, true);
    run_case(5120, 4, 6, 16, 0, true, true, true, true, false, true);
    run_case(64, 5, 2, 4, 1, false, true, true, false, false, false);
}

} // TEST_SUITE
