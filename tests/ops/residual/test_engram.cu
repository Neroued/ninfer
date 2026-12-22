#include "ninfer/ops/residual/engram.h"

#include "ninfer/core/device.h"
#include "common/testing/residual/engram_reference.h"
#include "../common/test_support.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

struct GuardedTensor {
    CanaryDeviceBuffer storage;
    Tensor t;

    GuardedTensor(const DeviceContext& dev, DType type, std::initializer_list<int> dims,
                  const void* src = nullptr, std::size_t offset = 0)
        : storage(dev.device_id(), Tensor::metadata(type, dims).bytes() + offset),
          t(storage.span().subspan(offset, storage.payload_bytes - offset), type, dims) {
        if (src) { h2d_sync(t.data, src, t.bytes()); }
    }

    std::vector<std::uint16_t> read_bf16() const {
        std::vector<std::uint16_t> result(t.numel());
        CUDA_CHECK(cudaMemcpy(result.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost));
        return result;
    }
};

template <class Launch, class Verify>
void exercise(cudaStream_t stream, bool graph, Launch launch, Verify verify) {
    cudaGraph_t g{};
    cudaGraphExec_t executable{};
    if (graph) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&executable, g, nullptr, nullptr, 0));
    }
    for (int i = 0; i < (graph ? 2 : 1); ++i) {
        if (graph) {
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
        } else {
            launch();
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        verify();
    }
    if (graph) {
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
}

void check_dequant(const DeviceContext& dev, int cols, int dim, int tokens, bool offset = false) {
    CAPTURE(cols);
    CAPTURE(dim);
    CAPTURE(tokens);
    const auto exec  = dev.compute_view();
    const int stride = dim + dim / 32;
    std::vector<std::uint8_t> data(tokens * cols * stride);
    constexpr std::uint8_t edges[] = {0, 1, 127, 254, 255, 126, 120, 132};
    for (int r = 0; r < tokens * cols; ++r) {
        auto* row = data.data() + r * stride;
        // Every 2048 rows enumerate all 256 x 256 payload/scale combinations
        // in the first group, including both NaN codes and zero times infinity.
        for (int d = 0; d < dim; ++d) { row[d] = static_cast<std::uint8_t>(d + r * 32); }
        for (int i = 0; i < dim / 32; ++i) {
            row[dim + i] = tokens < 2048 ? edges[(r + i) % 8] : static_cast<std::uint8_t>(r / 8 + i);
        }
    }
    GuardedTensor src(dev, DType::U8, {stride, cols, tokens}, data.data(), offset ? 1 : 0);
    GuardedTensor dst(dev, DType::BF16, {dim * cols, tokens}, nullptr, offset ? 2 : 0);
    if (tokens == 3) { src.t = src.t.reshape({stride * cols, tokens}); }
    std::vector<double> expected;
    reference_engram_mxfp8_dequant_f64(data, tokens, cols, dim, expected);
    exercise(
        cuda_stream_of(exec), tokens == 6,
        [&] { engram_mxfp8_dequant(src.t, cols, dim, dst.t, exec); },
        [&] {
            const auto got = dst.read_bf16();
            for (std::size_t i = 0; i < got.size(); ++i) {
                // Host invalid operations (zero times infinity) may set the NaN sign.
                const float ref = static_cast<float>(expected[i]);
                const auto bits = float_to_bf16_bits_rn(std::isnan(ref) ? std::abs(ref) : ref);
                if (got[i] == bits) { continue; }
                CAPTURE(i);
                REQUIRE(got[i] == bits);
            }
            memset_sync(dst.t.data, 0xA5, dst.t.bytes());
        });
    CHECK(src.storage.verify_guards());
    CHECK(dst.storage.verify_guards());
}

TEST_CASE("engram MXFP8 dequantization matches FP64 across row strides and graph replays") {
    DeviceContext dev(0);
    for (int cols : {1, 8, 24}) {
        for (int dim : {32, 128, 256, 512}) {
            for (int t : {1, 3, 6, 48, 257, 2048}) { check_dequant(dev, cols, dim, t); }
        }
    }
    check_dequant(dev, 24, 256, 3, true);
}

void check_gate(const DeviceContext& dev, int h, int streams, int tokens, DType dtype,
                bool edges = false, bool offset = false) {
    CAPTURE(h);
    CAPTURE(streams);
    CAPTURE(tokens);
    CAPTURE(static_cast<int>(dtype));
    const auto exec  = dev.compute_view();
    const int stride = h * streams;
    auto key         = make_host_bf16(stride * tokens, 451);
    auto residual    = make_host_bf16(stride * tokens, 452);
    auto value       = make_host_bf16(h * tokens, 453);
    auto weight      = make_host_f32(stride, 454, 1.0F);
    if (edges) {
        // Correlated and anticorrelated streams, a negative dot below the clamp,
        // and exact zero. Cancellation against value makes the clamp observable.
        std::fill(key.begin(), key.end(), float_to_bf16_bits_rn(1.0F));
        std::fill(residual.begin(), residual.end(), float_to_bf16_bits_rn(1.0F));
        std::fill(value.begin(), value.end(), float_to_bf16_bits_rn(-2.0F));
        for (int s = 0; s < streams; ++s) {
            constexpr float weights[] = {1.0F, -1.0F, -1e-10F, 0.0F};
            std::fill_n(weight.begin() + s * h, h, weights[s]);
        }
        std::fill_n(key.begin() + stride, stride, 0);
        std::fill_n(residual.begin() + 2 * stride, stride, 0);
        std::fill_n(key.begin() + 3 * stride, stride, float_to_bf16_bits_rn(1e-11F));
        std::fill_n(residual.begin() + 3 * stride, stride, float_to_bf16_bits_rn(1e-11F));
    }
    std::vector<double> w64(weight.begin(), weight.end());
    std::vector<std::uint16_t> w16(stride);
    if (dtype == DType::BF16) {
        for (int i = 0; i < stride; ++i) {
            w16[i] = float_to_bf16_bits_rn(weight[i]);
            w64[i] = bf16_bits_to_float(w16[i]);
        }
    }
    GuardedTensor k(dev, DType::BF16, {h, streams, tokens}, key.data(), offset ? 2 : 0);
    GuardedTensor v(dev, DType::BF16, {h, tokens}, value.data());
    GuardedTensor w(dev, dtype, {h, streams},
                    dtype == DType::FP32 ? static_cast<void*>(weight.data())
                                         : static_cast<void*>(w16.data()));
    GuardedTensor x(dev, DType::BF16, {h, streams, tokens});
    GuardedTensor y(dev, DType::BF16, {h, streams, tokens});
    GuardedTensor m(dev, DType::U8, {tokens});
    std::vector<double> expected;
    const EngramGateParams params{};
    reference_engram_gated_residual_f64(key, value, w64, residual, {}, h, streams, tokens, params,
                                        expected);
    // The active result is independent of the mask. Reuse it for all three
    // mask types and both alias modes, checking inactive words separately.
    for (int mode : {0, 1, 2}) {
        CAPTURE(mode);
        std::vector<std::uint8_t> mask(tokens, mode == 1 ? 0x80 : 1);
        Tensor active;
        if (mode != 0) {
            for (int t = 0; t < tokens; t += 3) { mask[t] = 0; }
            active = Tensor(m.storage.span(), mode == 1 ? DType::U8 : DType::BOOL, {tokens});
            h2d_sync(active.data, mask.data(), mask.size());
            residual[0] = 0x7FA1U;
            residual[1] = 0x8000U;
        }
        for (bool inplace : {false, true}) {
            CAPTURE(inplace);
            auto& out    = inplace ? x : y;
            auto restore = [&] {
                h2d_sync(x.t.data, residual.data(), x.t.bytes());
                if (!inplace) { memset_sync(y.t.data, 0xA5, y.t.bytes()); }
            };
            restore();
            exercise(
                cuda_stream_of(exec), tokens == 6,
                [&] { engram_gated_residual(k.t, v.t, w.t, x.t, active, params, out.t, exec); },
                [&] {
                    const auto got = out.read_bf16();
                    for (int t = 0; t < tokens; ++t) {
                        const int base = t * stride;
                        if (mask[t] == 0) {
                            REQUIRE(std::equal(got.begin() + base, got.begin() + base + stride,
                                               residual.begin() + base));
                            continue;
                        }
                        for (int i = base; i < base + stride; ++i) {
                            // BF16 RN unit roundoff plus absolute FP32 gate error near zero.
                            const double limit = std::abs(expected[i]) / 256.0 + 3e-6;
                            const float actual = bf16_bits_to_float(got[i]);
                            if (std::abs(actual - expected[i]) <= limit) { continue; }
                            CAPTURE(i);
                            CAPTURE(actual);
                            CAPTURE(expected[i]);
                            REQUIRE(std::abs(actual - expected[i]) <= limit);
                        }
                    }
                    if (tokens == 6) { restore(); }
                });
            CHECK(out.storage.verify_guards());
        }
    }
    CHECK(k.storage.verify_guards());
    CHECK(v.storage.verify_guards());
    CHECK(w.storage.verify_guards());
    CHECK(m.storage.verify_guards());
}

TEST_CASE("engram gated residual matches FP64 and preserves masked BF16 bits") {
    DeviceContext dev(0);
    for (auto type : {DType::BF16, DType::FP32}) {
        for (int h : {64, 512, 4096, 5120}) {
            for (int s : {1, 2, 4}) {
                for (int t : {1, 6, 48, 512, 2048}) { check_gate(dev, h, s, t, type); }
            }
        }
        check_gate(dev, 5120, 4, 6, type, true);
        check_gate(dev, 144, 4, 6, type, true);
        check_gate(dev, 5120, 4, 6, type, false, true);
    }
}

} // namespace
