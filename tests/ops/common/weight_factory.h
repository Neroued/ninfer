#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ops/common/linear/reference.h"
#include "ops/common/numeric/math.h"
#include "ops/common/quant/nvfp4.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::test_util {

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline float uniform_f32(std::uint64_t idx, std::uint64_t seed, float lo, float hi) noexcept {
    const std::uint64_t r = splitmix64(idx ^ (seed * 0x9e3779b97f4a7c15ULL));
    const double u        = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

struct TestWeightBundle {
    DeviceBuffer dev_buf;
    Weight weight{};
    std::vector<std::uint8_t> host_bytes;
    common::HostWeightView host_view{};
    std::uint64_t model_weight_bytes = 0;
};

inline TestWeightBundle make_test_weight(const DeviceContext& dev, QType qtype, std::int32_t n,
                                         std::int32_t k, std::uint64_t seed = 0x1234ULL,
                                         float extent = 0.08F, bool host_mirror = true) {
    TestWeightBundle b{};
    const auto dev_id = dev.device_id();

    if (qtype == QType::BF16) {
        const std::size_t bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(k) * 2ULL;
        b.host_bytes.resize(bytes);
        auto* h = reinterpret_cast<std::uint16_t*>(b.host_bytes.data());
        for (std::size_t i = 0; i < static_cast<std::size_t>(n) * k; ++i) {
            h[i] = common::float_to_bf16_bits_rn(uniform_f32(i, seed, -extent, extent));
        }
        b.dev_buf = DeviceBuffer(dev_id, bytes);
        CUDA_CHECK(cudaMemcpy(b.dev_buf.data(), b.host_bytes.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = b.dev_buf.data();
        b.weight.payload_bytes   = bytes;
        b.weight.qtype           = QType::BF16;
        b.weight.layout          = QuantLayout::Contiguous;
        b.weight.qdata           = b.dev_buf.data();
        b.weight.n               = n;
        b.weight.k               = k;
        b.weight.shape[0]        = n;
        b.weight.shape[1]        = k;
        b.weight.padded_shape[0] = n;
        b.weight.padded_shape[1] = k;
        b.weight.ndim            = 2;
        b.model_weight_bytes     = bytes;
        if (host_mirror) {
            b.host_view = {QType::BF16, QuantLayout::Contiguous, n, k, k, b.host_bytes.data(),
                           nullptr, nullptr, 1.0F};
        } else {
            b.host_bytes.clear();
            b.host_bytes.shrink_to_fit();
        }
        return b;
    }

    if (qtype == QType::Q4_G64_FP16 || qtype == QType::Q5_G64_FP16 ||
        qtype == QType::Q6_G64_FP16 || qtype == QType::Q8_G32_FP16) {
        const int bits      = qtype == QType::Q4_G64_FP16 ? 4
                            : qtype == QType::Q5_G64_FP16 ? 5
                            : qtype == QType::Q6_G64_FP16 ? 6
                                                          : 8;
        const int gsz       = (bits == 8) ? 32 : 64;
        const int high_bpg  = (bits == 5) ? 8 : (bits == 6 ? 16 : 0);
        const int limit     = (1 << (bits - 1)) - 1;
        const int padded_k  = common::round_up(k, 128);
        const std::size_t groups =
            static_cast<std::size_t>(n) * static_cast<std::size_t>(padded_k / gsz);
        const std::size_t low_bytes   = groups * 32ULL;
        const std::size_t high_bytes  = groups * static_cast<std::size_t>(high_bpg);
        const std::size_t scale_bytes = groups * 2ULL;
        const std::size_t high_off    = common::align_up<256>(low_bytes);
        const std::size_t scale_off   = high_off + common::align_up<256>(high_bytes);
        const std::size_t total_bytes = scale_off + scale_bytes;

        b.host_bytes.assign(total_bytes, 0);
        auto* low    = b.host_bytes.data();
        auto* high   = high_bytes ? (b.host_bytes.data() + high_off) : nullptr;
        auto* scales = reinterpret_cast<std::uint16_t*>(b.host_bytes.data() + scale_off);

        const std::size_t gpr = static_cast<std::size_t>(padded_k / gsz);
        for (std::size_t g = 0; g < groups; ++g) {
            const int start = static_cast<int>(g % gpr) * gsz;
            unsigned codes[64]{};
            for (int j = 0; j < gsz; ++j) {
                const int code =
                    (start + j < k)
                        ? static_cast<int>(splitmix64((g * gsz + j) ^ seed) %
                                           static_cast<std::uint64_t>(2 * limit + 1)) -
                              limit
                        : 0;
                codes[j] = static_cast<unsigned>(code) & ((1U << bits) - 1U);
            }
            for (int j = 0; j < 32; ++j) {
                low[g * 32 + j] = (bits == 8)
                                      ? static_cast<std::uint8_t>(codes[j])
                                      : static_cast<std::uint8_t>((codes[2 * j] & 15U) |
                                                                  ((codes[2 * j + 1] & 15U) << 4));
            }
            for (int j = 0; j < high_bpg; ++j) {
                unsigned packed    = 0;
                const int per_byte = 8 / (bits - 4);
                for (int l = 0; l < per_byte; ++l) {
                    packed |= (codes[j * per_byte + l] >> 4) << (l * (bits - 4));
                }
                high[g * high_bpg + j] = static_cast<std::uint8_t>(packed);
            }
            const float sc =
                (extent / static_cast<float>(limit)) * uniform_f32(g, seed ^ 0x51ca1eULL, 0.5F, 1.5F);
            const __half hval = __float2half_rn(sc);
            std::memcpy(&scales[g], &hval, sizeof(std::uint16_t));
        }

        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        CUDA_CHECK(cudaMemcpy(b.dev_buf.data(), b.host_bytes.data(), total_bytes,
                              cudaMemcpyHostToDevice));
                              CUDA_CHECK(cudaStreamSynchronize(nullptr));
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.high_plane_bytes = high_bytes;
        b.weight.qtype           = qtype;
        b.weight.group_size      = static_cast<std::uint32_t>(gsz);
        b.weight.layout          = QuantLayout::RowSplit;
        b.weight.qdata           = dp;
        b.weight.qhigh           = high_bytes ? (dp + high_off) : nullptr;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::FP16;
        b.weight.n               = n;
        b.weight.k               = k;
        b.weight.group           = gsz;
        b.weight.shape[0]        = n;
        b.weight.shape[1]        = k;
        b.weight.padded_shape[0] = n;
        b.weight.padded_shape[1] = padded_k;
        b.weight.ndim            = 2;
        b.model_weight_bytes     = low_bytes + high_bytes + scale_bytes;
        if (host_mirror) {
            b.host_view = {qtype, QuantLayout::RowSplit, n, k, padded_k, low, high, scales, 1.0F};
        } else {
            b.host_bytes.clear();
            b.host_bytes.shrink_to_fit();
        }
        return b;
    }

    if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        const std::size_t scale_off   = common::align_up<256>(code_bytes);
        const std::size_t scale_bytes = static_cast<std::size_t>(n) * 2ULL;
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes  = b.host_bytes.data();
        auto* scales = reinterpret_cast<std::uint16_t*>(b.host_bytes.data() + scale_off);
        for (std::size_t i = 0; i < code_bytes; ++i) {
            codes[i] = __nv_fp8_e4m3(uniform_f32(i, seed, -224.0F, 224.0F)).__x;
        }
        for (std::int32_t r = 0; r < n; ++r) {
            scales[r] = common::float_to_bf16_bits_rn(
                (extent / 224.0F) * uniform_f32(static_cast<std::uint64_t>(r), seed ^ 0x51ca1eULL, 0.5F, 1.5F));
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        CUDA_CHECK(cudaMemcpy(b.dev_buf.data(), b.host_bytes.data(), total_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.qtype           = qtype;
        b.weight.layout          = QuantLayout::RowScale;
        b.weight.qdata           = dp;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::BF16;
        b.weight.n = b.weight.shape[0] = b.weight.padded_shape[0] = n;
        b.weight.k = b.weight.shape[1] = b.weight.padded_shape[1] = k;
        b.weight.ndim        = 2;
        b.model_weight_bytes = code_bytes + scale_bytes;
        if (host_mirror) {
            b.host_view = {qtype, QuantLayout::RowScale, n, k, k, codes, nullptr, scales, 1.0F};
        } else {
            b.host_bytes.clear();
            b.host_bytes.shrink_to_fit();
        }
        return b;
    }

    if (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) {
        if (n % 128 != 0 || k % 64 != 0) {
            throw std::invalid_argument("NVFP4 test weight requires n%128==0 and k%64==0");
        }
        const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 2);
        const std::size_t scale_off   = common::align_up<256>(code_bytes);
        const std::size_t scale_bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 16);
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes        = b.host_bytes.data();
        auto* scales       = b.host_bytes.data() + scale_off;
        const float wscale = (qtype == QType::NVFP4_MUL) ? 0.015625F : 64.0F;
        for (std::size_t i = 0; i < code_bytes; ++i) {
            const auto lo = static_cast<std::uint8_t>(splitmix64((2 * i) ^ seed) & 15U);
            const auto hi = static_cast<std::uint8_t>(splitmix64((2 * i + 1) ^ seed) & 15U);
            codes[i]      = static_cast<std::uint8_t>(lo | (hi << 4));
        }
        const int gpr = k / 16;
        for (int r = 0; r < n; ++r) {
            for (int g = 0; g < gpr; ++g) {
                const auto off = common::nvfp4_scale_byte_offset(r, g, k);
                const float sv = (extent * 64.0F / 6.0F) *
                                 uniform_f32(static_cast<std::uint64_t>(r) * gpr + g,
                                             seed ^ 0x51ca1eULL, 0.5F, 1.5F);
                scales[off] = __nv_fp8_e4m3(sv).__x;
            }
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        CUDA_CHECK(cudaMemcpy(b.dev_buf.data(), b.host_bytes.data(), total_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.qtype           = qtype;
        b.weight.group_size      = 16;
        b.weight.group           = 16;
        b.weight.layout          = QuantLayout::BlockScaleK16M128x4;
        b.weight.qdata           = dp;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::FP8_E4M3FN;
        b.weight.weight_scale    = wscale;
        b.weight.input_scale     = (qtype == QType::NVFP4) ? 16.0F : 0.0F;
        b.weight.n = b.weight.shape[0] = b.weight.padded_shape[0] = n;
        b.weight.k = b.weight.shape[1] = b.weight.padded_shape[1] = k;
        b.weight.ndim        = 2;
        b.model_weight_bytes = code_bytes + scale_bytes;
        if (host_mirror) {
            b.host_view = {qtype, QuantLayout::BlockScaleK16M128x4, n, k, k, codes, nullptr, scales,
                           wscale};
        } else {
            b.host_bytes.clear();
            b.host_bytes.shrink_to_fit();
        }
        return b;
    }

    if (qtype == QType::MXFP8) {
        if (k % 32 != 0) { throw std::invalid_argument("MXFP8 test weight requires k%32==0"); }
        const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        const std::size_t scale_off   = common::align_up<256>(code_bytes);
        const std::size_t scale_bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 32);
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes  = b.host_bytes.data();
        auto* scales = b.host_bytes.data() + scale_off;
        for (std::size_t i = 0; i < code_bytes; ++i) {
            codes[i] = __nv_fp8_e4m3(uniform_f32(i, seed, -224.0F, 224.0F)).__x;
        }
        for (std::size_t i = 0; i < scale_bytes; ++i) {
            // UE8M0 exponents around 2^-11 .. 2^-13 (biased by 127 -> 114..116)
            scales[i] = static_cast<std::uint8_t>(114 + (splitmix64(i ^ seed) % 3));
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        CUDA_CHECK(cudaMemcpy(b.dev_buf.data(), b.host_bytes.data(), total_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.qtype           = qtype;
        b.weight.group_size      = 32;
        b.weight.group           = 32;
        b.weight.layout          = QuantLayout::RowGroupScale;
        b.weight.qdata           = dp;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::UE8M0;
        b.weight.n = b.weight.shape[0] = b.weight.padded_shape[0] = n;
        b.weight.k = b.weight.shape[1] = b.weight.padded_shape[1] = k;
        b.weight.ndim        = 2;
        b.model_weight_bytes = code_bytes + scale_bytes;
        if (host_mirror) {
            b.host_view = {qtype, QuantLayout::RowGroupScale, n, k, k, codes, nullptr, scales, 1.0F};
        } else {
            b.host_bytes.clear();
            b.host_bytes.shrink_to_fit();
        }
        return b;
    }

    if (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
        const std::size_t code_bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        const std::size_t scale_off  = common::align_up<256>(code_bytes);
        const std::size_t nb_m       = static_cast<std::size_t>(common::div_up(n, 128));
        const std::size_t nb_k       = static_cast<std::size_t>(common::div_up(k, 128));
        const std::size_t scale_bytes = nb_m * nb_k * sizeof(float);
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes  = b.host_bytes.data();
        auto* scales = reinterpret_cast<float*>(b.host_bytes.data() + scale_off);
        for (std::size_t i = 0; i < code_bytes; ++i) {
            codes[i] = __nv_fp8_e4m3(uniform_f32(i, seed, -224.0F, 224.0F)).__x;
        }
        for (std::size_t i = 0; i < nb_m * nb_k; ++i) {
            scales[i] = (extent / 224.0F) * uniform_f32(i, seed ^ 0x51ca1eULL, 0.5F, 1.5F);
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        CUDA_CHECK(cudaMemcpy(b.dev_buf.data(), b.host_bytes.data(), total_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.qtype           = qtype;
        b.weight.group_size      = 128;
        b.weight.group           = 128;
        b.weight.layout          = QuantLayout::BlockScaleM128K128;
        b.weight.qdata           = dp;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::FP32;
        b.weight.n = b.weight.shape[0] = b.weight.padded_shape[0] = n;
        b.weight.k = b.weight.shape[1] = b.weight.padded_shape[1] = k;
        b.weight.ndim        = 2;
        b.model_weight_bytes = code_bytes + scale_bytes;
        if (host_mirror) {
            b.host_view = {qtype, QuantLayout::BlockScaleM128K128, n, k, k, codes, nullptr, scales,
                           1.0F};
        } else {
            b.host_bytes.clear();
            b.host_bytes.shrink_to_fit();
        }
        return b;
    }

    throw std::invalid_argument("make_test_weight: unsupported QType");
}

struct CanaryDeviceBuffer {
    static constexpr std::size_t kGuardBytes = 4096;
    static constexpr std::uint8_t kPoison    = 0xA5U;
    DeviceBuffer backing;
    std::size_t payload_bytes = 0;

    CanaryDeviceBuffer(std::int32_t dev_id, std::size_t bytes)
        : backing(dev_id, bytes + 2 * kGuardBytes), payload_bytes(bytes) {
        CUDA_CHECK(cudaMemset(backing.data(), kPoison, bytes + 2 * kGuardBytes));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    MemorySpan span() noexcept {
        return backing.span().subspan(kGuardBytes, payload_bytes);
    }

    bool verify_guards() const {
        std::vector<std::uint8_t> pre(kGuardBytes), post(kGuardBytes);
        auto* base = reinterpret_cast<const std::uint8_t*>(backing.data());
        CUDA_CHECK(cudaMemcpy(pre.data(), base, kGuardBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(post.data(), base + kGuardBytes + payload_bytes, kGuardBytes,
                              cudaMemcpyDeviceToHost));
        for (auto v : pre) {
            if (v != kPoison) { return false; }
        }
        for (auto v : post) {
            if (v != kPoison) { return false; }
        }
        return true;
    }
};

} // namespace ninfer::ops::test_util
