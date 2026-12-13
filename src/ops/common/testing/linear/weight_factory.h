#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/weight_preparer.h"
#include "common/numeric/math.h"
#include "common/quant/nvfp4.h"
#include "common/testing/linear/reference.h"
#include "common/testing/prng.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::test_util {

namespace detail {

[[nodiscard]] inline std::uint16_t float_to_fp16_bits_rn(float v) noexcept {
    if (v == 0.0F) { return 0; }
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000U;
    const int exp            = static_cast<int>((u >> 23) & 0xFFU) - 127 + 15;
    const std::uint32_t mant = u & 0x007FFFFFU;
    if (exp <= 0) { return static_cast<std::uint16_t>(sign); }
    if (exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7BFFU); }
    const std::uint32_t round_bit = (mant >> 12) & 1U;
    const std::uint32_t shifted   = (mant >> 13) + round_bit;
    if (shifted == 0x400U) {
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp + 1) << 10));
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | shifted);
}

[[nodiscard]] inline std::uint8_t float_to_fp8_e4m3fn_rn(float v) noexcept {
    if (v == 0.0F) { return 0; }
    const bool neg = v < 0.0F;
    const float av = std::min(std::fabs(v), 448.0F);
    std::uint32_t raw = 0;
    if (av < 0.015625F) {
        const float scaled = av * 512.0F;
        raw                = static_cast<std::uint32_t>(scaled);
        const float frac   = scaled - static_cast<float>(raw);
        if (frac > 0.5F || (frac == 0.5F && (raw & 1U) != 0U)) { ++raw; }
    } else {
        std::uint32_t u = 0;
        std::memcpy(&u, &av, 4);
        const std::uint32_t exp_fp8 = ((u >> 23) & 0xFFU) - 120U;
        const std::uint32_t mant    = (u >> 20) & 7U;
        raw                         = (exp_fp8 << 3) | mant;
        const std::uint32_t rem     = u & 0xFFFFFU;
        if (rem > 0x80000U || (rem == 0x80000U && (raw & 1U) != 0U)) { ++raw; }
        if (raw > 0x7EU) { raw = 0x7EU; }
    }
    return static_cast<std::uint8_t>(raw | (neg ? 0x80U : 0x00U));
}

inline void upload_bytes_sync(const DeviceContext& dev, DeviceBuffer& dst, const std::vector<std::uint8_t>& src) {
    if (!src.empty()) {
        ninfer::copy_bytes(dst.span(),
                           ConstMemorySpan{reinterpret_cast<const std::byte*>(src.data()),
                                           src.size(), MemoryKind::Cpu, -1},
                           dev.compute_view());
    }
}

} // namespace detail

struct TestWeightBundle {
    DeviceBuffer dev_buf;
    Weight weight{};
    std::vector<std::uint8_t> host_bytes;
    common::HostWeightView host_view{};
    std::uint64_t model_weight_bytes = 0;
};

inline void prepare_test_weight(TestWeightBundle& bundle, const ExecutionView& exec) {
    const auto preparer = make_weight_preparer();
    const std::uint64_t shape[]{static_cast<std::uint64_t>(bundle.weight.n),
                                static_cast<std::uint64_t>(bundle.weight.k)};
    const auto bytes = bundle.dev_buf.span();
    const WeightParent parent{weight_geometry(bundle.weight.qtype, bundle.weight.layout, shape),
                              bytes.kind, bytes.device_id, bytes.data, {}};
    preparer->prepare_device_weight(parent, bytes, exec);
}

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
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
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
            scales[g] = detail::float_to_fp16_bits_rn(sc);
        }

        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
        auto* dp                  = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind      = MemoryKind::Device;
        b.weight.device_id        = dev_id;
        b.weight.payload          = dp;
        b.weight.payload_bytes    = total_bytes;
        b.weight.high_plane_bytes = high_bytes;
        b.weight.qtype            = qtype;
        b.weight.group_size       = static_cast<std::uint32_t>(gsz);
        b.weight.layout           = QuantLayout::RowSplit;
        b.weight.qdata            = dp;
        b.weight.qhigh            = high_bytes ? (dp + high_off) : nullptr;
        b.weight.scales           = dp + scale_off;
        b.weight.scale_dtype      = DType::FP16;
        b.weight.n                = n;
        b.weight.k                = k;
        b.weight.group            = gsz;
        b.weight.shape[0]         = n;
        b.weight.shape[1]         = k;
        b.weight.padded_shape[0]  = n;
        b.weight.padded_shape[1]  = padded_k;
        b.weight.ndim             = 2;
        b.model_weight_bytes      = low_bytes + high_bytes + scale_bytes;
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
            codes[i] = detail::float_to_fp8_e4m3fn_rn(uniform_f32(i, seed, -224.0F, 224.0F));
        }
        for (std::int32_t r = 0; r < n; ++r) {
            scales[r] = common::float_to_bf16_bits_rn(
                (extent / 224.0F) * uniform_f32(static_cast<std::uint64_t>(r), seed ^ 0x51ca1eULL, 0.5F, 1.5F));
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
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
                scales[off] = detail::float_to_fp8_e4m3fn_rn(sv);
            }
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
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
            codes[i] = detail::float_to_fp8_e4m3fn_rn(uniform_f32(i, seed, -224.0F, 224.0F));
        }
        for (std::size_t i = 0; i < scale_bytes; ++i) {
            scales[i] = static_cast<std::uint8_t>(114 + (splitmix64(i ^ seed) % 3));
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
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

    if (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
        qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) {
        const bool is_fp32           = (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32);
        const std::size_t code_bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        const std::size_t scale_off  = common::align_up<256>(code_bytes);
        const std::size_t nb_m       = static_cast<std::size_t>(common::div_up(n, 128));
        const std::size_t nb_k       = static_cast<std::size_t>(common::div_up(k, 128));
        const std::size_t sw         = is_fp32 ? sizeof(float) : sizeof(std::uint16_t);
        const std::size_t scale_bytes = nb_m * nb_k * sw;
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes = b.host_bytes.data();
        for (std::size_t i = 0; i < code_bytes; ++i) {
            codes[i] = detail::float_to_fp8_e4m3fn_rn(uniform_f32(i, seed, -224.0F, 224.0F));
        }
        if (is_fp32) {
            auto* scales = reinterpret_cast<float*>(b.host_bytes.data() + scale_off);
            for (std::size_t i = 0; i < nb_m * nb_k; ++i) {
                scales[i] = (extent / 224.0F) * uniform_f32(i, seed ^ 0x51ca1eULL, 0.5F, 1.5F);
            }
        } else {
            auto* scales = reinterpret_cast<std::uint16_t*>(b.host_bytes.data() + scale_off);
            for (std::size_t i = 0; i < nb_m * nb_k; ++i) {
                scales[i] = common::float_to_bf16_bits_rn(
                    (extent / 224.0F) * uniform_f32(i, seed ^ 0x51ca1eULL, 0.5F, 1.5F));
            }
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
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
        b.weight.scale_dtype     = is_fp32 ? DType::FP32 : DType::BF16;
        b.weight.n = b.weight.shape[0] = b.weight.padded_shape[0] = n;
        b.weight.k = b.weight.shape[1] = b.weight.padded_shape[1] = k;
        b.weight.ndim        = 2;
        b.model_weight_bytes = code_bytes + scale_bytes;
        if (host_mirror) {
            b.host_view = {qtype, QuantLayout::BlockScaleM128K128, n, k, k, codes, nullptr,
                           b.host_bytes.data() + scale_off, 1.0F};
        } else {
            b.host_bytes.clear();
            b.host_bytes.shrink_to_fit();
        }
        return b;
    }

    if (qtype == QType::FP4_E2M1_G256_FP32) {
        if (k % 256 != 0) { throw std::invalid_argument("FP4_E2M1_G256_FP32 test weight requires k%256==0"); }
        const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 2);
        const std::size_t scale_off   = common::align_up<256>(code_bytes);
        const std::size_t groups      = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 256);
        const std::size_t scale_bytes = groups * sizeof(float);
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes  = b.host_bytes.data();
        auto* scales = reinterpret_cast<float*>(b.host_bytes.data() + scale_off);
        for (std::size_t i = 0; i < code_bytes; ++i) {
            const auto lo = static_cast<std::uint8_t>(splitmix64((2 * i) ^ seed) & 15U);
            const auto hi = static_cast<std::uint8_t>(splitmix64((2 * i + 1) ^ seed) & 15U);
            codes[i]      = static_cast<std::uint8_t>(lo | (hi << 4));
        }
        for (std::size_t g = 0; g < groups; ++g) {
            scales[g] = (extent / 6.0F) * uniform_f32(g, seed ^ 0x51ca1eULL, 0.5F, 1.5F);
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.qtype           = qtype;
        b.weight.group_size      = 256;
        b.weight.group           = 256;
        b.weight.layout          = QuantLayout::RowGroupScale;
        b.weight.qdata           = dp;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::FP32;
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

    if (qtype == QType::INT8_ROW_FP32) {
        const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        const std::size_t scale_off   = common::align_up<256>(code_bytes);
        const std::size_t scale_bytes = static_cast<std::size_t>(n) * sizeof(float);
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes  = reinterpret_cast<std::int8_t*>(b.host_bytes.data());
        auto* scales = reinterpret_cast<float*>(b.host_bytes.data() + scale_off);
        for (std::size_t i = 0; i < code_bytes; ++i) {
            const int q = static_cast<int>(splitmix64(i ^ seed) % 255ULL) - 127;
            codes[i]    = static_cast<std::int8_t>(q);
        }
        for (std::int32_t r = 0; r < n; ++r) {
            scales[r] = (extent / 127.0F) *
                        uniform_f32(static_cast<std::uint64_t>(r), seed ^ 0x51ca1eULL, 0.5F, 1.5F);
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.qtype           = qtype;
        b.weight.layout          = QuantLayout::RowScale;
        b.weight.qdata           = dp;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::FP32;
        b.weight.n = b.weight.shape[0] = b.weight.padded_shape[0] = n;
        b.weight.k = b.weight.shape[1] = b.weight.padded_shape[1] = k;
        b.weight.ndim        = 2;
        b.model_weight_bytes = code_bytes + scale_bytes;
        if (host_mirror) {
            b.host_view = {qtype, QuantLayout::RowScale, n, k, k, b.host_bytes.data(), nullptr,
                           scales, 1.0F};
        } else {
            b.host_bytes.clear();
            b.host_bytes.shrink_to_fit();
        }
        return b;
    }

    if (qtype == QType::INT4_ROW_FP32) {
        if (k % 2 != 0) { throw std::invalid_argument("INT4_ROW_FP32 test weight requires k%2==0"); }
        const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 2);
        const std::size_t scale_off   = common::align_up<256>(code_bytes);
        const std::size_t scale_bytes = static_cast<std::size_t>(n) * sizeof(float);
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes  = b.host_bytes.data();
        auto* scales = reinterpret_cast<float*>(b.host_bytes.data() + scale_off);
        for (std::size_t i = 0; i < code_bytes; ++i) {
            const int q0  = static_cast<int>(splitmix64((2 * i) ^ seed) % 15ULL) - 7;
            const int q1  = static_cast<int>(splitmix64((2 * i + 1) ^ seed) % 15ULL) - 7;
            const auto n0 = static_cast<std::uint8_t>(q0 & 0x0f);
            const auto n1 = static_cast<std::uint8_t>(q1 & 0x0f);
            codes[i]      = static_cast<std::uint8_t>(n0 | (n1 << 4));
        }
        for (std::int32_t r = 0; r < n; ++r) {
            scales[r] = (extent / 7.0F) *
                        uniform_f32(static_cast<std::uint64_t>(r), seed ^ 0x51ca1eULL, 0.5F, 1.5F);
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.qtype           = qtype;
        b.weight.layout          = QuantLayout::RowScale;
        b.weight.qdata           = dp;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::FP32;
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

    if (qtype == QType::INT4_G128_FP32 || qtype == QType::INT4_G256_FP32) {
        const std::int32_t gsz = (qtype == QType::INT4_G128_FP32) ? 128 : 256;
        if (k % gsz != 0) {
            throw std::invalid_argument("INT4 group test weight requires k % group_size == 0");
        }
        const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 2);
        const std::size_t scale_off   = common::align_up<256>(code_bytes);
        const std::size_t groups      = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / gsz);
        const std::size_t scale_bytes = groups * sizeof(float);
        const std::size_t total_bytes = scale_off + scale_bytes;
        b.host_bytes.assign(total_bytes, 0);
        auto* codes  = b.host_bytes.data();
        auto* scales = reinterpret_cast<float*>(b.host_bytes.data() + scale_off);
        for (std::size_t i = 0; i < code_bytes; ++i) {
            const int q0  = static_cast<int>(splitmix64((2 * i) ^ seed) % 15ULL) - 7;
            const int q1  = static_cast<int>(splitmix64((2 * i + 1) ^ seed) % 15ULL) - 7;
            const auto n0 = static_cast<std::uint8_t>(q0 & 0x0f);
            const auto n1 = static_cast<std::uint8_t>(q1 & 0x0f);
            codes[i]      = static_cast<std::uint8_t>(n0 | (n1 << 4));
        }
        for (std::size_t g = 0; g < groups; ++g) {
            scales[g] = (extent / 7.0F) * uniform_f32(g, seed ^ 0x51ca1eULL, 0.5F, 1.5F);
        }
        b.dev_buf = DeviceBuffer(dev_id, total_bytes);
        detail::upload_bytes_sync(dev, b.dev_buf, b.host_bytes);
        auto* dp                 = reinterpret_cast<std::uint8_t*>(b.dev_buf.data());
        b.weight.memory_kind     = MemoryKind::Device;
        b.weight.device_id       = dev_id;
        b.weight.payload         = dp;
        b.weight.payload_bytes   = total_bytes;
        b.weight.qtype           = qtype;
        b.weight.group_size      = static_cast<std::uint32_t>(gsz);
        b.weight.group           = gsz;
        b.weight.layout          = QuantLayout::RowGroupScale;
        b.weight.qdata           = dp;
        b.weight.scales          = dp + scale_off;
        b.weight.scale_dtype     = DType::FP32;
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

    throw std::invalid_argument("make_test_weight: unsupported QType");
}

} // namespace ninfer::ops::test_util
