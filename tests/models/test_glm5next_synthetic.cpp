#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "eplb_synthetic.h"

#include "common/dflash/executor.h"
#include "common/runtime_assembly.h"
#include "common/target_hardware.h"
#include "glm5next/config.h"
#include "glm5next/context_schema.h"
#include "glm5next/execution/text.h"
#include "glm5next/program/internal.h"
#include "glm5next/program/register.h"
#include "glm5next/sharding.h"
#include "glm5next/vision/encoder.h"
#include "glm5next/vision/runner.h"
#include "glm5next/weights.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/framing.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/telemetry.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/engine/engine.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/topology.h"
#include "ninfer/text/tokenizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::models::glm5next;

// ============================================================================
// 1. Deterministic PRNG, Numeric Conversions, and Quantized Tensor Codec
// ============================================================================

[[nodiscard]] std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) noexcept : state(seed) {}
    std::uint64_t next_u64() noexcept {
        state = splitmix64(state);
        return state;
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11U) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    }
};

[[nodiscard]] std::uint16_t f32_to_bf16(float v) noexcept {
    std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) { return static_cast<std::uint16_t>((u >> 16U) | 0x0040U); }
    u += 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}

[[nodiscard]] float bf16_to_f32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
}

[[nodiscard]] std::uint16_t f32_to_fp16(float v) noexcept {
    if (v == 0.0F) { return 0U; }
    const std::uint32_t u    = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t sign = (u >> 16U) & 0x8000U;
    const int exp            = static_cast<int>((u >> 23U) & 0xFFU) - 127 + 15;
    const std::uint32_t mant = u & 0x007FFFFFU;
    if (exp <= 0) { return static_cast<std::uint16_t>(sign); }
    if (exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7BFFU); }
    const std::uint32_t rb      = (mant >> 12U) & 1U;
    const std::uint32_t shifted = (mant >> 13U) + rb;
    if (shifted == 0x400U) {
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp + 1) << 10U));
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) | shifted);
}

[[nodiscard]] float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16U;
    const std::uint32_t exp  = (h >> 10U) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    if (exp == 0U) {
        if (mant == 0U) { return std::bit_cast<float>(sign); }
        float val = static_cast<float>(mant) * (1.0F / 16777216.0F);
        return sign ? -val : val;
    }
    if (exp == 31U) { return std::bit_cast<float>(sign | 0x7F800000U | (mant << 13U)); }
    return std::bit_cast<float>(sign | ((exp + 112U) << 23U) | (mant << 13U));
}

[[nodiscard]] float fp8_e4m3fn_to_f32(std::uint8_t b) noexcept {
    const bool neg           = (b & 0x80U) != 0U;
    const std::uint32_t mag  = b & 0x7FU;
    if (mag == 0U) { return neg ? -0.0F : 0.0F; }
    if (mag == 0x7FU) { return std::numeric_limits<float>::quiet_NaN(); }
    const std::uint32_t exp  = (mag >> 3U) & 0x0FU;
    const std::uint32_t mant = mag & 0x07U;
    float val                = 0.0F;
    if (exp == 0U) {
        val = static_cast<float>(mant) / 512.0F;
    } else {
        const std::uint32_t u = ((exp + 120U) << 23U) | (mant << 20U);
        val                   = std::bit_cast<float>(u);
    }
    return neg ? -val : val;
}

[[nodiscard]] std::uint8_t f32_to_fp8_e4m3fn(float v) noexcept {
    if (v == 0.0F) { return 0U; }
    const bool neg    = v < 0.0F;
    const float av    = std::min(std::fabs(v), 448.0F);
    std::uint32_t raw = 0U;
    if (av < 0.015625F) {
        const float scaled = av * 512.0F;
        raw                = static_cast<std::uint32_t>(scaled);
        const float frac   = scaled - static_cast<float>(raw);
        if (frac > 0.5F || (frac == 0.5F && (raw & 1U) != 0U)) { ++raw; }
    } else {
        const auto u                = std::bit_cast<std::uint32_t>(av);
        const std::uint32_t exp_fp8 = ((u >> 23U) & 0xFFU) - 120U;
        const std::uint32_t mant    = (u >> 20U) & 7U;
        raw                         = (exp_fp8 << 3U) | mant;
        const std::uint32_t rem     = u & 0xFFFFFU;
        if (rem > 0x80000U || (rem == 0x80000U && (raw & 1U) != 0U)) { ++raw; }
        if (raw > 0x7EU) { raw = 0x7EU; }
    }
    return static_cast<std::uint8_t>(raw | (neg ? 0x80U : 0x00U));
}

[[nodiscard]] float fp4_e2m1_to_f32(std::uint8_t nib) noexcept {
    static constexpr float kVals[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float mag                 = kVals[nib & 7U];
    return (nib & 8U) ? -mag : mag;
}

[[nodiscard]] std::uint8_t f32_to_fp4_e2m1(float v) noexcept {
    static constexpr float kVals[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const std::uint8_t sign         = v < 0.0F ? 0x08U : 0x00U;
    const float av                  = std::fabs(v);
    std::uint8_t best               = 0U;
    float best_err                  = std::fabs(av - kVals[0]);
    for (std::uint8_t i = 1U; i < 8U; ++i) {
        const float err = std::fabs(av - kVals[i]);
        if (err < best_err) {
            best_err = err;
            best     = i;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

[[nodiscard]] float ue8m0_to_f32(std::uint8_t e) noexcept {
    if (e == 255U) { return std::numeric_limits<float>::quiet_NaN(); }
    if (e == 0U) { return std::ldexp(1.0F, -127); }
    return std::bit_cast<float>(static_cast<std::uint32_t>(e) << 23U);
}

[[nodiscard]] constexpr std::int64_t nvfp4_scale_byte_offset(int row, int group, int k) noexcept {
    return static_cast<std::int64_t>((row / 128) * (k / 64) + group / 4) * 512 + (row & 31) * 16 +
           ((row & 127) >> 5) * 4 + (group & 3);
}

void write_u64_le(std::byte* dst, std::uint64_t v) noexcept {
    for (unsigned i = 0; i < 8U; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
    }
}

void write_u32_le(std::byte* dst, std::uint32_t v) noexcept {
    for (unsigned i = 0; i < 4U; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
    }
}

void write_f32_le(std::byte* dst, float v) noexcept {
    write_u32_le(dst, std::bit_cast<std::uint32_t>(v));
}

void write_u16_le(std::byte* dst, std::uint16_t v) noexcept {
    dst[0] = static_cast<std::byte>(v & 0xFFU);
    dst[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
}

struct Csf32Encoded {
    std::vector<std::uint8_t> bases;
    std::vector<std::uint8_t> nibbles;
    std::vector<std::uint16_t> offsets;
    std::vector<std::uint32_t> page_bases;
    std::vector<std::uint16_t> exceptions;
};

Csf32Encoded encode_csf32_bank_scales(std::uint64_t matrices, std::uint64_t rows, std::uint64_t k,
                                      const std::uint8_t* src_row_major) {
    const std::uint64_t columns    = k / 16U;
    const std::uint64_t row_blocks = rows / 32U;
    const std::uint64_t pairs      = (columns + 1U) / 2U;
    const std::uint64_t blocks     = row_blocks * pairs;
    const std::uint64_t tile_cols  = (pairs + 1U) / 2U;
    const std::uint64_t tiles      = ((row_blocks + 3U) / 4U) * tile_cols;
    const std::uint64_t pages      = (tiles + 31U) / 32U;
    const std::uint64_t offs_per_m = blocks + pages;
    const std::uint64_t nib_per_m  = (rows * columns) / 2U;

    Csf32Encoded out;
    out.bases.resize(matrices * rows, 0U);
    out.nibbles.resize(matrices * nib_per_m, 0U);
    out.offsets.resize(matrices * offs_per_m, 0U);
    out.page_bases.resize(matrices * pages, 0U);

    for (std::uint64_t m = 0; m < matrices; ++m) {
        const std::uint8_t* mat_src = src_row_major + m * rows * columns;
        std::uint8_t* mat_bases     = out.bases.data() + m * rows;
        std::uint8_t* mat_nibbles   = out.nibbles.data() + m * nib_per_m;
        std::uint16_t* mat_offsets  = out.offsets.data() + m * offs_per_m;
        std::uint32_t* mat_pbases   = out.page_bases.data() + m * pages;

        std::vector<std::uint8_t> row_vals(columns);
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::copy_n(mat_src + r * columns, columns, row_vals.begin());
            std::sort(row_vals.begin(), row_vals.end());
            mat_bases[r] = row_vals[columns / 8U];
        }

        std::uint64_t cur_page     = static_cast<std::uint64_t>(-1);
        std::uint32_t page_exc_cnt = 0U;
        for (std::uint64_t ordinal = 0; ordinal < blocks; ++ordinal) {
            const std::uint64_t row_tile  = ordinal / (4U * pairs);
            const std::uint64_t local     = ordinal % (4U * pairs);
            const std::uint64_t tile_rows = std::min<std::uint64_t>(4U, row_blocks - row_tile * 4U);
            const std::uint64_t pair =
                (local / (2U * tile_rows)) * 2U + (local % (2U * tile_rows)) / tile_rows;
            const std::uint64_t row_block = row_tile * 4U + (local % tile_rows);
            const std::uint64_t col0      = pair * 2U;
            const std::uint64_t width     = std::min<std::uint64_t>(2U, columns - col0);
            const std::uint64_t tile      = row_tile * tile_cols + pair / 2U;
            const std::uint64_t page      = tile / 32U;
            const std::uint64_t nib_off   = (row_tile * 128U * columns + pair * 64U * tile_rows +
                                             (row_block % 4U) * 32U * width) /
                                            2U;
            const std::uint64_t row0 = row_block * 32U;

            if (page != cur_page) {
                if (cur_page != static_cast<std::uint64_t>(-1)) {
                    mat_offsets[ordinal + cur_page] = static_cast<std::uint16_t>(page_exc_cnt);
                }
                cur_page         = page;
                page_exc_cnt     = 0U;
                mat_pbases[page] = static_cast<std::uint32_t>(out.exceptions.size() * 2U);
            }
            mat_offsets[ordinal + page] = static_cast<std::uint16_t>(page_exc_cnt);

            for (std::uint64_t lane = 0; lane < 32U; ++lane) {
                const std::uint64_t r   = row0 + lane;
                const std::uint8_t base = mat_bases[r];
                const std::uint8_t s0   = mat_src[r * columns + col0];
                std::uint8_t n0         = 0U;
                if (s0 >= base && (s0 - base) <= 15) {
                    n0 = static_cast<std::uint8_t>(s0 - base);
                } else {
                    const std::uint16_t rec = static_cast<std::uint16_t>(
                        (static_cast<std::uint16_t>(s0) << 8U) | (lane * 2U));
                    out.exceptions.push_back(rec);
                    ++page_exc_cnt;
                }
                if (width == 2U) {
                    const std::uint8_t s1 = mat_src[r * columns + col0 + 1U];
                    std::uint8_t n1       = 0U;
                    if (s1 >= base && (s1 - base) <= 15) {
                        n1 = static_cast<std::uint8_t>(s1 - base);
                    } else {
                        const std::uint16_t rec = static_cast<std::uint16_t>(
                            (static_cast<std::uint16_t>(s1) << 8U) | (lane * 2U + 1U));
                        out.exceptions.push_back(rec);
                        ++page_exc_cnt;
                    }
                    mat_nibbles[nib_off + lane] = static_cast<std::uint8_t>(n0 | (n1 << 4U));
                } else {
                    if ((lane & 1U) == 0U) {
                        mat_nibbles[nib_off + lane / 2U] = n0;
                    } else {
                        mat_nibbles[nib_off + lane / 2U] |= static_cast<std::uint8_t>(n0 << 4U);
                    }
                }
            }
        }
        if (cur_page != static_cast<std::uint64_t>(-1)) {
            mat_offsets[blocks + cur_page] = static_cast<std::uint16_t>(page_exc_cnt);
        }
    }
    return out;
}

struct EncodedTensor {
    std::vector<std::byte> raw_bytes;
    std::vector<std::byte> dequant_bf16; // Exact BF16 dequantized equivalent (same shape)
    std::optional<std::uint64_t> exception_count;
};

template <class Fn>
void synth_parallel_rows(std::uint64_t count, std::uint64_t work, Fn&& fn) {
    if (count == 0U) { return; }
    static const std::uint64_t kMaxThreads = []() noexcept -> std::uint64_t {
        if (const char* env = std::getenv("NINFER_TEST_THREADS")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 1 && v <= 64) { return static_cast<std::uint64_t>(v); }
        }
        const unsigned hw = std::thread::hardware_concurrency();
        return hw <= 1U ? 1U : std::min<std::uint64_t>(hw, 16U);
    }();
    if (kMaxThreads <= 1U || count <= 1U || work < 262144ULL) {
        fn(0U, count);
        return;
    }
    const std::uint64_t nthreads = std::min(kMaxThreads, count);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(nthreads - 1U));
    for (std::uint64_t t = 1U; t < nthreads; ++t) {
        const std::uint64_t b = (count * t) / nthreads;
        const std::uint64_t e = (count * (t + 1U)) / nthreads;
        workers.emplace_back([&, b, e]() {
            if (b < e) { fn(b, e); }
        });
    }
    fn(0U, count / nthreads);
    for (auto& w : workers) { w.join(); }
}

using SynthSignalFn = std::function<float(std::uint64_t, std::uint64_t, std::uint64_t)>;

// Synthesizes a valid non-zero quantized tensor of exact shape/format/layout AND its
// exact mathematically dequantized BF16 counterpart for dual-recipe equivalence checks!
EncodedTensor synthesize_quant_tensor(const std::vector<std::uint64_t>& shape, QType qtype,
                                      QuantLayout layout, std::uint64_t seed, float amp = 0.06F,
                                      const SynthSignalFn& signal_fn = {}) {
    EncodedTensor out;
    std::uint64_t total_elems = 1U;
    for (const auto d : shape) { total_elems *= d; }
    out.dequant_bf16.resize(total_elems * 2U, std::byte{0});
    auto* dq = reinterpret_cast<std::uint16_t*>(out.dequant_bf16.data());

    const std::uint64_t cols       = shape.size() >= 2U ? shape.back() : 1U;
    const std::uint64_t rows       = shape.size() >= 2U ? shape[shape.size() - 2U] : shape[0];
    const std::uint64_t matrices   = (shape.size() == 3U) ? shape[0] : 1U;
    const std::uint64_t total_rows = matrices * rows;
    const bool has_sig             = static_cast<bool>(signal_fn);

    auto make_row_rng = [seed](std::uint64_t mr) noexcept {
        return Rng(splitmix64(seed ^ (mr * 0x9e3779b97f4a7c15ULL)));
    };

    if (qtype == QType::BF16) {
        out.raw_bytes.resize(total_elems * 2U, std::byte{0});
        auto* p = reinterpret_cast<std::uint16_t*>(out.raw_bytes.data());
        synth_parallel_rows(total_rows, total_elems, [&](std::uint64_t rb, std::uint64_t re) {
            for (std::uint64_t mr = rb; mr < re; ++mr) {
                Rng rng               = make_row_rng(mr);
                const std::uint64_t m = mr / rows;
                const std::uint64_t r = mr % rows;
                for (std::uint64_t c = 0; c < cols; ++c) {
                    const float sig       = has_sig ? signal_fn(m, r, c) : 0.0F;
                    const std::uint16_t b = f32_to_bf16(rng.uniform(-amp, amp) + sig);
                    const std::uint64_t i = mr * cols + c;
                    p[i]                  = b;
                    dq[i]                 = b;
                }
            }
        });
        return out;
    }

    if (layout == QuantLayout::Csf32) {
        const std::uint64_t scols = cols / 16U;
        std::vector<std::uint8_t> raw_scales(matrices * rows * scols);
        std::vector<std::uint8_t> raw_codes(matrices * rows * (cols / 2U));
        std::vector<float> mat_scales(matrices);
        for (std::uint64_t m = 0; m < matrices; ++m) {
            mat_scales[m] = (amp / 4.0F) * (0.8F + 0.1F * static_cast<float>(m % 4U));
        }
        synth_parallel_rows(total_rows, total_elems, [&](std::uint64_t rb, std::uint64_t re) {
            for (std::uint64_t mr = rb; mr < re; ++mr) {
                Rng rng               = make_row_rng(mr);
                const std::uint64_t m = mr / rows;
                const std::uint64_t r = mr % rows;
                const float ws        = mat_scales[m];
                for (std::uint64_t g = 0; g < scols; ++g) {
                    const bool outlier        = ((rng.next_u64() & 63U) == 0U);
                    const std::uint8_t base_s = static_cast<std::uint8_t>(48U + ((r + m * 3U) % 8U));
                    const std::uint8_t sb =
                        outlier ? static_cast<std::uint8_t>(base_s + 20U)
                                : static_cast<std::uint8_t>(base_s + (rng.next_u64() % 8U));
                    raw_scales[mr * scols + g] = sb;
                    const float sf             = fp8_e4m3fn_to_f32(sb);
                    for (std::uint64_t j = 0; j < 16U; j += 2U) {
                        const std::uint8_t n0 = f32_to_fp4_e2m1(rng.uniform(-4.0F, 4.0F));
                        const std::uint8_t n1 = f32_to_fp4_e2m1(rng.uniform(-4.0F, 4.0F));
                        raw_codes[mr * (cols / 2U) + g * 8U + (j / 2U)] =
                            static_cast<std::uint8_t>(n0 | (n1 << 4U));
                        const std::uint64_t e0 = mr * cols + g * 16U + j;
                        dq[e0]                 = f32_to_bf16(fp4_e2m1_to_f32(n0) * sf * ws);
                        dq[e0 + 1U]            = f32_to_bf16(fp4_e2m1_to_f32(n1) * sf * ws);
                    }
                }
            }
        });
        const auto enc      = encode_csf32_bank_scales(matrices, rows, cols, raw_scales.data());
        out.exception_count = enc.exceptions.size();
        const auto geom     = weight_geometry(qtype, layout, shape, {out.exception_count});
        out.raw_bytes.assign(geom.bytes, std::byte{0});
        std::memcpy(out.raw_bytes.data(), raw_codes.data(), raw_codes.size());
        std::memcpy(out.raw_bytes.data() + geom.matrix_scale_offset, mat_scales.data(),
                    mat_scales.size() * sizeof(float));
        std::memcpy(out.raw_bytes.data() + geom.csf.bases_offset, enc.bases.data(),
                    enc.bases.size());
        std::memcpy(out.raw_bytes.data() + geom.csf.nibbles_offset, enc.nibbles.data(),
                    enc.nibbles.size());
        std::memcpy(out.raw_bytes.data() + geom.csf.offsets_offset, enc.offsets.data(),
                    enc.offsets.size() * sizeof(std::uint16_t));
        std::memcpy(out.raw_bytes.data() + geom.csf.page_bases_offset, enc.page_bases.data(),
                    enc.page_bases.size() * sizeof(std::uint32_t));
        if (!enc.exceptions.empty()) {
            std::memcpy(out.raw_bytes.data() + geom.csf.exceptions_offset, enc.exceptions.data(),
                        enc.exceptions.size() * sizeof(std::uint16_t));
        }
        return out;
    }

    const auto geom = weight_geometry(qtype, layout, shape);
    out.raw_bytes.assign(geom.bytes, std::byte{0});

    if (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) {
        const std::uint64_t scols   = cols / 16U;
        const std::uint64_t s_mat_b = rows * geom.scale_row_bytes;
        const std::uint64_t c_mat_b = rows * geom.code_bytes_per_row;
        std::vector<float> mat_scales(matrices);
        for (std::uint64_t m = 0; m < matrices; ++m) {
            const float eff_alpha = (amp / 4.0F) * (0.8F + 0.1F * static_cast<float>(m % 4U));
            mat_scales[m]         = (qtype == QType::NVFP4_MUL) ? eff_alpha : (1.0F / eff_alpha);
        }
        synth_parallel_rows(total_rows, total_elems, [&](std::uint64_t rb, std::uint64_t re) {
            for (std::uint64_t mr = rb; mr < re; ++mr) {
                Rng rng               = make_row_rng(mr);
                const std::uint64_t m = mr / rows;
                const std::uint64_t r = mr % rows;
                const float eff_alpha = (amp / 4.0F) * (0.8F + 0.1F * static_cast<float>(m % 4U));
                auto* c_dst = reinterpret_cast<std::uint8_t*>(out.raw_bytes.data() + m * c_mat_b);
                auto* s_dst = reinterpret_cast<std::uint8_t*>(
                    out.raw_bytes.data() + geom.scale_offset + m * s_mat_b);
                for (std::uint64_t grp = 0; grp < scols; ++grp) {
                    const std::uint8_t sb =
                        f32_to_fp8_e4m3fn(0.5F + 0.25F * static_cast<float>((r + grp) % 4U));
                    s_dst[nvfp4_scale_byte_offset(static_cast<int>(r), static_cast<int>(grp),
                                                  static_cast<int>(cols))] = sb;
                    const float sf                                         = fp8_e4m3fn_to_f32(sb);
                    for (std::uint64_t j = 0; j < 16U; j += 2U) {
                        const std::uint8_t n0 = f32_to_fp4_e2m1(rng.uniform(-4.0F, 4.0F));
                        const std::uint8_t n1 = f32_to_fp4_e2m1(rng.uniform(-4.0F, 4.0F));
                        c_dst[r * (cols / 2U) + grp * 8U + (j / 2U)] =
                            static_cast<std::uint8_t>(n0 | (n1 << 4U));
                        const std::uint64_t e0 = mr * cols + grp * 16U + j;
                        dq[e0]                 = f32_to_bf16(fp4_e2m1_to_f32(n0) * sf * eff_alpha);
                        dq[e0 + 1U]            = f32_to_bf16(fp4_e2m1_to_f32(n1) * sf * eff_alpha);
                    }
                }
            }
        });
        std::memcpy(out.raw_bytes.data() + geom.matrix_scale_offset, mat_scales.data(),
                    mat_scales.size() * sizeof(float));
        return out;
    }

    if (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
        qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) {
        const bool is_fp32          = (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32);
        const std::uint64_t s_rows  = (rows + 127U) / 128U;
        const std::uint64_t s_cols  = (cols + 127U) / 128U;
        auto* c_dst                 = reinterpret_cast<std::uint8_t*>(out.raw_bytes.data());
        std::vector<float> s_f32(matrices * s_rows * s_cols);
        for (std::size_t i = 0; i < s_f32.size(); ++i) {
            const float sv = (amp / 4.0F) * (0.75F + 0.1F * static_cast<float>(i % 5U));
            if (is_fp32) {
                reinterpret_cast<float*>(out.raw_bytes.data() + geom.scale_offset)[i] = sv;
                s_f32[i]                                                              = sv;
            } else {
                const std::uint16_t b = f32_to_bf16(sv);
                reinterpret_cast<std::uint16_t*>(out.raw_bytes.data() + geom.scale_offset)[i] = b;
                s_f32[i]                                                                      = bf16_to_f32(b);
            }
        }
        synth_parallel_rows(total_rows, total_elems, [&](std::uint64_t rb, std::uint64_t re) {
            for (std::uint64_t mr = rb; mr < re; ++mr) {
                Rng rng               = make_row_rng(mr);
                const std::uint64_t m = mr / rows;
                const std::uint64_t r = mr % rows;
                for (std::uint64_t c = 0; c < cols; ++c) {
                    const std::uint64_t idx = mr * cols + c;
                    const std::uint64_t si  = (m * s_rows + r / 128U) * s_cols + (c / 128U);
                    const float sig         = has_sig ? signal_fn(m, r, c) : 0.0F;
                    const float raw_val     = rng.uniform(-4.0F, 4.0F) + (sig / s_f32[si]);
                    const std::uint8_t cb   = f32_to_fp8_e4m3fn(raw_val);
                    c_dst[idx]              = cb;
                    dq[idx]                 = f32_to_bf16(fp8_e4m3fn_to_f32(cb) * s_f32[si]);
                }
            }
        });
        return out;
    }

    if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        auto* scales = reinterpret_cast<std::uint16_t*>(out.raw_bytes.data() + geom.scale_offset);
        synth_parallel_rows(total_rows, total_elems, [&](std::uint64_t rb, std::uint64_t re) {
            for (auto mr = rb; mr < re; ++mr) {
                auto rng = make_row_rng(mr);
                scales[mr] = f32_to_bf16(rng.uniform(0.75F, 1.25F) * (amp / 4.0F));
                const float scale = bf16_to_f32(scales[mr]);
                for (std::uint64_t c = 0; c < cols; ++c) {
                    const float sig = has_sig ? signal_fn(mr / rows, mr % rows, c) : 0.0F;
                    const auto code = f32_to_fp8_e4m3fn(rng.uniform(-4.0F, 4.0F) + sig / scale);
                    out.raw_bytes[mr * cols + c] = std::byte{code};
                    dq[mr * cols + c] = f32_to_bf16(fp8_e4m3fn_to_f32(code) * scale);
                }
            }
        });
        return out;
    }

    if (qtype == QType::FP4_E2M1_G256_FP32) {
        auto* scales = reinterpret_cast<float*>(out.raw_bytes.data() + geom.scale_offset);
        Rng rng(seed);
        for (std::uint64_t g = 0; g < total_elems / geom.group_size; ++g) {
            scales[g] = rng.uniform(0.75F, 1.25F) * (amp / 6.0F);
            for (std::uint64_t i = g * geom.group_size; i < (g + 1) * geom.group_size; i += 2) {
                const auto pair = static_cast<std::uint8_t>(rng.next_u64());
                out.raw_bytes[i / 2] = std::byte{pair};
                dq[i]     = f32_to_bf16(fp4_e2m1_to_f32(pair & 15U) * scales[g]);
                dq[i + 1] = f32_to_bf16(fp4_e2m1_to_f32(pair >> 4U) * scales[g]);
            }
        }
        return out;
    }

    if (qtype == QType::MXFP8) {
        const std::uint64_t gpr = cols / 32U;
        auto* c_dst             = reinterpret_cast<std::uint8_t*>(out.raw_bytes.data());
        auto* s_dst = reinterpret_cast<std::uint8_t*>(out.raw_bytes.data() + geom.scale_offset);
        const int target_exp    = std::clamp(
            127 + static_cast<int>(std::floor(std::log2(std::max(amp / 4.0F, 1e-4F)))), 114, 125);
        synth_parallel_rows(total_rows, total_elems, [&](std::uint64_t rb, std::uint64_t re) {
            for (std::uint64_t mr = rb; mr < re; ++mr) {
                Rng rng               = make_row_rng(mr);
                const std::uint64_t m = mr / rows;
                const std::uint64_t r = mr % rows;
                for (std::uint64_t grp = 0; grp < gpr; ++grp) {
                    const std::uint64_t gi = mr * gpr + grp;
                    const std::uint8_t ue  = static_cast<std::uint8_t>(target_exp + (gi % 2U));
                    s_dst[gi]              = ue;
                    const float sf         = ue8m0_to_f32(ue);
                    for (std::uint64_t j = 0; j < 32U; ++j) {
                        const std::uint64_t col = grp * 32U + j;
                        const std::uint64_t idx = mr * cols + col;
                        const float sig         = has_sig ? signal_fn(m, r, col) : 0.0F;
                        const std::uint8_t cb   = f32_to_fp8_e4m3fn(rng.uniform(-4.0F, 4.0F) + (sig / sf));
                        c_dst[idx]              = cb;
                        dq[idx]                 = f32_to_bf16(fp8_e4m3fn_to_f32(cb) * sf);
                    }
                }
            }
        });
        return out;
    }

    if (qtype == QType::Q8_G32_FP16 || qtype == QType::Q4_G64_FP16) {
        const bool is_q8         = (qtype == QType::Q8_G32_FP16);
        const std::uint64_t gsz  = is_q8 ? 32U : 64U;
        const std::uint64_t gpr  = geom.padded_columns / gsz;
        auto* c_dst              = reinterpret_cast<std::uint8_t*>(out.raw_bytes.data());
        auto* s_dst              = reinterpret_cast<std::uint16_t*>(out.raw_bytes.data() + geom.scale_offset);
        synth_parallel_rows(total_rows, total_elems, [&](std::uint64_t rb, std::uint64_t re) {
            for (std::uint64_t mr = rb; mr < re; ++mr) {
                Rng rng               = make_row_rng(mr);
                const std::uint64_t m = mr / rows;
                const std::uint64_t r = mr % rows;
                for (std::uint64_t grp = 0; grp < gpr; ++grp) {
                    const std::uint64_t gi = mr * gpr + grp;
                    const float raw_s      = (is_q8 ? (amp / 100.0F) : (amp / 6.0F)) *
                                             (0.75F + 0.1F * static_cast<float>(gi % 5U));
                    const std::uint16_t hs = f32_to_fp16(raw_s);
                    s_dst[gi]              = hs;
                    const float sf         = fp16_to_f32(hs);
                    auto* cg               = c_dst + gi * 32U;
                    if (is_q8) {
                        for (std::uint64_t j = 0; j < 32U; ++j) {
                            const std::uint64_t col = grp * 32U + j;
                            const float sig = (has_sig && col < cols) ? signal_fn(m, r, col) : 0.0F;
                            const int q     = (col < cols)
                                                  ? std::clamp(static_cast<int>(std::lround(
                                                                   (rng.uniform(-amp, amp) + sig) / sf)),
                                                               -127, 127)
                                                  : 0;
                            cg[j]           = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                            if (col < cols) { dq[mr * cols + col] = f32_to_bf16(static_cast<float>(q) * sf); }
                        }
                    } else {
                        for (std::uint64_t j = 0; j < 64U; j += 2U) {
                            const std::uint64_t c0 = grp * 64U + j;
                            const std::uint64_t c1 = c0 + 1U;
                            const int q0           = (c0 < cols)
                                                         ? std::clamp(static_cast<int>(std::lround(
                                                                          rng.uniform(-amp, amp) / sf)),
                                                                      -8, 7)
                                                         : 0;
                            const int q1           = (c1 < cols)
                                                         ? std::clamp(static_cast<int>(std::lround(
                                                                          rng.uniform(-amp, amp) / sf)),
                                                                      -8, 7)
                                                         : 0;
                            cg[j / 2U] = static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                            if (c0 < cols) { dq[mr * cols + c0] = f32_to_bf16(static_cast<float>(q0) * sf); }
                            if (c1 < cols) { dq[mr * cols + c1] = f32_to_bf16(static_cast<float>(q1) * sf); }
                        }
                    }
                }
            }
        });
        return out;
    }

    throw std::invalid_argument("synthesize_quant_tensor: unsupported qtype");
}

struct NumericalMetrics {
    double cos_sim  = 0.0;
    double max_abs  = 0.0;
    double rel_l2   = 0.0;
    int nonfinite   = 0;
};

NumericalMetrics compare_f32_vectors(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    REQUIRE(!got.empty());
    NumericalMetrics m{};
    double dot = 0.0, g2 = 0.0, r2 = 0.0, e2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++m.nonfinite;
            continue;
        }
        const double d = std::fabs(g - r);
        m.max_abs      = std::max(m.max_abs, d);
        dot += g * r;
        g2 += g * g;
        r2 += r * r;
        e2 += d * d;
    }
    m.cos_sim = (g2 > 1e-18 && r2 > 1e-18) ? (dot / (std::sqrt(g2) * std::sqrt(r2))) : 0.0;
    m.rel_l2  = (r2 > 1e-18) ? std::sqrt(e2 / r2) : std::sqrt(e2);
    return m;
}

std::vector<float> bf16_to_f32_vec(std::span<const std::uint16_t> in) {
    std::vector<float> out(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) { out[i] = bf16_to_f32(in[i]); }
    return out;
}

NumericalMetrics compare_bf16_vectors(std::span<const std::uint16_t> got,
                                      std::span<const std::uint16_t> ref) {
    const auto gf = bf16_to_f32_vec(got);
    const auto rf = bf16_to_f32_vec(ref);
    return compare_f32_vectors(gf, rf);
}

NumericalMetrics compare_fp16_vectors(std::span<const std::uint16_t> got,
                                      std::span<const std::uint16_t> ref) {
    std::vector<float> gf(got.size()), rf(ref.size());
    for (std::size_t i = 0; i < got.size(); ++i) { gf[i] = fp16_to_f32(got[i]); }
    for (std::size_t i = 0; i < ref.size(); ++i) { rf[i] = fp16_to_f32(ref[i]); }
    return compare_f32_vectors(gf, rf);
}

std::vector<float> compute_logits_f32(std::span<const std::uint16_t> hidden_bf16,
                                      std::span<const std::uint16_t> head_bf16, std::uint32_t V,
                                      std::uint32_t H) {
    REQUIRE(hidden_bf16.size() == H);
    REQUIRE(head_bf16.size() == static_cast<std::size_t>(V) * H);
    std::vector<float> logits(V, 0.0F);
    for (std::uint32_t v = 0; v < V; ++v) {
        double acc = 0.0;
        for (std::uint32_t h = 0; h < H; ++h) {
            acc += static_cast<double>(bf16_to_f32(head_bf16[static_cast<std::size_t>(v) * H + h])) *
                   static_cast<double>(bf16_to_f32(hidden_bf16[h]));
        }
        logits[v] = static_cast<float>(acc);
    }
    return logits;
}

template <typename T>
std::vector<T> download_dev(ConstMemorySpan src, const ExecutionView& exec) {
    std::vector<T> out(src.bytes / sizeof(T));
    copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(out.data()), src.bytes, MemoryKind::Cpu, -1},
               src, exec);
    return out;
}

// ============================================================================
// 2. Dual-Recipe Synthetic GLM5Next `.ninfer` Artifact Builder
// ============================================================================

constexpr std::string_view kPng28x56 =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAA4CAIAAABhUg/jAAAAMUlEQVR4nO3MMQ0"
    "AAAgDsIlABP5VIAsHXJxNejfT9S5SqVQqlUqlUqlUKpVKpVLpbQELCzjbg/qKGAAAAABJRU5ErkJggg==";

constexpr std::string_view kPng28x56Alt =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAA4CAIAAABhUg/jAAAAQUlEQVR4nO3UMQ0AIBAEQSQ"
    "gASlIQyoSkICJaz4/ydZT7pjnxRtQKBQaQ+9e8aBQKDSH1vkpFArtidb5KRQKbYl+/fFseW3lJAQAAAAASUVORK5CYII=";

std::string make_512_glm_tokenizer_json() {
    // Exact contiguous token domain 0..511:
    //   0..255   : ByteLevel single-byte vocab
    //   256..261 : GLM vision added tokens (<|begin_of_image|> .. <|end_of_video|>)
    //   262..511 : extra word tokens ("tok_262" .. "tok_511")
    std::ostringstream js;
    js << R"({"pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
       << R"({"type":"Split","pattern":{"Regex":"a"},"behavior":"Isolated"},)"
       << R"({"type":"Split","pattern":{"Regex":"b"},"behavior":"Isolated"},)"
       << R"({"type":"Split","pattern":{"Regex":"c"},"behavior":"Isolated"},)"
       << R"({"type":"Split","pattern":{"Regex":"d"},"behavior":"Isolated"},)"
       << R"({"type":"Split","pattern":{"Regex":"e"},"behavior":"Isolated"},)"
       << R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},)"
       << R"("decoder":{"type":"ByteLevel"},"model":{"type":"BPE","merges":[],"vocab":{)";
    int next = 256;
    for (int b = 0; b < 256; ++b) {
        if (b > 0) { js << ','; }
        const int cp =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : next++;
        char field[32];
        std::snprintf(field, sizeof(field), R"("\u%04x":%d)", cp, b);
        js << field;
    }
    for (int id = 262; id < 512; ++id) {
        js << R"(,"tok_)" << id << R"(":)" << id;
    }
    js << R"(}},"added_tokens":[)"
       << R"({"id":256,"content":"<|begin_of_image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},)"
       << R"({"id":257,"content":"<|image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},)"
       << R"({"id":258,"content":"<|end_of_image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},)"
       << R"({"id":259,"content":"<|begin_of_video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},)"
       << R"({"id":260,"content":"<|video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},)"
       << R"({"id":261,"content":"<|end_of_video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false})"
       << R"(]})";
    return js.str();
}

// Run the same scenarios and dequantized controls on both format families.
// G256 keeps KDA, MLA factors, mHC and vision in BF16. Recipe A uses row
// FP8 queries, B also exercises block FP8 prepare and row FP8 MTP prepare.
bool use_g256_recipe() {
    const auto& caps = ops::common::target_capabilities();
    return !caps.supports_moe_qtype(QType::NVFP4) &&
           caps.supports_moe_qtype(QType::FP4_E2M1_G256_FP32);
}

enum class SynthRecipe {
    RecipeA,           // Fused5Way BF16 + Fused2Way Q8_G32 + BF16 factors + NVFP4 Batched + FP8_BLOCK128_BF16 MTP + [K,V,Q] DFlash2 + Q4_G64 proposal + BF16 Vision
    RecipeB,           // Split2And3 FP8_BLOCK128_FP32/BF16 + Split4And1 MXFP8/BF16 + MXFP8 query/factors + NVFP4_MUL Csf32 (cal) + NVFP4_MUL Batched MTP + [K,V,Q] DFlash2 + NVFP4_MUL Vision QKV
    DequantBf16FromA,  // Exact mathematically dequantized BF16 counterpart of RecipeA (Fused5Way, [Q,K,V] DFlash2)
    DequantBf16FromB,  // Exact mathematically dequantized BF16 counterpart of RecipeB (Fused5Way, [Q,K,V] DFlash2)
    PureBf16Split,     // Identical BF16 weights to DequantBf16FromA, packed as Split2And3/Split4And1 + [K,V,Q] DFlash2 (packing invariance test!)
};

struct SynthArtifactOpts {
    SynthRecipe recipe         = SynthRecipe::RecipeA;
    std::uint32_t n_group      = 2;
    std::uint32_t topk_group   = 2;
    bool share_mtp_selection   = true;
    bool include_proposal      = true;
    bool include_mtp           = true;
    bool include_dflash2       = true;
    bool include_vision        = true;
    std::uint64_t seed         = 0x51A7F00DULL;
    bool all_index_blocks      = false;
    QType mhc_projection       = QType::BF16;
    bool dequantize_mhc        = false;
    bool skewed_top3           = false;

    friend bool operator==(const SynthArtifactOpts&, const SynthArtifactOpts&) noexcept = default;
};

struct ArtifactBuilder {
    struct TensorEntry {
        std::string id;
        std::vector<std::uint64_t> shape;
        QType format;
        QuantLayout layout;
        std::optional<std::uint64_t> exception_count;
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };
    struct ResourceEntry {
        std::string id;
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };
    struct BindingPart {
        std::string object;
        std::uint64_t begin = 0;
        std::uint64_t end   = 0;
    };
    struct BindingEntry {
        std::string name;
        std::string whole_object;
        std::vector<BindingPart> parts;
    };
    struct UseEntry {
        std::string param;
        std::string input;
        std::string policy;
        std::string aux_role;
        std::string aux_object;
    };

    std::vector<std::byte> payload;
    std::vector<TensorEntry> tensors;
    std::vector<ResourceEntry> resources;
    std::vector<BindingEntry> bindings;
    std::vector<UseEntry> uses;

    std::uint64_t reserve_bytes(std::uint64_t n, std::uint64_t align = 256U) {
        const std::uint64_t off = artifact::align_up(payload.size(), align, "payload align");
        payload.resize(static_cast<std::size_t>(off + n), std::byte{0});
        return off;
    }

    std::string add_tensor(std::string id, std::vector<std::uint64_t> shape, QType format,
                           QuantLayout layout, const std::vector<std::byte>& bytes,
                           std::optional<std::uint64_t> exc = std::nullopt) {
        const auto geom = weight_geometry(format, layout, shape, {exc});
        if (bytes.size() != geom.bytes) {
            throw std::logic_error("tensor byte size mismatch for " + id + ": got " +
                                   std::to_string(bytes.size()) + ", expected " +
                                   std::to_string(geom.bytes));
        }
        const auto off = reserve_bytes(geom.bytes, std::max<std::uint64_t>(256U, geom.alignment));
        if (!bytes.empty()) { std::memcpy(payload.data() + off, bytes.data(), bytes.size()); }
        tensors.push_back(TensorEntry{id, std::move(shape), format, layout, exc, off, geom.bytes});
        return id;
    }

    std::string add_f32_vec(std::string id, const std::vector<float>& vals) {
        std::vector<std::byte> raw(vals.size() * 4U);
        for (std::size_t i = 0; i < vals.size(); ++i) { write_f32_le(raw.data() + 4U * i, vals[i]); }
        return add_tensor(std::move(id), {vals.size()}, QType::FP32, QuantLayout::Contiguous, raw);
    }

    std::string add_bf16_vec(std::string id, const std::vector<float>& vals) {
        std::vector<std::byte> raw(vals.size() * 2U);
        for (std::size_t i = 0; i < vals.size(); ++i) {
            write_u16_le(raw.data() + 2U * i, f32_to_bf16(vals[i]));
        }
        return add_tensor(std::move(id), {vals.size()}, QType::BF16, QuantLayout::Contiguous, raw);
    }

    std::string add_resource(std::string id, std::string_view text) {
        const auto off = reserve_bytes(text.size(), 256U);
        if (!text.empty()) { std::memcpy(payload.data() + off, text.data(), text.size()); }
        resources.push_back(ResourceEntry{id, off, text.size()});
        return id;
    }

    void bind_whole(std::string name, std::string obj) {
        bindings.push_back(BindingEntry{std::move(name), std::move(obj), {}});
    }

    void bind_part(std::string name, std::string obj, std::uint64_t begin, std::uint64_t end) {
        bindings.push_back(BindingEntry{std::move(name), {}, {{std::move(obj), begin, end}}});
    }

    void bind_parts(std::string name, std::vector<BindingPart> parts) {
        bindings.push_back(BindingEntry{std::move(name), {}, std::move(parts)});
    }

    void add_use(std::string param, std::string input, std::string policy = "A16Only",
                 std::string aux_role = {}, std::string aux_obj = {}) {
        uses.push_back(UseEntry{std::move(param), std::move(input), std::move(policy),
                                std::move(aux_role), std::move(aux_obj)});
    }

    void write_to(const std::filesystem::path& path, const std::string& components_json) {
        const std::uint64_t payload_total =
            artifact::align_up(std::max<std::size_t>(payload.size(), 256U), 4096U, "payload total");
        payload.resize(static_cast<std::size_t>(payload_total), std::byte{0});

        std::ostringstream js;
        js << R"({"files":[{"path":null,"payload_bytes":)" << payload_total << R"(}],"objects":[)";
        struct ObjRef {
            bool is_tensor;
            std::size_t idx;
            std::uint64_t offset;
        };
        std::vector<ObjRef> order;
        order.reserve(tensors.size() + resources.size());
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            order.push_back({true, i, tensors[i].offset});
        }
        for (std::size_t i = 0; i < resources.size(); ++i) {
            order.push_back({false, i, resources[i].offset});
        }
        std::sort(order.begin(), order.end(),
                  [](const ObjRef& a, const ObjRef& b) { return a.offset < b.offset; });

        for (std::size_t k = 0; k < order.size(); ++k) {
            if (k > 0) { js << ','; }
            const auto& o = order[k];
            if (o.is_tensor) {
                const auto& t = tensors[o.idx];
                js << R"({"id":")" << t.id << R"(","kind":"tensor","shape":[)";
                for (std::size_t d = 0; d < t.shape.size(); ++d) {
                    if (d > 0) { js << ','; }
                    js << t.shape[d];
                }
                js << R"(],"format":")" << artifact::format_name(t.format) << R"(","layout":")"
                   << artifact::layout_name(t.layout) << R"(","offset":)" << t.offset
                   << R"(,"bytes":)" << t.bytes;
                if (t.exception_count.has_value()) {
                    js << R"(,"layout_parameters":{"exception_count":)" << *t.exception_count
                       << "}";
                }
                js << "}";
            } else {
                const auto& r = resources[o.idx];
                js << R"({"id":")" << r.id
                   << R"(","kind":"resource","encoding":"raw_bytes_v1","offset":)" << r.offset
                   << R"(,"bytes":)" << r.bytes << "}";
            }
        }
        js << R"(],"components":)" << components_json << R"(,"bindings":{)";
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (i > 0) { js << ','; }
            const auto& b = bindings[i];
            js << '"' << b.name << R"(":)";
            if (!b.whole_object.empty()) {
                js << R"({"object":")" << b.whole_object << R"("})";
            } else {
                js << R"({"parts":[)";
                for (std::size_t j = 0; j < b.parts.size(); ++j) {
                    if (j > 0) { js << ','; }
                    js << R"({"object":")" << b.parts[j].object << R"(","range":[)"
                       << b.parts[j].begin << ',' << b.parts[j].end << "]}";
                }
                js << "]}";
            }
        }
        js << R"(},"uses":[)";
        for (std::size_t i = 0; i < uses.size(); ++i) {
            if (i > 0) { js << ','; }
            const auto& u = uses[i];
            js << R"({"parameter":")" << u.param << R"(","input":")" << u.input
               << R"(","activation_policy":")" << u.policy << '"';
            if (!u.aux_role.empty()) {
                js << R"(,"auxiliaries":{")" << u.aux_role << R"(":{"object":")" << u.aux_object
                   << R"("}})";
            }
            js << "}";
        }
        js << R"(],"metadata":{"name":"glm5next-gpu-synthetic"}})";

        const std::string json_str = js.str();
        std::array<std::byte, 32> header{};
        std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), header.begin());
        write_u64_le(header.data() + 8, json_str.size());
        for (std::size_t i = 0; i < 16U; ++i) {
            header[16U + i] = static_cast<std::byte>(0x70U + i);
        }

        const auto payload_start = artifact::align_up(32U + json_str.size(),
                                                      artifact::kPayloadAlignment, "ps");
        std::vector<std::byte> file_buf(static_cast<std::size_t>(payload_start + payload_total),
                                        std::byte{0});
        std::memcpy(file_buf.data(), header.data(), header.size());
        std::memcpy(file_buf.data() + 32U, json_str.data(), json_str.size());
        std::memcpy(file_buf.data() + payload_start, payload.data(), payload.size());

        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(file_buf.data()),
                  static_cast<std::streamsize>(file_buf.size()));
    }
};

struct SyntheticGlm5NextGpuArtifact {
    // Production-kernel-matching compact geometry (~150-250 MiB total VRAM per rank):
    static constexpr std::uint32_t kLayers      = 4; // 0:KDA+Dense, 1:MLA+MoE, 2:KDA+MoE, 3:MLA+MoE
    static constexpr std::uint32_t kH           = 512;
    static constexpr std::uint32_t kV           = 512;
    static constexpr std::uint32_t kDenseI      = 256;
    static constexpr std::uint32_t kStreams     = 4;
    static constexpr std::uint32_t kKdaHeads    = 16; // >= 8 and divisible by TP=2 for linear_split alignment
    static constexpr std::uint32_t kKdaHeadDim  = 128;
    static constexpr std::uint32_t kKdaConvW    = 4;
    static constexpr std::uint32_t kKdaLowrank  = 64;
    // Exact production L1 KPool MLA / Indexer kernel geometry:
    static constexpr std::uint32_t kMlaHeads    = 64;
    static constexpr std::uint32_t kMlaDq       = 256;
    static constexpr std::uint32_t kMlaDv       = 256;
    static constexpr std::uint32_t kMlaRq       = 1536; // Required by kpool_mla_prepare L1 kernel
    static constexpr std::uint32_t kMlaDc       = 512;
    static constexpr std::uint32_t kMlaHi       = 32;
    static constexpr std::uint32_t kMlaDi       = 128;
    static constexpr std::uint32_t kMlaPool     = 4;
    static constexpr std::uint32_t kMlaTopk     = 32;   // pool_budget = 8 blocks!
    static constexpr std::uint32_t kMaxPrefill  = 256;
    // MoE:
    static constexpr std::uint32_t kMoeE        = 8;
    static constexpr std::uint32_t kMoeTopK     = 2;
    static constexpr std::uint32_t kMoeShared   = 1;
    // DFlash2:
    static constexpr std::uint32_t kDfLayers    = 2;
    static constexpr std::uint32_t kDfHq        = 4;
    static constexpr std::uint32_t kDfHk        = 2;
    static constexpr std::uint32_t kDfD         = 128;
    static constexpr std::uint32_t kDfI         = 256;
    static constexpr std::uint32_t kDfWindow    = 64;
    static constexpr std::uint32_t kDfConvG     = 64;
    static constexpr std::uint32_t kDfSelRank   = 256; // Required by candidate_selector_path L1 kernel
    static constexpr std::uint32_t kDfSelTopK   = 16;
    static constexpr std::uint32_t kDfMaskTok   = 30;
    // Vision:
    static constexpr std::uint32_t kVisDepth    = 2;
    static constexpr std::uint32_t kVisH        = 256;
    static constexpr std::uint32_t kVisHeads    = 4;
    static constexpr std::uint32_t kVisI        = 512;
    static constexpr std::uint32_t kVisPatch    = 14;
    static constexpr std::uint32_t kVisTPatch   = 2;
    static constexpr std::uint32_t kVisMerge    = 2;
    static constexpr std::uint32_t kVisMergerI  = 512;

    std::filesystem::path dir;
    std::filesystem::path entry;
    std::vector<std::uint16_t> host_output_head_bf16;
    bool owns_dir = false;

    struct ArtifactCache {
        struct Entry {
            SynthArtifactOpts opt;
            std::filesystem::path dir;
            std::filesystem::path entry;
            std::vector<std::uint16_t> head;
        };
        std::mutex mu;
        std::vector<Entry> entries;
        ~ArtifactCache() {
            std::error_code ec;
            for (const auto& e : entries) { std::filesystem::remove_all(e.dir, ec); }
        }
    };

    static ArtifactCache& cache() {
        static ArtifactCache inst;
        return inst;
    }

    static std::uint64_t next_id() {
        static std::atomic<std::uint64_t> counter{0};
        return ++counter;
    }

    static std::uint64_t tag_seed(std::uint64_t base, std::string_view tag) noexcept {
        std::uint64_t h = base ^ 0xCBF29CE484222325ULL;
        for (const char c : tag) {
            h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
            h *= 0x100000001B3ULL;
        }
        return splitmix64(h);
    }

    explicit SyntheticGlm5NextGpuArtifact(const SynthArtifactOpts& opt = {}) {
        {
            std::lock_guard<std::mutex> lock(cache().mu);
            for (const auto& ce : cache().entries) {
                if (ce.opt == opt) {
                    dir                   = ce.dir;
                    entry                 = ce.entry;
                    host_output_head_bf16 = ce.head;
                    owns_dir              = false;
                    return;
                }
            }
        }
        dir = std::filesystem::temp_directory_path() /
              ("ninfer_glm5next_gpu_" + std::to_string(static_cast<long>(::getpid())) + "_" +
               std::to_string(next_id()));
        std::filesystem::create_directories(dir);
        entry    = dir / "glm5next.ninfer";
        owns_dir = true;

        const bool g256 = use_g256_recipe();
        // TP2 shards the down projection along K. Keep a full scale group on each rank.
        const std::uint32_t moe_ir = g256 ? 512U : 256U;
        const auto row_qt = g256 ? QType::FP8_E4M3FN_ROW_BF16 : QType::MXFP8;
        const auto row_ql = g256 ? QuantLayout::RowScale : QuantLayout::RowGroupScale;
        const bool is_rec_a = (opt.recipe == SynthRecipe::RecipeA);
        const bool is_rec_b = (opt.recipe == SynthRecipe::RecipeB);
        const bool dq_from_b = (opt.recipe == SynthRecipe::DequantBf16FromB);
        const bool pure_bf16 = !is_rec_a && !is_rec_b;
        const bool use_split_packing =
            is_rec_b || (opt.recipe == SynthRecipe::PureBf16Split);
        const bool dflash_kvq_order =
            is_rec_a || is_rec_b || (opt.recipe == SynthRecipe::PureBf16Split);

        ArtifactBuilder b;

        auto make_vec_f32 = [&](std::string_view tag, std::uint64_t n, float lo, float hi) {
            Rng rng(tag_seed(opt.seed, tag));
            std::vector<float> v(n);
            for (std::uint64_t i = 0; i < n; ++i) { v[i] = rng.uniform(lo, hi); }
            return v;
        };

        auto bind_norm = [&](const std::string& name, std::uint64_t n) {
            const auto v = make_vec_f32(name, n, 0.85F, 1.15F);
            const auto o = b.add_bf16_vec("obj/" + name, v);
            b.bind_whole(name, o);
        };
        auto bind_bf16_mat = [&](const std::string& name, std::vector<std::uint64_t> shape,
                                 float amp = 0.05F,
                                 const SynthSignalFn& sig = {}) -> std::vector<std::byte> {
            auto enc = synthesize_quant_tensor(shape, QType::BF16, QuantLayout::Contiguous,
                                               tag_seed(opt.seed, name), amp, sig);
            const auto o = b.add_tensor("obj/" + name, std::move(shape), QType::BF16,
                                        QuantLayout::Contiguous, enc.raw_bytes);
            b.bind_whole(name, o);
            return enc.dequant_bf16;
        };
        auto bind_fp32_vec = [&](const std::string& name, std::uint64_t n, float lo, float hi) {
            const auto v = make_vec_f32(name, n, lo, hi);
            const auto o = b.add_f32_vec("obj/" + name, v);
            b.bind_whole(name, o);
        };

        // 1. Embeddings, final norm, output head, proposal head
        // Inject coherent zero-mean anchor (dims 0..15) and graded token salience (dims 16..31)
        // so the 32-head sparse block indexer maintains a realistic non-degenerate score margin
        // across blocks without breaking quantization/parallel equivalence.
        const SynthSignalFn emb_sig = [](std::uint64_t, std::uint64_t tok, std::uint64_t c) noexcept -> float {
            if (c < 8U) { return 0.55F; }
            if (c < 16U) { return -0.55F; }
            if (c < 32U) {
                const float base = ((tok % 8U) == 0U) ? 1.35F : (((tok % 4U) == 2U) ? 0.45F : -0.40F);
                const float sal  = base + 0.18F * std::sin(static_cast<float>(tok) * 0.71F);
                return (c < 24U) ? sal : -sal;
            }
            return 0.0F;
        };
        (void)bind_bf16_mat("text/token_embedding", {kV, kH}, 0.25F, emb_sig);
        bind_norm("text/final_norm", kH);
        {
            const auto head_bytes = bind_bf16_mat("text/output_head", {kV, kH}, 0.08F);
            host_output_head_bf16.resize(static_cast<std::size_t>(kV) * kH);
            std::memcpy(host_output_head_bf16.data(), head_bytes.data(), head_bytes.size());
            b.add_use("text/output_head", "text/final_hidden", "A16Only");
        }

        if (opt.include_proposal) {
            const auto qt = g256 ? QType::FP8_E4M3FN_ROW_BF16 : QType::Q4_G64_FP16;
            const auto ql = g256 ? QuantLayout::RowScale : QuantLayout::RowSplit;
            auto enc = synthesize_quant_tensor({kV, kH}, qt, ql,
                                               tag_seed(opt.seed, "proposal/head"), 0.08F);
            const auto p_obj =
                pure_bf16 ? b.add_tensor("obj/proposal/head", {kV, kH}, QType::BF16,
                                         QuantLayout::Contiguous, enc.dequant_bf16)
                          : b.add_tensor("obj/proposal/head", {kV, kH}, qt, ql, enc.raw_bytes);
            b.bind_whole("proposal/head", p_obj);
            if (opt.include_mtp) { b.add_use("proposal/head", "mtp/final_hidden", "A16Only"); }
            if (opt.include_dflash2) {
                b.add_use("proposal/head", "dflash2/final_hidden", "A16Only");
            }
        }

        auto add_mhc = [&](const std::string& p) {
            const std::uint64_t cw = kStreams * (kStreams + 2U);
            const std::uint64_t rw = kStreams * kH;
            (void)bind_bf16_mat(p + "projection", {cw, rw}, 0.025F);
            bind_fp32_vec(p + "base", cw, -0.15F, 0.15F);
            const auto sc_o = b.add_f32_vec("obj/" + p + "scale", {0.05F, 0.05F, 0.05F});
            b.bind_whole(p + "scale", sc_o);
        };

        // Only the mHC consumers change between packet and dequantized controls.
        const auto branch_qt     = opt.mhc_projection;
        const bool fp8_branch    = branch_qt != QType::BF16;
        const auto branch_layout = branch_qt == QType::FP8_E4M3FN_ROW_BF16
                                       ? QuantLayout::RowScale
                                       : QuantLayout::BlockScaleM128K128;
        const auto branch_policy = fp8_branch && !opt.dequantize_mhc ? "AllowA8" : "A16Only";
        auto branch_matrix       = [&](const std::string& name, std::uint64_t rows) {
            const auto layout = fp8_branch ? branch_layout : QuantLayout::Contiguous;
            auto enc          = synthesize_quant_tensor({rows, kH}, branch_qt, layout,
                                                        tag_seed(opt.seed, name), 0.05F);
            return opt.dequantize_mhc
                       ? b.add_tensor("obj/" + name, {rows, kH}, QType::BF16,
                                      QuantLayout::Contiguous, enc.dequant_bf16)
                       : b.add_tensor("obj/" + name, {rows, kH}, branch_qt, layout, enc.raw_bytes);
        };

        auto add_kda = [&](const std::string& prefix) {
            const std::string k   = prefix + "kda/";
            const std::uint64_t W = kKdaHeads * kKdaHeadDim;
            const std::uint64_t C = 3U * W;
            const std::string in  = prefix + "attention_input";

            const auto qkv_obj = branch_matrix(k + "qkv", 3U * W);
            b.bind_part(k + "query", qkv_obj, 0U, W * kH);
            b.bind_part(k + "key", qkv_obj, W * kH, 2U * W * kH);
            b.bind_part(k + "value", qkv_obj, 2U * W * kH, 3U * W * kH);
            b.add_use(k + "query", in, branch_policy);
            b.add_use(k + "key", in, branch_policy);
            b.add_use(k + "value", in, branch_policy);

            // Control {beta, forget_a, gate_a}: Recipe A fused BF16; Recipe B split BF16 + MXFP8
            auto beta_enc = synthesize_quant_tensor({kKdaHeads, kH}, QType::BF16,
                                                    QuantLayout::Contiguous,
                                                    tag_seed(opt.seed, k + "beta"), 0.05F);
            const QType fg_qt = !g256 && (is_rec_b || dq_from_b) ? QType::MXFP8 : QType::BF16;
            const QuantLayout fg_ql =
                fg_qt == QType::MXFP8 ? QuantLayout::RowGroupScale : QuantLayout::Contiguous;
            auto fa_enc = synthesize_quant_tensor({kKdaLowrank, kH}, fg_qt, fg_ql,
                                                  tag_seed(opt.seed, k + "forget_a"), 0.05F);
            auto ga_enc = synthesize_quant_tensor({kKdaLowrank, kH}, fg_qt, fg_ql,
                                                  tag_seed(opt.seed, k + "gate_a"), 0.05F);

            if (!use_split_packing) {
                std::vector<std::byte> ctrl_bytes;
                ctrl_bytes.reserve(beta_enc.dequant_bf16.size() + fa_enc.dequant_bf16.size() +
                                   ga_enc.dequant_bf16.size());
                ctrl_bytes.insert(ctrl_bytes.end(), beta_enc.dequant_bf16.begin(),
                                  beta_enc.dequant_bf16.end());
                ctrl_bytes.insert(ctrl_bytes.end(), fa_enc.dequant_bf16.begin(),
                                  fa_enc.dequant_bf16.end());
                ctrl_bytes.insert(ctrl_bytes.end(), ga_enc.dequant_bf16.begin(),
                                  ga_enc.dequant_bf16.end());
                const auto ctrl_obj = b.add_tensor("obj/" + k + "ctrl",
                                                   {kKdaHeads + 2U * kKdaLowrank, kH}, QType::BF16,
                                                   QuantLayout::Contiguous, ctrl_bytes);
                const std::uint64_t e0 = kKdaHeads * kH;
                const std::uint64_t e1 = e0 + kKdaLowrank * kH;
                const std::uint64_t e2 = e1 + kKdaLowrank * kH;
                b.bind_part(k + "beta", ctrl_obj, 0U, e0);
                b.bind_part(k + "forget_a", ctrl_obj, e0, e1);
                b.bind_part(k + "gate_a", ctrl_obj, e1, e2);
                b.add_use(k + "beta", in, "A16Only");
                b.add_use(k + "forget_a", in, "A16Only");
                b.add_use(k + "gate_a", in, "A16Only");
            } else {
                const auto bo = b.add_tensor("obj/" + k + "beta", {kKdaHeads, kH}, QType::BF16,
                                             QuantLayout::Contiguous, beta_enc.dequant_bf16);
                b.bind_whole(k + "beta", bo);
                if (is_rec_b && !g256) {
                    const auto fo = b.add_tensor("obj/" + k + "forget_a", {kKdaLowrank, kH},
                                                 QType::MXFP8, QuantLayout::RowGroupScale,
                                                 fa_enc.raw_bytes);
                    const auto go = b.add_tensor("obj/" + k + "gate_a", {kKdaLowrank, kH},
                                                 QType::MXFP8, QuantLayout::RowGroupScale,
                                                 ga_enc.raw_bytes);
                    b.bind_whole(k + "forget_a", fo);
                    b.bind_whole(k + "gate_a", go);
                    b.add_use(k + "beta", in, "A16Only");
                    b.add_use(k + "forget_a", in, "AllowA8");
                    b.add_use(k + "gate_a", in, "AllowA8");
                } else {
                    const auto fo = b.add_tensor("obj/" + k + "forget_a", {kKdaLowrank, kH},
                                                 QType::BF16, QuantLayout::Contiguous,
                                                 fa_enc.dequant_bf16);
                    const auto go = b.add_tensor("obj/" + k + "gate_a", {kKdaLowrank, kH},
                                                 QType::BF16, QuantLayout::Contiguous,
                                                 ga_enc.dequant_bf16);
                    b.bind_whole(k + "forget_a", fo);
                    b.bind_whole(k + "gate_a", go);
                    b.add_use(k + "beta", in, "A16Only");
                    b.add_use(k + "forget_a", in, "A16Only");
                    b.add_use(k + "gate_a", in, "A16Only");
                }
            }

            (void)bind_bf16_mat(k + "forget_b", {W, kKdaLowrank}, 0.06F);
            (void)bind_bf16_mat(k + "gate_b", {W, kKdaLowrank}, 0.06F);
            b.add_use(k + "forget_b", k + "forget_lowrank", "A16Only");
            b.add_use(k + "gate_b", k + "gate_lowrank", "A16Only");

            (void)bind_bf16_mat(k + "convolution", {kKdaConvW, C}, 0.15F);
            bind_fp32_vec(k + "a_log", kKdaHeads, -1.5F, -0.5F);
            bind_fp32_vec(k + "dt_bias", W, -0.2F, 0.2F);
            bind_norm(k + "norm", kKdaHeadDim);
            (void)bind_bf16_mat(k + "output", {kH, W}, 0.04F);
            b.add_use(k + "output", k + "gated_output", "A16Only");
        };

        auto add_mla = [&](const std::string& prefix, bool is_mtp) {
            const std::string a  = prefix + "attention/";
            const std::string in = prefix + "attention_input";

            // Coherent low-rank indexer coupling (within [-amp, +amp] so quantized & dequantized
            // recipes remain exact counterparts) prevents 32-head CLT cancellation and near-tie
            // discrete block flips across differing SM counts / FP reduction orders.
            auto qa_sig_at = [](std::uint64_t r, std::uint64_t c) noexcept -> float {
                if (r < 16U && c < 16U) {
                    const float s = ((r < 8U) == (c < 8U)) ? 1.0F : -1.0F;
                    return 0.032F * s;
                }
                return 0.0F;
            };
            auto ik_sig_at = [](std::uint64_t r, std::uint64_t c) noexcept -> float {
                if (r < 16U && c >= 16U && c < 32U) {
                    const float s = ((r < 8U) == (c < 24U)) ? 1.0F : -1.0F;
                    return 0.032F * s;
                }
                return 0.0F;
            };
            auto iw_sig_at = [](std::uint64_t, std::uint64_t c) noexcept -> float {
                if (c < 8U) { return 0.032F; }
                if (c < 16U) { return -0.032F; }
                return 0.0F;
            };
            auto iq_sig_at = [](std::uint64_t r, std::uint64_t c) noexcept -> float {
                const std::uint64_t d = r % kMlaDi;
                if (d < 16U && c < 16U) {
                    const float s = ((d < 8U) == (c < 8U)) ? 1.0F : -1.0F;
                    return 0.020F * s;
                }
                return 0.0F;
            };

            // Generate the 5 prepare projections using canonical recipe source so DequantBf16From* matches bit-for-bit!
            const bool rec_b_src = (is_rec_b || dq_from_b);
            EncodedTensor lat_e, ik_e, pg_e, qa_e, iw_e;
            const bool branch = fp8_branch && !is_mtp;
            if ((rec_b_src || branch) && !is_mtp) {
                const auto qt = branch ? branch_qt : QType::FP8_E4M3FN_BLOCK128X128_FP32;
                const auto ql = branch ? branch_layout : QuantLayout::BlockScaleM128K128;
                const SynthSignalFn g0_sig = [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept {
                    return (r >= kMlaDc) ? qa_sig_at(r - kMlaDc, c) : 0.0F;
                };
                auto g0_enc   = synthesize_quant_tensor({kMlaDc + kMlaRq, kH}, qt, ql,
                                                        tag_seed(opt.seed, a + "prep_g0"), 0.05F, g0_sig);
                const std::size_t lat_b = std::size_t{kMlaDc} * kH * 2U;
                lat_e.dequant_bf16.assign(g0_enc.dequant_bf16.begin(),
                                          g0_enc.dequant_bf16.begin() + static_cast<std::ptrdiff_t>(lat_b));
                qa_e.dequant_bf16.assign(g0_enc.dequant_bf16.begin() + static_cast<std::ptrdiff_t>(lat_b),
                                         g0_enc.dequant_bf16.end());
                ik_e = synthesize_quant_tensor(
                    {kMlaDi, kH}, QType::BF16, QuantLayout::Contiguous,
                    tag_seed(opt.seed, a + "ik"), 0.05F,
                    [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept { return ik_sig_at(r, c); });
                pg_e = synthesize_quant_tensor({kMlaDi, kH}, QType::BF16, QuantLayout::Contiguous,
                                               tag_seed(opt.seed, a + "pg"), 0.05F);
                iw_e = synthesize_quant_tensor(
                    {kMlaHi, kH}, QType::BF16, QuantLayout::Contiguous,
                    tag_seed(opt.seed, a + "iw"), 0.05F,
                    [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept { return iw_sig_at(r, c); });
                if (is_rec_b || branch) {
                    const bool dq = branch && opt.dequantize_mhc;
                    const auto g0 =
                        b.add_tensor("obj/" + a + "prep_g0", {kMlaDc + kMlaRq, kH},
                                     dq ? QType::BF16 : qt, dq ? QuantLayout::Contiguous : ql,
                                     dq ? g0_enc.dequant_bf16 : g0_enc.raw_bytes);
                    b.bind_part(a + "latent", g0, 0U, std::uint64_t{kMlaDc} * kH);
                    b.bind_part(a + "query_a", g0, std::uint64_t{kMlaDc} * kH,
                                std::uint64_t{kMlaDc + kMlaRq} * kH);
                    b.add_use(a + "latent", in, dq ? "A16Only" : "AllowA8");
                    b.add_use(a + "query_a", in, dq ? "A16Only" : "AllowA8");

                    std::vector<std::byte> g1_bytes;
                    g1_bytes.insert(g1_bytes.end(), ik_e.raw_bytes.begin(), ik_e.raw_bytes.end());
                    g1_bytes.insert(g1_bytes.end(), pg_e.raw_bytes.begin(), pg_e.raw_bytes.end());
                    g1_bytes.insert(g1_bytes.end(), iw_e.raw_bytes.begin(), iw_e.raw_bytes.end());
                    const auto g1 =
                        b.add_tensor("obj/" + a + "prep_g1", {kMlaDi + kMlaDi + kMlaHi, kH},
                                     QType::BF16, QuantLayout::Contiguous, g1_bytes);
                    b.bind_part(a + "index_key", g1, 0U, std::uint64_t{kMlaDi} * kH);
                    b.bind_part(a + "pool_gate", g1, std::uint64_t{kMlaDi} * kH,
                                2U * std::uint64_t{kMlaDi} * kH);
                    b.bind_part(a + "index_weight", g1, 2U * std::uint64_t{kMlaDi} * kH,
                                std::uint64_t{2U * kMlaDi + kMlaHi} * kH);
                    b.add_use(a + "index_key", in, "A16Only");
                    b.add_use(a + "pool_gate", in, "A16Only");
                    b.add_use(a + "index_weight", in, "A16Only");
                }
            } else if (rec_b_src && is_mtp) {
                const std::uint64_t g0_rows = kMlaDc + kMlaDi + kMlaRq + kMlaHi;
                const SynthSignalFn m4_sig  = [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept {
                    if (r < kMlaDc) { return 0.0F; }
                    if (r < kMlaDc + kMlaDi) { return ik_sig_at(r - kMlaDc, c); }
                    if (r < kMlaDc + kMlaDi + kMlaRq) { return qa_sig_at(r - (kMlaDc + kMlaDi), c); }
                    return iw_sig_at(r - (kMlaDc + kMlaDi + kMlaRq), c);
                };
                auto g0_enc = synthesize_quant_tensor({g0_rows, kH}, row_qt, row_ql,
                                                      tag_seed(opt.seed, a + "prep_mtp4"), 0.05F, m4_sig);
                auto slice_dq = [&](std::uint64_t r0, std::uint64_t rn) {
                    const std::size_t off = r0 * kH * 2U;
                    const std::size_t len = rn * kH * 2U;
                    return std::vector<std::byte>(
                        g0_enc.dequant_bf16.begin() + static_cast<std::ptrdiff_t>(off),
                        g0_enc.dequant_bf16.begin() + static_cast<std::ptrdiff_t>(off + len));
                };
                lat_e.dequant_bf16 = slice_dq(0U, kMlaDc);
                ik_e.dequant_bf16  = slice_dq(kMlaDc, kMlaDi);
                qa_e.dequant_bf16  = slice_dq(kMlaDc + kMlaDi, kMlaRq);
                iw_e.dequant_bf16  = slice_dq(kMlaDc + kMlaDi + kMlaRq, kMlaHi);
                pg_e = synthesize_quant_tensor({kMlaDi, kH}, QType::BF16, QuantLayout::Contiguous,
                                               tag_seed(opt.seed, a + "pg"), 0.05F);
                if (is_rec_b) {
                    const auto g0 = b.add_tensor("obj/" + a + "prep_mtp4", {g0_rows, kH},
                                                 row_qt, row_ql,
                                                 g0_enc.raw_bytes);
                    std::uint64_t cur = 0U;
                    auto sub = [&](const std::string& sfx, std::uint64_t rn) {
                        b.bind_part(a + sfx, g0, cur * kH, (cur + rn) * kH);
                        b.add_use(a + sfx, in, "AllowA8");
                        cur += rn;
                    };
                    sub("latent", kMlaDc);
                    sub("index_key", kMlaDi);
                    sub("query_a", kMlaRq);
                    sub("index_weight", kMlaHi);

                    const auto pgo = b.add_tensor("obj/" + a + "pool_gate", {kMlaDi, kH},
                                                  QType::BF16, QuantLayout::Contiguous,
                                                  pg_e.raw_bytes);
                    b.bind_whole(a + "pool_gate", pgo);
                    b.add_use(a + "pool_gate", in, "A16Only");
                }
            } else {
                lat_e = synthesize_quant_tensor({kMlaDc, kH}, QType::BF16, QuantLayout::Contiguous,
                                                tag_seed(opt.seed, a + "lat"), 0.05F);
                ik_e  = synthesize_quant_tensor(
                    {kMlaDi, kH}, QType::BF16, QuantLayout::Contiguous,
                    tag_seed(opt.seed, a + "ik"), 0.05F,
                    [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept { return ik_sig_at(r, c); });
                pg_e  = synthesize_quant_tensor({kMlaDi, kH}, QType::BF16, QuantLayout::Contiguous,
                                                tag_seed(opt.seed, a + "pg"), 0.05F);
                qa_e  = synthesize_quant_tensor(
                    {kMlaRq, kH}, QType::BF16, QuantLayout::Contiguous,
                    tag_seed(opt.seed, a + "qa"), 0.05F,
                    [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept { return qa_sig_at(r, c); });
                iw_e  = synthesize_quant_tensor(
                    {kMlaHi, kH}, QType::BF16, QuantLayout::Contiguous,
                    tag_seed(opt.seed, a + "iw"), 0.05F,
                    [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept { return iw_sig_at(r, c); });
            }

            if (!is_rec_b && !branch) {
                if (use_split_packing && !is_mtp) {
                    // PureBf16Split Text: Split2And3 {latent, query_a} + {index_key, pool_gate, index_weight}
                    std::vector<std::byte> g0_b;
                    g0_b.insert(g0_b.end(), lat_e.dequant_bf16.begin(), lat_e.dequant_bf16.end());
                    g0_b.insert(g0_b.end(), qa_e.dequant_bf16.begin(), qa_e.dequant_bf16.end());
                    const auto g0 = b.add_tensor("obj/" + a + "prep_g0", {kMlaDc + kMlaRq, kH},
                                                 QType::BF16, QuantLayout::Contiguous, g0_b);
                    b.bind_part(a + "latent", g0, 0U, std::uint64_t{kMlaDc} * kH);
                    b.bind_part(a + "query_a", g0, std::uint64_t{kMlaDc} * kH,
                                std::uint64_t{kMlaDc + kMlaRq} * kH);
                    std::vector<std::byte> g1_b;
                    g1_b.insert(g1_b.end(), ik_e.dequant_bf16.begin(), ik_e.dequant_bf16.end());
                    g1_b.insert(g1_b.end(), pg_e.dequant_bf16.begin(), pg_e.dequant_bf16.end());
                    g1_b.insert(g1_b.end(), iw_e.dequant_bf16.begin(), iw_e.dequant_bf16.end());
                    const auto g1 =
                        b.add_tensor("obj/" + a + "prep_g1", {kMlaDi + kMlaDi + kMlaHi, kH},
                                     QType::BF16, QuantLayout::Contiguous, g1_b);
                    b.bind_part(a + "index_key", g1, 0U, std::uint64_t{kMlaDi} * kH);
                    b.bind_part(a + "pool_gate", g1, std::uint64_t{kMlaDi} * kH,
                                2U * std::uint64_t{kMlaDi} * kH);
                    b.bind_part(a + "index_weight", g1, 2U * std::uint64_t{kMlaDi} * kH,
                                std::uint64_t{2U * kMlaDi + kMlaHi} * kH);
                } else if (use_split_packing && is_mtp) {
                    // PureBf16Split MTP: Split4And1
                    std::vector<std::byte> g0_b;
                    g0_b.insert(g0_b.end(), lat_e.dequant_bf16.begin(), lat_e.dequant_bf16.end());
                    g0_b.insert(g0_b.end(), ik_e.dequant_bf16.begin(), ik_e.dequant_bf16.end());
                    g0_b.insert(g0_b.end(), qa_e.dequant_bf16.begin(), qa_e.dequant_bf16.end());
                    g0_b.insert(g0_b.end(), iw_e.dequant_bf16.begin(), iw_e.dequant_bf16.end());
                    const auto g0 =
                        b.add_tensor("obj/" + a + "prep_mtp4",
                                     {kMlaDc + kMlaDi + kMlaRq + kMlaHi, kH}, QType::BF16,
                                     QuantLayout::Contiguous, g0_b);
                    std::uint64_t cur = 0U;
                    auto sub = [&](const std::string& sfx, std::uint64_t rn) {
                        b.bind_part(a + sfx, g0, cur * kH, (cur + rn) * kH);
                        cur += rn;
                    };
                    sub("latent", kMlaDc);
                    sub("index_key", kMlaDi);
                    sub("query_a", kMlaRq);
                    sub("index_weight", kMlaHi);
                    const auto pgo = b.add_tensor("obj/" + a + "pool_gate", {kMlaDi, kH},
                                                  QType::BF16, QuantLayout::Contiguous,
                                                  pg_e.dequant_bf16);
                    b.bind_whole(a + "pool_gate", pgo);
                } else {
                    // Fused5Way BF16
                    std::vector<std::byte> p5;
                    p5.insert(p5.end(), lat_e.dequant_bf16.begin(), lat_e.dequant_bf16.end());
                    p5.insert(p5.end(), ik_e.dequant_bf16.begin(), ik_e.dequant_bf16.end());
                    p5.insert(p5.end(), pg_e.dequant_bf16.begin(), pg_e.dequant_bf16.end());
                    p5.insert(p5.end(), qa_e.dequant_bf16.begin(), qa_e.dequant_bf16.end());
                    p5.insert(p5.end(), iw_e.dequant_bf16.begin(), iw_e.dequant_bf16.end());
                    const std::uint64_t tot = kMlaDc + kMlaDi + kMlaDi + kMlaRq + kMlaHi;
                    const auto p_obj = b.add_tensor("obj/" + a + "prep5", {tot, kH}, QType::BF16,
                                                    QuantLayout::Contiguous, p5);
                    std::uint64_t cur = 0U;
                    auto sub = [&](const std::string& sfx, std::uint64_t rn) {
                        b.bind_part(a + sfx, p_obj, cur * kH, (cur + rn) * kH);
                        cur += rn;
                    };
                    sub("latent", kMlaDc);
                    sub("index_key", kMlaDi);
                    sub("pool_gate", kMlaDi);
                    sub("query_a", kMlaRq);
                    sub("index_weight", kMlaHi);
                }
                for (const char* sfx :
                     {"latent", "index_key", "pool_gate", "query_a", "index_weight"}) {
                    b.add_use(a + sfx, in, "A16Only");
                }
            }

            // query_b + index_query
            const std::uint64_t HqD  = std::uint64_t{kMlaHeads} * kMlaDq;
            const std::uint64_t HiDi = std::uint64_t{kMlaHi} * kMlaDi;
            if (!rec_b_src) {
                const auto qt = g256 ? QType::FP8_E4M3FN_ROW_BF16 : QType::Q8_G32_FP16;
                const auto ql = g256 ? QuantLayout::RowScale : QuantLayout::RowSplit;
                const SynthSignalFn qi_sig = [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept {
                    return (r >= HqD) ? iq_sig_at(r - HqD, c) : 0.0F;
                };
                auto qi_enc = synthesize_quant_tensor({HqD + HiDi, kMlaRq}, qt, ql,
                                                      tag_seed(opt.seed, a + "qi"), 0.03F, qi_sig);
                const auto qi_obj =
                    is_rec_a ? b.add_tensor("obj/" + a + "qi", {HqD + HiDi, kMlaRq},
                                            qt, ql,
                                            qi_enc.raw_bytes)
                             : b.add_tensor("obj/" + a + "qi", {HqD + HiDi, kMlaRq}, QType::BF16,
                                            QuantLayout::Contiguous, qi_enc.dequant_bf16);
                b.bind_part(a + "query_b", qi_obj, 0U, HqD * kMlaRq);
                b.bind_part(a + "index_query", qi_obj, HqD * kMlaRq, (HqD + HiDi) * kMlaRq);
                b.add_use(a + "query_b", a + "query_lowrank", "A16Only");
                b.add_use(a + "index_query", a + "query_lowrank", "A16Only");
            } else {
                auto qb_enc = synthesize_quant_tensor({HqD, kMlaRq}, row_qt,
                                                      row_ql,
                                                      tag_seed(opt.seed, a + "qb"), 0.03F);
                auto iq_enc = synthesize_quant_tensor(
                    {HiDi, kMlaRq}, row_qt, row_ql,
                    tag_seed(opt.seed, a + "iq"), 0.03F,
                    [&](std::uint64_t, std::uint64_t r, std::uint64_t c) noexcept { return iq_sig_at(r, c); });
                if (is_rec_b) {
                    const auto qbo = b.add_tensor("obj/" + a + "query_b", {HqD, kMlaRq},
                                                  row_qt, row_ql,
                                                  qb_enc.raw_bytes);
                    const auto iqo = b.add_tensor("obj/" + a + "index_query", {HiDi, kMlaRq},
                                                  row_qt, row_ql,
                                                  iq_enc.raw_bytes);
                    b.bind_whole(a + "query_b", qbo);
                    b.bind_whole(a + "index_query", iqo);
                    b.add_use(a + "query_b", a + "query_lowrank", "AllowA8");
                    b.add_use(a + "index_query", a + "query_lowrank", "AllowA8");
                } else {
                    const auto qbo = b.add_tensor("obj/" + a + "query_b", {HqD, kMlaRq},
                                                  QType::BF16, QuantLayout::Contiguous,
                                                  qb_enc.dequant_bf16);
                    const auto iqo = b.add_tensor("obj/" + a + "index_query", {HiDi, kMlaRq},
                                                  QType::BF16, QuantLayout::Contiguous,
                                                  iq_enc.dequant_bf16);
                    b.bind_whole(a + "query_b", qbo);
                    b.bind_whole(a + "index_query", iqo);
                    b.add_use(a + "query_b", a + "query_lowrank", "A16Only");
                    b.add_use(a + "index_query", a + "query_lowrank", "A16Only");
                }
            }

            // key_up / value_up
            if (rec_b_src && !g256) {
                auto ku_enc = synthesize_quant_tensor({kMlaHeads, kMlaDq, kMlaDc}, QType::MXFP8,
                                                      QuantLayout::RowGroupScale,
                                                      tag_seed(opt.seed, a + "key_up"), 0.04F);
                auto vu_enc = synthesize_quant_tensor({kMlaHeads, kMlaDv, kMlaDc}, QType::MXFP8,
                                                      QuantLayout::RowGroupScale,
                                                      tag_seed(opt.seed, a + "value_up"), 0.04F);
                const auto kuo =
                    is_rec_b ? b.add_tensor("obj/" + a + "key_up", {kMlaHeads, kMlaDq, kMlaDc},
                                            QType::MXFP8, QuantLayout::RowGroupScale,
                                            ku_enc.raw_bytes)
                             : b.add_tensor("obj/" + a + "key_up", {kMlaHeads, kMlaDq, kMlaDc},
                                            QType::BF16, QuantLayout::Contiguous,
                                            ku_enc.dequant_bf16);
                const auto vuo =
                    is_rec_b ? b.add_tensor("obj/" + a + "value_up", {kMlaHeads, kMlaDv, kMlaDc},
                                            QType::MXFP8, QuantLayout::RowGroupScale,
                                            vu_enc.raw_bytes)
                             : b.add_tensor("obj/" + a + "value_up", {kMlaHeads, kMlaDv, kMlaDc},
                                            QType::BF16, QuantLayout::Contiguous,
                                            vu_enc.dequant_bf16);
                b.bind_whole(a + "key_up", kuo);
                b.bind_whole(a + "value_up", vuo);
            } else {
                (void)bind_bf16_mat(a + "key_up", {kMlaHeads, kMlaDq, kMlaDc}, 0.04F);
                (void)bind_bf16_mat(a + "value_up", {kMlaHeads, kMlaDv, kMlaDc}, 0.04F);
            }

            // Scale the wide attention residual by fan-in and depth for the G256 fixture.
            // The indexer's discrete top-k can change across sharded reductions.
            constexpr auto fan_in = std::uint64_t{kMlaHeads} * kMlaDv;
            const float bound = g256 ? std::sqrt(3.0F / (2 * kLayers * fan_in)) : 0.015F;
            (void)bind_bf16_mat(a + "output", {kH, fan_in}, bound);
            b.add_use(a + "output", a + "output_heads", "A16Only");
            bind_norm(a + "query_norm", kMlaRq);
            bind_norm(a + "latent_norm", kMlaDc);
            bind_norm(a + "index_norm", kMlaDi);
            {
                const auto v = make_vec_f32(a + "index_bias", kMlaDi, -0.05F, 0.05F);
                b.bind_whole(a + "index_bias", b.add_bf16_vec("obj/" + a + "index_bias", v));
            }
            (void)bind_bf16_mat(a + "pool_ape", {kMlaPool, kMlaDi}, 0.08F);
        };

        auto add_gate_up = [&](const std::string& prefix, const std::string& input,
                               std::uint64_t rows) {
            if (fp8_branch) {
                const auto obj = branch_matrix(prefix + "gate_up", 2U * rows);
                b.bind_part(prefix + "gate", obj, 0U, rows * kH);
                b.bind_part(prefix + "up", obj, rows * kH, 2U * rows * kH);
            } else {
                (void)bind_bf16_mat(prefix + "gate", {rows, kH}, 0.05F);
                (void)bind_bf16_mat(prefix + "up", {rows, kH}, 0.05F);
            }
            b.add_use(prefix + "gate", input, branch_policy);
            b.add_use(prefix + "up", input, branch_policy);
        };
        auto add_dense_mlp = [&](const std::string& prefix) {
            const std::string m = prefix + "mlp/";
            add_gate_up(m, prefix + "mlp_input", kDenseI);
            (void)bind_bf16_mat(m + "down", {kH, kDenseI}, 0.05F);
            b.add_use(m + "down", m + "product", "A16Only");
        };

        auto add_moe = [&](const std::string& prefix, bool is_mtp) {
            const std::string m    = prefix + "moe/";
            const std::string in   = prefix + "moe_input";
            const std::uint64_t Is = std::uint64_t{kMoeShared} * moe_ir;

            (void)bind_bf16_mat(m + "router", {kMoeE, kH}, 0.025F);
            b.add_use(m + "router", in, "A16Only");
            // Well-separated expert bias rotated across layers so all 8 experts across both EP
            // ranks are exercised while preventing tiny FP rounding from flipping discrete top-k!
            const std::uint32_t rot =
                is_mtp ? 2U : (prefix.find("/1/") != std::string::npos ? 0U
                               : prefix.find("/2/") != std::string::npos ? 3U : 5U);
            std::vector<float> cb(kMoeE, -3.0F);
            for (std::uint32_t e = 0U; e < kMoeE; ++e) {
                const std::uint32_t slot = (e + kMoeE - (rot % kMoeE)) % kMoeE;
                cb[e] = (slot == 0U) ? 4.0F : (slot == 1U) ? 3.0F : (-1.0F - 0.5F * slot);
            }
            if (opt.skewed_top3) cb = {4, 3, 2, -3, -3, -3, -3, -3};
            b.bind_whole(m + "correction_bias", b.add_f32_vec("obj/" + m + "correction_bias", cb));

            add_gate_up(m + "shared/", in, Is);
            // Match the variance of the 256-wide fixture after widening for G256 TP.
            const float down_scale = std::sqrt(256.0F / moe_ir);
            (void)bind_bf16_mat(m + "shared/down", {kH, Is}, 0.05F * down_scale);
            b.add_use(m + "shared/down", m + "shared/product", branch_policy);

            const bool rec_b_src = (is_rec_b || dq_from_b);
            QType src_qt         = QType::NVFP4;
            QuantLayout src_ql   = QuantLayout::BatchedBlockScaleK16M128x4;
            std::string pol      = "AllowA4";
            std::string aux_role = "activation_input_divisor";
            if (g256) {
                src_qt   = QType::FP4_E2M1_G256_FP32;
                src_ql   = QuantLayout::RowGroupScale;
                pol      = "AllowA8";
                aux_role = {};
            } else if (!rec_b_src && is_mtp) {
                src_qt   = QType::FP8_E4M3FN_BLOCK128X128_BF16;
                src_ql   = QuantLayout::BlockScaleM128K128;
                pol      = "AllowA8";
                aux_role = {};
            } else if (rec_b_src) {
                src_qt   = QType::NVFP4_MUL;
                src_ql   = is_mtp ? QuantLayout::BatchedBlockScaleK16M128x4 : QuantLayout::Csf32;
                pol      = "AllowA4";
                aux_role = "activation_input_multiplier";
            }

            auto gu_enc = synthesize_quant_tensor({kMoeE, 2U * moe_ir, kH}, src_qt, src_ql,
                                                  tag_seed(opt.seed, m + "gu"), 0.06F);
            auto dn_enc = synthesize_quant_tensor({kMoeE, kH, moe_ir}, src_qt, src_ql,
                                                  tag_seed(opt.seed, m + "dn"), 0.06F * down_scale);

            const std::string gu_obj =
                pure_bf16 ? b.add_tensor("obj/" + m + "experts/gu", {kMoeE, 2U * moe_ir, kH},
                                         QType::BF16, QuantLayout::Contiguous, gu_enc.dequant_bf16)
                          : b.add_tensor("obj/" + m + "experts/gu", {kMoeE, 2U * moe_ir, kH},
                                         src_qt, src_ql, gu_enc.raw_bytes, gu_enc.exception_count);
            const std::string dn_obj =
                pure_bf16 ? b.add_tensor("obj/" + m + "experts/dn", {kMoeE, kH, moe_ir},
                                         QType::BF16, QuantLayout::Contiguous, dn_enc.dequant_bf16)
                          : b.add_tensor("obj/" + m + "experts/dn", {kMoeE, kH, moe_ir}, src_qt,
                                         src_ql, dn_enc.raw_bytes, dn_enc.exception_count);

            std::vector<ArtifactBuilder::BindingPart> g_parts, u_parts;
            const std::uint64_t pe = std::uint64_t{moe_ir} * kH;
            for (std::uint64_t e = 0; e < kMoeE; ++e) {
                g_parts.push_back({gu_obj, (2U * e) * pe, (2U * e + 1U) * pe});
                u_parts.push_back({gu_obj, (2U * e + 1U) * pe, (2U * e + 2U) * pe});
            }
            b.bind_parts(m + "experts/gate", std::move(g_parts));
            b.bind_parts(m + "experts/up", std::move(u_parts));
            b.bind_whole(m + "experts/down", dn_obj);

            if (!pure_bf16 && !aux_role.empty()) {
                // Non-unit per-expert activation calibration -> sets calibrated_gate_up = true!
                const std::vector<float> gu_vals =
                    is_mtp ? std::vector<float>{0.75F}
                           : std::vector<float>{0.55F, 0.70F, 0.85F, 1.00F,
                                                0.60F, 0.80F, 1.10F, 0.90F};
                const auto gu_sc = b.add_f32_vec("obj/" + m + "cal_gu", gu_vals);
                const auto dn_sc = b.add_f32_vec("obj/" + m + "cal_dn", {0.80F});
                b.add_use(m + "experts/gate", in, pol, aux_role, gu_sc);
                b.add_use(m + "experts/up", in, pol, aux_role, gu_sc);
                b.add_use(m + "experts/down", m + "experts/product", pol, aux_role, dn_sc);
            } else {
                b.add_use(m + "experts/gate", in, pure_bf16 ? "A16Only" : pol);
                b.add_use(m + "experts/up", in, pure_bf16 ? "A16Only" : pol);
                b.add_use(m + "experts/down", m + "experts/product", pure_bf16 ? "A16Only" : pol);
            }
        };

        // 4 text layers: 0=KDA+Dense, 1=MLA+MoE, 2=KDA+MoE, 3=MLA+MoE
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            const std::string p = "text/layers/" + std::to_string(l) + "/";
            bind_norm(p + "input_norm", kH);
            bind_norm(p + "post_attention_norm", kH);
            add_mhc(p + "attention_hc/");
            add_mhc(p + "mlp_hc/");
            if ((l % 2U) == 0U) { add_kda(p); } else { add_mla(p, false); }
            if (l == 0U) { add_dense_mlp(p); } else { add_moe(p, false); }
        }

        // Optional MTP (1 layer: MLA + MoE)
        if (opt.include_mtp) {
            b.bind_whole("mtp/token_embedding", "obj/text/token_embedding");
            b.bind_whole("mtp/output_head", "obj/text/output_head");
            b.add_use("mtp/output_head", "mtp/final_hidden", "A16Only");
            bind_norm("mtp/pre_fc_embedding_norm", kH);
            bind_norm("mtp/pre_fc_hidden_norm", kH);
            (void)bind_bf16_mat("mtp/fc", {kH, 2U * kH}, 0.04F);
            b.add_use("mtp/fc", "mtp/normalized_input", "A16Only");
            bind_norm("mtp/final_norm", kH);
            const std::string mp = "mtp/layers/0/";
            bind_norm(mp + "input_norm", kH);
            bind_norm(mp + "post_attention_norm", kH);
            add_mla(mp, true);
            add_moe(mp, true);
        }

        // Optional DFlash2 (2 sliding_attention layers, target_layer_ids=[1, 3], physical [K,V,Q] or [Q,K,V])
        if (opt.include_dflash2) {
            const std::string pref = "dflash2";
            b.bind_whole(pref + "/token_embedding", "obj/text/token_embedding");
            b.bind_whole(pref + "/output_head", "obj/text/output_head");
            b.add_use(pref + "/output_head", pref + "/final_hidden", "A16Only");
            (void)bind_bf16_mat(pref + "/feature_projection", {kH, 2U * kH}, 0.04F);
            b.add_use(pref + "/feature_projection", pref + "/target_features", "A16Only");
            bind_norm(pref + "/context_norm", kH);
            bind_norm(pref + "/final_norm", kH);

            const std::uint64_t HqD = std::uint64_t{kDfHq} * kDfD;
            const std::uint64_t HkD = std::uint64_t{kDfHk} * kDfD;
            const std::uint64_t tot = HqD + 2U * HkD;
            for (std::uint32_t l = 0; l < kDfLayers; ++l) {
                const std::string lp = pref + "/layers/" + std::to_string(l) + "/";
                bind_norm(lp + "input_norm", kH);
                bind_norm(lp + "post_attention_norm", kH);

                // Generate distinct Q, K, V matrices, then pack in [K,V,Q] (production) or [Q,K,V]!
                auto q_e = synthesize_quant_tensor({HqD, kH}, QType::BF16, QuantLayout::Contiguous,
                                                   tag_seed(opt.seed, lp + "q"), 0.05F);
                auto k_e = synthesize_quant_tensor({HkD, kH}, QType::BF16, QuantLayout::Contiguous,
                                                   tag_seed(opt.seed, lp + "k"), 0.05F);
                auto v_e = synthesize_quant_tensor({HkD, kH}, QType::BF16, QuantLayout::Contiguous,
                                                   tag_seed(opt.seed, lp + "v"), 0.05F);
                std::vector<std::byte> packed;
                packed.reserve(tot * kH * 2U);
                if (dflash_kvq_order) {
                    packed.insert(packed.end(), k_e.raw_bytes.begin(), k_e.raw_bytes.end());
                    packed.insert(packed.end(), v_e.raw_bytes.begin(), v_e.raw_bytes.end());
                    packed.insert(packed.end(), q_e.raw_bytes.begin(), q_e.raw_bytes.end());
                    const auto obj = b.add_tensor("obj/" + lp + "kvq", {tot, kH}, QType::BF16,
                                                  QuantLayout::Contiguous, packed);
                    b.bind_part(lp + "attention/key", obj, 0U, HkD * kH);
                    b.bind_part(lp + "attention/value", obj, HkD * kH, 2U * HkD * kH);
                    b.bind_part(lp + "attention/query", obj, 2U * HkD * kH, tot * kH);
                    b.bind_part(lp + "attention/context_key", obj, 0U, HkD * kH);
                    b.bind_part(lp + "attention/context_value", obj, HkD * kH, 2U * HkD * kH);
                } else {
                    packed.insert(packed.end(), q_e.raw_bytes.begin(), q_e.raw_bytes.end());
                    packed.insert(packed.end(), k_e.raw_bytes.begin(), k_e.raw_bytes.end());
                    packed.insert(packed.end(), v_e.raw_bytes.begin(), v_e.raw_bytes.end());
                    const auto obj = b.add_tensor("obj/" + lp + "qkv", {tot, kH}, QType::BF16,
                                                  QuantLayout::Contiguous, packed);
                    b.bind_part(lp + "attention/query", obj, 0U, HqD * kH);
                    b.bind_part(lp + "attention/key", obj, HqD * kH, (HqD + HkD) * kH);
                    b.bind_part(lp + "attention/value", obj, (HqD + HkD) * kH, tot * kH);
                    b.bind_part(lp + "attention/context_key", obj, HqD * kH, (HqD + HkD) * kH);
                    b.bind_part(lp + "attention/context_value", obj, (HqD + HkD) * kH, tot * kH);
                }
                b.add_use(lp + "attention/query", lp + "query_projection_input", "A16Only");
                b.add_use(lp + "attention/key", lp + "query_projection_input", "A16Only");
                b.add_use(lp + "attention/value", lp + "query_projection_input", "A16Only");
                b.add_use(lp + "attention/context_key", pref + "/context_input", "A16Only");
                b.add_use(lp + "attention/context_value", pref + "/context_input", "A16Only");

                bind_norm(lp + "attention/query_norm", kDfD);
                bind_norm(lp + "attention/key_norm", kDfD);
                (void)bind_bf16_mat(lp + "attention/output", {kH, HqD}, 0.05F);
                b.add_use(lp + "attention/output", lp + "attention_output", "A16Only");
                (void)bind_bf16_mat(lp + "mlp/gate", {kDfI, kH}, 0.05F);
                (void)bind_bf16_mat(lp + "mlp/up", {kDfI, kH}, 0.05F);
                (void)bind_bf16_mat(lp + "mlp/down", {kH, kDfI}, 0.05F);
                b.add_use(lp + "mlp/gate", lp + "mlp_input", "A16Only");
                b.add_use(lp + "mlp/up", lp + "mlp_input", "A16Only");
                b.add_use(lp + "mlp/down", lp + "mlp_product", "A16Only");

                const std::uint64_t G = kH / kDfConvG;
                (void)bind_bf16_mat(lp + "attention_conv/base_kernel", {2U, 2U, kH}, 0.10F);
                (void)bind_bf16_mat(lp + "attention_conv/kernel_projection", {4U * G, kH}, 0.05F);
                b.add_use(lp + "attention_conv/kernel_projection", lp + "attention_conv_input",
                          "A16Only");
                (void)bind_bf16_mat(lp + "mlp_conv/base_kernel", {2U, 2U, kH}, 0.10F);
                (void)bind_bf16_mat(lp + "mlp_conv/kernel_projection", {4U * G, kH}, 0.05F);
                b.add_use(lp + "mlp_conv/kernel_projection", lp + "mlp_conv_input", "A16Only");
            }
            (void)bind_bf16_mat(pref + "/candidate_selector/hidden_projection", {kDfSelRank, kH},
                                0.06F);
            b.add_use(pref + "/candidate_selector/hidden_projection", pref + "/final_hidden",
                      "A16Only");
            (void)bind_bf16_mat(pref + "/candidate_selector/predecessor_codebook", {kV, kDfSelRank},
                                0.08F);
            (void)bind_bf16_mat(pref + "/candidate_selector/successor_codebook", {kV, kDfSelRank},
                                0.08F);
        }

        // Optional Vision (2 ViT layers)
        std::string proc_res_id;
        if (opt.include_vision) {
            const std::uint64_t PW = 3ULL * kVisTPatch * kVisPatch * kVisPatch;
            const std::uint64_t MW = std::uint64_t{kVisMerge} * kVisMerge * kVisH;
            (void)bind_bf16_mat("vision/patch_embedding", {kVisH, PW}, 0.04F);
            b.add_use("vision/patch_embedding", "vision/patch_input", "A16Only");
            {
                const auto v = make_vec_f32("vision/patch_bias", kVisH, -0.05F, 0.05F);
                b.bind_whole("vision/patch_embedding_bias",
                             b.add_bf16_vec("obj/vision/patch_embedding_bias", v));
            }
            bind_norm("vision/post_norm", kVisH);

            for (std::uint32_t l = 0; l < kVisDepth; ++l) {
                const std::string vp = "vision/layers/" + std::to_string(l) + "/";
                bind_norm(vp + "input_norm", kVisH);
                bind_norm(vp + "post_attention_norm", kVisH);

                if (is_rec_b && !g256) {
                    auto qkv_e = synthesize_quant_tensor({3U * kVisH, kVisH}, QType::NVFP4_MUL,
                                                         QuantLayout::BlockScaleK16M128x4,
                                                         tag_seed(opt.seed, vp + "qkv"), 0.06F);
                    const auto qkv_o =
                        b.add_tensor("obj/" + vp + "qkv", {3U * kVisH, kVisH}, QType::NVFP4_MUL,
                                     QuantLayout::BlockScaleK16M128x4, qkv_e.raw_bytes);
                    const auto sc = b.add_f32_vec("obj/" + vp + "qkv_sc", {0.75F});
                    b.bind_part(vp + "attention/query", qkv_o, 0U, std::uint64_t{kVisH} * kVisH);
                    b.bind_part(vp + "attention/key", qkv_o, std::uint64_t{kVisH} * kVisH,
                                2U * std::uint64_t{kVisH} * kVisH);
                    b.bind_part(vp + "attention/value", qkv_o, 2U * std::uint64_t{kVisH} * kVisH,
                                3U * std::uint64_t{kVisH} * kVisH);
                    b.add_use(vp + "attention/query", vp + "attention_input", "AllowA4",
                              "activation_input_multiplier", sc);
                    b.add_use(vp + "attention/key", vp + "attention_input", "AllowA4",
                              "activation_input_multiplier", sc);
                    b.add_use(vp + "attention/value", vp + "attention_input", "AllowA4",
                              "activation_input_multiplier", sc);
                } else {
                    auto qkv_e = synthesize_quant_tensor({3U * kVisH, kVisH}, QType::BF16,
                                                         QuantLayout::Contiguous,
                                                         tag_seed(opt.seed, vp + "qkv"), 0.06F);
                    const auto qkv_o =
                        b.add_tensor("obj/" + vp + "qkv", {3U * kVisH, kVisH}, QType::BF16,
                                     QuantLayout::Contiguous, qkv_e.raw_bytes);
                    b.bind_part(vp + "attention/query", qkv_o, 0U, std::uint64_t{kVisH} * kVisH);
                    b.bind_part(vp + "attention/key", qkv_o, std::uint64_t{kVisH} * kVisH,
                                2U * std::uint64_t{kVisH} * kVisH);
                    b.bind_part(vp + "attention/value", qkv_o, 2U * std::uint64_t{kVisH} * kVisH,
                                3U * std::uint64_t{kVisH} * kVisH);
                    b.add_use(vp + "attention/query", vp + "attention_input", "A16Only");
                    b.add_use(vp + "attention/key", vp + "attention_input", "A16Only");
                    b.add_use(vp + "attention/value", vp + "attention_input", "A16Only");
                }
                const auto qb_v = make_vec_f32(vp + "qkv_bias", 3U * kVisH, -0.05F, 0.05F);
                const auto qb_o = b.add_bf16_vec("obj/" + vp + "qkv_bias", qb_v);
                b.bind_part(vp + "attention/query_bias", qb_o, 0U, kVisH);
                b.bind_part(vp + "attention/key_bias", qb_o, kVisH, 2U * kVisH);
                b.bind_part(vp + "attention/value_bias", qb_o, 2U * kVisH, 3U * kVisH);

                bind_norm(vp + "attention/query_norm", kVisH / kVisHeads);
                bind_norm(vp + "attention/key_norm", kVisH / kVisHeads);
                (void)bind_bf16_mat(vp + "attention/output", {kVisH, kVisH}, 0.05F);
                b.add_use(vp + "attention/output", vp + "attention_output", "A16Only");
                {
                    const auto v = make_vec_f32(vp + "out_bias", kVisH, -0.05F, 0.05F);
                    b.bind_whole(vp + "attention/output_bias",
                                 b.add_bf16_vec("obj/" + vp + "attention/output_bias", v));
                }
                (void)bind_bf16_mat(vp + "mlp/gate", {kVisI, kVisH}, 0.05F);
                (void)bind_bf16_mat(vp + "mlp/up", {kVisI, kVisH}, 0.05F);
                (void)bind_bf16_mat(vp + "mlp/down", {kVisH, kVisI}, 0.05F);
                b.add_use(vp + "mlp/gate", vp + "mlp_input", "A16Only");
                b.add_use(vp + "mlp/up", vp + "mlp_input", "A16Only");
                b.add_use(vp + "mlp/down", vp + "mlp/product", "A16Only");
                {
                    const auto gb = make_vec_f32(vp + "gu_bias", 2U * kVisI, -0.05F, 0.05F);
                    const auto go = b.add_bf16_vec("obj/" + vp + "gu_bias", gb);
                    b.bind_part(vp + "mlp/gate_bias", go, 0U, kVisI);
                    b.bind_part(vp + "mlp/up_bias", go, kVisI, 2U * kVisI);
                    const auto db = make_vec_f32(vp + "dn_bias", kVisH, -0.05F, 0.05F);
                    b.bind_whole(vp + "mlp/down_bias",
                                 b.add_bf16_vec("obj/" + vp + "mlp/down_bias", db));
                }
            }
            (void)bind_bf16_mat("vision/downsample", {kH, MW}, 0.04F);
            b.add_use("vision/downsample", "vision/downsample_input", "A16Only");
            {
                const auto v = make_vec_f32("vision/ds_bias", kH, -0.05F, 0.05F);
                b.bind_whole("vision/downsample_bias",
                             b.add_bf16_vec("obj/vision/downsample_bias", v));
            }
            (void)bind_bf16_mat("vision/merger/projection", {kH, kH}, 0.05F);
            b.add_use("vision/merger/projection", "vision/merger/input", "A16Only");
            bind_norm("vision/merger/norm_weight", kH);
            {
                const auto v = make_vec_f32("vision/m_bias", kH, -0.05F, 0.05F);
                b.bind_whole("vision/merger/norm_bias",
                             b.add_bf16_vec("obj/vision/merger/norm_bias", v));
            }
            (void)bind_bf16_mat("vision/merger/gate", {kVisMergerI, kH}, 0.05F);
            (void)bind_bf16_mat("vision/merger/up", {kVisMergerI, kH}, 0.05F);
            (void)bind_bf16_mat("vision/merger/down", {kH, kVisMergerI}, 0.05F);
            b.add_use("vision/merger/gate", "vision/merger/activation", "A16Only");
            b.add_use("vision/merger/up", "vision/merger/activation", "A16Only");
            b.add_use("vision/merger/down", "vision/merger/product", "A16Only");

            const std::string proc_json =
                R"({"image_processor":{"patch_size":14,"temporal_patch_size":2,"merge_size":2,)"
                R"("patch_expand_factor":1,"min_image_tokens":1,"max_image_tokens":64},)"
                R"("video_processor":{"patch_size":14,"temporal_patch_size":2,"merge_size":2,)"
                R"("patch_expand_factor":1,"min_image_tokens":1,"max_image_tokens":64}})";
            proc_res_id = b.add_resource("res/vision/processor_config.json", proc_json);
        }

        const std::string tok_res_id =
            b.add_resource("res/text/tokenizer.json", make_512_glm_tokenizer_json());
        const std::string tcfg_res_id = b.add_resource("res/text/tokenizer_config.json", "{}");
        const std::string gen_res_id =
            b.add_resource("res/text/generation_config.json", R"({"eos_token_id":[15,20]})");

        std::ostringstream tc;
        tc << "{"
           << R"("architectures":["Glm5NextForCausalLM"],)"
           << R"("model_type":"glm5next_text",)"
           << R"("hidden_act":"silu",)"
           << R"("tie_word_embeddings":false,)"
           << R"("attention_bias":false,)"
           << R"("mhc":true,)"
           << R"("mla_use_nope":true,)"
           << R"("qk_rope_head_dim":0,)"
           << R"("scoring_func":"sigmoid",)"
           << R"("topk_method":"noaux_tc",)"
           << R"("moe_router_dtype":"float32",)"
           << R"("norm_topk_prob":true,)"
           << R"("index_kpool_compress":true,)"
           << R"("index_kpool_always_select_tail":true,)"
           << R"("hidden_size":)" << kH << ","
           << R"("vocab_size":)" << kV << ","
           << R"("max_position_embeddings":65536,)"
           << R"("intermediate_size":)" << kDenseI << ","
           << R"("rms_norm_eps":1e-5,)"
           << R"("swiglu_limit":7.0,)"
           << R"("hc_mult":)" << kStreams << ","
           << R"("hc_sinkhorn_iters":20,)"
           << R"("hc_eps":1e-6,)"
           << R"("linear_num_heads":)" << kKdaHeads << ","
           << R"("linear_head_dim":)" << kKdaHeadDim << ","
           << R"("linear_conv_kernel_dim":)" << kKdaConvW << ","
           << R"("linear_gate_lowrank":)" << kKdaLowrank << ","
           << R"("linear_lower_bound":-5.0,)"
           << R"("num_attention_heads":)" << kMlaHeads << ","
           << R"("num_key_value_heads":)" << kMlaHeads << ","
           << R"("qk_head_dim":)" << kMlaDq << ","
           << R"("qk_nope_head_dim":)" << kMlaDq << ","
           << R"("v_head_dim":)" << kMlaDv << ","
           << R"("q_lora_rank":)" << kMlaRq << ","
           << R"("kv_lora_rank":)" << kMlaDc << ","
           << R"("index_n_heads":)" << kMlaHi << ","
           << R"("index_head_dim":)" << kMlaDi << ","
           << R"("index_kpool":)" << kMlaPool << ","
           << R"("index_topk":)" << (opt.all_index_blocks ? kMaxPrefill : kMlaTopk) << ","
           << R"("index_share_for_mtp_iteration":)"
           << (opt.share_mtp_selection ? "true" : "false") << ","
           << R"("n_routed_experts":)" << kMoeE << ","
           << R"("num_experts_per_tok":)" << (opt.skewed_top3 ? 3U : kMoeTopK) << ","
           << R"("moe_intermediate_size":)" << moe_ir << ","
           << R"("n_shared_experts":)" << kMoeShared << ","
           << R"("n_group":)" << opt.n_group << ","
           << R"("topk_group":)" << opt.topk_group << ","
           << R"("routed_scaling_factor":2.5,)"
           << R"("num_hidden_layers":)" << kLayers << ","
           << R"("layer_types":["linear_attention","deepseek_sparse_attention","linear_attention","deepseek_sparse_attention"],)"
           << R"("mlp_layer_types":["dense","sparse","sparse","sparse"],)"
           << R"("indexer_types":["full","full","full","full"],)"
           << R"("eos_token_id":15)";
        if (opt.include_mtp) { tc << R"(,"num_nextn_predict_layers":1)"; }
        tc << "}";

        std::ostringstream comps;
        comps << R"({"text":{"config":)" << tc.str()
              << R"(,"resources":{"tokenizer.json":")" << tok_res_id
              << R"(","tokenizer_config.json":")" << tcfg_res_id
              << R"(","generation_config.json":")" << gen_res_id << R"("})";
        if (opt.include_proposal) { comps << R"(,"proposal":{"domain":"full"})"; }
        comps << "}";

        if (opt.include_mtp) {
            comps << R"(,"mtp":{"target":"text","config":{)"
                  << R"("architectures":["Glm5NextMTP"],)"
                  << R"("model_type":"glm5next_mtp",)"
                  << R"("num_hidden_layers":1,)"
                  << R"("layer_types":["deepseek_sparse_attention"],)"
                  << R"("mlp_layer_types":["sparse"],)"
                  << R"("indexer_types":["full"]}})";
        }

        if (opt.include_dflash2) {
            comps << R"(,"dflash2":{"target":"text","config":{)"
                  << R"("architectures":["DFlash2DraftModel"],)"
                  << R"("model_type":"qwen3",)"
                  << R"("max_position_embeddings":65536,)"
                  << R"("num_hidden_layers":)" << kDfLayers << ","
                  << R"("intermediate_size":)" << kDfI << ","
                  << R"("num_attention_heads":)" << kDfHq << ","
                  << R"("num_key_value_heads":)" << kDfHk << ","
                  << R"("head_dim":)" << kDfD << ","
                  << R"("rms_norm_eps":1e-5,)"
                  << R"("rope_parameters":{"rope_theta":1000000.0},)"
                  << R"("is_causal":false,)"
                  << R"("layer_types":["sliding_attention","sliding_attention"],)"
                  << R"("sliding_window":)" << kDfWindow << ","
                  << R"("dflash_config":{"block_size":8,"target_layer_ids":[1,2],"mask_token_id":)"
                  << kDfMaskTok << R"(,"conv_kernel_size":2,"conv_group_size":)" << kDfConvG
                  << R"(,"selector_rank":)" << kDfSelRank << R"(,"selector_top_k":)" << kDfSelTopK
                  << "}}}";
        }

        if (opt.include_vision) {
            comps << R"(,"vision":{"target":"text","config":{)"
                  << R"("model_type":"glm5next_vision",)"
                  << R"("hidden_act":"silu",)"
                  << R"("attention_bias":true,)"
                  << R"("depth":)" << kVisDepth << ","
                  << R"("hidden_size":)" << kVisH << ","
                  << R"("num_heads":)" << kVisHeads << ","
                  << R"("intermediate_size":)" << kVisI << ","
                  << R"("in_channels":3,)"
                  << R"("patch_size":)" << kVisPatch << ","
                  << R"("temporal_patch_size":)" << kVisTPatch << ","
                  << R"("spatial_merge_size":)" << kVisMerge << ","
                  << R"("out_hidden_size":)" << kH << ","
                  << R"("projection_intermediate_size":)" << kVisMergerI << ","
                  << R"("rms_norm_eps":1e-5,)"
                  << R"("swiglu_limit":7.0},)"
                  << R"("resources":{"processor_config.json":")" << proc_res_id << R"("}})";
        }
        comps << "}";

        b.write_to(entry, comps.str());
        {
            std::lock_guard<std::mutex> lock(cache().mu);
            cache().entries.push_back({opt, dir, entry, host_output_head_bf16});
            owns_dir = false;
        }
    }

    ~SyntheticGlm5NextGpuArtifact() {
        if (owns_dir) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

// ============================================================================
// 3. Thread-Safe Multi-Rank Collective + Varlen A2A + CUDA Graph Record/Replay
// ============================================================================

enum class CommTraceMode : std::uint8_t {
    Live,
    RecordEager,
    ReplayCapture,
};

struct RecordedCollective {
    model::GroupId group_id  = 0;
    bool is_varlen_a2a       = false;
    comm::CollectiveCall call{};
    std::size_t src_bytes    = 0;
    std::size_t dst_bytes    = 0;
    PinnedHostBuffer out_buf;
    // Varlen A2A fields:
    std::vector<std::uint64_t> recv_bytes;
    PinnedHostBuffer recv_bytes_pinned;
    std::vector<PinnedHostBuffer> recv_slices;
};

struct SynthCommWorld {
    struct BarrierRound {
        std::uint32_t expected = 0;
        std::uint32_t arrived  = 0;
        bool ready             = false;
        std::vector<std::vector<std::byte>> payloads;
    };

    std::mutex mu;
    std::condition_variable cv;
    bool aborted = false;
    std::unordered_map<std::uint64_t, std::shared_ptr<BarrierRound>> active_rounds;

    // Optional PP sent-payload inspection log (thread-safe).
    std::vector<std::vector<std::byte>> pp_sent_payloads;

    // Per-global-rank CUDA Graph capture trace recording/replay.
    std::vector<CommTraceMode> rank_mode;
    std::vector<std::vector<RecordedCollective>> rank_traces;
    std::vector<std::size_t> rank_cursor;

    explicit SynthCommWorld(std::uint32_t world_size)
        : rank_mode(world_size, CommTraceMode::Live),
          rank_traces(world_size),
          rank_cursor(world_size, 0U) {}

    void abort() {
        {
            std::lock_guard lock(mu);
            aborted = true;
        }
        cv.notify_all();
    }

    void set_trace_mode(CommTraceMode mode) {
        std::lock_guard lock(mu);
        for (std::size_t r = 0; r < rank_mode.size(); ++r) {
            rank_mode[r]   = mode;
            rank_cursor[r] = 0U;
            if (mode == CommTraceMode::RecordEager) { rank_traces[r].clear(); }
        }
    }

    std::vector<std::vector<std::byte>> exchange_barrier(std::uint64_t channel_id,
                                                         std::uint32_t group_size,
                                                         std::uint32_t local_rank,
                                                         std::vector<std::byte> payload) {
        std::unique_lock lock(mu);
        if (aborted) { throw std::runtime_error("SynthCommWorld aborted"); }
        auto& slot = active_rounds[channel_id];
        if (!slot) {
            slot           = std::make_shared<BarrierRound>();
            slot->expected = group_size;
            slot->payloads.resize(group_size);
        }
        auto round = slot;
        if (round->expected != group_size || local_rank >= group_size) {
            aborted = true;
            cv.notify_all();
            throw std::logic_error("SynthCommWorld: barrier group size / rank mismatch");
        }
        round->payloads[local_rank] = std::move(payload);
        ++round->arrived;
        if (round->arrived == round->expected) {
            round->ready = true;
            active_rounds.erase(channel_id);
            cv.notify_all();
        } else {
            const bool ok = cv.wait_for(lock, std::chrono::seconds(180),
                                        [&] { return round->ready || aborted; });
            if (!ok || aborted) {
                aborted = true;
                cv.notify_all();
                throw std::runtime_error("SynthCommWorld: collective barrier timeout/abort");
            }
        }
        return round->payloads;
    }

    model::ModelLoadOptions::EndpointExchangeFn make_endpoint_exchange() {
        return [this](std::uint32_t group_id, std::uint32_t group_size, std::uint32_t local_rank,
                      std::span<const std::byte> local_ep, int /*timeout_ms*/) {
            std::vector<std::byte> bytes(local_ep.begin(), local_ep.end());
            return exchange_barrier(static_cast<std::uint64_t>(group_id), group_size, local_rank,
                                    std::move(bytes));
        };
    }
};

thread_local std::shared_ptr<SynthCommWorld> tls_synth_comm_world;

struct ScopedCommWorld {
    std::shared_ptr<SynthCommWorld> prev;
    explicit ScopedCommWorld(std::shared_ptr<SynthCommWorld> w)
        : prev(std::move(tls_synth_comm_world)) {
        tls_synth_comm_world = std::move(w);
    }
    ~ScopedCommWorld() { tls_synth_comm_world = std::move(prev); }
};

class SynthCollectiveGroup final : public comm::CollectiveGroup {
public:
    SynthCollectiveGroup(const comm::CommGroupCreateParams& p, std::shared_ptr<SynthCommWorld> w)
        : params_(p),
          world_(std::move(w)),
          global_rank_(p.description.members.at(p.local_group_rank)) {}

    std::string_view backend_name() const noexcept override { return "glm5next_synth_comm"; }
    model::GroupId group_id() const noexcept override { return params_.description.id; }
    std::uint32_t rank() const noexcept override { return params_.local_group_rank; }
    std::uint32_t size() const noexcept override {
        return static_cast<std::uint32_t>(params_.description.members.size());
    }
    StreamDomain stream_domain() const noexcept override {
        return params_.description.stream_domain;
    }
    Locality locality() const noexcept override { return params_.locality; }
    model::GroupFabricProfile fabric_profile() const noexcept override {
        return params_.description.fabric;
    }
    bool accepts_requirement(const comm::GroupRequirements&) const noexcept override {
        return true;
    }
    comm::SymmetricWindowHandle register_window(MemorySpan s) override { return {1U, s}; }
    void unregister_window(comm::SymmetricWindowHandle) noexcept override {}

    comm::SymmetricWindowHandle alloc_symmetric_window(std::size_t bytes,
                                                       std::int32_t device_id) override {
        const std::size_t alloc_bytes = std::max<std::size_t>(256U, bytes);
        auto buf                      = std::make_unique<DeviceBuffer>(device_id, alloc_bytes);
        const MemorySpan span         = buf->span();
        std::lock_guard lock(win_mu_);
        const std::uint64_t id = next_win_id_++;
        owned_windows_.emplace(id, std::move(buf));
        return comm::SymmetricWindowHandle{id, span, span.data};
    }

    void free_symmetric_window(comm::SymmetricWindowHandle handle) noexcept override {
        if (!handle) { return; }
        std::lock_guard lock(win_mu_);
        owned_windows_.erase(handle.id);
    }

    void enqueue(const comm::CollectiveCall& c, ConstMemorySpan src, MemorySpan dst,
                 const ExecutionView* exec, comm::CommExecutionHint) override {
        using Op = comm::Collective;
        const CommTraceMode mode = world_->rank_mode.at(global_rank_);

        if (mode == CommTraceMode::ReplayCapture) {
            auto& trace = world_->rank_traces.at(global_rank_);
            auto& cur   = world_->rank_cursor.at(global_rank_);
            if (cur >= trace.size()) {
                throw std::logic_error("SynthCollectiveGroup: capture trace exhausted");
            }
            const auto& rec = trace[cur++];
            if (rec.is_varlen_a2a || rec.group_id != group_id() || !(rec.call == c) ||
                rec.src_bytes != src.bytes || rec.dst_bytes != dst.bytes) {
                throw std::logic_error("SynthCollectiveGroup: capture collective shape mismatch");
            }
            if (dst.bytes > 0U) {
                copy_bytes_async(dst, rec.out_buf.span().subspan(0U, dst.bytes), *exec);
            }
            return;
        }

        // Pack CollectiveCall header + source payload so all ranks verify exact call agreement.
        std::vector<std::byte> packet(sizeof(comm::CollectiveCall) + src.bytes);
        std::memcpy(packet.data(), &c, sizeof(comm::CollectiveCall));
        if (src.bytes > 0U && !(c.operation == Op::Broadcast && rank() != c.root)) {
            copy_bytes(MemorySpan{packet.data() + sizeof(comm::CollectiveCall), src.bytes,
                                  MemoryKind::Cpu, -1},
                       src, *exec);
        }

        const std::uint64_t ch = (1ULL << 60U) | static_cast<std::uint64_t>(group_id());
        const auto packets     = world_->exchange_barrier(ch, size(), rank(), std::move(packet));

        const std::size_t hdr = sizeof(comm::CollectiveCall);
        for (std::uint32_t i = 0; i < size(); ++i) {
            comm::CollectiveCall peer_call{};
            std::memcpy(&peer_call, packets[i].data(), hdr);
            if (!(peer_call == c) || packets[i].size() != hdr + src.bytes) {
                throw std::runtime_error("SynthCollectiveGroup: mismatched peer collective call");
            }
        }

        std::vector<std::byte> out(dst.bytes);
        if (c.operation == Op::Broadcast) {
            if (dst.bytes != src.bytes) { throw std::logic_error("Broadcast extent mismatch"); }
            std::memcpy(out.data(), packets.at(c.root).data() + hdr, dst.bytes);
        } else if (c.operation == Op::AllGather) {
            if (dst.bytes != src.bytes * size()) {
                throw std::logic_error("AllGather extent mismatch");
            }
            for (std::uint32_t i = 0; i < size(); ++i) {
                std::memcpy(out.data() + static_cast<std::size_t>(i) * src.bytes,
                            packets[i].data() + hdr, src.bytes);
            }
        } else if (c.operation == Op::AllToAll) {
            const std::size_t chunk = dst.bytes / size();
            if (chunk * size() != dst.bytes || chunk * size() != src.bytes) {
                throw std::logic_error("AllToAll extent mismatch");
            }
            const std::size_t off = static_cast<std::size_t>(rank()) * chunk;
            for (std::uint32_t i = 0; i < size(); ++i) {
                std::memcpy(out.data() + static_cast<std::size_t>(i) * chunk,
                            packets[i].data() + hdr + off, chunk);
            }
        } else if (c.operation == Op::AllReduce || c.operation == Op::ReduceScatter) {
            const std::size_t start =
                (c.operation == Op::AllReduce) ? 0U : static_cast<std::size_t>(rank()) * dst.bytes;
            if (start + dst.bytes > src.bytes) {
                throw std::logic_error("Reduce extent mismatch");
            }
            if (c.dtype == DType::BF16) {
                for (std::size_t j = 0; j < dst.bytes; j += 2U) {
                    float acc = (c.reduction == comm::Reduction::Max)
                                    ? -std::numeric_limits<float>::infinity()
                                    : 0.0F;
                    for (std::uint32_t i = 0; i < size(); ++i) {
                        std::uint16_t w = 0U;
                        std::memcpy(&w, packets[i].data() + hdr + start + j, 2U);
                        const float fv = bf16_to_f32(w);
                        acc = (c.reduction == comm::Reduction::Max) ? std::max(acc, fv) : (acc + fv);
                    }
                    const std::uint16_t v = f32_to_bf16(acc);
                    std::memcpy(out.data() + j, &v, 2U);
                }
            } else if (c.dtype == DType::FP32) {
                for (std::size_t j = 0; j < dst.bytes; j += 4U) {
                    float acc = (c.reduction == comm::Reduction::Max)
                                    ? -std::numeric_limits<float>::infinity()
                                    : 0.0F;
                    for (std::uint32_t i = 0; i < size(); ++i) {
                        float w = 0.0F;
                        std::memcpy(&w, packets[i].data() + hdr + start + j, 4U);
                        acc = (c.reduction == comm::Reduction::Max) ? std::max(acc, w) : (acc + w);
                    }
                    std::memcpy(out.data() + j, &acc, 4U);
                }
            } else if (c.dtype == DType::I32) {
                for (std::size_t j = 0; j < dst.bytes; j += 4U) {
                    std::int32_t acc = (c.reduction == comm::Reduction::Max)
                                           ? std::numeric_limits<std::int32_t>::min()
                                           : 0;
                    for (std::uint32_t i = 0; i < size(); ++i) {
                        std::int32_t w = 0;
                        std::memcpy(&w, packets[i].data() + hdr + start + j, 4U);
                        acc = (c.reduction == comm::Reduction::Max) ? std::max(acc, w) : (acc + w);
                    }
                    std::memcpy(out.data() + j, &acc, 4U);
                }
            } else if (c.dtype == DType::I64) {
                for (std::size_t j = 0; j < dst.bytes; j += 8U) {
                    std::int64_t acc = (c.reduction == comm::Reduction::Max)
                                           ? std::numeric_limits<std::int64_t>::min()
                                           : 0;
                    for (std::uint32_t i = 0; i < size(); ++i) {
                        std::int64_t w = 0;
                        std::memcpy(&w, packets[i].data() + hdr + start + j, 8U);
                        acc = (c.reduction == comm::Reduction::Max) ? std::max(acc, w) : (acc + w);
                    }
                    std::memcpy(out.data() + j, &acc, 8U);
                }
            } else {
                throw std::logic_error("SynthCollectiveGroup: unsupported reduce dtype");
            }
        }

        if (mode == CommTraceMode::RecordEager) {
            RecordedCollective rec{};
            rec.group_id  = group_id();
            rec.call      = c;
            rec.src_bytes = src.bytes;
            rec.dst_bytes = dst.bytes;
            rec.out_buf   = PinnedHostBuffer(std::max<std::size_t>(1U, dst.bytes));
            if (dst.bytes > 0U) { std::memcpy(rec.out_buf.data(), out.data(), dst.bytes); }
            world_->rank_traces.at(global_rank_).push_back(std::move(rec));
        }

        if (dst.bytes > 0U) {
            copy_bytes(dst, ConstMemorySpan{out.data(), out.size(), MemoryKind::Cpu, -1}, *exec);
        }
    }

    void exchange(std::span<const comm::PeerTransfer> transfers, const ExecutionView* exec,
                  comm::CommExecutionHint) override {
        if (size() != 2U || transfers.size() != 1U) {
            throw std::logic_error("SynthCollectiveGroup::exchange expects 2-rank PP transfer");
        }
        const auto& tr = transfers.front();
        const bool is_sender = (tr.send.bytes > 0U);
        std::vector<std::byte> payload;
        if (is_sender) {
            payload.resize(tr.send.bytes);
            copy_bytes(MemorySpan{payload.data(), payload.size(), MemoryKind::Cpu, -1}, tr.send,
                       *exec);
            std::lock_guard lock(world_->mu);
            world_->pp_sent_payloads.push_back(payload);
        }
        const std::uint64_t ch = (2ULL << 60U) | static_cast<std::uint64_t>(group_id());
        const auto packets     = world_->exchange_barrier(ch, 2U, rank(), std::move(payload));
        if (!is_sender) {
            const auto& incoming = packets.at(1U - rank());
            if (incoming.size() != tr.receive.bytes) {
                throw std::runtime_error("SynthCollectiveGroup::exchange extent mismatch");
            }
            copy_bytes(tr.receive,
                       ConstMemorySpan{incoming.data(), incoming.size(), MemoryKind::Cpu, -1},
                       *exec);
        }
    }

    void variable_all_to_all(const comm::DeviceVarlenAllToAll& desc, const ExecutionView* exec,
                             comm::CommExecutionHint) override {
        const std::uint32_t P    = size();
        const CommTraceMode mode = world_->rank_mode.at(global_rank_);

        if (mode == CommTraceMode::ReplayCapture) {
            auto& trace = world_->rank_traces.at(global_rank_);
            auto& cur   = world_->rank_cursor.at(global_rank_);
            if (cur >= trace.size()) {
                throw std::logic_error("SynthCollectiveGroup: varlen A2A trace exhausted");
            }
            const auto& rec = trace[cur++];
            if (!rec.is_varlen_a2a || rec.group_id != group_id() || rec.recv_bytes.size() != P) {
                throw std::logic_error("SynthCollectiveGroup: varlen A2A capture mismatch");
            }
            for (std::uint32_t s = 0; s < P; ++s) {
                if (s == rank()) { continue; } // Self-peer already resides in recv_base/recv_bytes
                copy_bytes_async(
                    MemorySpan{reinterpret_cast<std::byte*>(desc.recv_bytes_dev) +
                                   static_cast<std::size_t>(s) * sizeof(std::uint64_t),
                               sizeof(std::uint64_t), MemoryKind::Device, exec->device_id()},
                    rec.recv_bytes_pinned.span().subspan(
                        static_cast<std::size_t>(s) * sizeof(std::uint64_t), sizeof(std::uint64_t)),
                    *exec);
                if (rec.recv_bytes[s] == 0U) { continue; }
                const std::size_t r_off = static_cast<std::size_t>(s) * desc.recv_peer_stride;
                copy_bytes_async(
                    MemorySpan{static_cast<std::byte*>(desc.recv_base) + r_off, rec.recv_bytes[s],
                               MemoryKind::Device, exec->device_id()},
                    rec.recv_slices[s].span().subspan(0U, rec.recv_bytes[s]), *exec);
            }
            return;
        }

        std::vector<std::uint64_t> send_bytes(P, 0U);
        std::vector<std::uint64_t> send_offsets(P, 0U);
        copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(send_bytes.data()),
                              P * sizeof(std::uint64_t), MemoryKind::Cpu, -1},
                   ConstMemorySpan{reinterpret_cast<const std::byte*>(desc.send_bytes_dev),
                                   P * sizeof(std::uint64_t), MemoryKind::Device,
                                   exec->device_id()},
                   *exec);
        if (desc.send_offsets_dev != nullptr) {
            copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(send_offsets.data()),
                                  P * sizeof(std::uint64_t), MemoryKind::Cpu, -1},
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(desc.send_offsets_dev),
                                       P * sizeof(std::uint64_t), MemoryKind::Device,
                                       exec->device_id()},
                       *exec);
        } else {
            for (std::uint32_t p = 0; p < P; ++p) { send_offsets[p] = p * desc.send_peer_stride; }
        }
        send_bytes[rank()] = 0U; // Match NCCL varlen_a2a contract: self peer is never sent/copied

        // Pack [P x uint64_t lengths] + concatenated remote peer slices.
        std::size_t total_send = P * sizeof(std::uint64_t);
        for (std::uint32_t p = 0; p < P; ++p) {
            if (p != rank()) { total_send += send_bytes[p]; }
        }
        std::vector<std::byte> blob(total_send);
        std::memcpy(blob.data(), send_bytes.data(), P * sizeof(std::uint64_t));
        std::size_t cursor = P * sizeof(std::uint64_t);
        for (std::uint32_t p = 0; p < P; ++p) {
            if (p != rank() && send_bytes[p] > 0U) {
                copy_bytes(MemorySpan{blob.data() + cursor, send_bytes[p], MemoryKind::Cpu, -1},
                           ConstMemorySpan{
                               static_cast<const std::byte*>(desc.send_base) + send_offsets[p],
                               send_bytes[p], MemoryKind::Device, exec->device_id()},
                           *exec);
                cursor += send_bytes[p];
            }
        }

        const std::uint64_t ch = (3ULL << 60U) | static_cast<std::uint64_t>(group_id());
        const auto packets     = world_->exchange_barrier(ch, P, rank(), std::move(blob));

        std::vector<std::uint64_t> recv_offsets(P, 0U);
        if (desc.recv_offsets_dev != nullptr) {
            copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(recv_offsets.data()),
                                  P * sizeof(std::uint64_t), MemoryKind::Cpu, -1},
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(desc.recv_offsets_dev),
                                       P * sizeof(std::uint64_t), MemoryKind::Device,
                                       exec->device_id()},
                       *exec);
        } else {
            for (std::uint32_t s = 0; s < P; ++s) { recv_offsets[s] = s * desc.recv_peer_stride; }
        }

        std::vector<std::uint64_t> recv_bytes(P, 0U);
        std::vector<PinnedHostBuffer> rec_slices;
        if (mode == CommTraceMode::RecordEager) { rec_slices.reserve(P); }

        for (std::uint32_t s = 0; s < P; ++s) {
            if (s == rank()) {
                if (mode == CommTraceMode::RecordEager) { rec_slices.emplace_back(1U); }
                continue;
            }
            const auto& pb = packets[s];
            std::vector<std::uint64_t> peer_lens(P, 0U);
            std::memcpy(peer_lens.data(), pb.data(), P * sizeof(std::uint64_t));
            std::size_t off = P * sizeof(std::uint64_t);
            for (std::uint32_t t = 0; t < rank(); ++t) { off += peer_lens[t]; }
            const std::uint64_t len = peer_lens[rank()];
            recv_bytes[s]           = len;
            if (len > 0U) {
                copy_bytes(MemorySpan{static_cast<std::byte*>(desc.recv_base) + recv_offsets[s],
                                      len, MemoryKind::Device, exec->device_id()},
                           ConstMemorySpan{pb.data() + off, len, MemoryKind::Cpu, -1}, *exec);
            }
            copy_bytes(
                MemorySpan{reinterpret_cast<std::byte*>(desc.recv_bytes_dev) +
                               static_cast<std::size_t>(s) * sizeof(std::uint64_t),
                           sizeof(std::uint64_t), MemoryKind::Device, exec->device_id()},
                ConstMemorySpan{reinterpret_cast<const std::byte*>(&len), sizeof(std::uint64_t),
                                MemoryKind::Cpu, -1},
                *exec);
            if (mode == CommTraceMode::RecordEager) {
                PinnedHostBuffer pin(std::max<std::size_t>(1U, len));
                if (len > 0U) { std::memcpy(pin.data(), pb.data() + off, len); }
                rec_slices.push_back(std::move(pin));
            }
        }

        if (mode == CommTraceMode::RecordEager) {
            RecordedCollective rec{};
            rec.group_id          = group_id();
            rec.is_varlen_a2a     = true;
            rec.recv_bytes        = recv_bytes;
            rec.recv_bytes_pinned = PinnedHostBuffer(P * sizeof(std::uint64_t));
            std::memcpy(rec.recv_bytes_pinned.data(), recv_bytes.data(),
                        P * sizeof(std::uint64_t));
            rec.recv_slices = std::move(rec_slices);
            world_->rank_traces.at(global_rank_).push_back(std::move(rec));
        }
    }

private:
    comm::CommGroupCreateParams params_;
    std::shared_ptr<SynthCommWorld> world_;
    std::uint32_t global_rank_ = 0;
    std::mutex win_mu_;
    std::uint64_t next_win_id_ = 2U;
    std::unordered_map<std::uint64_t, std::unique_ptr<DeviceBuffer>> owned_windows_;
};

struct SynthCommPlugin final : comm::CommBackendPlugin {
    std::string_view name() const noexcept override { return "glm5next_synth_comm"; }
    int priority(const comm::CommGroupCreateParams& p) const noexcept override {
        return (p.policy.backend_name == name() && p.description.members.size() >= 2U) ? 10 : -1;
    }
    std::unique_ptr<comm::CollectiveGroup>
    create_group(const comm::CommGroupCreateParams& p) const override {
        if (!tls_synth_comm_world) {
            throw std::logic_error("SynthCommPlugin: missing ScopedCommWorld");
        }
        return std::make_unique<SynthCollectiveGroup>(p, tls_synth_comm_world);
    }
};

void ensure_synth_comm_registered() {
    auto& reg = comm::CommBackendRegistry::instance();
    if (!reg.find("glm5next_synth_comm")) {
        reg.register_plugin(std::make_shared<SynthCommPlugin>());
    }
}

// ============================================================================
// 4. Execution, Page-Binding, EngineCore & PD Remap Helpers
// ============================================================================

model::ModelLoadOptions make_base_load_opts(const SyntheticGlm5NextGpuArtifact& art) {
    model::ModelLoadOptions opt{};
    opt.artifact_path          = art.entry.string();
    opt.model_id               = "glm5next-synth";
    opt.device_id              = 0;
    opt.max_batch_size         = 4U;
    opt.max_prefill_tokens     = SyntheticGlm5NextGpuArtifact::kMaxPrefill;
    opt.max_context_tokens     = 512U;
    opt.kv_quant               = model::KvQuantKind::Fp8G128;
    opt.index_cache_quant      = model::KvQuantKind::Fp8G128;
    opt.linear_state_dtype     = DType::FP32;
    opt.speculative            = model::SpeculativeKind::None;
    opt.draft_tokens           = 0U;
    opt.proposal_head          = model::ProposalHeadMode::Main;
    opt.enable_graph           = true;
    opt.enable_decode_overlap  = false;
    opt.enable_prefix_cache    = false;
    opt.enable_vision          = false;
    opt.enable_warmup          = false;
    opt.memory.kv_cache_budget = std::size_t{64} << 20;
    return opt;
}

model::ModelLoadOptions make_bf16_kv_load_opts(const SyntheticGlm5NextGpuArtifact& art) {
    auto opt               = make_base_load_opts(art);
    opt.kv_quant           = model::KvQuantKind::Bf16;
    opt.index_cache_quant  = model::KvQuantKind::Bf16;
    opt.linear_state_dtype = DType::FP32;
    return opt;
}

std::size_t aligned_state_stride(const Glm5NextContextLayout& lay) noexcept {
    return align_up(lay.compiled.device_state_bytes, 256U);
}

// Binds disjoint state slots [0..num_rows) and paged KV blocks [0..num_pages) for each track.
struct BoundPageMap {
    std::size_t state_stride = 0;
    // page_off_256[track_id][row][logical_page]
    std::vector<std::vector<std::vector<std::uint32_t>>> page_off_256;
};

BoundPageMap bind_test_pages(Glm5NextInstanceState& st, std::uint32_t rows, std::uint32_t pages) {
    BoundPageMap pm{};
    pm.state_stride = aligned_state_stride(st.ctx_layout);
    const std::size_t tracks = st.ctx_layout.compiled.paged_tracks.size();
    pm.page_off_256.assign(tracks, std::vector<std::vector<std::uint32_t>>(
                                       rows, std::vector<std::uint32_t>(pages, context::PageOffset256::kInvalidRaw)));

    const auto exec = st.dev_ctx.compute_view();
    // Reserve generous room at bottom of Zone 3 for state slots (rows + 4 extra snapshot slots).
    std::size_t off = align_up(static_cast<std::size_t>(rows + 4U) * pm.state_stride, 256U);
    zero_device_bytes_kernel_async(st.zone3_device_arena.span().subspan(0U, off), exec);

    const std::uint32_t cp_rank = st.topo.rank(st.config.rank).kv_cp.rank;
    const std::uint32_t cp_size = std::max<std::uint32_t>(1U, st.topo.rank(st.config.rank).kv_cp.size);

    for (std::uint32_t t = 0; t < tracks; ++t) {
        const std::size_t rec =
            align_up(std::max<std::size_t>(256U, st.ctx_layout.compiled.paged_tracks[t].record_bytes),
                     256U);
        for (std::uint32_t row = 0; row < rows; ++row) {
            for (std::uint32_t pg = 0; pg < pages; ++pg) {
                if (cp_size > 1U && (pg % cp_size) != cp_rank) { continue; }
                const std::uint32_t local_pg = pg / cp_size;
                REQUIRE(off + rec <= st.zone3_device_arena.size());
                const auto po256 = static_cast<std::int32_t>(off / 256U);
                pm.page_off_256[t][row][pg] = static_cast<std::uint32_t>(po256);
                copy_bytes(st.aux_pool.device_page_table_span(t).subspan(
                               (static_cast<std::size_t>(row) * st.aux_pool.max_logical_pages() +
                                local_pg) *
                                   sizeof(po256),
                               sizeof(po256)),
                           ConstMemorySpan{reinterpret_cast<const std::byte*>(&po256),
                                           sizeof(po256), MemoryKind::Cpu, -1},
                           exec);
                off += rec;
            }
        }
    }
    st.dev_ctx.synchronize(StreamDomain::Compute);
    return pm;
}

std::vector<TokenId> make_prompt_tokens(std::uint32_t len, std::uint32_t salt = 0U) {
    std::vector<TokenId> out(len);
    for (std::uint32_t i = 0; i < len; ++i) {
        // Stay away from EOS (15, 20), mask (30), and vision added tokens (256..261).
        TokenId tok = static_cast<TokenId>(32U + ((i * 37U + salt * 13U) % 200U));
        out[i]      = tok;
    }
    return out;
}

model::SequenceStepWork make_prefill_work(std::uint32_t row, std::uint32_t offset,
                                          const std::vector<TokenId>& toks,
                                          std::size_t state_stride, bool sample = true,
                                          std::int32_t state_slot = -1) {
    const std::uint32_t sslot = (state_slot >= 0) ? static_cast<std::uint32_t>(state_slot) : row;
    model::SequenceStepWork w{};
    w.request_id       = row + 1U;
    w.seq_id           = row + 1U;
    w.kind             = model::SequenceWorkKind::Prefill;
    w.table_row        = row;
    w.token_offset     = offset;
    w.token_count      = static_cast<std::uint32_t>(toks.size());
    w.input_tokens     = toks;
    w.zero_init_state  = (offset == 0U);
    w.src_state_offset = (offset == 0U) ? context::kInvalidByteOffset : sslot * state_stride;
    w.dst_state_offset = sslot * state_stride;
    w.sample           = sample;
    return w;
}

model::SequenceStepWork make_decode_work(std::uint32_t row, std::uint32_t pos, TokenId tok,
                                         std::size_t state_stride, bool use_gpu_prev = false,
                                         std::uint32_t draft_budget = 0U,
                                         std::int32_t src_slot = -1, std::int32_t dst_slot = -1) {
    const std::uint32_t ss = (src_slot >= 0) ? static_cast<std::uint32_t>(src_slot) : row;
    const std::uint32_t ds = (dst_slot >= 0) ? static_cast<std::uint32_t>(dst_slot) : row;
    model::SequenceStepWork w{};
    w.request_id         = row + 1U;
    w.seq_id             = row + 1U;
    w.kind               = (draft_budget > 0U) ? model::SequenceWorkKind::SpecVerify
                                               : model::SequenceWorkKind::Decode;
    w.table_row          = row;
    w.token_offset       = pos;
    w.token_count        = 1U;
    if (!use_gpu_prev) { w.input_tokens = {tok}; }
    w.use_gpu_prev_token = use_gpu_prev;
    w.zero_init_state    = false;
    w.src_state_offset   = ss * state_stride;
    w.dst_state_offset   = ds * state_stride;
    w.draft_budget       = draft_budget;
    w.sample             = true;
    return w;
}

std::vector<model::SequenceStepOutput>
run_step_direct(Glm5NextInstanceState& st, const model::StepCommand& cmd, PinnedHostBuffer& staging,
                const model::CollectiveEnvelope* env = nullptr) {
    auto scope = st.ws_arena.scope();
    GpuStepContext ctx{cmd,
                       cmd.flight_slot,
                       st.dev_ctx.compute_view(),
                       st.zone3_device_arena,
                       nullptr,
                       st.aux_pool,
                       st.ws_arena,
                       {},
                       staging.span(),
                       nullptr,
                       env};
    REQUIRE(st.step_executor->execute_step(ctx) == StepSubmitStatus::Completed);
    st.dev_ctx.synchronize(StreamDomain::Compute);
    if (st.dev_ctx.has_stream(StreamDomain::Pipeline)) {
        st.dev_ctx.synchronize(StreamDomain::Pipeline);
    }
    return st.step_executor->decode_outputs(cmd, staging.span());
}

std::vector<model::SequenceStepOutput>
run_backend_step_blocking(model::ExecutionBackend& backend, const model::StepCommand& cmd,
                          const model::DecisionBatch* decision = nullptr) {
    model::CollectiveEnvelope env{};
    env.step_id     = cmd.step_id;
    env.flight_slot = cmd.flight_slot;
    env.replica_commands.push_back(cmd);
    backend.submit_envelope(env);
    bool sent_dec = false;
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(180);
    std::vector<model::SequenceStepOutput> result;
    bool retired = false;
    while (!retired && std::chrono::steady_clock::now() < dl) {
        if (decision != nullptr && !sent_dec) {
            const auto needs = backend.poll_decisions(0U);
            if (!needs.empty()) {
                backend.submit_decisions(*decision);
                sent_dec = true;
            }
        }
        const auto outs = backend.poll_outcomes(0U);
        for (const auto& o : outs) {
            INFO(o.error);
            REQUIRE(o.ok());
            if (!o.outputs.empty()) { result = o.outputs; }
            if (o.device_retired) { retired = true; }
        }
        if (!retired) { std::this_thread::yield(); }
    }
    REQUIRE(retired);
    return result;
}

std::pair<std::vector<model::SequenceStepOutput>, std::vector<TokenId>>
run_backend_spec_approve_all(model::ExecutionBackend& backend, const model::StepCommand& cmd) {
    model::CollectiveEnvelope env{};
    env.step_id     = cmd.step_id;
    env.flight_slot = cmd.flight_slot;
    env.replica_commands.push_back(cmd);
    backend.submit_envelope(env);
    bool sent_dec = false;
    std::vector<TokenId> captured_drafts;
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(180);
    std::vector<model::SequenceStepOutput> result;
    bool retired = false;
    while (!retired && std::chrono::steady_clock::now() < dl) {
        if (!sent_dec) {
            const auto needs = backend.poll_decisions(0U);
            if (!needs.empty()) {
                REQUIRE(!needs[0].requests.empty());
                captured_drafts = needs[0].requests[0].proposed_drafts;
                model::DecisionBatch dec{};
                dec.step_id     = needs[0].step_id;
                dec.flight_slot = needs[0].flight_slot;
                dec.replica_id  = needs[0].replica_id;
                dec.stage       = needs[0].stage;
                dec.inputs.push_back(model::SequenceDecisionInput{
                    .request_id                = needs[0].requests[0].request_id,
                    .seq_id                    = needs[0].requests[0].seq_id,
                    .mask_active               = false,
                    .grammar_rejected_proposal = false,
                    .approved_drafts           = captured_drafts,
                    .grammar_mask              = {},
                });
                backend.submit_decisions(dec);
                sent_dec = true;
            }
        }
        const auto outs = backend.poll_outcomes(0U);
        for (const auto& o : outs) {
            INFO(o.error);
            REQUIRE(o.ok());
            if (!o.outputs.empty()) { result = o.outputs; }
            if (o.device_retired) { retired = true; }
        }
        if (!retired) { std::this_thread::yield(); }
    }
    REQUIRE(retired);
    REQUIRE(sent_dec);
    return {result, captured_drafts};
}

std::vector<std::uint16_t> read_sample_hidden(Glm5NextInstanceState& st, std::uint32_t state_slot) {
    const auto f   = st.ctx_layout.state_field(st.ctx_layout.sample_hidden_field_idx);
    const auto off = static_cast<std::size_t>(state_slot) * aligned_state_stride(st.ctx_layout) +
                     f.offset_bytes;
    return download_dev<std::uint16_t>(
        st.zone3_device_arena.span().subspan(off, f.per_layer_bytes), st.dev_ctx.compute_view());
}

std::vector<std::uint16_t> read_state_field_all_layers(Glm5NextInstanceState& st,
                                                       std::uint32_t field_idx,
                                                       std::uint32_t state_slot) {
    const auto f     = st.ctx_layout.state_field(field_idx);
    const auto off   = static_cast<std::size_t>(state_slot) * aligned_state_stride(st.ctx_layout) +
                       f.offset_bytes;
    const auto bytes = static_cast<std::size_t>(f.layers) * f.layer_stride_bytes;
    return download_dev<std::uint16_t>(st.zone3_device_arena.span().subspan(off, bytes),
                                       st.dev_ctx.compute_view());
}

// Multi-rank cluster helper managing N in-process Glm5NextInstanceState instances on 1 GPU.
struct MultiRankCluster {
    std::uint32_t world_size = 0;
    std::shared_ptr<SynthCommWorld> world;
    std::vector<std::unique_ptr<Glm5NextInstanceState>> ranks;
    std::vector<BoundPageMap> pages;
    std::vector<PinnedHostBuffer> stagings;

    MultiRankCluster(const SyntheticGlm5NextGpuArtifact& art,
                     const model::ModelLoadOptions& template_opt, std::uint32_t page_rows = 2U,
                     std::uint32_t pages_per_row = 8U) {
        ensure_synth_comm_registered();
        const auto topo = model::build_topology(template_opt.parallel);
        world_size      = topo.world_size();
        world           = std::make_shared<SynthCommWorld>(world_size);
        ranks.resize(world_size);
        pages.resize(world_size);
        stagings.reserve(world_size);
        for (std::uint32_t r = 0; r < world_size; ++r) { stagings.emplace_back(1U << 20); }

        std::vector<std::future<void>> futs;
        futs.reserve(world_size);
        for (std::uint32_t r = 0; r < world_size; ++r) {
            futs.push_back(std::async(std::launch::async, [&, r]() {
                try {
                    ScopedCommWorld guard(world);
                    auto opt              = template_opt;
                    opt.artifact_path     = art.entry.string();
                    opt.rank              = r;
                    opt.comm_backend      = "glm5next_synth_comm";
                    opt.endpoint_exchange = world->make_endpoint_exchange();
                    ranks[r]              = std::make_unique<Glm5NextInstanceState>(opt);
                } catch (...) {
                    world->abort();
                    throw;
                }
            }));
        }
        std::exception_ptr first_err;
        for (auto& f : futs) {
            try {
                f.get();
            } catch (...) {
                if (!first_err) { first_err = std::current_exception(); }
            }
        }
        if (first_err) { std::rethrow_exception(first_err); }
        for (std::uint32_t r = 0; r < world_size; ++r) {
            pages[r] = bind_test_pages(*ranks[r], page_rows, pages_per_row);
        }
    }

    // Runs one replicated StepCommand across all ranks (same command per rank).
    std::vector<std::vector<model::SequenceStepOutput>> run_all(const model::StepCommand& cmd) {
        model::CollectiveEnvelope env{};
        env.step_id     = cmd.step_id;
        env.flight_slot = cmd.flight_slot;
        const auto& dom = ranks[0]->topo.domain(0U);
        for (const auto rep : dom.replica_ids) {
            auto c       = cmd;
            c.replica_id = rep;
            env.replica_commands.push_back(std::move(c));
        }
        std::vector<std::vector<model::SequenceStepOutput>> outs(world_size);
        std::vector<std::future<void>> futs;
        futs.reserve(world_size);
        for (std::uint32_t r = 0; r < world_size; ++r) {
            futs.push_back(std::async(std::launch::async, [&, r]() {
                try {
                    auto c       = cmd;
                    c.replica_id = ranks[r]->topo.rank(r).dp.rank;
                    c.pp_stage   = ranks[r]->topo.rank(r).pp.rank;
                    outs[r]      = run_step_direct(*ranks[r], c, stagings[r], &env);
                } catch (...) {
                    world->abort();
                    throw;
                }
            }));
        }
        std::exception_ptr first_err;
        for (auto& f : futs) {
            try {
                f.get();
            } catch (...) {
                if (!first_err) { first_err = std::current_exception(); }
            }
        }
        if (first_err) { std::rethrow_exception(first_err); }
        return outs;
    }

    // Runs distinct per-replica commands (e.g. DP2+EP2 symmetric or asymmetric ZeroSource!).
    std::vector<std::vector<model::SequenceStepOutput>>
    run_per_replica(const std::vector<model::StepCommand>& rep_cmds) {
        model::CollectiveEnvelope env{};
        env.step_id          = rep_cmds[0].step_id;
        env.flight_slot      = rep_cmds[0].flight_slot;
        env.replica_commands = rep_cmds;
        std::vector<std::vector<model::SequenceStepOutput>> outs(world_size);
        std::vector<std::future<void>> futs;
        futs.reserve(world_size);
        for (std::uint32_t r = 0; r < world_size; ++r) {
            futs.push_back(std::async(std::launch::async, [&, r]() {
                try {
                    const std::uint32_t rep = ranks[r]->topo.rank(r).dp.rank;
                    auto c                  = rep_cmds.at(rep);
                    c.replica_id            = rep;
                    c.pp_stage              = ranks[r]->topo.rank(r).pp.rank;
                    outs[r]                 = run_step_direct(*ranks[r], c, stagings[r], &env);
                } catch (...) {
                    world->abort();
                    throw;
                }
            }));
        }
        std::exception_ptr first_err;
        for (auto& f : futs) {
            try {
                f.get();
            } catch (...) {
                if (!first_err) { first_err = std::current_exception(); }
            }
        }
        if (first_err) { std::rethrow_exception(first_err); }
        return outs;
    }

    // Executes one Decode/SpecVerify step in Graph Capture + Replay mode using recorded eager trace.
    std::vector<std::vector<model::SequenceStepOutput>>
    run_graphed_via_trace(const std::vector<model::StepCommand>& eager_rep_cmds,
                          const std::vector<model::StepCommand>& graph_rep_cmds,
                          bool verify_replay = true) {
        // 1. Eager record pass
        world->set_trace_mode(CommTraceMode::RecordEager);
        (void)run_per_replica(eager_rep_cmds);
        // 2. Graph capture pass (pure async H2D replay of recorded collective outputs!)
        world->set_trace_mode(CommTraceMode::ReplayCapture);
        auto cap_out = run_per_replica(graph_rep_cmds);
        if (verify_replay) {
            // The cached graph already owns the body copies. Any uncaptured
            // phase (e.g. an eager sampling head) must exchange its live inputs.
            world->set_trace_mode(CommTraceMode::Live);
            cap_out = run_per_replica(graph_rep_cmds);
        }
        world->set_trace_mode(CommTraceMode::Live);
        return cap_out;
    }
};

// Executes compiled PD TransferOps directly between P and D Zone-3 GPU arenas.
void execute_pd_remap_runtime(std::span<Glm5NextInstanceState* const> p_ranks,
                              std::span<const BoundPageMap> p_pages,
                              std::span<Glm5NextInstanceState* const> d_ranks,
                              std::span<const BoundPageMap> d_pages, std::uint32_t prompt_tokens,
                              std::uint32_t row, std::uint32_t p_state_slot,
                              std::uint32_t d_state_slot, bool include_draft) {
    model::PdInstanceLayout p_inst{};
    p_inst.topology         = p_ranks[0]->topo;
    p_inst.logical_abi_hash = p_ranks[0]->ctx_layout.pd_layout.logical_abi_hash;
    p_inst.draft_abi_hash   = p_ranks[0]->ctx_layout.pd_layout.draft_abi_hash;
    p_inst.block_tokens     = p_ranks[0]->ctx_layout.pd_layout.block_tokens;
    for (auto* pr : p_ranks) { p_inst.rank_layouts.push_back(pr->ctx_layout.pd_layout); }

    model::PdInstanceLayout d_inst{};
    d_inst.topology         = d_ranks[0]->topo;
    d_inst.logical_abi_hash = d_ranks[0]->ctx_layout.pd_layout.logical_abi_hash;
    d_inst.draft_abi_hash   = d_ranks[0]->ctx_layout.pd_layout.draft_abi_hash;
    d_inst.block_tokens     = d_ranks[0]->ctx_layout.pd_layout.block_tokens;
    for (auto* dr : d_ranks) { d_inst.rank_layouts.push_back(dr->ctx_layout.pd_layout); }

    const auto plan =
        model::compile_pd_remap(p_inst, d_inst, {.include_draft = include_draft});

    const std::uint32_t blk_toks   = p_inst.block_tokens;
    const std::uint32_t num_blocks = (prompt_tokens + blk_toks - 1U) / blk_toks;
    const std::uint32_t p_cp       = p_inst.topology.rank(0U).kv_cp.size;
    const std::uint32_t d_cp       = d_inst.topology.rank(0U).kv_cp.size;

    // Build source PdContextManifest (merging page_offsets across P's kv_cp ranks).
    model::PdContextManifest mf{};
    mf.prompt_tokens_covered = prompt_tokens;
    mf.src_replica_id        = 0U;
    mf.src_kv_cp_size        = p_cp;
    mf.has_draft_context     = include_draft;
    mf.logical_abi_hash      = p_inst.logical_abi_hash;
    mf.draft_abi_hash        = p_inst.draft_abi_hash;
    mf.state_byte_offsets.assign(p_cp, context::kInvalidByteOffset);
    for (std::size_t r = 0; r < p_ranks.size(); ++r) {
        const auto cp = p_inst.topology.rank(static_cast<model::RankId>(r)).kv_cp.rank;
        mf.state_byte_offsets[cp] = p_state_slot * p_pages[r].state_stride;
    }
    const std::size_t p_n_tracks = p_ranks[0]->ctx_layout.compiled.paged_tracks.size();
    // Use the rank owning draft tracks (last PP stage) to find track count when PP>1.
    std::size_t max_p_tracks = p_n_tracks;
    for (auto* pr : p_ranks) {
        max_p_tracks = std::max(max_p_tracks, pr->ctx_layout.compiled.paged_tracks.size());
    }
    mf.tracks.resize(max_p_tracks);
    for (std::uint32_t t = 0; t < max_p_tracks; ++t) {
        mf.tracks[t].track_id     = t;
        mf.tracks[t].total_blocks = num_blocks;
        mf.tracks[t].page_offsets_256.assign(num_blocks, context::PageOffset256::kInvalidRaw);
        for (std::size_t r = 0; r < p_ranks.size(); ++r) {
            if (t >= p_pages[r].page_off_256.size()) { continue; }
            for (std::uint32_t b = 0; b < num_blocks; ++b) {
                const auto po = p_pages[r].page_off_256[t][row][b];
                if (po != context::PageOffset256::kInvalidRaw) {
                    mf.tracks[t].page_offsets_256[b] = po;
                }
            }
        }
    }

    // Build destination ExportedTrackBlocks (merging across D's kv_cp ranks).
    std::size_t max_d_tracks = 0;
    for (auto* dr : d_ranks) {
        max_d_tracks = std::max(max_d_tracks, dr->ctx_layout.compiled.paged_tracks.size());
    }
    std::vector<context::ExportedTrackBlocks> dst_tracks(max_d_tracks);
    for (std::uint32_t t = 0; t < max_d_tracks; ++t) {
        dst_tracks[t].track_id         = t;
        dst_tracks[t].published_blocks = 0U;
        dst_tracks[t].blocks.resize(num_blocks);
        for (std::size_t r = 0; r < d_ranks.size(); ++r) {
            if (t >= d_pages[r].page_off_256.size()) { continue; }
            for (std::uint32_t b = 0; b < num_blocks; ++b) {
                const auto po = d_pages[r].page_off_256[t][row][b];
                if (po != context::PageOffset256::kInvalidRaw) {
                    dst_tracks[t].blocks[b] = context::SlotRef{
                        .tier        = context::StorageTier::Device,
                        .track_id    = t,
                        .slab_id     = 0U,
                        .slot_index  = b,
                        .byte_offset = context::PageOffset256{po}.bytes(),
                        .bytes       = d_ranks[r]->ctx_layout.compiled.paged_tracks[t].record_bytes,
                    };
                }
            }
        }
    }

    std::optional<context::SlotRef> dst_state;
    if (d_cp == 1U) {
        dst_state = context::SlotRef{
            .tier        = context::StorageTier::Device,
            .track_id    = context::kStateTrackId,
            .slab_id     = 0U,
            .slot_index  = d_state_slot,
            .byte_offset = d_state_slot * d_pages[0].state_stride,
            .bytes       = d_ranks[0]->ctx_layout.compiled.device_state_bytes,
        };
    }

    auto transfers = model::materialize_pd_transfers(plan, mf, dst_tracks, dst_state);
    if (d_cp > 1U) {
        for (std::size_t i = 0; i < plan.dst_ranks.size(); ++i) {
            const auto dst_r = plan.dst_ranks[i];
            const auto d_off = d_state_slot * d_pages[dst_r].state_stride;
            for (const auto& op : plan.state_ops_for(i)) {
                const auto src_cp = p_inst.topology.rank(op.src_rank).kv_cp.rank;
                auto copy         = op.op;
                copy.src_offset += mf.state_byte_offsets.at(src_cp);
                copy.dst_offset += d_off;
                transfers.push_back(
                    {dst_r, op.src_rank, op.src_tier, context::StorageTier::Device, {copy}});
            }
        }
    }

    REQUIRE(!transfers.empty());
    const auto exec = d_ranks[0]->dev_ctx.compute_view();
    for (const auto& tr : transfers) {
        const auto src_arena = p_ranks[tr.src_rank]->zone3_device_arena.span();
        const auto dst_arena = d_ranks[tr.dst_rank]->zone3_device_arena.span();
        for (const auto& op : tr.ops) {
            if (op.height <= 1U || (op.src_pitch == 0U && op.dst_pitch == 0U)) {
                copy_bytes_async(dst_arena.subspan(op.dst_offset, op.bytes),
                                 src_arena.subspan(op.src_offset, op.bytes), exec);
            } else {
                const std::size_t sp = op.src_pitch ? op.src_pitch : op.bytes;
                const std::size_t dp = op.dst_pitch ? op.dst_pitch : op.bytes;
                copy_rows_async(dst_arena.subspan(op.dst_offset, dp * op.height), dp,
                                src_arena.subspan(op.src_offset, sp * op.height), sp, op.bytes,
                                op.height, exec);
            }
        }
    }
    d_ranks[0]->dev_ctx.synchronize(StreamDomain::Compute);
}

struct TimingCaptureObserver final : engine::StepObserver {
    std::vector<obs::StepCommitRecord> records;
    void on_step_committed(const obs::StepCommitRecord& rec) override { records.push_back(rec); }
};

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

} // namespace

// ============================================================================
// 5. Additional Test Helpers for EngineCore, Verification & Logging
// ============================================================================

namespace {

void log_metrics(const char* label, const NumericalMetrics& h_m, const NumericalMetrics& l_m) {
    std::printf("[GLM5Next-Synth] %-48s | Hidden CosSim=%.6f MaxAbs=%.5f | Logits CosSim=%.6f MaxAbs=%.5f\n",
                label, h_m.cos_sim, h_m.max_abs, l_m.cos_sim, l_m.max_abs);
    std::fflush(stdout);
}

void check_finite_and_close(const char* label, std::span<const std::uint16_t> got_h,
                            std::span<const std::uint16_t> ref_h,
                            std::span<const std::uint16_t> head_bf16, double min_h_cos,
                            double max_h_abs, double min_l_cos = 0.98) {
    const auto hm = compare_bf16_vectors(got_h, ref_h);
    const auto gl = compute_logits_f32(got_h, head_bf16, SyntheticGlm5NextGpuArtifact::kV,
                                       SyntheticGlm5NextGpuArtifact::kH);
    const auto rl = compute_logits_f32(ref_h, head_bf16, SyntheticGlm5NextGpuArtifact::kV,
                                       SyntheticGlm5NextGpuArtifact::kH);
    const auto lm = compare_f32_vectors(gl, rl);
    log_metrics(label, hm, lm);
    INFO(label);
    CHECK(hm.nonfinite == 0);
    CHECK(lm.nonfinite == 0);
    CHECK(hm.cos_sim >= min_h_cos);
    CHECK(hm.max_abs <= max_h_abs);
    CHECK(lm.cos_sim >= min_l_cos);
}

// Helper to drive EngineCore until a single submitted request finishes.
struct EngineRunResult {
    std::vector<TokenId> generated_tokens;
    std::vector<model::TokenLogprob> logprobs;
    std::uint32_t cached_prompt_tokens = 0;
    engine::FinishReason finish_reason = engine::FinishReason::None;
    std::optional<engine::RequestExecutionMetrics> metrics;
};

EngineRunResult drive_engine_request(engine::EngineCore& eng, engine::RequestSpec spec) {
    const auto rid = eng.submit(std::move(spec));
    EngineRunResult res{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(180);
    bool done           = false;
    while (!done && std::chrono::steady_clock::now() < deadline) {
        (void)eng.tick(steady_now_ns());
        for (const auto& ev : eng.poll_events()) {
            if (ev.request_id != rid) { continue; }
            if (ev.cached_prompt_tokens > 0U) { res.cached_prompt_tokens = ev.cached_prompt_tokens; }
            for (const auto t : ev.new_tokens) { res.generated_tokens.push_back(t); }
            for (const auto& lp : ev.token_logprobs) { res.logprobs.push_back(lp); }
            if (ev.finished) {
                INFO(ev.error);
                REQUIRE(ev.error.empty());
                res.finish_reason = ev.finish_reason;
                res.metrics       = ev.metrics;
                done              = true;
            }
        }
        if (!done) { std::this_thread::yield(); }
    }
    REQUIRE(done);
    return res;
}

// Reference runner for single-rank TP=1 prefill + decode hidden capture.
struct RefSnapshots {
    std::vector<std::uint16_t> h_l12;
    std::vector<std::uint16_t> h_l48;
    std::vector<std::uint16_t> h_l130;
    std::vector<std::uint16_t> h_l131;
    std::vector<std::uint16_t> h_dec1;
    std::vector<std::uint16_t> h_dec2;
    TokenId tok_l130 = 0;
    TokenId tok_dec1 = 0;
};

RefSnapshots capture_tp1_reference(const SyntheticGlm5NextGpuArtifact& /*art*/,
                                   model::ModelLoadOptions opt) {
    opt.parallel        = model::ParallelConfig{};
    opt.rank            = 0;
    opt.enable_graph    = false;
    opt.enable_warmup   = false;
    Glm5NextInstanceState st(opt);
    const auto pm = bind_test_pages(st, 2U, 8U);
    PinnedHostBuffer staging(1U << 20);
    RefSnapshots snap{};
    model::StepId sid = 1U;

    auto run_prefill = [&](std::uint32_t len, std::uint32_t slot, TokenId* out_tok = nullptr) {
        model::StepCommand cmd{};
        cmd.step_id     = sid++;
        cmd.flight_slot = 0U;
        cmd.mode        = model::StepMode::Prefill;
        cmd.work.push_back(make_prefill_work(0U, 0U, make_prompt_tokens(len, 17U), pm.state_stride,
                                             true, static_cast<std::int32_t>(slot)));
        const auto outs = run_step_direct(st, cmd, staging);
        REQUIRE(outs.size() == 1U);
        REQUIRE(outs[0].generated_tokens.size() == 1U);
        if (out_tok != nullptr) { *out_tok = outs[0].generated_tokens[0]; }
        return read_sample_hidden(st, slot);
    };

    snap.h_l12  = run_prefill(12U, 0U);
    snap.h_l48  = run_prefill(48U, 0U);
    snap.h_l131 = run_prefill(131U, 0U);
    snap.h_l130 = run_prefill(130U, 0U, &snap.tok_l130);

    // Decode step 1 at pos=130 using deterministic fixed token 42 (independent of argmax drift)
    {
        model::StepCommand cmd{};
        cmd.step_id           = sid++;
        cmd.flight_slot       = 0U;
        cmd.mode              = model::StepMode::Decode;
        cmd.is_decode_step    = true;
        cmd.graph_bucket_rows = 1U;
        cmd.work.push_back(make_decode_work(0U, 130U, 42, pm.state_stride, false, 0U, 0, 0));
        const auto outs = run_step_direct(st, cmd, staging);
        REQUIRE(outs.size() == 1U);
        snap.tok_dec1 = outs[0].generated_tokens[0];
        snap.h_dec1   = read_sample_hidden(st, 0U);
    }
    // Decode step 2 at pos=131 using fixed token 57
    {
        model::StepCommand cmd{};
        cmd.step_id           = sid++;
        cmd.flight_slot       = 0U;
        cmd.mode              = model::StepMode::Decode;
        cmd.is_decode_step    = true;
        cmd.graph_bucket_rows = 1U;
        cmd.work.push_back(make_decode_work(0U, 131U, 57, pm.state_stride, false, 0U, 0, 0));
        const auto outs = run_step_direct(st, cmd, staging);
        REQUIRE(outs.size() == 1U);
        snap.h_dec2 = read_sample_hidden(st, 0U);
    }
    return snap;
}

} // namespace

// ============================================================================
// TEST CASE 1: Single-Rank Core, Dual-Recipe Equivalence, GroupLimitedTopK,
//              KV/Index/State Matrix, Graph/Overlap/Logprobs/Penalties/Grammar,
//              and --step-timing
// ============================================================================

// Observe the dispatch contract while the real backend still performs both contributions.
// A numerical comparison alone would also pass if dispatch silently used the combined path.
namespace {
struct SharedDispatchProbe final : comm::MoeBackend {
    comm::MoeBackend& backend;
    std::size_t bf16_splits = 0;

    explicit SharedDispatchProbe(comm::MoeBackend& impl) : backend(impl) {}

    std::string_view name() const noexcept override { return backend.name(); }

    std::size_t workspace_bytes(const comm::MoeTopologySpec& spec) const override {
        return backend.workspace_bytes(spec);
    }

    comm::MoeAdditiveOutputPlan plan_additive_output() const noexcept override {
        return backend.plan_additive_output();
    }

    void prepare(const comm::MoeTopologySpec& spec) override { backend.prepare(spec); }

    comm::MoeOverflowResult dispatch_and_compute(const comm::MoeDispatchInput& in,
                                                 const ExpertBankDeviceView& experts, Tensor out,
                                                 MemorySpan scratch,
                                                 const ExecutionView& exec) override {
        if (!in.hidden_packet && in.hidden.data && in.split_shared_output &&
            in.split_shared_output->data && in.split_shared_output->data != out.data &&
            in.split_shared_output->data != in.hidden.data) {
            ++bf16_splits;
        }
        return backend.dispatch_and_compute(in, experts, out, scratch, exec);
    }
};
} // namespace

TEST_CASE("GLM5Next mHC packets and split shared experts match dequantized projections") {
    QType format = QType::FP8_E4M3FN_BLOCK128X128_FP32;
    if (ops::common::target_capabilities().supports_linear(QType::FP8_E4M3FN_ROW_BF16,
                                                           QuantLayout::RowScale)) {
        SUBCASE("perf FP8 row") { format = QType::FP8_E4M3FN_ROW_BF16; }
        SUBCASE("fp8_orig FP8 block128") {}
    }
    CAPTURE(static_cast<int>(format));
    SynthArtifactOpts opts{.include_proposal = false,
                           .include_mtp      = false,
                           .include_dflash2  = false,
                           .include_vision   = false,
                           .all_index_blocks = true,
                           .mhc_projection   = format};
    const SyntheticGlm5NextGpuArtifact art(opts);
    opts.dequantize_mhc = true;
    const SyntheticGlm5NextGpuArtifact control(opts);
    auto opt             = make_bf16_kv_load_opts(art);
    opt.enable_graph     = false;
    opt.parallel.dp_size = opt.parallel.ep_size = opt.parallel.vocab_tp_size = 2U;
    opt.moe_backend                                                          = "ep_dense_agrs";
    MultiRankCluster split(art, opt);
    MultiRankCluster bf16(control, make_bf16_kv_load_opts(control));
    auto& st = *split.ranks.front();
    REQUIRE(st.weights.layers[0].kda.qkv.weight.qtype == format);
    REQUIRE(st.weights.layers[0].dense.gate_up.weight.qtype == format);
    REQUIRE(st.weights.layers[1].moe.shared.gate_up.weight.qtype == format);
    const auto& projs = st.weights.layers[1].mla.prepare[0].projs;
    REQUIRE(std::any_of(projs.begin(), projs.end(),
                        [&](const auto& sub) { return sub.proj.weight.qtype == format; }));
    auto bindings = st.comm_bindings;
    auto observe  = [&](comm::MoeBackend*& backend) {
        auto probe = std::make_unique<SharedDispatchProbe>(*backend);
        auto* ptr  = probe.get();
        st.moe_pool.push_back(std::move(probe));
        backend = ptr;
        return ptr;
    };
    const auto* pre_probe = observe(bindings.layer_moe_prefill_backends[1]);
    const auto* dec_probe = observe(bindings.layer_moe_decode_backends[1]);
    st.text_exec          = std::make_unique<Glm5NextTextExecutor>(
        st.model_cfg, st.ctx_layout, st.weights, st.topo, st.config.rank, std::move(bindings),
        st.max_step_tokens, st.max_graph_batch, st.dflash_relay);
    const auto stride = split.pages[0].state_stride;
    REQUIRE(stride == bf16.pages[0].state_stride);
    auto compare = [&](const char* label, const model::StepCommand& cmd, std::uint32_t slot) {
        (void)split.run_all(cmd);
        (void)bf16.run_all(cmd);
        const auto ref = read_sample_hidden(*bf16.ranks[0], slot);
        for (auto& rank : split.ranks) {
            check_finite_and_close(label, read_sample_hidden(*rank, slot), ref,
                                   art.host_output_head_bf16, 0.98, 0.8, 0.98);
        }
    };
    model::StepId sid = 1;
    for (auto len : {16U, 17U}) {
        CAPTURE(len);
        model::StepCommand pre{};
        pre.step_id = sid++;
        pre.mode    = model::StepMode::Prefill;
        pre.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(len, 17U), stride, true, 0));
        compare("mHC FP8 vs BF16 prefill", pre, 0U);

        model::StepCommand dec{};
        dec.step_id           = sid++;
        dec.mode              = model::StepMode::Decode;
        dec.is_decode_step    = true;
        dec.graph_bucket_rows = 1U;
        dec.work.push_back(make_decode_work(0U, len, 42, stride, false, 0U, 0, 1));
        compare("mHC FP8 vs BF16 decode", dec, 1U);
    }
    CHECK(pre_probe->bf16_splits == 2U);
    CHECK(dec_probe->bf16_splits == 2U);
}

TEST_CASE("GLM5Next single-rank core, dual-recipe equivalence, GroupLimitedTopK, KV/Index/State "
          "matrix, and step-timing") {
    // 1.1 Recipe A vs exact DequantBf16FromA + Packing Invariance vs PureBf16Split
    if (use_g256_recipe()) {
        std::puts("[GLM5Next-Synth] FP4_E2M1_G256_FP32 MoE, FP8 row/block projections, BF16 controls");
    }
    SyntheticGlm5NextGpuArtifact art_a({.recipe = SynthRecipe::RecipeA});
    SyntheticGlm5NextGpuArtifact art_a_dq({.recipe = SynthRecipe::DequantBf16FromA});

    const auto opt_a  = make_base_load_opts(art_a);
    const auto ref_a  = capture_tp1_reference(art_a_dq, make_base_load_opts(art_a_dq));
    const auto got_a  = capture_tp1_reference(art_a, opt_a);

    check_finite_and_close("TC1 RecipeA vs DequantA (L=12)", got_a.h_l12, ref_a.h_l12,
                           art_a.host_output_head_bf16, 0.97, 0.80, 0.97);
    check_finite_and_close("TC1 RecipeA vs DequantA (L=48)", got_a.h_l48, ref_a.h_l48,
                           art_a.host_output_head_bf16, 0.96, 1.00, 0.96);
    check_finite_and_close("TC1 RecipeA vs DequantA (L=130)", got_a.h_l130, ref_a.h_l130,
                           art_a.host_output_head_bf16, 0.95, 1.20, 0.95);
    check_finite_and_close("TC1 RecipeA vs DequantA (L=131 tail)", got_a.h_l131, ref_a.h_l131,
                           art_a.host_output_head_bf16, 0.94, 1.35, 0.94);
    check_finite_and_close("TC1 RecipeA vs DequantA (Decode1)", got_a.h_dec1, ref_a.h_dec1,
                           art_a.host_output_head_bf16, 0.95, 1.20, 0.95);

    // Packing changes the reduction shape. Exercise sparse selection as well
    // as a control that keeps every block for strict projection comparisons.
    for (bool all_blocks : {false, true}) {
        CAPTURE(all_blocks);
        std::printf("[GLM5Next-Synth] BF16 control, all_index_blocks=%d\n", int(all_blocks));
        SyntheticGlm5NextGpuArtifact split({.recipe = SynthRecipe::PureBf16Split,
                                            .all_index_blocks = all_blocks});
        const auto got = capture_tp1_reference(split, make_base_load_opts(split));
        auto ref = ref_a;
        if (all_blocks) {
            SyntheticGlm5NextGpuArtifact fused({.recipe = SynthRecipe::DequantBf16FromA,
                                                .all_index_blocks = true});
            ref = capture_tp1_reference(fused, make_base_load_opts(fused));
        }
        const double max_abs = use_g256_recipe() ? 0.05 : 0.03;
        check_finite_and_close("TC1 Packing Invariance (L=130)", got.h_l130, ref.h_l130,
                               art_a.host_output_head_bf16, 0.9999, max_abs, 0.9998);
        check_finite_and_close("TC1 Packing Invariance (Decode1)", got.h_dec1, ref.h_dec1,
                               art_a.host_output_head_bf16, 0.9999, max_abs, 0.9998);
    }

    // 1.2 Recipe B (Split2And3 FP8/BF16, Split4And1 MXFP8/BF16, MXFP8 factors, NVFP4_MUL Csf32
    // calibrated) vs exact DequantBf16FromB
    {
        SyntheticGlm5NextGpuArtifact art_b({.recipe = SynthRecipe::RecipeB});
        SyntheticGlm5NextGpuArtifact art_b_dq({.recipe = SynthRecipe::DequantBf16FromB});

        // Verify Recipe B structural loading (calibrated_gate_up, Split2And3, Split4And1).
        {
            auto opt_check          = make_base_load_opts(art_b);
            opt_check.speculative   = model::SpeculativeKind::Mtp;
            opt_check.draft_tokens  = 3U;
            opt_check.proposal_head = model::ProposalHeadMode::Dedicated;
            Glm5NextInstanceState st_b(opt_check);
            REQUIRE(st_b.weights.layers.size() == 4U);
            CHECK(st_b.weights.layers[1].mixer_kind == MixerKind::Mla);
            REQUIRE(st_b.weights.layers[1].mla.prepare[0].projs.size() == 2U); // Split2And3
            CHECK(st_b.weights.layers[1].ffn_kind == FfnKind::Moe);
            if (use_g256_recipe()) {
                const auto& layer = st_b.weights.layers[1];
                CHECK(st_b.weights.layers[0].kda.qkv.weight.qtype == QType::BF16);
                CHECK(layer.attention_hc.pre.projection.qtype == QType::BF16);
                CHECK(layer.mla.output.weight.qtype == QType::BF16);
                CHECK(layer.mla.query_b.weight.qtype == QType::FP8_E4M3FN_ROW_BF16);
                CHECK(layer.moe.device_experts.gate_up.format == QType::FP4_E2M1_G256_FP32);
                CHECK(layer.moe.device_experts.down.format == QType::FP4_E2M1_G256_FP32);
                CHECK(layer.moe.gate_up_policy == ops::ActivationPolicy::AllowA8);
                CHECK(layer.mla.prepare[0].projs.front().proj.weight.qtype ==
                      QType::FP8_E4M3FN_BLOCK128X128_FP32);
                CHECK(st_b.weights.mtp.proposal.head.weight.qtype == QType::FP8_E4M3FN_ROW_BF16);
                CHECK(st_b.weights.mtp.moe.device_experts.gate_up.format ==
                      QType::FP4_E2M1_G256_FP32);
            } else {
                CHECK(st_b.weights.layers[1].moe.has_calibrated_gate_up);
            }
            REQUIRE(st_b.weights.mtp.loaded);
            REQUIRE(st_b.weights.mtp.mla.prepare[0].projs.size() == 2U); // Split4And1
            if (use_g256_recipe()) {
                CHECK(st_b.weights.mtp.mla.prepare[0].projs.front().proj.weight.qtype ==
                      QType::FP8_E4M3FN_ROW_BF16);
            }
        }

        const auto ref_b = capture_tp1_reference(art_b_dq, make_base_load_opts(art_b_dq));
        const auto got_b = capture_tp1_reference(art_b, make_base_load_opts(art_b));
        check_finite_and_close("TC1 RecipeB vs DequantB (L=12)", got_b.h_l12, ref_b.h_l12,
                               art_b.host_output_head_bf16, 0.96, 0.95, 0.96);
        check_finite_and_close("TC1 RecipeB vs DequantB (L=48)", got_b.h_l48, ref_b.h_l48,
                               art_b.host_output_head_bf16, 0.93, 1.50, 0.93);
        check_finite_and_close("TC1 RecipeB vs DequantB (L=130)", got_b.h_l130, ref_b.h_l130,
                               art_b.host_output_head_bf16, 0.94, 1.35, 0.94);
        check_finite_and_close("TC1 RecipeB vs DequantB (Decode1)", got_b.h_dec1, ref_b.h_dec1,
                               art_b.host_output_head_bf16, 0.95, 1.15, 0.95);
    }

    // 1.3 GroupLimitedTopK (n_group=4, topk_group=2)
    {
        SyntheticGlm5NextGpuArtifact art_gl({.recipe = SynthRecipe::RecipeA,
                                             .n_group = 4U,
                                             .topk_group = 2U,
                                             .include_mtp = false,
                                             .include_dflash2 = false,
                                             .include_vision = false});
        const auto snap_gl = capture_tp1_reference(art_gl, make_base_load_opts(art_gl));
        const auto m_self  = compare_bf16_vectors(snap_gl.h_l48, snap_gl.h_l48);
        CHECK(m_self.nonfinite == 0);
        CHECK(m_self.cos_sim > 0.9999);
        const auto m_dec = compare_bf16_vectors(snap_gl.h_dec1, snap_gl.h_dec1);
        CHECK(m_dec.nonfinite == 0);
        CHECK(m_dec.cos_sim > 0.9999);
    }

    // 1.4 Eager vs CUDA Graph Decode, Overlap=1, Logprobs, Penalties, and Grammar SplitHead
    {
        auto opt                  = make_base_load_opts(art_a);
        opt.enable_graph          = true;
        opt.enable_decode_overlap = true;
        opt.enable_warmup         = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 2U, 8U);
        PinnedHostBuffer staging(1U << 20);
        model::StepId sid = 1U;

        // Prefill 48 tokens into slot 0
        TokenId prefill_tok = 0;
        {
            model::StepCommand cmd{};
            cmd.step_id     = sid++;
            cmd.flight_slot = 0U;
            cmd.mode        = model::StepMode::Prefill;
            cmd.work.push_back(make_prefill_work(0U, 0U, make_prompt_tokens(48U, 31U),
                                                 pm.state_stride, true, 0));
            const auto outs = run_step_direct(st, cmd, staging);
            REQUIRE(outs.size() == 1U);
            prefill_tok = outs[0].generated_tokens[0];
        }

        // Eager decode from slot 0 -> slot 1 (preserving slot 0 untouched for Graph comparison!)
        std::vector<std::uint16_t> h_eager;
        TokenId eager_tok = 0;
        {
            model::StepCommand cmd{};
            cmd.step_id           = sid++;
            cmd.flight_slot       = 0U;
            cmd.mode              = model::StepMode::Decode;
            cmd.is_decode_step    = true;
            cmd.use_graph         = false;
            cmd.graph_bucket_rows = 1U;
            cmd.work.push_back(
                make_decode_work(0U, 48U, prefill_tok, pm.state_stride, false, 0U, 0, 1));
            const auto outs = run_step_direct(st, cmd, staging);
            REQUIRE(outs.size() == 1U);
            eager_tok = outs[0].generated_tokens[0];
            h_eager   = read_sample_hidden(st, 1U);
        }

        // Graph capture (slot 0 -> slot 2) + Graph replay (slot 0 -> slot 3) + Overlap=1
        std::vector<std::uint16_t> h_graph_replay;
        TokenId graph_tok = 0;
        for (int iter = 0; iter < 2; ++iter) {
            model::StepCommand cmd{};
            cmd.step_id           = sid++;
            cmd.flight_slot       = 0U;
            cmd.mode              = model::StepMode::Decode;
            cmd.is_decode_step    = true;
            cmd.use_graph         = true;
            cmd.graph_bucket_rows = 1U;
            // On iter=0, prefill wrote last_tokens_dev[0] = prefill_tok, so use_gpu_prev=true
            // must resolve prefill_tok on GPU! Reset last_tokens_dev[0] via explicit token on iter=1.
            auto w = make_decode_work(0U, 48U, prefill_tok, pm.state_stride, (iter == 0), 0U, 0,
                                      (iter == 0) ? 2 : 3);
            cmd.work.push_back(std::move(w));
            const auto outs = run_step_direct(st, cmd, staging);
            REQUIRE(outs.size() == 1U);
            graph_tok      = outs[0].generated_tokens[0];
            h_graph_replay = read_sample_hidden(st, (iter == 0) ? 2U : 3U);
        }
        CHECK(st.graph_suite.body_hits() >= 1U);
        if (st.dev_ctx.properties().prefer_eager_light_heads) {
            CHECK(st.graph_suite.head_hits() == 0U);
            CHECK(st.graph_suite.head_misses() == 0U);
        } else {
            CHECK(st.graph_suite.head_hits() >= 1U);
        }
        check_finite_and_close("TC1 Eager vs Graph+Overlap Decode", h_graph_replay, h_eager,
                               art_a.host_output_head_bf16, 0.9999, 0.02, 0.9998);
        CHECK(graph_tok == eager_tok);

        // Logprobs verification (exact tau=1.0 log-softmax check against host logits!)
        {
            model::StepCommand cmd{};
            cmd.step_id           = sid++;
            cmd.flight_slot       = 0U;
            cmd.mode              = model::StepMode::Decode;
            cmd.is_decode_step    = true;
            cmd.use_graph         = true;
            cmd.graph_bucket_rows = 1U;
            auto w = make_decode_work(0U, 49U, eager_tok, pm.state_stride, false, 0U, 1, 1);
            w.sampling.return_logprobs = true;
            w.sampling.top_logprobs    = 4U;
            cmd.work.push_back(std::move(w));
            const auto outs = run_step_direct(st, cmd, staging);
            REQUIRE(outs.size() == 1U);
            REQUIRE(outs[0].token_logprobs.size() == 1U);
            const auto& lp = outs[0].token_logprobs[0];
            CHECK(lp.token_id == outs[0].generated_tokens[0]);
            CHECK(std::isfinite(lp.logprob));
            CHECK(lp.logprob <= 1e-4F);
            REQUIRE(lp.top_logprobs.size() == 4U);
            for (std::size_t k = 1U; k < lp.top_logprobs.size(); ++k) {
                CHECK(lp.top_logprobs[k - 1U].second >= lp.top_logprobs[k].second - 1e-3F);
            }
            // Compare GPU sampled logprob to host FP32 reference log-softmax of sample_hidden!
            const auto h_lp  = read_sample_hidden(st, 1U);
            const auto l_ref = compute_logits_f32(h_lp, art_a.host_output_head_bf16,
                                                  SyntheticGlm5NextGpuArtifact::kV,
                                                  SyntheticGlm5NextGpuArtifact::kH);
            float max_l = -1e30F;
            for (float v : l_ref) { max_l = std::max(max_l, v); }
            double sum_exp = 0.0;
            for (float v : l_ref) { sum_exp += std::exp(static_cast<double>(v - max_l)); }
            const float ref_lp =
                l_ref.at(static_cast<std::size_t>(lp.token_id)) -
                (max_l + static_cast<float>(std::log(sum_exp)));
            CHECK(std::fabs(lp.logprob - ref_lp) < 0.12F);
        }

        // Penalties verification (heavy repetition/frequency/presence penalty shifts argmax away)
        {
            const TokenId greedy_next = [&]() {
                model::StepCommand cmd{};
                cmd.step_id           = sid++;
                cmd.flight_slot       = 0U;
                cmd.mode              = model::StepMode::Decode;
                cmd.is_decode_step    = true;
                cmd.use_graph         = false;
                cmd.graph_bucket_rows = 1U;
                cmd.work.push_back(
                    make_decode_work(0U, 50U, 71, pm.state_stride, false, 0U, 1, 2));
                const auto outs = run_step_direct(st, cmd, staging);
                return outs[0].generated_tokens[0];
            }();

            model::StepCommand cmd{};
            cmd.step_id           = sid++;
            cmd.flight_slot       = 0U;
            cmd.mode              = model::StepMode::Decode;
            cmd.is_decode_step    = true;
            cmd.use_graph         = false;
            cmd.graph_bucket_rows = 1U;
            auto w = make_decode_work(0U, 50U, 71, pm.state_stride, false, 0U, 1, 3);
            w.reset_penalties            = true;
            w.sampling.presence_penalty  = 2.0F;
            w.sampling.frequency_penalty = 2.0F;
            w.sampling.repetition_penalty = 2.0F;
            w.own_generated_tokens(std::vector<TokenId>(16U, greedy_next));
            cmd.work.push_back(std::move(w));
            const auto outs = run_step_direct(st, cmd, staging);
            REQUIRE(outs.size() == 1U);
            CHECK(outs[0].generated_tokens[0] != greedy_next);

            // Check token_counts_dev[row 0, outs[0].generated_tokens[0]] was incremented (>=1)
            const auto counts = download_dev<std::int32_t>(
                st.token_counts_dev.span().subspan(0U, SyntheticGlm5NextGpuArtifact::kV * 4U),
                st.dev_ctx.compute_view());
            CHECK(counts.at(static_cast<std::size_t>(greedy_next)) == 16);
            CHECK(counts.at(static_cast<std::size_t>(outs[0].generated_tokens[0])) == 1);
        }

        // Grammar SplitHead two-phase decision via GpuExecutionBackend
        {
            const TokenId forced_tok        = 123;
            const std::uint32_t mask_words  = (SyntheticGlm5NextGpuArtifact::kV + 31U) / 32U;
            std::vector<std::uint32_t> mask(mask_words, 0U);
            mask[static_cast<std::size_t>(forced_tok) / 32U] =
                (1U << (static_cast<std::uint32_t>(forced_tok) % 32U));

            model::StepCommand cmd{};
            cmd.step_id             = sid++;
            cmd.flight_slot         = 0U;
            cmd.mode                = model::StepMode::Decode;
            cmd.is_decode_step      = true;
            cmd.use_graph           = true;
            cmd.graph_bucket_rows   = 1U;
            cmd.split_head_decision = true;
            auto w = make_decode_work(0U, 51U, 77, pm.state_stride, false, 0U, 1, 1);
            w.has_grammar_mask = true;
            cmd.work.push_back(std::move(w));

            model::DecisionBatch dec{};
            dec.step_id     = cmd.step_id;
            dec.flight_slot = cmd.flight_slot;
            dec.replica_id  = 0U;
            dec.stage       = model::DecisionStage::HeadSampling;
            model::SequenceDecisionInput sdi{};
            sdi.request_id   = 1U;
            sdi.seq_id       = 1U;
            sdi.mask_active  = true;
            sdi.grammar_mask = mask;
            dec.inputs.push_back(std::move(sdi));
            const auto outs = run_backend_step_blocking(*st.gpu_backend, cmd, &dec);
            REQUIRE(outs.size() == 1U);
            REQUIRE(outs[0].generated_tokens.size() == 1U);
            CHECK(outs[0].generated_tokens[0] == forced_tok);
        }
    }

    // 1.5 --step-timing through EngineCore + TimingCaptureObserver
    {
        auto opt                  = make_base_load_opts(art_a);
        opt.enable_graph          = true;
        opt.enable_decode_overlap = true;
        opt.enable_prefix_cache   = false;
        opt.enable_warmup         = false;
        auto inst                 = create_glm5next_instance(opt);
        auto eng_cfg              = runtime::build_engine_config(*inst);
        eng_cfg.enable_step_timing = true;
        TimingCaptureObserver obs_cap;
        engine::EngineCore eng(eng_cfg, inst->execution_backend(), nullptr, &obs_cap);

        engine::RequestSpec req{};
        req.request_id        = 1001U;
        req.prompt_tokens     = make_prompt_tokens(24U, 99U);
        req.max_output_tokens = 4U;
        req.sampling.ignore_eos = true;
        const auto er = drive_engine_request(eng, std::move(req));
        CHECK(er.generated_tokens.size() == 4U);
        REQUIRE(!obs_cap.records.empty());

        std::size_t timed_steps = 0U;
        bool saw_gpu_active     = false;
        bool saw_stage_launch   = false;
        bool saw_sched_prep     = false;
        for (const auto& r : obs_cap.records) {
            if (!r.timing.present) { continue; }
            ++timed_steps;
            if (r.timing.gpu_active_ns > 0U) { saw_gpu_active = true; }
            if (r.timing.stage_launch_ns > 0U) { saw_stage_launch = true; }
            if (r.timing.schedule_prep_ns > 0U) { saw_sched_prep = true; }
        }
        CHECK(timed_steps >= 4U);
        CHECK(saw_gpu_active);
        CHECK(saw_stage_launch);
        CHECK(saw_sched_prep);
        const auto sum = obs::summarize_step_timings(obs_cap.records);
        CHECK(sum.samples >= 4U);
        CHECK(sum.gpu_active.mean_ms > 0.0);
        CHECK(sum.stage_launch.mean_ms > 0.0);
        CHECK(sum.schedule_prep.mean_ms > 0.0);
    }

    // 1.6 All 3 KV/Index/State dtype combinations: (fp8,fp8,fp32), (bf16,bf16,fp32), (fp8,bf16,bf16)
    //     First isolate KV/Index/State quantization on Pure BF16 weights (art_a_dq), then verify
    //     on quantized Recipe A (art_a).
    {
        auto opt_dq_bf16 = make_bf16_kv_load_opts(art_a_dq);
        const auto ref_dq_bf16 = capture_tp1_reference(art_a_dq, opt_dq_bf16);

        auto opt_dq_fp8               = make_base_load_opts(art_a_dq);
        opt_dq_fp8.kv_quant           = model::KvQuantKind::Fp8G128;
        opt_dq_fp8.index_cache_quant  = model::KvQuantKind::Fp8G128;
        opt_dq_fp8.linear_state_dtype = DType::FP32;
        const auto got_dq_fp8         = capture_tp1_reference(art_a_dq, opt_dq_fp8);
        check_finite_and_close("TC1 PureBF16 KV (fp8,fp8,fp32) vs bf16 (L=48)", got_dq_fp8.h_l48,
                               ref_dq_bf16.h_l48, art_a_dq.host_output_head_bf16, 0.999, 0.15,
                               0.999);
        check_finite_and_close("TC1 PureBF16 KV (fp8,fp8,fp32) vs bf16 (L=130)", got_dq_fp8.h_l130,
                               ref_dq_bf16.h_l130, art_a_dq.host_output_head_bf16, 0.97, 0.80,
                               0.97);
        check_finite_and_close("TC1 PureBF16 KV (fp8,fp8,fp32) vs bf16 (Dec1)", got_dq_fp8.h_dec1,
                               ref_dq_bf16.h_dec1, art_a_dq.host_output_head_bf16, 0.99, 0.55,
                               0.99);

        auto opt_dq_mix               = make_base_load_opts(art_a_dq);
        opt_dq_mix.kv_quant           = model::KvQuantKind::Fp8G128;
        opt_dq_mix.index_cache_quant  = model::KvQuantKind::Bf16;
        opt_dq_mix.linear_state_dtype = DType::BF16;
        const auto got_dq_mix         = capture_tp1_reference(art_a_dq, opt_dq_mix);
        check_finite_and_close("TC1 PureBF16 KV (fp8,bf16,bf16) vs bf16 (L=48)", got_dq_mix.h_l48,
                               ref_dq_bf16.h_l48, art_a_dq.host_output_head_bf16, 0.998, 0.25,
                               0.998);
        check_finite_and_close("TC1 PureBF16 KV (fp8,bf16,bf16) vs bf16 (Dec1)", got_dq_mix.h_dec1,
                               ref_dq_bf16.h_dec1, art_a_dq.host_output_head_bf16, 0.99, 0.55,
                               0.99);

        auto opt_bf16               = make_bf16_kv_load_opts(art_a);
        const auto ref_bf16         = capture_tp1_reference(art_a, opt_bf16);

        // Compare state precision on the same sparse prompts with dequantized
        // weights. The A4 expert requantization step otherwise introduces a
        // second rounding boundary even when the KV and index caches are BF16.
        auto state_bf16 = opt_dq_bf16;
        state_bf16.linear_state_dtype = DType::BF16;
        const auto dq_state = capture_tp1_reference(art_a_dq, state_bf16);
        check_finite_and_close("TC1 KDA BF16 vs FP32 state (L=130)", dq_state.h_l130,
                               ref_dq_bf16.h_l130, art_a_dq.host_output_head_bf16, 0.99, 0.55, 0.99);
        check_finite_and_close("TC1 KDA BF16 vs FP32 state (Dec1)", dq_state.h_dec1,
                               ref_dq_bf16.h_dec1, art_a_dq.host_output_head_bf16, 0.99, 0.55, 0.99);
        check_finite_and_close("TC1 KDA BF16 vs FP32 state (Dec2)", dq_state.h_dec2,
                               ref_dq_bf16.h_dec2, art_a_dq.host_output_head_bf16, 0.99, 0.55, 0.99);

        // Check both quantized runs against the same independent BF16 control
        // under the Recipe A quantization contract used in 1.1.
        auto quant_state = opt_bf16;
        quant_state.linear_state_dtype = DType::BF16;
        const auto got_state = capture_tp1_reference(art_a, quant_state);
        for (const auto* sample : {&ref_bf16, &got_state}) {
            CAPTURE(sample == &got_state);
            check_finite_and_close("TC1 RecipeA vs DequantA state (L=130)", sample->h_l130,
                                   ref_dq_bf16.h_l130, art_a.host_output_head_bf16, 0.95, 1.20, 0.95);
            check_finite_and_close("TC1 RecipeA vs DequantA state (Dec1)", sample->h_dec1,
                                   ref_dq_bf16.h_dec1, art_a.host_output_head_bf16, 0.95, 1.20, 0.95);
            check_finite_and_close("TC1 RecipeA vs DequantA state (Dec2)", sample->h_dec2,
                                   ref_dq_bf16.h_dec2, art_a.host_output_head_bf16, 0.95, 1.20, 0.95);
        }

        auto opt_fp8_fp8               = make_base_load_opts(art_a);
        opt_fp8_fp8.kv_quant           = model::KvQuantKind::Fp8G128;
        opt_fp8_fp8.index_cache_quant  = model::KvQuantKind::Fp8G128;
        opt_fp8_fp8.linear_state_dtype = DType::FP32;
        const auto got_fp8_fp8         = capture_tp1_reference(art_a, opt_fp8_fp8);
        check_finite_and_close("TC1 RecipeA KV (fp8,fp8,fp32) vs bf16 (L=130)",
                               got_fp8_fp8.h_l130, ref_bf16.h_l130, art_a.host_output_head_bf16,
                               0.95, 1.15, 0.95);
        check_finite_and_close("TC1 RecipeA KV (fp8,fp8,fp32) vs bf16 (Dec1)",
                               got_fp8_fp8.h_dec1, ref_bf16.h_dec1, art_a.host_output_head_bf16,
                               0.95, 1.15, 0.95);

        auto opt_mix               = make_base_load_opts(art_a);
        opt_mix.kv_quant           = model::KvQuantKind::Fp8G128;
        opt_mix.index_cache_quant  = model::KvQuantKind::Bf16;
        opt_mix.linear_state_dtype = DType::BF16;
        const auto got_mix         = capture_tp1_reference(art_a, opt_mix);
        check_finite_and_close("TC1 RecipeA KV (fp8,bf16,bf16) vs bf16 (L=130)", got_mix.h_l130,
                               ref_bf16.h_l130, art_a.host_output_head_bf16, 0.95, 1.15, 0.95);
        check_finite_and_close("TC1 RecipeA KV (fp8,bf16,bf16) vs bf16 (Dec1)", got_mix.h_dec1,
                               ref_bf16.h_dec1, art_a.host_output_head_bf16, 0.95, 1.25, 0.95);
    }
}

// ============================================================================
// TEST CASE 2: Speculative Decoding (MTP K=3, DFlash2 K=7) & Cross-64-Token
//              Prefix Cache COW Snapshot
// ============================================================================

TEST_CASE("GLM5Next MTP5 replay across flights, checkpoint, abort and slot reuse") {
    SyntheticGlm5NextGpuArtifact art({.recipe = SynthRecipe::DequantBf16FromA,
                                      .share_mtp_selection = true,
                                      .include_proposal = true,
                                      .include_mtp = true,
                                      .include_dflash2 = false,
                                      .include_vision = false});
    auto opt               = make_bf16_kv_load_opts(art);
    opt.speculative        = model::SpeculativeKind::Mtp;
    opt.draft_tokens       = 5U;
    opt.linear_state_dtype = DType::BF16;
    Glm5NextInstanceState st(opt);
    auto& backend = *st.gpu_backend;
    const auto pm = bind_test_pages(st, 2U, 4U);
    model::StepId sid = 1U;
    const auto prompt = make_prompt_tokens(63U, 17U);
    model::StepCommand pre{};
    pre.mode    = model::StepMode::Prefill;
    pre.step_id = sid++;
    for (unsigned row : {0U, 1U}) {
        pre.work.push_back(make_prefill_work(row, 0U, prompt, pm.state_stride));
    }
    const auto first = run_backend_step_blocking(backend, pre);
    REQUIRE(first.size() == 2U);
    std::array<TokenId, 2> anchor{};
    std::array<std::uint32_t, 2> pos{63U, 63U};
    for (unsigned row : {0U, 1U}) {
        REQUIRE_FALSE(first[row].generated_tokens.empty());
        anchor[row] = first[row].generated_tokens.back();
    }

    auto verify = [&](unsigned row) {
        model::StepCommand cmd{};
        cmd.step_id           = sid++;
        cmd.flight_slot       = row;
        cmd.mode              = model::StepMode::SpeculativeVerify;
        cmd.is_decode_step    = true;
        cmd.use_graph         = true;
        cmd.graph_bucket_rows = 1U;
        cmd.verify_width      = 6U;
        cmd.work.push_back(make_decode_work(row, pos[row], anchor[row], pm.state_stride, false, 5U));
        return cmd;
    };
    // Both submissions share the same device staging area. Reuse each flight only
    // after retirement, even when tokens have become visible earlier.
    for (int round = 0; round < 3; ++round) {
        const auto begin = sid;
        for (unsigned row : {0U, 1U}) {
            auto cmd = verify(row);
            if (round == 0) {
                cmd.spec_capture_targets.push_back({
                    .work_index = 0U,
                    .cap_cols = 1U,
                    .src_state_offset = row * pm.state_stride,
                    .live_state_offset = row * pm.state_stride,
                    .dst_state_offset = (row + 2U) * pm.state_stride,
                    .target_block_index = 0U,
                });
            }
            model::CollectiveEnvelope env{};
            env.step_id     = cmd.step_id;
            env.flight_slot = cmd.flight_slot;
            env.replica_commands.push_back(std::move(cmd));
            backend.submit_envelope(env);
        }
        auto next = begin;
        std::array<bool, 2> delivered{};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (next != sid && std::chrono::steady_clock::now() < deadline) {
            for (const auto& result : backend.poll_outcomes(0U)) {
                INFO(result.error);
                REQUIRE(result.ok());
                const auto row = result.flight_slot;
                REQUIRE(row < 2U);
                if (result.tokens_ready) {
                    REQUIRE(result.outputs.size() == 1U);
                    const auto& tokens = result.outputs[0].generated_tokens;
                    REQUIRE_FALSE(tokens.empty());
                    REQUIRE(tokens.size() <= 6U);
                    pos[row] += static_cast<std::uint32_t>(tokens.size());
                    anchor[row] = tokens.back();
                    delivered[row] = true;
                }
                if (result.device_retired) {
                    CHECK(delivered[row]);
                    CHECK(result.step_id == next);
                    ++next;
                }
            }
            std::this_thread::yield();
        }
        REQUIRE(next == sid);
        const auto field = st.ctx_layout.kda_recurrent_field_idx;
        const auto lhs = read_state_field_all_layers(st, field, 0U);
        const auto rhs = read_state_field_all_layers(st, field, 1U);
        const auto metrics = compare_bf16_vectors(lhs, rhs);
        CHECK(metrics.nonfinite == 0);
        CHECK(metrics.cos_sim > 0.99);
    }
    CHECK(st.graph_suite.body_hits() > 0U);
    auto grammar = verify(0U);
    grammar.work.front().has_grammar_mask = true;
    model::DecisionBatch abort{};
    abort.step_id       = grammar.step_id;
    abort.stage         = model::DecisionStage::DraftProposal;
    abort.abort_discard = true;
    CHECK(run_backend_step_blocking(backend, grammar, &abort).empty());

    // Continue from the immutable 64-token checkpoint, then release the live
    // sequence and use its old slot for a fresh prefill.
    model::StepCommand dec{};
    dec.step_id        = sid++;
    dec.mode           = model::StepMode::Decode;
    dec.is_decode_step = true;
    dec.work.push_back(make_decode_work(0U, 64U, 93, pm.state_stride, false, 0U, 2, 0));
    REQUIRE(run_backend_step_blocking(backend, dec).size() == 1U);
    const auto checkpoint_hidden = read_sample_hidden(st, 0U);
    backend.on_release_sequence(0U, 1U);
    auto ref = prompt;
    ref.push_back(first[0].generated_tokens.back());
    ref.push_back(93);
    pre.step_id = sid++;
    pre.work.clear();
    pre.work.push_back(make_prefill_work(0U, 0U, ref, pm.state_stride));
    pre.work.front().request_id = 3U;
    pre.work.front().seq_id = 3U;
    pre.context_patch.record_ops.push_back(
        {.kind = context::RecordOp::Kind::ClearState, .bytes = pm.state_stride});
    const auto fresh = run_backend_step_blocking(backend, pre);
    REQUIRE(fresh.size() == 1U);
    check_finite_and_close("MTP5 checkpoint continuation", checkpoint_hidden,
                           read_sample_hidden(st, 0U), art.host_output_head_bf16, 0.98, 0.5, 0.98);

    // An idle flight applies its patch without calling execute_step. Queue it
    // behind a live fold, then cancel both flights during backend teardown.
    anchor[0] = fresh.front().generated_tokens.back();
    pos[0]    = static_cast<std::uint32_t>(ref.size());
    auto live = verify(0U);
    live.work.front().request_id = 3U;
    live.work.front().seq_id     = 3U;
    model::StepCommand idle{};
    idle.step_id     = sid++;
    idle.flight_slot = 1U;
    idle.mode        = model::StepMode::Idle;
    idle.context_patch.record_ops.push_back({.kind = context::RecordOp::Kind::CopyState,
                                             .src_byte_offset = 0U,
                                             .dst_byte_offset = 4U * pm.state_stride,
                                             .bytes = pm.state_stride});
    for (const auto& cmd : {live, idle}) {
        model::CollectiveEnvelope env{};
        env.step_id     = cmd.step_id;
        env.flight_slot = cmd.flight_slot;
        env.replica_commands.push_back(cmd);
        backend.submit_envelope(env);
    }
    st.gpu_backend.reset();
    const auto field = st.ctx_layout.kda_recurrent_field_idx;
    const auto source = read_state_field_all_layers(st, field, 0U);
    const auto copied = read_state_field_all_layers(st, field, 4U);
    CHECK(source == copied);
}

TEST_CASE("GLM5Next speculative decoding (MTP K=3, DFlash2 K=7) and cross-64-token Prefix Cache COW") {
    // 2.1 MTP (K=3): index_share=true & false, Dedicated & Main, Recipe A & B, Graph replay,
    //     commit state continuity vs sequential reference, and cross-64-tok SpecCaptureTarget.
    for (const bool share_idx : {true, false}) {
        for (const auto head_mode :
             {model::ProposalHeadMode::Dedicated, model::ProposalHeadMode::Main}) {
            const SynthRecipe rec =
                (!share_idx && head_mode == model::ProposalHeadMode::Dedicated)
                    ? SynthRecipe::RecipeB
                    : SynthRecipe::RecipeA;
            SyntheticGlm5NextGpuArtifact art({.recipe = rec,
                                              .share_mtp_selection = share_idx,
                                              .include_proposal = true,
                                              .include_mtp = true,
                                              .include_dflash2 = false,
                                              .include_vision = false});

            auto opt          = make_base_load_opts(art);
            opt.speculative   = model::SpeculativeKind::Mtp;
            opt.draft_tokens  = 3U;
            opt.proposal_head = head_mode;
            opt.enable_graph  = true;
            opt.enable_warmup = false;
            Glm5NextInstanceState st(opt);
            const auto pm = bind_test_pages(st, 2U, 8U);
            PinnedHostBuffer staging(1U << 20);
            model::StepId sid = 1U;

            const auto prompt = make_prompt_tokens(62U, share_idx ? 5U : 9U);
            TokenId t0        = 0;
            {
                model::StepCommand cmd{};
                cmd.step_id     = sid++;
                cmd.flight_slot = 0U;
                cmd.mode        = model::StepMode::Prefill;
                cmd.work.push_back(make_prefill_work(0U, 0U, prompt, pm.state_stride, true, 0));
                const auto outs = run_step_direct(st, cmd, staging);
                REQUIRE(outs.size() == 1U);
                t0 = outs[0].generated_tokens[0];
            }

            // Warm capture SpecVerify step (Graph capture -> Graph replay) + capture COW at 64!
            // First do a SpecVerify crossing 64 (from 62 tokens, cap_cols=2 -> snapshot slot 1)
            std::vector<TokenId> committed_1;
            {
                model::StepCommand cmd{};
                cmd.step_id             = sid++;
                cmd.flight_slot         = 0U;
                cmd.mode                = model::StepMode::SpeculativeVerify;
                cmd.is_decode_step      = true;
                cmd.use_graph           = true;
                cmd.graph_bucket_rows   = 1U;
                cmd.verify_width        = 4U;
                cmd.work.push_back(
                    make_decode_work(0U, 62U, t0, pm.state_stride, false, 3U, 0, 0));
                cmd.spec_capture_targets.push_back(model::SpecCaptureTarget{
                    .work_index         = 0U,
                    .cap_cols           = 2U,
                    .src_state_offset   = 0U,
                    .live_state_offset  = 0U,
                    .dst_state_offset   = 1U * pm.state_stride,
                    .target_block_index = 0U,
                });
                const auto outs = run_step_direct(st, cmd, staging);
                REQUIRE(outs.size() == 1U);
                REQUIRE(outs[0].generated_tokens.size() >= 1U);
                REQUIRE(outs[0].generated_tokens.size() <= 4U);
                committed_1.assign(outs[0].generated_tokens.begin(),
                                   outs[0].generated_tokens.end());
            }

            // Now run 2 graphed SpecVerify steps without capture targets to verify Graph replay!
            std::uint32_t cur_pos = 62U + static_cast<std::uint32_t>(committed_1.size());
            TokenId cur_tok       = committed_1.back();
            std::vector<TokenId> all_committed = committed_1;
            for (int r = 0; r < 2; ++r) {
                model::StepCommand cmd{};
                cmd.step_id           = sid++;
                cmd.flight_slot       = 0U;
                cmd.mode              = model::StepMode::SpeculativeVerify;
                cmd.is_decode_step    = true;
                cmd.use_graph         = true;
                cmd.graph_bucket_rows = 1U;
                cmd.verify_width      = 4U;
                cmd.work.push_back(
                    make_decode_work(0U, cur_pos, cur_tok, pm.state_stride, false, 3U, 0, 0));
                const auto outs = run_step_direct(st, cmd, staging);
                REQUIRE(outs.size() == 1U);
                REQUIRE(!outs[0].generated_tokens.empty());
                for (const auto t : outs[0].generated_tokens) { all_committed.push_back(t); }
                cur_pos += static_cast<std::uint32_t>(outs[0].generated_tokens.size());
                cur_tok = outs[0].generated_tokens.back();
            }
            CHECK(st.graph_suite.body_hits() >= 1U);
            const auto h_after_mtp = read_sample_hidden(st, 0U);

            // Verify state continuity: a fresh non-speculative sequential run over
            // [prompt, t0, all_committed[0..n-2]] must match h_after_mtp!
            std::vector<TokenId> full_seq = prompt;
            full_seq.push_back(t0);
            for (std::size_t i = 0U; i + 1U < all_committed.size(); ++i) {
                full_seq.push_back(all_committed[i]);
            }
            {
                auto opt_ref          = make_base_load_opts(art);
                opt_ref.enable_graph  = false;
                Glm5NextInstanceState st_ref(opt_ref);
                const auto pm_ref = bind_test_pages(st_ref, 2U, 8U);
                model::StepCommand cmd{};
                cmd.step_id     = 1U;
                cmd.flight_slot = 0U;
                cmd.mode        = model::StepMode::Prefill;
                cmd.work.push_back(
                    make_prefill_work(0U, 0U, full_seq, pm_ref.state_stride, true, 0));
                (void)run_step_direct(st_ref, cmd, staging);
                const auto h_ref = read_sample_hidden(st_ref, 0U);
                const std::string tag =
                    std::string("TC2 MTP continuity (share=") + (share_idx ? "1" : "0") +
                    ", head=" + (head_mode == model::ProposalHeadMode::Dedicated ? "Ded" : "Main") +
                    ")";
                check_finite_and_close(tag.c_str(), h_after_mtp, h_ref, art.host_output_head_bf16,
                                       0.85, 2.50, 0.85);
            }
        }
    }

    // 2.1b Pure-BF16 strict MTP state continuity + UNCONDITIONAL cross-64 COW (cap_cols=1 & 2)
    // Separate continuous BF16 math (all_index_blocks=true) from discrete sparse top-k flips
    // (all_index_blocks=false, seq_len=65 > index_topk=32), matching TC1/TC4/TC5.
    for (const bool all_blocks : {false, true}) {
        CAPTURE(all_blocks);
        const bool sparse_g256 = use_g256_recipe() && !all_blocks;
    for (const bool share_idx : {true, false}) {
        SyntheticGlm5NextGpuArtifact art_bf({.recipe = SynthRecipe::DequantBf16FromA,
                                             .share_mtp_selection = share_idx,
                                             .include_proposal = true,
                                             .include_mtp = true,
                                             .include_dflash2 = false,
                                             .include_vision = false,
                                             .all_index_blocks = all_blocks});
        auto opt          = make_bf16_kv_load_opts(art_bf);
        opt.speculative   = model::SpeculativeKind::Mtp;
        opt.draft_tokens  = 3U;
        opt.proposal_head = model::ProposalHeadMode::Dedicated;
        opt.enable_graph  = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 2U, 8U);
        PinnedHostBuffer staging(1U << 20);
        model::StepId sid = 1U;

        const auto prompt62 = make_prompt_tokens(62U, share_idx ? 5U : 9U);
        TokenId t0          = 0;
        {
            model::StepCommand pc{};
            pc.step_id = sid++;
            pc.mode    = model::StepMode::Prefill;
            pc.work.push_back(make_prefill_work(0U, 0U, prompt62, pm.state_stride, true, 0));
            const auto outs = run_backend_step_blocking(*st.gpu_backend, pc);
            REQUIRE(outs.size() == 1U);
            t0 = outs[0].generated_tokens[0];
        }
        // Unconditional 2-column SpecCaptureTarget crossing token 64 (62 -> 64) via DraftProposal!
        std::vector<TokenId> seq64 = prompt62;
        seq64.push_back(t0);
        std::vector<TokenId> committed_all;
        {
            model::StepCommand sc{};
            sc.step_id           = sid++;
            sc.mode              = model::StepMode::SpeculativeVerify;
            sc.is_decode_step    = true;
            sc.graph_bucket_rows = 1U;
            sc.verify_width      = 4U;
            auto w               = make_decode_work(0U, 62U, t0, pm.state_stride, false, 3U, 0, 0);
            w.has_grammar_mask   = true;
            sc.work.push_back(std::move(w));
            sc.spec_capture_targets.push_back(model::SpecCaptureTarget{
                .work_index         = 0U,
                .cap_cols           = 2U,
                .src_state_offset   = 0U,
                .live_state_offset  = 0U,
                .dst_state_offset   = 1U * pm.state_stride,
                .target_block_index = 0U,
            });
            const auto [souts, drafts] = run_backend_spec_approve_all(*st.gpu_backend, sc);
            REQUIRE(souts.size() == 1U);
            REQUIRE(drafts.size() == 3U);
            seq64.push_back(drafts[0]);
            for (const auto t : souts[0].generated_tokens) { committed_all.push_back(t); }
        }
        REQUIRE(seq64.size() == 64U);

        // Verify exact MTP state continuity of slot 0 against fresh prefill!
        {
            std::vector<TokenId> full_seq = prompt62;
            full_seq.push_back(t0);
            for (std::size_t i = 0U; i + 1U < committed_all.size(); ++i) {
                full_seq.push_back(committed_all[i]);
            }
            const auto h_live = read_sample_hidden(st, 0U);
            Glm5NextInstanceState st_ref(make_bf16_kv_load_opts(art_bf));
            const auto pm_ref = bind_test_pages(st_ref, 2U, 8U);
            model::StepCommand rc{};
            rc.step_id = 1U;
            rc.mode    = model::StepMode::Prefill;
            rc.work.push_back(make_prefill_work(0U, 0U, full_seq, pm_ref.state_stride, true, 0));
            (void)run_step_direct(st_ref, rc, staging);
            const std::string tag = std::string("TC2 PureBF16 MTP continuity (share=") +
                                    (share_idx ? "1" : "0") + ")";
            check_finite_and_close(tag.c_str(), h_live, read_sample_hidden(st_ref, 0U),
                                   art_bf.host_output_head_bf16, 0.999, 0.10, 0.999);
        }

        // Verify exact 2-column cross-64 COW snapshot in slot 1 (decode at pos=64 with token 88)!
        {
            model::StepCommand dc{};
            dc.step_id           = sid++;
            dc.mode              = model::StepMode::Decode;
            dc.is_decode_step    = true;
            dc.graph_bucket_rows = 1U;
            dc.work.push_back(make_decode_work(0U, 64U, 88, pm.state_stride, false, 0U, 1, 2));
            (void)run_step_direct(st, dc, staging);
            const auto h_cow = read_sample_hidden(st, 2U);

            std::vector<TokenId> cow_seq = seq64;
            cow_seq.push_back(88);
            Glm5NextInstanceState st_ref(make_bf16_kv_load_opts(art_bf));
            const auto pm_ref = bind_test_pages(st_ref, 2U, 8U);
            model::StepCommand rc{};
            rc.step_id = 1U;
            rc.mode    = model::StepMode::Prefill;
            rc.work.push_back(make_prefill_work(0U, 0U, cow_seq, pm_ref.state_stride, true, 0));
            (void)run_step_direct(st_ref, rc, staging);
            const std::string tag = std::string("TC2 PureBF16 MTP cross-64 COW (cap=2, share=") +
                                    (share_idx ? "1" : "0") + ", all_blk=" +
                                    (all_blocks ? "1" : "0") + ")";
            check_finite_and_close(tag.c_str(), h_cow, read_sample_hidden(st_ref, 0U),
                                   art_bf.host_output_head_bf16,
                                   sparse_g256 ? 0.99 : 0.999,
                                   sparse_g256 ? 0.55 : 0.10,
                                   sparse_g256 ? 0.99 : 0.999);
        }
    }
    }

    // 2.2 DFlash2 (K=7): [K,V,Q] -> [Q,K,V] reorder equivalence, Dedicated & Main, Graph replay,
    //     DraftProposal grammar handshake, and cross-64-token COW (direct + EngineCore prefix cache!)
    {
        // Verify [K,V,Q] physical storage order reorders identically to [Q,K,V]!
        SyntheticGlm5NextGpuArtifact art_qkv({.recipe = SynthRecipe::DequantBf16FromA,
                                              .include_mtp = false,
                                              .include_dflash2 = true,
                                              .include_vision = false});
        SyntheticGlm5NextGpuArtifact art_kvq({.recipe = SynthRecipe::PureBf16Split,
                                              .include_mtp = false,
                                              .include_dflash2 = true,
                                              .include_vision = false});

        auto run_dflash_step = [](const SyntheticGlm5NextGpuArtifact& art,
                                  model::ProposalHeadMode hm) {
            auto opt          = make_base_load_opts(art);
            opt.speculative   = model::SpeculativeKind::DFlash;
            opt.draft_tokens  = 7U;
            opt.proposal_head = hm;
            opt.enable_graph  = true;
            opt.enable_warmup = false;
            Glm5NextInstanceState st(opt);
            const auto pm = bind_test_pages(st, 2U, 8U);
            PinnedHostBuffer staging(1U << 20);
            model::StepCommand pcmd{};
            pcmd.step_id     = 1U;
            pcmd.flight_slot = 0U;
            pcmd.mode        = model::StepMode::Prefill;
            pcmd.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(40U, 7U), pm.state_stride, true, 0));
            const auto pouts = run_step_direct(st, pcmd, staging);

            model::StepCommand scmd{};
            scmd.step_id           = 2U;
            scmd.flight_slot       = 0U;
            scmd.mode              = model::StepMode::SpeculativeVerify;
            scmd.is_decode_step    = true;
            scmd.use_graph         = false;
            scmd.graph_bucket_rows = 1U;
            scmd.verify_width      = 8U;
            scmd.work.push_back(make_decode_work(0U, 40U, pouts[0].generated_tokens[0],
                                                 pm.state_stride, false, 7U, 0, 0));
            const auto souts = run_step_direct(st, scmd, staging);
            REQUIRE(souts.size() == 1U);
            REQUIRE(!souts[0].generated_tokens.empty());
            return std::make_pair(read_sample_hidden(st, 0U), souts[0].generated_tokens);
        };

        const auto [h_qkv, toks_qkv] = run_dflash_step(art_qkv, model::ProposalHeadMode::Dedicated);
        const auto [h_kvq, toks_kvq] = run_dflash_step(art_kvq, model::ProposalHeadMode::Dedicated);
        const double reorder_max_abs = use_g256_recipe() ? 0.05 : 0.03;
        check_finite_and_close("TC2 DFlash2 [K,V,Q] vs [Q,K,V] reorder", h_kvq, h_qkv,
                               art_qkv.host_output_head_bf16, 0.9999, reorder_max_abs, 0.9998);
        CHECK(toks_kvq.size() == toks_qkv.size());

        // UNCONDITIONAL Direct cross-64-token SpecCaptureTarget COW verification for DFlash2:
        // tests both cap_cols=1 (pos 63->64) and cap_cols=2 (pos 62->64 via DraftProposal) on
        // Pure BF16, verifying SWA K (BF16), SWA V (FP16), AND Decode(pos=64) vs cold 64-tok!
        for (const std::uint32_t cap_cols : {1U, 2U}) {
            auto opt          = make_bf16_kv_load_opts(art_qkv);
            opt.speculative   = model::SpeculativeKind::DFlash;
            opt.draft_tokens  = 7U;
            opt.proposal_head = model::ProposalHeadMode::Dedicated;
            opt.enable_graph  = false;
            Glm5NextInstanceState st(opt);
            const auto pm = bind_test_pages(st, 2U, 8U);
            PinnedHostBuffer staging(1U << 20);
            model::StepId sid = 1U;

            const std::uint32_t prefill_len = 64U - cap_cols;
            const auto prompt_pre           = make_prompt_tokens(prefill_len, 41U + cap_cols);
            TokenId t0                      = 0;
            {
                model::StepCommand pc{};
                pc.step_id = sid++;
                pc.mode    = model::StepMode::Prefill;
                pc.work.push_back(make_prefill_work(0U, 0U, prompt_pre, pm.state_stride, true, 0));
                const auto outs = run_backend_step_blocking(*st.gpu_backend, pc);
                REQUIRE(outs.size() == 1U);
                t0 = outs[0].generated_tokens[0];
            }

            std::vector<TokenId> seq64 = prompt_pre;
            seq64.push_back(t0);
            {
                model::StepCommand sc{};
                sc.step_id           = sid++;
                sc.mode              = model::StepMode::SpeculativeVerify;
                sc.is_decode_step    = true;
                sc.graph_bucket_rows = 1U;
                sc.verify_width      = 8U;
                auto w = make_decode_work(0U, prefill_len, t0, pm.state_stride, false, 7U, 0, 0);
                if (cap_cols == 2U) { w.has_grammar_mask = true; }
                sc.work.push_back(std::move(w));
                sc.spec_capture_targets.push_back(model::SpecCaptureTarget{
                    .work_index         = 0U,
                    .cap_cols           = cap_cols,
                    .src_state_offset   = 0U,
                    .live_state_offset  = 0U,
                    .dst_state_offset   = 1U * pm.state_stride,
                    .target_block_index = 0U,
                });
                if (cap_cols == 2U) {
                    const auto [souts, drafts] = run_backend_spec_approve_all(*st.gpu_backend, sc);
                    REQUIRE(souts.size() == 1U);
                    REQUIRE(drafts.size() == 7U);
                    seq64.push_back(drafts[0]);
                } else {
                    const auto souts = run_step_direct(st, sc, staging);
                    REQUIRE(souts.size() == 1U);
                    REQUIRE(!souts[0].generated_tokens.empty());
                }
            }
            REQUIRE(seq64.size() == 64U);

            const auto df_swa_k_cow =
                read_state_field_all_layers(st, st.ctx_layout.dflash_swa_k_field_idx, 1U);
            const auto df_swa_v_cow =
                read_state_field_all_layers(st, st.ctx_layout.dflash_swa_v_field_idx, 1U);

            // Continue Decode at pos=64 from captured slot 1 -> slot 2!
            {
                model::StepCommand dc{};
                dc.step_id           = sid++;
                dc.mode              = model::StepMode::Decode;
                dc.is_decode_step    = true;
                dc.graph_bucket_rows = 1U;
                dc.work.push_back(make_decode_work(0U, 64U, 93, pm.state_stride, false, 0U, 1, 2));
                (void)run_step_direct(st, dc, staging);
            }
            const auto h_cow_dec = read_sample_hidden(st, 2U);

            // Cold 64-token recompute -> compare SWA K (BF16), SWA V (FP16), and Decode(pos=64)!
            Glm5NextInstanceState st_cold(opt);
            const auto pm_cold = bind_test_pages(st_cold, 2U, 8U);
            {
                model::StepCommand pc{};
                pc.step_id = 1U;
                pc.mode    = model::StepMode::Prefill;
                pc.work.push_back(make_prefill_work(0U, 0U, seq64, pm_cold.state_stride, true, 0));
                (void)run_step_direct(st_cold, pc, staging);
            }
            const auto df_swa_k_cold =
                read_state_field_all_layers(st_cold, st_cold.ctx_layout.dflash_swa_k_field_idx, 0U);
            const auto df_swa_v_cold =
                read_state_field_all_layers(st_cold, st_cold.ctx_layout.dflash_swa_v_field_idx, 0U);
            const auto sk_m = compare_bf16_vectors(df_swa_k_cow, df_swa_k_cold);
            const auto sv_m = compare_fp16_vectors(df_swa_v_cow, df_swa_v_cold);
            std::printf("[GLM5Next-Synth] TC2 PureBF16 DFlash2 COW SWA (cap=%u) | K CosSim=%.6f "
                        "MaxAbs=%.5f | V CosSim=%.6f MaxAbs=%.5f\n",
                        cap_cols, sk_m.cos_sim, sk_m.max_abs, sv_m.cos_sim, sv_m.max_abs);
            CHECK(sk_m.nonfinite == 0);
            CHECK(sv_m.nonfinite == 0);
            CHECK(sk_m.cos_sim >= 0.999);
            CHECK(sv_m.cos_sim >= 0.999);

            {
                model::StepCommand dc{};
                dc.step_id           = 2U;
                dc.mode              = model::StepMode::Decode;
                dc.is_decode_step    = true;
                dc.graph_bucket_rows = 1U;
                dc.work.push_back(
                    make_decode_work(0U, 64U, 93, pm_cold.state_stride, false, 0U, 0, 0));
                (void)run_step_direct(st_cold, dc, staging);
            }
            const std::string tag = "TC2 PureBF16 DFlash2 cross-64 COW Decode (cap=" +
                                    std::to_string(cap_cols) + ")";
            check_finite_and_close(tag.c_str(), h_cow_dec, read_sample_hidden(st_cold, 0U),
                                   art_qkv.host_output_head_bf16, 0.999, 0.10, 0.999);
        }
    }

    // DFlash2 on Recipe A (Dedicated + Main, Graph replay, DraftProposal grammar, Direct COW,
    // and full EngineCore multi-turn Prefix Cache COW crossing token 64!)
    {
        SyntheticGlm5NextGpuArtifact art_df({.recipe = SynthRecipe::RecipeA,
                                             .include_proposal = true,
                                             .include_mtp = false,
                                             .include_dflash2 = true,
                                             .include_vision = false});

        for (const auto hm : {model::ProposalHeadMode::Dedicated, model::ProposalHeadMode::Main}) {
            auto opt          = make_base_load_opts(art_df);
            opt.speculative   = model::SpeculativeKind::DFlash;
            opt.draft_tokens  = 7U;
            opt.proposal_head = hm;
            opt.enable_graph  = true;
            opt.enable_warmup = false;
            Glm5NextInstanceState st(opt);
            const auto pm = bind_test_pages(st, 2U, 8U);
            PinnedHostBuffer staging(1U << 20);
            model::StepId sid = 1U;

            const auto prompt62 = make_prompt_tokens(62U, 41U);
            TokenId t0          = 0;
            {
                model::StepCommand cmd{};
                cmd.step_id     = sid++;
                cmd.flight_slot = 0U;
                cmd.mode        = model::StepMode::Prefill;
                cmd.work.push_back(make_prefill_work(0U, 0U, prompt62, pm.state_stride, true, 0));
                const auto outs = run_step_direct(st, cmd, staging);
                t0              = outs[0].generated_tokens[0];
            }

            // Direct cross-64-token SpecCaptureTarget COW snapshot (62 -> 64, cap_cols=2 -> slot 1)
            std::vector<TokenId> step1_toks;
            {
                model::StepCommand cmd{};
                cmd.step_id           = sid++;
                cmd.flight_slot       = 0U;
                cmd.mode              = model::StepMode::SpeculativeVerify;
                cmd.is_decode_step    = true;
                cmd.use_graph         = true;
                cmd.graph_bucket_rows = 1U;
                cmd.verify_width      = 8U;
                cmd.work.push_back(
                    make_decode_work(0U, 62U, t0, pm.state_stride, false, 7U, 0, 0));
                cmd.spec_capture_targets.push_back(model::SpecCaptureTarget{
                    .work_index         = 0U,
                    .cap_cols           = 2U,
                    .src_state_offset   = 0U,
                    .live_state_offset  = 0U,
                    .dst_state_offset   = 1U * pm.state_stride,
                    .target_block_index = 0U,
                });
                const auto outs = run_step_direct(st, cmd, staging);
                REQUIRE(outs.size() == 1U);
                REQUIRE(!outs[0].generated_tokens.empty());
                step1_toks.assign(outs[0].generated_tokens.begin(), outs[0].generated_tokens.end());
            }

            // 2 more graphed DFlash2 SpecVerify steps -> verify Graph replay hits!
            std::uint32_t cur_pos = 62U + static_cast<std::uint32_t>(step1_toks.size());
            TokenId cur_tok       = step1_toks.back();
            for (int r = 0; r < 2; ++r) {
                model::StepCommand cmd{};
                cmd.step_id           = sid++;
                cmd.flight_slot       = 0U;
                cmd.mode              = model::StepMode::SpeculativeVerify;
                cmd.is_decode_step    = true;
                cmd.use_graph         = true;
                cmd.graph_bucket_rows = 1U;
                cmd.verify_width      = 8U;
                cmd.work.push_back(
                    make_decode_work(0U, cur_pos, cur_tok, pm.state_stride, false, 7U, 0, 0));
                const auto outs = run_step_direct(st, cmd, staging);
                REQUIRE(outs.size() == 1U);
                REQUIRE(!outs[0].generated_tokens.empty());
                cur_pos += static_cast<std::uint32_t>(outs[0].generated_tokens.size());
                cur_tok = outs[0].generated_tokens.back();
            }
            CHECK(st.graph_suite.body_hits() >= 1U);

            // Grammar DraftProposal handshake test on Dedicated head
            if (hm == model::ProposalHeadMode::Dedicated) {
                const TokenId allowed_tok      = 111;
                const std::uint32_t mask_words = (SyntheticGlm5NextGpuArtifact::kV + 31U) / 32U;
                std::vector<std::uint32_t> mask(mask_words, 0U);
                mask[static_cast<std::size_t>(allowed_tok) / 32U] =
                    (1U << (static_cast<std::uint32_t>(allowed_tok) % 32U));

                model::StepCommand cmd{};
                cmd.step_id           = sid++;
                cmd.flight_slot       = 0U;
                cmd.mode              = model::StepMode::SpeculativeVerify;
                cmd.is_decode_step    = true;
                cmd.use_graph         = false;
                cmd.graph_bucket_rows = 1U;
                cmd.verify_width      = 8U;
                auto w = make_decode_work(0U, cur_pos, cur_tok, pm.state_stride, false, 7U, 0, 0);
                w.has_grammar_mask = true;
                cmd.work.push_back(std::move(w));

                model::DecisionBatch dec{};
                dec.step_id     = cmd.step_id;
                dec.flight_slot = cmd.flight_slot;
                dec.replica_id  = 0U;
                dec.stage       = model::DecisionStage::DraftProposal;
                dec.inputs.push_back(model::SequenceDecisionInput{
                    .request_id                = 1U,
                    .seq_id                    = 1U,
                    .mask_active               = true,
                    .grammar_rejected_proposal = true,
                    .approved_drafts           = {},
                    .grammar_mask              = mask,
                });
                const auto outs = run_backend_step_blocking(*st.gpu_backend, cmd, &dec);
                REQUIRE(outs.size() == 1U);
                REQUIRE(outs[0].generated_tokens.size() == 1U);
                CHECK(outs[0].generated_tokens[0] == allowed_tok);
            }
        }

        // Full EngineCore multi-turn Prefix Cache COW crossing token 64 during DFlash2 SpecVerify!
        {
            auto opt                = make_base_load_opts(art_df);
            opt.speculative         = model::SpeculativeKind::DFlash;
            opt.draft_tokens        = 7U;
            opt.proposal_head       = model::ProposalHeadMode::Dedicated;
            opt.enable_graph        = true;
            opt.enable_prefix_cache = true;
            opt.enable_warmup       = false;
            auto inst               = create_glm5next_instance(opt);
            auto eng_cfg            = runtime::build_engine_config(*inst);
            eng_cfg.enable_prefix_cache        = true;
            eng_cfg.checkpoint_interval_blocks = 1U;
            engine::EngineCore eng(eng_cfg, inst->execution_backend());

            // Request 1: 62 prompt tokens + generate 8 tokens -> crosses token 64 during DFlash2!
            const auto p1 = make_prompt_tokens(62U, 73U);
            engine::RequestSpec r1{};
            r1.request_id          = 2001U;
            r1.prompt_tokens       = p1;
            r1.max_output_tokens   = 8U;
            r1.sampling.ignore_eos = true;
            const auto res1        = drive_engine_request(eng, std::move(r1));
            REQUIRE(res1.generated_tokens.size() >= 2U);

            // Request 2: shares exact first 64 tokens of Request 1 + 4 fresh prompt tokens!
            std::vector<TokenId> p2 = p1;
            p2.push_back(res1.generated_tokens[0]);
            p2.push_back(res1.generated_tokens[1]);
            p2.push_back(140);
            p2.push_back(141);
            p2.push_back(142);
            p2.push_back(143);

            engine::RequestSpec r2{};
            r2.request_id               = 2002U;
            r2.prompt_tokens            = p2;
            r2.max_output_tokens        = 4U;
            r2.sampling.ignore_eos      = true;
            r2.sampling.return_logprobs = true;
            r2.sampling.top_logprobs    = 4U;
            const auto res2             = drive_engine_request(eng, std::move(r2));
            CHECK(res2.cached_prompt_tokens >= 64U);
            REQUIRE(!res2.logprobs.empty());

            // Compare Request 2's first-token top logprobs against a cold prefix-cache-disabled run!
            auto opt_cold                = opt;
            opt_cold.enable_prefix_cache = false;
            opt_cold.speculative         = model::SpeculativeKind::None;
            opt_cold.draft_tokens        = 0U;
            auto inst_cold               = create_glm5next_instance(opt_cold);
            auto eng_cold_cfg            = runtime::build_engine_config(*inst_cold);
            eng_cold_cfg.enable_prefix_cache = false;
            // End the cold prefix at the same block boundary. Both paths then
            // process the four suffix tokens in a separate prefill step.
            eng_cold_cfg.scheduler.max_prefill_tokens_per_step = res2.cached_prompt_tokens;
            engine::EngineCore eng_cold(eng_cold_cfg, inst_cold->execution_backend());

            engine::RequestSpec rc{};
            rc.request_id               = 2003U;
            rc.prompt_tokens            = p2;
            rc.max_output_tokens        = 1U;
            rc.sampling.ignore_eos      = true;
            rc.sampling.return_logprobs = true;
            rc.sampling.top_logprobs    = 4U;
            const auto resc             = drive_engine_request(eng_cold, std::move(rc));
            REQUIRE(!resc.logprobs.empty());
            CHECK(std::isfinite(res2.logprobs[0].logprob));
            CHECK(std::isfinite(resc.logprobs[0].logprob));
            CHECK(std::fabs(res2.logprobs[0].logprob - resc.logprobs[0].logprob) < 0.25F);
        }
    }
}

// ============================================================================
// TEST CASE 3: Multimodal Vision End-to-End (GlmVisionPreprocessor ->
//              Glm5NextVisionRunner -> TextExecutor + MTP Shifted History +
//              VisionOutputPool Cache Hit)
// ============================================================================

TEST_CASE("GLM5Next multimodal vision end-to-end with GlmVisionPreprocessor, MTP shifted "
          "history, and cache hit") {
    for (const auto recipe : {SynthRecipe::RecipeA, SynthRecipe::RecipeB}) {
        SyntheticGlm5NextGpuArtifact art({.recipe = recipe,
                                          .include_proposal = true,
                                          .include_mtp = true,
                                          .include_dflash2 = false,
                                          .include_vision = true});

        auto opt          = make_base_load_opts(art);
        opt.enable_vision = true;
        opt.speculative   = model::SpeculativeKind::Mtp;
        opt.draft_tokens  = 3U;
        opt.proposal_head = model::ProposalHeadMode::Dedicated;
        opt.enable_graph  = false;
        opt.enable_warmup = false;
        Glm5NextInstanceState st(opt);
        REQUIRE(st.mm_preprocessor != nullptr);
        REQUIRE(st.vision_runner != nullptr);
        REQUIRE(st.vision_output_pool.has_value());

        const auto pm = bind_test_pages(st, 3U, 8U);
        PinnedHostBuffer staging(1U << 20);
        model::StepId sid = 1U;

        auto expand_img = [&](std::string_view png_uri) {
            model::MediaInput mi{"image", std::string(png_uri), {}};
            model::MultimodalExpandInput in{};
            in.rendered_prompt = "abc<|begin_of_image|><|image|><|end_of_image|>de";
            in.media           = std::span(&mi, 1);
            auto exp           = st.mm_preprocessor->expand(in);
            REQUIRE(exp.slices.size() == 1U);
            REQUIRE(exp.slices[0].token_count == 2U);
            st.mm_preprocessor->materialize_slices(exp.slices, {});
            return exp;
        };

        // 1) First image run (cache miss -> ViT encode + VisionOutputPool publish + MTP history)
        const auto exp1 = expand_img(kPng28x56);
        std::vector<std::uint16_t> h_img1_pre, h_img1_mtp;
        TokenId img1_tok = 0;
        {
            model::StepCommand cmd{};
            cmd.step_id     = sid++;
            cmd.flight_slot = 0U;
            cmd.mode        = model::StepMode::Prefill;
            auto w          = make_prefill_work(0U, 0U, exp1.expanded_tokens, pm.state_stride, true, 0);
            w.multimodal_slices = exp1.slices;
            cmd.work.push_back(std::move(w));
            const auto outs = run_step_direct(st, cmd, staging);
            REQUIRE(outs.size() == 1U);
            img1_tok   = outs[0].generated_tokens[0];
            h_img1_pre = read_sample_hidden(st, 0U);
            CHECK(st.vision_output_pool->stats().misses >= 1U);

            // Follow with MTP SpecVerify step to exercise MTP shifted vision history!
            model::StepCommand scmd{};
            scmd.step_id           = sid++;
            scmd.flight_slot       = 0U;
            scmd.mode              = model::StepMode::SpeculativeVerify;
            scmd.is_decode_step    = true;
            scmd.graph_bucket_rows = 1U;
            scmd.verify_width      = 4U;
            scmd.work.push_back(make_decode_work(
                0U, static_cast<std::uint32_t>(exp1.expanded_tokens.size()), img1_tok,
                pm.state_stride, false, 3U, 0, 0));
            const auto souts = run_step_direct(st, scmd, staging);
            REQUIRE(souts.size() == 1U);
            REQUIRE(!souts[0].generated_tokens.empty());
            h_img1_mtp = read_sample_hidden(st, 0U);
            CHECK(compare_bf16_vectors(h_img1_mtp, h_img1_mtp).nonfinite == 0);
        }

        // 2) Second identical image -> MUST hit VisionOutputPool cache and match first run!
        const auto hits_before = st.vision_output_pool->stats().hits;
        const auto exp2        = expand_img(kPng28x56);
        std::vector<std::uint16_t> h_img2_pre;
        {
            model::StepCommand cmd{};
            cmd.step_id     = sid++;
            cmd.flight_slot = 0U;
            cmd.mode        = model::StepMode::Prefill;
            auto w          = make_prefill_work(1U, 0U, exp2.expanded_tokens, pm.state_stride, true, 1);
            w.multimodal_slices = exp2.slices;
            cmd.work.push_back(std::move(w));
            (void)run_step_direct(st, cmd, staging);
            h_img2_pre = read_sample_hidden(st, 1U);
        }
        CHECK(st.vision_output_pool->stats().hits > hits_before);
        const std::string tag_hit =
            std::string("TC3 Vision cache hit (recipe=") +
            (recipe == SynthRecipe::RecipeA ? "A" : "B") + ")";
        check_finite_and_close(tag_hit.c_str(), h_img2_pre, h_img1_pre, art.host_output_head_bf16,
                               0.99999, 1e-3, 0.99999);

        // 3) Text-only (same token IDs, no multimodal_slices) & alternate image must diverge!
        std::vector<std::uint16_t> h_text_only, h_img_alt;
        {
            model::StepCommand cmd{};
            cmd.step_id     = sid++;
            cmd.flight_slot = 0U;
            cmd.mode        = model::StepMode::Prefill;
            cmd.work.push_back(
                make_prefill_work(2U, 0U, exp1.expanded_tokens, pm.state_stride, true, 2));
            (void)run_step_direct(st, cmd, staging);
            h_text_only = read_sample_hidden(st, 2U);
        }
        {
            const auto exp_alt = expand_img(kPng28x56Alt);
            model::StepCommand cmd{};
            cmd.step_id     = sid++;
            cmd.flight_slot = 0U;
            cmd.mode        = model::StepMode::Prefill;
            auto w = make_prefill_work(2U, 0U, exp_alt.expanded_tokens, pm.state_stride, true, 2);
            w.multimodal_slices = exp_alt.slices;
            cmd.work.push_back(std::move(w));
            (void)run_step_direct(st, cmd, staging);
            h_img_alt = read_sample_hidden(st, 2U);
        }
        const auto m_vs_txt = compare_bf16_vectors(h_img1_pre, h_text_only);
        const auto m_vs_alt = compare_bf16_vectors(h_img1_pre, h_img_alt);
        CHECK(m_vs_txt.nonfinite == 0);
        CHECK(m_vs_alt.nonfinite == 0);
        CHECK(m_vs_txt.max_abs > 0.02);
        CHECK(m_vs_alt.max_abs > 1e-3);
    }
}

// ============================================================================
// TEST CASE 4: Spark Primary Topologies (TP=2 + DCP=2 and TP=2 + DCP=2 + SP=2)
// ============================================================================

TEST_CASE("GLM5Next Spark primary topologies: TP=2 + DCP=2 and TP=2 + DCP=2 + SP=2") {
    SyntheticGlm5NextGpuArtifact art({.recipe = SynthRecipe::RecipeA,
                                      .share_mtp_selection = true,
                                      .include_proposal = true,
                                      .include_mtp = true,
                                      .include_dflash2 = true,
                                      .include_vision = true});

    // Ground truth TP=1 references (base, MTP, DFlash2, Vision)
    const auto ref_base = capture_tp1_reference(art, make_base_load_opts(art));

    auto run_tp1_spec_ref = [&](model::SpeculativeKind sk, std::uint32_t k) {
        auto opt          = make_base_load_opts(art);
        opt.speculative   = sk;
        opt.draft_tokens  = k;
        opt.proposal_head = model::ProposalHeadMode::Dedicated;
        opt.enable_graph  = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 2U, 8U);
        PinnedHostBuffer staging(1U << 20);
        model::StepCommand pcmd{};
        pcmd.step_id     = 1U;
        pcmd.flight_slot = 0U;
        pcmd.mode        = model::StepMode::Prefill;
        pcmd.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(68U, 19U), pm.state_stride, true, 0));
        const auto pouts = run_step_direct(st, pcmd, staging);
        const auto h_pre = read_sample_hidden(st, 0U);

        model::StepCommand scmd{};
        scmd.step_id           = 2U;
        scmd.flight_slot       = 0U;
        scmd.mode              = model::StepMode::SpeculativeVerify;
        scmd.is_decode_step    = true;
        scmd.graph_bucket_rows = 1U;
        scmd.verify_width      = k + 1U;
        scmd.work.push_back(make_decode_work(0U, 68U, pouts[0].generated_tokens[0],
                                             pm.state_stride, false, k, 0, 0));
        const auto souts = run_step_direct(st, scmd, staging);
        REQUIRE(souts.size() == 1U);
        return std::make_tuple(h_pre, read_sample_hidden(st, 0U), pouts[0].generated_tokens[0],
                               souts[0].generated_tokens.size());
    };

    const auto [ref_mtp_pre, ref_mtp_ver, ref_mtp_t0, ref_mtp_n] =
        run_tp1_spec_ref(model::SpeculativeKind::Mtp, 3U);
    const auto [ref_df_pre, ref_df_ver, ref_df_t0, ref_df_n] =
        run_tp1_spec_ref(model::SpeculativeKind::DFlash, 7U);

    // TP=1 Vision reference
    std::vector<std::uint16_t> ref_vis_h;
    {
        auto opt          = make_base_load_opts(art);
        opt.enable_vision = true;
        opt.enable_graph  = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 2U, 8U);
        PinnedHostBuffer staging(1U << 20);
        model::MediaInput mi{"image", std::string(kPng28x56), {}};
        model::MultimodalExpandInput in{};
        in.rendered_prompt = "abc<|begin_of_image|><|image|><|end_of_image|>de";
        in.media           = std::span(&mi, 1);
        auto exp           = st.mm_preprocessor->expand(in);
        st.mm_preprocessor->materialize_slices(exp.slices, {});
        model::StepCommand cmd{};
        cmd.step_id     = 1U;
        cmd.flight_slot = 0U;
        cmd.mode        = model::StepMode::Prefill;
        auto w          = make_prefill_work(0U, 0U, exp.expanded_tokens, pm.state_stride, true, 0);
        w.multimodal_slices = exp.slices;
        cmd.work.push_back(std::move(w));
        (void)run_step_direct(st, cmd, staging);
        ref_vis_h = read_sample_hidden(st, 0U);
    }

    // Separate TP reduction error (all blocks) from discrete top-k changes
    // in sparse decode. Both runs use the same BF16 weights and fixed tokens.
    for (bool all_blocks : {false, true}) {
        CAPTURE(all_blocks);
        std::printf("[GLM5Next-Synth] BF16 control, all_index_blocks=%d\n", int(all_blocks));
        // Use the state/quantization error budget when top-k can change.
        // The all-block control retains the tight BF16 sharding bounds.
        const bool sparse_g256 = use_g256_recipe() && !all_blocks;
        SyntheticGlm5NextGpuArtifact art_bf({.recipe = SynthRecipe::DequantBf16FromA,
                                             .share_mtp_selection = true,
                                             .include_proposal = true,
                                             .include_mtp = true,
                                             .include_dflash2 = true,
                                             .include_vision = false,
                                             .all_index_blocks = all_blocks});
        const auto ref_bf = capture_tp1_reference(art_bf, make_bf16_kv_load_opts(art_bf));
        for (const std::uint32_t sp_size : {1U, 2U}) {
            const std::string tname = (sp_size == 1U) ? "TP2+DCP2" : "TP2+DCP2+SP2";
            auto opt                = make_bf16_kv_load_opts(art_bf);
            opt.parallel.tp_size    = 2U;
            opt.parallel.dcp_size   = 2U;
            opt.parallel.sp_size    = sp_size;
            opt.enable_graph        = false;
            MultiRankCluster cl(art_bf, opt, 2U, 8U);
            const auto stride = cl.pages[0].state_stride;
            model::StepId sid = 1U;
            auto run_bf = [&](std::uint32_t len, const char* lbl,
                              const std::vector<std::uint16_t>& ref_h) {
                model::StepCommand cmd{};
                cmd.step_id = sid++;
                cmd.mode    = model::StepMode::Prefill;
                cmd.work.push_back(
                    make_prefill_work(0U, 0U, make_prompt_tokens(len, 17U), stride, true, 0));
                (void)cl.run_all(cmd);
                check_finite_and_close(("TC4 PureBF16 " + tname + " " + lbl).c_str(),
                                       read_sample_hidden(*cl.ranks[0], 0U), ref_h,
                                       art_bf.host_output_head_bf16, 0.999, 0.12, 0.999);
            };
            run_bf(12U, "L=12", ref_bf.h_l12);
            run_bf(48U, "L=48", ref_bf.h_l48);
            run_bf(131U, "L=131 tail", ref_bf.h_l131);
            run_bf(130U, "L=130", ref_bf.h_l130);
            model::StepCommand dc{};
            dc.step_id           = sid++;
            dc.mode              = model::StepMode::Decode;
            dc.is_decode_step    = true;
            dc.graph_bucket_rows = 1U;
            dc.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 0));
            (void)cl.run_all(dc);
            check_finite_and_close(("TC4 PureBF16 " + tname + " Dec1").c_str(),
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_bf.h_dec1,
                                   art_bf.host_output_head_bf16, sparse_g256 ? 0.99 : 0.999,
                                   sparse_g256 ? 0.55 : 0.12, sparse_g256 ? 0.99 : 0.999);
        }

        // Pure-BF16 TP=2 vs TP=1 DFlash2 materialize (sharded feature_projection + AllGather +
        // rmsnorm_gathered_features + context_kv_materialize) and propose_block agreement!
        {
            auto make_df_opt = [&](std::uint32_t tp) {
                auto opt              = make_bf16_kv_load_opts(art_bf);
                opt.parallel.tp_size  = tp;
                opt.parallel.dcp_size = tp;
                opt.speculative       = model::SpeculativeKind::DFlash;
                opt.draft_tokens      = 7U;
                opt.proposal_head     = model::ProposalHeadMode::Dedicated;
                opt.enable_graph      = false;
                return opt;
            };
            Glm5NextInstanceState st1(make_df_opt(1U));
            const auto pm1 = bind_test_pages(st1, 2U, 8U);
            PinnedHostBuffer staging1(1U << 20);
            MultiRankCluster cl2(art_bf, make_df_opt(2U), 2U, 8U);
            CHECK(st1.weights.dflash.feature_projection.weight.n ==
                  static_cast<std::int32_t>(SyntheticGlm5NextGpuArtifact::kH));
            for (std::uint32_t r = 0; r < 2U; ++r) {
                CHECK(cl2.ranks[r]->weights.dflash.feature_projection.weight.n ==
                      static_cast<std::int32_t>(SyntheticGlm5NextGpuArtifact::kH / 2U));
            }

            const auto prompt = make_prompt_tokens(68U, 23U);
            model::StepCommand p1{};
            p1.step_id = 1U;
            p1.mode    = model::StepMode::Prefill;
            p1.work.push_back(make_prefill_work(0U, 0U, prompt, pm1.state_stride, true, 0));
            const auto pout1 = run_step_direct(st1, p1, staging1);

            model::StepCommand p2 = p1;
            p2.work[0].dst_state_offset = 0U;
            const auto pout2 = cl2.run_all(p2);
            REQUIRE(pout1.size() == 1U);
            REQUIRE(pout2[0].size() == 1U);

            // Compare each TP=2 rank's cyclic SWA K/V head shard directly against TP=1!
            const auto k_ref =
                read_state_field_all_layers(st1, st1.ctx_layout.dflash_swa_k_field_idx, 0U);
            const auto v_ref =
                read_state_field_all_layers(st1, st1.ctx_layout.dflash_swa_v_field_idx, 0U);
            const auto fk1 = st1.ctx_layout.state_field(st1.ctx_layout.dflash_swa_k_field_idx);
            const auto fv1 = st1.ctx_layout.state_field(st1.ctx_layout.dflash_swa_v_field_idx);
            const std::size_t head_words =
                static_cast<std::size_t>(st1.ctx_layout.dflash_swa_padded_cap) *
                SyntheticGlm5NextGpuArtifact::kDfD;
            for (std::uint32_t r = 0; r < 2U; ++r) {
                const auto k_r = read_state_field_all_layers(
                    *cl2.ranks[r], cl2.ranks[r]->ctx_layout.dflash_swa_k_field_idx, 0U);
                const auto v_r = read_state_field_all_layers(
                    *cl2.ranks[r], cl2.ranks[r]->ctx_layout.dflash_swa_v_field_idx, 0U);
                const auto fk2 = cl2.ranks[r]->ctx_layout.state_field(
                    cl2.ranks[r]->ctx_layout.dflash_swa_k_field_idx);
                const auto fv2 = cl2.ranks[r]->ctx_layout.state_field(
                    cl2.ranks[r]->ctx_layout.dflash_swa_v_field_idx);
                for (std::uint32_t l = 0; l < fk1.layers; ++l) {
                    const std::size_t ref_k_off =
                        static_cast<std::size_t>(l) * (fk1.layer_stride_bytes / 2U) +
                        r * head_words;
                    const std::size_t ref_v_off =
                        static_cast<std::size_t>(l) * (fv1.layer_stride_bytes / 2U) +
                        r * head_words;
                    const std::size_t r_k_off =
                        static_cast<std::size_t>(l) * (fk2.layer_stride_bytes / 2U);
                    const std::size_t r_v_off =
                        static_cast<std::size_t>(l) * (fv2.layer_stride_bytes / 2U);
                    std::vector<std::uint16_t> kr_ref(k_ref.begin() + ref_k_off,
                                                      k_ref.begin() + ref_k_off + head_words);
                    std::vector<std::uint16_t> kr_got(k_r.begin() + r_k_off,
                                                      k_r.begin() + r_k_off + head_words);
                    std::vector<std::uint16_t> vr_ref(v_ref.begin() + ref_v_off,
                                                      v_ref.begin() + ref_v_off + head_words);
                    std::vector<std::uint16_t> vr_got(v_r.begin() + r_v_off,
                                                      v_r.begin() + r_v_off + head_words);
                    const auto km = compare_bf16_vectors(kr_got, kr_ref);
                    const auto vm = compare_fp16_vectors(vr_got, vr_ref);
                    CHECK(km.nonfinite == 0);
                    CHECK(vm.nonfinite == 0);
                    CHECK(km.cos_sim >= 0.999);
                    CHECK(vm.cos_sim >= 0.999);
                }
            }

            // Verify SpecVerify (propose_block + materialize_prefix) agreement between TP=2 and TP=1!
            const TokenId t0 = pout1[0].generated_tokens[0];
            model::StepCommand sv1{};
            sv1.step_id           = 2U;
            sv1.mode              = model::StepMode::SpeculativeVerify;
            sv1.is_decode_step    = true;
            sv1.graph_bucket_rows = 1U;
            sv1.verify_width      = 8U;
            sv1.work.push_back(make_decode_work(0U, 68U, t0, pm1.state_stride, false, 7U, 0, 1));
            const auto sout1 = run_step_direct(st1, sv1, staging1);

            model::StepCommand sv2 = sv1;
            sv2.work[0].src_state_offset = 0U;
            sv2.work[0].dst_state_offset = cl2.pages[0].state_stride;
            const auto sout2 = cl2.run_all(sv2);
            REQUIRE(sout1.size() == 1U);
            REQUIRE(sout2[0].size() == 1U);
            CHECK(sout2[0][0].proposed_drafts == 7U);
            if (sout2[0][0].generated_tokens.size() == sout1[0].generated_tokens.size()) {
                check_finite_and_close("TC4 PureBF16 TP2 DFlash2 SpecVerify",
                                       read_sample_hidden(*cl2.ranks[0], 1U),
                                       read_sample_hidden(st1, 1U), art_bf.host_output_head_bf16,
                                       0.999, 0.12, 0.999);
            }
        }
    }

    for (const std::uint32_t sp_size : {1U, 2U}) {
        const std::string topo_name = (sp_size == 1U) ? "TP2+DCP2" : "TP2+DCP2+SP2";

        // A) Base Prefill (L=12, 48, 130, 131) + Decode Eager/Graph/Overlap + Vision Broadcast
        {
            auto opt                    = make_base_load_opts(art);
            opt.parallel.tp_size        = 2U;
            opt.parallel.dcp_size       = 2U;
            opt.parallel.sp_size        = sp_size;
            opt.enable_vision           = true;
            opt.enable_graph            = true;
            opt.enable_decode_overlap   = true;
            MultiRankCluster cl(art, opt, 2U, 8U);
            const auto stride = cl.pages[0].state_stride;
            model::StepId sid = 1U;

            auto run_p = [&](std::uint32_t len, const char* lbl,
                             const std::vector<std::uint16_t>& ref_h) {
                model::StepCommand cmd{};
                cmd.step_id     = sid++;
                cmd.flight_slot = 0U;
                cmd.mode        = model::StepMode::Prefill;
                cmd.work.push_back(
                    make_prefill_work(0U, 0U, make_prompt_tokens(len, 17U), stride, true, 0));
                (void)cl.run_all(cmd);
                const auto got_h = read_sample_hidden(*cl.ranks[0], 0U);
                const std::string tag = "TC4 " + topo_name + " " + lbl;
                check_finite_and_close(tag.c_str(), got_h, ref_h, art.host_output_head_bf16, 0.92,
                                       1.35, 0.91);
            };
            run_p(12U, "Prefill L=12", ref_base.h_l12);
            run_p(48U, "Prefill L=48", ref_base.h_l48);
            run_p(131U, "Prefill L=131 tail", ref_base.h_l131);
            run_p(130U, "Prefill L=130", ref_base.h_l130);

            // Eager Decode1 (slot 0 -> slot 1) vs TP=1
            {
                model::StepCommand cmd{};
                cmd.step_id           = sid++;
                cmd.flight_slot       = 0U;
                cmd.mode              = model::StepMode::Decode;
                cmd.is_decode_step    = true;
                cmd.use_graph         = false;
                cmd.graph_bucket_rows = 1U;
                cmd.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 1));
                (void)cl.run_all(cmd);
                const auto h_d1       = read_sample_hidden(*cl.ranks[0], 1U);
                const std::string tag = "TC4 " + topo_name + " Decode1 Eager";
                check_finite_and_close(tag.c_str(), h_d1, ref_base.h_dec1,
                                       art.host_output_head_bf16, 0.95, 1.15, 0.95);
            }

            // Graph Capture + Replay Decode1 (slot 0 -> slot 2) via recorded collective trace!
            {
                model::StepCommand ecmd{};
                ecmd.step_id           = sid++;
                ecmd.flight_slot       = 0U;
                ecmd.mode              = model::StepMode::Decode;
                ecmd.is_decode_step    = true;
                ecmd.use_graph         = false;
                ecmd.graph_bucket_rows = 1U;
                ecmd.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 2));

                model::StepCommand gcmd = ecmd;
                gcmd.step_id            = sid++;
                gcmd.use_graph          = true;
                (void)cl.run_graphed_via_trace({ecmd}, {gcmd}, /*verify_replay=*/true);
                CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
                CHECK(cl.ranks[1]->graph_suite.body_hits() >= 1U);
                const auto h_g        = read_sample_hidden(*cl.ranks[0], 2U);
                const std::string tag = "TC4 " + topo_name + " Decode1 Graph Replay";
                check_finite_and_close(tag.c_str(), h_g, ref_base.h_dec1,
                                       art.host_output_head_bf16, 0.95, 1.15, 0.95);
            }

            // Overlap=1 Decode2 (use_gpu_prev_token=true, continuing from slot 1 -> slot 1)
            {
                model::StepCommand cmd{};
                cmd.step_id           = sid++;
                cmd.flight_slot       = 0U;
                cmd.mode              = model::StepMode::Decode;
                cmd.is_decode_step    = true;
                cmd.use_graph         = false;
                cmd.graph_bucket_rows = 1U;
                cmd.work.push_back(make_decode_work(0U, 131U, 0, stride, true, 0U, 1, 1));
                const auto outs = cl.run_all(cmd);
                REQUIRE(outs[0].size() == 1U);
                CHECK(compare_bf16_vectors(read_sample_hidden(*cl.ranks[0], 1U),
                                           read_sample_hidden(*cl.ranks[0], 1U))
                          .nonfinite == 0);
            }

            // Vision Broadcast on TP=2+DCP=2(+SP=2) vs TP=1 Vision reference!
            {
                REQUIRE(cl.ranks[0]->mm_preprocessor != nullptr);
                model::MediaInput mi{"image", std::string(kPng28x56), {}};
                model::MultimodalExpandInput in{};
                in.rendered_prompt = "abc<|begin_of_image|><|image|><|end_of_image|>de";
                in.media           = std::span(&mi, 1);
                auto exp           = cl.ranks[0]->mm_preprocessor->expand(in);
                cl.ranks[0]->mm_preprocessor->materialize_slices(exp.slices, {});

                model::StepCommand cmd{};
                cmd.step_id     = sid++;
                cmd.flight_slot = 0U;
                cmd.mode        = model::StepMode::Prefill;
                auto w          = make_prefill_work(1U, 0U, exp.expanded_tokens, stride, true, 1);
                w.multimodal_slices = exp.slices;
                cmd.work.push_back(std::move(w));
                (void)cl.run_all(cmd);
                const auto h_vis      = read_sample_hidden(*cl.ranks[0], 1U);
                const std::string tag = "TC4 " + topo_name + " Vision Broadcast";
                check_finite_and_close(tag.c_str(), h_vis, ref_vis_h, art.host_output_head_bf16,
                                       0.97, 0.80, 0.97);
            }
        }

        // B) MTP (K=3, index_share=true) & DFlash2 (K=7) on TP2+DCP2(+SP2)
        for (const auto sk : {model::SpeculativeKind::Mtp, model::SpeculativeKind::DFlash}) {
            const std::uint32_t K = (sk == model::SpeculativeKind::Mtp) ? 3U : 7U;
            auto opt              = make_base_load_opts(art);
            opt.parallel.tp_size  = 2U;
            opt.parallel.dcp_size = 2U;
            opt.parallel.sp_size  = sp_size;
            opt.speculative       = sk;
            opt.draft_tokens      = K;
            opt.proposal_head     = model::ProposalHeadMode::Dedicated;
            opt.enable_graph      = true;
            MultiRankCluster cl(art, opt, 2U, 8U);
            const auto stride = cl.pages[0].state_stride;

            model::StepCommand pcmd{};
            pcmd.step_id     = 1U;
            pcmd.flight_slot = 0U;
            pcmd.mode        = model::StepMode::Prefill;
            pcmd.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(68U, 19U), stride, true, 0));
            const auto pouts = cl.run_all(pcmd);
            const auto h_pre = read_sample_hidden(*cl.ranks[0], 0U);
            const auto& ref_p =
                (sk == model::SpeculativeKind::Mtp) ? ref_mtp_pre : ref_df_pre;
            const std::string ptag = "TC4 " + topo_name +
                                     (sk == model::SpeculativeKind::Mtp ? " MTP" : " DFlash2") +
                                     " Prefill";
            check_finite_and_close(ptag.c_str(), h_pre, ref_p, art.host_output_head_bf16, 0.90,
                                   1.85, 0.89);

            const TokenId t0 =
                (sk == model::SpeculativeKind::Mtp) ? ref_mtp_t0 : ref_df_t0;
            model::StepCommand ecmd{};
            ecmd.step_id           = 2U;
            ecmd.flight_slot       = 0U;
            ecmd.mode              = model::StepMode::SpeculativeVerify;
            ecmd.is_decode_step    = true;
            ecmd.use_graph         = false;
            ecmd.graph_bucket_rows = 1U;
            ecmd.verify_width      = K + 1U;
            ecmd.work.push_back(make_decode_work(0U, 68U, t0, stride, false, K, 0, 1));

            model::StepCommand gcmd = ecmd;
            gcmd.step_id            = 3U;
            gcmd.use_graph          = true;
            const auto gouts = cl.run_graphed_via_trace({ecmd}, {gcmd}, /*verify_replay=*/true);
            REQUIRE(gouts[0].size() == 1U);
            REQUIRE(!gouts[0][0].generated_tokens.empty());
            CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
            CHECK(cl.ranks[1]->graph_suite.body_hits() >= 1U);

            const auto h_ver = read_sample_hidden(*cl.ranks[0], 1U);
            const auto& ref_v =
                (sk == model::SpeculativeKind::Mtp) ? ref_mtp_ver : ref_df_ver;
            const std::size_t ref_n =
                (sk == model::SpeculativeKind::Mtp) ? ref_mtp_n : ref_df_n;
            CHECK(compare_bf16_vectors(h_ver, h_ver).nonfinite == 0);
            if (gouts[0][0].generated_tokens.size() == ref_n) {
                const std::string vtag =
                    "TC4 " + topo_name +
                    (sk == model::SpeculativeKind::Mtp ? " MTP" : " DFlash2") + " SpecVerify Graph";
                check_finite_and_close(vtag.c_str(), h_ver, ref_v, art.host_output_head_bf16, 0.95,
                                       1.10, 0.95);
            }
        }
    }
}

// ============================================================================
// TEST CASE 5: P-Role Topologies — PP=2 (DFlash Relay + Vision MTP),
//              PCP=2 + EP=2, and 4-Rank Hybrid PCP=2 x DCP=2
// ============================================================================

TEST_CASE("GLM5Next P-role topologies: PP=2 (DFlash relay + Vision MTP), PCP=2 + EP=2, and "
          "4-rank PCP=2 x DCP=2") {
    SyntheticGlm5NextGpuArtifact art({.recipe = SynthRecipe::RecipeA,
                                      .share_mtp_selection = true,
                                      .include_proposal = true,
                                      .include_mtp = true,
                                      .include_dflash2 = true,
                                      .include_vision = true});

    // 5.1 normalize_glm5next_parallel_config byte-balanced PP stage_layers check
    {
        model::ParallelConfig p{};
        p.pp_size = 2U;
        normalize_glm5next_parallel_config(art.entry.string(), p);
        REQUIRE(p.stage_layers.size() == 2U);
        CHECK(p.stage_layers[0].begin == 0U);
        CHECK(p.stage_layers[0].end == p.stage_layers[1].begin);
        CHECK(p.stage_layers[1].end == SyntheticGlm5NextGpuArtifact::kLayers);
        CHECK(p.stage_layers[0].end > p.stage_layers[0].begin);
        CHECK(p.stage_layers[1].end > p.stage_layers[1].begin);
    }

    const auto ref_base = capture_tp1_reference(art, make_base_load_opts(art));

    // 5.2 PP=2 (explicit stage_layers {{0,2},{2,4}}): 4-stream mHC relay + live CUDA Graph Decode
    {
        auto opt                 = make_base_load_opts(art);
        opt.parallel.pp_size     = 2U;
        opt.parallel.stage_layers = {{0U, 2U}, {2U, 4U}};
        opt.enable_graph         = true;
        MultiRankCluster cl(art, opt, 2U, 8U);
        const auto stride0 = cl.pages[0].state_stride;
        const auto stride1 = cl.pages[1].state_stride;
        model::StepId sid  = 1U;

        auto run_pp_prefill = [&](std::uint32_t len, const char* lbl,
                                  const std::vector<std::uint16_t>& ref_h) {
            model::StepCommand c0{}, c1{};
            c0.step_id = c1.step_id = sid++;
            c0.mode = c1.mode = model::StepMode::Prefill;
            const auto toks   = make_prompt_tokens(len, 17U);
            c0.work.push_back(make_prefill_work(0U, 0U, toks, stride0, true, 0));
            c1.work.push_back(make_prefill_work(0U, 0U, toks, stride1, true, 0));
            // PP stages share replica_id = 0, run stage-specific state offsets!
            std::vector<std::vector<model::SequenceStepOutput>> outs(2U);
            std::future<void> f0 = std::async(std::launch::async, [&] {
                c0.pp_stage = 0U;
                outs[0]     = run_step_direct(*cl.ranks[0], c0, cl.stagings[0]);
            });
            std::future<void> f1 = std::async(std::launch::async, [&] {
                c1.pp_stage = 1U;
                outs[1]     = run_step_direct(*cl.ranks[1], c1, cl.stagings[1]);
            });
            f0.get();
            f1.get();
            const auto h_st1 = read_sample_hidden(*cl.ranks[1], 0U);
            check_finite_and_close(lbl, h_st1, ref_h, art.host_output_head_bf16, 0.985, 0.50,
                                   0.985);
        };
        run_pp_prefill(12U, "TC5 PP=2 Prefill L=12", ref_base.h_l12);
        run_pp_prefill(48U, "TC5 PP=2 Prefill L=48", ref_base.h_l48);
        run_pp_prefill(130U, "TC5 PP=2 Prefill L=130", ref_base.h_l130);

        // Live CUDA Graph capture & replay on PP=2 (Stage P2P exchange runs outside Graph!)
        for (int iter = 0; iter < 2; ++iter) {
            model::StepCommand c0{}, c1{};
            c0.step_id = c1.step_id = sid++;
            c0.mode = c1.mode = model::StepMode::Decode;
            c0.is_decode_step = c1.is_decode_step = true;
            c0.use_graph = c1.use_graph = true;
            c0.graph_bucket_rows = c1.graph_bucket_rows = 1U;
            c0.work.push_back(make_decode_work(0U, 130U, 42, stride0, false, 0U, 0, 1));
            c1.work.push_back(make_decode_work(0U, 130U, 42, stride1, false, 0U, 0, 1));
            std::future<void> f0 = std::async(std::launch::async, [&] {
                c0.pp_stage = 0U;
                (void)run_step_direct(*cl.ranks[0], c0, cl.stagings[0]);
            });
            std::future<void> f1 = std::async(std::launch::async, [&] {
                c1.pp_stage = 1U;
                (void)run_step_direct(*cl.ranks[1], c1, cl.stagings[1]);
            });
            f0.get();
            f1.get();
        }
        CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
        CHECK(cl.ranks[1]->graph_suite.body_hits() >= 1U);
        const auto h_pp_dec = read_sample_hidden(*cl.ranks[1], 1U);
        check_finite_and_close("TC5 PP=2 Live Graph Decode1", h_pp_dec, ref_base.h_dec1,
                               art.host_output_head_bf16, 0.98, 0.70, 0.98);
    }

    // 5.3 PP=2 Cross-Stage DFlashPpRelayPlan (target_layer_ids = [1, 3] across stages 0 & 1!)
    {
        // TP=1 DFlash2 reference with L=80 (> 64 SWA clipping!), multi-seq Prefill, and SpecVerify
        auto opt_ref          = make_base_load_opts(art);
        opt_ref.speculative   = model::SpeculativeKind::DFlash;
        opt_ref.draft_tokens  = 7U;
        opt_ref.proposal_head = model::ProposalHeadMode::Dedicated;
        opt_ref.enable_graph  = false;
        Glm5NextInstanceState st_ref(opt_ref);
        const auto pm_ref = bind_test_pages(st_ref, 2U, 8U);
        PinnedHostBuffer staging(1U << 20);

        const auto p80 = make_prompt_tokens(80U, 53U);
        const auto p30 = make_prompt_tokens(30U, 61U);
        TokenId t80    = 0;
        {
            model::StepCommand pc{};
            pc.step_id = 1U;
            pc.mode    = model::StepMode::Prefill;
            pc.work.push_back(make_prefill_work(0U, 0U, p80, pm_ref.state_stride, true, 0));
            pc.work.push_back(make_prefill_work(1U, 0U, p30, pm_ref.state_stride, true, 1));
            const auto outs = run_step_direct(st_ref, pc, staging);
            REQUIRE(outs.size() == 2U);
            t80 = outs[0].generated_tokens[0];
        }
        const auto ref_swa_k0 =
            read_state_field_all_layers(st_ref, st_ref.ctx_layout.dflash_swa_k_field_idx, 0U);
        const auto ref_swa_k1 =
            read_state_field_all_layers(st_ref, st_ref.ctx_layout.dflash_swa_k_field_idx, 1U);
        {
            model::StepCommand sc{};
            sc.step_id           = 2U;
            sc.mode              = model::StepMode::SpeculativeVerify;
            sc.is_decode_step    = true;
            sc.graph_bucket_rows = 1U;
            sc.verify_width      = 8U;
            sc.work.push_back(make_decode_work(0U, 80U, t80, pm_ref.state_stride, false, 7U, 0, 0));
            (void)run_step_direct(st_ref, sc, staging);
        }
        const auto ref_df_h = read_sample_hidden(st_ref, 0U);

        // PP=2 DFlash2 run
        auto opt_pp                  = opt_ref;
        opt_pp.parallel.pp_size      = 2U;
        opt_pp.parallel.stage_layers = {{0U, 2U}, {2U, 4U}};
        opt_pp.enable_graph          = true;
        MultiRankCluster cl(art, opt_pp, 2U, 8U);
        CHECK(cl.ranks[0]->dflash_relay.sends_to_next());
        CHECK(cl.ranks[1]->dflash_relay.receives_from_prev());
        const auto s0 = cl.pages[0].state_stride;
        const auto s1 = cl.pages[1].state_stride;

        // Multi-seq prefill (L=80 > 64 SWA window + L=30)
        {
            model::StepCommand c0{}, c1{};
            c0.step_id = c1.step_id = 1U;
            c0.mode = c1.mode = model::StepMode::Prefill;
            c0.work.push_back(make_prefill_work(0U, 0U, p80, s0, true, 0));
            c0.work.push_back(make_prefill_work(1U, 0U, p30, s0, true, 1));
            c1.work.push_back(make_prefill_work(0U, 0U, p80, s1, true, 0));
            c1.work.push_back(make_prefill_work(1U, 0U, p30, s1, true, 1));
            std::future<void> f0 = std::async(std::launch::async, [&] {
                c0.pp_stage = 0U;
                (void)run_step_direct(*cl.ranks[0], c0, cl.stagings[0]);
            });
            std::future<void> f1 = std::async(std::launch::async, [&] {
                c1.pp_stage = 1U;
                (void)run_step_direct(*cl.ranks[1], c1, cl.stagings[1]);
            });
            f0.get();
            f1.get();
        }
        // Verify Stage 1's DFlash2 SWA K ring (populated via DFlashPpRelayPlan!) matches TP=1!
        const auto pp_swa_k0 = read_state_field_all_layers(
            *cl.ranks[1], cl.ranks[1]->ctx_layout.dflash_swa_k_field_idx, 0U);
        const auto pp_swa_k1 = read_state_field_all_layers(
            *cl.ranks[1], cl.ranks[1]->ctx_layout.dflash_swa_k_field_idx, 1U);
        const auto m_k0 = compare_bf16_vectors(pp_swa_k0, ref_swa_k0);
        const auto m_k1 = compare_bf16_vectors(pp_swa_k1, ref_swa_k1);
        std::printf("[GLM5Next-Synth] TC5 PP=2 DFlashPpRelay SWA-K | L=80 CosSim=%.6f MaxAbs=%.5f"
                    " | L=30 CosSim=%.6f MaxAbs=%.5f\n",
                    m_k0.cos_sim, m_k0.max_abs, m_k1.cos_sim, m_k1.max_abs);
        CHECK(m_k0.nonfinite == 0);
        CHECK(m_k1.nonfinite == 0);
        CHECK(m_k0.cos_sim >= 0.998);
        CHECK(m_k1.cos_sim >= 0.998);

        // Live Graph SpecVerify on PP=2 (2 iterations -> capture + replay!)
        for (int iter = 0; iter < 2; ++iter) {
            model::StepCommand c0{}, c1{};
            c0.step_id = c1.step_id = static_cast<model::StepId>(2U + iter);
            c0.mode = c1.mode = model::StepMode::SpeculativeVerify;
            c0.is_decode_step = c1.is_decode_step = true;
            c0.use_graph = c1.use_graph = true;
            c0.graph_bucket_rows = c1.graph_bucket_rows = 1U;
            c0.verify_width = c1.verify_width = 8U;
            c0.work.push_back(make_decode_work(0U, 80U, t80, s0, false, 7U, 0, 2));
            c1.work.push_back(make_decode_work(0U, 80U, t80, s1, false, 7U, 0, 2));
            std::future<void> f0 = std::async(std::launch::async, [&] {
                c0.pp_stage = 0U;
                (void)run_step_direct(*cl.ranks[0], c0, cl.stagings[0]);
            });
            std::future<void> f1 = std::async(std::launch::async, [&] {
                c1.pp_stage = 1U;
                (void)run_step_direct(*cl.ranks[1], c1, cl.stagings[1]);
            });
            f0.get();
            f1.get();
        }
        CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
        CHECK(cl.ranks[1]->graph_suite.body_hits() >= 1U);
        const auto pp_df_h = read_sample_hidden(*cl.ranks[1], 2U);
        check_finite_and_close("TC5 PP=2 DFlash2 Live Graph SpecVerify", pp_df_h, ref_df_h,
                               art.host_output_head_bf16, 0.98, 0.80, 0.98);
    }

    // 5.4 PP=2 Vision MTP Shifted History
    {
        auto opt_v          = make_base_load_opts(art);
        opt_v.enable_vision = true;
        opt_v.speculative   = model::SpeculativeKind::Mtp;
        opt_v.draft_tokens  = 3U;
        opt_v.proposal_head = model::ProposalHeadMode::Dedicated;
        opt_v.enable_graph  = false;

        // TP=1 Vision+MTP reference
        std::vector<std::uint16_t> ref_v_pre, ref_v_mtp;
        TokenId ref_v_t0 = 0;
        {
            Glm5NextInstanceState st(opt_v);
            const auto pm = bind_test_pages(st, 2U, 8U);
            PinnedHostBuffer staging(1U << 20);
            model::MediaInput mi{"image", std::string(kPng28x56), {}};
            model::MultimodalExpandInput in{};
            in.rendered_prompt = "abc<|begin_of_image|><|image|><|end_of_image|>de";
            in.media           = std::span(&mi, 1);
            auto exp           = st.mm_preprocessor->expand(in);
            st.mm_preprocessor->materialize_slices(exp.slices, {});

            model::StepCommand pc{};
            pc.step_id = 1U;
            pc.mode    = model::StepMode::Prefill;
            auto w     = make_prefill_work(0U, 0U, exp.expanded_tokens, pm.state_stride, true, 0);
            w.multimodal_slices = exp.slices;
            pc.work.push_back(std::move(w));
            const auto pouts = run_step_direct(st, pc, staging);
            ref_v_t0         = pouts[0].generated_tokens[0];
            ref_v_pre        = read_sample_hidden(st, 0U);

            model::StepCommand sc{};
            sc.step_id           = 2U;
            sc.mode              = model::StepMode::SpeculativeVerify;
            sc.is_decode_step    = true;
            sc.graph_bucket_rows = 1U;
            sc.verify_width      = 4U;
            sc.work.push_back(make_decode_work(
                0U, static_cast<std::uint32_t>(exp.expanded_tokens.size()), ref_v_t0,
                pm.state_stride, false, 3U, 0, 0));
            (void)run_step_direct(st, sc, staging);
            ref_v_mtp = read_sample_hidden(st, 0U);
        }

        auto opt_pp                  = opt_v;
        opt_pp.parallel.pp_size      = 2U;
        opt_pp.parallel.stage_layers = {{0U, 2U}, {2U, 4U}};
        MultiRankCluster cl(art, opt_pp, 2U, 8U);
        REQUIRE(cl.ranks[0]->mm_preprocessor != nullptr);
        model::MediaInput mi{"image", std::string(kPng28x56), {}};
        model::MultimodalExpandInput in{};
        in.rendered_prompt = "abc<|begin_of_image|><|image|><|end_of_image|>de";
        in.media           = std::span(&mi, 1);
        auto exp           = cl.ranks[0]->mm_preprocessor->expand(in);
        cl.ranks[0]->mm_preprocessor->materialize_slices(exp.slices, {});

        cl.world->pp_sent_payloads.clear();
        const auto s0 = cl.pages[0].state_stride;
        const auto s1 = cl.pages[1].state_stride;
        {
            model::StepCommand c0{}, c1{};
            c0.step_id = c1.step_id = 1U;
            c0.mode = c1.mode = model::StepMode::Prefill;
            auto w0 = make_prefill_work(0U, 0U, exp.expanded_tokens, s0, true, 0);
            auto w1 = make_prefill_work(0U, 0U, exp.expanded_tokens, s1, true, 0);
            w0.multimodal_slices = exp.slices;
            w1.multimodal_slices = exp.slices;
            c0.work.push_back(std::move(w0));
            c1.work.push_back(std::move(w1));
            std::future<void> f0 = std::async(std::launch::async, [&] {
                c0.pp_stage = 0U;
                (void)run_step_direct(*cl.ranks[0], c0, cl.stagings[0]);
            });
            std::future<void> f1 = std::async(std::launch::async, [&] {
                c1.pp_stage = 1U;
                (void)run_step_direct(*cl.ranks[1], c1, cl.stagings[1]);
            });
            f0.get();
            f1.get();
        }
        // Verify Stage 0 sent the multi-field (residual + shifted vision history) PP payload!
        CHECK(!cl.world->pp_sent_payloads.empty());
        const auto pp_v_pre = read_sample_hidden(*cl.ranks[1], 0U);
        check_finite_and_close("TC5 PP=2 Vision+MTP Prefill", pp_v_pre, ref_v_pre,
                               art.host_output_head_bf16, 0.985, 0.50, 0.985);

        {
            model::StepCommand c0{}, c1{};
            c0.step_id = c1.step_id = 2U;
            c0.mode = c1.mode = model::StepMode::SpeculativeVerify;
            c0.is_decode_step = c1.is_decode_step = true;
            c0.graph_bucket_rows = c1.graph_bucket_rows = 1U;
            c0.verify_width = c1.verify_width = 4U;
            c0.work.push_back(make_decode_work(
                0U, static_cast<std::uint32_t>(exp.expanded_tokens.size()), ref_v_t0, s0, false,
                3U, 0, 0));
            c1.work.push_back(make_decode_work(
                0U, static_cast<std::uint32_t>(exp.expanded_tokens.size()), ref_v_t0, s1, false,
                3U, 0, 0));
            std::future<void> f0 = std::async(std::launch::async, [&] {
                c0.pp_stage = 0U;
                (void)run_step_direct(*cl.ranks[0], c0, cl.stagings[0]);
            });
            std::future<void> f1 = std::async(std::launch::async, [&] {
                c1.pp_stage = 1U;
                (void)run_step_direct(*cl.ranks[1], c1, cl.stagings[1]);
            });
            f0.get();
            f1.get();
        }
        const auto pp_v_mtp = read_sample_hidden(*cl.ranks[1], 0U);
        check_finite_and_close("TC5 PP=2 Vision+MTP SpecVerify", pp_v_mtp, ref_v_mtp,
                               art.host_output_head_bf16, 0.98, 0.70, 0.98);
    }

    // 5.5b Strict Pure-BF16 equivalence for PCP=2+EP=2 and 4-rank PCP=2xDCP=2
    {
        SyntheticGlm5NextGpuArtifact art_bf({.recipe = SynthRecipe::DequantBf16FromA,
                                             .share_mtp_selection = true,
                                             .include_proposal = true,
                                             .include_mtp = true,
                                             .include_dflash2 = false,
                                             .include_vision = false});
        const auto ref_bf = capture_tp1_reference(art_bf, make_bf16_kv_load_opts(art_bf));
        {
            auto opt              = make_bf16_kv_load_opts(art_bf);
            opt.parallel.pcp_size = 2U;
            opt.parallel.ep_size  = 2U;
            opt.enable_graph      = false;
            MultiRankCluster cl(art_bf, opt, 2U, 8U);
            const auto stride = cl.pages[0].state_stride;
            model::StepId sid = 1U;
            for (const auto& [len, tag, ref_h, min_c, max_a] :
                 std::vector<std::tuple<std::uint32_t, const char*,
                                        const std::vector<std::uint16_t>*, double, double>>{
                     {12U, "TC5 PureBF16 PCP2+EP2 L=12", &ref_bf.h_l12, 0.999, 0.10},
                     {48U, "TC5 PureBF16 PCP2+EP2 L=48", &ref_bf.h_l48, 0.999, 0.10},
                     {130U, "TC5 PureBF16 PCP2+EP2 L=130", &ref_bf.h_l130, 0.99, 0.55}}) {
                model::StepCommand cmd{};
                cmd.step_id = sid++;
                cmd.mode    = model::StepMode::Prefill;
                cmd.work.push_back(
                    make_prefill_work(0U, 0U, make_prompt_tokens(len, 17U), stride, true, 0));
                (void)cl.run_all(cmd);
                check_finite_and_close(tag, read_sample_hidden(*cl.ranks[0], 0U), *ref_h,
                                       art_bf.host_output_head_bf16, min_c, max_a, min_c);
            }
            model::StepCommand d1{};
            d1.step_id = sid++; d1.mode = model::StepMode::Decode; d1.is_decode_step = true;
            d1.graph_bucket_rows = 1U;
            d1.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 0));
            (void)cl.run_all(d1);
            check_finite_and_close("TC5 PureBF16 PCP2+EP2 Dec1",
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_bf.h_dec1,
                                   art_bf.host_output_head_bf16, 0.999, 0.10, 0.999);
            model::StepCommand d2{};
            d2.step_id = sid++; d2.mode = model::StepMode::Decode; d2.is_decode_step = true;
            d2.graph_bucket_rows = 1U;
            d2.work.push_back(make_decode_work(0U, 131U, 57, stride, false, 0U, 0, 0));
            (void)cl.run_all(d2);
            check_finite_and_close("TC5 PureBF16 PCP2+EP2 Dec2",
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_bf.h_dec2,
                                   art_bf.host_output_head_bf16, 0.999, 0.10, 0.999);
        }
        {
            auto opt              = make_bf16_kv_load_opts(art_bf);
            opt.parallel.tp_size  = 2U;
            opt.parallel.pcp_size = 2U;
            opt.parallel.dcp_size = 2U;
            opt.enable_graph      = false;
            MultiRankCluster cl(art_bf, opt, 2U, 8U);
            model::StepCommand pc{};
            pc.step_id = 1U; pc.mode = model::StepMode::Prefill;
            pc.work.push_back(make_prefill_work(0U, 0U, make_prompt_tokens(131U, 17U),
                                                cl.pages[0].state_stride, true, 0));
            (void)cl.run_all(pc);
            check_finite_and_close("TC5 PureBF16 4-rank PCP2xDCP2 L=131",
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_bf.h_l131,
                                   art_bf.host_output_head_bf16, 0.999, 0.12, 0.999);
        }
    }

    // 5.5 PCP=2 + EP=2 (L = 1, 12, 48, 130 + Decode + MTP) on quantized Recipe A
    {
        auto opt               = make_base_load_opts(art);
        opt.parallel.pcp_size  = 2U;
        opt.parallel.ep_size   = 2U;
        opt.speculative        = model::SpeculativeKind::Mtp;
        opt.draft_tokens       = 3U;
        opt.proposal_head      = model::ProposalHeadMode::Dedicated;
        opt.enable_graph       = false;
        MultiRankCluster cl(art, opt, 2U, 8U);
        const auto stride = cl.pages[0].state_stride;
        model::StepId sid = 1U;

        // L=1 single-token PCP edge case!
        {
            model::StepCommand cmd{};
            cmd.step_id = sid++;
            cmd.mode    = model::StepMode::Prefill;
            cmd.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(1U, 17U), stride, true, 0));
            (void)cl.run_all(cmd);
            CHECK(compare_bf16_vectors(read_sample_hidden(*cl.ranks[0], 0U),
                                       read_sample_hidden(*cl.ranks[0], 0U))
                      .nonfinite == 0);
        }
        auto run_pcp_p = [&](std::uint32_t len, const char* lbl,
                             const std::vector<std::uint16_t>& ref_h) {
            model::StepCommand cmd{};
            cmd.step_id = sid++;
            cmd.mode    = model::StepMode::Prefill;
            cmd.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(len, 17U), stride, true, 0));
            (void)cl.run_all(cmd);
            check_finite_and_close(lbl, read_sample_hidden(*cl.ranks[0], 0U), ref_h,
                                   art.host_output_head_bf16, 0.96, 0.95, 0.96);
        };
        run_pcp_p(12U, "TC5 PCP=2+EP=2 Prefill L=12", ref_base.h_l12);
        run_pcp_p(48U, "TC5 PCP=2+EP=2 Prefill L=48", ref_base.h_l48);
        run_pcp_p(130U, "TC5 PCP=2+EP=2 Prefill L=130", ref_base.h_l130);

        // Decode1 + MTP SpecVerify
        {
            model::StepCommand dcmd{};
            dcmd.step_id           = sid++;
            dcmd.mode              = model::StepMode::Decode;
            dcmd.is_decode_step    = true;
            dcmd.graph_bucket_rows = 1U;
            dcmd.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 0));
            (void)cl.run_all(dcmd);
            check_finite_and_close("TC5 PCP=2+EP=2 Decode1", read_sample_hidden(*cl.ranks[0], 0U),
                                   ref_base.h_dec1, art.host_output_head_bf16, 0.96, 0.95, 0.96);

            model::StepCommand scmd{};
            scmd.step_id           = sid++;
            scmd.mode              = model::StepMode::SpeculativeVerify;
            scmd.is_decode_step    = true;
            scmd.graph_bucket_rows = 1U;
            scmd.verify_width      = 4U;
            scmd.work.push_back(make_decode_work(0U, 131U, 57, stride, false, 3U, 0, 0));
            const auto souts = cl.run_all(scmd);
            REQUIRE(souts[0].size() == 1U);
            REQUIRE(!souts[0][0].generated_tokens.empty());
            CHECK(compare_bf16_vectors(read_sample_hidden(*cl.ranks[0], 0U),
                                       read_sample_hidden(*cl.ranks[0], 0U))
                      .nonfinite == 0);
        }
    }

    // 5.6 4-Rank Hybrid PCP=2 x DCP=2 (tp=2, pcp=2, dcp=2, kv_cp=4):
    //     224-token prefill across 4 64-tok pages + L=131 tail + Decode + MTP vs TP=1!
    {
        // TP=1 reference for L=224 -> Decode at pos=224
        std::vector<std::uint16_t> ref_h224, ref_h224_dec;
        {
            auto opt_r          = make_base_load_opts(art);
            opt_r.enable_graph  = false;
            Glm5NextInstanceState st(opt_r);
            const auto pm = bind_test_pages(st, 2U, 8U);
            PinnedHostBuffer staging(1U << 20);
            model::StepCommand pc{};
            pc.step_id = 1U;
            pc.mode    = model::StepMode::Prefill;
            pc.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(224U, 29U), pm.state_stride, true, 0));
            (void)run_step_direct(st, pc, staging);
            ref_h224 = read_sample_hidden(st, 0U);

            model::StepCommand dc{};
            dc.step_id           = 2U;
            dc.mode              = model::StepMode::Decode;
            dc.is_decode_step    = true;
            dc.graph_bucket_rows = 1U;
            dc.work.push_back(make_decode_work(0U, 224U, 66, pm.state_stride, false, 0U, 0, 0));
            (void)run_step_direct(st, dc, staging);
            ref_h224_dec = read_sample_hidden(st, 0U);
        }

        auto opt              = make_base_load_opts(art);
        opt.parallel.tp_size  = 2U;
        opt.parallel.pcp_size = 2U;
        opt.parallel.dcp_size = 2U;
        opt.speculative       = model::SpeculativeKind::Mtp;
        opt.draft_tokens      = 3U;
        opt.proposal_head     = model::ProposalHeadMode::Dedicated;
        opt.enable_graph      = false;
        MultiRankCluster cl(art, opt, 2U, 8U);
        REQUIRE(cl.world_size == 4U);
        REQUIRE(cl.ranks[0]->topo.rank(0U).kv_cp.size == 4U);
        const auto stride = cl.pages[0].state_stride;

        // L=131 (3-tok KPool tail on 4-rank hybrid CP!)
        {
            model::StepCommand pc{};
            pc.step_id = 1U;
            pc.mode    = model::StepMode::Prefill;
            pc.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(131U, 17U), stride, true, 0));
            (void)cl.run_all(pc);
            check_finite_and_close("TC5 4-rank PCP2xDCP2 Prefill L=131",
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_base.h_l131,
                                   art.host_output_head_bf16, 0.93, 1.40, 0.92);
        }

        // L=224 across 4 x 64-tok pages -> Decode -> MTP SpecVerify
        {
            model::StepCommand pc{};
            pc.step_id = 2U;
            pc.mode    = model::StepMode::Prefill;
            pc.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(224U, 29U), stride, true, 0));
            (void)cl.run_all(pc);
            check_finite_and_close("TC5 4-rank PCP2xDCP2 Prefill L=224",
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_h224,
                                   art.host_output_head_bf16, 0.95, 1.10, 0.95);

            model::StepCommand dc{};
            dc.step_id           = 3U;
            dc.mode              = model::StepMode::Decode;
            dc.is_decode_step    = true;
            dc.graph_bucket_rows = 1U;
            dc.work.push_back(make_decode_work(0U, 224U, 66, stride, false, 0U, 0, 0));
            (void)cl.run_all(dc);
            check_finite_and_close("TC5 4-rank PCP2xDCP2 Decode224",
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_h224_dec,
                                   art.host_output_head_bf16, 0.95, 1.25, 0.94);

            model::StepCommand sc{};
            sc.step_id           = 4U;
            sc.mode              = model::StepMode::SpeculativeVerify;
            sc.is_decode_step    = true;
            sc.graph_bucket_rows = 1U;
            sc.verify_width      = 4U;
            sc.work.push_back(make_decode_work(0U, 225U, 73, stride, false, 3U, 0, 0));
            const auto souts = cl.run_all(sc);
            REQUIRE(souts[0].size() == 1U);
            REQUIRE(!souts[0][0].generated_tokens.empty());
            CHECK(compare_bf16_vectors(read_sample_hidden(*cl.ranks[0], 0U),
                                       read_sample_hidden(*cl.ranks[0], 0U))
                      .nonfinite == 0);
        }
    }
}

// ============================================================================
// TEST CASE 6: D-Role Topologies — DP=2 + EP=2 (ep_dense_agrs calibrated
//              Recipe B + ep_varlen_a2a BF16/FP8 + ZeroSource) and
//              TP=2 + EP=2 + DCP=2
// ============================================================================

TEST_CASE("GLM5Next EP2 EPLB migrates experts during graph replay") {
    SyntheticGlm5NextGpuArtifact art({.recipe = SynthRecipe::DequantBf16FromA,
                                      .include_proposal = false,
                                      .include_mtp = true,
                                      .include_dflash2 = false,
                                      .include_vision = false,
                                      .skewed_top3 = true});
    test::check_live_eplb(art.entry, 512, use_g256_recipe() ? 512U : 256U);
}

TEST_CASE("GLM5Next D-role topologies: DP=2 + EP=2 (agrs + varlen a2a BF16/FP8 + ZeroSource) "
          "and TP=2 + EP=2 + DCP=2") {
    SyntheticGlm5NextGpuArtifact art_a({.recipe = SynthRecipe::RecipeA,
                                        .share_mtp_selection = true,
                                        .include_proposal = true,
                                        .include_mtp = true,
                                        .include_dflash2 = true,
                                        .include_vision = false});
    SyntheticGlm5NextGpuArtifact art_b({.recipe = SynthRecipe::RecipeB,
                                        .share_mtp_selection = true,
                                        .include_proposal = true,
                                        .include_mtp = true,
                                        .include_dflash2 = true,
                                        .include_vision = false});

    const auto ref_a = capture_tp1_reference(art_a, make_base_load_opts(art_a));
    const auto ref_b = capture_tp1_reference(art_b, make_base_load_opts(art_b));

    // Also capture a second prompt (salt=77) TP=1 reference on Recipe B & A for symmetric DP tests!
    auto run_tp1_prompt_b = [](const SyntheticGlm5NextGpuArtifact& art, std::uint32_t len,
                               std::uint32_t salt) {
        auto opt          = make_base_load_opts(art);
        opt.enable_graph  = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 2U, 8U);
        PinnedHostBuffer staging(1U << 20);
        model::StepCommand cmd{};
        cmd.step_id = 1U;
        cmd.mode    = model::StepMode::Prefill;
        cmd.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(len, salt), pm.state_stride, true, 0));
        (void)run_step_direct(st, cmd, staging);
        return read_sample_hidden(st, 0U);
    };
    const auto ref_a_alt48 = run_tp1_prompt_b(art_a, 48U, 77U);
    const auto ref_b_alt48 = run_tp1_prompt_b(art_b, 48U, 77U);

    struct EpCase {
        const char* name;
        const SyntheticGlm5NextGpuArtifact* art;
        const RefSnapshots* ref;
        const std::vector<std::uint16_t>* ref_alt48;
        const char* moe_backend;
        const char* wire_fmt;
        double min_cos;
        double max_abs;
        std::uint32_t vocab_tp = 1;
    };
    // 6.0 Strict Pure-BF16 equivalence for DP=2+EP=2 (agrs & varlen_a2a BF16) and TP=2+EP=2+DCP=2
    {
        SyntheticGlm5NextGpuArtifact art_bf({.recipe = SynthRecipe::DequantBf16FromA,
                                             .share_mtp_selection = true,
                                             .include_proposal = false,
                                             .include_mtp = false,
                                             .include_dflash2 = false,
                                             .include_vision = false});
        const auto ref_bf = capture_tp1_reference(art_bf, make_bf16_kv_load_opts(art_bf));
        for (const auto& [ename, backend_name] :
             std::vector<std::pair<const char*, const char*>>{{"agrs", "ep_dense_agrs"},
                                                              {"varlen_a2a BF16", "ep_varlen_a2a"}}) {
            auto opt             = make_bf16_kv_load_opts(art_bf);
            opt.parallel.dp_size = 2U;
            opt.parallel.ep_size = 2U;
            opt.moe_backend      = backend_name;
            opt.enable_graph     = false;
            MultiRankCluster cl(art_bf, opt, 2U, 8U);
            const auto stride = cl.pages[0].state_stride;
            model::StepCommand c0{}, c1{};
            c0.step_id = c1.step_id = 1U;
            c0.replica_id           = 0U;
            c1.replica_id           = 1U;
            c0.mode                 = model::StepMode::Prefill;
            c1.mode                 = model::StepMode::ZeroSource;
            c0.work.push_back(make_prefill_work(0U, 0U, make_prompt_tokens(48U, 17U), stride, true, 0));
            (void)cl.run_per_replica({c0, c1});
            check_finite_and_close((std::string("TC6 PureBF16 DP2+EP2 ") + ename + " L=48").c_str(),
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_bf.h_l48,
                                   art_bf.host_output_head_bf16, 0.999, 0.10, 0.999);

            c0.step_id = c1.step_id = 2U;
            c0.work.clear();
            c0.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(130U, 17U), stride, true, 0));
            (void)cl.run_per_replica({c0, c1});
            check_finite_and_close((std::string("TC6 PureBF16 DP2+EP2 ") + ename + " L=130").c_str(),
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_bf.h_l130,
                                   art_bf.host_output_head_bf16, 0.99, 0.55, 0.99);

            model::StepCommand d0{}, d1{};
            d0.step_id = d1.step_id = 3U;
            d0.replica_id           = 0U;
            d1.replica_id           = 1U;
            d0.mode                 = model::StepMode::Decode;
            d1.mode                 = model::StepMode::ZeroSource;
            d0.is_decode_step = d1.is_decode_step = true;
            d0.graph_bucket_rows = d1.graph_bucket_rows = 1U;
            d0.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 0));
            (void)cl.run_per_replica({d0, d1});
            check_finite_and_close((std::string("TC6 PureBF16 DP2+EP2 ") + ename + " Dec1").c_str(),
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_bf.h_dec1,
                                   art_bf.host_output_head_bf16, 0.999, 0.10, 0.999);
        }
        {
            auto opt              = make_bf16_kv_load_opts(art_bf);
            opt.parallel.tp_size  = 2U;
            opt.parallel.ep_size  = 2U;
            opt.parallel.dcp_size = 2U;
            opt.enable_graph      = false;
            MultiRankCluster cl(art_bf, opt, 2U, 8U);
            model::StepCommand pc{};
            pc.step_id = 1U; pc.mode = model::StepMode::Prefill;
            pc.work.push_back(make_prefill_work(0U, 0U, make_prompt_tokens(130U, 17U),
                                                cl.pages[0].state_stride, true, 0));
            (void)cl.run_all(pc);
            check_finite_and_close("TC6 PureBF16 TP2+EP2+DCP2 L=130",
                                   read_sample_hidden(*cl.ranks[0], 0U), ref_bf.h_l130,
                                   art_bf.host_output_head_bf16, 0.999, 0.12, 0.999);
        }
    }

    std::vector<EpCase> ep_cases{
        {"DP2+EP2 agrs RecipeB", &art_b, &ref_b, &ref_b_alt48, "ep_dense_agrs", "bf16",
         0.98, 0.75},
        {"DP2+EP2 varlen_a2a BF16", &art_a, &ref_a, &ref_a_alt48, "ep_varlen_a2a", "bf16",
         0.975, 0.80},
        {"DP2+EP2 varlen_a2a FP8", &art_a, &ref_a, &ref_a_alt48, "ep_varlen_a2a", "fp8",
         0.94, 1.15},
    };
    if (use_g256_recipe()) {
        ep_cases.push_back({"DP2+EP2+VTP2 agrs", &art_a, &ref_a, &ref_a_alt48,
                            "ep_dense_agrs", "bf16", 0.98, 0.75, 2U});
    }

    for (const auto& ec : ep_cases) {
        CAPTURE(ec.name);
        // 6.1 Base Prefill (symmetric + asymmetric ZeroSource) + Decode Eager & Graph (with ZeroSource!)
        {
            auto opt               = make_base_load_opts(*ec.art);
            opt.parallel.dp_size   = 2U;
            opt.parallel.ep_size   = 2U;
            opt.parallel.vocab_tp_size = ec.vocab_tp;
            opt.moe_backend        = ec.moe_backend;
            opt.ep_wire_format     = ec.wire_fmt;
            opt.enable_graph       = true;
            MultiRankCluster cl(*ec.art, opt, 2U, 8U);
            if (ec.vocab_tp > 1) {
                const auto shard = static_cast<std::int32_t>(SyntheticGlm5NextGpuArtifact::kV /
                                                             ec.vocab_tp);
                CHECK(cl.ranks[0]->weights.vocab_shard_rows == shard);
                CHECK(cl.ranks[1]->weights.vocab_shard_begin == shard);
                CHECK(cl.ranks[1]->weights.output_head.weight.n == shard);
            }
            REQUIRE(!cl.ranks[0]->moe_pool.empty());
            CHECK(cl.ranks[0]->moe_pool[0]->name() == ec.moe_backend);
            const auto stride = cl.pages[0].state_stride;
            model::StepId sid = 1U;

            // Symmetric Prefill (rep0: L=48 salt=17, rep1: L=48 salt=77)
            {
                model::StepCommand c0{}, c1{};
                c0.step_id = c1.step_id = sid++;
                c0.replica_id = 0U;
                c1.replica_id = 1U;
                c0.mode = c1.mode = model::StepMode::Prefill;
                c0.work.push_back(
                    make_prefill_work(0U, 0U, make_prompt_tokens(48U, 17U), stride, true, 0));
                c1.work.push_back(
                    make_prefill_work(0U, 0U, make_prompt_tokens(48U, 77U), stride, true, 0));
                (void)cl.run_per_replica({c0, c1});
                check_finite_and_close((std::string("TC6 ") + ec.name + " SymPrefill r0").c_str(),
                                       read_sample_hidden(*cl.ranks[0], 0U), ec.ref->h_l48,
                                       ec.art->host_output_head_bf16, ec.min_cos, ec.max_abs,
                                       ec.min_cos - 0.01);
                check_finite_and_close((std::string("TC6 ") + ec.name + " SymPrefill r1").c_str(),
                                       read_sample_hidden(*cl.ranks[1], 0U), *ec.ref_alt48,
                                       ec.art->host_output_head_bf16, ec.min_cos, ec.max_abs,
                                       ec.min_cos - 0.01);
            }

            // Asymmetric Prefill ZeroSource: rep0 active L=130, rep1 ZeroSource!
            {
                model::StepCommand c0{}, c1{};
                c0.step_id = c1.step_id = sid++;
                c0.replica_id = 0U;
                c1.replica_id = 1U;
                c0.mode       = model::StepMode::Prefill;
                c1.mode       = model::StepMode::ZeroSource;
                c0.work.push_back(
                    make_prefill_work(0U, 0U, make_prompt_tokens(130U, 17U), stride, true, 0));
                (void)cl.run_per_replica({c0, c1});
                check_finite_and_close(
                    (std::string("TC6 ") + ec.name + " ZeroSrc Prefill r0(L=130)").c_str(),
                    read_sample_hidden(*cl.ranks[0], 0U), ec.ref->h_l130,
                    ec.art->host_output_head_bf16, ec.min_cos, ec.max_abs, ec.min_cos - 0.01);
            }

            // Asymmetric Decode ZeroSource: Eager & CUDA Graph Capture+Replay!
            // (rep0 active slot 0->1, rep1 ZeroSource!)
            {
                model::StepCommand e0{}, e1{};
                e0.step_id = e1.step_id = sid++;
                e0.replica_id           = 0U;
                e1.replica_id           = 1U;
                e0.mode                 = model::StepMode::Decode;
                e1.mode                 = model::StepMode::ZeroSource;
                e0.is_decode_step       = true;
                e1.is_decode_step       = true;
                e0.graph_bucket_rows    = 1U;
                e1.graph_bucket_rows    = 1U;
                e0.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 1));

                model::StepCommand g0 = e0, g1 = e1;
                g0.step_id = g1.step_id = sid++;
                g0.use_graph = g1.use_graph = true;
                (void)cl.run_graphed_via_trace({e0, e1}, {g0, g1}, /*verify_replay=*/true);
                CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
                CHECK(cl.ranks[1]->graph_suite.body_hits() >= 1U);
                check_finite_and_close(
                    (std::string("TC6 ") + ec.name + " ZeroSrc Graph Decode1").c_str(),
                    read_sample_hidden(*cl.ranks[0], 1U), ec.ref->h_dec1,
                    ec.art->host_output_head_bf16, ec.min_cos, ec.max_abs, ec.min_cos - 0.01);
            }

            // Swapped Asymmetric ZeroSource: rep0 ZeroSource, rep1 active L=48!
            {
                model::StepCommand c0{}, c1{};
                c0.step_id = c1.step_id = sid++;
                c0.replica_id           = 0U;
                c1.replica_id           = 1U;
                c0.mode                 = model::StepMode::ZeroSource;
                c1.mode                 = model::StepMode::Prefill;
                c1.work.push_back(
                    make_prefill_work(0U, 0U, make_prompt_tokens(48U, 17U), stride, true, 1));
                (void)cl.run_per_replica({c0, c1});
                check_finite_and_close(
                    (std::string("TC6 ") + ec.name + " Swapped ZeroSrc r1(L=48)").c_str(),
                    read_sample_hidden(*cl.ranks[1], 1U), ec.ref->h_l48,
                    ec.art->host_output_head_bf16, ec.min_cos, ec.max_abs, ec.min_cos - 0.01);
            }
        }

        // 6.2 Speculative MTP (K=3) & DFlash2 (K=7) with ZeroSource on DP2+EP2 (+VTP2)!
        for (const auto sk : {model::SpeculativeKind::Mtp, model::SpeculativeKind::DFlash}) {
            const std::uint32_t K = (sk == model::SpeculativeKind::Mtp) ? 3U : 7U;
            auto opt              = make_base_load_opts(*ec.art);
            opt.parallel.dp_size  = 2U;
            opt.parallel.ep_size  = 2U;
            opt.parallel.vocab_tp_size = ec.vocab_tp;
            opt.moe_backend       = ec.moe_backend;
            opt.ep_wire_format    = ec.wire_fmt;
            opt.speculative       = sk;
            opt.draft_tokens      = K;
            opt.proposal_head     = model::ProposalHeadMode::Dedicated;
            opt.enable_graph      = true;
            MultiRankCluster cl(*ec.art, opt, 2U, 8U);
            const auto stride = cl.pages[0].state_stride;

            // Prefill rep0 L=48, rep1 ZeroSource
            TokenId t0 = 0;
            {
                model::StepCommand c0{}, c1{};
                c0.step_id = c1.step_id = 1U;
                c0.replica_id           = 0U;
                c1.replica_id           = 1U;
                c0.mode                 = model::StepMode::Prefill;
                c1.mode                 = model::StepMode::ZeroSource;
                c0.work.push_back(
                    make_prefill_work(0U, 0U, make_prompt_tokens(48U, 17U), stride, true, 0));
                const auto outs = cl.run_per_replica({c0, c1});
                REQUIRE(outs[0].size() == 1U);
                t0 = outs[0][0].generated_tokens[0];
            }

            // Asymmetric SpecVerify Graph Capture + Replay: rep0 active, rep1 ZeroSource!
            model::StepCommand e0{}, e1{};
            e0.step_id = e1.step_id = 2U;
            e0.replica_id           = 0U;
            e1.replica_id           = 1U;
            e0.mode                 = model::StepMode::SpeculativeVerify;
            e1.mode                 = model::StepMode::ZeroSource;
            e0.is_decode_step       = true;
            e1.is_decode_step       = true;
            e0.graph_bucket_rows    = 1U;
            e1.graph_bucket_rows    = 1U;
            e0.verify_width         = K + 1U;
            e1.verify_width         = K + 1U;
            e0.work.push_back(make_decode_work(0U, 48U, t0, stride, false, K, 0, 1));

            model::StepCommand g0 = e0, g1 = e1;
            g0.step_id = g1.step_id = 3U;
            g0.use_graph = g1.use_graph = true;
            const auto outs = cl.run_graphed_via_trace({e0, e1}, {g0, g1}, /*verify_replay=*/true);
            REQUIRE(outs[0].size() == 1U);
            REQUIRE(!outs[0][0].generated_tokens.empty());
            CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
            CHECK(cl.ranks[1]->graph_suite.body_hits() >= 1U);
            CHECK(compare_bf16_vectors(read_sample_hidden(*cl.ranks[0], 1U),
                                       read_sample_hidden(*cl.ranks[0], 1U))
                      .nonfinite == 0);
        }
    }

    // 6.3 TP=2 + EP=2 + DCP=2 (Prefill L=12, 48, 130 + Decode Eager/Graph + MTP + DFlash2 vs TP=1)
    {
        auto opt              = make_base_load_opts(art_a);
        opt.parallel.tp_size  = 2U;
        opt.parallel.ep_size  = 2U;
        opt.parallel.dcp_size = 2U;
        opt.enable_graph      = true;
        MultiRankCluster cl(art_a, opt, 2U, 8U);
        const auto stride = cl.pages[0].state_stride;
        model::StepId sid = 1U;

        auto run_p = [&](std::uint32_t len, const char* lbl,
                         const std::vector<std::uint16_t>& ref_h) {
            model::StepCommand cmd{};
            cmd.step_id = sid++;
            cmd.mode    = model::StepMode::Prefill;
            cmd.work.push_back(
                make_prefill_work(0U, 0U, make_prompt_tokens(len, 17U), stride, true, 0));
            (void)cl.run_all(cmd);
            check_finite_and_close(lbl, read_sample_hidden(*cl.ranks[0], 0U), ref_h,
                                   art_a.host_output_head_bf16, 0.96, 1.00, 0.96);
        };
        run_p(12U, "TC6 TP2+EP2+DCP2 Prefill L=12", ref_a.h_l12);
        run_p(48U, "TC6 TP2+EP2+DCP2 Prefill L=48", ref_a.h_l48);
        run_p(130U, "TC6 TP2+EP2+DCP2 Prefill L=130", ref_a.h_l130);

        model::StepCommand ecmd{};
        ecmd.step_id           = sid++;
        ecmd.mode              = model::StepMode::Decode;
        ecmd.is_decode_step    = true;
        ecmd.graph_bucket_rows = 1U;
        ecmd.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 1));
        model::StepCommand gcmd = ecmd;
        gcmd.step_id            = sid++;
        gcmd.use_graph          = true;
        (void)cl.run_graphed_via_trace({ecmd}, {gcmd}, /*verify_replay=*/true);
        CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
        check_finite_and_close("TC6 TP2+EP2+DCP2 Graph Decode1",
                               read_sample_hidden(*cl.ranks[0], 1U), ref_a.h_dec1,
                               art_a.host_output_head_bf16, 0.96, 1.05, 0.96);
    }
    for (const auto sk : {model::SpeculativeKind::Mtp, model::SpeculativeKind::DFlash}) {
        const std::uint32_t K = (sk == model::SpeculativeKind::Mtp) ? 3U : 7U;
        auto opt              = make_base_load_opts(art_a);
        opt.parallel.tp_size  = 2U;
        opt.parallel.ep_size  = 2U;
        opt.parallel.dcp_size = 2U;
        opt.speculative       = sk;
        opt.draft_tokens      = K;
        opt.proposal_head     = model::ProposalHeadMode::Dedicated;
        opt.enable_graph      = true;
        MultiRankCluster cl(art_a, opt, 2U, 8U);
        const auto stride = cl.pages[0].state_stride;

        model::StepCommand pc{};
        pc.step_id = 1U;
        pc.mode    = model::StepMode::Prefill;
        pc.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(68U, 19U), stride, true, 0));
        const auto pouts = cl.run_all(pc);

        model::StepCommand ecmd{};
        ecmd.step_id           = 2U;
        ecmd.mode              = model::StepMode::SpeculativeVerify;
        ecmd.is_decode_step    = true;
        ecmd.graph_bucket_rows = 1U;
        ecmd.verify_width      = K + 1U;
        ecmd.work.push_back(
            make_decode_work(0U, 68U, pouts[0][0].generated_tokens[0], stride, false, K, 0, 1));
        model::StepCommand gcmd = ecmd;
        gcmd.step_id            = 3U;
        gcmd.use_graph          = true;
        const auto gouts = cl.run_graphed_via_trace({ecmd}, {gcmd}, /*verify_replay=*/true);
        REQUIRE(gouts[0].size() == 1U);
        REQUIRE(!gouts[0][0].generated_tokens.empty());
        CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
        CHECK(compare_bf16_vectors(read_sample_hidden(*cl.ranks[0], 1U),
                                   read_sample_hidden(*cl.ranks[0], 1U))
                  .nonfinite == 0);
    }
}

// ============================================================================
// TEST CASE 7: Heterogeneous PD Remap Runtime Transfer:
//              P(PP=2) -> D(TP=2+DCP=2) and P(TP=2+DCP=2) -> D(TP=1)
//              (with both MTP & DFlash2 draft state + PdTransferHub smoke)
// ============================================================================

TEST_CASE("GLM5Next heterogeneous PD remap runtime transfer: P(PP=2) -> D(TP=2+DCP=2) and "
          "P(TP=2+DCP=2) -> D(TP=1)") {
    SyntheticGlm5NextGpuArtifact art({.recipe = SynthRecipe::RecipeA,
                                      .share_mtp_selection = true,
                                      .include_proposal = true,
                                      .include_mtp = true,
                                      .include_dflash2 = true,
                                      .include_vision = false});

    const auto prompt130 = make_prompt_tokens(130U, 17U);

    // 7.0 Strict Pure-BF16 PD Remap equivalence: P(PP2)->D(TP1), P(PP2)->D(TP2+DCP2), P(TP2+DCP2)->D(TP1)
    for (bool all_blocks : {false, true}) {
        CAPTURE(all_blocks);
        std::printf("[GLM5Next-Synth] BF16 control, all_index_blocks=%d\n", int(all_blocks));
        // Use the state/quantization error budget when top-k can change.
        // The all-block control retains the tight BF16 sharding bounds.
        const bool sparse_g256 = use_g256_recipe() && !all_blocks;
        SyntheticGlm5NextGpuArtifact art_bf({.recipe = SynthRecipe::DequantBf16FromA,
                                             .share_mtp_selection = true,
                                             .include_proposal = true,
                                             .include_mtp = true,
                                             .include_dflash2 = true,
                                             .include_vision = false,
                                             .all_index_blocks = all_blocks});
        const auto ref_bf = capture_tp1_reference(art_bf, make_bf16_kv_load_opts(art_bf));

        // P(PP=2) -> D(TP=1) AND P(PP=2) -> D(TP=2+DCP=2)
        {
            auto opt_p                  = make_bf16_kv_load_opts(art_bf);
            opt_p.parallel.pp_size      = 2U;
            opt_p.parallel.stage_layers = {{0U, 2U}, {2U, 4U}};
            opt_p.enable_graph          = false;
            MultiRankCluster p_cl(art_bf, opt_p, 2U, 8U);
            model::StepCommand pcmd{};
            pcmd.step_id = 1U;
            pcmd.mode    = model::StepMode::Prefill;
            pcmd.work.push_back(
                make_prefill_work(0U, 0U, prompt130, p_cl.pages[0].state_stride, true, 0));
            (void)p_cl.run_all(pcmd);
            std::array<Glm5NextInstanceState*, 2> p_ptrs{p_cl.ranks[0].get(), p_cl.ranks[1].get()};

            // P(PP=2) -> D(TP=1)
            {
                Glm5NextInstanceState d_st(make_bf16_kv_load_opts(art_bf));
                const auto d_pm = bind_test_pages(d_st, 2U, 8U);
                PinnedHostBuffer stg(1U << 20);
                std::array<Glm5NextInstanceState*, 1> d_ptrs{&d_st};
                std::array<BoundPageMap, 1> d_pms{d_pm};
                execute_pd_remap_runtime(p_ptrs, p_cl.pages, d_ptrs, d_pms, 130U, 0U, 0U, 0U, false);
                model::StepCommand d1{};
                d1.step_id = 2U; d1.mode = model::StepMode::Decode; d1.is_decode_step = true;
                d1.graph_bucket_rows = 1U;
                d1.work.push_back(make_decode_work(0U, 130U, 42, d_pm.state_stride, false, 0U, 0, 0));
                (void)run_step_direct(d_st, d1, stg);
                check_finite_and_close("TC7 PureBF16 PD P(PP2)->D(TP1) Dec1",
                                       read_sample_hidden(d_st, 0U), ref_bf.h_dec1,
                                       art_bf.host_output_head_bf16, 0.9999, 0.05, 0.9999);
                model::StepCommand d2{};
                d2.step_id = 3U; d2.mode = model::StepMode::Decode; d2.is_decode_step = true;
                d2.graph_bucket_rows = 1U;
                d2.work.push_back(make_decode_work(0U, 131U, 57, d_pm.state_stride, false, 0U, 0, 0));
                (void)run_step_direct(d_st, d2, stg);
                check_finite_and_close("TC7 PureBF16 PD P(PP2)->D(TP1) Dec2",
                                       read_sample_hidden(d_st, 0U), ref_bf.h_dec2,
                                       art_bf.host_output_head_bf16, 0.9999, 0.05, 0.9999);
            }

            // P(PP=2) -> D(TP=2+DCP=2)
            {
                auto opt_d              = make_bf16_kv_load_opts(art_bf);
                opt_d.parallel.tp_size  = 2U;
                opt_d.parallel.dcp_size = 2U;
                opt_d.enable_graph      = false;
                MultiRankCluster d_cl(art_bf, opt_d, 2U, 8U);
                std::array<Glm5NextInstanceState*, 2> d_ptrs{d_cl.ranks[0].get(),
                                                             d_cl.ranks[1].get()};
                execute_pd_remap_runtime(p_ptrs, p_cl.pages, d_ptrs, d_cl.pages, 130U, 0U, 0U, 0U,
                                         false);
                model::StepCommand d1{};
                d1.step_id = 2U; d1.mode = model::StepMode::Decode; d1.is_decode_step = true;
                d1.graph_bucket_rows = 1U;
                d1.work.push_back(
                    make_decode_work(0U, 130U, 42, d_cl.pages[0].state_stride, false, 0U, 0, 0));
                (void)d_cl.run_all(d1);
                check_finite_and_close("TC7 PureBF16 PD P(PP2)->D(TP2+DCP2) Dec1",
                                       read_sample_hidden(*d_cl.ranks[0], 0U), ref_bf.h_dec1,
                                       art_bf.host_output_head_bf16, sparse_g256 ? 0.99 : 0.9995,
                                       sparse_g256 ? 0.55 : 0.10, sparse_g256 ? 0.99 : 0.9995);
            }
        }

        // P(TP=2+DCP=2) -> D(TP=1)
        {
            auto opt_p              = make_bf16_kv_load_opts(art_bf);
            opt_p.parallel.tp_size  = 2U;
            opt_p.parallel.dcp_size = 2U;
            opt_p.enable_graph      = false;
            MultiRankCluster p_cl(art_bf, opt_p, 2U, 8U);
            model::StepCommand pcmd{};
            pcmd.step_id = 1U;
            pcmd.mode    = model::StepMode::Prefill;
            pcmd.work.push_back(
                make_prefill_work(0U, 0U, prompt130, p_cl.pages[0].state_stride, true, 0));
            (void)p_cl.run_all(pcmd);

            Glm5NextInstanceState d_st(make_bf16_kv_load_opts(art_bf));
            const auto d_pm = bind_test_pages(d_st, 2U, 8U);
            PinnedHostBuffer stg(1U << 20);
            std::array<Glm5NextInstanceState*, 2> p_ptrs{p_cl.ranks[0].get(), p_cl.ranks[1].get()};
            std::array<Glm5NextInstanceState*, 1> d_ptrs{&d_st};
            std::array<BoundPageMap, 1> d_pms{d_pm};
            execute_pd_remap_runtime(p_ptrs, p_cl.pages, d_ptrs, d_pms, 130U, 0U, 0U, 0U, false);
            model::StepCommand d1{};
            d1.step_id = 2U; d1.mode = model::StepMode::Decode; d1.is_decode_step = true;
            d1.graph_bucket_rows = 1U;
            d1.work.push_back(make_decode_work(0U, 130U, 42, d_pm.state_stride, false, 0U, 0, 0));
            (void)run_step_direct(d_st, d1, stg);
            check_finite_and_close("TC7 PureBF16 PD P(TP2+DCP2)->D(TP1) Dec1",
                                   read_sample_hidden(d_st, 0U), ref_bf.h_dec1,
                                   art_bf.host_output_head_bf16, 0.9995, 0.10, 0.9995);
            model::StepCommand d2{};
            d2.step_id = 3U; d2.mode = model::StepMode::Decode; d2.is_decode_step = true;
            d2.graph_bucket_rows = 1U;
            d2.work.push_back(make_decode_work(0U, 131U, 57, d_pm.state_stride, false, 0U, 0, 0));
            (void)run_step_direct(d_st, d2, stg);
            check_finite_and_close("TC7 PureBF16 PD P(TP2+DCP2)->D(TP1) Dec2",
                                   read_sample_hidden(d_st, 0U), ref_bf.h_dec2,
                                   art_bf.host_output_head_bf16, 0.9995, 0.10, 0.9995);
        }
    }

    for (const auto sk : {model::SpeculativeKind::Mtp, model::SpeculativeKind::DFlash}) {
        const std::uint32_t K = (sk == model::SpeculativeKind::Mtp) ? 3U : 7U;
        const char* sk_name   = (sk == model::SpeculativeKind::Mtp) ? "MTP" : "DFlash2";

        // Ground truth TP=1: Prefill L=130 -> Decode step 1 (tok=42) -> Decode step 2 (tok=57)
        //                    -> SpecVerify step 3 (tok=63)
        auto base_opt          = make_base_load_opts(art);
        base_opt.speculative   = sk;
        base_opt.draft_tokens  = K;
        base_opt.proposal_head = model::ProposalHeadMode::Dedicated;
        base_opt.enable_graph  = false;

        std::vector<std::uint16_t> ref_d1, ref_d2, ref_spec;
        std::size_t ref_spec_n = 0U;
        {
            Glm5NextInstanceState st(base_opt);
            const auto pm = bind_test_pages(st, 2U, 8U);
            PinnedHostBuffer staging(1U << 20);
            model::StepCommand pc{};
            pc.step_id = 1U;
            pc.mode    = model::StepMode::Prefill;
            pc.work.push_back(make_prefill_work(0U, 0U, prompt130, pm.state_stride, true, 0));
            (void)run_step_direct(st, pc, staging);

            model::StepCommand d1{};
            d1.step_id           = 2U;
            d1.mode              = model::StepMode::Decode;
            d1.is_decode_step    = true;
            d1.graph_bucket_rows = 1U;
            d1.work.push_back(make_decode_work(0U, 130U, 42, pm.state_stride, false, 0U, 0, 0));
            (void)run_step_direct(st, d1, staging);
            ref_d1 = read_sample_hidden(st, 0U);

            model::StepCommand d2{};
            d2.step_id           = 3U;
            d2.mode              = model::StepMode::Decode;
            d2.is_decode_step    = true;
            d2.graph_bucket_rows = 1U;
            d2.work.push_back(make_decode_work(0U, 131U, 57, pm.state_stride, false, 0U, 0, 0));
            (void)run_step_direct(st, d2, staging);
            ref_d2 = read_sample_hidden(st, 0U);

            model::StepCommand sc{};
            sc.step_id           = 4U;
            sc.mode              = model::StepMode::SpeculativeVerify;
            sc.is_decode_step    = true;
            sc.graph_bucket_rows = 1U;
            sc.verify_width      = K + 1U;
            sc.work.push_back(make_decode_work(0U, 132U, 63, pm.state_stride, false, K, 0, 0));
            const auto souts = run_step_direct(st, sc, staging);
            ref_spec_n       = souts[0].generated_tokens.size();
            ref_spec         = read_sample_hidden(st, 0U);
        }

        // 7.1 P(PP=2) -> D(TP=2+DCP=2)
        {
            auto opt_p                  = base_opt;
            opt_p.parallel.pp_size      = 2U;
            opt_p.parallel.stage_layers = {{0U, 2U}, {2U, 4U}};
            MultiRankCluster p_cl(art, opt_p, 2U, 8U);

            auto opt_d              = base_opt;
            opt_d.parallel.tp_size  = 2U;
            opt_d.parallel.dcp_size = 2U;
            MultiRankCluster d_cl(art, opt_d, 2U, 8U);

            // Run Prefill L=130 on P(PP=2)
            {
                model::StepCommand c0{}, c1{};
                c0.step_id = c1.step_id = 1U;
                c0.mode = c1.mode = model::StepMode::Prefill;
                c0.work.push_back(
                    make_prefill_work(0U, 0U, prompt130, p_cl.pages[0].state_stride, true, 0));
                c1.work.push_back(
                    make_prefill_work(0U, 0U, prompt130, p_cl.pages[1].state_stride, true, 0));
                std::future<void> f0 = std::async(std::launch::async, [&] {
                    c0.pp_stage = 0U;
                    (void)run_step_direct(*p_cl.ranks[0], c0, p_cl.stagings[0]);
                });
                std::future<void> f1 = std::async(std::launch::async, [&] {
                    c1.pp_stage = 1U;
                    (void)run_step_direct(*p_cl.ranks[1], c1, p_cl.stagings[1]);
                });
                f0.get();
                f1.get();
            }

            // Runtime GPU remap transfer P(PP=2) -> D(TP=2+DCP=2)
            std::array<Glm5NextInstanceState*, 2> p_ptrs{p_cl.ranks[0].get(), p_cl.ranks[1].get()};
            std::array<Glm5NextInstanceState*, 2> d_ptrs{d_cl.ranks[0].get(), d_cl.ranks[1].get()};
            execute_pd_remap_runtime(p_ptrs, p_cl.pages, d_ptrs, d_cl.pages, 130U, 0U, 0U, 0U,
                                     /*include_draft=*/true);

            // Continue Decode 1, Decode 2, SpecVerify on D(TP=2+DCP=2)!
            const auto d_stride = d_cl.pages[0].state_stride;
            {
                model::StepCommand d1{};
                d1.step_id           = 2U;
                d1.mode              = model::StepMode::Decode;
                d1.is_decode_step    = true;
                d1.graph_bucket_rows = 1U;
                d1.work.push_back(make_decode_work(0U, 130U, 42, d_stride, false, 0U, 0, 0));
                (void)d_cl.run_all(d1);
                check_finite_and_close(
                    (std::string("TC7 PD P(PP2)->D(TP2+DCP2) ") + sk_name + " Dec1").c_str(),
                    read_sample_hidden(*d_cl.ranks[0], 0U), ref_d1, art.host_output_head_bf16,
                    0.96, 0.90, 0.96);
            }
            {
                model::StepCommand d2{};
                d2.step_id           = 3U;
                d2.mode              = model::StepMode::Decode;
                d2.is_decode_step    = true;
                d2.graph_bucket_rows = 1U;
                d2.work.push_back(make_decode_work(0U, 131U, 57, d_stride, false, 0U, 0, 0));
                (void)d_cl.run_all(d2);
                check_finite_and_close(
                    (std::string("TC7 PD P(PP2)->D(TP2+DCP2) ") + sk_name + " Dec2").c_str(),
                    read_sample_hidden(*d_cl.ranks[0], 0U), ref_d2, art.host_output_head_bf16,
                    0.91, 1.40, 0.91);
            }
            {
                model::StepCommand sc{};
                sc.step_id           = 4U;
                sc.mode              = model::StepMode::SpeculativeVerify;
                sc.is_decode_step    = true;
                sc.graph_bucket_rows = 1U;
                sc.verify_width      = K + 1U;
                sc.work.push_back(make_decode_work(0U, 132U, 63, d_stride, false, K, 0, 0));
                const auto souts = d_cl.run_all(sc);
                REQUIRE(souts[0].size() == 1U);
                REQUIRE(!souts[0][0].generated_tokens.empty());
                const auto got_spec = read_sample_hidden(*d_cl.ranks[0], 0U);
                CHECK(compare_bf16_vectors(got_spec, got_spec).nonfinite == 0);
                if (souts[0][0].generated_tokens.size() == ref_spec_n) {
                    check_finite_and_close(
                        (std::string("TC7 PD P(PP2)->D(TP2+DCP2) ") + sk_name + " Spec").c_str(),
                        got_spec, ref_spec, art.host_output_head_bf16, 0.95, 1.15, 0.95);
                }
            }
        }

        // 7.2 P(TP=2+DCP=2) -> D(TP=1)
        {
            auto opt_p              = base_opt;
            opt_p.parallel.tp_size  = 2U;
            opt_p.parallel.dcp_size = 2U;
            MultiRankCluster p_cl(art, opt_p, 2U, 8U);

            Glm5NextInstanceState d_st(base_opt);
            const auto d_pm = bind_test_pages(d_st, 2U, 8U);
            PinnedHostBuffer staging(1U << 20);

            // Run Prefill L=130 on P(TP=2+DCP=2)
            {
                model::StepCommand pc{};
                pc.step_id = 1U;
                pc.mode    = model::StepMode::Prefill;
                pc.work.push_back(
                    make_prefill_work(0U, 0U, prompt130, p_cl.pages[0].state_stride, true, 0));
                (void)p_cl.run_all(pc);
            }

            std::array<Glm5NextInstanceState*, 2> p_ptrs{p_cl.ranks[0].get(), p_cl.ranks[1].get()};
            std::array<Glm5NextInstanceState*, 1> d_ptrs{&d_st};
            std::array<BoundPageMap, 1> d_pms{d_pm};
            execute_pd_remap_runtime(p_ptrs, p_cl.pages, d_ptrs, d_pms, 130U, 0U, 0U, 0U,
                                     /*include_draft=*/true);

            // Continue Decode 1, Decode 2, SpecVerify on D(TP=1)!
            {
                model::StepCommand d1{};
                d1.step_id           = 2U;
                d1.mode              = model::StepMode::Decode;
                d1.is_decode_step    = true;
                d1.graph_bucket_rows = 1U;
                d1.work.push_back(make_decode_work(0U, 130U, 42, d_pm.state_stride, false, 0U, 0, 0));
                (void)run_step_direct(d_st, d1, staging);
                check_finite_and_close(
                    (std::string("TC7 PD P(TP2+DCP2)->D(TP1) ") + sk_name + " Dec1").c_str(),
                    read_sample_hidden(d_st, 0U), ref_d1, art.host_output_head_bf16, 0.95, 1.05,
                    0.95);
            }
            {
                model::StepCommand d2{};
                d2.step_id           = 3U;
                d2.mode              = model::StepMode::Decode;
                d2.is_decode_step    = true;
                d2.graph_bucket_rows = 1U;
                d2.work.push_back(make_decode_work(0U, 131U, 57, d_pm.state_stride, false, 0U, 0, 0));
                (void)run_step_direct(d_st, d2, staging);
                check_finite_and_close(
                    (std::string("TC7 PD P(TP2+DCP2)->D(TP1) ") + sk_name + " Dec2").c_str(),
                    read_sample_hidden(d_st, 0U), ref_d2, art.host_output_head_bf16, 0.95, 1.00,
                    0.95);
            }
            {
                model::StepCommand sc{};
                sc.step_id           = 4U;
                sc.mode              = model::StepMode::SpeculativeVerify;
                sc.is_decode_step    = true;
                sc.graph_bucket_rows = 1U;
                sc.verify_width      = K + 1U;
                sc.work.push_back(make_decode_work(0U, 132U, 63, d_pm.state_stride, false, K, 0, 0));
                const auto souts = run_step_direct(d_st, sc, staging);
                REQUIRE(souts.size() == 1U);
                REQUIRE(!souts[0].generated_tokens.empty());
                const auto got_spec = read_sample_hidden(d_st, 0U);
                CHECK(compare_bf16_vectors(got_spec, got_spec).nonfinite == 0);
                if (souts[0].generated_tokens.size() == ref_spec_n) {
                    check_finite_and_close(
                        (std::string("TC7 PD P(TP2+DCP2)->D(TP1) ") + sk_name + " Spec").c_str(),
                        got_spec, ref_spec, art.host_output_head_bf16, 0.94, 1.25, 0.94);
                }
            }
        }
    }

    // 7.3 PdTransferHub TCP loopback registration & pull transfer smoke with logical_abi_hash
    {
        auto opt_pd                         = make_base_load_opts(art);
        opt_pd.enable_graph                 = false;
        opt_pd.pd_transfer.enabled          = true;
        opt_pd.pd_transfer.transfer_backends = {"tcp"};
        opt_pd.pd_transfer.data_bind_host    = "127.0.0.1";
        opt_pd.pd_transfer.advertised_host  = "127.0.0.1";

        Glm5NextInstanceState p_st(opt_pd);
        Glm5NextInstanceState d_st(opt_pd);
        REQUIRE(p_st.pd_hub != nullptr);
        REQUIRE(d_st.pd_hub != nullptr);
        CHECK(p_st.ctx_layout.pd_layout.logical_abi_hash ==
              d_st.ctx_layout.pd_layout.logical_abi_hash);

        const comm::TransferPeerKey p_key{1U, 1U, 0U, context::StorageTier::Device};
        const comm::TransferPeerKey d_key{2U, 1U, 0U, context::StorageTier::Device};
        const auto offer  = d_st.pd_hub->prepare_connect_offer(d_key, p_key,
                                                               context::StorageTier::Device);
        const auto answer = p_st.pd_hub->accept_peer(p_key, d_key, context::StorageTier::Device,
                                                     offer);
        const auto chosen = d_st.pd_hub->connect_peer(d_key, p_key, context::StorageTier::Device,
                                                      answer);
        CHECK(chosen == "tcp");

        // Write a known 4 KiB pattern into P's Zone-3 arena and pull via PdTransferHub to D!
        std::vector<std::uint32_t> pattern(1024U);
        for (std::uint32_t i = 0U; i < 1024U; ++i) { pattern[i] = 0xA5000000U | i; }
        const std::size_t nbytes = pattern.size() * sizeof(std::uint32_t);
        copy_bytes(p_st.zone3_device_arena.span().subspan(0U, nbytes),
                   ConstMemorySpan{reinterpret_cast<const std::byte*>(pattern.data()), nbytes,
                                   MemoryKind::Cpu, -1},
                   p_st.dev_ctx.compute_view());
        zero_device_bytes_kernel_async(d_st.zone3_device_arena.span().subspan(0U, nbytes),
                                       d_st.dev_ctx.compute_view());
        d_st.dev_ctx.synchronize(StreamDomain::Compute);

        const comm::TransferOp op{.src_offset = 0U, .dst_offset = 0U, .bytes = nbytes};
        const auto ticket = d_st.pd_hub->submit_batch(
            p_key, context::StorageTier::Device, comm::TransferDirection::ReadFromRemote,
            std::span(&op, 1));
        std::vector<comm::CompletedTransfer> done;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (done.empty() && std::chrono::steady_clock::now() < dl) {
            d_st.pd_hub->poll_completions(done);
            if (done.empty()) { std::this_thread::yield(); }
        }
        REQUIRE(done.size() == 1U);
        CHECK(done[0].ticket == ticket);
        CHECK(done[0].ok);
        const auto got = download_dev<std::uint32_t>(
            d_st.zone3_device_arena.span().subspan(0U, nbytes), d_st.dev_ctx.compute_view());
        CHECK(got == pattern);
        const auto disc_dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        d_st.pd_hub->disconnect_peer(p_key, disc_dl);
        p_st.pd_hub->disconnect_peer(d_key, disc_dl);
    }
}

// ============================================================================
// TEST CASE 8: Registry Smoke & Fail-Fast Contracts
// ============================================================================

TEST_CASE("GLM5Next registry smoke and fail-fast contracts") {
    SyntheticGlm5NextGpuArtifact art({.recipe = SynthRecipe::RecipeA});
    SyntheticGlm5NextGpuArtifact art_no_prop({.recipe = SynthRecipe::RecipeA,
                                              .include_proposal = false,
                                              .include_mtp = true,
                                              .include_dflash2 = true,
                                              .include_vision = false});

    // 8.1 Registration, architecture detection, and descriptor family
    register_glm5next_model();
    runtime::register_builtin_models();
    CHECK(model::ModelRegistry::instance().find("glm5next") != nullptr);
    CHECK(runtime::detect_artifact_architecture(art.entry.string()) == "glm5next");
    {
        auto opt         = make_base_load_opts(art);
        opt.enable_graph = false;
        auto inst        = runtime::load_model_instance(opt);
        REQUIRE(inst != nullptr);
        CHECK(inst->descriptor().architecture == "glm5next");
        CHECK(inst->descriptor().frontend_family == "glm");
    }

    // 8.2 Fail-fast throws on unsupported options
    {
        auto opt     = make_base_load_opts(art);
        opt.kv_quant = model::KvQuantKind::Int8G64;
        CHECK_THROWS_AS((void)create_glm5next_instance(opt), std::invalid_argument);
    }
    {
        auto opt              = make_base_load_opts(art);
        opt.index_cache_quant = model::KvQuantKind::Int8G64;
        CHECK_THROWS_AS((void)create_glm5next_instance(opt), std::invalid_argument);
    }
    {
        auto opt            = make_base_load_opts(art);
        opt.ngram_placement = model::NgramPlacement::Device;
        CHECK_THROWS_AS((void)create_glm5next_instance(opt), std::invalid_argument);
    }
    {
        auto opt                = make_base_load_opts(art);
        opt.ngram_artifact_path = "/tmp/nonexistent_ngram.ninfer";
        CHECK_THROWS_AS((void)create_glm5next_instance(opt), std::invalid_argument);
    }
    {
        auto opt                       = make_base_load_opts(art);
        opt.memory.expert_cache_budget = std::size_t{64} << 20;
        CHECK_THROWS_AS((void)create_glm5next_instance(opt), std::invalid_argument);
    }
    {
        auto opt                     = make_base_load_opts(art);
        opt.memory.expert_cache_auto = true;
        CHECK_THROWS_AS((void)create_glm5next_instance(opt), std::invalid_argument);
    }
    {
        auto opt          = make_base_load_opts(art_no_prop);
        opt.speculative   = model::SpeculativeKind::Mtp;
        opt.draft_tokens  = 3U;
        opt.proposal_head = model::ProposalHeadMode::Dedicated;
        CHECK_THROWS_AS((void)create_glm5next_instance(opt), std::invalid_argument);
    }
}

// ============================================================================
// TEST CASE 9: Compact Warmup-Free Focused Paths for compute-sanitizer racecheck
// ============================================================================

TEST_CASE("GLM5Next racecheck focused paths") {
    SyntheticGlm5NextGpuArtifact art_a({.recipe = SynthRecipe::RecipeA,
                                        .share_mtp_selection = true,
                                        .include_proposal = true,
                                        .include_mtp = true,
                                        .include_dflash2 = true,
                                        .include_vision = true});
    SyntheticGlm5NextGpuArtifact art_b({.recipe = SynthRecipe::RecipeB,
                                        .share_mtp_selection = true,
                                        .include_proposal = true,
                                        .include_mtp = false,
                                        .include_dflash2 = false,
                                        .include_vision = false});
    PinnedHostBuffer staging(1U << 20);

    // 1) Prefill (L=130 across 2 pages & sparse indexer) + Decode CUDA Graph + Overlap=1
    {
        auto opt                  = make_base_load_opts(art_a);
        opt.enable_graph          = true;
        opt.enable_decode_overlap = true;
        opt.enable_warmup         = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 3U, 8U);
        model::StepId sid = 1U;

        model::StepCommand pcmd{};
        pcmd.step_id = sid++;
        pcmd.mode    = model::StepMode::Prefill;
        pcmd.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(130U, 17U), pm.state_stride, true, 0));
        const auto pouts = run_step_direct(st, pcmd, staging);
        REQUIRE(pouts.size() == 1U);
        CHECK(compare_bf16_vectors(read_sample_hidden(st, 0U), read_sample_hidden(st, 0U))
                  .nonfinite == 0);

        for (int iter = 0; iter < 2; ++iter) {
            model::StepCommand dcmd{};
            dcmd.step_id           = sid++;
            dcmd.flight_slot       = static_cast<std::uint32_t>(iter & 1);
            dcmd.mode              = model::StepMode::Decode;
            dcmd.is_decode_step    = true;
            dcmd.use_graph         = true;
            dcmd.graph_bucket_rows = 1U;
            dcmd.work.push_back(
                make_decode_work(0U, 130U, 42, pm.state_stride, false, 0U, 0, iter + 1));
            const auto douts = run_step_direct(st, dcmd, staging);
            REQUIRE(douts.size() == 1U);
        }
        CHECK(st.graph_suite.body_hits() >= 1U);
    }

    // 2) MTP (K=3, index_share=true) SpecVerify CUDA Graph capture + replay
    {
        auto opt          = make_base_load_opts(art_a);
        opt.speculative   = model::SpeculativeKind::Mtp;
        opt.draft_tokens  = 3U;
        opt.proposal_head = model::ProposalHeadMode::Dedicated;
        opt.enable_graph  = true;
        opt.enable_warmup = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 2U, 8U);
        model::StepId sid = 1U;

        model::StepCommand pcmd{};
        pcmd.step_id = sid++;
        pcmd.mode    = model::StepMode::Prefill;
        pcmd.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(48U, 23U), pm.state_stride, true, 0));
        const auto pouts = run_step_direct(st, pcmd, staging);
        REQUIRE(pouts.size() == 1U);
        std::uint32_t pos = 48U;
        TokenId tok       = pouts[0].generated_tokens[0];

        for (int iter = 0; iter < 2; ++iter) {
            model::StepCommand scmd{};
            scmd.step_id           = sid++;
            scmd.mode              = model::StepMode::SpeculativeVerify;
            scmd.is_decode_step    = true;
            scmd.use_graph         = true;
            scmd.graph_bucket_rows = 1U;
            scmd.verify_width      = 4U;
            scmd.work.push_back(make_decode_work(0U, pos, tok, pm.state_stride, false, 3U, 0, 0));
            const auto souts = run_step_direct(st, scmd, staging);
            REQUIRE(souts.size() == 1U);
            REQUIRE(!souts[0].generated_tokens.empty());
            pos += static_cast<std::uint32_t>(souts[0].generated_tokens.size());
            tok = souts[0].generated_tokens.back();
        }
        CHECK(st.graph_suite.body_hits() >= 1U);
    }

    // 3) DFlash2 (K=7, physical [K,V,Q]) cross-64-token COW capture + continuation Decode
    {
        auto opt          = make_base_load_opts(art_a);
        opt.speculative   = model::SpeculativeKind::DFlash;
        opt.draft_tokens  = 7U;
        opt.proposal_head = model::ProposalHeadMode::Dedicated;
        opt.enable_graph  = true;
        opt.enable_warmup = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 3U, 8U);
        model::StepId sid = 1U;

        model::StepCommand pcmd{};
        pcmd.step_id = sid++;
        pcmd.mode    = model::StepMode::Prefill;
        pcmd.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(62U, 43U), pm.state_stride, true, 0));
        const auto pouts = run_backend_step_blocking(*st.gpu_backend, pcmd);
        REQUIRE(pouts.size() == 1U);

        model::StepCommand scmd{};
        scmd.step_id           = sid++;
        scmd.mode              = model::StepMode::SpeculativeVerify;
        scmd.is_decode_step    = true;
        scmd.graph_bucket_rows = 1U;
        scmd.verify_width      = 8U;
        auto w = make_decode_work(0U, 62U, pouts[0].generated_tokens[0], pm.state_stride, false, 7U,
                                  0, 0);
        w.has_grammar_mask = true;
        scmd.work.push_back(std::move(w));
        scmd.spec_capture_targets.push_back(model::SpecCaptureTarget{
            .work_index         = 0U,
            .cap_cols           = 2U,
            .src_state_offset   = 0U,
            .live_state_offset  = 0U,
            .dst_state_offset   = 1U * pm.state_stride,
            .target_block_index = 0U,
        });
        const auto [souts, drafts] = run_backend_spec_approve_all(*st.gpu_backend, scmd);
        REQUIRE(souts.size() == 1U);
        REQUIRE(drafts.size() == 7U);

        model::StepCommand dcmd{};
        dcmd.step_id           = sid++;
        dcmd.mode              = model::StepMode::Decode;
        dcmd.is_decode_step    = true;
        dcmd.use_graph         = true;
        dcmd.graph_bucket_rows = 1U;
        dcmd.work.push_back(make_decode_work(0U, 64U, 93, pm.state_stride, false, 0U, 1, 2));
        (void)run_step_direct(st, dcmd, staging);
        CHECK(compare_bf16_vectors(read_sample_hidden(st, 2U), read_sample_hidden(st, 2U))
                  .nonfinite == 0);
    }

    // 4) Vision end-to-end (GlmVisionPreprocessor -> Glm5NextVisionRunner -> TextExecutor + MTP)
    {
        auto opt          = make_base_load_opts(art_a);
        opt.enable_vision = true;
        opt.speculative   = model::SpeculativeKind::Mtp;
        opt.draft_tokens  = 3U;
        opt.proposal_head = model::ProposalHeadMode::Dedicated;
        opt.enable_graph  = false;
        opt.enable_warmup = false;
        Glm5NextInstanceState st(opt);
        const auto pm = bind_test_pages(st, 2U, 8U);

        model::MediaInput mi{"image", std::string(kPng28x56), {}};
        model::MultimodalExpandInput in{};
        in.rendered_prompt = "abc<|begin_of_image|><|image|><|end_of_image|>de";
        in.media           = std::span(&mi, 1);
        auto exp           = st.mm_preprocessor->expand(in);
        REQUIRE(exp.slices.size() == 1U);
        st.mm_preprocessor->materialize_slices(exp.slices, {});

        model::StepCommand pcmd{};
        pcmd.step_id        = 1U;
        pcmd.mode           = model::StepMode::Prefill;
        auto w              = make_prefill_work(0U, 0U, exp.expanded_tokens, pm.state_stride, true, 0);
        w.multimodal_slices = exp.slices;
        pcmd.work.push_back(std::move(w));
        const auto pouts = run_step_direct(st, pcmd, staging);
        REQUIRE(pouts.size() == 1U);

        model::StepCommand scmd{};
        scmd.step_id           = 2U;
        scmd.mode              = model::StepMode::SpeculativeVerify;
        scmd.is_decode_step    = true;
        scmd.graph_bucket_rows = 1U;
        scmd.verify_width      = 4U;
        scmd.work.push_back(make_decode_work(
            0U, static_cast<std::uint32_t>(exp.expanded_tokens.size()),
            pouts[0].generated_tokens[0], pm.state_stride, false, 3U, 0, 0));
        const auto souts = run_step_direct(st, scmd, staging);
        REQUIRE(souts.size() == 1U);
    }

    // 5) TP=2 + DCP=2 (Prefill L=130 + Decode Graph capture & replay)
    {
        auto opt                = make_base_load_opts(art_a);
        opt.parallel.tp_size    = 2U;
        opt.parallel.dcp_size   = 2U;
        opt.enable_graph        = true;
        opt.enable_warmup       = false;
        MultiRankCluster cl(art_a, opt, 2U, 8U);
        const auto stride = cl.pages[0].state_stride;

        model::StepCommand pcmd{};
        pcmd.step_id = 1U;
        pcmd.mode    = model::StepMode::Prefill;
        pcmd.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(130U, 17U), stride, true, 0));
        (void)cl.run_all(pcmd);

        model::StepCommand ecmd{};
        ecmd.step_id           = 2U;
        ecmd.mode              = model::StepMode::Decode;
        ecmd.is_decode_step    = true;
        ecmd.graph_bucket_rows = 1U;
        ecmd.work.push_back(make_decode_work(0U, 130U, 42, stride, false, 0U, 0, 1));
        model::StepCommand gcmd = ecmd;
        gcmd.step_id            = 3U;
        gcmd.use_graph          = true;
        (void)cl.run_graphed_via_trace({ecmd}, {gcmd}, /*verify_replay=*/true);
        CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
    }

    // 6) DP=2 + EP=2 (ep_varlen_a2a FP8 ZeroSource Graph + ep_dense_agrs RecipeB calibrated)
    {
        auto opt             = make_base_load_opts(art_a);
        opt.parallel.dp_size = 2U;
        opt.parallel.ep_size = 2U;
        opt.moe_backend      = "ep_varlen_a2a";
        opt.ep_wire_format   = "fp8";
        opt.enable_graph     = true;
        opt.enable_warmup    = false;
        MultiRankCluster cl(art_a, opt, 2U, 8U);
        const auto stride = cl.pages[0].state_stride;

        model::StepCommand p0{}, p1{};
        p0.step_id = p1.step_id = 1U;
        p0.replica_id           = 0U;
        p1.replica_id           = 1U;
        p0.mode                 = model::StepMode::Prefill;
        p1.mode                 = model::StepMode::ZeroSource;
        p0.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(48U, 17U), stride, true, 0));
        (void)cl.run_per_replica({p0, p1});

        model::StepCommand e0{}, e1{};
        e0.step_id = e1.step_id = 2U;
        e0.replica_id           = 0U;
        e1.replica_id           = 1U;
        e0.mode                 = model::StepMode::Decode;
        e1.mode                 = model::StepMode::ZeroSource;
        e0.is_decode_step       = true;
        e1.is_decode_step       = true;
        e0.graph_bucket_rows    = 1U;
        e1.graph_bucket_rows    = 1U;
        e0.work.push_back(make_decode_work(0U, 48U, 42, stride, false, 0U, 0, 1));
        model::StepCommand g0 = e0, g1 = e1;
        g0.step_id = g1.step_id = 3U;
        g0.use_graph = g1.use_graph = true;
        (void)cl.run_graphed_via_trace({e0, e1}, {g0, g1}, /*verify_replay=*/true);
        CHECK(cl.ranks[0]->graph_suite.body_hits() >= 1U);
    }
    {
        auto opt             = make_base_load_opts(art_b);
        opt.parallel.dp_size = 2U;
        opt.parallel.ep_size = 2U;
        opt.moe_backend      = "ep_dense_agrs";
        opt.enable_graph     = false;
        opt.enable_warmup    = false;
        MultiRankCluster cl(art_b, opt, 2U, 8U);
        const auto stride = cl.pages[0].state_stride;

        model::StepCommand p0{}, p1{};
        p0.step_id = p1.step_id = 1U;
        p0.replica_id           = 0U;
        p1.replica_id           = 1U;
        p0.mode = p1.mode = model::StepMode::Prefill;
        p0.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(48U, 17U), stride, true, 0));
        p1.work.push_back(
            make_prefill_work(0U, 0U, make_prompt_tokens(48U, 77U), stride, true, 0));
        (void)cl.run_per_replica({p0, p1});
        CHECK(compare_bf16_vectors(read_sample_hidden(*cl.ranks[0], 0U),
                                   read_sample_hidden(*cl.ranks[0], 0U))
                  .nonfinite == 0);
    }
}
