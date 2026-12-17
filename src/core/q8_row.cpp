#include "ninfer/core/q8_row.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__)
#    include <immintrin.h>
#elif defined(__aarch64__)
#    include <arm_neon.h>
#endif

namespace ninfer {
namespace {

std::uint16_t read_u16_le(const std::byte* ptr) noexcept {
    std::uint16_t word = 0;
    std::memcpy(&word, ptr, sizeof(word));
    return word;
}

float fp16_to_float_finite(std::uint16_t bits) noexcept {
    const std::uint32_t sign = (std::uint32_t{bits} >> 15) & 1U;
    const std::uint32_t exp  = (std::uint32_t{bits} >> 10) & 0x1fU;
    const std::uint32_t frac = std::uint32_t{bits} & 0x3ffU;
    if (exp == 0U) {
        if (frac == 0U) { return std::bit_cast<float>(sign << 31); }
        const float mag = std::ldexp(static_cast<float>(frac), -24);
        return sign ? -mag : mag;
    }
    return std::bit_cast<float>((sign << 31) | ((exp + 112U) << 23) | (frac << 13));
}

std::uint16_t float_to_bf16_rne(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl,f16c"))) void
decode_avx512(const std::byte* codes, const std::byte* scales, std::size_t width,
              std::uint16_t* output) noexcept {
    const auto bias = _mm512_set1_epi32(0x7fff);
    const auto one  = _mm512_set1_epi32(1);
    for (std::size_t g = 0; g < width / 32U; ++g) {
        const auto scale_word = read_u16_le(scales + g * 2U);
        const float scale_f =
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(scale_word))));
        const auto scale = _mm512_set1_ps(scale_f);
        for (std::size_t half = 0; half < 2U; ++half) {
            const std::size_t base = g * 32U + half * 16U;
            const auto i8 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + base));
            const auto f       = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i8)), scale);
            const auto bits    = _mm512_castps_si512(f);
            const auto lsb     = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
            const auto rounded = _mm512_srli_epi32(
                _mm512_add_epi32(bits, _mm512_add_epi32(bias, lsb)), 16);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + base),
                                _mm512_cvtepi32_epi16(rounded));
        }
    }
}

__attribute__((target("avx2,f16c"))) void
decode_avx2(const std::byte* codes, const std::byte* scales, std::size_t width,
            std::uint16_t* output) noexcept {
    const auto bias = _mm256_set1_epi32(0x7fff);
    const auto one  = _mm256_set1_epi32(1);
    for (std::size_t g = 0; g < width / 32U; ++g) {
        const auto scale_word = read_u16_le(scales + g * 2U);
        const float scale_f =
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(scale_word))));
        const auto scale = _mm256_set1_ps(scale_f);
        for (std::size_t half = 0; half < 2U; ++half) {
            const std::size_t base = g * 32U + half * 16U;
            const auto i8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + base));
            const auto f0   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8_0)), scale);
            const auto b0   = _mm256_castps_si256(f0);
            const auto l0   = _mm256_and_si256(_mm256_srli_epi32(b0, 16), one);
            const auto r0   = _mm256_srli_epi32(_mm256_add_epi32(b0, _mm256_add_epi32(bias, l0)), 16);

            const auto i8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + base + 8U));
            const auto f1   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8_1)), scale);
            const auto b1   = _mm256_castps_si256(f1);
            const auto l1   = _mm256_and_si256(_mm256_srli_epi32(b1, 16), one);
            const auto r1   = _mm256_srli_epi32(_mm256_add_epi32(b1, _mm256_add_epi32(bias, l1)), 16);

            const auto packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + base), packed);
        }
    }
}
#elif defined(__aarch64__)
void decode_neon(const std::byte* codes, const std::byte* scales, std::size_t width,
                 std::uint16_t* output) noexcept {
    const auto bias = vdupq_n_u32(0x7fffU);
    const auto one  = vdupq_n_u32(1U);
    for (std::size_t g = 0; g < width / 32U; ++g) {
        const float scale = fp16_to_float_finite(read_u16_le(scales + g * 2U));
        for (std::size_t half = 0; half < 2U; ++half) {
            const std::size_t base = g * 32U + half * 16U;
            const auto i8          = vld1q_s8(reinterpret_cast<const std::int8_t*>(codes + base));
            const auto lo16        = vmovl_s8(vget_low_s8(i8));
            const auto hi16        = vmovl_s8(vget_high_s8(i8));
            const auto convert4    = [&](int32x4_t x) {
                const auto bits = vreinterpretq_u32_f32(vmulq_n_f32(vcvtq_f32_s32(x), scale));
                const auto lsb  = vandq_u32(vshrq_n_u32(bits, 16), one);
                return vshrn_n_u32(vaddq_u32(bits, vaddq_u32(bias, lsb)), 16);
            };
            vst1_u16(output + base + 0U, convert4(vmovl_s16(vget_low_s16(lo16))));
            vst1_u16(output + base + 4U, convert4(vmovl_s16(vget_high_s16(lo16))));
            vst1_u16(output + base + 8U, convert4(vmovl_s16(vget_low_s16(hi16))));
            vst1_u16(output + base + 12U, convert4(vmovl_s16(vget_high_s16(hi16))));
        }
    }
}
#endif

} // namespace

bool validate_q8_g32_scales(const std::byte* scales, std::size_t width) noexcept {
    if (!scales || width == 0U || (width % 32U) != 0U) { return false; }
    for (std::size_t g = 0; g < width / 32U; ++g) {
        if (!fp16_is_finite(read_u16_le(scales + g * 2U))) { return false; }
    }
    return true;
}

bool validate_q8_g32_row(std::span<const std::byte> encoded, std::size_t width) noexcept {
    if (width == 0U || (width % 32U) != 0U) { return false; }
    const std::size_t expected_bytes = width + (width / 32U) * 2U;
    if (expected_bytes > 4096U || encoded.size() != expected_bytes) { return false; }
    return validate_q8_g32_scales(encoded.data() + width, width);
}

void decode_q8_g32_row(std::span<const std::byte> encoded, std::span<std::uint16_t> output) {
    if (!validate_q8_g32_row(encoded, output.size())) {
        throw std::invalid_argument("invalid Q8_G32_FP16 row geometry or non-finite scale");
    }
    decode_q8_g32_row_validated(encoded, output);
}

void decode_q8_g32_row_validated(const std::byte* codes, const std::byte* scales,
                                 std::span<std::uint16_t> output) noexcept {
    const auto k = output.size();
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("f16c")) {
        decode_avx512(codes, scales, k, output.data());
        return;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) {
        decode_avx2(codes, scales, k, output.data());
        return;
    }
#elif defined(__aarch64__)
    decode_neon(codes, scales, k, output.data());
    return;
#endif
    const auto* i8_codes = reinterpret_cast<const std::int8_t*>(codes);
    for (std::size_t g = 0; g < k / 32U; ++g) {
        const float scale = fp16_to_float_finite(read_u16_le(scales + g * 2U));
        for (std::size_t j = 0; j < 32U; ++j) {
            output[g * 32U + j] =
                float_to_bf16_rne(static_cast<float>(i8_codes[g * 32U + j]) * scale);
        }
    }
}

} // namespace ninfer
