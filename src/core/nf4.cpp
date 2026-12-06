#include "core/nf4.h"

#include <algorithm>
#include <stdexcept>

#if defined(__x86_64__)
#    include <immintrin.h>
#elif defined(__aarch64__)
#    include <arm_neon.h>
#endif

namespace ninfer {
namespace {

struct BinaryValue {
    std::uint64_t significand;
    int exponent;
};

BinaryValue binary32(std::uint32_t magnitude) {
    const auto exponent = magnitude >> 23;
    return {exponent ? (magnitude & 0x7fffffU) | 0x800000U : magnitude,
            exponent ? int(exponent) - 150 : -149};
}

std::uint16_t rounded_ratio(std::uint64_t numerator, std::uint64_t denominator, int exponent) {
    int ratio_exponent = int(std::bit_width(numerator)) - int(std::bit_width(denominator));
    if (ratio_exponent >= 0 ? numerator < (denominator << ratio_exponent)
                            : (numerator << -ratio_exponent) < denominator)
        --ratio_exponent;
    const int power = ratio_exponent + exponent;
    if (power < -134) return 0;
    if (power > 127) throw std::invalid_argument("NF4 LUT overflows BF16");

    const int quantum = std::max(power - 7, -133);
    const int shift   = exponent - quantum;
    // The inputs have at most 28/24 significant bits. Scaling to one BF16 ulp
    // (or its subnormal quantum) keeps both integers within 33 bits here.
    if (shift >= 0)
        numerator <<= shift;
    else
        denominator <<= -shift;
    auto value           = numerator / denominator;
    const auto remainder = numerator % denominator;
    if (2 * remainder > denominator || (2 * remainder == denominator && (value & 1))) ++value;
    const auto word = power < -126 ? value : ((power + 127) << 7) + value - 128;
    if (word >= 0x7f80) throw std::invalid_argument("NF4 LUT overflows BF16");
    return static_cast<std::uint16_t>(word);
}

#if defined(__x86_64__)
__attribute__((target("avx512bw,avx512vl"))) void decode_avx512(const std::uint8_t* row,
                                                                std::size_t width,
                                                                const Nf4Bf16Lut& lut,
                                                                std::uint16_t* output) {
    const auto nibble = _mm_set1_epi8(15);
    for (std::size_t group = 0; group < width / 16; ++group) {
        const auto scale   = row[width / 2 + group];
        const auto codes   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + group * 8));
        const auto lo      = _mm_and_si128(codes, nibble);
        const auto hi      = _mm_and_si128(_mm_srli_epi16(codes, 4), nibble);
        const auto indices = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi));
        const auto words =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut.words.data() + 16 * scale));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + group * 16),
                            _mm256_permutexvar_epi16(indices, words));
    }
}

__attribute__((target("avx2"))) void decode_avx2(const std::uint8_t* row, std::size_t width,
                                                 const Nf4Bf16Lut& lut, std::uint16_t* output) {
    const auto nibble = _mm_set1_epi8(15);
    for (std::size_t g = 0; g < width / 16; ++g) {
        const auto codes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + g * 8));
        const auto lo    = _mm_and_si128(codes, nibble);
        const auto hi    = _mm_and_si128(_mm_srli_epi16(codes, 4), nibble);
        const auto idx   = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi));
        // Each output word selects adjacent LUT bytes. vpshufb indexes within a 128-bit lane.
        const auto bytes  = _mm256_add_epi16(_mm256_mullo_epi16(idx, _mm256_set1_epi16(0x0202)),
                                             _mm256_set1_epi16(0x0100));
        const auto* table = lut.words.data() + 16 * row[width / 2 + g];
        const auto a =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(table)));
        const auto b = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(table + 8)));
        const auto words =
            _mm256_blendv_epi8(_mm256_shuffle_epi8(a, bytes), _mm256_shuffle_epi8(b, bytes),
                               _mm256_cmpgt_epi16(idx, _mm256_set1_epi16(7)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + g * 16), words);
    }
}
#elif defined(__aarch64__)
void decode_neon(const std::uint8_t* row, std::size_t width, const Nf4Bf16Lut& lut,
                 std::uint16_t* output) {
    for (std::size_t g = 0; g < width / 16; ++g) {
        const auto codes   = vld1_u8(row + g * 8);
        const auto split   = vzip_u8(vand_u8(codes, vdup_n_u8(15)), vshr_n_u8(codes, 4));
        const auto indices = vcombine_u8(split.val[0], split.val[1]);
        const auto* table  = lut.words.data() + 16 * row[width / 2 + g];
        const auto bytes   = vld2q_u8(reinterpret_cast<const std::uint8_t*>(table));
        const uint8x16x2_t words{vqtbl1q_u8(bytes.val[0], indices),
                                 vqtbl1q_u8(bytes.val[1], indices)};
        vst2q_u8(reinterpret_cast<std::uint8_t*>(output + g * 16), words);
    }
}
#endif

} // namespace

Nf4Bf16Lut make_nf4_bf16_lut(float divisor) {
    const auto bits = std::bit_cast<std::uint32_t>(divisor);
    if (!bits || bits >= 0x7f800000U)
        throw std::invalid_argument("NF4 requires a positive finite divisor");
    const auto d = binary32(bits);
    Nf4Bf16Lut result;
    for (unsigned s = 0; s < 127; ++s) {
        const auto exp = s >> 3;
        const BinaryValue scale{exp ? 8U + (s & 7) : s & 7, exp ? int(exp) - 10 : -9};
        for (unsigned c = 0; c < 16; ++c) {
            const auto word = kNf4CodebookWords[c];
            const auto code = binary32(word & 0x7fffffffU);
            const auto sign = static_cast<std::uint16_t>((word >> 16) & 0x8000);
            result.words[s * 16 + c] =
                sign | (code.significand && scale.significand
                            ? rounded_ratio(code.significand * scale.significand, d.significand,
                                            code.exponent + scale.exponent - d.exponent)
                            : 0);
        }
    }
    return result;
}

void decode_nf4_row(std::span<const std::byte> encoded, const Nf4Bf16Lut& lut,
                    std::span<std::uint16_t> output) {
    const auto k = output.size();
    if (!k || k % 16 || k / 2 + k / 16 > 4096 || encoded.size() != k / 2 + k / 16)
        throw std::invalid_argument("invalid NF4 row geometry");
    const auto* row = reinterpret_cast<const std::uint8_t*>(encoded.data());
    for (std::size_t group = 0; group < k / 16; ++group)
        if (row[k / 2 + group] >= 127) throw std::invalid_argument("invalid NF4 scale word");
    decode_nf4_row_validated(encoded, lut, output);
}

void decode_nf4_row_validated(std::span<const std::byte> encoded, const Nf4Bf16Lut& lut,
                              std::span<std::uint16_t> output) {
    const auto* row = reinterpret_cast<const std::uint8_t*>(encoded.data());
    const auto k    = output.size();
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")) {
        decode_avx512(row, k, lut, output.data());
        return;
    }
    if (__builtin_cpu_supports("avx2")) {
        decode_avx2(row, k, lut, output.data());
        return;
    }
#elif defined(__aarch64__)
    decode_neon(row, k, lut, output.data());
    return;
#endif
    for (std::size_t group = 0; group < k / 16; ++group) {
        const auto* table = lut.words.data() + row[k / 2 + group] * 16;
        for (unsigned j = 0; j < 8; ++j) {
            const auto code                = row[group * 8 + j];
            output[group * 16 + 2 * j]     = table[code & 15];
            output[group * 16 + 2 * j + 1] = table[code >> 4];
        }
    }
}

} // namespace ninfer
