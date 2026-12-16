#include "core/q8_row.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template <class F>
void rejects(F fn, const char* message) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(message);
}

double fp16_to_double(std::uint16_t bits) {
    const int sign = (bits >> 15) & 1;
    const int exp  = (bits >> 10) & 0x1f;
    const int frac = bits & 0x3ff;
    double value   = 0.0;
    if (exp == 0)
        value = std::ldexp(double(frac), -24);
    else
        value = std::ldexp(double(1024 + frac), exp - 25);
    return sign ? -value : value;
}

std::uint16_t double_to_bf16_rne(double value) {
    const std::uint16_t sign = std::signbit(value) ? 0x8000U : 0U;
    if (value == 0.0) return sign;
    const double mag    = std::abs(value);
    const int power     = std::ilogb(mag);
    const double scaled = std::ldexp(mag, 7 - power);
    const auto floor_v  = std::floor(scaled);
    const double rem    = scaled - floor_v;
    auto rounded        = static_cast<std::uint64_t>(floor_v);
    if (rem > 0.5 || (rem == 0.5 && (rounded & 1U))) ++rounded;
    return static_cast<std::uint16_t>(sign | (((power + 127) << 7) + rounded - 128));
}

void test_geometry() {
    using namespace ninfer;
    const std::array<std::uint64_t, 2> shape128{1250028, 128};
    const auto g128 = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, shape128);
    require(g128.alignment == 4096 && g128.group_size == 32 && g128.code_bytes_per_row == 128 &&
                g128.scale_row_bytes == 8 && g128.scale_word_bytes == 2 && g128.row_bytes == 136 &&
                g128.rows_per_page == 30 && g128.page_count == 41668 &&
                g128.matrix_scale_offset == 0 && g128.matrix_scale_count == 0 &&
                g128.bytes == 41668ULL * 4096,
            "RowPagedG32_4K geometry for W=128");
    require(weight_paged_row_offset(g128, 0) == 0 && weight_paged_row_offset(g128, 29) == 29 * 136 &&
                weight_paged_row_offset(g128, 30) == 4096,
            "RowPagedG32_4K row offset for W=128");
    require(weight_scale_offset(g128, 30, 3) == 4096 + 128 + 6,
            "RowPagedG32_4K scale offset for W=128");

    const std::array<std::uint64_t, 2> shape160{2500012, 160};
    const auto g160 = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, shape160);
    require(g160.row_bytes == 170 && g160.rows_per_page == 24 &&
                weight_paged_row_offset(g160, 23) == 23 * 170 &&
                weight_paged_row_offset(g160, 24) == 4096 &&
                weight_scale_offset(g160, 24, 4) == 4096 + 160 + 8,
            "RowPagedG32_4K geometry for W=160");

    const std::array<std::uint64_t, 2> bad_k{4, 16};
    rejects([&] { (void)weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, bad_k); },
            "RowPagedG32_4K accepted K%32!=0");
    rejects(
        [&] { (void)weight_geometry(QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG32_4K, shape128); },
        "RowPagedG32_4K accepted wrong format");
}

void test_decode_exactness() {
    // Test across every int8 code (-128..127) and a broad set of finite FP16 scales including
    // +0.0, -0.0, smallest subnormals, normal ties, negative scales, and max finite 65504.
    const std::vector<std::uint16_t> scales{
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00,
        0x3c01, 0x3e00, 0x3555, 0x2c00, 0x5640, 0x7bff, 0xfbff, 0x1234, 0x9234, 0x4567,
    };
    for (const std::size_t width : {std::size_t{32}, std::size_t{128}, std::size_t{160},
                                    std::size_t{256}}) {
        const std::size_t groups = width / 32;
        std::vector<std::byte> row(width + groups * 2);
        std::vector<std::uint16_t> out(width);
        for (std::size_t round = 0; round < scales.size() * 8; ++round) {
            for (std::size_t g = 0; g < groups; ++g) {
                const auto sbits = scales[(round + g) % scales.size()];
                std::memcpy(row.data() + width + g * 2, &sbits, sizeof(sbits));
                for (std::size_t j = 0; j < 32; ++j) {
                    const auto code = static_cast<std::int8_t>(
                        static_cast<int>((round * 32 + g * 37 + j) % 256) - 128);
                    row[g * 32 + j] = static_cast<std::byte>(code);
                }
            }
            ninfer::decode_q8_g32_row(row, out);
            for (std::size_t g = 0; g < groups; ++g) {
                std::uint16_t sbits = 0;
                std::memcpy(&sbits, row.data() + width + g * 2, sizeof(sbits));
                const double scale = fp16_to_double(sbits);
                for (std::size_t j = 0; j < 32; ++j) {
                    const auto code    = static_cast<std::int8_t>(row[g * 32 + j]);
                    const auto exact   = double_to_bf16_rne(double(code) * scale);
                    const auto actual  = out[g * 32 + j];
                    require(actual == exact, "decode_q8_g32_row differed from IEEE 754 RNE");
                }
            }
        }
    }
}

void test_validation() {
    using namespace ninfer;
    std::vector<std::byte> row(136, std::byte{0});
    const std::uint16_t one = 0x3c00;
    for (std::size_t g = 0; g < 4; ++g) std::memcpy(row.data() + 128 + g * 2, &one, 2);
    std::vector<std::uint16_t> out(128, 0xbeef);
    require(validate_q8_g32_row(row, 128), "valid Q8 row rejected");
    decode_q8_g32_row(row, out);
    require(std::all_of(out.begin(), out.end(), [](auto w) { return w == 0; }),
            "zero Q8 codes did not decode to zero");

    for (const std::uint16_t bad : {std::uint16_t{0x7c00}, std::uint16_t{0xfc00},
                                    std::uint16_t{0x7c01}, std::uint16_t{0x7e00},
                                    std::uint16_t{0xffff}}) {
        std::fill(out.begin(), out.end(), 0xbeef);
        std::memcpy(row.data() + 128 + 6, &bad, 2);
        require(!validate_q8_g32_row(row, 128), "non-finite FP16 scale passed validation");
        rejects([&] { decode_q8_g32_row(row, out); }, "non-finite FP16 scale decoded");
        require(std::all_of(out.begin(), out.end(), [](auto w) { return w == 0xbeef; }),
                "decode_q8_g32_row modified output on invalid scale");
    }
    std::memcpy(row.data() + 128 + 6, &one, 2);
    rejects([&] { decode_q8_g32_row({}, out); }, "empty encoded span accepted");
    rejects([&] { decode_q8_g32_row(row, {}); }, "empty output accepted");
    rejects([&] { decode_q8_g32_row(row, std::span(out).first(96)); }, "mismatched width accepted");
}
} // namespace

int main() {
    try {
        test_geometry();
        test_decode_exactness();
        test_validation();
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
