#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {

[[nodiscard]] constexpr bool fp16_is_finite(std::uint16_t bits) noexcept {
    return (bits & 0x7c00U) != 0x7c00U;
}

// Validate one packed Q8_G32_FP16 row: K int8 codes followed by K/32 little-endian finite FP16
// scales. K is positive, divisible by 32, and the encoded row fits 4096 B.
[[nodiscard]] bool validate_q8_g32_row(std::span<const std::byte> encoded,
                                       std::size_t width) noexcept;

// Decode one packed Q8_G32_FP16 row into K BF16 words using IEEE 754 RNE, matching the GPU
// lookup kernel bit-for-bit. Invalid geometry or non-finite scales throw before writing.
void decode_q8_g32_row(std::span<const std::byte> encoded, std::span<std::uint16_t> output);

// Caller has validated row geometry and all FP16 scale words before publishing immutable storage.
void decode_q8_g32_row_validated(std::span<const std::byte> encoded,
                                 std::span<std::uint16_t> output) noexcept;

} // namespace ninfer
