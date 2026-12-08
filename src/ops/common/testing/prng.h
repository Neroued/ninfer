#pragma once

#include <cstdint>

namespace ninfer::ops::test_util {

[[nodiscard]] inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

[[nodiscard]] inline float uniform_f32(std::uint64_t idx, std::uint64_t seed, float lo,
                                       float hi) noexcept {
    const std::uint64_t r = splitmix64(idx ^ (seed * 0x9e3779b97f4a7c15ULL));
    const double u        = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

} // namespace ninfer::ops::test_util
