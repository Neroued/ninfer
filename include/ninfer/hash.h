#pragma once

#include <array>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>

namespace ninfer {

struct Hash128 {
    std::uint64_t lo                       = 0;
    std::uint64_t hi                       = 0;
    auto operator<=>(const Hash128&) const = default;
};

[[nodiscard]] std::uint64_t hash64(std::span<const std::byte> data,
                                   std::uint64_t seed = 0) noexcept;
[[nodiscard]] Hash128 hash128(std::span<const std::byte> data, std::uint64_t seed = 0) noexcept;

[[nodiscard]] inline std::uint64_t hash64(std::string_view text, std::uint64_t seed = 0) noexcept {
    return hash64(std::as_bytes(std::span(text)), seed);
}

[[nodiscard]] inline Hash128 hash128(std::string_view text, std::uint64_t seed = 0) noexcept {
    return hash128(std::as_bytes(std::span(text)), seed);
}

// Stack-inline streaming XXH3-128 hasher (zero heap allocation, zero xxhash header leakage).
class Hasher128 {
public:
    explicit Hasher128(std::uint64_t seed = 0) noexcept;
    ~Hasher128() noexcept                          = default;
    Hasher128(const Hasher128&) noexcept           = default;
    Hasher128& operator=(const Hasher128&) noexcept = default;
    Hasher128(Hasher128&&) noexcept                = default;
    Hasher128& operator=(Hasher128&&) noexcept     = default;

    void reset(std::uint64_t seed = 0) noexcept;
    void update(std::span<const std::byte> data) noexcept;

    void update(std::string_view text) noexcept { update(std::as_bytes(std::span(text))); }

    template <class T>
        requires std::has_unique_object_representations_v<T>
    void update_value(const T& value) noexcept {
        update(std::as_bytes(std::span(&value, 1)));
    }

    [[nodiscard]] Hash128 finish() const noexcept;

private:
    alignas(64) std::array<std::byte, 640> storage_{};
};

} // namespace ninfer

template <>
struct std::hash<ninfer::Hash128> {
    std::size_t operator()(ninfer::Hash128 value) const noexcept {
        return static_cast<std::size_t>(value.lo ^ std::rotl(value.hi, 29));
    }
};
