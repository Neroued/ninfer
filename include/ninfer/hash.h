#pragma once

#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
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

// finish() snapshots the current digest. reset() reuses the allocated state.
class Hasher128 {
public:
    explicit Hasher128(std::uint64_t seed = 0);
    ~Hasher128();
    Hasher128(const Hasher128&)            = delete;
    Hasher128& operator=(const Hasher128&) = delete;

    void reset(std::uint64_t seed = 0) noexcept;
    void update(std::span<const std::byte> data) noexcept;

    void update(std::string_view text) noexcept { update(std::as_bytes(std::span(text))); }

    [[nodiscard]] Hash128 finish() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ninfer

template <>
struct std::hash<ninfer::Hash128> {
    [[nodiscard]] std::size_t operator()(ninfer::Hash128 value) const noexcept {
        const auto bits = value.lo ^ std::rotl(value.hi, 32);
        if constexpr (sizeof(std::size_t) < sizeof(bits))
            return static_cast<std::size_t>(bits ^ (bits >> 32));
        return static_cast<std::size_t>(bits);
    }
};
