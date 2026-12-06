#include "ninfer/hash.h"

#include <xxhash.h>

namespace ninfer {

std::uint64_t hash64(std::span<const std::byte> data, std::uint64_t seed) noexcept {
    return XXH3_64bits_withSeed(data.data(), data.size(), seed);
}

Hash128 hash128(std::span<const std::byte> data, std::uint64_t seed) noexcept {
    const auto digest = XXH3_128bits_withSeed(data.data(), data.size(), seed);
    return {digest.low64, digest.high64};
}

struct Hasher128::State {
    XXH3_state_t value;
};

Hasher128::Hasher128(std::uint64_t seed) : state_(std::make_unique<State>()) { reset(seed); }

Hasher128::~Hasher128() = default;

void Hasher128::reset(std::uint64_t seed) noexcept {
    XXH3_128bits_reset_withSeed(&state_->value, seed);
}

void Hasher128::update(std::span<const std::byte> data) noexcept {
    if (!data.empty()) XXH3_128bits_update(&state_->value, data.data(), data.size());
}

Hash128 Hasher128::finish() const noexcept {
    const auto digest = XXH3_128bits_digest(&state_->value);
    return {digest.low64, digest.high64};
}

} // namespace ninfer
