#include "ninfer/hash.h"

#include <xxhash.h>

#include <cstring>

namespace ninfer {
namespace {

static_assert(sizeof(XXH3_state_t) <= 640, "Hasher128 inline storage too small for XXH3_state_t");
static_assert(alignof(XXH3_state_t) <= 64, "Hasher128 inline alignment too small for XXH3_state_t");

XXH3_state_t* as_state(std::array<std::byte, 640>& s) noexcept {
    return reinterpret_cast<XXH3_state_t*>(s.data());
}

const XXH3_state_t* as_state(const std::array<std::byte, 640>& s) noexcept {
    return reinterpret_cast<const XXH3_state_t*>(s.data());
}

} // namespace

std::uint64_t hash64(std::span<const std::byte> data, std::uint64_t seed) noexcept {
    return XXH3_64bits_withSeed(data.data(), data.size(), seed);
}

Hash128 hash128(std::span<const std::byte> data, std::uint64_t seed) noexcept {
    const auto digest = XXH3_128bits_withSeed(data.data(), data.size(), seed);
    return {digest.low64, digest.high64};
}

Hasher128::Hasher128(std::uint64_t seed) noexcept { reset(seed); }

void Hasher128::reset(std::uint64_t seed) noexcept {
    XXH3_128bits_reset_withSeed(as_state(storage_), seed);
}

void Hasher128::update(std::span<const std::byte> data) noexcept {
    if (!data.empty()) XXH3_128bits_update(as_state(storage_), data.data(), data.size());
}

Hash128 Hasher128::finish() const noexcept {
    const auto digest = XXH3_128bits_digest(as_state(storage_));
    return {digest.low64, digest.high64};
}

} // namespace ninfer
