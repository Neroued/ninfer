#include "ninfer/hash.h"

#include <doctest.h>

#include <array>
#include <unordered_set>

using namespace ninfer;
using namespace std::string_view_literals;

TEST_CASE("XXH3 digests encode both halves and separate seeds") {
    CHECK(hash64(""sv) == 0x2d06800538d394c2ULL);
    CHECK(hash128(""sv) == Hash128{0x6001c324468d497fULL, 0x99aa06d3014798d8ULL});
    CHECK(hash64("abc"sv) == 0x78af5f94892f3950ULL);
    CHECK(hash128("abc"sv) == Hash128{0x78af5f94892f3950ULL, 0x06b05ab6733a6185ULL});
    CHECK(hash64("abc"sv) != hash64("abc"sv, 17));
    const std::unordered_set<Hash128> digests{hash128("abc"sv), hash128("abc"sv, 17)};
    CHECK(digests.size() == 2);
    CHECK(digests.contains(hash128("abc"sv, 17)));
}

TEST_CASE("Streaming digest matches unaligned one-shot input across chunk boundaries") {
    alignas(64) std::array<std::byte, 2049> storage;
    for (std::size_t i = 0; i < storage.size(); ++i)
        storage[i] = static_cast<std::byte>((i * 31 + i / 17) & 255);
    const auto bytes = std::span(storage).subspan(1);
    Hasher128 hasher;

    for (const auto seed : {0ULL, 17ULL}) {
        for (const auto size : {0U, 1U, 16U, 129U, 240U, 241U, 1024U, 2048U}) {
            CAPTURE(seed);
            CAPTURE(size);
            const auto input = bytes.first(size);
            hasher.reset(seed);
            hasher.update(std::span<const std::byte>{});
            const auto midpoint = input.size() / 2;
            hasher.update(input.first(midpoint));
            CHECK(hasher.finish() == hash128(input.first(midpoint), seed));
            hasher.update(input.subspan(midpoint));
            CHECK(hasher.finish() == hash128(input, seed));
        }
    }

    hasher.reset();
    hasher.update("left\0"sv);
    hasher.update("right"sv);
    CHECK(hasher.finish() == hash128("left\0right"sv));
}
