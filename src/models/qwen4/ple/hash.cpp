#include "models/qwen4/ple/hash.h"

#include "core/math_util.h"

#if defined(_MSC_VER)
#include <intrin.h> // __umulh
#endif

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen4::ple {
namespace {

// floor(2^64 / v) and the high half of a 64x64 product, computed with the u128
// limb helpers on MSVC and native __uint128_t elsewhere.
#if defined(_MSC_VER)
inline std::uint64_t reciprocal_2_64_over(std::uint64_t v) {
    // 2^64 / v: the quotient fits uint64 for v >= 1 (v == 1 short-circuits).
    // Long division: the dividend's high limb is 1, so the quotient cannot exceed
    // uint64; compute bit by bit is unnecessary - (2^64 - v) / v + 1 rearranges it
    // into an exact 64-bit division because (2^64 - v) < 2^64.
    return v <= 1 ? ~std::uint64_t{0} : (UINT64_MAX - v) / v + 1;
}
inline std::uint64_t high_product(std::uint64_t a, std::uint64_t b) { return __umulh(a, b); }
#else
inline std::uint64_t reciprocal_2_64_over(std::uint64_t v) {
    return static_cast<std::uint64_t>((__uint128_t{1} << 64) / v);
}
inline std::uint64_t high_product(std::uint64_t a, std::uint64_t b) {
    return static_cast<std::uint64_t>((__uint128_t{a} * b) >> 64);
}
#endif

} // namespace

TokenHasher::TokenHasher(const HashControls& controls) {
    std::copy(controls.multipliers.begin(), controls.multipliers.end(), multipliers_.begin());
    for (std::size_t h = 0; h < kHeads; ++h) {
        if (controls.vocab_sizes[h] <= 0 || controls.offsets[h] < 0 ||
            std::uint64_t(controls.offsets[h]) > std::numeric_limits<std::uint32_t>::max() ||
            std::uint64_t(controls.vocab_sizes[h] - 1) >
                std::numeric_limits<std::uint32_t>::max() - std::uint64_t(controls.offsets[h]))
            throw std::invalid_argument("PLE hash head exceeds U32 rows");
        const auto vocab = static_cast<std::uint64_t>(controls.vocab_sizes[h]);
        // floor(2^64 / vocab) underestimates the unsigned quotient by at most one.
        heads_[h] = {vocab,
                     vocab == 1 ? 0 : reciprocal_2_64_over(vocab),
                     static_cast<std::uint32_t>(controls.offsets[h])};
    }
}

void TokenHasher::hash(std::span<const std::int32_t> ids, std::array<std::int32_t, 2> tail,
                       std::int32_t eos, std::span<std::uint32_t> output) const {
    if (output.size() / kHeads != ids.size() || output.size() % kHeads || eos < 0 || tail[0] < 0 ||
        tail[1] < 0)
        throw std::invalid_argument("invalid PLE hash operands");
    for (auto id : ids)
        if (id < 0) throw std::invalid_argument("negative PLE token ID");
    for (std::size_t t = 0; t < ids.size(); ++t) {
        const auto older = tail[1] == eos ? eos : tail[0];
        const auto pair =
            std::uint64_t(ids[t]) * multipliers_[0] ^ std::uint64_t(tail[1]) * multipliers_[1];
        const auto triple = pair ^ std::uint64_t(older) * multipliers_[2];
        for (std::size_t h = 0; h < kHeads; ++h) {
            const auto word      = h < 8 ? pair : triple;
            const bool negative  = word >> 63;
            const auto magnitude = negative ? -word : word;
            const auto& head     = heads_[h];
            std::uint64_t index  = 0;
            if (head.vocab != 1) {
                const auto quotient = high_product(magnitude, head.reciprocal);
                index = magnitude - quotient * head.vocab;
                if (index >= head.vocab) index -= head.vocab;
                if (negative && index) index = head.vocab - index;
            }
            output[t * kHeads + h] = head.offset + static_cast<std::uint32_t>(index);
        }
        tail = {tail[1], ids[t]};
    }
}

} // namespace ninfer::models::qwen4::ple
