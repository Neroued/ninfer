#pragma once

#include "models/qwen4/ple/parameters.h"

namespace ninfer::models::qwen4::ple {

// Produces 16 global rows per raw ID, in head order. Multiplication wraps modulo 2^64;
// the XOR word is interpreted as signed before positive modulo. Tail is oldest first.
// Missing history is supplied as eos. A preceding eos masks only this lookup's older ID.
// Inputs are nonnegative IDs; output has exactly 16*ids.size() words and is disjoint.
class TokenHasher {
public:
    explicit TokenHasher(const HashControls&);
    void hash(std::span<const std::int32_t> ids, std::array<std::int32_t, 2> tail, std::int32_t eos,
              std::span<std::uint32_t> output) const;
private:
    struct Head {
        std::uint64_t vocab, reciprocal;
        std::uint32_t offset;
    };

    std::array<Head, kHeads> heads_;
    std::array<std::uint64_t, 3> multipliers_;
};

} // namespace ninfer::models::qwen4::ple
