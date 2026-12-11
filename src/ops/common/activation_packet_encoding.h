#pragma once

#include "ninfer/core/tensor.h"
#include "common/numeric/math.h"

#include <bit>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::common {

// Standard cross-platform opaque ActivationPacket kind tags (low 32 bits of opaque_encoding_tag;
// high 32 bits carry an optional float scale). Target-private sub-layouts (e.g. SM12x NVFP4 tiled
// scales or backend-specific auxiliary reductions) live in src/ops/shared/<arch>/.
inline constexpr std::uint32_t kPktTagBf16Alias  = 0x42463136U;
inline constexpr std::uint32_t kPktTagBf16Copy   = 0x42463137U;
inline constexpr std::uint32_t kPktTagFp8RowA8   = 0x46503852U;
inline constexpr std::uint32_t kPktTagMxfp8A8    = 0x4D584638U;
inline constexpr std::uint32_t kPktTagFp8BlockA8 = 0x46503842U;

[[nodiscard]] inline std::uint64_t encode_packet_tag(std::uint32_t kind,
                                                     float scale = 1.0F) noexcept {
    return (static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(scale)) << 32) |
           static_cast<std::uint64_t>(kind);
}

[[nodiscard]] inline std::uint32_t packet_tag_kind(std::uint64_t tag) noexcept {
    return static_cast<std::uint32_t>(tag & 0xFFFFFFFFULL);
}

[[nodiscard]] inline float packet_tag_scale(std::uint64_t tag) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(tag >> 32));
}

struct PacketSubBuffers {
    std::size_t code_offset    = 0;
    std::size_t code_bytes     = 0;
    std::size_t scale_offset   = 0;
    std::size_t scale_bytes    = 0;
    std::size_t quant_bytes    = 0; // Aligned size of quantized payload (codes + scales)
    std::int32_t padded_tokens = 0;
};

[[nodiscard]] inline PacketSubBuffers
compute_standard_packet_subbuffers(std::uint32_t runtime_kind, std::int32_t tokens,
                                   std::int32_t k) noexcept {
    PacketSubBuffers b{};
    b.padded_tokens = tokens;
    if (runtime_kind == kPktTagFp8RowA8) {
        b.code_bytes   = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k);
        b.scale_offset = align_up<256>(b.code_bytes);
        b.scale_bytes  = static_cast<std::size_t>(tokens) * sizeof(float);
        b.quant_bytes  = b.scale_offset + align_up<256>(b.scale_bytes);
    } else if (runtime_kind == kPktTagMxfp8A8) {
        b.code_bytes   = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k);
        b.scale_offset = align_up<256>(b.code_bytes);
        b.scale_bytes  = static_cast<std::size_t>(tokens) * (static_cast<std::size_t>(k) / 32ULL);
        b.quant_bytes  = b.scale_offset + align_up<256>(b.scale_bytes);
    } else if (runtime_kind == kPktTagFp8BlockA8) {
        b.code_bytes   = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k);
        b.scale_offset = align_up<256>(b.code_bytes);
        b.scale_bytes  = static_cast<std::size_t>(tokens) * (static_cast<std::size_t>(k) / 128ULL) *
                         sizeof(float);
        b.quant_bytes  = b.scale_offset + align_up<256>(b.scale_bytes);
    }
    return b;
}

} // namespace ninfer::ops::common
