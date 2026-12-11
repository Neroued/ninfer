#pragma once

#include "common/activation_packet_encoding.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::cuda_detail {

// SM12x-private NVFP4 ActivationPacket layout sub-tags shared between shared/cuda/base,
// shared/sm12x/linear, and shared/sm12x/moe.
inline constexpr std::uint32_t kPktTagNvfp4RowMajor = 0x4E563430U;
inline constexpr std::uint32_t kPktTagNvfp4Tiled128 = 0x4E563431U;
inline constexpr std::uint32_t kPktTagNvfp4Tiled256 = 0x4E563432U;
inline constexpr std::uint32_t kPktTagNvfp4Auto     = 0x4E563433U;

[[nodiscard]] inline bool is_nvfp4_packet_kind(std::uint32_t kind) noexcept {
    return kind == kPktTagNvfp4RowMajor || kind == kPktTagNvfp4Tiled128 ||
           kind == kPktTagNvfp4Tiled256 || kind == kPktTagNvfp4Auto;
}

[[nodiscard]] inline std::uint32_t resolve_runtime_nvfp4_packet_kind(std::uint32_t plan_kind,
                                                                     std::int32_t tokens,
                                                                     std::int32_t k) noexcept {
    if (plan_kind == kPktTagNvfp4RowMajor || plan_kind == kPktTagNvfp4Tiled128 ||
        plan_kind == kPktTagNvfp4Tiled256) {
        return plan_kind;
    }
    if ((k % 256) == 0) {
        if (tokens >= 256) { return kPktTagNvfp4Tiled256; }
        if (tokens > 128) { return kPktTagNvfp4Tiled128; }
    }
    return kPktTagNvfp4RowMajor;
}

[[nodiscard]] inline common::PacketSubBuffers
compute_cuda_packet_subbuffers(std::uint32_t runtime_kind, std::int32_t tokens,
                               std::int32_t k) noexcept {
    if (is_nvfp4_packet_kind(runtime_kind)) {
        common::PacketSubBuffers b{};
        const std::int32_t tile_tokens =
            runtime_kind == kPktTagNvfp4Tiled256 ? 256
            : (runtime_kind == kPktTagNvfp4Tiled128 ? 128 : 1);
        b.padded_tokens = common::round_up(tokens, tile_tokens);
        b.code_bytes    = static_cast<std::size_t>(tokens) * (static_cast<std::size_t>(k) / 2ULL);
        b.scale_offset  = common::align_up<256>(b.code_bytes);
        b.scale_bytes =
            static_cast<std::size_t>(b.padded_tokens) * (static_cast<std::size_t>(k) / 16ULL);
        b.quant_bytes = b.scale_offset + common::align_up<256>(b.scale_bytes);
        return b;
    }
    return common::compute_standard_packet_subbuffers(runtime_kind, tokens, k);
}

} // namespace ninfer::ops::cuda_detail
