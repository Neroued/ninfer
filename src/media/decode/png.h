#pragma once

#include "ninfer/media/decode.h"

namespace ninfer::media::decode::detail {

ImageInfo inspect_png(std::span<const std::uint8_t> bytes, const Policy& policy);
Image decode_png(std::span<const std::uint8_t> bytes, const Policy& policy,
                 AlphaComposite alpha_mode);

} // namespace ninfer::media::decode::detail
