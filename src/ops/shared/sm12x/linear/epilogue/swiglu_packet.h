#pragma once

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x {

enum class SwiGluPacketKind : std::uint8_t {
    None          = 0,
    Nvfp4RowMajor = 1,
    Nvfp4Tiled128 = 2,
    Nvfp4Tiled256 = 3,
    Mxfp8         = 4,
};

struct SwiGluPacketDesc {
    SwiGluPacketKind kind      = SwiGluPacketKind::None;
    std::uint8_t* codes        = nullptr;
    std::uint8_t* scales       = nullptr;
    __nv_bfloat16* opt_bf16    = nullptr;
    std::int32_t half_rows     = 0;
    std::int32_t tokens        = 0;
    std::int32_t padded_tokens = 0;
    float input_scale          = 1.0F;
};

} // namespace ninfer::ops::sm12x
