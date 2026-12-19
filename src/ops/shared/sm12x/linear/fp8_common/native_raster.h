#pragma once

#include "common/linear/routing_types.h"

namespace ninfer::ops::sm12x::fp8_native {

// Compile-time row swizzles used by the register-weight and paired MMA
// schedules. The offline cost bridge reconstructs the same launch metadata.
constexpr int row_group(QType type, int rows, int tokens, bool paired) {
    switch (type) {
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: return rows == 64 && tokens == 64 ? 8 : 2;
    case QType::MXFP8: return paired && tokens == 32 ? 2 : 8;
    default: return 0;
    }
}

constexpr int fixed_row_group(QType type, common::CostPrototype prototype,
                              common::ActivationPath path, int rows, int tokens, bool paired,
                              std::uint32_t id = 0) {
    if (prototype != common::CostPrototype::Compute) return 0;
    if (path == common::ActivationPath::A16) {
        if (int g = row_group(type, rows, tokens, paired); g > 0) return g;
        if ((type == QType::NVFP4 || type == QType::NVFP4_MUL) &&
            (id == 2034 || id == 2035 || id == 2037 || id == 2038 || id == 2039))
            return 8;
        return 0;
    }
    if (type == QType::MXFP8 && path == common::ActivationPath::A8) return 8;
    return 0;
}

constexpr common::RasterOrder fixed_raster_order(QType type, common::CostPrototype prototype,
                                                 common::ActivationPath path, int rows, int tokens,
                                                 bool paired, std::uint32_t id = 0) {
    if (fixed_row_group(type, prototype, path, rows, tokens, paired, id) > 0)
        return common::RasterOrder::GroupedRows;
    if (prototype != common::CostPrototype::Compute) return common::RasterOrder::TokenFast;
    switch (type) {
    case QType::FP8_E4M3FN_ROW_BF16:
        return path == common::ActivationPath::A16 ? common::RasterOrder::RowFast
                                                   : common::RasterOrder::TokenFast;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
    case QType::Q4_G64_FP16:
    case QType::Q8_G32_FP16: return common::RasterOrder::RowFast;
    default: return common::RasterOrder::TokenFast;
    }
}

} // namespace ninfer::ops::sm12x::fp8_native
