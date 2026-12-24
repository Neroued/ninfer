#pragma once

#include "quant_abi.h"

namespace {
constexpr uint64_t capabilities = NINFER_QUANT_CAP_FP4_G256 | NINFER_QUANT_CAP_INT4_ROW |
                                  NINFER_QUANT_CAP_INT8_ROW | NINFER_QUANT_CAP_FP8_ROW |
                                  NINFER_QUANT_CAP_FP8_BLOCK128 | NINFER_QUANT_CAP_MXFP8 |
                                  NINFER_QUANT_CAP_STORED_SCALE | NINFER_QUANT_CAP_GROUPED_FP16;
}
