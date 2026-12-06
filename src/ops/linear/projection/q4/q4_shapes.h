#pragma once

#include "ops/linear/kernels/q4/q4_launch.h"

namespace ninfer::ops::detail {

[[nodiscard]] Q4Launch select_q4_n77440_k4096(std::int32_t tokens);

[[nodiscard]] Q4Launch select_q4_n1024_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n4096_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n5120_k6144(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n6144_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n7168_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n34816_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n131072_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n131072_k2048(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n248320_k2560(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n248320_k2048(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n248320_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n124160_k2560(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n3456_k1152(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n4304_k1152(std::int32_t tokens);

} // namespace ninfer::ops::detail
