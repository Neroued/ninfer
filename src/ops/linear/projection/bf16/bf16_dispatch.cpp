#include "ops/linear/projection/bf16/bf16_dispatch.h"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "core/platform.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Bf16Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
#if NINFER_TARGET_RTX5090
    ShapeEntry{32, 2304, select_bf16_n32_k2304},
    ShapeEntry{1024, 2304, select_bf16_n1024_k2304},
    ShapeEntry{768, 2304, select_bf16_n768_k2304},
    ShapeEntry{8576, 2304, select_bf16_n8576_k2304},
    ShapeEntry{10240, 2048, select_bf16_n10240_k2048},
    ShapeEntry{6528, 2304, select_bf16_n6528_k2304},
    ShapeEntry{5120, 2304, select_bf16_n5120_k2304},
    ShapeEntry{2048, 2304, select_bf16_n2048_k2304},
    ShapeEntry{18432, 2304, select_bf16_n18432_k2304},
    ShapeEntry{2304, 3072, select_bf16_n2304_k3072},
    ShapeEntry{200064, 2304, select_bf16_n200064_k2304},
    ShapeEntry{2304, 9216, select_bf16_n2304_k9216},
    ShapeEntry{3072, 1024, select_bf16_n3072_k1024},
    ShapeEntry{1024, 1024, select_bf16_n1024_k1024},
    ShapeEntry{4096, 1024, select_bf16_n4096_k1024},
    ShapeEntry{1024, 4096, select_bf16_n1024_k4096},
    ShapeEntry{1024, 1200, select_bf16_n1024_k1200},
    ShapeEntry{4096, 4096, select_bf16_n4096_k4096},
    ShapeEntry{2304, 4096, select_bf16_n2304_k4096},
#endif
#if NINFER_TARGET_SPARK
    ShapeEntry{2048, 20480, select_bf16_n2048_k20480},
    ShapeEntry{3072, 4096, select_bf16_n3072_k4096},
    ShapeEntry{12288, 4096, select_bf16_n12288_k4096},
    ShapeEntry{4096, 2048, select_bf16_n4096_k2048},
    ShapeEntry{4096, 6144, select_bf16_n4096_k6144},
    ShapeEntry{8192, 1024, select_bf16_n8192_k1024},
    ShapeEntry{1024, 4096, select_bf16_n1024_k4096},
    ShapeEntry{4096, 4096, select_bf16_n4096_k4096},
    ShapeEntry{20480, 4096, select_bf16_n20480_k4096},
    ShapeEntry{4096, 10240, select_bf16_n4096_k10240},
    ShapeEntry{1024, 1024, select_bf16_n1024_k1024},
    ShapeEntry{3072, 1024, select_bf16_n3072_k1024},
    ShapeEntry{1024, 1176, select_bf16_n1024_k1176},
    ShapeEntry{4096, 8192, select_bf16_n4096_k8192},
    ShapeEntry{16384, 1536, select_bf16_n16384_k1536},
    ShapeEntry{20480, 1536, select_bf16_n20480_k1536},
    ShapeEntry{1152, 2560, select_bf16_n1152_k2560},
    ShapeEntry{7296, 2560, select_bf16_n7296_k2560},
    ShapeEntry{640, 2560, select_bf16_n640_k2560},
    ShapeEntry{2560, 320, select_bf16_n2560_k320},
    ShapeEntry{77440, 4096, select_bf16_n77440_k4096},
    ShapeEntry{4096, 1024, select_bf16_n4096_k1024},
    ShapeEntry{2048, 4096, select_bf16_n2048_k4096},
    ShapeEntry{4096, 128, select_bf16_n4096_k128},
    ShapeEntry{288, 4096, select_bf16_n288_k4096},
    ShapeEntry{128, 4096, select_bf16_n128_k4096},
    ShapeEntry{256, 4096, select_bf16_n256_k4096},
    ShapeEntry{4096, 1536, select_bf16_n4096_k1536},
    ShapeEntry{2560, 3072, select_bf16_n2560_k3072},
    ShapeEntry{124160, 2560, select_bf16_n124160_k2560},
#endif
    ShapeEntry{14336, 5120, select_bf16_n14336_k5120},
    ShapeEntry{5120, 6144, select_bf16_n5120_k6144},
    ShapeEntry{48, 2560, select_bf16_n48_k2560},
    ShapeEntry{96, 2560, select_bf16_n96_k2560},
    ShapeEntry{1664, 2560, select_bf16_n1664_k2560},
    ShapeEntry{324, 10240, select_bf16_n324_k10240},
    ShapeEntry{320, 10240, select_bf16_n320_k10240},
    ShapeEntry{10240, 320, select_bf16_n10240_k320},
    ShapeEntry{12800, 2560, select_bf16_n12800_k2560},
    ShapeEntry{248320, 2560, select_bf16_n248320_k2560},
    ShapeEntry{13952, 2560, select_bf16_n13952_k2560},
    ShapeEntry{2560, 6144, select_bf16_n2560_k6144},
    ShapeEntry{2560, 2560, select_bf16_n2560_k2560},
    ShapeEntry{1152, 1536, select_bf16_n1152_k1536},
    ShapeEntry{3456, 1152, select_bf16_n3456_k1152},
    ShapeEntry{1152, 1152, select_bf16_n1152_k1152},
    ShapeEntry{4304, 1152, select_bf16_n4304_k1152},
    ShapeEntry{1152, 4304, select_bf16_n1152_k4304},
    ShapeEntry{4608, 4608, select_bf16_n4608_k4608},
    ShapeEntry{2560, 4608, select_bf16_n2560_k4608},
    ShapeEntry{256, 2048, select_bf16_n256_k2048},
    ShapeEntry{256, 5120, select_bf16_n256_k5120},
};
} // namespace

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("bf16 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    throw std::invalid_argument("bf16 linear: unsupported shape");
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("bf16 linear: unsupported policy");
    return select_bf16_a16_launch(n, k, t);
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    select_bf16_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
