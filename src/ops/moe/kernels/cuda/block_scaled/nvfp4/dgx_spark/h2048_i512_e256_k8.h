#pragma once

#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/moe/kernels/cuda/block_scaled/clamped/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"
#include "ops/moe/kernels/cuda/launch.h"

#include <array>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

using Shape       = SwiGLUH2048I512E256K8;
namespace grouped = block_scaled::clamped;

inline constexpr int kDecode        = 1;
inline constexpr int kSingleBlock   = 64;
inline constexpr int kSharedA8      = 128;
inline constexpr int kGroupedA4Load = 16, kAdaptiveLast = 256;
inline constexpr std::array kAllocationBoundaries{
    2, kGroupedA4Load, kSingleBlock + 1, kSharedA8, kAdaptiveLast, kAdaptiveLast + 1, 1025};

inline constexpr bool a16_compensated(int tokens) { return tokens <= kAdaptiveLast; }

inline int job_columns(int tokens) {
    return tokens <= 64 ? 16 : tokens <= 256 ? 32 : tokens <= 1024 ? 64 : 128;
}

inline bool shared_a8(int tokens, LinearPolicy policy) {
    return tokens >= kSharedA8 && allows_a8(policy);
}

struct Storage {
    grouped::Storage experts;
    int* histograms      = nullptr;
    int* a4_selected     = nullptr;
    void* decode_product = nullptr;
    Tensor shared_product;
    Fp8A8Workspace shared_quantized;
};

template <class Arena>
Storage allocate(Arena& arena, const SwiGLUProfile& profile, const SwiGLUProfile* shared,
                 int tokens, ExpertSubsetKind subset) {
    Storage s;
    constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
    if (shared) {
        s.shared_product   = arena.alloc(DType::BF16, {I, tokens});
        const int features = shared_a8(tokens, shared->gate_up_policy) ? H
                             : shared_a8(tokens, shared->down_policy)  ? I
                                                                       : 0;
        if (features) s.shared_quantized = allocate_fp8_a8_workspace(arena, tokens, features);
    }
    if (subset == ExpertSubsetKind::None) return s;

    if (tokens == kDecode) {
        s.decode_product = arena.alloc(DType::BF16, {I, K}).data;
        return s;
    }

    const auto ints = [&](int count) {
        return static_cast<int*>(arena.alloc(DType::I32, {count}).data);
    };
    auto& e               = s.experts;
    const int assignments = K * tokens;
    const bool allow_a4   = tokens >= kGroupedA4Load && allows_a4(profile.gate_up_policy) &&
                          allows_a4(profile.down_policy);
    const bool compensated = a16_compensated(tokens);
    const int jobs         = assignments / job_columns(tokens) + E;
    e.groups               = {ints(E), ints(E + 1),       ints(E), ints(jobs), ints(jobs),
                              ints(1), ints(assignments), nullptr, ints(3)};
    // A4 and the A16 fallback own mutually exclusive representations.
    static_assert(I * 9 / 16 + H * 9 / 16 / K <= I * sizeof(std::uint16_t));
    const std::size_t product_bytes =
        std::size_t(assignments) * I * (compensated ? sizeof(float) : sizeof(std::uint16_t));
    auto* data = static_cast<std::uint8_t*>(arena.alloc_bytes(product_bytes).data);
    if (data) {
        s.histograms  = reinterpret_cast<int*>(data);
        e.a16_product = {
            reinterpret_cast<std::uint16_t*>(data),
            compensated ? reinterpret_cast<std::uint16_t*>(data) + std::size_t(assignments) * I
                        : nullptr};
        if (allow_a4) {
            e.product_codes  = data;
            e.product_scales = data + std::size_t(assignments) * (I / 2);
            e.input_codes    = static_cast<std::uint8_t*>(e.product_scales) +
                            std::size_t(assignments) * (I / 16);
            e.input_scales = e.input_codes + std::size_t(tokens) * (H / 2);
        }
    }
    if (allow_a4 && tokens <= kAdaptiveLast) s.a4_selected = ints(1);
    e.routed_sum = static_cast<float*>(arena.alloc(DType::FP32, {H, tokens}).data);
    return s;
}

void launch(const Tensor&, const SwiGLUProfile&, const CudaSwiGLUExperts&, const ExpertRoutes&,
            ExpertSubset, const ScaledSwiGLUTerm*, MoeEpilogue, Tensor&, const Storage&,
            TokenValidity, CudaExecutionView, bool shared_prepared = false);

void launch_shared_gate(const Tensor&, const ScaledSwiGLUTerm&, const Storage&, CudaExecutionView,
                        bool input_prequantized = false);
void launch_shared_down(const Tensor&, const ScaledSwiGLUTerm&, MoeEpilogue, Tensor&,
                        const Storage&, TokenValidity, CudaExecutionView);
void launch_decode_down(const ExpertMatrixDeviceView&, const ExpertRoutes&, ExpertSubset,
                        const ScaledSwiGLUTerm&, MoeEpilogue, Tensor&, const Storage&,
                        TokenValidity, CudaExecutionView);
bool launch_decode_control_shared(const Tensor&, const MoeWeights&, const ExpertRoutes&,
                                  const Tensor&, const routing::RouteStorage&, const Storage&,
                                  TokenValidity, CudaExecutionView);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
