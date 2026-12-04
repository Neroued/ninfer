#pragma once

#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/moe/kernels/cuda/block_scaled/clamped/launch.h"
#include "ops/moe/kernels/cuda/groupwise_int/workspace.h"
#include "ops/moe/kernels/cuda/routing/launch.h"

#include <array>
#include <cuda_bf16.h>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

using Shape       = SwiGLUH2048I512E256K8;
namespace grouped = block_scaled::clamped;

inline constexpr int kDecode = 1, kSingleBlock = 32, kWide = 128;
inline constexpr int kShortLoad = 8, kMediumLoad = 32, kWideA4Tokens = 512;
inline constexpr int kWideA4Reuse    = 96;
inline constexpr int kMinimumA4Reuse = 12;
inline constexpr int kSharedMma      = 16;
inline constexpr int kSharedA8       = 49;
inline constexpr std::array kAllocationBoundaries{
    2, kMinimumA4Reuse, 17, kSingleBlock + 1, kSharedA8, kWide};

inline int job_columns(int tokens) { return tokens <= 16 ? 16 : tokens < kWide ? 32 : 64; }

inline bool allow_a4(const SwiGLUProfile& profile, int tokens) {
    return tokens >= kMinimumA4Reuse && allows_a4(profile.gate_up_policy) &&
           allows_a4(profile.down_policy);
}

inline bool shared_a8(int tokens, LinearPolicy policy) {
    return tokens >= kSharedA8 && allows_a8(policy);
}

struct Storage {
    grouped::Storage experts;
    __nv_bfloat16* decode_product = nullptr;
    float* vector_product         = nullptr;
    int* selected                 = nullptr;
    int* packed_routes            = nullptr;
    Tensor shared_product;
    Fp8A8Workspace shared_quantized;
    groupwise_int::ExpertStorage shared_q8;
    Tensor shared_q8_output;
};

template <class Arena>
Storage allocate(Arena& arena, const SwiGLUProfile& profile, const SwiGLUProfile* shared,
                 int tokens, ExpertSubsetKind subset) {
    Storage s;
    constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
    const int assignments = K * tokens;
    if (shared) {
        if (shared->gate_up_type == QType::FP8_E4M3FN_ROW_BF16) {
            s.shared_product    = arena.alloc(DType::BF16, {I, tokens});
            const int quantized = shared_a8(tokens, shared->gate_up_policy) ? H
                                  : shared_a8(tokens, shared->down_policy)  ? I
                                                                            : 0;
            if (quantized) s.shared_quantized = allocate_fp8_a8_workspace(arena, tokens, quantized);
        } else {
            s.shared_q8        = groupwise_int::allocate_shared(arena, tokens);
            s.shared_q8_output = arena.alloc(DType::FP32, {H, tokens});
        }
    }
    if (subset == ExpertSubsetKind::None) return s;

    const auto bytes = [&](std::size_t count) {
        return static_cast<std::uint8_t*>(arena.alloc_bytes(count).data);
    };
    const auto ints = [&](int count) {
        return static_cast<int*>(arena.alloc(DType::I32, {count}).data);
    };
    auto& e = s.experts;
    if (tokens == kDecode) {
        s.decode_product =
            static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {I, assignments}).data);
    } else {
        const int jobs = assignments / job_columns(tokens) + E;
        e.groups       = {ints(E),           ints(E + 1), tokens > kSingleBlock ? ints(E) : nullptr,
                          ints(jobs),        ints(jobs),  ints(1),
                          ints(assignments), nullptr,     ints(3)};
        s.selected     = ints(1);
        // The vector and grouped projection paths use mutually exclusive representations.
        const auto product = bytes(std::size_t(assignments) * I * sizeof(float));
        s.vector_product   = reinterpret_cast<float*>(product);
        e.a16_product      = {reinterpret_cast<std::uint16_t*>(product),
                              reinterpret_cast<std::uint16_t*>(product) + assignments * I};
        if (allow_a4(profile, tokens)) {
            e.product_codes  = product;
            e.product_scales = product + assignments * (I / 2);
            e.input_codes    = bytes(std::size_t(assignments) * (H / 2));
            e.input_scales   = bytes(std::size_t(assignments) * (H / 16));
            s.packed_routes  = ints(assignments);
        }
    }
    if (tokens > kDecode || (shared && shared->gate_up_type == QType::Q8_G32_FP16))
        e.routed_sum = static_cast<float*>(arena.alloc(DType::FP32, {H, tokens}).data);
    return s;
}

void launch(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& storage, TokenValidity validity,
            CudaExecutionView execution, bool programmatic = false, bool shared_prepared = false);

bool launch_decode_control_shared(const Tensor& x, const MoeWeights& weights,
                                  const ExpertRoutes& routes, const Tensor& coefficient,
                                  const routing::RouteStorage& router, const Storage& storage,
                                  TokenValidity validity, CudaExecutionView execution);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048

namespace ninfer::ops::detail::moe_routed::softcap::tma {

bool supports_h2048(const ExpertBankDeviceView& bank);
void contract_h2048(bool gate, int columns, const ExpertMatrixDeviceView& bank, float input_divisor,
                    float product_divisor, const moe_cuda::block_scaled::clamped::Storage& storage,
                    const float* coefficients, int jobs, int tokens, const int* selected,
                    int a4_route, CudaExecutionView execution);

} // namespace ninfer::ops::detail::moe_routed::softcap::tma
