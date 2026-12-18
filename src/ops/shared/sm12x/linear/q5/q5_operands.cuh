#pragma once

#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/q5/q5_pool.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::sm12x::q5 {

// Zero-overhead single-segment split output tag. Routing guarantees
// boundary_gcd % split_row_granularity == 0 so every CTA tile resides inside
// a single 16B-aligned segment, resolved once per CTA via SingleSegTileBind.
struct Q5SingleSegOutput {
    common::LinearSplitPlan plan{};
};

template <class Output>
inline constexpr bool kIsQ5SingleSegOutput = std::is_same_v<Output, Q5SingleSegOutput>;

template <class Output>
__device__ __forceinline__ auto bind_q5_tile_output(const Output& output, int row0) {
    if constexpr (kIsQ5SingleSegOutput<Output>) {
        return SingleSegTileBind{}(output.plan, row0);
    } else {
        return output;
    }
}

template <class Output>
__device__ __forceinline__ auto bind_q5_shifted_output(const Output& output, int row0) {
    if constexpr (kIsQ5SingleSegOutput<Output>) {
        const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, row0);
        return ShiftedContiguousBf16Output{bound.data, bound.ld, -row0};
    } else {
        return output;
    }
}

struct Q5LinearOperands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const std::uint8_t* high;
    const std::uint8_t* scales;
    std::int32_t rows;
    std::int32_t k;
    std::int32_t tokens;
    std::int32_t padded_k;
};

inline void validate_q5_operands(const Q5LinearOperands& operands) {
    if (operands.rows <= 0 || operands.tokens <= 0 || operands.k <= 0 ||
        operands.padded_k < operands.k || operands.padded_k % 128 != 0) {
        throw std::invalid_argument(
            "Q5 templates require positive N/K/T and padded K aligned to 128");
    }
}

// High-occupancy 2D-tiled SingleSeg Uniform Split-K reducer.
// Each CTA binds one BM-row band once via SingleSegTileBind and reduces
// kTokTile tokens across 256 active threads (eliminating 1-warp CTA explosion on BM=16/32).
template <int BM, int FixedSplits, class Epilogue>
__global__ void q5_uniform_split_k_reduce_single_seg_kernel(
    const float* __restrict__ partials,
    const __grid_constant__ common::LinearSplitPlan plan, int m, int n, int runtime_splits,
    Epilogue epilogue) {
    static_assert(BM >= 8 && (BM % 8) == 0);
    constexpr int kVecRows = BM >> 3;
    constexpr int kTokTile = (256 / kVecRows) > 0 ? (256 / kVecRows) : 1;
    const int row0         = static_cast<int>(blockIdx.x) * BM;
    const int tok0         = static_cast<int>(blockIdx.y) * kTokTile;
    const auto out         = SingleSegTileBind{}(plan, row0);
    const std::size_t stride = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    const int parts          = FixedSplits > 0 ? FixedSplits : runtime_splits;
    pdl::wait_for_dependencies();
    const int active_toks = min(kTokTile, n - tok0);
    const int total_vecs  = kVecRows * active_toks;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_vecs;
         idx += static_cast<int>(blockDim.x)) {
        const int lt     = idx / kVecRows;
        const int vr     = idx - lt * kVecRows;
        const int r      = vr << 3;
        const int t      = tok0 + lt;
        const float* src = partials + static_cast<std::size_t>(t) * m + row0 + r;
        const auto* v0   = reinterpret_cast<const float4*>(src);
        float4 a         = v0[0];
        float4 b         = v0[1];
        if constexpr (FixedSplits > 0) {
#pragma unroll
            for (int s = 1; s < FixedSplits; ++s) {
                const auto* vs = reinterpret_cast<const float4*>(
                    src + static_cast<std::size_t>(s) * stride);
                a.x += vs[0].x;
                a.y += vs[0].y;
                a.z += vs[0].z;
                a.w += vs[0].w;
                b.x += vs[1].x;
                b.y += vs[1].y;
                b.z += vs[1].z;
                b.w += vs[1].w;
            }
        } else {
            for (int s = 1; s < parts; ++s) {
                const auto* vs = reinterpret_cast<const float4*>(
                    src + static_cast<std::size_t>(s) * stride);
                a.x += vs[0].x;
                a.y += vs[0].y;
                a.z += vs[0].z;
                a.w += vs[0].w;
                b.x += vs[1].x;
                b.y += vs[1].y;
                b.z += vs[1].z;
                b.w += vs[1].w;
            }
        }
        apply_epilogue_vec8(epilogue, row0 + r, t, a, b);
        out.store_vector(r, t, pack_float4x2_to_bf16_vec8(a, b));
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

// Unified Split-K reduction launcher supporting Contiguous + SingleSegSplit for
// both Uniform and TailWave Split-K modes.
template <int BM, int BN, class Output, class Epilogue>
inline void launch_q5_split_k_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                     std::int32_t m, std::int32_t n, Output output,
                                     Epilogue epilogue, cudaStream_t stream) {
    if constexpr (kIsQ5SingleSegOutput<Output> && BM >= 8 && (BM % 8) == 0) {
        if (sched.split_k_mode == common::SplitKMode::Uniform) {
            constexpr int kVecRows  = BM >> 3;
            constexpr int kTokTile  = (256 / kVecRows) > 0 ? (256 / kVecRows) : 1;
            const unsigned blocks_x = static_cast<unsigned>(m / BM);
            const unsigned blocks_y = static_cast<unsigned>((n + kTokTile - 1) / kTokTile);
            const pdl::LaunchConfig lcfg{dim3(blocks_x, blocks_y, 1), dim3(256, 1, 1), 0, stream};
            auto run = [&]<int Fixed>() {
                CUDA_CHECK(pdl::launch_dependent(
                    lcfg, q5_uniform_split_k_reduce_single_seg_kernel<BM, Fixed, Epilogue>,
                    partials, output.plan, m, n, sched.uniform_splits, epilogue));
            };
            switch (sched.uniform_splits) {
            case 2: run.template operator()<2>(); return;
            case 3: run.template operator()<3>(); return;
            case 4: run.template operator()<4>(); return;
            case 5: run.template operator()<5>(); return;
            case 6: run.template operator()<6>(); return;
            case 8: run.template operator()<8>(); return;
            default: run.template operator()<0>(); return;
            }
        } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
            constexpr int kTileVecs = (BM >> 3) * BN;
            const unsigned chunks   = static_cast<unsigned>((kTileVecs + 127) / 128);
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(sched.tail_tiles), chunks, 1), dim3(128, 1, 1), 0,
                stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, tail_wave_split_k_reduce_single_seg<BM, BN, Epilogue>, partials, sched,
                output.plan, n, epilogue));
        }
    } else {
        launch_split_k_reduce(sched, partials, m, n, BM, BN, output, epilogue, stream);
    }
}

template <class Fn>
inline void with_q5_output_epilogue(const Q5LaunchArgs& a, Fn&& fn) {
    if (a.is_split) {
        if (a.residual != nullptr) {
            throw std::invalid_argument("Q5 linear_split does not support residual epilogue");
        }
        const Q5SingleSegOutput out{a.split};
        if (a.bias != nullptr) {
            fn(out, BiasEpilogue{a.bias});
        } else {
            fn(out, IdentityEpilogue{});
        }
        return;
    }
    const ContiguousBf16Output out{a.out, a.rows};
    if (a.bias != nullptr && a.residual != nullptr) {
        fn(out, BiasResidualEpilogue{a.bias, a.residual, a.residual_ld});
    } else if (a.bias != nullptr) {
        fn(out, BiasEpilogue{a.bias});
    } else if (a.residual != nullptr) {
        fn(out, ResidualEpilogue{a.residual, a.residual_ld});
    } else {
        fn(out, IdentityEpilogue{});
    }
}

} // namespace ninfer::ops::sm12x::q5
