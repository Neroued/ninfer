#pragma once

#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/q6/q6_pool.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::sm12x::q6 {

// Zero-overhead single-segment split output tag. Every CTA tile is guaranteed by
// routing (boundary_gcd % bm == 0) to reside inside a single 16B-aligned segment,
// resolved once per CTA via SingleSegTileBind{}(plan, row0).
struct Q6SingleSegOutput {
    common::LinearSplitPlan plan{};
};

struct Q6LinearOperands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const std::uint8_t* high;
    const std::uint8_t* scales;
    std::int32_t rows;
    std::int32_t k;
    std::int32_t tokens;
    std::int32_t padded_k;
};

inline void validate_q6_operands(const Q6LinearOperands& operands) {
    if (operands.rows <= 0 || operands.tokens <= 0 || operands.k <= 0 || operands.k % 128 != 0 ||
        operands.padded_k < operands.k || operands.padded_k % 128 != 0) {
        throw std::invalid_argument(
            "Q6 templates require positive N/T and K/padded K aligned to 128");
    }
}

template <class Fn>
inline void with_q6_output_epilogue(const Q6LaunchArgs& a, Fn&& fn) {
    if (a.is_split) {
        if (a.residual != nullptr) {
            throw std::invalid_argument("Q6 linear_split does not support residual epilogue");
        }
        const Q6SingleSegOutput out{a.split};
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

// Packs multiple tokens into each 128-thread CTA for the same BM-row tile so
// SingleSegTileBind runs once per CTA while keeping high SM fill and unrolled ILP.
template <int BM, int FixedParts, class Epilogue>
__global__ void q6_uniform_split_k_reduce_single_seg(
    const float* __restrict__ partials, const __grid_constant__ common::LinearSplitPlan plan,
    int m, int n, int parts, Epilogue epilogue) {
    static_assert(BM >= 8 && (BM % 8) == 0);
    constexpr int kVecsPerTok = BM / 8;
    constexpr int kThreads    = 128;
    static_assert((kThreads % kVecsPerTok) == 0);
    constexpr int kToksPerCta = kThreads / kVecsPerTok;

    const int row0 = static_cast<int>(blockIdx.x) * BM;
    const auto out = SingleSegTileBind{}(plan, row0);
    pdl::wait_for_dependencies();

    const int tid       = static_cast<int>(threadIdx.x);
    const int local_tok = tid / kVecsPerTok;
    const int local_vec = tid - local_tok * kVecsPerTok;
    const int t         = static_cast<int>(blockIdx.y) * kToksPerCta + local_tok;
    if (t < n) {
        const int r               = local_vec * 8;
        const std::size_t stride  = static_cast<std::size_t>(m) * n;
        const float* const base_p = partials + static_cast<std::size_t>(t) * m + row0 + r;
        const auto* v0            = reinterpret_cast<const float4*>(base_p);
        float4 a                  = v0[0];
        float4 b                  = v0[1];
        if constexpr (FixedParts > 0) {
#pragma unroll
            for (int p = 1; p < FixedParts; ++p) {
                const auto* vp = reinterpret_cast<const float4*>(base_p + p * stride);
                a.x += vp[0].x;
                a.y += vp[0].y;
                a.z += vp[0].z;
                a.w += vp[0].w;
                b.x += vp[1].x;
                b.y += vp[1].y;
                b.z += vp[1].z;
                b.w += vp[1].w;
            }
        } else {
            for (int p = 1; p < parts; ++p) {
                const auto* vp = reinterpret_cast<const float4*>(base_p + p * stride);
                a.x += vp[0].x;
                a.y += vp[0].y;
                a.z += vp[0].z;
                a.w += vp[0].w;
                b.x += vp[1].x;
                b.y += vp[1].y;
                b.z += vp[1].z;
                b.w += vp[1].w;
            }
        }
        apply_epilogue_vec8(epilogue, row0 + r, t, a, b);
        out.store_vector(r, t, pack_float4x2_to_bf16_vec8(a, b));
    }
    if (tid == 0) { pdl::trigger_dependents(); }
}

template <int BM, int BN, class Output, class Epilogue>
inline void launch_q6_split_k_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                     std::int32_t m, std::int32_t n, Output output,
                                     Epilogue epilogue, cudaStream_t stream) {
    if constexpr (std::is_same_v<Output, Q6SingleSegOutput>) {
        static_assert(BM >= 8 && (BM % 8) == 0);
        if (sched.split_k_mode == common::SplitKMode::Uniform) {
            constexpr int kVecsPerTok = BM / 8;
            constexpr int kToksPerCta = 128 / kVecsPerTok;
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(m / BM),
                     static_cast<unsigned>((n + kToksPerCta - 1) / kToksPerCta)),
                dim3(128), 0, stream};
            auto run = [&]<int Fixed>() {
                CUDA_CHECK(pdl::launch_dependent(
                    lcfg, q6_uniform_split_k_reduce_single_seg<BM, Fixed, Epilogue>, partials,
                    output.plan, m, n, sched.uniform_splits, epilogue));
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
                dim3(static_cast<unsigned>(sched.tail_tiles), chunks), dim3(128), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, tail_wave_split_k_reduce_single_seg<BM, BN, Epilogue>, partials, sched,
                output.plan, n, epilogue));
        }
    } else {
        launch_split_k_reduce(sched, partials, m, n, BM, BN, output, epilogue, stream);
    }
}

} // namespace ninfer::ops::sm12x::q6
