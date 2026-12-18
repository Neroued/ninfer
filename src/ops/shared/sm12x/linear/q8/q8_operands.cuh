#pragma once

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/q8/q8_pool.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::sm12x::q8 {

// Zero-overhead single-segment split output tag. Routing guarantees
// boundary_gcd % split_row_granularity == 0 so every CTA tile resides inside
// one 16B-aligned segment, resolved once per CTA via SingleSegTileBind.
struct SingleSegBf16Output {
    common::LinearSplitPlan plan{};
};

template <class Output>
__device__ __forceinline__ auto q8_bind_output(const Output& output, int row0) {
    if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
        const auto bound = SingleSegTileBind{}(output.plan, row0);
        return ShiftedContiguousBf16Output{bound.data, bound.ld, -row0};
    } else {
        return output;
    }
}

template <class Schedule, class Epilogue, class Output>
inline constexpr int q8_mma_shared_bytes = [] {
    constexpr int ep_bytes = [] {
        if constexpr (requires { Epilogue::template kSharedBytesFor<Schedule, Output>; }) {
            return static_cast<int>(Epilogue::template kSharedBytesFor<Schedule, Output>);
        } else if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; }) {
            return static_cast<int>(Epilogue::template kSharedBytes<Schedule>);
        } else {
            return 0;
        }
    }();
    return Schedule::kSharedBytes > ep_bytes ? Schedule::kSharedBytes : ep_bytes;
}();

template <int BM, class Epilogue>
__global__ void q8_uniform_split_k_reduce_single_seg(
    const float* __restrict__ partials, const __grid_constant__ common::LinearSplitPlan plan,
    std::int32_t m, std::int32_t n, std::int32_t parts, Epilogue epilogue) {
    static_assert(BM % 8 == 0 && (BM / 8) <= 256);
    constexpr int kVecsPerRowTile = BM / 8;
    constexpr int kToksPerCta     = 256 / kVecsPerRowTile;
    const int row0                = static_cast<int>(blockIdx.x) * BM;
    const auto out                = SingleSegTileBind{}(plan, row0);
    const int tid                 = static_cast<int>(threadIdx.x);
    const int v                   = tid % kVecsPerRowTile;
    const int lt                  = tid / kVecsPerRowTile;
    const int t                   = static_cast<int>(blockIdx.y) * kToksPerCta + lt;
    pdl::wait_for_dependencies();
    if (lt < kToksPerCta && t < n) {
        reduce_bound_vec8(partials + static_cast<std::size_t>(t) * m + row0 + v * 8,
                          static_cast<std::size_t>(m) * n, parts, out, epilogue, row0, v * 8, t);
    }
    if (tid == 0) { pdl::trigger_dependents(); }
}

template <int BM, int BN, class Output, class Epilogue>
inline void launch_q8_split_k_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                     std::int32_t m, std::int32_t n, Output output,
                                     Epilogue epilogue, cudaStream_t stream) {
    if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
        if (sched.split_k_mode == common::SplitKMode::Uniform) {
            constexpr int kVecsPerRowTile = BM / 8;
            constexpr int kToksPerCta     = 256 / kVecsPerRowTile;
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(m / BM),
                     static_cast<unsigned>(common::div_up(n, kToksPerCta))),
                dim3(256), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, q8_uniform_split_k_reduce_single_seg<BM, Epilogue>, partials, output.plan, m,
                n, sched.uniform_splits, epilogue));
        } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
            const int tile_vecs = (BM >> 3) * BN;
            const int chunks    = (tile_vecs + 127) / 128;
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(sched.tail_tiles), static_cast<unsigned>(chunks)),
                dim3(128), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, tail_wave_split_k_reduce_single_seg<BM, BN, Epilogue>, partials, sched,
                output.plan, n, epilogue));
        }
    } else {
        launch_split_k_reduce(sched, partials, m, n, BM, BN, output, epilogue, stream);
    }
}

[[nodiscard]] inline RuntimeTileSchedule
q8_make_chunked_schedule(std::int32_t rows_out, std::int32_t tokens, std::int32_t bm_out,
                         std::int32_t bn, std::int32_t total_chunks,
                         std::int32_t min_chunks_per_part, bool allow_split_k,
                         const RuntimeTileSchedule* sched, common::RasterPlan fallback_raster) {
    const std::int32_t tiles_m    = common::div_up(rows_out, bm_out);
    const std::int32_t tiles_n    = common::div_up(tokens, bn);
    const std::int32_t base_tiles = tiles_m * tiles_n;
    const bool sched_matches =
        (sched != nullptr && sched->tiles_m == tiles_m && sched->tiles_n == tiles_n);
    const common::RasterPlan raster =
        sched_matches ? common::RasterPlan{sched->raster_order, sched->group_size}
                      : fallback_raster;
    common::SplitKPlan eff_sk{};
    const std::int32_t max_parts = std::max<std::int32_t>(1, total_chunks / min_chunks_per_part);
    if (allow_split_k && sched != nullptr && max_parts >= 2) {
        if (sched->split_k_mode == common::SplitKMode::Uniform && sched->uniform_splits > 1) {
            const std::int32_t parts = std::min<std::int32_t>(sched->uniform_splits, max_parts);
            if (parts >= 2) {
                eff_sk.mode   = common::SplitKMode::Uniform;
                eff_sk.splits = parts;
            }
        } else if (sched->split_k_mode == common::SplitKMode::TailWave && sched->tail_tiles > 0 &&
                   sched->full_tiles + sched->tail_tiles == base_tiles &&
                   sched->split_ctas > sched->tail_tiles) {
            const std::int32_t ctas =
                std::min<std::int32_t>(sched->split_ctas, sched->tail_tiles * max_parts);
            if (ctas > sched->tail_tiles) {
                eff_sk.mode       = common::SplitKMode::TailWave;
                eff_sk.full_tiles = sched->full_tiles;
                eff_sk.tail_tiles = sched->tail_tiles;
                eff_sk.split_ctas = ctas;
            }
        }
    }
    return make_runtime_schedule(rows_out, tokens, total_chunks, bm_out, bn, 1, raster, eff_sk);
}

struct Q8LinearOperands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    std::int32_t rows;
    std::int32_t k;
    std::int32_t tokens;
    std::int32_t padded_k;
};

template <class Schedule>
struct Q8MmaIdentityRows {
    static constexpr int kOutputRowsPerCta = Schedule::kBlockRows;
    static constexpr int kTmaRowsPerPanel  = Schedule::kBlockRows;

    __device__ __forceinline__ int weight_row(int row0, int local_row, int) const {
        return row0 + local_row;
    }
};

inline void validate_q8_operands(const Q8LinearOperands& operands) {
    if (operands.rows <= 0 || operands.tokens <= 0 || operands.k <= 0 ||
        operands.padded_k < operands.k || operands.padded_k % 128 != 0) {
        throw std::invalid_argument(
            "Q8 templates require positive N/K/T and padded K aligned to 128");
    }
}

template <class Fn>
inline void with_q8_output_epilogue(const Q8LaunchArgs& a, Fn&& fn) {
    if (a.is_split) {
        if (a.residual != nullptr) {
            throw std::invalid_argument("Q8 linear_split does not support residual epilogue");
        }
        const SingleSegBf16Output out{a.split};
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

} // namespace ninfer::ops::sm12x::q8
