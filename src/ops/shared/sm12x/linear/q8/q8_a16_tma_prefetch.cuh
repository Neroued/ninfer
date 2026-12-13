#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#pragma once

#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma.cuh"

namespace ninfer::ops::sm12x::q8 {

// Independent activation/code barriers permit weight lookahead without another
// decoded tile. Grouped raw transfers amortize code staging; scale bits remain
// in registers and decode retains the stored FP16 scale semantics.
template <int Rows, int Tokens, int WarpRows, int WarpTokens, int MinBlocks, int StaticK,
          int CodeGroup = 1, int RasterRows = 8, int Lookahead = 4>
struct Q8A16TmaPrefetchSchedule : Q8A16TmaMmaSchedule<Rows, Tokens, WarpRows, WarpTokens, MinBlocks,
                                                      RasterRows, StaticK, 64, true, true, true> {
    static_assert(CodeGroup == 1 || CodeGroup == 2);
    static_assert(StaticK == 0 || (StaticK >= 256 && StaticK % (128 * CodeGroup) == 0));
    static_assert(Lookahead > 0);
    static constexpr int kCodeGroup = CodeGroup, kCodeStages = 2, kLookahead = Lookahead;
    static constexpr int kSharedBytes =
        ((Rows * 128 + Tokens * 256 + 2 * Rows * 64 * CodeGroup + 32 + 1023) / 1024) * 1024;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <class S>
struct Q8A16TmaPrefetchStorage {
    alignas(1024) __nv_bfloat16 weights[S::kBlockRows * 64];
    alignas(1024) __nv_bfloat16 activations[2][S::kBlockTokens * 64];
    alignas(128) std::uint8_t codes[S::kCodeStages][S::kBlockRows * 64 * S::kCodeGroup];
    alignas(8) std::uint64_t ready[2], codes_ready[S::kCodeStages];
};

template <class Cfg, bool Full, class Output, class Epilogue, bool SplitK = false,
          class RowPolicy = Q8MmaIdentityRows<Cfg>>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void q8_a16_tma_prefetch_kernel(
    Q8LinearOperands operands, const __grid_constant__ Q8A16TmaDescriptors maps, Output output,
    Epilogue epilogue, int token_begin, int token_count,
    int raster_order = -1, int group_size = 1, float* __restrict__ split_partials = nullptr,
    int total_tokens = 0) {
    const auto* __restrict__ scales = operands.scales;
    const int m = operands.rows, k = Cfg::kStaticK > 0 ? Cfg::kStaticK : operands.k,
              n                     = token_begin + token_count;
    constexpr int BM                = Cfg::kBlockRows;
    constexpr int BN                = Cfg::kBlockTokens;
    constexpr int BK                = Cfg::kBlockK;
    constexpr int WM                = Cfg::kWarpRows;
    constexpr int WN                = Cfg::kWarpTokens;
    constexpr int MT                = Cfg::kMmaRows;
    constexpr int NT                = Cfg::kMmaTokens;
    constexpr int KSUB              = Cfg::kMmaKSteps;
    constexpr int kOutputRowsPerCta = RowPolicy::kOutputRowsPerCta;
    const RowPolicy row_policy{};

    using Storage = Q8A16TmaPrefetchStorage<Cfg>;
    static_assert(sizeof(Storage) == Cfg::kSharedBytes);
    extern __shared__ __align__(1024) unsigned char scratch[];
    auto& storage     = *reinterpret_cast<Storage*>(scratch);
    auto& As          = storage.weights;
    auto& Bs          = storage.activations;
    auto& Cr          = storage.codes;
    auto& ready       = storage.ready;
    auto& codes_ready = storage.codes_ready;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / Cfg::kWarpGridTokens;
    const int wn   = warp % Cfg::kWarpGridTokens;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    int bx = blockIdx.x, by = blockIdx.y;
    if (raster_order >= 0) {
        q8_dynamic_raster(raster_order, group_size, bx, by);
    } else if constexpr (Cfg::kRasterRows > 0) {
        const int linear = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);
        const int span   = Cfg::kRasterRows * int(gridDim.y);
        const int group  = linear / span;
        const int first  = group * Cfg::kRasterRows;
        const int active = min(Cfg::kRasterRows, int(gridDim.x) - first);
        const int within = linear - group * span;
        bx               = first + within % active;
        by               = within / active;
    }
    const int m0        = bx * kOutputRowsPerCta;
    const int n0        = token_begin + by * BN;
    const int kg        = k / 32;
    constexpr int Group = Cfg::kCodeGroup, Stages = Cfg::kCodeStages;
    const int total_groups = k / (BK * Group);
    int group_begin        = 0;
    int part_groups        = total_groups;
    if constexpr (SplitK) {
        const int split_idx = static_cast<int>(blockIdx.z);
        const int splits    = static_cast<int>(gridDim.z);
        const int per       = total_groups / splits;
        const int rem       = total_groups - per * splits;
        group_begin         = split_idx * per + (split_idx < rem ? split_idx : rem);
        part_groups         = per + (split_idx < rem ? 1 : 0);
    }
    const int part_tiles   = part_groups * Group;
    const int k_tile_begin = group_begin * Group;
    if (part_tiles == 0) { return; }

    float acc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    if (tid == 0) {
        for (int i = 0; i < 2; ++i) common::cta_mbarrier_init(&ready[i], 1);
        for (int i = 0; i < Stages; ++i) common::cta_mbarrier_init(&codes_ready[i], 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    auto issue_x = [&](int stage, int kt) {
        if (tid == 0) {
            auto* barrier = &ready[stage];
            common::cta_mbarrier_arrive_expect_tx(barrier, BN * BK * 2);
            common::tma_load_2d(Bs[stage], &maps.x, (k_tile_begin + kt) * BK, n0, barrier);
        }
    };
    auto prefetch_codes = [&](int group) {
        if (group < part_groups && tid == 0) {
#pragma unroll
            for (int panel = 0; panel < BM / RowPolicy::kTmaRowsPerPanel; ++panel)
                asm volatile(
                    "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                        &maps.codes),
                    "r"((k_tile_begin + group * Group) * BK),
                    "r"(row_policy.weight_row(m0, panel * RowPolicy::kTmaRowsPerPanel, m))
                    : "memory");
        }
    };
    for (int group = 0; group < Cfg::kLookahead; ++group) prefetch_codes(group);
    auto issue_codes = [&](int stage, int group) {
        prefetch_codes(group + Cfg::kLookahead);
        if (tid == 0) {
            auto* barrier = &codes_ready[stage];
            common::cta_mbarrier_arrive_expect_tx(barrier, BM * BK * Group);
#pragma unroll
            for (int panel = 0; panel < BM / RowPolicy::kTmaRowsPerPanel; ++panel) {
                constexpr int rows = RowPolicy::kTmaRowsPerPanel;
                common::tma_load_2d(Cr[stage] + panel * rows * BK * Group, &maps.codes,
                                    (k_tile_begin + group * Group) * BK,
                                    row_policy.weight_row(m0, panel * rows, m), barrier);
            }
        }
    };

    constexpr int ScaleVecs = (BM * (BK / 8) + Cfg::kThreads - 1) / Cfg::kThreads;
    std::uint16_t scale_regs[2][ScaleVecs];
    auto stage_scales = [&]<int Slot>(int kt) {
#pragma unroll
        for (int v = 0; v < ScaleVecs; ++v) {
            const int item = tid + v * Cfg::kThreads;
            if (item < BM * (BK / 8)) {
                const int row = item / (BK / 8), col = (item % (BK / 8)) * 8;
                const int grow = row_policy.weight_row(m0, row, m);
                scale_regs[Slot][v] =
                    k_tile_begin + kt < k / BK
                        ? common::load_ldg<std::uint16_t>(
                              scales + (std::int64_t(grow) * kg + (k_tile_begin + kt) * (BK / 32) +
                                        col / 32) *
                                           2)
                        : 0;
            }
        }
    };
    auto dequant_w = [&]<int Slot>(int kt) {
        constexpr int kChunksPerRow = BK / 8;
#pragma unroll
        for (int v = 0; v < ScaleVecs; ++v) {
            const int item = tid + v * Cfg::kThreads;
            if (item >= BM * kChunksPerRow) continue;
            const int row      = item / kChunksPerRow;
            const int chunk    = item - row * kChunksPerRow;
            const int col      = chunk * 8;
            const uint2 packed = *reinterpret_cast<const uint2*>(
                &Cr[(kt / Group) % Stages][row * BK * Group + (kt % Group) * BK + col]);
            common::store_vec(&As[row * BK + common::swizzle_xor_64(row, col)],
                              q8_tma_decode_eight<Cfg::kBiasedDecode>(packed, scale_regs[Slot][v]));
        }
    };

    const int nkt = part_tiles;
    stage_scales.template operator()<0>(0);
    issue_x(0, 0);
    if (1 < nkt) {
        stage_scales.template operator()<1>(1);
        issue_x(1, 1);
    }
    for (int stage = 0; stage < Stages; ++stage) {
        if (stage < part_groups) { issue_codes(stage, stage); }
    }
    auto compute = [&]<int Slot>(int kt) {
        if (tid == 0) common::cta_mbarrier_wait(&ready[Slot], (kt / 2) & 1);
        if (kt % Group == 0 && tid == 0)
            common::cta_mbarrier_wait(&codes_ready[(kt / Group) % Stages],
                                      (kt / (Group * Stages)) & 1);
        __syncthreads();
        dequant_w.template operator()<Slot>(kt);
        unsigned reg_b[KSUB][NT][2];
#pragma unroll
        for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int br = wn * WN + ni * 8 + b_rin, bc = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    reg_b[ks][ni][0], reg_b[ks][ni][1],
                    common::smem_addr(&Bs[Slot][br * BK + q8_tma_activation_col<Cfg>(br, bc)]));
            }
        }
        // Every generic read of Cr/Bs must precede the next async-proxy write.
        // CTA synchronization alone does not order accesses across those proxies.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (kt + 2 < nkt) {
            stage_scales.template operator()<Slot>(kt + 2);
            issue_x(Slot, kt + 2);
        }

        if (kt % Group == Group - 1 && kt / Group + Stages < part_groups)
            issue_codes((kt / Group) % Stages, kt / Group + Stages);

        {
            // Retain only the current and next row atom, independently of the warp tile height.
            unsigned af[2][4];
            const auto load_a = [&](int slot, int mi, int ks) {
                const int ar = wm * WM + mi * 16 + a_rowoff, ac = ks * 16 + a_coloff;
                common::ldmatrix_x4(
                    af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                    common::smem_addr(&As[ar * BK + common::swizzle_xor_64(ar, ac)]));
            };
            load_a(0, 0, 0);
#pragma unroll
            for (int fragment = 0; fragment < KSUB * MT; ++fragment) {
                const int slot = fragment & 1, mi = fragment % MT, ks = fragment / MT;
                if (fragment + 1 < KSUB * MT)
                    load_a(slot ^ 1, (fragment + 1) % MT, (fragment + 1) / MT);
#pragma unroll
                for (int ni = 0; ni < NT; ++ni)
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                     reg_b[ks][ni][0], reg_b[ks][ni][1]);
            }
        }
    };
#pragma unroll 1
    for (int kt = 0; kt < nkt; kt += 2) {
        compute.template operator()<0>(kt);
        if (kt + 1 < nkt) { compute.template operator()<1>(kt + 1); }
    }

    if constexpr (SplitK) {
        const std::int64_t split_base =
            static_cast<std::int64_t>(blockIdx.z) * static_cast<std::int64_t>(m) * total_tokens;
        const auto store_p = [&](int row, int token, float value) {
            if (Full || (row < m && token < n))
                split_partials[split_base + static_cast<std::int64_t>(token) * m + row] = value;
        };
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int c0   = n0 + wn * WN + ni * 8 + 2 * lid;
                const float* a = acc[mi][ni];
                store_p(r0, c0, a[0]);
                store_p(r0, c0 + 1, a[1]);
                store_p(r0 + 8, c0, a[2]);
                store_p(r0 + 8, c0 + 1, a[3]);
            }
        }
        return;
    } else {
    const auto& output_tile = linear_output_tile<kOutputRowsPerCta>(output, m0);
    if constexpr (requires {
                      epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc, m0, n0, m,
                                                               n);
                  }) {
        epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc, m0, n0, m, n);
    } else {
        const auto store = [&](int row, int token, float value) {
            if (Full || (row < m && token < n))
                output_tile.store(row, token, epilogue.apply(row, token, value));
        };
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int c0   = n0 + wn * WN + ni * 8 + 2 * lid;
                const float* a = acc[mi][ni];
                store(r0, c0, a[0]);
                store(r0, c0 + 1, a[1]);
                store(r0 + 8, c0, a[2]);
                store(r0 + 8, c0 + 1, a[3]);
            }
        }
    }
    }
}

template <class Schedule, class RowPolicy = Q8MmaIdentityRows<Schedule>, class Output,
          class Epilogue, class ScalarEpilogue = Epilogue>
void launch_q8_a16_tma_prefetch(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                                int dev, cudaStream_t stream, int raster_order = -1, int group_size = 1,
                                float* split_partials = nullptr,
                                const RuntimeTileSchedule* sched = nullptr,
                                ScalarEpilogue scalar_epilogue = {}) {
    if (sm12x::maybe_capture_occ(
            q8_a16_tma_prefetch_kernel<Schedule, true, Output, Epilogue, false, RowPolicy>,
            Schedule::kThreads, linear_mma_shared_bytes<Schedule, Epilogue>)) {
        return;
    }
    validate_q8_operands(operands);
    if ((Schedule::kStaticK > 0 && operands.k != Schedule::kStaticK) ||
        operands.padded_k != operands.k || operands.k < 256 ||
        operands.k % (128 * Schedule::kCodeGroup) != 0)
        throw std::invalid_argument(
            "Q8 A16 prefetched TMA requires padding-free aligned K >= 256");
    if (operands.rows % Schedule::kBlockRows != 0)
        throw std::invalid_argument("Q8 A16 prefetched TMA requires complete row tiles");
    Q8A16TmaDescriptors maps;
    maps.x = q8_tma_activation_map<Schedule>(operands);
    constexpr int ratio = Schedule::kBlockRows / RowPolicy::kOutputRowsPerCta;
    maps.codes =
        q8_a16_tensor_map(const_cast<std::uint8_t*>(operands.codes), CU_TENSOR_MAP_DATA_TYPE_UINT8,
                          operands.k, operands.rows, operands.k, 64 * Schedule::kCodeGroup,
                          RowPolicy::kTmaRowsPerPanel, CU_TENSOR_MAP_SWIZZLE_NONE);

    // Each split needs at least 2 code groups because prologue issues kCodeStages=2 groups and 2 X stages.
    const int total_groups = operands.k / (Schedule::kBlockK * Schedule::kCodeGroup);
    const int max_splits   = std::max(1, total_groups / 2);
    int eff_splits         = 1;
    if (split_partials != nullptr && sched != nullptr &&
        sched->split_k_mode == common::SplitKMode::Uniform && sched->uniform_splits > 1) {
        eff_splits = std::min<int>(sched->uniform_splits, max_splits);
    }

    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(operands.rows / ratio / RowPolicy::kOutputRowsPerCta,
                            common::div_up(count, Schedule::kBlockTokens),
                            static_cast<unsigned>(eff_splits));
            if (eff_splits >= 2) {
                const auto launch = [&]<bool Full>() {
                    constexpr auto kernel =
                        q8_a16_tma_prefetch_kernel<Schedule, Full, Q8SplitKNullTag,
                                                   Q8SplitKNullTag, true>;
                    constexpr int bytes = sizeof(Q8A16TmaPrefetchStorage<Schedule>);
                    static_assert(bytes <= 99 * 1024);
                    (void)common::prepare_shared<bytes, kernel>(dev);
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        operands, maps, Q8SplitKNullTag{}, Q8SplitKNullTag{}, offset, count,
                        raster_order, group_size, split_partials, operands.tokens);
                    CUDA_CHECK(cudaGetLastError());
                };
                if (count % Schedule::kBlockTokens == 0) launch.template operator()<true>();
                else launch.template operator()<false>();
            } else {
                const auto launch = [&]<bool Full>() {
                    constexpr auto kernel =
                        q8_a16_tma_prefetch_kernel<Schedule, Full, Output, Epilogue, false, RowPolicy>;
                    constexpr int bytes = linear_mma_shared_bytes<Schedule, Epilogue>;
                    static_assert(bytes >= sizeof(Q8A16TmaPrefetchStorage<Schedule>) &&
                                  bytes <= 99 * 1024);
                    (void)common::prepare_shared<bytes, kernel>(dev);
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        operands, maps, output, epilogue, offset, count, raster_order, group_size, nullptr, 0);
                    CUDA_CHECK(cudaGetLastError());
                };
                if (count % Schedule::kBlockTokens == 0) launch.template operator()<true>();
                else launch.template operator()<false>();
            }
        });

    constexpr bool kRowPaired = []() constexpr {
        if constexpr (requires { RowPolicy::kPaired; }) { return RowPolicy::kPaired; }
        return false;
    }();
    if constexpr (!kRowPaired) {
        if (eff_splits >= 2) {
            RuntimeTileSchedule eff_sched = *sched;
            eff_sched.split_k_mode        = common::SplitKMode::Uniform;
            eff_sched.uniform_splits      = eff_splits;
            launch_split_k_reduce(eff_sched, split_partials, operands.rows, operands.tokens,
                                  Schedule::kBlockRows, Schedule::kBlockTokens, output,
                                  scalar_epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}
} // namespace ninfer::ops::sm12x::q8
