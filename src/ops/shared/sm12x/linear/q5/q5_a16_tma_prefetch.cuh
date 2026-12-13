#include "cuda_bridge.h"
#pragma once

#include "shared/sm12x/linear/q5/q5_operands.cuh"
#include "shared/sm12x/linear/row_split/row_split_tma_prefetch.cuh"

namespace ninfer::ops::sm12x::q5 {

template <int Rows, int Tokens, int WarpRows, int WarpTokens, int MinBlocks = 1, int StaticK = 4096,
          int CodeGroup = 2, int RasterRows = 16, int Lookahead = 4, int KPhaseStride = 1,
          int BlockK = 64, int InputStages = 2>
using Q5A16TmaPrefetchSchedule =
    row_split::RowSplitA16TmaPrefetchSchedule<Rows, Tokens, WarpRows, WarpTokens, MinBlocks,
                                              StaticK, CodeGroup, RasterRows, Lookahead,
                                              KPhaseStride, BlockK, InputStages>;

struct Q5TmaPrefetchTraits {
    using Operands                      = Q5LinearOperands;
    static constexpr const char* kLabel = "Q5";

    static void validate(const Operands& p) { validate_q5_operands(p); }

    template <int ScaleVecs>
    struct StageState {
        std::uint16_t scale_regs[2][ScaleVecs];
        std::uint8_t high_regs[2][ScaleVecs];
    };

    template <int Slot, int BK, int ScaleVecs>
    static __device__ __forceinline__ void stage_item(const Operands& ops,
                                                      StageState<ScaleVecs>& st, int v, int grow,
                                                      int kg, int k, int k_tile, int chunk,
                                                      bool valid) {
        if (valid) {
            st.scale_regs[Slot][v] = common::load_ldg<std::uint16_t>(
                ops.scales + (std::int64_t(grow) * kg + k_tile * (BK / 64) + (chunk >> 3)) * 2);
            st.high_regs[Slot][v] = common::load_ldg<std::uint8_t>(
                ops.high + std::int64_t(grow) * (k / 8) + k_tile * (BK / 8) + chunk);
        } else {
            st.scale_regs[Slot][v] = 0;
            st.high_regs[Slot][v]  = 0;
        }
    }

    template <int Slot, int ScaleVecs>
    static __device__ __forceinline__ uint4 decode_eight(unsigned packed,
                                                         const StageState<ScaleVecs>& st, int v) {
        const float scale      = __half2float(__ushort_as_half(st.scale_regs[Slot][v]));
        const float bias       = -32784.0f * scale;
        const unsigned h0      = static_cast<unsigned>(st.high_regs[Slot][v]);
        const unsigned h1      = h0 >> 1;
        const unsigned even_hi = ((h0 & 0x01u) << 4) | ((h0 & 0x04u) << 10) |
                                 ((h0 & 0x10u) << 16) | ((h0 & 0x40u) << 22);
        const unsigned odd_hi  = ((h1 & 0x01u) << 4) | ((h1 & 0x04u) << 10) |
                                 ((h1 & 0x10u) << 16) | ((h1 & 0x40u) << 22);
        const unsigned even    = ((packed & 0x0f0f0f0fu) | even_hi) ^ 0x10101010u;
        const unsigned odd     = (((packed >> 4) & 0x0f0f0f0fu) | odd_hi) ^ 0x10101010u;
        const auto value       = [&](unsigned word, unsigned selector) {
            return __fmaf_rn(__uint_as_float(__byte_perm(word, 0x47000000u, selector)), scale,
                             bias);
        };
        row_split::RowSplitTmaBf16x8Bits decoded;
        decoded.pair[0] = __floats2bfloat162_rn(value(even, 0x7504), value(odd, 0x7504));
        decoded.pair[1] = __floats2bfloat162_rn(value(even, 0x7514), value(odd, 0x7514));
        decoded.pair[2] = __floats2bfloat162_rn(value(even, 0x7524), value(odd, 0x7524));
        decoded.pair[3] = __floats2bfloat162_rn(value(even, 0x7534), value(odd, 0x7534));
        return decoded.raw;
    }
};

template <class Schedule, bool Paired = false, class Output, class Epilogue>
void launch_q5_a16_tma_prefetch(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                                float* split_partials, const RuntimeTileSchedule& sched,
                                int dev, cudaStream_t stream) {
    row_split::launch_row_split_a16_tma_prefetch<Q5TmaPrefetchTraits, Schedule, Paired>(
        operands, output, epilogue, split_partials, sched, dev, stream);
}

} // namespace ninfer::ops::sm12x::q5
