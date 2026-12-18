#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cuh"

namespace ninfer::ops::sm12x::mxfp8 {
namespace {

// A 192-row CTA can cross an output boundary even with long aligned
// segments. Transpose the accumulated tile once in the retired TMA stages
// and select a destination per vector, independently of warp ownership.
struct SplitVectorBias : BiasEpilogue {
    template <class S, bool Full>
    __device__ __forceinline__ void finish_tile(
        SplitBf16Output out, unsigned char* scratch, float (&acc)[S::kMmaRows][S::kMmaTokens][4],
        int row0, int token0, int rows, int tokens) const {
        constexpr int br = S::kBlockRows, bt = S::kBlockTokens;
        static_assert(br % 64 == 0 && br * bt * 2 <= S::kStorageBytes);
        auto at = [&](int r, int t) {
            return reinterpret_cast<__nv_bfloat16*>(scratch) + t * br + (r ^ ((t & 7) << 3));
        };
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
        for (int i = 0; i < S::kMmaRows; ++i) {
            const int r = warp / S::kWarpsTokens * S::kWarpRows + i * 16 + (lane >> 2);
            const float b0 = Full || row0 + r < rows ? __bfloat162float(bias[row0 + r]) : 0.0F;
            const float b8 = Full || row0 + r + 8 < rows ? __bfloat162float(bias[row0 + r + 8]) : 0.0F;
#pragma unroll
            for (int j = 0; j < S::kMmaTokens; ++j) {
                const int t = warp % S::kWarpsTokens * S::kWarpTokens + j * 8 + 2 * (lane & 3);
                *at(r, t)         = __float2bfloat16_rn(acc[i][j][0] + b0);
                *at(r, t + 1)     = __float2bfloat16_rn(acc[i][j][1] + b0);
                *at(r + 8, t)     = __float2bfloat16_rn(acc[i][j][2] + b8);
                *at(r + 8, t + 1) = __float2bfloat16_rn(acc[i][j][3] + b8);
            }
        }
        asm volatile("bar.sync 1, %0;" : : "r"(S::kThreads) : "memory");
        for (int v = threadIdx.x; v < br * bt / 8; v += S::kThreads) {
            const int t = v / (br / 8), r = (v % (br / 8)) * 8;
            if (!Full && (row0 + r >= rows || token0 + t >= tokens)) { continue; }
            auto* dst = out.at(row0 + r, token0 + t);
            const auto vec = common::load_vec<uint4>(at(r, t));
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         : : "l"(dst), "r"(vec.x), "r"(vec.y), "r"(vec.z), "r"(vec.w) : "memory");
        }
    }
};

} // namespace

bool dispatch_mxfp8_vector_split(std::uint32_t id, const Mxfp8LaunchArgs& a) {
    if (!a.bias || a.residual || a.k != 1024 || a.split_partials) { return false; }
    for (int i = 0; i < a.split.count; ++i) {
        const auto& s = a.split.segments[i];
        const auto start = static_cast<__nv_bfloat16*>(s.data) + s.row_offset;
        if ((s.rows | s.dst_ld) & 7 || (reinterpret_cast<std::uintptr_t>(start) & 15)) {
            return false;
        }
    }
    const auto launch = [&]<class Schedule>() {
        using S = NativeFp8ScheduleInstance<Schedule, 1024>;
        if (!a.a8_prequantized) {
            launch_mxfp8_a8_quantize_bf16(a.x, a.k, a.n, a.a8_ws, a.stream);
        }
        const Mxfp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        launch_mxfp8_a8_tma<S>(ops, SplitBf16Output{a.split}, SplitVectorBias{{a.bias}}, nullptr,
                                a.sched, a.device_id, a.stream, Fp8IdentityRows{}, !a.a8_prequantized);
        return true;
    };
    switch (id) {
    case kMxfp8A8Tma_128x128_K128_S2:
        return launch.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 2, 1, 2>>();
    case kMxfp8A8Tma_128x128_K128_RG8:
        return launch.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 2>>();
    case kMxfp8A8Tma_192x128_K128:
        return launch.template operator()<Mxfp8A8TmaSchedule<192, 128, 128, 48, 64, 2, 1, 16, true, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
