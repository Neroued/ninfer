#pragma once

#include "shared/sm12x/linear/epilogue/epilogue.cuh"

namespace ninfer::ops::sm12x {

// The caller passes tile-local rows to the returned writer. Bias and residual
// indices stay in parent coordinates. Rebind on each persistent tile.
struct SingleSegTileBind {
    __device__ __forceinline__ ContiguousBf16Output operator()(const common::LinearSplitPlan& plan,
                                                               int row0) const {
        ContiguousBf16Output out{};
#pragma unroll
        for (int i = 0; i < common::kMaxLinearSplitSegments; ++i) {
            const auto& seg = plan.segments[i];
            if (i < plan.count && row0 >= seg.parent_begin) {
                out.data = static_cast<__nv_bfloat16*>(seg.data) + seg.row_offset +
                           (row0 - seg.parent_begin);
                out.ld = seg.dst_ld;
            }
        }
        return out;
    }
};

template <class Epilogue>
__device__ __forceinline__ void reduce_bound_vec8(const float* src, std::size_t stride, int parts,
                                                  ContiguousBf16Output out, Epilogue epilogue,
                                                  int row0, int local_row, int token) {
    auto a = make_float4(0, 0, 0, 0), b = a;
    for (int i = 0; i < parts; ++i) {
        const auto* v = reinterpret_cast<const float4*>(src + i * stride);
        a.x += v[0].x;
        a.y += v[0].y;
        a.z += v[0].z;
        a.w += v[0].w;
        b.x += v[1].x;
        b.y += v[1].y;
        b.z += v[1].z;
        b.w += v[1].w;
    }
    apply_epilogue_vec8(epilogue, row0 + local_row, token, a, b);
    out.store_vector(local_row, token, pack_float4x2_to_bf16_vec8(a, b));
}

// Grid x is the row tile, y the token. The tile width must divide the boundary gcd.
template <int Rows, class Epilogue>
__global__ void
uniform_split_k_reduce_single_seg(const float* partials,
                                  const __grid_constant__ common::LinearSplitPlan plan, int m,
                                  int n, int parts, Epilogue epilogue) {
    static_assert(Rows % 8 == 0);
    const int row0 = blockIdx.x * Rows, t = blockIdx.y;
    const auto out = SingleSegTileBind{}(plan, row0);
    pdl::wait_for_dependencies();
    for (int r = threadIdx.x * 8; r < Rows; r += blockDim.x * 8) {
        reduce_bound_vec8(partials + std::size_t(t) * m + row0 + r, std::size_t(m) * n, parts, out,
                          epilogue, row0, r, t);
    }
}

template <int BM, int BN, class Epilogue>
__global__ void
tail_wave_split_k_reduce_single_seg(const float* partials, RuntimeTileSchedule sched,
                                    const __grid_constant__ common::LinearSplitPlan plan,
                                    int tokens, Epilogue epilogue) {
    static_assert(BM % 8 == 0);
    const int idx = blockIdx.x;
    int tm, tn;
    decode_raster_coords(sched, sched.full_tiles + idx, tm, tn);
    const auto out   = SingleSegTileBind{}(plan, tm * BM);
    const auto first = tail_wave_first_slot_for_tile(sched, idx);
    const int parts  = tail_wave_parts_for_tile(sched, idx);
    pdl::wait_for_dependencies();
    for (int i = (blockIdx.y * blockDim.x + threadIdx.x) * 8; i < BM * BN;
         i += gridDim.y * blockDim.x * 8) {
        const int t = tn * BN + i / BM;
        if (t < tokens)
            reduce_bound_vec8(partials + std::size_t(first) * BM * BN + i, BM * BN, parts, out,
                              epilogue, tm * BM, i % BM, t);
    }
}

} // namespace ninfer::ops::sm12x
