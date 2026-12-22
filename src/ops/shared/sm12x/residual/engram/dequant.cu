#include "shared/sm12x/residual/engram/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"

#include <cuda_fp8.h>

namespace ninfer::ops::sm12x::residual::engram {
namespace {

__device__ __forceinline__ float scale_of(unsigned exponent) {
    // Match ue8m0_to_float, including 2^-127 for 0 and positive infinity for 255.
    return __uint_as_float(exponent == 0 ? 0x00400000U : exponent << 23);
}

__device__ __forceinline__ unsigned decode_pair(unsigned short bits, float scale) {
    const __half2 pair = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
    const float2 x     = __half22float2(pair);
    const auto y       = __floats2bfloat162_rn(x.x * scale, x.y * scale);
    // FP8 NaNs and zero times infinity map to the reference quiet NaN
    // (0x7fc0) instead of the CUDA BF16 conversion payload (0x7fff).
    const auto raw = common::load_vec<unsigned>(&y);
    return raw & ~(__vcmpeq2(raw, 0x7fff7fffU) & 0x003f003fU);
}

// One warp per row. Even and odd rows share 8-byte alignment, and four adjacent
// lanes consume the same scale. The eight scale addresses coalesce in one sector.
__global__ void engram_dequant_kernel(const std::uint8_t* __restrict__ packed,
                                      uint4* __restrict__ out, int rows) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int row   = index / 32;
    if (row >= rows) { return; }
    const int lane    = index % 32;
    const auto* src   = packed + row * kEngramMxfp8RowBytes;
    const uint2 codes = common::load_vec<uint2>(src + lane * 8);
    const float scale = scale_of(src[kEngramRowDim + lane / 4]);
    out[index]        = make_uint4(decode_pair(codes.x, scale), decode_pair(codes.x >> 16, scale),
                                   decode_pair(codes.y, scale), decode_pair(codes.y >> 16, scale));
}

// A general row may have even a one-byte stride residue (e.g. 33 B).
__global__ void dequant_rows_kernel(const std::uint8_t* __restrict__ packed,
                                    __nv_bfloat16* __restrict__ out, int dim, int stride) {
    const auto* src = packed + static_cast<std::size_t>(blockIdx.x) * stride;
    out += static_cast<std::size_t>(blockIdx.x) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float scale = scale_of(src[dim + d / kEngramMxfp8GroupSize]);
        const __half x    = __nv_cvt_fp8_to_halfraw(src[d], __NV_E4M3);
        const float y     = __half2float(x) * scale;
        out[d]            = isnan(y) ? __ushort_as_bfloat16(0x7fc0) : __float2bfloat16_rn(y);
    }
}

} // namespace

void launch_dequant(const Tensor& packed, Tensor& out, common::ValidatedEngramDequant shape,
                    cudaStream_t stream) {
    if (shape.tokens == 0) { return; }
    const int rows = shape.tokens * shape.num_hash_cols;
    auto* src      = static_cast<const std::uint8_t*>(packed.data);
    if (shape.row_dim == kEngramRowDim && reinterpret_cast<std::uintptr_t>(src) % 8 == 0 &&
        reinterpret_cast<std::uintptr_t>(out.data) % 16 == 0) {
        constexpr int warps = 8;
        engram_dequant_kernel<<<(rows + warps - 1) / warps, warps * 32, 0, stream>>>(
            src, static_cast<uint4*>(out.data), rows);
    } else {
        dequant_rows_kernel<<<rows, 128, 0, stream>>>(src, static_cast<__nv_bfloat16*>(out.data),
                                                      shape.row_dim, shape.row_bytes);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::residual::engram
