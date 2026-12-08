#include "ninfer/core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::fp8_block {
namespace {

// Single-pass per-(token, K128) dynamic FP8 E4M3FN activation quantizer.
// Each half-warp (16 threads) owns one 128-element K block:
//   - 1 coalesced uint4 (8 BF16 = 16B) load per thread (256B per half-warp)
//   - 4-step __shfl_xor_sync half-warp max reduction (zero smem, zero __syncthreads)
//   - 1 coalesced uint2 (8 FP8 = 8B) store per thread
//   - scales written transposed as [K / 128, tokens] for coalesced reads in TMA MMA.
__global__ __launch_bounds__(256, 4) void fp8_block_a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int tokens, int k, int k_blocks) {
    const int sublane       = static_cast<int>(threadIdx.x) & 15;
    const int hw_in_block   = static_cast<int>(threadIdx.x) >> 4;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k_blocks;
    const std::int64_t step  = static_cast<std::int64_t>(gridDim.x) * 16;

    // Ensure all 32 threads in every warp execute the same number of loop iterations
    // so full-warp __shfl_xor_sync(0xffffffffU, ...) is always convergent.
    const std::int64_t loop_limit = ((total + 31) / 32) * 32;
    for (std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * 16; base < loop_limit;
         base += step) {
        const std::int64_t blk = base + hw_in_block;
        const bool active      = blk < total;
        float2 a{}, b{}, c{}, d{};
        float amax = 0.0F;
        int token  = 0;
        int kb     = 0;

        if (active) {
            token = static_cast<int>(blk / k_blocks);
            kb    = static_cast<int>(blk - static_cast<std::int64_t>(token) * k_blocks);
            const auto* in_ptr = reinterpret_cast<const uint4*>(
                input + static_cast<std::int64_t>(token) * k + kb * 128);
            const uint4 v = in_ptr[sublane];
            a             = common::bf16x2_bits_to_float2(v.x);
            b             = common::bf16x2_bits_to_float2(v.y);
            c             = common::bf16x2_bits_to_float2(v.z);
            d             = common::bf16x2_bits_to_float2(v.w);
            amax          = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
        }

        // Half-warp butterfly reduction (lanes 0..15 stay in 0..15, lanes 16..31 stay in 16..31).
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1));

        if (active) {
            const float scale = amax > 0.0F ? amax / 448.0F : 0.0F;
            const float inv   = scale > 0.0F ? 1.0F / scale : 0.0F;
            const std::uint32_t q0 =
                __nv_cvt_float2_to_fp8x2(make_float2(a.x * inv, a.y * inv), __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t q1 =
                __nv_cvt_float2_to_fp8x2(make_float2(b.x * inv, b.y * inv), __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t q2 =
                __nv_cvt_float2_to_fp8x2(make_float2(c.x * inv, c.y * inv), __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t q3 =
                __nv_cvt_float2_to_fp8x2(make_float2(d.x * inv, d.y * inv), __NV_SATFINITE, __NV_E4M3);
            auto* out_ptr = reinterpret_cast<uint2*>(
                codes + static_cast<std::int64_t>(token) * k + kb * 128);
            out_ptr[sublane] = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
            if (sublane == 0) {
                scales[static_cast<std::int64_t>(kb) * tokens + token] = scale;
            }
        }
    }
}

} // namespace

void launch_fp8_block_a8_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                                  Fp8BlockA8Workspace workspace, cudaStream_t stream) {
    if (!x || !workspace.codes || !workspace.scales || tokens <= 0 || k <= 0 || (k % 128) != 0) {
        throw std::invalid_argument("FP8_BLOCK A8 quantize: invalid operands or K % 128 != 0");
    }
    const int k_blocks       = k / 128;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k_blocks;
    const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((total + 15) / 16, 65535));
    fp8_block_a8_quantize_kernel<<<blocks, 256, 0, stream>>>(x, workspace.codes, workspace.scales,
                                                             tokens, k, k_blocks);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::fp8_block
