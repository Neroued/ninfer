#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::fp8_block {
namespace {

// Single-pass per-(token, K128) dynamic FP8 E4M3FN activation quantizer.
// 2D grid (k_blocks, div_up(tokens, 16)), 256 threads = 16 half-warps per CTA:
//   - Each half-warp (16 threads) owns 1 token's 128-element K block for the same kb.
//   - Coalesced 256B uint4 load -> 4-step half-warp __shfl_xor_sync max -> coalesced 128B uint2 store.
//   - Scales staged in 64B SMEM then written as 16 contiguous FP32s into scales[kb * total_tokens + token_offset + token0]
//     (eliminating strided scatter writes and 64-bit div/mod).
__global__ __launch_bounds__(256, 4) void fp8_block_a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int tokens, int k, int total_tokens, int token_offset) {
    __shared__ float s_scales[16];
    const int sublane    = static_cast<int>(threadIdx.x) & 15;
    const int hw         = static_cast<int>(threadIdx.x) >> 4;
    const int kb         = static_cast<int>(blockIdx.x);
    const int token_base = static_cast<int>(blockIdx.y) * 16;
    const int token      = token_base + hw;
    const bool active    = token < tokens;

    float2 a{}, b{}, c{}, d{};
    float amax = 0.0F;
    if (active) {
        const auto* in_ptr = reinterpret_cast<const uint4*>(
            input + static_cast<std::int64_t>(token) * k + static_cast<std::int64_t>(kb) * 128);
        const uint4 v = in_ptr[sublane];
        a             = common::bf16x2_bits_to_float2(v.x);
        b             = common::bf16x2_bits_to_float2(v.y);
        c             = common::bf16x2_bits_to_float2(v.z);
        d             = common::bf16x2_bits_to_float2(v.w);
        amax          = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
        amax          = fmaxf(amax, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
    }

    // Half-warp butterfly reduction (lanes 0..15 stay within 0..15, 16..31 within 16..31).
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1));

    if (active) {
        const float scale = amax > 0.0F ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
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
            codes + static_cast<std::int64_t>(token) * k + static_cast<std::int64_t>(kb) * 128);
        out_ptr[sublane] = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
        if (sublane == 0) { s_scales[hw] = scale; }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int out_tok = token_base + static_cast<int>(threadIdx.x);
        if (out_tok < tokens) {
            scales[static_cast<std::int64_t>(kb) * total_tokens + token_offset + out_tok] = s_scales[threadIdx.x];
        }
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

} // namespace

void launch_fp8_block_a8_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                                  Fp8BlockA8Workspace workspace, cudaStream_t stream) {
    if (!x || !workspace.codes || !workspace.scales || tokens <= 0 || k <= 0 || (k % 128) != 0) {
        throw std::invalid_argument("FP8_BLOCK A8 quantize: invalid operands or K % 128 != 0");
    }
    common::for_each_token_slice(tokens, 16, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>((count + 15) / 16));
        const auto elements = static_cast<std::int64_t>(offset) * k;
        fp8_block_a8_quantize_kernel<<<grid, 256, 0, stream>>>(
            x + elements, workspace.codes + elements, workspace.scales, count, k, tokens, offset);
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace ninfer::ops::sm12x::fp8_block
