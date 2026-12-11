#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::mxfp8 {
namespace {

__global__ void mxfp8_a8_quantize_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                              Mxfp8A8Workspace out, int groups) {
    const int group = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                       static_cast<int>(threadIdx.x)) /
                      4;
    const int part = static_cast<int>(threadIdx.x) & 3;
    if (group >= groups) { return; }
    const auto* source = x + static_cast<std::int64_t>(group) * 32 + part * 8;
    float values[8];
    const uint4 packed = common::load_vec<uint4>(source);
    const unsigned words[]{packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const float2 value   = common::bf16x2_bits_to_float2(words[pair]);
        values[2 * pair]     = value.x;
        values[2 * pair + 1] = value.y;
    }
    float maximum = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) { maximum = fmaxf(maximum, fabsf(values[i])); }
    const unsigned mask = __activemask();
    maximum             = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 1, 4));
    maximum             = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 2, 4));
    const auto scale    = common::fp8_ue8m0_scale(maximum);
    unsigned codes[4];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        codes[pair] =
            common::fp8_quant_code2(values[2 * pair], values[2 * pair + 1], scale.inverse_scale);
    }
    common::store_vec(out.codes + static_cast<std::int64_t>(group) * 32 + part * 8,
                      make_uint2(codes[0] | (codes[1] << 16), codes[2] | (codes[3] << 16)));
    if (part == 0) { out.scales[group] = scale.scale; }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

} // namespace

void launch_mxfp8_a8_quantize_bf16(const __nv_bfloat16* x, std::int32_t k, std::int32_t tokens,
                                   Mxfp8A8Workspace out, cudaStream_t stream) {
    if (!x || !out.codes || !out.scales || k <= 0 || (k % 32) != 0 || tokens <= 0) {
        throw std::invalid_argument("MXFP8 A8 quantize: invalid operands or K % 32 != 0");
    }
    const int groups = (k / 32) * tokens;
    mxfp8_a8_quantize_bf16_kernel<<<common::div_up(groups, 64), 256, 0, stream>>>(x, out, groups);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::mxfp8
