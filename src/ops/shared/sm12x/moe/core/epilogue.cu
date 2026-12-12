#include "cuda_bridge.h"
#include "shared/sm12x/moe/core/epilogue.cuh"

#include <algorithm>
#include <atomic>

#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {

std::size_t current_device_l2_bytes() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { return 32ULL << 20; }
    static std::atomic<std::size_t> cache[64]{};
    std::size_t v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0) {
            v = static_cast<std::size_t>(l2);
        } else {
            v = 32ULL << 20;
        }
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

template <bool Streaming>
__global__ void zero_fp32_vec4_kernel(float* __restrict__ dst, std::size_t count) {
    const std::size_t vec_cnt = count >> 2;
    auto* dst4                = reinterpret_cast<float4*>(dst);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vec_cnt; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                         :
                         : "l"(dst4 + i), "f"(0.0F), "f"(0.0F), "f"(0.0F), "f"(0.0F)
                         : "memory");
        } else {
            dst4[i] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
    }
    const std::size_t tail = vec_cnt << 2;
    const std::size_t gid  = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tail + gid < count) { dst[tail + gid] = 0.0F; }
}

template <bool OutFp32, bool AddRes>
__global__ void combine_contributions_kernel(
    const float* __restrict__ contributions, const std::int32_t* __restrict__ route_ids,
    const float* __restrict__ route_weights, DeviceSubset subset,
    const __nv_bfloat16* __restrict__ shared_out, const float* __restrict__ shared_coeff,
    const void* __restrict__ residual, void* __restrict__ out, DeviceValidity validity,
    std::int32_t hidden, std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t = blockIdx.y;
    const std::int32_t h = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (t >= tokens || h >= hidden) { return; }

    const std::int64_t row_off = static_cast<std::int64_t>(t) * hidden + h;
    const bool valid           = validity.is_valid(t, tokens);

    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if constexpr (AddRes) {
        if constexpr (OutFp32) {
            acc = *reinterpret_cast<const float4*>(static_cast<const float*>(residual) + row_off);
        } else {
            const uint2 rb  = *reinterpret_cast<const uint2*>(
                static_cast<const __nv_bfloat16*>(residual) + row_off);
            const float2 r0 = common::bf16x2_bits_to_float2(rb.x);
            const float2 r1 = common::bf16x2_bits_to_float2(rb.y);
            acc             = make_float4(r0.x, r0.y, r1.x, r1.y);
        }
    }

    if (valid) {
        if (contributions) {
            const std::int32_t base_a = t * top_k;
            for (std::int32_t j = 0; j < top_k; ++j) {
                const std::int32_t e = route_ids[base_a + j];
                if (!subset.selects(e, t)) { continue; }
                const float w = route_weights ? route_weights[base_a + j] : 1.0F;
                const float4 c = *reinterpret_cast<const float4*>(
                    contributions + static_cast<std::int64_t>(base_a + j) * hidden + h);
                acc.x = fmaf(w, c.x, acc.x);
                acc.y = fmaf(w, c.y, acc.y);
                acc.z = fmaf(w, c.z, acc.z);
                acc.w = fmaf(w, c.w, acc.w);
            }
        }
        if (shared_out) {
            const float sc  = shared_coeff ? shared_coeff[t] : 1.0F;
            const uint2 sb  = *reinterpret_cast<const uint2*>(shared_out + row_off);
            const float2 s0 = common::bf16x2_bits_to_float2(sb.x);
            const float2 s1 = common::bf16x2_bits_to_float2(sb.y);
            acc.x           = fmaf(sc, s0.x, acc.x);
            acc.y           = fmaf(sc, s0.y, acc.y);
            acc.z           = fmaf(sc, s1.x, acc.z);
            acc.w           = fmaf(sc, s1.y, acc.w);
        }
    }

    if constexpr (OutFp32) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + row_off) = acc;
    } else {
        if (!valid && AddRes) {
            // Preserve exact residual bits for inactive tokens.
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) =
                *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(residual) +
                                                row_off);
            return;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x, acc.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z, acc.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned*>(&b0);
        packed.y = *reinterpret_cast<const unsigned*>(&b1);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) = packed;
    }
}

template <bool OutFp32, bool AddRes>
__global__ void finalize_routed_sum_kernel(const float* __restrict__ routed_sum,
                                           const __nv_bfloat16* __restrict__ shared_out,
                                           const float* __restrict__ shared_coeff,
                                           const void* __restrict__ residual,
                                           void* __restrict__ out, DeviceValidity validity,
                                           std::int32_t hidden, std::int32_t tokens,
                                           bool streaming_routed) {
    const std::int32_t t = blockIdx.y;
    const std::int32_t h = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (t >= tokens || h >= hidden) { return; }

    const std::int64_t row_off = static_cast<std::int64_t>(t) * hidden + h;
    const bool valid           = validity.is_valid(t, tokens);

    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if constexpr (AddRes) {
        if constexpr (OutFp32) {
            acc = *reinterpret_cast<const float4*>(static_cast<const float*>(residual) + row_off);
        } else {
            const uint2 rb  = *reinterpret_cast<const uint2*>(
                static_cast<const __nv_bfloat16*>(residual) + row_off);
            const float2 r0 = common::bf16x2_bits_to_float2(rb.x);
            const float2 r1 = common::bf16x2_bits_to_float2(rb.y);
            acc             = make_float4(r0.x, r0.y, r1.x, r1.y);
        }
    }

    if (valid) {
        if (routed_sum) {
            if (streaming_routed) {
                const uint4 bits =
                    common::streaming_load(reinterpret_cast<const uint4*>(routed_sum + row_off));
                acc.x += __uint_as_float(bits.x);
                acc.y += __uint_as_float(bits.y);
                acc.z += __uint_as_float(bits.z);
                acc.w += __uint_as_float(bits.w);
            } else {
                const float4 rs =
                    *reinterpret_cast<const float4*>(routed_sum + row_off);
                acc.x += rs.x;
                acc.y += rs.y;
                acc.z += rs.z;
                acc.w += rs.w;
            }
        }
        if (shared_out) {
            const float sc  = shared_coeff ? shared_coeff[t] : 1.0F;
            const uint2 sb  = *reinterpret_cast<const uint2*>(shared_out + row_off);
            const float2 s0 = common::bf16x2_bits_to_float2(sb.x);
            const float2 s1 = common::bf16x2_bits_to_float2(sb.y);
            acc.x           = fmaf(sc, s0.x, acc.x);
            acc.y           = fmaf(sc, s0.y, acc.y);
            acc.z           = fmaf(sc, s1.x, acc.z);
            acc.w           = fmaf(sc, s1.y, acc.w);
        }
    }

    if constexpr (OutFp32) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + row_off) = acc;
    } else {
        if (!valid && AddRes) {
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) =
                *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(residual) +
                                                row_off);
            return;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x, acc.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z, acc.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned*>(&b0);
        packed.y = *reinterpret_cast<const unsigned*>(&b1);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) = packed;
    }
}

template <bool OutFp32, bool AddResidual>
__global__ void combine_packed_bf16_kernel(const __nv_bfloat16* __restrict__ packed_contrib,
                                           const std::int32_t* __restrict__ assign_to_packed,
                                           const float* __restrict__ route_weights,
                                           const __nv_bfloat16* __restrict__ shared_out,
                                           const float* __restrict__ shared_coeff,
                                           const void* __restrict__ residual, void* __restrict__ out,
                                           DeviceValidity validity, std::int32_t hidden,
                                           std::int32_t tokens, std::int32_t top_k) {
    constexpr int kMaxCachedK = 64;
    __shared__ std::int32_t s_pos[kMaxCachedK];
    __shared__ float s_wt[kMaxCachedK];

    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (t >= tokens || !validity.is_valid(t, tokens)) { return; }

    const int cached_k = (top_k <= kMaxCachedK) ? top_k : 0;
    if (cached_k > 0) {
        for (int j = threadIdx.x; j < cached_k; j += blockDim.x) {
            const std::int32_t a = t * top_k + j;
            s_pos[j]             = assign_to_packed[a];
            s_wt[j]              = route_weights[a];
        }
        __syncthreads();
    }

    const std::int32_t h0 = (static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (h0 >= hidden) { return; }

    if (h0 + 8 <= hidden) {
        float acc[8] = {};
        if (cached_k > 0) {
            for (int j = 0; j < cached_k; ++j) {
                const std::int32_t pos = s_pos[j];
                if (pos < 0) { continue; }
                const float w = s_wt[j];
                const uint4 v = common::load_vec<uint4>(
                    packed_contrib + static_cast<std::int64_t>(pos) * hidden + h0);
                const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                const float2 p3 = common::bf16x2_bits_to_float2(v.w);
                acc[0] = fmaf(p0.x, w, acc[0]);
                acc[1] = fmaf(p0.y, w, acc[1]);
                acc[2] = fmaf(p1.x, w, acc[2]);
                acc[3] = fmaf(p1.y, w, acc[3]);
                acc[4] = fmaf(p2.x, w, acc[4]);
                acc[5] = fmaf(p2.y, w, acc[5]);
                acc[6] = fmaf(p3.x, w, acc[6]);
                acc[7] = fmaf(p3.y, w, acc[7]);
            }
        } else {
            for (int j = 0; j < top_k; ++j) {
                const std::int32_t a   = t * top_k + j;
                const std::int32_t pos = assign_to_packed[a];
                if (pos < 0) { continue; }
                const float w = route_weights[a];
                const uint4 v = common::load_vec<uint4>(
                    packed_contrib + static_cast<std::int64_t>(pos) * hidden + h0);
                const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                const float2 p3 = common::bf16x2_bits_to_float2(v.w);
                acc[0] = fmaf(p0.x, w, acc[0]);
                acc[1] = fmaf(p0.y, w, acc[1]);
                acc[2] = fmaf(p1.x, w, acc[2]);
                acc[3] = fmaf(p1.y, w, acc[3]);
                acc[4] = fmaf(p2.x, w, acc[4]);
                acc[5] = fmaf(p2.y, w, acc[5]);
                acc[6] = fmaf(p3.x, w, acc[6]);
                acc[7] = fmaf(p3.y, w, acc[7]);
            }
        }
        const std::int64_t row_off = static_cast<std::int64_t>(t) * hidden + h0;
        if (shared_out) {
            const float sc = shared_coeff ? shared_coeff[t] : 1.0F;
            const uint4 sv = common::load_vec<uint4>(shared_out + row_off);
            const float2 s0 = common::bf16x2_bits_to_float2(sv.x);
            const float2 s1 = common::bf16x2_bits_to_float2(sv.y);
            const float2 s2 = common::bf16x2_bits_to_float2(sv.z);
            const float2 s3 = common::bf16x2_bits_to_float2(sv.w);
            acc[0] = fmaf(s0.x, sc, acc[0]);
            acc[1] = fmaf(s0.y, sc, acc[1]);
            acc[2] = fmaf(s1.x, sc, acc[2]);
            acc[3] = fmaf(s1.y, sc, acc[3]);
            acc[4] = fmaf(s2.x, sc, acc[4]);
            acc[5] = fmaf(s2.y, sc, acc[5]);
            acc[6] = fmaf(s3.x, sc, acc[6]);
            acc[7] = fmaf(s3.y, sc, acc[7]);
        }
        if constexpr (OutFp32) {
            if constexpr (AddResidual) {
                const float4 r0 = common::load_vec<float4>(static_cast<const float*>(residual) + row_off);
                const float4 r1 = common::load_vec<float4>(static_cast<const float*>(residual) + row_off + 4);
                acc[0] += r0.x; acc[1] += r0.y; acc[2] += r0.z; acc[3] += r0.w;
                acc[4] += r1.x; acc[5] += r1.y; acc[6] += r1.z; acc[7] += r1.w;
            }
            common::store_vec(static_cast<float*>(out) + row_off,
                              make_float4(acc[0], acc[1], acc[2], acc[3]));
            common::store_vec(static_cast<float*>(out) + row_off + 4,
                              make_float4(acc[4], acc[5], acc[6], acc[7]));
        } else {
            if constexpr (AddResidual) {
                const uint4 rv = common::load_vec<uint4>(
                    static_cast<const __nv_bfloat16*>(residual) + row_off);
                const float2 r0 = common::bf16x2_bits_to_float2(rv.x);
                const float2 r1 = common::bf16x2_bits_to_float2(rv.y);
                const float2 r2 = common::bf16x2_bits_to_float2(rv.z);
                const float2 r3 = common::bf16x2_bits_to_float2(rv.w);
                acc[0] += r0.x; acc[1] += r0.y; acc[2] += r1.x; acc[3] += r1.y;
                acc[4] += r2.x; acc[5] += r2.y; acc[6] += r3.x; acc[7] += r3.y;
            }
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
            common::store_vec(static_cast<__nv_bfloat16*>(out) + row_off,
                              make_uint4(*reinterpret_cast<const unsigned*>(&b0),
                                         *reinterpret_cast<const unsigned*>(&b1),
                                         *reinterpret_cast<const unsigned*>(&b2),
                                         *reinterpret_cast<const unsigned*>(&b3)));
        }
    } else {
        for (int lane = 0; lane < 8 && h0 + lane < hidden; ++lane) {
            const std::int32_t h = h0 + lane;
            float sum            = 0.0F;
            for (int j = 0; j < top_k; ++j) {
                const std::int32_t pos = (cached_k > 0) ? s_pos[j] : assign_to_packed[t * top_k + j];
                if (pos < 0) { continue; }
                const float w = (cached_k > 0) ? s_wt[j] : route_weights[t * top_k + j];
                sum = fmaf(__bfloat162float(packed_contrib[static_cast<std::int64_t>(pos) * hidden + h]),
                           w, sum);
            }
            const std::int64_t idx = static_cast<std::int64_t>(t) * hidden + h;
            if (shared_out) {
                const float sc = shared_coeff ? shared_coeff[t] : 1.0F;
                sum = fmaf(__bfloat162float(shared_out[idx]), sc, sum);
            }
            if constexpr (OutFp32) {
                if constexpr (AddResidual) { sum += static_cast<const float*>(residual)[idx]; }
                static_cast<float*>(out)[idx] = sum;
            } else {
                if constexpr (AddResidual) {
                    sum += __bfloat162float(static_cast<const __nv_bfloat16*>(residual)[idx]);
                }
                static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
            }
        }
    }
}

} // namespace

void launch_zero_fp32_buffer(float* ptr, std::size_t count, cudaStream_t stream) {
    if (!ptr || count == 0) { return; }
    constexpr int kThr = 256;
    const std::size_t vec_cnt = (count + 3) >> 2;
    const int blocks          = static_cast<int>(std::min<std::size_t>((vec_cnt + kThr - 1) / kThr, 4096));
    const bool streaming      = (count * sizeof(float) > current_device_l2_bytes() / 10U);
    if (streaming) {
        zero_fp32_vec4_kernel<true><<<blocks, kThr, 0, stream>>>(ptr, count);
    } else {
        zero_fp32_vec4_kernel<false><<<blocks, kThr, 0, stream>>>(ptr, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_combine_contributions(const float* contributions, const std::int32_t* route_ids,
                                  const float* route_weights, DeviceSubset subset,
                                  const __nv_bfloat16* shared_out, const float* shared_coeff,
                                  const void* residual, void* out, DType out_dtype,
                                  MoeEpilogue epilogue, DeviceValidity validity,
                                  std::int32_t hidden, std::int32_t tokens, std::int32_t top_k,
                                  cudaStream_t stream) {
    constexpr int kThr = 128;
    const dim3 grid(((hidden / 4) + kThr - 1) / kThr, tokens);
    const bool fp32 = (out_dtype == DType::FP32);
    const bool res  = (epilogue == MoeEpilogue::AddResidual);
    const void* res_ptr = res ? (residual ? residual : out) : nullptr;
    if (fp32 && res) {
        combine_contributions_kernel<true, true><<<grid, kThr, 0, stream>>>(
            contributions, route_ids, route_weights, subset, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else if (fp32 && !res) {
        combine_contributions_kernel<true, false><<<grid, kThr, 0, stream>>>(
            contributions, route_ids, route_weights, subset, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else if (!fp32 && res) {
        combine_contributions_kernel<false, true><<<grid, kThr, 0, stream>>>(
            contributions, route_ids, route_weights, subset, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else {
        combine_contributions_kernel<false, false><<<grid, kThr, 0, stream>>>(
            contributions, route_ids, route_weights, subset, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_combine_packed_bf16_contributions(const __nv_bfloat16* packed_contrib,
                                              const std::int32_t* assign_to_packed,
                                              const float* route_weights,
                                              const __nv_bfloat16* shared_out,
                                              const float* shared_coeff, const void* residual,
                                              void* out, DType out_dtype, MoeEpilogue epilogue,
                                              DeviceValidity validity, std::int32_t hidden,
                                              std::int32_t tokens, std::int32_t top_k,
                                              cudaStream_t stream) {
    constexpr int kThr  = 256;
    const dim3 grid((((hidden + 7) / 8) + kThr - 1) / kThr, tokens);
    const bool fp32     = (out_dtype == DType::FP32);
    const bool res      = (epilogue == MoeEpilogue::AddResidual);
    const void* res_ptr = res ? (residual ? residual : out) : nullptr;
    if (fp32 && res) {
        combine_packed_bf16_kernel<true, true><<<grid, kThr, 0, stream>>>(
            packed_contrib, assign_to_packed, route_weights, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else if (fp32 && !res) {
        combine_packed_bf16_kernel<true, false><<<grid, kThr, 0, stream>>>(
            packed_contrib, assign_to_packed, route_weights, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else if (!fp32 && res) {
        combine_packed_bf16_kernel<false, true><<<grid, kThr, 0, stream>>>(
            packed_contrib, assign_to_packed, route_weights, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else {
        combine_packed_bf16_kernel<false, false><<<grid, kThr, 0, stream>>>(
            packed_contrib, assign_to_packed, route_weights, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_finalize_routed_sum(const float* routed_sum, const __nv_bfloat16* shared_out,
                                const float* shared_coeff, const void* residual, void* out,
                                DType out_dtype, MoeEpilogue epilogue, DeviceValidity validity,
                                std::int32_t hidden, std::int32_t tokens, cudaStream_t stream) {
    constexpr int kThr  = 128;
    const dim3 grid(((hidden / 4) + kThr - 1) / kThr, tokens);
    const bool fp32     = (out_dtype == DType::FP32);
    const bool res      = (epilogue == MoeEpilogue::AddResidual);
    const void* res_ptr = res ? (residual ? residual : out) : nullptr;
    const std::size_t routed_bytes =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden) * sizeof(float);
    const bool streaming_routed =
        (routed_sum != nullptr) && (routed_bytes > current_device_l2_bytes() / 10U);
    if (fp32 && res) {
        finalize_routed_sum_kernel<true, true><<<grid, kThr, 0, stream>>>(
            routed_sum, shared_out, shared_coeff, res_ptr, out, validity, hidden, tokens,
            streaming_routed);
    } else if (fp32 && !res) {
        finalize_routed_sum_kernel<true, false><<<grid, kThr, 0, stream>>>(
            routed_sum, shared_out, shared_coeff, res_ptr, out, validity, hidden, tokens,
            streaming_routed);
    } else if (!fp32 && res) {
        finalize_routed_sum_kernel<false, true><<<grid, kThr, 0, stream>>>(
            routed_sum, shared_out, shared_coeff, res_ptr, out, validity, hidden, tokens,
            streaming_routed);
    } else {
        finalize_routed_sum_kernel<false, false><<<grid, kThr, 0, stream>>>(
            routed_sum, shared_out, shared_coeff, res_ptr, out, validity, hidden, tokens,
            streaming_routed);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_epilogue_only(const __nv_bfloat16* shared_out, const float* shared_coeff,
                          const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                          DeviceValidity validity, std::int32_t hidden, std::int32_t tokens,
                          cudaStream_t stream) {
    launch_finalize_routed_sum(nullptr, shared_out, shared_coeff, residual, out, out_dtype,
                               epilogue, validity, hidden, tokens, stream);
}

} // namespace ninfer::ops::sm12x::moe
