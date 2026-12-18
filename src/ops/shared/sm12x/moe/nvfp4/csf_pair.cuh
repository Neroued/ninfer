#pragma once

#include "shared/sm12x/moe/nvfp4/launch.h"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

namespace ninfer::ops::sm12x::moe {
// Warp-register NVFP4 online quantization epilogue (8 threads with same lane&3 pack 16 features ->
// uint2 + 1B scale).
__device__ __forceinline__ void store_product_nvfp4(float lo, float hi, float divisor,
                                                    std::uint8_t* __restrict__ mid_codes,
                                                    std::uint8_t* __restrict__ mid_scales,
                                                    int mid_scale_stride, int intermediate,
                                                    int dst_col, int feature_base) {
    const int lane = threadIdx.x & 31;
    const int r    = lane >> 2;
    float maximum  = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
    for (int delta = 4; delta <= 16; delta <<= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, delta));
    }
    const std::uint8_t scale = common::nvfp4_activation_scale(maximum, divisor);
    const unsigned packed =
        common::quantize_nvfp4_activation_pair(make_float2(lo, hi), divisor, scale);
    unsigned low  = (packed & 15U) << (r * 4);
    unsigned high = (packed >> 4) << (r * 4);
#pragma unroll
    for (int delta = 4; delta <= 16; delta <<= 1) {
        low |= __shfl_xor_sync(0xFFFFFFFFU, low, delta);
        high |= __shfl_xor_sync(0xFFFFFFFFU, high, delta);
    }
    if (r == 0 && dst_col >= 0 && feature_base < intermediate) {
        *reinterpret_cast<uint2*>(mid_codes +
                                  static_cast<std::int64_t>(dst_col) * (intermediate >> 1) +
                                  (feature_base >> 1)) = make_uint2(low, high);
        auto* srow = mid_scales + static_cast<std::int64_t>(dst_col) * mid_scale_stride;
        srow[feature_base >> 4] = scale;
        if (feature_base + 16 == intermediate) {
            for (int p = (intermediate >> 4); p < mid_scale_stride; ++p) { srow[p] = 0U; }
        }
    }
}

namespace csf_pair {
// These two schedules use complete expert matrices with full 128-row
// tiles and K divisible by 512. Each 128 x 4 tile has eight 32 x 2 blocks.
// One page spans 32 tiles and adds one sentinel to the offset plane.
__device__ __forceinline__ common::csf32_dev::BlockLoc locate(const Csf32ScaleView& src,
                                                              unsigned row, unsigned col) {
    const auto ordinal = (row >> 7) * (src.columns * 2) + (col >> 1) * 4 + ((row >> 5) & 3);
    const auto page    = ordinal >> 8;
    return {ordinal * 32, ordinal + page, page, row, 2};
}

// E2M1 times a finite nonnegative E4M3 scale is exact in FP16. Native
// half-input, FP32-accumulator FMA avoids scalar widening without changing
// the represented operands or the FP32 matrix/calibration factors.
__device__ __forceinline__ float dot_pair(float accum, unsigned w, unsigned x) {
    asm("{.reg .b16 ax,ay,bx,by;mov.b32 {ax,ay},%1;mov.b32 {bx,by},%2;"
        "fma.rn.f32.f16 %0,ax,bx,%0;fma.rn.f32.f16 %0,ay,by,%0;}"
        : "+f"(accum)
        : "r"(w), "r"(x));
    return accum;
}

__device__ __forceinline__ unsigned scales_f16_pair(unsigned packed) {
    unsigned result;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(result) : "h"(static_cast<std::uint16_t>(packed)));
    return result;
}

__device__ __forceinline__ unsigned pair_low(std::uint8_t code, unsigned scales) {
    unsigned value, result;
    asm("{.reg .b8 p;mov.b32 {p,_,_,_},%1;cvt.rn.f16x2.e2m1x2 %0,p;}"
        : "=r"(value)
        : "r"(unsigned(code)));
    asm("{.reg .b16 x,y;.reg .b32 s;mov.b32 {x,y},%2;mov.b32 s,{x,x};mul.rn.f16x2 %0,%1,s;}"
        : "=r"(result)
        : "r"(value), "r"(scales));
    return result;
}

__device__ __forceinline__ unsigned pair_high(std::uint8_t code, unsigned scales) {
    unsigned value, result;
    asm("{.reg .b8 p;mov.b32 {p,_,_,_},%1;cvt.rn.f16x2.e2m1x2 %0,p;}"
        : "=r"(value)
        : "r"(unsigned(code)));
    asm("{.reg .b16 x,y;.reg .b32 s;mov.b32 {x,y},%2;mov.b32 s,{y,y};mul.rn.f16x2 %0,%1,s;}"
        : "=r"(result)
        : "r"(value), "r"(scales));
    return result;
}

__device__ __forceinline__ unsigned scale_word(unsigned row, unsigned group4) {
    // Consecutive rows are conflict-free during decode; the XOR also spreads
    // the two-K16-group word loads of each consumer warp over shared banks.
    return group4 * 64 + (row ^ ((group4 & 15) * 2));
}

// A full-K tile of 64 rows holds four scales per word. One half of
// the buffer is sufficient to prefetch all compressed nibbles. Decode
// from the end to permit in-place expansion without a second full tile.
template <bool Gate>
__device__ void restore(unsigned* scales, const Csf32ScaleView& src, int row0, int intermediate,
                        int groups) {
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const unsigned rows[2] = {unsigned(row0), unsigned(row0 + (Gate ? intermediate : 32))};
    const int quads        = groups / 4;
    __shared__ unsigned bounds[64][4];
    // Each 32-row half spans at most two exception pages. Stage sparse
    // pages once for all eight warps. Densely patched pages use the
    // original records, with no dependency on the cache capacity.
    constexpr int capacity = 256, slots = 4, vectors = capacity / 8 + 1;
    __shared__ unsigned starts[slots], ends[slots];
    __shared__ __align__(16) std::uint16_t exceptions[slots][vectors * 8];
    __shared__ __align__(16) std::uint8_t bases[2][32];
    if (tid < 4) {
        const auto row = tid < 2 ? rows[0] : rows[1];
        const auto off = (tid & 1) * 16;
        common::cp_async<16>(bases[tid / 2] + off, src.bases + src.row_begin + row + off);
    }
    auto* packed = reinterpret_cast<std::uint8_t*>(scales);
    for (int i = tid; i < quads * 8; i += 256) {
        const auto loc = locate(src, (i & 4) ? rows[1] : rows[0], (i / 8) * 4 + ((i / 2) & 1) * 2);
        common::cp_async<16>(packed + i * 16, src.nibbles + loc.nibbles + (i & 1) * 16);
    }
    common::cp_commit();

    if (int(tid) < quads * 4) {
        const auto loc = locate(src, (tid & 2) ? rows[1] : rows[0], tid / 4 * 4 + (tid & 1) * 2);
        bounds[tid / 4][tid % 4] =
            unsigned(src.offsets[loc.offset]) | (unsigned(src.offsets[loc.offset + 1]) << 16);
    }
    if (tid < slots) {
        const auto row  = tid < 2 ? rows[0] : rows[1];
        const auto skew = ((src.row_begin + row) / 128 * quads) & 31;
        const int first = (tid & 1) ? 32 - int(skew) : 0;
        ends[tid]       = 0;
        if (first < quads) {
            const int last = min(quads - 1, int(32 * (1 + (tid & 1)) - skew - 1));
            const auto loc = locate(src, row, last * 4 + 2);
            starts[tid]    = src.page_bases[loc.page] / 2;
            ends[tid]      = src.offsets[loc.offset + 1];
        }
    }
    __syncthreads();
    if (tid < slots * vectors) {
        const int slot     = tid / vectors;
        const unsigned off = (tid % vectors) * 8;
        const auto count   = ends[slot];
        if (count && count <= capacity && off < count + (starts[slot] & 7)) {
            const auto pos   = (starts[slot] & ~7U) + off;
            const auto bytes = min(std::uint64_t(16), (src.exception_count - pos) * 2);
            common::cp_async_zfill<16>(exceptions[slot] + off, src.exceptions + pos, int(bytes));
        }
    }
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();
    const int part      = warp % 2;
    const unsigned base = bases[part][lane];
    const int skew      = int(((src.row_begin + (part ? rows[1] : rows[0])) / 128 * quads) & 31);
    for (int high = quads - 1; high >= 0; high -= 4) {
        const int g             = high - warp / 2;
        const int slot          = part * 2 + (skew + g) / 32;
        const auto lo           = packed[g * 128 + part * 64 + lane],
                   hi           = packed[g * 128 + part * 64 + 32 + lane];
        const unsigned repeated = __byte_perm(lo | (unsigned(hi) << 8), 0, 0x1100);
        const unsigned decoded =
            ((repeated & 0x000f000fU) | ((repeated >> 4) & 0x0f000f00U)) + base * 0x01010101U;
        __syncthreads();
        scales[scale_word(part * 32 + lane, g)] = decoded;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned interval = bounds[g][part * 2 + j];
            const unsigned start = interval & 65535, stop = interval >> 16;
            for (unsigned index = start + lane; index < stop; index += 32) {
                const unsigned page                              = starts[slot];
                const unsigned rec                               = ends[slot] <= capacity
                                                                       ? exceptions[slot][(page & 7) + index]
                                                                       : src.exceptions[std::uint64_t(page) + index];
                const unsigned r                                 = part * 32 + (rec & 255) / 2;
                packed[4 * scale_word(r, g) + 2 * j + (rec & 1)] = rec >> 8;
            }
        }
    }
    __syncthreads();
}

template <bool Gate, int Hidden, int Intermediate>
__global__ __launch_bounds__(256, 3) void contract(
    const std::uint8_t* input, const std::uint8_t* input_scales, ExpertMatrixDeviceView bank,
    ExpertActivationCalibration cal, GroupedRoutingBuffers groups, std::uint8_t* product,
    std::uint8_t* product_scales, float* sum, ClampedSwiGluAct act, int hidden, int intermediate) {
    if constexpr (Hidden) hidden = Hidden;
    if constexpr (Intermediate) intermediate = Intermediate;
    constexpr int Columns = 2, features = Gate ? 32 : 64, warps = 8;
    const int k           = Gate ? hidden : intermediate;
    const int scale_count = k / 16;
    extern __shared__ __align__(16) unsigned decoded[];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    const int row_tiles = (Gate ? intermediate : hidden) / features;
    const int jobs      = groups.select_jobs();
    for (int task = blockIdx.x; task < jobs * row_tiles; task += gridDim.x) {
        const int job = task / row_tiles, row0 = task % row_tiles * features;
        const int expert = groups.job_experts[job], begin = groups.job_starts[job],
                  end     = begin + groups.job_counts[job];
        const auto weight = resolve_expert_matrix(bank, expert);
        if (!weight.valid) {
            if constexpr (Gate) {
                if (tid < (end - begin) * 2) {
                    const int offset =
                        (begin + tid / 2) * (intermediate / 16) + row0 / 16 + tid % 2;
                    reinterpret_cast<uint2*>(product)[offset] = make_uint2(0, 0);
                    product_scales[offset]                    = 0;
                }
            }
            continue;
        }
        restore<Gate>(decoded, weight.csf, row0, intermediate, scale_count);
        const float div         = resolve_activation_divisor(cal, !Gate, expert);
        const float product_div = resolve_activation_divisor(cal, true, expert);
        const float factor      = nvfp4_alpha(div, weight.matrix_scale, true);
        uint4 carry[Gate ? 2 : 1];
#pragma unroll 1
        for (int r = 0; r < features / warps; ++r) {
            const int row = warp + r * warps;
            if (Gate || r == 0) {
#pragma unroll
                for (int part = 0; part < (Gate ? 2 : 1); ++part) {
                    const auto* first = weight.codes +
                                        std::int64_t(row0 + row + part * intermediate) * (k / 2) +
                                        lane * 16;
                    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
                                 : "=r"(carry[part].x), "=r"(carry[part].y), "=r"(carry[part].z),
                                   "=r"(carry[part].w)
                                 : "l"(first)
                                 : "memory");
                }
            }
            float acc[Gate ? 2 : 1][Columns]{};
            for (int group = lane * 2; group < scale_count; group += 64) {
                uint4 next_codes[Gate ? 2 : 1], xcodes[Columns];
                const bool within    = group + 64 < scale_count;
                const int next_row   = within ? row : row + warps,
                          next_group = within ? group + 64 : lane * 2;
                const bool following = within || (!Gate && next_row < features);
                unsigned scales[Gate ? 2 : 1], xscales[Columns];
#pragma unroll
                for (int part = 0; part < (Gate ? 2 : 1); ++part) {
                    const int local = row + part * 32;
                    if (following) {
                        const auto* next =
                            weight.codes +
                            std::int64_t(row0 + next_row + part * intermediate) * (k / 2) +
                            next_group * 8;
                        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
                                     : "=r"(next_codes[part].x), "=r"(next_codes[part].y),
                                       "=r"(next_codes[part].z), "=r"(next_codes[part].w)
                                     : "l"(next)
                                     : "memory");
                    }
                    const unsigned scale = reinterpret_cast<const std::uint16_t*>(
                        decoded)[scale_word(local, group / 4) * 2 + (group % 4) / 2];
                    scales[part] = scales_f16_pair(scale);
                }
#pragma unroll
                for (int col = 0; col < Columns; ++col) {
                    if (begin + col >= end) continue;
                    const auto* addr = input + std::int64_t((begin + col)) * (k / 2) + group * 8;
                    asm("ld.global.ca.v4.u32 {%0,%1,%2,%3},[%4];"
                        : "=r"(xcodes[col].x), "=r"(xcodes[col].y), "=r"(xcodes[col].z),
                          "=r"(xcodes[col].w)
                        : "l"(addr));
                    xscales[col] = scales_f16_pair(*reinterpret_cast<const std::uint16_t*>(
                        input_scales + std::int64_t((begin + col)) * scale_count + group));
                }
#pragma unroll
                for (int pair = 0; pair < 16; ++pair) {
                    unsigned w[Gate ? 2 : 1];
#pragma unroll
                    for (int part = 0; part < (Gate ? 2 : 1); ++part) {
                        const unsigned word = pair < 4    ? carry[part].x
                                              : pair < 8  ? carry[part].y
                                              : pair < 12 ? carry[part].z
                                                          : carry[part].w;
                        w[part] =
                            pair < 8
                                ? pair_low(std::uint8_t(word >> (8 * (pair & 3))), scales[part])
                                : pair_high(std::uint8_t(word >> (8 * (pair & 3))), scales[part]);
                    }
#pragma unroll
                    for (int col = 0; col < Columns; ++col) {
                        if (begin + col >= end) continue;
                        const unsigned word = pair < 4    ? xcodes[col].x
                                              : pair < 8  ? xcodes[col].y
                                              : pair < 12 ? xcodes[col].z
                                                          : xcodes[col].w;
                        const unsigned x =
                            pair < 8
                                ? pair_low(std::uint8_t(word >> (8 * (pair & 3))), xscales[col])
                                : pair_high(std::uint8_t(word >> (8 * (pair & 3))), xscales[col]);
#pragma unroll
                        for (int part = 0; part < (Gate ? 2 : 1); ++part)
                            acc[part][col] = dot_pair(acc[part][col], w[part], x);
                    }
                }
                if (following) {
#pragma unroll
                    for (int part = 0; part < (Gate ? 2 : 1); ++part)
                        carry[part] = next_codes[part];
                }
            }
            // Finish every lane's scale reads before lane 0 reuses the storage for products.
            if constexpr (Gate) __syncwarp();
#pragma unroll
            for (int col = 0; col < Columns; ++col) {
                if (begin + col >= end) continue;
                const float dot   = common::warp_reduce_sum(acc[0][col]);
                const float first = dot * factor;
                if constexpr (Gate) {
                    const float second = common::warp_reduce_sum(acc[1][col]) * factor;
                    // This row's contraction is complete: its scale slots can
                    // hold FP32 products until all rows reach the quantizer.
                    if (!lane)
                        reinterpret_cast<float*>(decoded)[scale_word(row, col)] =
                            act(first, second);
                } else if (!lane) {
                    const int slot     = begin + col;
                    const float scaled = Nvfp4RouteScale(div, weight.matrix_scale,
                                                         true)(groups.sorted_weights[slot]);
                    atomicAdd(sum + std::int64_t(groups.sorted_tokens[slot]) * hidden + row0 + row,
                              dot * scaled);
                }
            }
        }
        if constexpr (Gate) {
            __syncthreads();
            if (warp < 2) {
                const int col = lane & 3, feature = warp * 16 + (lane >> 2);
                const bool valid = col < Columns && begin + col < end;
                const float lo =
                    valid ? reinterpret_cast<const float*>(decoded)[scale_word(feature, col)] : 0;
                const float hi =
                    valid ? reinterpret_cast<const float*>(decoded)[scale_word(feature + 8, col)]
                          : 0;
                store_product_nvfp4(lo, hi, product_div, product, product_scales, intermediate / 16,
                                    intermediate, valid ? begin + col : -1, row0 + warp * 16);
            }
        }
        __syncthreads();
    }
}
} // namespace csf_pair
} // namespace ninfer::ops::sm12x::moe
