#include "cuda_bridge.h"
#include "ninfer/ops/embedding.h"
#include "common/base/operands.h"
#include "common/target_hardware.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

inline unsigned grid_for_1d(std::int64_t items, int block = 256) noexcept {
    const std::int64_t raw = (items + block - 1) / block;
    return static_cast<unsigned>(std::min<std::int64_t>(raw, 65535));
}

template <bool UnitScale, bool AddTo>
__global__ void embed_bf16_vec8_kernel(const std::int32_t* __restrict__ ids,
                                       const uint4* __restrict__ table, uint4* __restrict__ out,
                                       int vocab_begin, int vocab_size, int vecs_per_row,
                                       int tokens, float scale) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * vecs_per_row;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = static_cast<int>(i / vecs_per_row);
        const int col = static_cast<int>(i - static_cast<std::int64_t>(tok) * vecs_per_row);
        const int row = ids[tok] - vocab_begin;
        if (row < 0 || row >= vocab_size) {
            if constexpr (!AddTo) { out[i] = make_uint4(0, 0, 0, 0); }
            continue;
        }
        const uint4 v = table[static_cast<std::int64_t>(row) * vecs_per_row + col];
        if constexpr (UnitScale && !AddTo) {
            out[i] = v;
        } else {
            const uint4 cur = AddTo ? out[i] : make_uint4(0, 0, 0, 0);
            auto op         = [&](std::uint32_t tb, std::uint32_t cb) {
                const float2 tf = common::bf16x2_bits_to_float2(tb);
                float x0        = UnitScale ? tf.x : tf.x * scale;
                float x1        = UnitScale ? tf.y : tf.y * scale;
                if constexpr (AddTo) {
                    const float2 cf = common::bf16x2_bits_to_float2(cb);
                    x0 += cf.x;
                    x1 += cf.y;
                }
                return common::pack_bf16x2(x0, x1);
            };
            out[i] = make_uint4(op(v.x, cur.x), op(v.y, cur.y), op(v.z, cur.z), op(v.w, cur.w));
        }
    }
}

template <bool AddTo>
__global__ void embed_bf16_scalar_kernel(const std::int32_t* __restrict__ ids,
                                         const __nv_bfloat16* __restrict__ table,
                                         __nv_bfloat16* __restrict__ out, int vocab_begin,
                                         int vocab_size, int d, int tokens, float scale) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * d;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = static_cast<int>(i / d);
        const int col = static_cast<int>(i - static_cast<std::int64_t>(tok) * d);
        const int row = ids[tok] - vocab_begin;
        if (row < 0 || row >= vocab_size) {
            if constexpr (!AddTo) { out[i] = __float2bfloat16_rn(0.0F); }
            continue;
        }
        const __nv_bfloat16 tv = table[static_cast<std::int64_t>(row) * d + col];
        if (!AddTo && scale == 1.0F) {
            out[i] = tv;
        } else {
            float v = __bfloat162float(tv) * scale;
            if constexpr (AddTo) { v += __bfloat162float(out[i]); }
            out[i] = __float2bfloat16_rn(v);
        }
    }
}

template <bool AddTo>
__global__ void embed_q8_vec8_kernel(const std::int32_t* __restrict__ ids,
                                     const std::uint8_t* __restrict__ codes,
                                     const std::uint8_t* __restrict__ scales,
                                     __nv_bfloat16* __restrict__ out, int vocab_begin,
                                     int vocab_size, int d, int padded_k, int tokens,
                                     float opt_scale) {
    const int chunks_per_row = d / 8;
    const int groups_per_row = padded_k / 32;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * chunks_per_row;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok   = static_cast<int>(i / chunks_per_row);
        const int chunk = static_cast<int>(i - static_cast<std::int64_t>(tok) * chunks_per_row);
        const int d0    = chunk * 8;
        auto* dst_ptr   = out + static_cast<std::int64_t>(tok) * d + d0;
        const int row   = ids[tok] - vocab_begin;
        if (row < 0 || row >= vocab_size) {
            if constexpr (!AddTo) { common::store_vec(dst_ptr, make_uint4(0, 0, 0, 0)); }
            continue;
        }
        const std::int64_t grp = static_cast<std::int64_t>(row) * groups_per_row + (d0 / 32);
        const float sc         = common::load_fp16_unaligned(scales + grp * 2) * opt_scale;
        const uint2 packed     = common::load_vec<uint2>(
            codes + static_cast<std::int64_t>(row) * padded_k + d0);
        const std::uint32_t words[2] = {packed.x, packed.y};
        std::uint32_t out_w[4];
        const uint4 cur              = AddTo ? common::load_vec<uint4>(dst_ptr) : make_uint4(0, 0, 0, 0);
        const std::uint32_t cur_w[4] = {cur.x, cur.y, cur.z, cur.w};
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
            for (int pi = 0; pi < 2; ++pi) {
                const std::uint16_t p16 = static_cast<std::uint16_t>(words[wi] >> (pi * 16));
                const float v0          = static_cast<float>(static_cast<std::int8_t>(p16 & 0xffU)) * sc;
                const float v1          = static_cast<float>(static_cast<std::int8_t>(p16 >> 8)) * sc;
                if constexpr (AddTo) {
                    const float2 cf          = common::bf16x2_bits_to_float2(cur_w[wi * 2 + pi]);
                    out_w[wi * 2 + pi]       = common::pack_bf16x2(cf.x + v0, cf.y + v1);
                } else {
                    out_w[wi * 2 + pi] = common::pack_bf16x2(v0, v1);
                }
            }
        }
        common::store_vec(dst_ptr, make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]));
    }
}

template <bool AddTo>
__global__ void embed_q6_vec8_kernel(const std::int32_t* __restrict__ ids,
                                     const std::uint8_t* __restrict__ codes,
                                     const std::uint8_t* __restrict__ high,
                                     const std::uint8_t* __restrict__ scales,
                                     __nv_bfloat16* __restrict__ out, int vocab_begin,
                                     int vocab_size, int d, int padded_k, int tokens,
                                     float opt_scale) {
    const int chunks_per_row = d / 8;
    const int groups_per_row = padded_k / 64;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * chunks_per_row;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok   = static_cast<int>(i / chunks_per_row);
        const int chunk = static_cast<int>(i - static_cast<std::int64_t>(tok) * chunks_per_row);
        const int d0    = chunk * 8;
        auto* dst_ptr   = out + static_cast<std::int64_t>(tok) * d + d0;
        const int row   = ids[tok] - vocab_begin;
        if (row < 0 || row >= vocab_size) {
            if constexpr (!AddTo) { common::store_vec(dst_ptr, make_uint4(0, 0, 0, 0)); }
            continue;
        }
        const std::int64_t grp = static_cast<std::int64_t>(row) * groups_per_row + (d0 / 64);
        const std::uint8_t* c_grp = codes + grp * common::Q6RowSplitStorage::kCodeBytesPerGroup;
        const std::uint8_t* h_grp = high + grp * common::Q6RowSplitStorage::kHighBytesPerGroup;
        const float sc            = common::load_fp16_unaligned(scales + grp * 2) * opt_scale;
        const int base_idx        = d0 & 63;
        float vals[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vals[j] = static_cast<float>(common::unpack_q6_code(c_grp, h_grp, base_idx + j)) * sc;
        }
        if constexpr (AddTo) {
            const uint4 cur = common::load_vec<uint4>(dst_ptr);
            const float2 c0 = common::bf16x2_bits_to_float2(cur.x);
            const float2 c1 = common::bf16x2_bits_to_float2(cur.y);
            const float2 c2 = common::bf16x2_bits_to_float2(cur.z);
            const float2 c3 = common::bf16x2_bits_to_float2(cur.w);
            common::store_vec(dst_ptr,
                              make_uint4(common::pack_bf16x2(c0.x + vals[0], c0.y + vals[1]),
                                         common::pack_bf16x2(c1.x + vals[2], c1.y + vals[3]),
                                         common::pack_bf16x2(c2.x + vals[4], c2.y + vals[5]),
                                         common::pack_bf16x2(c3.x + vals[6], c3.y + vals[7])));
        } else {
            common::store_vec(dst_ptr, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                  common::pack_bf16x2(vals[2], vals[3]),
                                                  common::pack_bf16x2(vals[4], vals[5]),
                                                  common::pack_bf16x2(vals[6], vals[7])));
        }
    }
}

template <bool AddTo>
__global__ void embed_fp8_row_kernel(const std::int32_t* __restrict__ ids,
                                     const std::uint8_t* __restrict__ codes,
                                     const __nv_bfloat16* __restrict__ row_scales,
                                     __nv_bfloat16* __restrict__ out, int vocab_begin,
                                     int vocab_size, int d, int tokens, float opt_scale) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * d;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = static_cast<int>(i / d);
        const int col = static_cast<int>(i - static_cast<std::int64_t>(tok) * d);
        const int row = ids[tok] - vocab_begin;
        if (row < 0 || row >= vocab_size) {
            if constexpr (!AddTo) { out[i] = __float2bfloat16_rn(0.0F); }
            continue;
        }
        const float sc = __bfloat162float(row_scales[row]) * opt_scale;
        float v        = common::decode_e4m3(codes[static_cast<std::int64_t>(row) * d + col]) * sc;
        if constexpr (AddTo) { v += __bfloat162float(out[i]); }
        out[i] = __float2bfloat16_rn(v);
    }
}

template <bool AddTo>
__global__ void embed_fp8_row_vec8_kernel(const std::int32_t* __restrict__ ids,
                                          const std::uint8_t* __restrict__ codes,
                                          const __nv_bfloat16* __restrict__ row_scales,
                                          __nv_bfloat16* __restrict__ out, int vocab_begin,
                                          int vocab_size, int d, int tokens, float opt_scale) {
    const int chunks_per_row = d / 8;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * chunks_per_row;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok   = static_cast<int>(i / chunks_per_row);
        const int chunk = static_cast<int>(i - static_cast<std::int64_t>(tok) * chunks_per_row);
        const int d0    = chunk * 8;
        auto* dst_ptr   = out + static_cast<std::int64_t>(tok) * d + d0;
        const int row   = ids[tok] - vocab_begin;
        if (row < 0 || row >= vocab_size) {
            if constexpr (!AddTo) { common::store_vec(dst_ptr, make_uint4(0, 0, 0, 0)); }
            continue;
        }
        const float sc     = __bfloat162float(row_scales[row]) * opt_scale;
        const uint2 packed = common::load_vec<uint2>(codes + static_cast<std::int64_t>(row) * d + d0);
        const std::uint16_t pairs[4] = {
            static_cast<std::uint16_t>(packed.x & 0xffffU),
            static_cast<std::uint16_t>(packed.x >> 16),
            static_cast<std::uint16_t>(packed.y & 0xffffU),
            static_cast<std::uint16_t>(packed.y >> 16),
        };
        const uint4 cur              = AddTo ? common::load_vec<uint4>(dst_ptr) : make_uint4(0, 0, 0, 0);
        const std::uint32_t cur_w[4] = {cur.x, cur.y, cur.z, cur.w};
        std::uint32_t out_w[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = common::fp8_code2_to_float2(pairs[p]);
            float v0       = f.x * sc;
            float v1       = f.y * sc;
            if constexpr (AddTo) {
                const float2 cf = common::bf16x2_bits_to_float2(cur_w[p]);
                v0 += cf.x;
                v1 += cf.y;
            }
            out_w[p] = common::pack_bf16x2(v0, v1);
        }
        common::store_vec(dst_ptr, make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]));
    }
}

__global__ void embed_interp_add_vec8_kernel(const uint4* __restrict__ table,
                                             const std::int32_t* __restrict__ indices,
                                             const float* __restrict__ weights,
                                             uint4* __restrict__ x, int vecs_per_row, int points) {
    const std::int64_t total = static_cast<std::int64_t>(points) * vecs_per_row;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int p   = static_cast<int>(i / vecs_per_row);
        const int col = static_cast<int>(i - static_cast<std::int64_t>(p) * vecs_per_row);
        const int i0  = indices[p * 4 + 0];
        const int i1  = indices[p * 4 + 1];
        const int i2  = indices[p * 4 + 2];
        const int i3  = indices[p * 4 + 3];
        const float w0 = weights[p * 4 + 0];
        const float w1 = weights[p * 4 + 1];
        const float w2 = weights[p * 4 + 2];
        const float w3 = weights[p * 4 + 3];
        const uint4 t0 = table[static_cast<std::int64_t>(i0) * vecs_per_row + col];
        const uint4 t1 = table[static_cast<std::int64_t>(i1) * vecs_per_row + col];
        const uint4 t2 = table[static_cast<std::int64_t>(i2) * vecs_per_row + col];
        const uint4 t3 = table[static_cast<std::int64_t>(i3) * vecs_per_row + col];
        const uint4 xv = x[i];
        auto blend     = [&](std::uint32_t xb, std::uint32_t b0, std::uint32_t b1, std::uint32_t b2,
                             std::uint32_t b3) {
            const float2 xf = common::bf16x2_bits_to_float2(xb);
            const float2 f0 = common::bf16x2_bits_to_float2(b0);
            const float2 f1 = common::bf16x2_bits_to_float2(b1);
            const float2 f2 = common::bf16x2_bits_to_float2(b2);
            const float2 f3 = common::bf16x2_bits_to_float2(b3);
            const float rx  = xf.x + f0.x * w0 + f1.x * w1 + f2.x * w2 + f3.x * w3;
            const float ry  = xf.y + f0.y * w0 + f1.y * w1 + f2.y * w2 + f3.y * w3;
            return common::pack_bf16x2(rx, ry);
        };
        x[i] = make_uint4(blend(xv.x, t0.x, t1.x, t2.x, t3.x),
                          blend(xv.y, t0.y, t1.y, t2.y, t3.y),
                          blend(xv.z, t0.z, t1.z, t2.z, t3.z),
                          blend(xv.w, t0.w, t1.w, t2.w, t3.w));
    }
}

__global__ void embed_interp_add_scalar_kernel(const __nv_bfloat16* __restrict__ table,
                                               const std::int32_t* __restrict__ indices,
                                               const float* __restrict__ weights,
                                               __nv_bfloat16* __restrict__ x, int d, int points) {
    const std::int64_t total = static_cast<std::int64_t>(points) * d;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int p   = static_cast<int>(i / d);
        const int col = static_cast<int>(i - static_cast<std::int64_t>(p) * d);
        float acc     = __bfloat162float(x[i]);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int row = indices[p * 4 + c];
            acc += __bfloat162float(table[static_cast<std::int64_t>(row) * d + col]) *
                   weights[p * 4 + c];
        }
        x[i] = __float2bfloat16_rn(acc);
    }
}

} // namespace

void embedding(const Tensor& ids, const Weight& table, Tensor& out, const ExecutionView& exec,
               EmbeddingOptions opts) {
    if (!exec.valid()) { throw std::invalid_argument("embedding: invalid ExecutionView"); }
    common::validate_embedding(ids, table, out, opts, exec.device_id());
    if (!common::target_capabilities().supports_embedding(table.qtype)) {
        throw std::invalid_argument("embedding: unsupported table QType on this target");
    }
    const int tokens = ids.ne[0];
    if (tokens == 0) { return; }
    const int d       = table.k;
    const int padded  = table.padded_shape[1] > 0 ? table.padded_shape[1] : d;
    const auto* id_p  = static_cast<const std::int32_t*>(ids.data);
    auto* out_p       = static_cast<__nv_bfloat16*>(out.data);

    if (table.qtype == QType::BF16) {
        const bool vec8 = (d % 8) == 0 && common::is_aligned_ptr(table.qdata, 16) &&
                          common::is_aligned_ptr(out.data, 16);
        if (vec8) {
            const int vecs_per_row   = d / 8;
            const std::int64_t total = static_cast<std::int64_t>(tokens) * vecs_per_row;
            if (opts.scale == 1.0F && !opts.add_to) {
                embed_bf16_vec8_kernel<true, false><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const uint4*>(table.qdata), static_cast<uint4*>(out.data),
                    opts.vocab_begin, table.n, vecs_per_row, tokens, 1.0F);
            } else if (opts.scale == 1.0F && opts.add_to) {
                embed_bf16_vec8_kernel<true, true><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const uint4*>(table.qdata), static_cast<uint4*>(out.data),
                    opts.vocab_begin, table.n, vecs_per_row, tokens, 1.0F);
            } else if (!opts.add_to) {
                embed_bf16_vec8_kernel<false, false><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const uint4*>(table.qdata), static_cast<uint4*>(out.data),
                    opts.vocab_begin, table.n, vecs_per_row, tokens, opts.scale);
            } else {
                embed_bf16_vec8_kernel<false, true><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const uint4*>(table.qdata), static_cast<uint4*>(out.data),
                    opts.vocab_begin, table.n, vecs_per_row, tokens, opts.scale);
            }
        } else {
            const std::int64_t total = static_cast<std::int64_t>(tokens) * d;
            if (opts.add_to) {
                embed_bf16_scalar_kernel<true><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const __nv_bfloat16*>(table.qdata), out_p, opts.vocab_begin,
                    table.n, d, tokens, opts.scale);
            } else {
                embed_bf16_scalar_kernel<false><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const __nv_bfloat16*>(table.qdata), out_p, opts.vocab_begin,
                    table.n, d, tokens, opts.scale);
            }
        }
    } else if (table.qtype == QType::Q8_G32_FP16) {
        const std::int64_t chunks = static_cast<std::int64_t>(tokens) * (d / 8);
        if (opts.add_to) {
            embed_q8_vec8_kernel<true><<<grid_for_1d(chunks), 256, 0, cuda_stream_of(exec)>>>(
                id_p, static_cast<const std::uint8_t*>(table.qdata),
                static_cast<const std::uint8_t*>(table.scales), out_p, opts.vocab_begin, table.n, d,
                padded, tokens, opts.scale);
        } else {
            embed_q8_vec8_kernel<false><<<grid_for_1d(chunks), 256, 0, cuda_stream_of(exec)>>>(
                id_p, static_cast<const std::uint8_t*>(table.qdata),
                static_cast<const std::uint8_t*>(table.scales), out_p, opts.vocab_begin, table.n, d,
                padded, tokens, opts.scale);
        }
    } else if (table.qtype == QType::Q6_G64_FP16) {
        const std::int64_t chunks = static_cast<std::int64_t>(tokens) * (d / 8);
        if (opts.add_to) {
            embed_q6_vec8_kernel<true><<<grid_for_1d(chunks), 256, 0, cuda_stream_of(exec)>>>(
                id_p, static_cast<const std::uint8_t*>(table.qdata),
                static_cast<const std::uint8_t*>(table.qhigh),
                static_cast<const std::uint8_t*>(table.scales), out_p, opts.vocab_begin, table.n, d,
                padded, tokens, opts.scale);
        } else {
            embed_q6_vec8_kernel<false><<<grid_for_1d(chunks), 256, 0, cuda_stream_of(exec)>>>(
                id_p, static_cast<const std::uint8_t*>(table.qdata),
                static_cast<const std::uint8_t*>(table.qhigh),
                static_cast<const std::uint8_t*>(table.scales), out_p, opts.vocab_begin, table.n, d,
                padded, tokens, opts.scale);
        }
    } else if (table.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        const bool vec8 = (d % 8) == 0 && common::is_aligned_ptr(table.qdata, 8) &&
                          common::is_aligned_ptr(out.data, 16);
        if (vec8) {
            const std::int64_t chunks = static_cast<std::int64_t>(tokens) * (d / 8);
            if (opts.add_to) {
                embed_fp8_row_vec8_kernel<true><<<grid_for_1d(chunks), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const std::uint8_t*>(table.qdata),
                    static_cast<const __nv_bfloat16*>(table.scales), out_p, opts.vocab_begin,
                    table.n, d, tokens, opts.scale);
            } else {
                embed_fp8_row_vec8_kernel<false><<<grid_for_1d(chunks), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const std::uint8_t*>(table.qdata),
                    static_cast<const __nv_bfloat16*>(table.scales), out_p, opts.vocab_begin,
                    table.n, d, tokens, opts.scale);
            }
        } else {
            const std::int64_t total = static_cast<std::int64_t>(tokens) * d;
            if (opts.add_to) {
                embed_fp8_row_kernel<true><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const std::uint8_t*>(table.qdata),
                    static_cast<const __nv_bfloat16*>(table.scales), out_p, opts.vocab_begin,
                    table.n, d, tokens, opts.scale);
            } else {
                embed_fp8_row_kernel<false><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                    id_p, static_cast<const std::uint8_t*>(table.qdata),
                    static_cast<const __nv_bfloat16*>(table.scales), out_p, opts.vocab_begin,
                    table.n, d, tokens, opts.scale);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void embedding_interpolate_add(const Tensor& table, const Tensor& indices, const Tensor& weights,
                               Tensor& x, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("embedding_interpolate_add: invalid ExecutionView");
    }
    common::validate_embedding_interpolate_add(table, indices, weights, x, exec.device_id());
    const int d      = x.ne[0];
    const int points = x.ne[1];
    if (d == 0 || points == 0) { return; }
    if ((d % 8) == 0 && common::is_aligned_ptr(table.data, 16) && common::is_aligned_ptr(x.data, 16)) {
        const std::int64_t total = static_cast<std::int64_t>(points) * (d / 8);
        embed_interp_add_vec8_kernel<<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const uint4*>(table.data), static_cast<const std::int32_t*>(indices.data),
            static_cast<const float*>(weights.data), static_cast<uint4*>(x.data), d / 8, points);
    } else {
        const std::int64_t total = static_cast<std::int64_t>(points) * d;
        embed_interp_add_scalar_kernel<<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(table.data),
            static_cast<const std::int32_t*>(indices.data),
            static_cast<const float*>(weights.data), static_cast<__nv_bfloat16*>(x.data), d, points);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
