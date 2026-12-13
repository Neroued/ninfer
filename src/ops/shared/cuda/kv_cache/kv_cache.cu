#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/kv_cache.h"
#include "common/base/operands.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/cuda/kv_cache/context_kv_materialize.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

// Exact normalized Sylvester D256 Hadamard (identical butterfly order & 2^-4 scaling to v1)
__device__ __forceinline__ void hadamard_d32_cols(float (&values)[8], int lane) {
    constexpr unsigned kFull = 0xffffffffU;
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int col = 0; col < 8; ++col) {
            const float val  = values[col];
            const float peer = __shfl_xor_sync(kFull, val, stride);
            values[col]      = (lane & stride) == 0 ? __fadd_rn(val, peer) : __fsub_rn(peer, val);
        }
    }
}

__device__ __forceinline__ void normalized_hadamard_d256_contiguous(float (&values)[8], int lane) {
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int i = 0; i < span; ++i) {
                const float lo = values[base + i], hi = values[base + i + span];
                values[base + i]        = __fadd_rn(lo, hi);
                values[base + i + span] = __fsub_rn(lo, hi);
            }
        }
    }
    hadamard_d32_cols(values, lane);
#pragma unroll
    for (float& x : values) { x = __fmul_rn(x, 0x1p-4F); }
}

// Binary search seq index s in [0, num_seqs) such that cu_seqlens[s] <= tok < cu_seqlens[s + 1]
__device__ __forceinline__ int find_seq_for_token(const std::int32_t* cu_seqlens, int num_seqs,
                                                  int tok) {
    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= tok) lo = mid;
        else hi = mid;
    }
    return lo;
}

struct PagedTrackDev {
    std::uint8_t* arena_base            = nullptr;
    const void* page_table              = nullptr; // I32 PageOffset256::raw or I64 HostDirect byte offset
    bool host_direct                    = false;
    std::uint32_t block_tokens          = 64;
    std::uint32_t max_pages_per_seq     = 0;
    std::uint32_t sliding_window_blocks = 0;
    std::uint32_t cp_rank               = 0;
    std::uint32_t cp_size               = 1;
};

__device__ __forceinline__ bool resolve_paged_slot(const PagedTrackDev& tr, int table_row, int pos,
                                                   std::uint64_t& page_byte_off,
                                                   std::uint32_t& tok_in_page) {
    if (pos < 0) { return false; }
    const std::uint32_t upos         = static_cast<std::uint32_t>(pos);
    const std::uint32_t logical_page = upos / tr.block_tokens;
    tok_in_page                      = upos - logical_page * tr.block_tokens;
    if (tr.cp_size > 1U) {
        if ((logical_page % tr.cp_size) != tr.cp_rank) { return false; }
    }
    const std::uint32_t local_page = tr.cp_size > 1U ? (logical_page / tr.cp_size) : logical_page;
    const std::uint32_t slot_page =
        tr.sliding_window_blocks > 0U ? (local_page % tr.sliding_window_blocks) : local_page;
    if (slot_page >= tr.max_pages_per_seq) { return false; }
    const std::int64_t idx =
        static_cast<std::int64_t>(table_row) * tr.max_pages_per_seq + slot_page;
    if (tr.host_direct) {
        const std::uint64_t off =
            static_cast<std::uint64_t>(static_cast<const std::int64_t*>(tr.page_table)[idx]);
        if (off == context::kInvalidByteOffset) { return false; }
        page_byte_off = off;
        return true;
    }
    const std::uint32_t raw = static_cast<const std::uint32_t*>(tr.page_table)[idx];
    if (raw == context::PageOffset256::kInvalidRaw) { return false; }
    page_byte_off = static_cast<std::uint64_t>(raw) << 8;
    return true;
}

struct PlaneTargetDev {
    std::size_t data_off  = 0; // offset_bytes + layer_idx * layer_stride_bytes
    std::size_t scale_off = 0; // offset_bytes + layer_idx * layer_stride_bytes (if quantized)
    context::KvQuantFormat quant = context::KvQuantFormat::None;
    bool hadamard         = false;
    bool store_as_f16     = false;
    bool has_scale_plane  = false;
};

// One warp (32 lanes) encodes & stores ONE head vector (D features) of ONE plane at (page_byte_off, kv_head, tok_in_page).
__device__ __forceinline__ void write_single_plane_warp(
    const __nv_bfloat16* __restrict__ src_row, std::uint8_t* __restrict__ page_ptr,
    const PlaneTargetDev& pt, int d, int kv_head, std::uint32_t tok_in_page,
    std::uint32_t block_tokens, int lane) {
    const std::size_t slot_row =
        static_cast<std::size_t>(kv_head) * block_tokens + tok_in_page;
    std::uint8_t* data_base  = page_ptr + pt.data_off;
    std::uint8_t* scale_base = pt.has_scale_plane ? (page_ptr + pt.scale_off) : nullptr;

    // Fast path: D == 256 with optional Hadamard + any format (8 contiguous features per lane!)
    if (d == 256) {
        float vals[8];
        const uint4 raw = common::load_vec<uint4>(src_row + lane * 8);
        const float2 a  = common::bf16x2_bits_to_float2(raw.x);
        const float2 b  = common::bf16x2_bits_to_float2(raw.y);
        const float2 c  = common::bf16x2_bits_to_float2(raw.z);
        const float2 e  = common::bf16x2_bits_to_float2(raw.w);
        vals[0] = a.x; vals[1] = a.y; vals[2] = b.x; vals[3] = b.y;
        vals[4] = c.x; vals[5] = c.y; vals[6] = e.x; vals[7] = e.y;
        if (pt.hadamard) { normalized_hadamard_d256_contiguous(vals, lane); }

        if (pt.quant == context::KvQuantFormat::None) {
            if (pt.store_as_f16) {
                auto* dst = reinterpret_cast<__half*>(data_base) + slot_row * 256 + lane * 8;
                const uint4 packed = make_uint4(
                    common::pack_f16x2(vals[0], vals[1]), common::pack_f16x2(vals[2], vals[3]),
                    common::pack_f16x2(vals[4], vals[5]), common::pack_f16x2(vals[6], vals[7]));
                common::store_vec(dst, packed);
            } else {
                auto* dst = reinterpret_cast<__nv_bfloat16*>(data_base) + slot_row * 256 + lane * 8;
                if (!pt.hadamard) {
                    common::store_vec(dst, raw);
                } else {
                    const uint4 packed = make_uint4(
                        common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                        common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
                    common::store_vec(dst, packed);
                }
            }
            return;
        }
        if (pt.quant == context::KvQuantFormat::Int8Group64F16) {
            // 8 consecutive lanes (8 * 8 = 64 features) form one Int8Group64 group
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 8));
            const auto sc = common::int8_fp16_scale(amax);
            std::int8_t q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { q[i] = common::int8_quant_code(vals[i], sc.inverse_scale); }
            auto* dst = reinterpret_cast<std::int8_t*>(data_base) + slot_row * 256 + lane * 8;
            common::store_vec(dst, *reinterpret_cast<const uint2*>(q));
            if ((lane & 7) == 0 && scale_base) {
                reinterpret_cast<__half*>(scale_base)[slot_row * 4 + (lane >> 3)] = sc.scale;
            }
            return;
        }
        if (pt.quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
            // 16 consecutive lanes (16 * 8 = 128 features) form one Fp8Group128 group
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8, 16));
            const auto sc = common::fp8_ue8m0_scale(amax);
            unsigned q[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                q[p] = common::fp8_quant_code2(vals[2 * p], vals[2 * p + 1], sc.inverse_scale);
            }
            common::store_vec(data_base + slot_row * 256 + lane * 8,
                              make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16)));
            if ((lane & 15) == 0 && scale_base) {
                scale_base[slot_row * 2 + (lane >> 4)] = sc.scale;
            }
            return;
        }
        if (pt.quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
            // 2 consecutive lanes (2 * 8 = 16 features) form one NVFP4 group (unit divisor = 1.0F)
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
            amax                  = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 2));
            const std::uint8_t sc = common::nvfp4_activation_scale(amax, 1.0F);
            std::uint32_t packed  = 0;
            if (sc != 0) {
                const float dec       = common::decode_e4m3(sc);
                const std::uint8_t b0 = common::quantize_nvfp4_activation_pair(
                    make_float2(vals[0], vals[1]), 1.0F, sc);
                const std::uint8_t b1 = common::quantize_nvfp4_activation_pair(
                    make_float2(vals[2], vals[3]), 1.0F, sc);
                const std::uint8_t b2 = common::quantize_nvfp4_activation_pair(
                    make_float2(vals[4], vals[5]), 1.0F, sc);
                const std::uint8_t b3 = common::quantize_nvfp4_activation_pair(
                    make_float2(vals[6], vals[7]), 1.0F, sc);
                (void)dec;
                packed = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 8) |
                         (static_cast<std::uint32_t>(b2) << 16) |
                         (static_cast<std::uint32_t>(b3) << 24);
            }
            reinterpret_cast<std::uint32_t*>(data_base + slot_row * 128)[lane] = packed;
            if ((lane & 1) == 0 && scale_base) {
                scale_base[slot_row * 16 + (lane >> 1)] = sc;
            }
            return;
        }
    }

    // General D path (supports arbitrary D for None, Int8Group64F16, Fp8Group128Ue8m0, Nvfp4Group16Ue4m3)
    if (pt.quant == context::KvQuantFormat::None) {
        if (pt.store_as_f16) {
            auto* dst = reinterpret_cast<__half*>(data_base) + slot_row * d;
            for (int i = lane; i < d; i += 32) {
                dst[i] = __float2half_rn(__bfloat162float(src_row[i]));
            }
        } else {
            auto* dst = reinterpret_cast<__nv_bfloat16*>(data_base) + slot_row * d;
            for (int i = lane; i < d; i += 32) { dst[i] = src_row[i]; }
        }
        return;
    }
    if (pt.quant == context::KvQuantFormat::Int8Group64F16) {
        const int groups = d / 64;
        auto* dst        = reinterpret_cast<std::int8_t*>(data_base) + slot_row * d;
        auto* sc_dst     = reinterpret_cast<__half*>(scale_base) + slot_row * groups;
        for (int g = 0; g < groups; ++g) {
            const float x0 = __bfloat162float(src_row[g * 64 + lane]);
            const float x1 = __bfloat162float(src_row[g * 64 + lane + 32]);
            float amax     = common::warp_max(fmaxf(fabsf(x0), fabsf(x1)));
            amax           = __shfl_sync(0xffffffffU, amax, 0);
            const auto sc  = common::int8_fp16_scale(amax);
            dst[g * 64 + lane]      = common::int8_quant_code(x0, sc.inverse_scale);
            dst[g * 64 + lane + 32] = common::int8_quant_code(x1, sc.inverse_scale);
            if (lane == 0 && scale_base) { sc_dst[g] = sc.scale; }
        }
        return;
    }
    if (pt.quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        const int groups = d / 128;
        auto* dst        = data_base + slot_row * d;
        auto* sc_dst     = scale_base + slot_row * groups;
        for (int g = 0; g < groups; ++g) {
            float v[4];
            float amax = 0.0F;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = __bfloat162float(src_row[g * 128 + r * 32 + lane]);
                amax = fmaxf(amax, fabsf(v[r]));
            }
            amax          = __shfl_sync(0xffffffffU, common::warp_max(amax), 0);
            const auto sc = common::fp8_ue8m0_scale(amax);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dst[g * 128 + r * 32 + lane] = common::fp8_quant_code(v[r], sc.inverse_scale);
            }
            if (lane == 0 && scale_base) { sc_dst[g] = sc.scale; }
        }
        return;
    }
    if (pt.quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
        const int groups = d / 16;
        auto* dst        = data_base + slot_row * (d / 2);
        auto* sc_dst     = scale_base + slot_row * groups;
        for (int g = lane; g < groups; g += 32) {
            const auto q = common::quantize_nvfp4_k16(src_row + g * 16, 1.0F);
            common::store_vec(dst + g * 8, make_uint2(q.codes_lo, q.codes_hi));
            if (scale_base) { sc_dst[g] = q.scale; }
        }
    }
}

struct PlaneInputDev {
    const __nv_bfloat16* src = nullptr;
    int d                    = 0;
    int heads                = 0;
    PlaneTargetDev target{};
};

struct MultiPlanePack {
    PlaneInputDev planes[kMaxPagedTrackPlanes]{};
    int count = 0;
};

__launch_bounds__(256) __global__ void kv_append_planes_ragged_kernel(
    MultiPlanePack pack, PagedTrackDev track, const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ positions,
    int num_seqs, int total_tokens, int max_heads) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t unit =
        static_cast<std::int64_t>(blockIdx.x) * 8 + warp;
    const std::int64_t total_units = static_cast<std::int64_t>(total_tokens) * max_heads;
    if (unit >= total_units) { return; }

    const int head = static_cast<int>(unit % max_heads);
    const int tok  = static_cast<int>(unit / max_heads);

    std::uint64_t page_off    = 0;
    std::uint32_t tok_in_page = 0;
    bool valid                = false;
    if (lane == 0) {
        const int seq = find_seq_for_token(cu_seqlens, num_seqs, tok);
        const int row = table_rows[seq];
        const int pos = positions[tok];
        valid         = resolve_paged_slot(track, row, pos, page_off, tok_in_page);
    }
    valid       = __shfl_sync(0xffffffffU, valid ? 1 : 0, 0) != 0;
    if (!valid) { return; }
    page_off    = __shfl_sync(0xffffffffU, page_off, 0);
    tok_in_page = __shfl_sync(0xffffffffU, tok_in_page, 0);
    std::uint8_t* page_ptr = track.arena_base + page_off;

    for (int p = 0; p < pack.count; ++p) {
        const auto& pl = pack.planes[p];
        if (head < pl.heads) {
            const auto* src_row =
                pl.src + (static_cast<std::int64_t>(tok) * pl.heads + head) * pl.d;
            write_single_plane_warp(src_row, page_ptr, pl.target, pl.d, head, tok_in_page,
                                    track.block_tokens, lane);
        }
    }
}

__launch_bounds__(256) __global__ void kv_append_prefix_paged_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, PlaneTargetDev kt,
    PlaneTargetDev vt, PagedTrackDev track, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ table_rows, int d,
    int hkv, int width, int max_count) {
    const int b    = static_cast<int>(blockIdx.y);
    const int cnt  = counts[b];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * 8 + warp;
    if (unit >= max_count * hkv) { return; }
    const int head = unit % hkv;
    const int i    = unit / hkv;
    if (i >= cnt) { return; }

    std::uint64_t page_off    = 0;
    std::uint32_t tok_in_page = 0;
    bool valid                = false;
    if (lane == 0) {
        const int pos = positions[static_cast<std::int64_t>(b) * width + i];
        valid         = resolve_paged_slot(track, table_rows[b], pos, page_off, tok_in_page);
    }
    valid       = __shfl_sync(0xffffffffU, valid ? 1 : 0, 0) != 0;
    if (!valid) { return; }
    page_off    = __shfl_sync(0xffffffffU, page_off, 0);
    tok_in_page = __shfl_sync(0xffffffffU, tok_in_page, 0);
    std::uint8_t* page_ptr = track.arena_base + page_off;

    const std::int64_t src_idx =
        ((static_cast<std::int64_t>(b) * width + i) * hkv + head) * d;
    write_single_plane_warp(k + src_idx, page_ptr, kt, d, head, tok_in_page, track.block_tokens,
                            lane);
    write_single_plane_warp(v + src_idx, page_ptr, vt, d, head, tok_in_page, track.block_tokens,
                            lane);
}

// Cyclic StateImage KV append kernels
__global__ void kv_append_cyclic_ragged_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ positions,
    std::uint8_t* __restrict__ arena_base, const std::int64_t* __restrict__ dst_offs,
    std::size_t k_field_off, std::size_t v_field_off, int d, int hkv, std::uint32_t capacity,
    std::uint32_t padded_capacity, int num_seqs, int total_tokens, bool store_v_as_f16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t unit = static_cast<std::int64_t>(blockIdx.x) * 8 + warp;
    const std::int64_t total_units = static_cast<std::int64_t>(total_tokens) * hkv;
    if (unit >= total_units) { return; }
    const int head = static_cast<int>(unit % hkv);
    const int tok  = static_cast<int>(unit / hkv);

    std::uint64_t rec_off = context::kInvalidByteOffset;
    std::uint32_t slot    = 0;
    bool valid = false;
    if (lane == 0) {
        const int seq = find_seq_for_token(cu_seqlens, num_seqs, tok);
        const int pos = positions[tok];
        rec_off       = static_cast<std::uint64_t>(dst_offs[seq]);
        if (pos >= 0 && rec_off != context::kInvalidByteOffset) {
            slot  = static_cast<std::uint32_t>(pos) % capacity;
            valid = true;
        }
    }
    valid   = __shfl_sync(0xffffffffU, valid ? 1 : 0, 0) != 0;
    if (!valid) { return; }
    rec_off = __shfl_sync(0xffffffffU, rec_off, 0);
    slot    = __shfl_sync(0xffffffffU, slot, 0);

    const std::size_t dst_row = static_cast<std::size_t>(head) * padded_capacity + slot;
    const auto* k_src         = k + (static_cast<std::int64_t>(tok) * hkv + head) * d;
    const auto* v_src         = v + (static_cast<std::int64_t>(tok) * hkv + head) * d;
    auto* k_dst = reinterpret_cast<__nv_bfloat16*>(arena_base + rec_off + k_field_off) + dst_row * d;
    if (store_v_as_f16) {
        auto* v_dst = reinterpret_cast<__half*>(arena_base + rec_off + v_field_off) + dst_row * d;
        for (int i = lane; i < d; i += 32) {
            k_dst[i] = k_src[i];
            v_dst[i] = __float2half_rn(__bfloat162float(v_src[i]));
        }
    } else {
        auto* v_dst =
            reinterpret_cast<__nv_bfloat16*>(arena_base + rec_off + v_field_off) + dst_row * d;
        for (int i = lane; i < d; i += 32) {
            k_dst[i] = k_src[i];
            v_dst[i] = v_src[i];
        }
    }
}

__global__ void kv_append_cyclic_prefix_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ counts,
    std::uint8_t* __restrict__ arena_base, const std::int64_t* __restrict__ dst_offs,
    std::size_t k_field_off, std::size_t v_field_off, int d, int hkv, int width, int max_count,
    std::uint32_t capacity, std::uint32_t padded_capacity, bool store_v_as_f16) {
    const int b    = static_cast<int>(blockIdx.y);
    const int cnt  = counts[b];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * 8 + warp;
    if (unit >= max_count * hkv) { return; }
    const int head = unit % hkv;
    const int i    = unit / hkv;
    if (i >= cnt) { return; }

    const std::uint64_t rec_off = static_cast<std::uint64_t>(dst_offs[b]);
    const int pos               = positions[static_cast<std::int64_t>(b) * width + i];
    if (pos < 0 || rec_off == context::kInvalidByteOffset) { return; }
    const std::uint32_t slot  = static_cast<std::uint32_t>(pos) % capacity;
    const std::size_t dst_row = static_cast<std::size_t>(head) * padded_capacity + slot;
    const std::int64_t src_idx = ((static_cast<std::int64_t>(b) * width + i) * hkv + head) * d;

    auto* k_dst = reinterpret_cast<__nv_bfloat16*>(arena_base + rec_off + k_field_off) + dst_row * d;
    if (store_v_as_f16) {
        auto* v_dst = reinterpret_cast<__half*>(arena_base + rec_off + v_field_off) + dst_row * d;
        for (int j = lane; j < d; j += 32) {
            k_dst[j] = k[src_idx + j];
            v_dst[j] = __float2half_rn(__bfloat162float(v[src_idx + j]));
        }
    } else {
        auto* v_dst =
            reinterpret_cast<__nv_bfloat16*>(arena_base + rec_off + v_field_off) + dst_row * d;
        for (int j = lane; j < d; j += 32) {
            k_dst[j] = k[src_idx + j];
            v_dst[j] = v[src_idx + j];
        }
    }
}

// -----------------------------------------------------------------------------
// Dynamic multi-layer context_kv_materialize (fused proj + per-head RMSNorm + RoPE + cyclic write)
// Supports BF16, Q8_G32_FP16, FP8_E4M3FN_ROW_BF16 weights with zero hardcoded layer count!
// -----------------------------------------------------------------------------
__device__ __forceinline__ std::uint32_t kv_decode_e4m3x2_to_bf16x2(std::uint16_t packed2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    std::uint32_t h2_bits = 0U;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed2));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f2  = __half22float2(h2);
    return common::pack_bf16x2(f2.x, f2.y);
#else
    const float f0 = common::decode_e4m3(static_cast<std::uint8_t>(packed2 & 0xFFU));
    const float f1 = common::decode_e4m3(static_cast<std::uint8_t>(packed2 >> 8));
    return common::pack_bf16x2(f0, f1);
#endif
}

template <QType QT>
__device__ __forceinline__ float dot_weight_row(const __nv_bfloat16* __restrict__ x_col,
                                                const void* __restrict__ qdata,
                                                const void* __restrict__ scales, int row, int h,
                                                int padded_h, int lane) {
    float acc = 0.0F;
    if constexpr (QT == QType::BF16) {
        const auto* w_row = static_cast<const __nv_bfloat16*>(qdata) + static_cast<std::int64_t>(row) * h;
        if ((h & 7) == 0) {
            const int vecs = h >> 3;
            const auto* xv = reinterpret_cast<const uint4*>(x_col);
            const auto* wv = reinterpret_cast<const uint4*>(w_row);
            for (int v = lane; v < vecs; v += 32) {
                const uint4 a = xv[v];
                const uint4 b = wv[v];
                const unsigned* ap = reinterpret_cast<const unsigned*>(&a);
                const unsigned* bp = reinterpret_cast<const unsigned*>(&b);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 fa = common::bf16x2_bits_to_float2(ap[i]);
                    const float2 fb = common::bf16x2_bits_to_float2(bp[i]);
                    acc = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
                }
            }
        } else {
            for (int k = lane; k < h; k += 32) {
                acc = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x_col[k]), acc);
            }
        }
    } else if constexpr (QT == QType::Q8_G32_FP16) {
        const auto* q_row = static_cast<const std::int8_t*>(qdata) + static_cast<std::int64_t>(row) * padded_h;
        const auto* s_row = static_cast<const __half*>(scales) + static_cast<std::int64_t>(row) * (padded_h >> 5);
        if ((h & 7) == 0 && (padded_h & 7) == 0) {
            const int vecs = h >> 3;
            const auto* xv = reinterpret_cast<const uint4*>(x_col);
            const auto* qv = reinterpret_cast<const std::uint64_t*>(q_row);
            for (int v = lane; v < vecs; v += 32) {
                const float sc         = __half2float(s_row[v >> 2]);
                const uint4 a          = xv[v];
                const std::uint64_t q8 = qv[v];
                const unsigned* ap     = reinterpret_cast<const unsigned*>(&a);
                float g_acc            = 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 fa = common::bf16x2_bits_to_float2(ap[i]);
                    const std::int8_t q0 = static_cast<std::int8_t>((q8 >> (i * 16)) & 0xFFU);
                    const std::int8_t q1 = static_cast<std::int8_t>((q8 >> (i * 16 + 8)) & 0xFFU);
                    g_acc = fmaf(static_cast<float>(q0), fa.x, fmaf(static_cast<float>(q1), fa.y, g_acc));
                }
                acc = fmaf(g_acc, sc, acc);
            }
        } else {
            for (int k = lane; k < h; k += 32) {
                const float sc = __half2float(s_row[k >> 5]);
                acc = fmaf(static_cast<float>(q_row[k]) * sc, __bfloat162float(x_col[k]), acc);
            }
        }
    } else if constexpr (QT == QType::FP8_E4M3FN_ROW_BF16) {
        const auto* c_row = static_cast<const std::uint8_t*>(qdata) + static_cast<std::int64_t>(row) * h;
        const float sc    = __bfloat162float(static_cast<const __nv_bfloat16*>(scales)[row]);
        if ((h & 7) == 0) {
            const int vecs = h >> 3;
            const auto* xv = reinterpret_cast<const uint4*>(x_col);
            const auto* cv = reinterpret_cast<const std::uint64_t*>(c_row);
            for (int v = lane; v < vecs; v += 32) {
                const uint4 a          = xv[v];
                const std::uint64_t q8 = cv[v];
                const unsigned* ap     = reinterpret_cast<const unsigned*>(&a);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 fa = common::bf16x2_bits_to_float2(ap[i]);
                    const std::uint32_t b2 =
                        kv_decode_e4m3x2_to_bf16x2(static_cast<std::uint16_t>((q8 >> (i * 16)) & 0xFFFFU));
                    const float2 fw = common::bf16x2_bits_to_float2(b2);
                    acc = fmaf(fa.x, fw.x, fmaf(fa.y, fw.y, acc));
                }
            }
            acc *= sc;
        } else {
            for (int k = lane; k < h; k += 32) {
                acc = fmaf(common::decode_e4m3(c_row[k]) * sc, __bfloat162float(x_col[k]), acc);
            }
        }
    }
    return common::warp_reduce_sum(acc);
}

// 1 CTA (256 threads = 8 warps) computes 1 (token, head) of K + V for one layer,
// applies exact FP32 per-head RMSNorm + RoPE to K, and writes cyclic K/V directly to StateImage.
template <QType QT, bool Fp32NormW>
__launch_bounds__(256) __global__ void context_kv_materialize_layer_kernel(
    const __nv_bfloat16* __restrict__ ctx, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ counts,
    int num_seqs, int width, int max_count, int total_tokens, bool is_ragged, const void* __restrict__ wk_qdata,
    const void* __restrict__ wk_scales, int wk_padded_h, const void* __restrict__ wv_qdata,
    const void* __restrict__ wv_scales, int wv_padded_h, const void* __restrict__ knorm_w,
    std::uint8_t* __restrict__ arena_base, const std::int64_t* __restrict__ dst_offs,
    std::size_t k_field_off, std::size_t v_field_off, int h_dim, int head_dim, int hkv,
    int rotary_dim, float eps, float log_theta, float attn_scale, const float* __restrict__ inv_freq,
    bool interleaved, bool unit_offset, bool store_v_as_f16, std::uint32_t capacity,
    std::uint32_t padded_capacity) {
    extern __shared__ float smem[]; // [head_dim] FP32 K buffer
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int head = static_cast<int>(blockIdx.y);

    int tok = 0, seq = 0, pos = 0;
    if (is_ragged) {
        tok = static_cast<int>(blockIdx.x);
        if (tok >= total_tokens) { return; }
        seq = find_seq_for_token(cu_seqlens, num_seqs, tok);
        pos = positions[tok];
    } else {
        const int b = static_cast<int>(blockIdx.x) / max_count;
        const int i = static_cast<int>(blockIdx.x) - b * max_count;
        if (b >= num_seqs || i >= counts[b]) { return; }
        seq = b;
        tok = b * width + i;
        pos = positions[tok];
    }

    const std::uint64_t rec_off = static_cast<std::uint64_t>(dst_offs[seq]);
    if (pos < 0 || rec_off == context::kInvalidByteOffset) { return; }

    const auto* x_col         = ctx + static_cast<std::int64_t>(tok) * h_dim;
    const int head_row_base   = head * head_dim;
    const std::uint32_t slot  = static_cast<std::uint32_t>(pos) % capacity;
    const std::size_t dst_row = static_cast<std::size_t>(head) * padded_capacity + slot;

    // 1. Project K -> smem[0..head_dim) and V -> cyclic V directly (8 warps cooperatively over head_dim)
    for (int d = warp; d < head_dim; d += 8) {
        const float k_val =
            dot_weight_row<QT>(x_col, wk_qdata, wk_scales, head_row_base + d, h_dim, wk_padded_h, lane);
        const float v_val =
            dot_weight_row<QT>(x_col, wv_qdata, wv_scales, head_row_base + d, h_dim, wv_padded_h, lane);
        if (lane == 0) {
            smem[d] = k_val;
            const __nv_bfloat16 v_bf16 = __float2bfloat16_rn(v_val);
            if (store_v_as_f16) {
                reinterpret_cast<__half*>(arena_base + rec_off + v_field_off)[dst_row * head_dim + d] =
                    __float2half_rn(__bfloat162float(v_bf16));
            } else {
                reinterpret_cast<__nv_bfloat16*>(
                    arena_base + rec_off + v_field_off)[dst_row * head_dim + d] = v_bf16;
            }
        }
    }
    __syncthreads();

    // 2. Per-head FP32 RMSNorm + RoPE on K in smem -> write cyclic BF16 K
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    float sum_sq = 0.0F;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
        const float v = smem[d];
        sum_sq        = fmaf(v, v, sum_sq);
    }
    const float total_sq = common::block_reduce_sum<256>(sum_sq, warp_sums);
    if (threadIdx.x == 0) { inv_s = rsqrtf(total_sq / static_cast<float>(head_dim) + eps); }
    __syncthreads();
    const float inv = inv_s;

    auto load_nw = [&](int idx) {
        const float w = Fp32NormW ? static_cast<const float*>(knorm_w)[idx]
                                  : __bfloat162float(static_cast<const __nv_bfloat16*>(knorm_w)[idx]);
        return unit_offset ? (1.0F + w) : w;
    };

    auto* k_dst          = reinterpret_cast<__nv_bfloat16*>(arena_base + rec_off + k_field_off) +
                           dst_row * head_dim;
    const int half_r      = rotary_dim / 2;
    const int pairs_total = head_dim / 2;
    for (int pair = static_cast<int>(threadIdx.x); pair < pairs_total; pair += 256) {
        const bool in_rot = pair < half_r;
        const int i0      = (in_rot && interleaved) ? (2 * pair)
                            : (in_rot ? pair : (rotary_dim + 2 * (pair - half_r)));
        const int i1      = (in_rot && interleaved) ? (2 * pair + 1)
                            : (in_rot ? (pair + half_r) : (i0 + 1));
        const float n0    = smem[i0] * inv * load_nw(i0);
        const float n1    = smem[i1] * inv * load_nw(i1);
        if (in_rot) {
            const float freq  = inv_freq ? inv_freq[pair]
                                         : expf(-log_theta * (2.0F * static_cast<float>(pair) /
                                                              static_cast<float>(rotary_dim)));
            const float angle = static_cast<float>(pos) * freq;
            float sn = 0.0F, cs = 1.0F;
            sincosf(angle, &sn, &cs);
            cs *= attn_scale;
            sn *= attn_scale;
            k_dst[i0] = __float2bfloat16_rn(n0 * cs - n1 * sn);
            k_dst[i1] = __float2bfloat16_rn(n1 * cs + n0 * sn);
        } else {
            k_dst[i0] = __float2bfloat16_rn(n0);
            k_dst[i1] = __float2bfloat16_rn(n1);
        }
    }
}


// ============================================================================
// Self-contained SM80+ K/V-Split Pipelined BF16 MMA Prefill/Batched kernel
//   - grid = (div_up(total_tasks, BT), hkv, 2): z=0 computes K (+Norm+RoPE), z=1 computes V!
//     Doubles SM utilization, halves register pressure (<= 64 regs -> 3-4 CTAs/SM),
//     and eliminates inner K/V sync serialization.
//   - FullHead128=true (head_dim <= 128): 2-stage double-buffered sm_x[2][BT][64] +
//     sm_w[2][128][64] (<= 40 KB SMEM), 1 __syncthreads() per K=64 step (8x fewer barriers!),
//     cp.async<16> overlap for BF16 and software-pipelined register prefetch + hardware
//     cvt.rn.f16x2.e4m3x2 for FP8_ROW & Q8_G32.
//   - FullHead128=false (128 < head_dim <= 256): 2-stage sm_x[2][BT][64] + sm_w[64][64]
//     with K/V split (<= 32 KB SMEM).
// ============================================================================
__device__ __forceinline__ int kv_swz64(int row, int col) { return col ^ ((row & 7) << 3); }

__device__ __forceinline__ void kv_cp_async_16_zfill(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    const unsigned addr = common::smem_addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void kv_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void kv_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void kv_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2,
                                               unsigned& r3, unsigned smem_ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_ptr));
}

__device__ __forceinline__ void kv_ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned smem_ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_ptr));
}

__device__ __forceinline__ void kv_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
                                                     unsigned a0, unsigned a1, unsigned a2,
                                                     unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 kv_decode_q8_to_bf16x8(std::uint64_t q8, float sc) {
    const std::uint32_t lo = static_cast<std::uint32_t>(q8);
    const std::uint32_t hi = static_cast<std::uint32_t>(q8 >> 32);
    auto p2 = [&](std::uint32_t word, int shift) -> std::uint32_t {
        const float f0 = static_cast<float>(static_cast<std::int8_t>((word >> shift) & 0xFFU)) * sc;
        const float f1 =
            static_cast<float>(static_cast<std::int8_t>((word >> (shift + 8)) & 0xFFU)) * sc;
        return common::pack_bf16x2(f0, f1);
    };
    return make_uint4(p2(lo, 0), p2(lo, 16), p2(hi, 0), p2(hi, 16));
}

__device__ __forceinline__ uint4 kv_decode_fp8_to_bf16x8(std::uint64_t q8) {
    return make_uint4(
        kv_decode_e4m3x2_to_bf16x2(static_cast<std::uint16_t>(q8 & 0xFFFFU)),
        kv_decode_e4m3x2_to_bf16x2(static_cast<std::uint16_t>((q8 >> 16) & 0xFFFFU)),
        kv_decode_e4m3x2_to_bf16x2(static_cast<std::uint16_t>((q8 >> 32) & 0xFFFFU)),
        kv_decode_e4m3x2_to_bf16x2(static_cast<std::uint16_t>((q8 >> 48) & 0xFFFFU)));
}

template <QType QT, bool Fp32NormW, int BT, bool FullHead128>
__launch_bounds__((BT == 16 ? 128 : 256), 2) __global__ void context_kv_materialize_mma_kernel(
    const __nv_bfloat16* __restrict__ ctx, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ counts,
    int num_seqs, int width, int max_count, int total_tokens, bool is_ragged,
    const void* __restrict__ wk_qdata, const void* __restrict__ wk_scales, int wk_padded_h,
    const void* __restrict__ wv_qdata, const void* __restrict__ wv_scales, int wv_padded_h,
    const void* __restrict__ knorm_w, std::uint8_t* __restrict__ arena_base,
    const std::int64_t* __restrict__ dst_offs, std::size_t k_field_off, std::size_t v_field_off,
    int h_dim, int head_dim, int hkv, int rotary_dim, float eps, float log_theta, float attn_scale,
    const float* __restrict__ inv_freq, bool interleaved, bool unit_offset, bool store_v_as_f16,
    std::uint32_t capacity, std::uint32_t padded_capacity) {
    constexpr int kWarps         = (BT == 16) ? 4 : 8;
    constexpr int kThreads       = kWarps * 32;
    constexpr int kWarpM         = BT / 16;
    constexpr int kWarpN         = kWarps / kWarpM; // 4 for BT=16/32
    constexpr int kMaxWarpNTiles = FullHead128 ? 4 : 8; // 128/8/4=4 or 256/8/4=8
    constexpr int kBN            = FullHead128 ? 128 : 64;
    constexpr int kWVecs         = kBN * 8; // 1024 or 512
    constexpr int kWPerThr       = kWVecs / kThreads; // 4 or 8 (FullHead128), 2 or 4 (BN=64)

    extern __shared__ std::uint8_t smem_raw[];
    __nv_bfloat16* sm_x0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sm_x1 = sm_x0 + BT * 64;
    __nv_bfloat16* sm_w0 = sm_x1 + BT * 64;
    __nv_bfloat16* sm_w1 = FullHead128 ? (sm_w0 + kBN * 64) : sm_w0;

    __shared__ int sm_tok[BT];
    __shared__ int sm_pos[BT];
    __shared__ std::uint64_t sm_rec_off[BT];
    __shared__ int sm_any_valid;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp / kWarpN;
    const int warp_n = warp - warp_m * kWarpN;
    const int head   = static_cast<int>(blockIdx.y);
    const bool is_v  = (blockIdx.z != 0U);
    if (head >= hkv) { return; }

    if (tid == 0) { sm_any_valid = 0; }
    __syncthreads();

    const int task_base = static_cast<int>(blockIdx.x) * BT;
    if (tid < BT) {
        const int task = task_base + tid;
        int tok = -1, pos = -1;
        std::uint64_t rec_off = context::kInvalidByteOffset;
        if (is_ragged) {
            if (task < total_tokens) {
                const int seq = find_seq_for_token(cu_seqlens, num_seqs, task);
                tok           = task;
                pos           = positions[tok];
                rec_off       = static_cast<std::uint64_t>(dst_offs[seq]);
            }
        } else {
            const int b = task / max_count;
            const int i = task - b * max_count;
            if (b < num_seqs && i < counts[b]) {
                tok     = b * width + i;
                pos     = positions[tok];
                rec_off = static_cast<std::uint64_t>(dst_offs[b]);
            }
        }
        if (tok >= 0 && pos >= 0 && rec_off != context::kInvalidByteOffset) {
            sm_tok[tid]     = tok;
            sm_pos[tid]     = pos;
            sm_rec_off[tid] = rec_off;
            atomicOr(&sm_any_valid, 1);
        } else {
            sm_tok[tid]     = -1;
            sm_pos[tid]     = -1;
            sm_rec_off[tid] = context::kInvalidByteOffset;
        }
    }
    __syncthreads();
    if (sm_any_valid == 0) { return; }

    const void* w_qdata  = is_v ? wv_qdata : wk_qdata;
    const void* w_scales = is_v ? wv_scales : wk_scales;
    const int w_ph       = is_v ? wv_padded_h : wk_padded_h;

    const int head_row_base = head * head_dim;
    const int n_tiles_total = head_dim >> 3;
    const int m_base        = warp_m * 16;

    const int a_mat    = lane >> 3;
    const int a_rowoff = m_base + (lane & 7) + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_lane_r = lane & 7;
    const int b_coloff = ((lane >> 3) & 1) << 3;

    float acc[kMaxWarpNTiles][4]{};
    const int num_kt = h_dim >> 6;

    auto issue_x_stage = [&](__nv_bfloat16* sm_x, int k_base) {
#pragma unroll
        for (int vec = tid; vec < BT * 8; vec += kThreads) {
            const int r   = vec >> 3;
            const int col = (vec & 7) << 3;
            const int tok = sm_tok[r];
            const void* src =
                (tok >= 0) ? static_cast<const void*>(ctx + static_cast<std::int64_t>(tok) * h_dim +
                                                      k_base + col)
                           : static_cast<const void*>(ctx);
            kv_cp_async_16_zfill(&sm_x[r * 64 + kv_swz64(r, col)], src, (tok >= 0) ? 16 : 0);
        }
    };

    if constexpr (FullHead128) {
        // Precompute per-thread W row/col coordinates for kBN=128
        int w_nr[kWPerThr];
        int w_col[kWPerThr];
        int w_sm_off[kWPerThr];
#pragma unroll
        for (int j = 0; j < kWPerThr; ++j) {
            const int vec = tid + j * kThreads;
            w_nr[j]       = vec >> 3;
            w_col[j]      = (vec & 7) << 3;
            w_sm_off[j]   = w_nr[j] * 64 + kv_swz64(w_nr[j], w_col[j]);
        }

        if constexpr (QT == QType::BF16) {
            auto issue_w_bf16 = [&](__nv_bfloat16* sm_w, int k_base) {
#pragma unroll
                for (int j = 0; j < kWPerThr; ++j) {
                    const int nr   = w_nr[j];
                    const bool ok  = nr < head_dim;
                    const int row  = ok ? (head_row_base + nr) : head_row_base;
                    const auto* sp = static_cast<const __nv_bfloat16*>(w_qdata) +
                                     static_cast<std::int64_t>(row) * h_dim + k_base + w_col[j];
                    kv_cp_async_16_zfill(&sm_w[w_sm_off[j]], sp, ok ? 16 : 0);
                }
            };

            // Prologue: stage 0
            issue_x_stage(sm_x0, 0);
            issue_w_bf16(sm_w0, 0);
            kv_cp_commit();

            for (int kt = 0; kt < num_kt; ++kt) {
                const int cur = kt & 1;
                __nv_bfloat16* sx_cur = cur ? sm_x1 : sm_x0;
                __nv_bfloat16* sw_cur = cur ? sm_w1 : sm_w0;
                __nv_bfloat16* sx_nxt = cur ? sm_x0 : sm_x1;
                __nv_bfloat16* sw_nxt = cur ? sm_w0 : sm_w1;

                if (kt + 1 < num_kt) {
                    const int k_nxt = (kt + 1) << 6;
                    issue_x_stage(sx_nxt, k_nxt);
                    issue_w_bf16(sw_nxt, k_nxt);
                }
                kv_cp_commit();
                kv_cp_wait<1>();
                __syncthreads();

#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int k_sub = ki * 16;
                    unsigned a0, a1, a2, a3;
                    kv_ldmatrix_x4(
                        a0, a1, a2, a3,
                        common::smem_addr(&sx_cur[a_rowoff * 64 + kv_swz64(a_rowoff, k_sub + a_coloff)]));
#pragma unroll
                    for (int i = 0; i < kMaxWarpNTiles; ++i) {
                        const int nt = warp_n + i * kWarpN;
                        if (nt < n_tiles_total) {
                            const int b_row = (nt << 3) + b_lane_r;
                            unsigned b0, b1;
                            kv_ldmatrix_x2(
                                b0, b1,
                                common::smem_addr(
                                    &sw_cur[b_row * 64 + kv_swz64(b_row, k_sub + b_coloff)]));
                            kv_mma_m16n8k16_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1,
                                                 a2, a3, b0, b1);
                        }
                    }
                }
            }
            kv_cp_wait<0>();
        } else {
            // Q8_G32_FP16 & FP8_ROW: cp.async for X + software-pipelined register prefetch for W!
            std::uint64_t q_buf[kWPerThr];
            float sc_buf[kWPerThr];

            auto prefetch_w = [&](int k_base) {
#pragma unroll
                for (int j = 0; j < kWPerThr; ++j) {
                    const int nr = w_nr[j];
                    if (nr < head_dim) {
                        const int row = head_row_base + nr;
                        const int col = k_base + w_col[j];
                        if constexpr (QT == QType::Q8_G32_FP16) {
                            const auto* qp = static_cast<const std::int8_t*>(w_qdata) +
                                             static_cast<std::int64_t>(row) * w_ph + col;
                            q_buf[j] = *reinterpret_cast<const std::uint64_t*>(qp);
                            sc_buf[j] = __half2float(
                                static_cast<const __half*>(w_scales)[static_cast<std::int64_t>(row) *
                                                                         (w_ph >> 5) +
                                                                     (col >> 5)]);
                        } else {
                            const auto* cp = static_cast<const std::uint8_t*>(w_qdata) +
                                             static_cast<std::int64_t>(row) * h_dim + col;
                            q_buf[j]  = *reinterpret_cast<const std::uint64_t*>(cp);
                            sc_buf[j] = 1.0F;
                        }
                    } else {
                        q_buf[j]  = 0ULL;
                        sc_buf[j] = 0.0F;
                    }
                }
            };

            auto decode_store_w = [&](__nv_bfloat16* sm_w) {
#pragma unroll
                for (int j = 0; j < kWPerThr; ++j) {
                    uint4 wv = make_uint4(0U, 0U, 0U, 0U);
                    if (w_nr[j] < head_dim) {
                        if constexpr (QT == QType::Q8_G32_FP16) {
                            wv = kv_decode_q8_to_bf16x8(q_buf[j], sc_buf[j]);
                        } else {
                            wv = kv_decode_fp8_to_bf16x8(q_buf[j]);
                        }
                    }
                    *reinterpret_cast<uint4*>(&sm_w[w_sm_off[j]]) = wv;
                }
            };

            // Prologue: stage 0
            issue_x_stage(sm_x0, 0);
            kv_cp_commit();
            prefetch_w(0);
            decode_store_w(sm_w0);
            kv_cp_wait<0>();
            __syncthreads();

            for (int kt = 0; kt < num_kt; ++kt) {
                const int cur = kt & 1;
                __nv_bfloat16* sx_cur = cur ? sm_x1 : sm_x0;
                __nv_bfloat16* sw_cur = cur ? sm_w1 : sm_w0;
                __nv_bfloat16* sx_nxt = cur ? sm_x0 : sm_x1;
                __nv_bfloat16* sw_nxt = cur ? sm_w0 : sm_w1;

                // Issue NEXT stage's X cp.async and W global loads BEFORE running current MMA!
                if (kt + 1 < num_kt) {
                    const int k_nxt = (kt + 1) << 6;
                    issue_x_stage(sx_nxt, k_nxt);
                    kv_cp_commit();
                    prefetch_w(k_nxt);
                }

#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int k_sub = ki * 16;
                    unsigned a0, a1, a2, a3;
                    kv_ldmatrix_x4(
                        a0, a1, a2, a3,
                        common::smem_addr(&sx_cur[a_rowoff * 64 + kv_swz64(a_rowoff, k_sub + a_coloff)]));
#pragma unroll
                    for (int i = 0; i < kMaxWarpNTiles; ++i) {
                        const int nt = warp_n + i * kWarpN;
                        if (nt < n_tiles_total) {
                            const int b_row = (nt << 3) + b_lane_r;
                            unsigned b0, b1;
                            kv_ldmatrix_x2(
                                b0, b1,
                                common::smem_addr(
                                    &sw_cur[b_row * 64 + kv_swz64(b_row, k_sub + b_coloff)]));
                            kv_mma_m16n8k16_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1,
                                                 a2, a3, b0, b1);
                        }
                    }
                }

                if (kt + 1 < num_kt) {
                    decode_store_w(sw_nxt);
                    kv_cp_wait<0>();
                    __syncthreads();
                }
            }
        }
    } else {
        // 128 < head_dim <= 256: 2-stage cp.async X + BN=64 W chunks (K/V split!)
        issue_x_stage(sm_x0, 0);
        kv_cp_commit();

        for (int kt = 0; kt < num_kt; ++kt) {
            const int k_base      = kt << 6;
            const int cur         = kt & 1;
            __nv_bfloat16* sx_cur = cur ? sm_x1 : sm_x0;
            __nv_bfloat16* sx_nxt = cur ? sm_x0 : sm_x1;
            if (kt + 1 < num_kt) { issue_x_stage(sx_nxt, (kt + 1) << 6); }
            kv_cp_commit();
            kv_cp_wait<1>();

            for (int n_chunk = 0; n_chunk < head_dim; n_chunk += 64) {
                const int chunk_rows     = min(64, head_dim - n_chunk);
                const int chunk_nt_start = n_chunk >> 3;
                const int chunk_nt_end   = (n_chunk + chunk_rows) >> 3;

                for (int vec = tid; vec < 512; vec += kThreads) {
                    const int nr  = vec >> 3;
                    const int col = (vec & 7) << 3;
                    uint4 wv      = make_uint4(0U, 0U, 0U, 0U);
                    if (nr < chunk_rows) {
                        const int row = head_row_base + n_chunk + nr;
                        const int kc  = k_base + col;
                        if constexpr (QT == QType::BF16) {
                            wv = *reinterpret_cast<const uint4*>(
                                static_cast<const __nv_bfloat16*>(w_qdata) +
                                static_cast<std::int64_t>(row) * h_dim + kc);
                        } else if constexpr (QT == QType::Q8_G32_FP16) {
                            const float sc = __half2float(
                                static_cast<const __half*>(w_scales)[static_cast<std::int64_t>(row) *
                                                                         (w_ph >> 5) +
                                                                     (kc >> 5)]);
                            const std::uint64_t q8 = *reinterpret_cast<const std::uint64_t*>(
                                static_cast<const std::int8_t*>(w_qdata) +
                                static_cast<std::int64_t>(row) * w_ph + kc);
                            wv = kv_decode_q8_to_bf16x8(q8, sc);
                        } else {
                            const std::uint64_t q8 = *reinterpret_cast<const std::uint64_t*>(
                                static_cast<const std::uint8_t*>(w_qdata) +
                                static_cast<std::int64_t>(row) * h_dim + kc);
                            wv = kv_decode_fp8_to_bf16x8(q8);
                        }
                    }
                    *reinterpret_cast<uint4*>(&sm_w0[nr * 64 + kv_swz64(nr, col)]) = wv;
                }
                __syncthreads();

#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int k_sub = ki * 16;
                    unsigned a0, a1, a2, a3;
                    kv_ldmatrix_x4(
                        a0, a1, a2, a3,
                        common::smem_addr(&sx_cur[a_rowoff * 64 + kv_swz64(a_rowoff, k_sub + a_coloff)]));
#pragma unroll
                    for (int i = 0; i < kMaxWarpNTiles; ++i) {
                        const int nt = warp_n + i * kWarpN;
                        if (nt >= chunk_nt_start && nt < chunk_nt_end) {
                            const int b_row = ((nt - chunk_nt_start) << 3) + b_lane_r;
                            unsigned b0, b1;
                            kv_ldmatrix_x2(
                                b0, b1,
                                common::smem_addr(
                                    &sm_w0[b_row * 64 + kv_swz64(b_row, k_sub + b_coloff)]));
                            kv_mma_m16n8k16_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1,
                                                 a2, a3, b0, b1);
                        }
                    }
                }
                __syncthreads();
            }
        }
        kv_cp_wait<0>();
    }

    // Epilogue: apply per-row FP8 scale (if FP8_ROW)
    const int row0      = m_base + (lane >> 2);
    const int row1      = row0 + 8;
    const int col_in_nt = (lane & 3) << 1;
    const bool valid_r0 = (sm_tok[row0] >= 0);
    const bool valid_r1 = (sm_tok[row1] >= 0);

    if constexpr (QT == QType::FP8_E4M3FN_ROW_BF16) {
        const auto* rsc = static_cast<const __nv_bfloat16*>(w_scales);
#pragma unroll
        for (int i = 0; i < kMaxWarpNTiles; ++i) {
            const int nt = warp_n + i * kWarpN;
            if (nt < n_tiles_total) {
                const int col0 = (nt << 3) + col_in_nt;
                const float s0 = __bfloat162float(rsc[head_row_base + col0]);
                const float s1 = __bfloat162float(rsc[head_row_base + col0 + 1]);
                acc[i][0] *= s0;
                acc[i][1] *= s1;
                acc[i][2] *= s0;
                acc[i][3] *= s1;
            }
        }
    }

    if (is_v) {
        const std::size_t v_row0_off =
            valid_r0 ? (static_cast<std::size_t>(head) * padded_capacity +
                        (static_cast<std::uint32_t>(sm_pos[row0]) % capacity)) *
                           static_cast<std::size_t>(head_dim)
                     : 0ULL;
        const std::size_t v_row1_off =
            valid_r1 ? (static_cast<std::size_t>(head) * padded_capacity +
                        (static_cast<std::uint32_t>(sm_pos[row1]) % capacity)) *
                           static_cast<std::size_t>(head_dim)
                     : 0ULL;
        auto write_v_pair = [&](std::uint64_t rec_off, std::size_t row_off, int col0, float v0,
                                float v1) {
            const __nv_bfloat16 b0 = __float2bfloat16_rn(v0);
            const __nv_bfloat16 b1 = __float2bfloat16_rn(v1);
            if (store_v_as_f16) {
                auto* dst =
                    reinterpret_cast<__half*>(arena_base + rec_off + v_field_off) + row_off + col0;
                dst[0] = __float2half_rn(__bfloat162float(b0));
                dst[1] = __float2half_rn(__bfloat162float(b1));
            } else {
                auto* dst = reinterpret_cast<__nv_bfloat16*>(arena_base + rec_off + v_field_off) +
                            row_off + col0;
                dst[0] = b0;
                dst[1] = b1;
            }
        };
#pragma unroll
        for (int i = 0; i < kMaxWarpNTiles; ++i) {
            const int nt = warp_n + i * kWarpN;
            if (nt < n_tiles_total) {
                const int col0 = (nt << 3) + col_in_nt;
                if (valid_r0) {
                    write_v_pair(sm_rec_off[row0], v_row0_off, col0, acc[i][0], acc[i][1]);
                }
                if (valid_r1) {
                    write_v_pair(sm_rec_off[row1], v_row1_off, col0, acc[i][2], acc[i][3]);
                }
            }
        }
        return;
    }

    // K path: write FP32 K into sm_k (reusing smem_raw) -> warp RMSNorm + RoPE -> cyclic BF16 K
    __syncthreads();
    float* sm_k = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int i = 0; i < kMaxWarpNTiles; ++i) {
        const int nt = warp_n + i * kWarpN;
        if (nt < n_tiles_total) {
            const int col0 = (nt << 3) + col_in_nt;
            if (valid_r0) {
                sm_k[row0 * head_dim + col0]     = acc[i][0];
                sm_k[row0 * head_dim + col0 + 1] = acc[i][1];
            }
            if (valid_r1) {
                sm_k[row1 * head_dim + col0]     = acc[i][2];
                sm_k[row1 * head_dim + col0 + 1] = acc[i][3];
            }
        }
    }
    __syncthreads();

    auto load_nw = [&](int idx) {
        const float w = Fp32NormW ? static_cast<const float*>(knorm_w)[idx]
                                  : __bfloat162float(static_cast<const __nv_bfloat16*>(knorm_w)[idx]);
        return unit_offset ? (1.0F + w) : w;
    };
    const int half_r      = rotary_dim >> 1;
    const int pairs_total = head_dim >> 1;

    for (int r = warp; r < BT; r += kWarps) {
        if (sm_tok[r] < 0) { continue; }
        const float* k_row = sm_k + r * head_dim;
        float sum_sq       = 0.0F;
        for (int d = lane; d < head_dim; d += 32) {
            const float v = k_row[d];
            sum_sq        = fmaf(v, v, sum_sq);
        }
        const float total_sq = common::warp_sum(sum_sq);
        const float inv      = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
        const int pos        = sm_pos[r];
        const std::uint32_t slot = static_cast<std::uint32_t>(pos) % capacity;
        const std::size_t dst_row = static_cast<std::size_t>(head) * padded_capacity + slot;
        auto* k_dst = reinterpret_cast<__nv_bfloat16*>(arena_base + sm_rec_off[r] + k_field_off) +
                      dst_row * head_dim;

        for (int pair = lane; pair < pairs_total; pair += 32) {
            const bool in_rot = pair < half_r;
            const int i0      = (in_rot && interleaved) ? (2 * pair)
                                : (in_rot ? pair : (rotary_dim + 2 * (pair - half_r)));
            const int i1      = (in_rot && interleaved) ? (2 * pair + 1)
                                : (in_rot ? (pair + half_r) : (i0 + 1));
            const float n0    = k_row[i0] * inv * load_nw(i0);
            const float n1    = k_row[i1] * inv * load_nw(i1);
            if (in_rot) {
                const float freq =
                    inv_freq ? inv_freq[pair]
                             : expf(-log_theta * (2.0F * static_cast<float>(pair) /
                                                  static_cast<float>(rotary_dim)));
                const float angle = static_cast<float>(pos) * freq;
                float sn = 0.0F, cs = 1.0F;
                sincosf(angle, &sn, &cs);
                cs *= attn_scale;
                sn *= attn_scale;
                k_dst[i0] = __float2bfloat16_rn(n0 * cs - n1 * sn);
                k_dst[i1] = __float2bfloat16_rn(n1 * cs + n0 * sn);
            } else {
                k_dst[i0] = __float2bfloat16_rn(n0);
                k_dst[i1] = __float2bfloat16_rn(n1);
            }
        }
    }
}

PagedTrackDev validate_and_build_track_dev(const PagedKvTrackView& track, std::int32_t exec_device,
                                           const char* op_name) {
    if (!track.arena_base.data || track.arena_base.bytes == 0 || track.block_tokens == 0 ||
        track.max_pages_per_seq == 0 || track.cp_size == 0 || track.cp_rank >= track.cp_size ||
        track.num_planes == 0 || track.num_planes > kMaxPagedTrackPlanes) {
        throw std::invalid_argument(std::string(op_name) + ": invalid PagedKvTrackView metadata");
    }
    const bool host_direct = track.residency == context::TrackResidency::HostDirect;
    if (host_direct) {
        if (track.arena_base.kind != MemoryKind::HostPinned) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": HostDirect track requires HostPinned arena_base");
        }
        common::check_contiguous_dtype(track.page_table, DType::I64, "track.page_table",
                                       exec_device, op_name, false);
    } else {
        if (!is_device_memory(track.arena_base.kind) ||
            (exec_device >= 0 && track.arena_base.device_id != exec_device)) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": DeviceResident track requires Device arena_base");
        }
        common::check_contiguous_dtype(track.page_table, DType::I32, "track.page_table",
                                       exec_device, op_name, false);
    }
    if (track.page_table.ne[0] != static_cast<std::int32_t>(track.max_pages_per_seq) ||
        track.page_table.ne[2] != 1 || track.page_table.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": page_table shape mismatch");
    }
    return PagedTrackDev{
        .arena_base            = reinterpret_cast<std::uint8_t*>(track.arena_base.data),
        .page_table            = track.page_table.data,
        .host_direct           = host_direct,
        .block_tokens          = track.block_tokens,
        .max_pages_per_seq     = track.max_pages_per_seq,
        .sliding_window_blocks = track.sliding_window_blocks,
        .cp_rank               = track.cp_rank,
        .cp_size               = track.cp_size,
    };
}

PlaneTargetDev build_plane_target(const PagedKvTrackView& track, std::uint32_t data_plane_idx,
                                  std::uint32_t scale_plane_idx, std::uint32_t layer_idx,
                                  bool hadamard, bool store_as_f16, int d, const char* op_name) {
    if (data_plane_idx >= track.num_planes) {
        throw std::invalid_argument(std::string(op_name) + ": data_plane index out of range");
    }
    const auto& dp = track.planes[data_plane_idx];
    if (layer_idx >= dp.layers) {
        throw std::invalid_argument(std::string(op_name) + ": layer_idx out of range for plane");
    }
    if (hadamard && d != 256) {
        throw std::invalid_argument(std::string(op_name) + ": Hadamard preparation requires D == 256");
    }
    if (dp.quant == context::KvQuantFormat::Int8Group64F16 && (d % 64) != 0) {
        throw std::invalid_argument(std::string(op_name) + ": Int8Group64F16 requires D % 64 == 0");
    }
    if (dp.quant == context::KvQuantFormat::Fp8Group128Ue8m0 && (d % 128) != 0) {
        throw std::invalid_argument(std::string(op_name) + ": Fp8Group128Ue8m0 requires D % 128 == 0");
    }
    if (dp.quant == context::KvQuantFormat::Nvfp4Group16Ue4m3 && (d % 16) != 0) {
        throw std::invalid_argument(std::string(op_name) + ": Nvfp4Group16Ue4m3 requires D % 16 == 0");
    }
    PlaneTargetDev out{};
    out.data_off     = dp.offset_bytes + static_cast<std::size_t>(layer_idx) * dp.layer_stride_bytes;
    out.quant        = dp.quant;
    out.hadamard     = hadamard;
    out.store_as_f16 = store_as_f16;
    if (dp.quant != context::KvQuantFormat::None) {
        if (scale_plane_idx >= track.num_planes) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": quantized KV plane requires valid scale_plane index");
        }
        const auto& sp = track.planes[scale_plane_idx];
        if (layer_idx >= sp.layers) {
            throw std::invalid_argument(std::string(op_name) + ": layer_idx out of range for scale plane");
        }
        out.scale_off       = sp.offset_bytes + static_cast<std::size_t>(layer_idx) * sp.layer_stride_bytes;
        out.has_scale_plane = true;
    }
    return out;
}

} // namespace

void kv_cache_append_planes(std::span<const KvPlaneInput> inputs, const PagedKvTrackView& track,
                            std::uint32_t layer_idx, const RaggedBatchView& batch,
                            const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("kv_cache_append_planes: invalid ExecutionView");
    }
    if (inputs.empty() || inputs.size() > kMaxPagedTrackPlanes) {
        throw std::invalid_argument("kv_cache_append_planes: requires 1..6 plane inputs");
    }
    const auto tr = validate_and_build_track_dev(track, exec.device_id(), "kv_cache_append_planes");
    if (batch.num_seqs <= 0 || batch.total_tokens <= 0) { return; }
    common::check_contiguous_dtype(batch.cu_seqlens, DType::I32, "batch.cu_seqlens",
                                   exec.device_id(), "kv_cache_append_planes", false);
    common::check_contiguous_dtype(batch.table_rows, DType::I32, "batch.table_rows",
                                   exec.device_id(), "kv_cache_append_planes", false);
    common::check_contiguous_dtype(batch.positions, DType::I32, "batch.positions",
                                   exec.device_id(), "kv_cache_append_planes", false);
    if (batch.cu_seqlens.ne[0] != batch.num_seqs + 1 || batch.table_rows.ne[0] != batch.num_seqs ||
        batch.positions.ne[0] != batch.total_tokens) {
        throw std::invalid_argument("kv_cache_append_planes: RaggedBatchView shape mismatch");
    }

    MultiPlanePack pack{};
    pack.count    = static_cast<int>(inputs.size());
    int max_heads = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& in = inputs[i];
        if (!in.src) {
            throw std::invalid_argument("kv_cache_append_planes: null plane src tensor");
        }
        common::check_contiguous_dtype(*in.src, DType::BF16, "plane.src", exec.device_id(),
                                       "kv_cache_append_planes", false);
        if (in.src->ne[3] != 1 || in.src->ne[2] != batch.total_tokens || in.src->ne[0] <= 0 ||
            in.src->ne[1] <= 0) {
            throw std::invalid_argument("kv_cache_append_planes: plane.src must be BF16 [D, H, N]");
        }
        pack.planes[i] = PlaneInputDev{
            .src    = static_cast<const __nv_bfloat16*>(in.src->data),
            .d      = in.src->ne[0],
            .heads  = in.src->ne[1],
            .target = build_plane_target(track, in.data_plane, in.scale_plane, layer_idx,
                                         in.hadamard, in.store_as_f16, in.src->ne[0],
                                         "kv_cache_append_planes"),
        };
        max_heads = std::max(max_heads, in.src->ne[1]);
    }

    const std::int64_t total_units = static_cast<std::int64_t>(batch.total_tokens) * max_heads;
    const unsigned blocks          = static_cast<unsigned>((total_units + 7) / 8);
    kv_append_planes_ragged_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        pack, tr, static_cast<const std::int32_t*>(batch.cu_seqlens.data),
        static_cast<const std::int32_t*>(batch.table_rows.data),
        static_cast<const std::int32_t*>(batch.positions.data), batch.num_seqs, batch.total_tokens,
        max_heads);
    CUDA_CHECK(cudaGetLastError());
}

void kv_cache_append(const Tensor& k, const Tensor& v, const PagedKvTrackView& track,
                     std::uint32_t layer_idx, const RaggedBatchView& batch,
                     const ExecutionView& exec, KvAppendOptions opts) {
    if (track.num_planes < 2) {
        throw std::invalid_argument("kv_cache_append: PagedKvTrackView requires at least 2 planes (K, V)");
    }
    const std::uint32_t k_scale_idx =
        track.planes[0].quant != context::KvQuantFormat::None ? 2U : UINT32_MAX;
    const std::uint32_t v_scale_idx =
        track.planes[1].quant != context::KvQuantFormat::None
            ? (k_scale_idx == 2U ? 3U : 2U)
            : UINT32_MAX;
    const KvPlaneInput inputs[2] = {
        {.src = &k, .data_plane = 0, .scale_plane = k_scale_idx, .hadamard = opts.hadamard_k, .store_as_f16 = false},
        {.src = &v, .data_plane = 1, .scale_plane = v_scale_idx, .hadamard = opts.hadamard_v, .store_as_f16 = opts.store_v_as_f16},
    };
    kv_cache_append_planes(inputs, track, layer_idx, batch, exec);
}

void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            KvPrefixEnvelope envelope, const PagedKvTrackView& track,
                            std::uint32_t layer_idx, const ExecutionView& exec,
                            KvAppendOptions opts) {
    if (!exec.valid()) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid ExecutionView");
    }
    if (track.num_planes < 2) {
        throw std::invalid_argument("kv_cache_append_prefix: PagedKvTrackView requires at least 2 planes (K, V)");
    }
    const auto tr = validate_and_build_track_dev(track, exec.device_id(), "kv_cache_append_prefix");
    common::check_contiguous_dtype(k, DType::BF16, "k", exec.device_id(), "kv_cache_append_prefix",
                                   false);
    common::check_contiguous_dtype(v, DType::BF16, "v", exec.device_id(), "kv_cache_append_prefix",
                                   false);
    common::check_contiguous_dtype(positions, DType::I32, "positions", exec.device_id(),
                                   "kv_cache_append_prefix", false);
    common::check_contiguous_dtype(counts, DType::I32, "counts", exec.device_id(),
                                   "kv_cache_append_prefix", false);
    common::check_contiguous_dtype(table_rows, DType::I32, "table_rows", exec.device_id(),
                                   "kv_cache_append_prefix", false);
    if (!common::same_shape(k, v) || positions.ne[0] != k.ne[2] || positions.ne[1] != k.ne[3] ||
        counts.ne[0] != k.ne[3] || table_rows.ne[0] != k.ne[3] ||
        envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(k.ne[2])) {
        throw std::invalid_argument("kv_cache_append_prefix: shape or envelope mismatch");
    }
    if (envelope.max_count == 0 || k.ne[3] == 0) { return; }

    const std::uint32_t k_scale_idx =
        track.planes[0].quant != context::KvQuantFormat::None ? 2U : UINT32_MAX;
    const std::uint32_t v_scale_idx =
        track.planes[1].quant != context::KvQuantFormat::None
            ? (k_scale_idx == 2U ? 3U : 2U)
            : UINT32_MAX;
    const auto kt = build_plane_target(track, 0, k_scale_idx, layer_idx, opts.hadamard_k, false,
                                       k.ne[0], "kv_cache_append_prefix");
    const auto vt = build_plane_target(track, 1, v_scale_idx, layer_idx, opts.hadamard_v,
                                       opts.store_v_as_f16, v.ne[0], "kv_cache_append_prefix");
    const int max_c = static_cast<int>(envelope.max_count);
    const dim3 grid(static_cast<unsigned>((max_c * k.ne[1] + 7) / 8),
                    static_cast<unsigned>(k.ne[3]));
    kv_append_prefix_paged_kernel<<<grid, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data), kt, vt,
        tr, static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(counts.data),
        static_cast<const std::int32_t*>(table_rows.data), k.ne[0], k.ne[1], k.ne[2], max_c);
    CUDA_CHECK(cudaGetLastError());
}

void kv_cache_append_cyclic(const Tensor& k, const Tensor& v, const RaggedBatchView& batch,
                            const StateImageBatchView& state, const StateFieldSlice& k_field,
                            const StateFieldSlice& v_field, std::uint32_t layer_idx,
                            std::uint32_t capacity, std::uint32_t padded_capacity,
                            const ExecutionView& exec, bool store_v_as_f16) {
    if (!exec.valid()) {
        throw std::invalid_argument("kv_cache_append_cyclic: invalid ExecutionView");
    }
    if (capacity == 0 || padded_capacity < capacity) {
        throw std::invalid_argument("kv_cache_append_cyclic: invalid capacity/padded_capacity");
    }
    common::check_contiguous_dtype(k, DType::BF16, "k", exec.device_id(), "kv_cache_append_cyclic",
                                   false);
    common::check_contiguous_dtype(v, DType::BF16, "v", exec.device_id(), "kv_cache_append_cyclic",
                                   false);
    common::check_contiguous_dtype(batch.cu_seqlens, DType::I32, "batch.cu_seqlens",
                                   exec.device_id(), "kv_cache_append_cyclic", false);
    common::check_contiguous_dtype(batch.positions, DType::I32, "batch.positions",
                                   exec.device_id(), "kv_cache_append_cyclic", false);
    common::check_contiguous_dtype(state.dst_offsets, DType::I64, "state.dst_offsets",
                                   exec.device_id(), "kv_cache_append_cyclic", false);
    if (!common::same_shape(k, v) || k.ne[3] != 1 || k.ne[2] != batch.total_tokens ||
        batch.cu_seqlens.ne[0] != batch.num_seqs + 1 || state.dst_offsets.ne[0] != batch.num_seqs) {
        throw std::invalid_argument("kv_cache_append_cyclic: shape mismatch");
    }
    if (batch.num_seqs == 0 || batch.total_tokens == 0) { return; }
    const std::size_t plane_bytes = static_cast<std::size_t>(k.ne[0]) * padded_capacity * k.ne[1] * 2ULL;
    common::validate_state_image_batch(state, k_field, layer_idx, batch.num_seqs, plane_bytes,
                                       exec.device_id(), "kv_cache_append_cyclic");
    common::validate_state_image_batch(state, v_field, layer_idx, batch.num_seqs, plane_bytes,
                                       exec.device_id(), "kv_cache_append_cyclic");
    const std::int64_t total_units = static_cast<std::int64_t>(batch.total_tokens) * k.ne[1];
    const unsigned blocks          = static_cast<unsigned>((total_units + 7) / 8);
    kv_append_cyclic_ragged_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(batch.cu_seqlens.data),
        static_cast<const std::int32_t*>(batch.positions.data),
        reinterpret_cast<std::uint8_t*>(state.arena_base.data),
        static_cast<const std::int64_t*>(state.dst_offsets.data),
        k_field.offset_bytes + static_cast<std::size_t>(layer_idx) * k_field.layer_stride_bytes,
        v_field.offset_bytes + static_cast<std::size_t>(layer_idx) * v_field.layer_stride_bytes,
        k.ne[0], k.ne[1], capacity, padded_capacity, batch.num_seqs, batch.total_tokens,
        store_v_as_f16);
    CUDA_CHECK(cudaGetLastError());
}

void kv_cache_append_cyclic_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, KvPrefixEnvelope envelope,
                                   const StateImageBatchView& state, const StateFieldSlice& k_field,
                                   const StateFieldSlice& v_field, std::uint32_t layer_idx,
                                   std::uint32_t capacity, std::uint32_t padded_capacity,
                                   const ExecutionView& exec, bool store_v_as_f16) {
    if (!exec.valid()) {
        throw std::invalid_argument("kv_cache_append_cyclic_prefix: invalid ExecutionView");
    }
    if (capacity == 0 || padded_capacity < capacity) {
        throw std::invalid_argument("kv_cache_append_cyclic_prefix: invalid capacity");
    }
    common::check_contiguous_dtype(k, DType::BF16, "k", exec.device_id(),
                                   "kv_cache_append_cyclic_prefix", false);
    common::check_contiguous_dtype(v, DType::BF16, "v", exec.device_id(),
                                   "kv_cache_append_cyclic_prefix", false);
    common::check_contiguous_dtype(positions, DType::I32, "positions", exec.device_id(),
                                   "kv_cache_append_cyclic_prefix", false);
    common::check_contiguous_dtype(counts, DType::I32, "counts", exec.device_id(),
                                   "kv_cache_append_cyclic_prefix", false);
    common::check_contiguous_dtype(state.dst_offsets, DType::I64, "state.dst_offsets",
                                   exec.device_id(), "kv_cache_append_cyclic_prefix", false);
    if (!common::same_shape(k, v) || positions.ne[0] != k.ne[2] || positions.ne[1] != k.ne[3] ||
        counts.ne[0] != k.ne[3] || state.dst_offsets.ne[0] != k.ne[3] ||
        envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(k.ne[2])) {
        throw std::invalid_argument("kv_cache_append_cyclic_prefix: shape/envelope mismatch");
    }
    if (envelope.max_count == 0 || k.ne[3] == 0) { return; }
    const std::size_t plane_bytes = static_cast<std::size_t>(k.ne[0]) * padded_capacity * k.ne[1] * 2ULL;
    common::validate_state_image_batch(state, k_field, layer_idx, k.ne[3], plane_bytes,
                                       exec.device_id(), "kv_cache_append_cyclic_prefix");
    common::validate_state_image_batch(state, v_field, layer_idx, k.ne[3], plane_bytes,
                                       exec.device_id(), "kv_cache_append_cyclic_prefix");
    const int max_c = static_cast<int>(envelope.max_count);
    const dim3 grid(static_cast<unsigned>((max_c * k.ne[1] + 7) / 8),
                    static_cast<unsigned>(k.ne[3]));
    kv_append_cyclic_prefix_kernel<<<grid, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(counts.data),
        reinterpret_cast<std::uint8_t*>(state.arena_base.data),
        static_cast<const std::int64_t*>(state.dst_offsets.data),
        k_field.offset_bytes + static_cast<std::size_t>(layer_idx) * k_field.layer_stride_bytes,
        v_field.offset_bytes + static_cast<std::size_t>(layer_idx) * v_field.layer_stride_bytes,
        k.ne[0], k.ne[1], k.ne[2], max_c, capacity, padded_capacity, store_v_as_f16);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t context_kv_materialize_workspace_capacity_bytes(const KvMaterializeSpec& spec,
                                                            std::int32_t max_tokens,
                                                            std::int32_t max_layers) {
    if (spec.hidden_size <= 0 || spec.head_dim <= 0 || (spec.head_dim & 1) != 0 ||
        spec.kv_heads <= 0 || max_tokens <= 0 || max_layers <= 0) {
        throw std::invalid_argument("context_kv_materialize_workspace_capacity_bytes: invalid spec");
    }
    common::check_positive_finite(spec.epsilon, "epsilon",
                                  "context_kv_materialize_workspace_capacity_bytes");
    common::check_positive_finite(spec.rope.theta, "rope.theta",
                                  "context_kv_materialize_workspace_capacity_bytes");
    const std::size_t kv_rows =
        static_cast<std::size_t>(spec.head_dim) * static_cast<std::size_t>(spec.kv_heads);
    const std::size_t batch_l =
        static_cast<std::size_t>(std::min(max_layers, kv_mat_detail::kMaxBatchLayers));
    const std::size_t k_scratch = common::align_up<256>(batch_l * static_cast<std::size_t>(max_tokens) * kv_rows * sizeof(float));
    const std::size_t splitk_scratch = common::align_up<256>(4ULL * static_cast<std::size_t>(std::min(max_tokens, 64)) * kv_rows * sizeof(float));
    return std::max(k_scratch, splitk_scratch);
}

namespace {

void launch_materialize_layers(const Tensor& context, const std::int32_t* positions_ptr,
                               const std::int32_t* cu_seqlens_ptr, const std::int32_t* counts_ptr,
                               int num_seqs, int width, int max_count, int total_tokens,
                               bool is_ragged, std::span<const KvMaterializeLayer> layers,
                               const KvMaterializeSpec& spec, WorkspaceArena& workspace,
                               const ExecutionView& exec) {
    if (layers.empty()) {
        throw std::invalid_argument("context_kv_materialize: layers must not be empty");
    }
    common::check_positive_finite(spec.epsilon, "epsilon", "context_kv_materialize");
    common::check_positive_finite(spec.rope.theta, "rope.theta", "context_kv_materialize");
    common::check_positive_finite(spec.rope.attention_scale, "rope.attention_scale",
                                  "context_kv_materialize");
    const int rotary_dim = spec.rope.rotary_dim == 0 ? spec.head_dim : spec.rope.rotary_dim;
    if (spec.hidden_size <= 0 || spec.head_dim <= 0 || (spec.head_dim & 1) != 0 ||
        spec.kv_heads <= 0 || rotary_dim <= 0 || (rotary_dim & 1) != 0 ||
        rotary_dim > spec.head_dim) {
        throw std::invalid_argument("context_kv_materialize: invalid spec dimensions");
    }
    const float* inv_freq_ptr = nullptr;
    if (spec.rope.inv_freq != nullptr) {
        common::check_contiguous_dtype(*spec.rope.inv_freq, DType::FP32, "spec.rope.inv_freq",
                                       exec.device_id(), "context_kv_materialize", false);
        if (spec.rope.inv_freq->ne[0] != rotary_dim / 2) {
            throw std::invalid_argument("context_kv_materialize: inv_freq size mismatch");
        }
        inv_freq_ptr = static_cast<const float*>(spec.rope.inv_freq->data);
    }
    const float log_theta    = std::log(spec.rope.theta);
    const bool interleaved   = spec.rope.layout == RopeLayout::Interleaved;
    const std::size_t smem_b = static_cast<std::size_t>(spec.head_dim) * sizeof(float);
    const int kv_rows        = spec.head_dim * spec.kv_heads;
    const unsigned grid_x    = static_cast<unsigned>(is_ragged ? total_tokens : (num_seqs * max_count));
    const int total_tasks    = static_cast<int>(grid_x);
    if (total_tasks <= 0) { return; }

    // Validate all layers up front so we can batch consecutive compatible layers cleanly.
    for (const auto& ly : layers) {
        if (ly.key_weight.qtype != ly.value_weight.qtype || ly.key_weight.n != kv_rows ||
            ly.key_weight.k != spec.hidden_size || ly.value_weight.n != kv_rows ||
            ly.value_weight.k != spec.hidden_size || !ly.key_weight.qdata || !ly.value_weight.qdata) {
            throw std::invalid_argument("context_kv_materialize: layer K/V weight geometry mismatch");
        }
        const QType qt = ly.key_weight.qtype;
        const bool ok_q =
            (qt == QType::BF16 && ly.key_weight.layout == QuantLayout::Contiguous &&
             ly.value_weight.layout == QuantLayout::Contiguous) ||
            (qt == QType::Q8_G32_FP16 && ly.key_weight.layout == QuantLayout::RowSplit &&
             ly.value_weight.layout == QuantLayout::RowSplit && ly.key_weight.scales &&
             ly.value_weight.scales) ||
            (qt == QType::FP8_E4M3FN_ROW_BF16 && ly.key_weight.layout == QuantLayout::RowScale &&
             ly.value_weight.layout == QuantLayout::RowScale && ly.key_weight.scales &&
             ly.value_weight.scales);
        if (!ok_q) {
            throw std::invalid_argument(
                "context_kv_materialize: unsupported weight QType/layout (supports BF16, Q8_G32_FP16, FP8_ROW)");
        }
        if (ly.key_norm_weight.dtype != DType::BF16 && ly.key_norm_weight.dtype != DType::FP32) {
            throw std::invalid_argument("context_kv_materialize: key_norm_weight must be BF16 or FP32");
        }
        common::check_device_tensor(ly.key_norm_weight, "key_norm_weight", exec.device_id(),
                                    "context_kv_materialize", false);
        if (!ly.key_norm_weight.is_contiguous() || ly.key_norm_weight.ne[0] != spec.head_dim) {
            throw std::invalid_argument("context_kv_materialize: key_norm_weight shape mismatch");
        }
        if (ly.capacity == 0 || ly.padded_capacity < ly.capacity) {
            throw std::invalid_argument("context_kv_materialize: invalid layer capacity");
        }
        common::check_contiguous_dtype(ly.state.dst_offsets, DType::I64, "state.dst_offsets",
                                       exec.device_id(), "context_kv_materialize", false);
        const std::size_t plane_bytes =
            static_cast<std::size_t>(spec.head_dim) * ly.padded_capacity * spec.kv_heads * 2ULL;
        common::validate_state_image_batch(ly.state, ly.k_field, ly.layer_idx, num_seqs, plane_bytes,
                                           exec.device_id(), "context_kv_materialize");
        common::validate_state_image_batch(ly.state, ly.v_field, ly.layer_idx, num_seqs, plane_bytes,
                                           exec.device_id(), "context_kv_materialize");
    }

    const int sm_count        = std::max(1, common::target_chip_profile(exec.device_id()).sm_count);
    const cudaStream_t stream = cuda_stream_of(exec);
    const std::size_t one_layer_k_bytes = common::align_up<256>(static_cast<std::size_t>(total_tasks) * static_cast<std::size_t>(kv_rows) * sizeof(float));
    const std::size_t avail_ws = workspace.remaining_bytes();
    const bool fast_geom_ok =
        ((total_tasks <= 4 && (spec.hidden_size & 15) == 0) ||
         (total_tasks > 4 && (spec.hidden_size & 63) == 0)) &&
        (spec.head_dim <= 256) && (avail_ws >= one_layer_k_bytes);

    std::size_t idx = 0;
    while (idx < layers.size()) {
        const auto& ly0    = layers[idx];
        const QType qt     = ly0.key_weight.qtype;
        const bool fp32_nw = ly0.key_norm_weight.dtype == DType::FP32;
        const int wk0_ph =
            ly0.key_weight.padded_shape[1] > 0 ? ly0.key_weight.padded_shape[1] : spec.hidden_size;
        const int wv0_ph = ly0.value_weight.padded_shape[1] > 0 ? ly0.value_weight.padded_shape[1]
                                                                : spec.hidden_size;
        const bool ly0_fast = fast_geom_ok && ((wk0_ph & 15) == 0) && ((wv0_ph & 15) == 0);

        if (ly0_fast) {
            const std::size_t max_l_by_ws = std::max<std::size_t>(1, avail_ws / one_layer_k_bytes);
            const std::size_t max_batch =
                std::min<std::size_t>(kv_mat_detail::kMaxBatchLayers, max_l_by_ws);
            kv_mat_detail::KvMatBatchDev batch{};
            batch.num_layers = 0;
            while (idx < layers.size() &&
                   static_cast<std::size_t>(batch.num_layers) < max_batch) {
                const auto& ly = layers[idx];
                const int wk_ph = ly.key_weight.padded_shape[1] > 0 ? ly.key_weight.padded_shape[1]
                                                                    : spec.hidden_size;
                const int wv_ph = ly.value_weight.padded_shape[1] > 0
                                      ? ly.value_weight.padded_shape[1]
                                      : spec.hidden_size;
                if (ly.key_weight.qtype != qt ||
                    (ly.key_norm_weight.dtype == DType::FP32) != fp32_nw ||
                    (wk_ph & 15) != 0 || (wv_ph & 15) != 0) {
                    break;
                }
                auto& dst           = batch.layers[batch.num_layers++];
                dst.wk_qdata        = ly.key_weight.qdata;
                dst.wk_scales       = ly.key_weight.scales;
                dst.wv_qdata        = ly.value_weight.qdata;
                dst.wv_scales       = ly.value_weight.scales;
                dst.knorm_w         = ly.key_norm_weight.data;
                dst.arena_base      = reinterpret_cast<std::uint8_t*>(ly.state.arena_base.data);
                dst.dst_offs        = static_cast<const std::int64_t*>(ly.state.dst_offsets.data);
                dst.k_off           = ly.k_field.offset_bytes +
                                      static_cast<std::size_t>(ly.layer_idx) *
                                          ly.k_field.layer_stride_bytes;
                dst.v_off           = ly.v_field.offset_bytes +
                                      static_cast<std::size_t>(ly.layer_idx) *
                                          ly.v_field.layer_stride_bytes;
                dst.wk_ph           = wk_ph;
                dst.wv_ph           = wv_ph;
                dst.capacity        = ly.capacity;
                dst.padded_capacity = ly.padded_capacity;
                ++idx;
            }

            auto scope = workspace.scope();
            const std::size_t batch_k_bytes = common::align_up<256>(static_cast<std::size_t>(batch.num_layers) * static_cast<std::size_t>(total_tasks) * static_cast<std::size_t>(kv_rows) * sizeof(float));
            const std::size_t splitk_want =
                (batch.num_layers == 1 && total_tasks > 4 && total_tasks <= 64)
                    ? common::align_up<256>(4ULL * static_cast<std::size_t>(total_tasks) * static_cast<std::size_t>(kv_rows) * sizeof(float))
                    : 0ULL;
            const std::size_t alloc_bytes =
                (splitk_want > batch_k_bytes && workspace.remaining_bytes() >= splitk_want)
                    ? splitk_want
                    : batch_k_bytes;
            auto ws_span = workspace.alloc_bytes(alloc_bytes, 256ULL);
            auto* scratch      = reinterpret_cast<float*>(ws_span.data);

            auto dispatch_fast = [&]<QType Q, bool FW>() {
                kv_mat_detail::launch_fast_batch<Q, FW>(
                    static_cast<const __nv_bfloat16*>(context.data), positions_ptr, cu_seqlens_ptr,
                    counts_ptr, batch, scratch, alloc_bytes, num_seqs, width, max_count,
                    total_tasks, is_ragged, spec.hidden_size, spec.head_dim, spec.kv_heads,
                    rotary_dim, spec.epsilon, log_theta, spec.rope.attention_scale, inv_freq_ptr,
                    interleaved, spec.unit_offset, spec.store_v_as_f16, sm_count, exec.device_id(), stream);
            };
            if (qt == QType::BF16) {
                if (fp32_nw) dispatch_fast.template operator()<QType::BF16, true>();
                else dispatch_fast.template operator()<QType::BF16, false>();
            } else if (qt == QType::Q8_G32_FP16) {
                if (fp32_nw) dispatch_fast.template operator()<QType::Q8_G32_FP16, true>();
                else dispatch_fast.template operator()<QType::Q8_G32_FP16, false>();
            } else {
                if (fp32_nw) dispatch_fast.template operator()<QType::FP8_E4M3FN_ROW_BF16, true>();
                else dispatch_fast.template operator()<QType::FP8_E4M3FN_ROW_BF16, false>();
            }
            continue;
        }

        // Zero-workspace or odd-geometry fallback: existing self-contained SMEM kernels.
        const auto& ly          = layers[idx++];
        const int wk_ph         = ly.key_weight.padded_shape[1] > 0 ? ly.key_weight.padded_shape[1]
                                                                    : spec.hidden_size;
        const int wv_ph         = ly.value_weight.padded_shape[1] > 0
                                      ? ly.value_weight.padded_shape[1]
                                      : spec.hidden_size;
        const std::size_t k_off = ly.k_field.offset_bytes +
                                  static_cast<std::size_t>(ly.layer_idx) *
                                      ly.k_field.layer_stride_bytes;
        const std::size_t v_off = ly.v_field.offset_bytes +
                                  static_cast<std::size_t>(ly.layer_idx) *
                                      ly.v_field.layer_stride_bytes;
        const dim3 grid(grid_x, static_cast<unsigned>(spec.kv_heads));
        const bool use_mma =
            (total_tasks > 16) && ((spec.hidden_size & 63) == 0) && ((spec.head_dim & 7) == 0) &&
            (spec.head_dim <= 256) && ((wk_ph & 7) == 0) && ((wv_ph & 7) == 0);

        auto launch_fallback = [&]<QType Q, bool FW>() {
            if (use_mma) {
                auto go_mma = [&]<int BT, bool FH128>() {
                    constexpr int kThr = (BT == 16) ? 128 : 256;
                    constexpr int kWSt = FH128 ? 2 : 1;
                    constexpr int kBN  = FH128 ? 128 : 64;
                    const std::size_t gemm_smem =
                        static_cast<std::size_t>(2 * BT * 64 + kWSt * kBN * 64) *
                        sizeof(__nv_bfloat16);
                    const std::size_t epil_smem =
                        static_cast<std::size_t>(BT * spec.head_dim) * sizeof(float);
                    const std::size_t mma_smem = std::max(gemm_smem, epil_smem);
                    const dim3 mma_grid(static_cast<unsigned>(common::div_up(total_tasks, BT)),
                                        static_cast<unsigned>(spec.kv_heads), 2U);
                    context_kv_materialize_mma_kernel<Q, FW, BT, FH128>
                        <<<mma_grid, kThr, mma_smem, stream>>>(
                            static_cast<const __nv_bfloat16*>(context.data), positions_ptr,
                            cu_seqlens_ptr, counts_ptr, num_seqs, width, max_count, total_tokens,
                            is_ragged, ly.key_weight.qdata, ly.key_weight.scales, wk_ph,
                            ly.value_weight.qdata, ly.value_weight.scales, wv_ph,
                            ly.key_norm_weight.data,
                            reinterpret_cast<std::uint8_t*>(ly.state.arena_base.data),
                            static_cast<const std::int64_t*>(ly.state.dst_offsets.data), k_off,
                            v_off, spec.hidden_size, spec.head_dim, spec.kv_heads, rotary_dim,
                            spec.epsilon, log_theta, spec.rope.attention_scale, inv_freq_ptr,
                            interleaved, spec.unit_offset, spec.store_v_as_f16, ly.capacity,
                            ly.padded_capacity);
                };
                if (spec.head_dim <= 128) {
                    if (total_tasks <= 64) go_mma.template operator()<16, true>();
                    else if (total_tasks <= 256) go_mma.template operator()<32, true>();
                    else go_mma.template operator()<64, true>();
                } else {
                    if (total_tasks <= 64) go_mma.template operator()<16, false>();
                    else go_mma.template operator()<32, false>();
                }
            } else {
                context_kv_materialize_layer_kernel<Q, FW><<<grid, 256, smem_b, stream>>>(
                    static_cast<const __nv_bfloat16*>(context.data), positions_ptr, cu_seqlens_ptr,
                    counts_ptr, num_seqs, width, max_count, total_tokens, is_ragged,
                    ly.key_weight.qdata, ly.key_weight.scales, wk_ph, ly.value_weight.qdata,
                    ly.value_weight.scales, wv_ph, ly.key_norm_weight.data,
                    reinterpret_cast<std::uint8_t*>(ly.state.arena_base.data),
                    static_cast<const std::int64_t*>(ly.state.dst_offsets.data), k_off, v_off,
                    spec.hidden_size, spec.head_dim, spec.kv_heads, rotary_dim, spec.epsilon,
                    log_theta, spec.rope.attention_scale, inv_freq_ptr, interleaved,
                    spec.unit_offset, spec.store_v_as_f16, ly.capacity, ly.padded_capacity);
            }
            CUDA_CHECK(cudaGetLastError());
        };
        if (qt == QType::BF16) {
            if (fp32_nw) launch_fallback.template operator()<QType::BF16, true>();
            else launch_fallback.template operator()<QType::BF16, false>();
        } else if (qt == QType::Q8_G32_FP16) {
            if (fp32_nw) launch_fallback.template operator()<QType::Q8_G32_FP16, true>();
            else launch_fallback.template operator()<QType::Q8_G32_FP16, false>();
        } else {
            if (fp32_nw) launch_fallback.template operator()<QType::FP8_E4M3FN_ROW_BF16, true>();
            else launch_fallback.template operator()<QType::FP8_E4M3FN_ROW_BF16, false>();
        }
    }
}

} // namespace

void context_kv_materialize(const Tensor& context, const Tensor& positions, const Tensor& counts,
                            KvPrefixEnvelope envelope, std::span<const KvMaterializeLayer> layers,
                            const KvMaterializeSpec& spec, WorkspaceArena& workspace,
                            const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("context_kv_materialize: invalid ExecutionView");
    }
    common::check_contiguous_dtype(context, DType::BF16, "context", exec.device_id(),
                                   "context_kv_materialize", false);
    common::check_contiguous_dtype(positions, DType::I32, "positions", exec.device_id(),
                                   "context_kv_materialize", false);
    common::check_contiguous_dtype(counts, DType::I32, "counts", exec.device_id(),
                                   "context_kv_materialize", false);
    const int width = context.ne[1];
    const int b     = context.ne[2];
    if (context.ne[0] != spec.hidden_size || width <= 0 || b <= 0 || positions.ne[0] != width ||
        positions.ne[1] != b || counts.ne[0] != b || envelope.max_count > static_cast<std::uint32_t>(width)) {
        throw std::invalid_argument("context_kv_materialize: batched shape/envelope mismatch");
    }
    if (envelope.max_count == 0U) { return; }
    launch_materialize_layers(context, static_cast<const std::int32_t*>(positions.data), nullptr,
                              static_cast<const std::int32_t*>(counts.data), b, width,
                              static_cast<int>(envelope.max_count), width * b, false, layers, spec,
                              workspace, exec);
}

void context_kv_materialize(const Tensor& context, const RaggedBatchView& batch,
                            std::span<const KvMaterializeLayer> layers,
                            const KvMaterializeSpec& spec, WorkspaceArena& workspace,
                            const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("context_kv_materialize: invalid ExecutionView");
    }
    common::check_contiguous_dtype(context, DType::BF16, "context", exec.device_id(),
                                   "context_kv_materialize", false);
    common::check_contiguous_dtype(batch.cu_seqlens, DType::I32, "batch.cu_seqlens",
                                   exec.device_id(), "context_kv_materialize", false);
    common::check_contiguous_dtype(batch.positions, DType::I32, "batch.positions",
                                   exec.device_id(), "context_kv_materialize", false);
    if (context.ne[0] != spec.hidden_size || context.ne[1] != batch.total_tokens ||
        batch.num_seqs <= 0 || batch.cu_seqlens.ne[0] != batch.num_seqs + 1 ||
        batch.positions.ne[0] != batch.total_tokens) {
        throw std::invalid_argument("context_kv_materialize: ragged shape mismatch");
    }
    if (batch.total_tokens <= 0) { return; }
    launch_materialize_layers(context, static_cast<const std::int32_t*>(batch.positions.data),
                              static_cast<const std::int32_t*>(batch.cu_seqlens.data), nullptr,
                              batch.num_seqs, batch.total_tokens, batch.total_tokens,
                              batch.total_tokens, true, layers, spec, workspace, exec);
}

} // namespace ninfer::ops
