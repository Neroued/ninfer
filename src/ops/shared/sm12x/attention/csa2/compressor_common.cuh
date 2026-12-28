#pragma once

#include "common/attention/csa2_operands.h"
#include "common/base/operands.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include <cuda_fp4.h>
#include <bit>
#include <stdexcept>

namespace ninfer::ops::sm12x_attn::csa2 {
using BF     = __nv_bfloat16;
using Format = context::KvQuantFormat;
using Byte   = std::uint8_t;
using Key    = std::uint64_t;

inline void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}

template <class T>
T* ptr(const Tensor& t) {
    return static_cast<T*>(t.data);
}

inline void check(const Tensor& t, DType type, std::int64_t count, int device, const char* name) {
    common::check_contiguous_dtype(t, type, name, device, "csa2", false);
    require(t.numel() == count, name);
}

struct Batch {
    const int *pos, *valid, *rows, *cu;
    int n, t, b;
    unsigned t_mult, t_shift;

    __device__ __forceinline__ int segment(int i) const {
        if (!cu) {
            if (t <= 1) return i;
            const unsigned u  = static_cast<unsigned>(i);
            const unsigned hi = __umulhi(u, t_mult);
            return static_cast<int>((hi + ((u - hi) >> 1)) >> (t_shift - 1U));
        }
        int l = 0, h = b;
        while (l + 1 < h) {
            int mid = (l + h) / 2;
            if (cu[mid] <= i)
                l = mid;
            else
                h = mid;
        }
        return l;
    }

    __device__ __forceinline__ int begin(int s) const { return cu ? cu[s] : s * t; }

    __device__ __forceinline__ int length(int s) const {
        return cu ? cu[s + 1] - cu[s] : (valid ? valid[s] : t);
    }
};

inline Batch batch_view(const Tensor& pos, const Tensor& valid, const Tensor& rows,
                        const RaggedBatchView* ragged, int device) {
    const int n = pos.numel(), b = rows.numel();
    require(b > 0 && n > 0, "csa2: empty batch");
    check(pos, DType::I32, n, device, "positions");
    check(rows, DType::I32, b, device, "table_rows");
    if (ragged) {
        require(ragged->num_seqs == b && ragged->total_tokens == n && ragged->max_seqlen > 0,
                "csa2: ragged shape");
        check(ragged->cu_seqlens, DType::I32, b + 1, device, "cu_seqlens");
    } else {
        require(n % b == 0, "csa2: positions shape");
        if (valid.data) check(valid, DType::I32, b, device, "valid_columns");
    }
    const int t = n / b;
    unsigned t_mult = 0U, t_shift = 0U;
    if (t > 1) {
        const unsigned tu = static_cast<unsigned>(t);
        t_shift           = static_cast<unsigned>(std::bit_width(tu - 1U));
        t_mult            = static_cast<unsigned>(((std::uint64_t{1} << (32U + t_shift)) + tu - 1U) / tu);
    }
    return {ptr<int>(pos),
            ptr<int>(valid),
            ptr<int>(rows),
            ragged ? ptr<int>(ragged->cu_seqlens) : nullptr,
            n,
            t,
            b,
            t_mult,
            t_shift};
}

struct Pages {
    Byte *codes, *scales;
    const unsigned* table;
    unsigned stride, shift, rank, cp;
    unsigned cp_shift, cp_mask, cp_is_pow2;

    template <bool Cp1 = false, bool CpPow2 = true>
    __device__ __forceinline__ bool owned_fast(unsigned j) const {
        if constexpr (Cp1) return true;
        const unsigned pg = j >> shift;
        if constexpr (CpPow2) return (pg & cp_mask) == rank;
        return (pg % cp) == rank;
    }

    __device__ __forceinline__ bool owned(unsigned j) const {
        if (cp == 1u) return true;
        const unsigned pg = j >> shift;
        return cp_is_pow2 ? ((pg & cp_mask) == rank) : ((pg % cp) == rank);
    }

    __device__ __forceinline__ unsigned slot(unsigned j) const { return j & ((1u << shift) - 1u); }

    template <bool Cp1 = false, bool CpPow2 = true>
    __device__ __forceinline__ size_t offset_fast(int row, unsigned j) const {
        const unsigned pg = j >> shift;
        unsigned local;
        if constexpr (Cp1)
            local = pg;
        else if constexpr (CpPow2)
            local = pg >> cp_shift;
        else
            local = pg / cp;
        return size_t(table[size_t(row) * stride + local]) << 8;
    }

    __device__ __forceinline__ size_t offset(int row, unsigned j) const {
        const unsigned pg    = j >> shift;
        const unsigned local = (cp == 1u) ? pg : (cp_is_pow2 ? (pg >> cp_shift) : (pg / cp));
        return size_t(table[size_t(row) * stride + local]) << 8;
    }
};

inline Pages pages(const Csa2CompressedTrackBinding& binding, const Csa2KvFormat& f, int ratio,
                   int device, bool index) {
    common::validate_csa2_compressed_track(binding, f, 512, 128, ratio, device, "csa2");
    const auto& tr = binding.track;
    require(std::has_single_bit(tr.block_tokens) && (ratio == 1 || ratio == 2),
            "csa2: page geometry");
    auto plane = [&](unsigned p) {
        const auto& v = tr.planes[binding.plane_base + (index ? 2 : 0) + p];
        return reinterpret_cast<Byte*>(tr.arena_base.data) + v.offset_bytes +
               binding.layer_idx * v.layer_stride_bytes;
    };
    const bool has_scale =
        index ? (f.index_k_quant != Format::None && f.index_k_quant != Format::Fp8Static)
              : (f.compressed_kv_quant != Format::None);
    const bool pow2 = std::has_single_bit(tr.cp_size);
    return {plane(0),
            has_scale ? plane(1) : nullptr,
            ptr<unsigned>(tr.page_table),
            tr.max_pages_per_seq,
            unsigned(std::countr_zero(tr.block_tokens / ratio)),
            tr.cp_rank,
            tr.cp_size,
            pow2 ? unsigned(std::countr_zero(tr.cp_size)) : 0u,
            pow2 ? (tr.cp_size - 1u) : 0u,
            pow2 ? 1u : 0u};
}

__device__ inline int mx_exponent(float mx) {
    // ceil(log2(mx / 6)), biased by 127. Keep zero groups at 2^-126.
    unsigned bits = __float_as_uint(mx);
    return max(1, int(bits >> 23) - 2 + int((bits & 0x7fffff) > 0x400000));
}

__device__ inline unsigned fp4_pair(float a, float b, float inv) {
    return __nv_cvt_float2_to_fp4x2(make_float2(a * inv, b * inv), __NV_E2M1, cudaRoundNearest);
}

__device__ inline unsigned short fp4_four(const float (&v)[4], float inv) {
    return fp4_pair(v[0], v[1], inv) | (fp4_pair(v[2], v[3], inv) << 8);
}
} // namespace ninfer::ops::sm12x_attn::csa2
