#include "shared/sm12x/attention/csa2/swa_launch.h"

#include "common/attention/csa2_operands.h"
#include "common/base/operands.h"
#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x_attn::csa2 {
namespace {

// Exact unsigned 32-bit divisor for x in [0, 2^31 - 1], avoiding slow hardware-emulated UDIV/UREM.
struct FastDiv32 {
    std::uint32_t d     = 1;
    std::uint32_t mult  = 0;
    std::uint32_t shift = 0;

    static FastDiv32 make(std::uint32_t divisor) {
        FastDiv32 f{};
        f.d = divisor;
        if (divisor <= 1U) { return f; }
        const unsigned p = static_cast<unsigned>(std::bit_width(divisor - 1U));
        const std::uint64_t m = ((std::uint64_t{1} << (32U + p)) + divisor - 1U) / divisor;
        f.mult  = static_cast<std::uint32_t>(m); // lower 32 bits (m - 2^32 when p > 0)
        f.shift = p;
        return f;
    }

    __device__ __forceinline__ std::uint32_t div(std::uint32_t x) const {
        if (d == 1U) { return x; }
        const std::uint32_t hi = __umulhi(x, mult);
        // When d is power of two, mult == 0 and (x + ((0 - x) >> 1))? No: for pow2, m = 2^32 -> mult = 0!
        // Handle exact formula: q = (hi + ((x - hi) >> 1)) >> (shift - 1) works for ALL d >= 2!
        // Wait: for d = 2^k, m = ((1 << (32 + k)) + d - 1) / d = 2^32 + 0 => hi = 0? No:
        // Use standard Hacker's Delight unsigned div: m = floor((2^(32+p) + d - 1)/d) - 2^32.
        // For d = 2^k: p = k, (2^(32+k) + 2^k - 1)/2^k = 2^32, so m_low = 0, and
        // t1 = hi = 0; q = (t1 + ((x - t1) >> 1)) >> (p - 1) = (x >> 1) >> (k - 1) = x >> k! EXACT!
        return (hi + ((x - hi) >> 1)) >> (shift - 1U);
    }

    __device__ __forceinline__ void divmod(std::uint32_t x, std::uint32_t& q,
                                           std::uint32_t& r) const {
        q = div(x);
        r = x - q * d;
    }
};

struct SwaCommitArgs {
    const std::uint8_t* before_arena  = nullptr;
    const std::int64_t* before_offsets = nullptr;
    std::size_t before_field_off      = 0;

    std::uint8_t* after_arena        = nullptr;
    const std::int64_t* after_offsets = nullptr;
    std::size_t after_field_off      = 0;

    const std::uint8_t* temp_swa     = nullptr;
    const float* temp_swa_scales     = nullptr;
    std::size_t ring_scale_off       = 0;
    const std::int32_t* positions    = nullptr;
    const std::int32_t* accepted     = nullptr; // batched [B] (nullable => T)
    const std::int32_t* live_rows    = nullptr; // batched [B] (nullable => all live)
    const std::int32_t* cu_seqlens   = nullptr; // ragged [B + 1]

    std::int32_t num_seqs            = 0;
    std::int32_t tokens_per_seq      = 0; // batched T
    std::int32_t local_slots         = 0;
    std::int32_t slot_bytes          = 0;
    std::uint32_t cp_rank            = 0;
    std::uint32_t cp_size            = 1;
    std::uint32_t cp_shift           = 0;
    std::uint32_t cp_mask            = 0;
    std::uint32_t global_ring_span   = 0;
    FastDiv32 cp_div{};
    FastDiv32 slot_div{};
    FastDiv32 tok_div{};
};

__device__ __forceinline__ std::uint32_t load_u32_ro(const std::uint32_t* p) {
    std::uint32_t v;
    asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 load_u4_ro(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

// High-bandwidth 1-RTT 32-lane warp copy supporting 528B (Fp8G32), 516B (Fp8G128, any 4B phase),
// 1024B (BF16), and arbitrary slot_bytes with overlapped loads before stores.
__device__ __forceinline__ void warp_copy_bytes(std::uint8_t* dst, const std::uint8_t* src,
                                                int bytes, int lane) {
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src);
    if (bytes == 528 && (da & 15U) == 0U && (sa & 15U) == 0U) {
        auto* d16       = reinterpret_cast<uint4*>(dst);
        const auto* s16 = reinterpret_cast<const uint4*>(src);
        const uint4 v0  = load_u4_ro(s16 + lane);
        uint4 v1{};
        if (lane == 0) { v1 = load_u4_ro(s16 + 32); }
        d16[lane] = v0;
        if (lane == 0) { d16[32] = v1; }
        return;
    }
    if (bytes == 516 && (da & 3U) == 0U && (sa & 3U) == 0U) {
        if (((da ^ sa) & 15U) == 0U) {
            const int lead   = static_cast<int>((16U - (da & 15U)) & 15U);
            const int body   = (516 - lead) & ~15;
            const int n16    = body >> 4; // 31 or 32
            const int lead_w = lead >> 2;
            const int tail_w = (516 - lead - body) >> 2;
            auto* d16        = reinterpret_cast<uint4*>(dst + lead);
            const auto* s16  = reinterpret_cast<const uint4*>(src + lead);
            uint4 v0{};
            if (lane < n16) { v0 = load_u4_ro(s16 + lane); }
            std::uint32_t vw = 0U;
            if (lane < lead_w) {
                vw = load_u32_ro(reinterpret_cast<const std::uint32_t*>(src) + lane);
            } else if (lane < lead_w + tail_w) {
                vw = load_u32_ro(reinterpret_cast<const std::uint32_t*>(src + lead + body) +
                                 (lane - lead_w));
            }
            if (lane < n16) { d16[lane] = v0; }
            if (lane < lead_w) {
                reinterpret_cast<std::uint32_t*>(dst)[lane] = vw;
            } else if (lane < lead_w + tail_w) {
                reinterpret_cast<std::uint32_t*>(dst + lead + body)[lane - lead_w] = vw;
            }
        } else {
            auto* d4               = reinterpret_cast<std::uint32_t*>(dst);
            const auto* s4         = reinterpret_cast<const std::uint32_t*>(src);
            const std::uint32_t w0 = load_u32_ro(s4 + lane);
            const std::uint32_t w1 = load_u32_ro(s4 + lane + 32);
            const std::uint32_t w2 = load_u32_ro(s4 + lane + 64);
            const std::uint32_t w3 = load_u32_ro(s4 + lane + 96);
            std::uint32_t w4       = 0U;
            if (lane == 0) { w4 = load_u32_ro(s4 + 128); }
            d4[lane]      = w0;
            d4[lane + 32] = w1;
            d4[lane + 64] = w2;
            d4[lane + 96] = w3;
            if (lane == 0) { d4[128] = w4; }
        }
        return;
    }
    if (bytes == 1024 && (da & 15U) == 0U && (sa & 15U) == 0U) {
        auto* d16       = reinterpret_cast<uint4*>(dst);
        const auto* s16 = reinterpret_cast<const uint4*>(src);
        const uint4 v0  = load_u4_ro(s16 + lane);
        const uint4 v1  = load_u4_ro(s16 + lane + 32);
        d16[lane]       = v0;
        d16[lane + 32]  = v1;
        return;
    }
    if ((bytes & 15) == 0 && (da & 15U) == 0U && (sa & 15U) == 0U) {
        const int n16   = bytes >> 4;
        auto* d16       = reinterpret_cast<uint4*>(dst);
        const auto* s16 = reinterpret_cast<const uint4*>(src);
        for (int i = lane; i < n16; i += 32) { d16[i] = load_u4_ro(s16 + i); }
    } else if ((bytes & 3) == 0 && (da & 3U) == 0U && (sa & 3U) == 0U) {
        if (((da ^ sa) & 15U) == 0U && bytes >= 32) {
            const int lead = static_cast<int>((16U - (da & 15U)) & 15U);
            const int body = (bytes - lead) & ~15;
            const int tail = bytes - lead - body;
            const int n16  = body >> 4;
            auto* d16      = reinterpret_cast<uint4*>(dst + lead);
            const auto* s16 = reinterpret_cast<const uint4*>(src + lead);
            for (int i = lane; i < n16; i += 32) { d16[i] = load_u4_ro(s16 + i); }
            const int lead_w = lead >> 2;
            const int tail_w = tail >> 2;
            if (lane < lead_w) {
                reinterpret_cast<std::uint32_t*>(dst)[lane] =
                    load_u32_ro(reinterpret_cast<const std::uint32_t*>(src) + lane);
            } else if (lane < lead_w + tail_w) {
                const int tw = lane - lead_w;
                reinterpret_cast<std::uint32_t*>(dst + lead + body)[tw] =
                    load_u32_ro(reinterpret_cast<const std::uint32_t*>(src + lead + body) + tw);
            }
        } else {
            const int n4   = bytes >> 2;
            auto* d4       = reinterpret_cast<std::uint32_t*>(dst);
            const auto* s4 = reinterpret_cast<const std::uint32_t*>(src);
            for (int i = lane; i < n4; i += 32) { d4[i] = load_u32_ro(s4 + i); }
        }
    } else {
        for (int i = lane; i < bytes; i += 32) { dst[i] = src[i]; }
    }
}

__device__ __forceinline__ void warp_zero_bytes(std::uint8_t* dst, int bytes, int lane) {
    if ((bytes & 15) == 0 && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
        const int n16 = bytes >> 4;
        auto* d16     = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < n16; i += 32) { d16[i] = make_uint4(0U, 0U, 0U, 0U); }
    } else if ((bytes & 3) == 0 && (reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U) {
        const int n4 = bytes >> 2;
        auto* d4     = reinterpret_cast<std::uint32_t*>(dst);
        for (int i = lane; i < n4; i += 32) { d4[i] = 0U; }
    } else {
        for (int i = lane; i < bytes; i += 32) { dst[i] = 0U; }
    }
}

template <bool Cp, bool CpPow2>
__device__ __forceinline__ int resolve_local_slot(const SwaCommitArgs& a, int pos) {
    if (pos < 0) { return -1; }
    const std::uint32_t upos = static_cast<std::uint32_t>(pos);
    std::uint32_t ridx       = upos;
    if constexpr (Cp) {
        if constexpr (CpPow2) {
            if ((upos & a.cp_mask) != a.cp_rank) { return -1; }
            ridx = upos >> a.cp_shift;
        } else {
            std::uint32_t q, r;
            a.cp_div.divmod(upos, q, r);
            if (r != a.cp_rank) { return -1; }
            ridx = q;
        }
    }
    std::uint32_t sq, sr;
    a.slot_div.divmod(ridx, sq, sr);
    return static_cast<int>(sr);
}

// Fast sparse in-place alias commit for small-T batched Decode/Verify (T <= 64):
// Launches ONLY B * T warps instead of B * 134 warps!
// Each warp owns one (seq, t) token; checks if t is the LAST surviving token writing its ring slot,
// and directly copies temp_swa[start + t] -> after_ring[slot].
template <bool Cp, bool CpPow2, int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32) void csa2_swa_commit_small_inplace_kernel(
    const __grid_constant__ SwaCommitArgs a) {
    const int warp      = (WarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane      = static_cast<int>(threadIdx.x & 31U);
    const int total_tok = a.num_seqs * a.tokens_per_seq;
    const int g_idx     = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    if (g_idx >= total_tok) { return; }

    const int seq = static_cast<int>(a.tok_div.div(static_cast<std::uint32_t>(g_idx)));
    const int t   = g_idx - seq * a.tokens_per_seq;

    if (a.live_rows != nullptr && a.live_rows[seq] == 0) { return; }
    const std::int64_t dst_off = a.after_offsets[seq];
    if (dst_off == static_cast<std::int64_t>(context::kInvalidByteOffset)) { return; }

    const int n = a.accepted != nullptr ? max(0, min(a.tokens_per_seq, a.accepted[seq]))
                                        : a.tokens_per_seq;
    if (t >= n) { return; }

    const int start = seq * a.tokens_per_seq;
    const int pos   = a.positions[start + t];
    const int slot  = resolve_local_slot<Cp, CpPow2>(a, pos);
    if (slot < 0) { return; }

    std::uint8_t* after_ring =
        a.after_arena + static_cast<std::size_t>(dst_off) + a.after_field_off;
    std::uint8_t* dst_slot = after_ring + static_cast<std::size_t>(slot) * a.slot_bytes;
    const std::uint8_t* src_slot =
        a.temp_swa + static_cast<std::size_t>(start + t) * a.slot_bytes;

    // Fast path for dominant 528B/516B slots: speculatively issue temp_swa loads IN PARALLEL
    // with the shadow check so the cold DRAM RTT overlaps completely with shadow verification!
    const int bytes         = a.slot_bytes;
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst_slot);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src_slot);
    const bool fast_528     = (bytes == 528 && (da & 15U) == 0U && (sa & 15U) == 0U);
    const bool fast_516_mis = (bytes == 516 && (da & 3U) == 0U && (sa & 3U) == 0U &&
                               ((da ^ sa) & 15U) != 0U);

    uint4 v528_0{}, v528_1{};
    std::uint32_t w0 = 0U, w1 = 0U, w2 = 0U, w3 = 0U, w4 = 0U;
    if (fast_528) {
        const auto* s16 = reinterpret_cast<const uint4*>(src_slot);
        v528_0          = load_u4_ro(s16 + lane);
        if (lane == 0) { v528_1 = load_u4_ro(s16 + 32); }
    } else if (fast_516_mis) {
        const auto* s4 = reinterpret_cast<const std::uint32_t*>(src_slot);
        w0             = load_u32_ro(s4 + lane);
        w1             = load_u32_ro(s4 + lane + 32);
        w2             = load_u32_ro(s4 + lane + 64);
        w3             = load_u32_ro(s4 + lane + 96);
        if (lane == 0) { w4 = load_u32_ro(s4 + 128); }
    }

    // Check if any strictly later accepted token t2 in (t, n) maps to the exact same slot.
    for (int base = t + 1; base < n; base += 32) {
        const int t2 = base + lane;
        bool shadow  = false;
        if (t2 < n) {
            const int p2 = a.positions[start + t2];
            if (p2 >= 0) {
                const std::uint32_t diff = static_cast<std::uint32_t>(p2 - pos);
                if (diff == 0U || diff >= a.global_ring_span) {
                    const int s2 = resolve_local_slot<Cp, CpPow2>(a, p2);
                    shadow       = (s2 == slot);
                }
            }
        }
        if (__any_sync(0xffffffffU, shadow)) { return; }
    }

    if (fast_528) {
        auto* d16 = reinterpret_cast<uint4*>(dst_slot);
        d16[lane] = v528_0;
        if (lane == 0) { d16[32] = v528_1; }
    } else if (fast_516_mis) {
        auto* d4      = reinterpret_cast<std::uint32_t*>(dst_slot);
        d4[lane]      = w0;
        d4[lane + 32] = w1;
        d4[lane + 64] = w2;
        d4[lane + 96] = w3;
        if (lane == 0) { d4[128] = w4; }
    } else {
        warp_copy_bytes(dst_slot, src_slot, bytes, lane);
    }
    if (a.temp_swa_scales != nullptr && lane == 0) {
        reinterpret_cast<float*>(after_ring + a.ring_scale_off)[slot] =
            a.temp_swa_scales[start + t];
    }
}

// General high-bandwidth commit kernel (handles CoW, alias, ragged, arbitrary T & positions).
// Uses 2D grid (blocks_per_seq, num_seqs) -> zero FastDiv32 per warp and overlapped metadata loads!
template <bool IsRagged, bool Cp, bool CpPow2, int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32) void csa2_swa_commit_kernel(
    const __grid_constant__ SwaCommitArgs a) {
    const int warp = (WarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int seq  = static_cast<int>(blockIdx.y);
    const int slot = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    if (slot >= a.local_slots) { return; }

    if constexpr (!IsRagged) {
        if (a.live_rows != nullptr && a.live_rows[seq] == 0) { return; }
    }

    const std::int64_t dst_off = a.after_offsets[seq];
    const std::int64_t src_off = a.before_offsets[seq];

    int start = 0;
    int n     = 0;
    int pos_fast = -1;
    if constexpr (IsRagged) {
        start = a.cu_seqlens[seq];
        n     = max(0, a.cu_seqlens[seq + 1] - start);
    } else {
        start = seq * a.tokens_per_seq;
        // Issue positions load IN PARALLEL with dst_off / src_off / accepted when T <= 32!
        if (a.tokens_per_seq <= 32 && lane < a.tokens_per_seq) {
            pos_fast = __ldg(a.positions + start + lane);
        }
        n = a.accepted != nullptr ? max(0, min(a.tokens_per_seq, a.accepted[seq]))
                                  : a.tokens_per_seq;
    }

    if (dst_off == static_cast<std::int64_t>(context::kInvalidByteOffset)) { return; }
    const bool has_before = (src_off != static_cast<std::int64_t>(context::kInvalidByteOffset));

    std::uint8_t* after_ring =
        a.after_arena + static_cast<std::size_t>(dst_off) + a.after_field_off;
    const std::uint8_t* before_ring =
        has_before ? (a.before_arena + static_cast<std::size_t>(src_off) + a.before_field_off)
                   : nullptr;
    const bool is_inplace = has_before && (before_ring == after_ring);

    int winner = -1;
    if constexpr (!IsRagged) {
        if (a.tokens_per_seq <= 32) {
            const bool match = (lane < n) && (resolve_local_slot<Cp, CpPow2>(a, pos_fast) == slot);
            const unsigned mask = __ballot_sync(0xffffffffU, match);
            if (mask != 0U) { winner = 31 - __clz(mask); }
        } else {
            for (int base = n - 1; base >= 0; base -= 32) {
                const int t = base - lane;
                bool match  = false;
                if (t >= 0) {
                    const int s = resolve_local_slot<Cp, CpPow2>(a, __ldg(a.positions + start + t));
                    match       = (s == slot);
                }
                const unsigned mask = __ballot_sync(0xffffffffU, match);
                if (mask != 0U) {
                    winner = base - (__ffs(mask) - 1);
                    break;
                }
            }
        }
    } else {
        for (int base = n - 1; base >= 0; base -= 32) {
            const int t = base - lane;
            bool match  = false;
            if (t >= 0) {
                const int s = resolve_local_slot<Cp, CpPow2>(a, __ldg(a.positions + start + t));
                match       = (s == slot);
            }
            const unsigned mask = __ballot_sync(0xffffffffU, match);
            if (mask != 0U) {
                winner = base - (__ffs(mask) - 1);
                break;
            }
        }
    }

    std::uint8_t* dst_slot = after_ring + static_cast<std::size_t>(slot) * a.slot_bytes;
    if (winner >= 0) {
        const std::uint8_t* src_slot =
            a.temp_swa + static_cast<std::size_t>(start + winner) * a.slot_bytes;
        warp_copy_bytes(dst_slot, src_slot, a.slot_bytes, lane);
        if (a.temp_swa_scales != nullptr && lane == 0) {
            reinterpret_cast<float*>(after_ring + a.ring_scale_off)[slot] =
                a.temp_swa_scales[start + winner];
        }
    } else if (!is_inplace) {
        if (has_before) {
            const std::uint8_t* src_slot =
                before_ring + static_cast<std::size_t>(slot) * a.slot_bytes;
            warp_copy_bytes(dst_slot, src_slot, a.slot_bytes, lane);
            if (a.temp_swa_scales != nullptr && lane == 0) {
                reinterpret_cast<float*>(after_ring + a.ring_scale_off)[slot] =
                    reinterpret_cast<const float*>(before_ring + a.ring_scale_off)[slot];
            }
        } else {
            warp_zero_bytes(dst_slot, a.slot_bytes, lane);
            if (a.temp_swa_scales != nullptr && lane == 0) {
                reinterpret_cast<float*>(after_ring + a.ring_scale_off)[slot] = 0.0F;
            }
        }
    }
}

void launch_swa_commit(const Csa2SwaRingStateView& before_swa, const Csa2TempSwaBuffer& temp_swa,
                       const Tensor& positions, const Tensor* accepted_columns,
                       const Tensor* live_rows, const RaggedBatchView* ragged,
                       const Csa2SwaRingStateView& after_swa, const ExecutionView& exec,
                       const char* op_name) {
    if (!exec.valid()) { throw std::invalid_argument(std::string(op_name) + ": invalid ExecutionView"); }
    const int dev        = exec.device_id();
    const bool is_ragged = (ragged != nullptr);
    const std::int32_t num_seqs = is_ragged ? ragged->num_seqs : before_swa.state.num_seqs;
    if (num_seqs <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": num_seqs must be > 0");
    }

    common::validate_csa2_swa_ring_view(before_swa, num_seqs, dev, op_name);
    common::validate_csa2_swa_ring_view(after_swa, num_seqs, dev, op_name);
    if (before_swa.cp_rank != after_swa.cp_rank || before_swa.cp_size != after_swa.cp_size ||
        before_swa.swa_ring_slots != after_swa.swa_ring_slots ||
        before_swa.head_dim != after_swa.head_dim || before_swa.quant != after_swa.quant) {
        throw std::invalid_argument(std::string(op_name) + ": before_swa/after_swa metadata mismatch");
    }
    if (temp_swa.head_dim != before_swa.head_dim || temp_swa.quant != before_swa.quant) {
        throw std::invalid_argument(std::string(op_name) + ": temp_swa metadata mismatch with ring");
    }

    common::check_contiguous_dtype(before_swa.state.src_offsets, DType::I64,
                                   "before_swa.src_offsets", dev, op_name, false);
    common::check_contiguous_dtype(after_swa.state.dst_offsets, DType::I64,
                                   "after_swa.dst_offsets", dev, op_name, false);
    if (before_swa.state.src_offsets.ne[0] != num_seqs ||
        after_swa.state.dst_offsets.ne[0] != num_seqs) {
        throw std::invalid_argument(std::string(op_name) + ": state offsets length mismatch");
    }

    std::int32_t tokens_per_seq      = 0;
    const std::int32_t* accepted_ptr = nullptr;
    const std::int32_t* live_ptr     = nullptr;
    const std::int32_t* cu_ptr       = nullptr;

    if (is_ragged) {
        if (ragged->total_tokens < 0) {
            throw std::invalid_argument(std::string(op_name) + ": invalid ragged total_tokens");
        }
        common::check_contiguous_dtype(ragged->cu_seqlens, DType::I32, "cu_seqlens", dev, op_name,
                                       false);
        if (ragged->cu_seqlens.ne[0] != num_seqs + 1) {
            throw std::invalid_argument(std::string(op_name) + ": cu_seqlens length mismatch");
        }
        common::check_contiguous_dtype(ragged->positions, DType::I32, "positions", dev, op_name,
                                       true);
        if (ragged->positions.ne[0] != ragged->total_tokens) {
            throw std::invalid_argument(std::string(op_name) + ": ragged positions length mismatch");
        }
        common::validate_csa2_temp_swa_buffer(temp_swa, true, ragged->total_tokens, 1, dev, op_name);
        cu_ptr = static_cast<const std::int32_t*>(ragged->cu_seqlens.data);
    } else {
        tokens_per_seq = temp_swa.data.ne[1];
        common::validate_csa2_temp_swa_buffer(temp_swa, false, tokens_per_seq, num_seqs, dev,
                                              op_name);
        common::check_contiguous_dtype(positions, DType::I32, "positions", dev, op_name, true);
        if (positions.ne[0] != tokens_per_seq || positions.ne[1] != num_seqs ||
            positions.ne[2] != 1 || positions.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": batched positions must be I32 [T, B]");
        }
        if (accepted_columns != nullptr && accepted_columns->data != nullptr &&
            common::tensor_numel(*accepted_columns) > 0) {
            common::check_contiguous_dtype(*accepted_columns, DType::I32, "accepted_columns", dev,
                                           op_name, false);
            if (accepted_columns->ne[0] != num_seqs || accepted_columns->ne[1] != 1) {
                throw std::invalid_argument(std::string(op_name) + ": accepted_columns must be I32 [B]");
            }
            accepted_ptr = static_cast<const std::int32_t*>(accepted_columns->data);
        }
        if (live_rows != nullptr && live_rows->data != nullptr &&
            common::tensor_numel(*live_rows) > 0) {
            common::check_contiguous_dtype(*live_rows, DType::I32, "live_rows", dev, op_name, false);
            if (live_rows->ne[0] != num_seqs || live_rows->ne[1] != 1) {
                throw std::invalid_argument(std::string(op_name) + ": live_rows must be I32 [B]");
            }
            live_ptr = static_cast<const std::int32_t*>(live_rows->data);
        }
    }

    Csa2Geometry g{};
    g.swa_ring_slots               = before_swa.swa_ring_slots;
    const std::int32_t local_slots = g.local_swa_ring_slots(before_swa.cp_size);
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant              = before_swa.quant;
    const std::int32_t slot_bytes = static_cast<std::int32_t>(fmt.swa_code_row_bytes(before_swa.head_dim));
    const std::size_t ring_scale_off =
        fmt.swa_ring_scale_offset_bytes(before_swa.head_dim, local_slots);

    const std::size_t before_foff =
        before_swa.swa_field.offset_bytes +
        static_cast<std::size_t>(before_swa.layer_idx) * before_swa.swa_field.layer_stride_bytes;
    const std::size_t after_foff =
        after_swa.swa_field.offset_bytes +
        static_cast<std::size_t>(after_swa.layer_idx) * after_swa.swa_field.layer_stride_bytes;

    const bool cp_pow2 = std::has_single_bit(before_swa.cp_size);
    const SwaCommitArgs args{
        .before_arena     = reinterpret_cast<const std::uint8_t*>(before_swa.state.arena_base.data),
        .before_offsets   = static_cast<const std::int64_t*>(before_swa.state.src_offsets.data),
        .before_field_off = before_foff,
        .after_arena      = reinterpret_cast<std::uint8_t*>(after_swa.state.arena_base.data),
        .after_offsets    = static_cast<const std::int64_t*>(after_swa.state.dst_offsets.data),
        .after_field_off  = after_foff,
        .temp_swa         = static_cast<const std::uint8_t*>(temp_swa.data.data),
        .temp_swa_scales  = Csa2KvFormat::swa_is_planar(before_swa.quant)
                                ? static_cast<const float*>(temp_swa.scales.data)
                                : nullptr,
        .ring_scale_off   = ring_scale_off,
        .positions        = static_cast<const std::int32_t*>(is_ragged ? ragged->positions.data
                                                                       : positions.data),
        .accepted         = accepted_ptr,
        .live_rows        = live_ptr,
        .cu_seqlens       = cu_ptr,
        .num_seqs         = num_seqs,
        .tokens_per_seq   = tokens_per_seq,
        .local_slots      = local_slots,
        .slot_bytes       = slot_bytes,
        .cp_rank          = before_swa.cp_rank,
        .cp_size          = before_swa.cp_size,
        .cp_shift         = cp_pow2 ? static_cast<std::uint32_t>(std::countr_zero(before_swa.cp_size))
                                    : 0U,
        .cp_mask          = cp_pow2 ? (before_swa.cp_size - 1U) : 0U,
        .global_ring_span = before_swa.cp_size * static_cast<std::uint32_t>(local_slots),
        .cp_div           = FastDiv32::make(before_swa.cp_size),
        .slot_div         = FastDiv32::make(static_cast<std::uint32_t>(local_slots)),
        .tok_div          = FastDiv32::make(static_cast<std::uint32_t>(std::max(1, tokens_per_seq))),
    };

    auto stream   = cuda_stream_of(exec);
    const bool cp = before_swa.cp_size > 1U;

    const bool guaranteed_inplace =
        (args.before_arena == args.after_arena) && (args.before_offsets == args.after_offsets) &&
        (args.before_field_off == args.after_field_off);
    if (guaranteed_inplace && !is_ragged && tokens_per_seq > 0 && tokens_per_seq <= 64 &&
        tokens_per_seq * 2 <= local_slots) {
        const std::int32_t total_tok = num_seqs * tokens_per_seq;
        auto launch_small            = [&]<bool C, bool P>() {
            if (total_tok <= 256) {
                csa2_swa_commit_small_inplace_kernel<C, P, 1>
                    <<<static_cast<unsigned>(total_tok), 32, 0, stream>>>(args);
            } else if (total_tok <= 1024) {
                csa2_swa_commit_small_inplace_kernel<C, P, 2>
                    <<<static_cast<unsigned>((total_tok + 1) / 2), 64, 0, stream>>>(args);
            } else {
                csa2_swa_commit_small_inplace_kernel<C, P, 4>
                    <<<static_cast<unsigned>((total_tok + 3) / 4), 128, 0, stream>>>(args);
            }
        };
        if (!cp) launch_small.template operator()<false, true>();
        else if (cp_pow2) launch_small.template operator()<true, true>();
        else launch_small.template operator()<true, false>();
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const std::int64_t total_slots =
        static_cast<std::int64_t>(num_seqs) * static_cast<std::int64_t>(local_slots);
    const unsigned grid_y = static_cast<unsigned>(std::min<std::int32_t>(num_seqs, 65535));
    auto launch_gen = [&]<bool R, bool C, bool P>() {
        if (total_slots <= 512) {
            const dim3 grid(static_cast<unsigned>(local_slots), grid_y);
            csa2_swa_commit_kernel<R, C, P, 1><<<grid, 32, 0, stream>>>(args);
        } else if (total_slots <= 2048) {
            const dim3 grid(static_cast<unsigned>((local_slots + 1) / 2), grid_y);
            csa2_swa_commit_kernel<R, C, P, 2><<<grid, 64, 0, stream>>>(args);
        } else {
            const dim3 grid(static_cast<unsigned>((local_slots + 3) / 4), grid_y);
            csa2_swa_commit_kernel<R, C, P, 4><<<grid, 128, 0, stream>>>(args);
        }
    };
    if (is_ragged) {
        if (!cp) launch_gen.template operator()<true, false, true>();
        else if (cp_pow2) launch_gen.template operator()<true, true, true>();
        else launch_gen.template operator()<true, true, false>();
    } else {
        if (!cp) launch_gen.template operator()<false, false, true>();
        else if (cp_pow2) launch_gen.template operator()<false, true, true>();
        else launch_gen.template operator()<false, true, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void run_swa_commit_batched(const Csa2SwaRingStateView& before_swa,
                            const Csa2TempSwaBuffer& temp_swa, const Tensor& positions,
                            const Tensor& accepted_columns, const Tensor& live_rows,
                            const Csa2SwaRingStateView& after_swa, const ExecutionView& exec) {
    launch_swa_commit(before_swa, temp_swa, positions, &accepted_columns, &live_rows, nullptr,
                      after_swa, exec, "csa2_swa_commit(batched)");
}

void run_swa_commit_ragged(const Csa2SwaRingStateView& before_swa,
                           const Csa2TempSwaBuffer& temp_swa, const RaggedBatchView& batch,
                           const Csa2SwaRingStateView& after_swa, const ExecutionView& exec) {
    launch_swa_commit(before_swa, temp_swa, batch.positions, nullptr, nullptr, &batch, after_swa,
                      exec, "csa2_swa_commit(ragged)");
}

namespace {

struct SwaRingGatherArgs {
    const std::uint8_t* before_arena   = nullptr;
    const std::int64_t* before_offsets = nullptr;
    std::size_t before_field_off       = 0;
    std::size_t before_layer_stride    = 0;

    std::uint8_t* packed_out           = nullptr;
    const std::uint8_t* gathered_in    = nullptr;
    std::uint8_t* unpacked_out         = nullptr;
    std::int64_t* unpacked_offsets     = nullptr;

    std::size_t local_layer_bytes      = 0;
    std::size_t unpacked_seq_stride    = 0;
    std::size_t local_scale_off        = 0;
    std::size_t full_scale_off         = 0;

    std::int32_t num_seqs              = 0;
    std::uint32_t num_layers           = 1;
    std::int32_t local_slots           = 0;
    std::int32_t full_slots            = 0;
    std::int32_t code_row_bytes        = 0;
    std::uint32_t cp_size              = 1;
    std::uint32_t cp_shift             = 0;
    std::uint32_t cp_mask              = 0;
    FastDiv32 cp_div{};
    bool is_planar                     = false;
};

template <int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32) void csa2_swa_ring_pack_kernel(
    const __grid_constant__ SwaRingGatherArgs a) {
    const int warp = (WarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int slot = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    const std::uint32_t l_rel = blockIdx.z;
    if (slot >= a.local_slots || l_rel >= a.num_layers) { return; }

    const std::size_t layer_field_off =
        a.before_field_off + static_cast<std::size_t>(l_rel) * a.before_layer_stride;
    const std::size_t dst_layer_base =
        static_cast<std::size_t>(l_rel) * static_cast<std::size_t>(a.num_seqs);

    for (int seq = static_cast<int>(blockIdx.y); seq < a.num_seqs;
         seq += static_cast<int>(gridDim.y)) {
        const std::int64_t src_off = a.before_offsets[seq];
        std::uint8_t* dst_seq =
            a.packed_out + (dst_layer_base + static_cast<std::size_t>(seq)) * a.local_layer_bytes;
        std::uint8_t* dst_slot =
            dst_seq + static_cast<std::size_t>(slot) * static_cast<std::size_t>(a.code_row_bytes);
        if (src_off == static_cast<std::int64_t>(context::kInvalidByteOffset)) {
            warp_zero_bytes(dst_slot, a.code_row_bytes, lane);
            if (a.is_planar && lane == 0) {
                reinterpret_cast<float*>(dst_seq + a.local_scale_off)[slot] = 0.0F;
            }
        } else {
            const std::uint8_t* src_seq =
                a.before_arena + static_cast<std::size_t>(src_off) + layer_field_off;
            const std::uint8_t* src_slot =
                src_seq +
                static_cast<std::size_t>(slot) * static_cast<std::size_t>(a.code_row_bytes);
            warp_copy_bytes(dst_slot, src_slot, a.code_row_bytes, lane);
            if (a.is_planar && lane == 0) {
                reinterpret_cast<float*>(dst_seq + a.local_scale_off)[slot] =
                    reinterpret_cast<const float*>(src_seq + a.local_scale_off)[slot];
            }
        }
    }
}

template <bool CpPow2, int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32) void csa2_swa_ring_unpack_interleave_kernel(
    const __grid_constant__ SwaRingGatherArgs a) {
    const int warp            = (WarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane            = static_cast<int>(threadIdx.x & 31U);
    const int fslot           = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    const std::uint32_t l_rel = blockIdx.z;
    if (fslot >= a.full_slots || l_rel >= a.num_layers) { return; }

    std::uint32_t s = 0U;
    std::uint32_t r = 0U;
    if constexpr (CpPow2) {
        s = static_cast<std::uint32_t>(fslot) >> a.cp_shift;
        r = static_cast<std::uint32_t>(fslot) & a.cp_mask;
    } else {
        a.cp_div.divmod(static_cast<std::uint32_t>(fslot), s, r);
    }

    for (int seq = static_cast<int>(blockIdx.y); seq < a.num_seqs;
         seq += static_cast<int>(gridDim.y)) {
        const std::int64_t src_off = a.before_offsets[seq];
        const bool inert =
            (src_off == static_cast<std::int64_t>(context::kInvalidByteOffset));
        if (fslot == 0 && l_rel == 0U && lane == 0) {
            a.unpacked_offsets[seq] =
                inert ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                      : static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(a.num_layers) *
                            static_cast<std::int64_t>(a.unpacked_seq_stride);
        }
        if (inert) { continue; }

        const std::size_t peer_seq_idx =
            (static_cast<std::size_t>(r) * static_cast<std::size_t>(a.num_layers) +
             static_cast<std::size_t>(l_rel)) *
                static_cast<std::size_t>(a.num_seqs) +
            static_cast<std::size_t>(seq);
        const std::uint8_t* src_seq = a.gathered_in + peer_seq_idx * a.local_layer_bytes;
        std::uint8_t* dst_seq =
            a.unpacked_out +
            (static_cast<std::size_t>(seq) * static_cast<std::size_t>(a.num_layers) +
             static_cast<std::size_t>(l_rel)) *
                a.unpacked_seq_stride;
        warp_copy_bytes(
            dst_seq + static_cast<std::size_t>(fslot) * static_cast<std::size_t>(a.code_row_bytes),
            src_seq + static_cast<std::size_t>(s) * static_cast<std::size_t>(a.code_row_bytes),
            a.code_row_bytes, lane);
        if (a.is_planar && lane == 0) {
            reinterpret_cast<float*>(dst_seq + a.full_scale_off)[fslot] =
                reinterpret_cast<const float*>(src_seq + a.local_scale_off)[s];
        }
    }
}

} // namespace

void run_swa_ring_pack(const Csa2SwaRingStateView& before_swa, Tensor& packed_out,
                       const ExecutionView& exec, std::uint32_t num_layers) {
    constexpr const char* kOp = "csa2_swa_ring_pack";
    if (!exec.valid()) { throw std::invalid_argument(std::string(kOp) + ": invalid ExecutionView"); }
    if (num_layers == 0U || before_swa.layer_idx + num_layers > before_swa.swa_field.layers) {
        throw std::invalid_argument(std::string(kOp) + ": invalid num_layers range");
    }
    const int dev             = exec.device_id();
    const std::int32_t B      = before_swa.state.num_seqs;
    common::validate_csa2_swa_ring_view(before_swa, B, dev, kOp);
    common::check_contiguous_dtype(before_swa.state.src_offsets, DType::I64,
                                   "before_swa.src_offsets", dev, kOp, false);
    if (before_swa.state.src_offsets.ne[0] != B) {
        throw std::invalid_argument(std::string(kOp) + ": before_swa.src_offsets length mismatch");
    }

    Csa2Geometry g{};
    g.head_dim                     = before_swa.head_dim;
    g.swa_ring_slots               = before_swa.swa_ring_slots;
    const std::int32_t local_slots = g.local_swa_ring_slots(before_swa.cp_size);
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant                    = before_swa.quant;
    const std::size_t local_layer_bytes = fmt.swa_layer_bytes(before_swa.head_dim, local_slots);
    const std::int32_t code_row_bytes =
        static_cast<std::int32_t>(fmt.swa_code_row_bytes(before_swa.head_dim));
    const bool is_planar = Csa2KvFormat::swa_is_planar(before_swa.quant);

    common::check_contiguous_dtype(packed_out, DType::U8, "packed_out", dev, kOp, false);
    if (static_cast<std::size_t>(packed_out.ne[0]) != local_layer_bytes ||
        packed_out.ne[1] != B || packed_out.ne[2] != static_cast<std::int32_t>(num_layers) ||
        packed_out.ne[3] != 1) {
        throw std::invalid_argument(
            std::string(kOp) + ": packed_out must be U8 [local_layer_bytes, B, num_layers]");
    }

    SwaRingGatherArgs args{};
    args.before_arena        = reinterpret_cast<const std::uint8_t*>(before_swa.state.arena_base.data);
    args.before_offsets      = static_cast<const std::int64_t*>(before_swa.state.src_offsets.data);
    args.before_field_off    = before_swa.swa_field.offset_bytes +
                               static_cast<std::size_t>(before_swa.layer_idx) *
                                   before_swa.swa_field.layer_stride_bytes;
    args.before_layer_stride = before_swa.swa_field.layer_stride_bytes;
    args.packed_out          = static_cast<std::uint8_t*>(packed_out.data);
    args.local_layer_bytes   = local_layer_bytes;
    args.local_scale_off =
        is_planar ? fmt.swa_ring_scale_offset_bytes(before_swa.head_dim, local_slots) : 0U;
    args.num_seqs       = B;
    args.num_layers     = num_layers;
    args.local_slots    = local_slots;
    args.code_row_bytes = code_row_bytes;
    args.is_planar      = is_planar;

    auto stream              = cuda_stream_of(exec);
    const unsigned grid_y    = static_cast<unsigned>(std::min<std::int32_t>(B, 65535));
    const unsigned grid_z    = static_cast<unsigned>(num_layers);
    const std::int64_t total = static_cast<std::int64_t>(B) * static_cast<std::int64_t>(local_slots) *
                               static_cast<std::int64_t>(num_layers);
    if (total <= 512) {
        csa2_swa_ring_pack_kernel<1>
            <<<dim3(static_cast<unsigned>(local_slots), grid_y, grid_z), 32, 0, stream>>>(args);
    } else if (total <= 2048) {
        csa2_swa_ring_pack_kernel<2>
            <<<dim3(static_cast<unsigned>((local_slots + 1) / 2), grid_y, grid_z), 64, 0, stream>>>(
                args);
    } else {
        csa2_swa_ring_pack_kernel<4>
            <<<dim3(static_cast<unsigned>((local_slots + 3) / 4), grid_y, grid_z), 128, 0,
               stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

void run_swa_ring_unpack_interleave(const Tensor& gathered_packed,
                                    const Csa2SwaRingStateView& before_swa,
                                    std::size_t unpacked_seq_stride_bytes,
                                    Tensor& unpacked_rings_out,
                                    Tensor& unpacked_offsets_out,
                                    const ExecutionView& exec, std::uint32_t num_layers) {
    constexpr const char* kOp = "csa2_swa_ring_unpack_interleave";
    if (!exec.valid()) { throw std::invalid_argument(std::string(kOp) + ": invalid ExecutionView"); }
    if (num_layers == 0U || before_swa.layer_idx + num_layers > before_swa.swa_field.layers) {
        throw std::invalid_argument(std::string(kOp) + ": invalid num_layers range");
    }
    const int dev             = exec.device_id();
    const std::int32_t B      = before_swa.state.num_seqs;
    common::validate_csa2_swa_ring_view(before_swa, B, dev, kOp);
    common::check_contiguous_dtype(before_swa.state.src_offsets, DType::I64,
                                   "before_swa.src_offsets", dev, kOp, false);
    if (before_swa.state.src_offsets.ne[0] != B) {
        throw std::invalid_argument(std::string(kOp) + ": before_swa.src_offsets length mismatch");
    }

    Csa2Geometry g{};
    g.head_dim                     = before_swa.head_dim;
    g.swa_ring_slots               = before_swa.swa_ring_slots;
    const std::uint32_t cp         = before_swa.cp_size;
    const std::int32_t local_slots = g.local_swa_ring_slots(cp);
    const std::int32_t full_slots  = static_cast<std::int32_t>(cp) * local_slots;
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant                    = before_swa.quant;
    const std::size_t local_layer_bytes = fmt.swa_layer_bytes(before_swa.head_dim, local_slots);
    const std::size_t full_layer_bytes  = fmt.swa_layer_bytes(before_swa.head_dim, full_slots);
    const std::int32_t code_row_bytes =
        static_cast<std::int32_t>(fmt.swa_code_row_bytes(before_swa.head_dim));
    const bool is_planar = Csa2KvFormat::swa_is_planar(before_swa.quant);

    if (unpacked_seq_stride_bytes < full_layer_bytes || (unpacked_seq_stride_bytes & 15U) != 0U) {
        throw std::invalid_argument(
            std::string(kOp) +
            ": unpacked_seq_stride_bytes must be >= full_layer_bytes and 16-byte aligned");
    }
    common::check_contiguous_dtype(gathered_packed, DType::U8, "gathered_packed", dev, kOp, false);
    const bool gathered_ok =
        (num_layers == 1U)
            ? (static_cast<std::size_t>(gathered_packed.ne[0]) == local_layer_bytes &&
               gathered_packed.ne[1] == B &&
               gathered_packed.ne[2] == static_cast<std::int32_t>(cp) &&
               gathered_packed.ne[3] == 1)
            : (static_cast<std::size_t>(gathered_packed.ne[0]) == local_layer_bytes &&
               gathered_packed.ne[1] == B &&
               gathered_packed.ne[2] == static_cast<std::int32_t>(num_layers) &&
               gathered_packed.ne[3] == static_cast<std::int32_t>(cp));
    if (!gathered_ok) {
        throw std::invalid_argument(
            std::string(kOp) +
            ": gathered_packed must be U8 [local_layer_bytes, B, (num_layers,) cp_size]");
    }
    common::check_contiguous_dtype(unpacked_rings_out, DType::U8, "unpacked_rings_out", dev, kOp,
                                   false);
    const bool unpacked_ok =
        (num_layers == 1U)
            ? (static_cast<std::size_t>(unpacked_rings_out.ne[0]) == unpacked_seq_stride_bytes &&
               unpacked_rings_out.ne[1] == B && unpacked_rings_out.ne[2] == 1 &&
               unpacked_rings_out.ne[3] == 1)
            : (static_cast<std::size_t>(unpacked_rings_out.ne[0]) == unpacked_seq_stride_bytes &&
               unpacked_rings_out.ne[1] == static_cast<std::int32_t>(num_layers) &&
               unpacked_rings_out.ne[2] == B && unpacked_rings_out.ne[3] == 1);
    if (!unpacked_ok) {
        throw std::invalid_argument(
            std::string(kOp) +
            ": unpacked_rings_out must be U8 [unpacked_seq_stride_bytes, (num_layers,) B]");
    }
    common::check_contiguous_dtype(unpacked_offsets_out, DType::I64, "unpacked_offsets_out", dev,
                                   kOp, false);
    if (unpacked_offsets_out.ne[0] != B || unpacked_offsets_out.ne[1] != 1 ||
        unpacked_offsets_out.ne[2] != 1 || unpacked_offsets_out.ne[3] != 1) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": unpacked_offsets_out must be I64 [B]");
    }

    const bool cp_pow2 = std::has_single_bit(cp);
    SwaRingGatherArgs args{};
    args.before_offsets      = static_cast<const std::int64_t*>(before_swa.state.src_offsets.data);
    args.gathered_in         = static_cast<const std::uint8_t*>(gathered_packed.data);
    args.unpacked_out        = static_cast<std::uint8_t*>(unpacked_rings_out.data);
    args.unpacked_offsets    = static_cast<std::int64_t*>(unpacked_offsets_out.data);
    args.local_layer_bytes   = local_layer_bytes;
    args.unpacked_seq_stride = unpacked_seq_stride_bytes;
    args.local_scale_off =
        is_planar ? fmt.swa_ring_scale_offset_bytes(before_swa.head_dim, local_slots) : 0U;
    args.full_scale_off =
        is_planar ? fmt.swa_ring_scale_offset_bytes(before_swa.head_dim, full_slots) : 0U;
    args.num_seqs       = B;
    args.num_layers     = num_layers;
    args.local_slots    = local_slots;
    args.full_slots     = full_slots;
    args.code_row_bytes = code_row_bytes;
    args.cp_size        = cp;
    args.cp_shift       = cp_pow2 ? static_cast<std::uint32_t>(std::countr_zero(cp)) : 0U;
    args.cp_mask        = cp_pow2 ? (cp - 1U) : 0U;
    args.cp_div         = FastDiv32::make(cp);
    args.is_planar      = is_planar;

    auto stream              = cuda_stream_of(exec);
    const unsigned grid_y    = static_cast<unsigned>(std::min<std::int32_t>(B, 65535));
    const unsigned grid_z    = static_cast<unsigned>(num_layers);
    const std::int64_t total = static_cast<std::int64_t>(B) * static_cast<std::int64_t>(full_slots) *
                               static_cast<std::int64_t>(num_layers);
    auto launch = [&]<bool P>() {
        if (total <= 512) {
            csa2_swa_ring_unpack_interleave_kernel<P, 1>
                <<<dim3(static_cast<unsigned>(full_slots), grid_y, grid_z), 32, 0, stream>>>(args);
        } else if (total <= 2048) {
            csa2_swa_ring_unpack_interleave_kernel<P, 2>
                <<<dim3(static_cast<unsigned>((full_slots + 1) / 2), grid_y, grid_z), 64, 0,
                   stream>>>(args);
        } else {
            csa2_swa_ring_unpack_interleave_kernel<P, 4>
                <<<dim3(static_cast<unsigned>((full_slots + 3) / 4), grid_y, grid_z), 128, 0,
                   stream>>>(args);
        }
    };
    if (cp_pow2) launch.template operator()<true>();
    else launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __host__ __forceinline__ int seq_global_pages_for(int end_pos, int ratio,
                                                             std::uint32_t spp) {
    if (end_pos <= 0 || ratio <= 0 || spp == 0U) { return 0; }
    const std::uint32_t slots =
        static_cast<std::uint32_t>(end_pos) / static_cast<std::uint32_t>(ratio);
    return static_cast<int>((slots + spp - 1U) / spp);
}

__device__ __forceinline__ void block_copy_bytes_256(std::uint8_t* dst, const std::uint8_t* src,
                                                     std::size_t bytes) {
    const int tid = static_cast<int>(threadIdx.x);
    if ((bytes & 15U) == 0U && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U) {
        const std::size_t n16 = bytes >> 4;
        auto* d16             = reinterpret_cast<uint4*>(dst);
        const auto* s16       = reinterpret_cast<const uint4*>(src);
        for (std::size_t i = static_cast<std::size_t>(tid); i < n16; i += 256U) {
            d16[i] = load_u4_ro(s16 + i);
        }
    } else if ((bytes & 3U) == 0U && (reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U &&
               (reinterpret_cast<std::uintptr_t>(src) & 3U) == 0U) {
        const std::size_t n4 = bytes >> 2;
        auto* d4             = reinterpret_cast<std::uint32_t*>(dst);
        const auto* s4       = reinterpret_cast<const std::uint32_t*>(src);
        for (std::size_t i = static_cast<std::size_t>(tid); i < n4; i += 256U) {
            d4[i] = load_u32_ro(s4 + i);
        }
    } else {
        for (std::size_t i = static_cast<std::size_t>(tid); i < bytes; i += 256U) {
            dst[i] = src[i];
        }
    }
}

__device__ __forceinline__ void block_zero_bytes_256(std::uint8_t* dst, std::size_t bytes) {
    const int tid = static_cast<int>(threadIdx.x);
    if ((bytes & 15U) == 0U && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
        const std::size_t n16 = bytes >> 4;
        auto* d16             = reinterpret_cast<uint4*>(dst);
        for (std::size_t i = static_cast<std::size_t>(tid); i < n16; i += 256U) {
            d16[i] = make_uint4(0U, 0U, 0U, 0U);
        }
    } else {
        for (std::size_t i = static_cast<std::size_t>(tid); i < bytes; i += 256U) { dst[i] = 0U; }
    }
}

struct CompKvPackArgs {
    const std::uint8_t* comp_arena   = nullptr;
    const std::int32_t* page_table   = nullptr;
    const std::int32_t* table_rows   = nullptr;
    const std::int32_t* seq_end_pos  = nullptr;
    std::uint8_t* packed_out         = nullptr;

    std::size_t src_code_off         = 0;
    std::size_t src_scale_off        = 0;
    std::size_t dst_scale_off        = 0;
    std::size_t code_bytes           = 0;
    std::size_t scale_bytes          = 0;
    std::size_t page_kv_stride       = 0;

    std::int32_t num_seqs            = 0;
    std::int32_t total_local_pages   = 0;
    std::int32_t compress_ratio      = 2;
    std::uint32_t spp                = 32;
    std::uint32_t max_pages          = 0;
    std::uint32_t swa_blocks         = 0;
    std::uint32_t cp_rank            = 0;
    std::uint32_t cp_size            = 1;
};

__global__ __launch_bounds__(256) void csa2_comp_kv_pack_kernel(
    const __grid_constant__ CompKvPackArgs a) {
    const int flat_lp = static_cast<int>(blockIdx.x);
    if (flat_lp >= a.total_local_pages) { return; }

    __shared__ int sh_seq;
    __shared__ int sh_lp;
    __shared__ int sh_gp_cnt;
    if (threadIdx.x == 0) {
        int found_seq = -1;
        int found_lp  = 0;
        int found_gp  = 0;
        int cursor    = 0;
        for (int b = 0; b < a.num_seqs; ++b) {
            const int gp_b = seq_global_pages_for(a.seq_end_pos[b], a.compress_ratio, a.spp);
            const int lp_b =
                (gp_b + static_cast<int>(a.cp_size) - 1) / static_cast<int>(a.cp_size);
            if (flat_lp < cursor + lp_b) {
                found_seq = b;
                found_lp  = flat_lp - cursor;
                found_gp  = gp_b;
                break;
            }
            cursor += lp_b;
        }
        sh_seq    = found_seq;
        sh_lp     = found_lp;
        sh_gp_cnt = found_gp;
    }
    __syncthreads();

    std::uint8_t* dst_page =
        a.packed_out + static_cast<std::size_t>(flat_lp) * a.page_kv_stride;
    const int seq = sh_seq;
    const int lp  = sh_lp;
    if (seq < 0) {
        block_zero_bytes_256(dst_page, a.code_bytes);
        if (a.scale_bytes > 0U) { block_zero_bytes_256(dst_page + a.dst_scale_off, a.scale_bytes); }
        return;
    }
    const std::uint32_t gp = static_cast<std::uint32_t>(lp) * a.cp_size + a.cp_rank;
    std::uint32_t phys_lp  = static_cast<std::uint32_t>(lp);
    if (a.swa_blocks > 0U) { phys_lp %= a.swa_blocks; }
    if (gp >= static_cast<std::uint32_t>(sh_gp_cnt) || phys_lp >= a.max_pages) {
        block_zero_bytes_256(dst_page, a.code_bytes);
        if (a.scale_bytes > 0U) { block_zero_bytes_256(dst_page + a.dst_scale_off, a.scale_bytes); }
        return;
    }
    const int tr = a.table_rows[seq];
    const std::uint32_t raw_off = static_cast<std::uint32_t>(
        a.page_table[static_cast<std::int64_t>(tr) * a.max_pages + phys_lp]);
    if (raw_off == context::PageOffset256::kInvalidRaw) {
        block_zero_bytes_256(dst_page, a.code_bytes);
        if (a.scale_bytes > 0U) { block_zero_bytes_256(dst_page + a.dst_scale_off, a.scale_bytes); }
        return;
    }
    const std::uint8_t* src_page = a.comp_arena + (static_cast<std::uint64_t>(raw_off) << 8);
    block_copy_bytes_256(dst_page, src_page + a.src_code_off, a.code_bytes);
    if (a.scale_bytes > 0U) {
        block_copy_bytes_256(dst_page + a.dst_scale_off, src_page + a.src_scale_off, a.scale_bytes);
    }
}

struct CompKvBuildPtArgs {
    const std::int32_t* seq_end_pos  = nullptr;
    std::int32_t* page_table_out     = nullptr;
    std::int32_t* table_rows_out     = nullptr;
    std::size_t page_kv_stride_256   = 0;
    std::int32_t num_seqs            = 0;
    std::int32_t max_full_pages      = 0;
    std::int32_t total_local_pages   = 0;
    std::int32_t compress_ratio      = 2;
    std::uint32_t spp                = 32;
    std::uint32_t cp_size            = 1;
    std::uint32_t cp_shift           = 0;
    std::uint32_t cp_mask            = 0;
    FastDiv32 cp_div{};
};

template <bool CpPow2>
__global__ __launch_bounds__(256) void csa2_comp_kv_build_pt_kernel(
    const __grid_constant__ CompKvBuildPtArgs a) {
    const int seq = static_cast<int>(blockIdx.y);
    const int gp  = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (seq >= a.num_seqs) { return; }

    __shared__ int sh_base;
    __shared__ int sh_gp_cnt;
    if (threadIdx.x == 0) {
        int base = 0;
        for (int b = 0; b < seq; ++b) {
            const int gp_b = seq_global_pages_for(a.seq_end_pos[b], a.compress_ratio, a.spp);
            base += (gp_b + static_cast<int>(a.cp_size) - 1) / static_cast<int>(a.cp_size);
        }
        sh_base   = base;
        sh_gp_cnt = seq_global_pages_for(a.seq_end_pos[seq], a.compress_ratio, a.spp);
        if (blockIdx.x == 0) { a.table_rows_out[seq] = seq; }
    }
    __syncthreads();

    if (gp >= a.max_full_pages) { return; }
    std::int32_t* row =
        a.page_table_out + static_cast<std::int64_t>(seq) * a.max_full_pages;
    if (gp >= sh_gp_cnt) {
        row[gp] = static_cast<std::int32_t>(context::PageOffset256::kInvalidRaw);
        return;
    }
    std::uint32_t lp = 0U;
    std::uint32_t r  = 0U;
    if constexpr (CpPow2) {
        lp = static_cast<std::uint32_t>(gp) >> a.cp_shift;
        r  = static_cast<std::uint32_t>(gp) & a.cp_mask;
    } else {
        a.cp_div.divmod(static_cast<std::uint32_t>(gp), lp, r);
    }
    const std::uint64_t flat_page =
        static_cast<std::uint64_t>(r) * static_cast<std::uint64_t>(a.total_local_pages) +
        static_cast<std::uint64_t>(sh_base + static_cast<int>(lp));
    row[gp] = static_cast<std::int32_t>(flat_page * a.page_kv_stride_256);
}

} // namespace

void run_comp_kv_pack(const Csa2CompressedTrackBinding& src_track, const Csa2KvFormat& kv_format,
                      std::int32_t head_dim, std::int32_t compress_ratio,
                      const Tensor& table_rows, const Tensor& seq_end_positions,
                      Tensor& packed_out, const ExecutionView& exec) {
    constexpr const char* kOp = "csa2_comp_kv_pack";
    if (!exec.valid()) { throw std::invalid_argument(std::string(kOp) + ": invalid ExecutionView"); }
    const int dev = exec.device_id();
    const auto& tr = src_track.track;
    const auto& p_ik = tr.planes[src_track.plane_base + 2];
    common::validate_csa2_compressed_track(src_track, kv_format, head_dim,
                                           static_cast<std::int32_t>(p_ik.leading_extent),
                                           compress_ratio, dev, kOp);
    common::check_contiguous_dtype(table_rows, DType::I32, "table_rows", dev, kOp, false);
    common::check_contiguous_dtype(seq_end_positions, DType::I32, "seq_end_positions", dev, kOp,
                                   false);
    const std::int32_t B = table_rows.ne[0];
    if (B <= 0 || table_rows.ne[1] != 1 || seq_end_positions.ne[0] != B ||
        seq_end_positions.ne[1] != 1) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": table_rows and seq_end_positions must be I32 [B]");
    }
    const std::uint32_t spp =
        tr.block_tokens / static_cast<std::uint32_t>(compress_ratio);
    const std::size_t code_bytes =
        static_cast<std::size_t>(spp) * kv_format.compressed_kv_code_row_bytes(head_dim);
    const std::size_t scale_bytes =
        static_cast<std::size_t>(spp) * kv_format.compressed_kv_scale_row_bytes(head_dim);
    const std::size_t dst_scale_off =
        kv_format.compressed_kv_only_scale_offset(head_dim, compress_ratio);
    const std::size_t page_kv_stride =
        kv_format.compressed_kv_only_page_stride(head_dim, compress_ratio);

    common::check_contiguous_dtype(packed_out, DType::U8, "packed_out", dev, kOp, true);
    const std::int32_t total_local_pages = packed_out.ne[1];
    if (static_cast<std::size_t>(packed_out.ne[0]) != page_kv_stride || total_local_pages < 0 ||
        packed_out.ne[2] != 1 || packed_out.ne[3] != 1) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": packed_out must be U8 [page_kv_stride, total_local_pages]");
    }
    if (total_local_pages == 0) { return; }

    const auto& p_kv  = tr.planes[src_track.plane_base + 0];
    const auto& p_kvs = tr.planes[src_track.plane_base + 1];
    CompKvPackArgs args{};
    args.comp_arena        = reinterpret_cast<const std::uint8_t*>(tr.arena_base.data);
    args.page_table        = static_cast<const std::int32_t*>(tr.page_table.data);
    args.table_rows        = static_cast<const std::int32_t*>(table_rows.data);
    args.seq_end_pos       = static_cast<const std::int32_t*>(seq_end_positions.data);
    args.packed_out        = static_cast<std::uint8_t*>(packed_out.data);
    args.src_code_off      = p_kv.offset_bytes +
                             static_cast<std::size_t>(src_track.layer_idx) * p_kv.layer_stride_bytes;
    args.src_scale_off     = p_kvs.offset_bytes +
                             static_cast<std::size_t>(src_track.layer_idx) * p_kvs.layer_stride_bytes;
    args.dst_scale_off     = dst_scale_off;
    args.code_bytes        = code_bytes;
    args.scale_bytes       = scale_bytes;
    args.page_kv_stride    = page_kv_stride;
    args.num_seqs          = B;
    args.total_local_pages = total_local_pages;
    args.compress_ratio    = compress_ratio;
    args.spp               = spp;
    args.max_pages         = tr.max_pages_per_seq;
    args.swa_blocks        = tr.sliding_window_blocks;
    args.cp_rank           = tr.cp_rank;
    args.cp_size           = tr.cp_size;

    csa2_comp_kv_pack_kernel<<<static_cast<unsigned>(total_local_pages), 256, 0,
                               cuda_stream_of(exec)>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void run_comp_kv_build_page_table(const Tensor& seq_end_positions, std::int32_t compress_ratio,
                                  std::uint32_t page_tokens, std::size_t page_kv_stride,
                                  std::int32_t total_local_pages, std::uint32_t cp_size,
                                  Tensor& gathered_page_table_out,
                                  Tensor& gathered_table_rows_out, const ExecutionView& exec) {
    constexpr const char* kOp = "csa2_comp_kv_build_page_table";
    if (!exec.valid()) { throw std::invalid_argument(std::string(kOp) + ": invalid ExecutionView"); }
    const int dev = exec.device_id();
    if (compress_ratio <= 0 || page_tokens == 0U ||
        (page_tokens % static_cast<std::uint32_t>(compress_ratio)) != 0U ||
        page_kv_stride == 0U || (page_kv_stride & 255U) != 0U || cp_size == 0U ||
        total_local_pages < 0) {
        throw std::invalid_argument(std::string(kOp) + ": invalid page geometry");
    }
    common::check_contiguous_dtype(seq_end_positions, DType::I32, "seq_end_positions", dev, kOp,
                                   false);
    common::check_contiguous_dtype(gathered_page_table_out, DType::I32, "gathered_page_table_out",
                                   dev, kOp, false);
    common::check_contiguous_dtype(gathered_table_rows_out, DType::I32, "gathered_table_rows_out",
                                   dev, kOp, false);
    const std::int32_t B              = seq_end_positions.ne[0];
    const std::int32_t max_full_pages = gathered_page_table_out.ne[0];
    if (B <= 0 || seq_end_positions.ne[1] != 1 || max_full_pages <= 0 ||
        gathered_page_table_out.ne[1] != B || gathered_page_table_out.ne[2] != 1 ||
        gathered_table_rows_out.ne[0] != B || gathered_table_rows_out.ne[1] != 1) {
        throw std::invalid_argument(std::string(kOp) + ": output tensor shape mismatch");
    }

    const bool cp_pow2 = std::has_single_bit(cp_size);
    CompKvBuildPtArgs args{};
    args.seq_end_pos        = static_cast<const std::int32_t*>(seq_end_positions.data);
    args.page_table_out     = static_cast<std::int32_t*>(gathered_page_table_out.data);
    args.table_rows_out     = static_cast<std::int32_t*>(gathered_table_rows_out.data);
    args.page_kv_stride_256 = page_kv_stride >> 8;
    args.num_seqs           = B;
    args.max_full_pages     = max_full_pages;
    args.total_local_pages  = total_local_pages;
    args.compress_ratio     = compress_ratio;
    args.spp                = page_tokens / static_cast<std::uint32_t>(compress_ratio);
    args.cp_size            = cp_size;
    args.cp_shift           = cp_pow2 ? static_cast<std::uint32_t>(std::countr_zero(cp_size)) : 0U;
    args.cp_mask            = cp_pow2 ? (cp_size - 1U) : 0U;
    args.cp_div             = FastDiv32::make(cp_size);

    const dim3 grid(static_cast<unsigned>((max_full_pages + 255) / 256), static_cast<unsigned>(B));
    auto stream = cuda_stream_of(exec);
    if (cp_pow2) {
        csa2_comp_kv_build_pt_kernel<true><<<grid, 256, 0, stream>>>(args);
    } else {
        csa2_comp_kv_build_pt_kernel<false><<<grid, 256, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {

struct CompKvSparsePackArgs {
    const std::uint8_t* comp_arena   = nullptr;
    const std::int32_t* page_table   = nullptr;
    const std::int32_t* table_rows   = nullptr;
    const std::int32_t* slot_ids     = nullptr;
    const std::int32_t* slot_counts  = nullptr;

    std::uint8_t* packed_out         = nullptr;
    std::int32_t* remapped_slot_ids  = nullptr;
    std::int32_t* page_table_out     = nullptr;
    std::int32_t* table_rows_out     = nullptr;

    std::size_t src_code_off         = 0;
    std::size_t src_scale_off        = 0;
    std::size_t dst_scale_off        = 0;
    std::size_t page_kv_stride       = 0;
    std::size_t page_kv_stride_256   = 0;

    std::int32_t code_row_bytes      = 0;
    std::int32_t scale_row_bytes     = 0;
    std::int32_t batch_size          = 0;
    std::int32_t width               = 0;
    std::int32_t top_k               = 0;
    std::int32_t pages_per_tok       = 0;
    std::int32_t total_pages         = 0;
    std::uint32_t spp                = 32;
    std::uint32_t spp_shift          = 5;
    std::uint32_t max_pages          = 0;
    std::uint32_t swa_blocks         = 0;
    std::uint32_t cp_rank            = 0;
    std::uint32_t cp_size            = 1;
    std::uint32_t cp_shift           = 0;
    std::uint32_t cp_mask            = 0;
    FastDiv32 cp_div{};
};

template <bool CpPow2>
__global__ __launch_bounds__(256) void csa2_comp_kv_pack_sparse_kernel(
    const __grid_constant__ CompKvSparsePackArgs a) {
    const int flat_p = static_cast<int>(blockIdx.x);
    if (flat_p >= a.total_pages) { return; }

    const int q       = flat_p / a.pages_per_tok;
    const int p_local = flat_p - q * a.pages_per_tok;
    const int b       = q / a.width;
    const int w       = q - b * a.width;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        a.page_table_out[static_cast<std::int64_t>(b) * (a.width * a.pages_per_tok) +
                         w * a.pages_per_tok + p_local] =
            static_cast<std::int32_t>(static_cast<std::size_t>(flat_p) * a.page_kv_stride_256);
        if (w == 0 && p_local == 0) { a.table_rows_out[b] = b; }
    }

    const int c  = a.slot_counts[q];
    const int tr = a.table_rows[b];
    std::uint8_t* dst_page =
        a.packed_out + static_cast<std::size_t>(flat_p) * a.page_kv_stride;

    const std::size_t code_end =
        static_cast<std::size_t>(a.spp) * static_cast<std::size_t>(a.code_row_bytes);
    if (a.dst_scale_off > code_end) {
        block_zero_bytes_256(dst_page + code_end, a.dst_scale_off - code_end);
    }
    const std::size_t scale_end =
        a.dst_scale_off +
        static_cast<std::size_t>(a.spp) * static_cast<std::size_t>(a.scale_row_bytes);
    if (a.page_kv_stride > scale_end) {
        block_zero_bytes_256(dst_page + scale_end, a.page_kv_stride - scale_end);
    }

    const std::int64_t q_slot_base = static_cast<std::int64_t>(q) * a.top_k;
    for (int ip_local = warp; ip_local < static_cast<int>(a.spp); ip_local += 8) {
        const int j  = p_local * static_cast<int>(a.spp) + ip_local;
        const int sl = (j < c) ? a.slot_ids[q_slot_base + j] : -1;
        if (lane == 0) {
            a.remapped_slot_ids[q_slot_base + j] = (sl >= 0) ? (w * a.top_k + j) : -1;
        }

        bool copy_local       = false;
        std::uint32_t raw_off = context::PageOffset256::kInvalidRaw;
        std::uint32_t src_ip  = 0U;
        if (sl >= 0 && tr >= 0) {
            const std::uint32_t uslot = static_cast<std::uint32_t>(sl);
            const std::uint32_t gp    = uslot >> a.spp_shift;
            src_ip                    = uslot & (a.spp - 1U);
            std::uint32_t lp          = 0U;
            std::uint32_t owner       = 0U;
            if constexpr (CpPow2) {
                lp    = gp >> a.cp_shift;
                owner = gp & a.cp_mask;
            } else {
                a.cp_div.divmod(gp, lp, owner);
            }
            if (owner == a.cp_rank) {
                if (a.swa_blocks > 0U) { lp %= a.swa_blocks; }
                if (lp < a.max_pages) {
                    raw_off = static_cast<std::uint32_t>(
                        a.page_table[static_cast<std::int64_t>(tr) * a.max_pages + lp]);
                    copy_local = (raw_off != context::PageOffset256::kInvalidRaw);
                }
            }
        }

        std::uint8_t* dst_code =
            dst_page + static_cast<std::size_t>(ip_local) * static_cast<std::size_t>(a.code_row_bytes);
        std::uint8_t* dst_scale =
            dst_page + a.dst_scale_off +
            static_cast<std::size_t>(ip_local) * static_cast<std::size_t>(a.scale_row_bytes);
        if (copy_local) {
            const std::uint8_t* src_page =
                a.comp_arena + (static_cast<std::uint64_t>(raw_off) << 8);
            warp_copy_bytes(dst_code,
                            src_page + a.src_code_off +
                                static_cast<std::size_t>(src_ip) *
                                    static_cast<std::size_t>(a.code_row_bytes),
                            a.code_row_bytes, lane);
            if (a.scale_row_bytes > 0) {
                warp_copy_bytes(dst_scale,
                                src_page + a.src_scale_off +
                                    static_cast<std::size_t>(src_ip) *
                                        static_cast<std::size_t>(a.scale_row_bytes),
                                a.scale_row_bytes, lane);
            }
        } else {
            warp_zero_bytes(dst_code, a.code_row_bytes, lane);
            if (a.scale_row_bytes > 0) { warp_zero_bytes(dst_scale, a.scale_row_bytes, lane); }
        }
    }
}

} // namespace

void run_comp_kv_pack_sparse(const Csa2CompressedTrackBinding& src_track,
                             const Csa2KvFormat& kv_format, std::int32_t head_dim,
                             std::int32_t compress_ratio, const Tensor& table_rows,
                             const Tensor& slot_ids, const Tensor& slot_counts,
                             std::int32_t batch_size, std::int32_t width, Tensor& packed_out,
                             Tensor& remapped_slot_ids_out, Tensor& gathered_page_table_out,
                             Tensor& gathered_table_rows_out, const ExecutionView& exec) {
    constexpr const char* kOp = "csa2_comp_kv_pack_sparse";
    if (!exec.valid()) { throw std::invalid_argument(std::string(kOp) + ": invalid ExecutionView"); }
    const int dev  = exec.device_id();
    const auto& tr = src_track.track;
    const auto& p_ik = tr.planes[src_track.plane_base + 2];
    common::validate_csa2_compressed_track(src_track, kv_format, head_dim,
                                           static_cast<std::int32_t>(p_ik.leading_extent),
                                           compress_ratio, dev, kOp);
    if (batch_size <= 0 || width <= 0 || compress_ratio <= 0 ||
        (tr.block_tokens % static_cast<std::uint32_t>(compress_ratio)) != 0U) {
        throw std::invalid_argument(std::string(kOp) + ": invalid batch/width/ratio");
    }
    const std::uint32_t spp = tr.block_tokens / static_cast<std::uint32_t>(compress_ratio);
    if (!std::has_single_bit(spp)) {
        throw std::invalid_argument(std::string(kOp) + ": slots_per_page must be power of two");
    }
    common::check_contiguous_dtype(table_rows, DType::I32, "table_rows", dev, kOp, false);
    common::check_contiguous_dtype(slot_ids, DType::I32, "slot_ids", dev, kOp, false);
    common::check_contiguous_dtype(slot_counts, DType::I32, "slot_counts", dev, kOp, false);
    common::check_contiguous_dtype(packed_out, DType::U8, "packed_out", dev, kOp, true);
    common::check_contiguous_dtype(remapped_slot_ids_out, DType::I32, "remapped_slot_ids_out", dev,
                                   kOp, false);
    common::check_contiguous_dtype(gathered_page_table_out, DType::I32, "gathered_page_table_out",
                                   dev, kOp, false);
    common::check_contiguous_dtype(gathered_table_rows_out, DType::I32, "gathered_table_rows_out",
                                   dev, kOp, false);

    const std::int32_t K = slot_ids.ne[0];
    const std::int32_t T = batch_size * width;
    if (K <= 0 || (static_cast<std::uint32_t>(K) % spp) != 0U) {
        throw std::invalid_argument(std::string(kOp) + ": top_k must be positive multiple of spp");
    }
    const std::int32_t pages_per_tok  = K / static_cast<std::int32_t>(spp);
    const std::int32_t total_pages    = T * pages_per_tok;
    const std::size_t page_kv_stride  = kv_format.compressed_kv_only_page_stride(head_dim, compress_ratio);
    const std::size_t dst_scale_off   = kv_format.compressed_kv_only_scale_offset(head_dim, compress_ratio);
    if (table_rows.ne[0] != batch_size || slot_ids.numel() != static_cast<std::int64_t>(K) * T ||
        slot_counts.numel() != static_cast<std::int64_t>(T) ||
        remapped_slot_ids_out.numel() != static_cast<std::int64_t>(K) * T ||
        static_cast<std::size_t>(packed_out.ne[0]) != page_kv_stride ||
        packed_out.ne[1] != total_pages ||
        gathered_page_table_out.ne[0] != width * pages_per_tok ||
        gathered_page_table_out.ne[1] != batch_size ||
        gathered_table_rows_out.ne[0] != batch_size) {
        throw std::invalid_argument(std::string(kOp) + ": tensor shape mismatch");
    }

    const auto& p_kv  = tr.planes[src_track.plane_base + 0];
    const auto& p_kvs = tr.planes[src_track.plane_base + 1];
    const bool cp_pow2 = std::has_single_bit(tr.cp_size);
    CompKvSparsePackArgs args{};
    args.comp_arena         = reinterpret_cast<const std::uint8_t*>(tr.arena_base.data);
    args.page_table         = static_cast<const std::int32_t*>(tr.page_table.data);
    args.table_rows         = static_cast<const std::int32_t*>(table_rows.data);
    args.slot_ids           = static_cast<const std::int32_t*>(slot_ids.data);
    args.slot_counts        = static_cast<const std::int32_t*>(slot_counts.data);
    args.packed_out         = static_cast<std::uint8_t*>(packed_out.data);
    args.remapped_slot_ids  = static_cast<std::int32_t*>(remapped_slot_ids_out.data);
    args.page_table_out     = static_cast<std::int32_t*>(gathered_page_table_out.data);
    args.table_rows_out     = static_cast<std::int32_t*>(gathered_table_rows_out.data);
    args.src_code_off       = p_kv.offset_bytes +
                              static_cast<std::size_t>(src_track.layer_idx) * p_kv.layer_stride_bytes;
    args.src_scale_off      = p_kvs.offset_bytes +
                              static_cast<std::size_t>(src_track.layer_idx) * p_kvs.layer_stride_bytes;
    args.dst_scale_off      = dst_scale_off;
    args.page_kv_stride     = page_kv_stride;
    args.page_kv_stride_256 = page_kv_stride >> 8;
    args.code_row_bytes     = static_cast<std::int32_t>(kv_format.compressed_kv_code_row_bytes(head_dim));
    args.scale_row_bytes    = static_cast<std::int32_t>(kv_format.compressed_kv_scale_row_bytes(head_dim));
    args.batch_size         = batch_size;
    args.width              = width;
    args.top_k              = K;
    args.pages_per_tok      = pages_per_tok;
    args.total_pages        = total_pages;
    args.spp                = spp;
    args.spp_shift          = static_cast<std::uint32_t>(std::countr_zero(spp));
    args.max_pages          = tr.max_pages_per_seq;
    args.swa_blocks         = tr.sliding_window_blocks;
    args.cp_rank            = tr.cp_rank;
    args.cp_size            = tr.cp_size;
    args.cp_shift           = cp_pow2 ? static_cast<std::uint32_t>(std::countr_zero(tr.cp_size)) : 0U;
    args.cp_mask            = cp_pow2 ? (tr.cp_size - 1U) : 0U;
    args.cp_div             = FastDiv32::make(tr.cp_size);

    auto stream = cuda_stream_of(exec);
    if (cp_pow2) {
        csa2_comp_kv_pack_sparse_kernel<true><<<static_cast<unsigned>(total_pages), 256, 0, stream>>>(args);
    } else {
        csa2_comp_kv_pack_sparse_kernel<false><<<static_cast<unsigned>(total_pages), 256, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x_attn::csa2
