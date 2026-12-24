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
    FastDiv32 cp_div{};
    FastDiv32 slot_div{};
};

// High-bandwidth 32-lane warp copy supporting both 16B-aligned (528B / 1024B) and 4B-aligned
// (516B Fp8G128) slots using vectorized uint4 loads/stores wherever possible.
__device__ __forceinline__ void warp_copy_bytes(std::uint8_t* dst, const std::uint8_t* src,
                                                int bytes, int lane) {
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src);
    if ((bytes & 15) == 0 && (da & 15U) == 0U && (sa & 15U) == 0U) {
        const int n16   = bytes >> 4;
        auto* d16       = reinterpret_cast<uint4*>(dst);
        const auto* s16 = reinterpret_cast<const uint4*>(src);
        // Unroll 2x when slot_bytes >= 1024 (BF16) for better MLP; 528B is 33 uint4s (1+1 iter).
        for (int i = lane; i < n16; i += 32) { d16[i] = s16[i]; }
    } else if ((bytes & 3) == 0 && (da & 3U) == 0U && (sa & 3U) == 0U) {
        // Fast vectorized path for 4B-aligned slots (e.g. 516B Fp8G128) when src & dst share mod-16 phase!
        if (((da ^ sa) & 15U) == 0U && bytes >= 32) {
            const int lead = static_cast<int>((16U - (da & 15U)) & 15U);
            const int body = (bytes - lead) & ~15;
            const int tail = bytes - lead - body;
            const int n16  = body >> 4;
            auto* d16      = reinterpret_cast<uint4*>(dst + lead);
            const auto* s16 = reinterpret_cast<const uint4*>(src + lead);
            for (int i = lane; i < n16; i += 32) { d16[i] = s16[i]; }
            const int lead_w = lead >> 2;
            const int tail_w = tail >> 2;
            if (lane < lead_w) {
                reinterpret_cast<std::uint32_t*>(dst)[lane] =
                    reinterpret_cast<const std::uint32_t*>(src)[lane];
            } else if (lane < lead_w + tail_w) {
                const int tw = lane - lead_w;
                reinterpret_cast<std::uint32_t*>(dst + lead + body)[tw] =
                    reinterpret_cast<const std::uint32_t*>(src + lead + body)[tw];
            }
        } else {
            const int n4   = bytes >> 2;
            auto* d4       = reinterpret_cast<std::uint32_t*>(dst);
            const auto* s4 = reinterpret_cast<const std::uint32_t*>(src);
            for (int i = lane; i < n4; i += 32) { d4[i] = s4[i]; }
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

template <bool Cp>
__device__ __forceinline__ int resolve_local_slot(const SwaCommitArgs& a, int pos) {
    if (pos < 0) { return -1; }
    const std::uint32_t upos = static_cast<std::uint32_t>(pos);
    std::uint32_t ridx       = upos;
    if constexpr (Cp) {
        std::uint32_t q, r;
        a.cp_div.divmod(upos, q, r);
        if (r != a.cp_rank) { return -1; }
        ridx = q;
    }
    std::uint32_t sq, sr;
    a.slot_div.divmod(ridx, sq, sr);
    return static_cast<int>(sr);
}

// Fast sparse in-place alias commit for small-T batched Decode/Verify (T <= 64):
// Launches ONLY B * T warps instead of B * 134 warps!
// Each warp owns one (seq, t) token; checks if t is the LAST surviving token writing its ring slot,
// and directly copies temp_swa[start + t] -> after_ring[slot].
template <bool Cp>
__global__ __launch_bounds__(128) void csa2_swa_commit_small_inplace_kernel(
    const __grid_constant__ SwaCommitArgs a) {
    const int warp      = static_cast<int>(threadIdx.x >> 5);
    const int lane      = static_cast<int>(threadIdx.x & 31U);
    const int total_tok = a.num_seqs * a.tokens_per_seq;
    const int g_idx     = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g_idx >= total_tok) { return; }

    const int seq = g_idx / a.tokens_per_seq;
    const int t   = g_idx - seq * a.tokens_per_seq;

    if (a.live_rows != nullptr && a.live_rows[seq] == 0) { return; }
    const std::int64_t dst_off = a.after_offsets[seq];
    if (dst_off == static_cast<std::int64_t>(context::kInvalidByteOffset)) { return; }

    const int n = a.accepted != nullptr ? max(0, min(a.tokens_per_seq, a.accepted[seq]))
                                        : a.tokens_per_seq;
    if (t >= n) { return; }

    const int start = seq * a.tokens_per_seq;
    const int pos   = a.positions[start + t];
    const int slot  = resolve_local_slot<Cp>(a, pos);
    if (slot < 0) { return; }

    // Check if any strictly later accepted token t2 in (t, n) maps to the exact same slot.
    // Since T <= 64, at most 2 warp-ballot iterations!
    for (int base = t + 1; base < n; base += 32) {
        const int t2 = base + lane;
        bool shadow  = false;
        if (t2 < n) {
            const int s2 = resolve_local_slot<Cp>(a, a.positions[start + t2]);
            shadow       = (s2 == slot);
        }
        if (__any_sync(0xffffffffU, shadow)) { return; }
    }

    std::uint8_t* after_ring =
        a.after_arena + static_cast<std::size_t>(dst_off) + a.after_field_off;
    std::uint8_t* dst_slot = after_ring + static_cast<std::size_t>(slot) * a.slot_bytes;
    const std::uint8_t* src_slot =
        a.temp_swa + static_cast<std::size_t>(start + t) * a.slot_bytes;
    warp_copy_bytes(dst_slot, src_slot, a.slot_bytes, lane);
}

// General high-bandwidth commit kernel (handles CoW, alias, ragged, arbitrary T & positions).
// Linearizes (seq, slot) across gridDim.x (4 warps/CTA = 4 slots/CTA) for balanced SM occupancy.
template <bool IsRagged, bool Cp>
__global__ __launch_bounds__(128) void csa2_swa_commit_kernel(
    const __grid_constant__ SwaCommitArgs a) {
    const int warp      = static_cast<int>(threadIdx.x >> 5);
    const int lane      = static_cast<int>(threadIdx.x & 31U);
    const int total_s   = a.num_seqs * a.local_slots;
    const int stride_s  = static_cast<int>(gridDim.x) * 4;

    for (int lin = static_cast<int>(blockIdx.x) * 4 + warp; lin < total_s; lin += stride_s) {
        std::uint32_t seq_u, slot_u;
        a.slot_div.divmod(static_cast<std::uint32_t>(lin), seq_u, slot_u);
        const int seq  = static_cast<int>(seq_u);
        const int slot = static_cast<int>(slot_u);

        if constexpr (!IsRagged) {
            if (a.live_rows != nullptr && a.live_rows[seq] == 0) { continue; }
        }

        const std::int64_t dst_off = a.after_offsets[seq];
        if (dst_off == static_cast<std::int64_t>(context::kInvalidByteOffset)) { continue; }
        const std::int64_t src_off = a.before_offsets[seq];
        const bool has_before      = (src_off != static_cast<std::int64_t>(context::kInvalidByteOffset));

        std::uint8_t* after_ring =
            a.after_arena + static_cast<std::size_t>(dst_off) + a.after_field_off;
        const std::uint8_t* before_ring =
            has_before ? (a.before_arena + static_cast<std::size_t>(src_off) + a.before_field_off)
                       : nullptr;
        const bool is_inplace = has_before && (before_ring == after_ring);

        int start = 0;
        int n     = 0;
        if constexpr (IsRagged) {
            start = a.cu_seqlens[seq];
            n     = max(0, a.cu_seqlens[seq + 1] - start);
        } else {
            start = seq * a.tokens_per_seq;
            n     = a.accepted != nullptr ? max(0, min(a.tokens_per_seq, a.accepted[seq]))
                                          : a.tokens_per_seq;
        }

        int winner = -1;
        for (int base = n - 1; base >= 0; base -= 32) {
            const int t = base - lane;
            bool match  = false;
            if (t >= 0) {
                const int s = resolve_local_slot<Cp>(a, a.positions[start + t]);
                match       = (s == slot);
            }
            const unsigned mask = __ballot_sync(0xffffffffU, match);
            if (mask != 0U) {
                const int best_lane = __ffs(mask) - 1;
                winner              = base - best_lane;
                break;
            }
        }

        std::uint8_t* dst_slot = after_ring + static_cast<std::size_t>(slot) * a.slot_bytes;
        if (winner >= 0) {
            const std::uint8_t* src_slot =
                a.temp_swa + static_cast<std::size_t>(start + winner) * a.slot_bytes;
            warp_copy_bytes(dst_slot, src_slot, a.slot_bytes, lane);
        } else if (!is_inplace) {
            if (has_before) {
                const std::uint8_t* src_slot =
                    before_ring + static_cast<std::size_t>(slot) * a.slot_bytes;
                warp_copy_bytes(dst_slot, src_slot, a.slot_bytes, lane);
            } else {
                warp_zero_bytes(dst_slot, a.slot_bytes, lane);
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
    const std::int32_t slot_bytes = static_cast<std::int32_t>(fmt.swa_slot_bytes(before_swa.head_dim));

    const std::size_t before_foff =
        before_swa.swa_field.offset_bytes +
        static_cast<std::size_t>(before_swa.layer_idx) * before_swa.swa_field.layer_stride_bytes;
    const std::size_t after_foff =
        after_swa.swa_field.offset_bytes +
        static_cast<std::size_t>(after_swa.layer_idx) * after_swa.swa_field.layer_stride_bytes;

    const SwaCommitArgs args{
        .before_arena     = reinterpret_cast<const std::uint8_t*>(before_swa.state.arena_base.data),
        .before_offsets   = static_cast<const std::int64_t*>(before_swa.state.src_offsets.data),
        .before_field_off = before_foff,
        .after_arena      = reinterpret_cast<std::uint8_t*>(after_swa.state.arena_base.data),
        .after_offsets    = static_cast<const std::int64_t*>(after_swa.state.dst_offsets.data),
        .after_field_off  = after_foff,
        .temp_swa         = static_cast<const std::uint8_t*>(temp_swa.data.data),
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
        .cp_div           = FastDiv32::make(before_swa.cp_size),
        .slot_div         = FastDiv32::make(static_cast<std::uint32_t>(local_slots)),
    };

    auto stream   = cuda_stream_of(exec);
    const bool cp = before_swa.cp_size > 1U;

    const bool guaranteed_inplace =
        (args.before_arena == args.after_arena) && (args.before_offsets == args.after_offsets) &&
        (args.before_field_off == args.after_field_off);
    if (guaranteed_inplace && !is_ragged && tokens_per_seq > 0 && tokens_per_seq <= 64 &&
        tokens_per_seq * 2 <= local_slots) {
        const unsigned blocks =
            static_cast<unsigned>((num_seqs * tokens_per_seq + 3) / 4);
        if (cp) csa2_swa_commit_small_inplace_kernel<true><<<blocks, 128, 0, stream>>>(args);
        else csa2_swa_commit_small_inplace_kernel<false><<<blocks, 128, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const std::int64_t total_slots =
        static_cast<std::int64_t>(num_seqs) * static_cast<std::int64_t>(local_slots);
    const unsigned blocks = static_cast<unsigned>(
        std::min<std::int64_t>((total_slots + 3) / 4, 65535));
    if (is_ragged) {
        if (cp) csa2_swa_commit_kernel<true, true><<<blocks, 128, 0, stream>>>(args);
        else csa2_swa_commit_kernel<true, false><<<blocks, 128, 0, stream>>>(args);
    } else {
        if (cp) csa2_swa_commit_kernel<false, true><<<blocks, 128, 0, stream>>>(args);
        else csa2_swa_commit_kernel<false, false><<<blocks, 128, 0, stream>>>(args);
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

} // namespace ninfer::ops::sm12x_attn::csa2
