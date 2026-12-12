#include "shared/sm12x/attention/qsa/launch.h"

#include "cuda_bridge.h"
#include "ninfer/context/types.h"

#include <cstdint>

namespace ninfer::ops::sm12x_attn {
namespace {

// Exact BF16/I32 bit-preserving tail extraction, 100% in-place safe (before == after).
// 1 CTA (128 threads = 1 thread per feature dim d in 0..127) per sequence!
template <bool IsRagged>
__global__ __launch_bounds__(128) void qsa_tail_extract_kernel(
    const __grid_constant__ QsaTailExtractLaunchArgs a) {
    const int d   = static_cast<int>(threadIdx.x);
    const int seq = static_cast<int>(blockIdx.x);

    if constexpr (!IsRagged) {
        if (a.live_rows != nullptr && a.live_rows[seq] == 0) { return; }
    }

    const std::int64_t src_off = a.before.src_offsets[seq];
    const std::int64_t dst_off = a.after.dst_offsets[seq];
    if (dst_off == static_cast<std::int64_t>(context::kInvalidByteOffset)) { return; }

    const bool has_before = (src_off != static_cast<std::int64_t>(context::kInvalidByteOffset));
    const auto* before_raw =
        has_before ? reinterpret_cast<const std::uint16_t*>(a.before.arena_base + src_off +
                                                            a.before.raw_keys_off)
                   : nullptr;
    const auto* before_rope =
        has_before ? reinterpret_cast<const std::int32_t*>(a.before.arena_base + src_off +
                                                           a.before.first_rope_off)
                   : nullptr;
    auto* after_raw = reinterpret_cast<std::uint16_t*>(a.after.arena_base + dst_off +
                                                       a.after.raw_keys_off);
    auto* after_rope = reinterpret_cast<std::int32_t*>(a.after.arena_base + dst_off +
                                                       a.after.first_rope_off);

    int F0         = 0;
    int accepted   = 0;
    int rec_offset = 0;
    if constexpr (!IsRagged) {
        F0         = a.base_positions[seq];
        const int u = max(0, min(a.record_cols, a.record_valid[seq]));
        accepted   = max(0, min(u, a.accepted_cols[seq]));
        rec_offset = seq * a.record_cols;
    } else {
        const int start = a.cu_seqlens[seq];
        const int end   = a.cu_seqlens[seq + 1];
        accepted        = max(0, end - start);
        if (accepted == 0) {
            // Zero new tokens: copy before -> after verbatim (if not in-place).
            std::uint16_t vals[3]{0, 0, 0};
            if (has_before) {
#pragma unroll
                for (int j = 0; j < 3; ++j) { vals[j] = before_raw[j * 128 + d]; }
            }
            std::int32_t rp = (d < 3 && has_before) ? before_rope[d] : 0;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 3; ++j) { after_raw[j * 128 + d] = vals[j]; }
            if (d < 3) { after_rope[d] = rp; }
            return;
        }
        F0         = a.positions[start];
        rec_offset = start;
    }

    const int F1 = F0 + accepted;
    const int r  = F1 % 4;
    const int s  = F1 - r;
    const int before_base = F0 - (F0 % 4);

    const auto* rec_k = static_cast<const std::uint16_t*>(a.rec_raw_keys);
    const auto* rec_r = a.rec_rope_pos;

    // Load all 3 trailing words + first_rope BEFORE writing (guarantees in-place safety!)
    std::uint16_t vals[3]{0, 0, 0};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (j < r) {
            const int p = s + j;
            if (p < F0) {
                vals[j] = has_before ? before_raw[(p - before_base) * 128 + d] : 0;
            } else {
                const std::int64_t col = static_cast<std::int64_t>(rec_offset) + (p - F0);
                vals[j]                = rec_k[col * 128 + d];
            }
        }
    }

    std::int32_t rp = 0;
    if (d < 3 && r > 0) {
        if (s < F0) {
            rp = has_before ? before_rope[d] : 0;
        } else {
            const std::int64_t col = static_cast<std::int64_t>(rec_offset) + (s - F0);
            rp                     = rec_r[col * 3 + d];
        }
    }

    __syncthreads();

#pragma unroll
    for (int j = 0; j < 3; ++j) { after_raw[j * 128 + d] = vals[j]; }
    if (d < 3) { after_rope[d] = rp; }
}

} // namespace

void launch_qsa_tail_extract(const QsaTailExtractLaunchArgs& args, cudaStream_t stream) {
    if (args.num_seqs <= 0) { return; }
    if (args.is_ragged) {
        qsa_tail_extract_kernel<true><<<args.num_seqs, 128, 0, stream>>>(args);
    } else {
        qsa_tail_extract_kernel<false><<<args.num_seqs, 128, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x_attn
