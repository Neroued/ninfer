#include "cuda_bridge.h"
#include "pdl.cuh"
#include "common/attention/partition.h"
#include "shared/sm12x/attention/causal/launch.h"
#include "shared/sm12x/attention/core/kv_codec.cuh"
#include "shared/sm12x/attention/core/page_accessor.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/attention/core/split_pool_dev.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {
namespace {

constexpr int kRaggedShortCap = 16;

// Single-CTA GPU planner: partitions segments into short_segs (1 <= len <= kShortCap) and
// long_tiles (len > kShortCap, Br tiles) and sorts long_tiles in Longest-Job-First (LJF) order
// by max_query_abs descending so heavy prefix tiles ALWAYS run in Wave 1!
__global__ void build_ragged_plan_kernel(
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ positions, int num_seqs, int total_tokens, int long_tile_rows,
    bool split_short, std::int32_t* __restrict__ hdr, RaggedShortSegDesc* __restrict__ short_segs,
    int max_short, RaggedLongTileDesc* __restrict__ long_tiles, int max_long) {
    __shared__ int s_short;
    __shared__ int s_long;
    if (threadIdx.x == 0) {
        s_short = 0;
        s_long  = 0;
    }
    for (int t = static_cast<int>(threadIdx.x); t < max_long; t += static_cast<int>(blockDim.x)) {
        long_tiles[t] = {-1, 0, 0, -1};
    }
    __syncthreads();

    for (int s = static_cast<int>(threadIdx.x); s < num_seqs; s += static_cast<int>(blockDim.x)) {
        const int begin = cu_seqlens[s];
        const int end   = cu_seqlens[s + 1];
        if (begin < 0 || end <= begin || end > total_tokens) { continue; }
        const int len = end - begin;
        const int tr  = table_rows[s];
        if (split_short && len <= kRaggedShortCap) {
            const int slot = atomicAdd(&s_short, 1);
            if (slot < max_short) { short_segs[slot] = {begin, len, tr, 0}; }
        } else {
            const int nt   = (len + long_tile_rows - 1) / long_tile_rows;
            const int base = atomicAdd(&s_long, nt);
            // Emit tiles in reverse order within each segment (causal longest-job-first!)
            for (int i = 0; i < nt && (base + i) < max_long; ++i) {
                const int ti    = nt - 1 - i;
                const int qs    = begin + ti * long_tile_rows;
                const int qe    = min(qs + long_tile_rows, end);
                const int skey  = positions[qe - 1];
                long_tiles[base + i] = {qs, end, tr, skey};
            }
        }
    }
    __syncthreads();

    // Sort long_tiles descending by sort_key (max_query_abs) when count is modest (<= 256)
    // so heavy long-prefix segments always launch in Wave 1 ahead of short segments!
    const int n_short = min(s_short, max_short);
    const int n_long  = min(s_long, max_long);
    if (threadIdx.x == 0) {
        if (n_long > 1 && n_long <= 256) {
            for (int i = 1; i < n_long; ++i) {
                const RaggedLongTileDesc key = long_tiles[i];
                int j                        = i - 1;
                while (j >= 0 && long_tiles[j].sort_key < key.sort_key) {
                    long_tiles[j + 1] = long_tiles[j];
                    --j;
                }
                long_tiles[j + 1] = key;
            }
        }
        hdr[0] = n_short;
        hdr[1] = n_long;
        hdr[2] = 0;
        hdr[3] = 0;
    }
}

// Compact Tier-2 General Ragged fallback (supports arbitrary D, softcap, sinks, gate, CP, HostDirect)
__global__ void causal_ragged_general_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ hdr, const RaggedLongTileDesc* __restrict__ tiles, int D,
    int q_heads, int kv_heads, common::KvCodecKind codec, PagedKvDeviceDesc paged,
    DeviceMathModifiers mod, __nv_bfloat16* __restrict__ out) {
    const int tidx = static_cast<int>(blockIdx.x);
    const int qh   = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (tidx >= hdr[1] || qh >= q_heads) { return; }
    const auto desc = tiles[tidx];
    if (desc.q_start < 0) { return; }

    const int grp     = q_heads / kv_heads;
    const int kv_head = qh / grp;
    const int tok     = desc.q_start + warp;
    if (tok >= desc.seq_end) { return; }

    const int qpos = positions[tok];
    if (qpos < 0) { return; }

    auto kq = context::KvQuantFormat::None;
    auto vq = context::KvQuantFormat::None;
    if (codec == common::KvCodecKind::Int8G64) {
        kq = vq = context::KvQuantFormat::Int8Group64F16;
    } else if (codec == common::KvCodecKind::Fp8G128) {
        kq = vq = context::KvQuantFormat::Fp8Group128Ue8m0;
    } else if (codec == common::KvCodecKind::Nvfp4G16) {
        kq = vq = context::KvQuantFormat::Nvfp4Group16Ue4m3;
    } else if (codec == common::KvCodecKind::K8V4) {
        kq = context::KvQuantFormat::Fp8Group128Ue8m0;
        vq = context::KvQuantFormat::Nvfp4Group16Ue4m3;
    }

    float qv[8] = {};
    const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + qh;
    if (D == 256 && mod.hadamard_k) {
        for (int i = 0; i < 8; ++i) { qv[i] = __bfloat162float(q[row_off * 256 + lane * 8 + i]); }
        hadamard_d256_warp_contiguous(qv, lane);
    } else {
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            if (d < D) { qv[i] = __bfloat162float(q[row_off * D + d]); }
        }
    }

    const int k_start = (mod.sliding_window > 0U && qpos + 1 > static_cast<int>(mod.sliding_window))
                            ? (qpos + 1 - static_cast<int>(mod.sliding_window))
                            : 0;
    float m = -CUDART_INF_F, l = 0.0F;
    float acc[8] = {};
    for (int k = k_start; k <= qpos; ++k) {
        const std::uint32_t lp = static_cast<std::uint32_t>(k) >> paged.page_shift;
        if (paged.cp_size > 1U && (lp % paged.cp_size) != paged.cp_rank) { continue; }
        const std::uint32_t tip  = static_cast<std::uint32_t>(k) & paged.page_mask;
        const std::uint64_t poff = resolve_logical_page_offset_any(paged, desc.tbl_row, lp);
        if (poff == context::kInvalidByteOffset) { continue; }
        const std::uint8_t* page_ptr = paged.arena_base + poff;
        float kv[8], vv[8];
        kv_load_decoded_warp(page_ptr, paged.k_data_off, paged.k_scale_off, kq, false, D, kv_head,
                             tip, paged.block_tokens, lane, kv);
        float dot = 0.0F;
        if (D == 256 && mod.hadamard_k) {
            // Note: kv_load_decoded_warp fills c*32+lane -> align with qv by reading contiguous when hadamard_k
            // (fallback rarely hits hadamard_k since D=256 is Tier 1; use matching lane*8 when needed)
            __shared__ float s_tmp[8 * 256];
            for (int c = 0; c < 8; ++c) { s_tmp[warp * 256 + c * 32 + lane] = kv[c]; }
            __syncwarp();
            for (int i = 0; i < 8; ++i) { dot = fmaf(qv[i], s_tmp[warp * 256 + lane * 8 + i], dot); }
            __syncwarp();
        } else {
            for (int c = 0; c < 8; ++c) { dot = fmaf(qv[c], kv[c], dot); }
        }
        dot            = common::warp_sum(dot) * mod.scale;
        const float sc = apply_softcap_if(dot, mod.logit_softcap);
        const float nm = fmaxf(m, sc);
        const float al = (m == -CUDART_INF_F) ? 0.0F : __expf(m - nm);
        const float wt = __expf(sc - nm);
        l              = fmaf(l, al, wt);
        m              = nm;
        kv_load_decoded_warp(page_ptr, paged.v_data_off, paged.v_scale_off, vq, paged.v_is_f16, D,
                             kv_head, tip, paged.block_tokens, lane, vv);
        for (int c = 0; c < 8; ++c) { acc[c] = fmaf(acc[c], al, wt * vv[c]); }
    }
    if (mod.sinks != nullptr) {
        const float sk = load_sink_logit(mod, qh);
        const float nm = fmaxf(m, sk);
        const float al = (m == -CUDART_INF_F) ? 0.0F : __expf(m - nm);
        const float ws = __expf(sk - nm);
        for (int i = 0; i < 8; ++i) { acc[i] *= al; }
        l = fmaf(l, al, ws);
        m = nm;
    }
    const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
    for (int i = 0; i < 8; ++i) { acc[i] *= inv_l; }
    if (D == 256 && mod.hadamard_v) {
        __shared__ float s_out[8 * 256];
        for (int c = 0; c < 8; ++c) { s_out[warp * 256 + c * 32 + lane] = acc[c]; }
        __syncwarp();
        float vals[8];
        for (int i = 0; i < 8; ++i) { vals[i] = s_out[warp * 256 + lane * 8 + i]; }
        hadamard_d256_warp_contiguous(vals, lane);
        for (int i = 0; i < 8; ++i) {
            float val = vals[i];
            if (mod.output_gate != nullptr) {
                val *= common::sigmoid(__bfloat162float(mod.output_gate[row_off * 256 + lane * 8 + i]));
            }
            out[row_off * 256 + lane * 8 + i] = __float2bfloat16_rn(val);
        }
    } else {
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                float val = acc[c];
                if (mod.output_gate != nullptr) {
                    val *= common::sigmoid(__bfloat162float(mod.output_gate[row_off * D + d]));
                }
                out[row_off * D + d] = __float2bfloat16_rn(val);
            }
        }
    }
    if (mod.lse_out != nullptr && lane == 0) { mod.lse_out[row_off] = natural_lse(m, l); }
}

inline void dispatch_grouped_by_codec(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    switch (args.codec) {
    case common::KvCodecKind::Bf16F16:
    case common::KvCodecKind::Bf16Bf16: launch_causal_bf16_grouped(args, stream); return;
    case common::KvCodecKind::Int8G64: launch_causal_int8_grouped(args, stream); return;
    case common::KvCodecKind::Fp8G128: launch_causal_fp8_grouped(args, stream); return;
    case common::KvCodecKind::Nvfp4G16: launch_causal_nvfp4_grouped(args, stream); return;
    case common::KvCodecKind::K8V4: launch_causal_k8v4_grouped(args, stream); return;
    }
}

inline void dispatch_tiled_by_codec(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    switch (args.codec) {
    case common::KvCodecKind::Bf16F16:
    case common::KvCodecKind::Bf16Bf16: launch_causal_bf16_tiled(args, stream); return;
    case common::KvCodecKind::Int8G64: launch_causal_int8_tiled(args, stream); return;
    case common::KvCodecKind::Fp8G128: launch_causal_fp8_tiled(args, stream); return;
    case common::KvCodecKind::Nvfp4G16: launch_causal_nvfp4_tiled(args, stream); return;
    case common::KvCodecKind::K8V4: launch_causal_k8v4_tiled(args, stream); return;
    }
}

inline CausalPartialView slice_partials(std::uint8_t* ptr, std::size_t avail, int D, int q_heads,
                                        int tok_stride, int pool_splits) {
    const std::size_t rows = static_cast<std::size_t>(q_heads) * tok_stride * pool_splits;
    const std::size_t acc_b = rows * static_cast<std::size_t>(D) * sizeof(float);
    const std::size_t m_b   = rows * sizeof(float);
    const std::size_t need  = common::align_up<256>(acc_b) + common::align_up<256>(m_b) + m_b;
    if (need > avail || pool_splits <= 1) { return {}; }
    auto* acc = reinterpret_cast<float*>(ptr);
    auto* m   = reinterpret_cast<float*>(ptr + common::align_up<256>(acc_b));
    auto* l   = reinterpret_cast<float*>(ptr + common::align_up<256>(acc_b) +
                                       common::align_up<256>(m_b));
    return {acc, m, l};
}

} // namespace

void launch_causal_ragged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const RaggedBatchView& batch, AttentionHeadGeometry geom,
                                    const common::ValidatedCausalRaggedOperands& v_ops,
                                    const PagedKvDeviceDesc& paged,
                                    const DeviceMathModifiers& mod,
                                    const common::AttentionTargetPolicy& policy,
                                    std::int32_t sm_count, void* ws_ptr, std::size_t ws_bytes,
                                    Tensor& out, cudaStream_t stream) {
    if (batch.num_seqs <= 0 || batch.total_tokens <= 0) { return; }

    const auto* q_ptr   = static_cast<const __nv_bfloat16*>(q.data);
    const auto* k_ptr   = v_ops.appends_kv ? static_cast<const __nv_bfloat16*>(k.data) : nullptr;
    const auto* v_ptr   = v_ops.appends_kv ? static_cast<const __nv_bfloat16*>(v.data) : nullptr;
    auto* out_ptr       = static_cast<__nv_bfloat16*>(out.data);
    const auto* cu_p    = static_cast<const std::int32_t*>(batch.cu_seqlens.data);
    const auto* tbl_p   = static_cast<const std::int32_t*>(batch.table_rows.data);
    const auto* pos_p   = static_cast<const std::int32_t*>(batch.positions.data);

    // All SM12x Tier-1 causal kernels and merge kernels natively support output_gate & lse_out.
    const bool tier1_math = (mod.logit_softcap == 0.0F && mod.sinks == nullptr);
    const bool tier1_ok =
        tier1_math && !v_ops.kv.host_direct &&
        (v_ops.kv.cp_size <= 1U || v_ops.kv.codec == common::KvCodecKind::Int8G64 ||
         v_ops.kv.codec == common::KvCodecKind::Fp8G128) &&
        v_ops.kv.block_tokens >= 64U &&
        sm12x_has_tier1_causal_mma(geom, v_ops.kv.codec);
    const int sms = sm_count > 0 ? sm_count : 128;
    const bool is_mxfp8 = common::is_mxfp8_kv_codec(v_ops.kv.codec);
    const int grouped_max_width =
        policy.grouped_max_width[static_cast<std::size_t>(v_ops.kv.codec)];

    // =========================================================================
    // Fast Path A: Pure Decode Ragged Batch (all segments length == 1)
    // =========================================================================
    if (tier1_ok && batch.max_seqlen == 1 && batch.total_tokens == batch.num_seqs) {
        const auto plan = common::plan_causal_grouped_schedule(policy, geom, v_ops.kv.codec,
                                                               batch.num_seqs, 1, sms);
        auto partials   = plan.split.uses_partials
                              ? slice_partials(static_cast<std::uint8_t*>(ws_ptr), ws_bytes,
                                               geom.head_dim, geom.query_heads, 1,
                                               plan.split.pool_splits)
                              : CausalPartialView{};
        const bool use_p = plan.split.uses_partials && partials.acc != nullptr;
        CausalBatchedLaunchArgs args{
            .device_id = q.device_id,
            .q        = q_ptr,
            .k_in     = k_ptr,
            .v_in     = v_ptr,
            .pos      = pos_p,
            .valid    = nullptr,
            .tbl_rows = tbl_p,
            .out      = out_ptr,
            .geom     = geom,
            .width    = 1,
            .batch    = batch.num_seqs,
            .codec    = v_ops.kv.codec,
            .split    = use_p ? plan.split
                              : common::PersistentSplitConfig{1, 1, 1, plan.key_tile, false},
            .paged    = paged,
            .partials = partials,
            .mod      = mod,
        };
        dispatch_grouped_by_codec(args, stream);
        return;
    }

    // =========================================================================
    // Fast Path B: Single-Sequence Ragged (num_seqs == 1)
    // =========================================================================
    if (tier1_ok && batch.num_seqs == 1) {
        const int w = batch.total_tokens;
        if (w <= grouped_max_width) {
            const auto plan =
                common::plan_causal_grouped_schedule(policy, geom, v_ops.kv.codec, 1, w, sms);
            auto partials = plan.split.uses_partials
                                ? slice_partials(static_cast<std::uint8_t*>(ws_ptr), ws_bytes,
                                                 geom.head_dim, geom.query_heads, w,
                                                 plan.split.pool_splits)
                                : CausalPartialView{};
            const bool use_p = plan.split.uses_partials && partials.acc != nullptr;
            CausalBatchedLaunchArgs args{
                .device_id = q.device_id,
                .q        = q_ptr,
                .k_in     = k_ptr,
                .v_in     = v_ptr,
                .pos      = pos_p,
                .valid    = nullptr,
                .tbl_rows = tbl_p,
                .out      = out_ptr,
                .geom     = geom,
                .width    = w,
                .batch    = 1,
                .codec    = v_ops.kv.codec,
                .split    = use_p ? plan.split
                                  : common::PersistentSplitConfig{1, 1, 1, plan.key_tile, false},
                .paged    = paged,
                .partials = partials,
                .mod      = mod,
            };
            dispatch_grouped_by_codec(args, stream);
            return;
        }
        const auto plan =
            common::plan_causal_tiled_schedule(policy, geom, v_ops.kv.codec, w, 0, sms);
        auto partials = slice_partials(static_cast<std::uint8_t*>(ws_ptr), ws_bytes, geom.head_dim,
                                       geom.query_heads, w, plan.split.pool_splits);
        const bool use_p = partials.acc != nullptr && plan.split.uses_partials;
        CausalBatchedLaunchArgs args{
            .device_id = q.device_id,
            .q        = q_ptr,
            .k_in     = k_ptr,
            .v_in     = v_ptr,
            .pos      = pos_p,
            .valid    = nullptr,
            .tbl_rows = tbl_p,
            .out      = out_ptr,
            .geom     = geom,
            .width    = w,
            .batch    = 1,
            .codec    = v_ops.kv.codec,
            .split    = use_p ? plan.split
                              : common::PersistentSplitConfig{1, 1, plan.split.min_tiles_per_split,
                                                              plan.key_tile, false},
            .paged    = paged,
            .partials = partials,
            .mod      = mod,
        };
        dispatch_tiled_by_codec(args, stream);
        return;
    }

    // =========================================================================
    // General Mixed Continuous-Batching Ragged Path:
    //   1. Coalesced ragged KV append (if k/v provided)
    //   2. GPU plan + LJF sort into short_segs (<= 16) and long_tiles (> 16)
    //   3. Native GroupedMMA on short_segs (via unified plan_causal_grouped_schedule)
    //   4. Native TiledMMA on long_tiles (via unified plan_causal_tiled_schedule)
    // =========================================================================
    if (v_ops.appends_kv) {
        launch_causal_append_ragged(k_ptr, v_ptr, cu_p, tbl_p, pos_p, batch.num_seqs,
                                    batch.total_tokens, geom, v_ops.kv.codec, paged, mod.hadamard_k,
                                    mod.hadamard_v, stream);
    }

    const int long_tile_r = tier1_ok ? (is_mxfp8 ? 128 : 64) : 8;
    const int max_short   = batch.num_seqs;
    const int max_long    = common::div_up(batch.total_tokens, long_tile_r) + batch.num_seqs;

    auto* ws_raw        = static_cast<std::uint8_t*>(ws_ptr);
    auto* hdr           = reinterpret_cast<std::int32_t*>(ws_raw);
    auto* short_segs    = reinterpret_cast<RaggedShortSegDesc*>(ws_raw + 64U);
    const std::size_t s_off = common::align_up<256>(
        64U + static_cast<std::size_t>(max_short) * sizeof(RaggedShortSegDesc));
    auto* long_tiles    = reinterpret_cast<RaggedLongTileDesc*>(ws_raw + s_off);
    const std::size_t p_off = common::align_up<256>(
        s_off + static_cast<std::size_t>(max_long) * sizeof(RaggedLongTileDesc));
    std::uint8_t* p_raw = ws_raw + p_off;
    const std::size_t p_avail = ws_bytes > p_off ? (ws_bytes - p_off) : 0U;

    build_ragged_plan_kernel<<<1, 256, 0, stream>>>(
        cu_p, tbl_p, pos_p, batch.num_seqs, batch.total_tokens, long_tile_r, tier1_ok, hdr,
        short_segs, max_short, long_tiles, max_long);
    CUDA_CHECK(cudaGetLastError());

    if (!tier1_ok) {
        const dim3 grid(static_cast<unsigned>(max_long), static_cast<unsigned>(geom.query_heads),
                        1U);
        causal_ragged_general_kernel<<<grid, 256, 0, stream>>>(
            q_ptr, pos_p, hdr, long_tiles, geom.head_dim, geom.query_heads, geom.kv_heads,
            v_ops.kv.codec, paged, mod, out_ptr);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool has_long  = (batch.max_seqlen == 0 || batch.max_seqlen > kRaggedShortCap);
    const bool has_short = !has_long || batch.max_seqlen == 0 ||
                           (batch.num_seqs > 1 && batch.total_tokens > batch.max_seqlen);
    const int max_other_seq =
        (has_long && batch.max_seqlen > 0 && batch.num_seqs >= 2)
            ? ((batch.total_tokens - batch.max_seqlen) - (batch.num_seqs - 2))
            : kRaggedShortCap;

    if (has_short) {
        int max_short_w = kRaggedShortCap;
        if (!has_long && batch.max_seqlen > 0) {
            max_short_w = batch.max_seqlen;
        } else if (has_long && batch.max_seqlen > 0 && batch.num_seqs >= 2) {
            max_short_w = std::clamp(max_other_seq, 1, kRaggedShortCap);
        }
        const int max_possible_short = std::min(batch.num_seqs, batch.total_tokens);
        const int eff_short_b =
            (has_long && batch.max_seqlen > 0)
                ? std::max(1, std::min(batch.num_seqs - 1, max_possible_short))
                : std::max(1, max_possible_short);
        auto plan = common::plan_causal_grouped_schedule(policy, geom, v_ops.kv.codec,
                                                         eff_short_b, max_short_w, sms);
        // In graph-capture ragged mode (max_seqlen == 0), batch.num_seqs is S_graph capacity while
        // live ragged_hdr[0] can be 1 (e.g. a single long-context tail chunk). Keep dynamic Split-KV
        // enabled when pool_splits covers eff_short_b <= kMaxDynamicPoolBatch and partials fit.
        if (batch.max_seqlen == 0 && !plan.split.uses_partials &&
            eff_short_b <= kMaxDynamicPoolBatch && plan.split.max_splits_per_seq > 1 &&
            plan.split.pool_splits > 1) {
            plan.split.uses_partials = true;
        }
        auto partials = plan.split.uses_partials
                            ? slice_partials(p_raw, p_avail, geom.head_dim, geom.query_heads,
                                             max_short_w, plan.split.pool_splits)
                            : CausalPartialView{};
        const bool use_p = plan.split.uses_partials && partials.acc != nullptr;
        CausalBatchedLaunchArgs sargs{
            .device_id = q.device_id,
            .q            = q_ptr,
            .k_in         = nullptr,
            .v_in         = nullptr,
            .pos          = pos_p,
            .valid        = nullptr,
            .tbl_rows     = tbl_p,
            .out          = out_ptr,
            .geom         = geom,
            .width        = max_short_w,
            .batch        = batch.num_seqs,
            .codec        = v_ops.kv.codec,
            .split        = use_p ? plan.split
                                  : common::PersistentSplitConfig{1, 1, 1, plan.key_tile, false},
            .paged        = paged,
            .partials     = partials,
            .mod          = mod,
            .ragged_short = short_segs,
            .ragged_long  = nullptr,
            .ragged_hdr   = hdr,
        };
        dispatch_grouped_by_codec(sargs, stream);
    }

    if (has_long) {
        const int est_long_toks =
            (has_short && max_other_seq <= kRaggedShortCap) ? batch.max_seqlen : batch.total_tokens;
        const int est_long_tiles = std::max(1, common::div_up(est_long_toks, long_tile_r));
        const auto plan = common::plan_causal_tiled_schedule(
            policy, geom, v_ops.kv.codec, batch.total_tokens, est_long_tiles, sms,
            /*allow_4wave_mxfp8=*/true, /*min_tiles_override=*/24);
        auto partials = slice_partials(p_raw, p_avail, geom.head_dim, geom.query_heads,
                                       batch.total_tokens, plan.split.pool_splits);
        const bool use_p = partials.acc != nullptr && plan.split.uses_partials;
        CausalBatchedLaunchArgs largs{
            .device_id = q.device_id,
            .q                = q_ptr,
            .k_in             = nullptr,
            .v_in             = nullptr,
            .pos              = pos_p,
            .valid            = nullptr,
            .tbl_rows         = tbl_p,
            .out              = out_ptr,
            .geom             = geom,
            .width            = batch.total_tokens,
            .batch            = 1,
            .codec            = v_ops.kv.codec,
            .split            = use_p ? plan.split
                                      : common::PersistentSplitConfig{1, 1, 24, plan.key_tile, false},
            .paged            = paged,
            .partials         = partials,
            .mod              = mod,
            .ragged_short     = nullptr,
            .ragged_long      = long_tiles,
            .ragged_hdr       = hdr,
            .ragged_max_tiles = max_long,
        };
        dispatch_tiled_by_codec(largs, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
