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

using common::kRaggedShortCap;

static_assert(sizeof(RaggedShortSegDesc) == 16 && sizeof(RaggedLongTileDesc) == 32 &&
              sizeof(RaggedLongWorkItem) == 32);

// Merge adjacent descending runs. Mirroring the first pair of each merge
// keeps every comparator descending, so absent trailing items need no storage.
template <class Item, class Key>
__device__ void sort_long_work(Item* work, int count, Key key) {
    __shared__ Item local[256];
    const int tid = threadIdx.x;
    auto* items   = count <= 256 ? local : work;
    if (count <= 256 && tid < count) { local[tid] = work[tid]; }
    __syncthreads();
    for (int half = 1; half < count; half *= 2) {
        for (int stride = half; stride; stride >>= 1) {
            for (int pair = tid; pair < count; pair += blockDim.x) {
                const int i = pair + (pair & -stride);
                const int j = i ^ (stride == half ? 2 * stride - 1 : stride);
                if (j < count && key(items[i]) < key(items[j])) {
                    const auto tmp = items[i];
                    items[i]       = items[j];
                    items[j]       = tmp;
                }
            }
            __syncthreads();
        }
    }
    if (count <= 256 && tid < count) { work[tid] = local[tid]; }
}

__global__ void build_ragged_plan_kernel(
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ positions, int num_seqs, int total_tokens, int br, int window,
    int extra, int cap, std::int32_t* __restrict__ hdr, RaggedShortSegDesc* __restrict__ short_segs,
    RaggedLongTileDesc* __restrict__ tiles, RaggedLongWorkItem* __restrict__ work) {
    constexpr int bc = 64;
    const int tid    = threadIdx.x;
    __shared__ int n_short, n_long, n_work, n_partial, n_merge;
    __shared__ unsigned long long total, weight;
    if (!tid) {
        n_short = n_long = n_work = n_partial = n_merge = 0;
        total = weight = 0;
    }
    __syncthreads();
    for (int s = tid; s < num_seqs; s += blockDim.x) {
        const int begin = cu_seqlens[s];
        const int end   = cu_seqlens[s + 1];
        if (begin < 0 || end <= begin || end > total_tokens) { continue; }
        const int len = end - begin;
        const int tr  = table_rows[s];
        if (len <= kRaggedShortCap) {
            short_segs[atomicAdd(&n_short, 1)] = {begin, len, tr, 0};
        } else {
            const int nt   = common::div_up(len, br);
            const int base = atomicAdd(&n_long, nt);
            for (int i = 0; i < nt; ++i) {
                const int qs      = begin + (nt - 1 - i) * br;
                const int qe      = min(qs + br, end);
                const int lo      = window ? max(0, positions[qs] + 1 - window) & ~(bc - 1) : 0;
                const int visible = common::div_up(positions[qe - 1] + 1 - lo, bc);
                tiles[base + i]   = {qs, end, tr, visible, 1, 0, 0};
            }
        }
    }
    __syncthreads();
    if (!tid) {
        hdr[0] = n_short;
        hdr[1] = n_long;
        hdr[2] = hdr[3] = hdr[4] = 0;
    }
    if (!n_long) { return; }
    if (br == common::kRaggedGeneralRows) {
        sort_long_work(tiles, n_long, [](const auto& tile) { return tile.tiles; });
        return;
    }

    unsigned long long sum = 0;
    for (int i = tid; i < n_long; i += blockDim.x) { sum += tiles[i].tiles; }
    if (sum) { atomicAdd(&total, sum); }
    __syncthreads();
    // Underfilled grids share the budget by visible work. Once the target
    // is met, reserve it exclusively for tiles above twice the mean.
    const int threshold = n_long >= extra ? static_cast<int>(2 * total / n_long) : 0;
    sum                 = 0;
    for (int i = tid; i < n_long; i += blockDim.x) { sum += max(0, tiles[i].tiles - threshold); }
    if (sum) { atomicAdd(&weight, sum); }
    __syncthreads();
    for (int i = tid; i < n_long; i += blockDim.x) {
        auto& tile        = tiles[i];
        const int t       = tile.tiles;
        const auto w      = static_cast<unsigned long long>(max(0, t - threshold));
        const int share   = w ? static_cast<int>(extra * w / weight) : 0;
        // Outliers already have a base slot. Count it toward the wave target
        // to keep the last wave from being populated by only a few splits.
        const int target  = threshold && share ? max(2, share) : 1 + share;
        const int n       = max(1, min(min(cap, t / 24), target));
        const int base    = n > 1 ? atomicAdd(&n_partial, n) : 0;
        tile.num_splits   = n;
        tile.partial_base = base;
        if (n > 1) { tiles[atomicAdd(&n_merge, 1)].merge_tile = i; }
        const int slot = atomicAdd(&n_work, n);
        for (int j = 0; j < n; ++j) {
            work[slot + j] = {tile.q_start, tile.seq_end,        tile.tbl_row, i, j, n,
                              base,         common::div_up(t, n)};
        }
    }
    __syncthreads();
    if (!tid) {
        hdr[2] = n_work;
        hdr[3] = n_merge > 0;
        hdr[4] = n_merge;
    }
    sort_long_work(work, n_work, [](const auto& item) { return item.sort_key; });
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
    if (pool_splits <= 1) { return {}; }
    if (need > avail) { throw std::logic_error("causal ragged partial capacity exceeded"); }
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
        const auto table = plan.split.uses_partials
                               ? common::split_pool_bytes(batch.num_seqs, plan.split.pool_splits)
                               : 0;
        auto partials =
            plan.split.uses_partials
                ? slice_partials(static_cast<std::uint8_t*>(ws_ptr) + table, ws_bytes - table,
                                 geom.head_dim, geom.query_heads, 1, plan.split.pool_splits)
                : CausalPartialView{};
        CausalBatchedLaunchArgs args{
            .device_id  = q.device_id,
            .q          = q_ptr,
            .k_in       = k_ptr,
            .v_in       = v_ptr,
            .pos        = pos_p,
            .valid      = nullptr,
            .tbl_rows   = tbl_p,
            .out        = out_ptr,
            .geom       = geom,
            .width      = 1,
            .batch      = batch.num_seqs,
            .codec      = v_ops.kv.codec,
            .split      = plan.split,
            .paged      = paged,
            .partials   = partials,
            .mod        = mod,
            .split_plan = table ? static_cast<common::SplitPoolHeader*>(ws_ptr) : nullptr,
        };
        if (table) { launch_split_pool(args, stream); }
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
            auto partials =
                plan.split.uses_partials
                    ? slice_partials(static_cast<std::uint8_t*>(ws_ptr), ws_bytes, geom.head_dim,
                                     geom.query_heads, w, plan.split.pool_splits)
                    : CausalPartialView{};
            CausalBatchedLaunchArgs args{
                .device_id = q.device_id,
                .q         = q_ptr,
                .k_in      = k_ptr,
                .v_in      = v_ptr,
                .pos       = pos_p,
                .valid     = nullptr,
                .tbl_rows  = tbl_p,
                .out       = out_ptr,
                .geom      = geom,
                .width     = w,
                .batch     = 1,
                .codec     = v_ops.kv.codec,
                .split     = plan.split,
                .paged     = paged,
                .partials  = partials,
                .mod       = mod,
            };
            dispatch_grouped_by_codec(args, stream);
            return;
        }
        const auto plan =
            common::plan_causal_tiled_schedule(policy, geom, v_ops.kv.codec, w, 0, sms);
        auto partials = slice_partials(static_cast<std::uint8_t*>(ws_ptr), ws_bytes, geom.head_dim,
                                       geom.query_heads, w, plan.split.pool_splits);
        CausalBatchedLaunchArgs args{
            .device_id = q.device_id,
            .q         = q_ptr,
            .k_in      = k_ptr,
            .v_in      = v_ptr,
            .pos       = pos_p,
            .valid     = nullptr,
            .tbl_rows  = tbl_p,
            .out       = out_ptr,
            .geom      = geom,
            .width     = w,
            .batch     = 1,
            .codec     = v_ops.kv.codec,
            .split     = plan.split,
            .paged     = paged,
            .partials  = partials,
            .mod       = mod,
        };
        dispatch_tiled_by_codec(args, stream);
        return;
    }

    // =========================================================================
    // General Mixed Continuous-Batching Ragged Path:
    //   1. Coalesced ragged KV append (if k/v provided)
    //   2. GPU plan + LJF sort into short_segs (<= 16) and long_tiles (> 16)
    //   3. Native GroupedMMA on short_segs (via unified plan_causal_grouped_schedule)
    //   4. Native TiledMMA on long_tiles (via the sorted split worklist)
    // =========================================================================
    if (v_ops.appends_kv) {
        launch_causal_append_ragged(k_ptr, v_ptr, cu_p, tbl_p, pos_p, batch.num_seqs,
                                    batch.total_tokens, geom, v_ops.kv.codec, paged, mod.hadamard_k,
                                    mod.hadamard_v, stream);
    }

    const int long_tile_r = tier1_ok ? (is_mxfp8 ? 128 : 64) : common::kRaggedGeneralRows;
    const int max_short   = std::min(batch.num_seqs, batch.total_tokens);
    const auto layout =
        common::ragged_pool_layout(batch.total_tokens, max_short, long_tile_r, geom.query_heads,
                                   sms, tier1_ok ? policy.tiled_max_splits : 1);
    auto* ws_raw       = static_cast<std::uint8_t*>(ws_ptr);
    auto* hdr          = reinterpret_cast<std::int32_t*>(ws_raw);
    auto* short_segs   = reinterpret_cast<RaggedShortSegDesc*>(ws_raw + 64U);
    auto* long_tiles   = reinterpret_cast<RaggedLongTileDesc*>(ws_raw + layout.tile_offset);
    auto* work         = reinterpret_cast<RaggedLongWorkItem*>(ws_raw + layout.work_offset);
    auto* p_raw        = ws_raw + layout.partial_offset;
    const auto p_avail = ws_bytes - layout.partial_offset;
    build_ragged_plan_kernel<<<1, 256, 0, stream>>>(
        cu_p, tbl_p, pos_p, batch.num_seqs, batch.total_tokens, long_tile_r, mod.sliding_window,
        layout.extra, policy.tiled_max_splits, hdr, short_segs, long_tiles, work);
    CUDA_CHECK(cudaGetLastError());

    const bool has_long  = (batch.max_seqlen == 0 || batch.max_seqlen > kRaggedShortCap);
    const bool has_short = !has_long || batch.max_seqlen == 0 ||
                           (batch.num_seqs > 1 && batch.total_tokens > batch.max_seqlen);
    const int max_other_seq =
        (has_long && batch.max_seqlen > 0 && batch.num_seqs >= 2)
            ? ((batch.total_tokens - batch.max_seqlen) - (batch.num_seqs - 2))
            : kRaggedShortCap;

    if (has_short) {
        int max_short_w = std::min(kRaggedShortCap, batch.total_tokens);
        if (!has_long && batch.max_seqlen > 0) {
            max_short_w = batch.max_seqlen;
        } else if (has_long && batch.max_seqlen > 0 && batch.num_seqs >= 2) {
            max_short_w = std::clamp(max_other_seq, 1, kRaggedShortCap);
        }
        const int eff_short_b = (has_long && batch.max_seqlen > 0)
                                    ? std::max(1, std::min(batch.num_seqs - 1, max_short))
                                    : std::max(1, max_short);
        const auto schedule =
            tier1_ok ? common::plan_causal_grouped_schedule : common::plan_causal_general_schedule;
        const auto plan  = schedule(policy, geom, v_ops.kv.codec, eff_short_b, max_short_w, sms);
        const auto table = plan.split.uses_partials
                               ? common::split_pool_bytes(eff_short_b, plan.split.pool_splits)
                               : 0;
        auto partials    = plan.split.uses_partials
                               ? slice_partials(p_raw + table, p_avail - table, geom.head_dim,
                                                geom.query_heads, max_short_w, plan.split.pool_splits)
                               : CausalPartialView{};
        CausalBatchedLaunchArgs sargs{
            .device_id    = q.device_id,
            .q            = q_ptr,
            .k_in         = nullptr,
            .v_in         = nullptr,
            .pos          = pos_p,
            .valid        = nullptr,
            .tbl_rows     = tbl_p,
            .out          = out_ptr,
            .geom         = geom,
            .width        = max_short_w,
            .batch        = eff_short_b,
            .codec        = v_ops.kv.codec,
            .split        = plan.split,
            .paged        = paged,
            .partials     = partials,
            .mod          = mod,
            .split_plan   = table ? reinterpret_cast<common::SplitPoolHeader*>(p_raw) : nullptr,
            .ragged_short = short_segs,
            .ragged_long  = nullptr,
            .ragged_hdr   = hdr,
        };
        if (table) { launch_split_pool(sargs, stream); }
        if (tier1_ok) {
            dispatch_grouped_by_codec(sargs, stream);
        } else {
            launch_causal_general_batched(sargs, stream);
        }
    }

    if (has_long && !tier1_ok) {
        const dim3 grid(static_cast<unsigned>(layout.max_tiles),
                        static_cast<unsigned>(geom.query_heads), 1U);
        causal_ragged_general_kernel<<<grid, 32 * common::kRaggedGeneralRows, 0, stream>>>(
            q_ptr, pos_p, hdr, long_tiles, geom.head_dim, geom.query_heads, geom.kv_heads,
            v_ops.kv.codec, paged, mod, out_ptr);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (has_long && layout.max_tiles > 0) {
        auto partials = slice_partials(p_raw, p_avail, geom.head_dim, geom.query_heads, long_tile_r,
                                       layout.partial_slots);
        CausalBatchedLaunchArgs largs{
            .device_id    = q.device_id,
            .q            = q_ptr,
            .k_in         = nullptr,
            .v_in         = nullptr,
            .pos          = pos_p,
            .valid        = nullptr,
            .tbl_rows     = tbl_p,
            .out          = out_ptr,
            .geom         = geom,
            .width        = batch.total_tokens,
            .batch        = 1,
            .codec        = v_ops.kv.codec,
            .split        = {layout.work_slots, policy.tiled_max_splits, 24, 64, layout.extra > 0},
            .paged        = paged,
            .partials     = partials,
            .mod          = mod,
            .ragged_short = nullptr,
            .ragged_long  = long_tiles,
            .ragged_long_work  = work,
            .ragged_hdr        = hdr,
            .ragged_max_merges = std::min(layout.max_tiles, layout.extra),
        };
        dispatch_tiled_by_codec(largs, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
