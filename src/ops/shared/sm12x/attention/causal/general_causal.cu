#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/sm12x/attention/causal/grouped_mma.cuh"

namespace ninfer::ops::sm12x_attn {
namespace {

__device__ __forceinline__ context::KvQuantFormat general_k_quant(common::KvCodecKind c) {
    switch (c) {
    case common::KvCodecKind::Int8G64: return context::KvQuantFormat::Int8Group64F16;
    case common::KvCodecKind::Fp8G128:
    case common::KvCodecKind::K8V4: return context::KvQuantFormat::Fp8Group128Ue8m0;
    case common::KvCodecKind::Nvfp4G16: return context::KvQuantFormat::Nvfp4Group16Ue4m3;
    default: return context::KvQuantFormat::None;
    }
}

__device__ __forceinline__ context::KvQuantFormat general_v_quant(common::KvCodecKind c) {
    switch (c) {
    case common::KvCodecKind::Int8G64: return context::KvQuantFormat::Int8Group64F16;
    case common::KvCodecKind::Fp8G128: return context::KvQuantFormat::Fp8Group128Ue8m0;
    case common::KvCodecKind::Nvfp4G16:
    case common::KvCodecKind::K8V4: return context::KvQuantFormat::Nvfp4Group16Ue4m3;
    default: return context::KvQuantFormat::None;
    }
}

// Tier 2 General Persistent Causal Paged Attention:
// Supports ANY D in [16, 256] (multiple of 8), ANY GQA, ALL 5 KV formats + Bf16Bf16,
// Paged Causal SWA, CP striping (cp_size > 1), HostDirect, logit_softcap, sinks, output_gate, lse_out!
__global__ void causal_general_batched_kernel(CausalBatchedLaunchArgs args, int q_tiles_per_head) {
    constexpr int kWarps = 4;
    const int worker_id  = static_cast<int>(blockIdx.x);
    const int y_id       = static_cast<int>(blockIdx.y);
    const int kv_head    = y_id / q_tiles_per_head;
    const int q_tile     = y_id - kv_head * q_tiles_per_head;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;

    __shared__ DeviceSplitPoolSmem pool_smem;

    common::SequenceSplitSlice slice{};
    if (!args.split.uses_partials) {
        if (worker_id >= args.batch) { return; }
        slice.batch        = worker_id;
        slice.local_split  = 0;
        slice.num_splits   = 1;
        slice.partial_base = worker_id;
        slice.tile_begin   = 0;
        slice.tile_end     = causal_seq_visible_tiles(args, worker_id);
    } else {
        populate_split_pool_smem(pool_smem, args.split, args.batch, tid,
                                 [&](int b) { return causal_seq_visible_tiles(args, b); });
        slice = common::resolve_pool_worker(pool_smem.tiles, pool_smem.splits, pool_smem.offsets,
                                            args.batch, worker_id);
        if (slice.batch < 0) {
            ninfer::pdl::trigger_dependents();
            return;
        }
    }

    const int b          = slice.batch;
    const int valid      = causal_seq_valid(args, b);
    const int D          = args.geom.head_dim;
    const int q_heads    = args.geom.query_heads;
    const int group_size = q_heads / args.geom.kv_heads;
    const int width      = args.width;
    const int row_count  = width * group_size;
    const int row_base   = q_tile * 16;

    const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * width * q_heads * D;
    const __nv_bfloat16* q_ptr     = args.q + q_batch_off;
    __nv_bfloat16* out_ptr         = args.out + q_batch_off;
    const __nv_bfloat16* gate_base =
        args.mod.output_gate != nullptr ? (args.mod.output_gate + q_batch_off) : nullptr;
    float* lse_ptr =
        args.mod.lse_out != nullptr
            ? (args.mod.lse_out + static_cast<std::int64_t>(b) * width * q_heads)
            : nullptr;

    if (valid <= 0) {
        if (!args.split.uses_partials) {
            for (int r = warp; r < 16; r += kWarps) {
                const int gr = row_base + r;
                if (gr >= row_count) { break; }
                const int tok = gr / group_size;
                const int qh  = kv_head * group_size + (gr - tok * group_size);
                __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
                for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    const std::int32_t* bpos = args.pos + static_cast<std::int64_t>(b) * width;
    const int p_first        = bpos[0];
    const int p_last         = bpos[valid - 1];
    const int k_begin =
        (args.mod.sliding_window > 0U && p_first + 1 > static_cast<int>(args.mod.sliding_window))
            ? (p_first + 1 - static_cast<int>(args.mod.sliding_window))
            : 0;
    const int kt          = args.split.key_tile;
    const int split_k0    = k_begin + slice.tile_begin * kt;
    const int split_k1    = min(p_last + 1, k_begin + slice.tile_end * kt);
    const std::int32_t table_row = args.tbl_rows[b];
    const auto kq         = general_k_quant(args.codec);
    const auto vq         = general_v_quant(args.codec);

    for (int r = warp; r < 16; r += kWarps) {
        const int gr = row_base + r;
        if (gr >= row_count) { break; }
        const int tok   = gr / group_size;
        const int qh    = kv_head * group_size + (gr - tok * group_size);
        const bool live = tok < valid;
        const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + qh;

        if (!live) {
            if (slice.num_splits == 1) {
                __nv_bfloat16* dst = out_ptr + row_off * D;
                for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) { lse_ptr[row_off] = -CUDART_INF_F; }
            }
            continue;
        }

        const __nv_bfloat16* q_row = q_ptr + row_off * D;
        float q_reg[8], o_reg[8];
        __shared__ float s_qrot[kWarps * 256];
        if (D == 256 && args.mod.hadamard_k) {
            float tmp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { tmp[i] = __bfloat162float(q_row[lane * 8 + i]); }
            hadamard_d256_warp_contiguous(tmp, lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) { s_qrot[warp * 256 + lane * 8 + i] = tmp[i]; }
            __syncwarp();
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                q_reg[c] = s_qrot[warp * 256 + c * 32 + lane];
                o_reg[c] = 0.0F;
            }
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                q_reg[c]    = d < D ? __bfloat162float(q_row[d]) : 0.0F;
                o_reg[c]    = 0.0F;
            }
        }

        float m = (slice.local_split == 0) ? load_sink_logit(args.mod, qh) : -CUDART_INF_F;
        float l = isfinite(m) ? 1.0F : 0.0F;
        const int qpos = bpos[tok];
        const int qmin =
            (args.mod.sliding_window > 0U && qpos + 1 > static_cast<int>(args.mod.sliding_window))
                ? (qpos + 1 - static_cast<int>(args.mod.sliding_window))
                : 0;
        const int row_k0 = max(split_k0, qmin);
        const int row_k1 = min(split_k1, qpos + 1);

        for (int kp = row_k0; kp < row_k1; ++kp) {
            const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> args.paged.page_shift;
            const std::uint32_t tip  = static_cast<std::uint32_t>(kp) & args.paged.page_mask;
            const std::uint64_t poff = resolve_logical_page_offset_any(args.paged, table_row, lp);
            if (poff == context::kInvalidByteOffset) { continue; }
            const std::uint8_t* page_ptr = args.paged.arena_base + poff;
            float k_reg[8], v_reg[8];
            kv_load_decoded_warp(page_ptr, args.paged.k_data_off, args.paged.k_scale_off, kq, false,
                                 D, kv_head, tip, args.paged.block_tokens, lane, k_reg);
            kv_load_decoded_warp(page_ptr, args.paged.v_data_off, args.paged.v_scale_off, vq,
                                 args.paged.v_is_f16, D, kv_head, tip, args.paged.block_tokens,
                                 lane, v_reg);
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { dot = fmaf(q_reg[c], k_reg[c], dot); }
            dot = common::warp_sum<32>(dot);
            const float s      = apply_softcap_if(dot * args.mod.scale, args.mod.logit_softcap);
            const float next_m = fmaxf(m, s);
            const float alpha  = isfinite(m) ? expf(m - next_m) : 0.0F;
            const float w      = expf(s - next_m);
            l                  = fmaf(l, alpha, w);
            m                  = next_m;
#pragma unroll
            for (int c = 0; c < 8; ++c) { o_reg[c] = fmaf(w, v_reg[c], o_reg[c] * alpha); }
        }

        if (slice.num_splits == 1) {
            const float inv_l         = l > 0.0F ? (1.0F / l) : 0.0F;
            __nv_bfloat16* dst        = out_ptr + row_off * D;
            const __nv_bfloat16* gptr = gate_base != nullptr ? (gate_base + row_off * D) : nullptr;
            if (D == 256 && args.mod.hadamard_v) {
#pragma unroll
                for (int c = 0; c < 8; ++c) { s_qrot[warp * 256 + c * 32 + lane] = o_reg[c] * inv_l; }
                __syncwarp();
                float tmp[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) { tmp[i] = s_qrot[warp * 256 + lane * 8 + i]; }
                hadamard_d256_warp_contiguous(tmp, lane);
                if (gptr != nullptr) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tmp[i] *= common::sigmoid(__bfloat162float(gptr[lane * 8 + i]));
                    }
                }
                common::store_vec(dst + lane * 8,
                                  make_uint4(common::pack_bf16x2(tmp[0], tmp[1]),
                                             common::pack_bf16x2(tmp[2], tmp[3]),
                                             common::pack_bf16x2(tmp[4], tmp[5]),
                                             common::pack_bf16x2(tmp[6], tmp[7])));
            } else {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) {
                        float val = o_reg[c] * inv_l;
                        if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
                        dst[d] = __float2bfloat16_rn(val);
                    }
                }
            }
            if (lse_ptr != nullptr && lane == 0) { lse_ptr[row_off] = natural_lse(m, l); }
        } else {
            const int slot          = slice.partial_base + slice.local_split;
            const std::int64_t prow = causal_partial_row(slot, tok, qh, width, q_heads);
            float* dst              = args.partials.acc + prow * D;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) { dst[d] = o_reg[c]; }
            }
            if (lane == 0) {
                args.partials.m[prow] = m;
                args.partials.l[prow] = l;
            }
        }
    }

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
}

} // namespace

void launch_causal_general_batched(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.k_in != nullptr) { launch_causal_append_batched(args, stream); }
    const int qtiles = common::div_up(args.width * args.geom.group_size(), 16);
    const dim3 grid(static_cast<unsigned>(args.split.pool_splits),
                    static_cast<unsigned>(args.geom.kv_heads * qtiles), 1U);
    causal_general_batched_kernel<<<grid, 128, 0, stream>>>(args, qtiles);
    CUDA_CHECK(cudaGetLastError());
    if (args.split.uses_partials) {
        launch_causal_batched_merge(args, qtiles, 16, false, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
