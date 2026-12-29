#include "cuda_bridge.h"
#include "shared/sm12x/attention/packed/flash_kernel.cuh"

namespace ninfer::ops::sm12x_attn {
namespace {

// Tier 2 general warp-per-query kernel: supports any D in [16, 256] (multiple of 8), any GQA,
// causal/non-causal, logit_softcap, sinks, output_gate, and lse_out.
__global__ void packed_general_warp_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const PackedAttentionTile* __restrict__ tiles,
    std::int32_t tokens, std::int32_t uniform_seg, std::int32_t head_dim, std::int32_t q_heads,
    std::int32_t group_size, bool causal, std::int32_t causal_block_size, std::int64_t q_stride,
    std::int64_t k_stride, std::int64_t v_stride, DeviceMathModifiers mod,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kWarpsPerBlock = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    PackedAttentionTile tile;
    if (tiles != nullptr) {
        tile = tiles[blockIdx.x];
    } else if (uniform_seg > 0) {
        const int tps    = (uniform_seg + 15) / 16;
        const int seg    = static_cast<int>(blockIdx.x) / tps;
        const int in_seg = static_cast<int>(blockIdx.x) - seg * tps;
        const int begin  = seg * uniform_seg;
        tile = {begin + in_seg * 16, begin, begin + uniform_seg, 0};
    } else {
        tile = {static_cast<std::int32_t>(blockIdx.x) * 16, 0, tokens, 0};
    }
    if (tile.q0 < 0 || tile.q0 >= tile.end) { return; }

    const int head    = static_cast<int>(blockIdx.y);
    const int kv_head = head / group_size;

    for (int r = warp; r < 16; r += kWarpsPerBlock) {
        const int q_tok = tile.q0 + r;
        if (q_tok >= tile.end) { break; }
        const __nv_bfloat16* q_row = q + static_cast<std::int64_t>(q_tok) * q_stride +
                                     static_cast<std::int64_t>(head) * head_dim;
        float q_reg[8];
        float o_reg[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            q_reg[c]    = d < head_dim ? __bfloat162float(q_row[d]) : 0.0F;
            o_reg[c]    = 0.0F;
        }
        float m = load_sink_logit(mod, head);
        float l = isfinite(m) ? 1.0F : 0.0F;
        const int k_end =
            causal_block_size > 0
                ? min(tile.end, tile.begin + (((q_tok - tile.begin) / causal_block_size + 1) *
                                              causal_block_size))
                : (causal ? min(tile.end, q_tok + 1) : tile.end);

        for (int kt = tile.begin; kt < k_end; ++kt) {
            const __nv_bfloat16* k_row = k + static_cast<std::int64_t>(kt) * k_stride +
                                         static_cast<std::int64_t>(kv_head) * head_dim;
            const __nv_bfloat16* v_row = v + static_cast<std::int64_t>(kt) * v_stride +
                                         static_cast<std::int64_t>(kv_head) * head_dim;
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < head_dim) { dot = fmaf(q_reg[c], __bfloat162float(k_row[d]), dot); }
            }
            dot = common::warp_sum<32>(dot);
            const float s = apply_softcap_if(dot * mod.scale, mod.logit_softcap);
            const float next_m = fmaxf(m, s);
            const float alpha  = isfinite(m) ? expf(m - next_m) : 0.0F;
            const float w      = expf(s - next_m);
            l = fmaf(l, alpha, w);
            m = next_m;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < head_dim) {
                    o_reg[c] = fmaf(w, __bfloat162float(v_row[d]), o_reg[c] * alpha);
                }
            }
        }

        const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
        const std::int64_t row_idx = static_cast<std::int64_t>(q_tok) * q_heads + head;
        __nv_bfloat16* dst = out + row_idx * head_dim;
        const __nv_bfloat16* gate =
            mod.output_gate != nullptr ? (mod.output_gate + row_idx * head_dim) : nullptr;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            if (d < head_dim) {
                float val = o_reg[c] * inv_l;
                if (gate != nullptr) { val *= common::sigmoid(__bfloat162float(gate[d])); }
                dst[d] = __float2bfloat16_rn(val);
            }
        }
        if (mod.lse_out != nullptr && lane == 0) { mod.lse_out[row_idx] = natural_lse(m, l); }
    }
}

} // namespace

void launch_noncausal_general(const Tensor& q, const Tensor& k, const Tensor& v,
                              const common::ValidatedDenseOperands& desc, AttentionHeadGeometry g,
                              const PackedAttentionTile* tiles, std::int32_t query_tiles,
                              std::int32_t uniform_seg, bool causal,
                              const AttentionMathOptions& opts, Tensor& out, cudaStream_t stream) {
    const bool simple_math = opts.logit_softcap == 0.0F && opts.sinks == nullptr &&
                             opts.output_gate == nullptr && opts.causal_block_size == 0;
    if (g.head_dim == 128 && simple_math && tiles == nullptr) {
        // Tier 1 D=128 MMA fast path for uniform/single-segment packed attention
        float* lse = opts.lse_out != nullptr ? static_cast<float*>(opts.lse_out->data) : nullptr;
        const std::int32_t qtiles_64 =
            uniform_seg > 0 ? ((desc.tokens / uniform_seg) * common::div_up(uniform_seg, 64))
                            : common::div_up(desc.tokens, 64);
        if (causal) {
            launch_packed_flash_mma<64, 32, 128, 2, 128, true>(
                q, k, v, desc, g, nullptr, qtiles_64, uniform_seg, lse, out, stream);
        } else {
            launch_packed_flash_mma<64, 32, 128, 2, 128, false>(
                q, k, v, desc, g, nullptr, qtiles_64, uniform_seg, lse, out, stream);
        }
        return;
    }

    const auto mod = make_device_modifiers(opts, desc.scale);
    const dim3 grid(static_cast<unsigned>(query_tiles), static_cast<unsigned>(g.query_heads), 1U);
    packed_general_warp_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), tiles, desc.tokens, uniform_seg, g.head_dim,
        g.query_heads, g.group_size(), causal, opts.causal_block_size, desc.q_stride,
        desc.k_stride, desc.v_stride, mod, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x_attn
