#include "shared/sm12x/attention/csa2/attention_launch.h"
#include "shared/sm12x/attention/csa2/attention_mma.cuh"

#include "common/activation_packet_encoding.h"
#include "common/attention/csa2_operands.h"
#include "common/base/operands.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x_attn::csa2 {
namespace {

// ============================================================================
// General reference-exact fallback kernel for arbitrary valid Csa2Geometry
// (e.g. head_dim != 512 or query_heads not divisible by 16).
// 1 warp (32 lanes) per (q_idx, head), 4 warps (128 threads) per CTA.
// ============================================================================
__device__ __forceinline__ float decode_swa_elem_d(const std::uint8_t* slot, float planar_scale,
                                                   int d, int head_dim,
                                                   context::KvQuantFormat q) {
    if (q == context::KvQuantFormat::None) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(slot)[d]);
    }
    if (q == context::KvQuantFormat::Fp8PerTokenFp32) {
        return common::decode_e4m3(slot[d]) * planar_scale;
    }
    const int gshift = (q == context::KvQuantFormat::Fp8Group32Ue8m0) ? 5 : 7;
    return common::decode_e4m3(slot[d]) * common::ue8m0_to_float(slot[head_dim + (d >> gshift)]);
}

__device__ __forceinline__ float decode_comp_elem_d(const CompSlotPtrs& p, int d,
                                                    context::KvQuantFormat q) {
    if (q == context::KvQuantFormat::None) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.codes)[d]);
    }
    if (q == context::KvQuantFormat::Fp8PerTokenFp32) {
        return common::decode_e4m3(p.codes[d]) * (*reinterpret_cast<const float*>(p.scales));
    }
    if (q == context::KvQuantFormat::Fp8Group128Ue8m0) {
        return common::decode_e4m3(p.codes[d]) * common::ue8m0_to_float(p.scales[d >> 7]);
    }
    const std::uint8_t packed = p.codes[d >> 1];
    const float2 pair         = common::decode_nvfp4_e2m1x2(packed);
    const float val           = (d & 1) ? pair.y : pair.x;
    return val * common::decode_e4m3(p.scales[d >> 4]);
}

__device__ __forceinline__ void general_write_empty_row(const Csa2AttnArgs& a,
                                                        std::int64_t row_id, int q_idx, int h,
                                                        int D, int lane, bool has_sink) {
    if (a.out != nullptr) {
        __nv_bfloat16* dst = a.out + row_id * D;
        for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
    }
    if (a.pkt_bf16 != nullptr) {
        __nv_bfloat16* dst = a.pkt_bf16 + row_id * D;
        for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
    }
    if (a.pkt_kind != kCsa2PktNone) {
        std::uint8_t* c_dst = a.pkt_codes + row_id * D;
        for (int d = lane; d < D; d += 32) { c_dst[d] = 0U; }
        if (a.pkt_kind == kCsa2PktFp8Row && a.pkt_heads_per_tok == 1 && lane == 0) {
            static_cast<float*>(a.pkt_scales)[row_id] = 0.0F;
        } else if (a.pkt_kind == kCsa2PktMxfp8) {
            const int num_g = D >> 5;
            for (int g = lane; g < num_g; g += 32) {
                static_cast<std::uint8_t*>(a.pkt_scales)[row_id * num_g + g] = 127U;
            }
        } else if (a.pkt_kind == kCsa2PktFp8Block) {
            const int num_b   = D >> 7;
            const int pkt_tok = q_idx * a.pkt_groups + (h / a.pkt_heads_per_tok);
            const int h_in    = h % a.pkt_heads_per_tok;
            for (int b = lane; b < num_b; b += 32) {
                const int kb = h_in * num_b + b;
                static_cast<float*>(a.pkt_scales)[static_cast<std::int64_t>(kb) * a.pkt_tokens +
                                                  pkt_tok] = 0.0F;
            }
        }
    }
    if (a.lse_out != nullptr && lane == 0) {
        a.lse_out[row_id] = has_sink ? a.attn_sink[h] : kNegInf;
    }
}

__device__ __forceinline__ float general_apply_inv_rope(const Csa2AttnArgs& a, int qpos, int d,
                                                        int D, float val) {
    const float other = __shfl_xor_sync(0xffffffffU, val, 1);
    if (a.rope_dim <= 0 || d < a.rope_offset || d >= D) { return val; }
    const int pair  = (d - a.rope_offset) >> 1;
    const float2 cs = compute_inv_rope_cs(a, qpos, pair);
    return ((d & 1) == 0) ? fmaf(val, cs.x, -other * cs.y) : fmaf(val, cs.x, other * cs.y);
}

__global__ __launch_bounds__(256) void csa2_quantize_fp8_row_general_kernel(
    const __nv_bfloat16* __restrict__ src, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int k, int tokens) {
    __shared__ float warp_maxima[8];
    __shared__ float tok_scale;
    const int tok  = static_cast<int>(blockIdx.x);
    if (tok >= tokens) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row = src + static_cast<std::int64_t>(tok) * k;
    float amax               = 0.0F;
    for (int i = tid; i < k; i += 256) { amax = fmaxf(amax, fabsf(__bfloat162float(row[i]))); }
    amax = common::warp_max<32>(amax);
    if (lane == 0) { warp_maxima[warp] = amax; }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? warp_maxima[lane] : 0.0F;
        m       = common::warp_max<32>(m);
        if (lane == 0) {
            tok_scale   = (m > 0.0F) ? fmaxf(m / 448.0F, 1.0e-30F) : 0.0F;
            scales[tok] = tok_scale;
        }
    }
    __syncthreads();
    const float inv_s = (tok_scale > 0.0F) ? (1.0F / tok_scale) : 0.0F;
    std::uint8_t* dst = codes + static_cast<std::int64_t>(tok) * k;
    for (int i = tid; i < k; i += 256) {
        dst[i] = common::fp8_quant_code(__bfloat162float(row[i]), inv_s);
    }
}

__global__ __launch_bounds__(128) void csa2_attention_general_kernel(
    const __grid_constant__ Csa2AttnArgs a, context::KvQuantFormat swa_quant,
    context::KvQuantFormat comp_quant) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const std::int64_t row_id = static_cast<std::int64_t>(blockIdx.x) * 4 + warp;
    const std::int64_t total_rows =
        static_cast<std::int64_t>(a.total_q) * static_cast<std::int64_t>(a.query_heads);
    if (row_id >= total_rows) { return; }

    const int q_idx = static_cast<int>(row_id / a.query_heads);
    const int h     = static_cast<int>(row_id - static_cast<std::int64_t>(q_idx) * a.query_heads);
    const int D     = a.head_dim;

    const QueryDomain dom = resolve_query_domain(a, q_idx);
    if (!dom.live) {
        general_write_empty_row(a, row_id, q_idx, h, D, lane, false);
        return;
    }

    const int qpos             = a.positions[q_idx];
    const __nv_bfloat16* q_ptr = a.query + row_id * D;
    const int swa_total        = dom.hist_count + dom.temp_count;
    const int comp_total       = dom.comp_count;

    constexpr int kMaxRegElems = 32;
    const int elems_per_lane   = (D + 31) >> 5;

    if (elems_per_lane <= kMaxRegElems) {
        float q_reg[kMaxRegElems]{};
        float o_reg[kMaxRegElems]{};
        for (int i = 0; i < elems_per_lane; ++i) {
            const int d = i * 32 + lane;
            if (d < D) { q_reg[i] = __bfloat162float(q_ptr[d]); }
        }

        float m_nat = kNegInf;
        float l_sum = 0.0F;

        auto attend_swa_key = [&](int k) {
            const std::uint8_t* slot = swa_slot_ptr(a, dom, k);
            const float planar_sc =
                (swa_quant == context::KvQuantFormat::Fp8PerTokenFp32)
                    ? *swa_slot_scale_ptr(a, dom, k)
                    : 1.0F;
            float kv_reg[kMaxRegElems];
            float dot = 0.0F;
            for (int i = 0; i < elems_per_lane; ++i) {
                const int d = i * 32 + lane;
                float kv    = 0.0F;
                if (d < D) {
                    kv  = decode_swa_elem_d(slot, planar_sc, d, D, swa_quant);
                    dot = fmaf(q_reg[i], kv, dot);
                }
                kv_reg[i] = kv;
            }
            const float logit   = common::warp_sum<32>(dot) * a.scale;
            const float new_max = fmaxf(m_nat, logit);
            const float alpha   = isfinite(m_nat) ? expf(m_nat - new_max) : 0.0F;
            const float w       = expf(logit - new_max);
            m_nat               = new_max;
            l_sum               = fmaf(l_sum, alpha, w);
            for (int i = 0; i < elems_per_lane; ++i) { o_reg[i] = fmaf(o_reg[i], alpha, w * kv_reg[i]); }
        };

        for (int k = 0; k < swa_total; ++k) { attend_swa_key(k); }

        for (int k = 0; k < comp_total; ++k) {
            const CompSlotPtrs p = comp_slot_ptrs(a, dom, k);
            if (p.codes == nullptr) { continue; }
            float kv_reg[kMaxRegElems];
            float dot = 0.0F;
            for (int i = 0; i < elems_per_lane; ++i) {
                const int d = i * 32 + lane;
                float kv    = 0.0F;
                if (d < D) {
                    kv  = decode_comp_elem_d(p, d, comp_quant);
                    dot = fmaf(q_reg[i], kv, dot);
                }
                kv_reg[i] = kv;
            }
            const float logit   = common::warp_sum<32>(dot) * a.scale;
            const float new_max = fmaxf(m_nat, logit);
            const float alpha   = isfinite(m_nat) ? expf(m_nat - new_max) : 0.0F;
            const float w       = expf(logit - new_max);
            m_nat               = new_max;
            l_sum               = fmaf(l_sum, alpha, w);
            for (int i = 0; i < elems_per_lane; ++i) { o_reg[i] = fmaf(o_reg[i], alpha, w * kv_reg[i]); }
        }

        const bool has_sink = (a.attn_sink != nullptr);
        const float sv      = has_sink ? a.attn_sink[h] : 0.0F;
        float out_scale     = 0.0F;
        float row_lse       = kNegInf;
        finalize_row_with_sink(m_nat * kLog2E, l_sum, has_sink, sv, out_scale, row_lse);

        float row_amax = 0.0F;
        for (int i = 0; i < elems_per_lane; ++i) {
            const int d = i * 32 + lane;
            float val   = (d < D) ? (o_reg[i] * out_scale) : 0.0F;
            if (a.rope_dim > 0) { val = general_apply_inv_rope(a, qpos, d, D, val); }
            o_reg[i] = val;
            if (d < D) {
                row_amax = fmaxf(row_amax, fabsf(val));
                if (a.out != nullptr) { a.out[row_id * D + d] = __float2bfloat16_rn(val); }
                if (a.pkt_bf16 != nullptr) { a.pkt_bf16[row_id * D + d] = __float2bfloat16_rn(val); }
            }
        }
        if (a.pkt_kind == kCsa2PktMxfp8) {
            const int num_g = D >> 5;
            for (int i = 0; i < num_g; ++i) {
                const float gmax = common::warp_max<32>(fabsf(o_reg[i]));
                const auto sc    = common::fp8_ue8m0_scale(gmax);
                if (lane == 0) {
                    static_cast<std::uint8_t*>(a.pkt_scales)[row_id * num_g + i] = sc.scale;
                }
                a.pkt_codes[row_id * D + i * 32 + lane] =
                    common::fp8_quant_code(o_reg[i], sc.inverse_scale);
            }
        } else if (a.pkt_kind == kCsa2PktFp8Block) {
            const int num_b   = D >> 7;
            const int pkt_tok = q_idx * a.pkt_groups + (h / a.pkt_heads_per_tok);
            const int h_in    = h % a.pkt_heads_per_tok;
            for (int b = 0; b < num_b; ++b) {
                float bmax = 0.0F;
                for (int k = 0; k < 4; ++k) { bmax = fmaxf(bmax, fabsf(o_reg[b * 4 + k])); }
                bmax              = common::warp_max<32>(bmax);
                const float scale = (bmax > 0.0F) ? fmaxf(bmax / 448.0F, 1.0e-30F) : 0.0F;
                const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
                if (lane == 0) {
                    const int kb = h_in * num_b + b;
                    static_cast<float*>(a.pkt_scales)[static_cast<std::int64_t>(kb) * a.pkt_tokens +
                                                      pkt_tok] = scale;
                }
                for (int k = 0; k < 4; ++k) {
                    a.pkt_codes[row_id * D + (b * 4 + k) * 32 + lane] =
                        common::fp8_quant_code(o_reg[b * 4 + k], inv_s);
                }
            }
        } else if (a.pkt_kind == kCsa2PktFp8Row && a.pkt_heads_per_tok == 1) {
            row_amax          = common::warp_max<32>(row_amax);
            const float scale = (row_amax > 0.0F) ? fmaxf(row_amax / 448.0F, 1.0e-30F) : 0.0F;
            const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
            if (lane == 0) { static_cast<float*>(a.pkt_scales)[row_id] = scale; }
            for (int i = 0; i < elems_per_lane; ++i) {
                const int d = i * 32 + lane;
                if (d < D) { a.pkt_codes[row_id * D + d] = common::fp8_quant_code(o_reg[i], inv_s); }
            }
        }
        if (a.lse_out != nullptr && lane == 0) { a.lse_out[row_id] = row_lse; }
        return;
    }

    const bool has_sink = (a.attn_sink != nullptr);
    float m_nat         = has_sink ? a.attn_sink[h] : kNegInf;
    for (int k = 0; k < swa_total; ++k) {
        const std::uint8_t* slot = swa_slot_ptr(a, dom, k);
        const float planar_sc =
            (swa_quant == context::KvQuantFormat::Fp8PerTokenFp32) ? *swa_slot_scale_ptr(a, dom, k)
                                                                   : 1.0F;
        float dot = 0.0F;
        for (int d = lane; d < D; d += 32) {
            dot = fmaf(__bfloat162float(q_ptr[d]),
                       decode_swa_elem_d(slot, planar_sc, d, D, swa_quant), dot);
        }
        m_nat = fmaxf(m_nat, common::warp_sum<32>(dot) * a.scale);
    }
    for (int k = 0; k < comp_total; ++k) {
        const CompSlotPtrs p = comp_slot_ptrs(a, dom, k);
        if (p.codes == nullptr) { continue; }
        float dot = 0.0F;
        for (int d = lane; d < D; d += 32) {
            dot = fmaf(__bfloat162float(q_ptr[d]), decode_comp_elem_d(p, d, comp_quant), dot);
        }
        m_nat = fmaxf(m_nat, common::warp_sum<32>(dot) * a.scale);
    }
    if (!isfinite(m_nat)) {
        general_write_empty_row(a, row_id, q_idx, h, D, lane, false);
        return;
    }
    float denom = has_sink ? expf(a.attn_sink[h] - m_nat) : 0.0F;
    for (int d_base = 0; d_base < D; d_base += 32) {
        const int d = d_base + lane;
        float acc   = 0.0F;
        for (int k = 0; k < swa_total; ++k) {
            const std::uint8_t* slot = swa_slot_ptr(a, dom, k);
            const float planar_sc =
                (swa_quant == context::KvQuantFormat::Fp8PerTokenFp32)
                    ? *swa_slot_scale_ptr(a, dom, k)
                    : 1.0F;
            float dot = 0.0F;
            for (int j = lane; j < D; j += 32) {
                dot = fmaf(__bfloat162float(q_ptr[j]),
                           decode_swa_elem_d(slot, planar_sc, j, D, swa_quant), dot);
            }
            const float w = expf(common::warp_sum<32>(dot) * a.scale - m_nat);
            if (d_base == 0) { denom += w; }
            if (d < D) { acc = fmaf(w, decode_swa_elem_d(slot, planar_sc, d, D, swa_quant), acc); }
        }
        for (int k = 0; k < comp_total; ++k) {
            const CompSlotPtrs p = comp_slot_ptrs(a, dom, k);
            if (p.codes == nullptr) { continue; }
            float dot = 0.0F;
            for (int j = lane; j < D; j += 32) {
                dot = fmaf(__bfloat162float(q_ptr[j]), decode_comp_elem_d(p, j, comp_quant), dot);
            }
            const float w = expf(common::warp_sum<32>(dot) * a.scale - m_nat);
            if (d_base == 0) { denom += w; }
            if (d < D) { acc = fmaf(w, decode_comp_elem_d(p, d, comp_quant), acc); }
        }
        float val = (d < D) ? (acc / denom) : 0.0F;
        if (a.rope_dim > 0) { val = general_apply_inv_rope(a, qpos, d, D, val); }
        if (d < D) {
            if (a.out != nullptr) { a.out[row_id * D + d] = __float2bfloat16_rn(val); }
            if (a.pkt_bf16 != nullptr) { a.pkt_bf16[row_id * D + d] = __float2bfloat16_rn(val); }
        }
        if (a.pkt_kind == kCsa2PktMxfp8) {
            const float gmax = common::warp_max<32>(fabsf(val));
            const auto sc    = common::fp8_ue8m0_scale(gmax);
            if (lane == 0) {
                static_cast<std::uint8_t*>(a.pkt_scales)[row_id * (D >> 5) + (d_base >> 5)] =
                    sc.scale;
            }
            if (d < D) { a.pkt_codes[row_id * D + d] = common::fp8_quant_code(val, sc.inverse_scale); }
        }
    }
    if (a.lse_out != nullptr && lane == 0) { a.lse_out[row_id] = m_nat + logf(denom); }
}

template <context::KvQuantFormat SwaQ, context::KvQuantFormat CompQ, int BlockN, int HeadGroups,
          int Parts, int MinBlocks>
void submit_mma(const Csa2AttnArgs& a, int dev, cudaStream_t stream) {
    constexpr int MaxRawBytes = RawSlotSizing<SwaQ, CompQ>::kMaxSlotBytes;
    constexpr int kSmem =
        static_cast<int>(csa2_mma_shared_bytes<BlockN, HeadGroups, Parts, MaxRawBytes>());
    constexpr auto kernel =
        csa2_attention_mma_d512_kernel<SwaQ, CompQ, BlockN, HeadGroups, Parts, MinBlocks>;
    const int shared    = common::prepare_shared<kSmem, kernel, true>(dev);
    const int head_ctas = a.query_heads / (16 * HeadGroups);
    const dim3 grid(static_cast<unsigned>(a.total_q * head_ctas),
                    static_cast<unsigned>(a.splits));
    kernel<<<grid, 32 * Parts * HeadGroups, shared, stream>>>(a);
}

template <bool IsNativeNvfp4, int HeadGroups, int MinBlocks>
void submit_fast_p4(const Csa2AttnArgs& a, int dev, cudaStream_t stream) {
    constexpr int kSmem  = static_cast<int>(csa2_fast_p4_smem_bytes<IsNativeNvfp4, HeadGroups>());
    constexpr auto kfunc = csa2_attention_fast_p4_d512_kernel<IsNativeNvfp4, HeadGroups, MinBlocks>;
    const int shared     = common::prepare_shared<kSmem, kfunc, true, true>(dev);
    const int head_ctas  = a.query_heads / (16 * HeadGroups);
    const dim3 grid(static_cast<unsigned>(a.total_q * head_ctas), static_cast<unsigned>(a.splits));
    kfunc<<<grid, 128 * HeadGroups, shared, stream>>>(a);
}

void alloc_split_partials(Csa2AttnArgs& a, WorkspaceArena& workspace, int splits) {
    const std::size_t o_cnt   = static_cast<std::size_t>(a.total_q) * splits * a.query_heads * 512ULL;
    const std::size_t o_bytes = (o_cnt * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL;
    const std::size_t l_cnt   = static_cast<std::size_t>(a.total_q) * splits * a.query_heads;
    const std::size_t bytes   = o_bytes + l_cnt * sizeof(float);
    auto span                 = workspace.alloc_bytes(bytes, 256);
    auto* raw                 = reinterpret_cast<std::uint8_t*>(span.data);
    a.partial_o               = reinterpret_cast<__nv_bfloat16*>(raw);
    a.partial_lse             = reinterpret_cast<float*>(raw + o_bytes);
    a.splits                  = splits;
}

void submit_split_merge(const Csa2AttnArgs& a, cudaStream_t stream) {
    cudaLaunchAttribute attr{};
    attr.id                                          = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed  = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream   = stream;
    cfg.attrs    = &attr;
    cfg.numAttrs = 1;
    if (a.pkt_kind == kCsa2PktFp8Row && a.pkt_heads_per_tok > 1) {
        cfg.gridDim = dim3(static_cast<unsigned>(a.pkt_tokens));
        if (a.pkt_heads_per_tok == 2) {
            cfg.blockDim = dim3(64);
            CUDA_CHECK(cudaLaunchKernelEx(&cfg, csa2_split_merge_fp8_row_d512_kernel<2>, a));
        } else if (a.pkt_heads_per_tok == 4) {
            cfg.blockDim = dim3(128);
            CUDA_CHECK(cudaLaunchKernelEx(&cfg, csa2_split_merge_fp8_row_d512_kernel<4>, a));
        } else {
            cfg.blockDim = dim3(256);
            CUDA_CHECK(cudaLaunchKernelEx(&cfg, csa2_split_merge_fp8_row_d512_kernel<8>, a));
        }
        return;
    }
    const std::int64_t total_rows =
        static_cast<std::int64_t>(a.total_q) * static_cast<std::int64_t>(a.query_heads);
    if (a.total_q <= 1) {
        cfg.gridDim  = dim3(static_cast<unsigned>((total_rows + 1) / 2));
        cfg.blockDim = dim3(64);
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, csa2_split_merge_d512_kernel<2>, a));
    } else {
        cfg.gridDim  = dim3(static_cast<unsigned>((total_rows + 3) / 4));
        cfg.blockDim = dim3(128);
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, csa2_split_merge_d512_kernel<4>, a));
    }
}

template <context::KvQuantFormat SwaQ, context::KvQuantFormat CompQ>
void dispatch_mma_config(Csa2AttnArgs& a, WorkspaceArena& workspace, int dev, int sm_count,
                         cudaStream_t stream) {
    const int Q   = a.total_q;
    const int Hq  = a.query_heads;
    const int sms = std::max(sm_count, 1);
    const int min_hg = (a.pkt_kind == kCsa2PktFp8Row)
                           ? std::max(1, (a.pkt_heads_per_tok + 15) / 16)
                           : 1;

    // Production 512B-swizzled `fast_p4` (`Tokens=32, Parts=4, REG<=128, STACK:0`) for BOTH
    // `fp8_g128_unified` (Dual-FP8 `QMMA.SF.16832`) AND `native_fp4_fp8` (Zero-Unpack 2-Term
    // `OMMA.SF.16864` QK + Exact-P BF16 Direct PV).
    constexpr bool kIsFp8G128Unified =
        (SwaQ == context::KvQuantFormat::Fp8Group128Ue8m0) &&
        (CompQ == context::KvQuantFormat::Fp8Group128Ue8m0 ||
         CompQ == context::KvQuantFormat::None);
    constexpr bool kIsNativeNvfp4 =
        (SwaQ == context::KvQuantFormat::Fp8Group32Ue8m0) &&
        (CompQ == context::KvQuantFormat::Nvfp4Group16Ue4m3 ||
         CompQ == context::KvQuantFormat::None);
    if constexpr (kIsFp8G128Unified || kIsNativeNvfp4) {
        if ((Hq % 16) == 0 && (!a.has_compressed || a.top_k <= kMaxPreResolvedComp)) {
            // Regime 1: Large Decode/Verify & Prefill (`Q >= 32`, or `min_hg > 2` for wide Fp8Row)
            // `fast_p4<*, 2, 2>` (`2` CTAs/SM, `16` warps/SM, `REG:128, STACK:0`, 512B-swizzled)
            // saturates cold UMA (`84-86%` fp8, `81%` nvfp4) AND wins prefill by -326 us over HG=4!
            if ((Hq % 32) == 0 && Q >= 32 && min_hg <= 2) {
                a.splits = 1;
                submit_fast_p4<kIsNativeNvfp4, 2, 2>(a, dev, stream);
                return;
            }
            if ((Hq % 64) == 0 && (Q >= 32 || min_hg > 2)) {
                a.splits = 1;
                submit_fast_p4<kIsNativeNvfp4, 4, 1>(a, dev, stream);
                return;
            }
            // Regime 2: Small & Medium Decode/Verify (`Q in [1, 31]`, `Hq % 32 == 0`, `min_hg <= 2`)
            // - Ultra-small `Q == 1` on `native_fp4_fp8` joint: `BlockN=16, HG=1, MinBlocks=2` (`S=12`)
            //   launches 48 CTAs = 1 full wave (`16.77 us` vs `18.43 us`).
            // - Medium `Q in [20, 31]` on `fp8_g128_unified`: `fast_p4<false, 4, 1>` (`S=2`, 1.0x KV,
            //   48 CTAs = 1 full wave -> `53.95 us` on `B4-W6`).
            // - All other `Q in [1, 31]`: `fast_p4<kIsNativeNvfp4, 2, 2>` + L2-resident Split-KV + PDL!
            if (kIsNativeNvfp4 && Q == 1 && a.has_compressed && (Hq % 16) == 0) {
                const int ws_cap   = std::clamp((sms * 2) / Q, 1, 16);
                const int max_tile = (a.cp_size > 1U) ? 10 : 12;
                const int splits   = std::min(ws_cap, max_tile);
                if (splits > 1) {
                    auto scope = workspace.scope();
                    alloc_split_partials(a, workspace, splits);
                    submit_mma<SwaQ, CompQ, 16, 1, 4, 2>(a, dev, stream);
                    submit_split_merge(a, stream);
                    return;
                }
            }
            if (!kIsNativeNvfp4 && (Hq % 64) == 0 && Q >= 20 && Q <= 31) {
                const int head_ctas = Hq / 64; // 1 for Hq=64
                const int ws_cap    = std::clamp((sms * 2) / Q, 1, 16);
                const int max_tile  = a.has_compressed ? (a.cp_size > 1U ? 6 : 10) : 4;
                int splits = std::clamp((sms + Q * head_ctas - 1) / (Q * head_ctas), 1,
                                        std::min(ws_cap, max_tile));
                if (min_hg > 1 && splits < 2 && ws_cap >= 2) { splits = 2; }
                if (splits > 1) {
                    auto scope = workspace.scope();
                    alloc_split_partials(a, workspace, splits);
                    submit_fast_p4<false, 4, 1>(a, dev, stream);
                    submit_split_merge(a, stream);
                } else {
                    a.splits = 1;
                    submit_fast_p4<false, 4, 1>(a, dev, stream);
                }
                return;
            }
            if ((Hq % 32) == 0 && min_hg <= 2) {
                const int head_ctas   = Hq / 32; // 2 for Hq=64
                const int ws_cap      = std::clamp((sms * 2) / Q, 1, 16);
                const int max_tile    = a.has_compressed ? (a.cp_size > 1U ? 6 : 10) : 4;
                const int target_ctas = (Q >= 12) ? (sms * 2) : ((Q >= 7) ? 64 : sms);
                int splits = std::clamp((target_ctas + Q * head_ctas - 1) / (Q * head_ctas), 1,
                                        std::min(ws_cap, max_tile));
                if (Q == 6 && a.has_compressed && a.cp_size == 1U && splits < 6 && ws_cap >= 6) {
                    splits = 6;
                }
                if (min_hg > 1 && splits < 2 && ws_cap >= 2) { splits = 2; }
                if (splits > 1) {
                    auto scope = workspace.scope();
                    alloc_split_partials(a, workspace, splits);
                    submit_fast_p4<kIsNativeNvfp4, 2, 2>(a, dev, stream);
                    submit_split_merge(a, stream);
                } else {
                    a.splits = 1;
                    submit_fast_p4<kIsNativeNvfp4, 2, 2>(a, dev, stream);
                }
                return;
            }
            // Non-multiple-of-32 Hq fallback (e.g. Hq=16 in unit tests): mma_d512<16, 1, 4, 2>
            // (handled cleanly by the general Hq%16 path below!)
        }
    }

    // Primary DeepSeek-V4.1 path (Hq % 64 == 0):
    if ((Hq % 64) == 0) {
        if (Q >= sms || min_hg > 2) {
            a.splits = 1;
            submit_mma<SwaQ, CompQ, 32, 4, 2, 1>(a, dev, stream);
            return;
        }

        // Small-to-medium exact-BF16 Joint/SWA decode (Q < sms):
        if (Q >= 24) {
            a.splits = 1;
            submit_mma<SwaQ, CompQ, 32, 2, 4, 1>(a, dev, stream);
            return;
        }
        if (Q >= 12) {
            const int ws_cap = std::clamp((sms * 2) / Q, 1, 16);
            const int target = a.has_compressed ? 2 : 1;
            const int splits = std::clamp(target, 1, ws_cap);
            if (splits > 1) {
                auto scope = workspace.scope();
                alloc_split_partials(a, workspace, splits);
                if (a.cp_size == 1U) {
                    submit_mma<SwaQ, CompQ, 32, 2, 4, 1>(a, dev, stream);
                } else {
                    submit_mma<SwaQ, CompQ, 16, 2, 4, 1>(a, dev, stream);
                }
                submit_split_merge(a, stream);
            } else {
                a.splits = 1;
                submit_mma<SwaQ, CompQ, 32, 2, 4, 1>(a, dev, stream);
            }
            return;
        }
        if (Q >= 3) {
            const int head_ctas = Hq / 32; // 2 (HG=2)
            const int ws_cap    = std::clamp((sms * 2) / Q, 1, 16);
            const int work_cap  = a.has_compressed ? (a.cp_size > 1U ? 6 : 8) : 2;
            const int target    = std::max(1, (sms + Q * head_ctas - 1) / (Q * head_ctas));
            const int splits    = std::clamp(target, 1, std::min(ws_cap, work_cap));
            const bool use_b32  = a.has_compressed && (a.cp_size == 1U) && (splits <= 3);
            if (splits > 1) {
                auto scope = workspace.scope();
                alloc_split_partials(a, workspace, splits);
                if (use_b32) {
                    submit_mma<SwaQ, CompQ, 32, 2, 4, 1>(a, dev, stream);
                } else {
                    submit_mma<SwaQ, CompQ, 16, 2, 4, 1>(a, dev, stream);
                }
                submit_split_merge(a, stream);
            } else {
                a.splits = 1;
                submit_mma<SwaQ, CompQ, 16, 2, 4, 1>(a, dev, stream);
            }
            return;
        }

        // Ultra-small batch (Q <= 2, e.g. B=1..2 T=1): HG=1, Parts=4 (4 head CTAs/Q, 2 CTAs/SM) + Split-KV + PDL!
        const int head_ctas = Hq / 16; // 4 (HG=1)
        const int ws_cap    = std::clamp((sms * 2) / Q, 1, 16);
        const int work_cap  = a.has_compressed ? (a.cp_size > 1U ? 10 : 12) : 4;
        const int target    = std::max(1, (sms + Q * head_ctas - 1) / (Q * head_ctas));
        int splits          = std::clamp(target, 1, std::min(ws_cap, work_cap));
        if (min_hg > 1 && splits < 2) { splits = std::min(2, ws_cap); }
        if (splits > 1) {
            auto scope = workspace.scope();
            alloc_split_partials(a, workspace, splits);
            submit_mma<SwaQ, CompQ, 16, 1, 4, 2>(a, dev, stream);
            submit_split_merge(a, stream);
        } else {
            a.splits = 1;
            submit_mma<SwaQ, CompQ, 16, 1, 4, 2>(a, dev, stream);
        }
        return;
    }

    // Non-multiple-of-64 Hq (e.g. Hq = 16, 32, 48 in unit tests): HG = 1, Parts = 4, BlockN = 16
    const int head_ctas = Hq / 16;
    int splits          = 1;
    if (Q * head_ctas < sms || min_hg > 1) {
        const int target   = (sms + Q * head_ctas - 1) / (Q * head_ctas);
        const int ws_cap   = std::clamp((sms * 2) / Q, 1, 16);
        const int work_cap = a.has_compressed ? 12 : 8;
        splits             = std::clamp(target, min_hg > 1 ? 2 : 1, std::min(ws_cap, work_cap));
    }

    if (splits > 1) {
        auto scope = workspace.scope();
        alloc_split_partials(a, workspace, splits);
        submit_mma<SwaQ, CompQ, 16, 1, 4, 2>(a, dev, stream);
        submit_split_merge(a, stream);
    } else {
        a.splits = 1;
        submit_mma<SwaQ, CompQ, 16, 1, 4, 2>(a, dev, stream);
    }
}

void launch_csa2_attention(const Tensor& query, const Csa2SwaRingStateView& before_swa,
                           const Csa2TempSwaBuffer& temp_swa,
                           const Csa2CompressedTrackBinding* compressed_track,
                           const Csa2IndexerSelection* selected, const Tensor& positions,
                           const Tensor* valid_columns, const Tensor* table_rows,
                           const RaggedBatchView* ragged, Csa2Geometry geometry,
                           const Csa2KvFormat& kv_format, WorkspaceArena& workspace, Tensor& out,
                           const ExecutionView& exec, Csa2AttentionOptions opts, int sm_count,
                           const char* op_name) {
    if (!exec.valid()) { throw std::invalid_argument(std::string(op_name) + ": invalid ExecutionView"); }
    const int dev        = exec.device_id();
    const bool is_ragged = (ragged != nullptr);
    if (!geometry.valid()) {
        throw std::invalid_argument(std::string(op_name) + ": invalid Csa2Geometry");
    }
    if (!common::is_valid_csa2_kv_format(
            kv_format, geometry.head_dim, geometry.compress_ratio > 0 ? geometry.index_dim : 0)) {
        throw std::invalid_argument(std::string(op_name) + ": invalid Csa2KvFormat");
    }
    if ((compressed_track != nullptr) != (selected != nullptr)) {
        throw std::invalid_argument(
            std::string(op_name) + ": compressed_track and selected must both be null or non-null");
    }
    if (compressed_track != nullptr && geometry.compress_ratio <= 0) {
        throw std::invalid_argument(
            std::string(op_name) + ": compressed_track provided with compress_ratio == 0");
    }

    const float scale = opts.scale == 0.0F
                            ? (1.0F / std::sqrt(static_cast<float>(geometry.head_dim)))
                            : opts.scale;
    common::check_positive_finite(scale, "scale", op_name);

    common::check_contiguous_dtype(query, DType::BF16, "query", dev, op_name, true);
    if (opts.out_packet == nullptr || out.data != nullptr) {
        common::check_contiguous_dtype(out, DType::BF16, "out", dev, op_name, true);
        if (!common::same_shape(query, out)) {
            throw std::invalid_argument(std::string(op_name) + ": out shape must match query");
        }
        common::check_disjoint(query, out, "query and out", op_name);
    }

    std::int32_t num_seqs         = 0;
    std::int32_t tokens_per_seq   = 0;
    std::int32_t total_q          = 0;
    const std::int32_t* valid_ptr = nullptr;
    const std::int32_t* cu_ptr    = nullptr;

    if (is_ragged) {
        num_seqs = ragged->num_seqs;
        total_q  = ragged->total_tokens;
        if (num_seqs < 1 || total_q < 0) {
            throw std::invalid_argument(std::string(op_name) + ": invalid RaggedBatchView");
        }
        common::check_contiguous_dtype(ragged->cu_seqlens, DType::I32, "cu_seqlens", dev, op_name,
                                       false);
        if (ragged->cu_seqlens.ne[0] != num_seqs + 1) {
            throw std::invalid_argument(std::string(op_name) + ": cu_seqlens length mismatch");
        }
        common::check_contiguous_dtype(ragged->positions, DType::I32, "positions", dev, op_name,
                                       true);
        if (ragged->positions.ne[0] != total_q) {
            throw std::invalid_argument(std::string(op_name) + ": ragged positions length mismatch");
        }
        if (query.ne[0] != geometry.head_dim || query.ne[1] != geometry.query_heads ||
            query.ne[2] != total_q || query.ne[3] != 1) {
            throw std::invalid_argument(
                std::string(op_name) + ": ragged query shape must be BF16 [D, Hq, N]");
        }
        cu_ptr = static_cast<const std::int32_t*>(ragged->cu_seqlens.data);
    } else {
        if (query.ne[0] != geometry.head_dim || query.ne[1] != geometry.query_heads) {
            throw std::invalid_argument(
                std::string(op_name) + ": batched query shape must be BF16 [D, Hq, T, B]");
        }
        tokens_per_seq = query.ne[2];
        num_seqs       = query.ne[3];
        if (num_seqs < 1 || tokens_per_seq < 0) {
            throw std::invalid_argument(std::string(op_name) + ": invalid batched T/B");
        }
        total_q = tokens_per_seq * num_seqs;
        common::check_contiguous_dtype(positions, DType::I32, "positions", dev, op_name, true);
        if (positions.ne[0] != tokens_per_seq || positions.ne[1] != num_seqs ||
            positions.ne[2] != 1 || positions.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": batched positions must be I32 [T, B]");
        }
        if (valid_columns != nullptr && valid_columns->data != nullptr &&
            common::tensor_numel(*valid_columns) > 0) {
            common::check_contiguous_dtype(*valid_columns, DType::I32, "valid_columns", dev,
                                           op_name, false);
            if (valid_columns->ne[0] != num_seqs || valid_columns->ne[1] != 1) {
                throw std::invalid_argument(std::string(op_name) + ": valid_columns must be I32 [B]");
            }
            valid_ptr = static_cast<const std::int32_t*>(valid_columns->data);
        }
    }

    common::validate_csa2_attention_options(opts, geometry, total_q, out, dev, op_name);

    common::validate_csa2_swa_ring_view(before_swa, num_seqs, dev, op_name);
    common::validate_csa2_temp_swa_buffer(temp_swa, is_ragged, is_ragged ? total_q : tokens_per_seq,
                                          is_ragged ? 1 : num_seqs, dev, op_name);
    if (before_swa.head_dim != geometry.head_dim ||
        before_swa.swa_ring_slots != geometry.swa_ring_slots ||
        before_swa.quant != kv_format.swa_kv_quant ||
        temp_swa.head_dim != geometry.head_dim || temp_swa.quant != kv_format.swa_kv_quant) {
        throw std::invalid_argument(std::string(op_name) + ": SWA view/buffer metadata mismatch");
    }
    common::check_contiguous_dtype(before_swa.state.src_offsets, DType::I64,
                                   "before_swa.src_offsets", dev, op_name, false);
    if (before_swa.state.src_offsets.ne[0] != num_seqs) {
        throw std::invalid_argument(std::string(op_name) + ": before_swa.src_offsets length mismatch");
    }

    const float* sink_ptr = nullptr;
    if (opts.attn_sink != nullptr && opts.attn_sink->data != nullptr) {
        common::check_contiguous_dtype(*opts.attn_sink, DType::FP32, "attn_sink", dev, op_name,
                                       false);
        if (opts.attn_sink->ne[0] != geometry.query_heads || opts.attn_sink->ne[1] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": attn_sink must be FP32 [Hq]");
        }
        sink_ptr = static_cast<const float*>(opts.attn_sink->data);
    }

    const std::int32_t* floor_ptr = nullptr;
    if (opts.swa_valid_floor != nullptr && opts.swa_valid_floor->data != nullptr) {
        common::check_contiguous_dtype(*opts.swa_valid_floor, DType::I32, "swa_valid_floor", dev,
                                       op_name, false);
        if (opts.swa_valid_floor->ne[0] != num_seqs || opts.swa_valid_floor->ne[1] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": swa_valid_floor must be I32 [B]");
        }
        floor_ptr = static_cast<const std::int32_t*>(opts.swa_valid_floor->data);
    }

    float* lse_ptr = nullptr;
    if (opts.lse_out != nullptr && opts.lse_out->data != nullptr) {
        common::check_contiguous_dtype(*opts.lse_out, DType::FP32, "lse_out", dev, op_name, true);
        if (is_ragged) {
            if (opts.lse_out->ne[0] != geometry.query_heads || opts.lse_out->ne[1] != total_q ||
                opts.lse_out->ne[2] != 1 || opts.lse_out->ne[3] != 1) {
                throw std::invalid_argument(std::string(op_name) + ": ragged lse_out must be [Hq, N]");
            }
        } else {
            if (opts.lse_out->ne[0] != geometry.query_heads ||
                opts.lse_out->ne[1] != tokens_per_seq || opts.lse_out->ne[2] != num_seqs ||
                opts.lse_out->ne[3] != 1) {
                throw std::invalid_argument(
                    std::string(op_name) + ": batched lse_out must be [Hq, T, B]");
            }
        }
        lse_ptr = static_cast<float*>(opts.lse_out->data);
    }

    Csa2AttnArgs args{};
    args.query                 = static_cast<const __nv_bfloat16*>(query.data);
    args.out                   = static_cast<__nv_bfloat16*>(out.data);
    args.lse_out               = lse_ptr;
    args.attn_sink             = sink_ptr;
    args.swa_floor             = floor_ptr;
    args.swa_arena             = reinterpret_cast<const std::uint8_t*>(before_swa.state.arena_base.data);
    args.swa_offsets           = static_cast<const std::int64_t*>(before_swa.state.src_offsets.data);
    args.swa_field_off         = before_swa.swa_field.offset_bytes +
                                 static_cast<std::size_t>(before_swa.layer_idx) *
                                     before_swa.swa_field.layer_stride_bytes;
    args.local_swa_slots       = geometry.local_swa_ring_slots(before_swa.cp_size);
    args.swa_slot_bytes        = static_cast<std::int32_t>(kv_format.swa_code_row_bytes(geometry.head_dim));
    args.swa_ring_scale_off    = kv_format.swa_ring_scale_offset_bytes(geometry.head_dim, args.local_swa_slots);
    args.temp_swa              = static_cast<const std::uint8_t*>(temp_swa.data.data);
    args.temp_swa_scales       = Csa2KvFormat::swa_is_planar(kv_format.swa_kv_quant)
                                     ? static_cast<const float*>(temp_swa.scales.data)
                                     : nullptr;
    args.positions             = static_cast<const std::int32_t*>(is_ragged ? ragged->positions.data
                                                                            : positions.data);
    args.valid_cols            = valid_ptr;
    args.cu_seqlens            = cu_ptr;
    args.num_seqs              = num_seqs;
    args.tokens_per_seq        = tokens_per_seq;
    args.total_q               = total_q;
    args.query_heads           = geometry.query_heads;
    args.head_dim              = geometry.head_dim;
    args.window_size           = geometry.window_size;
    args.cp_rank               = before_swa.cp_rank;
    args.cp_size               = before_swa.cp_size;
    args.cp_pow2               = std::has_single_bit(before_swa.cp_size);
    args.cp_shift              = args.cp_pow2 ? static_cast<std::uint32_t>(std::countr_zero(before_swa.cp_size)) : 0U;
    args.scale                 = scale;
    args.bidirectional_temp_kv = opts.bidirectional_temp_kv;
    args.has_compressed        = (compressed_track != nullptr);
    args.splits                = 1;

    if (opts.inverse_rope != nullptr) {
        const auto& r            = *opts.inverse_rope;
        const int rdim           = r.rotary_dim == 0 ? geometry.head_dim : r.rotary_dim;
        const int half_r         = rdim / 2;
        const double log_theta   = std::log(static_cast<double>(r.theta));
        args.rope_inv_freq       = r.inv_freq != nullptr ? static_cast<const float*>(r.inv_freq->data)
                                                         : nullptr;
        args.rope_log_theta      = static_cast<float>(log_theta);
        args.rope_attn_scale     = r.attention_scale;
        args.rope_dim            = rdim;
        args.rope_offset         = r.rotary_offset;
        args.rope_use_host_freq  = (args.rope_inv_freq == nullptr && half_r <= kMaxHostInvRopePairs);
        if (args.rope_use_host_freq) {
            for (int p = 0; p < half_r; ++p) {
                const double f2pi =
                    std::exp(-log_theta * (2.0 * static_cast<double>(p) / static_cast<double>(rdim))) *
                    kInvRopeInvTwoPiD;
                const float hi          = static_cast<float>(f2pi);
                args.rope_freq_2pi_hi[p] = hi;
                args.rope_freq_2pi_lo[p] = static_cast<float>(f2pi - static_cast<double>(hi));
            }
        }
    }

    if (opts.out_packet != nullptr) {
        const auto& plan         = *opts.out_plan;
        auto& pkt                = *opts.out_packet;
        const std::uint32_t kind = common::packet_tag_kind(plan.opaque_encoding_tag);
        const std::int32_t k     = pkt.k;
        const std::int32_t toks  = pkt.tokens;
        const std::size_t bf16_b =
            static_cast<std::size_t>(k) * static_cast<std::size_t>(toks) * 2ULL;

        if (kind == common::kPktTagBf16Alias || kind == common::kPktTagBf16Copy) {
            args.pkt_kind = kCsa2PktNone;
            if (kind == common::kPktTagBf16Alias) {
                if (pkt.bf16_view.data == nullptr) {
                    if (out.data == nullptr && toks > 0) {
                        throw std::invalid_argument(
                            std::string(op_name) + ": Bf16Alias packet requires non-empty out or bf16_view");
                    }
                    pkt.bf16_view = (out.data != nullptr) ? out.view({k, toks}) : Tensor{};
                }
                if (args.out == nullptr) {
                    args.out = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                } else if (pkt.bf16_view.data != nullptr && pkt.bf16_view.data != args.out) {
                    args.pkt_bf16 = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                }
            } else {
                if (pkt.bf16_view.data == nullptr && toks > 0) {
                    if (!pkt.opaque_storage.data || pkt.opaque_storage.bytes < bf16_b) {
                        throw std::invalid_argument(
                            std::string(op_name) + ": insufficient opaque_storage for Bf16Copy packet");
                    }
                    pkt.bf16_view = Tensor(pkt.opaque_storage.subspan(0, bf16_b), DType::BF16,
                                           {k, toks});
                }
                if (args.out == nullptr) {
                    args.out = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                } else if (pkt.bf16_view.data != nullptr && pkt.bf16_view.data != args.out) {
                    args.pkt_bf16 = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                }
            }
            pkt.opaque_encoding_tag = common::encode_packet_tag(kind);
        } else if (kind == common::kPktTagFp8RowA8 || kind == common::kPktTagMxfp8A8 ||
                   kind == common::kPktTagFp8BlockA8) {
            if ((kind == common::kPktTagFp8BlockA8 && (k % 128) != 0) || (k % 32) != 0) {
                throw std::invalid_argument(
                    std::string(op_name) + ": out_packet.k incompatible with packet quantizer alignment");
            }
            const auto sub = common::compute_standard_packet_subbuffers(kind, toks, k);
            if (toks > 0 && (!pkt.opaque_storage.data || pkt.opaque_storage.bytes < sub.quant_bytes)) {
                throw std::invalid_argument(
                    std::string(op_name) + ": insufficient opaque_storage for quantized out_packet");
            }
            args.pkt_codes         = toks > 0 ? reinterpret_cast<std::uint8_t*>(pkt.opaque_storage.data)
                                              : nullptr;
            args.pkt_scales        = toks > 0 ? pkt.opaque_storage.subspan(sub.scale_offset, sub.scale_bytes).data
                                              : nullptr;
            args.pkt_k             = k;
            args.pkt_tokens        = toks;
            args.pkt_heads_per_tok = k / geometry.head_dim;
            args.pkt_groups        = geometry.query_heads / args.pkt_heads_per_tok;
            args.pkt_kind          = (kind == common::kPktTagFp8RowA8)
                                         ? kCsa2PktFp8Row
                                         : (kind == common::kPktTagMxfp8A8 ? kCsa2PktMxfp8
                                                                           : kCsa2PktFp8Block);

            if (!plan.requires_bf16) {
                if (out.data != nullptr) {
                    if (plan.aliases_bf16 && pkt.bf16_view.data == nullptr) {
                        pkt.bf16_view = out.view({k, toks});
                    } else if (pkt.bf16_view.data != nullptr && pkt.bf16_view.data != out.data) {
                        args.pkt_bf16 = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                    }
                } else {
                    if (pkt.bf16_view.data != nullptr) {
                        args.out = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                    } else {
                        args.out      = nullptr;
                        pkt.bf16_view = Tensor{};
                    }
                }
            } else if (plan.aliases_bf16) {
                if (pkt.bf16_view.data == nullptr && out.data != nullptr) {
                    pkt.bf16_view = out.view({k, toks});
                } else if (pkt.bf16_view.data != nullptr && pkt.bf16_view.data != out.data) {
                    args.pkt_bf16 = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                }
            } else {
                if (pkt.bf16_view.data == nullptr && toks > 0) {
                    if (!pkt.opaque_storage.data ||
                        pkt.opaque_storage.bytes < sub.quant_bytes + bf16_b) {
                        throw std::invalid_argument(
                            std::string(op_name) + ": insufficient opaque_storage for required BF16 view");
                    }
                    auto bf16_span = pkt.opaque_storage.subspan(sub.quant_bytes, bf16_b);
                    pkt.bf16_view  = Tensor(bf16_span, DType::BF16, {k, toks});
                }
                if (args.out == nullptr) {
                    args.out = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                } else if (pkt.bf16_view.data != nullptr && pkt.bf16_view.data != args.out) {
                    args.pkt_bf16 = static_cast<__nv_bfloat16*>(pkt.bf16_view.data);
                }
            }
            pkt.opaque_encoding_tag = common::encode_packet_tag(kind);
        } else {
            throw std::invalid_argument(
                std::string(op_name) + ": unsupported out_plan opaque_encoding_tag");
        }
    }

    if (compressed_track != nullptr) {
        common::validate_csa2_compressed_track(*compressed_track, kv_format, geometry.head_dim,
                                               geometry.index_dim, geometry.compress_ratio, dev,
                                               op_name);
        const auto& tr = compressed_track->track;
        if (before_swa.cp_size > 1U &&
            (tr.cp_rank != before_swa.cp_rank || tr.cp_size != before_swa.cp_size)) {
            throw std::invalid_argument(
                std::string(op_name) + ": compressed_track cp_rank/cp_size mismatch with before_swa");
        }
        args.comp_cp_size  = tr.cp_size;
        args.comp_cp_pow2  = std::has_single_bit(tr.cp_size);
        args.comp_cp_shift = args.comp_cp_pow2
                                 ? static_cast<std::uint32_t>(std::countr_zero(tr.cp_size))
                                 : 0U;
        const Tensor& tr_tensor = is_ragged ? ragged->table_rows : *table_rows;
        common::check_contiguous_dtype(tr_tensor, DType::I32, "table_rows", dev, op_name, false);
        if (tr_tensor.ne[0] != num_seqs || tr_tensor.ne[1] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": table_rows must be I32 [B]");
        }
        common::check_contiguous_dtype(selected->slot_ids, DType::I32, "selected.slot_ids", dev,
                                       op_name, true);
        common::check_contiguous_dtype(selected->slot_counts, DType::I32, "selected.slot_counts",
                                       dev, op_name, true);
        const std::int32_t top_k = selected->slot_ids.ne[0];
        if (top_k <= 0) {
            throw std::invalid_argument(std::string(op_name) + ": selected.slot_ids top_k must be > 0");
        }
        if (is_ragged) {
            if (selected->slot_ids.ne[1] != total_q || selected->slot_ids.ne[2] != 1 ||
                selected->slot_counts.ne[0] != total_q || selected->slot_counts.ne[1] != 1) {
                throw std::invalid_argument(
                    std::string(op_name) + ": ragged selected shape mismatch");
            }
        } else {
            if (selected->slot_ids.ne[1] != tokens_per_seq ||
                selected->slot_ids.ne[2] != num_seqs ||
                selected->slot_counts.ne[0] != tokens_per_seq ||
                selected->slot_counts.ne[1] != num_seqs) {
                throw std::invalid_argument(
                    std::string(op_name) + ": batched selected shape mismatch");
            }
        }

        const auto& p_kv        = tr.planes[compressed_track->plane_base + 0];
        const auto& p_kvs       = tr.planes[compressed_track->plane_base + 1];
        const std::uint32_t spp = tr.block_tokens / static_cast<std::uint32_t>(geometry.compress_ratio);
        if (spp == 0 || !std::has_single_bit(spp)) {
            throw std::invalid_argument(
                std::string(op_name) + ": slots_per_page must be power of two");
        }
        args.comp_arena     = reinterpret_cast<const std::uint8_t*>(tr.arena_base.data);
        args.page_table     = static_cast<const std::int32_t*>(tr.page_table.data);
        args.table_rows     = static_cast<const std::int32_t*>(tr_tensor.data);
        args.slot_ids       = static_cast<const std::int32_t*>(selected->slot_ids.data);
        args.slot_counts    = static_cast<const std::int32_t*>(selected->slot_counts.data);
        args.comp_code_off  = p_kv.offset_bytes +
                              static_cast<std::size_t>(compressed_track->layer_idx) *
                                  p_kv.layer_stride_bytes;
        args.comp_scale_off = p_kvs.offset_bytes +
                              static_cast<std::size_t>(compressed_track->layer_idx) *
                                  p_kvs.layer_stride_bytes;
        args.slots_per_page       = spp;
        args.slots_per_page_shift = static_cast<std::uint32_t>(std::countr_zero(spp));
        args.max_pages            = tr.max_pages_per_seq;
        args.swa_blocks           = tr.sliding_window_blocks;
        args.top_k                = top_k;

        switch (kv_format.compressed_kv_quant) {
        case context::KvQuantFormat::None:
            args.comp_code_row_bytes  = geometry.head_dim * 2;
            args.comp_scale_row_bytes = 0;
            break;
        case context::KvQuantFormat::Fp8PerTokenFp32:
            args.comp_code_row_bytes  = geometry.head_dim;
            args.comp_scale_row_bytes = sizeof(float);
            break;
        case context::KvQuantFormat::Fp8Group128Ue8m0:
            args.comp_code_row_bytes  = geometry.head_dim;
            args.comp_scale_row_bytes = geometry.head_dim / 128;
            break;
        case context::KvQuantFormat::Nvfp4Group16Ue4m3:
            args.comp_code_row_bytes  = geometry.head_dim / 2;
            args.comp_scale_row_bytes = geometry.head_dim / 16;
            break;
        default:
            throw std::invalid_argument(std::string(op_name) + ": unsupported compressed_kv_quant");
        }
    }

    if (total_q <= 0) { return; }

    auto stream = cuda_stream_of(exec);
    const context::KvQuantFormat swa_q = kv_format.swa_kv_quant;
    const context::KvQuantFormat comp_q =
        args.has_compressed ? kv_format.compressed_kv_quant : context::KvQuantFormat::None;

    const bool mma_aligned =
        common::is_aligned_ptr(query.data, 16) &&
        (args.out == nullptr || common::is_aligned_ptr(args.out, 16)) &&
        (args.pkt_bf16 == nullptr || common::is_aligned_ptr(args.pkt_bf16, 16)) &&
        (args.pkt_codes == nullptr || common::is_aligned_ptr(args.pkt_codes, 16)) &&
        common::is_aligned_ptr(before_swa.state.arena_base.data,
                               swa_q == context::KvQuantFormat::Fp8Group128Ue8m0 ? 4 : 16) &&
        ((args.swa_field_off &
          (swa_q == context::KvQuantFormat::Fp8Group128Ue8m0 ? 3ULL : 15ULL)) == 0ULL) &&
        common::is_aligned_ptr(temp_swa.data.data,
                               swa_q == context::KvQuantFormat::Fp8Group128Ue8m0 ? 4 : 16) &&
        (!args.has_compressed ||
         (common::is_aligned_ptr(args.comp_arena, 16) && ((args.comp_code_off & 15ULL) == 0ULL)));

    const bool mma_pkt_ok =
        (args.pkt_kind != kCsa2PktFp8Row || args.pkt_heads_per_tok <= 64);

    if (geometry.head_dim == 512 && (geometry.query_heads % 16) == 0 && mma_aligned && mma_pkt_ok) {
        if (swa_q == context::KvQuantFormat::Fp8Group32Ue8m0 &&
            comp_q == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
            dispatch_mma_config<context::KvQuantFormat::Fp8Group32Ue8m0,
                                context::KvQuantFormat::Nvfp4Group16Ue4m3>(args, workspace, dev,
                                                                           sm_count, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (swa_q == context::KvQuantFormat::Fp8Group32Ue8m0 &&
            comp_q == context::KvQuantFormat::None) {
            dispatch_mma_config<context::KvQuantFormat::Fp8Group32Ue8m0,
                                context::KvQuantFormat::None>(args, workspace, dev, sm_count,
                                                              stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (swa_q == context::KvQuantFormat::Fp8PerTokenFp32 &&
            comp_q == context::KvQuantFormat::Fp8PerTokenFp32) {
            dispatch_mma_config<context::KvQuantFormat::Fp8PerTokenFp32,
                                context::KvQuantFormat::Fp8PerTokenFp32>(args, workspace, dev,
                                                                         sm_count, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (swa_q == context::KvQuantFormat::Fp8PerTokenFp32 &&
            comp_q == context::KvQuantFormat::None) {
            dispatch_mma_config<context::KvQuantFormat::Fp8PerTokenFp32,
                                context::KvQuantFormat::None>(args, workspace, dev, sm_count,
                                                              stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (swa_q == context::KvQuantFormat::Fp8Group128Ue8m0 &&
            comp_q == context::KvQuantFormat::Fp8Group128Ue8m0) {
            dispatch_mma_config<context::KvQuantFormat::Fp8Group128Ue8m0,
                                context::KvQuantFormat::Fp8Group128Ue8m0>(args, workspace, dev,
                                                                          sm_count, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (swa_q == context::KvQuantFormat::Fp8PerTokenFp32 &&
            comp_q == context::KvQuantFormat::Fp8PerTokenFp32) {
            dispatch_mma_config<context::KvQuantFormat::Fp8PerTokenFp32,
                                context::KvQuantFormat::Fp8PerTokenFp32>(args, workspace, dev,
                                                                         sm_count, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (swa_q == context::KvQuantFormat::Fp8PerTokenFp32 &&
            comp_q == context::KvQuantFormat::None) {
            dispatch_mma_config<context::KvQuantFormat::Fp8PerTokenFp32,
                                context::KvQuantFormat::None>(args, workspace, dev, sm_count,
                                                              stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (swa_q == context::KvQuantFormat::Fp8Group128Ue8m0 &&
            comp_q == context::KvQuantFormat::None) {
            dispatch_mma_config<context::KvQuantFormat::Fp8Group128Ue8m0,
                                context::KvQuantFormat::None>(args, workspace, dev, sm_count,
                                                              stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (swa_q == context::KvQuantFormat::None && comp_q == context::KvQuantFormat::None) {
            dispatch_mma_config<context::KvQuantFormat::None, context::KvQuantFormat::None>(
                args, workspace, dev, sm_count, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const bool need_gen_fp8_row_post =
        (args.pkt_kind == kCsa2PktFp8Row && args.pkt_heads_per_tok > 1);
    auto gen_scope = workspace.scope();
    Csa2AttnArgs gen_args = args;
    const __nv_bfloat16* fp8_row_src = args.out;
    if (need_gen_fp8_row_post && gen_args.out == nullptr) {
        const std::size_t tmp_bytes =
            static_cast<std::size_t>(total_q) * geometry.query_heads * geometry.head_dim * 2ULL;
        auto span    = workspace.alloc_bytes(tmp_bytes, 256);
        gen_args.out = reinterpret_cast<__nv_bfloat16*>(span.data);
        fp8_row_src  = gen_args.out;
    }
    const std::int64_t total_rows =
        static_cast<std::int64_t>(total_q) * static_cast<std::int64_t>(geometry.query_heads);
    const unsigned blocks = static_cast<unsigned>((total_rows + 3) / 4);
    csa2_attention_general_kernel<<<blocks, 128, 0, stream>>>(
        gen_args, swa_q, args.has_compressed ? kv_format.compressed_kv_quant : context::KvQuantFormat::None);
    if (need_gen_fp8_row_post) {
        csa2_quantize_fp8_row_general_kernel<<<static_cast<unsigned>(args.pkt_tokens), 256, 0,
                                               stream>>>(
            fp8_row_src, args.pkt_codes, static_cast<float*>(args.pkt_scales), args.pkt_k,
            args.pkt_tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void run_csa2_attention_batched(const Tensor& query, const Csa2SwaRingStateView& before_swa,
                                const Csa2TempSwaBuffer& temp_swa,
                                const Csa2CompressedTrackBinding* compressed_track,
                                const Csa2IndexerSelection* selected, const Tensor& positions,
                                const Tensor& valid_columns, const Tensor& table_rows,
                                Csa2Geometry geometry, const Csa2KvFormat& kv_format,
                                WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                                Csa2AttentionOptions opts, int sm_count) {
    launch_csa2_attention(query, before_swa, temp_swa, compressed_track, selected, positions,
                          &valid_columns, &table_rows, nullptr, geometry, kv_format, workspace, out,
                          exec, opts, sm_count, "csa2_attention(batched)");
}

void run_csa2_attention_ragged(const Tensor& query, const Csa2SwaRingStateView& before_swa,
                               const Csa2TempSwaBuffer& temp_swa,
                               const Csa2CompressedTrackBinding* compressed_track,
                               const Csa2IndexerSelection* selected, const RaggedBatchView& batch,
                               Csa2Geometry geometry, const Csa2KvFormat& kv_format,
                               WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                               Csa2AttentionOptions opts, int sm_count) {
    launch_csa2_attention(query, before_swa, temp_swa, compressed_track, selected, batch.positions,
                          nullptr, nullptr, &batch, geometry, kv_format, workspace, out, exec, opts,
                          sm_count, "csa2_attention(ragged)");
}

} // namespace ninfer::ops::sm12x_attn::csa2
