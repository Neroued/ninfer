#include "shared/sm12x/attention/csa2/swa_launch.h"

#include "common/attention/csa2_operands.h"
#include "common/base/operands.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x_attn::csa2 {
namespace {

using BF = __nv_bfloat16;

constexpr float kCsa2Fp8MinAmax = 1e-4F; // Matches inference/kernel.py:76 & csa2_reference.cpp:70
constexpr int kMaxHostFreqPairs = 64;    // Covers rotary_dim <= 128 (DeepSeek-V4.1 uses 64 => 32 pairs)
constexpr float kTwoPiF         = 6.2831853071795864769F;
constexpr double kInvTwoPiD     = 0.15915494309189533577;
constexpr float kInvTwoPiHiF    = 0.15915493667125701904F; // static_cast<float>(1 / (2*pi))
constexpr float kInvTwoPiLoF    = 6.420638316725852e-9F;   // 1/(2*pi) - kInvTwoPiHiF

struct SwaPrepareArgs {
    const BF* kv_raw             = nullptr;
    const void* kv_norm          = nullptr;
    const std::int32_t* positions = nullptr;
    const std::int32_t* valid_cols = nullptr; // nullptr in ragged or when all columns live
    const float* inv_freq        = nullptr;
    std::uint8_t* temp_swa       = nullptr;
    // Host-precomputed double-word (hi + lo) of inv_freq / (2*pi) for pure-FP32 exact phase reduction.
    float freq_2pi_hi[kMaxHostFreqPairs]{};
    float freq_2pi_lo[kMaxHostFreqPairs]{};
    float log_theta_f            = 0.0F;
    float norm_epsilon           = 1e-20F;
    float attention_scale        = 1.0F;
    std::int32_t head_dim        = 512;
    std::int32_t rotary_dim      = 64;
    std::int32_t rotary_offset   = 448;
    std::int32_t tokens_per_seq  = 1; // T in batched; unused when valid_cols == nullptr
    std::int32_t total_tokens    = 0; // T * B or N
    std::int32_t slot_bytes      = 0;
    bool use_host_freq           = false;
    bool interleaved             = true;
    bool inverse                 = false;
};

// Zero-FP64 exact phase reduction using precomputed FP32 double-word (hi + lo) of freq / (2*pi).
// Hardware FMA preserves full 48-bit fractional cycle precision for |pos| up to 16M with 0 FP64 ops.
__device__ __forceinline__ void compute_rope_cs(const SwaPrepareArgs& a, int pos, int pair,
                                                float& cos_v, float& sin_v) {
    const float fp = static_cast<float>(pos);
    float reduced  = 0.0F;
    if (a.use_host_freq) {
        const float hi   = a.freq_2pi_hi[pair];
        const float lo   = a.freq_2pi_lo[pair];
        const float cyc  = fp * hi;
        const float frac = fmaf(fp, lo, fmaf(fp, hi, -rintf(cyc)));
        reduced          = frac * kTwoPiF;
    } else {
        const float freq =
            a.inv_freq != nullptr
                ? a.inv_freq[pair]
                : __expf(-a.log_theta_f *
                         (2.0F * static_cast<float>(pair) / static_cast<float>(a.rotary_dim)));
        const float hi   = freq * kInvTwoPiHiF;
        const float lo   = fmaf(freq, kInvTwoPiLoF, fmaf(freq, kInvTwoPiHiF, -hi));
        const float cyc  = fp * hi;
        const float frac = fmaf(fp, lo, fmaf(fp, hi, -rintf(cyc)));
        reduced          = frac * kTwoPiF;
    }
    float s = 0.0F, c = 1.0F;
    __sincosf(reduced, &s, &c);
    cos_v = c * a.attention_scale;
    sin_v = (a.inverse ? -s : s) * a.attention_scale;
}

template <bool Fp32W>
__device__ __forceinline__ void load_gain4(const void* w, int d0, float (&g)[4]) {
    if constexpr (Fp32W) {
        const float4 v = common::load_vec<float4>(static_cast<const float*>(w) + d0);
        g[0]           = v.x;
        g[1]           = v.y;
        g[2]           = v.z;
        g[3]           = v.w;
    } else {
        common::load_bf16x4(g, static_cast<const BF*>(w) + d0);
    }
}

__device__ __forceinline__ void zero_slot_128t(std::uint8_t* dst, int slot_bytes, int tid) {
    if ((slot_bytes & 15) == 0 && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
        const int n16 = slot_bytes >> 4;
        auto* dst16   = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < n16; i += 128) { dst16[i] = make_uint4(0U, 0U, 0U, 0U); }
    } else if ((slot_bytes & 3) == 0 && (reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U) {
        const int n4 = slot_bytes >> 2;
        auto* dst4   = reinterpret_cast<std::uint32_t*>(dst);
        for (int i = tid; i < n4; i += 128) { dst4[i] = 0U; }
    } else {
        for (int i = tid; i < slot_bytes; i += 128) { dst[i] = 0U; }
    }
}

// Fast-path specialized kernel for DeepSeek-V4.1 head_dim == 512, Interleaved RoPE, rotary_offset % 4 == 0:
// 1 CTA (128 threads = 4 warps) per token; 4 features per thread -> 100% coalesced loads/stores,
// single-barrier RMS reduction, zero FP64 instructions, and warp-shuffle group quantization.
template <context::KvQuantFormat Quant, bool Fp32W>
__global__ __launch_bounds__(128) void csa2_swa_prepare_d512_interleaved_kernel(
    const __grid_constant__ SwaPrepareArgs a) {
    constexpr int D = 512;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int d0    = tid * 4;

    __shared__ float warp_sums[4];

    // Gain vector is identical across all tokens handled by this CTA.
    float g[4];
    load_gain4<Fp32W>(a.kv_norm, d0, g);

    for (int m = static_cast<int>(blockIdx.x); m < a.total_tokens;
         m += static_cast<int>(gridDim.x)) {
        std::uint8_t* dst = a.temp_swa + static_cast<std::size_t>(m) * a.slot_bytes;

        bool live = true;
        int pos   = 0;
        if (a.valid_cols != nullptr) {
            const int b = m / a.tokens_per_seq;
            const int t = m - b * a.tokens_per_seq;
            const int v = a.valid_cols[b];
            if (t >= v) { live = false; }
        }
        if (live) {
            pos = a.positions[m];
            if (pos < 0) { live = false; }
        }

        if (!live) {
            zero_slot_128t(dst, a.slot_bytes, tid);
            continue;
        }

        float x[4];
        common::load_bf16x4(x, a.kv_raw + static_cast<std::size_t>(m) * D + d0);

        float wsum = fmaf(x[0], x[0], fmaf(x[1], x[1], fmaf(x[2], x[2], x[3] * x[3])));
        wsum       = common::warp_sum<32>(wsum);
        if (lane == 0) { warp_sums[warp] = wsum; }
        __syncthreads();
        const float sum_sq = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
        const float inv    = rsqrtf(fmaf(sum_sq, 1.0F / static_cast<float>(D), a.norm_epsilon));

#pragma unroll
        for (int j = 0; j < 4; ++j) { x[j] = x[j] * inv * g[j]; }

        // Tail Interleaved RoPE: only threads covering [rotary_offset, rotary_offset + rotary_dim)
        if (d0 >= a.rotary_offset && d0 < a.rotary_offset + a.rotary_dim) {
            const int pair0 = (d0 - a.rotary_offset) >> 1;
            float c0, s0, c1, s1;
            compute_rope_cs(a, pos, pair0, c0, s0);
            compute_rope_cs(a, pos, pair0 + 1, c1, s1);
            const float r0 = fmaf(x[0], c0, -x[1] * s0);
            const float r1 = fmaf(x[1], c0, x[0] * s0);
            const float r2 = fmaf(x[2], c1, -x[3] * s1);
            const float r3 = fmaf(x[3], c1, x[2] * s1);
            x[0]           = r0;
            x[1]           = r1;
            x[2]           = r2;
            x[3]           = r3;
        }

        if constexpr (Quant == context::KvQuantFormat::None) {
            auto* dst_bf = reinterpret_cast<BF*>(dst);
            common::store_bf16x4(dst_bf + d0, x);
        } else if constexpr (Quant == context::KvQuantFormat::Fp8Group32Ue8m0) {
            float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
            amax       = fmaxf(common::warp_max<8>(amax), kCsa2Fp8MinAmax);
            const auto sc = common::fp8_ue8m0_scale(amax);
            const std::uint32_t lo = common::fp8_quant_code2(x[0], x[1], sc.inverse_scale);
            const std::uint32_t hi = common::fp8_quant_code2(x[2], x[3], sc.inverse_scale);
            *reinterpret_cast<std::uint32_t*>(dst + d0) = lo | (hi << 16);
            if ((tid & 7) == 0) { dst[D + (tid >> 3)] = sc.scale; }
        } else { // Fp8Group128Ue8m0
            float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
            amax       = fmaxf(common::warp_max<32>(amax), kCsa2Fp8MinAmax);
            const auto sc = common::fp8_ue8m0_scale(amax);
            const std::uint32_t lo = common::fp8_quant_code2(x[0], x[1], sc.inverse_scale);
            const std::uint32_t hi = common::fp8_quant_code2(x[2], x[3], sc.inverse_scale);
            *reinterpret_cast<std::uint32_t*>(dst + d0) = lo | (hi << 16);
            if ((tid & 31) == 0) { dst[D + (tid >> 5)] = sc.scale; }
        }

        if (m + static_cast<int>(gridDim.x) < a.total_tokens) { __syncthreads(); }
    }
}

// General kernel for arbitrary head_dim (% 32 == 0), SplitHalf or arbitrary rotary_offset.
template <context::KvQuantFormat Quant, bool Fp32W>
__global__ __launch_bounds__(128) void csa2_swa_prepare_general_kernel(
    const __grid_constant__ SwaPrepareArgs a) {
    extern __shared__ float s_y[];
    __shared__ float warp_sums[4];
    __shared__ float inv_rms_s;

    const int tid    = static_cast<int>(threadIdx.x);
    const int D      = a.head_dim;
    const int half_r = a.rotary_dim >> 1;

    for (int m = static_cast<int>(blockIdx.x); m < a.total_tokens;
         m += static_cast<int>(gridDim.x)) {
        std::uint8_t* dst = a.temp_swa + static_cast<std::size_t>(m) * a.slot_bytes;

        bool live = true;
        int pos   = 0;
        if (a.valid_cols != nullptr) {
            const int b = m / a.tokens_per_seq;
            const int t = m - b * a.tokens_per_seq;
            const int v = a.valid_cols[b];
            if (t >= v) { live = false; }
        }
        if (live) {
            pos = a.positions[m];
            if (pos < 0) { live = false; }
        }

        if (!live) {
            zero_slot_128t(dst, a.slot_bytes, tid);
            continue;
        }

        const BF* src = a.kv_raw + static_cast<std::size_t>(m) * D;
        float sum_sq  = 0.0F;
        for (int d = tid; d < D; d += 128) {
            const float v = __bfloat162float(src[d]);
            s_y[d]        = v;
            sum_sq        = fmaf(v, v, sum_sq);
        }
        sum_sq = common::block_reduce_sum<128>(sum_sq, warp_sums);
        if (tid == 0) { inv_rms_s = rsqrtf(sum_sq / static_cast<float>(D) + a.norm_epsilon); }
        __syncthreads();
        const float inv = inv_rms_s;

        for (int d = tid; d < D; d += 128) {
            const float g = Fp32W ? static_cast<const float*>(a.kv_norm)[d]
                                  : __bfloat162float(static_cast<const BF*>(a.kv_norm)[d]);
            s_y[d]        = s_y[d] * inv * g;
        }
        __syncthreads();

        for (int pair = tid; pair < half_r; pair += 128) {
            float cs, sn;
            compute_rope_cs(a, pos, pair, cs, sn);
            const int i0   = a.rotary_offset + (a.interleaved ? (2 * pair) : pair);
            const int i1   = a.rotary_offset + (a.interleaved ? (2 * pair + 1) : (pair + half_r));
            const float x0 = s_y[i0];
            const float x1 = s_y[i1];
            s_y[i0]        = x0 * cs - x1 * sn;
            s_y[i1]        = x1 * cs + x0 * sn;
        }
        __syncthreads();

        if constexpr (Quant == context::KvQuantFormat::None) {
            auto* dst_bf = reinterpret_cast<BF*>(dst);
            for (int d = tid; d < D; d += 128) { dst_bf[d] = __float2bfloat16_rn(s_y[d]); }
        } else {
            constexpr int kGroup =
                (Quant == context::KvQuantFormat::Fp8Group32Ue8m0) ? 32 : 128;
            const int num_groups = D / kGroup;
            const int warp       = tid >> 5;
            const int lane       = tid & 31;
            for (int g = warp; g < num_groups; g += 4) {
                const int base = g * kGroup;
                float amax     = kCsa2Fp8MinAmax;
                for (int j = lane; j < kGroup; j += 32) { amax = fmaxf(amax, fabsf(s_y[base + j])); }
                amax          = common::warp_max<32>(amax);
                const auto sc = common::fp8_ue8m0_scale(amax);
                if (lane == 0) { dst[D + g] = sc.scale; }
                for (int j = lane; j < kGroup; j += 32) {
                    dst[base + j] = common::fp8_quant_code(s_y[base + j], sc.inverse_scale);
                }
            }
        }
        __syncthreads();
    }
}

void launch_swa_prepare(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                        const RopeSpec& rope_spec, const Tensor& positions,
                        const Tensor* valid_columns, bool is_ragged, std::int32_t tokens_or_t,
                        std::int32_t batch_or_1, Csa2TempSwaBuffer& temp_swa,
                        const ExecutionView& exec, const char* op_name) {
    if (!exec.valid()) { throw std::invalid_argument(std::string(op_name) + ": invalid ExecutionView"); }
    const int dev = exec.device_id();
    common::check_positive_finite(norm_epsilon, "norm_epsilon", op_name);
    common::check_contiguous_dtype(kv_raw, DType::BF16, "kv_raw", dev, op_name, true);
    if (kv_norm.dtype != DType::BF16 && kv_norm.dtype != DType::FP32) {
        throw std::invalid_argument(std::string(op_name) + ": kv_norm must be BF16 or FP32");
    }
    common::check_device_tensor(kv_norm, "kv_norm", dev, op_name, false);
    if (!kv_norm.is_contiguous() || kv_norm.ne[1] != 1 || kv_norm.ne[2] != 1 || kv_norm.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": kv_norm must be contiguous 1D [head_dim]");
    }
    const std::int32_t D = temp_swa.head_dim;
    if (D <= 0 || (D % 32) != 0 || kv_norm.ne[0] != D) {
        throw std::invalid_argument(std::string(op_name) + ": head_dim mismatch or not multiple of 32");
    }
    common::validate_csa2_rope_spec(rope_spec, D, op_name);
    const std::int32_t rdim = rope_spec.rotary_dim == 0 ? D : rope_spec.rotary_dim;
    const float* inv_freq   = nullptr;
    if (rope_spec.inv_freq != nullptr) {
        common::check_contiguous_dtype(*rope_spec.inv_freq, DType::FP32, "rope_spec.inv_freq", dev,
                                       op_name, false);
        if (rope_spec.inv_freq->ne[0] != rdim / 2 || rope_spec.inv_freq->ne[1] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": inv_freq shape mismatch");
        }
        inv_freq = static_cast<const float*>(rope_spec.inv_freq->data);
    }

    common::validate_csa2_temp_swa_buffer(temp_swa, is_ragged, tokens_or_t, batch_or_1, dev, op_name);
    if (is_ragged) {
        if (kv_raw.ne[0] != D || kv_raw.ne[1] != tokens_or_t || kv_raw.ne[2] != 1 ||
            kv_raw.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": kv_raw ragged shape must be [D, N]");
        }
    } else {
        if (kv_raw.ne[0] != D || kv_raw.ne[1] != tokens_or_t || kv_raw.ne[2] != batch_or_1 ||
            kv_raw.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": kv_raw batched shape must be [D, T, B]");
        }
    }
    common::check_disjoint(kv_raw, temp_swa.data, "kv_raw and temp_swa", op_name);

    const std::int32_t total_tokens = is_ragged ? tokens_or_t : (tokens_or_t * batch_or_1);
    common::check_contiguous_dtype(positions, DType::I32, "positions", dev, op_name, true);
    if (is_ragged) {
        if (positions.ne[0] != total_tokens || positions.ne[1] != 1 || positions.ne[2] != 1 ||
            positions.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": ragged positions must be I32 [N]");
        }
    } else {
        if (positions.ne[0] != tokens_or_t || positions.ne[1] != batch_or_1 ||
            positions.ne[2] != 1 || positions.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": batched positions must be I32 [T, B]");
        }
    }

    const std::int32_t* valid_ptr = nullptr;
    if (valid_columns != nullptr && valid_columns->data != nullptr &&
        common::tensor_numel(*valid_columns) > 0) {
        common::check_contiguous_dtype(*valid_columns, DType::I32, "valid_columns", dev, op_name,
                                       false);
        if (valid_columns->ne[0] != batch_or_1 || valid_columns->ne[1] != 1 ||
            valid_columns->ne[2] != 1 || valid_columns->ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": valid_columns must be I32 [B]");
        }
        valid_ptr = static_cast<const std::int32_t*>(valid_columns->data);
    }

    if (total_tokens <= 0) { return; }

    Csa2KvFormat fmt{};
    fmt.swa_kv_quant              = temp_swa.quant;
    const std::int32_t slot_bytes = static_cast<std::int32_t>(fmt.swa_slot_bytes(D));
    const double log_theta        = std::log(static_cast<double>(rope_spec.theta));
    const int half_r              = rdim / 2;

    SwaPrepareArgs args{};
    args.kv_raw          = static_cast<const BF*>(kv_raw.data);
    args.kv_norm         = kv_norm.data;
    args.positions       = static_cast<const std::int32_t*>(positions.data);
    args.valid_cols      = valid_ptr;
    args.inv_freq        = inv_freq;
    args.temp_swa        = static_cast<std::uint8_t*>(temp_swa.data.data);
    args.log_theta_f     = static_cast<float>(log_theta);
    args.norm_epsilon    = norm_epsilon;
    args.attention_scale = rope_spec.attention_scale;
    args.head_dim        = D;
    args.rotary_dim      = rdim;
    args.rotary_offset   = rope_spec.rotary_offset;
    args.tokens_per_seq  = tokens_or_t;
    args.total_tokens    = total_tokens;
    args.slot_bytes      = slot_bytes;
    args.interleaved     = (rope_spec.layout == RopeLayout::Interleaved);
    args.inverse         = rope_spec.inverse;
    args.use_host_freq   = (inv_freq == nullptr && half_r <= kMaxHostFreqPairs);
    if (args.use_host_freq) {
        for (int p = 0; p < half_r; ++p) {
            const double f2pi =
                std::exp(-log_theta * (2.0 * static_cast<double>(p) / static_cast<double>(rdim))) *
                kInvTwoPiD;
            const float hi      = static_cast<float>(f2pi);
            args.freq_2pi_hi[p] = hi;
            args.freq_2pi_lo[p] = static_cast<float>(f2pi - static_cast<double>(hi));
        }
    }

    const unsigned grid = static_cast<unsigned>(std::min<std::int32_t>(total_tokens, 65535));
    auto stream         = cuda_stream_of(exec);
    const bool fp32_w   = (kv_norm.dtype == DType::FP32);
    const bool fast_512 = (D == 512 && args.interleaved && (args.rotary_offset & 3) == 0 &&
                           (args.rotary_dim & 3) == 0 &&
                           common::is_aligned_ptr(kv_raw.data, 8) &&
                           common::is_aligned_ptr(kv_norm.data, fp32_w ? 16 : 8) &&
                           common::is_aligned_ptr(temp_swa.data.data, 4));

    auto dispatch = [&]<context::KvQuantFormat Q, bool FW>() {
        if (fast_512) {
            csa2_swa_prepare_d512_interleaved_kernel<Q, FW><<<grid, 128, 0, stream>>>(args);
        } else {
            const std::size_t smem = static_cast<std::size_t>(D) * sizeof(float);
            csa2_swa_prepare_general_kernel<Q, FW><<<grid, 128, smem, stream>>>(args);
        }
    };

    switch (temp_swa.quant) {
    case context::KvQuantFormat::None:
        if (fp32_w) dispatch.template operator()<context::KvQuantFormat::None, true>();
        else dispatch.template operator()<context::KvQuantFormat::None, false>();
        break;
    case context::KvQuantFormat::Fp8Group32Ue8m0:
        if (fp32_w) dispatch.template operator()<context::KvQuantFormat::Fp8Group32Ue8m0, true>();
        else dispatch.template operator()<context::KvQuantFormat::Fp8Group32Ue8m0, false>();
        break;
    case context::KvQuantFormat::Fp8Group128Ue8m0:
        if (fp32_w) dispatch.template operator()<context::KvQuantFormat::Fp8Group128Ue8m0, true>();
        else dispatch.template operator()<context::KvQuantFormat::Fp8Group128Ue8m0, false>();
        break;
    default:
        throw std::invalid_argument(std::string(op_name) + ": unsupported SWA KvQuantFormat");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void run_swa_prepare_batched(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                             const RopeSpec& rope_spec, const Tensor& positions,
                             const Tensor& valid_columns, Csa2TempSwaBuffer& temp_swa,
                             const ExecutionView& exec) {
    const std::int32_t T = temp_swa.data.ne[1];
    const std::int32_t B = temp_swa.data.ne[2];
    launch_swa_prepare(kv_raw, kv_norm, norm_epsilon, rope_spec, positions, &valid_columns, false,
                       T, B, temp_swa, exec, "csa2_swa_prepare(batched)");
}

void run_swa_prepare_ragged(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                            const RopeSpec& rope_spec, const RaggedBatchView& batch,
                            Csa2TempSwaBuffer& temp_swa, const ExecutionView& exec) {
    if (batch.num_seqs < 1 || batch.total_tokens < 0) {
        throw std::invalid_argument("csa2_swa_prepare(ragged): invalid RaggedBatchView");
    }
    launch_swa_prepare(kv_raw, kv_norm, norm_epsilon, rope_spec, batch.positions, nullptr, true,
                       batch.total_tokens, 1, temp_swa, exec, "csa2_swa_prepare(ragged)");
}

} // namespace ninfer::ops::sm12x_attn::csa2
