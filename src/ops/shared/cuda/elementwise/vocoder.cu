#include "ninfer/ops/vocoder.h"

#include "common/base/vocoder_operands.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace ninfer::ops {
namespace {

constexpr float kTwoPi   = 6.28318530717958647692F;
constexpr float kSqrt2Pi = 0.79788456080286535588F;

// Tiled FP32 GEMM: out [N, T] = weight [K, N]^T @ input [K, T] + bias [N]
// Note: weight[k, n] is stored at weight[n * K + k]; input[k, t] at input[t * K + k].
template <int kTile>
__global__ void gemm_f32_tiled_kernel(const float* __restrict__ input,
                                      const float* __restrict__ weight,
                                      const float* __restrict__ bias, float* __restrict__ out,
                                      std::int32_t K, std::int32_t N, std::int32_t T) {
    __shared__ float sm_w[kTile][kTile + 1];
    __shared__ float sm_x[kTile][kTile + 1];

    const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t ty = static_cast<std::int32_t>(threadIdx.y);
    const std::int32_t n  = static_cast<std::int32_t>(blockIdx.x) * kTile + ty;
    const std::int32_t t  = static_cast<std::int32_t>(blockIdx.y) * kTile + tx;

    float acc = 0.0F;
    for (std::int32_t k0 = 0; k0 < K; k0 += kTile) {
        const std::int32_t kw = k0 + tx;
        const std::int32_t kx = k0 + ty;
        sm_w[ty][tx] =
            (n < N && kw < K) ? weight[static_cast<std::int64_t>(n) * K + kw] : 0.0F;
        sm_x[ty][tx] =
            (t < T && kx < K) ? input[static_cast<std::int64_t>(t) * K + kx] : 0.0F;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) { acc = fmaf(sm_w[ty][kk], sm_x[kk][tx], acc); }
        __syncthreads();
    }

    if (n < N && t < T) {
        if (bias != nullptr) { acc += bias[n]; }
        out[static_cast<std::int64_t>(t) * N + n] = acc;
    }
}

// Warp-per-output-element FP32 ConvTranspose1d:
//   input:  [C_in, T_in]
//   weight: [K, C_out, C_in]
//   bias:   nullptr or [C_out]
//   out:    [C_out, T_out]
__global__ void conv_transpose1d_warp_kernel(const float* __restrict__ input,
                                             const float* __restrict__ weight,
                                             const float* __restrict__ bias,
                                             float* __restrict__ out, std::int32_t c_in,
                                             std::int32_t t_in, std::int32_t k_size,
                                             std::int32_t c_out, std::int32_t t_out,
                                             std::int32_t stride, std::int32_t padding) {
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t oc   = static_cast<std::int32_t>(blockIdx.y) * 4 + warp;
    if (t >= t_out || oc >= c_out) { return; }

    // Find smallest k >= 0 such that (t + padding - k) % stride == 0
    const std::int32_t tp     = t + padding;
    std::int32_t k_start      = tp % stride;
    if (k_start < 0) { k_start += stride; }

    float acc = 0.0F;
    for (std::int32_t k = k_start; k < k_size; k += stride) {
        const std::int32_t ti = (tp - k) / stride;
        if (ti < 0 || ti >= t_in) { continue; }
        const float* x_col = input + static_cast<std::int64_t>(ti) * c_in;
        for (std::int32_t ic = lane; ic < c_in; ic += 32) {
            const std::int64_t w_off =
                (static_cast<std::int64_t>(ic) * c_out + oc) * k_size + k;
            acc = fmaf(x_col[ic], weight[w_off], acc);
        }
    }

    acc = common::warp_sum<32>(acc);
    if (lane == 0) {
        if (bias != nullptr) { acc += bias[oc]; }
        out[static_cast<std::int64_t>(t) * c_out + oc] = acc;
    }
}

// Block-per-column FP32 LayerNorm (supports affine or affine=False).
template <int BlockSize>
__global__ void layer_norm_f32_kernel(const float* __restrict__ input,
                                      const float* __restrict__ weight,
                                      const float* __restrict__ bias, float* __restrict__ out,
                                      std::int32_t d, std::int64_t cols, float eps) {
    const std::int64_t col = static_cast<std::int64_t>(blockIdx.x);
    if (col >= cols) { return; }
    const float* x = input + col * d;
    float* y       = out + col * d;

    __shared__ float smem[BlockSize / 32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    float sum = 0.0F;
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += BlockSize) {
        sum += x[i];
    }
    sum = common::block_reduce_sum<BlockSize>(sum, smem);
    if (threadIdx.x == 0U) { s_mean = sum / static_cast<float>(d); }
    __syncthreads();
    const float mean = s_mean;

    float var_sum = 0.0F;
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += BlockSize) {
        const float diff = x[i] - mean;
        var_sum          = fmaf(diff, diff, var_sum);
    }
    var_sum = common::block_reduce_sum<BlockSize>(var_sum, smem);
    if (threadIdx.x == 0U) { s_inv_std = rsqrtf(var_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv_std = s_inv_std;

    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += BlockSize) {
        float v = (x[i] - mean) * inv_std;
        if (weight != nullptr) { v *= weight[i]; }
        if (bias != nullptr) { v += bias[i]; }
        y[i] = v;
    }
}

template <typename T>
__device__ __forceinline__ float load_elem(const T* p) {
    return *p;
}
template <>
__device__ __forceinline__ float load_elem<__nv_bfloat16>(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}
template <typename T>
__device__ __forceinline__ void store_elem(T* p, float v) {
    *p = v;
}
template <>
__device__ __forceinline__ void store_elem<__nv_bfloat16>(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16_rn(v);
}

template <typename T, int BlockSize>
__global__ void l2_norm_kernel(const T* __restrict__ input, T* __restrict__ out, std::int32_t d,
                               std::int64_t cols, float eps) {
    const std::int64_t col = static_cast<std::int64_t>(blockIdx.x);
    if (col >= cols) { return; }
    const T* x = input + col * d;
    T* y       = out + col * d;

    __shared__ float smem[BlockSize / 32];
    __shared__ float s_scale;

    float sq_sum = 0.0F;
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += BlockSize) {
        const float v = load_elem(x + i);
        sq_sum        = fmaf(v, v, sq_sum);
    }
    sq_sum = common::block_reduce_sum<BlockSize>(sq_sum, smem);
    if (threadIdx.x == 0U) {
        const float norm = sqrtf(sq_sum);
        s_scale          = 1.0F / (norm > eps ? norm : eps);
    }
    __syncthreads();
    const float scale = s_scale;

    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += BlockSize) {
        store_elem(y + i, load_elem(x + i) * scale);
    }
}

enum class UnaryKind : std::uint8_t { LeakyRelu, Elu, Silu, Mish, GeluTanh };

template <UnaryKind Kind>
__global__ void unary_f32_kernel(const float* __restrict__ x, float* __restrict__ out,
                                 std::int64_t n, float param) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    const float v = x[idx];
    float r       = v;
    if constexpr (Kind == UnaryKind::LeakyRelu) {
        r = v >= 0.0F ? v : v * param;
    } else if constexpr (Kind == UnaryKind::Elu) {
        r = v > 0.0F ? v : param * expm1f(v);
    } else if constexpr (Kind == UnaryKind::Silu) {
        r = v / (1.0F + expf(-v));
    } else if constexpr (Kind == UnaryKind::Mish) {
        const float sp = (v > 20.0F) ? v : log1pf(expf(v));
        r              = v * tanhf(sp);
    } else if constexpr (Kind == UnaryKind::GeluTanh) {
        r = 0.5F * v * (1.0F + tanhf(kSqrt2Pi * (v + 0.044715F * v * v * v)));
    }
    out[idx] = r;
}

__global__ void snake_f32_kernel(const float* __restrict__ x, const float* __restrict__ alpha,
                                 float* __restrict__ out, std::int32_t c, std::int64_t total) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const std::int32_t ch = static_cast<std::int32_t>(idx % c);
    const float a         = alpha[ch];
    const float v         = x[idx];
    const float s         = sinf(a * v);
    out[idx]              = v + (s * s) / (a + 1.0e-9F);
}

__global__ void adaln_modulate_f32_kernel(const float* __restrict__ x,
                                          const float* __restrict__ shift,
                                          const float* __restrict__ scale, float* __restrict__ out,
                                          std::int32_t c, std::int32_t t, std::int32_t b) {
    const std::int64_t total = static_cast<std::int64_t>(c) * t * b;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const std::int32_t ch    = static_cast<std::int32_t>(idx % c);
    const std::int32_t batch = static_cast<std::int32_t>((idx / (static_cast<std::int64_t>(c) * t)));
    const std::int64_t pidx  = static_cast<std::int64_t>(batch) * c + ch;
    out[idx]                 = fmaf(x[idx], 1.0F + scale[pidx], shift[pidx]);
}

__global__ void gated_residual_add_f32_kernel(const float* __restrict__ update,
                                              const float* __restrict__ gate,
                                              float* __restrict__ residual, std::int32_t c,
                                              std::int32_t t, std::int32_t b) {
    const std::int64_t total = static_cast<std::int64_t>(c) * t * b;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const std::int32_t ch    = static_cast<std::int32_t>(idx % c);
    const std::int32_t batch = static_cast<std::int32_t>((idx / (static_cast<std::int64_t>(c) * t)));
    const std::int64_t pidx  = static_cast<std::int64_t>(batch) * c + ch;
    residual[idx]            = fmaf(gate[pidx], update[idx], residual[idx]);
}

__global__ void upsample_nearest_1d_f32_kernel(const float* __restrict__ input,
                                               float* __restrict__ out, std::int32_t c,
                                               std::int32_t t_out, std::int32_t scale) {
    const std::int64_t total = static_cast<std::int64_t>(c) * t_out;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const std::int32_t ch = static_cast<std::int32_t>(idx % c);
    const std::int32_t to = static_cast<std::int32_t>(idx / c);
    const std::int32_t ti = to / scale;
    out[idx]              = input[static_cast<std::int64_t>(ti) * c + ch];
}

__global__ void reflect_pad_left1_f32_kernel(const float* __restrict__ input,
                                             float* __restrict__ out, std::int32_t c,
                                             std::int32_t t_out) {
    const std::int64_t total = static_cast<std::int64_t>(c) * t_out;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const std::int32_t ch = static_cast<std::int32_t>(idx % c);
    const std::int32_t to = static_cast<std::int32_t>(idx / c);
    const std::int32_t ti = (to == 0) ? 1 : (to - 1);
    out[idx]              = input[static_cast<std::int64_t>(ti) * c + ch];
}

// Warp-per-(head, query_t) FP32 ESPnet RelPositionMultiHeadedAttention.
// Supports arbitrary head_dim D <= 128 (Flow uses D = 64).
__global__ void rel_pos_attention_f32_kernel(const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             const float* __restrict__ pos_proj,
                                             const float* __restrict__ pos_bias_u,
                                             const float* __restrict__ pos_bias_v,
                                             float* __restrict__ out, std::int32_t d,
                                             std::int32_t h, std::int32_t t, float scale) {
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t qi   = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    const std::int32_t hi   = static_cast<std::int32_t>(blockIdx.y);
    if (qi >= t || hi >= h) { return; }

    const std::int64_t hd = static_cast<std::int64_t>(h) * d;
    const float* q_ptr    = q + static_cast<std::int64_t>(qi) * hd + static_cast<std::int64_t>(hi) * d;
    const float* u_ptr    = pos_bias_u + static_cast<std::int64_t>(hi) * d;
    const float* v_ptr    = pos_bias_v + static_cast<std::int64_t>(hi) * d;

    // Cache q+u and q+v in registers (up to 4 floats/lane => D <= 128)
    float qu[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float qv[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int r = 0; r < 4; ++r) {
        const std::int32_t dim = lane + r * 32;
        if (dim < d) {
            const float qval = q_ptr[dim];
            qu[r]            = qval + u_ptr[dim];
            qv[r]            = qval + v_ptr[dim];
        }
    }

    float m_max = -1.0e30F;
    float l_sum = 0.0F;

    for (std::int32_t kj = 0; kj < t; ++kj) {
        const float* k_ptr =
            k + static_cast<std::int64_t>(kj) * hd + static_cast<std::int64_t>(hi) * d;
        const std::int32_t p_idx = (t - 1) - qi + kj;
        const float* p_ptr =
            pos_proj + static_cast<std::int64_t>(p_idx) * hd + static_cast<std::int64_t>(hi) * d;

        float dot = 0.0F;
        for (int r = 0; r < 4; ++r) {
            const std::int32_t dim = lane + r * 32;
            if (dim < d) {
                dot = fmaf(qu[r], k_ptr[dim], dot);
                dot = fmaf(qv[r], p_ptr[dim], dot);
            }
        }
        const float score = common::warp_sum<32>(dot) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum             = l_sum * alpha + beta;

        const float* val_ptr =
            v + static_cast<std::int64_t>(kj) * hd + static_cast<std::int64_t>(hi) * d;
        for (int r = 0; r < 4; ++r) {
            const std::int32_t dim = lane + r * 32;
            if (dim < d) { acc[r] = fmaf(beta, val_ptr[dim], acc[r] * alpha); }
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0F) ? (1.0F / l_sum) : 0.0F;
    float* out_ptr =
        out + static_cast<std::int64_t>(qi) * hd + static_cast<std::int64_t>(hi) * d;
    for (int r = 0; r < 4; ++r) {
        const std::int32_t dim = lane + r * 32;
        if (dim < d) { out_ptr[dim] = acc[r] * inv_l; }
    }
}

// Warp-per-(batch, head, query_t) FP32 SDPA (supports T_q != T_kv, B >= 1, causal or full).
__global__ void sdpa_f32_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                const float* __restrict__ v, float* __restrict__ out,
                                std::int32_t d, std::int32_t h, std::int32_t t_q,
                                std::int32_t t_kv, std::int32_t b, float scale, bool causal,
                                std::int32_t kv_offset) {
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t qi   = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    const std::int32_t bh   = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t bi   = bh / h;
    const std::int32_t hi   = bh % h;
    if (qi >= t_q || bi >= b) { return; }

    const std::int64_t hd        = static_cast<std::int64_t>(h) * d;
    const std::int64_t q_batch   = static_cast<std::int64_t>(bi) * t_q * hd;
    const std::int64_t kv_batch  = static_cast<std::int64_t>(bi) * t_kv * hd;
    const float* q_ptr =
        q + q_batch + static_cast<std::int64_t>(qi) * hd + static_cast<std::int64_t>(hi) * d;

    float qreg[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float acc[4]  = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int r = 0; r < 4; ++r) {
        const std::int32_t dim = lane + r * 32;
        if (dim < d) { qreg[r] = q_ptr[dim]; }
    }

    const std::int32_t k_end = causal ? min(t_kv, kv_offset + qi + 1) : t_kv;
    float m_max              = -1.0e30F;
    float l_sum              = 0.0F;

    for (std::int32_t kj = 0; kj < k_end; ++kj) {
        const float* k_ptr =
            k + kv_batch + static_cast<std::int64_t>(kj) * hd + static_cast<std::int64_t>(hi) * d;
        float dot = 0.0F;
        for (int r = 0; r < 4; ++r) {
            const std::int32_t dim = lane + r * 32;
            if (dim < d) { dot = fmaf(qreg[r], k_ptr[dim], dot); }
        }
        const float score = common::warp_sum<32>(dot) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum             = l_sum * alpha + beta;

        const float* val_ptr =
            v + kv_batch + static_cast<std::int64_t>(kj) * hd + static_cast<std::int64_t>(hi) * d;
        for (int r = 0; r < 4; ++r) {
            const std::int32_t dim = lane + r * 32;
            if (dim < d) { acc[r] = fmaf(beta, val_ptr[dim], acc[r] * alpha); }
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0F) ? (1.0F / l_sum) : 0.0F;
    float* out_ptr =
        out + q_batch + static_cast<std::int64_t>(qi) * hd + static_cast<std::int64_t>(hi) * d;
    for (int r = 0; r < 4; ++r) {
        const std::int32_t dim = lane + r * 32;
        if (dim < d) { out_ptr[dim] = acc[r] * inv_l; }
    }
}

__device__ __forceinline__ float hann_periodic_16(int n) {
    return 0.5F * (1.0F - cosf(kTwoPi * static_cast<float>(n) / 16.0F));
}

// 1 thread per frame t computes all 9 complex frequency bins (18 floats) for n_fft=16, hop=4.
__global__ void hift_stft_16_f32_kernel(const float* __restrict__ signal,
                                        float* __restrict__ out_ri, std::int32_t sig_len,
                                        std::int32_t n_frames) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n_frames) { return; }

    float win_x[16];
    const std::int32_t base = t * 4 - 8;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        std::int32_t idx = base + n;
        if (idx < 0) {
            idx = -idx;
        } else if (idx >= sig_len) {
            idx = 2 * sig_len - 2 - idx;
        }
        idx      = max(0, min(sig_len - 1, idx));
        win_x[n] = signal[idx] * hann_periodic_16(n);
    }

    float* dst = out_ri + static_cast<std::int64_t>(t) * 18;
    for (int k = 0; k <= 8; ++k) {
        float re = 0.0F;
        float im = 0.0F;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const float ang = kTwoPi * static_cast<float>(k * n) / 16.0F;
            float s, c;
            __sincosf(ang, &s, &c);
            re = fmaf(win_x[n], c, re);
            im = fmaf(-win_x[n], s, im);
        }
        dst[k]     = re;
        dst[9 + k] = im;
    }
}

// 1 thread per output audio sample s in [0, (n_frames - 1) * 4): overlap-add of up to 4 frames.
__global__ void hift_istft_16_f32_kernel(const float* __restrict__ x_post,
                                         float* __restrict__ out_wav, std::int32_t n_frames,
                                         std::int32_t out_len, float audio_limit) {
    const std::int32_t s = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= out_len) { return; }

    const std::int32_t p     = s + 8;
    const std::int32_t t_min = max(0, (p - 15 + 3) / 4);
    const std::int32_t t_max = min(n_frames - 1, p / 4);

    float num = 0.0F;
    float den = 0.0F;
    for (std::int32_t t = t_min; t <= t_max; ++t) {
        const int n         = p - 4 * t;
        const float w       = hann_periodic_16(n);
        const float* x_col  = x_post + static_cast<std::int64_t>(t) * 18;

        // Decode mag = min(exp(x[:9]), 100), phase = sin(x[9:]) -> Re, Im
        const float mag0 = fminf(expf(x_col[0]), 100.0F);
        const float ph0  = sinf(x_col[9]);
        const float re0  = mag0 * cosf(ph0);

        const float mag8 = fminf(expf(x_col[8]), 100.0F);
        const float ph8  = sinf(x_col[17]);
        const float re8  = mag8 * cosf(ph8);

        float val = re0 + ((n & 1) ? -re8 : re8);
#pragma unroll
        for (int k = 1; k <= 7; ++k) {
            const float mag = fminf(expf(x_col[k]), 100.0F);
            const float ph  = sinf(x_col[9 + k]);
            float sph, cph;
            __sincosf(ph, &sph, &cph);
            const float re = mag * cph;
            const float im = mag * sph;

            const float ang = kTwoPi * static_cast<float>(k * n) / 16.0F;
            float sa, ca;
            __sincosf(ang, &sa, &ca);
            val += 2.0F * (re * ca - im * sa);
        }
        val *= (1.0F / 16.0F);
        num = fmaf(val, w, num);
        den = fmaf(w, w, den);
    }

    float y = (den > 1.0e-11F) ? (num / den) : 0.0F;
    if (audio_limit > 0.0F) { y = fmaxf(-audio_limit, fminf(audio_limit, y)); }
    out_wav[s] = y;
}

__global__ void rope_neox_bf16_kernel(__nv_bfloat16* __restrict__ x, std::int32_t d, std::int32_t h,
                                      std::int32_t t, std::int32_t pos_offset, float log_theta) {
    const std::int32_t half = d / 2;
    const std::int64_t total = static_cast<std::int64_t>(half) * h * t;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }

    const std::int32_t i  = static_cast<std::int32_t>(idx % half);
    const std::int64_t ht = idx / half;
    const std::int32_t hi = static_cast<std::int32_t>(ht % h);
    const std::int32_t ti = static_cast<std::int32_t>(ht / h);

    const float inv_freq = expf(-static_cast<float>(2 * i) / static_cast<float>(d) * log_theta);
    const float angle    = static_cast<float>(pos_offset + ti) * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);

    const std::int64_t base = (static_cast<std::int64_t>(ti) * h + hi) * d;
    const float x0          = __bfloat162float(x[base + i]);
    const float x1          = __bfloat162float(x[base + i + half]);
    x[base + i]             = __float2bfloat16_rn(x0 * c - x1 * s);
    x[base + i + half]      = __float2bfloat16_rn(x1 * c + x0 * s);
}

__global__ void sdpa_bf16_causal_kernel(const __nv_bfloat16* __restrict__ q,
                                        const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        __nv_bfloat16* __restrict__ out, std::int32_t d,
                                        std::int32_t h, std::int32_t t_q, std::int32_t t_kv,
                                        float scale, std::int32_t kv_offset) {
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t qi   = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    const std::int32_t hi   = static_cast<std::int32_t>(blockIdx.y);
    if (qi >= t_q || hi >= h) { return; }

    const std::int64_t hd        = static_cast<std::int64_t>(h) * d;
    const __nv_bfloat16* q_ptr   = q + static_cast<std::int64_t>(qi) * hd + static_cast<std::int64_t>(hi) * d;
    float qreg[4]                = {0.0F, 0.0F, 0.0F, 0.0F};
    float acc[4]                 = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int r = 0; r < 4; ++r) {
        const std::int32_t dim = lane + r * 32;
        if (dim < d) { qreg[r] = __bfloat162float(q_ptr[dim]); }
    }

    const std::int32_t k_end = min(t_kv, kv_offset + qi + 1);
    float m_max              = -1.0e30F;
    float l_sum              = 0.0F;
    for (std::int32_t kj = 0; kj < k_end; ++kj) {
        const __nv_bfloat16* k_ptr =
            k + static_cast<std::int64_t>(kj) * hd + static_cast<std::int64_t>(hi) * d;
        float dot = 0.0F;
        for (int r = 0; r < 4; ++r) {
            const std::int32_t dim = lane + r * 32;
            if (dim < d) { dot = fmaf(qreg[r], __bfloat162float(k_ptr[dim]), dot); }
        }
        const float score = common::warp_sum<32>(dot) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum             = l_sum * alpha + beta;

        const __nv_bfloat16* v_ptr =
            v + static_cast<std::int64_t>(kj) * hd + static_cast<std::int64_t>(hi) * d;
        for (int r = 0; r < 4; ++r) {
            const std::int32_t dim = lane + r * 32;
            if (dim < d) { acc[r] = fmaf(beta, __bfloat162float(v_ptr[dim]), acc[r] * alpha); }
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0F) ? (1.0F / l_sum) : 0.0F;
    __nv_bfloat16* out_ptr =
        out + static_cast<std::int64_t>(qi) * hd + static_cast<std::int64_t>(hi) * d;
    for (int r = 0; r < 4; ++r) {
        const std::int32_t dim = lane + r * 32;
        if (dim < d) { out_ptr[dim] = __float2bfloat16_rn(acc[r] * inv_l); }
    }
}

__global__ void pack_dit_cfg_input_f32_kernel(const float* __restrict__ x,
                                              const float* __restrict__ mu,
                                              const float* __restrict__ spks,
                                              const float* __restrict__ cond,
                                              float* __restrict__ out, std::int32_t c,
                                              std::int32_t t) {
    const std::int64_t total = static_cast<std::int64_t>(4) * c * t * 2;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }

    const std::int32_t c4    = 4 * c;
    const std::int32_t ch    = static_cast<std::int32_t>(idx % c4);
    const std::int64_t tb    = idx / c4;
    const std::int32_t ti    = static_cast<std::int32_t>(tb % t);
    const std::int32_t batch = static_cast<std::int32_t>(tb / t);

    const std::int32_t seg = ch / c;
    const std::int32_t lc  = ch % c;
    float val              = 0.0F;
    if (seg == 0) {
        val = x[static_cast<std::int64_t>(ti) * c + lc];
    } else if (batch == 0) {
        if (seg == 1) {
            val = mu[static_cast<std::int64_t>(ti) * c + lc];
        } else if (seg == 2) {
            val = spks[lc];
        } else {
            val = cond[static_cast<std::int64_t>(ti) * c + lc];
        }
    }
    out[idx] = val;
}

__global__ void cfg_euler_step_f32_kernel(const float* __restrict__ dphi_cfg,
                                          float* __restrict__ x, std::int64_t ct, float dt,
                                          float cfg_rate) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= ct) { return; }
    const float cond   = dphi_cfg[idx];
    const float uncond = dphi_cfg[ct + idx];
    const float dphi   = (1.0F + cfg_rate) * cond - cfg_rate * uncond;
    x[idx]             = fmaf(dt, dphi, x[idx]);
}

__global__ void axpy_f32_kernel(const float* __restrict__ y, float* __restrict__ x, std::int64_t n,
                                float alpha) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    x[idx] = fmaf(alpha, y[idx], x[idx]);
}

__global__ void scale_f32_kernel(float* __restrict__ x, std::int64_t n, float scale) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    x[idx] *= scale;
}

__global__ void split_qkv_f32_kernel(const float* __restrict__ qkv, float* __restrict__ q,
                                     float* __restrict__ k, float* __restrict__ v, std::int32_t c,
                                     std::int32_t t) {
    const std::int64_t total = static_cast<std::int64_t>(c) * t;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const std::int32_t ch = static_cast<std::int32_t>(idx % c);
    const std::int32_t ti = static_cast<std::int32_t>(idx / c);
    const std::int64_t s0 = static_cast<std::int64_t>(ti) * (3 * c) + ch;
    q[idx]                = qkv[s0];
    k[idx]                = qkv[s0 + c];
    v[idx]                = qkv[s0 + 2 * c];
}

} // namespace

void gemm_f32(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
              const ExecutionView& exec) {
    common::validate_gemm_f32(input, weight, bias, out, exec.device_id());
    const std::int32_t K = input.ne[0];
    const std::int32_t T = input.ne[1];
    const std::int32_t N = weight.ne[1];
    if (N == 0 || T == 0) { return; }

    constexpr int kTile = 16;
    const dim3 block(kTile, kTile, 1U);
    const dim3 grid(static_cast<unsigned>((N + kTile - 1) / kTile),
                    static_cast<unsigned>((T + kTile - 1) / kTile), 1U);
    gemm_f32_tiled_kernel<kTile><<<grid, block, 0, cuda_stream_of(exec)>>>(
        static_cast<const float*>(input.data), static_cast<const float*>(weight.data),
        bias.data != nullptr ? static_cast<const float*>(bias.data) : nullptr,
        static_cast<float*>(out.data), K, N, T);
    CUDA_CHECK(cudaGetLastError());
}

void conv_transpose1d(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
                      const ConvTranspose1dOptions& opts, const ExecutionView& exec) {
    common::validate_conv_transpose1d(input, weight, bias, out, opts, exec.device_id());
    const std::int32_t c_in  = input.ne[0];
    const std::int32_t t_in  = input.ne[1];
    const std::int32_t k     = weight.ne[0];
    const std::int32_t c_out = weight.ne[1];
    const std::int32_t t_out = out.ne[1];

    const dim3 grid(static_cast<unsigned>(t_out), static_cast<unsigned>((c_out + 3) / 4), 1U);
    conv_transpose1d_warp_kernel<<<grid, 128U, 0, cuda_stream_of(exec)>>>(
        static_cast<const float*>(input.data), static_cast<const float*>(weight.data),
        bias.data != nullptr ? static_cast<const float*>(bias.data) : nullptr,
        static_cast<float*>(out.data), c_in, t_in, k, c_out, t_out, opts.stride, opts.padding);
    CUDA_CHECK(cudaGetLastError());
}

void layer_norm_f32(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
                    float epsilon, const ExecutionView& exec) {
    common::validate_layer_norm_f32(input, weight, bias, out, epsilon, exec.device_id());
    const std::int32_t d    = input.ne[0];
    const std::int64_t cols = input.numel() / d;
    if (cols == 0) { return; }

    const float* w_ptr = weight.data != nullptr ? static_cast<const float*>(weight.data) : nullptr;
    const float* b_ptr = bias.data != nullptr ? static_cast<const float*>(bias.data) : nullptr;
    if (d <= 64) {
        layer_norm_f32_kernel<64><<<static_cast<unsigned>(cols), 64U, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(input.data), w_ptr, b_ptr, static_cast<float*>(out.data), d,
            cols, epsilon);
    } else if (d <= 256) {
        layer_norm_f32_kernel<128><<<static_cast<unsigned>(cols), 128U, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(input.data), w_ptr, b_ptr, static_cast<float*>(out.data), d,
            cols, epsilon);
    } else {
        layer_norm_f32_kernel<256><<<static_cast<unsigned>(cols), 256U, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(input.data), w_ptr, b_ptr, static_cast<float*>(out.data), d,
            cols, epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

void l2_norm(const Tensor& input, Tensor& out, float epsilon, const ExecutionView& exec) {
    common::validate_l2_norm(input, out, epsilon, exec.device_id());
    const std::int32_t d    = input.ne[0];
    const std::int64_t cols = input.numel() / d;
    if (cols == 0) { return; }

    if (input.dtype == DType::BF16) {
        l2_norm_kernel<__nv_bfloat16, 256>
            <<<static_cast<unsigned>(cols), 256U, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(input.data),
                static_cast<__nv_bfloat16*>(out.data), d, cols, epsilon);
    } else {
        l2_norm_kernel<float, 256>
            <<<static_cast<unsigned>(cols), 256U, 0, cuda_stream_of(exec)>>>(
                static_cast<const float*>(input.data), static_cast<float*>(out.data), d, cols,
                epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

void leaky_relu_f32(const Tensor& x, Tensor& out, float negative_slope, const ExecutionView& exec) {
    common::validate_unary_f32("leaky_relu_f32", x, out, exec.device_id());
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    unary_f32_kernel<UnaryKind::LeakyRelu>
        <<<static_cast<unsigned>((n + 255) / 256), 256U, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(x.data), static_cast<float*>(out.data), n, negative_slope);
    CUDA_CHECK(cudaGetLastError());
}

void elu_f32(const Tensor& x, Tensor& out, float alpha, const ExecutionView& exec) {
    common::validate_unary_f32("elu_f32", x, out, exec.device_id());
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    unary_f32_kernel<UnaryKind::Elu>
        <<<static_cast<unsigned>((n + 255) / 256), 256U, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(x.data), static_cast<float*>(out.data), n, alpha);
    CUDA_CHECK(cudaGetLastError());
}

void silu_f32(const Tensor& x, Tensor& out, const ExecutionView& exec) {
    common::validate_unary_f32("silu_f32", x, out, exec.device_id());
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    unary_f32_kernel<UnaryKind::Silu>
        <<<static_cast<unsigned>((n + 255) / 256), 256U, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(x.data), static_cast<float*>(out.data), n, 0.0F);
    CUDA_CHECK(cudaGetLastError());
}

void mish_f32(const Tensor& x, Tensor& out, const ExecutionView& exec) {
    common::validate_unary_f32("mish_f32", x, out, exec.device_id());
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    unary_f32_kernel<UnaryKind::Mish>
        <<<static_cast<unsigned>((n + 255) / 256), 256U, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(x.data), static_cast<float*>(out.data), n, 0.0F);
    CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_f32(const Tensor& x, Tensor& out, const ExecutionView& exec) {
    common::validate_unary_f32("gelu_tanh_f32", x, out, exec.device_id());
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    unary_f32_kernel<UnaryKind::GeluTanh>
        <<<static_cast<unsigned>((n + 255) / 256), 256U, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(x.data), static_cast<float*>(out.data), n, 0.0F);
    CUDA_CHECK(cudaGetLastError());
}

void snake_f32(const Tensor& x, const Tensor& alpha, Tensor& out, const ExecutionView& exec) {
    common::validate_snake_f32(x, alpha, out, exec.device_id());
    const std::int64_t total = x.numel();
    if (total == 0) { return; }
    snake_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256U, 0, cuda_stream_of(exec)>>>(
        static_cast<const float*>(x.data), static_cast<const float*>(alpha.data),
        static_cast<float*>(out.data), x.ne[0], total);
    CUDA_CHECK(cudaGetLastError());
}

void adaln_modulate_f32(const Tensor& x_norm, const Tensor& shift, const Tensor& scale, Tensor& out,
                        const ExecutionView& exec) {
    common::validate_adaln_f32("adaln_modulate_f32", x_norm, shift, &scale, out, exec.device_id());
    const std::int32_t c     = x_norm.ne[0];
    const std::int32_t t     = x_norm.ne[1];
    const std::int32_t b     = x_norm.ne[2];
    const std::int64_t total = static_cast<std::int64_t>(c) * t * b;
    if (total == 0) { return; }
    adaln_modulate_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256U, 0,
                                cuda_stream_of(exec)>>>(
        static_cast<const float*>(x_norm.data), static_cast<const float*>(shift.data),
        static_cast<const float*>(scale.data), static_cast<float*>(out.data), c, t, b);
    CUDA_CHECK(cudaGetLastError());
}

void gated_residual_add_f32(const Tensor& update, const Tensor& gate, Tensor& residual,
                            const ExecutionView& exec) {
    common::validate_adaln_f32("gated_residual_add_f32", update, gate, nullptr, residual,
                               exec.device_id());
    const std::int32_t c     = update.ne[0];
    const std::int32_t t     = update.ne[1];
    const std::int32_t b     = update.ne[2];
    const std::int64_t total = static_cast<std::int64_t>(c) * t * b;
    if (total == 0) { return; }
    gated_residual_add_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256U, 0,
                                    cuda_stream_of(exec)>>>(
        static_cast<const float*>(update.data), static_cast<const float*>(gate.data),
        static_cast<float*>(residual.data), c, t, b);
    CUDA_CHECK(cudaGetLastError());
}

void upsample_nearest_1d_f32(const Tensor& input, std::int32_t scale, Tensor& out,
                             const ExecutionView& exec) {
    common::validate_upsample_nearest_1d_f32(input, scale, out, exec.device_id());
    const std::int64_t total = out.numel();
    if (total == 0) { return; }
    upsample_nearest_1d_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256U, 0,
                                     cuda_stream_of(exec)>>>(
        static_cast<const float*>(input.data), static_cast<float*>(out.data), input.ne[0],
        out.ne[1], scale);
    CUDA_CHECK(cudaGetLastError());
}

void reflect_pad_left1_f32(const Tensor& input, Tensor& out, const ExecutionView& exec) {
    common::validate_reflect_pad_left1_f32(input, out, exec.device_id());
    const std::int64_t total = out.numel();
    if (total == 0) { return; }
    reflect_pad_left1_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256U, 0,
                                   cuda_stream_of(exec)>>>(
        static_cast<const float*>(input.data), static_cast<float*>(out.data), input.ne[0],
        out.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void rel_pos_attention_f32(const Tensor& q, const Tensor& k, const Tensor& v,
                           const Tensor& pos_proj, const Tensor& pos_bias_u,
                           const Tensor& pos_bias_v, Tensor& out, float scale,
                           const ExecutionView& exec) {
    common::validate_rel_pos_attention_f32(q, k, v, pos_proj, pos_bias_u, pos_bias_v, out,
                                           exec.device_id());
    const std::int32_t d = q.ne[0];
    const std::int32_t h = q.ne[1];
    const std::int32_t t = q.ne[2];
    if (d > 128) { throw std::invalid_argument("rel_pos_attention_f32: head_dim > 128"); }
    if (t == 0) { return; }

    const dim3 grid(static_cast<unsigned>((t + 3) / 4), static_cast<unsigned>(h), 1U);
    rel_pos_attention_f32_kernel<<<grid, 128U, 0, cuda_stream_of(exec)>>>(
        static_cast<const float*>(q.data), static_cast<const float*>(k.data),
        static_cast<const float*>(v.data), static_cast<const float*>(pos_proj.data),
        static_cast<const float*>(pos_bias_u.data), static_cast<const float*>(pos_bias_v.data),
        static_cast<float*>(out.data), d, h, t, scale);
    CUDA_CHECK(cudaGetLastError());
}

void sdpa_f32(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out, float scale,
              bool causal, std::int32_t kv_offset, const ExecutionView& exec) {
    common::validate_sdpa_f32(q, k, v, out, kv_offset, exec.device_id());
    const std::int32_t d    = q.ne[0];
    const std::int32_t h    = q.ne[1];
    const std::int32_t t_q  = q.ne[2];
    const std::int32_t t_kv = k.ne[2];
    const std::int32_t b    = q.ne[3];
    if (d > 128) { throw std::invalid_argument("sdpa_f32: head_dim > 128"); }
    if (t_q == 0 || b == 0) { return; }

    const dim3 grid(static_cast<unsigned>((t_q + 3) / 4), static_cast<unsigned>(b * h), 1U);
    sdpa_f32_kernel<<<grid, 128U, 0, cuda_stream_of(exec)>>>(
        static_cast<const float*>(q.data), static_cast<const float*>(k.data),
        static_cast<const float*>(v.data), static_cast<float*>(out.data), d, h, t_q, t_kv, b,
        scale, causal, kv_offset);
    CUDA_CHECK(cudaGetLastError());
}

void hift_stft_16_f32(const Tensor& signal, Tensor& out_ri, const ExecutionView& exec) {
    common::validate_hift_stft_16_f32(signal, out_ri, exec.device_id());
    const std::int32_t sig_len  = signal.ne[0];
    const std::int32_t n_frames = out_ri.ne[1];
    hift_stft_16_f32_kernel<<<static_cast<unsigned>((n_frames + 127) / 128), 128U, 0,
                              cuda_stream_of(exec)>>>(
        static_cast<const float*>(signal.data), static_cast<float*>(out_ri.data), sig_len,
        n_frames);
    CUDA_CHECK(cudaGetLastError());
}

void hift_istft_16_f32(const Tensor& x_post, Tensor& out_wav, float audio_limit,
                       const ExecutionView& exec) {
    common::validate_hift_istft_16_f32(x_post, out_wav, exec.device_id());
    const std::int32_t n_frames = x_post.ne[1];
    const std::int32_t out_len  = out_wav.ne[0];
    hift_istft_16_f32_kernel<<<static_cast<unsigned>((out_len + 255) / 256), 256U, 0,
                               cuda_stream_of(exec)>>>(
        static_cast<const float*>(x_post.data), static_cast<float*>(out_wav.data), n_frames,
        out_len, audio_limit);
    CUDA_CHECK(cudaGetLastError());
}

void rope_neox_bf16(Tensor& q, Tensor& k, std::int32_t pos_offset, float theta,
                    const ExecutionView& exec) {
    common::validate_rope_neox_bf16(q, k, pos_offset, theta, exec.device_id());
    const float log_theta = std::log(theta);
    const auto launch     = [&](Tensor& x) {
        const std::int64_t total =
            static_cast<std::int64_t>(x.ne[0] / 2) * x.ne[1] * x.ne[2];
        if (total == 0) { return; }
        rope_neox_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256U, 0,
                                cuda_stream_of(exec)>>>(
            static_cast<__nv_bfloat16*>(x.data), x.ne[0], x.ne[1], x.ne[2], pos_offset, log_theta);
    };
    launch(q);
    launch(k);
    CUDA_CHECK(cudaGetLastError());
}

void sdpa_bf16_causal(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache, Tensor& out,
                      float scale, std::int32_t kv_offset, const ExecutionView& exec) {
    common::validate_sdpa_bf16_causal(q, k_cache, v_cache, out, kv_offset, exec.device_id());
    const std::int32_t d    = q.ne[0];
    const std::int32_t h    = q.ne[1];
    const std::int32_t t_q  = q.ne[2];
    const std::int32_t t_kv = k_cache.ne[2];
    if (d > 128) { throw std::invalid_argument("sdpa_bf16_causal: head_dim > 128"); }
    if (t_q == 0) { return; }
    const dim3 grid(static_cast<unsigned>((t_q + 3) / 4), static_cast<unsigned>(h), 1U);
    sdpa_bf16_causal_kernel<<<grid, 128U, 0, cuda_stream_of(exec)>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k_cache.data),
        static_cast<const __nv_bfloat16*>(v_cache.data), static_cast<__nv_bfloat16*>(out.data), d,
        h, t_q, t_kv, scale, kv_offset);
    CUDA_CHECK(cudaGetLastError());
}

void pack_dit_cfg_input_f32(const Tensor& x, const Tensor& mu, const Tensor& spks,
                            const Tensor& cond, Tensor& out, const ExecutionView& exec) {
    common::validate_pack_dit_cfg_input_f32(x, mu, spks, cond, out, exec.device_id());
    const std::int64_t total = out.numel();
    if (total == 0) { return; }
    pack_dit_cfg_input_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256U, 0,
                                    cuda_stream_of(exec)>>>(
        static_cast<const float*>(x.data), static_cast<const float*>(mu.data),
        static_cast<const float*>(spks.data), static_cast<const float*>(cond.data),
        static_cast<float*>(out.data), x.ne[0], x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void cfg_euler_step_f32(const Tensor& dphi_cfg, Tensor& x, float dt, float cfg_rate,
                        const ExecutionView& exec) {
    common::validate_cfg_euler_step_f32(dphi_cfg, x, exec.device_id());
    const std::int64_t ct = x.numel();
    if (ct == 0) { return; }
    cfg_euler_step_f32_kernel<<<static_cast<unsigned>((ct + 255) / 256), 256U, 0,
                                cuda_stream_of(exec)>>>(
        static_cast<const float*>(dphi_cfg.data), static_cast<float*>(x.data), ct, dt, cfg_rate);
    CUDA_CHECK(cudaGetLastError());
}

void axpy_f32(const Tensor& y, Tensor& x, float alpha, const ExecutionView& exec) {
    common::validate_axpy_f32(y, x, exec.device_id());
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    axpy_f32_kernel<<<static_cast<unsigned>((n + 255) / 256), 256U, 0, cuda_stream_of(exec)>>>(
        static_cast<const float*>(y.data), static_cast<float*>(x.data), n, alpha);
    CUDA_CHECK(cudaGetLastError());
}

void scale_f32(Tensor& x, float scale, const ExecutionView& exec) {
    common::validate_scale_f32(x, exec.device_id());
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    scale_f32_kernel<<<static_cast<unsigned>((n + 255) / 256), 256U, 0, cuda_stream_of(exec)>>>(
        static_cast<float*>(x.data), n, scale);
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_f32(const Tensor& qkv, Tensor& q, Tensor& k, Tensor& v, const ExecutionView& exec) {
    common::validate_split_qkv_f32(qkv, q, k, v, exec.device_id());
    const std::int64_t total = q.numel();
    if (total == 0) { return; }
    split_qkv_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256U, 0,
                           cuda_stream_of(exec)>>>(
        static_cast<const float*>(qkv.data), static_cast<float*>(q.data),
        static_cast<float*>(k.data), static_cast<float*>(v.data), q.ne[0], q.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
