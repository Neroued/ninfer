#pragma once

#include "ninfer/core/tensor.h"

#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

struct ConvTranspose1dOptions {
    std::int32_t stride  = 1;
    std::int32_t padding = 0;
};

// FP32 dense matrix multiply with optional column bias:
//   input:  FP32 [K, T]
//   weight: FP32 [K, N] (matches PyTorch row-major Linear weight [N, K])
//   bias:   empty or FP32 [N]
//   out:    FP32 [N, T]
void gemm_f32(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
              const ExecutionView& exec);

// FP32 1D transposed convolution (column-major channel-first layout):
//   input:  FP32 [C_in, T_in]
//   weight: FP32 [K, C_out, C_in] (matches PyTorch row-major ConvTranspose1d [C_in, C_out, K])
//   bias:   empty or FP32 [C_out]
//   out:    FP32 [C_out, T_out], T_out = (T_in - 1) * stride - 2 * padding + K
void conv_transpose1d(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
                      const ConvTranspose1dOptions& opts, const ExecutionView& exec);

// FP32 LayerNorm over ne[0] across all columns (weight and bias may both be empty for affine=False).
void layer_norm_f32(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
                    float epsilon, const ExecutionView& exec);

// Column-wise L2 normalization over ne[0]: out[:, t] = input[:, t] / max(||input[:, t]||_2, eps).
// Supports contiguous BF16 or FP32 tensors (in-place aliasing allowed).
void l2_norm(const Tensor& input, Tensor& out, float epsilon, const ExecutionView& exec);

// FP32 elementwise activations (contiguous, in-place aliasing allowed).
void leaky_relu_f32(const Tensor& x, Tensor& out, float negative_slope, const ExecutionView& exec);
void elu_f32(const Tensor& x, Tensor& out, float alpha, const ExecutionView& exec);
void silu_f32(const Tensor& x, Tensor& out, const ExecutionView& exec);
void mish_f32(const Tensor& x, Tensor& out, const ExecutionView& exec);
void gelu_tanh_f32(const Tensor& x, Tensor& out, const ExecutionView& exec);

// FP32 Snake activation: out[c, t] = x[c, t] + sin^2(alpha[c] * x[c, t]) / (alpha[c] + 1e-9).
// x, out: FP32 [C, T]; alpha: FP32 [C] (in-place aliasing allowed).
void snake_f32(const Tensor& x, const Tensor& alpha, Tensor& out, const ExecutionView& exec);

// FP32 DiT adaLN modulation across [C, T, B] (or [C, T] with B=1):
//   out[c, t, b] = x_norm[c, t, b] * (1 + scale[c, b]) + shift[c, b]
void adaln_modulate_f32(const Tensor& x_norm, const Tensor& shift, const Tensor& scale, Tensor& out,
                        const ExecutionView& exec);

// FP32 DiT gated residual add across [C, T, B] (or [C, T] with B=1):
//   residual[c, t, b] += gate[c, b] * update[c, t, b]
void gated_residual_add_f32(const Tensor& update, const Tensor& gate, Tensor& residual,
                            const ExecutionView& exec);

// FP32 1D nearest-neighbor upsampling: input [C, T] -> out [C, T * scale].
void upsample_nearest_1d_f32(const Tensor& input, std::int32_t scale, Tensor& out,
                             const ExecutionView& exec);

// FP32 left-1 reflection padding (nn.ReflectionPad1d((1, 0))): input [C, T] -> out [C, T + 1].
void reflect_pad_left1_f32(const Tensor& input, Tensor& out, const ExecutionView& exec);

// FP32 ESPnet relative-position multi-head self-attention (exact rel_shift without O(T^2) buffer):
//   q, k, v, out:       FP32 [D, H, T]
//   pos_proj:           FP32 [D, H, 2*T - 1]
//   pos_bias_u, bias_v: FP32 [D, H]
void rel_pos_attention_f32(const Tensor& q, const Tensor& k, const Tensor& v,
                           const Tensor& pos_proj, const Tensor& pos_bias_u,
                           const Tensor& pos_bias_v, Tensor& out, float scale,
                           const ExecutionView& exec);

// FP32 multi-head scaled dot-product attention (supports T_q != T_kv and batched B >= 1):
//   q:   FP32 [D, H, T_q] or [D, H, T_q, B]
//   k,v: FP32 [D, H, T_kv] or [D, H, T_kv, B]
//   out: FP32 [D, H, T_q] or [D, H, T_q, B]
// When causal is true, query position i attends to key positions j <= kv_offset + i.
void sdpa_f32(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out, float scale,
              bool causal, std::int32_t kv_offset, const ExecutionView& exec);

// HiFT 16-point periodic Hann STFT (center=True, reflect pad 8, hop=4):
//   signal: FP32 [T_sig] -> out_ri: FP32 [18, T_sig / 4 + 1] (first 9 real, next 9 imag)
void hift_stft_16_f32(const Tensor& signal, Tensor& out_ri, const ExecutionView& exec);

// HiFT 16-point periodic Hann iSTFT with exp/clip/sin decoding and final clamp:
//   x_post:  FP32 [18, T_frames] (first 9 log-mag -> min(exp, 100), next 9 -> sin phase)
//   out_wav: FP32 [(T_frames - 1) * 4], clamped to [-audio_limit, audio_limit]
void hift_istft_16_f32(const Tensor& x_post, Tensor& out_wav, float audio_limit,
                       const ExecutionView& exec);

// Standard Llama NeoX half-split RoPE in-place on contiguous BF16 [D, H, T]:
//   pos[t] = pos_offset + t, inv_freq[i] = theta^(-2*i / D).
void rope_neox_bf16(Tensor& q, Tensor& k, std::int32_t pos_offset, float theta,
                    const ExecutionView& exec);

// Causal BF16 multi-head attention over contiguous KV cache (FP32 online softmax):
//   q, out: BF16 [D, H, T_q]; k_cache, v_cache: BF16 [D, H, T_kv]
//   Query i attends to keys j <= kv_offset + i.
void sdpa_bf16_causal(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache, Tensor& out,
                      float scale, std::int32_t kv_offset, const ExecutionView& exec);

// DiT CFG batch-2 input packer:
//   x, mu, cond: FP32 [C, T]; spks: FP32 [C]; out: FP32 [4*C, T, 2]
//   batch 0 = [x, mu, spks, cond]; batch 1 = [x, 0, 0, 0].
void pack_dit_cfg_input_f32(const Tensor& x, const Tensor& mu, const Tensor& spks,
                            const Tensor& cond, Tensor& out, const ExecutionView& exec);

// DiT CFG Euler update:
//   dphi_cfg: FP32 [C, T, 2]; x: FP32 [C, T] (updated in-place)
//   x += dt * ((1 + cfg_rate) * dphi_cfg[:,:,0] - cfg_rate * dphi_cfg[:,:,1]).
void cfg_euler_step_f32(const Tensor& dphi_cfg, Tensor& x, float dt, float cfg_rate,
                        const ExecutionView& exec);

// FP32 elementwise axpy: x[i] += alpha * y[i] (contiguous matching shapes).
void axpy_f32(const Tensor& y, Tensor& x, float alpha, const ExecutionView& exec);

// FP32 elementwise scale in-place: x[i] *= scale.
void scale_f32(Tensor& x, float scale, const ExecutionView& exec);

// FP32 fused QKV deinterleave: qkv [3*C, T] -> q, k, v each [C, T].
void split_qkv_f32(const Tensor& qkv, Tensor& q, Tensor& k, Tensor& v, const ExecutionView& exec);

} // namespace ninfer::ops
