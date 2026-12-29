#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/vocoder.h"

#include <cstdint>

namespace ninfer::ops::common {

void validate_gemm_f32(const Tensor& input, const Tensor& weight, const Tensor& bias,
                       const Tensor& out, std::int32_t device_id);
void validate_conv_transpose1d(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const Tensor& out, const ConvTranspose1dOptions& opts,
                               std::int32_t device_id);
void validate_layer_norm_f32(const Tensor& input, const Tensor& weight, const Tensor& bias,
                             const Tensor& out, float epsilon, std::int32_t device_id);
void validate_l2_norm(const Tensor& input, const Tensor& out, float epsilon,
                      std::int32_t device_id);
void validate_unary_f32(const char* op_name, const Tensor& x, const Tensor& out,
                        std::int32_t device_id);
void validate_snake_f32(const Tensor& x, const Tensor& alpha, const Tensor& out,
                        std::int32_t device_id);
void validate_adaln_f32(const char* op_name, const Tensor& a, const Tensor& p1, const Tensor* p2,
                        const Tensor& out, std::int32_t device_id);
void validate_upsample_nearest_1d_f32(const Tensor& input, std::int32_t scale, const Tensor& out,
                                      std::int32_t device_id);
void validate_reflect_pad_left1_f32(const Tensor& input, const Tensor& out,
                                    std::int32_t device_id);
void validate_rel_pos_attention_f32(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const Tensor& pos_proj, const Tensor& pos_bias_u,
                                    const Tensor& pos_bias_v, const Tensor& out,
                                    std::int32_t device_id);
void validate_sdpa_f32(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                       std::int32_t kv_offset, std::int32_t device_id);
void validate_hift_stft_16_f32(const Tensor& signal, const Tensor& out_ri, std::int32_t device_id);
void validate_hift_istft_16_f32(const Tensor& x_post, const Tensor& out_wav,
                                std::int32_t device_id);
void validate_rope_neox_bf16(const Tensor& q, const Tensor& k, std::int32_t pos_offset,
                             float theta, std::int32_t device_id);
void validate_sdpa_bf16_causal(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                               std::int32_t kv_offset, std::int32_t device_id);
void validate_pack_dit_cfg_input_f32(const Tensor& x, const Tensor& mu, const Tensor& spks,
                                     const Tensor& cond, const Tensor& out, std::int32_t device_id);
void validate_cfg_euler_step_f32(const Tensor& dphi_cfg, const Tensor& x, std::int32_t device_id);
void validate_axpy_f32(const Tensor& y, const Tensor& x, std::int32_t device_id);
void validate_scale_f32(const Tensor& x, std::int32_t device_id);
void validate_split_qkv_f32(const Tensor& qkv, const Tensor& q, const Tensor& k, const Tensor& v,
                            std::int32_t device_id);

} // namespace ninfer::ops::common
