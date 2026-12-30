#include "common/base/vocoder_operands.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {
namespace {

void require_device_contig_f32(const char* op, const char* name, const Tensor& t,
                               std::int32_t device_id) {
    if (t.data == nullptr || !t.is_contiguous() || t.dtype != DType::FP32 ||
        t.memory_kind != MemoryKind::Device || t.device_id != device_id) {
        throw std::invalid_argument(std::string(op) + ": " + name +
                                    " must be a contiguous FP32 tensor on exec device");
    }
}

void require_same_shape(const char* op, const Tensor& a, const Tensor& b) {
    for (int d = 0; d < 4; ++d) {
        if (a.ne[d] != b.ne[d]) {
            throw std::invalid_argument(std::string(op) + ": mismatched tensor shape");
        }
    }
}

} // namespace

void validate_gemm_f32(const Tensor& input, const Tensor& weight, const Tensor& bias,
                       const Tensor& out, std::int32_t device_id) {
    require_device_contig_f32("gemm_f32", "input", input, device_id);
    require_device_contig_f32("gemm_f32", "weight", weight, device_id);
    require_device_contig_f32("gemm_f32", "out", out, device_id);
    if (input.ne[2] != 1 || input.ne[3] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1 ||
        out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("gemm_f32: input, weight, out must be 2D");
    }
    if (input.ne[0] != weight.ne[0] || out.ne[0] != weight.ne[1] || out.ne[1] != input.ne[1]) {
        throw std::invalid_argument("gemm_f32: incompatible matrix dimensions");
    }
    if (bias.data != nullptr) {
        require_device_contig_f32("gemm_f32", "bias", bias, device_id);
        if (bias.ne[0] != weight.ne[1] || bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1) {
            throw std::invalid_argument("gemm_f32: bias must be 1D [N]");
        }
    }
}

void validate_conv_transpose1d(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const Tensor& out, const ConvTranspose1dOptions& opts,
                               std::int32_t device_id) {
    require_device_contig_f32("conv_transpose1d", "input", input, device_id);
    require_device_contig_f32("conv_transpose1d", "weight", weight, device_id);
    require_device_contig_f32("conv_transpose1d", "out", out, device_id);
    if (input.ne[2] != 1 || input.ne[3] != 1 || weight.ne[3] != 1 || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("conv_transpose1d: invalid tensor ranks");
    }
    if (opts.stride <= 0 || opts.padding < 0) {
        throw std::invalid_argument("conv_transpose1d: stride must be > 0 and padding >= 0");
    }
    const std::int32_t c_in  = input.ne[0];
    const std::int32_t t_in  = input.ne[1];
    const std::int32_t k     = weight.ne[0];
    const std::int32_t c_out = weight.ne[1];
    if (weight.ne[2] != c_in || out.ne[0] != c_out || k <= 0 || t_in <= 0) {
        throw std::invalid_argument("conv_transpose1d: incompatible dimensions");
    }
    const std::int64_t expected_t =
        static_cast<std::int64_t>(t_in - 1) * opts.stride - 2LL * opts.padding + k;
    if (expected_t <= 0 || out.ne[1] != expected_t) {
        throw std::invalid_argument("conv_transpose1d: out.ne[1] does not match expected T_out");
    }
    if (bias.data != nullptr) {
        require_device_contig_f32("conv_transpose1d", "bias", bias, device_id);
        if (bias.ne[0] != c_out || bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1) {
            throw std::invalid_argument("conv_transpose1d: bias must be 1D [C_out]");
        }
    }
}

void validate_layer_norm_f32(const Tensor& input, const Tensor& weight, const Tensor& bias,
                             const Tensor& out, float epsilon, std::int32_t device_id) {
    require_device_contig_f32("layer_norm_f32", "input", input, device_id);
    require_device_contig_f32("layer_norm_f32", "out", out, device_id);
    require_same_shape("layer_norm_f32", input, out);
    if (input.ne[0] <= 0 || !(epsilon >= 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("layer_norm_f32: invalid dimension or epsilon");
    }
    if (weight.data != nullptr) {
        require_device_contig_f32("layer_norm_f32", "weight", weight, device_id);
        if (weight.ne[0] != input.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 ||
            weight.ne[3] != 1) {
            throw std::invalid_argument("layer_norm_f32: weight shape mismatch");
        }
    }
    if (bias.data != nullptr) {
        require_device_contig_f32("layer_norm_f32", "bias", bias, device_id);
        if (bias.ne[0] != input.ne[0] || bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1) {
            throw std::invalid_argument("layer_norm_f32: bias shape mismatch");
        }
    }
}

void validate_l2_norm(const Tensor& input, const Tensor& out, float epsilon,
                      std::int32_t device_id) {
    if (input.data == nullptr || out.data == nullptr || !input.is_contiguous() ||
        !out.is_contiguous() || input.dtype != out.dtype ||
        (input.dtype != DType::BF16 && input.dtype != DType::FP32) ||
        input.memory_kind != MemoryKind::Device || out.memory_kind != MemoryKind::Device ||
        input.device_id != device_id || out.device_id != device_id) {
        throw std::invalid_argument("l2_norm: input and out must be matching device BF16/FP32");
    }
    require_same_shape("l2_norm", input, out);
    if (input.ne[0] <= 0 || !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("l2_norm: invalid shape or epsilon");
    }
}

void validate_unary_f32(const char* op_name, const Tensor& x, const Tensor& out,
                        std::int32_t device_id) {
    require_device_contig_f32(op_name, "x", x, device_id);
    require_device_contig_f32(op_name, "out", out, device_id);
    require_same_shape(op_name, x, out);
}

void validate_snake_f32(const Tensor& x, const Tensor& alpha, const Tensor& out,
                        std::int32_t device_id) {
    require_device_contig_f32("snake_f32", "x", x, device_id);
    require_device_contig_f32("snake_f32", "alpha", alpha, device_id);
    require_device_contig_f32("snake_f32", "out", out, device_id);
    require_same_shape("snake_f32", x, out);
    if (x.ne[2] != 1 || x.ne[3] != 1 || alpha.ne[0] != x.ne[0] || alpha.ne[1] != 1 ||
        alpha.ne[2] != 1 || alpha.ne[3] != 1) {
        throw std::invalid_argument("snake_f32: x/out must be 2D [C, T] and alpha 1D [C]");
    }
}

void validate_adaln_f32(const char* op_name, const Tensor& a, const Tensor& p1, const Tensor* p2,
                        const Tensor& out, std::int32_t device_id) {
    require_device_contig_f32(op_name, "input", a, device_id);
    require_device_contig_f32(op_name, "param1", p1, device_id);
    require_device_contig_f32(op_name, "out", out, device_id);
    require_same_shape(op_name, a, out);
    if (a.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": input must be [C, T] or [C, T, B]");
    }
    const std::int32_t c = a.ne[0];
    const std::int32_t b = a.ne[2];
    auto check_param = [&](const Tensor& p) {
        require_device_contig_f32(op_name, "param", p, device_id);
        if (p.ne[0] != c || p.ne[1] != b || p.ne[2] != 1 || p.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": param shape mismatch");
        }
    };
    check_param(p1);
    if (p2 != nullptr) { check_param(*p2); }
}

void validate_upsample_nearest_1d_f32(const Tensor& input, std::int32_t scale, const Tensor& out,
                                      std::int32_t device_id) {
    require_device_contig_f32("upsample_nearest_1d_f32", "input", input, device_id);
    require_device_contig_f32("upsample_nearest_1d_f32", "out", out, device_id);
    if (scale <= 0 || input.ne[2] != 1 || input.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1 ||
        out.ne[0] != input.ne[0] ||
        static_cast<std::int64_t>(out.ne[1]) != static_cast<std::int64_t>(input.ne[1]) * scale) {
        throw std::invalid_argument("upsample_nearest_1d_f32: invalid shape or scale");
    }
}

void validate_reflect_pad_left1_f32(const Tensor& input, const Tensor& out,
                                    std::int32_t device_id) {
    require_device_contig_f32("reflect_pad_left1_f32", "input", input, device_id);
    require_device_contig_f32("reflect_pad_left1_f32", "out", out, device_id);
    if (input.ne[2] != 1 || input.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1 ||
        input.ne[1] < 2 || out.ne[0] != input.ne[0] || out.ne[1] != input.ne[1] + 1) {
        throw std::invalid_argument("reflect_pad_left1_f32: invalid shape");
    }
}

void validate_rel_pos_attention_f32(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const Tensor& pos_proj, const Tensor& pos_bias_u,
                                    const Tensor& pos_bias_v, const Tensor& out,
                                    std::int32_t device_id) {
    require_device_contig_f32("rel_pos_attention_f32", "q", q, device_id);
    require_device_contig_f32("rel_pos_attention_f32", "k", k, device_id);
    require_device_contig_f32("rel_pos_attention_f32", "v", v, device_id);
    require_device_contig_f32("rel_pos_attention_f32", "pos_proj", pos_proj, device_id);
    require_device_contig_f32("rel_pos_attention_f32", "pos_bias_u", pos_bias_u, device_id);
    require_device_contig_f32("rel_pos_attention_f32", "pos_bias_v", pos_bias_v, device_id);
    require_device_contig_f32("rel_pos_attention_f32", "out", out, device_id);
    if (q.ne[3] != 1) {
        throw std::invalid_argument("rel_pos_attention_f32: q/k/v/out must be 3D [D, H, T]");
    }
    require_same_shape("rel_pos_attention_f32", q, k);
    require_same_shape("rel_pos_attention_f32", q, v);
    require_same_shape("rel_pos_attention_f32", q, out);
    const std::int32_t d = q.ne[0];
    const std::int32_t h = q.ne[1];
    const std::int32_t t = q.ne[2];
    if (pos_proj.ne[0] != d || pos_proj.ne[1] != h || pos_proj.ne[2] != 2 * t - 1 ||
        pos_proj.ne[3] != 1 || pos_bias_u.ne[0] != d || pos_bias_u.ne[1] != h ||
        pos_bias_u.ne[2] != 1 || pos_bias_u.ne[3] != 1 || pos_bias_v.ne[0] != d ||
        pos_bias_v.ne[1] != h || pos_bias_v.ne[2] != 1 || pos_bias_v.ne[3] != 1) {
        throw std::invalid_argument("rel_pos_attention_f32: positional shape mismatch");
    }
}

void validate_sdpa_f32(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                       std::int32_t kv_offset, std::int32_t device_id) {
    require_device_contig_f32("sdpa_f32", "q", q, device_id);
    require_device_contig_f32("sdpa_f32", "k", k, device_id);
    require_device_contig_f32("sdpa_f32", "v", v, device_id);
    require_device_contig_f32("sdpa_f32", "out", out, device_id);
    if (kv_offset < 0) { throw std::invalid_argument("sdpa_f32: negative kv_offset"); }
    require_same_shape("sdpa_f32", q, out);
    require_same_shape("sdpa_f32", k, v);
    if (q.ne[0] != k.ne[0] || q.ne[1] != k.ne[1] || q.ne[3] != k.ne[3]) {
        throw std::invalid_argument("sdpa_f32: head or batch geometry mismatch");
    }
}

void validate_hift_stft_16_f32(const Tensor& signal, const Tensor& out_ri, std::int32_t device_id) {
    require_device_contig_f32("hift_stft_16_f32", "signal", signal, device_id);
    require_device_contig_f32("hift_stft_16_f32", "out_ri", out_ri, device_id);
    if (signal.ne[0] < 16 || signal.ne[1] != 1 || signal.ne[2] != 1 || signal.ne[3] != 1 ||
        out_ri.ne[0] != 18 || out_ri.ne[1] != signal.ne[0] / 4 + 1 || out_ri.ne[2] != 1 ||
        out_ri.ne[3] != 1) {
        throw std::invalid_argument("hift_stft_16_f32: invalid signal or output shape");
    }
}

void validate_hift_istft_16_f32(const Tensor& x_post, const Tensor& out_wav,
                                std::int32_t device_id) {
    require_device_contig_f32("hift_istft_16_f32", "x_post", x_post, device_id);
    require_device_contig_f32("hift_istft_16_f32", "out_wav", out_wav, device_id);
    if (x_post.ne[0] != 18 || x_post.ne[1] < 2 || x_post.ne[2] != 1 || x_post.ne[3] != 1 ||
        out_wav.ne[0] != (x_post.ne[1] - 1) * 4 || out_wav.ne[1] != 1 || out_wav.ne[2] != 1 ||
        out_wav.ne[3] != 1) {
        throw std::invalid_argument("hift_istft_16_f32: invalid x_post or out_wav shape");
    }
}

namespace {
void require_device_contig_bf16(const char* op, const char* name, const Tensor& t,
                                std::int32_t device_id) {
    if (t.data == nullptr || !t.is_contiguous() || t.dtype != DType::BF16 ||
        t.memory_kind != MemoryKind::Device || t.device_id != device_id) {
        throw std::invalid_argument(std::string(op) + ": " + name +
                                    " must be a contiguous BF16 tensor on exec device");
    }
}
} // namespace

void validate_rope_neox_bf16(const Tensor& q, const Tensor& k, std::int32_t pos_offset,
                             float theta, std::int32_t device_id) {
    require_device_contig_bf16("rope_neox_bf16", "q", q, device_id);
    require_device_contig_bf16("rope_neox_bf16", "k", k, device_id);
    if (q.ne[3] != 1 || k.ne[3] != 1 || q.ne[0] != k.ne[0] || (q.ne[0] & 1) != 0 ||
        q.ne[2] != k.ne[2] || pos_offset < 0 || !(theta > 0.0F) || !std::isfinite(theta)) {
        throw std::invalid_argument("rope_neox_bf16: invalid shapes or parameters");
    }
}

void validate_sdpa_bf16_causal(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                               std::int32_t kv_offset, std::int32_t device_id) {
    require_device_contig_bf16("sdpa_bf16_causal", "q", q, device_id);
    require_device_contig_bf16("sdpa_bf16_causal", "k", k, device_id);
    require_device_contig_bf16("sdpa_bf16_causal", "v", v, device_id);
    require_device_contig_bf16("sdpa_bf16_causal", "out", out, device_id);
    require_same_shape("sdpa_bf16_causal", q, out);
    require_same_shape("sdpa_bf16_causal", k, v);
    if (q.ne[3] != 1 || k.ne[3] != 1 || q.ne[0] != k.ne[0] || q.ne[1] != k.ne[1] || kv_offset < 0) {
        throw std::invalid_argument("sdpa_bf16_causal: invalid geometry");
    }
}

void validate_pack_dit_cfg_input_f32(const Tensor& x, const Tensor& mu, const Tensor& spks,
                                     const Tensor& cond, const Tensor& out,
                                     std::int32_t device_id) {
    require_device_contig_f32("pack_dit_cfg_input_f32", "x", x, device_id);
    require_device_contig_f32("pack_dit_cfg_input_f32", "mu", mu, device_id);
    require_device_contig_f32("pack_dit_cfg_input_f32", "spks", spks, device_id);
    require_device_contig_f32("pack_dit_cfg_input_f32", "cond", cond, device_id);
    require_device_contig_f32("pack_dit_cfg_input_f32", "out", out, device_id);
    require_same_shape("pack_dit_cfg_input_f32", x, mu);
    require_same_shape("pack_dit_cfg_input_f32", x, cond);
    const std::int32_t c = x.ne[0];
    const std::int32_t t = x.ne[1];
    if (x.ne[2] != 1 || x.ne[3] != 1 || spks.ne[0] != c || spks.ne[1] != 1 || spks.ne[2] != 1 ||
        spks.ne[3] != 1 || out.ne[0] != 4 * c || out.ne[1] != t || out.ne[2] != 2 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("pack_dit_cfg_input_f32: invalid shape");
    }
}

void validate_cfg_euler_step_f32(const Tensor& dphi_cfg, const Tensor& x, std::int32_t device_id) {
    require_device_contig_f32("cfg_euler_step_f32", "dphi_cfg", dphi_cfg, device_id);
    require_device_contig_f32("cfg_euler_step_f32", "x", x, device_id);
    if (x.ne[2] != 1 || x.ne[3] != 1 || dphi_cfg.ne[0] != x.ne[0] || dphi_cfg.ne[1] != x.ne[1] ||
        dphi_cfg.ne[2] != 2 || dphi_cfg.ne[3] != 1) {
        throw std::invalid_argument("cfg_euler_step_f32: invalid shape");
    }
}

void validate_axpy_f32(const Tensor& y, const Tensor& x, std::int32_t device_id) {
    require_device_contig_f32("axpy_f32", "y", y, device_id);
    require_device_contig_f32("axpy_f32", "x", x, device_id);
    require_same_shape("axpy_f32", y, x);
}

void validate_scale_f32(const Tensor& x, std::int32_t device_id) {
    require_device_contig_f32("scale_f32", "x", x, device_id);
}

void validate_split_qkv_f32(const Tensor& qkv, const Tensor& q, const Tensor& k, const Tensor& v,
                            std::int32_t device_id) {
    require_device_contig_f32("split_qkv_f32", "qkv", qkv, device_id);
    require_device_contig_f32("split_qkv_f32", "q", q, device_id);
    require_device_contig_f32("split_qkv_f32", "k", k, device_id);
    require_device_contig_f32("split_qkv_f32", "v", v, device_id);
    require_same_shape("split_qkv_f32", q, k);
    require_same_shape("split_qkv_f32", q, v);
    if (qkv.ne[2] != 1 || qkv.ne[3] != 1 || q.ne[2] != 1 || q.ne[3] != 1 ||
        qkv.ne[0] != 3 * q.ne[0] || qkv.ne[1] != q.ne[1]) {
        throw std::invalid_argument("split_qkv_f32: shape mismatch");
    }
}

} // namespace ninfer::ops::common
