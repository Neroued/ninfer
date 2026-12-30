#include "common/qwen/tts/synthesizer.h"

#include "ninfer/artifact/binder.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/conv1d.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/vocoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::qwen::tts {
namespace {

constexpr double kPi    = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1U) & ~(a - 1U);
}

float bf16_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float f               = 0.0F;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

Weight make_dense_bf16_weight(const Tensor& t) {
    Weight w{};
    w.memory_kind     = t.memory_kind;
    w.device_id       = t.device_id;
    w.payload         = t.data;
    w.payload_bytes   = t.bytes();
    w.qtype           = QType::BF16;
    w.qdata           = t.data;
    w.k               = t.ne[0];
    w.n               = t.ne[1];
    w.ndim            = 2;
    w.shape[0]        = t.ne[0];
    w.shape[1]        = t.ne[1];
    w.padded_shape[0] = t.ne[0];
    w.padded_shape[1] = t.ne[1];
    w.layout          = QuantLayout::Contiguous;
    return w;
}

void upload_bytes(MemorySpan dst, const void* src, std::size_t bytes, const ExecutionView& exec) {
    if (bytes == 0U) { return; }
    copy_bytes(dst.subspan(0, bytes),
               ConstMemorySpan{reinterpret_cast<const std::byte*>(src), bytes, MemoryKind::Cpu, -1},
               exec);
}

void download_bytes(void* dst, ConstMemorySpan src, std::size_t bytes, const ExecutionView& exec) {
    if (bytes == 0U) { return; }
    copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(dst), bytes, MemoryKind::Cpu, -1},
               src.subspan(0, bytes), exec);
}

void zero_device_tensor(Tensor& t, const ExecutionView& exec) {
    std::vector<std::byte> zeros(t.bytes(), std::byte{0});
    upload_bytes(t.memory_span(), zeros.data(), zeros.size(), exec);
}

// Compute ESPnet RelPositionalEncoding [d_model, 2*T - 1] (column-major).
std::vector<float> compute_espnet_rel_pos_emb(std::int32_t d_model, std::int32_t t_len) {
    const std::int32_t total_pos = 2 * t_len - 1;
    std::vector<float> pe(static_cast<std::size_t>(d_model) * total_pos, 0.0F);
    const std::int32_t half = d_model / 2;
    std::vector<double> div_term(static_cast<std::size_t>(half));
    const double coeff = -std::log(10000.0) / static_cast<double>(d_model);
    for (std::int32_t i = 0; i < half; ++i) {
        div_term[static_cast<std::size_t>(i)] = std::exp(static_cast<double>(2 * i) * coeff);
    }
    for (std::int32_t idx = 0; idx < total_pos; ++idx) {
        // idx = 0 -> +(t_len - 1), idx = t_len - 1 -> 0, idx = 2*t_len - 2 -> -(t_len - 1)
        const double pos = static_cast<double>((t_len - 1) - idx);
        float* col       = pe.data() + static_cast<std::size_t>(idx) * d_model;
        for (std::int32_t i = 0; i < half; ++i) {
            const double ang = pos * div_term[static_cast<std::size_t>(i)];
            col[2 * i]       = static_cast<float>(std::sin(ang));
            col[2 * i + 1]   = static_cast<float>(std::cos(ang));
        }
    }
    return pe;
}

// Compute DiT sinusoidal timestep embedding [256] for scalar timestep t (with scale=1000).
std::vector<float> compute_dit_timestep_emb(float t_val, std::int32_t dim = 256) {
    const std::int32_t half = dim / 2;
    std::vector<float> emb(static_cast<std::size_t>(dim), 0.0F);
    const double scaled = static_cast<double>(t_val) * 1000.0;
    const double lmp    = -std::log(10000.0);
    for (std::int32_t i = 0; i < half; ++i) {
        const double freq = std::exp(lmp * static_cast<double>(i) / static_cast<double>(half));
        const double arg  = scaled * freq;
        emb[static_cast<std::size_t>(i)]        = static_cast<float>(std::cos(arg));
        emb[static_cast<std::size_t>(half + i)] = static_cast<float>(std::sin(arg));
    }
    return emb;
}

// Exact PyTorch F.interpolate(mode="linear", align_corners=False) 1D helper on [T_in, C] -> [T_out, C].
void linear_interp_1d(const double* src, std::int32_t t_in, std::int32_t channels, double* dst,
                      std::int32_t t_out) {
    const double scale = static_cast<double>(t_in) / static_cast<double>(t_out);
    for (std::int32_t o = 0; o < t_out; ++o) {
        double real_idx = (static_cast<double>(o) + 0.5) * scale - 0.5;
        if (real_idx < 0.0) { real_idx = 0.0; }
        const auto i0   = static_cast<std::int32_t>(std::floor(real_idx));
        const double w1 = real_idx - static_cast<double>(i0);
        const auto idx0 = std::clamp(i0, 0, t_in - 1);
        const auto idx1 = std::clamp(i0 + 1, 0, t_in - 1);
        const double w0 = 1.0 - w1;
        for (std::int32_t c = 0; c < channels; ++c) {
            dst[static_cast<std::size_t>(o) * channels + c] =
                w0 * src[static_cast<std::size_t>(idx0) * channels + c] +
                w1 * src[static_cast<std::size_t>(idx1) * channels + c];
        }
    }
}

// Exact SourceModuleHnNSF2 (SineGen2 + Linear(9->1) + Tanh) for HiFT 24 kHz vocoder.
std::vector<float> compute_hift_source_hnnsf2(std::span<const float> f0,
                                              const std::array<float, 9>& linear_w,
                                              float linear_b, std::uint64_t seed) {
    constexpr std::int32_t kUpScale    = 480;
    constexpr std::int32_t kDim        = 9; // fundamental + 8 harmonics
    constexpr double kSampleRate       = 24000.0;
    constexpr double kSineAmp          = 0.1;
    constexpr double kNoiseStd         = 0.003;
    constexpr double kVoicedThreshold  = 10.0;

    const std::int32_t t_mel = static_cast<std::int32_t>(f0.size());
    const std::int32_t l_sig = t_mel * kUpScale;
    if (l_sig <= 0) { return {}; }

    std::mt19937_64 rng(seed != 0ULL ? seed : 0x5EED2400ULL);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);

    // 1. rad_values[t, h] = fmod(f0_up[t] * (h+1) / 24000, 1.0), plus initial random phase on t=0.
    std::vector<double> rad_up(static_cast<std::size_t>(l_sig) * kDim);
    for (std::int32_t m = 0; m < t_mel; ++m) {
        const double f0m = static_cast<double>(f0[static_cast<std::size_t>(m)]);
        double row[kDim];
        for (std::int32_t h = 0; h < kDim; ++h) {
            row[h] = std::fmod(f0m * static_cast<double>(h + 1) / kSampleRate, 1.0);
        }
        for (std::int32_t r = 0; r < kUpScale; ++r) {
            const std::size_t base = static_cast<std::size_t>(m * kUpScale + r) * kDim;
            std::memcpy(rad_up.data() + base, row, sizeof(row));
        }
    }
    for (std::int32_t h = 1; h < kDim; ++h) { rad_up[static_cast<std::size_t>(h)] += uni01(rng); }

    // 2. Downsample 1/480 -> cumsum * 2*pi * 480 -> upsample 480 -> sin
    std::vector<double> rad_down(static_cast<std::size_t>(t_mel) * kDim);
    linear_interp_1d(rad_up.data(), l_sig, kDim, rad_down.data(), t_mel);
    for (std::int32_t h = 0; h < kDim; ++h) {
        double acc = 0.0;
        for (std::int32_t m = 0; m < t_mel; ++m) {
            acc += rad_down[static_cast<std::size_t>(m) * kDim + h];
            rad_down[static_cast<std::size_t>(m) * kDim + h] =
                acc * kTwoPi * static_cast<double>(kUpScale);
        }
    }
    std::vector<double> phase_up(static_cast<std::size_t>(l_sig) * kDim);
    linear_interp_1d(rad_down.data(), t_mel, kDim, phase_up.data(), l_sig);

    // 3. Sine waves * uv + noise -> Linear(9->1) -> tanh
    std::vector<float> out(static_cast<std::size_t>(l_sig));
    for (std::int32_t t = 0; t < l_sig; ++t) {
        const double uv        = (static_cast<double>(f0[static_cast<std::size_t>(t / kUpScale)]) >
                           kVoicedThreshold)
                                     ? 1.0
                                     : 0.0;
        const double noise_amp = uv * kNoiseStd + (1.0 - uv) * (kSineAmp / 3.0);
        double acc             = static_cast<double>(linear_b);
        for (std::int32_t h = 0; h < kDim; ++h) {
            const double ph   = phase_up[static_cast<std::size_t>(t) * kDim + h];
            const double sine = std::sin(ph) * kSineAmp * uv + noise_amp * norm01(rng);
            acc += static_cast<double>(linear_w[static_cast<std::size_t>(h)]) * sine;
        }
        out[static_cast<std::size_t>(t)] = static_cast<float>(std::tanh(acc));
    }
    return out;
}

// TTS speech token sampling matching MiniCPM-o TTSSamplingParams (rep_penalty, temp, top_k, top_p, min_p).
std::int32_t sample_tts_token(std::vector<float>& logits, std::span<const std::int32_t> history,
                              const model::SpeechSynthesisRequest& req, std::mt19937_64& rng,
                              bool apply_filters) {
    const std::size_t vocab = logits.size();
    if (vocab == 0U) { return 0; }

    // Greedy path when temperature <= 0
    if (req.temperature <= 0.0F) {
        return static_cast<std::int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }

    const float inv_t = 1.0F / req.temperature;
    for (float& v : logits) { v *= inv_t; }

    if (apply_filters) {
        if (req.repetition_penalty > 1.0F && !history.empty()) {
            const float rp = req.repetition_penalty;
            for (const std::int32_t prev : history) {
                if (prev >= 0 && static_cast<std::size_t>(prev) < vocab) {
                    float& score = logits[static_cast<std::size_t>(prev)];
                    score        = (score < 0.0F) ? (score * rp) : (score / rp);
                }
            }
        }

        // Top-k + Top-p + Min-p sorting
        std::vector<std::int32_t> order(vocab);
        std::iota(order.begin(), order.end(), 0);
        const std::size_t k_lim =
            (req.top_k > 0 && static_cast<std::size_t>(req.top_k) < vocab)
                ? static_cast<std::size_t>(req.top_k)
                : vocab;
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_lim),
                          order.end(), [&](std::int32_t a, std::int32_t b) {
                              return logits[static_cast<std::size_t>(a)] >
                                     logits[static_cast<std::size_t>(b)];
                          });

        const float max_l = logits[static_cast<std::size_t>(order[0])];
        std::vector<float> probs(k_lim);
        double sum = 0.0;
        for (std::size_t i = 0; i < k_lim; ++i) {
            const double p =
                std::exp(static_cast<double>(logits[static_cast<std::size_t>(order[i])] - max_l));
            probs[i] = static_cast<float>(p);
            sum += p;
        }
        const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
        for (float& p : probs) { p = static_cast<float>(p * inv_sum); }

        const float min_thresh = (req.min_p > 0.0F) ? (probs[0] * req.min_p) : 0.0F;
        std::size_t keep       = 1U;
        double cum             = probs[0];
        for (std::size_t i = 1U; i < k_lim; ++i) {
            if (req.top_p < 1.0F && cum >= static_cast<double>(req.top_p)) { break; }
            if (probs[i] < min_thresh) { break; }
            cum += probs[i];
            ++keep;
        }

        std::uniform_real_distribution<double> u01(0.0, cum);
        const double r = u01(rng);
        double acc     = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc || i + 1U == keep) { return order[i]; }
        }
        return order[0];
    }

    // Unfiltered temperature softmax (step 0 / audio_bos matches modeling_minicpmo.py!)
    const float max_l = *std::max_element(logits.begin(), logits.end());
    std::vector<double> probs(vocab);
    double sum = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        probs[i] = std::exp(static_cast<double>(logits[i] - max_l));
        sum += probs[i];
    }
    std::uniform_real_distribution<double> u01(0.0, sum);
    const double r = u01(rng);
    double acc     = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        acc += probs[i];
        if (r <= acc || i + 1U == vocab) { return static_cast<std::int32_t>(i); }
    }
    return 0;
}

// Weight bundles
struct TtsLlamaLayer {
    Tensor input_norm;
    Tensor post_attn_norm;
    Weight qkv;
    Weight output;
    Weight gate_up;
    Weight down;
};

struct ConformerLayerWeights {
    Tensor norm_mha_w, norm_mha_b;
    Tensor norm_ff_w, norm_ff_b;
    Tensor qkv_w, qkv_b;
    Tensor pos_w;
    Tensor pos_bias_u, pos_bias_v;
    Tensor out_w, out_b;
    Tensor ff_w1_w, ff_w1_b;
    Tensor ff_w2_w, ff_w2_b;
};

struct DitBlockWeights {
    Tensor adaln_w, adaln_b;
    Tensor qkv_w, qkv_b;
    Tensor q_norm_w, q_norm_b;
    Tensor k_norm_w, k_norm_b;
    Tensor proj_w, proj_b;
    Tensor conv1_w, conv1_b;
    Tensor conv_norm_w, conv_norm_b;
    Tensor conv2_w, conv2_b;
    Tensor mlp_fc1_w, mlp_fc1_b;
    Tensor mlp_fc2_w, mlp_fc2_b;
};

struct HiftResBlockWeights {
    struct Stage {
        Tensor conv1_w, conv1_b;
        Tensor conv2_w, conv2_b;
        Tensor act1_alpha, act2_alpha;
    };
    std::array<Stage, 3> stages;
};

} // namespace

struct MiniCpmSpeechSynthesizer::Impl {
    MiniCpmTtsConfig cfg;
    DeviceContext dev;
    DeviceBuffer weight_slab;

    // Host-resident embedding lookup tables (saves ~400 MiB of GPU VRAM with <20 us lookup!)
    std::vector<std::uint16_t> emb_text_bf16; // [num_text_tokens, 768]
    std::vector<std::uint16_t> emb_code_bf16; // [num_audio_tokens, 768]
    std::vector<float> flow_input_emb_f32;    // [6561, 512]
    std::array<float, 9> hift_source_w{};
    float hift_source_b = 0.0F;

    // TTS 20-layer Llama GPU weights (BF16)
    Weight proj_linear1;
    Tensor proj_linear1_bias;
    Weight proj_linear2;
    Tensor proj_linear2_bias;
    std::vector<TtsLlamaLayer> tts_layers;
    Tensor tts_final_norm;
    Weight tts_head_code;

    // Flow GPU weights (FP32)
    Tensor spk_affine_w, spk_affine_b;
    Tensor embed_lin_w, embed_lin_b, embed_norm_w, embed_norm_b;
    Tensor lookahead_c1_w, lookahead_c1_b, lookahead_c2_w, lookahead_c2_b;
    std::vector<ConformerLayerWeights> flow_encoders;
    Tensor up_conv_w, up_conv_b;
    Tensor up_embed_lin_w, up_embed_lin_b, up_embed_norm_w, up_embed_norm_b;
    std::vector<ConformerLayerWeights> flow_up_encoders;
    Tensor after_norm_w, after_norm_b;
    Tensor encoder_proj_w, encoder_proj_b;

    Tensor dit_t_mlp0_w, dit_t_mlp0_b, dit_t_mlp2_w, dit_t_mlp2_b;
    Tensor dit_in_proj_w, dit_in_proj_b;
    std::vector<DitBlockWeights> dit_blocks;
    Tensor dit_final_adaln_w, dit_final_adaln_b;
    Tensor dit_final_lin_w, dit_final_lin_b;

    // HiFT GPU weights (FP32)
    std::array<Tensor, 5> f0_conv_w, f0_conv_b;
    Tensor f0_cls_w, f0_cls_b;
    Tensor conv_pre_w, conv_pre_b;
    std::array<Tensor, 3> ups_w, ups_b;
    std::array<Tensor, 3> src_downs_w, src_downs_b;
    std::array<HiftResBlockWeights, 3> src_resblocks;
    std::array<HiftResBlockWeights, 9> resblocks;
    Tensor conv_post_w, conv_post_b;

    std::unordered_map<std::string, EmbeddedVoicePreset> voices;

    Impl(const artifact::Reader& reader, MiniCpmTtsConfig config, std::int32_t device_id)
        : cfg(std::move(config)), dev(device_id) {
        artifact::Binder binder(reader);
        const auto& bindings = reader.directory().bindings;
        const auto exec      = dev.view(StreamDomain::Compute);

        auto load_host = [&](const std::string& name) -> artifact::HostValues {
            auto it = bindings.find(name);
            if (it == bindings.end()) {
                throw std::runtime_error("MiniCpmSpeechSynthesizer: missing artifact tensor: " +
                                         name);
            }
            return binder.values(it->second);
        };

        // 1. Host-resident tables
        {
            auto hv = load_host("tts/emb_text");
            emb_text_bf16.resize(hv.data.size() / sizeof(std::uint16_t));
            std::memcpy(emb_text_bf16.data(), hv.data.data(), hv.data.size());
        }
        {
            auto hv = load_host("tts/emb_code");
            emb_code_bf16.resize(hv.data.size() / sizeof(std::uint16_t));
            std::memcpy(emb_code_bf16.data(), hv.data.data(), hv.data.size());
        }
        {
            auto hv = load_host("tts/flow/input_embedding");
            flow_input_emb_f32.resize(hv.data.size() / sizeof(float));
            std::memcpy(flow_input_emb_f32.data(), hv.data.data(), hv.data.size());
        }
        {
            auto hw = load_host("tts/hift/source_linear_weight");
            auto hb = load_host("tts/hift/source_linear_bias");
            std::memcpy(hift_source_w.data(), hw.data.data(), sizeof(hift_source_w));
            std::memcpy(&hift_source_b, hb.data.data(), sizeof(float));
        }

        // 2. Plan single contiguous GPU weight slab for all remaining TTS/Flow/HiFT/voice tensors
        struct PendingUpload {
            std::string name;
            DType dtype;
            std::array<std::int32_t, 4> shape;
            int ndim;
            Tensor* target;
            std::size_t offset = 0;
            std::size_t bytes  = 0;
        };
        std::vector<PendingUpload> uploads;
        std::size_t total_slab = 0;

        auto plan_tensor = [&](const std::string& name, DType dtype,
                               std::initializer_list<std::int32_t> dims, Tensor& dst) {
            auto it = bindings.find(name);
            if (it == bindings.end()) {
                throw std::runtime_error("MiniCpmSpeechSynthesizer: missing artifact tensor: " +
                                         name);
            }
            const std::size_t elem_sz = (dtype == DType::BF16) ? 2U : 4U;
            std::array<std::int32_t, 4> sh{1, 1, 1, 1};
            std::size_t n = 1;
            int k         = 0;
            for (const std::int32_t d : dims) {
                sh[static_cast<std::size_t>(k++)] = d;
                n *= static_cast<std::size_t>(d);
            }
            const std::size_t b = n * elem_sz;
            total_slab          = align_up(total_slab, 256U);
            uploads.push_back(PendingUpload{name, dtype, sh, k, &dst, total_slab, b});
            total_slab += b;
        };

        const auto H  = static_cast<std::int32_t>(cfg.hidden_size);
        const auto I  = static_cast<std::int32_t>(cfg.intermediate_size);
        const auto LD = static_cast<std::int32_t>(cfg.llm_dim);
        const auto PA = static_cast<std::int32_t>(cfg.padded_audio_tokens);

        Tensor t_proj1_w, t_proj2_w, t_head_w;
        plan_tensor("tts/projector/linear1", DType::BF16, {LD, H}, t_proj1_w);
        plan_tensor("tts/projector/linear1_bias", DType::BF16, {H}, proj_linear1_bias);
        plan_tensor("tts/projector/linear2", DType::BF16, {H, H}, t_proj2_w);
        plan_tensor("tts/projector/linear2_bias", DType::BF16, {H}, proj_linear2_bias);

        tts_layers.resize(cfg.num_hidden_layers);
        struct TtsLayerTensors {
            Tensor qkv, out, gu, down;
        };
        std::vector<TtsLayerTensors> tts_lt(cfg.num_hidden_layers);
        for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const std::string p = "tts/layers/" + std::to_string(i) + "/";
            plan_tensor(p + "input_norm", DType::BF16, {H}, tts_layers[i].input_norm);
            plan_tensor(p + "post_attn_norm", DType::BF16, {H}, tts_layers[i].post_attn_norm);
            plan_tensor(p + "attention/qkv", DType::BF16, {H, 3 * H}, tts_lt[i].qkv);
            plan_tensor(p + "attention/output", DType::BF16, {H, H}, tts_lt[i].out);
            plan_tensor(p + "mlp/gate_up", DType::BF16, {H, 2 * I}, tts_lt[i].gu);
            plan_tensor(p + "mlp/down", DType::BF16, {I, H}, tts_lt[i].down);
        }
        plan_tensor("tts/final_norm", DType::BF16, {H}, tts_final_norm);
        plan_tensor("tts/head_code", DType::BF16, {H, PA}, t_head_w);

        // Flow weights (FP32)
        plan_tensor("tts/flow/spk_affine_weight", DType::FP32, {192, 80}, spk_affine_w);
        plan_tensor("tts/flow/spk_affine_bias", DType::FP32, {80}, spk_affine_b);
        plan_tensor("tts/flow/embed_linear_weight", DType::FP32, {512, 512}, embed_lin_w);
        plan_tensor("tts/flow/embed_linear_bias", DType::FP32, {512}, embed_lin_b);
        plan_tensor("tts/flow/embed_norm_weight", DType::FP32, {512}, embed_norm_w);
        plan_tensor("tts/flow/embed_norm_bias", DType::FP32, {512}, embed_norm_b);
        plan_tensor("tts/flow/lookahead_conv1_weight", DType::FP32, {4, 512, 512}, lookahead_c1_w);
        plan_tensor("tts/flow/lookahead_conv1_bias", DType::FP32, {512}, lookahead_c1_b);
        plan_tensor("tts/flow/lookahead_conv2_weight", DType::FP32, {3, 512, 512}, lookahead_c2_w);
        plan_tensor("tts/flow/lookahead_conv2_bias", DType::FP32, {512}, lookahead_c2_b);

        auto plan_conformer = [&](const std::string& group, std::uint32_t n,
                                  std::vector<ConformerLayerWeights>& vec) {
            vec.resize(n);
            for (std::uint32_t i = 0; i < n; ++i) {
                const std::string p = "tts/flow/" + group + "/" + std::to_string(i) + "/";
                auto& l             = vec[i];
                plan_tensor(p + "norm_mha_weight", DType::FP32, {512}, l.norm_mha_w);
                plan_tensor(p + "norm_mha_bias", DType::FP32, {512}, l.norm_mha_b);
                plan_tensor(p + "norm_ff_weight", DType::FP32, {512}, l.norm_ff_w);
                plan_tensor(p + "norm_ff_bias", DType::FP32, {512}, l.norm_ff_b);
                plan_tensor(p + "qkv_weight", DType::FP32, {512, 1536}, l.qkv_w);
                plan_tensor(p + "qkv_bias", DType::FP32, {1536}, l.qkv_b);
                plan_tensor(p + "pos_weight", DType::FP32, {512, 512}, l.pos_w);
                plan_tensor(p + "pos_bias_u", DType::FP32, {64, 8}, l.pos_bias_u);
                plan_tensor(p + "pos_bias_v", DType::FP32, {64, 8}, l.pos_bias_v);
                plan_tensor(p + "out_weight", DType::FP32, {512, 512}, l.out_w);
                plan_tensor(p + "out_bias", DType::FP32, {512}, l.out_b);
                plan_tensor(p + "ff_w1_weight", DType::FP32, {512, 2048}, l.ff_w1_w);
                plan_tensor(p + "ff_w1_bias", DType::FP32, {2048}, l.ff_w1_b);
                plan_tensor(p + "ff_w2_weight", DType::FP32, {2048, 512}, l.ff_w2_w);
                plan_tensor(p + "ff_w2_bias", DType::FP32, {512}, l.ff_w2_b);
            }
        };
        plan_conformer("encoders", cfg.flow_encoder_layers, flow_encoders);
        plan_tensor("tts/flow/up_conv_weight", DType::FP32, {5, 512, 512}, up_conv_w);
        plan_tensor("tts/flow/up_conv_bias", DType::FP32, {512}, up_conv_b);
        plan_tensor("tts/flow/up_embed_linear_weight", DType::FP32, {512, 512}, up_embed_lin_w);
        plan_tensor("tts/flow/up_embed_linear_bias", DType::FP32, {512}, up_embed_lin_b);
        plan_tensor("tts/flow/up_embed_norm_weight", DType::FP32, {512}, up_embed_norm_w);
        plan_tensor("tts/flow/up_embed_norm_bias", DType::FP32, {512}, up_embed_norm_b);
        plan_conformer("up_encoders", cfg.flow_up_encoder_layers, flow_up_encoders);
        plan_tensor("tts/flow/after_norm_weight", DType::FP32, {512}, after_norm_w);
        plan_tensor("tts/flow/after_norm_bias", DType::FP32, {512}, after_norm_b);
        plan_tensor("tts/flow/encoder_proj_weight", DType::FP32, {512, 80}, encoder_proj_w);
        plan_tensor("tts/flow/encoder_proj_bias", DType::FP32, {80}, encoder_proj_b);

        // DiT weights (FP32)
        plan_tensor("tts/flow/dit/t_mlp0_weight", DType::FP32, {256, 512}, dit_t_mlp0_w);
        plan_tensor("tts/flow/dit/t_mlp0_bias", DType::FP32, {512}, dit_t_mlp0_b);
        plan_tensor("tts/flow/dit/t_mlp2_weight", DType::FP32, {512, 512}, dit_t_mlp2_w);
        plan_tensor("tts/flow/dit/t_mlp2_bias", DType::FP32, {512}, dit_t_mlp2_b);
        plan_tensor("tts/flow/dit/in_proj_weight", DType::FP32, {320, 512}, dit_in_proj_w);
        plan_tensor("tts/flow/dit/in_proj_bias", DType::FP32, {512}, dit_in_proj_b);
        dit_blocks.resize(cfg.flow_dit_depth);
        for (std::uint32_t i = 0; i < cfg.flow_dit_depth; ++i) {
            const std::string p = "tts/flow/dit/blocks/" + std::to_string(i) + "/";
            auto& b             = dit_blocks[i];
            plan_tensor(p + "adaln_weight", DType::FP32, {512, 4608}, b.adaln_w);
            plan_tensor(p + "adaln_bias", DType::FP32, {4608}, b.adaln_b);
            plan_tensor(p + "qkv_weight", DType::FP32, {512, 1536}, b.qkv_w);
            plan_tensor(p + "qkv_bias", DType::FP32, {1536}, b.qkv_b);
            plan_tensor(p + "q_norm_weight", DType::FP32, {64}, b.q_norm_w);
            plan_tensor(p + "q_norm_bias", DType::FP32, {64}, b.q_norm_b);
            plan_tensor(p + "k_norm_weight", DType::FP32, {64}, b.k_norm_w);
            plan_tensor(p + "k_norm_bias", DType::FP32, {64}, b.k_norm_b);
            plan_tensor(p + "proj_weight", DType::FP32, {512, 512}, b.proj_w);
            plan_tensor(p + "proj_bias", DType::FP32, {512}, b.proj_b);
            plan_tensor(p + "conv1_weight", DType::FP32, {3, 512, 512}, b.conv1_w);
            plan_tensor(p + "conv1_bias", DType::FP32, {512}, b.conv1_b);
            plan_tensor(p + "conv_norm_weight", DType::FP32, {512}, b.conv_norm_w);
            plan_tensor(p + "conv_norm_bias", DType::FP32, {512}, b.conv_norm_b);
            plan_tensor(p + "conv2_weight", DType::FP32, {3, 512, 512}, b.conv2_w);
            plan_tensor(p + "conv2_bias", DType::FP32, {512}, b.conv2_b);
            plan_tensor(p + "mlp_fc1_weight", DType::FP32, {512, 2048}, b.mlp_fc1_w);
            plan_tensor(p + "mlp_fc1_bias", DType::FP32, {2048}, b.mlp_fc1_b);
            plan_tensor(p + "mlp_fc2_weight", DType::FP32, {2048, 512}, b.mlp_fc2_w);
            plan_tensor(p + "mlp_fc2_bias", DType::FP32, {512}, b.mlp_fc2_b);
        }
        plan_tensor("tts/flow/dit/final_adaln_weight", DType::FP32, {512, 1024}, dit_final_adaln_w);
        plan_tensor("tts/flow/dit/final_adaln_bias", DType::FP32, {1024}, dit_final_adaln_b);
        plan_tensor("tts/flow/dit/final_linear_weight", DType::FP32, {512, 80}, dit_final_lin_w);
        plan_tensor("tts/flow/dit/final_linear_bias", DType::FP32, {80}, dit_final_lin_b);

        // HiFT weights (FP32)
        for (int i = 0; i < 5; ++i) {
            const std::int32_t cin = (i == 0) ? 80 : 512;
            plan_tensor("tts/hift/f0/conv" + std::to_string(i) + "_weight", DType::FP32,
                        {3, cin, 512}, f0_conv_w[static_cast<std::size_t>(i)]);
            plan_tensor("tts/hift/f0/conv" + std::to_string(i) + "_bias", DType::FP32, {512},
                        f0_conv_b[static_cast<std::size_t>(i)]);
        }
        plan_tensor("tts/hift/f0/classifier_weight", DType::FP32, {512, 1}, f0_cls_w);
        plan_tensor("tts/hift/f0/classifier_bias", DType::FP32, {1}, f0_cls_b);
        plan_tensor("tts/hift/conv_pre_weight", DType::FP32, {7, 80, 512}, conv_pre_w);
        plan_tensor("tts/hift/conv_pre_bias", DType::FP32, {512}, conv_pre_b);

        constexpr std::array<std::int32_t, 3> kUpIn{512, 256, 128};
        constexpr std::array<std::int32_t, 3> kUpOut{256, 128, 64};
        constexpr std::array<std::int32_t, 3> kUpK{16, 11, 7};
        constexpr std::array<std::int32_t, 3> kSrcK{30, 6, 1};
        constexpr std::array<std::int32_t, 3> kSrcRbK{7, 7, 11};
        constexpr std::array<std::int32_t, 3> kRbK{3, 7, 11};

        for (std::size_t i = 0; i < 3; ++i) {
            plan_tensor("tts/hift/ups/" + std::to_string(i) + "/conv_weight", DType::FP32,
                        {kUpK[i], kUpOut[i], kUpIn[i]}, ups_w[i]);
            plan_tensor("tts/hift/ups/" + std::to_string(i) + "/conv_bias", DType::FP32,
                        {kUpOut[i]}, ups_b[i]);
            plan_tensor("tts/hift/source_downs/" + std::to_string(i) + "/weight", DType::FP32,
                        {kSrcK[i], 18, kUpOut[i]}, src_downs_w[i]);
            plan_tensor("tts/hift/source_downs/" + std::to_string(i) + "/bias", DType::FP32,
                        {kUpOut[i]}, src_downs_b[i]);
            for (std::size_t d = 0; d < 3; ++d) {
                const std::string p = "tts/hift/source_resblocks/" + std::to_string(i) + "/" +
                                      std::to_string(d) + "/";
                auto& s = src_resblocks[i].stages[d];
                plan_tensor(p + "conv1_weight", DType::FP32, {kSrcRbK[i], kUpOut[i], kUpOut[i]},
                            s.conv1_w);
                plan_tensor(p + "conv1_bias", DType::FP32, {kUpOut[i]}, s.conv1_b);
                plan_tensor(p + "conv2_weight", DType::FP32, {kSrcRbK[i], kUpOut[i], kUpOut[i]},
                            s.conv2_w);
                plan_tensor(p + "conv2_bias", DType::FP32, {kUpOut[i]}, s.conv2_b);
                plan_tensor(p + "act1_alpha", DType::FP32, {kUpOut[i]}, s.act1_alpha);
                plan_tensor(p + "act2_alpha", DType::FP32, {kUpOut[i]}, s.act2_alpha);
            }
        }
        for (std::size_t r = 0; r < 9; ++r) {
            const std::int32_t ch = kUpOut[r / 3];
            const std::int32_t k  = kRbK[r % 3];
            for (std::size_t d = 0; d < 3; ++d) {
                const std::string p =
                    "tts/hift/resblocks/" + std::to_string(r) + "/" + std::to_string(d) + "/";
                auto& s = resblocks[r].stages[d];
                plan_tensor(p + "conv1_weight", DType::FP32, {k, ch, ch}, s.conv1_w);
                plan_tensor(p + "conv1_bias", DType::FP32, {ch}, s.conv1_b);
                plan_tensor(p + "conv2_weight", DType::FP32, {k, ch, ch}, s.conv2_w);
                plan_tensor(p + "conv2_bias", DType::FP32, {ch}, s.conv2_b);
                plan_tensor(p + "act1_alpha", DType::FP32, {ch}, s.act1_alpha);
                plan_tensor(p + "act2_alpha", DType::FP32, {ch}, s.act2_alpha);
            }
        }
        plan_tensor("tts/hift/conv_post_weight", DType::FP32, {7, 64, 18}, conv_post_w);
        plan_tensor("tts/hift/conv_post_bias", DType::FP32, {18}, conv_post_b);

        // Embedded voice presets
        for (const auto& vname : cfg.voices) {
            auto& vp       = voices[vname];
            vp.name        = vname;
            auto hv_toks   = load_host("tts/voices/" + vname + "/prompt_tokens");
            vp.prompt_tokens = hv_toks.integers();
            const auto t_mel = static_cast<std::int32_t>(vp.prompt_tokens.size() * 2U);
            plan_tensor("tts/voices/" + vname + "/prompt_mels", DType::FP32, {80, t_mel},
                        vp.prompt_mels_dev);
            plan_tensor("tts/voices/" + vname + "/spk_emb", DType::FP32, {192}, vp.spk_emb_dev);
        }

        // 3. Allocate slab & upload all tensors
        total_slab  = align_up(total_slab, 256U);
        weight_slab = DeviceBuffer(device_id, total_slab);
        for (const auto& u : uploads) {
            auto hv = load_host(u.name);
            if (hv.data.size() != u.bytes) {
                throw std::runtime_error("MiniCpmSpeechSynthesizer: byte size mismatch for " +
                                         u.name);
            }
            MemorySpan dst = weight_slab.span().subspan(u.offset, u.bytes);
            upload_bytes(dst, hv.data.data(), u.bytes, exec);
            switch (u.ndim) {
            case 1: *u.target = Tensor(dst, u.dtype, {u.shape[0]}); break;
            case 2: *u.target = Tensor(dst, u.dtype, {u.shape[0], u.shape[1]}); break;
            case 3: *u.target = Tensor(dst, u.dtype, {u.shape[0], u.shape[1], u.shape[2]}); break;
            default:
                *u.target =
                    Tensor(dst, u.dtype, {u.shape[0], u.shape[1], u.shape[2], u.shape[3]});
                break;
            }
        }
        dev.synchronize(StreamDomain::Compute);

        proj_linear1  = make_dense_bf16_weight(t_proj1_w);
        proj_linear2  = make_dense_bf16_weight(t_proj2_w);
        tts_head_code = make_dense_bf16_weight(t_head_w);
        for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            tts_layers[i].qkv     = make_dense_bf16_weight(tts_lt[i].qkv);
            tts_layers[i].output  = make_dense_bf16_weight(tts_lt[i].out);
            tts_layers[i].gate_up = make_dense_bf16_weight(tts_lt[i].gu);
            tts_layers[i].down    = make_dense_bf16_weight(tts_lt[i].down);
        }
    }

    // Build condition embeddings [H=768, cond_len = K + 2] (BF16) on GPU.
    Tensor build_tts_condition_embeds(std::span<const TokenId> text_tokens,
                                      std::span<const std::uint16_t> text_hidden_bf16,
                                      WorkspaceArena& ws, const ExecutionView& exec) {
        const auto K  = static_cast<std::int32_t>(text_tokens.size());
        const auto H  = static_cast<std::int32_t>(cfg.hidden_size);
        const auto LD = static_cast<std::int32_t>(cfg.llm_dim);
        if (K <= 0 || text_hidden_bf16.size() != static_cast<std::size_t>(K) * LD) {
            throw std::invalid_argument("MiniCpmTtsDecoder: invalid text_tokens/hidden shape");
        }
        const std::int32_t cond_len = K + 2;

        // 1. Gather emb_text rows for [text_tokens..., text_eos, audio_bos] on host -> GPU
        std::vector<std::uint16_t> h_emb(static_cast<std::size_t>(cond_len) * H, 0U);
        auto copy_row = [&](std::int32_t dst_col, TokenId tid) {
            if (tid < 0 || static_cast<std::uint32_t>(tid) >= cfg.num_text_tokens) {
                throw std::out_of_range("MiniCpmTtsDecoder: text token id out of emb_text range");
            }
            std::memcpy(h_emb.data() + static_cast<std::size_t>(dst_col) * H,
                        emb_text_bf16.data() + static_cast<std::size_t>(tid) * H,
                        static_cast<std::size_t>(H) * sizeof(std::uint16_t));
        };
        for (std::int32_t i = 0; i < K; ++i) { copy_row(i, text_tokens[static_cast<std::size_t>(i)]); }
        copy_row(K, cfg.text_eos_token_id);
        copy_row(K + 1, cfg.audio_bos_token_id);

        Tensor cond_dev = ws.alloc_tensor(DType::BF16, {H, cond_len});
        upload_bytes(cond_dev.memory_span(), h_emb.data(), h_emb.size() * sizeof(std::uint16_t),
                     exec);

        // 2. Project LLM hidden states: L2Norm(linear2(ReLU(linear1(h)))) and add to cols [0..K-1]
        {
            auto scope   = ws.scope();
            Tensor h_in  = ws.alloc_tensor(DType::BF16, {LD, K});
            Tensor h_mid = ws.alloc_tensor(DType::BF16, {H, K});
            Tensor h_out = ws.alloc_tensor(DType::BF16, {H, K});
            upload_bytes(h_in.memory_span(), text_hidden_bf16.data(),
                         text_hidden_bf16.size() * sizeof(std::uint16_t), exec);
            {
                auto l1s = ws.scope();
                const std::size_t lws = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(
                              proj_linear1.qtype, proj_linear1.layout, proj_linear1.n,
                              proj_linear1.k, ops::ActivationPolicy::A16Only, K, K));
                WorkspaceArena sub = ws.sub_arena(lws);
                ops::linear(h_in, proj_linear1, h_mid, ops::ActivationPolicy::A16Only, sub, exec);
            }
            ops::add_bias(proj_linear1_bias, h_mid, exec);
            ops::relu(h_mid, h_mid, exec);
            {
                auto l2s = ws.scope();
                const std::size_t lws = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(
                              proj_linear2.qtype, proj_linear2.layout, proj_linear2.n,
                              proj_linear2.k, ops::ActivationPolicy::A16Only, K, K));
                WorkspaceArena sub = ws.sub_arena(lws);
                ops::linear(h_mid, proj_linear2, h_out, ops::ActivationPolicy::A16Only, sub, exec);
            }
            ops::add_bias(proj_linear2_bias, h_out, exec);
            ops::l2_norm(h_out, h_out, 1.0e-12F, exec);
            Tensor cond_prefix = cond_dev.slice(1, 0, K);
            ops::residual_add(h_out, cond_prefix, exec);
        }
        return cond_dev;
    }

    // Run one forward step of 20-layer TTS Llama (prefill T_q=cond_len or decode T_q=1) -> logits [num_audio_tokens].
    std::vector<float> run_tts_llama_step(const Tensor& x_in, std::int32_t pos_offset,
                                          std::vector<Tensor>& k_caches,
                                          std::vector<Tensor>& v_caches, WorkspaceArena& ws,
                                          const ExecutionView& exec) {
        const auto H         = static_cast<std::int32_t>(cfg.hidden_size);
        const auto I         = static_cast<std::int32_t>(cfg.intermediate_size);
        const auto n_heads   = static_cast<std::int32_t>(cfg.num_attention_heads);
        const auto d_hd      = static_cast<std::int32_t>(cfg.head_dim());
        const auto T         = x_in.ne[1];
        const auto PA        = static_cast<std::int32_t>(cfg.padded_audio_tokens);
        const float attn_sc  = 1.0F / std::sqrt(static_cast<float>(d_hd));
        const std::array<std::int32_t, 3> qkv_segs{H, H, H};
        const std::array<std::int32_t, 2> gu_segs{I, I};

        auto step_scope = ws.scope();
        Tensor x        = ws.alloc_tensor(DType::BF16, {H, T});
        copy_bytes(x.memory_span(), x_in.const_memory_span(), exec);

        Tensor norm_h = ws.alloc_tensor(DType::BF16, {H, T});
        Tensor q_flat = ws.alloc_tensor(DType::BF16, {H, T});
        Tensor k_flat = ws.alloc_tensor(DType::BF16, {H, T});
        Tensor v_flat = ws.alloc_tensor(DType::BF16, {H, T});
        Tensor attn_o = ws.alloc_tensor(DType::BF16, {H, T});
        Tensor proj_o = ws.alloc_tensor(DType::BF16, {H, T});
        Tensor gate_b = ws.alloc_tensor(DType::BF16, {I, T});
        Tensor up_b   = ws.alloc_tensor(DType::BF16, {I, T});
        Tensor act_b  = ws.alloc_tensor(DType::BF16, {I, T});

        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& blk = tts_layers[l];
            // Attention
            ops::rmsnorm(x, blk.input_norm, norm_h, exec,
                         ops::RmsNormOptions{.epsilon = cfg.rms_norm_eps, .unit_offset = false});
            {
                auto ls = ws.scope();
                const std::size_t lws = std::max<std::size_t>(
                    256U, ops::linear_split_workspace_capacity_bytes(
                              blk.qkv.qtype, blk.qkv.layout, qkv_segs, blk.qkv.k,
                              ops::ActivationPolicy::A16Only, T, T, false));
                WorkspaceArena sub = ws.sub_arena(lws);
                const std::array<ops::SplitOutputSlice, 3> slices{{
                    {q_flat, 0, H},
                    {k_flat, 0, H},
                    {v_flat, 0, H},
                }};
                ops::linear_split(norm_h, blk.qkv, slices, ops::ActivationPolicy::A16Only, sub,
                                  exec);
            }
            Tensor q_3d = q_flat.view({d_hd, n_heads, T});
            Tensor k_3d = k_flat.view({d_hd, n_heads, T});
            ops::rope_neox_bf16(q_3d, k_3d, pos_offset, cfg.rope_theta, exec);

            // Append K, V into contiguous layer KV cache at [pos_offset .. pos_offset + T)
            const std::size_t dst_off =
                static_cast<std::size_t>(pos_offset) * H * sizeof(std::uint16_t);
            const std::size_t copy_sz = static_cast<std::size_t>(T) * H * sizeof(std::uint16_t);
            copy_bytes(k_caches[l].memory_span().subspan(dst_off, copy_sz),
                       k_flat.const_memory_span(), exec);
            copy_bytes(v_caches[l].memory_span().subspan(dst_off, copy_sz),
                       v_flat.const_memory_span(), exec);

            const std::int32_t kv_len = pos_offset + T;
            Tensor k_ctx = Tensor(k_caches[l].memory_span().subspan(
                                      0, static_cast<std::size_t>(kv_len) * H * 2U),
                                  DType::BF16, {d_hd, n_heads, kv_len});
            Tensor v_ctx = Tensor(v_caches[l].memory_span().subspan(
                                      0, static_cast<std::size_t>(kv_len) * H * 2U),
                                  DType::BF16, {d_hd, n_heads, kv_len});
            Tensor attn_3d = attn_o.view({d_hd, n_heads, T});
            ops::sdpa_bf16_causal(q_3d, k_ctx, v_ctx, attn_3d, attn_sc, pos_offset, exec);

            {
                auto ls = ws.scope();
                const std::size_t lws = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(
                              blk.output.qtype, blk.output.layout, blk.output.n, blk.output.k,
                              ops::ActivationPolicy::A16Only, T, T));
                WorkspaceArena sub = ws.sub_arena(lws);
                ops::linear(attn_o, blk.output, proj_o, ops::ActivationPolicy::A16Only, sub, exec);
            }
            ops::residual_add(proj_o, x, exec);

            // SwiGLU MLP
            ops::rmsnorm(x, blk.post_attn_norm, norm_h, exec,
                         ops::RmsNormOptions{.epsilon = cfg.rms_norm_eps, .unit_offset = false});
            {
                auto ls = ws.scope();
                const std::size_t lws = std::max<std::size_t>(
                    256U, ops::linear_split_workspace_capacity_bytes(
                              blk.gate_up.qtype, blk.gate_up.layout, gu_segs, blk.gate_up.k,
                              ops::ActivationPolicy::A16Only, T, T, false));
                WorkspaceArena sub = ws.sub_arena(lws);
                const std::array<ops::SplitOutputSlice, 2> slices{{
                    {gate_b, 0, I},
                    {up_b, 0, I},
                }};
                ops::linear_split(norm_h, blk.gate_up, slices, ops::ActivationPolicy::A16Only, sub,
                                  exec);
            }
            ops::silu_mul(gate_b, up_b, act_b, exec);
            {
                auto ls = ws.scope();
                const std::size_t lws = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(
                              blk.down.qtype, blk.down.layout, blk.down.n, blk.down.k,
                              ops::ActivationPolicy::A16Only, T, T));
                WorkspaceArena sub = ws.sub_arena(lws);
                ops::linear(act_b, blk.down, proj_o, ops::ActivationPolicy::A16Only, sub, exec);
            }
            ops::residual_add(proj_o, x, exec);
        }

        // Final norm + head_code on the last column only
        Tensor last_x = x.slice(1, T - 1, 1);
        Tensor last_n = ws.alloc_tensor(DType::BF16, {H, 1});
        Tensor logits = ws.alloc_tensor(DType::BF16, {PA, 1});
        ops::rmsnorm(last_x, tts_final_norm, last_n, exec,
                     ops::RmsNormOptions{.epsilon = cfg.rms_norm_eps, .unit_offset = false});
        {
            auto ls = ws.scope();
            const std::size_t lws = std::max<std::size_t>(
                256U, ops::linear_workspace_capacity_bytes(
                          tts_head_code.qtype, tts_head_code.layout, tts_head_code.n,
                          tts_head_code.k, ops::ActivationPolicy::A16Only, 1, 1));
            WorkspaceArena sub = ws.sub_arena(lws);
            ops::linear(last_n, tts_head_code, logits, ops::ActivationPolicy::A16Only, sub, exec);
        }
        std::vector<std::uint16_t> h_bf(cfg.num_audio_tokens);
        download_bytes(h_bf.data(), logits.const_memory_span(),
                       static_cast<std::size_t>(cfg.num_audio_tokens) * sizeof(std::uint16_t),
                       exec);
        dev.synchronize(StreamDomain::Compute);

        std::vector<float> out_f32(cfg.num_audio_tokens);
        for (std::uint32_t i = 0; i < cfg.num_audio_tokens; ++i) {
            out_f32[i] = bf16_to_f32(h_bf[i]);
        }
        return out_f32;
    }

    // Generate 25 Hz speech codes [0..6560] from text tokens + LLM hidden states.
    std::vector<std::int32_t> generate_speech_codes(const model::SpeechSynthesisRequest& req) {
        const auto exec       = dev.view(StreamDomain::Compute);
        const auto H          = static_cast<std::int32_t>(cfg.hidden_size);
        const auto cond_len   = static_cast<std::int32_t>(req.text_tokens.size() + 2U);
        const auto max_gen    = std::min<std::int32_t>(
            static_cast<std::int32_t>(req.max_speech_tokens),
            std::max<std::int32_t>(1, static_cast<std::int32_t>(cfg.max_position_embeddings) -
                                          cond_len - 1));
        const std::int32_t max_seq = cond_len + max_gen + 2;

        // Allocate temporary KV cache + workspace for this utterance (freed immediately on return).
        const std::size_t layer_kv_bytes =
            align_up(static_cast<std::size_t>(max_seq) * H * sizeof(std::uint16_t), 256U);
        const std::size_t total_kv_bytes = layer_kv_bytes * 2U * cfg.num_hidden_layers;
        const std::size_t ws_bytes       = std::max<std::size_t>(
            std::size_t{32} << 20,
            static_cast<std::size_t>(cond_len) * 65536U + (std::size_t{16} << 20));

        DeviceBuffer kv_buf(dev.device_id(), total_kv_bytes);
        DeviceBuffer ws_buf(dev.device_id(), ws_bytes);
        WorkspaceArena ws(ws_buf.span());

        std::vector<Tensor> k_caches(cfg.num_hidden_layers), v_caches(cfg.num_hidden_layers);
        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::size_t off_k = static_cast<std::size_t>(2U * l) * layer_kv_bytes;
            const std::size_t off_v = static_cast<std::size_t>(2U * l + 1U) * layer_kv_bytes;
            k_caches[l] = Tensor(kv_buf.span().subspan(off_k, layer_kv_bytes), DType::BF16,
                                 {H, max_seq});
            v_caches[l] = Tensor(kv_buf.span().subspan(off_v, layer_kv_bytes), DType::BF16,
                                 {H, max_seq});
        }

        std::mt19937_64 rng(req.seed != 0ULL ? req.seed : 0x5454533535ULL);
        Tensor cond_dev = build_tts_condition_embeds(req.text_tokens, req.text_hidden_bf16, ws, exec);
        std::vector<std::int32_t> codes;
        codes.reserve(static_cast<std::size_t>(max_gen));

        const std::int32_t eos_tok = cfg.eos_audio_token();
        Tensor tok_emb_dev         = ws.alloc_tensor(DType::BF16, {H, 1});

        for (std::int32_t step = 0; step < max_gen; ++step) {
            std::vector<float> logits;
            if (step == 0) {
                logits = run_tts_llama_step(cond_dev, 0, k_caches, v_caches, ws, exec);
            } else {
                const std::int32_t prev = codes.back();
                upload_bytes(tok_emb_dev.memory_span(),
                             emb_code_bf16.data() + static_cast<std::size_t>(prev) * H,
                             static_cast<std::size_t>(H) * sizeof(std::uint16_t), exec);
                logits = run_tts_llama_step(tok_emb_dev, cond_len + step - 1, k_caches, v_caches,
                                            ws, exec);
            }
            const std::int32_t next =
                sample_tts_token(logits, codes, req, rng, /*apply_filters=*/step > 0);
            if (next == eos_tok) { break; }
            codes.push_back(next);
        }
        return codes;
    }

    // Run Conformer stack (6 or 4 layers) in-place on x [512, T] (FP32).
    void run_conformer_stack(Tensor& x, const Tensor& pos_emb,
                             const std::vector<ConformerLayerWeights>& layers, WorkspaceArena& ws,
                             const ExecutionView& exec) {
        const std::int32_t T       = x.ne[1];
        const std::int32_t pos_len = pos_emb.ne[1];
        const float attn_scale     = 1.0F / std::sqrt(64.0F);

        auto scope     = ws.scope();
        Tensor xn      = ws.alloc_tensor(DType::FP32, {512, T});
        Tensor qkv     = ws.alloc_tensor(DType::FP32, {1536, T});
        Tensor q       = ws.alloc_tensor(DType::FP32, {512, T});
        Tensor k       = ws.alloc_tensor(DType::FP32, {512, T});
        Tensor v       = ws.alloc_tensor(DType::FP32, {512, T});
        Tensor p_proj  = ws.alloc_tensor(DType::FP32, {512, pos_len});
        Tensor attn_o  = ws.alloc_tensor(DType::FP32, {512, T});
        Tensor proj_o  = ws.alloc_tensor(DType::FP32, {512, T});
        Tensor ff_mid  = ws.alloc_tensor(DType::FP32, {2048, T});

        for (const auto& blk : layers) {
            // 1. Pre-LN RelPos MHA (eps=1e-12!)
            ops::layer_norm_f32(x, blk.norm_mha_w, blk.norm_mha_b, xn, 1.0e-12F, exec);
            ops::gemm_f32(xn, blk.qkv_w, blk.qkv_b, qkv, exec);
            ops::split_qkv_f32(qkv, q, k, v, exec);
            ops::gemm_f32(pos_emb, blk.pos_w, Tensor{}, p_proj, exec);

            Tensor q3 = q.view({64, 8, T});
            Tensor k3 = k.view({64, 8, T});
            Tensor v3 = v.view({64, 8, T});
            Tensor p3 = p_proj.view({64, 8, pos_len});
            Tensor o3 = attn_o.view({64, 8, T});
            ops::rel_pos_attention_f32(q3, k3, v3, p3, blk.pos_bias_u, blk.pos_bias_v, o3,
                                       attn_scale, exec);
            ops::gemm_f32(attn_o, blk.out_w, blk.out_b, proj_o, exec);
            ops::axpy_f32(proj_o, x, 1.0F, exec);

            // 2. Pre-LN Swish FFN (eps=1e-12!)
            ops::layer_norm_f32(x, blk.norm_ff_w, blk.norm_ff_b, xn, 1.0e-12F, exec);
            ops::gemm_f32(xn, blk.ff_w1_w, blk.ff_w1_b, ff_mid, exec);
            ops::silu_f32(ff_mid, ff_mid, exec);
            ops::gemm_f32(ff_mid, blk.ff_w2_w, blk.ff_w2_b, proj_o, exec);
            ops::axpy_f32(proj_o, x, 1.0F, exec);
        }
    }

    // Stage 2: CausalMaskedDiffWithXvec Flow inference -> returns generated mel [80, T_gen * 2] on host.
    std::vector<float> run_flow_inference(std::span<const std::int32_t> gen_tokens,
                                          const EmbeddedVoicePreset& vp,
                                          std::span<const float> override_noise,
                                          std::uint64_t seed) {
        const auto exec         = dev.view(StreamDomain::Compute);
        const std::int32_t t_p  = static_cast<std::int32_t>(vp.prompt_tokens.size());
        const std::int32_t t_g  = static_cast<std::int32_t>(gen_tokens.size());
        const std::int32_t t_tk = t_p + t_g;
        const std::int32_t t_m1 = vp.prompt_mels_dev.ne[1];
        const std::int32_t t_m  = t_tk * 2;
        const std::int32_t t_m2 = t_m - t_m1;
        if (t_g <= 0 || t_m2 <= 0) {
            throw std::invalid_argument("FlowDecoder: empty gen_tokens");
        }

        // Workspace generously sized for [2048, 2*T_mel] + DiT intermediates
        const std::size_t ws_bytes =
            std::max<std::size_t>(std::size_t{64} << 20,
                                  static_cast<std::size_t>(t_m) * 262144U + (std::size_t{32} << 20));
        DeviceBuffer ws_buf(dev.device_id(), ws_bytes);
        WorkspaceArena ws(ws_buf.span());

        // 1. Speaker embedding projection: affine(L2Norm(spk_emb)) -> [80]
        Tensor spk_n    = ws.alloc_tensor(DType::FP32, {192, 1});
        Tensor spk_proj = ws.alloc_tensor(DType::FP32, {80, 1});
        ops::l2_norm(vp.spk_emb_dev.view({192, 1}), spk_n, 1.0e-12F, exec);
        ops::gemm_f32(spk_n, spk_affine_w, spk_affine_b, spk_proj, exec);
        Tensor spk_1d = spk_proj.view({80});

        // 2. Gather token embeddings [512, T_tok] -> UpsampleConformerEncoderV2 -> mu [80, T_mel]
        Tensor mu = ws.alloc_tensor(DType::FP32, {80, t_m});
        {
            auto enc_scope = ws.scope();
            std::vector<float> h_tok_emb(static_cast<std::size_t>(t_tk) * 512U);
            auto copy_code = [&](std::int32_t col, std::int32_t code) {
                const std::int32_t c = std::clamp(code, 0, 6560);
                std::memcpy(h_tok_emb.data() + static_cast<std::size_t>(col) * 512U,
                            flow_input_emb_f32.data() + static_cast<std::size_t>(c) * 512U,
                            512U * sizeof(float));
            };
            for (std::int32_t i = 0; i < t_p; ++i) {
                copy_code(i, vp.prompt_tokens[static_cast<std::size_t>(i)]);
            }
            for (std::int32_t i = 0; i < t_g; ++i) {
                copy_code(t_p + i, gen_tokens[static_cast<std::size_t>(i)]);
            }

            Tensor x_in = ws.alloc_tensor(DType::FP32, {512, t_tk});
            Tensor x1   = ws.alloc_tensor(DType::FP32, {512, t_tk});
            upload_bytes(x_in.memory_span(), h_tok_emb.data(), h_tok_emb.size() * sizeof(float),
                         exec);

            // embed: Linear + LN(1e-5) + *sqrt(512)
            ops::gemm_f32(x_in, embed_lin_w, embed_lin_b, x1, exec);
            ops::layer_norm_f32(x1, embed_norm_w, embed_norm_b, x1, 1.0e-5F, exec);
            ops::scale_f32(x1, std::sqrt(512.0F), exec);

            // PreLookaheadLayer: pad(0,3)->conv1(k=4)->leaky_relu(0.01)->pad(2,0)->conv2(k=3) + res
            {
                auto las  = ws.scope();
                Tensor c1 = ws.alloc_tensor(DType::FP32, {512, t_tk});
                Tensor c2 = ws.alloc_tensor(DType::FP32, {512, t_tk});
                ops::conv1d(x1, lookahead_c1_w, lookahead_c1_b, c1,
                            ops::Conv1dOptions{.stride = 1, .pad_left = 0, .pad_right = 3}, exec);
                ops::leaky_relu_f32(c1, c1, 0.01F, exec);
                ops::conv1d(c1, lookahead_c2_w, lookahead_c2_b, c2,
                            ops::Conv1dOptions{.stride = 1, .pad_left = 2, .pad_right = 0}, exec);
                ops::axpy_f32(c2, x1, 1.0F, exec);
            }

            // 6 Conformer layers
            {
                auto pe_s        = ws.scope();
                auto h_pe1       = compute_espnet_rel_pos_emb(512, t_tk);
                Tensor pos_emb_1 = ws.alloc_tensor(DType::FP32, {512, 2 * t_tk - 1});
                upload_bytes(pos_emb_1.memory_span(), h_pe1.data(), h_pe1.size() * sizeof(float),
                             exec);
                run_conformer_stack(x1, pos_emb_1, flow_encoders, ws, exec);
            }

            // Upsample1D (2x nearest + causal conv k=5, pad_left=4)
            Tensor x_up = ws.alloc_tensor(DType::FP32, {512, t_m});
            Tensor x2   = ws.alloc_tensor(DType::FP32, {512, t_m});
            ops::upsample_nearest_1d_f32(x1, 2, x_up, exec);
            ops::conv1d(x_up, up_conv_w, up_conv_b, x2,
                        ops::Conv1dOptions{.stride = 1, .pad_left = 4, .pad_right = 0}, exec);

            // up_embed: Linear + LN(1e-5) + *sqrt(512)
            ops::gemm_f32(x2, up_embed_lin_w, up_embed_lin_b, x_up, exec);
            ops::layer_norm_f32(x_up, up_embed_norm_w, up_embed_norm_b, x2, 1.0e-5F, exec);
            ops::scale_f32(x2, std::sqrt(512.0F), exec);

            // 4 up_encoders
            {
                auto pe_s        = ws.scope();
                auto h_pe2       = compute_espnet_rel_pos_emb(512, t_m);
                Tensor pos_emb_2 = ws.alloc_tensor(DType::FP32, {512, 2 * t_m - 1});
                upload_bytes(pos_emb_2.memory_span(), h_pe2.data(), h_pe2.size() * sizeof(float),
                             exec);
                run_conformer_stack(x2, pos_emb_2, flow_up_encoders, ws, exec);
            }

            // after_norm (eps=1e-5) + encoder_proj -> mu [80, T_mel]
            ops::layer_norm_f32(x2, after_norm_w, after_norm_b, x2, 1.0e-5F, exec);
            ops::gemm_f32(x2, encoder_proj_w, encoder_proj_b, mu, exec);
        }

        // 3. CausalConditionalCFM 10-step cosine Euler CFG=0.7 DiT
        Tensor cond = ws.alloc_tensor(DType::FP32, {80, t_m});
        zero_device_tensor(cond, exec);
        copy_bytes(cond.memory_span().subspan(0, vp.prompt_mels_dev.bytes()),
                   vp.prompt_mels_dev.const_memory_span(), exec);

        Tensor x_mel = ws.alloc_tensor(DType::FP32, {80, t_m});
        if (!override_noise.empty()) {
            if (override_noise.size() != static_cast<std::size_t>(80) * t_m) {
                throw std::invalid_argument("FlowDecoder: override_noise size mismatch");
            }
            upload_bytes(x_mel.memory_span(), override_noise.data(),
                         override_noise.size() * sizeof(float), exec);
        } else {
            std::mt19937_64 rng(seed != 0ULL ? (seed ^ 0xF10B42ULL) : 0xF10B42ULL);
            std::normal_distribution<float> norm01(0.0F, 1.0F);
            std::vector<float> h_z(static_cast<std::size_t>(80) * t_m);
            for (float& z : h_z) { z = norm01(rng); }
            upload_bytes(x_mel.memory_span(), h_z.data(), h_z.size() * sizeof(float), exec);
        }

        const std::int32_t n_steps = static_cast<std::int32_t>(cfg.flow_n_timesteps);
        std::vector<float> t_span(static_cast<std::size_t>(n_steps + 1));
        for (std::int32_t s = 0; s <= n_steps; ++s) {
            const double lin = static_cast<double>(s) / static_cast<double>(n_steps);
            t_span[static_cast<std::size_t>(s)] =
                static_cast<float>(1.0 - std::cos(lin * 0.5 * kPi));
        }

        const std::int32_t t2      = 2 * t_m;
        const float dit_attn_scale = 1.0F / std::sqrt(64.0F);
        Tensor t_freq_dev = ws.alloc_tensor(DType::FP32, {256, 1});
        Tensor t_mid_dev  = ws.alloc_tensor(DType::FP32, {512, 1});
        Tensor t_emb_dev  = ws.alloc_tensor(DType::FP32, {512, 1});
        Tensor x_pack     = ws.alloc_tensor(DType::FP32, {320, t_m, 2});
        Tensor h          = ws.alloc_tensor(DType::FP32, {512, t2});
        Tensor hn         = ws.alloc_tensor(DType::FP32, {512, t2});
        Tensor mods       = ws.alloc_tensor(DType::FP32, {4608, 1});
        Tensor qkv        = ws.alloc_tensor(DType::FP32, {1536, t2});
        Tensor q          = ws.alloc_tensor(DType::FP32, {512, t2});
        Tensor k          = ws.alloc_tensor(DType::FP32, {512, t2});
        Tensor v          = ws.alloc_tensor(DType::FP32, {512, t2});
        Tensor attn_o     = ws.alloc_tensor(DType::FP32, {512, t2});
        Tensor proj_o     = ws.alloc_tensor(DType::FP32, {512, t2});
        Tensor conv_mid   = ws.alloc_tensor(DType::FP32, {512, t2});
        Tensor mlp_mid    = ws.alloc_tensor(DType::FP32, {2048, t2});
        Tensor fmods      = ws.alloc_tensor(DType::FP32, {1024, 1});
        Tensor dphi_cfg   = ws.alloc_tensor(DType::FP32, {80, t_m, 2});

        auto mod_slice = [](const Tensor& buf, std::int32_t idx) {
            return Tensor(buf.memory_span().subspan(static_cast<std::size_t>(idx) * 512U * 4U,
                                                    512U * 4U),
                          DType::FP32, {512});
        };

        for (std::int32_t step = 0; step < n_steps; ++step) {
            const float t_cur = t_span[static_cast<std::size_t>(step)];
            const float dt    = t_span[static_cast<std::size_t>(step + 1)] - t_cur;

            auto h_tfreq = compute_dit_timestep_emb(t_cur, 256);
            upload_bytes(t_freq_dev.memory_span(), h_tfreq.data(), h_tfreq.size() * sizeof(float),
                         exec);
            ops::gemm_f32(t_freq_dev, dit_t_mlp0_w, dit_t_mlp0_b, t_mid_dev, exec);
            ops::silu_f32(t_mid_dev, t_mid_dev, exec);
            ops::gemm_f32(t_mid_dev, dit_t_mlp2_w, dit_t_mlp2_b, t_emb_dev, exec);
            // Pre-apply SiLU for all adaLN_modulation[0] layers
            ops::silu_f32(t_emb_dev, t_mid_dev, exec);

            ops::pack_dit_cfg_input_f32(x_mel, mu, spk_1d, cond, x_pack, exec);
            ops::gemm_f32(x_pack.view({320, t2}), dit_in_proj_w, dit_in_proj_b, h, exec);

            for (const auto& blk : dit_blocks) {
                ops::gemm_f32(t_mid_dev, blk.adaln_w, blk.adaln_b, mods, exec);
                Tensor shift_msa  = mod_slice(mods, 0);
                Tensor scale_msa  = mod_slice(mods, 1);
                Tensor gate_msa   = mod_slice(mods, 2);
                Tensor shift_mlp  = mod_slice(mods, 3);
                Tensor scale_mlp  = mod_slice(mods, 4);
                Tensor gate_mlp   = mod_slice(mods, 5);
                Tensor shift_conv = mod_slice(mods, 6);
                Tensor scale_conv = mod_slice(mods, 7);
                Tensor gate_conv  = mod_slice(mods, 8);

                // 1. Attention (bidirectional full SDPA across B=2)
                ops::layer_norm_f32(h, Tensor{}, Tensor{}, hn, 1.0e-6F, exec);
                ops::adaln_modulate_f32(hn, shift_msa, scale_msa, hn, exec);
                ops::gemm_f32(hn, blk.qkv_w, blk.qkv_b, qkv, exec);
                ops::split_qkv_f32(qkv, q, k, v, exec);
                // q_norm, k_norm over head_dim=64 (eps=1e-5)
                Tensor q4 = q.view({64, 8, t_m, 2});
                Tensor k4 = k.view({64, 8, t_m, 2});
                Tensor v4 = v.view({64, 8, t_m, 2});
                ops::layer_norm_f32(q4, blk.q_norm_w, blk.q_norm_b, q4, 1.0e-5F, exec);
                ops::layer_norm_f32(k4, blk.k_norm_w, blk.k_norm_b, k4, 1.0e-5F, exec);
                Tensor o4 = attn_o.view({64, 8, t_m, 2});
                ops::sdpa_f32(q4, k4, v4, o4, dit_attn_scale, /*causal=*/false, 0, exec);
                ops::gemm_f32(attn_o, blk.proj_w, blk.proj_b, proj_o, exec);
                ops::gated_residual_add_f32(proj_o, gate_msa, h, exec);

                // 2. CausalConvBlock (run independently per batch item so B=0 and B=1 never mix!)
                ops::layer_norm_f32(h, Tensor{}, Tensor{}, hn, 1.0e-6F, exec);
                ops::adaln_modulate_f32(hn, shift_conv, scale_conv, hn, exec);
                for (std::int32_t b = 0; b < 2; ++b) {
                    Tensor hn_b = hn.slice(1, b * t_m, t_m);
                    Tensor cm_b = conv_mid.slice(1, b * t_m, t_m);
                    ops::conv1d(hn_b, blk.conv1_w, blk.conv1_b, cm_b,
                                ops::Conv1dOptions{.stride = 1, .pad_left = 2, .pad_right = 0},
                                exec);
                }
                ops::layer_norm_f32(conv_mid, blk.conv_norm_w, blk.conv_norm_b, conv_mid, 1.0e-5F,
                                    exec);
                ops::mish_f32(conv_mid, conv_mid, exec);
                for (std::int32_t b = 0; b < 2; ++b) {
                    Tensor cm_b = conv_mid.slice(1, b * t_m, t_m);
                    Tensor po_b = proj_o.slice(1, b * t_m, t_m);
                    ops::conv1d(cm_b, blk.conv2_w, blk.conv2_b, po_b,
                                ops::Conv1dOptions{.stride = 1, .pad_left = 2, .pad_right = 0},
                                exec);
                }
                ops::gated_residual_add_f32(proj_o, gate_conv, h, exec);

                // 3. MLP (tanh GELU)
                ops::layer_norm_f32(h, Tensor{}, Tensor{}, hn, 1.0e-6F, exec);
                ops::adaln_modulate_f32(hn, shift_mlp, scale_mlp, hn, exec);
                ops::gemm_f32(hn, blk.mlp_fc1_w, blk.mlp_fc1_b, mlp_mid, exec);
                ops::gelu_tanh_f32(mlp_mid, mlp_mid, exec);
                ops::gemm_f32(mlp_mid, blk.mlp_fc2_w, blk.mlp_fc2_b, proj_o, exec);
                ops::gated_residual_add_f32(proj_o, gate_mlp, h, exec);
            }

            // FinalLayer
            ops::gemm_f32(t_mid_dev, dit_final_adaln_w, dit_final_adaln_b, fmods, exec);
            Tensor f_shift = mod_slice(fmods, 0);
            Tensor f_scale = mod_slice(fmods, 1);
            ops::layer_norm_f32(h, Tensor{}, Tensor{}, hn, 1.0e-6F, exec);
            ops::adaln_modulate_f32(hn, f_shift, f_scale, hn, exec);
            Tensor dphi_2d = dphi_cfg.view({80, t2});
            ops::gemm_f32(hn, dit_final_lin_w, dit_final_lin_b, dphi_2d, exec);

            ops::cfg_euler_step_f32(dphi_cfg, x_mel, dt, cfg.flow_cfg_rate, exec);
        }

        // Slice generated portion [80, T_m1 .. T_m)
        std::vector<float> mel_gen(static_cast<std::size_t>(80) * t_m2);
        const std::size_t byte_off  = static_cast<std::size_t>(t_m1) * 80U * sizeof(float);
        const std::size_t byte_size = mel_gen.size() * sizeof(float);
        download_bytes(mel_gen.data(), x_mel.const_memory_span().subspan(byte_off, byte_size),
                       byte_size, exec);
        dev.synchronize(StreamDomain::Compute);
        return mel_gen;
    }

    // Run one HiFT ResBlock (3 dilation stages [1, 3, 5], Snake + Conv1d + Snake + Conv1d + residual).
    void run_hift_resblock(Tensor& x, const HiftResBlockWeights& rb, std::int32_t kernel_size,
                           WorkspaceArena& ws, const ExecutionView& exec) {
        constexpr std::array<std::int32_t, 3> kDils{1, 3, 5};
        const std::int32_t ch = x.ne[0];
        const std::int32_t t  = x.ne[1];
        auto scope            = ws.scope();
        Tensor xt1            = ws.alloc_tensor(DType::FP32, {ch, t});
        Tensor xt2            = ws.alloc_tensor(DType::FP32, {ch, t});

        for (std::size_t d = 0; d < 3; ++d) {
            const auto& st      = rb.stages[d];
            const std::int32_t pad1 = (kernel_size * kDils[d] - kDils[d]) / 2;
            const std::int32_t pad2 = (kernel_size - 1) / 2;
            ops::snake_f32(x, st.act1_alpha, xt1, exec);
            ops::conv1d(xt1, st.conv1_w, st.conv1_b, xt2,
                        ops::Conv1dOptions{.stride = 1,
                                           .pad_left = pad1,
                                           .pad_right = pad1,
                                           .dilation = kDils[d]},
                        exec);
            ops::snake_f32(xt2, st.act2_alpha, xt2, exec);
            ops::conv1d(xt2, st.conv2_w, st.conv2_b, xt1,
                        ops::Conv1dOptions{
                            .stride = 1, .pad_left = pad2, .pad_right = pad2, .dilation = 1},
                        exec);
            ops::axpy_f32(xt1, x, 1.0F, exec);
        }
    }

    // Stage 3: HiFT vocoder -> 24 kHz float32 waveform in [-0.99, 0.99].
    std::vector<float> run_hift_vocoder(std::span<const float> mel_80_by_t, std::int32_t t_mel,
                                        std::span<const float> override_source,
                                        std::uint64_t seed) {
        const auto exec = dev.view(StreamDomain::Compute);
        if (t_mel <= 0 || mel_80_by_t.size() != static_cast<std::size_t>(80) * t_mel) {
            throw std::invalid_argument("HiFTVocoder: invalid mel shape");
        }
        const std::int32_t sig_len  = t_mel * 480;
        const std::int32_t n_frames = sig_len / 4 + 1;

        // Workspace: largest buffers at stage 2 are [64, 120*T_mel] * ~6 = 30.7 KB * T_mel
        const std::size_t ws_bytes =
            std::max<std::size_t>(std::size_t{48} << 20,
                                  static_cast<std::size_t>(t_mel) * 512U * 1024U);
        DeviceBuffer ws_buf(dev.device_id(), ws_bytes);
        WorkspaceArena ws(ws_buf.span());

        Tensor mel_dev = ws.alloc_tensor(DType::FP32, {80, t_mel});
        upload_bytes(mel_dev.memory_span(), mel_80_by_t.data(), mel_80_by_t.size() * sizeof(float),
                     exec);

        // 1. Source excitation (either override for golden ref test, or F0 predictor + SineGen2)
        std::vector<float> h_src;
        if (!override_source.empty()) {
            h_src.assign(override_source.begin(), override_source.end());
        } else {
            auto f0_scope = ws.scope();
            Tensor f0_a   = ws.alloc_tensor(DType::FP32, {512, t_mel});
            Tensor f0_b   = ws.alloc_tensor(DType::FP32, {512, t_mel});
            ops::conv1d(mel_dev, f0_conv_w[0], f0_conv_b[0], f0_a,
                        ops::Conv1dOptions{.stride = 1, .pad_left = 1, .pad_right = 1}, exec);
            ops::elu_f32(f0_a, f0_a, 1.0F, exec);
            for (std::size_t i = 1; i < 5; ++i) {
                Tensor& src_t = (i % 2 == 1) ? f0_a : f0_b;
                Tensor& dst_t = (i % 2 == 1) ? f0_b : f0_a;
                ops::conv1d(src_t, f0_conv_w[i], f0_conv_b[i], dst_t,
                            ops::Conv1dOptions{.stride = 1, .pad_left = 1, .pad_right = 1}, exec);
                ops::elu_f32(dst_t, dst_t, 1.0F, exec);
            }
            Tensor f0_out = ws.alloc_tensor(DType::FP32, {1, t_mel});
            ops::gemm_f32(f0_a, f0_cls_w, f0_cls_b, f0_out, exec);
            std::vector<float> h_f0(static_cast<std::size_t>(t_mel));
            download_bytes(h_f0.data(), f0_out.const_memory_span(),
                           h_f0.size() * sizeof(float), exec);
            dev.synchronize(StreamDomain::Compute);
            for (float& v : h_f0) { v = std::abs(v); }
            h_src = compute_hift_source_hnnsf2(h_f0, hift_source_w, hift_source_b, seed);
        }

        // 2. Source STFT (n_fft=16, hop=4) -> [18, n_frames]
        Tensor s_stft = ws.alloc_tensor(DType::FP32, {18, n_frames});
        {
            auto s_scope = ws.scope();
            Tensor s_dev = ws.alloc_tensor(DType::FP32, {sig_len});
            upload_bytes(s_dev.memory_span(), h_src.data(), h_src.size() * sizeof(float), exec);
            ops::hift_stft_16_f32(s_dev, s_stft, exec);
        }

        // 3. conv_pre + 3 upsample stages with source fusion and 3 parallel ResBlocks each
        Tensor x = ws.alloc_tensor(DType::FP32, {512, t_mel});
        ops::conv1d(mel_dev, conv_pre_w, conv_pre_b, x,
                    ops::Conv1dOptions{.stride = 1, .pad_left = 3, .pad_right = 3}, exec);

        constexpr std::array<std::int32_t, 3> kUpRates{8, 5, 3};
        constexpr std::array<std::int32_t, 3> kUpKernels{16, 11, 7};
        constexpr std::array<std::int32_t, 3> kUpCh{256, 128, 64};
        constexpr std::array<std::int32_t, 3> kSrcStrides{15, 3, 1};
        constexpr std::array<std::int32_t, 3> kSrcPads{7, 1, 0};
        constexpr std::array<std::int32_t, 3> kSrcRbK{7, 7, 11};
        constexpr std::array<std::int32_t, 3> kRbK{3, 7, 11};

        for (std::size_t i = 0; i < 3; ++i) {
            ops::leaky_relu_f32(x, x, 0.1F, exec);
            const std::int32_t u   = kUpRates[i];
            const std::int32_t k   = kUpKernels[i];
            const std::int32_t pad = (k - u) / 2;
            const std::int32_t t_up = (x.ne[1] - 1) * u - 2 * pad + k;
            Tensor x_up = ws.alloc_tensor(DType::FP32, {kUpCh[i], t_up});
            ops::conv_transpose1d(x, ups_w[i], ups_b[i], x_up,
                                  ops::ConvTranspose1dOptions{.stride = u, .padding = pad}, exec);

            Tensor x_cur = x_up;
            if (i == 2U) {
                Tensor x_pad = ws.alloc_tensor(DType::FP32, {kUpCh[i], t_up + 1});
                ops::reflect_pad_left1_f32(x_up, x_pad, exec);
                x_cur = x_pad;
            }

            // Fuse source branch: source_resblocks[i](source_downs[i](s_stft))
            {
                auto ss   = ws.scope();
                Tensor si = ws.alloc_tensor(DType::FP32, {kUpCh[i], x_cur.ne[1]});
                ops::conv1d(s_stft, src_downs_w[i], src_downs_b[i], si,
                            ops::Conv1dOptions{.stride    = kSrcStrides[i],
                                               .pad_left  = kSrcPads[i],
                                               .pad_right = kSrcPads[i]},
                            exec);
                run_hift_resblock(si, src_resblocks[i], kSrcRbK[i], ws, exec);
                ops::axpy_f32(si, x_cur, 1.0F, exec);
            }

            // Mean of 3 parallel ResBlocks (k = 3, 7, 11)
            Tensor xs_sum = ws.alloc_tensor(DType::FP32, {kUpCh[i], x_cur.ne[1]});
            zero_device_tensor(xs_sum, exec);
            {
                auto rbs   = ws.scope();
                Tensor tmp = ws.alloc_tensor(DType::FP32, {kUpCh[i], x_cur.ne[1]});
                for (std::size_t j = 0; j < 3; ++j) {
                    copy_bytes(tmp.memory_span(), x_cur.const_memory_span(), exec);
                    run_hift_resblock(tmp, resblocks[i * 3U + j], kRbK[j], ws, exec);
                    ops::axpy_f32(tmp, xs_sum, 1.0F / 3.0F, exec);
                }
            }
            x = xs_sum;
        }

        // 4. Final leaky_relu(0.01) -> conv_post(64->18, k=7, p=3) -> iSTFT -> clamp(-0.99, 0.99)
        ops::leaky_relu_f32(x, x, 0.01F, exec);
        Tensor x_post = ws.alloc_tensor(DType::FP32, {18, x.ne[1]});
        ops::conv1d(x, conv_post_w, conv_post_b, x_post,
                    ops::Conv1dOptions{.stride = 1, .pad_left = 3, .pad_right = 3}, exec);
        const std::int32_t out_len = (x_post.ne[1] - 1) * 4;
        Tensor wav_dev             = ws.alloc_tensor(DType::FP32, {out_len});
        ops::hift_istft_16_f32(x_post, wav_dev, 0.99F, exec);

        std::vector<float> h_wav(static_cast<std::size_t>(out_len));
        download_bytes(h_wav.data(), wav_dev.const_memory_span(), h_wav.size() * sizeof(float),
                       exec);
        dev.synchronize(StreamDomain::Compute);
        return h_wav;
    }

    const EmbeddedVoicePreset& resolve_voice(const std::string& requested) const {
        if (!requested.empty() && requested != "auto") {
            auto it = voices.find(requested);
            if (it != voices.end()) { return it->second; }
        }
        auto it = voices.find(cfg.default_voice);
        if (it != voices.end()) { return it->second; }
        return voices.begin()->second;
    }
};

MiniCpmSpeechSynthesizer::MiniCpmSpeechSynthesizer(const artifact::Reader& reader,
                                                   MiniCpmTtsConfig config, std::int32_t device_id)
    : impl_(std::make_unique<Impl>(reader, std::move(config), device_id)) {}

MiniCpmSpeechSynthesizer::~MiniCpmSpeechSynthesizer() = default;

std::vector<std::string> MiniCpmSpeechSynthesizer::available_voices() const {
    return impl_->cfg.voices;
}

std::string MiniCpmSpeechSynthesizer::default_voice() const { return impl_->cfg.default_voice; }

std::size_t MiniCpmSpeechSynthesizer::device_weight_bytes() const noexcept {
    return impl_->weight_slab.size();
}

std::vector<std::uint8_t> MiniCpmSpeechSynthesizer::encode_raw_pcm16(std::span<const float> samples) {
    std::vector<std::uint8_t> out(samples.size() * 2U);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const float clamped = std::clamp(samples[i], -1.0F, 1.0F);
        const auto s16 =
            static_cast<std::int16_t>(std::lrint(static_cast<double>(clamped) * 32767.0));
        out[2U * i]      = static_cast<std::uint8_t>(s16 & 0xFF);
        out[2U * i + 1U] = static_cast<std::uint8_t>((s16 >> 8) & 0xFF);
    }
    return out;
}

std::vector<std::uint8_t> MiniCpmSpeechSynthesizer::encode_wav_pcm16(std::span<const float> samples,
                                                                     std::uint32_t sample_rate) {
    const auto pcm             = encode_raw_pcm16(samples);
    const std::uint32_t data_b = static_cast<std::uint32_t>(pcm.size());
    const std::uint32_t riff_b = 36U + data_b;
    const std::uint32_t byte_r = sample_rate * 2U;

    std::vector<std::uint8_t> wav;
    wav.reserve(44U + pcm.size());
    auto put_str = [&](const char* s) {
        for (int i = 0; i < 4; ++i) { wav.push_back(static_cast<std::uint8_t>(s[i])); }
    };
    auto put_u16 = [&](std::uint16_t v) {
        wav.push_back(static_cast<std::uint8_t>(v & 0xFFU));
        wav.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
    };
    auto put_u32 = [&](std::uint32_t v) {
        wav.push_back(static_cast<std::uint8_t>(v & 0xFFU));
        wav.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
        wav.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
        wav.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
    };

    put_str("RIFF");
    put_u32(riff_b);
    put_str("WAVE");
    put_str("fmt ");
    put_u32(16U); // PCM chunk size
    put_u16(1U);  // AudioFormat = PCM
    put_u16(1U);  // NumChannels = mono
    put_u32(sample_rate);
    put_u32(byte_r);
    put_u16(2U);  // BlockAlign
    put_u16(16U); // BitsPerSample
    put_str("data");
    put_u32(data_b);
    wav.insert(wav.end(), pcm.begin(), pcm.end());
    return wav;
}

model::SpeechSynthesisResult
MiniCpmSpeechSynthesizer::synthesize(const model::SpeechSynthesisRequest& request) {
    std::lock_guard<std::mutex> lk(mu_);
    model::SpeechSynthesisResult res{};
    res.sample_rate = impl_->cfg.sample_rate;
    if (request.text_tokens.empty()) { return res; }

    const auto& vp = impl_->resolve_voice(request.voice);
    const auto codes = impl_->generate_speech_codes(request);
    res.speech_token_count = static_cast<std::uint32_t>(codes.size());
    if (codes.empty()) { return res; }

    const auto mel_gen = impl_->run_flow_inference(codes, vp, {}, request.seed);
    const auto t_mel   = static_cast<std::int32_t>(codes.size() * 2U);
    const auto wav     = impl_->run_hift_vocoder(mel_gen, t_mel, {}, request.seed);

    if (request.format == "pcm16") {
        res.audio_bytes = encode_raw_pcm16(wav);
    } else {
        res.audio_bytes = encode_wav_pcm16(wav, impl_->cfg.sample_rate);
    }
    return res;
}

std::pair<std::vector<float>, std::vector<float>>
MiniCpmSpeechSynthesizer::debug_tts_two_step_logits(
    std::span<const TokenId> text_tokens, std::span<const std::uint16_t> text_hidden_bf16) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto exec     = impl_->dev.view(StreamDomain::Compute);
    const auto H        = static_cast<std::int32_t>(impl_->cfg.hidden_size);
    const auto cond_len = static_cast<std::int32_t>(text_tokens.size() + 2U);
    const auto max_seq  = cond_len + 4;

    const std::size_t layer_kv_bytes =
        align_up(static_cast<std::size_t>(max_seq) * H * sizeof(std::uint16_t), 256U);
    DeviceBuffer kv_buf(impl_->dev.device_id(), layer_kv_bytes * 2U * impl_->cfg.num_hidden_layers);
    DeviceBuffer ws_buf(impl_->dev.device_id(), std::size_t{32} << 20);
    WorkspaceArena ws(ws_buf.span());

    std::vector<Tensor> k_caches(impl_->cfg.num_hidden_layers),
        v_caches(impl_->cfg.num_hidden_layers);
    for (std::uint32_t l = 0; l < impl_->cfg.num_hidden_layers; ++l) {
        k_caches[l] = Tensor(kv_buf.span().subspan(static_cast<std::size_t>(2U * l) * layer_kv_bytes,
                                                   layer_kv_bytes),
                             DType::BF16, {H, max_seq});
        v_caches[l] = Tensor(
            kv_buf.span().subspan(static_cast<std::size_t>(2U * l + 1U) * layer_kv_bytes,
                                  layer_kv_bytes),
            DType::BF16, {H, max_seq});
    }

    Tensor cond_dev = impl_->build_tts_condition_embeds(text_tokens, text_hidden_bf16, ws, exec);
    auto logits0    = impl_->run_tts_llama_step(cond_dev, 0, k_caches, v_caches, ws, exec);
    const std::int32_t tok0 = static_cast<std::int32_t>(
        std::distance(logits0.begin(), std::max_element(logits0.begin(), logits0.end())));

    Tensor tok_dev = ws.alloc_tensor(DType::BF16, {H, 1});
    upload_bytes(tok_dev.memory_span(),
                 impl_->emb_code_bf16.data() + static_cast<std::size_t>(tok0) * H,
                 static_cast<std::size_t>(H) * sizeof(std::uint16_t), exec);
    auto logits1 = impl_->run_tts_llama_step(tok_dev, cond_len, k_caches, v_caches, ws, exec);
    return {std::move(logits0), std::move(logits1)};
}

std::vector<float> MiniCpmSpeechSynthesizer::debug_flow_mel(
    std::span<const std::int32_t> gen_tokens, const std::string& voice,
    std::span<const float> fixed_noise_c_by_t) {
    std::lock_guard<std::mutex> lk(mu_);
    return impl_->run_flow_inference(gen_tokens, impl_->resolve_voice(voice), fixed_noise_c_by_t,
                                     12345ULL);
}

std::vector<float> MiniCpmSpeechSynthesizer::debug_hift_wav(
    std::span<const float> mel_80_by_t, std::int32_t t_mel,
    std::span<const float> override_source_wav) {
    std::lock_guard<std::mutex> lk(mu_);
    return impl_->run_hift_vocoder(mel_80_by_t, t_mel, override_source_wav, 67890ULL);
}

} // namespace ninfer::models::qwen::tts
