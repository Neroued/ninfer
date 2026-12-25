#include <doctest.h>

#include "common/vision/output_pool.h"
#include "glm5next/config.h"
#include "glm5next/context_schema.h"
#include "glm5next/vision/encoder.h"
#include "glm5next/vision/media_cache.h"
#include "glm5next/vision/preprocessor.h"
#include "glm5next/vision/preprocessor_config.h"
#include "glm5next/vision/runner.h"
#include "glm5next/weights.h"
#include "ninfer/ops/weight_preparer.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/comm/collective.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/topology.h"
#include "ninfer/text/tokenizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::glm5next;

constexpr std::string_view kPng28x56 =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAA4CAIAAABhUg/jAAAAMUlEQVR4nO3MMQ0"
    "AAAgDsIlABP5VIAsHXJxNejfT9S5SqVQqlUqlUqlUKpVKpVLpbQELCzjbg/qKGAAAAABJRU5ErkJggg==";

std::shared_ptr<text::Tokenizer> make_glm_test_tokenizer() {
    return std::make_shared<text::Tokenizer>(text::TokenizerResources{
        R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},
        "decoder":{"type":"ByteLevel"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":"a"},"behavior":"Isolated"},
            {"type":"Split","pattern":{"Regex":"b"},"behavior":"Isolated"},
            {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
        "added_tokens":[
            {"id":20,"content":"<|begin_of_image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":21,"content":"<|image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":22,"content":"<|end_of_image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":23,"content":"<|begin_of_video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":24,"content":"<|video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":25,"content":"<|end_of_video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false}
        ]})",
        "{}"});
}

[[nodiscard]] std::uint16_t float_to_bf16_rn(float v) noexcept {
    std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) { return static_cast<std::uint16_t>((u >> 16U) | 0x0040U); }
    u += 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}

[[nodiscard]] float bf16_to_float(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
}

struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) noexcept : state(seed) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z               = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z               = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }

    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11U) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    }
};

struct HostMatrix {
    std::int32_t rows = 0;
    std::int32_t cols = 0;
    std::vector<float> f32; // [rows, cols] row-major for weights: element(r, c) = f32[r * cols + c]
};

struct HostLayerWeights {
    std::vector<float> input_norm;
    std::vector<float> post_attention_norm;
    HostMatrix qkv;
    std::vector<float> qkv_bias;
    std::vector<float> query_norm;
    std::vector<float> key_norm;
    HostMatrix output;
    std::vector<float> output_bias;
    HostMatrix gate_up;
    std::vector<float> gate_up_bias;
    HostMatrix down;
    std::vector<float> down_bias;
};

struct SyntheticVisionFixture {
    VisionConfig cfg{};
    Glm5NextVisionWeights dev_weights{};
    std::vector<DeviceBuffer> storage;

    // Exact BF16-rounded FP32 host copies for CPU reference.
    HostMatrix patch_embedding;
    std::vector<float> patch_embedding_bias;
    std::vector<float> post_norm;
    std::vector<HostLayerWeights> layers;
    HostMatrix downsample;
    std::vector<float> downsample_bias;
    HostMatrix merger_projection;
    std::vector<float> merger_norm_weight;
    std::vector<float> merger_norm_bias;
    HostMatrix merger_gate_up;
    HostMatrix merger_down;

    Tensor make_bf16_vec(std::int32_t device_id, const ExecutionView& exec, SplitMix64& rng,
                         std::int32_t n, float lo, float hi, std::vector<float>& host_out) {
        std::vector<std::uint16_t> bf16(static_cast<std::size_t>(n));
        host_out.resize(static_cast<std::size_t>(n));
        for (std::int32_t i = 0; i < n; ++i) {
            bf16[static_cast<std::size_t>(i)]     = float_to_bf16_rn(rng.uniform(lo, hi));
            host_out[static_cast<std::size_t>(i)] = bf16_to_float(bf16[static_cast<std::size_t>(i)]);
        }
        DeviceBuffer buf(device_id, bf16.size() * sizeof(std::uint16_t));
        copy_bytes(buf.span(),
                   ConstMemorySpan{reinterpret_cast<const std::byte*>(bf16.data()),
                                   bf16.size() * sizeof(std::uint16_t), MemoryKind::Cpu, -1},
                   exec);
        Tensor t(buf.span(), DType::BF16, {n});
        storage.push_back(std::move(buf));
        return t;
    }

    ProjWeight make_bf16_proj(std::int32_t device_id, const ExecutionView& exec, SplitMix64& rng,
                              std::int32_t n, std::int32_t k, float scale, HostMatrix& host_out) {
        const std::size_t count = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        std::vector<std::uint16_t> bf16(count);
        host_out.rows = n;
        host_out.cols = k;
        host_out.f32.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            bf16[i]         = float_to_bf16_rn(rng.uniform(-scale, scale));
            host_out.f32[i] = bf16_to_float(bf16[i]);
        }
        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(n),
                                                 static_cast<std::uint64_t>(k)};
        const auto g        = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
        const auto preparer = ops::make_weight_preparer();
        const artifact::WeightPrepRequest prep_req{g, WeightUsage::LinearMatrix, 0U};
        const auto prep = preparer ? preparer->plan_device_weight(prep_req)
                                   : artifact::WeightPrepPlan{g.bytes, 0U, {}};
        DeviceBuffer buf(device_id,
                         std::max<std::size_t>(g.bytes, static_cast<std::size_t>(prep.total_bytes)));
        copy_bytes(buf.span().subspan(0, g.bytes),
                   ConstMemorySpan{reinterpret_cast<const std::byte*>(bf16.data()), g.bytes,
                                   MemoryKind::Cpu, -1},
                   exec);
        WeightParent parent{g, MemoryKind::Device, device_id, buf.data(), {}};
        if (preparer && prep.meta.storage_tag != 0U) {
            MemorySpan scratch_span{};
            if (prep.scratch_bytes > 0U) {
                scratch_span = storage.emplace_back(device_id, static_cast<std::size_t>(prep.scratch_bytes)).span();
            }
            preparer->prepare_device_weight(parent, prep_req, buf.span(), scratch_span, exec);
            parent.prepared = prep.meta;
        }
        const Weight w = native_weight({g.shape, {{&parent, 0, g.elements}}});
        storage.push_back(std::move(buf));
        return ProjWeight{w, ops::ActivationPolicy::A16Only};
    }

    void init(const DeviceContext& dev, const VisionConfig& vcfg, std::uint64_t seed,
              float weight_scale = 0.08F, float bias_scale = 0.15F) {
        cfg                 = vcfg;
        const auto dev_id   = dev.device_id();
        const auto exec     = dev.compute_view();
        SplitMix64 rng(seed);
        const auto H  = static_cast<std::int32_t>(cfg.hidden);
        const auto D  = static_cast<std::int32_t>(cfg.head_dim());
        const auto I  = static_cast<std::int32_t>(cfg.intermediate);
        const auto PW = static_cast<std::int32_t>(cfg.patch_width());
        const auto MW = static_cast<std::int32_t>(cfg.merge_width());
        const auto OH = static_cast<std::int32_t>(cfg.output_hidden);
        const auto MI = static_cast<std::int32_t>(cfg.merger_intermediate);

        const auto scaled = [weight_scale](std::int32_t k) {
            return weight_scale * std::sqrt(256.0F / static_cast<float>(k));
        };

        dev_weights.patch_embedding =
            make_bf16_proj(dev_id, exec, rng, H, PW, scaled(PW), patch_embedding);
        dev_weights.patch_embedding_bias =
            make_bf16_vec(dev_id, exec, rng, H, -bias_scale, bias_scale, patch_embedding_bias);
        dev_weights.post_norm = make_bf16_vec(dev_id, exec, rng, H, 0.75F, 1.25F, post_norm);

        dev_weights.layers.resize(cfg.depth);
        layers.resize(cfg.depth);
        for (std::uint32_t l = 0; l < cfg.depth; ++l) {
            auto& dl = dev_weights.layers[l];
            auto& hl = layers[l];
            dl.input_norm = make_bf16_vec(dev_id, exec, rng, H, 0.75F, 1.25F, hl.input_norm);
            dl.post_attention_norm =
                make_bf16_vec(dev_id, exec, rng, H, 0.75F, 1.25F, hl.post_attention_norm);
            dl.qkv      = make_bf16_proj(dev_id, exec, rng, 3 * H, H, scaled(H), hl.qkv);
            dl.qkv_bias = make_bf16_vec(dev_id, exec, rng, 3 * H, -bias_scale, bias_scale,
                                        hl.qkv_bias);
            dl.query_norm = make_bf16_vec(dev_id, exec, rng, D, 0.75F, 1.25F, hl.query_norm);
            dl.key_norm   = make_bf16_vec(dev_id, exec, rng, D, 0.75F, 1.25F, hl.key_norm);
            dl.output     = make_bf16_proj(dev_id, exec, rng, H, H, scaled(H), hl.output);
            dl.output_bias =
                make_bf16_vec(dev_id, exec, rng, H, -bias_scale, bias_scale, hl.output_bias);
            dl.mlp.gate_up =
                make_bf16_proj(dev_id, exec, rng, 2 * I, H, scaled(H), hl.gate_up);
            dl.gate_up_bias = make_bf16_vec(dev_id, exec, rng, 2 * I, -bias_scale, bias_scale,
                                            hl.gate_up_bias);
            dl.mlp.down = make_bf16_proj(dev_id, exec, rng, H, I, scaled(I), hl.down);
            dl.down_bias =
                make_bf16_vec(dev_id, exec, rng, H, -bias_scale, bias_scale, hl.down_bias);
        }

        dev_weights.downsample =
            make_bf16_proj(dev_id, exec, rng, OH, MW, scaled(MW), downsample);
        dev_weights.downsample_bias =
            make_bf16_vec(dev_id, exec, rng, OH, -bias_scale, bias_scale, downsample_bias);
        dev_weights.merger_projection =
            make_bf16_proj(dev_id, exec, rng, OH, OH, scaled(OH), merger_projection);
        dev_weights.merger_norm_weight =
            make_bf16_vec(dev_id, exec, rng, OH, 0.75F, 1.25F, merger_norm_weight);
        dev_weights.merger_norm_bias =
            make_bf16_vec(dev_id, exec, rng, OH, -bias_scale, bias_scale, merger_norm_bias);
        dev_weights.merger.gate_up =
            make_bf16_proj(dev_id, exec, rng, 2 * MI, OH, scaled(OH), merger_gate_up);
        dev_weights.merger.down =
            make_bf16_proj(dev_id, exec, rng, OH, MI, scaled(MI), merger_down);
        dev.synchronize(StreamDomain::Compute);
    }
};

// Independent FP32 CPU mathematical reference for GLM5Next Vision.
// Activations are column-major [rows, cols]: elem(r, t) = data[t * rows + r].
void cpu_linear(const std::vector<float>& x, std::int32_t k, std::int32_t tokens,
                const HostMatrix& w, const std::vector<float>* bias, std::vector<float>& out) {
    const std::int32_t n = w.rows;
    out.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(tokens), 0.0F);
    for (std::int32_t t = 0; t < tokens; ++t) {
        const float* xt = x.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(k);
        float* ot       = out.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(n);
        for (std::int32_t r = 0; r < n; ++r) {
            const float* wr = w.f32.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
            double acc      = bias ? static_cast<double>((*bias)[static_cast<std::size_t>(r)]) : 0.0;
            for (std::int32_t c = 0; c < k; ++c) {
                acc += static_cast<double>(wr[c]) * static_cast<double>(xt[c]);
            }
            ot[r] = static_cast<float>(acc);
        }
    }
}

void cpu_rmsnorm(const std::vector<float>& x, std::int32_t d, std::int32_t tokens,
                 const std::vector<float>& gamma, float eps, std::vector<float>& out) {
    out.resize(x.size());
    for (std::int32_t t = 0; t < tokens; ++t) {
        const float* xt = x.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
        float* ot       = out.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
        double ss       = 0.0;
        for (std::int32_t i = 0; i < d; ++i) { ss += static_cast<double>(xt[i]) * xt[i]; }
        const float inv = 1.0F / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + eps);
        for (std::int32_t i = 0; i < d; ++i) { ot[i] = xt[i] * inv * gamma[static_cast<std::size_t>(i)]; }
    }
}

void cpu_layer_norm(const std::vector<float>& x, std::int32_t d, std::int32_t tokens,
                    const std::vector<float>& weight, const std::vector<float>& bias, float eps,
                    std::vector<float>& out) {
    out.resize(x.size());
    for (std::int32_t t = 0; t < tokens; ++t) {
        const float* xt = x.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
        float* ot       = out.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
        double sum      = 0.0;
        for (std::int32_t i = 0; i < d; ++i) { sum += static_cast<double>(xt[i]); }
        const double mean = sum / static_cast<double>(d);
        double var        = 0.0;
        for (std::int32_t i = 0; i < d; ++i) {
            const double diff = static_cast<double>(xt[i]) - mean;
            var += diff * diff;
        }
        const double inv = 1.0 / std::sqrt(var / static_cast<double>(d) + static_cast<double>(eps));
        for (std::int32_t i = 0; i < d; ++i) {
            const double v = (static_cast<double>(xt[i]) - mean) * inv;
            ot[i]          = static_cast<float>(
                v * static_cast<double>(weight[static_cast<std::size_t>(i)]) +
                static_cast<double>(bias[static_cast<std::size_t>(i)]));
        }
    }
}

void cpu_rmsnorm_rope_2d(std::vector<float>& q, std::vector<float>& k,
                         const std::vector<float>& qw, const std::vector<float>& kw,
                         const std::vector<std::int32_t>& positions, std::int32_t d_head,
                         std::int32_t n_heads, std::int32_t tokens, float eps, float theta,
                         bool swap_axes = false) {
    const std::int32_t half_r     = d_head / 2;
    const std::int32_t half_pairs = half_r / 2;
    auto apply_one = [&](std::vector<float>& buf, const std::vector<float>& w) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::int32_t pos0 = positions[static_cast<std::size_t>(t)];
            const std::int32_t pos1 = positions[static_cast<std::size_t>(tokens + t)];
            for (std::int32_t h = 0; h < n_heads; ++h) {
                float* ptr = buf.data() +
                             (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                              static_cast<std::size_t>(h)) *
                                 static_cast<std::size_t>(d_head);
                double ss = 0.0;
                for (std::int32_t i = 0; i < d_head; ++i) {
                    ss += static_cast<double>(ptr[i]) * ptr[i];
                }
                const float inv =
                    1.0F / std::sqrt(static_cast<float>(ss / static_cast<double>(d_head)) + eps);
                for (std::int32_t i = 0; i < d_head; ++i) {
                    ptr[i] = ptr[i] * inv * w[static_cast<std::size_t>(i)];
                }
                for (std::int32_t pair = 0; pair < half_r; ++pair) {
                    const bool second         = pair >= half_pairs;
                    const std::int32_t lp     = second ? (pair - half_pairs) : pair;
                    const std::int32_t coord  = swap_axes ? (second ? pos0 : pos1)
                                                          : (second ? pos1 : pos0);
                    const double freq         = std::pow(static_cast<double>(theta),
                                                         -static_cast<double>(lp) /
                                                             static_cast<double>(half_pairs));
                    const double angle        = static_cast<double>(coord) * freq;
                    const float cs            = static_cast<float>(std::cos(angle));
                    const float sn            = static_cast<float>(std::sin(angle));
                    const float x0            = ptr[pair];
                    const float x1            = ptr[pair + half_r];
                    ptr[pair]                 = x0 * cs - x1 * sn;
                    ptr[pair + half_r]        = x1 * cs + x0 * sn;
                }
            }
        }
    };
    apply_one(q, qw);
    apply_one(k, kw);
}

void cpu_packed_attention(const std::vector<float>& q, const std::vector<float>& k,
                          const std::vector<float>& v,
                          const std::vector<std::int32_t>& cu_seqlens, std::int32_t d_head,
                          std::int32_t n_heads, std::vector<float>& out) {
    out.assign(q.size(), 0.0F);
    const double scale = 1.0 / std::sqrt(static_cast<double>(d_head));
    for (std::size_t seg = 0; seg + 1U < cu_seqlens.size(); ++seg) {
        const std::int32_t s0 = cu_seqlens[seg];
        const std::int32_t s1 = cu_seqlens[seg + 1U];
        const std::int32_t sl = s1 - s0;
        std::vector<double> scores(static_cast<std::size_t>(sl));
        for (std::int32_t h = 0; h < n_heads; ++h) {
            for (std::int32_t qi = s0; qi < s1; ++qi) {
                const float* qp = q.data() +
                                  (static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_heads) +
                                   static_cast<std::size_t>(h)) *
                                      static_cast<std::size_t>(d_head);
                double max_s = -std::numeric_limits<double>::infinity();
                for (std::int32_t ki = s0; ki < s1; ++ki) {
                    const float* kp =
                        k.data() +
                        (static_cast<std::size_t>(ki) * static_cast<std::size_t>(n_heads) +
                         static_cast<std::size_t>(h)) *
                            static_cast<std::size_t>(d_head);
                    double dot = 0.0;
                    for (std::int32_t d = 0; d < d_head; ++d) {
                        dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                    }
                    scores[static_cast<std::size_t>(ki - s0)] = dot * scale;
                    max_s = std::max(max_s, scores[static_cast<std::size_t>(ki - s0)]);
                }
                double denom = 0.0;
                for (std::int32_t j = 0; j < sl; ++j) {
                    scores[static_cast<std::size_t>(j)] =
                        std::exp(scores[static_cast<std::size_t>(j)] - max_s);
                    denom += scores[static_cast<std::size_t>(j)];
                }
                float* op = out.data() +
                            (static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_heads) +
                             static_cast<std::size_t>(h)) *
                                static_cast<std::size_t>(d_head);
                for (std::int32_t d = 0; d < d_head; ++d) {
                    double acc = 0.0;
                    for (std::int32_t ki = s0; ki < s1; ++ki) {
                        const float* vp =
                            v.data() +
                            (static_cast<std::size_t>(ki) * static_cast<std::size_t>(n_heads) +
                             static_cast<std::size_t>(h)) *
                                static_cast<std::size_t>(d_head);
                        acc += (scores[static_cast<std::size_t>(ki - s0)] / denom) *
                               static_cast<double>(vp[d]);
                    }
                    op[d] = static_cast<float>(acc);
                }
            }
        }
    }
}

void cpu_linear_swiglu(const std::vector<float>& x, std::int32_t k, std::int32_t tokens,
                       const HostMatrix& gate_up, const std::vector<float>* bias, float clamp_limit,
                       std::vector<float>& out) {
    std::vector<float> gu;
    cpu_linear(x, k, tokens, gate_up, bias, gu);
    const std::int32_t half_n = gate_up.rows / 2;
    out.resize(static_cast<std::size_t>(half_n) * static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        const float* gt = gu.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(gate_up.rows);
        float* ot       = out.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(half_n);
        for (std::int32_t r = 0; r < half_n; ++r) {
            float g = gt[r];
            float u = gt[half_n + r];
            if (clamp_limit > 0.0F) {
                g = std::min(g, clamp_limit);
                u = std::clamp(u, -clamp_limit, clamp_limit);
            }
            const float silu = g / (1.0F + std::exp(-g));
            ot[r]            = silu * u;
        }
    }
}

std::vector<float> reference_glm5next_vision_encode(const SyntheticVisionFixture& fx,
                                                    const vision::GlmVisionEncoderBatch& batch,
                                                    bool swap_axes = false) {
    const auto& c       = fx.cfg;
    const auto n        = static_cast<std::int32_t>(batch.patches);
    const auto f        = static_cast<std::int32_t>(batch.features);
    const auto H        = static_cast<std::int32_t>(c.hidden);
    const auto I        = static_cast<std::int32_t>(c.intermediate);
    const auto PW       = static_cast<std::int32_t>(c.patch_width());
    const auto MW       = static_cast<std::int32_t>(c.merge_width());
    const auto OH       = static_cast<std::int32_t>(c.output_hidden);
    const auto MI       = static_cast<std::int32_t>(c.merger_intermediate);
    const auto n_heads  = static_cast<std::int32_t>(c.heads);
    const auto d_head   = static_cast<std::int32_t>(c.head_dim());

    // Flatten BF16 patch spans into FP32 [PW, n].
    std::vector<float> patches;
    patches.reserve(static_cast<std::size_t>(PW) * static_cast<std::size_t>(n));
    for (const auto& sp : batch.patch_spans) {
        const auto* ptr = reinterpret_cast<const std::uint16_t*>(sp.data);
        const std::size_t cnt = sp.bytes / sizeof(std::uint16_t);
        for (std::size_t i = 0; i < cnt; ++i) { patches.push_back(bf16_to_float(ptr[i])); }
    }

    std::vector<float> x, norm, y, qkv_all, q, k, v, attended, mid;
    cpu_linear(patches, PW, n, fx.patch_embedding, &fx.patch_embedding_bias, x);
    cpu_rmsnorm(x, H, n, fx.layers.front().input_norm, c.norm_epsilon, norm);

    for (std::size_t l = 0; l < fx.layers.size(); ++l) {
        const auto& layer = fx.layers[l];
        cpu_linear(norm, H, n, layer.qkv, &layer.qkv_bias, qkv_all);
        q.resize(static_cast<std::size_t>(H) * static_cast<std::size_t>(n));
        k.resize(static_cast<std::size_t>(H) * static_cast<std::size_t>(n));
        v.resize(static_cast<std::size_t>(H) * static_cast<std::size_t>(n));
        for (std::int32_t t = 0; t < n; ++t) {
            const float* src = qkv_all.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(3 * H);
            std::copy_n(src, H, q.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(H));
            std::copy_n(src + H, H, k.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(H));
            std::copy_n(src + 2 * H, H, v.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(H));
        }
        cpu_rmsnorm_rope_2d(q, k, layer.query_norm, layer.key_norm, batch.positions, d_head,
                            n_heads, n, c.norm_epsilon, 10000.0F, swap_axes);
        cpu_packed_attention(q, k, v, batch.cu_seqlens, d_head, n_heads, attended);
        cpu_linear(attended, H, n, layer.output, &layer.output_bias, norm);
        for (std::size_t idx = 0; idx < x.size(); ++idx) { x[idx] += norm[idx]; }
        cpu_rmsnorm(x, H, n, layer.post_attention_norm, c.norm_epsilon, y);

        cpu_linear_swiglu(y, H, n, layer.gate_up, &layer.gate_up_bias, c.swiglu_limit, mid);
        cpu_linear(mid, I, n, layer.down, &layer.down_bias, y);
        for (std::size_t idx = 0; idx < x.size(); ++idx) { x[idx] += y[idx]; }
        const auto& next_gamma =
            (l + 1U < fx.layers.size()) ? fx.layers[l + 1U].input_norm : fx.post_norm;
        cpu_rmsnorm(x, H, n, next_gamma, c.norm_epsilon, norm);
    }

    // Spatial Merge & Merger MLP
    std::vector<float> first, second, out;
    cpu_linear(norm, MW, f, fx.downsample, &fx.downsample_bias, first);
    cpu_linear(first, OH, f, fx.merger_projection, nullptr, second);
    cpu_layer_norm(second, OH, f, fx.merger_norm_weight, fx.merger_norm_bias, c.norm_epsilon, first);
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    for (float& val : first) {
        val = static_cast<float>(0.5 * static_cast<double>(val) *
                                 (1.0 + std::erf(static_cast<double>(val) * kInvSqrt2)));
    }
    cpu_linear_swiglu(first, OH, f, fx.merger_gate_up, nullptr, c.swiglu_limit, mid);
    cpu_linear(mid, MI, f, fx.merger_down, nullptr, out);
    return out;
}

struct ErrorMetrics {
    double cos_sim  = 0.0;
    float max_abs   = 0.0F;
    double mean_abs = 0.0;
    bool all_finite = true;
};

ErrorMetrics compare_bf16_to_f32(const std::vector<std::uint16_t>& gpu_bf16,
                                 const std::vector<float>& ref_f32) {
    REQUIRE(gpu_bf16.size() == ref_f32.size());
    double dot = 0.0, na = 0.0, nb = 0.0, sum_abs = 0.0;
    float max_abs = 0.0F;
    bool finite   = true;
    for (std::size_t i = 0; i < ref_f32.size(); ++i) {
        const float g = bf16_to_float(gpu_bf16[i]);
        const float r = ref_f32[i];
        if (!std::isfinite(g) || !std::isfinite(r)) { finite = false; }
        const float d = std::fabs(g - r);
        max_abs       = std::max(max_abs, d);
        sum_abs += static_cast<double>(d);
        dot += static_cast<double>(g) * static_cast<double>(r);
        na += static_cast<double>(g) * static_cast<double>(g);
        nb += static_cast<double>(r) * static_cast<double>(r);
    }
    const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return {cos, max_abs, sum_abs / static_cast<double>(ref_f32.size()), finite};
}

std::vector<std::uint16_t> readback_bf16(const DeviceContext& dev, const Tensor& t) {
    dev.synchronize(StreamDomain::Compute);
    std::vector<std::uint16_t> host(static_cast<std::size_t>(t.numel()));
    copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(host.data()),
                          host.size() * sizeof(std::uint16_t), MemoryKind::Cpu, -1},
               t.const_memory_span(), dev.compute_view());
    dev.synchronize(StreamDomain::Compute);
    return host;
}

std::vector<std::int32_t> readback_i32(const DeviceContext& dev, const Tensor& t) {
    dev.synchronize(StreamDomain::Compute);
    std::vector<std::int32_t> host(static_cast<std::size_t>(t.numel()));
    copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(host.data()),
                          host.size() * sizeof(std::int32_t), MemoryKind::Cpu, -1},
               t.const_memory_span(), dev.compute_view());
    dev.synchronize(StreamDomain::Compute);
    return host;
}

vision::PreparedVisionItem make_synthetic_item(std::int32_t temporal, std::int32_t height,
                                               std::int32_t width, const VisionConfig& cfg,
                                               std::uint64_t seed, float amp = 1.0F) {
    vision::PreparedVisionItem item{};
    item.modality           = temporal > 1 ? vision::MediaModality::Video : vision::MediaModality::Image;
    item.grid               = {temporal, height, width};
    item.content_size       = {height * static_cast<int>(cfg.patch_size),
                               width * static_cast<int>(cfg.patch_size)};
    item.patch_count        = item.grid.total_patches();
    item.feature_count      = item.patch_count / (cfg.merge_size * cfg.merge_size);
    item.features_per_patch = static_cast<std::uint32_t>(cfg.patch_width());
    item.patches_bf16.resize(static_cast<std::size_t>(item.patch_count) * item.features_per_patch);
    SplitMix64 rng(seed);
    for (auto& v : item.patches_bf16) { v = float_to_bf16_rn(rng.uniform(-amp, amp)); }
    return item;
}

vision::GlmVisionEncoderBatch combine_unit_batches(
    std::span<const vision::GlmVisionEncoderBatch> parts) {
    vision::GlmVisionEncoderBatch out{};
    out.cu_seqlens.push_back(0);
    std::vector<std::int32_t> all_y;
    std::vector<std::int32_t> all_x;
    for (const auto& p : parts) {
        out.patch_spans.insert(out.patch_spans.end(), p.patch_spans.begin(), p.patch_spans.end());
        all_y.insert(all_y.end(), p.positions.begin(), p.positions.begin() + p.patches);
        all_x.insert(all_x.end(), p.positions.begin() + p.patches, p.positions.end());
        out.patches += p.patches;
        out.features += p.features;
        out.cu_seqlens.push_back(static_cast<std::int32_t>(out.patches));
    }
    out.positions.reserve(all_y.size() + all_x.size());
    out.positions.insert(out.positions.end(), all_y.begin(), all_y.end());
    out.positions.insert(out.positions.end(), all_x.begin(), all_x.end());
    return out;
}

class RecordingCollectiveGroup final : public comm::CollectiveGroup {
public:
    RecordingCollectiveGroup(model::GroupId gid, std::uint32_t rank, std::uint32_t size)
        : gid_(gid), rank_(rank), size_(size) {}

    [[nodiscard]] std::string_view backend_name() const noexcept override { return "recording"; }
    [[nodiscard]] model::GroupId group_id() const noexcept override { return gid_; }
    [[nodiscard]] std::uint32_t rank() const noexcept override { return rank_; }
    [[nodiscard]] std::uint32_t size() const noexcept override { return size_; }
    [[nodiscard]] StreamDomain stream_domain() const noexcept override { return StreamDomain::Compute; }
    [[nodiscard]] Locality locality() const noexcept override { return Locality{}; }
    [[nodiscard]] model::GroupFabricProfile fabric_profile() const noexcept override {
        return model::GroupFabricProfile::Unknown;
    }
    [[nodiscard]] comm::SymmetricWindowHandle register_window(MemorySpan) override { return {}; }
    void unregister_window(comm::SymmetricWindowHandle) noexcept override {}
    void enqueue(const comm::CollectiveCall& call, ConstMemorySpan src, MemorySpan dst,
                 const ExecutionView*, comm::CommExecutionHint) override {
        calls.push_back(call);
        if (src.data != dst.data && src.bytes > 0) {
            throw std::logic_error("RecordingCollectiveGroup expects in-place broadcast");
        }
    }
    void exchange(std::span<const comm::PeerTransfer>, const ExecutionView*,
                  comm::CommExecutionHint) override {}
    void variable_all_to_all(const comm::DeviceVarlenAllToAll&, const ExecutionView*,
                             comm::CommExecutionHint) override {}

    std::vector<comm::CollectiveCall> calls;

private:
    model::GroupId gid_;
    std::uint32_t rank_;
    std::uint32_t size_;
};

} // namespace

TEST_CASE("Glm5NextVisionEncoder matches FP32 reference on equal-length multi-frame segments (D64 axial64 fast path)") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    // Real GLM5Next head geometry (heads=16, head_dim=64, H=1024, PW=1176) hitting
    // rmsnorm_rope_axial64_kernel and equal-segment packed_attention fast path.
    VisionConfig cfg{};
    cfg.depth               = 2;
    cfg.hidden              = 1024;
    cfg.heads               = 16;
    cfg.intermediate        = 1536;
    cfg.channels            = 3;
    cfg.patch_size          = 14;
    cfg.temporal_patch_size = 2;
    cfg.merge_size          = 2;
    cfg.output_hidden       = 1024;
    cfg.merger_intermediate = 1536;
    cfg.norm_epsilon        = 1.0e-5F;
    cfg.swiglu_limit        = 7.0F;

    SyntheticVisionFixture fx;
    fx.init(dev, cfg, /*seed=*/0x51A1001ULL);

    // Non-square 4x6 patches x 2 equal frames -> 48 patches, 12 merged features.
    const auto item = make_synthetic_item(/*temporal=*/2, /*height=*/4, /*width=*/6, cfg,
                                          /*seed=*/0x9911ULL);
    const auto b0    = vision::build_glm_unit_encoder_batch(item, 0U, cfg.merge_size);
    const auto b1    = vision::build_glm_unit_encoder_batch(item, 1U, cfg.merge_size);
    const std::array<vision::GlmVisionEncoderBatch, 2> parts{b0, b1};
    const auto batch = combine_unit_batches(parts);
    REQUIRE(batch.patches == 48U);
    REQUIRE(batch.features == 12U);
    REQUIRE(batch.cu_seqlens == std::vector<std::int32_t>{0, 24, 48});

    Glm5NextVisionEncoder encoder(cfg, fx.dev_weights);
    const std::size_t ws_bytes = encoder.workspace_bytes(batch.features);
    REQUIRE(ws_bytes > 0U);

    DeviceBuffer ws_buf(dev.device_id(), ws_bytes);
    WorkspaceArena ws(ws_buf.span());
    DeviceBuffer out_buf(dev.device_id(),
                         static_cast<std::size_t>(cfg.output_hidden) * batch.features * 2U);
    Tensor out(out_buf.span(), DType::BF16,
               {static_cast<std::int32_t>(cfg.output_hidden),
                static_cast<std::int32_t>(batch.features)});

    // Single-slot packed staging upload.
    const std::size_t full_slot = encoder.staging_bytes(batch.patches, 2U);
    GlmVisionStagingRing full_ring(dev, full_slot);
    encoder.encode(batch, out, ws, full_ring, exec);
    const auto gpu_full = readback_bf16(dev, out);

    // Chunked streaming upload (slot smaller than single patch tensor) must produce bit-identical output.
    GlmVisionStagingRing small_ring(dev, 4096U);
    ws.reset();
    encoder.encode(batch, out, ws, small_ring, exec);
    const auto gpu_chunked = readback_bf16(dev, out);
    CHECK(gpu_full == gpu_chunked);

    // Exact FP32 reference check.
    const auto ref = reference_glm5next_vision_encode(fx, batch, /*swap_axes=*/false);
    const auto m   = compare_bf16_to_f32(gpu_full, ref);
    MESSAGE("Equal-segment D64 H=1024 PW=1176: CosSim=", m.cos_sim, " MaxAbs=", m.max_abs,
            " MeanAbs=", m.mean_abs);
    CHECK(m.all_finite);
    CHECK(m.cos_sim >= 0.9999);
    CHECK(m.max_abs <= 0.05F);

    // Verify 2D RoPE coordinate order is genuinely sensitive (swapped axes must diverge).
    const auto ref_swapped = reference_glm5next_vision_encode(fx, batch, /*swap_axes=*/true);
    const auto m_swapped   = compare_bf16_to_f32(gpu_full, ref_swapped);
    CHECK(m_swapped.cos_sim < m.cos_sim);
}

TEST_CASE("Glm5NextVisionEncoder handles unequal variable segments, active SwiGLU clamping, and zero cross-segment leakage") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    // heads=4, head_dim=64 -> hq+hk = 8 (% 8 == 0) hits rmsnorm_rope_axial64_kernel.
    // Aggressive swiglu_limit=1.25F with elevated bias/weight scales guarantees clamping fires.
    VisionConfig cfg{};
    cfg.depth               = 2;
    cfg.hidden              = 256;
    cfg.heads               = 4;
    cfg.intermediate        = 512;
    cfg.channels            = 3;
    cfg.patch_size          = 8;
    cfg.temporal_patch_size = 2;
    cfg.merge_size          = 2;
    cfg.output_hidden       = 512;
    cfg.merger_intermediate = 512;
    cfg.norm_epsilon        = 1.0e-5F;
    cfg.swiglu_limit        = 1.25F;

    SyntheticVisionFixture fx;
    fx.init(dev, cfg, /*seed=*/0xABCD1234ULL, /*weight_scale=*/0.28F, /*bias_scale=*/0.6F);

    // Three images of distinct non-square resolutions in one packed batch:
    // seg 0: 4x2 = 8 patches (2 features)
    // seg 1: 2x6 = 12 patches (3 features)
    // seg 2: 4x4 = 16 patches (4 features)
    auto item0 = make_synthetic_item(1, 4, 2, cfg, 0x101ULL, 1.5F);
    auto item1 = make_synthetic_item(1, 2, 6, cfg, 0x202ULL, 1.5F);
    auto item2 = make_synthetic_item(1, 4, 4, cfg, 0x303ULL, 1.5F);

    const auto b0    = vision::build_glm_unit_encoder_batch(item0, 0U, cfg.merge_size);
    const auto b1    = vision::build_glm_unit_encoder_batch(item1, 0U, cfg.merge_size);
    const auto b2    = vision::build_glm_unit_encoder_batch(item2, 0U, cfg.merge_size);
    const std::array<vision::GlmVisionEncoderBatch, 3> parts{b0, b1, b2};
    const auto batch = combine_unit_batches(parts);
    REQUIRE(batch.patches == 36U);
    REQUIRE(batch.features == 9U);
    REQUIRE(batch.cu_seqlens == std::vector<std::int32_t>{0, 8, 20, 36});

    Glm5NextVisionEncoder encoder(cfg, fx.dev_weights);
    DeviceBuffer ws_buf(dev.device_id(), encoder.workspace_bytes(batch.features));
    WorkspaceArena ws(ws_buf.span());
    DeviceBuffer out_buf(dev.device_id(),
                         static_cast<std::size_t>(cfg.output_hidden) * batch.features * 2U);
    Tensor out(out_buf.span(), DType::BF16,
               {static_cast<std::int32_t>(cfg.output_hidden),
                static_cast<std::int32_t>(batch.features)});
    GlmVisionStagingRing ring(dev, encoder.staging_bytes(batch.patches, 3U));

    encoder.encode(batch, out, ws, ring, exec);
    const auto gpu = readback_bf16(dev, out);

    const auto ref = reference_glm5next_vision_encode(fx, batch, /*swap_axes=*/false);
    const auto m   = compare_bf16_to_f32(gpu, ref);
    MESSAGE("Varlen segments + SwiGLU clamp: CosSim=", m.cos_sim, " MaxAbs=", m.max_abs,
            " MeanAbs=", m.mean_abs);
    CHECK(m.all_finite);
    CHECK(m.cos_sim >= 0.999);
    CHECK(m.max_abs <= 0.15F);

    // 1) Confirm SwiGLU clamping actively changed results vs unclamped (limit=0).
    VisionConfig unclamped_cfg = cfg;
    unclamped_cfg.swiglu_limit = 0.0F;
    Glm5NextVisionEncoder unclamped_encoder(unclamped_cfg, fx.dev_weights);
    ws.reset();
    unclamped_encoder.encode(batch, out, ws, ring, exec);
    const auto gpu_unclamped = readback_bf16(dev, out);
    const auto m_diff        = compare_bf16_to_f32(gpu_unclamped, ref);
    CHECK(m_diff.max_abs > 0.25F);

    // 2) Confirm zero cross-segment attention leakage: perturb segment 2 patches and check
    //    segments 0 and 1 outputs are unchanged within BF16 rounding (even identical for exact GEMM).
    auto item2_perturbed = make_synthetic_item(1, 4, 4, cfg, 0x999999ULL, 2.0F);
    const auto b2_pert   = vision::build_glm_unit_encoder_batch(item2_perturbed, 0U, cfg.merge_size);
    const std::array<vision::GlmVisionEncoderBatch, 3> parts_pert{b0, b1, b2_pert};
    const auto batch_pert = combine_unit_batches(parts_pert);
    ws.reset();
    encoder.encode(batch_pert, out, ws, ring, exec);
    const auto gpu_pert = readback_bf16(dev, out);

    const std::size_t seg01_elems = static_cast<std::size_t>(cfg.output_hidden) * 5U;
    std::vector<std::uint16_t> orig_seg01(gpu.begin(), gpu.begin() + seg01_elems);
    std::vector<float> pert_seg01_f32(seg01_elems);
    for (std::size_t i = 0; i < seg01_elems; ++i) { pert_seg01_f32[i] = bf16_to_float(gpu_pert[i]); }
    const auto m_iso = compare_bf16_to_f32(orig_seg01, pert_seg01_f32);
    CHECK(m_iso.cos_sim >= 0.99999);
    CHECK(m_iso.max_abs <= 1.0e-4F);

    // 3) Confirm 2D RoPE coordinate order (y then x, axis-major) vs swapped axes diverges strongly.
    const auto ref_swapped = reference_glm5next_vision_encode(fx, batch, /*swap_axes=*/true);
    const auto m_swapped   = compare_bf16_to_f32(gpu, ref_swapped);
    CHECK(m_swapped.cos_sim < 0.995);

    // 4) Contract error checks.
    vision::GlmVisionEncoderBatch bad_empty{};
    CHECK_THROWS_AS(encoder.encode(bad_empty, out, ws, ring, exec), std::invalid_argument);
    auto bad_cu          = batch;
    bad_cu.cu_seqlens[2] = bad_cu.cu_seqlens[1];
    CHECK_THROWS_AS(encoder.encode(bad_cu, out, ws, ring, exec), std::invalid_argument);
    auto bad_pos = batch;
    bad_pos.positions.pop_back();
    CHECK_THROWS_AS(encoder.encode(bad_pos, out, ws, ring, exec), std::invalid_argument);

    // Output overlapping active free tail of workspace must be rejected.
    ws.reset();
    Tensor overlap_out(ws_buf.span().subspan(256U, out.bytes()), DType::BF16,
                       {static_cast<std::int32_t>(cfg.output_hidden),
                        static_cast<std::int32_t>(batch.features)});
    CHECK_THROWS_AS(encoder.encode(batch, overlap_out, ws, ring, exec), std::invalid_argument);
}

TEST_CASE("Glm5NextVisionRunner cache miss/hit, prompt-at-0 history skip, broadcast groups, PP receiver, and preprocessor integration") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    Glm5NextConfig model_cfg{};
    model_cfg.text.hidden_size = 512;
    VisionConfig vcfg{};
    vcfg.depth               = 1;
    vcfg.hidden              = 256;
    vcfg.heads               = 4;
    vcfg.intermediate        = 512;
    vcfg.channels            = 3;
    vcfg.patch_size          = 14;
    vcfg.temporal_patch_size = 2;
    vcfg.merge_size          = 2;
    vcfg.output_hidden       = 512;
    vcfg.merger_intermediate = 512;
    vcfg.norm_epsilon        = 1.0e-5F;
    vcfg.swiglu_limit        = 7.0F;
    model_cfg.vision         = vcfg;

    // Configure processor to match small PNG 28x56 (2x4 patches = 8 patches = 2 features).
    model_cfg.vision_processor.image.patch_size          = 14;
    model_cfg.vision_processor.image.temporal_patch_size = 2;
    model_cfg.vision_processor.image.merge_size          = 2;
    model_cfg.vision_processor.image.patch_expand_factor = 1;
    model_cfg.vision_processor.image.min_tokens          = 1;
    model_cfg.vision_processor.image.max_tokens          = 64;
    model_cfg.vision_processor.video                     = model_cfg.vision_processor.image;

    SyntheticVisionFixture fx;
    fx.init(dev, vcfg, /*seed=*/0x7777ULL);

    Glm5NextWeights weights{};
    weights.vision = fx.dev_weights;

    const std::size_t bpf        = static_cast<std::size_t>(model_cfg.text.hidden_size) * 2U;
    const std::uint32_t blk_feat = 4U;
    const std::uint32_t n_blocks = 16U;
    const std::size_t blk_bytes  = ((bpf * blk_feat + 255U) & ~std::size_t{255U});
    DeviceBuffer pool_dev(dev.device_id(), blk_bytes * n_blocks);
    models::vision::VisionOutputPool pool({bpf, blk_feat, n_blocks}, pool_dev.span());

    GlmVisionStagingRing ring(dev, 256U << 10);
    vision::GlmVisionItemStore store;

    // 1. Verify make_glm5next_multimodal_preprocessor -> expand -> materialize -> Runner end-to-end.
    {
        Glm5NextContextLayout dummy_ctx{};
        dummy_ctx.compiled.block_tokens = 64U;

        // Missing vision config must fail fast.
        Glm5NextConfig no_vis = model_cfg;
        no_vis.vision.reset();
        CHECK_THROWS_AS(static_cast<void>(make_glm5next_multimodal_preprocessor(
                            no_vis, dummy_ctx, make_glm_test_tokenizer(), store, 1U << 20, 64U, &pool)),
                        std::invalid_argument);

        auto preproc = make_glm5next_multimodal_preprocessor(
            model_cfg, dummy_ctx, make_glm_test_tokenizer(), store, 1U << 20, 64U, &pool);

        model::MediaInput media_in{"image", std::string(kPng28x56), {}};
        model::MultimodalExpandInput exp_in{};
        exp_in.rendered_prompt = "a<|begin_of_image|><|image|><|end_of_image|>b";
        exp_in.media           = std::span(&media_in, 1);
        const auto expanded    = preproc->expand(exp_in);
        REQUIRE(expanded.slices.size() == 1U);
        REQUIRE(expanded.slices[0].token_count == 2U);

        preproc->materialize_slices(expanded.slices, {});
        CHECK(preproc->is_slice_ready(expanded.slices[0], 0U, 2U));

        model::RankIdentity prod_rank{};
        prod_rank.pp  = {0U, 1U};
        prod_rank.tp  = {0U, 1U};
        prod_rank.pcp = {0U, 1U};
        Glm5NextVisionRunner runner(model_cfg, weights, store, prod_rank, &pool, &ring);

        const std::uint32_t max_tok = 32U;
        const std::size_t ws_bytes  = runner.workspace_bytes(16U, max_tok);
        DeviceBuffer ws_buf(dev.device_id(), ws_bytes);
        WorkspaceArena ws(ws_buf.span());
        PinnedHostBuffer col_stage(max_tok * 2U * sizeof(std::int32_t) + 256U);

        model::SequenceStepWork row{};
        row.token_offset      = 0U;
        row.input_tokens      = expanded.expanded_tokens;
        row.multimodal_slices = expanded.slices;

        // Obtain the materialized item before runner releases it to compute FP32 reference.
        auto host_entry = store.find(expanded.slices[0].media_handle);
        REQUIRE(host_entry != nullptr);
        auto mat_unit   = host_entry->materialize_unit(0U);
        const auto ref_batch = vision::build_glm_unit_encoder_batch(*mat_unit, 0U, vcfg.merge_size);
        const auto ref_f32   = reference_glm5next_vision_encode(fx, ref_batch);

        const auto chunk = runner.prepare(std::span(&row, 1), col_stage.span(), ws, exec);
        REQUIRE(chunk.main.features.data != nullptr);
        REQUIRE(chunk.main.features.ne[0] == 512);
        REQUIRE(chunk.main.features.ne[1] == 2);
        const auto gpu_feat = readback_bf16(dev, chunk.main.features);
        const auto metrics  = compare_bf16_to_f32(gpu_feat, ref_f32);
        CHECK(metrics.all_finite);
        CHECK(metrics.cos_sim >= 0.999);
        CHECK(pool.has_fragment(expanded.slices[0].unit_key(), 0U, 2U));

        // Even after host unit release, preprocessor reports slice ready via VisionOutputPool!
        preproc->release_slices(expanded.slices);
        CHECK(preproc->is_slice_ready(expanded.slices[0], 0U, 2U));
    }

    pool.reset_all();

    // 2. Cache miss -> encode -> publish -> cache hit + prompt-at-0 history skip + multi-row inject.
    {
        auto img_a = std::make_shared<const vision::PreparedVisionItem>(
            make_synthetic_item(1, 4, 4, vcfg, 0x4444ULL)); // 16 patches = 4 features
        auto img_b = std::make_shared<const vision::PreparedVisionItem>(
            make_synthetic_item(1, 4, 4, vcfg, 0x5555ULL)); // 16 patches = 4 features

        std::atomic<int> mat_a{0};
        std::atomic<int> mat_b{0};
        vision::GlmVisionHostEntry entry_a(
            1U, [&](std::uint32_t, std::uint32_t, const std::function<bool()>&) {
                ++mat_a;
                return std::vector<vision::GlmVisionHostEntry::Unit>{img_a};
            });
        vision::GlmVisionHostEntry entry_b(
            1U, [&](std::uint32_t, std::uint32_t, const std::function<bool()>&) {
                ++mat_b;
                return std::vector<vision::GlmVisionHostEntry::Unit>{img_b};
            });

        std::vector<std::uint64_t> handles;
        auto guard = store.insert_batch({entry_a, entry_b}, handles);
        REQUIRE(handles.size() == 2U);

        model::MultimodalSliceRef slice_a{};
        slice_a.media_handle   = handles[0];
        slice_a.cache_key      = {0xAAAA1111ULL, 0xBBBB2222ULL};
        slice_a.temporal_index = 0U;
        slice_a.token_position = 0U; // Row 0 starts DIRECTLY at token 0!
        slice_a.token_count    = 4U;
        slice_a.grid_t         = 1U;
        slice_a.grid_h         = 4U;
        slice_a.grid_w         = 4U;

        model::MultimodalSliceRef slice_b{};
        slice_b.media_handle   = handles[1];
        slice_b.cache_key      = {0xCCCC3333ULL, 0xDDDD4444ULL};
        slice_b.temporal_index = 0U;
        slice_b.token_position = 1U; // Row 1 has 1 text token at pos 0, then 4 vision tokens!
        slice_b.token_count    = 4U;
        slice_b.grid_t         = 1U;
        slice_b.grid_h         = 4U;
        slice_b.grid_w         = 4U;

        model::SequenceStepWork row0{};
        row0.token_offset      = 0U;
        row0.input_tokens      = {21, 21, 21, 21, 0, 1}; // 6 tokens
        row0.multimodal_slices = {slice_a};

        model::SequenceStepWork row1{};
        row1.token_offset      = 0U;
        row1.input_tokens      = {0, 21, 21, 21, 21, 1}; // 6 tokens
        row1.multimodal_slices = {slice_b};

        const std::array<model::SequenceStepWork, 2> rows{row0, row1};

        model::RankIdentity prod_rank{};
        prod_rank.pp  = {0U, 1U};
        prod_rank.tp  = {0U, 1U};
        prod_rank.pcp = {0U, 1U};
        Glm5NextVisionRunner runner(model_cfg, weights, store, prod_rank, &pool, &ring);

        const std::uint32_t max_tok = 16U;
        DeviceBuffer ws_buf(dev.device_id(), runner.workspace_bytes(16U, max_tok));
        WorkspaceArena ws(ws_buf.span());
        PinnedHostBuffer col_stage(max_tok * 2U * sizeof(std::int32_t) + 256U);

        // Pass 1: cache misses -> encode + publish to pool.
        const auto c1 = runner.prepare(rows, col_stage.span(), ws, exec);
        CHECK(mat_a.load() == 1);
        CHECK(mat_b.load() == 1);
        CHECK(pool.stats().misses == 2U);
        CHECK(pool.stats().hits == 0U);

        const auto main_cols1 = readback_i32(dev, c1.main.columns);
        const auto hist_cols1 = readback_i32(dev, c1.history.columns);
        CHECK(main_cols1 == std::vector<std::int32_t>{0, 1, 2, 3, 7, 8, 9, 10});
        // Row 0 skips token 0 (length 5 in history): vision cols [0, 1, 2].
        // Row 1 starts at history_base=5, skips pos 0: vision cols [5, 6, 7, 8].
        CHECK(hist_cols1 == std::vector<std::int32_t>{0, 1, 2, 5, 6, 7, 8});

        const auto main_feat1 = readback_bf16(dev, c1.main.features);
        const auto hist_feat1 = readback_bf16(dev, c1.history.features);
        REQUIRE(main_feat1.size() == 8U * 512U);
        REQUIRE(hist_feat1.size() == 7U * 512U);
        // history features must equal main features[:, 1..8) bit-for-bit!
        CHECK(std::equal(hist_feat1.begin(), hist_feat1.end(), main_feat1.begin() + 512));

        // Verify VisionEmbeddings::inject scatters exact columns into a text embedding matrix.
        const std::uint16_t kSentinel = float_to_bf16_rn(3.5F);
        std::vector<std::uint16_t> emb_init(12U * 512U, kSentinel);
        DeviceBuffer emb_dev(dev.device_id(), emb_init.size() * sizeof(std::uint16_t));
        copy_bytes(emb_dev.span(),
                   ConstMemorySpan{reinterpret_cast<const std::byte*>(emb_init.data()),
                                   emb_init.size() * sizeof(std::uint16_t), MemoryKind::Cpu, -1},
                   exec);
        Tensor emb_tensor(emb_dev.span(), DType::BF16, {512, 12});
        c1.main.inject(emb_tensor, exec);
        const auto emb_after = readback_bf16(dev, emb_tensor);
        for (std::size_t col = 0; col < 12U; ++col) {
            const auto it = std::ranges::find(main_cols1, static_cast<std::int32_t>(col));
            if (it == main_cols1.end()) {
                for (std::size_t r = 0; r < 512U; ++r) { CHECK(emb_after[col * 512U + r] == kSentinel); }
            } else {
                const auto src_col = static_cast<std::size_t>(it - main_cols1.begin());
                for (std::size_t r = 0; r < 512U; ++r) {
                    CHECK(emb_after[col * 512U + r] == main_feat1[src_col * 512U + r]);
                }
            }
        }

        // Pass 2: cache hits -> zero re-materialization / re-encoding, bit-identical features!
        ws.reset();
        const auto c2 = runner.prepare(rows, col_stage.span(), ws, exec);
        CHECK(mat_a.load() == 1);
        CHECK(mat_b.load() == 1);
        CHECK(pool.stats().hits == 2U);
        const auto main_feat2 = readback_bf16(dev, c2.main.features);
        const auto hist_feat2 = readback_bf16(dev, c2.history.features);
        CHECK(main_feat2 == main_feat1);
        CHECK(hist_feat2 == hist_feat1);

        // Pass 3: chunked prefill partial slice hit (second half of slice_a at token_offset=2).
        model::SequenceStepWork chunk2_row{};
        chunk2_row.token_offset      = 2U;
        chunk2_row.input_tokens      = {21, 21, 0, 1};
        chunk2_row.multimodal_slices = {slice_a};
        ws.reset();
        const auto c3 = runner.prepare(std::span(&chunk2_row, 1), col_stage.span(), ws, exec);
        CHECK(mat_a.load() == 1);
        CHECK(pool.stats().hits == 3U);
        const auto feat3 = readback_bf16(dev, c3.main.features);
        REQUIRE(feat3.size() == 2U * 512U);
        CHECK(std::equal(feat3.begin(), feat3.end(), main_feat1.begin() + 2U * 512U));
        // token_offset > 0 has skip == 0, so history shares main features with identical columns [0, 1].
        CHECK(readback_i32(dev, c3.history.columns) == std::vector<std::int32_t>{0, 1});
        CHECK(c3.history.features.data == c3.main.features.data);

        // 3. Distributed Stage-0 TP/PCP broadcast verification.
        {
            RecordingCollectiveGroup tp_grp(1U, 0U, 2U);
            RecordingCollectiveGroup pcp_grp(2U, 0U, 2U);
            model::RankIdentity r_prod{};
            r_prod.pp  = {0U, 1U};
            r_prod.tp  = {0U, 2U};
            r_prod.pcp = {0U, 2U};
            Glm5NextVisionRunner prod_dist(model_cfg, weights, store, r_prod, &pool, &ring,
                                           &tp_grp, &pcp_grp);
            ws.reset();
            (void)prod_dist.prepare(rows, col_stage.span(), ws, exec);
            dev.synchronize(StreamDomain::Compute);
            REQUIRE(tp_grp.calls.size() == 1U);
            REQUIRE(pcp_grp.calls.size() == 1U);
            CHECK(tp_grp.calls[0].operation == comm::Collective::Broadcast);
            CHECK(tp_grp.calls[0].root == 0U);
            CHECK(tp_grp.calls[0].count == 8U * 512U);
            CHECK(pcp_grp.calls[0].operation == comm::Collective::Broadcast);
            CHECK(pcp_grp.calls[0].count == 8U * 512U);
        }
        {
            // Stage-0 non-producer (tp=1, pcp=0): no encoder, receives TP broadcast then sends PCP.
            // Pre-fill workspace for the mock collective (real broadcast writes `features` before
            // the history-compaction D2D copy reads it).
            ws_buf.fill(0);
            RecordingCollectiveGroup tp_grp(1U, 1U, 2U);
            RecordingCollectiveGroup pcp_grp(2U, 0U, 2U);
            model::RankIdentity r_tp1{};
            r_tp1.pp  = {0U, 1U};
            r_tp1.tp  = {1U, 2U};
            r_tp1.pcp = {0U, 2U};
            Glm5NextWeights empty_w{};
            Glm5NextVisionRunner tp1_runner(model_cfg, empty_w, store, r_tp1, nullptr, nullptr,
                                            &tp_grp, &pcp_grp);
            ws.reset();
            const auto c_tp1 = tp1_runner.prepare(rows, col_stage.span(), ws, exec);
            dev.synchronize(StreamDomain::Compute);
            CHECK(tp_grp.calls.size() == 1U);
            CHECK(pcp_grp.calls.size() == 1U);
            CHECK(readback_i32(dev, c_tp1.main.columns) == main_cols1);
            CHECK(readback_i32(dev, c_tp1.history.columns) == hist_cols1);
        }
        {
            // Stage-0 non-producer (tp=0, pcp=1): skips TP broadcast, receives PCP broadcast only.
            RecordingCollectiveGroup tp_grp(1U, 0U, 2U);
            RecordingCollectiveGroup pcp_grp(2U, 1U, 2U);
            model::RankIdentity r_pcp1{};
            r_pcp1.pp  = {0U, 1U};
            r_pcp1.tp  = {0U, 2U};
            r_pcp1.pcp = {1U, 2U};
            Glm5NextWeights empty_w{};
            Glm5NextVisionRunner pcp1_runner(model_cfg, empty_w, store, r_pcp1, nullptr, nullptr,
                                             &tp_grp, &pcp_grp);
            ws.reset();
            (void)pcp1_runner.prepare(rows, col_stage.span(), ws, exec);
            dev.synchronize(StreamDomain::Compute);
            CHECK(tp_grp.calls.empty());
            CHECK(pcp_grp.calls.size() == 1U);
        }

        // 4. PP receiver (pp.rank == 1): empty main, allocated history features + shifted columns.
        {
            model::RankIdentity pp1_rank{};
            pp1_rank.pp  = {1U, 2U};
            pp1_rank.tp  = {0U, 1U};
            pp1_rank.pcp = {0U, 1U};
            Glm5NextWeights empty_w{};
            Glm5NextVisionRunner pp1_runner(model_cfg, empty_w, store, pp1_rank, nullptr, nullptr);
            ws.reset();
            const auto c_pp1 = pp1_runner.prepare(rows, col_stage.span(), ws, exec);
            CHECK(c_pp1.main.features.data == nullptr);
            CHECK(c_pp1.main.columns.data == nullptr);
            REQUIRE(c_pp1.history.features.data != nullptr);
            CHECK(c_pp1.history.features.ne[0] == 512);
            CHECK(c_pp1.history.features.ne[1] == 7);
            CHECK(readback_i32(dev, c_pp1.history.columns) ==
                  std::vector<std::int32_t>{0, 1, 2, 5, 6, 7, 8});

            // Edge case: 1-token prompt starting with a 1-token image at token 0 -> nh == 0 -> empty chunk.
            model::MultimodalSliceRef sl1 = slice_a;
            sl1.token_position            = 0U;
            sl1.token_count               = 1U;
            model::SequenceStepWork row_single{};
            row_single.token_offset      = 0U;
            row_single.input_tokens      = {21};
            row_single.multimodal_slices = {sl1};
            ws.reset();
            const auto c_empty =
                pp1_runner.prepare(std::span(&row_single, 1), col_stage.span(), ws, exec);
            CHECK(c_empty.main.features.data == nullptr);
            CHECK(c_empty.history.features.data == nullptr);
        }
    }
}
