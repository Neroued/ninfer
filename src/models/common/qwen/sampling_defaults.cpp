#include "common/qwen/sampling_defaults.h"

#include "ninfer/json/json.h"

#include "ninfer/text/qwen_protocol.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::qwen {
ModelSamplingDefaults parse_qwen_sampling_defaults(std::string_view generation_config_json,
                                                   std::string_view tokenizer_config_json) {
    constexpr std::string_view resource = "generation_config.json";
    constexpr std::int32_t kDefaultTopK = 20;

    const json::Doc doc = generation_config_json.empty()
                              ? json::Doc::parse("{}")
                              : json::Doc::parse(generation_config_json);
    const auto config   = doc.root();
    if (!config.is_object()) {
        throw std::invalid_argument("generation_config.json must be a JSON object");
    }

    auto read_float = [&](std::string_view field, float fallback, double lo, double hi) -> float {
        const auto v = config.find(field);
        if (!v.valid()) { return fallback; }
        if (!v.is_number()) {
            throw std::invalid_argument(std::string(resource) + "." + std::string(field) +
                                        " must be a number");
        }
        const double d = v.as_f64();
        if (!std::isfinite(d) || d < lo || d > hi) {
            throw std::invalid_argument(std::string(resource) + "." + std::string(field) +
                                        " is outside the supported sampling range");
        }
        return static_cast<float>(d);
    };

    std::int32_t top_k = kDefaultTopK;
    if (const auto k = config.find("top_k"); k.valid()) {
        if (!k.is_int()) {
            throw std::invalid_argument(
                "generation_config.json.top_k must be a non-negative 32-bit integer");
        }
        const std::int64_t kv = k.as_i64();
        if (kv < 0 || kv > std::numeric_limits<std::int32_t>::max()) {
            throw std::invalid_argument(
                "generation_config.json.top_k must be a non-negative 32-bit integer");
        }
        top_k = static_cast<std::int32_t>(kv);
    }

    bool do_sample = true;
    if (const auto s = config.find("do_sample"); s.valid()) {
        if (!s.is_bool()) {
            throw std::invalid_argument("generation_config.json.do_sample must be a boolean");
        }
        do_sample = s.as_bool();
    }

    SamplingPreset preset{
        .temperature       = read_float("temperature", 1.0F, 0.0, 2.0),
        .top_k             = top_k,
        .top_p             = read_float("top_p", 0.95F, 0.0, 1.0),
        .min_p             = read_float("min_p", 0.0F, 0.0, 1.0),
        .presence_penalty  = read_float("presence_penalty", 0.0F, -2.0, 2.0),
        .frequency_penalty = read_float("frequency_penalty", 0.0F, -2.0, 2.0),
    };
    if (!do_sample) { preset.temperature = 0.0F; }

    if (!text::qwen::is_qwen4_protocol(tokenizer_config_json)) {
        return ModelSamplingDefaults{.thinking = preset, .non_thinking = preset, .has_presets = true};
    }

    const SamplingPreset non_thinking{
        .temperature       = do_sample ? 0.7F : 0.0F,
        .top_k             = kDefaultTopK,
        .top_p             = 0.80F,
        .min_p             = 0.0F,
        .presence_penalty  = 1.5F,
        .frequency_penalty = 0.0F,
    };
    return ModelSamplingDefaults{
        .thinking     = preset,
        .non_thinking = non_thinking,
        .has_presets  = true,
    };
}

ModelSamplingDefaults qwen35_sampling_defaults(bool is_moe) noexcept {
    ModelSamplingDefaults out{};
    out.thinking = SamplingPreset{
        .temperature       = 1.0F,
        .top_k             = 20,
        .top_p             = 0.95F,
        .min_p             = 0.0F,
        .presence_penalty  = is_moe ? 1.5F : 0.0F,
        .frequency_penalty = 0.0F,
    };
    out.non_thinking = SamplingPreset{
        .temperature       = 0.7F,
        .top_k             = 20,
        .top_p             = 0.80F,
        .min_p             = 0.0F,
        .presence_penalty  = 1.5F,
        .frequency_penalty = 0.0F,
    };
    out.has_presets = true;
    return out;
}

} // namespace ninfer::models::qwen
