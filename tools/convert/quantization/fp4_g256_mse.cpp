#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

namespace {
constexpr int group_size     = 256;
constexpr int source_groups  = group_size / 32;
constexpr int refine_steps   = 6;
constexpr float min_scale    = 1e-30f;
constexpr float boundaries[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

struct Cuts {
    float values[7];

    Cuts(float scale, bool lower_ties) {
        for (int i = 0; i < 7; ++i) {
            const float boundary = boundaries[i];
            // The boundary is even in FP32. Match division followed by > for
            // G32 sources and >= for dense inputs, including rounded ties.
            const float direction = lower_ties ? std::numeric_limits<float>::infinity() : 0.0f;
            const double midpoint = (double(boundary) + std::nextafter(boundary, direction)) * 0.5;
            const double exact    = midpoint * scale;
            const float rounded   = static_cast<float>(exact);
            values[i]             = (rounded < exact || (lower_ties && rounded == exact))
                                        ? std::nextafter(rounded, std::numeric_limits<float>::infinity())
                                        : rounded;
        }
    }

    float level(float w) const {
        const int half_steps =
            (w >= values[0]) + (w >= values[1]) + (w >= values[2]) + (w >= values[3]);
        const int whole_steps = (w >= values[4]) + (w >= values[5]) + 2 * (w >= values[6]);
        return 0.5f * half_steps + whole_steps;
    }

    uint8_t code(float w) const {
        return (w >= values[0]) + (w >= values[1]) + (w >= values[2]) + (w >= values[3]) +
               (w >= values[4]) + (w >= values[5]) + (w >= values[6]);
    }
};

template <bool weighted>
double error(const float* abs_weight, const float* channel_weights, float scale, bool lower_ties) {
    const Cuts cuts(scale, lower_ties);
    double result = 0;
#pragma omp simd reduction(+ : result)
    for (int i = 0; i < group_size; ++i) {
        const double residual = abs_weight[i] - double(scale) * cuts.level(abs_weight[i]);
        const double square   = residual * residual;
        result += weighted ? square * channel_weights[i] : square;
    }
    return result;
}

template <bool weighted>
bool quantize_group(const float* weight, const float* channel_weights, const float* source_scales,
                    uint8_t* codes, float& scale) {
    float absolute[group_size];
    float maximum = 0;
    int invalid   = 0;
#pragma omp simd reduction(max : maximum) reduction(| : invalid)
    for (int i = 0; i < group_size; ++i) {
        absolute[i] = std::abs(weight[i]);
        maximum     = std::max(maximum, absolute[i]);
        invalid |= !std::isfinite(weight[i]);
    }
    if (invalid) { return false; }
    if (maximum == 0) {
        scale = 1.0f;
        std::fill_n(codes, group_size / 2, 0);
        return true;
    }

    constexpr double min_alpha = 0.45;
    constexpr int grid_steps   = 16;
    const bool lower_ties      = source_scales != nullptr;
    const float s_max          = maximum / 6.0f;
    const float s_min          = std::max(min_scale, static_cast<float>(s_max * min_alpha));
    const float upper          = static_cast<float>(s_max * 1.15);
    // Preserve even a subnormal AbsMax scale when it is representable.
    scale               = s_max > 0 ? s_max : min_scale;
    double best_err     = error<weighted>(absolute, channel_weights, scale, lower_ties);
    const auto consider = [&](float candidate) {
        const double candidate_err =
            error<weighted>(absolute, channel_weights, candidate, lower_ties);
        if (candidate_err < best_err) {
            scale    = candidate;
            best_err = candidate_err;
        }
    };
    const double step = (1.0 - min_alpha) / (grid_steps - 1);
    for (int i = 1; i < grid_steps; ++i) {
        const double alpha = i == grid_steps - 1 ? min_alpha : 1.0 - i * step;
        consider(std::max(s_min, static_cast<float>(s_max * alpha)));
    }
    if (source_scales) {
        // Also retain the original G32 conversion grid, including its 1/2 endpoint.
        for (int i = 31; i >= 16; --i) {
            consider(std::max(s_min, static_cast<float>(s_max * (i / 32.0))));
        }
        for (int i = 0; i < source_groups; ++i) {
            if (source_scales[i] > 0) consider(source_scales[i]);
        }
    }
    for (int iteration = 0; iteration < refine_steps && s_min <= upper; ++iteration) {
        const Cuts cuts(scale, lower_ties);
        double numerator   = 0;
        double denominator = 0;
#pragma omp simd reduction(+ : numerator, denominator)
        for (int i = 0; i < group_size; ++i) {
            const double q          = cuts.level(absolute[i]);
            const double weighted_q = weighted ? q * channel_weights[i] : q;
            numerator += absolute[i] * weighted_q;
            denominator += q * weighted_q;
        }
        if (denominator == 0) { break; }
        const float candidate =
            std::clamp(static_cast<float>(numerator / denominator), s_min, upper);
        const double candidate_err =
            error<weighted>(absolute, channel_weights, candidate, lower_ties);
        if (candidate_err >= best_err) { break; }
        scale    = candidate;
        best_err = candidate_err;
    }

    const Cuts cuts(scale, lower_ties);
    auto nibble = [&](int i) {
        // Preserve the sign of the normalized value, including underflow to zero.
        const uint8_t sign = weight[i] / scale < 0 ? 8 : 0;
        return sign | cuts.code(absolute[i]);
    };
#pragma omp simd
    for (int i = 0; i < group_size / 2; ++i) {
        codes[i] = nibble(2 * i) | (nibble(2 * i + 1) << 4);
    }
    return true;
}
} // namespace

auto quantize(torch::Tensor values, std::optional<torch::Tensor> channel_weights,
              std::optional<torch::Tensor> source_scales) {
    TORCH_CHECK(values.device().is_cpu() && values.is_contiguous() &&
                values.scalar_type() == torch::kFloat32 && values.dim() == 2 &&
                values.numel() > 0 && values.size(1) % group_size == 0);
    const auto n = values.size(0), k = values.size(1);
    const float* weights = nullptr;
    if (channel_weights) {
        const auto& h = *channel_weights;
        TORCH_CHECK(h.device().is_cpu() && h.is_contiguous() &&
                    h.scalar_type() == torch::kFloat32 && h.dim() == 1 && h.size(0) == k);
        weights = h.data_ptr<float>();
    }

    const float* source = nullptr;
    if (source_scales) {
        const auto& s = *source_scales;
        TORCH_CHECK(s.device().is_cpu() && s.is_contiguous() &&
                    s.scalar_type() == torch::kFloat32 && s.dim() == 2 && s.size(0) == n &&
                    s.size(1) == k / 32);
        source = s.data_ptr<float>();
    }

    auto codes           = torch::empty({n, k / 2}, values.options().dtype(torch::kUInt8));
    auto scales          = torch::empty({n, k / group_size}, values.options());
    const float* src     = values.data_ptr<float>();
    auto* dst            = codes.data_ptr<uint8_t>();
    auto* scale          = scales.data_ptr<float>();
    const int64_t groups = scales.numel();
    const int workers    = std::min<int64_t>(at::get_num_threads(), (groups + 127) / 128);
    int invalid          = 0;
    double signal = 0, noise = 0, power = 0, dot = 0, max_relative = 0;
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)                    \
    reduction(| : invalid) reduction(+ : signal, noise, power, dot) reduction(max : max_relative)
    for (int64_t g = 0; g < groups; ++g) {
        const int64_t offset = g * group_size;
        const float* x       = src + offset;
        uint8_t* packed      = dst + offset / 2;
        const float* extra   = source ? source + g * source_groups : nullptr;
        const bool ok        = weights
                                   ? quantize_group<true>(x, weights + offset % k, extra, packed, scale[g])
                                   : quantize_group<false>(x, nullptr, extra, packed, scale[g]);
        if (!ok) {
            invalid = 1;
            continue;
        }
        // Measure the emitted FP32 reconstruction while this group is resident.
        // E2M1 preserves sign, so magnitudes suffice for all five reductions.
        constexpr float levels[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
#pragma omp simd reduction(+ : signal, noise, power, dot) reduction(max : max_relative)
        for (int i = 0; i < group_size; ++i) {
            const int code     = (packed[i / 2] >> ((i % 2) * 4)) & 7;
            const double a     = std::abs(x[i]);
            const double b     = levels[code] * scale[g];
            const double delta = a - b;
            signal += a * a;
            noise += delta * delta;
            power += b * b;
            dot += a * b;
            max_relative = std::max(max_relative, a == 0 ? 0.0 : std::abs(delta) / a);
        }
    }
    TORCH_CHECK_VALUE(!invalid, "FP4 G256 source contains NaN or infinity");
    return std::make_tuple(codes, scales, std::make_tuple(signal, noise, power, dot, max_relative));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Allow the converter's reader thread to prefetch the next chunk.
    m.def("quantize", &quantize, pybind11::call_guard<pybind11::gil_scoped_release>());
}
