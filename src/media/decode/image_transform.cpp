#include "ninfer/media/image_transform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ninfer::media {
namespace {

double cubic(double x) noexcept {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

template <class Weight>
struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<Weight> weights;
    int precision = 0;
};

template <class Weight>
Coefficients<Weight> coefficients(int input, int output) {
    if (input <= 0 || output <= 0) {
        throw std::invalid_argument("bicubic resize dimensions must be positive");
    }
    Coefficients<Weight> out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output + 1));
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 2.0 * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = cubic((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<Weight>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw std::runtime_error("bicubic resize produced zero weights"); }
        const int first = out.offsets[static_cast<std::size_t>(dst)];
        for (std::size_t i = static_cast<std::size_t>(first); i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<Weight>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

Coefficients<int> fixed_coefficients(int input, int output, bool pillow) {
    auto floating = coefficients<double>(input, output);
    Coefficients<int> out{std::move(floating.starts), std::move(floating.offsets), {}, 0};
    if (pillow) {
        out.precision = 22;
    } else {
        const auto maximum = *std::max_element(floating.weights.begin(), floating.weights.end());
        while (out.precision < 22 &&
               static_cast<int>(0.5 + maximum * (1 << (out.precision + 1))) < (1 << 15)) {
            ++out.precision;
        }
    }
    for (const auto weight : floating.weights) {
        const auto scaled = weight * (1 << out.precision);
        out.weights.push_back(static_cast<int>(scaled + (scaled < 0 ? -0.5 : 0.5)));
    }
    return out;
}

template <bool FixedPoint>
void resize_impl(decode::Image& input, int height, int width,
                 const std::function<void()>& checkpoint, bool pillow = false) {
    if (input.width == width && input.height == height) { return; }
    const auto coefficients_for = [pillow](int in_n, int out_n) {
        if constexpr (FixedPoint) {
            return fixed_coefficients(in_n, out_n, pillow);
        } else {
            (void)pillow;
            return coefficients<float>(in_n, out_n);
        }
    };
    const auto horizontal = coefficients_for(input.width, width);
    const auto vertical   = coefficients_for(input.height, height);
    using Accumulator     = std::conditional_t<FixedPoint, std::int64_t, float>;
    const auto initial    = [](int precision) -> Accumulator {
        if constexpr (FixedPoint) {
            return std::int64_t{1} << (precision - 1);
        } else {
            (void)precision;
            return 0.0F;
        }
    };
    const auto pixel = [](Accumulator value, int precision) -> std::uint8_t {
        if constexpr (FixedPoint) {
            return static_cast<std::uint8_t>(std::clamp<std::int64_t>(value >> precision, 0, 255));
        } else {
            (void)precision;
            return static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::nearbyint(value)), 0, 255));
        }
    };
    std::vector<std::uint8_t> temp(static_cast<std::size_t>(input.height) * width * 3);
    for (int y = 0; y < input.height; ++y) {
        if ((y % 16 == 0) && checkpoint) { checkpoint(); }
        for (int x = 0; x < width; ++x) {
            const int first        = horizontal.offsets[static_cast<std::size_t>(x)];
            const int last         = horizontal.offsets[static_cast<std::size_t>(x + 1)];
            const int source_begin = horizontal.starts[static_cast<std::size_t>(x)];
            std::array<Accumulator, 3> value{};
            value.fill(initial(horizontal.precision));
            const std::uint8_t* source =
                input.rgb.data() + (static_cast<std::size_t>(y) * input.width + source_begin) * 3;
            for (int i = first; i < last; ++i) {
                const auto w = static_cast<Accumulator>(horizontal.weights[static_cast<std::size_t>(i)]);
                const std::uint8_t* p = source + static_cast<std::size_t>(i - first) * 3;
                value[0] += w * static_cast<Accumulator>(p[0]);
                value[1] += w * static_cast<Accumulator>(p[1]);
                value[2] += w * static_cast<Accumulator>(p[2]);
            }
            std::uint8_t* dst = temp.data() + (static_cast<std::size_t>(y) * width + x) * 3;
            dst[0] = pixel(value[0], horizontal.precision);
            dst[1] = pixel(value[1], horizontal.precision);
            dst[2] = pixel(value[2], horizontal.precision);
        }
    }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(height) * width * 3);
    for (int y = 0; y < height; ++y) {
        if ((y % 16 == 0) && checkpoint) { checkpoint(); }
        const int first        = vertical.offsets[static_cast<std::size_t>(y)];
        const int last         = vertical.offsets[static_cast<std::size_t>(y + 1)];
        const int source_begin = vertical.starts[static_cast<std::size_t>(y)];
        for (int x = 0; x < width; ++x) {
            std::array<Accumulator, 3> value{};
            value.fill(initial(vertical.precision));
            for (int i = first; i < last; ++i) {
                const auto w = static_cast<Accumulator>(vertical.weights[static_cast<std::size_t>(i)]);
                const int sy = source_begin + (i - first);
                const std::uint8_t* p = temp.data() + (static_cast<std::size_t>(sy) * width + x) * 3;
                value[0] += w * static_cast<Accumulator>(p[0]);
                value[1] += w * static_cast<Accumulator>(p[1]);
                value[2] += w * static_cast<Accumulator>(p[2]);
            }
            std::uint8_t* dst = out.data() + (static_cast<std::size_t>(y) * width + x) * 3;
            dst[0] = pixel(value[0], vertical.precision);
            dst[1] = pixel(value[1], vertical.precision);
            dst[2] = pixel(value[2], vertical.precision);
        }
    }
    input.width  = width;
    input.height = height;
    input.rgb    = std::move(out);
}

} // namespace

void resize_bicubic(decode::Image& input, int height, int width,
                    const std::function<void()>& checkpoint) {
    resize_impl<false>(input, height, width, checkpoint);
}

void resize_bicubic_uint8(decode::Image& input, int height, int width,
                          const std::function<void()>& checkpoint) {
    resize_impl<true>(input, height, width, checkpoint);
}

void resize_bicubic_pillow(decode::Image& input, int height, int width,
                           const std::function<void()>& checkpoint) {
    resize_impl<true>(input, height, width, checkpoint, true);
}

} // namespace ninfer::media
