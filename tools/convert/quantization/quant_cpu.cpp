#include "quant_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <omp.h>
#include <vector>

namespace {
using Moments     = NinferQuantMoments;
using Diagnostics = NinferQuantDiagBuffers;

float from_bits(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(x));
    return u;
}

void merge(Moments& a, const Moments& b) {
    a.signal += b.signal;
    a.noise += b.noise;
    a.reconstructed += b.reconstructed;
    a.dot += b.dot;
    a.max_relative = std::max(a.max_relative, b.max_relative);
    a.top01_ref_sq += b.top01_ref_sq;
    a.top01_err_sq += b.top01_err_sq;
}

struct Row {
    const float* x;
    int64_t size;
    float pos, neg, eta;

    float peak() const { return std::max(pos, neg); }
};

template <class Encode>
int rows(const void* input, int dtype, int64_t count, int64_t size, void* codes, void* scales,
         Diagnostics* diag, bool need_eta, Encode encode) {
    if (!input || !codes || !scales || count <= 0 || size <= 0 || (dtype != 0 && dtype != 1))
        return NINFER_QUANT_ERR_INVALID_ARG;
    int invalid = 0;
    Moments total{};
    const int workers = std::min<int64_t>(omp_get_max_threads(), count);
#pragma omp parallel num_threads(workers) if (workers > 1) reduction(| : invalid)
    {
        Moments local{};
        std::vector<float> buffer(dtype ? size : 0);
#pragma omp for schedule(static)
        for (int64_t r = 0; r < count; ++r) {
            const auto offset = r * size;
            const float* x    = buffer.data();
            if (dtype) {
                const auto* src = static_cast<const uint16_t*>(input) + offset;
#pragma omp simd
                for (int64_t j = 0; j < size; ++j) buffer[j] = from_bits(uint32_t(src[j]) << 16);
            } else {
                x = static_cast<const float*>(input) + offset;
            }
            float pos = 0, neg = 0;
            int bad = 0;
#pragma omp simd reduction(max : pos, neg) reduction(| : bad)
            for (int64_t j = 0; j < size; ++j) {
                pos = std::max(pos, x[j]);
                neg = std::max(neg, -x[j]);
                bad |= !std::isfinite(x[j]);
            }
            if (bad) {
                invalid = 1;
                continue;
            }
            Row row{x, size, pos, neg, 0};
            if (need_eta || (diag && diag->unit_eta_out)) {
                double sum = 0, sq = 0;
#pragma omp simd reduction(+ : sum, sq)
                for (int64_t j = 0; j < size; ++j) {
                    sum += x[j];
                    sq += double(x[j]) * x[j];
                }
                const double var = (sq - sum * (sum / size)) / size;
                if (var > 0 && size > 1)
                    row.eta = row.peak() / std::sqrt(var * 2 * std::log(double(size)));
                if (diag && diag->unit_eta_out) diag->unit_eta_out[r] = row.eta;
            }
            int64_t peak_index = size;
            auto record        = [&](int64_t j, float y) {
                if (!diag) return;
                const double a = x[j], b = y, err = a - b;
                const double rel = a == 0 ? 0 : std::abs(err / a);
                if (diag->unit_peak_chop_out && j < peak_index && std::abs(a) == row.peak()) {
                    diag->unit_peak_chop_out[r] = rel;
                    peak_index                  = j;
                }
                local.signal += a * a;
                local.noise += err * err;
                local.reconstructed += b * b;
                local.dot += a * b;
                local.max_relative = std::max(local.max_relative, rel);
                if (diag->top01_threshold >= 0 && std::abs(a) >= diag->top01_threshold) {
                    local.top01_ref_sq += a * a;
                    local.top01_err_sq += err * err;
                }
            };
            encode(r, row, record);
        }
        if (diag && diag->moments_out) {
#pragma omp critical(ninfer_quant_merge)
            merge(total, local);
        }
    }
    if (diag && diag->moments_out) *diag->moments_out = total;
    return invalid ? NINFER_QUANT_ERR_NONFINITE : NINFER_QUANT_OK;
}

constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};

int magnitude(float a, bool lower) {
    if (lower)
        return (a > .25f) + (a > .75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) +
               (a > 5);
    return (a >= .25f) + (a >= .75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) +
           (a >= 5);
}

struct E2M1 {
    bool lower;

    float operator()(float a) const {
        return std::copysign(levels[magnitude(std::abs(a), lower)], a);
    }
};

struct Integer {
    int minimum, maximum;

    float operator()(float a) const {
        return std::clamp(std::nearbyint(a), float(minimum), float(maximum));
    }
};

double power(double a, float p) {
    if (p == 0) return 1;
    if (p == .5f) return std::sqrt(a);
    if (p == 1) return a;
    if (p == 1.5f) return a * std::sqrt(a);
    double sq = a * a;
    if (p == 2) return sq;
    if (p == 2.5f) return sq * std::sqrt(a);
    if (p == 3) return sq * a;
    if (p == 3.5f) return sq * a * std::sqrt(a);
    if (p == 4) return sq * sq;
    return std::pow(a, double(p));
}

struct Fit {
    float scale = 0;
    double loss = INFINITY;
};

template <class Round>
struct Search {
    const Row& row;
    const float* weights;
    float lp;
    Round round;
    Fit best{};

    bool consider(float s) {
        if (s == 0) return false;
        double sum = 0;
#pragma omp simd reduction(+ : sum)
        for (int64_t j = 0; j < row.size; ++j) {
            const float x = row.x[j], q = round(x / s);
            const double a = std::abs(x - double(s) * q);
            sum += (weights ? weights[j] : 1) * power(a, lp);
        }
        if (sum >= best.loss) return false;
        best = {s, sum};
        return true;
    }

    void grid(float base, float floor, double alpha, int steps) {
        for (int i = 1; i < steps; ++i) {
            const double ratio = i == steps - 1 ? alpha : 1. - i * ((1. - alpha) / (steps - 1));
            consider(std::copysign(std::max(floor, float(std::abs(base) * ratio)), base));
        }
    }

    void refine(float floor, float upper, int steps) {
        for (int i = 0; i < steps && floor <= upper; ++i) {
            double num = 0, den = 0;
#pragma omp simd reduction(+ : num, den)
            for (int64_t j = 0; j < row.size; ++j) {
                const float x = row.x[j], q = round(x / best.scale);
                double a = std::abs(x - double(best.scale) * q);
                if (lp < 2) a = std::max(a, 1e-30);
                const double wq = q * double(weights ? weights[j] : 1) * power(a, lp - 2);
                num += x * wq;
                den += q * wq;
            }
            if (den == 0) break;
            const float s = std::clamp(float(std::abs(num / den)), floor, upper);
            if (!consider(std::copysign(s, best.scale))) break;
        }
    }
};

int integer_rows(const void* weight, int dtype, int64_t n, int64_t k, const float* h, float lp,
                 float alpha, int grid, int refine, int flags, void* codes, float* scales,
                 Diagnostics* diag, bool packed) {
    if (packed && k % 2) return NINFER_QUANT_ERR_INVALID_ARG;
    const bool sym  = flags & NINFER_INT_FLAG_SYMMETRIC;
    const bool flip = !sym && (flags & NINFER_INT_FLAG_ALLOW_NEG_SCALE);
    const bool fast = !packed || (flags & NINFER_INT_FLAG_MAXABS_ONLY);
    const bool bump = !fast && lp <= 0 && (flags & NINFER_INT_FLAG_AUTO_HEAVY_TAIL_BUMP);
    const int hi    = packed ? 7 : 127;
    const Integer round{-hi - int(!sym), hi};
    return rows(weight, dtype, n, k, codes, scales, diag, bump,
                [&](int64_t r, const Row& row, auto record) {
                    float p = lp > 0 ? lp : (k <= 2048 ? 3.f : k <= 8192 ? 3.5f : 4.f);
                    if (bump && row.eta > 2.2f) p = std::min(4.f, p + .5f);
                    if (fast) p = 2;
                    const double a = alpha > 0 ? alpha : p >= 3 ? .5 : .3;
                    Fit best;
                    for (int sign = 0; sign <= int(flip) && row.peak() > 0; ++sign) {
                        float base = std::max((sign ? row.neg : row.pos) / hi,
                                              (sign ? row.pos : row.neg) / -round.minimum);
                        base       = std::max(base, std::numeric_limits<float>::denorm_min());
                        Search<Integer> fit{row, h, p, round};
                        const float s = sign ? -base : base;
                        fit.consider(s);
                        if (!fast) {
                            const float floor =
                                std::max(std::numeric_limits<float>::denorm_min(), float(base * a));
                            fit.grid(s, floor, a, grid > 0 ? grid : p >= 3 ? 16 : 24);
                            fit.refine(floor, base, refine < 0 ? 4 : refine);
                        }
                        if (fit.best.loss < best.loss) best = fit.best;
                    }
                    const float scale = scales[r] = best.scale;
                    for (int64_t j = 0; j < k; ++j) {
                        const int q = scale ? int(round(row.x[j] / scale)) : 0;
                        if (packed) {
                            auto& byte = static_cast<uint8_t*>(codes)[(r * k + j) / 2];
                            if (j % 2)
                                byte |= (q & 15) << 4;
                            else
                                byte = q & 15;
                        } else
                            static_cast<int8_t*>(codes)[r * k + j] = q;
                        record(j, q * scale);
                    }
                });
}

// Round to E4M3FN by aligning the binary point for subnormals and rounding
// the discarded 20 bits to even for normals.
uint8_t fp8(float x) {
    const float a    = std::abs(x);
    const uint32_t u = bits(a);
    int word         = a < 0x1p-6f ? int(std::nearbyint(a * 512))
                                   : int((u + 0x7ffff + ((u >> 20) & 1)) >> 20) - 120 * 8;
    return (bits(x) >> 24 & 128) | std::min(126, word);
}

float decode(uint8_t b) {
    const int a   = b & 127;
    const float v = a < 8 ? a / 512.f : from_bits((a + 120 * 8) << 20);
    return b & 128 ? -v : v;
}

uint16_t ceil_bf16(double x) {
    const auto w = uint16_t(bits(float(x)) >> 16);
    return w + (from_bits(uint32_t(w) << 16) < x);
}

uint16_t phase(const Row& row, int mode, const float* source, int count) {
    if (!row.peak()) return 0;
    const double floor = double(row.peak()) / 448;
    if (!mode) {
        const auto u = bits(float(floor));
        return std::max(1u, (u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
    const int e         = std::max(-126, std::ilogb(floor));
    const uint16_t pow2 = (e + 127 + (std::ldexp(1., e) < floor)) << 7;
    if (mode == 1) return pow2;
    uint16_t best = 0;
    double loss   = INFINITY;
    std::vector<uint16_t> seen;
    auto consider = [&](uint16_t word) {
        if (std::find(seen.begin(), seen.end(), word) != seen.end()) return;
        seen.push_back(word);
        const float s = from_bits(uint32_t(word) << 16);
        double err    = 0;
#pragma omp simd reduction(+ : err)
        for (int64_t j = 0; j < row.size; ++j) {
            const float x  = row.x[j];
            const double d = x - double(s) * decode(fp8(x / s));
            err += d * d;
        }
        if (err < loss) {
            best = word;
            loss = err;
        }
    };
    consider(ceil_bf16(floor));
    consider(pow2);
    for (int i = 0; i < count; ++i)
        if (source[i] > 0) {
            // Larger shifts of this phase only remove representable small values.
            double s = std::ldexp(double(source[i]), std::ilogb(floor) - std::ilogb(source[i]));
            consider(ceil_bf16(s < floor ? s * 2 : s));
        }
    return best;
}
} // namespace

extern "C" {
uint64_t ninfer_quant_capabilities() { return capabilities; }

int32_t ninfer_quant_memory_space() { return NINFER_QUANT_MEM_HOST; }

const char* ninfer_quant_backend_name() { return "cpu_openmp"; }

int32_t ninfer_quant_fp4_g256(const void* weight, int dtype, int64_t n, int64_t k, const float* src,
                              const float* h, float lp, float alpha, int grid, int refine,
                              int flags, uint8_t* codes, float* scales, Diagnostics* diag, void*) {
    if (n <= 0 || k <= 0 || k % 256) return NINFER_QUANT_ERR_INVALID_ARG;
    if (h)
        for (int64_t j = 0; j < k; ++j)
            if (!std::isfinite(h[j]) || !(h[j] > 0.f)) return NINFER_QUANT_ERR_INVALID_ARG;
    if (src)
        for (int64_t j = 0; j < n * (k / 32); ++j)
            if (!std::isfinite(src[j]) || src[j] < 0.f) return NINFER_QUANT_ERR_INVALID_ARG;
    const float p    = lp > 0 ? lp : 3;
    const bool lower = src || (flags & NINFER_FP4_FLAG_LOWER_TIES);
    const double a   = alpha == .45f ? .45 : alpha > 0 ? alpha : .35;
    return rows(weight, dtype, n * (k / 256), 256, codes, scales, diag, false,
                [&](int64_t g, const Row& row, auto record) {
                    const float base = row.peak() / 6;
                    float scale      = row.peak() == 0 ? 1 : base > 0 ? base : 1e-30f;
                    if (row.peak() && !(flags & NINFER_FP4_FLAG_MAXABS_ONLY)) {
                        Search<E2M1> fit{row, h ? h + (g * 256) % k : nullptr, p, {lower}};
                        fit.consider(scale);
                        const float floor = std::max(1e-30f, float(base * a));
                        fit.grid(base, floor, a, grid > 0 ? grid : 20);
                        if (src && (flags & NINFER_FP4_FLAG_RETAIN_G32_GRID))
                            for (int i = 31; i >= 16; --i)
                                fit.consider(std::max(floor, base * (i / 32.f)));
                        if (src || (flags & NINFER_FP4_FLAG_AUTO_G32_PEAKS)) {
                            for (int i = 0; i < 8; ++i) {
                                float peak = 0;
                                if (!src)
                                    for (int j = 0; j < 32; ++j)
                                        peak = std::max(peak, std::abs(row.x[i * 32 + j]));
                                fit.consider(src ? src[g * 8 + i] : peak / 6);
                            }
                        }
                        fit.refine(floor, float(base * 1.15),
                                   refine < 0 ? (p == 2 ? 6 : 4) : refine);
                        scale = fit.best.scale;
                    }
                    scales[g] = scale;
                    for (int j = 0; j < 256; ++j) {
                        const float x = row.x[j] / scale;
                        const int b   = magnitude(std::abs(x), lower) | (x < 0 ? 8 : 0);
                        auto& byte    = codes[g * 128 + j / 2];
                        if (j % 2)
                            byte |= b << 4;
                        else
                            byte = b;
                        record(j, std::copysign(levels[b & 7] * scale, x));
                    }
                });
}

int32_t ninfer_quant_int4_row(const void* w, int d, int64_t n, int64_t k, const float* h, float p,
                              float a, int grid, int refine, int flags, uint8_t* codes,
                              float* scales, Diagnostics* diag, void*) {
    if (h && k > 0)
        for (int64_t j = 0; j < k; ++j)
            if (!std::isfinite(h[j]) || !(h[j] > 0.f)) return NINFER_QUANT_ERR_INVALID_ARG;
    return integer_rows(w, d, n, k, h, p, a, grid, refine, flags, codes, scales, diag, true);
}

int32_t ninfer_quant_int8_row(const void* w, int d, int64_t n, int64_t k, int flags, int8_t* codes,
                              float* scales, Diagnostics* diag, void*) {
    return integer_rows(w, d, n, k, nullptr, 2, 0, 0, 0, flags, codes, scales, diag, false);
}

int32_t ninfer_quant_fp8_row(const void* w, int d, int64_t n, int64_t k, int mode, const float* src,
                             int block_rows, int count, int, uint8_t* codes, uint16_t* scales,
                             Diagnostics* diag, void*) {
    if (n <= 0 || k <= 0 || mode < 0 || mode > 2 ||
        (mode == 2 && (!src || count <= 0 || block_rows <= 0)))
        return NINFER_QUANT_ERR_INVALID_ARG;
    if (mode == 2) {
        const int64_t blocks = ((n + block_rows - 1) / block_rows) * count;
        for (int64_t j = 0; j < blocks; ++j)
            if (!std::isfinite(src[j]) || src[j] < 0.f) return NINFER_QUANT_ERR_INVALID_ARG;
    }
    return rows(
        w, d, n, k, codes, scales, diag, false, [&](int64_t r, const Row& row, auto record) {
            scales[r] =
                phase(row, mode, mode == 2 ? src + (r / block_rows) * count : nullptr, count);
            const float s = from_bits(uint32_t(scales[r]) << 16);
            for (int64_t j = 0; j < k; ++j) {
                const uint8_t b  = s ? fp8(row.x[j] / s) : 0;
                codes[r * k + j] = b;
                record(j, decode(b) * s);
            }
        });
}
} // extern "C"

namespace {
float load(const void* input, int dtype, int64_t index) {
    return dtype ? from_bits(uint32_t(static_cast<const uint16_t*>(input)[index]) << 16)
                 : static_cast<const float*>(input)[index];
}

// Record in logical order, including the first occurrence of a tied peak.
struct Unit {
    Diagnostics* diag;
    Moments& total;
    double sum = 0, sq = 0;
    float peak = 0, chop = 0;

    void add(float w, double y) {
        const double x = w, d = x - y, rel = x ? std::abs(d / x) : 0;
        sum += x;
        sq += x * x;
        if (std::abs(w) > peak) {
            peak = std::abs(w);
            chop = rel;
        }
        total.noise += d * d;
        total.reconstructed += y * y;
        total.dot += x * y;
        total.max_relative = std::max(total.max_relative, rel);
        if (diag->top01_threshold >= 0 && std::abs(w) >= diag->top01_threshold) {
            total.top01_ref_sq += x * x;
            total.top01_err_sq += d * d;
        }
    }

    void finish(int64_t index, int m) {
        total.signal += sq;
        if (diag->unit_peak_chop_out) diag->unit_peak_chop_out[index] = chop;
        if (diag->unit_eta_out) {
            const double var          = m > 1 ? (sq - sum * sum / m) / m : 0;
            diag->unit_eta_out[index] = var > 0 ? peak / std::sqrt(var * 2 * std::log(m)) : 0;
        }
    }
};

template <class Encode>
int units(int64_t count, Diagnostics* diag, Encode encode) {
    int bad = 0;
    Moments total{};
    const int workers = std::min<int64_t>(omp_get_max_threads(), count);
#pragma omp parallel num_threads(workers) if (workers > 1) reduction(| : bad)
    {
        Moments local{};
#pragma omp for schedule(static)
        for (int64_t index = 0; index < count; ++index) {
            Unit unit{diag, local};
            bad |= !encode(index, unit);
        }
        if (diag && diag->moments_out) {
#pragma omp critical(ninfer_quant_merge)
            merge(total, local);
        }
    }
    if (diag && diag->moments_out) *diag->moments_out = total;
    return bad ? NINFER_QUANT_ERR_NONFINITE : NINFER_QUANT_OK;
}

int exponent(double floor, int minimum) {
    int e = std::max(minimum, std::ilogb(floor));
    return std::min(127, e + (std::ldexp(1., e) < floor));
}

template <bool Block>
int fp8_units(const void* input, int dtype, int64_t n, int64_t k, int scale_dtype, int mode,
              uint8_t* codes, void* scales, Diagnostics* diag) {
    constexpr int height = Block ? 128 : 1, width = Block ? 128 : 32;
    if (!input || !codes || !scales || n <= 0 || k <= 0 || n % height || k % width ||
        unsigned(dtype) > 1 || unsigned(mode) > 1 || unsigned(scale_dtype) > 1)
        return NINFER_QUANT_ERR_INVALID_ARG;
    const int64_t columns = k / width;
    return units(n / height * columns, diag, [&](int64_t index, Unit& unit) {
        const int64_t start = index / columns * height * k + index % columns * width;
        float peak          = 0;
        int bad             = 0;
        for (int i = 0; i < height; ++i) {
#pragma omp simd reduction(max : peak) reduction(| : bad)
            for (int j = 0; j < width; ++j) {
                float w = load(input, dtype, start + i * k + j);
                peak    = std::max(peak, std::abs(w));
                bad |= !std::isfinite(w);
            }
        }
        if (bad) return false;
        const double floor = double(peak) / 448;
        float s            = 0;
        if constexpr (Block) {
            if (peak) {
                if (mode)
                    s = std::ldexp(1.f, exponent(floor, -126));
                else if (!scale_dtype)
                    s = std::max(peak / 448.f, 0x1p-149f);
                else {
                    const auto u = bits(float(floor));
                    s = from_bits(std::max(1u, (u + 0x7fffu + ((u >> 16) & 1u)) >> 16) << 16);
                }
            }
            if (scale_dtype)
                static_cast<uint16_t*>(scales)[index] = bits(s) >> 16;
            else
                static_cast<float*>(scales)[index] = s;
        } else {
            const int e                          = peak ? exponent(floor, -127) : -127;
            static_cast<uint8_t*>(scales)[index] = e + 127;
            if (peak) s = std::ldexp(1.f, e);
        }
        for (int i = 0; i < height; ++i) {
            for (int j = 0; j < width; ++j) {
                const int64_t at = start + i * k + j;
                const float w    = load(input, dtype, at);
                codes[at]        = s ? fp8(w / s) : 0;
                if (diag) unit.add(w, decode(codes[at]) * s);
            }
        }
        if (diag) unit.finish(index, height * width);
        return true;
    });
}

constexpr uint32_t nf4_words[] = {
    0xbf800000, 0xbf3239b1, 0xbf066b30, 0xbeca32a0, 0xbe91a24d, 0xbe3d353f, 0xbdba7871, 0x00000000,
    0x3da2faff, 0x3e24cae3, 0x3e7c04dd, 0x3ead033a, 0x3ee1a4b8, 0x3f1007ab, 0x3f3913b3, 0x3f800000,
};

template <bool NF4>
double level(int q) {
    if constexpr (NF4) return from_bits(nf4_words[q]);
    return levels[q & 7];
}

template <bool NF4>
int nearest(double x, double s) {
    int q = 0;
    for (int step = NF4 ? 8 : 4; step; step /= 2) {
        const int mid    = q + step - 1;
        const double cut = (level<NF4>(mid) + level<NF4>(mid + 1)) * .5 * s;
        if (x > cut || (!NF4 && x == cut && (mid & 1))) q += step;
    }
    return q;
}

template <bool NF4>
int stored(const void* input, int dtype, int64_t matrices, int64_t per_matrix, double divisor,
           const float* divisors, uint8_t* codes, uint8_t* scales, Diagnostics* diag) {
    return units(matrices * per_matrix, diag, [&](int64_t index, Unit& unit) {
        const double d = divisors ? divisors[index / per_matrix] : divisor;
        float w[16];
        double x[16], peak = 0;
        for (int j = 0; j < 16; ++j) {
            w[j] = load(input, dtype, 16 * index + j);
            if (!std::isfinite(w[j])) return false;
            x[j] = (NF4 ? w[j] : std::abs(w[j])) * d;
            peak = std::max(peak, std::abs(x[j]));
        }
        int best = 0;
        if (peak) {
            constexpr double limit = NF4 ? 1 : 6;
            double loss            = INFINITY;
            auto consider          = [&](int word) {
                const double s = decode(word);
                double errors[16];
#pragma omp simd
                for (int j = 0; j < 16; ++j) {
                    const double r = x[j] - level<NF4>(nearest<NF4>(x[j], s)) * s;
                    errors[j]      = r * r;
                }
                // The G16 butterfly pairs halves first, then quarters.
                for (int h = 8; h; h >>= 1)
                    for (int i = 0; i < h; ++i) errors[i] += errors[i + h];
                if (errors[0] < loss || (errors[0] == loss && word < best)) {
                    loss = errors[0];
                    best = word;
                }
            };
            int lo = 1, hi = 126;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (decode(mid) * limit < peak)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            consider(lo);
            for (int word = lo - 1; word; --word) {
                const double clip = peak - limit * decode(word);
                if (clip * clip > loss) break;
                consider(word);
            }
            // Once every code rounds to zero, all larger words tie or lose.
            const double cutoff = peak * 2 / (NF4 ? level<true>(8) : .5);
            for (int word = lo + 1; word <= 126 && decode(word) <= cutoff; ++word) consider(word);
        }
        scales[index]  = best;
        const double s = decode(best);
        for (int j = 0; j < 16; ++j) {
            int code = best ? nearest<NF4>(x[j], s) : NF4 ? 7 : 0;
            if (!NF4 && best && std::signbit(w[j])) code |= 8;
            auto& b = codes[8 * index + j / 2];
            if (j % 2)
                b |= code << 4;
            else
                b = code;
            if (diag) {
                const double value = level<NF4>(code);
                unit.add(w[j], (!NF4 && code >= 8 ? -value : value) * s / d);
            }
        }
        if (diag) unit.finish(index, 16);
        return true;
    });
}

float half_value(int word) {
    return word < 1024 ? word * 0x1p-24f : from_bits((word + (112 << 10)) << 13);
}

template <int G>
double tree(double (&e)[G]) {
    for (int size = G; size > 1; size >>= 1)
        for (int i = 0; i < size / 2; ++i) e[i] = e[2 * i] + e[2 * i + 1];
    return e[0];
}

template <int Bits>
int grouped(const void* input, int dtype, int64_t n, int64_t k, int64_t pad, int8_t* codes,
            uint16_t* scales, Diagnostics* diag) {
    constexpr int G       = Bits == 8 ? 32 : 64;
    constexpr int L       = 1 << (Bits - 1);
    const int64_t columns = pad / G;
    return units(n * columns, diag, [&](int64_t index, Unit& unit) {
        const int64_t col = index % columns * G;
        const int m       = std::clamp<int64_t>(k - col, 0, G);
        double x[G]{}, peak = 0;
        for (int i = 0; i < m; ++i) {
            x[i] = load(input, dtype, index / columns * k + col + i);
            if (!std::isfinite(x[i])) return false;
            peak = std::max(peak, std::abs(x[i]));
        }
        int best    = 0;
        double loss = INFINITY;
        if (peak) {
            for (int sign : {1, -1}) {
                const int signbit = sign < 0 ? 0x8000 : 0;
                auto visit        = [&](auto&& self, int lo, int hi) -> void {
                    const double a = half_value(lo), b = half_value(hi);
                    const double clipped = peak - L * b;
                    if (clipped > 0 && clipped * clipped > loss) return;
                    double errors[G];
                    if (lo == hi) {
#pragma omp simd
                        for (int i = 0; i < G; ++i) {
                            // Half-integer thresholds times binary16 are exact in FP32.
                            const double y = sign * x[i];
                            const double q =
                                std::clamp(std::nearbyint(y / a), -double(L), double(L - 1));
                            const double r = y - q * a;
                            errors[i]      = r * r;
                        }
                        const double e = tree(errors);
                        const int word = signbit | lo;
                        if (e < loss || (e == loss && word < best)) {
                            best = word;
                            loss = e;
                        }
                        return;
                    }
                    // Lower bound over the entire interval. The closest reconstruction
                    // lies in [q*a,q*b] or [(q+1)*a,(q+1)*b] for q=floor(|x|/b).
                    const double inv = 1. / b;
#pragma omp simd
                    for (int i = 0; i < G; ++i) {
                        const double y     = std::abs(x[i]);
                        const double limit = sign * x[i] < 0 ? L : L - 1;
                        const double q     = std::min(limit, std::floor(y * inv));
                        const double left  = y - q * b;
                        const double r =
                            std::max(0., q < limit ? std::min(left, (q + 1) * a - y) : left);
                        errors[i] = r * r;
                    }
                    if (tree(errors) > loss) return;
                    const int mid = (lo + hi) / 2;
                    // Search near the unclipped scale first to tighten the incumbent.
                    if (half_value(mid) * L >= peak) {
                        self(self, lo, mid);
                        self(self, mid + 1, hi);
                    } else {
                        self(self, mid + 1, hi);
                        self(self, lo, mid);
                    }
                };
                visit(visit, 1, 0x7bff);
            }
        }
        scales[index]  = best;
        const double s = (best & 0x8000 ? -1 : 1) * half_value(best & 0x7fff);
        for (int i = 0; i < G; ++i) {
            const int q =
                best ? std::clamp(std::nearbyint(x[i] / s), -double(L), double(L - 1)) : 0;
            codes[index * G + i] = q;
            if (diag && i < m) unit.add(x[i], q * s);
        }
        if (diag) unit.finish(index, m);
        return true;
    });
}
} // namespace

extern "C" {
int32_t ninfer_quant_fp8_block128(const void* w, int dtype, int64_t n, int64_t k, int sd, int mode,
                                  int, uint8_t* codes, void* scales, Diagnostics* diag, void*) {
    return fp8_units<true>(w, dtype, n, k, sd, mode, codes, scales, diag);
}

int32_t ninfer_quant_mxfp8(const void* w, int dtype, int64_t n, int64_t k, int, uint8_t* codes,
                           uint8_t* scales, Diagnostics* diag, void*) {
    return fp8_units<false>(w, dtype, n, k, 0, 1, codes, scales, diag);
}

int32_t ninfer_quant_stored_scale(const void* w, int dtype, int64_t matrices, int64_t n, int64_t k,
                                  double d, const float* divisors, int flags, uint8_t* codes,
                                  uint8_t* scales, Diagnostics* diag, void*) {
    const bool nf4 = flags & NINFER_STORED_SCALE_NF4;
    if (!w || !codes || !scales || unsigned(dtype) > 1 || matrices <= 0 || n <= 0 || k <= 0 ||
        k % 16 || (divisors ? nf4 : !std::isfinite(d) || d <= 0))
        return NINFER_QUANT_ERR_INVALID_ARG;
    if (divisors)
        for (int64_t m = 0; m < matrices; ++m)
            if (!std::isfinite(divisors[m]) || divisors[m] <= 0)
                return NINFER_QUANT_ERR_INVALID_ARG;
    return (nf4 ? stored<true> : stored<false>)(w, dtype, matrices, n * (k / 16), d, divisors,
                                                codes, scales, diag);
}

int32_t ninfer_quant_grouped_fp16(const void* w, int dtype, int64_t n, int64_t k, int64_t pad,
                                  int width, int, int8_t* codes, uint16_t* scales,
                                  Diagnostics* diag, void*) {
    if (!w || !codes || !scales || unsigned(dtype) > 1 || n <= 0 || k <= 0 || pad < k ||
        pad % (width == 8 ? 32 : 64))
        return NINFER_QUANT_ERR_INVALID_ARG;
    auto fn = width == 4   ? grouped<4>
              : width == 5 ? grouped<5>
              : width == 6 ? grouped<6>
              : width == 8 ? grouped<8>
                           : nullptr;
    return fn ? fn(w, dtype, n, k, pad, codes, scales, diag) : NINFER_QUANT_ERR_INVALID_ARG;
}
}
