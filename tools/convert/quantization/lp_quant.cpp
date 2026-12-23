#include "lp_quant_abi.h"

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
uint32_t ninfer_lp_quant_abi_version() { return NINFER_LP_QUANT_ABI_VERSION; }

int32_t ninfer_lp_quant_memory_space() { return NINFER_QUANT_MEM_HOST; }

const char* ninfer_lp_quant_backend_name() { return "cpu_openmp"; }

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
}
