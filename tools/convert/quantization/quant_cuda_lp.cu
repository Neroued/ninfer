#include "quant_cuda.cuh"
#include <mutex>

namespace {
__device__ double power(double x, float p) {
    if (p == 0) return 1;
    if (p == .5f) return sqrt(x);
    if (p == 1) return x;
    if (p == 1.5f) return x * sqrt(x);
    double sq = x * x;
    if (p == 2) return sq;
    if (p == 2.5f) return sq * sqrt(x);
    if (p == 3) return sq * x;
    if (p == 3.5f) return sq * x * sqrt(x);
    if (p == 4) return sq * sq;
    return pow(x, double(p));
}

__device__ int mag(float a, bool lower) {
    if (lower)
        return (a > .25f) + (a > .75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) +
               (a > 5);
    return (a >= .25f) + (a >= .75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) +
           (a >= 5);
}

__device__ float level(int b) { return b <= 4 ? .5f * b : b == 5 ? 3.f : b == 6 ? 4.f : 6.f; }

struct Group {
    float x[8], h[8];
    bool lower;

    __device__ double loss(float s, float p) const {
        double cost = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float m = fabsf(x[i]);
            float q = level(mag(__fdiv_rn(m, s), lower));
            cost += h[i] * power(fabs(m - double(s) * q), p);
        }
        return warp(cost);
    }

    // During the grid search only the distance to the nearest level matters.
    // Compute exact ties during IRLS and final encoding.
    __device__ float cubic(float s) const {
        float cost      = 0;
        const float inv = 1.f / s;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float m = fabsf(x[i]), v = m * inv;
            float q = v < 2 ? rintf(v * 2) * .5f : v > 5 ? 6.f : fminf(4, rintf(v));
            float d = fabsf(fmaf(-s, q, m));
            cost += d * d * d;
        }
        return warp(cost);
    }
};

__global__ void fp4(Params a) {
    const int lane  = threadIdx.x % 32;
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (g >= a.n * (a.k / 256)) return;
    const bool fast     = a.flags & NINFER_FP4_FLAG_MAXABS_ONLY;
    const bool peaks    = !a.src && (a.flags & NINFER_FP4_FLAG_AUTO_G32_PEAKS);
    const bool lower    = a.src || (a.flags & NINFER_FP4_FLAG_LOWER_TIES);
    const int64_t start = g * 256 + lane;
    Group group;
    group.lower   = lower;
    float maximum = 0, extra = 0;
    bool bad = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = load(a.input, a.dtype, start + 32 * i);
        bad |= !isfinite(x);
        group.x[i] = x;
        group.h[i] = a.weights ? a.weights[start % a.k + 32 * i] : 1;
        if (a.weights && (!isfinite(group.h[i]) || group.h[i] <= 0)) atomicExch(a.invalid, 2);
        maximum = fmaxf(maximum, fabsf(x));
        if (peaks) {
            float v = warp<float, true>(fabsf(x));
            if (lane == i) extra = __fdiv_rn(v, 6);
        }
    }
    if (__any_sync(0xffffffff, bad)) {
        if (!lane) {
            if (a.moments) a.moments[g] = {};
            atomicExch(a.invalid, 1);
        }
        return;
    }
    if (a.src && lane < 8) {
        extra = a.src[g * 8 + lane];
        if (!isfinite(extra) || extra < 0) atomicExch(a.invalid, 2);
    }
    maximum    = warp<float, true>(maximum);
    float base = __fdiv_rn(maximum, 6);
    float best = !maximum ? 1 : base ? base : 1e-30f;
    if (!fast && maximum) {
        const float p      = a.lp > 0 ? a.lp : 3;
        const double alpha = a.alpha == .45f ? .45 : a.alpha > 0 ? a.alpha : .35;
        const float floor = fmaxf(1e-30f, float(base * alpha)), upper = float(base * 1.15);
        const int steps  = a.grid > 0 ? a.grid : 20;
        const int retain = a.src && (a.flags & NINFER_FP4_FLAG_RETAIN_G32_GRID) ? 16 : 0;
        const int count  = steps + retain + (a.src || peaks ? 8 : 0);
        const bool cubic = p == 3 && !a.weights && maximum > 1e-10f && maximum < 1e10f;
        double loss      = INFINITY;
        for (int i = 0; i < count; ++i) {
            float s;
            if (!i)
                s = best;
            else if (i < steps) {
                double ratio =
                    i == steps - 1 ? alpha : 1. - __dmul_rn(i, (1. - alpha) / (steps - 1));
                s = fmaxf(floor, float(base * ratio));
            } else if (i < steps + retain)
                s = fmaxf(floor, base * ((31 + steps - i) / 32.f));
            else
                s = __shfl_sync(0xffffffff, extra, i - steps - retain);
            // The largest G32 peak repeats the G256 anchor.
            if (!s || (i && (s == base || s == best))) continue;
            double cost = cubic ? group.cubic(s) : group.loss(s, p);
            bool better = cost < loss;
            if (cubic && i && s != best && fabs(cost - loss) <= 1.e-6 * loss)
                better = group.loss(s, p) < group.loss(best, p);
            if (better) {
                loss = cost;
                best = s;
            }
        }

        const int iterations = a.refine < 0 ? (p == 2 ? 6 : 4) : a.refine;
        if (cubic) {
            // Solve IRLS for a correction to s. The centered numerator avoids
            // cancellation when a nearly exact source grid is refined.
            double prev = INFINITY;
            float s     = best;
            for (int i = 0; i <= iterations; ++i) {
                double num = 0, den = 0, cost = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float x  = fabsf(group.x[j]);
                    float v  = __fdiv_rn(x, s);
                    float q  = level(mag(v, lower));
                    double r = x - double(s) * q, d = fabs(r), wq = q * d;
                    num += wq * r;
                    den += wq * q;
                    cost += d * d * d;
                }
                cost = warp(cost);
                if (cost >= prev) break;
                best = s;
                prev = cost;
                if (i == iterations) break;
                num = warp(num);
                den = warp(den);
                if (!den) break;
                s = fminf(upper, fmaxf(floor, float(double(s) + num / den)));
                if (s == best) break;
            }
        } else
            for (int i = 0; i < iterations && floor <= upper; ++i) {
                double num = 0, den = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float m = fabsf(group.x[j]), q = level(mag(__fdiv_rn(m, best), lower));
                    double d  = fabs(m - double(best) * q);
                    double wq = double(group.h[j]) * q * power(p < 2 ? fmax(d, 1e-30) : d, p - 2);
                    num += wq * m;
                    den += wq * q;
                }
                num = warp(num);
                den = warp(den);
                if (!den) break;
                float s = fminf(upper, fmaxf(floor, float(num / den)));
                if (s == best) break;
                double cost = group.loss(s, p);
                if (cost >= loss) break;
                loss = cost;
                best = s;
            }
    }
    if (!lane) static_cast<float*>(a.scales)[g] = best;
    Stats stats;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = group.x[i], z = __fdiv_rn(x, best);
        int b     = mag(fabsf(z), lower) | (z < 0 ? 8 : 0);
        int other = __shfl_xor_sync(0xffffffff, b, 1);
        if (!(lane % 2)) static_cast<uint8_t*>(a.codes)[(start + 32 * i) / 2] = b | (other << 4);
        if (a.moments || a.eta || a.chop)
            stats.add(x, copysignf(level(b & 7) * best, x), 32 * i + lane, maximum, a.threshold);
    }
    if (a.moments || a.eta || a.chop) stats.store<false>(a, g, 256, maximum);
}

struct Row {
    const void* data;
    int dtype;
    int64_t size;
    float pos, neg;

    __device__ float operator[](int64_t j) const { return load(data, dtype, j); }

    __device__ float peak() const { return fmaxf(pos, neg); }

    template <bool weighted>
    __device__ bool init(const Params& a, bool stage) {
        extern __shared__ uint32_t storage[];
        dtype = a.dtype;
        size  = a.k;
        data  = static_cast<const char*>(a.input) + blockIdx.x * size * (dtype ? 2 : 4);
        pos = neg = 0;
        bool bad  = false;
        for (int64_t j = threadIdx.x; j < size; j += threads) {
            float x = (*this)[j];
            bad |= !isfinite(x);
            if (weighted && a.weights && (!isfinite(a.weights[j]) || a.weights[j] <= 0))
                atomicExch(a.invalid, 2);
            pos = fmaxf(pos, x);
            neg = fmaxf(neg, -x);
            if (stage) {
                if (dtype)
                    reinterpret_cast<uint16_t*>(storage)[j] = __float_as_uint(x) >> 16;
                else
                    storage[j] = __float_as_uint(x);
            }
        }
        if (__syncthreads_or(bad)) {
            if (!threadIdx.x) {
                if (a.moments) a.moments[blockIdx.x] = {};
                atomicExch(a.invalid, 1);
            }
            return false;
        }
        if (stage) data = storage;
        pos = reduce<true, true>(pos);
        neg = reduce<true, true>(neg);
        return true;
    }

    __device__ float tail() const {
        double sum = 0, sq = 0;
        for (int64_t j = threadIdx.x; j < size; j += threads) {
            double x = (*this)[j];
            sum += x;
            sq += x * x;
        }
        return eta(reduce<true>(sum), reduce<true>(sq), peak(), size);
    }
};

struct Integer {
    float lo, hi;

    __device__ float code(float v) const { return fminf(hi, fmaxf(lo, rintf(v))); }

    __device__ double loss(const Row& row, const float* h, float s, float p) const {
        double sum = 0;
        for (int64_t j = threadIdx.x; j < row.size; j += threads) {
            float x = row[j], q = code(__fdiv_rn(x, s));
            sum += (h ? h[j] : 1) * power(fabs(x - double(s) * q), p);
        }
        return reduce<true>(sum);
    }
};

template <int twice_p>
__device__ float irls_weight(float r) {
    if constexpr (twice_p == 6) return r;
    if constexpr (twice_p == 8) return r * r;
    float root;
    asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(root) : "f"(r));
    return r * root;
}

// Process the two 16-point grids together. A warp owns four candidates,
// amortizing each shared-memory load across four independent residuals.
template <int twice_p>
__device__ float tier(const Row& row, Integer q, int refine) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float pos = fmaxf(__fdiv_rn(row.pos, 7), row.neg * .125f);
    const float neg = fmaxf(__fdiv_rn(row.neg, 7), row.pos * .125f);
    float scale[4], inv[4], cost[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int index = (w % 4) * 4 + i;
        scale[i]  = float((w < 4 ? pos : -neg) * (1. - __dmul_rn(index, .5 / 15)));
        inv[i]    = __frcp_rn(scale[i]);
    }
#pragma unroll 4
    for (int j = lane; j < row.size; j += 32) {
        float x = row[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float code = q.code(x * inv[i]);
            float d    = fabsf(fmaf(-scale[i], code, x));
            cost[i] += irls_weight<twice_p>(d) * (d * d);
        }
    }
    __shared__ float errors[32], scales[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float value = warp(cost[i]);
        if (!lane) {
            errors[4 * w + i] = value;
            scales[4 * w + i] = scale[i];
        }
    }
    __syncthreads();
    float chosen = 0, loss = INFINITY;
#pragma unroll 1
    for (int sign = 0; sign < 2; ++sign) {
        float value = errors[lane];
        float best  = -warp<float, true>(lane / 16 == sign ? -value : -INFINITY);
        int index   = __ffs(__ballot_sync(0xffffffff, lane / 16 == sign && value == best)) - 1;
        float s = scales[index], prev = INFINITY;
        // If FP32 reductions cannot separate neighboring minima, resolve
        // their order using the original residuals.
        unsigned close =
            __ballot_sync(0xffffffff, lane / 16 == sign && fabsf(value - best) <= best * 2.e-6f);
        if (__popc(close) > 1) {
            double exact = INFINITY;
            while (close) {
                int idx         = __ffs(close) - 1;
                float candidate = scales[idx];
                double err      = q.loss(row, nullptr, candidate, .5f * twice_p);
                if (err < exact) {
                    exact = err;
                    s     = candidate;
                }
                close &= close - 1;
            }
        }
        float accepted = s;
        float base     = sign ? neg : pos;
        for (int i = 0; i <= refine; ++i) {
            float sum = 0, num = 0, den = 0;
            float reciprocal = __frcp_rn(s);
#pragma unroll 4
            for (int j = threadIdx.x; j < row.size; j += threads) {
                float x = row[j];
                float z = x * reciprocal;
                // Correct reciprocal multiplication at half-integer boundaries.
                float mid = floorf(z) + .5f;
                if (fabsf(z - mid) < 2e-6f) z = __fdiv_rn(x, s);
                float code   = q.code(z);
                float r      = fmaf(-s, code, x);
                float weight = irls_weight<twice_p>(fabsf(r));
                num += (weight * code) * r;
                den += (weight * code) * code;
                sum += weight * (r * r);
            }
            sum = reduce<true>(sum);
            if (i && fabsf(sum - prev) <= prev * 1e-6f) {
                // Close calls are common near the L3 optimum. Compare the
                // difference directly to avoid cancellation of two row sums.
                double diff = 0;
                for (int j = threadIdx.x; j < row.size; j += threads) {
                    float x  = row[j];
                    double u = fabs(x - double(s) * q.code(__fdiv_rn(x, s)));
                    double v = fabs(x - double(accepted) * q.code(__fdiv_rn(x, accepted)));
                    if constexpr (twice_p == 6) diff += u * u * u - v * v * v;
                    if constexpr (twice_p == 7) diff += u * u * u * sqrt(u) - v * v * v * sqrt(v);
                    if constexpr (twice_p == 8) diff += (u * u - v * v) * (u * u + v * v);
                }
                if (reduce<true>(diff) >= 0) break;
            } else if (sum >= prev)
                break;
            accepted = s;
            prev     = sum;
            if (i == refine) break;
            num = reduce<true>(num);
            den = reduce<true>(den);
            if (!den) break;
            // Near a rounding midpoint the next IRLS step may appear to
            // improve by only one ULP. Resolve it before testing convergence.
            const double trial = double(s) + double(num) / den;
            float candidate    = float(trial);
            const float ulp =
                __uint_as_float(__float_as_uint(fabsf(candidate)) + 1) - fabsf(candidate);
            // The centered update loses precision when residual energy approaches
            // the fitted signal. Long reductions also widen the rounding window.
            const double window = row.size > 8192 ? .35 : .42;
            if (fabs(trial - candidate) > window * ulp || sum > .10f * den * s * s ||
                fabsf(candidate - s) > .015625f * fabsf(s)) {
                double numerator = 0, denominator = 0;
                for (int j = threadIdx.x; j < row.size; j += threads) {
                    const float x = row[j];
                    float z       = x * reciprocal;
                    if (fabsf(z - (floorf(z) + .5f)) < 2e-6f) z = __fdiv_rn(x, s);
                    const float code = q.code(z);
                    const double d   = fabs(x - double(s) * code);
                    double weight    = twice_p == 6 ? d : d * d;
                    if constexpr (twice_p == 7) {
                        // One Newton step from a reciprocal square root gives
                        // more than 40 significant bits for the FP32 update.
                        const double t    = rsqrtf(fmaxf(float(d), 0x1p-126f));
                        const double root = d * t;
                        weight            = d * (root + (.5 * root) * (1. - root * t));
                    }
                    numerator += x * (code * weight);
                    denominator += code * (code * weight);
                }
                numerator   = reduce<true>(numerator);
                denominator = reduce<true>(denominator);
                candidate   = float(numerator / denominator);
            }
            s = copysignf(fminf(base, fmaxf(.5f * base, fabsf(candidate))), s);
            if (s == accepted) break;
        }
        bool better = prev < loss;
        if (sign && fabsf(prev - loss) <= loss * 2.e-6f) {
            // Cancel identical terms before reduction so swapping the two
            // extreme values on an otherwise symmetric grid preserves ties.
            double diff = 0;
            for (int j = threadIdx.x; j < row.size; j += threads) {
                const float x  = row[j];
                const double u = fabs(x - double(accepted) * q.code(__fdiv_rn(x, accepted)));
                const double v = fabs(x - double(chosen) * q.code(__fdiv_rn(x, chosen)));
                diff += __dsub_rn(power(u, .5f * twice_p), power(v, .5f * twice_p));
            }
            better = reduce<true>(diff) < 0;
        }
        if (better) {
            chosen = accepted;
            loss   = prev;
        }
    }
    return chosen;
}

__device__ float select_integer(const Params& a, const Row& row, Integer quant, bool fast,
                                bool sym) {
    const bool flip = !sym && (a.flags & NINFER_INT_FLAG_ALLOW_NEG_SCALE);
    float p         = a.lp > 0 ? a.lp : a.k <= 2048 ? 3 : a.k <= 8192 ? 3.5f : 4;
    if (!fast && a.lp <= 0 && (a.flags & NINFER_INT_FLAG_AUTO_HEAVY_TAIL_BUMP) && row.tail() > 2.2f)
        p = fminf(4, p + .5f);
    if (fast) p = 2;
    const double alpha = a.alpha > 0 ? a.alpha : p >= 3 ? .5 : .3;
    const int steps    = fast ? 1 : a.grid > 0 ? a.grid : p >= 3 ? 16 : 24;
    const int refine   = fast ? 0 : a.refine < 0 ? 4 : a.refine;
    if (flip && steps == 16 && alpha == .5 && !a.weights && row.peak() > 1e-7f &&
        row.peak() < 1e7f && row.size <= 49152) {
        if (p == 3) return tier<6>(row, quant, refine);
        if (p == 3.5f) return tier<7>(row, quant, refine);
        if (p == 4) return tier<8>(row, quant, refine);
    }
    float chosen = 0;
    double best  = INFINITY;
    for (int sign = 0; sign <= int(flip); ++sign) {
        const float base  = fmaxf(0x1p-149f, fmaxf(__fdiv_rn(sign ? row.neg : row.pos, quant.hi),
                                                   __fdiv_rn(sign ? row.pos : row.neg, -quant.lo)));
        const float floor = fmaxf(0x1p-149f, float(base * alpha));
        float s           = sign ? -base : base;
        double loss       = INFINITY;
        {
            for (int i = 0; i < steps; ++i) {
                double ratio = !i               ? 1.
                               : i == steps - 1 ? alpha
                                                : 1. - __dmul_rn(i, (1. - alpha) / (steps - 1));
                float cand   = copysignf(fmaxf(floor, float(base * ratio)), s);
                double cost  = quant.loss(row, a.weights, cand, p);
                if (cost < loss) {
                    loss = cost;
                    s    = cand;
                }
            }
        }
        for (int i = 0; i < refine; ++i) {
            double num = 0, den = 0;
            for (int64_t j = threadIdx.x; j < a.k; j += threads) {
                float x = row[j], q = quant.code(__fdiv_rn(x, s));
                double d  = fabs(x - double(s) * q);
                double wq = double(a.weights ? a.weights[j] : 1) * q *
                            power(p < 2 ? fmax(d, 1e-30) : d, p - 2);
                num += wq * x;
                den += wq * q;
            }
            num = reduce<true>(num);
            den = reduce<true>(den);
            if (!den) break;
            float cand = copysignf(fminf(base, fmaxf(floor, float(fabs(num / den)))), s);
            if (cand == s) break;
            double cost = quant.loss(row, a.weights, cand, p);
            if (cost >= loss) break;
            s    = cand;
            loss = cost;
        }
        if (loss < best) {
            best   = loss;
            chosen = s;
        }
    }
    return chosen;
}

// Compare both orientations in one read of the row. Both losses use
// the same FP64 residuals and reduction order as the general search.
__device__ float int8_scale(const Params& a, const Row& row, Integer quant) {
    const float pos =
        fmaxf(0x1p-149f, fmaxf(__fdiv_rn(row.pos, quant.hi), __fdiv_rn(row.neg, -quant.lo)));
    if (quant.lo == -quant.hi || !(a.flags & NINFER_INT_FLAG_ALLOW_NEG_SCALE)) return pos;
    const float neg =
        -fmaxf(0x1p-149f, fmaxf(__fdiv_rn(row.neg, quant.hi), __fdiv_rn(row.pos, -quant.lo)));
    double plus = 0, minus = 0;
#pragma unroll 4
    for (int64_t j = threadIdx.x; j < row.size; j += threads) {
        const float x  = row[j];
        const double d = x - double(pos) * quant.code(__fdiv_rn(x, pos));
        const double e = x - double(neg) * quant.code(__fdiv_rn(x, neg));
        plus += d * d;
        minus += e * e;
    }
    return reduce<true>(minus) < reduce<true>(plus) ? neg : pos;
}

template <bool packed>
__global__ __launch_bounds__(threads, 3) void integer(Params a, bool stage) {
    Row row;
    if (!row.init<packed>(a, stage)) return;
    bool sym = a.flags & NINFER_INT_FLAG_SYMMETRIC;
    float hi = packed ? 7 : 127;
    Integer quant{-hi - float(!sym), hi};
    float s = 0;
    if (row.peak()) {
        if constexpr (packed)
            s = select_integer(a, row, quant, a.flags & NINFER_INT_FLAG_MAXABS_ONLY, sym);
        else
            s = int8_scale(a, row, quant);
    }
    if (!threadIdx.x) static_cast<float*>(a.scales)[blockIdx.x] = s;
    Stats stats;
    for (int64_t j = threadIdx.x; j < a.k; j += threads) {
        const float x        = row[j];
        const int q          = s ? int(quant.code(__fdiv_rn(x, s))) : 0;
        const int64_t offset = blockIdx.x * a.k + j;
        if constexpr (packed) {
            int other = __shfl_xor_sync(__activemask(), q, 1);
            if (!(j % 2))
                static_cast<uint8_t*>(a.codes)[offset / 2] = (q & 15) | ((other & 15) << 4);
        } else
            static_cast<int8_t*>(a.codes)[offset] = q;
        if (a.moments || a.eta || a.chop) stats.add(x, q * s, j, row.peak(), a.threshold);
    }
    if (a.moments || a.eta || a.chop) stats.store<true>(a, blockIdx.x, a.k, row.peak());
}

__device__ unsigned ceil_bf16(double x) {
    unsigned word = __float_as_uint(float(x)) >> 16;
    return word + (__uint_as_float(word << 16) < x);
}

__device__ float fp8_value(unsigned b) {
    __nv_fp8_e4m3 value;
    value.__x = b;
    return float(value);
}

__device__ unsigned pair_codes(float x, float y, float s) {
    return s ? __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(x, s), __fdiv_rn(y, s)),
                                        __NV_SATFINITE, __NV_E4M3)
             : 0;
}

__device__ unsigned phase(const Params& a, const Row& row) {
    if (a.mode == 2 && !row.peak()) {
        const float* src = a.src + int64_t(blockIdx.x / a.block_rows) * a.count;
        for (int i = threadIdx.x; i < a.count; i += threads)
            if (!isfinite(src[i]) || src[i] < 0) atomicExch(a.invalid, 2);
    }
    if (!row.peak()) return 0;
    const double floor = double(row.peak()) / 448;
    if (!a.mode) {
        unsigned u = __float_as_uint(float(floor));
        return max(1u, (u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
    const int e         = max(-126, ilogb(floor));
    const unsigned pow2 = (e + 127 + (ldexp(1., e) < floor)) << 7;
    if (a.mode == 1) return pow2;
    const unsigned minimum = ceil_bf16(floor);
    const float* src       = a.src + int64_t(blockIdx.x / a.block_rows) * a.count;
    // All minimally shifted source scales lie in one octave (<=129 BF16 words).
    __shared__ unsigned seen[5];
    if (threadIdx.x < 5) seen[threadIdx.x] = 0;
    __syncthreads();
    unsigned best = minimum;
    double loss   = INFINITY;
    for (int i = -2; i < a.count; ++i) {
        unsigned word = i == -2 ? minimum : pow2;
        if (i >= 0) {
            if (!isfinite(src[i]) || src[i] < 0) {
                if (!threadIdx.x) atomicExch(a.invalid, 2);
                continue;
            }
            if (!src[i]) continue;
            double s = ldexp(double(src[i]), ilogb(floor) - ilogb(double(src[i])));
            word     = ceil_bf16(s < floor ? 2 * s : s);
        }
        unsigned offset = word - minimum, mask = 1u << (offset % 32);
        if (offset <= 128) {
            if (seen[offset / 32] & mask) continue;
            __syncthreads();
            if (!threadIdx.x) seen[offset / 32] |= mask;
            __syncthreads();
        }
        float s    = __uint_as_float(word << 16);
        double err = 0;
        for (int64_t j = threadIdx.x * 2; j < a.k; j += 2 * threads) {
            float x = row[j], y = j + 1 < a.k ? row[j + 1] : 0;
            unsigned b = pair_codes(x, y, s);
            double dx = x - double(s) * fp8_value(b & 255), dy = y - double(s) * fp8_value(b >> 8);
            err += dx * dx + dy * dy;
        }
        err = reduce<true>(err);
        if (err < loss) {
            loss = err;
            best = word;
        }
    }
    return best;
}

template <bool Search>
__global__ void fp8(Params a, bool stage) {
    Row row;
    if (!row.init<false>(a, Search && stage)) return;
    if constexpr (!Search) a.mode = 0;
    unsigned word = phase(a, row);
    if (!threadIdx.x) static_cast<uint16_t*>(a.scales)[blockIdx.x] = word;
    float s = __uint_as_float(word << 16);
    Stats stats;
    for (int64_t j = threadIdx.x * 2; j < a.k; j += 2 * threads) {
        float x = row[j], y = j + 1 < a.k ? row[j + 1] : 0;
        unsigned b = pair_codes(x, y, s);
        auto* out  = static_cast<uint8_t*>(a.codes) + blockIdx.x * a.k + j;
        out[0]     = b;
        if (j + 1 < a.k) out[1] = b >> 8;
        if (a.moments || a.eta || a.chop) {
            stats.add(x, fp8_value(b & 255) * s, j, row.peak(), a.threshold);
            if (j + 1 < a.k) stats.add(y, fp8_value(b >> 8) * s, j + 1, row.peak(), a.threshold);
        }
    }
    if (a.moments || a.eta || a.chop) stats.store<true>(a, blockIdx.x, a.k, row.peak());
}

enum class Format { FP4, INT4, INT8, FP8 };

struct DynamicSmemConfig {
    int max_dynamic  = 0;
    int static_smem  = 0;
    bool initialized = false;
};

int configure_dynamic_smem(const void* kernel, int slot, int64_t requested_bytes) {
    if (requested_bytes <= 0) return 0;
    static std::mutex mu;
    static DynamicSmemConfig cache[64][2];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return -1;
    std::lock_guard<std::mutex> lock(mu);
    DynamicSmemConfig& cfg = cache[dev][slot];
    if (!cfg.initialized) {
        cudaFuncAttributes attr{};
        int max_optin = 0;
        if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess ||
            cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
                cudaSuccess)
            return -1;
        cfg.static_smem = static_cast<int>(attr.sharedSizeBytes);
        int limit       = max_optin > cfg.static_smem ? max_optin - cfg.static_smem : 0;
        cfg.max_dynamic = limit < 96 * 1024 ? limit : 96 * 1024;
        if (cfg.max_dynamic > 0 && cfg.max_dynamic + cfg.static_smem > 48 * 1024) {
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     cfg.max_dynamic) != cudaSuccess)
                return -1;
        }
        cfg.initialized = true;
    }
    return requested_bytes <= cfg.max_dynamic ? static_cast<int>(requested_bytes) : 0;
}

int run_row(Params a, Format fmt, Diag* diag, void* handle) {
    if (!a.input || !a.codes || !a.scales || a.n <= 0 || a.k <= 0 ||
        (a.dtype != 0 && a.dtype != 1) || (fmt == Format::FP4 && a.k % 256) ||
        (fmt == Format::INT4 && a.k % 2) || a.mode < 0 || a.mode > 2 ||
        (a.mode == 2 && (!a.src || a.block_rows <= 0 || a.count <= 0)))
        return NINFER_QUANT_ERR_INVALID_ARG;
    const int64_t count = fmt == Format::FP4 ? a.n * (a.k / 256) : a.n;
    return run(a, count, diag, handle, [=](Params a, cudaStream_t stream) {
        if (fmt == Format::FP4)
            fp4<<<(count + 3) / 4, 128, 0, stream>>>(a);
        else {
            const int64_t bytes = a.k * (a.dtype ? 2 : 4);
            int smem            = 0;
            if (fmt == Format::INT4 || a.mode == 2) {
                const void* fn = fmt == Format::INT4 ? reinterpret_cast<const void*>(integer<true>)
                                                     : reinterpret_cast<const void*>(fp8<true>);
                smem           = configure_dynamic_smem(fn, fmt == Format::INT4 ? 0 : 1, bytes);
                if (smem < 0) return false;
            }
            if (fmt == Format::INT4)
                integer<true><<<count, threads, smem, stream>>>(a, smem != 0);
            else if (fmt == Format::INT8)
                integer<false><<<count, threads, 0, stream>>>(a, false);
            else if (!a.mode)
                fp8<false><<<count, threads, 0, stream>>>(a, false);
            else
                fp8<true><<<count, threads, smem, stream>>>(a, smem != 0);
        }

        return true;
    });
}
} // namespace

extern "C" {
uint64_t ninfer_quant_capabilities() { return capabilities; }

int32_t ninfer_quant_memory_space() { return NINFER_QUANT_MEM_DEVICE; }

const char* ninfer_quant_backend_name() { return "cuda"; }

int32_t ninfer_quant_fp4_g256(const void* w, int d, int64_t n, int64_t k, const float* src,
                              const float* h, float p, float alpha, int grid, int refine, int flags,
                              uint8_t* codes, float* scales, Diag* diag, void* stream) {
    return run_row({w, d, n, k, codes, scales, flags, src, h, p, alpha, grid, refine}, Format::FP4,
                   diag, stream);
}

int32_t ninfer_quant_int4_row(const void* w, int d, int64_t n, int64_t k, const float* h, float p,
                              float alpha, int grid, int refine, int flags, uint8_t* codes,
                              float* scales, Diag* diag, void* stream) {
    return run_row({w, d, n, k, codes, scales, flags, nullptr, h, p, alpha, grid, refine},
                   Format::INT4, diag, stream);
}

int32_t ninfer_quant_int8_row(const void* w, int d, int64_t n, int64_t k, int flags, int8_t* codes,
                              float* scales, Diag* diag, void* stream) {
    return run_row({w, d, n, k, codes, scales, flags}, Format::INT8, diag, stream);
}

int32_t ninfer_quant_fp8_row(const void* w, int d, int64_t n, int64_t k, int mode, const float* src,
                             int rows, int count, int flags, uint8_t* codes, uint16_t* scales,
                             Diag* diag, void* stream) {
    Params a{w, d, n, k, codes, scales, flags, src};
    a.mode       = mode;
    a.block_rows = rows;
    a.count      = count;
    return run_row(a, Format::FP8, diag, stream);
}
}

namespace {
__device__ int covering_exponent(float peak, int minimum) {
    // 448 = 1.75 * 2^8. Widening normalizes even FP32 subnormals. Compare
    // the FP64 significand directly to avoid rounding a value just above 448.
    const double v        = peak;
    const int exp         = (__double2hiint(v) >> 20) - 1023;
    const double boundary = __hiloint2double(((exp + 1023) << 20) | 0xc0000, 0);
    return max(minimum, exp - 8 + (v > boundary));
}

template <bool Diagnostics>
__global__ void block128(Params a, int scale_dtype) {
    constexpr int size    = 128 * 128;
    const int64_t columns = a.k / 128;
    const int64_t start   = blockIdx.x / columns * (128 * a.k) + blockIdx.x % columns * 128;
    float peak            = 0;
    bool bad              = false;
#pragma unroll 4
    for (int j = threadIdx.x; j < size; j += threads) {
        const float x = load(a.input, a.dtype, start + (j / 128) * a.k + j % 128);
        bad |= !isfinite(x);
        peak = fmaxf(peak, fabsf(x));
    }
    if (__syncthreads_or(bad)) {
        if (!threadIdx.x) {
            if (a.moments) a.moments[blockIdx.x] = {};
            atomicExch(a.invalid, 1);
        }
        return;
    }
    peak    = reduce<true, true>(peak);
    float s = 0;
    if (peak) {
        if (a.mode)
            s = __uint_as_float((covering_exponent(peak, -126) + 127) << 23);
        else if (!scale_dtype)
            s = fmaxf(0x1p-149f, __fdiv_rn(peak, 448.f));
        else {
            const unsigned u = __float_as_uint(float(double(peak) / 448.));
            s = __uint_as_float(max(1u, (u + 0x7fffu + ((u >> 16) & 1u)) >> 16) << 16);
        }
    }
    if (!threadIdx.x) {
        if (scale_dtype)
            static_cast<uint16_t*>(a.scales)[blockIdx.x] = __float_as_uint(s) >> 16;
        else
            static_cast<float*>(a.scales)[blockIdx.x] = s;
    }
    Stats stats;
#pragma unroll 4
    for (int j = threadIdx.x; j < size; j += threads) {
        const int64_t index = start + (j / 128) * a.k + j % 128;
        const float x       = load(a.input, a.dtype, index);
        const uint8_t b = s ? __nv_cvt_float_to_fp8(__fdiv_rn(x, s), __NV_SATFINITE, __NV_E4M3) : 0;
        static_cast<uint8_t*>(a.codes)[index] = b;
        if constexpr (Diagnostics) stats.add(x, fp8_value(b) * s, j, peak, a.threshold);
    }
    if constexpr (Diagnostics) stats.store<true>(a, blockIdx.x, size, peak);
}

template <bool Diagnostics>
__global__ void mx(Params a, int64_t groups) {
    const int64_t index = int64_t(blockIdx.x) * threads + threadIdx.x;
    const int64_t g     = index / 32;
    if (g >= groups) return;
    const int lane = threadIdx.x % 32;
    const float x  = load(a.input, a.dtype, index);
    if (__any_sync(0xffffffff, !isfinite(x))) {
        if (!lane) {
            if (a.moments) a.moments[g] = {};
            atomicExch(a.invalid, 1);
        }
        return;
    }
    const float peak = warp<float, true>(fabsf(x));
    const int e      = peak ? covering_exponent(peak, -127) : -127;
    if (!lane) static_cast<uint8_t*>(a.scales)[g] = e + 127;
    // The inverse is exactly representable for every reachable input exponent.
    const float inv = __uint_as_float((127 - e) << 23);
    const uint8_t b =
        peak ? __nv_cvt_float_to_fp8(__fmul_rn(x, inv), __NV_SATFINITE, __NV_E4M3) : 0;
    static_cast<uint8_t*>(a.codes)[index] = b;
    if constexpr (Diagnostics) {
        Stats stats;
        const float s = e == -127 ? 0x1p-127f : __uint_as_float((e + 127) << 23);
        stats.add(x, fp8_value(b) * s, lane, peak, a.threshold);
        stats.store<false>(a, g, 32, peak);
    }
}
} // namespace

extern "C" int32_t ninfer_quant_fp8_block128(const void* w, int dtype, int64_t n, int64_t k, int sd,
                                             int mode, int flags, uint8_t* codes, void* scales,
                                             Diag* diag, void* stream) {
    if (n % 128 || k % 128 || unsigned(mode) > 1 || unsigned(sd) > 1)
        return NINFER_QUANT_ERR_INVALID_ARG;
    Params a{w, dtype, n, k, codes, scales, flags};
    a.mode              = mode;
    const int64_t count = n / 128 * (k / 128);
    return run(a, count, diag, stream, [=](Params a, cudaStream_t st) {
        if (diag)
            block128<true><<<count, threads, 0, st>>>(a, sd);
        else
            block128<false><<<count, threads, 0, st>>>(a, sd);
        return true;
    });
}

extern "C" int32_t ninfer_quant_mxfp8(const void* w, int dtype, int64_t n, int64_t k, int flags,
                                      uint8_t* codes, uint8_t* scales, Diag* diag, void* stream) {
    if (k % 32) return NINFER_QUANT_ERR_INVALID_ARG;
    const int64_t count = n * (k / 32);
    return run({w, dtype, n, k, codes, scales, flags}, count, diag, stream,
               [=](Params a, cudaStream_t st) {
                   const int64_t blocks = (count + warps - 1) / warps;
                   if (diag)
                       mx<true><<<blocks, threads, 0, st>>>(a, count);
                   else
                       mx<false><<<blocks, threads, 0, st>>>(a, count);
                   return true;
               });
}
