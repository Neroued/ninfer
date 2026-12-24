#include "quant_cuda.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kMaxFp16MagWord = 0x7bff; // 65504.0

__device__ __forceinline__ float fp16_mag_to_float(int word) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(word)));
}

__device__ __forceinline__ int fp16_ceil_word(double target) {
    if (target <= double(fp16_mag_to_float(1))) return 1;
    if (target >= 65504.0) return kMaxFp16MagWord;
    int low = 1, high = kMaxFp16MagWord;
    while (low < high) {
        const int mid = (low + high) >> 1;
        if (double(fp16_mag_to_float(mid)) < target)
            low = mid + 1;
        else
            high = mid;
    }
    return low;
}

__device__ __forceinline__ int fp16_nearest_word(double target) {
    if (target <= double(fp16_mag_to_float(1))) return 1;
    if (target >= 65504.0) return kMaxFp16MagWord;
    const int hi = fp16_ceil_word(target);
    if (hi == 1) return 1;
    const double d_hi = double(fp16_mag_to_float(hi)) - target;
    const double d_lo = target - double(fp16_mag_to_float(hi - 1));
    return (d_lo <= d_hi) ? (hi - 1) : hi;
}

__device__ __forceinline__ float incumbent_upper_bound(double error) {
    // One outward FP32 ULP covers the FP64 squared-error rounding and five/six
    // binary-tree reduction steps. Overflow safely disables pruning.
    const float rounded = __double2float_ru(error);
    return isfinite(rounded) ? __int_as_float(__float_as_int(rounded) + 1) : rounded;
}

__device__ __forceinline__ double warp_sum_f64(double value) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

__device__ __forceinline__ float warp_sum_rd_f32(float value) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1)
        value = __fadd_rd(value, __shfl_xor_sync(0xffffffffu, value, offset));
    return value;
}

__device__ __forceinline__ float warp_max_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    return value;
}

template <int QMin, int QMax>
__device__ __forceinline__ int nearest_code_fp64(double y, double a) {
    const double u = y / a;
    if (u <= double(QMin)) return QMin;
    if (u >= double(QMax)) return QMax;
    int q = static_cast<int>(llrint(u));
    if (q < QMin) q = QMin;
    if (q > QMax) q = QMax;
    if (q < QMax) {
        const double hi = (double(q) + 0.5) * a; // exact: <= 20 significand bits
        if (y > hi || (y == hi && (q & 1) != 0)) return q + 1;
    }
    if (q > QMin) {
        const double lo = (double(q) - 0.5) * a; // exact: <= 20 significand bits
        if (y < lo || (y == lo && (q & 1) != 0)) return q - 1;
    }
    return q;
}

template <int QMin, int QMax>
__device__ __forceinline__ float elem_sq_lower_bound_f32(float y, float a, float inv_a) {
    float q = fminf(fmaxf(rintf(y * inv_a), float(QMin)), float(QMax));
    // Both (q +- 0.5f) * a and q * a have at most 20 significand bits -> exact in FP32.
    if (q < float(QMax) && y > (q + 0.5f) * a)
        q += 1.0f;
    else if (q > float(QMin) && y < (q - 0.5f) * a)
        q -= 1.0f;
    const float prod = q * a;
    const float dist = fmaxf((y >= prod) ? __fsub_rd(y, prod) : __fsub_rd(prod, y), 0.0f);
    return __fmul_rd(dist, dist);
}

template <int GroupSize, int QMin, int QMax>
__device__ __forceinline__ double group_error_fp64(const double (&x)[GroupSize / 32], int sign,
                                                   double a) {
    double sum = 0.0;
    if constexpr (GroupSize == 64) {
        const double y0 = sign > 0 ? x[0] : -x[0];
        const double y1 = sign > 0 ? x[1] : -x[1];
        const int q0    = nearest_code_fp64<QMin, QMax>(y0, a);
        const int q1    = nearest_code_fp64<QMin, QMax>(y1, a);
        const double d0 = y0 - double(q0) * a;
        const double d1 = y1 - double(q1) * a;
        sum             = (d0 * d0) + (d1 * d1);
    } else {
        const double y0 = sign > 0 ? x[0] : -x[0];
        const int q0    = nearest_code_fp64<QMin, QMax>(y0, a);
        const double d0 = y0 - double(q0) * a;
        sum             = d0 * d0;
    }
    return warp_sum_f64(sum);
}

template <int GroupSize, int QMin, int QMax>
__device__ __forceinline__ float group_lower_bound_f32(const float (&xf)[GroupSize / 32], int sign,
                                                       float a, float inv_a) {
    float sum;
    if constexpr (GroupSize == 64) {
        const float y0 = sign > 0 ? xf[0] : -xf[0];
        const float y1 = sign > 0 ? xf[1] : -xf[1];
        sum            = __fadd_rd(elem_sq_lower_bound_f32<QMin, QMax>(y0, a, inv_a),
                                   elem_sq_lower_bound_f32<QMin, QMax>(y1, a, inv_a));
    } else {
        const float y0 = sign > 0 ? xf[0] : -xf[0];
        sum            = elem_sq_lower_bound_f32<QMin, QMax>(y0, a, inv_a);
    }
    return warp_sum_rd_f32(sum);
}

__device__ __forceinline__ bool is_better(double cand_err, int cand_sign, int cand_word,
                                          double best_err, int best_sign, int best_word) {
    if (cand_err < best_err) return true;
    if (cand_err > best_err) return false;
    if (cand_sign != best_sign) return cand_sign > best_sign; // positive wins ties
    return cand_word < best_word;                             // smaller magnitude wins ties
}

template <int GroupSize, int QMin, int QMax, bool Diagnostics>
__global__ void encode_grouped(Params params, int64_t pad, int64_t groups) {
    auto* codes          = static_cast<int8_t*>(params.codes);
    auto* scales         = static_cast<uint16_t*>(params.scales);
    constexpr int kItems = GroupSize / 32;
    const int64_t group  = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (group >= groups) return;
    const int lane       = threadIdx.x & 31;
    const int64_t offset = group * GroupSize;

    const int64_t row = offset / pad;
    const int64_t col = offset - row * pad;
    const int m       = int(min(int64_t(GroupSize), max(int64_t(0), params.k - col)));
    bool bad          = false;
    float xf[kItems];
    double xd[kItems];
    float local_pos = 0.0f;
    float local_neg = 0.0f;
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int j   = lane * kItems + i;
        const float v = j < m ? load(params.input, params.dtype, row * params.k + col + j) : 0;
        bad |= !isfinite(v);
        xf[i] = v;
        xd[i] = double(v);
        if (v > local_pos) local_pos = v;
        if (-v > local_neg) local_neg = -v;
    }

    if (__any_sync(0xffffffff, bad)) {
        if (!lane) {
            if (params.moments) params.moments[group] = {};
            atomicExch(params.invalid, 1);
        }
        return;
    }
    const float xmax_f = warp_max_f32(local_pos);
    const float xmin_f = warp_max_f32(local_neg);
    const float max_f  = fmaxf(xmax_f, xmin_f);

    if (max_f == 0.0f) {
#pragma unroll
        for (int i = 0; i < kItems; ++i) codes[offset + lane * kItems + i] = 0;
        if (lane == 0) {
            scales[group] = 0;
            if constexpr (Diagnostics) {
                if (params.moments) params.moments[group] = {};
                if (params.eta) params.eta[group] = 0;
                if (params.chop) params.chop[group] = 0;
            }
        }
        return;
    }

    const double xmax = double(xmax_f);
    const double xmin = double(xmin_f);
    const double maxd = double(max_f);

    const int w_pos0   = fp16_ceil_word(fmax(xmax / double(QMax), xmin / double(-QMin)));
    const int w_neg0   = fp16_ceil_word(fmax(xmax / double(-QMin), xmin / double(QMax)));
    const int w_max    = fp16_ceil_word(maxd);
    const int w_hi_max = fp16_ceil_word(2.0 * maxd);

    double best_err = HUGE_VAL;
    int best_sign   = 1;
    int best_word   = w_pos0;
    float upper     = HUGE_VALF;

    auto try_exact = [&](int sign, int word) {
        const double a = double(fp16_mag_to_float(word));
        const double e = group_error_fp64<GroupSize, QMin, QMax>(xd, sign, a);
        if (is_better(e, sign, word, best_err, best_sign, best_word)) {
            best_err  = e;
            best_sign = sign;
            best_word = word;
            upper     = incumbent_upper_bound(best_err);
        }
    };

    // Fast initial anchors + 3 closed-form AM steps to obtain a tight upper bound immediately.
    try_exact(1, w_pos0);
    if (w_pos0 > 1) try_exact(1, w_pos0 - 1);
    try_exact(-1, w_neg0);
    if (w_neg0 > 1) try_exact(-1, w_neg0 - 1);
    try_exact(1, w_max);

    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        const int sign = s_idx == 0 ? 1 : -1;
        int w_cur      = s_idx == 0 ? w_pos0 : w_neg0;
        for (int iter = 0; iter < 3; ++iter) {
            const double a = double(fp16_mag_to_float(w_cur));
            double xq = 0.0, qq = 0.0;
#pragma unroll
            for (int i = 0; i < kItems; ++i) {
                const double y = sign > 0 ? xd[i] : -xd[i];
                const int q    = nearest_code_fp64<QMin, QMax>(y, a);
                xq += y * double(q);
                qq += double(q * q);
            }
            xq = warp_sum_f64(xq);
            qq = warp_sum_f64(qq);
            if (qq <= 0.0 || xq <= 0.0) break;
            const int w_next = fp16_nearest_word(xq / qq);
            try_exact(sign, w_next);
            if (w_next == w_cur) break;
            w_cur = w_next;
        }
    }

    // Bound the nearest reconstruction over a whole interval of FP16
    // words, then subdivide only surviving ranges. For |x| between q*b
    // and (q+1)*b, only q*b and (q+1)*a can bound a nonzero gap.
    auto interval = [&](int sign, int lo, int hi) {
        const float a = fp16_mag_to_float(lo), b = fp16_mag_to_float(hi);
        const float inv = __frcp_rn(b);
        float sum       = 0;
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const float y     = fabsf(xf[i]);
            const float limit = sign * xf[i] < 0 ? float(-QMin) : float(QMax);
            const float q     = fminf(limit, floorf(y * inv));
            const float left  = __fsub_rd(y, q * b);
            const float right = __fsub_rd((q + 1) * a, y);
            const float dist  = fmaxf(0, q < limit ? fminf(left, right) : left);
            sum               = __fadd_rd(sum, __fmul_rd(dist, dist));
        }
        return warp_sum_rd_f32(sum);
    };
    for (int sign = 1; sign >= -1; sign -= 2) {
        const int anchor = sign > 0 ? w_pos0 : w_neg0;
        // Above both unclipped anchors either orientation yields the same
        // reconstruction, so the positive orientation wins every tie.
        const int last = sign > 0 ? w_hi_max : max(w_pos0, w_neg0);
        for (int dir = -1; dir <= 1; dir += 2) {
            int word           = anchor + dir;
            constexpr int step = GroupSize == 32 ? 8 : 32;
            while (word >= 1 && word <= last) {
                const int end = min(last, max(1, word + dir * (step - 1)));
                const int lo = min(word, end), hi = max(word, end);
                if (dir < 0) {
                    const float clipped =
                        fmaxf(__fsub_rd(max_f, float(-QMin) * fp16_mag_to_float(hi)), 0.f);
                    if (__fmul_rd(clipped, clipped) > upper) break;
                } else {
                    float zero       = 0;
                    const float half = .5f * fp16_mag_to_float(lo);
#pragma unroll
                    for (int i = 0; i < kItems; ++i)
                        if (fabsf(xf[i]) <= half) zero = __fadd_rd(zero, __fmul_rd(xf[i], xf[i]));
                    if (warp_sum_rd_f32(zero) > upper) break;
                }
                if (interval(sign, lo, hi) <= upper) {
                    for (int i = lo; i <= hi; i += 4) {
                        const int top = min(i + 3, hi);
                        if (interval(sign, i, top) > upper) continue;
                        for (int j = i; j <= top; ++j) {
                            const float a = fp16_mag_to_float(j);
                            if (group_lower_bound_f32<GroupSize, QMin, QMax>(xf, sign, a,
                                                                             __frcp_rn(a)) <= upper)
                                try_exact(sign, j);
                        }
                    }
                }
                word = end + dir;
            }
        }
    }

    Stats stats;
    const double best_a = double(fp16_mag_to_float(best_word));
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const double y    = best_sign > 0 ? xd[i] : -xd[i];
        const int j       = lane * kItems + i;
        const int q       = nearest_code_fp64<QMin, QMax>(y, best_a);
        codes[offset + j] = q;
        if constexpr (Diagnostics) {
            if (j < m) stats.add(xf[i], q * best_sign * best_a, j, max_f, params.threshold);
        }
    }
    if constexpr (Diagnostics) stats.store<false>(params, group, m, max_f);
    if (lane == 0) {
        scales[group] =
            static_cast<unsigned short>((best_sign < 0 ? 0x8000u : 0u) | unsigned(best_word));
    }
}

__device__ __constant__ unsigned nf4_words[16] = {
    0xbf800000, 0xbf3239b1, 0xbf066b30, 0xbeca32a0, 0xbe91a24d, 0xbe3d353f, 0xbdba7871, 0x00000000,
    0x3da2faff, 0x3e24cae3, 0x3e7c04dd, 0x3ead033a, 0x3ee1a4b8, 0x3f1007ab, 0x3f3913b3, 0x3f800000,
};
__device__ __constant__ double e2m1[8] = {0., .5, 1., 1.5, 2., 3., 4., 6.};

__device__ float scale_value(int word) {
    const int exponent = word >> 3;
    return exponent ? __int_as_float(((exponent + 120) << 23) | ((word & 7) << 20))
                    : (word & 7) * (1.f / 512.f);
}

template <bool NF4>
__device__ double code_value(int code) {
    if constexpr (NF4) return double(__uint_as_float(nf4_words[code]));
    return e2m1[code];
}

template <bool NF4>
__device__ int nearest(double x, double s) {
    int low = 0, high = NF4 ? 15 : 7;
    if constexpr (!NF4) x = fabs(x);
#pragma unroll
    for (int i = 0; i < (NF4 ? 4 : 3); ++i) {
        const int mid          = (low + high) / 2;
        const double threshold = (code_value<NF4>(mid) + code_value<NF4>(mid + 1)) * .5 * s;
        const bool above       = x > threshold || (!NF4 && x == threshold && (mid & 1));
        if (above)
            low = mid + 1;
        else
            high = mid;
    }
    return low;
}

template <bool NF4>
__device__ double error(double x, double s, unsigned mask) {
    const int code = nearest<NF4>(x, s);
    if constexpr (!NF4) x = fabs(x);
    const double delta = x - code_value<NF4>(code) * s;
    double sum         = delta * delta;
#pragma unroll
    for (int offset = 8; offset; offset /= 2) sum += __shfl_xor_sync(mask, sum, offset, 16);
    return __shfl_sync(mask, sum, 0, 16);
}

template <bool NF4>
__device__ float error_lower_bound(float x_low, float x_high, float scale, unsigned mask) {
    // Bracket the closest reconstruction intervals using directed FP32 rounding.
    // Their distance from [x_low,x_high] bounds the exact distance from below.
    int low = 0, high = NF4 ? 15 : 7;
#pragma unroll
    for (int i = 0; i < (NF4 ? 4 : 3); ++i) {
        const int mid = (low + high) / 2;
        if (__fmul_ru(float(code_value<NF4>(mid)), scale) < x_low)
            low = mid + 1;
        else
            high = mid;
    }
    const float value = float(code_value<NF4>(low));
    float distance    = fmaxf(fmaxf(__fsub_rd(__fmul_rd(value, scale), x_high),
                                    __fsub_rd(x_low, __fmul_ru(value, scale))),
                              0.f);
    if (low) {
        const float left =
            fmaxf(__fsub_rd(x_low, __fmul_ru(float(code_value<NF4>(low - 1)), scale)), 0.f);
        distance = fminf(distance, left);
    }
    float sum = __fmul_rd(distance, distance);
#pragma unroll
    for (int offset = 8; offset; offset /= 2)
        sum = __fadd_rd(sum, __shfl_xor_sync(mask, sum, offset, 16));
    return __shfl_sync(mask, sum, 0, 16);
}

template <bool NF4, bool Batched, bool Diagnostics>
__global__ void encode_stored(Params params, int64_t matrix_elements, unsigned blocks_per_matrix,
                              double divisor, const float* matrix_divisors) {
    auto* codes           = static_cast<uint8_t*>(params.codes);
    auto* scales          = static_cast<uint8_t*>(params.scales);
    const unsigned matrix = Batched ? blockIdx.x / blocks_per_matrix : 0;
    const unsigned block  = Batched ? blockIdx.x % blocks_per_matrix : blockIdx.x;
    const int64_t local   = int64_t(block) * blockDim.x + threadIdx.x;
    if (local >= matrix_elements) return;
    const int64_t index = matrix * matrix_elements + local;
    const int64_t group = index / 16;
    const int lane      = threadIdx.x & 15;
    // Every G16 group takes its own zero/pruning branches. Synchronize only
    // its sixteen lanes, even when the other half warp evaluates another scale.
    const unsigned mask = 0xffffu << (threadIdx.x & 16);
    const float w       = load(params.input, params.dtype, index);
    const double d      = Batched ? double(matrix_divisors[matrix]) : divisor;
    const bool invalid  = Batched && (!isfinite(d) || d <= 0);
    if (__any_sync(mask, !isfinite(w)) || invalid) {
        if (!lane) {
            if (params.moments) params.moments[group] = {};
            atomicExch(params.invalid, invalid ? 2 : 1);
        }
        return;
    }
    const double x = double(w) * d;
    double maximum = fabs(x);
#pragma unroll
    for (int offset = 8; offset; offset /= 2)
        maximum = fmax(maximum, __shfl_xor_sync(mask, maximum, offset, 16));
    int best_word = 0, code = NF4 ? 7 : 0;
    if (maximum != 0.) {
        const double limit  = NF4 ? 1. : 6.;
        const double target = NF4 ? x : fabs(x);
        const float x_low = __double2float_rd(target), x_high = __double2float_ru(target);
        const float maximum_low = __double2float_rd(maximum);
        int low = 1, high = 126;
        while (low < high) {
            const int mid = (low + high) / 2;
            if (scale_value(mid) * limit < maximum)
                low = mid + 1;
            else
                high = mid;
        }
        best_word         = low;
        double best_error = error<NF4>(x, scale_value(best_word), mask);
        float upper       = incumbent_upper_bound(best_error);
        // Starting at the unclipped anchor makes the downward clipping bound monotone.
        for (int dir = -1; dir <= 1; dir += 2)
            for (int word = low + dir; word > 0 && word <= 126; word += dir) {
                const float s       = scale_value(word);
                const float clipped = fmaxf(__fsub_rd(maximum_low, float(limit) * s), 0.f);
                if (__fmul_rd(clipped, clipped) > upper) break;
                if (error_lower_bound<NF4>(x_low, x_high, s, mask) > upper) continue;
                const double candidate = error<NF4>(x, s, mask);
                if (candidate < best_error || (candidate == best_error && word < best_word)) {
                    best_error = candidate;
                    best_word  = word;
                    upper      = incumbent_upper_bound(best_error);
                }
            }
        code = nearest<NF4>(x, scale_value(best_word));
        if constexpr (!NF4) code |= signbit(x) ? 8 : 0;
    }
    const int next = __shfl_xor_sync(mask, code, 1, 16);
    if (!(lane & 1)) codes[index / 2] = static_cast<unsigned char>(code | (next << 4));
    if (!lane) scales[group] = static_cast<unsigned char>(best_word);
    if constexpr (Diagnostics) {
        Stats stats;
        const float peak = warp<float, true, 16>(fabsf(w));
        const double v =
            NF4 ? code_value<true>(code) : (code & 8 ? -1 : 1) * code_value<false>(code & 7);
        stats.add(w, v * scale_value(best_word) / d, lane, peak, params.threshold);
        stats.store<false, 16>(params, group, 16, peak);
    }
}

template <bool Diagnostics>
void launch_grouped(Params a, int64_t pad, int bits, int64_t groups, cudaStream_t stream) {
    const int64_t blocks = (groups + warps - 1) / warps;
    if (bits == 4)
        encode_grouped<64, -8, 7, Diagnostics><<<blocks, threads, 0, stream>>>(a, pad, groups);
    else if (bits == 5)
        encode_grouped<64, -16, 15, Diagnostics><<<blocks, threads, 0, stream>>>(a, pad, groups);
    else if (bits == 6)
        encode_grouped<64, -32, 31, Diagnostics><<<blocks, threads, 0, stream>>>(a, pad, groups);
    else
        encode_grouped<32, -128, 127, Diagnostics><<<blocks, threads, 0, stream>>>(a, pad, groups);
}

template <bool Diagnostics>
void launch_stored(Params a, int64_t matrices, double d, const float* divisors,
                   cudaStream_t stream) {
    const int64_t elements = a.n * a.k;
    if (divisors) {
        const int64_t blocks = (elements + threads - 1) / threads;
        encode_stored<false, true, Diagnostics>
            <<<blocks * matrices, threads, 0, stream>>>(a, elements, blocks, d, divisors);
    } else {
        const int64_t count  = matrices * elements;
        const int64_t blocks = (count + threads - 1) / threads;
        if (a.flags & NINFER_STORED_SCALE_NF4)
            encode_stored<true, false, Diagnostics>
                <<<blocks, threads, 0, stream>>>(a, count, blocks, d, nullptr);
        else
            encode_stored<false, false, Diagnostics>
                <<<blocks, threads, 0, stream>>>(a, count, blocks, d, nullptr);
    }
}
} // namespace

extern "C" int32_t ninfer_quant_stored_scale(const void* w, int dtype, int64_t matrices, int64_t n,
                                             int64_t k, double d, const float* divisors, int flags,
                                             uint8_t* codes, uint8_t* scales, Diag* diag,
                                             void* stream) {
    if (matrices <= 0 || k % 16 ||
        (divisors ? (flags & NINFER_STORED_SCALE_NF4) != 0 : !std::isfinite(d) || d <= 0))
        return NINFER_QUANT_ERR_INVALID_ARG;
    return run({w, dtype, n, k, codes, scales, flags}, matrices * n * (k / 16), diag, stream,
               [=](Params a, cudaStream_t st) {
                   if (diag)
                       launch_stored<true>(a, matrices, d, divisors, st);
                   else
                       launch_stored<false>(a, matrices, d, divisors, st);
                   return true;
               });
}

extern "C" int32_t ninfer_quant_grouped_fp16(const void* w, int dtype, int64_t n, int64_t k,
                                             int64_t pad, int bits, int flags, int8_t* codes,
                                             uint16_t* scales, Diag* diag, void* stream) {
    const int size = bits == 8 ? 32 : 64;
    if ((bits != 4 && bits != 5 && bits != 6 && bits != 8) || pad < k || pad % size)
        return NINFER_QUANT_ERR_INVALID_ARG;
    const int64_t groups = n * (pad / size);
    return run({w, dtype, n, k, codes, scales, flags}, groups, diag, stream,
               [=](Params a, cudaStream_t st) {
                   if (diag)
                       launch_grouped<true>(a, pad, bits, groups, st);
                   else
                       launch_grouped<false>(a, pad, bits, groups, st);
                   return true;
               });
}
