#include "cpu/moe/kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#include <cstring>

namespace ninfer::ops::cpu_moe {
namespace {

inline __m512 decode_q4_16_f32(const std::uint8_t* p8) noexcept {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m128i m   = _mm_set1_epi8(0x0F);
    const __m128i lo  = _mm_and_si128(raw, m);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    const __m512i u32 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
    const __m512i v8  = _mm512_set1_epi32(8);
    return _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_xor_si512(u32, v8), v8));
}

inline __m512 decode_q5_16_f32(const std::uint8_t* p8, const std::uint8_t* h2) noexcept {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m128i m   = _mm_set1_epi8(0x0F);
    const __m128i lo  = _mm_and_si128(raw, m);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    __m512i u32       = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
    std::uint16_t mask_bits;
    std::memcpy(&mask_bits, h2, sizeof(mask_bits));
    u32 = _mm512_mask_sub_epi32(u32, static_cast<__mmask16>(mask_bits), u32, _mm512_set1_epi32(16));
    return _mm512_cvtepi32_ps(u32);
}

inline __m512 decode_q6_16_f32(const std::uint8_t* p8, const std::uint8_t* h4) noexcept {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m128i m   = _mm_set1_epi8(0x0F);
    const __m128i lo  = _mm_and_si128(raw, m);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    __m512i u32       = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
    std::uint32_t hb;
    std::memcpy(&hb, h4, sizeof(hb));
    const __m512i shifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    __m512i upper        = _mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(hb)), shifts);
    upper                = _mm512_srai_epi32(_mm512_slli_epi32(upper, 30), 26);
    return _mm512_cvtepi32_ps(_mm512_add_epi32(u32, upper));
}

inline __m512 decode_nvfp4_16_f32(const std::uint8_t* p8, std::uint8_t sb) noexcept {
    const __m512 lut  = _mm512_load_ps(common::nvfp4_tables.fp32[sb & 127U].data());
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m128i m   = _mm_set1_epi8(0x0F);
    const __m128i lo  = _mm_and_si128(raw, m);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    const __m512i idx = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
    return _mm512_permutexvar_ps(idx, lut);
}

template <int Rows, int Cols>
inline void dot_rows_bf16_avx512(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                                 const float* const* x_cols, float (&out)[Rows][Cols]) noexcept {
    const int K = mat.cols;
    __m512 acc[Rows][Cols];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_setzero_ps(); }
    }
    const std::uint16_t* wp[Rows];
    for (int r = 0; r < Rows; ++r) {
        wp[r] = reinterpret_cast<const std::uint16_t*>(mat.codes) +
                static_cast<std::int64_t>(rows[r]) * K;
    }
    for (int k = 0; k < K; k += 16) {
        __m512 xv[Cols];
        for (int c = 0; c < Cols; ++c) { xv[c] = _mm512_loadu_ps(x_cols[c] + k); }
        for (int r = 0; r < Rows; ++r) {
            const __m256i raw16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp[r] + k));
            const __m512 wv     = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw16), 16));
            for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_fmadd_ps(wv, xv[c], acc[r][c]); }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { out[r][c] = _mm512_reduce_add_ps(acc[r][c]); }
    }
}

template <int Rows, int Cols>
inline void dot_rows_nvfp4_swizzled_avx512(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                                           const float* const* x_cols,
                                           float (&out)[Rows][Cols]) noexcept {
    const int K       = mat.cols;
    const int groups  = K >> 4;
    const float alpha = (mat.qtype == QType::NVFP4_MUL) ? mat.matrix_scale : (1.0F / mat.matrix_scale);
    __m512 acc[Rows][Cols];
    const std::uint8_t* cp[Rows];
    const std::uint8_t* sp[Rows];
    for (int r = 0; r < Rows; ++r) {
        cp[r] = mat.codes + static_cast<std::int64_t>(rows[r]) * (K >> 1);
        sp[r] = mat.scales + common::nvfp4_scale_byte_offset(rows[r], 0, K);
        for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_setzero_ps(); }
    }
    for (int g = 0; g < groups; ++g) {
        const int k0 = g << 4;
        const int so = ((g >> 2) * 512) + (g & 3);
        __m512 xv[Cols];
        for (int c = 0; c < Cols; ++c) { xv[c] = _mm512_loadu_ps(x_cols[c] + k0); }
        for (int r = 0; r < Rows; ++r) {
            const __m512 wv = decode_nvfp4_16_f32(cp[r] + (g << 3), sp[r][so]);
            for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_fmadd_ps(wv, xv[c], acc[r][c]); }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { out[r][c] = _mm512_reduce_add_ps(acc[r][c]) * alpha; }
    }
}

template <int Rows, int Cols>
inline void dot_rows_nvfp4_csf_avx512(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                                      const float* const* x_cols,
                                      float (&out)[Rows][Cols]) noexcept {
    // Assumes rows share at most 2 distinct 32-row Csf32 blocks (e.g. Gate & Up pairs or 4 contiguous Down rows).
    const int K       = mat.cols;
    const int groups  = K >> 4;
    const float alpha = (mat.qtype == QType::NVFP4_MUL) ? mat.matrix_scale : (1.0F / mat.matrix_scale);
    __m512 acc[Rows][Cols];
    const std::uint8_t* cp[Rows];
    std::uint64_t r32[Rows];
    std::uint64_t lr[Rows];
    for (int r = 0; r < Rows; ++r) {
        cp[r]  = mat.codes + static_cast<std::int64_t>(rows[r]) * (K >> 1);
        r32[r] = static_cast<std::uint64_t>(rows[r]) & ~31ULL;
        lr[r]  = static_cast<std::uint64_t>(rows[r]) & 31ULL;
        for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_setzero_ps(); }
    }
    std::uint64_t uniq_r32[Rows];
    int row_blk[Rows];
    int n_uniq = 0;
    for (int r = 0; r < Rows; ++r) {
        int found = -1;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_r32[u] == r32[r]) {
                found = u;
                break;
            }
        }
        if (found < 0) {
            found              = n_uniq++;
            uniq_r32[found]    = r32[r];
        }
        row_blk[r] = found;
    }

    for (int g = 0; g < groups; g += 2) {
        std::uint8_t sblk[Rows][32][2];
        for (int u = 0; u < n_uniq; ++u) {
            common::csf32_decode_block_32x2_host(mat.csf, uniq_r32[u], static_cast<std::uint64_t>(g),
                                                 sblk[u]);
        }
        const int cnt = std::min(2, groups - g);
        for (int sub = 0; sub < cnt; ++sub) {
            const int gg = g + sub;
            const int k0 = gg << 4;
            __m512 xv[Cols];
            for (int c = 0; c < Cols; ++c) { xv[c] = _mm512_loadu_ps(x_cols[c] + k0); }
            for (int r = 0; r < Rows; ++r) {
                const std::uint8_t sb = sblk[row_blk[r]][lr[r]][sub];
                const __m512 wv       = decode_nvfp4_16_f32(cp[r] + (gg << 3), sb);
                for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_fmadd_ps(wv, xv[c], acc[r][c]); }
            }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { out[r][c] = _mm512_reduce_add_ps(acc[r][c]) * alpha; }
    }
}

template <QType Q, int Rows, int Cols>
inline void dot_rows_int_avx512(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                                const float* const* x_cols, float (&out)[Rows][Cols]) noexcept {
    constexpr int gsz       = (Q == QType::Q8_G32_FP16) ? 32 : 64;
    const int K             = mat.cols;
    const int pad_k         = mat.padded_cols > 0 ? mat.padded_cols : ((K + gsz - 1) / gsz) * gsz;
    const int groups        = pad_k / gsz;
    const int active_groups = (K + gsz - 1) / gsz;
    const auto* sc16        = reinterpret_cast<const std::uint16_t*>(mat.scales);

    __m512 total[Rows][Cols];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { total[r][c] = _mm512_setzero_ps(); }
    }

    for (int g = 0; g < active_groups; ++g) {
        const int k0 = g * gsz;
        __m512 psum[Rows][Cols];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Cols; ++c) { psum[r][c] = _mm512_setzero_ps(); }
        }

        #pragma GCC unroll 4
        for (int j = 0; j < gsz; j += 16) {
            __m512 xv[Cols];
            for (int c = 0; c < Cols; ++c) { xv[c] = _mm512_loadu_ps(x_cols[c] + k0 + j); }
            for (int r = 0; r < Rows; ++r) {
                const std::int64_t gi = static_cast<std::int64_t>(rows[r]) * groups + g;
                const auto* cg        = mat.codes + gi * 32;
                __m512 wv;
                if constexpr (Q == QType::Q8_G32_FP16) {
                    const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cg + j));
                    wv                = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b16));
                } else if constexpr (Q == QType::Q4_G64_FP16) {
                    wv = decode_q4_16_f32(cg + (j >> 1));
                } else if constexpr (Q == QType::Q5_G64_FP16) {
                    wv = decode_q5_16_f32(cg + (j >> 1), mat.high + gi * 8 + (j >> 3));
                } else {
                    wv = decode_q6_16_f32(cg + (j >> 1), mat.high + gi * 16 + (j >> 2));
                }
                for (int c = 0; c < Cols; ++c) { psum[r][c] = _mm512_fmadd_ps(wv, xv[c], psum[r][c]); }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            const std::int64_t gi = static_cast<std::int64_t>(rows[r]) * groups + g;
            const __m512 vs       = _mm512_set1_ps(_cvtsh_ss(sc16[gi]));
            for (int c = 0; c < Cols; ++c) { total[r][c] = _mm512_fmadd_ps(psum[r][c], vs, total[r][c]); }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { out[r][c] = _mm512_reduce_add_ps(total[r][c]); }
    }
}

template <int Rows, int Cols>
inline void dot_rows_fp8_avx512(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                                const float* const* x_cols, float (&out)[Rows][Cols]) noexcept {
    const auto& lut  = fp8_e4m3fn_lut();
    const int K      = mat.cols;
    const int gsz    = fp8_group_size(mat.qtype, K);
    const int k_blks = (K + gsz - 1) / gsz;

    __m512 total[Rows][Cols];
    const std::uint8_t* cp[Rows];
    for (int r = 0; r < Rows; ++r) {
        cp[r] = mat.codes + static_cast<std::int64_t>(rows[r]) * K;
        for (int c = 0; c < Cols; ++c) { total[r][c] = _mm512_setzero_ps(); }
    }

    for (int g = 0; g < k_blks; ++g) {
        const int k0 = g * gsz;
        const int kn = std::min(gsz, K - k0);
        __m512 psum[Rows][Cols];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Cols; ++c) { psum[r][c] = _mm512_setzero_ps(); }
        }
        for (int j = 0; j < kn; j += 16) {
            __m512 xv[Cols];
            for (int c = 0; c < Cols; ++c) { xv[c] = _mm512_loadu_ps(x_cols[c] + k0 + j); }
            for (int r = 0; r < Rows; ++r) {
                alignas(64) float wbuf[16];
                const auto* p = cp[r] + k0 + j;
                for (int i = 0; i < 16; ++i) { wbuf[i] = lut[p[i]]; }
                const __m512 wv = _mm512_load_ps(wbuf);
                for (int c = 0; c < Cols; ++c) { psum[r][c] = _mm512_fmadd_ps(wv, xv[c], psum[r][c]); }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            const __m512 vs = _mm512_set1_ps(fp8_group_scale(mat, rows[r], g, k_blks));
            for (int c = 0; c < Cols; ++c) { total[r][c] = _mm512_fmadd_ps(psum[r][c], vs, total[r][c]); }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { out[r][c] = _mm512_reduce_add_ps(total[r][c]); }
    }
}

template <int Rows, int Cols>
inline void dot_rows_dispatch(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                              const float* const* x_cols, float (&out)[Rows][Cols]) noexcept {
    switch (mat.qtype) {
    case QType::BF16:
        dot_rows_bf16_avx512<Rows, Cols>(mat, rows, x_cols, out);
        return;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if (mat.layout == QuantLayout::Csf32) {
            dot_rows_nvfp4_csf_avx512<Rows, Cols>(mat, rows, x_cols, out);
        } else {
            dot_rows_nvfp4_swizzled_avx512<Rows, Cols>(mat, rows, x_cols, out);
        }
        return;
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:
    case QType::MXFP8:
        dot_rows_fp8_avx512<Rows, Cols>(mat, rows, x_cols, out);
        return;
    case QType::Q4_G64_FP16:
        dot_rows_int_avx512<QType::Q4_G64_FP16, Rows, Cols>(mat, rows, x_cols, out);
        return;
    case QType::Q5_G64_FP16:
        dot_rows_int_avx512<QType::Q5_G64_FP16, Rows, Cols>(mat, rows, x_cols, out);
        return;
    case QType::Q6_G64_FP16:
        dot_rows_int_avx512<QType::Q6_G64_FP16, Rows, Cols>(mat, rows, x_cols, out);
        return;
    case QType::Q8_G32_FP16:
        dot_rows_int_avx512<QType::Q8_G32_FP16, Rows, Cols>(mat, rows, x_cols, out);
        return;
    default:
        return;
    }
}

inline bool is_groupwise_int_qtype(QType q) noexcept {
    return q == QType::Q4_G64_FP16 || q == QType::Q5_G64_FP16 || q == QType::Q6_G64_FP16 ||
           q == QType::Q8_G32_FP16;
}

template <int Cols>
void avx512_gate_up_cols(const CpuMoeMatrixView& mat, const float* const* x_cols, int row0,
                         int row_end, int intermediate, const MoeActivationSpec& act,
                         float* const* mid_cols) noexcept {
    if constexpr (Cols == 4) {
        if (is_groupwise_int_qtype(mat.qtype)) {
            for (int r = row0; r < row_end; ++r) {
                const int rows[2] = {r, intermediate + r};
                float vals[2][Cols]{};
                dot_rows_dispatch<2, Cols>(mat, rows, x_cols, vals);
                for (int c = 0; c < Cols; ++c) {
                    mid_cols[c][r] = eval_act_f32(act, vals[0][c], vals[1][c]);
                }
            }
            return;
        }
    }
    int r = row0;
    for (; r + 1 < row_end; r += 2) {
        const int rows[4] = {r, intermediate + r, r + 1, intermediate + r + 1};
        float vals[4][Cols]{};
        dot_rows_dispatch<4, Cols>(mat, rows, x_cols, vals);
        for (int c = 0; c < Cols; ++c) {
            mid_cols[c][r]     = eval_act_f32(act, vals[0][c], vals[1][c]);
            mid_cols[c][r + 1] = eval_act_f32(act, vals[2][c], vals[3][c]);
        }
    }
    for (; r < row_end; ++r) {
        const int rows[2] = {r, intermediate + r};
        float vals[2][Cols]{};
        dot_rows_dispatch<2, Cols>(mat, rows, x_cols, vals);
        for (int c = 0; c < Cols; ++c) {
            mid_cols[c][r] = eval_act_f32(act, vals[0][c], vals[1][c]);
        }
    }
}

template <QType Q, int Cols>
void avx512_down_int_cols(const CpuMoeMatrixView& mat, const float* const* mid_cols, int row0,
                          int row_end, const float* route_w, float* const* acc_cols) noexcept {
    constexpr int Step = (Cols == 4) ? 2 : 4;
    int r              = row0;
    for (; r + Step - 1 < row_end; r += Step) {
        int rows[Step];
        for (int i = 0; i < Step; ++i) { rows[i] = r + i; }
        float vals[Step][Cols]{};
        dot_rows_int_avx512<Q, Step, Cols>(mat, rows, mid_cols, vals);
        for (int c = 0; c < Cols; ++c) {
            const float w = route_w[c];
            for (int i = 0; i < Step; ++i) { acc_cols[c][r + i] += w * vals[i][c]; }
        }
    }
    for (; r < row_end; ++r) {
        const int rows[1] = {r};
        float vals[1][Cols]{};
        dot_rows_int_avx512<Q, 1, Cols>(mat, rows, mid_cols, vals);
        for (int c = 0; c < Cols; ++c) { acc_cols[c][r] += route_w[c] * vals[0][c]; }
    }
}

template <int Cols>
void avx512_down_cols(const CpuMoeMatrixView& mat, const float* const* mid_cols, int row0,
                      int row_end, const float* route_w, float* const* acc_cols) noexcept {
    switch (mat.qtype) {
    case QType::Q4_G64_FP16:
        avx512_down_int_cols<QType::Q4_G64_FP16, Cols>(mat, mid_cols, row0, row_end, route_w, acc_cols);
        return;
    case QType::Q5_G64_FP16:
        avx512_down_int_cols<QType::Q5_G64_FP16, Cols>(mat, mid_cols, row0, row_end, route_w, acc_cols);
        return;
    case QType::Q6_G64_FP16:
        avx512_down_int_cols<QType::Q6_G64_FP16, Cols>(mat, mid_cols, row0, row_end, route_w, acc_cols);
        return;
    case QType::Q8_G32_FP16:
        avx512_down_int_cols<QType::Q8_G32_FP16, Cols>(mat, mid_cols, row0, row_end, route_w, acc_cols);
        return;
    default:
        break;
    }
    int r = row0;
    for (; r + 3 < row_end; r += 4) {
        const int rows[4] = {r, r + 1, r + 2, r + 3};
        float vals[4][Cols]{};
        dot_rows_dispatch<4, Cols>(mat, rows, mid_cols, vals);
        for (int c = 0; c < Cols; ++c) {
            const float w = route_w[c];
            acc_cols[c][r] += w * vals[0][c];
            acc_cols[c][r + 1] += w * vals[1][c];
            acc_cols[c][r + 2] += w * vals[2][c];
            acc_cols[c][r + 3] += w * vals[3][c];
        }
    }
    for (; r < row_end; ++r) {
        const int rows[1] = {r};
        float vals[1][Cols]{};
        dot_rows_dispatch<1, Cols>(mat, rows, mid_cols, vals);
        for (int c = 0; c < Cols; ++c) { acc_cols[c][r] += route_w[c] * vals[0][c]; }
    }
}

void avx512_gate_up(const CpuMoeMatrixView& mat, const float* const* x_cols, int cols, int row0,
                    int row_end, int intermediate, const MoeActivationSpec& act,
                    float* const* mid_cols) noexcept {
    if ((mat.cols % 16) != 0) {
        scalar_kernel_table().gate_up(mat, x_cols, cols, row0, row_end, intermediate, act, mid_cols);
        return;
    }
    int c0 = 0;
    while (c0 < cols) {
        const int rem = cols - c0;
        if (rem >= 4) {
            avx512_gate_up_cols<4>(mat, x_cols + c0, row0, row_end, intermediate, act,
                                   mid_cols + c0);
            c0 += 4;
        } else if (rem >= 2) {
            avx512_gate_up_cols<2>(mat, x_cols + c0, row0, row_end, intermediate, act,
                                   mid_cols + c0);
            c0 += 2;
        } else {
            avx512_gate_up_cols<1>(mat, x_cols + c0, row0, row_end, intermediate, act,
                                   mid_cols + c0);
            c0 += 1;
        }
    }
}

void avx512_down(const CpuMoeMatrixView& mat, const float* const* mid_cols, int cols, int row0,
                 int row_end, const float* route_w, float* const* acc_cols) noexcept {
    if ((mat.cols % 16) != 0) {
        scalar_kernel_table().down(mat, mid_cols, cols, row0, row_end, route_w, acc_cols);
        return;
    }
    int c0 = 0;
    while (c0 < cols) {
        const int rem = cols - c0;
        if (rem >= 4) {
            avx512_down_cols<4>(mat, mid_cols + c0, row0, row_end, route_w + c0, acc_cols + c0);
            c0 += 4;
        } else if (rem >= 2) {
            avx512_down_cols<2>(mat, mid_cols + c0, row0, row_end, route_w + c0, acc_cols + c0);
            c0 += 2;
        } else {
            avx512_down_cols<1>(mat, mid_cols + c0, row0, row_end, route_w + c0, acc_cols + c0);
            c0 += 1;
        }
    }
}

} // namespace

CpuMoeKernelTable avx512_kernel_table() noexcept {
    return CpuMoeKernelTable{&avx512_gate_up, nullptr, nullptr, &avx512_down};
}

} // namespace ninfer::ops::cpu_moe
#endif
