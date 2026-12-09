#include "ops/cpu/moe/kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace ninfer::ops::cpu_moe {
namespace {

inline __m256i unpack_u4_32(const std::uint8_t* p16) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p16));
    const __m128i m   = _mm_set1_epi8(0x0F);
    const __m128i lo  = _mm_and_si128(raw, m);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    const __m128i a   = _mm_unpacklo_epi8(lo, hi);
    const __m128i b   = _mm_unpackhi_epi8(lo, hi);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
}

inline __m512bh decode_signed_q4_bf16_32(const std::uint8_t* p16) noexcept {
    const __m512i idx = _mm512_cvtepu8_epi16(unpack_u4_32(p16));
    alignas(64) static constexpr std::uint16_t kTable[32] = {
        0,      0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0xC100, 0xC0E0, 0xC0C0, 0xC0A0, 0xC080, 0xC040, 0xC000, 0xBF80,
        0,      0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0xC100, 0xC0E0, 0xC0C0, 0xC0A0, 0xC080, 0xC040, 0xC000, 0xBF80};
    return reinterpret_cast<__m512bh>(_mm512_permutexvar_epi16(idx, _mm512_load_si512(kTable)));
}

inline __m512bh decode_nvfp4_bf16_32(const std::uint8_t* p16, std::uint8_t s0,
                                     std::uint8_t s1) noexcept {
    __m512i idx = _mm512_cvtepu8_epi16(unpack_u4_32(p16));
    idx         = _mm512_mask_add_epi16(idx, 0xFFFF0000U, idx, _mm512_set1_epi16(16));
    const __m256i t0 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(common::nvfp4_tables.bf16[s0 & 127U].data()));
    const __m256i t1 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(common::nvfp4_tables.bf16[s1 & 127U].data()));
    const __m512i tbl = _mm512_inserti64x4(_mm512_castsi256_si512(t0), t1, 1);
    return reinterpret_cast<__m512bh>(_mm512_permutexvar_epi16(idx, tbl));
}

bool check_bf16_safe_impl(const std::uint16_t* x_bf16, int hidden, QType qtype) noexcept {
    if ((hidden % 32) != 0) { return false; }
    const std::uint16_t thresh =
        (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) ? 0x0900U : 0x0400U;
    const __m512i vabs  = _mm512_set1_epi16(0x7FFF);
    const __m512i vthr  = _mm512_set1_epi16(static_cast<short>(thresh));
    for (int k = 0; k < hidden; k += 32) {
        const __m512i w   = _mm512_loadu_si512(x_bf16 + k);
        const __m512i a   = _mm512_and_si512(w, vabs);
        const __mmask32 nz = _mm512_test_epi16_mask(a, a);
        if (nz & _mm512_cmplt_epu16_mask(a, vthr)) { return false; }
    }
    return true;
}

template <int Rows, int Cols>
inline void dot_q4_bf16_block(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                              const std::uint16_t* const* x_bf16,
                              float (&out)[Rows][Cols]) noexcept {
    const int K             = mat.cols;
    const int pad_k         = mat.padded_cols > 0 ? mat.padded_cols : ((K + 63) / 64) * 64;
    const int groups        = pad_k / 64;
    const int active_groups = K / 64;
    const auto* sc16        = reinterpret_cast<const std::uint16_t*>(mat.scales);

    __m512 total[Rows][Cols];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { total[r][c] = _mm512_setzero_ps(); }
    }

    for (int g = 0; g < active_groups; ++g) {
        __m512 psum[Rows][Cols];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Cols; ++c) { psum[r][c] = _mm512_setzero_ps(); }
        }
        #pragma GCC unroll 2
        for (int j = 0; j < 64; j += 32) {
            __m512bh xv[Cols];
            for (int c = 0; c < Cols; ++c) {
                xv[c] = reinterpret_cast<__m512bh>(_mm512_loadu_si512(x_bf16[c] + g * 64 + j));
            }
            for (int r = 0; r < Rows; ++r) {
                const std::int64_t gi = static_cast<std::int64_t>(rows[r]) * groups + g;
                const __m512bh wv     = decode_signed_q4_bf16_32(mat.codes + gi * 32 + (j >> 1));
                for (int c = 0; c < Cols; ++c) { psum[r][c] = _mm512_dpbf16_ps(psum[r][c], wv, xv[c]); }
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
inline void dot_nvfp4_bf16_block(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                                 const std::uint16_t* const* x_bf16,
                                 float (&out)[Rows][Cols]) noexcept {
    const int K       = mat.cols;
    const float alpha = (mat.qtype == QType::NVFP4_MUL) ? mat.matrix_scale : (1.0F / mat.matrix_scale);
    __m512 acc[Rows][Cols];
    const std::uint8_t* cp[Rows];
    const std::uint8_t* sp[Rows];
    for (int r = 0; r < Rows; ++r) {
        cp[r] = mat.codes + static_cast<std::int64_t>(rows[r]) * (K >> 1);
        sp[r] = mat.scales + common::nvfp4_scale_byte_offset(rows[r], 0, K);
        for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_setzero_ps(); }
    }
    for (int k = 0; k < K; k += 32) {
        __m512bh xv[Cols];
        for (int c = 0; c < Cols; ++c) {
            xv[c] = reinterpret_cast<__m512bh>(_mm512_loadu_si512(x_bf16[c] + k));
        }
        const int s = (k >> 6) * 512 + ((k >> 4) & 3);
        for (int r = 0; r < Rows; ++r) {
            const __m512bh wv = decode_nvfp4_bf16_32(cp[r] + (k >> 1), sp[r][s], sp[r][s + 1]);
            for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_dpbf16_ps(acc[r][c], wv, xv[c]); }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { out[r][c] = _mm512_reduce_add_ps(acc[r][c]) * alpha; }
    }
}

template <int Rows, int Cols>
inline void dot_bf16_bf16_block(const CpuMoeMatrixView& mat, const int (&rows)[Rows],
                                const std::uint16_t* const* x_bf16,
                                float (&out)[Rows][Cols]) noexcept {
    const int K = mat.cols;
    __m512 acc[Rows][Cols];
    const std::uint16_t* wp[Rows];
    for (int r = 0; r < Rows; ++r) {
        wp[r] = reinterpret_cast<const std::uint16_t*>(mat.codes) +
                static_cast<std::int64_t>(rows[r]) * K;
        for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_setzero_ps(); }
    }
    for (int k = 0; k < K; k += 32) {
        __m512bh xv[Cols];
        for (int c = 0; c < Cols; ++c) {
            xv[c] = reinterpret_cast<__m512bh>(_mm512_loadu_si512(x_bf16[c] + k));
        }
        for (int r = 0; r < Rows; ++r) {
            const __m512bh wv = reinterpret_cast<__m512bh>(_mm512_loadu_si512(wp[r] + k));
            for (int c = 0; c < Cols; ++c) { acc[r][c] = _mm512_dpbf16_ps(acc[r][c], wv, xv[c]); }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) { out[r][c] = _mm512_reduce_add_ps(acc[r][c]); }
    }
}

template <int Cols>
void run_gate_up_bf16_cols(const CpuMoeMatrixView& mat, const std::uint16_t* const* x_bf16,
                           int row0, int row_end, int intermediate, const MoeActivationSpec& act,
                           float* const* mid_cols) noexcept {
    if (mat.qtype == QType::Q4_G64_FP16) {
        // Groupwise Q4 maintains both total[Rows][Cols] and psum[Rows][Cols].
        // Keep Rows*Cols*2 + Cols <= 24 ZMMs -> Rows=2 when Cols==4, Rows=4 when Cols<=2.
        if constexpr (Cols == 4) {
            for (int r = row0; r < row_end; ++r) {
                const int rows[2] = {r, intermediate + r};
                float vals[2][Cols]{};
                dot_q4_bf16_block<2, Cols>(mat, rows, x_bf16, vals);
                for (int c = 0; c < Cols; ++c) {
                    mid_cols[c][r] = eval_act_f32(act, vals[0][c], vals[1][c]);
                }
            }
        } else {
            int r = row0;
            for (; r + 1 < row_end; r += 2) {
                const int rows[4] = {r, intermediate + r, r + 1, intermediate + r + 1};
                float vals[4][Cols]{};
                dot_q4_bf16_block<4, Cols>(mat, rows, x_bf16, vals);
                for (int c = 0; c < Cols; ++c) {
                    mid_cols[c][r]     = eval_act_f32(act, vals[0][c], vals[1][c]);
                    mid_cols[c][r + 1] = eval_act_f32(act, vals[2][c], vals[3][c]);
                }
            }
            for (; r < row_end; ++r) {
                const int rows[2] = {r, intermediate + r};
                float vals[2][Cols]{};
                dot_q4_bf16_block<2, Cols>(mat, rows, x_bf16, vals);
                for (int c = 0; c < Cols; ++c) {
                    mid_cols[c][r] = eval_act_f32(act, vals[0][c], vals[1][c]);
                }
            }
        }
        return;
    }

    auto eval_rows = [&]<int Rows>(const int (&rows)[Rows], float (&vals)[Rows][Cols]) {
        if (mat.qtype == QType::NVFP4 || mat.qtype == QType::NVFP4_MUL) {
            dot_nvfp4_bf16_block<Rows, Cols>(mat, rows, x_bf16, vals);
        } else {
            dot_bf16_bf16_block<Rows, Cols>(mat, rows, x_bf16, vals);
        }
    };
    int r = row0;
    for (; r + 1 < row_end; r += 2) {
        const int rows[4] = {r, intermediate + r, r + 1, intermediate + r + 1};
        float vals[4][Cols]{};
        eval_rows.template operator()<4>(rows, vals);
        for (int c = 0; c < Cols; ++c) {
            mid_cols[c][r]     = eval_act_f32(act, vals[0][c], vals[1][c]);
            mid_cols[c][r + 1] = eval_act_f32(act, vals[2][c], vals[3][c]);
        }
    }
    for (; r < row_end; ++r) {
        const int rows[2] = {r, intermediate + r};
        float vals[2][Cols]{};
        eval_rows.template operator()<2>(rows, vals);
        for (int c = 0; c < Cols; ++c) {
            mid_cols[c][r] = eval_act_f32(act, vals[0][c], vals[1][c]);
        }
    }
}

void avx512_bf16_gate_up(const CpuMoeMatrixView& mat, const std::uint16_t* const* x_bf16,
                         const float* const* x_f32, const std::uint8_t* bf16_safe, int cols, int row0,
                         int row_end, int intermediate, const MoeActivationSpec& act,
                         float* const* mid_cols) noexcept {
    const bool supports_bf16 =
        ((mat.qtype == QType::Q4_G64_FP16 && (mat.cols % 64) == 0) ||
         ((mat.qtype == QType::NVFP4 || mat.qtype == QType::NVFP4_MUL) &&
          mat.layout != QuantLayout::Csf32 && (mat.cols % 32) == 0) ||
         (mat.qtype == QType::BF16 && (mat.cols % 32) == 0));

    if (!supports_bf16) {
        avx512_kernel_table().gate_up(mat, x_f32, cols, row0, row_end, intermediate, act, mid_cols);
        return;
    }

    int c0 = 0;
    while (c0 < cols) {
        const int rem = cols - c0;
        const int cn  = (rem >= 4) ? 4 : ((rem >= 2) ? 2 : 1);
        bool all_safe = true;
        for (int i = 0; i < cn; ++i) { all_safe &= (bf16_safe[c0 + i] != 0U); }
        if (!all_safe) {
            avx512_kernel_table().gate_up(mat, x_f32 + c0, cn, row0, row_end, intermediate, act,
                                          mid_cols + c0);
        } else if (cn == 4) {
            run_gate_up_bf16_cols<4>(mat, x_bf16 + c0, row0, row_end, intermediate, act,
                                     mid_cols + c0);
        } else if (cn == 2) {
            run_gate_up_bf16_cols<2>(mat, x_bf16 + c0, row0, row_end, intermediate, act,
                                     mid_cols + c0);
        } else {
            run_gate_up_bf16_cols<1>(mat, x_bf16 + c0, row0, row_end, intermediate, act,
                                     mid_cols + c0);
        }
        c0 += cn;
    }
}

} // namespace

CpuMoeKernelTable avx512_bf16_kernel_table() noexcept {
    const auto base = avx512_kernel_table();
    return CpuMoeKernelTable{base.gate_up, &avx512_bf16_gate_up, &check_bf16_safe_impl, base.down};
}

} // namespace ninfer::ops::cpu_moe
#endif
