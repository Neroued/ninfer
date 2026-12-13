#include "cpu/moe/kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace ninfer::ops::cpu_moe {
namespace {

inline float hsum256(__m256 v) noexcept {
    __m128 lo  = _mm256_castps256_ps128(v);
    __m128 hi  = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum        = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum        = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

inline void dot_row_avx2(const CpuMoeMatrixView& mat, int row, const float* const* x_cols, int cols,
                         float* out_vals) noexcept {
    const int K = mat.cols;
    if (mat.qtype == QType::BF16 && (K % 8) == 0) {
        const auto* w = reinterpret_cast<const std::uint16_t*>(mat.codes) +
                        static_cast<std::int64_t>(row) * K;
        __m256 acc[4];
        for (int c = 0; c < cols; ++c) { acc[c] = _mm256_setzero_ps(); }
        for (int k = 0; k < K; k += 8) {
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k));
            const __m256i ext32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16);
            const __m256 wv     = _mm256_castsi256_ps(ext32);
            for (int c = 0; c < cols; ++c) {
                acc[c] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x_cols[c] + k), acc[c]);
            }
        }
        for (int c = 0; c < cols; ++c) { out_vals[c] = hsum256(acc[c]); }
        return;
    }

    if ((mat.qtype == QType::NVFP4 || mat.qtype == QType::NVFP4_MUL) &&
        mat.layout != QuantLayout::Csf32) {
        const float alpha =
            (mat.qtype == QType::NVFP4_MUL) ? mat.matrix_scale : (1.0F / mat.matrix_scale);
        const auto* row_codes = mat.codes + static_cast<std::int64_t>(row) * (K >> 1);
        const int groups      = K >> 4;
        __m256 acc[4];
        for (int c = 0; c < cols; ++c) { acc[c] = _mm256_setzero_ps(); }
        for (int g = 0; g < groups; ++g) {
            const std::uint8_t sb = mat.scales[common::nvfp4_scale_byte_offset(row, g, K)];
            const auto* tb        = common::nvfp4_tables.fp32[sb & 127U].data();
            const auto* cg        = row_codes + (g << 3);
            alignas(32) float wbuf[16];
            for (int j = 0; j < 8; ++j) {
                const std::uint8_t b = cg[j];
                wbuf[2 * j]          = tb[b & 0x0FU];
                wbuf[2 * j + 1]      = tb[b >> 4];
            }
            const __m256 w0 = _mm256_load_ps(wbuf);
            const __m256 w1 = _mm256_load_ps(wbuf + 8);
            const int k0    = g << 4;
            for (int c = 0; c < cols; ++c) {
                acc[c] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_cols[c] + k0), acc[c]);
                acc[c] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_cols[c] + k0 + 8), acc[c]);
            }
        }
        for (int c = 0; c < cols; ++c) { out_vals[c] = hsum256(acc[c]) * alpha; }
        return;
    }

    if (is_fp8_family_qtype(mat.qtype) && (K % 8) == 0) {
        const auto& lut     = fp8_e4m3fn_lut();
        const int gsz       = fp8_group_size(mat.qtype, K);
        const int k_blks    = (K + gsz - 1) / gsz;
        const auto* row_ptr = mat.codes + static_cast<std::int64_t>(row) * K;
        __m256 total[4];
        for (int c = 0; c < cols; ++c) { total[c] = _mm256_setzero_ps(); }
        for (int g = 0; g < k_blks; ++g) {
            const __m256 vs = _mm256_set1_ps(fp8_group_scale(mat, row, g, k_blks));
            const int k0    = g * gsz;
            const int kn    = std::min(gsz, K - k0);
            __m256 psum[4];
            for (int c = 0; c < cols; ++c) { psum[c] = _mm256_setzero_ps(); }
            for (int j = 0; j < kn; j += 8) {
                alignas(32) float wbuf[8];
                const auto* cp = row_ptr + k0 + j;
                for (int i = 0; i < 8; ++i) { wbuf[i] = lut[cp[i]]; }
                const __m256 wv = _mm256_load_ps(wbuf);
                for (int c = 0; c < cols; ++c) {
                    psum[c] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x_cols[c] + k0 + j), psum[c]);
                }
            }
            for (int c = 0; c < cols; ++c) { total[c] = _mm256_fmadd_ps(psum[c], vs, total[c]); }
        }
        for (int c = 0; c < cols; ++c) { out_vals[c] = hsum256(total[c]); }
        return;
    }

    if (mat.qtype == QType::Q4_G64_FP16 || mat.qtype == QType::Q5_G64_FP16 ||
        mat.qtype == QType::Q6_G64_FP16 || mat.qtype == QType::Q8_G32_FP16) {
        const int gsz    = (mat.qtype == QType::Q8_G32_FP16) ? 32 : 64;
        const int pad_k  = mat.padded_cols > 0 ? mat.padded_cols : ((K + gsz - 1) / gsz) * gsz;
        const int groups        = pad_k / gsz;
        const int active_groups = (K + gsz - 1) / gsz;
        const auto* sc16        = reinterpret_cast<const std::uint16_t*>(mat.scales);
        __m256 total[4];
        for (int c = 0; c < cols; ++c) { total[c] = _mm256_setzero_ps(); }
        for (int g = 0; g < active_groups; ++g) {
            const std::int64_t gi = static_cast<std::int64_t>(row) * groups + g;
            const __m256 vs       = _mm256_set1_ps(fp16_to_f32(sc16[gi]));
            const auto* cg        = mat.codes + gi * 32;
            const int k0          = g * gsz;
            __m256 psum[4];
            for (int c = 0; c < cols; ++c) { psum[c] = _mm256_setzero_ps(); }

            if (mat.qtype == QType::Q8_G32_FP16) {
                for (int j = 0; j < 32; j += 8) {
                    const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(cg + j));
                    const __m256 wv  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                    for (int c = 0; c < cols; ++c) {
                        psum[c] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x_cols[c] + k0 + j), psum[c]);
                    }
                }
            } else {
                alignas(32) float wbuf[64];
                if (mat.qtype == QType::Q4_G64_FP16) {
                    for (int j = 0; j < 32; ++j) {
                        const std::uint8_t b = cg[j];
                        wbuf[2 * j]          = static_cast<float>((static_cast<int>(b & 0x0FU) ^ 8) - 8);
                        wbuf[2 * j + 1]      = static_cast<float>((static_cast<int>(b >> 4) ^ 8) - 8);
                    }
                } else if (mat.qtype == QType::Q5_G64_FP16) {
                    const auto* hg = mat.high + gi * 8;
                    for (int j = 0; j < 64; ++j) {
                        const std::uint32_t lo = (cg[j >> 1] >> ((j & 1) * 4)) & 0x0FU;
                        const std::uint32_t hi = (hg[j >> 3] >> (j & 7)) & 1U;
                        wbuf[j] = static_cast<float>((static_cast<int>(lo | (hi << 4)) ^ 16) - 16);
                    }
                } else {
                    const auto* hg = mat.high + gi * 16;
                    for (int j = 0; j < 64; ++j) {
                        const std::uint32_t lo = (cg[j >> 1] >> ((j & 1) * 4)) & 0x0FU;
                        const std::uint32_t hi = (hg[j >> 2] >> ((j & 3) * 2)) & 3U;
                        wbuf[j] = static_cast<float>((static_cast<int>(lo | (hi << 4)) ^ 32) - 32);
                    }
                }
                for (int j = 0; j < 64; j += 8) {
                    const __m256 wv = _mm256_load_ps(wbuf + j);
                    for (int c = 0; c < cols; ++c) {
                        psum[c] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x_cols[c] + k0 + j), psum[c]);
                    }
                }
            }
            for (int c = 0; c < cols; ++c) { total[c] = _mm256_fmadd_ps(psum[c], vs, total[c]); }
        }
        for (int c = 0; c < cols; ++c) { out_vals[c] = hsum256(total[c]); }
        return;
    }

    // Csf32 fallback through AVX2 block decode
    const float alpha =
        (mat.qtype == QType::NVFP4_MUL) ? mat.matrix_scale : (1.0F / mat.matrix_scale);
    const auto* row_codes = mat.codes + static_cast<std::int64_t>(row) * (K >> 1);
    const int groups      = K >> 4;
    const std::uint64_t r32 = static_cast<std::uint64_t>(row) & ~31ULL;
    const std::uint64_t lr  = static_cast<std::uint64_t>(row) & 31ULL;
    __m256 acc[4];
    for (int c = 0; c < cols; ++c) { acc[c] = _mm256_setzero_ps(); }
    for (int g = 0; g < groups; g += 2) {
        std::uint8_t sblk[32][2];
        common::csf32_decode_block_32x2_host(mat.csf, r32, static_cast<std::uint64_t>(g), sblk);
        const int cnt = std::min(2, groups - g);
        for (int sub = 0; sub < cnt; ++sub) {
            const int gg   = g + sub;
            const auto* tb = common::nvfp4_tables.fp32[sblk[lr][sub] & 127U].data();
            const auto* cg = row_codes + (gg << 3);
            alignas(32) float wbuf[16];
            for (int j = 0; j < 8; ++j) {
                const std::uint8_t b = cg[j];
                wbuf[2 * j]          = tb[b & 0x0FU];
                wbuf[2 * j + 1]      = tb[b >> 4];
            }
            const __m256 w0 = _mm256_load_ps(wbuf);
            const __m256 w1 = _mm256_load_ps(wbuf + 8);
            const int k0    = gg << 4;
            for (int c = 0; c < cols; ++c) {
                acc[c] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_cols[c] + k0), acc[c]);
                acc[c] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_cols[c] + k0 + 8), acc[c]);
            }
        }
    }
    for (int c = 0; c < cols; ++c) { out_vals[c] = hsum256(acc[c]) * alpha; }
}

void avx2_gate_up(const CpuMoeMatrixView& mat, const float* const* x_cols, int cols, int row0,
                  int row_end, int intermediate, const MoeActivationSpec& act,
                  float* const* mid_cols) noexcept {
    for (int c0 = 0; c0 < cols; c0 += 4) {
        const int cn = std::min(4, cols - c0);
        for (int r = row0; r < row_end; ++r) {
            float gv[4], uv[4];
            dot_row_avx2(mat, r, x_cols + c0, cn, gv);
            dot_row_avx2(mat, intermediate + r, x_cols + c0, cn, uv);
            for (int c = 0; c < cn; ++c) { mid_cols[c0 + c][r] = eval_act_f32(act, gv[c], uv[c]); }
        }
    }
}

void avx2_down(const CpuMoeMatrixView& mat, const float* const* mid_cols, int cols, int row0,
               int row_end, const float* route_w, float* const* acc_cols) noexcept {
    for (int c0 = 0; c0 < cols; c0 += 4) {
        const int cn = std::min(4, cols - c0);
        for (int r = row0; r < row_end; ++r) {
            float dv[4];
            dot_row_avx2(mat, r, mid_cols + c0, cn, dv);
            for (int c = 0; c < cn; ++c) { acc_cols[c0 + c][r] += dv[c] * route_w[c0 + c]; }
        }
    }
}

} // namespace

CpuMoeKernelTable avx2_kernel_table() noexcept {
    return CpuMoeKernelTable{&avx2_gate_up, nullptr, nullptr, &avx2_down};
}

} // namespace ninfer::ops::cpu_moe
#endif
