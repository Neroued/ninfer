#ifndef NINFER_TOOLS_CONVERT_QUANTIZATION_QUANT_ABI_H_
#define NINFER_TOOLS_CONVERT_QUANTIZATION_QUANT_ABI_H_

/*
 * Hardware-neutral C11/C++17 ABI shared by all offline weight quantization backends:
 *   1. Portable SIMD C++17 OpenMP backend (HOST memory, all 8 ops)
 *   2. Standard CUDA fused backend (DEVICE memory, all 8 ops)
 *   3. Dynamically discovered accelerator plugins (DEVICE memory, capability-masked)
 *
 * Design invariants:
 *   - Pure C ABI, zero framework/PyTorch headers, zero vendor-specific macros.
 *   - All in-tree backends compile against this header with header content hashed
 *     into the JIT cache key; capability discovery uses ninfer_quant_capabilities().
 *   - Tie-breaking, analytical Lp(K) tier selection, directed-rounding B&B rules,
 *     and single-pass diagnostic formulas are defined identically across backends.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum NinferQuantInputDType {
    NINFER_QUANT_F32 = 0,
    NINFER_QUANT_BF16 = 1,
} NinferQuantInputDType;

typedef enum NinferQuantMemorySpace {
    NINFER_QUANT_MEM_HOST = 0,
    NINFER_QUANT_MEM_DEVICE = 1,
} NinferQuantMemorySpace;

typedef enum NinferQuantStatus {
    NINFER_QUANT_OK = 0,
    NINFER_QUANT_ERR_NONFINITE = 1,
    NINFER_QUANT_ERR_INVALID_ARG = -1,
    NINFER_QUANT_ERR_UNSUPPORTED = -2,
    NINFER_QUANT_ERR_RUNTIME = -3,
} NinferQuantStatus;

/* Capability bitmask returned by ninfer_quant_capabilities(). */
typedef enum NinferQuantCapability {
    NINFER_QUANT_CAP_FP4_G256 = 1ULL << 0,
    NINFER_QUANT_CAP_INT4_ROW = 1ULL << 1,
    NINFER_QUANT_CAP_INT8_ROW = 1ULL << 2,
    NINFER_QUANT_CAP_FP8_ROW = 1ULL << 3,
    NINFER_QUANT_CAP_FP8_BLOCK128 = 1ULL << 4,
    NINFER_QUANT_CAP_MXFP8 = 1ULL << 5,
    NINFER_QUANT_CAP_STORED_SCALE = 1ULL << 6,
    NINFER_QUANT_CAP_GROUPED_FP16 = 1ULL << 7,
} NinferQuantCapability;

/* Bitflags for ninfer_quant_fp4_g256. */
typedef enum NinferFp4G256Flags {
    /* Break exact E2M1 midpoint ties toward lower magnitude (default when source_scales != NULL). */
    NINFER_FP4_FLAG_LOWER_TIES = 1 << 0,
    /* When source_scales == NULL, evaluate the 8 sub-group G32 peak/6 scales as extra candidates. */
    NINFER_FP4_FLAG_AUTO_G32_PEAKS = 1 << 1,
    /* Fast max-abs encoding (scale = amax / 6.0f), skipping grid search and IRLS refinement. */
    NINFER_FP4_FLAG_MAXABS_ONLY = 1 << 2,
    /* When source_scales != NULL, also include the 16/32..31/32 grid points for strict coverage. */
    NINFER_FP4_FLAG_RETAIN_G32_GRID = 1 << 3,
} NinferFp4G256Flags;

/* Bitflags for ninfer_quant_int4_row and ninfer_quant_int8_row. */
typedef enum NinferIntRowFlags {
    /* Restrict codes to symmetric [-7, 7] (INT4) or [-127, 127] (INT8) instead of [-8, 7] / [-128, 127]. */
    NINFER_INT_FLAG_SYMMETRIC = 1 << 0,
    /* Evaluate both +scale and -scale to flip two's-complement asymmetry [-8, 7] <-> [-7, 8]. */
    NINFER_INT_FLAG_ALLOW_NEG_SCALE = 1 << 1,
    /* Skip clipping search and IRLS refinement (max-abs / asym_flip_maxabs only). */
    NINFER_INT_FLAG_MAXABS_ONLY = 1 << 2,
    /* When lp <= 0 (auto analytical 3-tier mode), bump p by +0.5 (capped at 4.0) if row eta > 2.2. */
    NINFER_INT_FLAG_AUTO_HEAVY_TAIL_BUMP = 1 << 3,
} NinferIntRowFlags;

/* Scale phase-preservation modes for ninfer_quant_fp8_row and ninfer_quant_fp8_block128. */
typedef enum NinferFp8PhaseMode {
    /* Exact FP32 input amax / 448 (rounded to target scale dtype). */
    NINFER_FP8_PHASE_MAXABS = 0,
    /* Zero-clipping power-of-two scale 2^ceil(log2(amax / 448)) (lossless for UE8M0 FP8/MXFP8 sources). */
    NINFER_FP8_PHASE_POW2_ZERO_CLIP = 1,
    /* Zero-clipping candidate search over {2^k * s_src >= amax / 448} U {pow2, ceil_bf16(amax/448)} (fp8_row only). */
    NINFER_FP8_PHASE_SRC_BLOCK_ZERO_CLIP = 2,
} NinferFp8PhaseMode;

/* Bitflags for ninfer_quant_stored_scale. */
typedef enum NinferStoredScaleFlags {
    /* Select NF4 codebook (16 levels in [-1, 1], single divisor); when clear, selects NVFP4 E2M1. */
    NINFER_STORED_SCALE_NF4 = 1 << 0,
} NinferStoredScaleFlags;

/*
 * Exact streaming reconstruction moments accumulated across a call.
 * Matches Python QuantizationStats plus top-0.1% outlier fidelity accumulators.
 */
typedef struct NinferQuantMoments {
    double signal;        /* sum(w^2) */
    double noise;         /* sum((w - w_hat)^2) */
    double reconstructed; /* sum(w_hat^2) */
    double dot;           /* sum(w * w_hat) */
    double max_relative;  /* max(|w - w_hat| / |w|) over w != 0 */
    double top01_ref_sq;  /* sum(w^2) over |w| >= top01_threshold (if top01_threshold >= 0) */
    double top01_err_sq;  /* sum((w - w_hat)^2) over |w| >= top01_threshold */
} NinferQuantMoments;

/*
 * Optional single-pass diagnostic outputs (all pointer members may be NULL).
 *
 * Memory-space contract:
 *   - moments_out is ALWAYS a HOST pointer (written synchronously before return).
 *   - unit_eta_out and unit_peak_chop_out live in the SAME memory space as the
 *     input weight tensor (HOST for CPU OpenMP, DEVICE for GPU backends).
 *   - Length of unit_* arrays (num_units):
 *       * FP4_G256     : n * (k / 256)          (m = 256)
 *       * INT4_ROW     : n                      (m = k)
 *       * INT8_ROW     : n                      (m = k)
 *       * FP8_ROW      : n                      (m = k)
 *       * FP8_BLOCK128 : (n / 128) * (k / 128)  (m = 16384, row-major [n/128, k/128])
 *       * MXFP8        : n * (k / 32)           (m = 32)
 *       * STORED_SCALE : matrices * n * (k / 16) (m = 16)
 *       * GROUPED_FP16 : n * (k_pad / group_size) (m = logical elements in group, <= group_size)
 *   - unit_eta = (peak / sqrt(var * 2 * ln(m))) if (var > 0 && m > 1) else 0.0f,
 *     where var = (sum(w^2) - sum(w)^2 / m) / m.
 *   - unit_peak_chop = |w_peak - w_hat_peak| / |w_peak| (0.0f if peak == 0),
 *     measured at the first element in unit order with |w| == peak.
 */
typedef struct NinferQuantDiagBuffers {
    NinferQuantMoments* moments_out;
    float* unit_eta_out;
    float* unit_peak_chop_out;
    float top01_threshold; /* < 0.0f disables top01_ref_sq / top01_err_sq accumulation */
} NinferQuantDiagBuffers;

/* Query expected tensor memory space (NINFER_QUANT_MEM_HOST or NINFER_QUANT_MEM_DEVICE). */
int32_t ninfer_quant_memory_space(void);

/* Query short static ASCII backend identifier (e.g. "cpu_openmp", "cuda", or plugin name). */
const char* ninfer_quant_backend_name(void);

/* Query bitmask of NinferQuantCapability flags exported by this backend. */
uint64_t ninfer_quant_capabilities(void);

/*
 * 1. FP4 E2M1 G256 quantization (RowGroupScale, FP32 scale per 256 elements, lo=even hi=odd).
 *    weight          : [n, k] contiguous (F32 or BF16), k % 256 == 0.
 *    source_scales   : optional [n, k / 32] FP32 nonnegative G32 scales (nullable).
 *    channel_weights : optional [k] FP32 positive per-channel weights (nullable).
 *    codes_out       : [n, k / 2] uint8 packed E2M1 codes.
 *    scales_out      : [n, k / 256] FP32 nonnegative scales (zero group -> scale = 1.0f, codes = 0).
 */
int32_t ninfer_quant_fp4_g256(
    const void* weight,
    int32_t input_dtype,
    int64_t n,
    int64_t k,
    const float* source_scales,
    const float* channel_weights,
    float lp,
    float min_alpha,
    int32_t grid_steps,
    int32_t refine_steps,
    int32_t flags,
    uint8_t* codes_out,
    float* scales_out,
    NinferQuantDiagBuffers* diag,
    void* stream);

/*
 * 2. INT4 RowScale quantization (two's-complement [-8, 7] nibbles lo=even hi=odd, signed FP32 scale).
 *    Analytical 3-tier default when lp <= 0: k<=2048 -> 3.0, <=8192 -> 3.5, >8192 -> 4.0
 *    (+0.5 capped at 4.0 when AUTO_HEAVY_TAIL_BUMP and row eta > 2.2).
 *    Zero row emits scale = 0.0f and zero codes.
 */
int32_t ninfer_quant_int4_row(
    const void* weight,
    int32_t input_dtype,
    int64_t n,
    int64_t k,
    const float* channel_weights,
    float lp,
    float min_alpha,
    int32_t grid_steps,
    int32_t refine_steps,
    int32_t flags,
    uint8_t* codes_out,
    float* scales_out,
    NinferQuantDiagBuffers* diag,
    void* stream);

/*
 * 3. INT8 RowScale quantization (signed int8 [-128, 127], signed FP32 row_scale).
 *    Zero-clipping asym_flip_maxabs (L2 tie-break between +scale and -scale, positive wins ties).
 *    Zero row emits scale = 0.0f and zero codes.
 */
int32_t ninfer_quant_int8_row(
    const void* weight,
    int32_t input_dtype,
    int64_t n,
    int64_t k,
    int32_t flags,
    int8_t* codes_out,
    float* scales_out,
    NinferQuantDiagBuffers* diag,
    void* stream);

/*
 * 4. FP8 E4M3FN RowScale quantization with Grid-Phase Preservation (BF16 nonnegative row scales).
 *    codes_out       : [n, k] uint8 finite E4M3FN code words.
 *    scales_bf16_out : [n] uint16 raw BF16 nonnegative scale words (zero row -> 0x0000, codes = 0).
 */
int32_t ninfer_quant_fp8_row(
    const void* weight,
    int32_t input_dtype,
    int64_t n,
    int64_t k,
    int32_t phase_mode,
    const float* src_block_scales,
    int32_t src_block_rows,
    int32_t num_src_blocks,
    int32_t flags,
    uint8_t* codes_out,
    uint16_t* scales_bf16_out,
    NinferQuantDiagBuffers* diag,
    void* stream);

/*
 * 5. FP8 E4M3FN 128x128 Block quantization (direct 2D tile read/write, zero permute copy).
 *    weight      : [n, k] contiguous (F32 or BF16), n % 128 == 0, k % 128 == 0.
 *    scale_dtype : NINFER_QUANT_F32 (float* scales_out) or NINFER_QUANT_BF16 (uint16_t* scales_out).
 *    phase_mode  : NINFER_FP8_PHASE_MAXABS (0) or NINFER_FP8_PHASE_POW2_ZERO_CLIP (1).
 *    codes_out   : [n, k] uint8 finite E4M3FN code words.
 *    scales_out  : [n / 128, k / 128] nonnegative scales (zero block -> 0, codes = 0).
 *                  For MAXABS + F32: s = max(peak / 448.0f, 2^-149).
 *                  For MAXABS + BF16: RNE BF16 of (double(peak) / 448.0), min word 1.
 *                  For POW2_ZERO_CLIP: 2^ceil(log2(double(peak) / 448.0)), exponent in [-126, 127].
 */
int32_t ninfer_quant_fp8_block128(
    const void* weight,
    int32_t input_dtype,
    int64_t n,
    int64_t k,
    int32_t scale_dtype,
    int32_t phase_mode,
    int32_t flags,
    uint8_t* codes_out,
    void* scales_out,
    NinferQuantDiagBuffers* diag,
    void* stream);

/*
 * 6. MXFP8 G32 quantization (E4M3FN codes + UE8M0 power-of-two scales).
 *    weight     : [n, k] contiguous (F32 or BF16), k % 32 == 0.
 *    codes_out  : [n, k] uint8 finite E4M3FN code words.
 *    scales_out : [n, k / 32] uint8 UE8M0 exponent+127 in [0, 254] (zero group -> word 0, codes = 0).
 *                 Uses FP64 boundary decision: e = clamp(ceil(log2(max(double(peak)/448.0, 2^-127))), -127, 127).
 */
int32_t ninfer_quant_mxfp8(
    const void* weight,
    int32_t input_dtype,
    int64_t n,
    int64_t k,
    int32_t flags,
    uint8_t* codes_out,
    uint8_t* scales_out,
    NinferQuantDiagBuffers* diag,
    void* stream);

/*
 * 7. Stored-scale G16 exhaustive FP64 MSE quantization (NVFP4 and NF4_G16_E4M3FN).
 *    weight          : [matrices, n, k] contiguous (F32 or BF16), k % 16 == 0.
 *    divisor         : positive finite FP64 object divisor used when matrix_divisors == NULL.
 *    matrix_divisors : optional [matrices] positive finite FP32 divisors in weight memory space
 *                      (NVFP4 batched banks only; must be NULL when NINFER_STORED_SCALE_NF4 is set).
 *    codes_out       : [matrices, n, k / 2] uint8 packed 4-bit codes (lo=even, hi=odd).
 *    scales_out      : [matrices, n, k / 16] uint8 E4M3FN scale word in [0, 126] (zero group -> 0).
 *    Diagnostics reconstruct w_hat = code_val * scale_val / divisor_m against unscaled w.
 */
int32_t ninfer_quant_stored_scale(
    const void* weight,
    int32_t input_dtype,
    int64_t matrices,
    int64_t n,
    int64_t k,
    double divisor,
    const float* matrix_divisors,
    int32_t flags,
    uint8_t* codes_out,
    uint8_t* scales_out,
    NinferQuantDiagBuffers* diag,
    void* stream);

/*
 * 8. Grouped 1D discrete FP16 exhaustive MSE quantization (Q4_G64, Q5_G64, Q6_G64, Q8_G32).
 *    weight     : [n, k] contiguous logical matrix (F32 or BF16).
 *    k_pad      : padded column width >= k, multiple of group_size (64 for 4/5/6-bit, 32 for 8-bit).
 *                 Tail lanes [k, k_pad) are implicitly zero (emit code 0, zero error contribution).
 *    bits       : 4, 5, 6, or 8.
 *    codes_out  : [n, k_pad] signed int8 two's-complement codes in [qmin, qmax].
 *    scales_out : [n, k_pad / group_size] uint16 raw IEEE-754 binary16 signed scales (zero group -> 0).
 */
int32_t ninfer_quant_grouped_fp16(
    const void* weight,
    int32_t input_dtype,
    int64_t n,
    int64_t k,
    int64_t k_pad,
    int32_t bits,
    int32_t flags,
    int8_t* codes_out,
    uint16_t* scales_out,
    NinferQuantDiagBuffers* diag,
    void* stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* NINFER_TOOLS_CONVERT_QUANTIZATION_QUANT_ABI_H_ */
