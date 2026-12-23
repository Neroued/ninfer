#ifndef NINFER_TOOLS_CONVERT_QUANTIZATION_LP_QUANT_ABI_H_
#define NINFER_TOOLS_CONVERT_QUANTIZATION_LP_QUANT_ABI_H_

/*
 * Hardware-neutral C11/C++17 ABI shared by all offline weight quantization backends:
 *   1. Portable SIMD C++17 OpenMP backend (HOST memory)
 *   2. NVIDIA SM12x fused 32-lane CUDA backend (DEVICE memory)
 *   3. Optional dynamically discovered accelerator plugins (DEVICE memory)
 *
 * Design invariants:
 *   - Pure C ABI, zero framework/PyTorch headers, zero vendor-specific macros.
 *   - All numerical tie-breaking, analytical Lp(K) tier selection, and diagnostic
 *     formulas are specified identically here so every backend matches within ULP.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NINFER_LP_QUANT_ABI_VERSION 1U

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

/* Scale phase-preservation modes for ninfer_quant_fp8_row. */
typedef enum NinferFp8PhaseMode {
    /* Exact FP32 input amax / 448 -> BF16 RNE (standard BF16/FP32 sources). */
    NINFER_FP8_PHASE_MAXABS = 0,
    /* Zero-clipping power-of-two scale 2^ceil(log2(amax / 448)) (lossless for UE8M0 FP8/MXFP8 sources). */
    NINFER_FP8_PHASE_POW2_ZERO_CLIP = 1,
    /* Zero-clipping candidate search over {2^k * s_src >= amax / 448} U {pow2, maxabs} (FP8 Block128 FP32 sources). */
    NINFER_FP8_PHASE_SRC_BLOCK_ZERO_CLIP = 2,
} NinferFp8PhaseMode;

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
 *   - Length of unit_* arrays:
 *       * FP4_G256: num_units = n * (k / 256)  (one entry per 256-element group)
 *       * INT4_ROW / INT8_ROW / FP8_ROW: num_units = n  (one entry per row)
 *   - unit_eta = (amax / std) / sqrt(2 * ln(m))  (0.0f if std == 0), where m is group/row length.
 *   - unit_peak_chop = |w_peak - w_hat_peak| / |w_peak|  (0.0f if amax == 0),
 *     measured at the maximum-magnitude element of the group/row.
 */
typedef struct NinferQuantDiagBuffers {
    NinferQuantMoments* moments_out;
    float* unit_eta_out;
    float* unit_peak_chop_out;
    float top01_threshold; /* < 0.0f disables top01_ref_sq / top01_err_sq accumulation */
} NinferQuantDiagBuffers;

/* Query ABI version (must return NINFER_LP_QUANT_ABI_VERSION). */
uint32_t ninfer_lp_quant_abi_version(void);

/* Query expected tensor memory space (NINFER_QUANT_MEM_HOST or NINFER_QUANT_MEM_DEVICE). */
int32_t ninfer_lp_quant_memory_space(void);

/* Query short static ASCII backend identifier (e.g. "cpu_openmp", "cuda_sm12x", or plugin name). */
const char* ninfer_lp_quant_backend_name(void);

/*
 * FP4 E2M1 G256 quantization (RowGroupScale, FP32 scale per 256 elements, packed nibble lo=even hi=odd).
 *
 * Parameters:
 *   weight          : [n, k] contiguous input (F32 or BF16), k % 256 == 0.
 *   source_scales   : optional [n, k / 32] FP32 nonnegative decoded G32 scales (nullable).
 *   channel_weights : optional [k] FP32 positive per-channel importance weights (nullable).
 *   lp              : Lp objective exponent (default 3.0f; <= 0 selects 3.0f).
 *                     Fast exact paths: 2.0, 2.5, 3.0, 3.5, 4.0 (zero powf).
 *   min_alpha       : lower clipping ratio (<= 0 selects 0.35f).
 *   grid_steps      : uniform clipping grid count in [1.0, min_alpha] (<= 0 selects 20).
 *   refine_steps    : AM/IRLS refinement steps (< 0 selects 6 for lp==2.0 else 4).
 *   codes_out       : [n, k / 2] uint8 packed E2M1 codes (lo nibble = even col, hi nibble = odd col).
 *   scales_out      : [n, k / 256] FP32 nonnegative scales (zero group emits scale = 1.0f and zero codes).
 *   diag            : optional diagnostic buffers (nullable).
 *   stream          : optional opaque device stream handle (NULL for default stream / ignored on CPU).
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
 * INT4 RowScale quantization (two's-complement [-8, 7] nibbles lo=even hi=odd, signed FP32 row_scale).
 *
 * Analytical 3-tier default when lp <= 0.0f (conserving dimensionless peak-truncation pressure Gamma <= 0.45):
 *   - k <= 2048         -> p_base = 3.0f
 *   - 2048 < k <= 8192  -> p_base = 3.5f
 *   - k > 8192          -> p_base = 4.0f
 *   With NINFER_INT_FLAG_AUTO_HEAVY_TAIL_BUMP: if row eta > 2.2f, p_eff = min(4.0f, p_base + 0.5f).
 *
 * Auto defaults when <= 0:
 *   - min_alpha    : (p_eff >= 3.0f) ? 0.50f : 0.30f
 *   - grid_steps   : (p_eff >= 3.0f) ? 16 : 24
 *   - refine_steps : (< 0) ? 4 : refine_steps
 *
 * Zero row emits scale = 0.0f and zero codes.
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
 * INT8 RowScale quantization (signed int8 [-128, 127], signed FP32 row_scale).
 * Default flags = NINFER_INT_FLAG_ALLOW_NEG_SCALE | NINFER_INT_FLAG_MAXABS_ONLY (asym_flip_maxabs).
 * Zero row emits scale = 0.0f and zero codes.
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
 * FP8 E4M3FN RowScale quantization with Grid-Phase Preservation (BF16 nonnegative row scales).
 *
 * Parameters:
 *   phase_mode       : NinferFp8PhaseMode (0=maxabs, 1=pow2_zero_clip, 2=src_block_zero_clip).
 *   src_block_scales : for phase_mode==2, FP32 array [ceil((row_offset + n) / src_block_rows), num_src_blocks]
 *                      where row r accesses block row (r / src_block_rows). Nullable for modes 0/1.
 *   src_block_rows   : number of rows sharing each source block scale row (e.g. 128; 1 if pre-expanded).
 *   num_src_blocks   : number of block scale columns per row (e.g. k / 128).
 *   codes_out        : [n, k] uint8 finite E4M3FN code words.
 *   scales_bf16_out  : [n] uint16 raw BF16 nonnegative scale words (zero row -> 0x0000 and zero codes).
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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* NINFER_TOOLS_CONVERT_QUANTIZATION_LP_QUANT_ABI_H_ */
