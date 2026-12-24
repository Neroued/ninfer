#ifndef NINFER_LINEAR_COST_CAPI_H
#define NINFER_LINEAR_COST_CAPI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NINFER_LINEAR_COST_CAPI_VERSION 3
#define NINFER_COST_ARCH_SM12X 1
/* Downstream targets define distinct nonzero arch IDs in target-local headers. */

/* Numeric enum values follow types.h, activation_packet.h and routing_types.h.
 * All arrays use natural alignment. No pointers are retained across calls. */
typedef struct {
    double fixed_us, eff_bw_gbps, two_pass_bw_factor;
    int32_t two_pass_k_threshold;
    double resident_eff_bw_gbps;
} NinferCostAux;

typedef struct {
    uint32_t version, arch;
    int32_t sm_count, bf16_fp32_flops_per_sm_clk;
    uint64_t l2_bytes, smem_per_sm_bytes;
    double hbm_bw_gbps, hbm_write_bw_gbps, mixed_bw_gbps, l2_bw_gbps, bw_sat_fraction;
    double bf16_tflops, fp8_tflops, mxfp8_tflops, fp4_tflops, int8_tflops;
    double sm_clock_ghz, launch_overhead_us, pdl_overlap_frac;
    uint32_t bw_sat_points, bw_sat_wide_points;
    /* Interleaved pairs of active SM fraction and bandwidth fraction. */
    double bw_sat_curve[32];
    double bw_sat_curve_wide[32];
} NinferCostHardware;

typedef struct {
    int32_t qtype, layout, m, n, k, policy;
    int32_t has_bias, has_residual, has_bf16_input, split_bm_gcd;
    int32_t packet_scale_layout, prequantized, kind;
    uint64_t workspace_limit;
} NinferCostProblem;

typedef struct {
    uint32_t id;
    int32_t prototype, act_path, scale_layout;
    int32_t bm, bn, bk, split_row_granularity, k_warps, warps_per_cta;
    int32_t align_m, align_k, min_k, max_k, min_tokens, max_tokens;
    int32_t split_k_cap, epilogue_mask, supports_dynamic_raster, is_short_k_unpipelined;
    int32_t fused_quantize, uses_group_w_ratios, dynamic_smem_bytes, static_smem_bytes;
    int32_t real_occ, fixed_split_k, strided_splitk_store, single_wave_only;
    int32_t pipeline_stages;
    uint64_t internal_partial_bytes;
    /* Hardware measurements for this format and its auxiliary paths. */
    double deq_telements_per_s;
    NinferCostAux quantize, uniform_reduce, tail_reduce, swiglu_post;
} NinferCostKernel;

typedef struct {
    uint32_t id;
    double bw_eff, comp_eff, deq_eff, occ_overlap_alpha, cta_cycles_per_k, fixed_us;
    uint32_t ident_flags;
} NinferCostCalib;

typedef struct {
    uint32_t kernel_index;
    int32_t mode, splits, full_tiles, tail_tiles, split_ctas, raster, group_size;
    uint64_t workspace_bytes;
} NinferCostPlan;

typedef struct {
    NinferCostHardware hw;
    NinferCostProblem problem;
    NinferCostKernel kernel;
    NinferCostCalib calib;
    NinferCostPlan plan;
} NinferCostSample;

/* Return 0 on success, -1 on invalid input, -2 on ABI/arch mismatch,
 * -3 on insufficient capacity, -4 when no plan can be selected.
 * Evaluation takes an already enumerated plan. Batch uses independent samples.
 * Enumeration with plans == NULL queries the required count.
 * Selection uses one calibration per kernel, in matching order.
 * Workspace is the maximum over legal plans at this exact problem size. */
/* Production raster for a kernel, independent of Split-K. */
int ninfer_cost_choose_raster(const NinferCostHardware* hw, const NinferCostProblem* problem,
                              const NinferCostKernel* kernel, NinferCostPlan* plan);
int ninfer_cost_eval_plan(const NinferCostSample* sample, double* us);
int ninfer_cost_batch_eval(const NinferCostSample* samples, uint32_t count, double* us);
/* One byte per sample, true only for the raster used by production routing. */
int ninfer_cost_batch_raster_match(const NinferCostSample* samples, uint32_t count, uint8_t* matches);
int ninfer_cost_enumerate_legal_plans(const NinferCostHardware* hw, const NinferCostProblem* problem,
    const NinferCostKernel* kernels, uint32_t count, NinferCostPlan* plans,
    uint32_t capacity, uint32_t* required);
int ninfer_cost_select_best(const NinferCostHardware* hw, const NinferCostProblem* problem,
    const NinferCostKernel* kernels, uint32_t count, const NinferCostCalib* calib,
    NinferCostPlan* plan, double* us);
int ninfer_cost_workspace_bytes(const NinferCostHardware* hw, const NinferCostProblem* problem,
    const NinferCostKernel* kernels, uint32_t count, uint64_t* bytes);

#ifdef __cplusplus
}
#endif
#endif
