#include "common/linear/cost_capi.h"
#include "shared/sm12x/linear/fp8_common/native_raster.h"
#include "shared/sm12x/linear/core/cost_model.h"

namespace {
using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::sm12x::cost;

int check(const NinferCostHardware* h, const NinferCostProblem* p) {
    if (!h || !p) return -1;
    if (h->version != NINFER_LINEAR_COST_CAPI_VERSION || h->arch != NINFER_COST_ARCH_SM12X)
        return -2;
    if (h->sm_count <= 0 || h->sm_clock_ghz <= 0 || h->hbm_bw_gbps <= 0 || h->l2_bw_gbps <= 0 ||
        (!h->bw_sat_points && h->bw_sat_fraction <= 0) || h->bw_sat_points > 16 ||
        h->bw_sat_wide_points > 16 || p->m <= 0 || p->n <= 0 || p->k <= 0)
        return -1;
    return 0;
}

bool valid(const NinferCostKernel& k) {
    return k.bm > 0 && k.bn > 0 && k.bk > 0 && k.align_m > 0 && k.align_k > 0 &&
           k.split_row_granularity > 0 && k.real_occ > 0 && k.pipeline_stages >= 0;
}

ChipHardwareProfile convert(const NinferCostHardware& x) {
    ChipHardwareProfile h{.sm_count           = x.sm_count,
                          .l2_bytes           = x.l2_bytes,
                          .smem_per_sm_bytes  = x.smem_per_sm_bytes,
                          .hbm_bw_gbps        = x.hbm_bw_gbps,
                          .hbm_write_bw_gbps  = x.hbm_write_bw_gbps,
                          .l2_bw_gbps         = x.l2_bw_gbps,
                          .bw_sat_fraction    = x.bw_sat_fraction,
                          .bf16_tflops        = x.bf16_tflops,
                          .fp8_tflops         = x.fp8_tflops,
                          .mxfp8_tflops       = x.mxfp8_tflops,
                          .fp4_tflops         = x.fp4_tflops,
                          .int8_tflops        = x.int8_tflops,
                          .sm_clock_ghz       = x.sm_clock_ghz,
                          .launch_overhead_us = x.launch_overhead_us,
                          .bf16_fp32_flops_per_sm_clk =
                              static_cast<uint16_t>(x.bf16_fp32_flops_per_sm_clk),
                          .bw_sat_points      = static_cast<uint8_t>(x.bw_sat_points),
                          .bw_sat_wide_points = static_cast<uint8_t>(x.bw_sat_wide_points),
                          .pdl_overlap_frac   = x.pdl_overlap_frac,
                          .mixed_bw_gbps      = x.mixed_bw_gbps};
    for (int i = 0; i < h.bw_sat_points; ++i)
        h.bw_sat_curve[i] = {x.bw_sat_curve[2 * i], x.bw_sat_curve[2 * i + 1]};
    for (int i = 0; i < h.bw_sat_wide_points; ++i)
        h.bw_sat_curve_wide[i] = {x.bw_sat_curve_wide[2 * i], x.bw_sat_curve_wide[2 * i + 1]};
    return h;
}

LinearProblemDesc convert(const NinferCostProblem& x) {
    return {QType(x.qtype),
            QuantLayout(x.layout),
            x.m,
            x.n,
            x.k,
            ActivationPolicy(x.policy),
            bool(x.has_bias),
            bool(x.has_residual),
            bool(x.has_bf16_input),
            x.split_bm_gcd,
            ScaleLayout(x.packet_scale_layout),
            bool(x.prequantized),
            ProjectionKind(x.kind),
            x.workspace_limit};
}

KernelMeta convert(const NinferCostKernel& x, const NinferCostProblem& p) {
    return {.id                      = x.id,
            .prototype               = CostPrototype(x.prototype),
            .act_path                = ActivationPath(x.act_path),
            .scale_layout            = ScaleLayout(x.scale_layout),
            .bm                      = x.bm,
            .bn                      = x.bn,
            .bk                      = x.bk,
            .split_row_granularity   = x.split_row_granularity,
            .k_warps                 = x.k_warps,
            .warps_per_cta           = x.warps_per_cta,
            .align_m                 = x.align_m,
            .align_k                 = x.align_k,
            .min_k                   = x.min_k,
            .max_k                   = x.max_k,
            .min_tokens              = x.min_tokens,
            .max_tokens              = x.max_tokens,
            .split_k_cap             = SplitKCapability(x.split_k_cap),
            .epilogue_mask           = EpilogueMask(x.epilogue_mask),
            .supports_dynamic_raster = bool(x.supports_dynamic_raster),
            .is_short_k_unpipelined  = bool(x.is_short_k_unpipelined),
            .fused_quantize          = bool(x.fused_quantize),
            .uses_group_w_ratios     = bool(x.uses_group_w_ratios),
            .strided_splitk_store    = bool(x.strided_splitk_store),
            .single_wave_only        = bool(x.single_wave_only),
            .dynamic_smem_bytes      = x.dynamic_smem_bytes,
            .static_smem_bytes       = x.static_smem_bytes,
            .real_occ                = x.real_occ,
            .fixed_split_k           = x.fixed_split_k,
            .internal_partial_bytes  = x.internal_partial_bytes,
            .fixed_group_rows        = static_cast<uint8_t>(sm12x::fp8_native::fixed_row_group(
                QType(p.qtype), CostPrototype(x.prototype), ActivationPath(x.act_path), x.bm, x.bn,
                ProjectionKind(p.kind) == ProjectionKind::SwiGlu, x.id)),
            .fixed_raster            = sm12x::fp8_native::fixed_raster_order(
                QType(p.qtype), CostPrototype(x.prototype), ActivationPath(x.act_path), x.bm, x.bn,
                ProjectionKind(p.kind) == ProjectionKind::SwiGlu, x.id),
            .pipeline_stages = x.pipeline_stages};
}

KernelCalib convert(const NinferCostCalib& x) {
    return {x.id,
            x.bw_eff,
            x.comp_eff,
            x.deq_eff,
            x.occ_overlap_alpha,
            x.cta_cycles_per_k,
            x.fixed_us,
            static_cast<uint8_t>(x.ident_flags)};
}

AuxKernelCostModel convert(const NinferCostAux& a) {
    return {a.fixed_us, a.eff_bw_gbps, a.two_pass_k_threshold, a.two_pass_bw_factor,
            a.resident_eff_bw_gbps};
}

PathMeasurements measured(const NinferCostKernel& x) {
    return {x.deq_telements_per_s, convert(x.quantize), convert(x.uniform_reduce),
            convert(x.tail_reduce)};
}

NinferCostPlan encode(uint32_t i, Plan x) {
    return {i,
            int(x.split.mode),
            x.split.splits,
            x.split.full_tiles,
            x.split.tail_tiles,
            x.split.split_ctas,
            int(x.raster.order),
            x.raster.group_size,
            x.workspace_bytes};
}

template <class Emit>
int visit(const NinferCostHardware* hw, const NinferCostProblem* p, const NinferCostKernel* kernels,
          uint32_t count, Emit emit, bool all_rasters = true) {
    if (int r = check(hw, p)) return r;
    if (!kernels && count) return -1;
    const auto h       = convert(*hw);
    const auto problem = convert(*p);
    for (uint32_t i = 0; i < count; ++i) {
        if (!valid(kernels[i])) return -1;
        const auto meta = convert(kernels[i], *p);
        enumerate(h, problem, meta, [&](Plan plan) { emit(i, plan, h, problem, meta); }, all_rasters);
    }
    return 0;
}
} // namespace

int ninfer_cost_choose_raster(const NinferCostHardware* hw, const NinferCostProblem* problem,
                              const NinferCostKernel* kernel, NinferCostPlan* plan) {
    if (int r = check(hw, problem)) return r;
    if (!kernel || !plan || !valid(*kernel)) return -1;
    const auto raster = choose_raster(convert(*hw), convert(*problem), convert(*kernel, *problem));
    plan->raster = static_cast<int>(raster.order);
    plan->group_size = raster.group_size;
    return 0;
}

int ninfer_cost_eval_plan(const NinferCostSample* s, double* us) {
    if (!s || !us) return -1;
    if (int r = check(&s->hw, &s->problem)) return r;
    if (!valid(s->kernel)) return -1;
    const auto& p = s->plan;
    const Plan plan{{SplitKMode(p.mode), p.splits, p.full_tiles, p.tail_tiles, p.split_ctas},
                    {RasterOrder(p.raster), p.group_size},
                    p.workspace_bytes};
    if (p.group_size <= 0 || (p.mode == 2 && p.tail_tiles <= 0)) return -1;
    *us = evaluate(convert(s->hw), convert(s->problem), convert(s->kernel, s->problem), convert(s->calib), plan,
                   measured(s->kernel))
              .total_us;
    return std::isfinite(*us) ? 0 : -1;
}

int ninfer_cost_batch_eval(const NinferCostSample* s, uint32_t n, double* us) {
    if (n && (!s || !us)) return -1;
    for (uint32_t i = 0; i < n; ++i)
        if (int r = ninfer_cost_eval_plan(s + i, us + i)) return r;
    return 0;
}

int ninfer_cost_batch_raster_match(const NinferCostSample* samples, uint32_t n, uint8_t* matches) {
    if (n && (!samples || !matches)) return -1;
    for (uint32_t i = 0; i < n; ++i) {
        const auto& s = samples[i];
        NinferCostPlan choice{};
        if (int r = ninfer_cost_choose_raster(&s.hw, &s.problem, &s.kernel, &choice)) return r;
        matches[i] = choice.raster == s.plan.raster && choice.group_size == s.plan.group_size;
    }
    return 0;
}

int ninfer_cost_enumerate_legal_plans(const NinferCostHardware* h, const NinferCostProblem* p,
                                      const NinferCostKernel* kernels, uint32_t count,
                                      NinferCostPlan* out, uint32_t cap, uint32_t* n) {
    if (!n) return -1;
    *n           = 0;
    const int rc = visit(h, p, kernels, count, [&](uint32_t i, Plan plan, const auto&...) {
        if (out && *n < cap) out[*n] = encode(i, plan);
        ++*n;
    });
    if (rc) return rc;
    return out && cap < *n ? -3 : 0;
}

int ninfer_cost_select_best(const NinferCostHardware* hw, const NinferCostProblem* p,
                            const NinferCostKernel* kernels, uint32_t count,
                            const NinferCostCalib* calib, NinferCostPlan* plan, double* us) {
    if (!calib || !plan || !us) return -1;
    *us = std::numeric_limits<double>::infinity();
    int rc =
        visit(hw, p, kernels, count,
              [&](uint32_t i, Plan x, const auto& h, const auto& prob, const auto& d) {
                  const double cost =
                      evaluate(h, prob, d, convert(calib[i]), x, measured(kernels[i])).total_us;
                  if (cost < *us) {
                      *us   = cost;
                      *plan = encode(i, x);
                  }
              }, false);
    if (rc) return rc;
    return std::isfinite(*us) ? 0 : -4;
}

int ninfer_cost_workspace_bytes(const NinferCostHardware* hw, const NinferCostProblem* p,
                                const NinferCostKernel* kernels, uint32_t count, uint64_t* bytes) {
    if (!bytes) return -1;
    *bytes = 0;
    return visit(hw, p, kernels, count, [&](uint32_t, Plan x, const auto&...) {
        *bytes = std::max<uint64_t>(*bytes, x.workspace_bytes);
    });
}
