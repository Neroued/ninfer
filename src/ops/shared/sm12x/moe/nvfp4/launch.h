#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/types.h"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/moe/core/grouping.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

struct Nvfp4MoeScratch {
    GroupedRoutingBuffers grp{};
    std::uint8_t* in_codes   = nullptr; // [T, H / 2]
    std::uint8_t* in_scales       = nullptr; // [T, in_scale_stride]
    std::uint8_t* gathered_codes  = nullptr; // [A, H / 2] (TMA sorted input)
    std::uint8_t* gathered_scales = nullptr; // [A, in_scale_stride16] (TMA sorted input)
    float* mid_fp32          = nullptr; // [A, I] (Small-M A16 decode)
    std::uint8_t* mid_codes  = nullptr; // [A, I / 2] (Grouped A4 MMA)
    std::uint8_t* mid_scales = nullptr; // [A, mid_scale_stride]
    float* contributions     = nullptr; // [A, H] (deterministic !Atomic)
    float* routed_sum        = nullptr; // [T, H] (Atomic)
};

// Quantizes BF16 x [H, T] -> NVFP4 codes [H/2, T] + E4M3 scales [scale_stride, T].
// Optionally zeroes `zero_routed_sum` [H, T] via streaming stores and/or emits row-wise
// FP8 E4M3 activations (`aux_fp8_codes`, `aux_fp8_scales`) in the same single sweep of `x`.
void launch_nvfp4_quantize_input(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t hidden,
                                 float input_divisor, ExpertActivationCalibration calibration,
                                 DeviceValidity validity, std::uint8_t* out_codes,
                                 std::uint8_t* out_scales, std::int32_t scale_stride,
                                 float* zero_routed_sum, cudaStream_t stream,
                                 bool pdl_overlap = false, std::uint8_t* aux_fp8_codes = nullptr,
                                 float* aux_fp8_scales = nullptr);

// Small-M Direct-Route A16 NVFP4 / NVFP4_MUL decode (2 kernels: GateUp -> PDL -> Fused Down+Epilogue).
// Supports both Swizzled (BlockScaleK16M128x4) and Csf32, all 5 activations, all 5 subsets.
void launch_nvfp4_direct_decode(const __nv_bfloat16* x, std::int32_t tokens,
                                const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                                const std::int32_t* route_ids, const float* route_weights,
                                DeviceSubset subset, DeviceValidity validity,
                                MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                                const float* shared_coeff, const void* residual, void* out,
                                DType out_dtype, MoeEpilogue epilogue, float* mid_fp32,
                                bool enable_decode_pdl, bool compact_sm_schedule,
                                cudaStream_t stream, bool wait_route_pdl = false,
                                cudaEvent_t shared_ready_event = nullptr);

void launch_nvfp4_grouped_a16(const __nv_bfloat16* x, int tokens, const RoutedMoeSpec& spec,
                              const ExpertBankDeviceView& bank, const int* ids, const float* coeff,
                              DeviceSubset subset, DeviceValidity validity, MoeHitCounter hits,
                              GroupedRoutingBuffers grp, float* mid, float* sum, int sms, int dev,
                              cudaStream_t stream, bool wait_route_pdl);

// Medium / Large-M Persistent Grouped NVFP4 MMA (m16n8k64.mxf4nvf4).
// Consumes either BF16 x (quantizing inline) OR pre-quantized (preq_codes, preq_scales, preq_scale_stride).
void launch_nvfp4_grouped_mma(const __nv_bfloat16* x_bf16, const std::uint8_t* preq_codes,
                              const std::uint8_t* preq_scales, std::int32_t preq_scale_stride,
                              std::int32_t preq_scale_tile_tokens, float preq_divisor,
                              std::int32_t tokens, const RoutedMoeSpec& spec,
                              const MoeExpertsView& experts, const std::int32_t* route_ids,
                              const float* route_weights, DeviceSubset subset,
                              DeviceValidity validity, MoeHitCounter hit_counter,
                              const __nv_bfloat16* shared_out, const float* shared_coeff,
                              const void* residual, void* out, DType out_dtype,
                              MoeEpilogue epilogue, const Nvfp4MoeScratch& scratch, int sm_count,
                              std::size_t l2_bytes, int grouped_waves_per_sm,
                              int tma_min_avg_load, bool compact_sm_schedule, int tile_n,
                              bool use_atomic, int dev, cudaStream_t stream,
                              cudaEvent_t shared_ready_event = nullptr,
                              bool wait_route_pdl = false, bool skip_finalize = false,
                              bool routed_sum_already_zeroed = false);

// Warp-specialized SM120 TMA NVFP4 / NVFP4_MUL Grouped MMA (GateUp + Down, Swizzled & Csf32).
int select_nvfp4_tma_cols(const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                          std::int32_t preq_scale_tile_tokens, std::int32_t tokens,
                          bool use_atomic, int tma_min_avg_load, bool dynamic) noexcept;

void launch_nvfp4_tma_grouped_pair(const std::uint8_t* in_codes, const std::uint8_t* in_scales,
                                   std::int32_t in_scale_stride, float in_quant_div,
                                   std::int32_t mid_scale_stride, std::int32_t tokens,
                                   const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                                   const Nvfp4MoeScratch& scratch, ExpertTiles tiles,
                                   int tma_cols, int sm_count,
                                   std::size_t l2_bytes, int dev, cudaStream_t stream,
                                   bool routed_sum_zeroed = false);

// Dense NVFP4 / NVFP4_MUL Shared Expert (Swizzled & Csf32, all 5 activations).
void launch_nvfp4_shared_expert(const __nv_bfloat16* x, std::int32_t tokens,
                                const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                DeviceValidity validity, float* mid_fp32, std::uint8_t* in_codes,
                                std::uint8_t* in_scales, std::uint8_t* mid_codes,
                                std::uint8_t* mid_scales, __nv_bfloat16* out_bf16,
                                int small_t_limit, cudaStream_t stream);

void launch_nvfp4_shared_decode_internal(const __nv_bfloat16* x, std::int32_t tokens,
                                         const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                         DeviceValidity validity, float* mid_fp32,
                                         __nv_bfloat16* out_bf16, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::moe
