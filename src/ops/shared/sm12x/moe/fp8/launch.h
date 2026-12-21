#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/types.h"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/moe/core/grouping.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

enum class Fp8ScaleMode : std::uint8_t {
    Block128Bf16 = 0,
    Block128Fp32 = 1,
    Block64Bf16  = 2,
    RowBf16      = 3,
    Mxfp8        = 4,
};

[[nodiscard]] inline Fp8ScaleMode fp8_scale_mode_from_qtype(QType q) noexcept {
    switch (q) {
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: return Fp8ScaleMode::Block128Bf16;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32: return Fp8ScaleMode::Block128Fp32;
    case QType::FP8_E4M3FN_BLOCK64X64_BF16: return Fp8ScaleMode::Block64Bf16;
    case QType::FP8_E4M3FN_ROW_BF16: return Fp8ScaleMode::RowBf16;
    case QType::MXFP8: return Fp8ScaleMode::Mxfp8;
    default: return Fp8ScaleMode::Block128Bf16;
    }
}

struct Fp8MoeScratch {
    GroupedRoutingBuffers grp{};
    std::uint8_t* in_codes  = nullptr; // [T, H]
    void* in_scales         = nullptr; // float[T, H/64] (FP8) or uint8_t[T, H/32] (MXFP8)
    float* mid_fp32         = nullptr; // [A, I] (Small-M A16 decode)
    std::uint8_t* mid_codes = nullptr; // [A, I] (Grouped A8 MMA)
    void* mid_scales        = nullptr; // float[A, I/64] (FP8) or uint8_t[A, I/32] (MXFP8)
    float* contributions    = nullptr; // [A, H]
    float* routed_sum       = nullptr; // [T, H]
};

// Small-M Direct-Route A16 FP8/MXFP8 decode (2 kernels: GateUp -> PDL -> Fused Down+Epilogue).
void launch_fp8_direct_decode(const __nv_bfloat16* x, std::int32_t tokens,
                              const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                              const std::int32_t* route_ids, const float* route_weights,
                              DeviceSubset subset, DeviceValidity validity,
                              MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                              const float* shared_coeff, const void* residual, void* out,
                              DType out_dtype, MoeEpilogue epilogue, float* mid_fp32,
                              bool enable_decode_pdl, int pair_sms, cudaEvent_t shared_ready,
                              cudaStream_t stream);

// Medium/Large-M Persistent Grouped FP8/MXFP8 MMA (m16n8k32.f8f6f4 / kind::mxf8f6f4.block_scale).
// preq_group_k: 0 = per-token FP32 (Fp8RowA8), 32 = MXFP8 UE8M0, 64 = per-64 FP32,
// 128 = token-major per-128 FP32, < 0 = block-major per-128 FP32 with total_tokens = -preq_group_k.
void launch_fp8_grouped_mma(const __nv_bfloat16* x_bf16, const std::uint8_t* preq_codes,
                            const void* preq_scales, std::int32_t preq_group_k,
                            std::int32_t tokens, const RoutedMoeSpec& spec,
                            const MoeExpertsView& experts, const std::int32_t* route_ids,
                            const float* route_weights, DeviceSubset subset,
                            DeviceValidity validity, MoeHitCounter hit_counter,
                            const __nv_bfloat16* shared_out, const float* shared_coeff,
                            const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                            const Fp8MoeScratch& scratch, int sm_count, int grouped_waves_per_sm,
                            int tile_n, bool compact_sm_schedule, bool use_atomic, int dev, cudaEvent_t shared_ready,
                            cudaStream_t stream);

struct Fp8RowSharedEpilogue {
    const float* routed_sum       = nullptr;
    const float* shared_coeff     = nullptr;
    const __nv_bfloat16* residual = nullptr;
    bool add_residual             = false;
};

// Dense FP8 / MXFP8 Shared Expert (all 5 scale modes).
void launch_fp8_shared_block_a16(const __nv_bfloat16* x, int tokens, const MoeFfnSpec& spec,
                                 const SharedExpertWeights& weights, DeviceValidity validity,
                                 __nv_bfloat16* out, WorkspaceArena& ws, int dev,
                                 cudaStream_t stream, Fp8RowSharedEpilogue join = {});

void launch_fp8_shared_expert(const __nv_bfloat16* x, std::int32_t tokens, const MoeFfnSpec& spec,
                              const SharedExpertWeights& weights, DeviceValidity validity,
                              float* mid_fp32, std::uint8_t* in_codes, void* in_scales,
                              std::uint8_t* mid_codes, void* mid_scales, __nv_bfloat16* out_bf16,
                              int small_t_limit, int dev, cudaStream_t stream);

void launch_fp8_shared_decode_internal(const __nv_bfloat16* x, std::int32_t tokens,
                                       const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                       DeviceValidity validity, float* mid_fp32,
                                       __nv_bfloat16* out_bf16, cudaStream_t stream);


bool can_use_fp8_tma_grouped(const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                             std::int32_t tokens, bool use_atomic, bool dynamic) noexcept;

void launch_fp8_tma_grouped_pair(const std::uint8_t* in_codes, const void* in_scales,
                                 std::int32_t in_group_k, std::int32_t tokens,
                                 const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                                 const Fp8MoeScratch& scratch, int dev, cudaStream_t stream);

[[nodiscard]] bool can_use_fp8_row_shared_tma(const MoeFfnSpec& spec,
                                              const SharedExpertWeights& weights) noexcept;

bool launch_fp8_row_shared_tma_gate_up(const __nv_bfloat16* x, std::int32_t tokens,
                                       const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                       DeviceValidity validity, std::uint8_t* in_codes,
                                       float* in_scales, std::uint8_t* mid_codes,
                                       float* mid_scales, int dev, cudaStream_t stream,
                                       bool input_prequantized = false);

bool launch_fp8_row_shared_tma_down(std::int32_t tokens, const MoeFfnSpec& spec,
                                    const SharedExpertWeights& weights, DeviceValidity validity,
                                    const std::uint8_t* mid_codes, const float* mid_scales,
                                    __nv_bfloat16* out_bf16, int dev, cudaStream_t stream,
                                    Fp8RowSharedEpilogue ep = {});

bool launch_fp8_row_shared_tma(const __nv_bfloat16* x, std::int32_t tokens, const MoeFfnSpec& spec,
                               const SharedExpertWeights& weights, DeviceValidity validity,
                               std::uint8_t* in_codes, float* in_scales, std::uint8_t* mid_codes,
                               float* mid_scales, __nv_bfloat16* out_bf16, int dev,
                               cudaStream_t stream, Fp8RowSharedEpilogue ep = {});

} // namespace ninfer::ops::sm12x::moe
