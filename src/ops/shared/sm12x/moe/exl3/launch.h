#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/types.h"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/moe/core/grouping.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

[[nodiscard]] inline bool is_exl3_qtype(QType q) noexcept {
    return q == QType::EXL3_MUL1_B2 || q == QType::EXL3_MUL1_B3 || q == QType::EXL3_MUL1_B4;
}

[[nodiscard]] inline int exl3_bits_of(QType q) noexcept {
    switch (q) {
    case QType::EXL3_MUL1_B2:
        return 2;
    case QType::EXL3_MUL1_B3:
        return 3;
    case QType::EXL3_MUL1_B4:
        return 4;
    default:
        return 0;
    }
}

struct Exl3MoeScratch {
    GroupedRoutingBuffers grp{};
    __half* mid_had              = nullptr; // [A, I] FP16 Hadamard-transformed (or in-place INT8 for large-M)
    float* partial_gu            = nullptr; // Optional [A, 2 * I] FP32 pre-Hadamard gate/up for tiny-T decode
    float* routed_sum            = nullptr; // [T, H] FP32 routed sum
    std::size_t routed_sum_bytes = 0;       // Byte size of routed_sum
    std::byte* x_stage           = nullptr; // Optional staging buffer for chunked INT8 pre-transform (defaults to routed_sum)
    std::size_t x_stage_bytes    = 0;       // Byte size of x_stage
    std::byte* mid_s8            = nullptr; // Optional compacted [A, I+16] INT8 mid buffer for Down
    std::size_t mid_s8_bytes     = 0;       // Byte size of mid_s8
};

// Internal launch entry points implemented across exl3_{decode,grouped_f16,grouped_i8}.cu.
void launch_exl3_small_t_gate_up(const __nv_bfloat16* x, std::int32_t tokens,
                                 const ExpertBankDeviceView& bank, const GroupedRoutingBuffers& grp,
                                 const MoeFfnSpec& ffn, float* partial_gu, float* routed_sum,
                                 bool pdl_wait_grp, int sm_count, cudaStream_t stream);

void launch_exl3_small_t_down(const float* partial_gu, std::int32_t tokens, std::int32_t top_k,
                              const ExpertBankDeviceView& bank, const GroupedRoutingBuffers& grp,
                              const MoeFfnSpec& ffn, float* routed_sum, int sm_count,
                              cudaStream_t stream);

void launch_exl3_grouped_f16_gate_up(const __nv_bfloat16* x, const ExpertBankDeviceView& bank,
                                     const GroupedRoutingBuffers& grp, const MoeFfnSpec& ffn,
                                     __half* mid_had, int tile_m, int sm_count, int device_id,
                                     cudaStream_t stream);

void launch_exl3_grouped_f16_down(const __half* mid_had, const ExpertBankDeviceView& bank,
                                  const GroupedRoutingBuffers& grp, const MoeFfnSpec& ffn,
                                  float* routed_sum, int tile_m, int row_window, int sm_count,
                                  int device_id, cudaStream_t stream);

// Top-level EXL3 routed MoE dispatcher (zero host sync, 100% CUDA Graph capture-safe).
void launch_exl3_routed_moe(const __nv_bfloat16* x, std::int32_t tokens,
                            const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                            const std::int32_t* route_ids, const float* route_weights,
                            DeviceSubset subset, DeviceValidity validity,
                            MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                            const float* shared_coeff, const void* residual, void* out,
                            DType out_dtype, MoeEpilogue epilogue, const Exl3MoeScratch& sc,
                            int sm_count, std::size_t l2_bytes, int device_id,
                            cudaEvent_t shared_ready, bool defer_finalize,
                            cudaStream_t stream);

} // namespace ninfer::ops::sm12x::moe
