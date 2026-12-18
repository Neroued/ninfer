#pragma once

#include "cuda_bridge.h"
#include "shared/sm12x/linear/candidates/candidates_cost.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::ops::sm12x::candidates {

void launch_sliced_candidates(const __nv_bfloat16* x, const Weight& w, const __nv_bfloat16* bias,
                              std::int64_t* out_keys, void* workspace, std::int32_t tokens,
                              const CandidateSpec& spec, int dev, cudaStream_t stream);

void launch_fused_q4_candidates(const __nv_bfloat16* x, const std::uint8_t* codes,
                                const std::uint8_t* scales, const __nv_bfloat16* bias,
                                std::int64_t* out_keys, void* workspace, std::int32_t rows,
                                std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                                const CandidateSpec& spec, int dev, cudaStream_t stream);

void launch_fused_fp8_row_candidates(const __nv_bfloat16* x, const std::uint8_t* codes,
                                     const __nv_bfloat16* scales, const __nv_bfloat16* bias,
                                     std::int64_t* out_keys, void* workspace, std::int32_t rows,
                                     std::int32_t k, std::int32_t tokens, const CandidateSpec& spec,
                                     int dev, cudaStream_t stream);

void launch_fused_mxfp8_candidates(const __nv_bfloat16* x, const std::uint8_t* codes,
                                   const std::uint8_t* scales, const __nv_bfloat16* bias,
                                   std::int64_t* out_keys, void* workspace, std::int32_t rows,
                                   std::int32_t k, std::int32_t tokens, const CandidateSpec& spec,
                                   int dev, cudaStream_t stream);

void launch_fused_bf16_candidates(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                  const __nv_bfloat16* bias, std::int64_t* out_keys,
                                  void* workspace, std::int32_t rows, std::int32_t k,
                                  std::int32_t tokens, const CandidateSpec& spec,
                                  int dev, cudaStream_t stream);

// Unified panel-explicit launcher used by Hub routing and benchmark enumeration.
void launch_fused_candidates_by_panel(const __nv_bfloat16* x, const Weight& w,
                                      const __nv_bfloat16* bias, std::int64_t* out_keys,
                                      void* workspace, std::int32_t tokens,
                                      const CandidateSpec& spec, int panel_rows, int dev,
                                      cudaStream_t stream);

// Real-instance hardware occupancy, register, and SMEM probe for all fused Stage-1 and Stage-2
// candidate kernels (queries cudaOccupancyMaxActiveBlocksPerMultiprocessor + cudaFuncGetAttributes).
[[nodiscard]] std::vector<CandidatesOccInfo> probe_candidates_pool_occ(int dev);

} // namespace ninfer::ops::sm12x::candidates
