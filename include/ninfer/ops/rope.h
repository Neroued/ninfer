#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

enum class RopeLayout : std::uint8_t {
    SplitHalf   = 0, // NeoX: pair i rotates (x[i], x[i + R/2])
    Interleaved = 1, // Adjacent-pair / MLA / Vision-2D-interleaved: pair i rotates (x[2i], x[2i+1])
};

struct RopeSpec {
    RopeLayout layout                         = RopeLayout::SplitHalf;
    std::int32_t rotary_dim                   = 0;       // 0 = full head_dim; else even in (0, head_dim]
    float theta                               = 10000.0F;
    float attention_scale                     = 1.0F;    // YaRN mscale multiplier applied to cos/sin
    const Tensor* inv_freq                    = nullptr; // Optional Device FP32 [rotary_dim / 2] (YaRN / LongRoPE)
    std::array<std::int32_t, 3> mrope_sections = {0, 0, 0}; // 3D M-RoPE [T,3]: {0,0,0}=unbounded interleaved (i%3), else sections
    bool mrope_interleaved                    = false;   // 3D M-RoPE with non-zero sections: false=contiguous, true=bounded interleaved
    bool vision_2d_swap_axes                  = false;   // 2D [T,2]: false => first half axis 0, second half axis 1; true => axis 1 then axis 0
    std::int32_t rotary_offset                = 0;       // Feature offset in [0, head_dim - rotary_dim] (e.g. 448 for tail-64 of 512)
    bool inverse                              = false;   // true => conjugate rotation (sin -> -sin) for post-attention inverse RoPE
};

// In-place RoPE on Q and K (or single tensor X).
// q, k, x: Device BF16 [head_dim, heads, T] (or [head_dim, heads, W, B]), contiguous features & heads,
// optional padded token stride. Supports arbitrary head_dim (including head_dim = 512), non-zero
// rotary_offset (untouched features outside [rotary_offset, rotary_offset + rotary_dim)), and inverse.
// positions: contiguous Device I32:
//   - 1D: [T] or [W, B] (product == total_tokens)
//   - 2D vision: [T, 2]
//   - 3D M-RoPE: [T, 3]
void rope(const Tensor& positions, const RopeSpec& spec, Tensor& q, Tensor& k,
          const ExecutionView& exec);
void rope(const Tensor& positions, const RopeSpec& spec, Tensor& x, const ExecutionView& exec);

// Fused per-head RMSNorm + RoPE in FP32 with a single BF16 writeback (no intermediate BF16 norm).
// q_norm_weight, k_norm_weight, norm_weight: contiguous Device BF16 or FP32 [head_dim].
// Supports arbitrary head_dim, head counts, 1D/2D/3D positions, SplitHalf/Interleaved, and unit_offset.
void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight,
                  const Tensor& k_norm_weight, float epsilon, const RopeSpec& spec, Tensor& q,
                  Tensor& k, const ExecutionView& exec, bool unit_offset = false);

void rmsnorm_rope(const Tensor& positions, const Tensor& norm_weight, float epsilon,
                  const RopeSpec& spec, Tensor& x, const ExecutionView& exec,
                  bool unit_offset = false);

} // namespace ninfer::ops
