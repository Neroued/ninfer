"""Max-abs E2M1 quantization with one FP32 scale per 256-element K group."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Fp4G256Words:
    codes: torch.Tensor
    scales: torch.Tensor


# Midpoints between E2M1 magnitudes {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
_E2M1_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def quantize_fp4_g256(weight: torch.Tensor) -> Fp4G256Words:
    """Quantize a 2D [N, K] BF16/FP32 matrix into packed E2M1 codes and FP32 K256 scales."""

    if weight.dtype not in (torch.bfloat16, torch.float32) or weight.dim() != 2:
        raise TypeError("FP4 G256 source must be a rank-two BF16 or FP32 tensor")
    n, k = weight.shape
    if n <= 0 or k <= 0 or k % 256:
        raise ValueError("FP4 G256 source requires positive N and K divisible by 256")
    groups = weight.detach().float().reshape(n, k // 256, 256)
    amax = groups.abs().amax(dim=-1)
    scales = amax / 6.0
    inv_scale = torch.where(scales > 0.0, 1.0 / scales, torch.zeros_like(scales))
    norm = groups * inv_scale.unsqueeze(-1)
    sign_bit = (norm < 0.0).to(torch.uint8) << 3
    mag = norm.abs()
    idx = torch.zeros(mag.shape, dtype=torch.uint8, device=mag.device)
    for t in _E2M1_THRESHOLDS:
        idx += (mag > t).to(torch.uint8)
    nibbles = (sign_bit | idx).reshape(n, k // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous().cpu()
    return Fp4G256Words(packed, scales.to(torch.float32).contiguous().cpu())
