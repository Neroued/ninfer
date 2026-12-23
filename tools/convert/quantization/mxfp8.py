"""G32 E4M3FN codes with UE8M0 power-of-two scales."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Mxfp8Words:
    codes: torch.Tensor
    scales: torch.Tensor


def quantize_mxfp8(weight: torch.Tensor | Mxfp8Words) -> Mxfp8Words:
    """Pass through encoded words or encode each group at its smallest covering power."""
    if isinstance(weight, Mxfp8Words):
        codes, scales = weight.codes, weight.scales
        if (
            codes.dtype != torch.uint8
            or scales.dtype != torch.uint8
            or codes.ndim != 2
            or min(codes.shape) <= 0
            or codes.shape[1] % 32
            or scales.shape != (len(codes), codes.shape[1] // 32)
        ):
            raise ValueError("MXFP8 requires uint8 codes [N,K] and UE8M0 scales [N,K/32]")
        if bool(((codes & 127) == 127).any()) or bool((scales == 255).any()):
            raise ValueError("MXFP8 source contains nonfinite words")
        return weight
    if weight.ndim != 2 or weight.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("MXFP8 requires a rank-two FP32 or BF16 matrix")
    n, k = weight.shape
    if min(n, k) <= 0 or k % 32:
        raise ValueError("MXFP8 requires positive N and K divisible by 32")
    x = weight.detach().float().reshape(n, k // 32, 32)
    peak = x.abs().amax(-1)
    if not bool(torch.isfinite(peak).all()):
        raise ValueError("MXFP8 source contains NaN or infinity")
    # Use binary64 for the boundary decision, including one ULP above 448 * 2**e.
    exponent = (peak.double() / 448.0).clamp_min(2.0**-127).log2().ceil()
    normalized = x / exponent.exp2().float().unsqueeze(-1)
    codes = normalized.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return Mxfp8Words(codes.reshape(n, k), (exponent + 127).byte())
