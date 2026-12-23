"""Low-nibble-first E2M1 codes with one FP32 scale per 256 columns."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .lp_quant import (
    AUTO_G32_PEAKS,
    LOWER_TIES,
    MAXABS_ONLY,
    RETAIN_G32_GRID,
    QuantDiagnostics,
    quantize,
)


@dataclass(frozen=True, slots=True)
class Fp4G256Words:
    codes: torch.Tensor
    scales: torch.Tensor
    moments: tuple[float, float, float, float, float] | None = None


def quantize_fp4_g256(
    weight: torch.Tensor,
    source_scales: torch.Tensor | None = None,
    *,
    lp: float = 3.0,
    channel_weights: torch.Tensor | None = None,
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> Fp4G256Words | tuple[Fp4G256Words, QuantDiagnostics]:
    """Fit Lp using decoded G32 scales or the eight local peak/6 candidates."""
    flags = LOWER_TIES | (AUTO_G32_PEAKS if source_scales is None else RETAIN_G32_GRID)
    codes, scales, diag = quantize(
        "fp4_g256",
        weight,
        lp=lp,
        flags=flags,
        source_scales=source_scales,
        channel_weights=channel_weights,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = Fp4G256Words(codes, scales)
    return (words, diag) if return_diagnostics else words


def quantize_fp4_g256_mse(
    weight: torch.Tensor,
    *,
    channel_weights: torch.Tensor | None = None,
    source_scales: torch.Tensor | None = None,
) -> Fp4G256Words:
    """Preserve the original L2 grid, dense upper ties and decoded G32 lower ties."""
    codes, scales, moments = quantize(
        "fp4_g256",
        weight,
        flags=RETAIN_G32_GRID,
        lp=2.0,
        min_alpha=0.45,
        grid_steps=16,
        refine_steps=6,
        source_scales=source_scales,
        channel_weights=channel_weights,
        moments_only=True,
    )
    return Fp4G256Words(codes.cpu(), scales.cpu(), moments)


def quantize_fp4_g256_maxabs(weight: torch.Tensor) -> Fp4G256Words:
    codes, scales, _ = quantize("fp4_g256", weight, flags=LOWER_TIES | MAXABS_ONLY)
    return Fp4G256Words(codes.cpu(), scales.cpu())
