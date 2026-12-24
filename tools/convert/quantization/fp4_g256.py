"""Low-nibble-first E2M1 codes with one FP32 scale per 256 columns."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .backend import (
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


def quantize_fp4_g256(
    weight: torch.Tensor,
    source_scales: torch.Tensor | None = None,
    *,
    lp: float = 3.0,
    maxabs_only: bool = False,
    channel_weights: torch.Tensor | None = None,
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> Fp4G256Words | tuple[Fp4G256Words, QuantDiagnostics]:
    """Fit Lp using decoded G32 scales or the eight local peak/6 candidates."""
    flags = LOWER_TIES | (AUTO_G32_PEAKS if source_scales is None else RETAIN_G32_GRID)
    if maxabs_only:
        flags |= MAXABS_ONLY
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
