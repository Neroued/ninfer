"""E4M3FN encoding with one BF16 or FP32 multiplier per 128-by-128 block."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .backend import QuantDiagnostics, quantize


@dataclass(frozen=True, slots=True)
class BlockScaledFp8Words:
    codes: torch.Tensor
    scales: torch.Tensor


def quantize_blocks(
    weight: torch.Tensor,
    *,
    scale_format: str = "bf16",
    phase_mode: str = "maxabs",
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> BlockScaledFp8Words | tuple[BlockScaledFp8Words, QuantDiagnostics]:
    """Encode BF16/FP32 ``[N,K]`` values; both axes contain complete 128 tiles."""

    codes, scales, diag = quantize(
        "fp8_block128",
        weight,
        scale_format=scale_format,
        phase_mode=phase_mode,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = BlockScaledFp8Words(codes, scales)
    return (words, diag) if return_diagnostics else words
