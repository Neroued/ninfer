"""E4M3FN row quantization with BF16 multipliers and optional source-grid alignment."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .lp_quant import QuantDiagnostics, quantize


@dataclass(frozen=True, slots=True)
class RowScaledFp8Words:
    codes: torch.Tensor
    scales: torch.Tensor


def _rows(
    weight,
    phase_mode,
    src_block_scales,
    src_block_rows,
    return_diagnostics,
    top01_threshold,
    compute_percentiles,
):
    codes, scales, diag = quantize(
        "fp8_row",
        weight,
        phase_mode=phase_mode,
        source_scales=src_block_scales,
        src_block_rows=src_block_rows,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = RowScaledFp8Words(codes, scales)
    return (words, diag) if return_diagnostics else words


def quantize_fp32_rows(
    weight: torch.Tensor,
    *,
    phase_mode: str = "maxabs",
    src_block_scales: torch.Tensor | None = None,
    src_block_rows: int = 128,
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> RowScaledFp8Words | tuple[RowScaledFp8Words, QuantDiagnostics]:
    if weight.dtype != torch.float32 or weight.ndim != 2:
        raise TypeError("FP8 quantization source must be a rank-two FP32 tensor")
    return _rows(
        weight,
        phase_mode,
        src_block_scales,
        src_block_rows,
        return_diagnostics,
        top01_threshold,
        compute_percentiles,
    )


def quantize_bf16_rows(
    weight: torch.Tensor,
    *,
    phase_mode: str = "maxabs",
    src_block_scales: torch.Tensor | None = None,
    src_block_rows: int = 128,
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> RowScaledFp8Words | tuple[RowScaledFp8Words, QuantDiagnostics]:
    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise TypeError("FP8 quantization source must be a rank-two BF16 tensor")
    return _rows(
        weight,
        phase_mode,
        src_block_scales,
        src_block_rows,
        return_diagnostics,
        top01_threshold,
        compute_percentiles,
    )
