"""Zero-clipping INT8 with optional sign selection by L2 reconstruction error."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .lp_quant import ALLOW_NEG_SCALE, MAXABS_ONLY, SYMMETRIC, QuantDiagnostics, quantize


@dataclass(frozen=True, slots=True)
class Int8RowWords:
    codes: torch.Tensor
    scales: torch.Tensor


def quantize_int8_row(
    weight: torch.Tensor,
    *,
    symmetric: bool = False,
    allow_neg_scale: bool = True,
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> Int8RowWords | tuple[Int8RowWords, QuantDiagnostics]:
    """Default to asym_flip_maxabs, preferring positive scale on a tie."""
    flags = SYMMETRIC if symmetric else ALLOW_NEG_SCALE if allow_neg_scale else 0
    codes, scales, diag = quantize(
        "int8_row",
        weight,
        flags=flags | MAXABS_ONLY,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = Int8RowWords(codes, scales)
    return (words, diag) if return_diagnostics else words
