"""Signed INT4 with an independently oriented two's-complement grid per row."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .lp_quant import (
    ALLOW_NEG_SCALE,
    AUTO_HEAVY_TAIL_BUMP,
    MAXABS_ONLY,
    SYMMETRIC,
    QuantDiagnostics,
    quantize,
)


@dataclass(frozen=True, slots=True)
class Int4RowWords:
    codes: torch.Tensor
    scales: torch.Tensor


def quantize_int4_row(
    weight: torch.Tensor,
    *,
    lp: float = 0.0,
    channel_weights: torch.Tensor | None = None,
    heavy_tail_bump: bool = True,
    symmetric: bool = False,
    allow_neg_scale: bool = True,
    maxabs_only: bool = False,
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> Int4RowWords | tuple[Int4RowWords, QuantDiagnostics]:
    """Use L3/L3.5/L4 at K boundaries 2048 and 8192, or a fixed positive lp.

    maxabs_only selects asym_flip_maxabs with the default orientation flags.
    """
    flags = SYMMETRIC if symmetric else ALLOW_NEG_SCALE if allow_neg_scale else 0
    if heavy_tail_bump:
        flags |= AUTO_HEAVY_TAIL_BUMP
    if maxabs_only:
        flags |= MAXABS_ONLY
    codes, scales, diag = quantize(
        "int4_row",
        weight,
        flags=flags,
        lp=lp,
        channel_weights=channel_weights,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = Int4RowWords(codes, scales)
    return (words, diag) if return_diagnostics else words
