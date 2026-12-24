"""G32 E4M3FN codes with UE8M0 power-of-two scales."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .backend import QuantDiagnostics, _diagnostics, _eta, _threshold, quantize


@dataclass(frozen=True, slots=True)
class Mxfp8Words:
    codes: torch.Tensor
    scales: torch.Tensor


def quantize_mxfp8(
    weight: torch.Tensor | Mxfp8Words,
    *,
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> Mxfp8Words | tuple[Mxfp8Words, QuantDiagnostics]:
    """Pass through encoded words or encode each group at its smallest covering power."""
    if isinstance(weight, Mxfp8Words):
        codes, scales = weight.codes, weight.scales
        if (
            codes.dtype != torch.uint8
            or scales.dtype != torch.uint8
            or scales.device != codes.device
            or codes.ndim != 2
            or min(codes.shape) <= 0
            or codes.shape[1] % 32
            or scales.shape != (len(codes), codes.shape[1] // 32)
        ):
            raise ValueError("MXFP8 requires uint8 codes [N,K] and UE8M0 scales [N,K/32]")
        if bool(((codes & 127) == 127).any()) or bool((scales == 255).any()):
            raise ValueError("MXFP8 source contains nonfinite words")
        if not return_diagnostics:
            return weight
        values = codes.view(torch.float8_e4m3fn).double().reshape(-1, 32)
        values *= (scales.double().reshape(-1, 1) - 127).exp2()
        threshold = _threshold(values, top01_threshold)
        signal = values.square().sum().item()
        top = values[values.abs() >= threshold].square().sum().item()
        eta = _eta(values)
        return weight, _diagnostics(
            (signal, 0.0, signal, signal, 0.0, top, 0.0),
            threshold,
            eta,
            torch.zeros_like(eta),
            compute_percentiles,
        )
    codes, scales, diag = quantize(
        "mxfp8",
        weight,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = Mxfp8Words(codes, scales)
    return (words, diag) if return_diagnostics else words
