"""Grouped 1D discrete FP16 MSE quantization used by NInfer artifact converters.

Each group independently selects the finite signed binary16 scale and signed
two's-complement codes that minimize FP64 squared reconstruction error across
all 63,486 nonzero finite binary16 magnitudes/signs.  Tie-breaking prefers
positive scale over negative scale, then smaller FP16 magnitude word; midpoint
ties round to even integer codes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tools.artifact.formats import QuantFormat, get_format
from tools.artifact.layouts import align_up, row_split_geometry

from .backend import QuantDiagnostics, quantize


@dataclass(frozen=True, slots=True)
class QuantizedMatrix:
    """Physical code groups and signed binary16 scales for one logical matrix."""

    codes: torch.Tensor
    scales: torch.Tensor


def pick_device(preferred: str | torch.device = "cuda") -> torch.device:
    device = torch.device(preferred)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def quantize_matrix(
    weight: torch.Tensor,
    format: str | QuantFormat,
    *,
    device: str | torch.device | None = None,
    k_alignment: int | None = None,
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> QuantizedMatrix | tuple[QuantizedMatrix, QuantDiagnostics]:
    """Quantize logical ``[N,K]`` values to exact minimum-MSE codes and FP16 scales.

    Padding lanes beyond logical ``K`` are zero and always map to code 0 with zero
    error contribution, leaving partially populated tail groups unaffected.
    """

    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, QuantFormat):
        raise ValueError("grouped quantization requires a quantized numeric format")
    if weight.dim() != 2:
        raise ValueError(f"grouped quantization requires rank 2, got {tuple(weight.shape)}")
    if not weight.dtype.is_floating_point:
        raise TypeError(f"weight must be floating point, got {weight.dtype}")

    if k_alignment is None:
        k_pad = row_split_geometry(spec, weight.shape).k_pad
    else:
        if k_alignment <= 0 or k_alignment % spec.group_size:
            raise ValueError(
                f"k_alignment ({k_alignment}) must be a positive multiple of {spec.group_size}"
            )
        k_pad = align_up(weight.shape[1], k_alignment)
    target = pick_device() if device is None else pick_device(device)
    dtype = torch.bfloat16 if weight.dtype == torch.bfloat16 else torch.float32
    codes, scales, diag = quantize(
        "grouped_fp16",
        weight.detach().to(device=target, dtype=dtype),
        bits=spec.bits,
        k_pad=k_pad,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = QuantizedMatrix(codes.view(*scales.shape, spec.group_size), scales)
    return (words, diag) if return_diagnostics else words
