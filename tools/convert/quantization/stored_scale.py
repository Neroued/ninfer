"""G16 MSE search over every positive finite stored E4M3FN scale.

The object scalar is already rounded to FP32. Compare scaled reconstruction
errors in FP64, so the common 1/divisor**2 factor need not be evaluated.
"""

from __future__ import annotations

import struct

import torch

from tools.artifact.formats import valid_positive_fp32_word

from .backend import NF4, QuantDiagnostics, quantize
from .grouped import QuantizedMatrix


class ScaleSpanError(ValueError):
    """The matrix is valid but its active scales need a wider exponent range."""


def _values(weight, device):
    dtype = torch.bfloat16 if weight.dtype == torch.bfloat16 else torch.float32
    return weight.detach().to(device=device, dtype=dtype).contiguous()


def quantize_stored_scale(
    weight: torch.Tensor,
    format: str,
    divisor: bytes,
    *,
    device="cuda",
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> QuantizedMatrix | tuple[QuantizedMatrix, QuantDiagnostics]:
    """Use the stored FP32 scalar word (a multiplier for nvfp4_mul) as the search grid."""
    if format not in ("nf4_g16_e4m3fn", "nvfp4", "nvfp4_mul"):
        raise ValueError("stored-scale MSE supports NF4 and NVFP4")
    if weight.ndim != 2 or weight.shape[1] % 16 or not weight.dtype.is_floating_point:
        raise ValueError(
            "stored-scale MSE requires a floating [N,K] matrix with K divisible by 16"
        )
    if len(divisor) != 4 or not valid_positive_fp32_word(struct.unpack("<I", divisor)[0]):
        raise ValueError("object scalar must be positive finite FP32")
    d = struct.unpack("<f", divisor)[0]
    if format == "nvfp4_mul":
        # The ABI takes an FP64 divisor. Invert the actual stored multiplier
        # without an extra FP32 rounding that would change the search grid.
        d = 1.0 / d

    codes, scales, diag = quantize(
        "stored_scale",
        _values(weight, device),
        flags=NF4 if format == "nf4_g16_e4m3fn" else 0,
        divisor=d,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = QuantizedMatrix(codes, scales)
    return (words, diag) if return_diagnostics else words


def quantize_nvfp4_bank(
    weight: torch.Tensor,
    *,
    device="cuda",
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> (
    tuple[QuantizedMatrix, torch.Tensor]
    | tuple[QuantizedMatrix, torch.Tensor, QuantDiagnostics]
):
    """Encode [E,N,K] with an independently rounded FP32 divisor per expert."""
    if (
        weight.ndim != 3
        or min(weight.shape) <= 0
        or weight.shape[-1] % 16
        or not weight.dtype.is_floating_point
    ):
        raise ValueError("NVFP4 requires a floating [E,N,K] bank with K divisible by 16")
    values = _values(weight, device)
    maxima = values.abs().amax(dim=(1, 2))
    divisors = torch.where(maxima == 0, 1.0, 2688.0 / maxima.double()).float()
    if not bool((torch.isfinite(maxima) & torch.isfinite(divisors) & (divisors > 0)).all()):
        raise ValueError("nonfinite NVFP4 source or invalid FP32 matrix divisor")
    codes, scales, diag = quantize(
        "stored_scale",
        values,
        matrix_divisors=divisors,
        return_diagnostics=return_diagnostics,
        top01_threshold=top01_threshold,
        compute_percentiles=compute_percentiles,
    )
    words = QuantizedMatrix(codes, scales)
    return (words, divisors, diag) if return_diagnostics else (words, divisors)


def mxfp4_to_nvfp4_aligned(
    codes_u8: torch.Tensor,
    scales_u8: torch.Tensor,
) -> tuple[QuantizedMatrix, bytes]:
    """Rebase UE8M0 G32 to E4M3FN G16 in constant work per scale, preserving codes."""
    if (
        codes_u8.ndim != 2
        or codes_u8.dtype != torch.uint8
        or scales_u8.dtype != torch.uint8
        or scales_u8.device != codes_u8.device
        or min(codes_u8.shape) <= 0
        or codes_u8.shape[1] % 16
        or scales_u8.shape != (len(codes_u8), codes_u8.shape[1] // 16)
    ):
        raise ValueError("MXFP4 requires uint8 codes [N,K/2] and UE8M0 scales [N,K/32]")
    if bool((scales_u8 == 255).any()):
        raise ValueError("invalid UE8M0 scale 255")
    # UE8M0 word zero is 2**-127. Only the E2M1 magnitudes identify zero groups.
    active = (codes_u8.reshape(*scales_u8.shape, 16) & 0x77).any(-1).bool()
    if not bool(active.any()):
        scales = torch.zeros_like(scales_u8).repeat_interleave(2, dim=-1)
        return QuantizedMatrix(codes_u8, scales), struct.pack("<f", 1.0)
    lo, hi = torch.aminmax(scales_u8[active])
    maximum = int(hi) - 127
    if maximum - (int(lo) - 127) > 17:
        raise ScaleSpanError("MXFP4 scale span exceeds 17 octaves for lossless NVFP4")
    if 8 - maximum > 127:
        raise ValueError("aligned NVFP4 divisor exceeds finite FP32 range")
    divisor = struct.pack("<f", 2.0 ** (8 - maximum))
    exponent = scales_u8.short() - (127 + maximum) + 8
    # 2**-9, 2**-8 and 2**-7 are E4M3FN subnormal words 1, 2 and 4.
    words = torch.where(exponent < -6, 1 << (exponent + 9).clamp(0, 2), (exponent + 7) << 3)
    words = torch.where(active, words, 0).byte().repeat_interleave(2, dim=-1)
    return QuantizedMatrix(codes_u8, words), divisor
