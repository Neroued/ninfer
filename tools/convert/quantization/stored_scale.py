"""G16 MSE search over every positive finite stored E4M3FN scale.

The object divisor is already rounded to FP32. Compare scaled reconstruction
errors in FP64, so the common 1/divisor**2 factor need not be evaluated.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import struct

import numpy as np
import torch

from tools.artifact.formats import NF4_CODEBOOK, valid_positive_fp32_word
from .groupwise import QuantizedMatrix


@lru_cache(maxsize=1)
def _cuda_module():
    from torch.utils.cpp_extension import load

    return load(
        name="ninfer_stored_scale",
        sources=[
            str(Path(__file__).with_name("stored_scale" + suffix))
            for suffix in (".cpp", ".cu")
        ],
        extra_cuda_cflags=[
            "-O3",
            "--fmad=false",
        ],
        extra_cflags=["-O3"],
        verbose=False,
    )


def _cpu_words(values: np.ndarray, divisor: float, nf4: bool):
    groups = values.reshape(-1, 16).astype(np.float64) * divisor
    codes = np.empty_like(groups, dtype=np.uint8)
    scales = np.empty(len(groups), dtype=np.uint8)
    # This ordering implements the E2M1 magnitude tie rule with argmin's first hit.
    order = np.arange(16) if nf4 else np.array([0, 2, 4, 6, 1, 3, 5, 7])
    table = np.array(NF4_CODEBOOK if nf4 else [0, 0.5, 1, 1.5, 2, 3, 4, 6])
    candidates = (
        torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()
    )
    for begin in range(0, len(groups), 1024):
        x = groups[begin : begin + 1024]
        target = x if nf4 else np.abs(x)
        best = np.full(len(x), np.inf)
        best_codes = np.zeros(x.shape, dtype=np.uint8)
        best_scales = np.ones(len(x), dtype=np.uint8)
        for word in range(1, 127):
            s = candidates[word]
            index = order[np.abs(target[..., None] - table[order] * s).argmin(-1)]
            error = np.square(target - table[index] * s).sum(-1)
            better = error < best
            best[better] = error[better]
            best_codes[better] = index[better]
            best_scales[better] = word
        if not nf4:
            best_codes |= np.signbit(x).astype(np.uint8) * 8
        zero = (x == 0).all(-1)
        best_codes[zero] = 7 if nf4 else 0
        best_scales[zero] = 0
        codes[begin : begin + len(x)] = best_codes
        scales[begin : begin + len(x)] = best_scales
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed, scales


def quantize_stored_scale(
    weight: torch.Tensor, format: str, divisor: bytes, *, device="cuda"
) -> QuantizedMatrix:
    if format not in ("nf4_g16_e4m3fn", "nvfp4"):
        raise ValueError("stored-scale MSE supports NF4 and NVFP4")
    if weight.ndim != 2 or weight.shape[1] % 16 or not weight.dtype.is_floating_point:
        raise ValueError(
            "stored-scale MSE requires a floating [N,K] matrix with K divisible by 16"
        )
    if len(divisor) != 4 or not valid_positive_fp32_word(
        struct.unpack("<I", divisor)[0]
    ):
        raise ValueError("object divisor must be positive finite FP32")
    d = struct.unpack("<f", divisor)[0]
    n, k = weight.shape
    target = torch.device(device)
    values = weight.detach().to(device=target).float().contiguous()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("stored-scale source contains NaN or infinity")
    if target.type == "cuda":
        codes, scales = _cuda_module().quantize(
            values, d, format == "nf4_g16_e4m3fn", None
        )
    elif target.type == "cpu":
        codes, scales = _cpu_words(values.numpy(), d, format == "nf4_g16_e4m3fn")
        codes, scales = torch.from_numpy(codes), torch.from_numpy(scales)
    else:
        raise ValueError("stored-scale MSE supports CPU or CUDA")
    return QuantizedMatrix(codes.reshape(n, k // 2), scales.reshape(n, k // 16))


def quantize_nvfp4_bank(
    weight: torch.Tensor, *, device="cuda"
) -> tuple[QuantizedMatrix, torch.Tensor]:
    """Encode [E,N,K] with an independently rounded FP32 divisor per expert."""
    if (
        weight.ndim != 3
        or min(weight.shape) <= 0
        or weight.shape[-1] % 16
        or not weight.dtype.is_floating_point
    ):
        raise ValueError(
            "NVFP4 requires a floating [E,N,K] bank with K divisible by 16"
        )
    e, n, k = weight.shape
    target = torch.device(device)
    values = weight.detach().to(device=target).float().contiguous()
    maxima = values.abs().amax(dim=(1, 2))
    divisors = torch.where(maxima == 0, 1.0, 2688.0 / maxima.double()).float()
    if not bool(
        (torch.isfinite(maxima) & torch.isfinite(divisors) & (divisors > 0)).all()
    ):
        raise ValueError("nonfinite NVFP4 source or invalid FP32 matrix divisor")
    if target.type == "cuda":
        codes, scales = _cuda_module().quantize(values, 0.0, False, divisors)
    elif target.type == "cpu":
        matrices = [
            _cpu_words(matrix.numpy(), divisor, False)
            for matrix, divisor in zip(values, divisors.tolist())
        ]
        codes, scales = (torch.from_numpy(np.stack(plane)) for plane in zip(*matrices))
    else:
        raise ValueError("stored-scale MSE supports CPU or CUDA")
    return (
        QuantizedMatrix(codes.reshape(e, n, k // 2), scales.reshape(e, n, k // 16)),
        divisors,
    )


def mxfp4_to_nvfp4_aligned(
    codes_u8: torch.Tensor, scales_u8: torch.Tensor,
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
        raise ValueError("MXFP4 scale span exceeds 17 octaves for lossless NVFP4")
    if 8 - maximum > 127:
        raise ValueError("aligned NVFP4 divisor exceeds finite FP32 range")
    divisor = struct.pack("<f", 2.0 ** (8 - maximum))
    exponent = scales_u8.short() - (127 + maximum) + 8
    # 2**-9, 2**-8 and 2**-7 are E4M3FN subnormal words 1, 2 and 4.
    words = torch.where(
        exponent < -6, 1 << (exponent + 9).clamp(0, 2), (exponent + 7) << 3
    )
    words = torch.where(active, words, 0).byte().repeat_interleave(2, dim=-1)
    return QuantizedMatrix(codes_u8, words), divisor
