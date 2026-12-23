"""Exact packed E2M1 codes and FP32 K256 scales in row_group_scale_v1 layout."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ..layouts import row_group_scale_geometry
from ._tensor_bytes import (
    Payload,
    _exact_uint8_matrix,
    _payload_length,
    _payload_tensor,
)
from .direct import decode_direct, encode_direct

_E2M1_TABLE = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def _exact_fp32_scales(
    tensor: torch.Tensor, expected_shape: tuple[int, ...], label: str
) -> torch.Tensor:
    if tensor.dtype != torch.float32 or tuple(tensor.shape) != expected_shape:
        raise TypeError(f"{label} must be FP32 with shape {expected_shape}")
    return tensor.detach().contiguous().cpu()


def validate_fp4_g256_words(codes: torch.Tensor, scales: torch.Tensor) -> None:
    s_np = scales.detach().cpu().numpy()
    if not np.isfinite(s_np).all() or (s_np < 0).any():
        raise ValueError("FP4 G256 scales must be nonnegative finite FP32 values")
    zero_scale = s_np == 0
    if zero_scale.any():
        g_codes = codes.detach().cpu().numpy().reshape(*s_np.shape, 128)
        lo_nz = (g_codes & 0x07) != 0
        hi_nz = ((g_codes >> 4) & 0x07) != 0
        if (zero_scale[..., None] & (lo_nz | hi_nz)).any():
            raise ValueError("a zero FP4 G256 scale requires only signed-zero codes")


def encode_fp4_g256(
    code_words: torch.Tensor, scale_words: torch.Tensor, shape: Sequence[int]
) -> bytes:
    """Encode packed E2M1 codes (lo=even, hi=odd) and FP32 K256 scales."""

    g = row_group_scale_geometry("fp4_e2m1_g256_fp32", shape)
    code_shape = (*shape[:-1], g.k // 2)
    scale_shape = (*shape[:-1], g.groups_per_row)
    codes = _exact_uint8_matrix(code_words, code_shape, "FP4 G256 codes")
    scales = _exact_fp32_scales(scale_words, scale_shape, "FP4 G256 scales")
    validate_fp4_g256_words(codes, scales)
    payload = bytearray(g.payload_bytes)
    payload[: g.code_plane_bytes] = codes.numpy().tobytes()
    payload[g.scale_plane_offset : g.scale_plane_offset + g.scale_plane_bytes] = (
        encode_direct(scales, "fp32")
    )
    return bytes(payload)


def decode_fp4_g256_words(
    payload: Payload, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode packed E2M1 codes and FP32 K256 scales."""

    g = row_group_scale_geometry("fp4_e2m1_g256_fp32", shape)
    if _payload_length(payload) != g.payload_bytes:
        raise ValueError("FP4 G256 payload size differs from its geometry")
    raw = _payload_tensor(payload, torch.device("cpu"))
    code_shape = (*shape[:-1], g.k // 2)
    scale_shape = (*shape[:-1], g.groups_per_row)
    codes = raw[: g.code_plane_bytes].clone().reshape(code_shape)
    scales = decode_direct(
        raw[g.scale_plane_offset : g.scale_plane_offset + g.scale_plane_bytes],
        "fp32",
        scale_shape,
    )
    validate_fp4_g256_words(codes, scales)
    return codes, scales


def dequantize_fp4_g256(
    payload: Payload, shape: Sequence[int], dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Reconstruct a dequantized FP4 E2M1 G256 tensor from its stored bytes."""

    codes, scales = decode_fp4_g256_words(payload, shape)
    lo = (codes & 0x0F).to(torch.long)
    hi = ((codes >> 4) & 0x0F).to(torch.long)
    nibbles = torch.stack((lo, hi), dim=-1).reshape(*scales.shape, 256)
    values = _E2M1_TABLE[nibbles] * scales.unsqueeze(-1)
    return values.reshape(tuple(shape)).to(dtype)
