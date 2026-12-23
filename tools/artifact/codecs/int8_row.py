"""Signed INT8 rows and shared byte-plane handling for row-scaled integers."""

from __future__ import annotations

from typing import Sequence

import torch

from ..formats import INT8_ROW_FP32, IntRowFormat
from ..layouts import row_scale_geometry
from ._tensor_bytes import Payload, _payload_length, _payload_tensor
from .direct import decode_direct, encode_direct


def _code_dtype(spec: IntRowFormat) -> torch.dtype:
    return torch.int8 if spec.bits == 8 else torch.uint8


def _validate_int_row_words(
    codes: torch.Tensor, scales: torch.Tensor, spec: IntRowFormat
) -> None:
    dtype = _code_dtype(spec)
    if codes.dtype != dtype or codes.ndim not in (2, 3):
        raise TypeError(f"{spec.name} requires rank-2 or rank-3 {dtype} codes")
    if scales.dtype != torch.float32 or scales.shape != codes.shape[:-1]:
        raise TypeError(f"{spec.name} requires one FP32 scale per row")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError(f"{spec.name} scales must be finite FP32 values")
    zero = scales == 0
    if bool(zero.any()) and bool((zero & codes.any(dim=-1)).any()):
        raise ValueError("a zero integer row scale requires all-zero codes")


def int_row_planes(
    codes: torch.Tensor,
    scales: torch.Tensor,
    spec: IntRowFormat,
    code_shape: tuple[int, ...],
) -> tuple[memoryview, bytes]:
    """Prepare exact byte planes for a complete tensor or a streaming row block."""

    if tuple(codes.shape) != code_shape:
        raise TypeError(f"{spec.name} codes must have shape {code_shape}")
    codes = codes.detach().contiguous().cpu()
    scales = scales.detach().contiguous().cpu()
    _validate_int_row_words(codes, scales, spec)
    return memoryview(codes.numpy()).cast("B"), encode_direct(scales, spec.scale_format)


def _encode_int_row(
    code_words: torch.Tensor,
    scale_words: torch.Tensor,
    shape: Sequence[int],
    spec: IntRowFormat,
) -> bytes:
    g = row_scale_geometry(spec, shape)
    codes, scales = int_row_planes(
        code_words, scale_words, spec, (*shape[:-1], g.code_bytes_per_row)
    )
    return b"".join((codes, bytes(g.scale_plane_offset - g.code_plane_bytes), scales))


def _decode_int_row_words(
    payload: Payload, shape: Sequence[int], spec: IntRowFormat
) -> tuple[torch.Tensor, torch.Tensor]:
    g = row_scale_geometry(spec, shape)
    if _payload_length(payload) != g.payload_bytes:
        raise ValueError(f"{spec.name} payload size differs from its geometry")
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: g.code_plane_bytes].clone().view(_code_dtype(spec))
    codes = codes.reshape(*shape[:-1], g.code_bytes_per_row)
    scales = decode_direct(raw[g.scale_plane_offset :].clone(), spec.scale_format, shape[:-1])
    _validate_int_row_words(codes, scales, spec)
    return codes, scales


def validate_int8_row_words(codes: torch.Tensor, scales: torch.Tensor) -> None:
    _validate_int_row_words(codes, scales, INT8_ROW_FP32)


def encode_int8_row(
    code_words: torch.Tensor, scale_words: torch.Tensor, shape: Sequence[int]
) -> bytes:
    """Encode signed INT8 codes and signed FP32 row multipliers."""

    return _encode_int_row(code_words, scale_words, shape, INT8_ROW_FP32)


def decode_int8_row_words(
    payload: Payload, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode exact signed INT8 codes and FP32 row multipliers."""

    return _decode_int_row_words(payload, shape, INT8_ROW_FP32)


def dequantize_int8_row(
    payload: Payload, shape: Sequence[int], dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    codes, scales = decode_int8_row_words(payload, shape)
    return (codes.float() * scales.unsqueeze(-1)).to(dtype)
