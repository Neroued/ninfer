"""Packed two's-complement INT4 codes and signed FP32 row multipliers."""

from __future__ import annotations

from typing import Sequence

import torch

from ..formats import INT4_ROW_FP32
from ._tensor_bytes import Payload
from .int8_row import _decode_int_row_words, _encode_int_row, _validate_int_row_words


def validate_int4_row_words(codes: torch.Tensor, scales: torch.Tensor) -> None:
    _validate_int_row_words(codes, scales, INT4_ROW_FP32)


def encode_int4_row(
    code_words: torch.Tensor, scale_words: torch.Tensor, shape: Sequence[int]
) -> bytes:
    """Encode packed INT4 bytes (low nibble first) and FP32 row multipliers."""

    return _encode_int_row(code_words, scale_words, shape, INT4_ROW_FP32)


def decode_int4_row_words(
    payload: Payload, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode exact packed INT4 bytes and FP32 row multipliers."""

    return _decode_int_row_words(payload, shape, INT4_ROW_FP32)


def dequantize_int4_row(
    payload: Payload, shape: Sequence[int], dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    codes, scales = decode_int4_row_words(payload, shape)
    nibbles = torch.stack((codes & 0x0F, codes >> 4), dim=-1).reshape(tuple(shape))
    signed = ((nibbles.to(torch.int8) + 8) & 0x0F) - 8
    return (signed.float() * scales.unsqueeze(-1)).to(dtype)
