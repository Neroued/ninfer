"""Q8_G32_FP16 words in complete 4 KiB pages of compact AoS encoded rows."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ..layouts import row_paged_geometry


def q8_paged_rows(codes: torch.Tensor, scales: torch.Tensor, k: int) -> np.ndarray:
    """Validate and pack [N, K] (or [N, K//32, 32]) int8 codes + [N, K//32] fp16 scales."""
    if codes.dtype != torch.int8:
        raise TypeError(f"Q8 paged codes must be int8, got {codes.dtype}")
    if scales.dtype != torch.float16:
        raise TypeError(f"Q8 paged scales must be float16, got {scales.dtype}")
    if codes.dim() == 3:
        if codes.shape[1] * codes.shape[2] != k or codes.shape[2] != 32:
            raise ValueError(
                f"Q8 paged codes shape {tuple(codes.shape)} differs from K={k}"
            )
        rows = codes.shape[0]
        code_mat = codes.detach().contiguous().cpu().reshape(rows, k)
    elif codes.dim() == 2:
        if codes.shape[1] != k:
            raise ValueError(
                f"Q8 paged codes shape {tuple(codes.shape)} differs from K={k}"
            )
        rows = codes.shape[0]
        code_mat = codes.detach().contiguous().cpu()
    else:
        raise ValueError(
            f"Q8 paged codes must have rank 2 or 3, got shape {tuple(codes.shape)}"
        )
    groups = k // 32
    if tuple(scales.shape) != (rows, groups):
        raise ValueError(
            f"Q8 paged scales must have shape {(rows, groups)}, got {tuple(scales.shape)}"
        )
    scale_mat = scales.detach().contiguous().cpu()
    if not bool(torch.isfinite(scale_mat).all()):
        raise ValueError("Q8 paged scales must be finite float16 words")
    code_bytes = code_mat.numpy().view(np.uint8)
    scale_bytes = np.ascontiguousarray(scale_mat.numpy(), dtype="<f2").view(np.uint8)
    return np.concatenate((code_bytes, scale_bytes), axis=1)


def encode_q8_paged(
    codes: torch.Tensor,
    scales: torch.Tensor,
    shape: Sequence[int],
) -> bytes:
    g = row_paged_geometry("q8_g32_fp16", shape)
    if codes.shape[0] != g.n:
        raise ValueError("Q8 paged codes differ from logical rows")
    rows = q8_paged_rows(codes, scales, g.k)
    pages = np.zeros((g.page_count, 4096), dtype=np.uint8)
    full, tail = divmod(g.n, g.rows_per_page)
    used = g.rows_per_page * g.row_bytes
    pages[:full, :used] = rows[: full * g.rows_per_page].reshape(full, used)
    if tail:
        pages[full, : tail * g.row_bytes] = rows[full * g.rows_per_page :].reshape(-1)
    return pages.tobytes()


def decode_q8_paged_words(
    payload: bytes | bytearray | memoryview, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    g = row_paged_geometry("q8_g32_fp16", shape)
    raw = memoryview(payload).cast("B")
    if len(raw) != g.payload_bytes:
        raise ValueError("Q8 paged payload size differs from geometry")
    pages = np.frombuffer(raw, dtype=np.uint8).reshape(g.page_count, 4096)
    used = g.rows_per_page * g.row_bytes
    if np.any(pages[:, used:]):
        raise ValueError("nonzero Q8 paged page padding")
    rows = pages[:, :used].reshape(-1, g.row_bytes)
    if np.any(rows[g.n :]):
        raise ValueError("nonzero Q8 paged final-page padding")
    rows = rows[: g.n]
    groups = g.k // 32
    codes = torch.from_numpy(
        rows[:, : g.k].copy().view(np.int8).reshape(g.n, groups, 32)
    )
    scales = torch.from_numpy(
        np.ascontiguousarray(rows[:, g.k :].copy().view("<f2")).reshape(g.n, groups)
    )
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("Q8 paged scales must be finite float16 words")
    return codes, scales


def dequantize_q8_paged(
    payload: bytes | bytearray | memoryview,
    shape: Sequence[int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    codes, scales = decode_q8_paged_words(payload, shape)
    values = (codes.float() * scales.float().unsqueeze(-1)).reshape(
        codes.shape[0], -1
    )
    return values.to(dtype)
