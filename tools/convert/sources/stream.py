"""Unified source-format detection, precision-monotone gating, and device decoding.

Decouples M source encodings from N target quantization formats into O(M + N):
  - Rejects non-decodable EXL3 sources on every non-passthrough method.
  - Rejects low-bit -> higher-bit up-quantization (target_bits > source_bits) on all
    quantize_* methods; only explicit cast_direct may dequantize to BF16/FP32.
  - Streams compact encoded payloads on I/O prefetch threads and decodes directly on
    the target compute device (CPU or CUDA), preserving structured source scales.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import prod
import struct
from typing import Literal

import torch

from .logical import BLOCK_FP8_FORMATS, EncodedRows, LogicalSource, concat_encoded_rows

SourceKind = Literal[
    "values",
    "block_fp8",
    "fp8_row",
    "mxfp8",
    "mxfp4",
    "nvfp4",
    "nvfp4_mul",
]

_EXL3_FORMATS = frozenset({"exl3_mul1_b2", "exl3_mul1_b3", "exl3_mul1_b4"})

_FORMAT_BITS: dict[str, int] = {
    "fp32": 32,
    "bf16": 16,
    "fp16": 16,
    "int32": 32,
    "fp8_e4m3fn_row_bf16": 8,
    "fp8_e4m3fn_block128x128_bf16": 8,
    "fp8_e4m3fn_block128x128_fp32": 8,
    "mxfp8": 8,
    "int8_row_fp32": 8,
    "q8_g32_fp16": 8,
    "q6_g64_fp16": 6,
    "q5_g64_fp16": 5,
    "mxfp4": 4,
    "nvfp4": 4,
    "nvfp4_mul": 4,
    "fp4_e2m1_g256_fp32": 4,
    "int4_row_fp32": 4,
    "nf4_g16_e4m3fn": 4,
    "q4_g64_fp16": 4,
}

_E2M1_TABLE = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_EXPECTED_BY_KIND: dict[SourceKind, tuple[str, ...]] = {
    "block_fp8": BLOCK_FP8_FORMATS,
    "fp8_row": ("fp8_e4m3fn_row_bf16",),
    "mxfp8": ("mxfp8",),
    "mxfp4": ("mxfp4",),
    "nvfp4": ("nvfp4",),
    "nvfp4_mul": ("nvfp4_mul",),
}


@dataclass(frozen=True, slots=True)
class DecodedChunk:
    """Standardized chunk yielded by SourceStream on the target compute device."""

    values: torch.Tensor
    source_kind: SourceKind
    source_scales: torch.Tensor | None = None
    raw_encoded: EncodedRows | None = None


def format_bits(fmt: str | None) -> int:
    """Effective bit width for precision-monotone validation (None -> 16-bit float)."""
    if fmt is None:
        return 16
    if fmt in _FORMAT_BITS:
        return _FORMAT_BITS[fmt]
    raise ValueError(f"unknown quantization format {fmt!r}")


def validate_source_to_target(
    sources: Sequence[LogicalSource],
    target_format: str,
    *,
    allow_upcast: bool = False,
) -> None:
    """Enforce EXL3 non-decodability and target_bits <= source_bits monotonicity."""
    target_bits = None if allow_upcast else format_bits(target_format)
    for source in sources:
        children = source.matrix_sources if source.matrix_sources else (source,)
        for child in children:
            encoding = child.encoding()
            if encoding in _EXL3_FORMATS:
                if encoding != target_format:
                    raise ValueError(
                        f"{child.label}: EXL3 source ({encoding}) only supports lossless import_encoded, "
                        f"cannot convert to {target_format}"
                    )
                continue
            if allow_upcast or encoding is None:
                continue
            src_bits = format_bits(encoding)
            if target_bits is not None and target_bits > src_bits:
                raise ValueError(
                    f"{child.label}: refusing to up-quantize {encoding} ({src_bits}-bit) "
                    f"to {target_format} ({target_bits}-bit)"
                )


def _expand_leaf_matrices(source: LogicalSource) -> tuple[LogicalSource, ...]:
    return source.matrix_sources if source.matrix_sources else (source,)


def detect_source_kind(request, n: int, k: int) -> SourceKind:
    """Identify uniform encoded source family across request.inputs, else 'values'."""
    if not request.inputs:
        return "values"
    encodings: list[str | None] = []
    for item in request.inputs:
        source = item.source
        if (
            not source.has_encoded()
            or len(source.shape) not in (2, 3)
            or source.shape[-1] != k
        ):
            return "values"
        enc = source.encoding()
        if enc is None or enc in _EXL3_FORMATS:
            return "values"
        encodings.append(enc)

    if all(enc in BLOCK_FP8_FORMATS for enc in encodings):
        if (
            k % 128 == 0
            and n % 128 == 0
            and all(item.source.shape[-2] % 128 == 0 for item in request.inputs)
        ):
            return "block_fp8"
        return "values"

    first = encodings[0]
    if any(enc != first for enc in encodings):
        return "values"
    if first == "fp8_e4m3fn_row_bf16":
        return "fp8_row"
    if first == "mxfp8" and k % 32 == 0:
        return "mxfp8"
    if first == "mxfp4" and k % 32 == 0:
        return "mxfp4"
    if first in ("nvfp4", "nvfp4_mul") and k % 16 == 0:
        for item in request.inputs:
            for leaf in _expand_leaf_matrices(item.source):
                if leaf.weight_scale is None:
                    return "values"
        return first
    return "values"


def read_request_encoded_rows(
    request,
    begin: int,
    end: int,
    expected_formats: Sequence[str],
    *,
    allow_mixed_weight_scale: bool = False,
) -> EncodedRows:
    """Read encoded rows [begin, end) across request.inputs using LogicalSource.encoded_rows."""
    k = request.target.shape[-1]
    if not 0 <= begin < end <= request.source_offsets[-1] // k:
        raise ValueError("encoded source row range is invalid")
    pieces: list[EncodedRows] = []
    index = bisect_right(request.source_offsets, begin * k) - 1
    while begin < end:
        item = request.inputs[index]
        source = item.source
        if len(source.shape) < 2 or source.shape[-1] != k:
            raise ValueError(f"{item.parameter}: encoded rows require matching K={k}")
        cursor = request.source_offsets[index] // k
        total_rows = prod(source.shape[:-1])
        high = min(end, cursor + total_rows)
        pieces.append(
            source.encoded_rows(
                begin - cursor,
                high - cursor,
                expected_formats,
                allow_mixed_weight_scale=allow_mixed_weight_scale,
            )
        )
        begin = high
        index += 1
    return concat_encoded_rows(
        pieces,
        expected_formats=expected_formats,
        allow_mixed_weight_scale=allow_mixed_weight_scale,
    )


def decode_encoded_rows(
    words: EncodedRows,
    source_kind: SourceKind,
    device: str,
    k: int,
    *,
    e2m1_levels: torch.Tensor | None = None,
) -> DecodedChunk:
    if source_kind == "block_fp8":
        scales = words.scales.to(device=device, dtype=torch.float32)
        values = words.codes.to(device=device).view(torch.float8_e4m3fn).float()
        values.view(-1, 128, k // 128, 128).mul_(scales[:, None, :, None])
        return DecodedChunk(values, source_kind, source_scales=scales, raw_encoded=words)

    if source_kind == "fp8_row":
        scales = words.scales.to(device=device, dtype=torch.float32)
        values = words.codes.to(device=device).view(torch.float8_e4m3fn).float()
        values.mul_(scales[:, None])
        return DecodedChunk(values, source_kind, source_scales=scales, raw_encoded=words)

    if source_kind == "mxfp8":
        if bool((words.scales == 255).any()) or bool(((words.codes & 127) == 127).any()):
            raise ValueError("MXFP8 source contains nonfinite code or scale words")
        scales = torch.exp2(words.scales.to(device=device, dtype=torch.float32) - 127.0)
        values = words.codes.to(device=device).view(torch.float8_e4m3fn).float()
        values.view(-1, k // 32, 32).mul_(scales.unsqueeze(-1))
        return DecodedChunk(values, source_kind, source_scales=scales, raw_encoded=words)

    if source_kind == "mxfp4":
        if bool((words.scales == 255).any()):
            raise ValueError("MXFP4 source contains invalid UE8M0 scale 255")
        levels = (
            e2m1_levels
            if e2m1_levels is not None
            else torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)
        )
        packed = words.codes.to(device=device)
        nibbles = torch.stack((packed & 15, packed >> 4), dim=-1)
        scale_words = words.scales.to(device=device)
        scales = torch.exp2(scale_words.float() - 127.0)
        values = levels[nibbles.long()].reshape(-1, k // 32, 32)
        values = (values * scales.unsqueeze(-1)).reshape(-1, k)
        # Retain device words for lossless scale rebasing without a second upload.
        raw = EncodedRows(words.format, packed, scale_words)
        return DecodedChunk(values, source_kind, source_scales=scales, raw_encoded=raw)

    if source_kind in ("nvfp4", "nvfp4_mul"):
        if words.weight_scale is None:
            raise ValueError(f"{source_kind} chunk is missing its matrix weight scale")
        if bool((words.scales > 126).any()):
            raise ValueError(f"{source_kind} source contains invalid E4M3FN scale")
        levels = (
            e2m1_levels
            if e2m1_levels is not None
            else torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)
        )
        packed = words.codes.to(device=device)
        nibbles = torch.stack((packed & 15, packed >> 4), dim=-1)
        g16_scales = (
            words.scales.to(device=device).view(torch.float8_e4m3fn).float()
        )
        scalar = struct.unpack("<f", words.weight_scale)[0]
        factor = scalar if source_kind == "nvfp4_mul" else (1.0 / scalar)
        values = levels[nibbles.long()].reshape(-1, k // 16, 16)
        values = (values * (g16_scales * factor).unsqueeze(-1)).reshape(-1, k)
        return DecodedChunk(values, source_kind, raw_encoded=words)

    raise ValueError(f"cannot decode source_kind={source_kind!r} as encoded rows")


def _nvfp4_matrix_row_spans(request, begin: int, end: int) -> list[tuple[int, int]]:
    """Split [begin, end) at matrix boundaries so each NVFP4 piece has one scalar."""
    k = request.target.shape[-1]
    spans: list[tuple[int, int]] = []
    pos = begin
    index = bisect_right(request.source_offsets, pos * k) - 1
    while pos < end:
        item = request.inputs[index]
        source = item.source
        cursor = request.source_offsets[index] // k
        total_rows = prod(source.shape[:-1])
        item_end = min(end, cursor + total_rows)
        if source.matrix_sources:
            mat_rows = source.shape[-2]
            while pos < item_end:
                local = pos - cursor
                stop = min(item_end, cursor + ((local // mat_rows) + 1) * mat_rows)
                spans.append((pos, stop))
                pos = stop
        else:
            spans.append((pos, item_end))
            pos = item_end
        index += 1
    return spans


def read_and_decode_rows(
    request,
    source_kind: SourceKind,
    begin: int,
    end: int,
    device: str,
    k: int,
    *,
    e2m1_levels: torch.Tensor | None = None,
    prefer_bf16: bool = False,
) -> DecodedChunk:
    """Read rows [begin, end) and materialize a DecodedChunk on device."""
    if source_kind == "values":
        raw = request.values(begin * k, end * k).reshape(end - begin, k)
        if prefer_bf16 and raw.dtype == torch.bfloat16:
            values = raw.to(device=device).contiguous()
        else:
            values = raw.to(device=device, dtype=torch.float32).contiguous()
        return DecodedChunk(values, "values")

    expected = _EXPECTED_BY_KIND[source_kind]
    if source_kind in ("nvfp4", "nvfp4_mul"):
        spans = _nvfp4_matrix_row_spans(request, begin, end)
        if len(spans) == 1:
            words = read_request_encoded_rows(request, begin, end, expected)
            return decode_encoded_rows(
                words, source_kind, device, k, e2m1_levels=e2m1_levels
            )
        decoded_parts = [
            decode_encoded_rows(
                read_request_encoded_rows(request, a, b, expected),
                source_kind,
                device,
                k,
                e2m1_levels=e2m1_levels,
            ).values
            for a, b in spans
        ]
        return DecodedChunk(torch.cat(decoded_parts, dim=0), source_kind)

    words = read_request_encoded_rows(request, begin, end, expected)
    return decode_encoded_rows(
        words, source_kind, device, k, e2m1_levels=e2m1_levels
    )


def estimate_source_top01_threshold(
    request,
    matrices: int,
    n: int,
    k: int,
    chunk: int,
    source_kind: SourceKind,
    estimate_fn,
) -> float | None:
    """Compute one chunk-invariant tensor-wide top-0.1% magnitude threshold."""
    total_rows = matrices * n
    single_chunk = matrices == 1 and n <= chunk

    if source_kind == "block_fp8":
        total_blocks = total_rows // 128
        sample_blocks = min(total_blocks, 4)
        if sample_blocks == total_blocks and single_chunk:
            return None
        if sample_blocks == total_blocks:
            sample = read_and_decode_rows(
                request, "block_fp8", 0, total_rows, "cpu", k
            ).values
        else:
            parts = []
            for i in range(sample_blocks):
                blk = i * total_blocks // sample_blocks
                parts.append(
                    read_and_decode_rows(
                        request, "block_fp8", blk * 128, (blk + 1) * 128, "cpu", k
                    ).values
                )
            sample = torch.cat(parts, dim=0)
        return estimate_fn(sample)

    sample_rows = min(total_rows, max(16, (16384 + k - 1) // k))
    if sample_rows == total_rows and single_chunk:
        return None
    if sample_rows == total_rows:
        sample = read_and_decode_rows(
            request, source_kind, 0, total_rows, "cpu", k
        ).values
    else:
        levels = (
            torch.tensor(_E2M1_TABLE, dtype=torch.float32)
            if source_kind in ("mxfp4", "nvfp4", "nvfp4_mul")
            else None
        )
        parts = []
        for i in range(sample_rows):
            row = i * total_rows // sample_rows
            parts.append(
                read_and_decode_rows(
                    request, source_kind, row, row + 1, "cpu", k, e2m1_levels=levels
                ).values
            )
        sample = torch.cat(parts, dim=0)
    return estimate_fn(sample)


def iter_source_chunks(
    request,
    source_kind: SourceKind,
    total_rows: int,
    k: int,
    chunk_rows: int,
    device: str,
    *,
    prefer_bf16: bool = False,
    preserve_matrix_rows: int | None = None,
) -> Iterator[tuple[int, int, DecodedChunk]]:
    """Prefetch compact source chunks on I/O thread and decode on target device."""
    levels = (
        torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)
        if source_kind in ("mxfp4", "nvfp4", "nvfp4_mul")
        else None
    )

    if source_kind == "values":
        def read_raw(begin: int, end: int) -> torch.Tensor:
            return request.values(begin * k, end * k).reshape(end - begin, k)

        for begin, end, raw in request.read_chunks(read_raw, total_rows, chunk_rows):
            if not raw.dtype.is_floating_point:
                raise TypeError("quantization source must provide floating-point values")
            if prefer_bf16 and raw.dtype == torch.bfloat16:
                values = raw.to(device=device).contiguous()
            else:
                values = raw.to(device=device, dtype=torch.float32).contiguous()
            yield begin, end, DecodedChunk(values, "values")
        return

    expected = _EXPECTED_BY_KIND[source_kind]

    if source_kind in ("nvfp4", "nvfp4_mul"):
        def read_nvfp4(begin: int, end: int) -> list[EncodedRows]:
            if preserve_matrix_rows is not None:
                # Passthrough has a single validated weight scalar per output matrix.
                parts = []
                while begin < end:
                    stop = min(end, (begin // preserve_matrix_rows + 1) * preserve_matrix_rows)
                    parts.append(read_request_encoded_rows(request, begin, stop, expected))
                    begin = stop
                return parts
            return [
                read_request_encoded_rows(request, a, b, expected)
                for a, b in _nvfp4_matrix_row_spans(request, begin, end)
            ]

        for begin, end, parts in request.read_chunks(read_nvfp4, total_rows, chunk_rows):
            if len(parts) == 1 or preserve_matrix_rows is not None:
                for part in parts:
                    stop = begin + len(part.codes)
                    yield begin, stop, decode_encoded_rows(
                        part, source_kind, device, k, e2m1_levels=levels
                    )
                    begin = stop
            else:
                vals = torch.cat(
                    [
                        decode_encoded_rows(
                            part, source_kind, device, k, e2m1_levels=levels
                        ).values
                        for part in parts
                    ],
                    dim=0,
                )
                yield begin, end, DecodedChunk(vals, source_kind)
        return

    def read_enc(begin: int, end: int) -> EncodedRows:
        return read_request_encoded_rows(request, begin, end, expected)

    for begin, end, words in request.read_chunks(read_enc, total_rows, chunk_rows):
        yield begin, end, decode_encoded_rows(
            words, source_kind, device, k, e2m1_levels=levels
        )
