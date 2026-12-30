"""Lazy logical values, encoded rows, and transforms independent of source files."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import Callable, Mapping

import torch

BLOCK_FP8_FORMATS = (
    "fp8_e4m3fn_block128x128_bf16",
    "fp8_e4m3fn_block128x128_fp32",
)


@dataclass(frozen=True, slots=True)
class EncodedRows:
    format: str
    codes: torch.Tensor
    scales: torch.Tensor
    weight_scale: bytes | None = None


@dataclass(frozen=True, slots=True)
class EncodedPlanes:
    """Native matrix planes; ranges and lengths are bytes, without numerical decoding."""

    layout: str
    sizes: Mapping[str, int]
    read: Callable[[str, int, int], torch.Tensor]
    exception_count: int


def concat_encoded_rows(
    pieces: Sequence[EncodedRows],
    *,
    expected_formats: Sequence[str] | None = None,
    allow_mixed_weight_scale: bool = False,
) -> EncodedRows:
    """Concatenate encoded row chunks, normalizing mixed BF16/FP32 block-FP8 scales."""
    if not pieces:
        raise ValueError("cannot concatenate an empty encoded row sequence")
    first = pieces[0]
    if len(pieces) == 1:
        return first
    all_block_fp8 = all(part.format in BLOCK_FP8_FORMATS for part in pieces)
    normalize_block = all_block_fp8 and (
        any(part.format != first.format for part in pieces)
        or (
            expected_formats is not None
            and set(expected_formats) == set(BLOCK_FP8_FORMATS)
        )
    )
    if not normalize_block and any(part.format != first.format for part in pieces):
        raise ValueError("grouped encoded inputs have mismatched source formats")
    weight_scale = first.weight_scale
    if any(part.weight_scale != first.weight_scale for part in pieces):
        if not allow_mixed_weight_scale:
            raise ValueError("grouped encoded inputs have mismatched weight scales")
        weight_scale = None
    scales = (
        torch.cat([part.scales.float() for part in pieces])
        if normalize_block
        else torch.cat([part.scales for part in pieces])
    )
    fmt = "fp8_e4m3fn_block128x128_fp32" if normalize_block else first.format
    return EncodedRows(
        fmt,
        torch.cat([part.codes for part in pieces]),
        scales,
        weight_scale,
    )


@dataclass(frozen=True, slots=True)
class LogicalSource:
    """Values use flat C-order elements; an optional encoded reader uses full rows."""

    shape: tuple[int, ...]
    label: str
    read_values: Callable[[int, int], torch.Tensor]
    read_encoded: Callable[[int, int], EncodedRows] | None = None
    weight_scale: Callable[[], bytes] | None = None
    activation_scale: Callable[[], bytes] | None = None
    encoded_format: str | Callable[[], str | None] | None = None
    native_planes: EncodedPlanes | None = None
    matrix_sources: tuple[LogicalSource, ...] = ()
    precision_encodings: tuple[str | None, ...] = ()

    def encoding(self) -> str | None:
        """Describe encoded input without reading its weight rows."""
        return (
            self.encoded_format()
            if callable(self.encoded_format)
            else self.encoded_format
        )

    def source_encodings(self) -> tuple[str | None, ...]:
        """Return underlying source precision encodings, even when encoded reads are unavailable."""
        if self.precision_encodings:
            return self.precision_encodings
        if self.matrix_sources:
            seen: list[str | None] = []
            for child in self.matrix_sources:
                for enc in child.source_encodings():
                    if enc not in seen:
                        seen.append(enc)
            return tuple(seen)
        return (self.encoding(),)

    def has_encoded(self) -> bool:
        """True when encoded rows can be read directly or across matrix_sources."""
        return self.read_encoded is not None or (
            bool(self.matrix_sources)
            and all(child.has_encoded() for child in self.matrix_sources)
        )

    def encoded_rows(
        self,
        begin: int,
        end: int,
        expected_formats: Sequence[str] | None = None,
        *,
        allow_mixed_weight_scale: bool = False,
    ) -> EncodedRows:
        """Read encoded rows [begin, end) across a 2D matrix or 3D matrix bank."""
        if len(self.shape) < 2:
            raise ValueError(f"{self.label}: encoded rows require at least 2D shape")
        total_rows = prod(self.shape[:-1])
        if not 0 <= begin < end <= total_rows:
            raise ValueError(
                f"{self.label}: encoded row range [{begin},{end}) exceeds {total_rows}"
            )
        if self.read_encoded is not None:
            part = self.read_encoded(begin, end)
            if expected_formats is not None and part.format not in expected_formats:
                raise ValueError(
                    f"{self.label}: expected encoded source in {tuple(expected_formats)}, got {part.format!r}"
                )
            return part
        if not self.matrix_sources:
            raise ValueError(f"{self.label}: encoded rows are unavailable")
        rows_per_matrix = self.matrix_sources[0].shape[-2]
        pieces: list[EncodedRows] = []
        pos = begin
        while pos < end:
            mat_idx, row_in_mat = divmod(pos, rows_per_matrix)
            take = min(end - pos, rows_per_matrix - row_in_mat)
            part = self.matrix_sources[mat_idx].encoded_rows(
                row_in_mat,
                row_in_mat + take,
                expected_formats,
                allow_mixed_weight_scale=allow_mixed_weight_scale,
            )
            pieces.append(part)
            pos += take
        return concat_encoded_rows(
            pieces,
            expected_formats=expected_formats,
            allow_mixed_weight_scale=allow_mixed_weight_scale,
        )

    def values(self, begin: int = 0, end: int | None = None) -> torch.Tensor:
        end = prod(self.shape) if end is None else end
        if not 0 <= begin <= end <= prod(self.shape):
            raise ValueError(
                f"{self.label}: logical range [{begin},{end}) exceeds {self.shape}"
            )
        values = self.read_values(begin, end)
        if values.numel() != end - begin:
            raise ValueError(
                f"{self.label}: source returned {values.numel()} values, expected {end-begin}"
            )
        return values.reshape(-1)

    def rows(self, begin: int, end: int) -> torch.Tensor:
        if len(self.shape) != 2:
            raise ValueError(f"{self.label}: row access requires a matrix")
        k = self.shape[1]
        return self.values(begin * k, end * k).reshape(end - begin, k)

    def reshape(self, shape: tuple[int, ...]) -> LogicalSource:
        if prod(shape) != prod(self.shape):
            raise ValueError(f"{self.label}: reshape changes the logical element count")
        if self.has_encoded() and shape[-1:] != self.shape[-1:]:
            raise ValueError(
                f"{self.label}: encoded reshape must preserve matrix columns"
            )
        return replace(self, shape=shape)


def bank_source(
    sources: Sequence[LogicalSource],
    shape: tuple[int, int, int],
    *,
    label: str | None = None,
) -> LogicalSource:
    """Assemble a canonical 3D (E, N, K) expert bank from per-expert 2D LogicalSources."""
    matrices = tuple(sources)
    if len(shape) != 3 or shape[0] <= 0 or len(matrices) != shape[0]:
        raise ValueError(
            f"bank_source requires {shape[0] if len(shape) == 3 else 'E'} matrices for {shape}"
        )
    matrix_shape = shape[1:]
    for child in matrices:
        if child.shape != matrix_shape:
            raise ValueError(
                f"{child.label}: bank matrix shape {child.shape} differs from {matrix_shape}"
            )
    width = prod(matrix_shape)

    def read(begin: int, end: int) -> torch.Tensor:
        parts = []
        while begin < end:
            expert, local = divmod(begin, width)
            stop = min(end, (expert + 1) * width)
            parts.append(matrices[expert].values(local, local + stop - begin))
            begin = stop
        if not parts:
            return matrices[0].values(0, 0)
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def resolve_encoding() -> str | None:
        encodings = [child.encoding() for child in matrices]
        first = encodings[0]
        if all(enc == first for enc in encodings):
            return first
        if all(enc in BLOCK_FP8_FORMATS for enc in encodings):
            return "fp8_e4m3fn_block128x128_fp32"
        return None

    # Preserve static encoding string when every child has a static encoding string.
    if all(not callable(child.encoded_format) for child in matrices):
        encoded_format: str | Callable[[], str | None] | None = resolve_encoding()
    else:
        encoded_format = resolve_encoding

    return LogicalSource(
        shape,
        label or f"bank({matrices[0].label}, {len(matrices)} experts)",
        read,
        encoded_format=encoded_format,
        matrix_sources=matrices,
    )


def array_source(values: torch.Tensor, label: str) -> LogicalSource:
    data = values.detach().cpu().contiguous()
    return LogicalSource(
        tuple(data.shape), label, lambda begin, end: data.reshape(-1)[begin:end]
    )


def transpose_source(
    source: LogicalSource, axes: tuple[int, ...], shape: tuple[int, ...]
) -> LogicalSource:
    # The architecture uses this for small convolution and norm-related tensors.
    def read(begin: int, end: int) -> torch.Tensor:
        return (
            source.values()
            .reshape(source.shape)
            .permute(axes)
            .contiguous()
            .reshape(-1)[begin:end]
        )

    return LogicalSource(
        shape,
        f"transpose({source.label},{axes})",
        read,
        precision_encodings=source.source_encodings(),
    )


def select_rows(
    source: LogicalSource, ranges: tuple[tuple[int, int], ...]
) -> LogicalSource:
    if len(source.shape) != 2 or not ranges:
        raise ValueError("row selection requires a matrix and nonempty ranges")
    n, k = source.shape
    for begin, end in ranges:
        if not 0 <= begin < end <= n:
            raise ValueError(f"{source.label}: invalid selected rows [{begin},{end})")
    rows = sum(end - begin for begin, end in ranges)
    if source.native_planes is not None:
        if ranges == ((0, n),):
            return source
        raise ValueError(
            f"{source.label}: native plane selection requires complete matrices"
        )

    def spans(begin: int, end: int):
        cursor = 0
        for first, last in ranges:
            length = (last - first) * k
            low, high = max(begin, cursor), min(end, cursor + length)
            if low < high:
                yield first * k + low - cursor, first * k + high - cursor
            cursor += length

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return source.values(0, 0)
        parts = [source.values(a, b) for a, b in spans(begin, end)]
        return torch.cat(parts) if len(parts) != 1 else parts[0]

    def encoded(begin: int, end: int) -> EncodedRows:
        if not source.has_encoded():
            raise ValueError(f"{source.label}: encoded source rows are unavailable")
        pieces = [
            source.encoded_rows(a // k, b // k) for a, b in spans(begin * k, end * k)
        ]
        return concat_encoded_rows(pieces)

    if source.matrix_sources:
        mat_rows = source.matrix_sources[0].shape[-2]
        selected_encs: list[str | None] = []
        for first, last in ranges:
            for mat_idx in range(first // mat_rows, (last - 1) // mat_rows + 1):
                for enc in source.matrix_sources[mat_idx].source_encodings():
                    if enc not in selected_encs:
                        selected_encs.append(enc)
        precision_encodings = tuple(selected_encs)
    else:
        precision_encodings = source.source_encodings()
    is_block_fp8 = any(enc in BLOCK_FP8_FORMATS for enc in precision_encodings)
    block_aligned = not is_block_fp8 or all(
        first % 128 == 0 and last % 128 == 0 for first, last in ranges
    )
    expose_encoded = source.has_encoded() and block_aligned

    return LogicalSource(
        (rows, k),
        f"rows({source.label}, {len(ranges)} spans, {rows} rows)",
        read,
        encoded if expose_encoded else None,
        source.weight_scale,
        source.activation_scale,
        encoded_format=source.encoded_format if expose_encoded else None,
        precision_encodings=precision_encodings,
    )


def gather_source(source: LogicalSource, indices: torch.Tensor) -> LogicalSource:
    if len(source.shape) != 2:
        raise ValueError("gather source must be a matrix")
    ids = indices.to(torch.int64).cpu().tolist()
    if not ids or min(ids) < 0 or max(ids) >= source.shape[0]:
        raise ValueError("gather indices are outside source rows")
    return select_rows(source, tuple((row, row + 1) for row in ids))


def pad_rows_source(source: LogicalSource, target_rows: int) -> LogicalSource:
    if len(source.shape) != 2:
        raise ValueError("row padding requires a 2D matrix")
    n, k = source.shape
    if target_rows < n:
        raise ValueError(f"{source.label}: target_rows {target_rows} < {n}")
    if target_rows == n:
        return source
    orig_elements = n * k

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return source.values(0, 0)
        if end <= orig_elements:
            return source.values(begin, end)
        if begin >= orig_elements:
            dtype = source.values(0, 0).dtype
            return torch.zeros(end - begin, dtype=dtype)
        head = source.values(begin, orig_elements)
        tail = torch.zeros(end - orig_elements, dtype=head.dtype)
        return torch.cat((head, tail))

    return LogicalSource((target_rows, k), f"pad_rows({source.label},{target_rows})", read)


def pad_cols_source(source: LogicalSource, target_cols: int) -> LogicalSource:
    if len(source.shape) != 2:
        raise ValueError("column padding requires a 2D matrix")
    n, k = source.shape
    if target_cols < k:
        raise ValueError(f"{source.label}: target_cols {target_cols} < {k}")
    if target_cols == k:
        return source

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return source.values(0, 0)
        row_begin = begin // target_cols
        row_end = (end + target_cols - 1) // target_cols
        rows = source.values(row_begin * k, row_end * k).reshape(row_end - row_begin, k)
        padded = torch.zeros((row_end - row_begin, target_cols), dtype=rows.dtype)
        padded[:, :k] = rows
        offset = begin - row_begin * target_cols
        return padded.reshape(-1)[offset : offset + (end - begin)]

    return LogicalSource((n, target_cols), f"pad_cols({source.label},{target_cols})", read)
