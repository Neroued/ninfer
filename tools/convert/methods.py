"""Method requests/results and the built-in adapters to quantization or encoded import.

Methods own input traversal, chunking, and auxiliary values. Numerical algorithms
return codes/scales; artifact.tensor_output owns their physical byte placement.
User methods accept the same PrepareRequest and return a PreparedMethod.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from functools import lru_cache
import json
from math import isfinite, log10, prod, sqrt
from pathlib import Path
import struct
from typing import Callable, Mapping

import numpy as np
import torch

from tools.artifact.formats import (
    DirectFormat,
    QuantFormat,
    get_format,
    valid_positive_fp32_word,
)
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput

from .quantization.fp4_g256 import (
    quantize_fp4_g256,
    quantize_fp4_g256_maxabs,
    quantize_fp4_g256_mse,
)
from .quantization.fp8_block import quantize_blocks
from .quantization.fp8_row import quantize_bf16_rows, quantize_fp32_rows
from .quantization.groupwise import quantize_matrix
from .quantization.int4_row import quantize_int4_row
from .quantization.int8_row import quantize_int8_row
from .quantization.lp_quant import QuantDiagnostics, estimate_top01_threshold
from .quantization.mxfp8 import Mxfp8Words, quantize_mxfp8
from .quantization.stored_scale import (
    mxfp4_to_nvfp4_aligned,
    quantize_nvfp4_bank,
    quantize_stored_scale,
)
from .sources.logical import EncodedRows, LogicalSource

UseKey = tuple[str, str]
AuxiliaryKey = tuple[str, str, str]
CHUNK_BYTES = 16 * 1024 * 1024
CUDA_CHUNK_BYTES = 256 * 1024 * 1024
SOURCE_CACHE_BYTES = 2 * 1024 * 1024 * 1024


class _WriteQueue:
    """Bounded single-writer queue overlapping output serialization with compute."""

    def __init__(self, executor: Executor | None, max_pending: int = 2) -> None:
        self._executor = executor
        self._max_pending = max(1, max_pending)
        self._pending: deque = deque()

    def submit(self, fn: Callable, *args, **kwargs) -> None:
        if self._executor is None:
            fn(*args, **kwargs)
            return
        while len(self._pending) >= self._max_pending:
            self._pending.popleft().result()
        self._pending.append(self._executor.submit(fn, *args, **kwargs))

    def drain(self) -> None:
        first_error = None
        while self._pending:
            try:
                self._pending.popleft().result()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def __enter__(self) -> _WriteQueue:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is not None:
            while self._pending:
                try:
                    self._pending.popleft().result()
                except BaseException:
                    pass
            return
        self.drain()


@dataclass(frozen=True, slots=True)
class MethodInput:
    parameter: str
    source: LogicalSource
    uses: tuple[UseKey, ...]


@dataclass(frozen=True, slots=True)
class AuxiliaryValue:
    format: str
    shape: tuple[int, ...]
    data: bytes

    @classmethod
    def activation_scale(cls, value: bytes | float) -> AuxiliaryValue:
        raw = value if isinstance(value, bytes) else struct.pack("<f", value)
        if len(raw) != 4 or not valid_positive_fp32_word(struct.unpack("<I", raw)[0]):
            raise ValueError("activation scale must be positive finite FP32")
        return cls("fp32", (), raw)


def _tensor_p95(chunks: list[torch.Tensor]) -> float:
    if not chunks:
        return 0.0
    arr = chunks[0].numpy() if len(chunks) == 1 else torch.cat(chunks).numpy()
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, 95))


@dataclass(slots=True)
class QuantizationStats:
    """Compare one stored tensor with its logical source across all chunks and matrices."""

    signal: float = 0.0
    noise: float = 0.0
    reconstructed: float = 0.0
    dot: float = 0.0
    max_relative_error: float = 0.0
    top01_ref_sq: float = 0.0
    top01_err_sq: float = 0.0
    _unit_eta: list[torch.Tensor] = field(default_factory=list, repr=False)
    _unit_peak_chop: list[torch.Tensor] = field(default_factory=list, repr=False)
    _cached_eta_p95: float | None = field(default=None, repr=False)
    _cached_peak_chop_p95: float | None = field(default=None, repr=False)
    _has_diagnostics: bool = False

    def update(self, source: torch.Tensor, decoded: torch.Tensor) -> None:
        x, y = source.double(), decoded.double()
        delta = (x - y).abs_()
        # Both encodings map exact zero to zero, with zero relative error.
        relative = delta / x.abs().clamp_min_(torch.finfo(torch.float64).tiny)
        moments = (
            x.square().sum(),
            delta.square().sum(),
            y.square().sum(),
            (x * y).sum(),
            relative.amax(),
        )
        self.merge(*torch.stack(moments).tolist())

    def merge(self, signal, noise, power, dot, maximum) -> None:
        self.signal += signal
        self.noise += noise
        self.reconstructed += power
        self.dot += dot
        self.max_relative_error = max(self.max_relative_error, maximum)

    def merge_diagnostics(self, diag: QuantDiagnostics) -> None:
        self.merge(
            diag.signal,
            diag.noise,
            diag.reconstructed,
            diag.dot,
            diag.max_relative,
        )
        self.top01_ref_sq += diag.top01_ref_sq
        self.top01_err_sq += diag.top01_err_sq
        self._unit_eta.append(
            diag.unit_eta.detach().to(device="cpu", dtype=torch.float32)
        )
        self._unit_peak_chop.append(
            diag.unit_peak_chop.detach().to(device="cpu", dtype=torch.float32)
        )
        self._cached_eta_p95 = None
        self._cached_peak_chop_p95 = None
        self._has_diagnostics = True

    def release_buffers(self) -> None:
        """Cache final percentiles and drop per-unit diagnostic buffers."""
        if self._has_diagnostics:
            if self._cached_eta_p95 is None:
                self._cached_eta_p95 = _tensor_p95(self._unit_eta)
            if self._cached_peak_chop_p95 is None:
                self._cached_peak_chop_p95 = _tensor_p95(self._unit_peak_chop)
        self._unit_eta.clear()
        self._unit_peak_chop.clear()

    def report(self) -> dict:
        # JSON null denotes an undefined ratio or infinite (lossless) SQNR.
        norm = sqrt(self.signal * self.reconstructed)
        result = {
            "sqnr_db": (
                10 * log10(self.signal / self.noise) if self.signal and self.noise else None
            ),
            "max_relative_error": self.max_relative_error,
            "cosine_similarity": self.dot / norm if norm else None,
        }
        if self._has_diagnostics:
            eta_p95 = (
                self._cached_eta_p95
                if self._cached_eta_p95 is not None
                else _tensor_p95(self._unit_eta)
            )
            peak_chop_p95 = (
                self._cached_peak_chop_p95
                if self._cached_peak_chop_p95 is not None
                else _tensor_p95(self._unit_peak_chop)
            )
            top01_rel = (
                sqrt(self.top01_err_sq / self.top01_ref_sq)
                if self.top01_ref_sq > 0.0
                else 0.0
            )
            top01_mse_share = (
                self.top01_err_sq / self.noise if self.noise > 0.0 else 0.0
            )
            if (
                eta_p95 > 2.2
                or top01_rel > 0.22
                or top01_mse_share > 0.08
                or peak_chop_p95 > 0.45
            ):
                status = "alert"
            elif (
                top01_rel > 0.15
                or top01_mse_share > 0.04
                or peak_chop_p95 > 0.35
            ):
                status = "warn"
            else:
                status = "ok"
            result.update(
                {
                    "eta_p95": eta_p95,
                    "top01_rel": top01_rel,
                    "top01_mse_share": top01_mse_share,
                    "peak_chop_p95": peak_chop_p95,
                    "status": status,
                }
            )
        return result


@dataclass(frozen=True, slots=True)
class PreparedMethod:
    produce: Callable[[TensorOutput], None]
    auxiliaries: Mapping[AuxiliaryKey, AuxiliaryValue] = field(default_factory=dict)
    statistics: QuantizationStats | None = None


@dataclass(frozen=True, slots=True)
class PrepareRequest:
    target: TensorSpec
    inputs: tuple[MethodInput, ...]
    policies: Mapping[UseKey, str]
    parameters: Mapping[str, object]
    device: str = "cuda"
    rows_per_chunk: int | None = None
    auxiliary_overrides: Mapping[AuxiliaryKey, AuxiliaryValue] = field(
        default_factory=dict
    )
    source_cache_bytes: int = SOURCE_CACHE_BYTES
    reader: Executor | None = None
    writer: Executor | None = None
    source_offsets: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        values = [0]
        for item in self.inputs:
            values.append(values[-1] + prod(item.source.shape))
        object.__setattr__(self, "source_offsets", tuple(values))

    @property
    def source(self) -> LogicalSource:
        if len(self.inputs) != 1:
            raise ValueError("this method has multiple inputs; use request.inputs")
        return self.inputs[0].source

    def job(self, *, produce, auxiliaries=None, statistics=None) -> PreparedMethod:
        return PreparedMethod(
            produce, {} if auxiliaries is None else dict(auxiliaries), statistics
        )

    def chunk_rows(self, row_bytes: int, *, alignment: int = 1) -> int:
        if self.rows_per_chunk is not None:
            rows = self.rows_per_chunk
        else:
            budget = (
                CUDA_CHUNK_BYTES
                if torch.device(self.device).type == "cuda"
                else CHUNK_BYTES
            )
            rows = max(1, budget // row_bytes)
        return max(alignment, rows // alignment * alignment)

    def write_queue(self, max_pending: int = 2) -> _WriteQueue:
        return _WriteQueue(self.writer, max_pending=max_pending)

    def read_chunks(self, read: Callable, count: int, chunk: int, *, prefetch: int = 2):
        """Keep bounded ordered source reads ahead of computation."""
        if self.reader is None:
            for begin in range(0, count, chunk):
                end = min(count, begin + chunk)
                yield begin, end, read(begin, end)
            return
        depth = max(1, prefetch)
        queue: deque = deque()
        next_begin = 0
        while next_begin < count and len(queue) < depth:
            end = min(count, next_begin + chunk)
            queue.append((next_begin, end, self.reader.submit(read, next_begin, end)))
            next_begin = end
        try:
            while queue:
                begin, end, future = queue.popleft()
                if next_begin < count:
                    n_end = min(count, next_begin + chunk)
                    queue.append(
                        (next_begin, n_end, self.reader.submit(read, next_begin, n_end))
                    )
                    next_begin = n_end
                yield begin, end, future.result()
        finally:
            for _, _, future in queue:
                if not future.cancel():
                    try:
                        future.result()
                    except BaseException:
                        pass

    def values(self, begin: int, end: int) -> torch.Tensor:
        """Read the ordered logical inputs as one C-order parent element sequence."""
        pieces = []
        if not 0 <= begin <= end <= self.source_offsets[-1]:
            raise ValueError(f"{self.target.id}: requested values exceed method inputs")
        index = bisect_right(self.source_offsets, begin) - 1
        while begin < end:
            high = min(end, self.source_offsets[index + 1])
            pieces.append(
                self.inputs[index].source.values(
                    begin - self.source_offsets[index],
                    high - self.source_offsets[index],
                )
            )
            begin = high
            index += 1
        if not pieces:
            return torch.empty(0)
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    def encoded_rows(self, begin: int, end: int) -> EncodedRows:
        pieces = []
        k = self.target.shape[-1]
        if not 0 <= begin < end <= self.source_offsets[-1] // k:
            raise ValueError("encoded method input range is invalid")
        index = bisect_right(self.source_offsets, begin * k) - 1
        while begin < end:
            item = self.inputs[index]
            source = item.source
            if len(source.shape) != 2 or source.shape[1] != k:
                raise ValueError(
                    f"{item.parameter}: encoded grouping requires complete rows"
                )
            cursor = self.source_offsets[index] // k
            high = min(end, cursor + source.shape[0])
            if source.read_encoded is None:
                raise ValueError(f"{item.parameter}: encoded rows are unavailable")
            pieces.append(source.read_encoded(begin - cursor, high - cursor))
            if pieces[-1].format != self.target.format:
                raise ValueError(
                    f"{item.parameter}: encoded rows differ from target format"
                )
            begin = high
            index += 1
        first = pieces[0]
        if any(
            (p.format, p.weight_scale) != (first.format, first.weight_scale)
            for p in pieces
        ):
            raise ValueError("encoded inputs cannot share one parent format/scale")
        if len(pieces) == 1:
            return first
        return EncodedRows(
            first.format,
            torch.cat([p.codes for p in pieces]),
            torch.cat([p.scales for p in pieces]),
            first.weight_scale,
        )


Method = Callable[[PrepareRequest], PreparedMethod]
_DIRECT_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "int32": torch.int32}


_BLOCK_FP8_FORMATS = ("fp8_e4m3fn_block128x128_fp32", "fp8_e4m3fn_block128x128_bf16")
_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _preflight(
    request: PrepareRequest,
    *,
    values: bool = True,
    allowed_parameters: Sequence[str] = (),
) -> None:
    unknown = set(request.parameters) - set(allowed_parameters)
    if unknown:
        if not allowed_parameters:
            raise ValueError(
                f"{request.target.id}: this method accepts no numerical parameters"
            )
        raise ValueError(
            f"{request.target.id}: unsupported method parameters {sorted(unknown)}"
        )
    if prod(request.target.shape) != sum(
        prod(item.source.shape) for item in request.inputs
    ):
        raise ValueError(
            f"{request.target.id}: parent and logical source counts differ"
        )
    if request.rows_per_chunk is not None and (
        type(request.rows_per_chunk) is not int or request.rows_per_chunk <= 0
    ):
        raise ValueError("rows_per_chunk must be positive")
    if type(request.source_cache_bytes) is not int or request.source_cache_bytes < 0:
        raise ValueError("source_cache_bytes must be nonnegative")
    if values:
        for item in request.inputs:
            item.source.values(0, 1)


@lru_cache(maxsize=8)
def _load_calibration_json(path_str: str, mtime_ns: int, size: int) -> Mapping[str, object]:
    del mtime_ns, size
    data = json.loads(Path(path_str).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path_str}: calibration file must contain a JSON object")
    return data


def _resolve_channel_weights(request: PrepareRequest, k: int) -> torch.Tensor | None:
    """Resolve optional per-channel positive FP32 weights from parameters or calibration.json."""
    direct = request.parameters.get("channel_weights")
    cal_path = request.parameters.get("calibration")
    if direct is not None and cal_path is not None:
        raise ValueError("specify only one of channel_weights or calibration")
    raw = direct
    if cal_path is not None:
        if not isinstance(cal_path, (str, Path)):
            raise TypeError("calibration parameter must be a path to calibration.json")
        resolved = Path(cal_path).resolve()
        st = resolved.stat()
        data = _load_calibration_json(str(resolved), st.st_mtime_ns, st.st_size)
        table = data.get("parameters", data)
        if not isinstance(table, Mapping):
            raise ValueError("calibration file 'parameters' entry must be a mapping")
        entries = []
        for item in request.inputs:
            entry = table.get(item.parameter)
            if isinstance(entry, Mapping):
                entry = entry.get("channel_weights")
            if entry is not None:
                entries.append(entry)
        if not entries:
            return None
        if len(entries) != len(request.inputs):
            raise ValueError(
                f"{request.target.id}: calibration covers only part of grouped inputs"
            )
        if any(e != entries[0] for e in entries[1:]):
            raise ValueError(
                f"{request.target.id}: grouped inputs have conflicting calibration channel_weights"
            )
        raw = entries[0]
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        tensor = raw.detach().to(device="cpu", dtype=torch.float32)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        tensor = torch.tensor(raw, dtype=torch.float32)
    else:
        raise TypeError("channel_weights must be a 1D FP32 tensor or float sequence")
    if tensor.ndim != 1 or tensor.shape[0] != k:
        raise ValueError(f"channel_weights must have shape ({k},), got {tuple(tensor.shape)}")
    if not bool((torch.isfinite(tensor) & (tensor > 0)).all()):
        raise ValueError("channel_weights must be strictly positive and finite")
    return tensor.contiguous()


def _source_has_encoded(source: LogicalSource) -> bool:
    return source.read_encoded is not None or (
        bool(source.matrix_sources)
        and all(child.read_encoded is not None for child in source.matrix_sources)
    )


def _read_logical_encoded(
    source: LogicalSource, local_begin: int, local_end: int, expected_formats: Sequence[str]
) -> EncodedRows:
    if source.read_encoded is not None:
        part = source.read_encoded(local_begin, local_end)
        if part.format not in expected_formats:
            raise ValueError(
                f"{source.label}: expected encoded source in {expected_formats}, got {part.format!r}"
            )
        return part
    if not source.matrix_sources:
        raise ValueError(f"{source.label}: encoded rows are unavailable")
    pieces = []
    rows_per_matrix = source.shape[-2]
    pos = local_begin
    while pos < local_end:
        mat_idx, row_in_mat = divmod(pos, rows_per_matrix)
        stop = min(local_end - pos, rows_per_matrix - row_in_mat)
        child = source.matrix_sources[mat_idx]
        if child.read_encoded is None:
            raise ValueError(f"{source.label}: encoded rows are unavailable")
        part = child.read_encoded(row_in_mat, row_in_mat + stop)
        if part.format not in expected_formats:
            raise ValueError(
                f"{source.label}: expected encoded source in {expected_formats}, got {part.format!r}"
            )
        pieces.append(part)
        pos += stop
    if len(pieces) == 1:
        return pieces[0]
    normalize_block = set(expected_formats) == set(_BLOCK_FP8_FORMATS)
    first = pieces[0]
    if not normalize_block and any(p.format != first.format for p in pieces):
        raise ValueError("grouped encoded inputs have mismatched source formats")
    scales = (
        torch.cat([p.scales.float() for p in pieces])
        if normalize_block
        else torch.cat([p.scales for p in pieces])
    )
    fmt = "fp8_e4m3fn_block128x128_fp32" if normalize_block else first.format
    return EncodedRows(fmt, torch.cat([p.codes for p in pieces]), scales, first.weight_scale)


def _read_source_encoded_rows(
    request: PrepareRequest,
    begin: int,
    end: int,
    expected_formats: Sequence[str],
) -> EncodedRows:
    """Read encoded rows across request.inputs without requiring source == target format."""
    k = request.target.shape[-1]
    if not 0 <= begin < end <= request.source_offsets[-1] // k:
        raise ValueError("encoded source row range is invalid")
    pieces = []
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
            _read_logical_encoded(source, begin - cursor, high - cursor, expected_formats)
        )
        begin = high
        index += 1
    first = pieces[0]
    if len(pieces) == 1:
        return first
    normalize_block = set(expected_formats) == set(_BLOCK_FP8_FORMATS)
    if not normalize_block and any(p.format != first.format for p in pieces):
        raise ValueError("grouped encoded inputs have mismatched source formats")
    scales = (
        torch.cat([p.scales.float() for p in pieces])
        if normalize_block
        else torch.cat([p.scales for p in pieces])
    )
    fmt = "fp8_e4m3fn_block128x128_fp32" if normalize_block else first.format
    return EncodedRows(
        fmt,
        torch.cat([p.codes for p in pieces]),
        scales,
        first.weight_scale,
    )


def _estimate_request_top01_threshold(
    request: PrepareRequest,
    matrices: int,
    n: int,
    k: int,
    chunk: int,
    *,
    mode: str = "values",
) -> float | None:
    """Compute one chunk-invariant top-0.1% magnitude threshold across the full tensor."""
    total_rows = matrices * n
    single_chunk = matrices == 1 and n <= chunk
    if mode == "src_block":
        total_blocks = total_rows // 128
        sample_blocks = min(total_blocks, 4)
        if sample_blocks == total_blocks and single_chunk:
            return None
        if sample_blocks == total_blocks:
            words = _read_source_encoded_rows(request, 0, total_rows, _BLOCK_FP8_FORMATS)
            scales = words.scales.float()
            sample = words.codes.view(torch.float8_e4m3fn).float()
            sample.view(-1, 128, k // 128, 128).mul_(scales[:, None, :, None])
        else:
            parts = []
            for i in range(sample_blocks):
                blk = i * total_blocks // sample_blocks
                words = _read_source_encoded_rows(
                    request, blk * 128, (blk + 1) * 128, _BLOCK_FP8_FORMATS
                )
                scales = words.scales.float()
                vals = words.codes.view(torch.float8_e4m3fn).float()
                vals.view(-1, 128, k // 128, 128).mul_(scales[:, None, :, None])
                parts.append(vals)
            sample = torch.cat(parts)
        return estimate_top01_threshold(sample)
    sample_rows = min(total_rows, max(16, (16384 + k - 1) // k))
    if sample_rows == total_rows and single_chunk:
        return None
    if mode == "mxfp4":
        levels = torch.tensor(_E2M1_TABLE, dtype=torch.float32)
        if sample_rows == total_rows:
            words = _read_source_encoded_rows(request, 0, total_rows, ("mxfp4",))
            sample, _ = _decode_mxfp4_chunk(words, "cpu", k, levels)
        else:
            parts = []
            for i in range(sample_rows):
                row = i * total_rows // sample_rows
                words = _read_source_encoded_rows(request, row, row + 1, ("mxfp4",))
                vals, _ = _decode_mxfp4_chunk(words, "cpu", k, levels)
                parts.append(vals)
            sample = torch.cat(parts)
        return estimate_top01_threshold(sample)
    if sample_rows == total_rows:
        sample = request.values(0, total_rows * k)
    else:
        parts = []
        for i in range(sample_rows):
            row = i * total_rows // sample_rows
            parts.append(request.values(row * k, (row + 1) * k))
        sample = torch.cat(parts)
    return estimate_top01_threshold(sample)


def _decode_mxfp4_chunk(
    words: EncodedRows, device: str, k: int, levels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if bool((words.scales == 255).any()):
        raise ValueError("MXFP4 source contains invalid UE8M0 scale 255")
    packed = words.codes.to(device=device)
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1)
    scales = torch.exp2(words.scales.to(device=device, dtype=torch.float32) - 127.0)
    values = levels[nibbles.long()].reshape(-1, k // 32, 32)
    values = (values * scales.unsqueeze(-1)).reshape(-1, k)
    return values, scales


def _is_block_fp8_request(request: PrepareRequest, n: int, k: int) -> bool:
    return (
        k % 128 == 0
        and n % 128 == 0
        and all(
            item.source.encoding() in _BLOCK_FP8_FORMATS
            and _source_has_encoded(item.source)
            and len(item.source.shape) in (2, 3)
            and item.source.shape[-2] % 128 == 0
            and item.source.shape[-1] == k
            for item in request.inputs
        )
    )


def _dequant_block_fp8(
    words: EncodedRows, device: str, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    scales = words.scales.to(device=device, dtype=torch.float32)
    source = words.codes.to(device=device).view(torch.float8_e4m3fn).float()
    source.view(-1, 128, k // 128, 128).mul_(scales[:, None, :, None])
    return source, scales


def _write_bank_codes(
    output: TensorOutput,
    row_begin: int,
    n: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    weight_scale: bytes | None = None,
    scale_row_div: int = 1,
) -> None:
    """Write a contiguous flat row chunk spanning one or more bank matrices."""
    rows = codes.shape[0]
    pos = 0
    while pos < rows:
        matrix, local_row = divmod(row_begin + pos, n)
        take = min(rows - pos, n - local_row)
        c_slice = codes[pos : pos + take]
        s_slice = scales[pos // scale_row_div : (pos + take) // scale_row_div]
        output.write_codes(local_row, c_slice, s_slice, weight_scale, matrix=matrix)
        pos += take


def cast_direct(request: PrepareRequest) -> PreparedMethod:
    """Convert values at the explicit target BF16/FP32/INT32 boundary."""
    if not isinstance(get_format(request.target.format), DirectFormat):
        raise ValueError("cast_direct requires a direct target format")
    _preflight(request)
    dtype = _DIRECT_DTYPES[request.target.format]
    k = request.target.shape[-1] if len(request.target.shape) > 1 else 1
    chunk = request.chunk_rows(k * dtype.itemsize) * k
    elements = prod(request.target.shape)

    def produce(output):
        with request.write_queue() as writes:
            for begin, _, values in request.read_chunks(request.values, elements, chunk):
                if dtype == torch.int32 and (
                    bool((values < -(1 << 31)).any())
                    or bool((values > (1 << 31) - 1).any())
                ):
                    raise ValueError(
                        "int32 conversion source is outside the representable range"
                    )
                values = values.to(dtype=dtype)
                writes.submit(output.write_values, begin, values)

    return request.job(produce=produce)


def grouped_mse(request: PrepareRequest) -> PreparedMethod:
    """Use the grouped 1D discrete FP16-scale MSE optimization algorithm."""
    if (
        not isinstance(get_format(request.target.format), QuantFormat)
        or len(request.target.shape) != 2
    ):
        raise ValueError("grouped_mse requires a grouped-integer matrix target")
    _preflight(request)
    n, k = request.target.shape
    paged_q8 = request.target.layout == "row_paged_g32_4k_v1"
    if paged_q8 and (request.target.format != "q8_g32_fp16" or k % 32 != 0):
        raise ValueError("row_paged_g32_4k_v1 requires q8_g32_fp16 with K divisible by 32")
    chunk = request.chunk_rows(k * 4)

    def produce(output):
        for begin, end, values in request.read_chunks(request.values, n * k, chunk * k):
            values = values.reshape((end - begin) // k, k)
            if not values.dtype.is_floating_point:
                raise TypeError(
                    "grouped_mse source must provide floating-point values"
                )
            encoded = quantize_matrix(
                values,
                request.target.format,
                device=request.device,
                k_alignment=32 if paged_q8 else None,
            )
            output.write_codes(begin // k, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def fp8_row_maxabs(request: PrepareRequest) -> PreparedMethod:
    """Quantize to E4M3FN with BF16 row scales, preserving source FP8 grid phase."""
    if request.target.format != "fp8_e4m3fn_row_bf16" or len(request.target.shape) not in (2, 3):
        raise ValueError("fp8_row_maxabs requires the row-scaled FP8 matrix or bank format")
    _preflight(request, values=False, allowed_parameters=("phase_mode",))
    n, k = request.target.shape[-2:]
    matrices = request.target.shape[0] if len(request.target.shape) == 3 else 1
    total_rows = matrices * n
    encodings = [item.source.encoding() for item in request.inputs]
    all_block_fp8 = _is_block_fp8_request(request, n, k)
    all_mxfp8 = all(enc == "mxfp8" for enc in encodings)
    requested_phase = request.parameters.get("phase_mode", "auto")
    if requested_phase == "auto":
        if all_block_fp8:
            phase_mode = "src_block"
        elif all_mxfp8:
            phase_mode = "pow2"
        else:
            phase_mode = "maxabs"
    elif requested_phase in (
        "maxabs",
        "pow2",
        "pow2_zero_clip",
        "src_block",
        "src_block_zero_clip",
    ):
        phase_mode = requested_phase
        if phase_mode in ("src_block", "src_block_zero_clip") and not all_block_fp8:
            raise ValueError(
                "fp8_row_maxabs src_block phase_mode requires 128-aligned block FP8 sources"
            )
    else:
        raise ValueError(f"unknown fp8_row phase_mode {requested_phase!r}")

    stats = QuantizationStats()
    if all_block_fp8:
        chunk = request.chunk_rows(k * 4, alignment=128)
        use_src_block = phase_mode in ("src_block", "src_block_zero_clip")

        def produce_block_fp8(output):
            top01_thr = _estimate_request_top01_threshold(
                request,
                matrices,
                n,
                k,
                chunk,
                mode="src_block" if use_src_block else "values",
            )
            read = lambda begin, end: _read_source_encoded_rows(
                request, begin, end, _BLOCK_FP8_FORMATS
            )
            with request.write_queue() as writes:
                for begin, _, words in request.read_chunks(read, total_rows, chunk):
                    source, scales = _dequant_block_fp8(words, request.device, k)
                    encoded, diag = quantize_fp32_rows(
                        source,
                        phase_mode="src_block" if use_src_block else phase_mode,
                        src_block_scales=scales if use_src_block else None,
                        src_block_rows=128,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                    stats.merge_diagnostics(diag)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                    )

        return request.job(produce=produce_block_fp8, statistics=stats)

    for item in request.inputs:
        item.source.values(0, 1)
    chunk = request.chunk_rows(k * 4)

    def produce(output):
        top01_thr = _estimate_request_top01_threshold(request, matrices, n, k, chunk)
        read = lambda begin, end: request.values(begin * k, end * k)
        with request.write_queue() as writes:
            for begin, end, values in request.read_chunks(read, total_rows, chunk):
                source = values.reshape(end - begin, k).to(device=request.device)
                if source.dtype == torch.bfloat16:
                    encoded, diag = quantize_bf16_rows(
                        source,
                        phase_mode=phase_mode,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                else:
                    encoded, diag = quantize_fp32_rows(
                        source.float(),
                        phase_mode=phase_mode,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                stats.merge_diagnostics(diag)
                codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                writes.submit(
                    _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                )

    return request.job(produce=produce, statistics=stats)


def fp8_block_maxabs(request: PrepareRequest) -> PreparedMethod:
    """Encode independent 128-by-128 blocks with BF16 or FP32 scales and E4M3FN codes."""
    if request.target.format not in _BLOCK_FP8_FORMATS or len(
        request.target.shape
    ) not in (2, 3):
        raise ValueError("fp8_block_maxabs requires a block-scaled FP8 matrix or bank")
    _preflight(request, allowed_parameters=("phase_mode",))
    n, k = request.target.shape[-2:]
    matrices = request.target.shape[0] if len(request.target.shape) == 3 else 1
    total_rows = matrices * n
    if matrices <= 0 or n <= 0 or k <= 0 or n % 128 or k % 128:
        raise ValueError("block FP8 target matrices require complete 128-by-128 tiles")
    for item in request.inputs:
        shape = item.source.shape
        if (
            len(shape) not in (2, 3)
            or shape[-1] != k
            or shape[-2] % 128
            or any(extent <= 0 for extent in shape)
        ):
            raise ValueError(
                f"{item.parameter}: block FP8 sources require whole 128-row matrices"
            )
    scale_format = "fp32" if request.target.format == "fp8_e4m3fn_block128x128_fp32" else "bf16"
    requested_phase = request.parameters.get("phase_mode", "auto")
    if requested_phase == "auto":
        phase_mode = (
            "pow2"
            if all(item.source.encoding() == "mxfp8" for item in request.inputs)
            else "maxabs"
        )
    elif requested_phase in ("maxabs", "pow2", "pow2_zero_clip"):
        phase_mode = requested_phase
    else:
        raise ValueError(f"unknown fp8_block phase_mode {requested_phase!r}")
    all_block_fp8 = _is_block_fp8_request(request, n, k)
    chunk = request.chunk_rows(k * 4, alignment=128)
    stats = QuantizationStats()

    def produce(output):
        top01_thr = _estimate_request_top01_threshold(request, matrices, n, k, chunk)
        with request.write_queue() as writes:
            if all_block_fp8:
                read = lambda begin, end: _read_source_encoded_rows(
                    request, begin, end, _BLOCK_FP8_FORMATS
                )
                for begin, _, words in request.read_chunks(read, total_rows, chunk):
                    source, _ = _dequant_block_fp8(words, request.device, k)
                    encoded, diag = quantize_blocks(
                        source,
                        scale_format=scale_format,
                        phase_mode=phase_mode,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                    stats.merge_diagnostics(diag)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes,
                        output,
                        begin,
                        n,
                        codes_cpu,
                        scales_cpu,
                        scale_row_div=128,
                    )
            else:
                read = lambda begin, end: request.values(begin * k, end * k)
                for begin, end, values in request.read_chunks(read, total_rows, chunk):
                    encoded, diag = quantize_blocks(
                        values.reshape(end - begin, k).to(device=request.device),
                        scale_format=scale_format,
                        phase_mode=phase_mode,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                    stats.merge_diagnostics(diag)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes,
                        output,
                        begin,
                        n,
                        codes_cpu,
                        scales_cpu,
                        scale_row_div=128,
                    )

    return request.job(produce=produce, statistics=stats)


def fp4_g256_maxabs(request: PrepareRequest) -> PreparedMethod:
    return _fp4_g256(request, mode="maxabs")


def fp4_g256_mse(request: PrepareRequest) -> PreparedMethod:
    """Fit each E2M1 K256 group with L2 (MSE) scale search."""
    return _fp4_g256(request, mode="mse")


def fp4_g256_lp(request: PrepareRequest) -> PreparedMethod:
    """Fit each E2M1 K256 group with Lp=3.0 (default) and source/G32 peak candidates."""
    return _fp4_g256(request, mode="lp")


def _fp4_g256(request: PrepareRequest, *, mode: str) -> PreparedMethod:
    """Encode packed E2M1 codes with one FP32 multiplier per 256-element K group."""
    if request.target.format != "fp4_e2m1_g256_fp32" or len(
        request.target.shape
    ) not in (2, 3):
        raise ValueError("FP4 G256 requires a matrix or bank target")
    allowed = (
        ("lp", "channel_weights", "calibration")
        if mode == "lp"
        else ("channel_weights", "calibration") if mode == "mse" else ()
    )
    all_mxfp4 = all(
        item.source.encoding() == "mxfp4" and item.source.read_encoded is not None
        for item in request.inputs
    )
    _preflight(request, values=not all_mxfp4, allowed_parameters=allowed)
    n, k = request.target.shape[-2:]
    matrices = request.target.shape[0] if len(request.target.shape) == 3 else 1
    total_rows = matrices * n
    if matrices <= 0 or n <= 0 or k <= 0 or k % 256:
        raise ValueError("FP4 G256 target matrices require K divisible by 256")
    for item in request.inputs:
        shape = item.source.shape
        if len(shape) not in (2, 3) or shape[-1] != k or any(extent <= 0 for extent in shape):
            raise ValueError(f"{item.parameter}: FP4 G256 sources require matching K")
    lp = float(request.parameters.get("lp", 3.0)) if mode == "lp" else 2.0
    if not isfinite(lp) or lp <= 0.0:
        raise ValueError("fp4_g256_lp requires a positive finite lp exponent")
    cw = _resolve_channel_weights(request, k) if mode in ("lp", "mse") else None
    all_block_fp8 = not all_mxfp4 and _is_block_fp8_request(request, n, k)
    chunk = request.chunk_rows(k * 4, alignment=128 if all_block_fp8 else 1)
    stats = QuantizationStats()

    def produce(output):
        cw_dev = None if cw is None else cw.to(device=request.device)
        levels = torch.tensor(_E2M1_TABLE, device=request.device, dtype=torch.float32)
        top01_thr = (
            _estimate_request_top01_threshold(
                request, matrices, n, k, chunk, mode="mxfp4" if all_mxfp4 else "values"
            )
            if mode == "lp"
            else None
        )

        def encode_and_submit(
            writes: _WriteQueue,
            begin: int,
            source: torch.Tensor,
            src_scales: torch.Tensor | None = None,
        ) -> None:
            if mode == "lp":
                encoded, diag = quantize_fp4_g256(
                    source,
                    src_scales,
                    lp=lp,
                    channel_weights=cw_dev,
                    return_diagnostics=True,
                    top01_threshold=top01_thr,
                    compute_percentiles=False,
                )
                stats.merge_diagnostics(diag)
                codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
            elif mode == "mse":
                encoded = quantize_fp4_g256_mse(
                    source, channel_weights=cw_dev, source_scales=src_scales
                )
                stats.merge(*encoded.moments)
                codes_cpu, scales_cpu = encoded.codes, encoded.scales
            else:
                encoded = quantize_fp4_g256_maxabs(source)
                codes_cpu, scales_cpu = encoded.codes, encoded.scales
                indices = torch.stack((codes_cpu & 15, codes_cpu >> 4), dim=-1)
                decoded = levels.cpu()[indices.long()].reshape(-1, 256)
                decoded.mul_(scales_cpu.reshape(-1, 1))
                stats.update(source.cpu(), decoded.view_as(source))
            writes.submit(_write_bank_codes, output, begin, n, codes_cpu, scales_cpu)

        with request.write_queue() as writes:
            if all_mxfp4:
                read = lambda begin, end: _read_source_encoded_rows(
                    request, begin, end, ("mxfp4",)
                )
                for begin, _, words in request.read_chunks(read, total_rows, chunk):
                    source, src_scales = _decode_mxfp4_chunk(
                        words, request.device, k, levels
                    )
                    encode_and_submit(writes, begin, source, src_scales)
            elif all_block_fp8:
                read = lambda begin, end: _read_source_encoded_rows(
                    request, begin, end, _BLOCK_FP8_FORMATS
                )
                for begin, _, words in request.read_chunks(read, total_rows, chunk):
                    source, _ = _dequant_block_fp8(words, request.device, k)
                    encode_and_submit(writes, begin, source)
            else:
                read = lambda begin, end: request.values(begin * k, end * k)
                for begin, end, values in request.read_chunks(read, total_rows, chunk):
                    source = values.reshape(end - begin, k).to(device=request.device)
                    encode_and_submit(writes, begin, source)

    return request.job(produce=produce, statistics=stats)


def int4_row_lp(request: PrepareRequest) -> PreparedMethod:
    """Fit per-row signed INT4 with analytical 3-tier Lp(K) and asymmetric sign-flip."""
    return _int4_row(request, maxabs_only=False)


def int4_row_maxabs(request: PrepareRequest) -> PreparedMethod:
    """Zero-clipping per-row signed INT4 (default asymmetric sign-flip maxabs)."""
    return _int4_row(request, maxabs_only=True)


def _int4_row(request: PrepareRequest, *, maxabs_only: bool) -> PreparedMethod:
    if request.target.format != "int4_row_fp32" or len(request.target.shape) not in (2, 3):
        raise ValueError("int4_row requires an int4_row_fp32 matrix or bank target")
    allowed = (
        ("symmetric", "allow_neg_scale")
        if maxabs_only
        else (
            "lp",
            "heavy_tail_bump",
            "symmetric",
            "allow_neg_scale",
            "channel_weights",
            "calibration",
        )
    )
    _preflight(request, allowed_parameters=allowed)
    n, k = request.target.shape[-2:]
    matrices = request.target.shape[0] if len(request.target.shape) == 3 else 1
    total_rows = matrices * n
    if matrices <= 0 or n <= 0 or k <= 0 or k % 2:
        raise ValueError("int4_row target matrices require positive N and even K")
    lp = float(request.parameters.get("lp", 0.0)) if not maxabs_only else 0.0
    if not isfinite(lp) or lp < 0.0:
        raise ValueError("int4_row_lp requires a nonnegative finite lp exponent (0 for auto)")
    heavy_tail_bump = bool(request.parameters.get("heavy_tail_bump", True))
    symmetric = bool(request.parameters.get("symmetric", False))
    allow_neg_scale = bool(request.parameters.get("allow_neg_scale", True))
    cw = None if maxabs_only else _resolve_channel_weights(request, k)
    all_block_fp8 = _is_block_fp8_request(request, n, k)
    chunk = request.chunk_rows(k * 4, alignment=128 if all_block_fp8 else 1)
    stats = QuantizationStats()

    def produce(output):
        cw_dev = None if cw is None else cw.to(device=request.device)
        top01_thr = _estimate_request_top01_threshold(request, matrices, n, k, chunk)
        with request.write_queue() as writes:
            if all_block_fp8:
                read = lambda begin, end: _read_source_encoded_rows(
                    request, begin, end, _BLOCK_FP8_FORMATS
                )
                for begin, _, words in request.read_chunks(read, total_rows, chunk):
                    source, _ = _dequant_block_fp8(words, request.device, k)
                    encoded, diag = quantize_int4_row(
                        source,
                        lp=lp,
                        channel_weights=cw_dev,
                        heavy_tail_bump=heavy_tail_bump,
                        symmetric=symmetric,
                        allow_neg_scale=allow_neg_scale,
                        maxabs_only=maxabs_only,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                    stats.merge_diagnostics(diag)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                    )
            else:
                read = lambda begin, end: request.values(begin * k, end * k)
                for begin, end, values in request.read_chunks(read, total_rows, chunk):
                    source = values.reshape(end - begin, k).to(device=request.device)
                    if source.dtype not in (torch.bfloat16, torch.float32):
                        source = source.float()
                    encoded, diag = quantize_int4_row(
                        source,
                        lp=lp,
                        channel_weights=cw_dev,
                        heavy_tail_bump=heavy_tail_bump,
                        symmetric=symmetric,
                        allow_neg_scale=allow_neg_scale,
                        maxabs_only=maxabs_only,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                    stats.merge_diagnostics(diag)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                    )

    return request.job(produce=produce, statistics=stats)


def int8_row_maxabs(request: PrepareRequest) -> PreparedMethod:
    """Zero-clipping per-row signed INT8 with optional asymmetric sign-flip."""
    if request.target.format != "int8_row_fp32" or len(request.target.shape) not in (2, 3):
        raise ValueError("int8_row_maxabs requires an int8_row_fp32 matrix or bank target")
    _preflight(request, allowed_parameters=("symmetric", "allow_neg_scale"))
    n, k = request.target.shape[-2:]
    matrices = request.target.shape[0] if len(request.target.shape) == 3 else 1
    total_rows = matrices * n
    if matrices <= 0 or n <= 0 or k <= 0:
        raise ValueError("int8_row target matrices require positive dimensions")
    symmetric = bool(request.parameters.get("symmetric", False))
    allow_neg_scale = bool(request.parameters.get("allow_neg_scale", True))
    all_block_fp8 = _is_block_fp8_request(request, n, k)
    chunk = request.chunk_rows(k * 4, alignment=128 if all_block_fp8 else 1)
    stats = QuantizationStats()

    def produce(output):
        top01_thr = _estimate_request_top01_threshold(request, matrices, n, k, chunk)
        with request.write_queue() as writes:
            if all_block_fp8:
                read = lambda begin, end: _read_source_encoded_rows(
                    request, begin, end, _BLOCK_FP8_FORMATS
                )
                for begin, _, words in request.read_chunks(read, total_rows, chunk):
                    source, _ = _dequant_block_fp8(words, request.device, k)
                    encoded, diag = quantize_int8_row(
                        source,
                        symmetric=symmetric,
                        allow_neg_scale=allow_neg_scale,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                    stats.merge_diagnostics(diag)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                    )
            else:
                read = lambda begin, end: request.values(begin * k, end * k)
                for begin, end, values in request.read_chunks(read, total_rows, chunk):
                    source = values.reshape(end - begin, k).to(device=request.device)
                    if source.dtype not in (torch.bfloat16, torch.float32):
                        source = source.float()
                    encoded, diag = quantize_int8_row(
                        source,
                        symmetric=symmetric,
                        allow_neg_scale=allow_neg_scale,
                        return_diagnostics=True,
                        top01_threshold=top01_thr,
                        compute_percentiles=False,
                    )
                    stats.merge_diagnostics(diag)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                    )

    return request.job(produce=produce, statistics=stats)


def mxfp8_quant(request: PrepareRequest) -> PreparedMethod:
    """Encode to G32 E4M3FN with UE8M0 ceil_pow2 scales, or pass through MXFP8 losslessly."""
    if request.target.format != "mxfp8" or len(request.target.shape) not in (2, 3):
        raise ValueError("mxfp8_quant requires an mxfp8 matrix or bank target")
    all_mxfp8 = all(
        item.source.encoding() == "mxfp8" and item.source.read_encoded is not None
        for item in request.inputs
    )
    _preflight(request, values=not all_mxfp8)
    n, k = request.target.shape[-2:]
    matrices = request.target.shape[0] if len(request.target.shape) == 3 else 1
    total_rows = matrices * n
    if matrices <= 0 or n <= 0 or k <= 0 or k % 32:
        raise ValueError("mxfp8_quant requires positive N and K divisible by 32")
    all_block_fp8 = not all_mxfp8 and _is_block_fp8_request(request, n, k)
    chunk = request.chunk_rows(k * 4, alignment=128 if all_block_fp8 else 1)
    if all_mxfp8:
        def produce_passthrough(output):
            read = lambda begin, end: _read_source_encoded_rows(
                request, begin, end, ("mxfp8",)
            )
            with request.write_queue() as writes:
                for begin, _, words in request.read_chunks(read, total_rows, chunk):
                    checked = quantize_mxfp8(Mxfp8Words(words.codes, words.scales))
                    codes_cpu, scales_cpu = checked.codes.cpu(), checked.scales.cpu()
                    writes.submit(
                        _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                    )

        return request.job(produce=produce_passthrough)

    stats = QuantizationStats()

    def produce(output):
        with request.write_queue() as writes:
            if all_block_fp8:
                read = lambda begin, end: _read_source_encoded_rows(
                    request, begin, end, _BLOCK_FP8_FORMATS
                )
                for begin, _, words in request.read_chunks(read, total_rows, chunk):
                    source, _ = _dequant_block_fp8(words, request.device, k)
                    encoded = quantize_mxfp8(source)
                    scales_f32 = torch.exp2(encoded.scales.float() - 127.0)
                    decoded = (
                        encoded.codes.view(torch.float8_e4m3fn)
                        .float()
                        .reshape(-1, k // 32, 32)
                        * scales_f32.unsqueeze(-1)
                    ).reshape(-1, k)
                    stats.update(source, decoded)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                    )
            else:
                read = lambda begin, end: request.values(begin * k, end * k)
                for begin, end, values in request.read_chunks(read, total_rows, chunk):
                    source = values.reshape(end - begin, k).to(device=request.device)
                    if source.dtype not in (torch.bfloat16, torch.float32):
                        source = source.float()
                    encoded = quantize_mxfp8(source)
                    scales_f32 = torch.exp2(encoded.scales.float() - 127.0)
                    decoded = (
                        encoded.codes.view(torch.float8_e4m3fn)
                        .float()
                        .reshape(-1, k // 32, 32)
                        * scales_f32.unsqueeze(-1)
                    ).reshape(-1, k)
                    stats.update(source, decoded)
                    codes_cpu, scales_cpu = encoded.codes.cpu(), encoded.scales.cpu()
                    writes.submit(
                        _write_bank_codes, output, begin, n, codes_cpu, scales_cpu
                    )

    return request.job(produce=produce, statistics=stats)


def import_encoded(request: PrepareRequest) -> PreparedMethod:
    """Preserve published words, with independent scales for bank matrices."""
    if request.target.layout == "csf_32x2_v1":
        from .methods_csf import import_csf

        return import_csf(request)
    block_fp8 = request.target.format in (
        "fp8_e4m3fn_block128x128_bf16",
        "fp8_e4m3fn_block128x128_fp32",
    )
    if (
        request.target.format
        not in (
            "nvfp4",
            "nvfp4_mul",
            "mxfp8",
            "fp8_e4m3fn_row_bf16",
            "fp8_e4m3fn_block128x128_bf16",
            "fp8_e4m3fn_block128x128_fp32",
        )
        or len(request.target.shape) not in (2, 3)
        or (
            len(request.target.shape) == 3
            and request.target.format == "fp8_e4m3fn_row_bf16"
        )
    ):
        raise ValueError("import_encoded requires an encoded matrix or bank target")
    _preflight(request, values=False)
    n, k = request.target.shape[-2:]
    matrices = request.target.shape[0] if len(request.target.shape) == 3 else 1
    auxiliaries = {}
    matrix_scales = {}
    cursor = 0
    for item in request.inputs:
        source = item.source
        if len(source.shape) != 2 or source.shape[1] != k:
            raise ValueError(
                f"{item.parameter}: encoded grouping requires complete rows"
            )
        if block_fp8 and source.shape[0] % 128:
            raise ValueError(
                f"{item.parameter}: FP8 source must contain whole 128-row blocks"
            )
        if source.read_encoded is None:
            raise ValueError(f"{item.parameter}: encoded rows are unavailable")
        encoding = source.encoding()
        if encoding != request.target.format:
            raise ValueError(
                f"{item.parameter}: source {encoding} differs from target {request.target.format}"
            )
        if encoding in ("nvfp4", "nvfp4_mul"):
            if source.weight_scale is None:
                raise ValueError(f"{item.parameter}: NVFP4 source needs a weight scale")
            scale = source.weight_scale()
            for matrix in range(cursor // n, (cursor + source.shape[0] - 1) // n + 1):
                if matrix in matrix_scales and matrix_scales[matrix] != scale:
                    raise ValueError("NVFP4 weight scales differ within one matrix")
                matrix_scales[matrix] = scale
            for parameter, input_name in item.uses:
                role = (
                    "activation_input_multiplier"
                    if encoding == "nvfp4_mul"
                    else "activation_input_divisor"
                )
                key = (parameter, input_name, role)
                if key in request.auxiliary_overrides:
                    value = request.auxiliary_overrides[key]
                elif request.policies[(parameter, input_name)] == "AllowA4":
                    if source.activation_scale is None:
                        raise ValueError(
                            f"{parameter}: supply an activation scale for AllowA4"
                        )
                    value = AuxiliaryValue.activation_scale(source.activation_scale())
                else:
                    continue
                if key in auxiliaries and auxiliaries[key] != value:
                    raise ValueError(
                        f"{parameter}: activation scales differ within one Use"
                    )
                auxiliaries[key] = value
        cursor += source.shape[0]
    chunk = request.chunk_rows(
        k,
        alignment=(
            128 if request.target.format in ("nvfp4", "nvfp4_mul") or block_fp8 else 1
        ),
    )

    def produce(output):
        with request.write_queue() as writes:
            for matrix in range(matrices):
                read = lambda begin, end: request.encoded_rows(
                    matrix * n + begin, matrix * n + end
                )
                for begin, _, words in request.read_chunks(read, n, chunk):
                    writes.submit(
                        output.write_codes,
                        begin,
                        words.codes,
                        words.scales,
                        words.weight_scale,
                        matrix=matrix,
                    )

    return request.job(produce=produce, auxiliaries=auxiliaries)


def stored_scale_mse(request: PrepareRequest) -> PreparedMethod:
    """Exhaustive G16 stored-scale MSE with a divisor per matrix."""
    shape = request.target.shape
    format = request.target.format
    if format not in ("nf4_g16_e4m3fn", "nvfp4") or (
        len(shape) != 2 and not (format == "nvfp4" and len(shape) == 3)
    ):
        raise ValueError("stored_scale_mse requires an NF4 matrix or NVFP4 matrix/bank")
    if format == "nvfp4":
        for item in request.inputs:
            for use in item.uses:
                if (
                    request.policies[use] == "AllowA4"
                    and (*use, "activation_input_divisor")
                    not in request.auxiliary_overrides
                ):
                    raise ValueError(
                        f"{use[0]}: provide an activation divisor for AllowA4 "
                        "or select A16Only"
                    )
    all_mxfp4 = format == "nvfp4" and all(
        item.source.encoding() == "mxfp4" and item.source.read_encoded is not None
        for item in request.inputs
    )
    _preflight(request, values=not all_mxfp4)
    n, k = shape[-2:]
    if all_mxfp4:
        matrices = shape[0] if len(shape) == 3 else 1

        def produce_mxfp4_aligned(output):
            levels = torch.tensor(_E2M1_TABLE, device=request.device, dtype=torch.float32)
            for matrix in range(matrices):
                words = _read_source_encoded_rows(
                    request, matrix * n, (matrix + 1) * n, ("mxfp4",)
                )
                try:
                    aligned, divisor = mxfp4_to_nvfp4_aligned(
                        words.codes.to(device=request.device),
                        words.scales.to(device=request.device),
                    )
                    output.write_codes(
                        0,
                        aligned.codes.cpu(),
                        aligned.scales.cpu(),
                        divisor,
                        matrix=matrix,
                    )
                except ValueError:
                    # Fall back to exhaustive G16 MSE if the MXFP4 scale span exceeds 17 octaves.
                    decoded, _ = _decode_mxfp4_chunk(words, request.device, k, levels)
                    maximum = decoded.abs().amax().item()
                    if not isfinite(maximum):
                        raise ValueError("stored-scale source contains NaN or infinity")
                    divisor = struct.pack("<f", 2688.0 / maximum if maximum else 1.0)
                    encoded = quantize_stored_scale(
                        decoded, format, divisor, device=request.device
                    )
                    output.write_codes(
                        0,
                        encoded.codes.cpu(),
                        encoded.scales.cpu(),
                        divisor,
                        matrix=matrix,
                    )

        return request.job(produce=produce_mxfp4_aligned)

    if len(shape) == 3:
        all_block_fp8 = _is_block_fp8_request(request, n, k)
        elements = n * k
        batch = request.chunk_rows(k * 4, alignment=n) // n

        def write_batch(output, start_matrix, codes, scales, scalar_bytes):
            for i in range(codes.shape[0]):
                output.write_codes(
                    0,
                    codes[i],
                    scales[i],
                    scalar_bytes[4 * i : 4 * (i + 1)],
                    matrix=start_matrix + i,
                )

        def produce_bank(output):
            with request.write_queue() as writes:
                if all_block_fp8:
                    read = lambda begin, end: _read_source_encoded_rows(
                        request, begin * n, end * n, _BLOCK_FP8_FORMATS
                    )
                    for begin, end, words in request.read_chunks(read, shape[0], batch):
                        source, _ = _dequant_block_fp8(words, request.device, k)
                        words_out, divisors = quantize_nvfp4_bank(
                            source.reshape(end - begin, n, k), device=request.device
                        )
                        codes, scales = words_out.codes.cpu(), words_out.scales.cpu()
                        scalar_bytes = (
                            divisors.cpu().numpy().astype("<f4", copy=False).tobytes()
                        )
                        writes.submit(write_batch, output, begin, codes, scales, scalar_bytes)
                else:
                    read = lambda begin, end: request.values(
                        begin * elements, end * elements
                    )
                    for begin, end, values in request.read_chunks(read, shape[0], batch):
                        words_out, divisors = quantize_nvfp4_bank(
                            values.reshape(end - begin, n, k), device=request.device
                        )
                        codes, scales = words_out.codes.cpu(), words_out.scales.cpu()
                        scalar_bytes = (
                            divisors.cpu().numpy().astype("<f4", copy=False).tobytes()
                        )
                        writes.submit(write_batch, output, begin, codes, scales, scalar_bytes)

        return request.job(produce=produce_bank)

    chunk = request.chunk_rows(k * 4, alignment=128 if format == "nvfp4" else 1)

    def produce(output):
        maximum = torch.zeros((), dtype=torch.float32, device=request.device)
        cached = [] if n * k * 4 <= request.source_cache_bytes else None
        for begin, end, values in request.read_chunks(request.values, n * k, chunk * k):
            values = values.to(request.device).float()
            maximum = torch.maximum(maximum, values.abs().amax())
            if cached is not None:
                cached.append((begin, end, values))
        maximum = maximum.item()
        if not isfinite(maximum):
            raise ValueError("stored-scale source contains NaN or infinity")
        limit = 448.0 if format == "nf4_g16_e4m3fn" else 2688.0
        divisor = struct.pack("<f", limit / maximum if maximum else 1.0)
        if not valid_positive_fp32_word(struct.unpack("<I", divisor)[0]):
            raise ValueError("amax produces an invalid FP32 object divisor")
        blocks = (
            cached
            if cached is not None
            else request.read_chunks(request.values, n * k, chunk * k)
        )
        for begin, end, values in blocks:
            values = values.reshape((end - begin) // k, k)
            encoded = quantize_stored_scale(
                values, format, divisor, device=request.device
            )
            output.write_codes(begin // k, encoded.codes, encoded.scales, divisor)

    return request.job(produce=produce)


METHODS: dict[str, Method] = {
    "cast_direct": cast_direct,
    "grouped_mse": grouped_mse,
    "fp8_row_maxabs": fp8_row_maxabs,
    "fp8_block_maxabs": fp8_block_maxabs,
    "fp4_g256_maxabs": fp4_g256_maxabs,
    "fp4_g256_mse": fp4_g256_mse,
    "fp4_g256_lp": fp4_g256_lp,
    "int4_row_lp": int4_row_lp,
    "int4_row_maxabs": int4_row_maxabs,
    "int8_row_maxabs": int8_row_maxabs,
    "mxfp8_quant": mxfp8_quant,
    "import_encoded": import_encoded,
    "stored_scale_mse": stored_scale_mse,
}
