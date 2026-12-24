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
from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
from math import isfinite, log, log10, prod, sqrt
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

from . import quantization as native
from .quantization.stored_scale import ScaleSpanError
from .sources.logical import BLOCK_FP8_FORMATS, LogicalSource
from .sources.stream import (
    SourceKind,
    decode_encoded_rows,
    detect_source_kind,
    estimate_source_top01_threshold,
    iter_source_chunks,
    read_request_encoded_rows,
    validate_source_to_target,
)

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

    def merge_lossless(
        self,
        values: torch.Tensor,
        width: int,
        threshold: float | None,
        *,
        block: bool = False,
    ) -> None:
        """Exact copies still contribute source energy and tail shape to a bank."""
        if block:
            units = values.view(-1, 128, values.shape[-1] // 128, 128)
            axes = (1, 3)
        else:
            units = values.view(-1, width)
            axes = (1,)
        sigma = units.std(dim=axes, correction=0)
        peak = units.abs().amax(dim=axes)
        eta = torch.where(sigma > 0, peak / (sigma * sqrt(2 * log(width))), 0)
        energy = values.square()
        # Only G16 rebasing can mix copied and re-encoded matrices in one job.
        if threshold is not None:
            self.top01_ref_sq += (
                energy.masked_fill(values.abs() < threshold, 0).sum(dtype=torch.float64).item()
            )
            signal = energy.sum(dtype=torch.float64).item()
        else:
            signal = energy.sum().item()
        self.merge(signal, 0, signal, signal, 0)
        self._add_units(eta.flatten().cpu(), torch.zeros(eta.numel(), dtype=torch.float32))

    def merge(self, signal, noise, power, dot, maximum) -> None:
        self.signal += signal
        self.noise += noise
        self.reconstructed += power
        self.dot += dot
        self.max_relative_error = max(self.max_relative_error, maximum)

    def merge_diagnostics(self, diag: native.QuantDiagnostics) -> None:
        self.merge(
            diag.signal,
            diag.noise,
            diag.reconstructed,
            diag.dot,
            diag.max_relative,
        )
        self.top01_ref_sq += diag.top01_ref_sq
        self.top01_err_sq += diag.top01_err_sq
        self._add_units(diag.unit_eta, diag.unit_peak_chop)

    def _add_units(self, eta, chop):
        self._unit_eta.append(eta.detach().to(device="cpu", dtype=torch.float32))
        self._unit_peak_chop.append(chop.detach().to(device="cpu", dtype=torch.float32))
        self._cached_eta_p95 = None
        self._cached_peak_chop_p95 = None
        self._has_diagnostics = True

    def release_unit_arrays(self) -> None:
        """Drop per-unit buffers once the tensor summary has been recorded."""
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
            if self._cached_eta_p95 is None:
                self._cached_eta_p95 = _tensor_p95(self._unit_eta)
            if self._cached_peak_chop_p95 is None:
                self._cached_peak_chop_p95 = _tensor_p95(self._unit_peak_chop)
            eta_p95 = self._cached_eta_p95
            peak_chop_p95 = self._cached_peak_chop_p95
            top01_rel = (
                sqrt(self.top01_err_sq / self.top01_ref_sq) if self.top01_ref_sq > 0.0 else 0.0
            )
            top01_mse_share = self.top01_err_sq / self.noise if self.noise > 0.0 else 0.0
            if eta_p95 > 2.2 or top01_rel > 0.22 or top01_mse_share > 0.08 or peak_chop_p95 > 0.45:
                status = "alert"
            elif top01_rel > 0.15 or top01_mse_share > 0.04 or peak_chop_p95 > 0.35:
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
    auxiliary_overrides: Mapping[AuxiliaryKey, AuxiliaryValue] = field(default_factory=dict)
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
        return PreparedMethod(produce, {} if auxiliaries is None else dict(auxiliaries), statistics)

    def chunk_rows(self, row_bytes: int, *, alignment: int = 1) -> int:
        if self.rows_per_chunk is not None:
            rows = self.rows_per_chunk
        else:
            budget = CUDA_CHUNK_BYTES if torch.device(self.device).type == "cuda" else CHUNK_BYTES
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
                    queue.append((next_begin, n_end, self.reader.submit(read, next_begin, n_end)))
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


Method = Callable[[PrepareRequest], PreparedMethod]
_DIRECT_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "int32": torch.int32}


def _preflight(
    request: PrepareRequest,
    *,
    values: bool = True,
    allowed_parameters: Sequence[str] = (),
) -> None:
    unknown = set(request.parameters) - set(allowed_parameters)
    if unknown:
        if not allowed_parameters:
            raise ValueError(f"{request.target.id}: this method accepts no numerical parameters")
        raise ValueError(f"{request.target.id}: unsupported method parameters {sorted(unknown)}")
    if prod(request.target.shape) != sum(prod(item.source.shape) for item in request.inputs):
        raise ValueError(f"{request.target.id}: parent and logical source counts differ")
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
            raise ValueError(f"{request.target.id}: calibration covers only part of grouped inputs")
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


@dataclass(frozen=True, slots=True)
class SourceStream:
    """One ordered row stream over the logical inputs of a matrix or bank."""

    request: PrepareRequest
    kind: SourceKind
    matrices: int
    n: int
    k: int
    chunk: int

    @classmethod
    def prepare(cls, request, formats, parameters=(), *, alignment=1, k_multiple=1):
        target = request.target
        validate_source_to_target(
            [item.source for item in request.inputs], target.format, allow_upcast=False
        )
        if target.format not in formats or len(target.shape) not in (2, 3):
            raise ValueError(f"expected a matrix or bank with format in {formats}")
        _preflight(request, values=False, allowed_parameters=parameters)
        n, k = target.shape[-2:]
        if min(target.shape) <= 0 or k % k_multiple or n % alignment:
            raise ValueError(
                f"{target.format} requires positive dimensions, N divisible by "
                f"{alignment} and K divisible by {k_multiple}"
            )
        kind = detect_source_kind(request, n, k)
        if kind == "block_fp8":
            alignment = max(128, alignment)
        chunk = request.chunk_rows(k * 4, alignment=alignment)
        return cls(request, kind, prod(target.shape[:-2]), n, k, chunk)

    def chunks(self, *, preserve_matrix_rows=None):
        return iter_source_chunks(
            self.request,
            self.kind,
            self.matrices * self.n,
            self.k,
            self.chunk,
            self.request.device,
            prefer_bf16=True,
            preserve_matrix_rows=preserve_matrix_rows,
        )

    def diagnostics(self):
        threshold = estimate_source_top01_threshold(
            self.request,
            self.matrices,
            self.n,
            self.k,
            self.chunk,
            self.kind,
            native.estimate_top01_threshold,
        )
        return dict(return_diagnostics=True, top01_threshold=threshold, compute_percentiles=False)


def cast_direct(request: PrepareRequest) -> PreparedMethod:
    """Cast direct values or dequantize encoded matrices to the explicit target."""
    if not isinstance(get_format(request.target.format), DirectFormat):
        raise ValueError("cast_direct requires a direct target format")
    validate_source_to_target(
        [item.source for item in request.inputs], request.target.format, allow_upcast=True
    )
    shape = request.target.shape
    dtype = _DIRECT_DTYPES[request.target.format]
    k = shape[-1] if len(shape) > 1 else 1
    kind = detect_source_kind(request, shape[-2], k) if len(shape) >= 2 else "values"
    _preflight(request, values=kind == "values")
    elements = prod(shape)

    def chunks():
        if kind == "values":
            count = request.chunk_rows(k * dtype.itemsize) * k
            for begin, _, values in request.read_chunks(request.values, elements, count):
                yield begin, values
        else:
            rows = request.chunk_rows(k * 4, alignment=128 if kind == "block_fp8" else 1)
            for begin, _, chunk in iter_source_chunks(
                request, kind, elements // k, k, rows, request.device
            ):
                yield begin * k, chunk.values

    def produce(output):
        with request.write_queue() as writes:
            for begin, values in chunks():
                if dtype == torch.int32 and (
                    bool((values < -(1 << 31)).any()) or bool((values > (1 << 31) - 1).any())
                ):
                    raise ValueError("int32 conversion source is outside the representable range")
                writes.submit(output.write_values, begin, values.to(device="cpu", dtype=dtype))

    return request.job(produce=produce)


def _encoded_auxiliaries(request, formats):
    """Validate each leaf before grouping, including the scalar domain of NVFP4."""
    n, k = request.target.shape[-2:]
    auxiliaries = {}
    matrix_scales = {}
    cursor = 0
    for item in request.inputs:
        source = item.source
        if len(source.shape) not in (2, 3) or source.shape[-1] != k or not source.has_encoded():
            raise ValueError(f"{item.parameter}: encoded rows with K={k} are unavailable")
        for leaf in source.matrix_sources or (source,):
            encoding = leaf.encoding()
            if encoding not in formats:
                raise ValueError(
                    f"{leaf.label}: source {encoding} differs from target {request.target.format}"
                )
            if encoding in BLOCK_FP8_FORMATS and leaf.shape[-2] % 128:
                raise ValueError(f"{leaf.label}: FP8 sources need whole 128-row blocks")
            if encoding not in ("nvfp4", "nvfp4_mul"):
                continue
            if leaf.weight_scale is None:
                raise ValueError(f"{leaf.label}: NVFP4 source needs a weight scale")
            scale = leaf.weight_scale()
            stop = cursor + prod(leaf.shape[:-1])
            for matrix in range(cursor // n, (stop - 1) // n + 1):
                if matrix_scales.setdefault(matrix, scale) != scale:
                    raise ValueError("NVFP4 weight scales differ within one matrix")
            cursor = stop
            role = (
                "activation_input_multiplier"
                if encoding == "nvfp4_mul"
                else "activation_input_divisor"
            )
            for use in item.uses:
                key = (*use, role)
                if key in request.auxiliary_overrides:
                    value = request.auxiliary_overrides[key]
                elif request.policies[use] == "AllowA4":
                    if leaf.activation_scale is None:
                        raise ValueError(f"{use[0]}: supply an activation scale for AllowA4")
                    value = AuxiliaryValue.activation_scale(leaf.activation_scale())
                else:
                    continue
                if auxiliaries.setdefault(key, value) != value:
                    raise ValueError(f"{use[0]}: activation scales differ within one Use")
    return auxiliaries


def _copy_encoded(
    request: PrepareRequest,
    *,
    stream: SourceStream | None = None,
    widen_block: bool = False,
) -> PreparedMethod:
    """Stream validated words. Only automatic block quantization may widen BF16 scales."""
    fmt = request.target.format
    formats = BLOCK_FP8_FORMATS if widen_block else (fmt,)
    auxiliaries = _encoded_auxiliaries(request, formats)
    n, k = request.target.shape[-2:]
    matrices = prod(request.target.shape[:-2])
    block = fmt in BLOCK_FP8_FORMATS
    nv = fmt in ("nvfp4", "nvfp4_mul")
    rows = request.chunk_rows(k, alignment=128 if block or nv else 1)
    if stream is not None:
        rows = stream.chunk
    stats = QuantizationStats() if stream is not None else None

    def produce(output):
        # Matrix scalars must never be concatenated across expert boundaries.
        extent = n if nv else matrices * n
        diag = stream.diagnostics() if stream and stream.kind == "mxfp8" else None
        with request.write_queue() as writes:
            if nv and stream is not None:
                for begin, _, chunk in stream.chunks(preserve_matrix_rows=n):
                    words = chunk.raw_encoded
                    stats.merge_lossless(chunk.values, 16, None)
                    writes.submit(
                        _write_bank_codes,
                        output,
                        begin,
                        n,
                        words.codes,
                        words.scales,
                        weight_scale=words.weight_scale,
                    )
                return
            for start in range(0, matrices * n, extent):

                def read(first, last, offset=start):
                    return read_request_encoded_rows(
                        request, offset + first, offset + last, formats
                    )

                for begin, _, words in request.read_chunks(read, extent, rows):
                    scales = words.scales.float() if widen_block else words.scales
                    if diag is not None:
                        _, measured = native.quantize_mxfp8(
                            native.Mxfp8Words(words.codes, scales), **diag
                        )
                        stats.merge_diagnostics(measured)
                    elif stream is not None:
                        decoded = decode_encoded_rows(words, stream.kind, request.device, k)
                        width = 128 * 128 if block else k
                        stats.merge_lossless(decoded.values, width, None, block=block)
                    # TensorOutput checks the format's word and plane contracts.
                    writes.submit(
                        _write_bank_codes,
                        output,
                        start + begin,
                        n,
                        words.codes,
                        scales,
                        weight_scale=words.weight_scale,
                        scale_row_div=128 if block else 1,
                    )

    return request.job(produce=produce, auxiliaries=auxiliaries, statistics=stats)


def import_encoded(request: PrepareRequest) -> PreparedMethod:
    """Preserve matching published code, scale, and scalar words."""
    if request.target.layout == "csf_32x2_v1":
        from .methods_csf import import_csf

        return import_csf(request)
    if request.target.format not in (
        "nvfp4",
        "nvfp4_mul",
        "mxfp8",
        "fp8_e4m3fn_row_bf16",
        *BLOCK_FP8_FORMATS,
    ) or len(request.target.shape) not in (2, 3):
        raise ValueError("import_encoded requires an encoded matrix or bank target")
    _preflight(request, values=False)
    return _copy_encoded(request)


def _quantize_chunks(stream, encode, *, scale_row_div=1, **options):
    """Prefetch, quantize with one threshold, then serialize CPU words in order."""
    request = stream.request
    stats = QuantizationStats()

    def produce(output):
        params = dict(options, **stream.diagnostics())
        if params.get("channel_weights") is not None:
            params["channel_weights"] = params["channel_weights"].to(request.device)
        with request.write_queue() as writes:
            for begin, _, chunk in stream.chunks():
                words, diag = encode(chunk, **params)
                stats.merge_diagnostics(diag)
                writes.submit(
                    _write_bank_codes,
                    output,
                    begin,
                    stream.n,
                    words.codes.cpu(),
                    words.scales.cpu(),
                    scale_row_div=scale_row_div,
                )

    return request.job(produce=produce, statistics=stats)


def _phase_mode(stream, *, row):
    phase = stream.request.parameters.get("phase_mode", "auto")
    if phase == "auto":
        if row and stream.kind == "block_fp8":
            return "src_block_zero_clip"
        return "pow2_zero_clip" if stream.kind == "mxfp8" else "maxabs"
    if row and phase in ("src_block", "src_block_zero_clip"):
        if stream.kind != "block_fp8":
            raise ValueError("src_block phase_mode requires 128-aligned block FP8 sources")
        return phase
    if phase not in ("maxabs", "pow2", "pow2_zero_clip"):
        raise ValueError(f"unknown FP8 phase_mode {phase!r}")
    return phase


def quantize_fp8_row(request: PrepareRequest) -> PreparedMethod:
    stream = SourceStream.prepare(request, ("fp8_e4m3fn_row_bf16",), ("phase_mode",))
    if stream.kind == "fp8_row" and request.parameters.get("phase_mode", "auto") == "auto":
        return _copy_encoded(request, stream=stream)
    phase = _phase_mode(stream, row=True)

    def encode(chunk, **diag):
        quantize = (
            native.quantize_bf16_rows
            if chunk.values.dtype == torch.bfloat16
            else native.quantize_fp32_rows
        )
        scales = chunk.source_scales if phase in ("src_block", "src_block_zero_clip") else None
        return quantize(chunk.values, phase_mode=phase, src_block_scales=scales, **diag)

    return _quantize_chunks(stream, encode)


def quantize_fp8_block(request: PrepareRequest) -> PreparedMethod:
    stream = SourceStream.prepare(
        request, BLOCK_FP8_FORMATS, ("phase_mode",), alignment=128, k_multiple=128
    )
    scale = get_format(request.target.format).scale_format
    if stream.kind == "block_fp8" and request.parameters.get("phase_mode", "auto") == "auto":
        if scale == "fp32" or all(
            item.source.encoding() == request.target.format for item in request.inputs
        ):
            return _copy_encoded(request, stream=stream, widen_block=scale == "fp32")
    phase = _phase_mode(stream, row=False)

    def encode(chunk, **diag):
        return native.quantize_blocks(chunk.values, scale_format=scale, phase_mode=phase, **diag)

    return _quantize_chunks(stream, encode, scale_row_div=128)


def quantize_mxfp8(request: PrepareRequest) -> PreparedMethod:
    stream = SourceStream.prepare(request, ("mxfp8",), k_multiple=32)
    if stream.kind == "mxfp8":
        return _copy_encoded(request, stream=stream)
    return _quantize_chunks(
        stream, lambda chunk, **diag: native.quantize_mxfp8(chunk.values, **diag)
    )


def _fit_parameters(stream, *, auto):
    request = stream.request
    lp = float(request.parameters.get("lp", 0.0 if auto else 3.0))
    if not isfinite(lp) or lp < 0 or (not auto and lp == 0):
        raise ValueError(f"{request.target.id}: invalid lp exponent {lp}")
    return dict(
        lp=lp,
        maxabs_only=bool(request.parameters.get("maxabs_only", False)),
        channel_weights=_resolve_channel_weights(request, stream.k),
    )


_FIT_OPTIONS = ("lp", "maxabs_only", "channel_weights", "calibration")
_SIGN_OPTIONS = ("symmetric", "allow_neg_scale")


def quantize_fp4_g256(request: PrepareRequest) -> PreparedMethod:
    stream = SourceStream.prepare(request, ("fp4_e2m1_g256_fp32",), _FIT_OPTIONS, k_multiple=256)

    def encode(chunk, **params):
        scales = chunk.source_scales if stream.kind == "mxfp4" else None
        return native.quantize_fp4_g256(chunk.values, source_scales=scales, **params)

    return _quantize_chunks(stream, encode, **_fit_parameters(stream, auto=False))


def _sign_parameters(request):
    return dict(
        symmetric=bool(request.parameters.get("symmetric", False)),
        allow_neg_scale=bool(request.parameters.get("allow_neg_scale", True)),
    )


def quantize_int4_row(request: PrepareRequest) -> PreparedMethod:
    stream = SourceStream.prepare(
        request,
        ("int4_row_fp32",),
        (*_FIT_OPTIONS, *_SIGN_OPTIONS, "heavy_tail_bump"),
        k_multiple=2,
    )
    return _quantize_chunks(
        stream,
        lambda chunk, **params: native.quantize_int4_row(chunk.values, **params),
        heavy_tail_bump=bool(request.parameters.get("heavy_tail_bump", True)),
        **_fit_parameters(stream, auto=True),
        **_sign_parameters(request),
    )


def quantize_int8_row(request: PrepareRequest) -> PreparedMethod:
    stream = SourceStream.prepare(request, ("int8_row_fp32",), _SIGN_OPTIONS)
    return _quantize_chunks(
        stream,
        lambda chunk, **params: native.quantize_int8_row(chunk.values, **params),
        **_sign_parameters(request),
    )


def quantize_grouped(request: PrepareRequest) -> PreparedMethod:
    fmt = request.target.format
    if not isinstance(get_format(fmt), QuantFormat) or len(request.target.shape) != 2:
        raise ValueError("quantize_grouped requires a grouped-integer matrix target")
    stream = SourceStream.prepare(request, (fmt,))
    paged = request.target.layout == "row_paged_g32_4k_v1"
    if paged and (fmt != "q8_g32_fp16" or stream.k % 32):
        raise ValueError("row_paged_g32_4k_v1 requires q8_g32_fp16 with K divisible by 32")

    def encode(chunk, **diag):
        return native.quantize_matrix(
            chunk.values, fmt, device=request.device, k_alignment=32 if paged else None, **diag
        )

    return _quantize_chunks(stream, encode)


def _stored_scalar(maximum: float, fmt: str) -> bytes:
    if not isfinite(maximum):
        raise ValueError("stored-scale source contains NaN or infinity")
    limit = 448.0 if fmt == "nf4_g16_e4m3fn" else 2688.0
    scalar = 1.0
    if maximum:
        scalar = maximum / limit if fmt == "nvfp4_mul" else limit / maximum
    return struct.pack("<f", scalar)


def _stored_matrix(stream, output, writes, stats, diag):
    """Find one matrix-wide scalar, caching bounded chunks when possible."""
    request = stream.request
    fmt = request.target.format
    maximum = torch.zeros((), dtype=torch.float32, device=request.device)
    cached = [] if stream.n * stream.k * 4 <= request.source_cache_bytes else None
    for begin, _, chunk in stream.chunks():
        maximum = torch.maximum(maximum, chunk.values.abs().amax())
        if cached is not None:
            cached.append((begin, chunk.values))
    scalar = _stored_scalar(maximum.item(), fmt)
    blocks = (
        cached
        if cached is not None
        else ((begin, chunk.values) for begin, _, chunk in stream.chunks())
    )
    for begin, values in blocks:
        words, measured = native.quantize_stored_scale(
            values, fmt, scalar, device=request.device, **diag
        )
        stats.merge_diagnostics(measured)
        writes.submit(output.write_codes, begin, words.codes.cpu(), words.scales.cpu(), scalar)


def _write_nvfp4_batch(output, start_matrix, codes, scales, scalars):
    for i in range(len(codes)):
        output.write_codes(
            0, codes[i], scales[i], scalars[4 * i : 4 * (i + 1)], matrix=start_matrix + i
        )


def _stored_matrices(stream, output, writes, stats, diag):
    """Consume whole experts so each gets an independent grid and scalar."""
    request = stream.request
    fmt = request.target.format
    n, k = stream.n, stream.k
    for begin, _, chunk in stream.chunks():
        matrices = chunk.values.view(-1, n, k)
        if fmt == "nvfp4" and stream.kind != "mxfp4":
            words, scalars, measured = native.quantize_nvfp4_bank(
                matrices, device=request.device, **diag
            )
            stats.merge_diagnostics(measured)
            writes.submit(
                _write_nvfp4_batch,
                output,
                begin // n,
                words.codes.cpu(),
                words.scales.cpu(),
                scalars.cpu().numpy().astype("<f4", copy=False).tobytes(),
            )
            continue
        for index, values in enumerate(matrices):
            matrix = begin // n + index
            if stream.kind == "mxfp4" and fmt == "nvfp4":
                raw = chunk.raw_encoded
                rows = slice(index * n, (index + 1) * n)
                try:
                    words, scalar = native.mxfp4_to_nvfp4_aligned(raw.codes[rows], raw.scales[rows])
                except ScaleSpanError:
                    pass  # Only this expert needs the native stored-scale search.
                else:
                    stats.merge_lossless(values, 16, diag["top01_threshold"])
                    writes.submit(
                        output.write_codes,
                        0,
                        words.codes.cpu(),
                        words.scales.cpu(),
                        scalar,
                        matrix=matrix,
                    )
                    continue
            scalar = _stored_scalar(values.abs().amax().item(), fmt)
            words, measured = native.quantize_stored_scale(
                values, fmt, scalar, device=request.device, **diag
            )
            stats.merge_diagnostics(measured)
            writes.submit(
                output.write_codes, 0, words.codes.cpu(), words.scales.cpu(), scalar, matrix=matrix
            )


def quantize_stored_scale(request: PrepareRequest) -> PreparedMethod:
    fmt = request.target.format
    nv = fmt in ("nvfp4", "nvfp4_mul")
    stream = SourceStream.prepare(
        request,
        ("nvfp4", "nvfp4_mul", "nf4_g16_e4m3fn"),
        alignment=128 if nv else 1,
        k_multiple=64 if nv else 16,
    )
    if not nv and len(request.target.shape) != 2:
        raise ValueError("NF4 requires a matrix target")
    if stream.kind == fmt and request.target.layout != "csf_32x2_v1":
        n_target = request.target.shape[-2]
        matrix_scales = {}
        compatible_scalars = True
        cursor = 0
        for item in request.inputs:
            for leaf in item.source.matrix_sources or (item.source,):
                scale = leaf.weight_scale()
                stop = cursor + prod(leaf.shape[:-1])
                for matrix in range(cursor // n_target, (stop - 1) // n_target + 1):
                    if matrix_scales.setdefault(matrix, scale) != scale:
                        compatible_scalars = False
                        break
                if not compatible_scalars:
                    break
                cursor = stop
            if not compatible_scalars:
                break
        if compatible_scalars:
            return _copy_encoded(request, stream=stream)
    if nv:
        role = "activation_input_multiplier" if fmt == "nvfp4_mul" else "activation_input_divisor"
        for item in request.inputs:
            for use in item.uses:
                if (
                    request.policies[use] == "AllowA4"
                    and (*use, role) not in request.auxiliary_overrides
                ):
                    raise ValueError(f"{use[0]}: provide {role} for AllowA4 or select A16Only")

    whole_matrices = len(request.target.shape) == 3 or (fmt == "nvfp4" and stream.kind == "mxfp4")
    if whole_matrices:
        stream = replace(stream, chunk=request.chunk_rows(stream.k * 4, alignment=stream.n))
    stats = QuantizationStats()

    def produce(output):
        diag = stream.diagnostics()
        with request.write_queue() as writes:
            if whole_matrices:
                _stored_matrices(stream, output, writes, stats, diag)
            else:
                _stored_matrix(stream, output, writes, stats, diag)

    return request.job(produce=produce, statistics=stats)


METHODS: dict[str, Method] = {
    method.__name__: method
    for method in (
        cast_direct,
        import_encoded,
        quantize_fp8_row,
        quantize_fp8_block,
        quantize_mxfp8,
        quantize_fp4_g256,
        quantize_int4_row,
        quantize_int8_row,
        quantize_stored_scale,
        quantize_grouped,
    )
}
