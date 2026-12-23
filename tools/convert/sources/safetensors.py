"""Local Safetensors headers, indexes, bounded reads, and direct tensor views."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from math import prod
import os
from pathlib import Path
import struct

import torch

from tools.artifact.file_io import discard_cached_pages
from .logical import LogicalSource

_DTYPES = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I16": (torch.int16, 2),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "U16": (torch.uint16, 2),
    "U32": (torch.uint32, 4),
    "F8_E8M0": (torch.uint8, 1),  # preserve unsigned exponent words
    "F8_E4M3": (torch.float8_e4m3fn, 1),
}


@dataclass(frozen=True, slots=True)
class TensorInfo:
    file: Path
    shape: tuple[int, ...]
    dtype: str
    offset: int
    bytes: int


_MAX_OPEN_FDS = 32
_DISCARD_BATCH_BYTES = 128 * 1024 * 1024
_READAHEAD_KEEP_BYTES = 16 * 1024 * 1024


class SafetensorsSource:
    """Read bounded flat regions; retain a bounded LRU of file descriptors."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.root = self.path if self.path.is_dir() else self.path.parent
        config_path = self.root / "config.json"
        self.config = (
            json.loads(config_path.read_text()) if config_path.is_file() else {}
        )
        self._headers: dict[Path, dict[str, TensorInfo]] = {}
        self._fds: OrderedDict[Path, int] = OrderedDict()
        self._discard_ranges: dict[Path, list[tuple[int, int]]] = {}
        self._discard_bytes: dict[Path, int] = {}
        self.bytes_read = 0
        if self.path.is_file() and self.path.suffix == ".safetensors":
            file = self.path
            self.weight_map = {name: file for name in self._header(file)}
        else:
            index = (
                self.path
                if self.path.is_file()
                else self.root / "model.safetensors.index.json"
            )
            if index.is_file():
                data = json.loads(index.read_text())
                self.weight_map = {
                    name: index.parent / file
                    for name, file in data["weight_map"].items()
                }
            else:
                file = self.root / "model.safetensors"
                if file.is_file():
                    self.weight_map = {name: file for name in self._header(file)}
                elif self.path.is_dir():
                    # A custom recipe may supply every logical value from another source.
                    self.weight_map = {}
                else:
                    raise FileNotFoundError(self.path)

    def _header(self, file: Path) -> dict[str, TensorInfo]:
        if file in self._headers:
            return self._headers[file]
        with file.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"{file}: truncated safetensors header")
            length = struct.unpack("<Q", prefix)[0]
            file_bytes = os.fstat(stream.fileno()).st_size
            if length > file_bytes - 8:
                raise ValueError(f"{file}: safetensors header exceeds file")
            data = json.loads(stream.read(length))
        result = {}
        for name, item in data.items():
            if name == "__metadata__":
                continue
            begin, end = item["data_offsets"]
            dims = tuple(item["shape"])
            if not 0 <= begin <= end <= file_bytes - length - 8:
                raise ValueError(f"{file}/{name}: invalid source range")
            result[name] = TensorInfo(
                file, dims, item["dtype"], 8 + length + begin, end - begin
            )
        self._headers[file] = result
        return result

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def describe(self, name: str) -> TensorInfo:
        try:
            file = self.weight_map[name]
            return self._header(file)[name]
        except KeyError as error:
            raise ValueError(f"{self.path}: missing source tensor {name!r}") from error

    def _flush_discard(self, path: Path, fd: int, *, keep_tail: bool) -> None:
        ranges = self._discard_ranges.get(path)
        if not ranges:
            self._discard_bytes[path] = 0
            return
        ranges.sort()
        merged: list[tuple[int, int]] = []
        for begin, end in ranges:
            if merged and begin <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((begin, end))
        kept: list[tuple[int, int]] = []
        kept_bytes = 0
        if keep_tail and merged:
            # Keep the tail window intact so sequential kernel readahead is preserved.
            tail_begin, tail_end = merged[-1]
            if tail_end - tail_begin <= _READAHEAD_KEEP_BYTES:
                kept.append(merged.pop())
                kept_bytes = tail_end - tail_begin
            else:
                split = tail_end - _READAHEAD_KEEP_BYTES
                merged[-1] = (tail_begin, split)
                kept.append((split, tail_end))
                kept_bytes = _READAHEAD_KEEP_BYTES
        for begin, end in merged:
            discard_cached_pages(fd, begin, end - begin)
        self._discard_ranges[path] = kept
        self._discard_bytes[path] = kept_bytes

    def _file(self, path: Path) -> int:
        if path in self._fds:
            self._fds.move_to_end(path)
            return self._fds[path]
        if len(self._fds) == _MAX_OPEN_FDS:
            evicted_path, fd = self._fds.popitem(last=False)
            self._discard_ranges.pop(evicted_path, None)
            self._discard_bytes.pop(evicted_path, None)
            discard_cached_pages(fd)
            os.close(fd)
        fd = os.open(path, os.O_RDONLY)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        self._fds[path] = fd
        self._discard_ranges[path] = []
        self._discard_bytes[path] = 0
        return fd

    def read_flat(
        self, name: str, begin: int = 0, end: int | None = None
    ) -> torch.Tensor:
        info = self.describe(name)
        elements = prod(info.shape)
        end = elements if end is None else end
        if not 0 <= begin <= end <= elements:
            raise ValueError(
                f"{name}: source element range [{begin},{end}) exceeds {info.shape}"
            )
        try:
            dtype, word_bytes = _DTYPES[info.dtype]
        except KeyError as error:
            raise ValueError(
                f"{name}: unsupported source dtype {info.dtype}"
            ) from error
        if info.bytes != elements * word_bytes:
            raise ValueError(f"{name}: source byte count disagrees with shape/dtype")
        if begin == end:
            return torch.empty(0, dtype=dtype)
        count = (end - begin) * word_bytes
        fd = self._file(info.file)
        offset = info.offset + begin * word_bytes
        raw = bytearray(count)
        if os.preadv(fd, [raw], offset) != count:
            raise ValueError(f"{name}: short source read")
        self.bytes_read += count
        self._discard_ranges[info.file].append((offset, offset + count))
        self._discard_bytes[info.file] += count
        if self._discard_bytes[info.file] >= _DISCARD_BATCH_BYTES:
            self._flush_discard(info.file, fd, keep_tail=True)
        return torch.frombuffer(raw, dtype=dtype)

    def close(self) -> None:
        while self._fds:
            path, fd = self._fds.popitem()
            self._discard_ranges.pop(path, None)
            self._discard_bytes.pop(path, None)
            discard_cached_pages(fd)
            os.close(fd)

    def __enter__(self) -> SafetensorsSource:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def tensor_source(
    store: SafetensorsSource,
    name: str,
    shape: tuple[int, ...],
    *,
    offset: int = 0,
    source_shape: tuple[int, ...] | None = None,
) -> LogicalSource:
    expected = shape if source_shape is None else source_shape

    def read(begin: int, end: int) -> torch.Tensor:
        info = store.describe(name)
        if info.shape != expected:
            raise ValueError(
                f"{name}: expected source shape {expected}, got {info.shape}"
            )
        return store.read_flat(name, offset + begin, offset + end)

    return LogicalSource(
        shape, f"{store.path}:{name}[{offset}:{offset+prod(shape)}]", read
    )
