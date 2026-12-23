"""Keep large offline transfers from retaining whole artifacts in Linux's page cache."""

from __future__ import annotations

import ctypes
import os
import sys

IO_CHUNK_BYTES = 32 * 1024 * 1024
WRITEBACK_BYTES = 256 * 1024 * 1024
_PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")

_SYNC_FILE_RANGE_WAIT_BEFORE = 1
_SYNC_FILE_RANGE_WRITE = 2
_SYNC_FILE_RANGE_WAIT_AFTER = 4


def _load_sync_file_range():
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.sync_file_range
        fn.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
        fn.restype = ctypes.c_int
        return fn
    except (AttributeError, OSError):
        return None


_SYNC_FILE_RANGE = _load_sync_file_range()


def discard_cached_pages(fd: int, offset: int = 0, count: int | None = None) -> None:
    if not hasattr(os, "posix_fadvise"):
        return
    if count is None:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    elif count > 0:
        begin = offset // _PAGE_BYTES * _PAGE_BYTES
        end = (offset + count + _PAGE_BYTES - 1) // _PAGE_BYTES * _PAGE_BYTES
        os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)


def _async_writeback(fd: int, offset: int = 0, count: int = 0) -> bool:
    if _SYNC_FILE_RANGE is None:
        return False
    return _SYNC_FILE_RANGE(fd, offset, count, _SYNC_FILE_RANGE_WRITE) == 0


def _wait_and_discard(fd: int, offset: int = 0, count: int = 0) -> None:
    if _SYNC_FILE_RANGE is not None:
        rc = _SYNC_FILE_RANGE(
            fd,
            offset,
            count,
            _SYNC_FILE_RANGE_WAIT_BEFORE
            | _SYNC_FILE_RANGE_WRITE
            | _SYNC_FILE_RANGE_WAIT_AFTER,
        )
        if rc != 0:
            os.fdatasync(fd)
    else:
        os.fdatasync(fd)
    discard_cached_pages(fd, offset, count if count > 0 else None)


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ranges.sort()
    merged = [ranges[0]]
    for begin, end in ranges[1:]:
        if begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((begin, end))
    return merged


class Writeback:
    """Bound dirty output across all open shards with overlapped async range writeback."""

    def __init__(self) -> None:
        self._bytes = 0
        self._all_fds: set[int] = set()
        self._current_ranges: dict[int, list[tuple[int, int]] | None] = {}
        self._pending_ranges: dict[int, list[tuple[int, int]] | None] = {}

    def written(self, fd: int, count: int, *, offset: int | None = None) -> None:
        self._all_fds.add(fd)
        if offset is not None and count > 0:
            existing = self._current_ranges.get(fd)
            if fd not in self._current_ranges:
                self._current_ranges[fd] = [(offset, offset + count)]
            elif existing is not None:
                existing.append((offset, offset + count))
        else:
            self._current_ranges[fd] = None
        self._bytes += count
        if self._bytes >= WRITEBACK_BYTES:
            if _SYNC_FILE_RANGE is None:
                self._sync_current()
                return
            for old_fd, spans in self._pending_ranges.items():
                if spans is None:
                    _wait_and_discard(old_fd)
                else:
                    for begin, end in spans:
                        _wait_and_discard(old_fd, begin, end - begin)
            self._pending_ranges.clear()
            for cur_fd, spans in self._current_ranges.items():
                if spans is None:
                    if not _async_writeback(cur_fd):
                        os.fdatasync(cur_fd)
                        discard_cached_pages(cur_fd)
                    else:
                        self._pending_ranges[cur_fd] = None
                else:
                    merged = _merge_ranges(spans)
                    pending = []
                    for begin, end in merged:
                        if not _async_writeback(cur_fd, begin, end - begin):
                            os.fdatasync(cur_fd)
                            discard_cached_pages(cur_fd, begin, end - begin)
                        else:
                            pending.append((begin, end))
                    if pending:
                        self._pending_ranges[cur_fd] = pending
            self._current_ranges.clear()
            self._bytes = 0

    def _sync_current(self) -> None:
        for fd in self._current_ranges:
            os.fdatasync(fd)
            discard_cached_pages(fd)
        self._current_ranges.clear()
        self._bytes = 0

    def flush(self) -> None:
        for fd in self._all_fds:
            os.fdatasync(fd)
            discard_cached_pages(fd)
        self._all_fds.clear()
        self._current_ranges.clear()
        self._pending_ranges.clear()
        self._bytes = 0
