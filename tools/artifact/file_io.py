"""Keep large offline transfers from retaining whole artifacts in Linux's page cache."""

from __future__ import annotations

import os

IO_CHUNK_BYTES = 8 * 1024 * 1024
WRITEBACK_BYTES = 64 * 1024 * 1024
if hasattr(os, "sysconf"):
    _PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
else:
    _PAGE_BYTES = 4096  # Windows x64 page size; os.sysconf is POSIX-only.
_FADVISE = hasattr(os, "posix_fadvise")
_FDATASYNC = getattr(os, "fdatasync", os.fsync)

if hasattr(os, "pwrite"):
    pwrite = os.pwrite
else:

    def pwrite(fd: int, data, offset: int) -> int:
        # Windows lacks os.pwrite. The artifact writer is single-threaded
        # (the pipeline's only background thread reads sources), so a
        # positioned lseek + write on the shared fd is equivalent.
        os.lseek(fd, offset, os.SEEK_SET)
        return os.write(fd, data)


if hasattr(os, "pread"):
    pread = os.pread
else:

    def pread(fd: int, count: int, offset: int) -> bytes:
        # Windows lacks os.pread. The artifact reader tooling reads on one
        # thread, so a positioned lseek + read on the shared fd is equivalent.
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, count)


def discard_cached_pages(fd: int, offset: int = 0, count: int | None = None) -> None:
    if not _FADVISE:
        return  # No page-cache eviction hint on Windows; the cache manager reclaims.
    if count is None:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    elif count > 0:
        begin = offset // _PAGE_BYTES * _PAGE_BYTES
        end = (offset + count + _PAGE_BYTES - 1) // _PAGE_BYTES * _PAGE_BYTES
        os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)


class Writeback:
    """Bound dirty output across all open shards; release clean pages after writeback."""

    def __init__(self) -> None:
        self._bytes = 0
        self._fds: set[int] = set()

    def written(self, fd: int, count: int) -> None:
        self._fds.add(fd)
        self._bytes += count
        if self._bytes >= WRITEBACK_BYTES:
            self.flush()

    def flush(self) -> None:
        for fd in self._fds:
            _FDATASYNC(fd)
            discard_cached_pages(fd)
        self._fds.clear()
        self._bytes = 0
