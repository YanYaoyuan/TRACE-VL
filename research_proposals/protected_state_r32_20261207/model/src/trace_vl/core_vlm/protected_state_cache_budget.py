"""Bound disk use only inside one newly owned frozen-feature cache namespace."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
from pathlib import Path
import re
import shutil


class OwnedCacheBudget:
    def __init__(self, root, maximum_bytes, reserve_bytes):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if maximum_bytes <= 0 or reserve_bytes < 0:
            raise ValueError("positive cache maximum and nonnegative reserve required")
        self.maximum_bytes, self.reserve_bytes = maximum_bytes, reserve_bytes
        self.evicted_files = self.evicted_bytes = self.cached_bytes = 0

    @contextmanager
    def locked(self):
        with (self.root / ".cache-budget.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            yield

    def entries(self):
        result = []
        for directory in self.root.iterdir():
            if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r"[a-f0-9]{2}", directory.name):
                continue
            for path in directory.iterdir():
                if path.is_symlink() or not re.fullmatch(r"[a-f0-9]{64}\.pt", path.name) or not path.name.startswith(directory.name):
                    continue
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                if path.is_file():
                    result.append((stat.st_mtime_ns, stat.st_size, path))
        return sorted(result)

    def reserve(self, incoming_bytes, *, additional_disk_bytes=None):
        """Caller holds locked(); False means compute without publishing.

        A prepared temporary occupies disk already, so its final admission passes
        additional_disk_bytes=0. An unprepared entry reserves its full estimate.
        """
        additional = incoming_bytes if additional_disk_bytes is None else additional_disk_bytes
        if incoming_bytes < 0 or additional < 0 or incoming_bytes > self.maximum_bytes:
            return False
        entries = self.entries()
        total = sum(size for _mtime, size, _path in entries)
        for _mtime, size, path in entries:
            if total + incoming_bytes <= self.maximum_bytes and shutil.disk_usage(self.root).free >= self.reserve_bytes + additional:
                break
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            total -= size
            self.evicted_files += 1
            self.evicted_bytes += size
        self.cached_bytes = total
        return total + incoming_bytes <= self.maximum_bytes and shutil.disk_usage(self.root).free >= self.reserve_bytes + additional
