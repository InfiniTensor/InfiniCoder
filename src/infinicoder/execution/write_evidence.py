"""Collect bounded evidence about failed producers and subsequent file access."""

from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import stat
import struct
import time

from infinicoder.execution.workspace_tools import sha256


_EVENT = struct.Struct("iIII")  # struct inotify_event, excluding the optional name
_ACCESS, _MODIFY, _OVERFLOW = 0x1, 0x2, 0x4000
_NO_FOLLOW = 0x02000000


def file_identity(info):
    return info.st_dev, info.st_ino


def record_outputs(files, roots, started_ns, deadline):
    """Inspect recent regular files only once the command has stopped."""
    remaining = 16 * 1024**2
    cutoff = min(deadline, time.monotonic() + 2)

    def fail(error):
        raise error

    for root in roots:
        for folder, _, names in os.walk(root, onerror=fail):
            if time.monotonic() >= cutoff:
                raise TimeoutError
            for name in names:
                path = Path(folder, name)
                info = path.lstat()
                if time.monotonic() >= cutoff:
                    raise TimeoutError
                # Allow for filesystem timestamp granularity.
                if (
                    not stat.S_ISREG(info.st_mode) or info.st_size > 1_000_000
                    or info.st_ctime_ns < started_ns - 10_000_000
                ):
                    continue
                remaining -= info.st_size
                if remaining < 0 or len(files) >= 4096:
                    raise ValueError("too many staged outputs")
                files[path] = (file_identity(info), sha256(path.read_bytes()))


@contextmanager
def watch_failed_files(files):
    """Distinguish a copy of old bytes from an independent regeneration.

    Watch only failed outputs, never whole projects. Unavailable observations
    disqualify reuse of the affected bytes, without preventing different edits.
    """
    read, rewritten = set(), set()
    watched = {}
    fd = -1
    try:
        try:
            libc = ctypes.CDLL(None)
            fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            if fd < 0:
                raise OSError
            for path, (identity, digest) in files.items():
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if file_identity(info) != identity:
                    continue
                wd = libc.inotify_add_watch(fd, os.fsencode(path), _ACCESS | _MODIFY | _NO_FOLLOW)
                if wd < 0:
                    raise OSError
                watched[wd] = identity, digest
        except (AttributeError, OSError):
            read.update(digest for _, digest in files.values())
        yield read, rewritten
        if not watched or read:
            return
        try:
            while True:
                block = os.read(fd, 65536)
                if not block:
                    break
                pos = 0
                while pos < len(block):
                    wd, mask, _, size = _EVENT.unpack_from(block, pos)
                    pos += _EVENT.size + size
                    if mask & _OVERFLOW:
                        raise OSError
                    identity, digest = watched[wd]
                    if mask & _ACCESS and identity not in rewritten:
                        read.add(digest)
                    if mask & _MODIFY:
                        rewritten.add(identity)
        except BlockingIOError:
            pass
        except (KeyError, OSError, struct.error):
            read.update(digest for _, digest in files.values())
            rewritten.clear()
    finally:
        if fd >= 0:
            os.close(fd)
