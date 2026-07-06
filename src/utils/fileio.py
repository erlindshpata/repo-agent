"""Safe file I/O helpers.

The Coder node rewrites whole files; ``write_file_atomic`` ensures a crash or
error mid-write never leaves a half-written (corrupt) source file on disk.
"""
from __future__ import annotations

import os
import tempfile


def write_file_atomic(path: str, content: str) -> None:
    """Atomically write ``content`` to ``path``.

    Writes to a temporary file in the *same directory* (so ``os.replace`` stays
    on one filesystem and is truly atomic on POSIX), flushes and fsyncs, then
    replaces the target in a single syscall.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".tmp_", suffix=".py")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        # Clean up the temp file on any failure so we don't leave litter behind.
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def read_file(path: str) -> str:
    """Read a UTF-8 text file and return its contents."""
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()
