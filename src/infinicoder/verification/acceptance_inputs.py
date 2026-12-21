"""Validate durable inputs independently of build outputs and derived SQLite indexes."""

import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from infinicoder.execution.workspace_tools import run_process


def _sqlite_database(path):
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(16) == b"SQLite format 3\0"


def _index_contents(path):
    """Compare the committed view without SQLite's change counter, checksums or locks.

    See https://www.sqlite.org/walformat.html for the two WAL-index headers.
    """
    with path.open("rb") as stream:
        header = stream.read(48)
        if (
            len(header) != 48 or header[:4] != (3007000).to_bytes(4, sys.byteorder)
            or header[12] != 1 or stream.read(48) != header
            or path.stat().st_size % 32768
        ):
            return None
        digest = hashlib.sha256(header[12:40])
        stream.seek(136)
        while block := stream.read(1024 * 1024):
            digest.update(block)
        return digest.digest()


def _matches_wal_index(original, checked, name, execution, deadline):
    """Rebuild derived state from the frozen database and WAL, never on the host."""
    db = Path(original) / name[:-4]
    wal = Path(original) / (name[:-4] + "-wal")
    index = Path(checked) / name
    # The durable manifest has already been compared. An absent WAL and
    # an empty one carry the same committed data for index reconstruction.
    if not _sqlite_database(db) or wal.is_symlink():
        return False
    if wal.exists():
        if not wal.is_file():
            return False
        with wal.open("rb") as log:
            if log.read(4) not in (b"", b"7\x7f\x06\x82", b"7\x7f\x06\x83"):
                return False
    observed = _index_contents(index)
    if observed is None:
        return False
    previous = Path(original) / name
    if previous.is_file() and observed == _index_contents(previous):
        return True
    # A rollback or checkpoint can leave an obsolete index. Only in this
    # case pay for a fresh SQLite recovery, independent of candidate code.
    if time.monotonic() >= deadline:
        return False
    with TemporaryDirectory(dir=Path(checked).parent, prefix="wal-") as tmp:
        root = Path(tmp)
        shutil.copyfile(db, root / "input")
        if wal.exists():
            shutil.copyfile(wal, root / "input-wal")
        command = [
            "python", "-I", "-S", "-B", "-c",
            "import sqlite3; db=sqlite3.connect('file:input?mode=ro',uri=True);"
            "db.execute('pragma schema_version').fetchone(); db.close()",
        ]
        result = run_process(
            execution.builder(root, command), root,
            timeout=max(0, deadline - time.monotonic()), max_output=1024,
        )
        rebuilt = root / "input-shm"
        if result.exit_code or result.timed_out or not rebuilt.is_file():
            return False
        return _index_contents(rebuilt) == observed


def unchanged_inputs(inputs, outputs, original, checked, execution, deadline):
    """Check the frozen manifest first. Only derived indexes may need replay."""
    indexes = []
    for name in inputs.keys() | outputs.keys():
        before, after = inputs.get(name), outputs.get(name)
        if before == after:
            continue
        # A removed input, mode change or link cannot be a derived output.
        path = Path(checked) / name
        if after is None or path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            return False
        if before is not None and before.partition(":")[0] != after.partition(":")[0]:
            return False
        if before is None and path.suffix == ".log":
            continue

        base, _, kind = name.rpartition("-")
        if base not in inputs or not _sqlite_database(Path(original) / base):
            return False
        if kind == "shm":
            if name[:-4] + "-wal" not in outputs:
                return False
            indexes.append(name)
        elif not (before is None and kind in ("wal", "journal") and path.stat().st_size == 0):
            # Existing transaction logs must be byte-identical. A new,
            # nonempty log can carry writes even if the main file is unchanged.
            return False
    return all(_matches_wal_index(original, checked, name, execution, deadline) for name in indexes)
