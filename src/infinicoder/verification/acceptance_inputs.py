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
    if not _sqlite_database(db) or any(
        p.is_symlink() or not p.is_file() for p in (wal, Path(original) / name, index)
    ):
        return False
    with wal.open("rb") as log:
        if log.read(4) not in (b"", b"7\x7f\x06\x82", b"7\x7f\x06\x83"):
            return False
    observed = _index_contents(index)
    if observed is None:
        return False
    if observed == _index_contents(Path(original) / name):
        return True
    # A rollback or checkpoint can leave an obsolete index. Only in this
    # case pay for a fresh SQLite recovery, independent of candidate code.
    if time.monotonic() >= deadline:
        return False
    with TemporaryDirectory(dir=Path(checked).parent, prefix="wal-") as tmp:
        root = Path(tmp)
        shutil.copyfile(db, root / "input")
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
    # A new package, configuration or data file can change a check without
    # changing any existing input. Keep build output outside the import tree.
    for name in outputs.keys() - inputs.keys():
        output = Path(checked) / name
        if output.is_symlink() or not output.is_file() or output.stat().st_nlink != 1:
            return False
        if output.suffix == ".log":
            continue
        base, _, kind = name.rpartition("-")
        if base not in inputs or not _sqlite_database(Path(original) / base):
            return False
        if kind == "shm":
            if _index_contents(output) is None:
                return False
        elif kind not in ("wal", "journal") or output.stat().st_size:
            return False
    indexes = []
    for name, value in inputs.items():
        if outputs.get(name) == value:
            continue
        if not (
            name.endswith("-shm") and name in outputs
            and name[:-4] in inputs and name[:-4] + "-wal" in inputs
            and outputs[name].partition(":")[0] == value.partition(":")[0]
        ):
            return False
        indexes.append(name)
    # Rebuild only after all durable inputs have been accounted for.
    return all(_matches_wal_index(original, checked, name, execution, deadline) for name in indexes)
