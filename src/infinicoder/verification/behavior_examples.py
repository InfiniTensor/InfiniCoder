"""Compare read-only evidence with a disposable, writable reproduction."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from infinicoder.execution.workspace_tools import Workspace, run_process
from infinicoder.verification.verification import SNAPSHOT_IGNORE, Snapshot


# Static runner. All proposed values travel as JSON data in a separate argv slot.
_RUN = """
import importlib, json, operator, sys

def snapshot(value, references):
    if type(value) is dict:
        references.append(value)
        return (dict, id(value), tuple((snapshot(k, references), snapshot(v, references)) for k, v in value.items()))
    if type(value) is list:
        references.append(value)
        return (list, id(value), tuple(snapshot(item, references) for item in value))
    return (type(value), value)

def input_lists(value):
    if type(value) is list:
        yield value
        for item in value:
            yield from input_lists(item)
    elif type(value) is dict:
        for item in value.values():
            yield from input_lists(item)

module = importlib.import_module(sys.argv[1])
fn = getattr(module, sys.argv[2])
# The public examples form one ordered scenario. Hold strong references for
# its entire lifetime so later calls cannot mutate or recycle earlier values.
frozen = []
references = []
owned = []
for case in json.loads(sys.argv[3]):
    if getattr(module, sys.argv[2], None) is not fn:
        print(json.dumps(dict(unavailable='endpoint_rebound')))
        break
    args = case['args']
    kwargs = case.get('kwargs', {})
    expected = case['metrics']
    # Retain the original roots even if an argument becomes an iterator.
    inputs = [*args, *kwargs.values()]
    if 'mutated' in expected:
        frozen.append((inputs, snapshot(inputs, references)))
    if 'aliases_input' in expected:
        # Hold references even if the call removes a nested list from its parent.
        owned.extend(item for arg in inputs for item in input_lists(arg))
    slots = case.get('iterator', [])
    for i in slots if isinstance(slots, list) else [slots]:
        container = kwargs if isinstance(i, str) else args
        container[i] = iter(container[i])
    if 'reads' in expected:
        stream = args[slots]
        initial = operator.length_hint(stream)
    try:
        value = fn(*args, **kwargs)
    except (OSError, MemoryError, ImportError) as exc:
        # The read-only mount and resource limits differ from normal execution.
        # An infrastructure error invalidates the entire sequence.
        print(json.dumps(dict(unavailable=type(exc).__name__, errno=getattr(exc, 'errno', None))))
        break
    except Exception as exc:
        row = {'raises': type(exc).__name__}
        assertion_failed = 'expect' in expected
        matched = False
    else:
        row = {}
        for metric in expected:
            if metric == 'expect':
                row[metric] = value
            elif metric == 'length':
                try:
                    row[metric] = len(value) if hasattr(value, '__len__') else sum(1 for _ in value)
                except TypeError:
                    row[metric] = None
            elif metric == 'list_result':
                row[metric] = isinstance(value, list)
            elif metric == 'reads':
                row[metric] = initial - operator.length_hint(stream)
            elif metric == 'mutated':
                row[metric] = any(before != snapshot(roots, []) for roots, before in frozen)
            elif metric == 'aliases_input':
                owned.extend(item for arg in inputs for item in input_lists(arg))
                row[metric] = any(value is obj for obj in owned)
                owned.append(value)
        # Compare before JSON can coerce tuples to lists or change mapping keys.
        failures = [key for key, wanted in expected.items() if not bool(row[key] == wanted)]
        assertion_failed = 'expect' in failures
        matched = not failures
        if row.get('list_result') is True:
            del row['list_result']
    actual = {} if matched else row
    try:
        text = json.dumps(actual, allow_nan=False)
        if len(text) > 768 or isinstance(actual.get("expect"), tuple):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        actual = {k: repr(v)[:160] for k, v in row.items()}
    print(json.dumps(dict(matched=matched, actual=actual, assertion_failed=assertion_failed)))
"""


def behavior_checkout(root, destination, deadline):
    """Limit speculative copies to small, ordinary source trees."""
    remaining = 16 * 1024**2
    entries = 2048
    for folder, dirs, files in os.walk(root):
        ignored = SNAPSHOT_IGNORE(folder, dirs + files)
        dirs[:] = [d for d in dirs if d not in ignored]
        for name in dirs + files:
            if name in ignored:
                continue
            entries -= 1
            path = Path(folder, name)
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("unsupported repair tree")
            remaining -= path.stat().st_size
            if remaining < 0 or entries < 0 or time.monotonic() >= deadline:
                raise ValueError("repair checkout exceeds budget")
    return Snapshot(root, destination, native=True).dir


def check_endpoint(execution, root, endpoint, cases, deadline, *, replay=False):
    """Never grant write access to the caller's root. Replay in a fresh namespace."""
    if not replay:
        return _probe(execution, root, endpoint, cases, deadline, readonly=True)
    with TemporaryDirectory() as folder:
        expected = Workspace(root).input_revision(deadline=deadline, snapshot=True)
        copy = behavior_checkout(root, Path(folder) / "source", deadline)
        if Workspace(copy).input_revision(deadline=deadline) != expected:
            return dict(status="unavailable", endpoint=endpoint, error="checkout_changed")
        return _probe(execution, copy, endpoint, cases, deadline, readonly=False)


def _probe(execution, root, endpoint, cases, deadline, *, readonly):
    module, name = endpoint.rsplit(".", 1)
    inputs = []
    for case in cases:
        data = {k: case[k] for k in ("args", "kwargs", "iterator") if k in case}
        data["metrics"] = {k: v for k, v in case.items() if k not in data}
        inputs.append(data)
    # -B prevents writes but still reads workspace bytecode. Redirect lookups
    # to the command's empty private tmpfs, including imports through facades.
    command = [
        "python", "-B", "-X", "pycache_prefix=/tmp/probe-cache",
        "-c", _RUN, module, name, json.dumps(inputs),
    ]
    argv = execution.builder(root, command)
    mounts = [i for i, arg in enumerate(argv) if arg == "--bind"]
    if len(mounts) != 1 or argv[mounts[0] + 1 : mounts[0] + 3] != [str(root), "/workspace"]:
        raise ValueError("unexpected CPU workspace mount")
    if readonly:
        argv[mounts[0]] = "--ro-bind"
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    result = run_process(
        execution.command_argv(argv), root, min(3, remaining), 4096, spool_cap=16384
    )
    lines = result.output.splitlines()
    if result.timed_out or result.exit_code or result.truncated or not lines:
        return {"status": "unavailable", "endpoint": endpoint}
    last = json.loads(lines[-1])
    if isinstance(last, dict) and "unavailable" in last:
        return dict(
            status="unavailable", endpoint=endpoint, error=last["unavailable"],
            errno=last.get("errno"),
        )
    if len(lines) != len(cases):
        return dict(status="unavailable", endpoint=endpoint)
    mismatch = None
    for index, (case, line) in enumerate(zip(cases, lines)):
        row = json.loads(line)
        if not isinstance(row, dict) or type(row.get("matched")) is not bool:
            return dict(status="unavailable", endpoint=endpoint)
        if row["matched"]:
            continue
        failed = "expect" in case and row.get("assertion_failed") is True
        if mismatch is None or (failed and not mismatch["assertion_failed"]):
            mismatch = dict(
                status="mismatch", endpoint=endpoint, case=case, case_index=index,
                actual=row.get("actual"),
                assertion_failed=failed,
            )
    return mismatch or dict(status="matched", endpoint=endpoint)
