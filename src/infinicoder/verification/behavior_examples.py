"""Read-only, bounded execution of public examples as data."""

import json
import time

from infinicoder.execution.workspace_tools import run_process


# Static runner. All proposed values travel as JSON data in a separate argv slot.
_RUN = """
import copy, importlib, json, operator, sys

fn = getattr(importlib.import_module(sys.argv[1]), sys.argv[2])
for case in json.loads(sys.argv[3]):
    args = case['args']
    kwargs = case.get('kwargs', {})
    before = copy.deepcopy((args, kwargs))
    if 'iterator' in case:
        i = case['iterator']
        args[i] = iter(args[i])
        initial = operator.length_hint(args[i])
    try:
        value = fn(*args, **kwargs)
    except MemoryError:
        raise
    except Exception as exc:
        row = {'raises': type(exc).__name__}
        matched = False
    else:
        row = {}
        expected = case['metrics']
        for metric in expected:
            if metric == 'expect':
                row[metric] = value
            elif metric == 'length':
                row[metric] = len(value) if hasattr(value, '__len__') else sum(1 for _ in value)
            elif metric == 'reads':
                row[metric] = initial - operator.length_hint(args[case['iterator']])
            elif metric == 'mutated':
                row[metric] = before != (args, kwargs)
            elif metric == 'aliases_input':
                row[metric] = any(value is a for a in (*args, *kwargs.values()))
        # Compare before JSON can coerce tuples to lists or change mapping keys.
        matched = all(bool(row[key] == wanted) for key, wanted in expected.items())
    actual = {} if matched else row
    try:
        text = json.dumps(actual, allow_nan=False)
        if len(text) > 768 or isinstance(actual.get("expect"), tuple):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        actual = {k: repr(v)[:160] for k, v in row.items()}
    print(json.dumps({'matched': matched, 'actual': actual}))
"""


def check_endpoint(execution, root, endpoint, cases, deadline):
    """Use the original CPU namespace with the project mounted read-only."""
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
    argv[mounts[0]] = "--ro-bind"
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    result = run_process(
        execution.command_argv(argv), root, min(3, remaining), 4096, spool_cap=16384
    )
    lines = result.output.splitlines()
    if result.timed_out or result.exit_code or len(lines) != len(cases):
        return {"status": "unavailable", "endpoint": endpoint}
    for case, line in zip(cases, lines):
        row = json.loads(line)
        if not isinstance(row, dict) or type(row.get("matched")) is not bool:
            return dict(status="unavailable", endpoint=endpoint)
        if not row["matched"]:
            return dict(status="mismatch", endpoint=endpoint, case=case, actual=row.get("actual"))
    return dict(status="matched", endpoint=endpoint)
