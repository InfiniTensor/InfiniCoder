"""Read-only, bounded execution of public examples as data."""

import json
import math
import time

from infinicoder.execution.workspace_tools import run_process


# Static runner. All proposed values travel as JSON data in a separate argv slot.
_RUN = """
import importlib, json, sys
fn = getattr(importlib.import_module(sys.argv[1]), sys.argv[2])
for case in json.loads(sys.argv[3]):
    args = case['args']
    if 'iterator' in case:
        i = case['iterator']
        args[i] = iter(args[i])
    try:
        value = fn(*args)
    except Exception as exc:
        row = {'raises': type(exc).__name__}
    else:
        row = {'expect': value}
    print(json.dumps(row, allow_nan=False))
"""


def _equal(actual, expected):
    if type(actual) in (float, int) and type(expected) in (float, int):
        if type(actual) is type(expected) is int:
            return actual == expected
        return math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8)
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(_equal(x, y) for x, y in zip(actual, expected))
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            _equal(actual[k], expected[k]) for k in actual
        )
    return actual == expected


def check_endpoint(execution, root, endpoint, cases, deadline):
    """Use the original CPU namespace with the project mounted read-only."""
    module, name = endpoint.rsplit(".", 1)
    inputs = [{k: v for k, v in c.items() if k in ("args", "iterator")} for c in cases]
    command = ["python", "-B", "-c", _RUN, module, name, json.dumps(inputs)]
    argv = execution.builder(root, command)
    mounts = [i for i, arg in enumerate(argv) if arg == "--bind"]
    if len(mounts) != 1 or argv[mounts[0] + 1 : mounts[0] + 3] != [str(root), "/workspace"]:
        raise ValueError("unexpected CPU workspace mount")
    argv[mounts[0]] = "--ro-bind"
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    result = run_process(argv, root, min(3, remaining), 4096, spool_cap=16384)
    lines = result.output.splitlines()
    if result.timed_out or result.exit_code or len(lines) != len(cases):
        return {"status": "unavailable", "endpoint": endpoint}
    for case, line in zip(cases, lines):
        actual = json.loads(line)
        expected = {k: v for k, v in case.items() if k in ("expect", "raises")}
        if not _equal(actual, expected):
            return dict(status="mismatch", endpoint=endpoint, case=case, actual=actual)
    return dict(status="matched", endpoint=endpoint)
