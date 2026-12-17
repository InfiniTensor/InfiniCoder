"""Read-only, bounded execution of public examples as data."""

import json
import math
import time

from infinicoder.execution.workspace_tools import run_process


# Static runner. All proposed values travel as JSON data in a separate argv slot.
_RUN = """
import copy, importlib, json, sys

class SinglePass:
    def __init__(self, values):
        self.source = iter(values)
        self.reads = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.reads += 1
        return next(self.source)

fn = getattr(importlib.import_module(sys.argv[1]), sys.argv[2])
for case in json.loads(sys.argv[3]):
    args = case['args']
    before = copy.deepcopy(args)
    if 'iterator' in case:
        i = case['iterator']
        args[i] = SinglePass(args[i])
    try:
        value = fn(*args)
    except MemoryError:
        raise
    except Exception as exc:
        row = {'raises': type(exc).__name__}
    else:
        row = {}
        for metric in case['metrics']:
            if metric == 'expect':
                row[metric] = value
            elif metric == 'length':
                row[metric] = len(value) if hasattr(value, '__len__') else sum(1 for _ in value)
            elif metric == 'reads':
                row[metric] = args[case['iterator']].reads
            elif metric == 'mutated':
                row[metric] = before != args
            elif metric == 'aliases_input':
                row[metric] = any(value is a for a in args)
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
    inputs = []
    for case in cases:
        data = {k: case[k] for k in ("args", "iterator") if k in case}
        data["metrics"] = [k for k in case if k not in data]
        inputs.append(data)
    command = ["python", "-B", "-c", _RUN, module, name, json.dumps(inputs)]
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
        actual = json.loads(line)
        expected = {k: v for k, v in case.items() if k not in ("args", "iterator")}
        if not _equal(actual, expected):
            return dict(status="mismatch", endpoint=endpoint, case=case, actual=actual)
    return dict(status="matched", endpoint=endpoint)
