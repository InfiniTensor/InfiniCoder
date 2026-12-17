"""Small data-only examples proposed from a public Python function contract."""

import json
import math
import re
import time

from infinicoder.execution.workspace_tools import run_process


_PROMPT = """Derive up to four tiny input/output examples from the public request.
Return ONLY a JSON array. Each example uses positional "args" and exactly one of
"expect" (JSON value) or "raises" (exception class name). Include a discriminating
normal case, an edge case, and, if specified, an invalid case. For one-shot input
add "iterator":0 to pass argument zero as an iterator. Use exact simple numbers.
Do not guess unspecified behavior, execute commands, or write code. Use [] if
the function cannot be exercised with plain data."""


def examples_from_task(task, auxiliary, deadline, parameters):
    names, minimum = parameters
    schema = (
        f"\nPositional arguments in order: {', '.join(names)}. "
        f"Supply {minimum} to {len(names)} items in args. Each item is one argument. "
        "Use expect for the return value itself, without an extra enclosing list."
    )
    response = auxiliary.query_once(
        [dict(role="system", content=_PROMPT + schema), dict(role="user", content=task)],
        output_tokens=min(512, auxiliary.request.model_profile.output_reserve),
        absolute_deadline=min(deadline, time.monotonic() + 45),
    )
    return [
        case
        for case in parse_examples(response["content"])
        if minimum <= len(case["args"]) <= len(names)
    ]


def parse_examples(text):
    """Reject malformed or contradictory examples without changing the main protocol."""
    if not isinstance(text, str):
        return []
    text = text.strip()
    if text.startswith("```"):
        text = text.removeprefix("```").removeprefix("json").removesuffix("```").strip()
    if len(text) > 4096:
        return []
    rows = json.loads(text)
    if not isinstance(rows, list) or len(rows) > 4:
        return []
    seen = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() - {"args", "expect", "raises", "iterator"}:
            return []
        args = row.get("args")
        if not isinstance(args, list) or len(args) > 12:
            return []
        if ("expect" in row) == ("raises" in row):
            return []
        if "raises" in row and not (
            isinstance(row["raises"], str) and re.fullmatch(r"[A-Za-z_]\w{0,63}", row["raises"])
        ):
            return []
        if "iterator" in row:
            i = row["iterator"]
            if type(i) is not int or not 0 <= i < len(args) or not isinstance(args[i], list):
                return []
        key = json.dumps([args, row.get("iterator")], sort_keys=True, allow_nan=False)
        if key in seen and seen[key] != row:
            return []
        seen[key] = row
    json.dumps(rows, allow_nan=False)
    return list(seen.values())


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
