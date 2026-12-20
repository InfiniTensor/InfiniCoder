"""Freeze literal public examples before the first edit. Never execute a test file."""

import ast
import json
import re

from infinicoder.execution.workspace_tools import sha256


def _literal(node):
    # Only values whose Python types survive the runner's JSON transport.
    if isinstance(node, ast.List):
        return [_literal(x) for x in node.elts]
    if isinstance(node, ast.Dict):
        keys = [_literal(k) for k in node.keys]
        if not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("ambiguous keys")
        return dict(zip(keys, map(_literal, node.values)))
    if isinstance(node, (ast.Constant, ast.UnaryOp)):
        value = ast.literal_eval(node)
        if type(value) in (type(None), bool, str, int, float):
            return value
    raise ValueError("not a JSON literal")


def _argument(node, slot, case):
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "iter"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.List)
        and "iterator" not in case
    ):
        case["iterator"] = slot
        node = node.args[0]
    return _literal(node)


def _example(node, entry, parameters, signature=None):
    if not isinstance(node, ast.Assert):
        return None
    expr = node.test
    if (
        not isinstance(expr, ast.Compare)
        or len(expr.ops) != 1
        or not isinstance(expr.ops[0], ast.Eq)
    ):
        return None
    call = expr.left
    if not isinstance(call, ast.Call) or ast.unparse(call.func) != entry:
        return None
    try:
        case = dict(expect=_literal(expr.comparators[0]))
        case["args"] = [_argument(arg, i, case) for i, arg in enumerate(call.args)]
        kwargs = {kw.arg: _argument(kw.value, kw.arg, case) for kw in call.keywords}
        if None in kwargs or len(kwargs) != len(call.keywords):
            return None
        # Only an explicit preservation contract restricts the public examples
        # to calls supported by the original function.
        if signature is not None:
            signature.bind(*call.args, **kwargs)
        elif parameters is not None:
            names, minimum = parameters
            if kwargs or not minimum <= len(call.args) <= len(names):
                return None
        if kwargs:
            case["kwargs"] = kwargs
        if len(json.dumps(case, allow_nan=False)) <= 1024:
            return case
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def _public_tests(source, entry):
    """Only flat tests importing the exact entry and containing literal assertions."""
    tree = ast.parse(source)
    module, _, symbol = entry.rpartition(".")
    imports = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and not node.level and node.module == module:
            imports.extend(a.asname or symbol for a in node.names if a.name == symbol)
        elif isinstance(node, ast.Import):
            imports.extend(
                (a.asname or module) + "." + symbol for a in node.names if a.name == module
            )
        elif not isinstance(node, (ast.FunctionDef, ast.Expr)):
            return
    if len(imports) != 1:
        return
    for fn in tree.body:
        if (
            isinstance(fn, ast.FunctionDef)
            and fn.name.startswith("test_")
            and not fn.decorator_list
            and not (
                fn.args.args
                or fn.args.posonlyargs
                or fn.args.kwonlyargs
                or fn.args.kwarg
                or fn.args.vararg
            )
            and all(isinstance(x, ast.Assert) for x in fn.body)
        ):
            for node in fn.body:
                yield node, imports[0]


def public_examples(task, entry, parameters, read, *, signature=None):
    """Use explicit task assertions and tests designated by a public tests line."""
    seen = {}
    origins = {}

    def add(node, name, source, line):
        case = _example(node, name, parameters, signature)
        if case is None:
            return
        # Input iteration order is observable, even for nested dictionaries.
        key = json.dumps([case["args"], case.get("kwargs"), case.get("iterator")])
        if key in seen and json.dumps(seen[key]["expect"], sort_keys=True) != json.dumps(
            case["expect"], sort_keys=True
        ):
            raise ValueError("conflicting public examples")
        seen[key] = case
        origins[key] = dict(source=source, line=line)

    paths = []
    for number, text in enumerate(task.splitlines(), 1):
        text = text.strip()
        if text.startswith("assert "):
            statements = ast.parse(text).body
            if len(statements) == 1:
                add(statements[0], entry, "task", number)
        path = re.fullmatch(r"Public tests?:\s*(tests/(?:\w+/)*test_\w+\.py)", text)
        if path and path[1] not in paths:
            paths.append(path[1])
    hashes = {}
    for path in paths[:2]:
        raw = read(path)
        if len(raw) > 32768:
            continue
        hashes[path] = sha256(raw)
        for node, name in _public_tests(raw, entry):
            add(node, name, path, node.lineno)
    keys = list(seen)[:4]
    return [seen[k] for k in keys], [origins[k] for k in keys], hashes
