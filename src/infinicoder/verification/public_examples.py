"""Freeze literal public examples before the first edit. Never execute a test file."""

import ast
import json
import re
import tokenize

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
    ):
        previous = case.get("iterator")
        if previous is None:
            case["iterator"] = slot
        elif isinstance(previous, list):
            previous.append(slot)
        else:
            case["iterator"] = [previous, slot]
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


def _public_tests(tree, entry, omissions):
    """Only flat tests importing the exact entry and containing literal assertions."""
    module, _, symbol = entry.rpartition(".")
    imports = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # The probe imports just the endpoint. Even an unused second
            # import can initialize application state or shadow a builtin.
            for alias in node.names:
                binding = alias.asname or alias.name.split(".")[0]
                if binding == "iter":
                    omissions.add("shadowed_builtin")
                if isinstance(node, ast.Import) and alias.name == module:
                    imports.append((alias.asname or module) + "." + symbol)
                elif (
                    isinstance(node, ast.ImportFrom) and not node.level
                    and node.module == module and alias.name == symbol
                ):
                    imports.append(alias.asname or symbol)
                else:
                    omissions.add("external_test_setup")
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        elif not isinstance(node, ast.FunctionDef):
            omissions.add("unsupported_test_module")
            return
    if len(imports) != 1:
        return
    # Separate tests can have independent fixture lifetimes or shadow names.
    if sum(isinstance(node, ast.FunctionDef) for node in tree.body) > 1:
        omissions.add("multiple_test_scopes")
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
        elif isinstance(fn, ast.FunctionDef):
            # Setup hooks, fixtures and exception tests may have no Assert nodes.
            omissions.add("unsupported_test_body")


def _task_statements(task, omissions):
    """Keep Python continuations together, including setup between prose and assertions."""
    lines = task.splitlines(keepends=True)
    start = 0
    while start < len(lines):
        # Start a fresh tokenizer for each logical line. A stray apostrophe
        # in prose must not rewrite a literal or consume the next assertion.
        end = start + 1
        line = lines[start].strip()
        if not line.startswith("#") and (line.endswith("\\") or any(c in line for c in "([{")):
            source = iter(lines[start:])
            try:
                for token in tokenize.generate_tokens(lambda: next(source, "")):
                    if token.type == tokenize.ERRORTOKEN and not token.string.isspace():
                        break
                    if token.type == tokenize.NEWLINE:
                        end = start + token.end[0]
                        break
            except (tokenize.TokenError, IndentationError):
                if re.match(r"(?:assert\b|[\w.]+\s*\()", line):
                    omissions.add("incomplete_statement")
        yield start + 1, "".join(lines[start:end])
        start = end


def public_examples(task, entry, parameters, read, *, signature=None, omissions=None):
    """Use explicit task assertions and tests designated by a public tests line."""
    cases = []
    origins = []
    hashes = {}
    if omissions is None:
        omissions = set()

    def add(node, name, source, line):
        case = _example(node, name, parameters, signature)
        if case is None:
            omissions.add("unsupported_assertion")
            return
        # Identical calls may observe or change state. Count every occurrence.
        if len(cases) >= 4:
            omissions.add("case_limit")
            return
        cases.append(case)
        origins.append(dict(source=source, line=line))

    # Inline code in prose is not a replayable step. Include other calls
    # on the same module, e.g. reset(), which can also change the result.
    owner, _, symbol = entry.rpartition(".")
    endpoint = re.escape(symbol)
    if owner:
        endpoint += "|" + re.escape(owner) + r"\s*\.\s*\w+"
    setup_call = re.compile(rf"\b(?:{endpoint})\s*\(")
    files = 0
    interrupted = False
    for number, statement in _task_statements(task, omissions):
        text = statement.strip()
        if not text:
            continue
        if re.match(r"assert\b", text):
            if statement[:1].isspace():
                omissions.add("nested_assertion")
            if interrupted:
                # Skipping intervening setup, calls or separate example blocks
                # would invent a new stateful test sequence.
                omissions.add("interrupted_sequence")
            try:
                statements = ast.parse(text).body
            except SyntaxError:
                omissions.add("unsupported_assertion")
                continue
            if len(statements) == 1:
                add(statements[0], entry, "task", number)
            else:
                omissions.add("compound_assertion")
            continue
        interrupted = bool(cases)
        # Setup/teardown surrounding the assertions is not executable evidence.
        # Never evaluate arbitrary code from a task description.
        try:
            statements = ast.parse(text).body
        except SyntaxError:
            if "\n" in text:
                omissions.add("incomplete_statement")
            statements = ()
        if re.match(
            r"(?:async\s+)?(?:for|while|if|elif|else|try|except|with|def|class|match|case)\b.*:", text
        ) or any(
            not isinstance(stmt, ast.Expr) or any(isinstance(n, ast.Call) for n in ast.walk(stmt))
            for stmt in statements
        ):
            omissions.add("unsupported_test_statement")
        if setup_call.search(text) or re.search(r"\b(?:assert|raises|assertRaises)\b", text):
            omissions.add("unsupported_test_statement")
        if not re.match(r"Public tests?\s*:", text, re.I):
            continue
        match = re.fullmatch(r"(?i:Public tests?)\s*:\s*(tests/(?:\w+/)*test_\w+\.py)", text)
        if not match:
            omissions.add("unsupported_test_path")
            continue
        files += 1
        if files > 2:
            omissions.add("file_limit")
            continue
        path = match[1]
        raw = read(path)
        if len(raw) > 32768:
            omissions.add("file_size")
            continue
        hashes[path] = sha256(raw)
        tree = ast.parse(raw)
        examples = list(_public_tests(tree, entry, omissions))
        if not examples or len(examples) != sum(
            isinstance(node, ast.Assert) for node in ast.walk(tree)
        ):
            omissions.add("partial_test_file")
        for node, name in examples:
            add(node, name, path, node.lineno)
    if files > 1 or len({row["source"] for row in origins}) > 1:
        omissions.add("multiple_test_scopes")
    return cases, origins, hashes
