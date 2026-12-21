"""Conservative resolution of public Python names through import re-exports.

No imports execute. Conditional, wildcard and rebound aliases are not guessed;
multiple source roots remain ambiguous. Every hop carries a source location.
"""

import ast
import hashlib
import io
from inspect import Parameter, Signature
import re
import tokenize


def module_names(path, paths):
    """Static source-root candidates, without changing sys.path or importing."""
    if not path.endswith(".py"):
        return set()
    bits = path[:-3].split("/")
    names = {".".join(bits)}
    if bits[0] in ("src", "python") and len(bits) > 1:
        names.add(".".join(bits[1:]))
    # A nonstandard outer source directory can contain a regular package.
    # Follow its contiguous __init__.py ancestors to the top package marker.
    start = len(bits) - 1
    while start > 0 and "/".join(bits[:start]) + "/__init__.py" in paths:
        start -= 1
    if start < len(bits) - 1:
        names.add(".".join(bits[start:]))
    return {name[:-9] if name.endswith(".__init__") else name for name in names}


def _absolute(path, name):
    if not name.startswith("."):
        return name
    level = len(name) - len(name.lstrip("."))
    parent = path.removesuffix(".py").replace("/", ".").split(".")[:-1]
    if level > len(parent):
        return None
    return ".".join(parent[: len(parent) - level + 1] + [name.lstrip(".")])


def _bindings(source, path):
    tree = ast.parse(source)
    aliases = {}
    uncertain = set()

    class Bindings(ast.NodeVisitor):
        def visit_Name(self, node):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                uncertain.add(node.id)

        def visit_FunctionDef(self, node):
            uncertain.add(node.name)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, node):
            uncertain.add(node.name)

        def visit_Import(self, node):
            uncertain.update(a.asname or a.name.split(".")[0] for a in node.names)

        def visit_ImportFrom(self, node):
            uncertain.update(a.asname or a.name for a in node.names)

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                return {}
            for item in node.names:
                if isinstance(node, ast.Import):
                    bound = item.asname or item.name.split(".")[0]
                    target = item.name if item.asname else bound
                else:
                    bound = item.asname or item.name
                    module = "." * node.level + (node.module or "")
                    target = _absolute(path, module + ("." if node.module else "") + item.name)
                if bound in aliases:
                    uncertain.add(bound)
                aliases[bound] = dict(target=target, line=node.lineno, end=node.end_lineno)
        else:
            Bindings().visit(node)
    return {
        name: fact for name, fact in aliases.items() if name not in uncertain and fact["target"]
    }


def _resolve_exports(index, name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", name):
        raise ValueError("expected a dotted Python public name")
    revision = index.revision()
    cache = getattr(index, "_qualified_modules", None)
    if cache is None or cache[0] != revision:
        modules = {}
        paths = {
            row["path"] for row in index.db.execute("SELECT path FROM files WHERE path LIKE '%.py'")
        }
        for path in sorted(paths):
            for key in module_names(path, paths):
                modules.setdefault(key, []).append(path)
        cache = (revision, modules)
        index._qualified_modules = cache
    modules = cache[1]
    answers = []
    unknown = []

    def walk(qualified, chain, seen):
        if qualified in seen or len(chain) >= 16:
            unknown.append("cycle or depth bound")
            return
        seen = seen | {qualified}
        bits = qualified.split(".")
        # Use the longest actual module prefix; do not guess missing packages.
        for cut in range(len(bits) - 1, 0, -1):
            paths = modules.get(".".join(bits[:cut]), [])
            if not paths:
                continue
            if len(paths) > 8:
                unknown.append("module alternatives truncated")
            attribute = ".".join(bits[cut:])
            first, *rest = attribute.split(".")
            for path in paths[:8]:
                file = index.db.execute(
                    "SELECT hash,source FROM files WHERE path=?", (path,)
                ).fetchone()
                actual = index.root / path
                if (
                    not actual.is_file()
                    or hashlib.sha256(actual.read_bytes()).hexdigest() != file["hash"]
                ):
                    unknown.append("source changed;refresh index")
                    continue
                symbol = path + "::" + attribute
                row = index.db.execute(
                    "SELECT id,line,end FROM symbols WHERE id=?", (symbol,)
                ).fetchone()
                if row:
                    answers.append(
                        dict(
                            symbol=symbol,
                            chain=chain
                            + [
                                dict(
                                    path=path,
                                    line=row["line"],
                                    end=row["end"],
                                    source_sha256=file["hash"],
                                    kind="declaration",
                                )
                            ],
                            confidence="static_candidate",
                        )
                    )
                    continue
                try:
                    alias = _bindings(file["source"], path).get(first)
                except SyntaxError:
                    alias = None
                if not alias:
                    unknown.append("unresolved,conditional or rebound export")
                    continue
                target = alias["target"] + ("." + ".".join(rest) if rest else "")
                fact = dict(
                    path=path,
                    line=alias["line"],
                    end=alias["end"],
                    source_sha256=file["hash"],
                    kind="import_alias",
                    binding=first,
                    target=target,
                )
                walk(target, chain + [fact], seen)
            return
        unknown.append("module not indexed")

    walk(name, [], set())
    unique = {a["symbol"]: a for a in answers}
    # An incomplete alternative import root can also hide a different target.
    status = (
        "unique"
        if len(unique) == 1 and not unknown
        else "ambiguous"
        if len(unique) > 1 or unique and unknown
        else "unresolved"
    )
    return dict(
        query=name,
        revision=revision,
        status=status,
        resolutions=list(unique.values()),
        unknown=sorted(set(unknown)),
        limitations=[
            "static candidates only;runtime import hooks,star/conditional imports and dynamic attribute access are not resolved"
        ],
    )


def _stable_function(tree, qualname):
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == qualname]
    if len(selected) != 1:
        return None
    function = selected[0]
    return function if _unique_binding(tree, qualname, function) else None


def _unique_binding(tree, qualname, definition):
    # Reassignments/conditional definitions of the function's global binding
    # invalidate the otherwise simple-looking forwarding declaration.
    class Rebindings(ast.NodeVisitor):
        rebound = False

        def visit_Name(self, node):
            if node.id == qualname and isinstance(node.ctx, (ast.Store, ast.Del)):
                self.rebound = True

        def visit_FunctionDef(self, node):
            if node.name == qualname:
                self.rebound = True

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef

        def visit_Import(self, node):
            if any((a.asname or a.name.split(".")[0]) == qualname for a in node.names):
                self.rebound = True

        def visit_ImportFrom(self, node):
            if any((a.asname or a.name) == qualname or a.name == "*" for a in node.names):
                self.rebound = True

    check = Rebindings()
    for node in tree.body:
        if node is not definition:
            check.visit(node)
    return not check.rebound


def _default_key(tree, function, value):
    """Only literal defaults and unambiguous module constants can be frozen."""
    if value is None:
        return Parameter.empty
    if isinstance(value, ast.Name):
        for stmt in tree.body:
            if stmt is function:
                break
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                target = stmt.target
            else:
                continue
            if isinstance(target, ast.Name) and target.id == value.id and _unique_binding(tree, value.id, stmt):
                # A unique binding does not preclude mutating its contents.
                if any(isinstance(n, (ast.List, ast.Dict, ast.Set, ast.Call)) for n in ast.walk(stmt.value)):
                    raise ValueError("mutable default binding")
                value = stmt.value
                break
    # Never evaluate code or compare two unresolved default expressions by name.
    ast.literal_eval(value)
    return ast.dump(value)


def public_signature(chain, read):
    """Skip re-exports, then freeze the first callable without evaluating defaults."""
    for path, name, _ in chain:
        tree = ast.parse(read(path))
        node = _stable_function(tree, name)
        if node is None:
            continue
        args = node.args
        if node.decorator_list or args.vararg:
            return None
        positional = args.posonlyargs + args.args
        names = [a.arg for a in positional + args.kwonlyargs]
        if len(names) > 12 or sum(map(len, names)) > 300:
            return None
        defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
        kinds = (
            [Parameter.POSITIONAL_ONLY] * len(args.posonlyargs)
            + [Parameter.POSITIONAL_OR_KEYWORD] * len(args.args)
            + [Parameter.KEYWORD_ONLY] * len(args.kwonlyargs)
        )
        try:
            parameters = [
                Parameter(key, kind, default=_default_key(tree, node, value))
                for key, kind, value in zip(names, kinds, defaults + args.kw_defaults)
            ]
        except (ValueError, TypeError, RecursionError):
            return None
        if args.kwarg:
            parameters.append(Parameter(args.kwarg.arg, Parameter.VAR_KEYWORD))
        return Signature(parameters)
    return None


def _forward_target(source, path, qualname):
    """Recognize an exact, unconditional top-level argument-forwarding call."""
    tree = ast.parse(source)
    function = _stable_function(tree, qualname)
    if function is None:
        return None
    args = function.args
    if function.decorator_list or args.vararg or args.kwarg:
        return None
    body = [
        n
        for n in function.body
        if not (
            isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
        )
    ]
    if (
        len(body) != 1
        or not isinstance(body[0], ast.Return)
        or not isinstance(body[0].value, ast.Call)
    ):
        return None
    call = body[0].value
    positional = [a.arg for a in [*args.posonlyargs, *args.args]]
    keyword = [a.arg for a in args.kwonlyargs]
    if [n.id if isinstance(n, ast.Name) else None for n in call.args] != positional:
        return None
    if [(n.arg, n.value.id if isinstance(n.value, ast.Name) else None) for n in call.keywords] != [
        (a, a) for a in keyword
    ]:
        return None
    callee = ast.unparse(call.func)
    if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", callee):
        return None
    first, *rest = callee.split(".")
    if first in positional + keyword:
        return None  # runtime callback parameter
    alias = _bindings(source, path).get(first)
    if alias:
        target = alias["target"] + ("." + ".".join(rest) if rest else "")
    elif not rest and any(isinstance(n, ast.FunctionDef) and n.name == first for n in tree.body):
        # Use the exact indexed source-root path,not an inferred sys.path.
        target = path.removesuffix(".py").replace("/", ".") + "." + first
    else:
        return None
    return dict(
        target=target,
        line=body[0].lineno,
        end=body[0].end_lineno,
        kind="identity_argument_forwarder",
        binding=callee,
    )


def forwarding_chain(name, read_source, *, stop_at=None):
    """Trace a simple dotted entry against current, caller-readable Python files.

    This small on-demand view deliberately ignores alternate import roots and
    dynamic imports. Return no advice on ambiguous bindings or incomplete reads.
    """
    chain = []
    seen = set()
    for _ in range(24):
        if name in seen or len(name) > 256 or not re.fullmatch(r"\w+(?:\.\w+)+", name):
            return ()
        seen.add(name)
        module, _, symbol = name.rpartition(".")
        path = module.replace(".", "/") + ".py"
        try:
            raw = read_source(path)
            if len(raw) > 65536:
                return ()
            source = raw.decode("utf-8-sig")
            tree = ast.parse(source)
            function = _stable_function(tree, symbol)
            if function and function.decorator_list:
                return ()
            if function and stop_at == (path, symbol):
                # The scoped function is the edit boundary even if it calls
                # a dependency whose source is outside the project.
                chain.append((path, symbol, hashlib.sha256(raw).hexdigest()))
                return tuple(chain)
            hop = (
                _forward_target(source, path, symbol)
                if function
                else _bindings(source, path).get(symbol)
            )
        except (OSError, ValueError, SyntaxError, RecursionError, OverflowError):
            return ()
        chain.append((path, symbol, hashlib.sha256(raw).hexdigest()))
        if hop is None:
            return tuple(chain) if function else ()
        name = hop["target"]
    return ()


def resolve(index, name, follow_forwarders=False):
    if type(follow_forwarders) is not bool:
        raise ValueError("follow_forwarders must be bool")
    result = _resolve_exports(index, name)
    if not follow_forwarders or result["status"] != "unique":
        return result
    resolution = result["resolutions"][0]
    result["entry_symbol"] = resolution["symbol"]
    seen = set()
    for depth in range(32):
        symbol = resolution["symbol"]
        if symbol in seen:
            result["status"] = "unresolved"
            result["unknown"].append("forwarding cycle")
            break
        seen.add(symbol)
        path, qualname = symbol.split("::", 1)
        file = index.db.execute("SELECT hash,source FROM files WHERE path=?", (path,)).fetchone()
        actual = index.root / path
        if (
            not file
            or not actual.is_file()
            or hashlib.sha256(actual.read_bytes()).hexdigest() != file["hash"]
        ):
            result["status"] = "unresolved"
            result["unknown"].append("forwarding source changed;refresh index")
            break
        try:
            tree = ast.parse(file["source"])
            if (
                "." not in qualname
                and any(
                    isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == qualname
                    for n in ast.walk(tree)
                )
                and _stable_function(tree, qualname) is None
            ):
                result["status"] = "unresolved"
                result["unknown"].append("conditional or rebound function declaration")
                break
            forward = _forward_target(file["source"], path, qualname)
        except SyntaxError:
            forward = None
        if not forward:
            result["terminal_reason"] = "not a proven identity argument forwarder"
            break
        target = _resolve_exports(index, forward["target"])
        if target["status"] != "unique":
            result["status"] = "unresolved"
            result["unknown"].extend(target["unknown"] or ["ambiguous forwarded target"])
            break
        leaf = target["resolutions"][0]
        fact = dict(path=path, source_sha256=file["hash"], **forward)
        resolution = dict(leaf, chain=[*resolution["chain"], fact, *leaf["chain"]])
        result["resolutions"] = [resolution]
    else:
        result["status"] = "unresolved"
        result["unknown"].append("forwarding depth bound32")
    result["forwarding_steps"] = sum(
        hop["kind"] == "identity_argument_forwarder" for hop in resolution["chain"]
    )
    result["limitations"].append(
        "only exact top-level argument forwarding is followed;decorators,callbacks,transformed arguments and extra effects are not expanded"
    )
    return result


def anchors(index, query):
    names = list(dict.fromkeys(re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", query)))[:12]
    return [resolve(index, name, follow_forwarders=True) for name in names]


def function_scope(raw, name):
    """Fingerprint a Python body and preserve source outside it, including comments."""
    current = ast.parse(raw)
    for component in name.split("."):
        matches = [
            n for n in current.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and n.name == component
        ]
        if len(matches) != 1:
            raise ValueError("ambiguous scope")
        current = matches[0]
    if isinstance(current, ast.ClassDef):
        raise ValueError("not a function")
    # AST statements omit comments and start after any decorators. Locate
    # the suite separator in tokens, retaining the exact signature bytes.
    # Token columns and AST offsets refer to decoded text. Work in that
    # coordinate system and bind the original encoding prefix separately.
    text = raw.decode("utf-8-sig")
    encoding_prefix = raw[:len(raw) - len(text.encode())]
    lines = text.encode().splitlines(keepends=True)
    depth = 0
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.start[0] < current.lineno or token.type != tokenize.OP:
            continue
        if token.string in "([{":
            depth += 1
        elif token.string in ")]}":
            depth -= 1
        elif token.string == ":" and depth == 0:
            row, col = token.end
            offset = len(token.line[:col].encode())
            if current.returns and (row, offset) <= (
                current.returns.end_lineno, current.returns.end_col_offset
            ):
                continue
            prefix = encoding_prefix + b"".join(lines[:row - 1]) + lines[row - 1][:offset]
            break
    else:
        raise ValueError("missing suite separator")

    # Trailing comments indented inside the suite belong to the body.
    # A dedented comment is outside even though tokenize delays DEDENT.
    end = current.end_lineno
    header = lines[current.lineno - 1].expandtabs()
    indent = len(header) - len(header.lstrip())
    for i in range(end, len(lines)):
        line = lines[i].expandtabs()
        if not line.strip():
            continue
        if not line.lstrip().startswith(b"#") or len(line) - len(line.lstrip()) <= indent:
            break
        end = i + 1
    suffix = b"".join(lines[end:])
    body = ast.dump(ast.Module(body=current.body, type_ignores=[]))
    return hashlib.sha256(body.encode()).hexdigest(), hashlib.sha256(prefix.rstrip() + b"\0" + suffix).hexdigest()
