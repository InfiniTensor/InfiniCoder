"""Small expression alternatives inferred from repeated Python source patterns."""

import ast
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Alternative:
    line: int
    original: str
    replacement: str
    rule: str

    def apply(self, source):
        lines = source.splitlines(keepends=True)
        if lines[self.line - 1] != self.original:
            raise ValueError("stale source line")
        lines[self.line - 1] = self.replacement
        return "".join(lines)


def _slice_operand(target):
    if not isinstance(target, ast.Subscript):
        return None
    axes = target.slice.elts if isinstance(target.slice, ast.Tuple) else [target.slice]
    if not all(isinstance(axis, ast.Slice) for axis in axes):
        return None
    bounds = list(ast.walk(target.slice))
    names = {node.id for node in bounds if isinstance(node, ast.Name)}
    if len(names) == 1 and any(isinstance(node, ast.Attribute) for node in bounds):
        return len(axes), names.pop()


def _local_statements(function):
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            yield node
        pending.extend(ast.iter_child_nodes(node))


def _slice_writes(function):
    """Infer a copy from a sibling write whose bounds refer to its own input."""
    copies = set()
    fills = []
    for statement in _local_statements(function):
        operand = _slice_operand(statement.targets[0])
        if operand is None:
            continue
        rank, name = operand
        value = statement.value
        if isinstance(value, ast.Name) and name == value.id:
            copies.add((rank, name))
        elif isinstance(value, ast.Constant) and type(value.value) in (int, float, bool):
            fills.append((rank, name, value))
    for rank, name, value in fills:
        if any(size == rank and peer != name for size, peer in copies):
            yield value, name, "sibling_slice_copy"


def _format_fields(nodes):
    """Transfer a field between equal format strings at the same argument position."""
    groups = defaultdict(list)
    for node in nodes:
        if not (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mod)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
            and isinstance(node.right, ast.Tuple)
        ):
            continue
        args = node.right.elts
        for index, arg in enumerate(args):
            if isinstance(arg, ast.Attribute):
                groups[node.left.value, len(args), index].append(arg)
    for group in groups.values():
        names = {item.attr for item in group}
        if len(names) == 2:
            for item in group:
                (other,) = names - {item.attr}
                yield item, other, "parallel_format_field"


def alternatives(source):
    """Return all supported edits or abstain if a complete search would be too costly."""
    if len(source.encode()) > 128_000 or "\r" in source.replace("\r\n", ""):
        return ()
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    lines = source.splitlines(keepends=True)
    if len(nodes) > 12_000 or len(lines) != source.count("\n") + int(not source.endswith("\n")):
        return ()
    edits = {}
    rules = [_format_fields(nodes)]
    rules.extend(
        _slice_writes(node)
        for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    for rule in rules:
        for node, replacement, kind in rule:
            if node.lineno != node.end_lineno:
                continue
            line = lines[node.lineno - 1]
            raw = line.encode()
            end = node.end_col_offset
            start = (
                end - len(node.attr.encode())
                if isinstance(node, ast.Attribute)
                else node.col_offset
            )
            if isinstance(node, ast.Attribute) and raw[start:end] != node.attr.encode():
                continue
            changed = (raw[:start] + replacement.encode() + raw[end:]).decode()
            edit = Alternative(node.lineno, line, changed, kind)
            edits[node.lineno, changed] = edit
            if len(edits) > 4:
                return ()
    return tuple(edits[key] for key in sorted(edits))
