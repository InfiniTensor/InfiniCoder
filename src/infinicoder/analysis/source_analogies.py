"""Small expression alternatives inferred from repeated Python source patterns."""

import ast
from collections import defaultdict
from dataclasses import dataclass

MAX_ALTERNATIVES = 4


@dataclass(frozen=True)
class Alternative:
    line: int
    original: str
    replacement: str
    rule: str
    start: int
    end: int

    def apply(self, source):
        lines = source.splitlines(keepends=True)
        if lines[self.line - 1] != self.original:
            raise ValueError("stale source line")
        lines[self.line - 1] = self.replacement
        return "".join(lines)

    def on_current(self, source, current):
        """Apply only at the original line, preserving edits outside the expression."""
        if source == current:
            return self.apply(source)
        lines = current.splitlines(keepends=True)
        if len(lines) != len(source.splitlines(keepends=True)):
            return None
        line = lines[self.line - 1]
        if line == self.replacement:
            return current
        if line != self.original:
            # Only a different attribute at this exact slot can be replaced.
            raw = self.original.encode()
            left, right = raw[: self.start], raw[self.end :]
            value = line.encode()
            if (
                self.rule != "parallel_format_field"
                or not value.startswith(left)
                or not value.endswith(right)
                or not value[len(left) : len(value) - len(right)].decode().isidentifier()
            ):
                return None
        lines[self.line - 1] = self.replacement
        return "".join(lines)


def _expression_slots(source, changed):
    """Identify single-expression edits without reverting adjacent statements."""
    lines = source.splitlines(keepends=True)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.If) and not isinstance(node.test, ast.BoolOp):
            node = node.test
            kind = "condition"
        elif isinstance(node, ast.Attribute):
            kind = "attribute"
        else:
            continue
        if node.lineno not in changed or node.lineno != node.end_lineno:
            continue
        raw = lines[node.lineno - 1].encode()
        start = (
            node.end_col_offset - len(node.attr.encode())
            if kind == "attribute"
            else node.col_offset
        )
        # Compare boundaries first, without retaining a copy of the line per node.
        yield node.lineno, kind, node.col_offset, start, len(raw) - node.end_col_offset


def regression_reverts(source, current):
    """Group identical field renames as one edit, separate from other changes."""
    before = source.splitlines(keepends=True)
    after = current.splitlines(keepends=True)
    if len(before) != len(after):
        return ()
    changed = {i for i, (a, b) in enumerate(zip(before, after), 1) if a != b}
    if len(changed) > MAX_ALTERNATIVES + 1:
        return ()
    shared = set(_expression_slots(source, changed)).intersection(
        _expression_slots(current, changed)
    )
    eligible = {}
    for line, kind, offset, start, tail in sorted(shared):
        a, b = before[line - 1].encode(), after[line - 1].encode()
        if a[:start] != b[:start] or (tail and a[-tail:] != b[-tail:]):
            continue
        if kind == "attribute":
            eligible[line] = (kind, a[offset : len(a) - tail], b[offset : len(b) - tail])
        else:
            eligible.setdefault(line, (kind, line))
    groups = defaultdict(list)
    for line, key in eligible.items():
        groups[key].append(line)
    return tuple(tuple(group) for group in groups.values())


def recovery_options(source, current, proposals):
    """Preserve the intended change and try undoing one other edit at a time."""
    original = source.splitlines(keepends=True)
    groups = regression_reverts(source, current)
    for candidate, edit in proposals.items():
        if current in proposals and candidate != current:
            continue
        for group in groups:
            reverted = tuple(line for line in group if line != edit.line)
            if not reverted:
                continue
            # Multiple sites may only be undone as part of the exact rename
            # already inferred for the target. Do not undo unrelated batches.
            if len(reverted) > 1 and (candidate != current or edit.line not in group):
                continue
            merged = candidate.splitlines(keepends=True)
            for line in reverted:
                merged[line - 1] = original[line - 1]
            yield "".join(merged), (edit, reverted)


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
            edit = Alternative(node.lineno, line, changed, kind, start, end)
            edits[node.lineno, changed] = edit
            if len(edits) > MAX_ALTERNATIVES:
                return ()
    return tuple(edits[key] for key in sorted(edits))
