"""Bounded development feedback for an unambiguous public Python edit."""

import ast
import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass

from infinicoder.analysis.qualified_symbols import forwarding_chain
from infinicoder.execution.native_cpu import CpuExecution
from infinicoder.execution.native_delivery import source_bytes
from infinicoder.execution.workspace_tools import Workspace, sha256
from infinicoder.verification.behavior_examples import check_endpoint
from infinicoder.verification.input_semantics import add_invariants
from infinicoder.verification.public_examples import public_examples


@dataclass(frozen=True)
class BehaviorTarget:
    chain: tuple
    entry: str | None
    scope: tuple | None = None
    parameters: tuple | None = None
    shared_module: str | None = None

    @property
    def path(self):
        return self.chain[-1][0]

    @property
    def implementation(self):
        return self.path[:-3].replace("/", ".") + "." + self.chain[-1][1]

    def changed_forwarders(self, root):
        changed = []
        for path, _, digest in self.chain[:-1]:
            if path in changed:
                continue
            raw = source_bytes(root, path)
            if path == self.path:
                # The implementation body shares the forwarding module.
                if _function_scope(raw, self.chain[-1][1])[1] != self.shared_module:
                    changed.append(path)
            elif sha256(raw) != digest:
                changed.append(path)
        return changed


def _function_scope(raw, name):
    """Separate the named body from its signature and the rest of the module."""
    tree = current = ast.parse(raw)
    for component in name.split("."):
        matches = [
            n
            for n in current.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and n.name == component
        ]
        if len(matches) != 1:
            raise ValueError("ambiguous scope")
        current = matches[0]
    if isinstance(current, ast.ClassDef):
        raise ValueError("not a function")
    body = ast.dump(ast.Module(body=current.body, type_ignores=[]))
    current.body = []
    return sha256(body.encode()), sha256(ast.dump(tree).encode())


def _parameters(raw, symbol):
    """Pin the original positional signature before any candidate can change it."""
    node = next(
        n
        for n in ast.parse(raw).body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == symbol
    )
    args = node.args
    if isinstance(node, ast.AsyncFunctionDef) or args.vararg or None in args.kw_defaults:
        return None
    names = tuple(a.arg for a in args.posonlyargs + args.args)
    if len(names) > 12 or sum(map(len, names)) > 300:
        return None
    return names, len(names) - len(args.defaults)


def locate_target(review, task):
    cutoff = min(review.deadline, time.monotonic() + 0.25)

    def read(path):
        if time.monotonic() >= cutoff:
            raise TimeoutError
        return source_bytes(review.workspace, path)

    if review.directories or len(task) > 4000:
        return None
    try:
        if len(review.sources) == 1:
            path = review.sources[0]
            match = re.search(r"(?i)allowed scope:\s*([\w.]+) in\s+" + re.escape(path), task)
            if match and path.endswith(".py"):
                raw = read(path)
                name = match[1]
                return BehaviorTarget(
                    ((path, name, sha256(raw)),), None, _function_scope(raw, name)
                )
        elif not review.sources:
            matches = []
            for entry in review.entries:
                chain = forwarding_chain(entry, read)
                if chain:
                    matches.append(BehaviorTarget(chain, entry))
            if len(matches) == 1:
                target = matches[0]
                raw = read(target.path)
                name = target.chain[-1][1]
                shared = any(p == target.path for p, _, _ in target.chain[:-1])
                return BehaviorTarget(
                    target.chain,
                    target.entry,
                    parameters=_parameters(raw, name),
                    shared_module=_function_scope(raw, name)[1] if shared else None,
                )
    except (ValueError, SyntaxError, OSError, RecursionError, StopIteration):
        return None
    return None


class BehaviorReview:
    """Defer a plain submission only on an explicit, current contradiction."""

    @classmethod
    def bind(cls, request, review, deadline):
        if (
            review is None
            or not isinstance(request.execution_adapter, CpuExecution)
            or request.execution_adapter.task_environment != "command-private"
        ):
            return None
        target = locate_target(review, request.spec.task)
        if not target:
            return None
        bound = cls(request, target, deadline)
        if target.parameters is not None:

            def read(path):
                return source_bytes(request.workspace, path)

            try:
                bound.cases, bound.origins, bound.hashes = public_examples(
                    request.spec.task, target.entry, target.parameters, read
                )
                add_invariants(request.spec.task, target.parameters, bound.cases, bound.origins)
            except (OSError, ValueError, SyntaxError, RecursionError, OverflowError) as exc:
                bound.events.append(dict(status="unsupported", error=type(exc).__name__))
            if bound.cases:
                bound.events.append(
                    dict(
                        status="examples",
                        cases=bound.cases,
                        sources=bound.origins,
                        hashes=bound.hashes,
                    )
                )
        bound.protected = set(review.protected)
        return bound

    def __init__(self, request, target, deadline):
        self.request = request
        self.target = target
        self.deadline = deadline
        self.events = []
        self.cases = []
        self.origins = []
        self.hashes = {}
        self.protected = set()
        self.last = None
        self.repairs = 0
        self.checks = 0
        self.warned = set()
        self.root = request.workspace
        self.trial = None

    def repair_exhausted(self):
        return self.trial is not None and self.trial.exhausted()

    @contextmanager
    def protect(self, agent):
        """Arm isolation lazily, after a reproducible failure at submission."""
        from infinicoder.runtime.behavior_repair import RepairTrial

        with RepairTrial(self, agent) as trial:
            self.trial = trial
            try:
                yield
                trial.finish()
            finally:
                self.trial = None

    def _check(self, revision):
        if not self.cases or self.checks >= 3:
            return None
        self.checks += 1
        deadline = min(self.deadline - 2, time.monotonic() + 6)

        def probe():
            return check_endpoint(
                self.request.execution_adapter,
                self.root,
                self.target.entry,
                self.cases,
                deadline,
            )

        result = probe()
        if result["status"] != "mismatch":
            self.events.append(dict(revision=revision, **result))
            return None
        if (
            probe() != result
            or Workspace(self.root).revision(deadline=deadline) != revision
        ):
            self.events.append(dict(revision=revision, status="unconfirmed"))
            return None
        index = next(i for i, c in enumerate(self.cases) if c is result["case"])
        origin = self.origins[index]
        self.events.append(dict(revision=revision, source=origin, **result))
        case = json.dumps(result["case"], ensure_ascii=True)[:480]
        actual = json.dumps(result["actual"], ensure_ascii=True)[:220]
        hint = ""
        if "iterator" in result["case"]:
            hint = " The iterable is single-pass. Check for a second traversal or an early read."
        return (
            f"Public example from {origin['source']}:{origin['line']} failed twice "
            f"at {self.target.entry}: {case}. Observed {actual}.{hint}"
        )

    def observe(self, call, *, submitting=False):
        if not submitting or len(self.events) >= 16 or self.deadline - time.monotonic() < 10:
            return None
        try:
            return self._observe(call)
        except (ValueError, OSError, SyntaxError, RecursionError, OverflowError) as exc:
            self.events.append(dict(status="unavailable", call=call, error=type(exc).__name__))
            return None

    def _observe(self, call):
        target = self.target
        root = self.root
        raw = source_bytes(root, target.path)
        digest = sha256(raw)
        changed = digest != target.chain[-1][2]
        wrappers = target.changed_forwarders(root)
        if target.scope:
            revision = digest
        else:
            if not self.cases and not self.protected.intersection(wrappers):
                return None
            if any(sha256(source_bytes(root, path)) != h for path, h in self.hashes.items()):
                self.events.append(dict(status="stale", call=call))
                return None
            revision = Workspace(root).revision(deadline=min(self.deadline, time.monotonic() + 1))
        if revision == self.last:
            return None
        self.last = revision
        outside = False
        if target.scope:
            body, rest = _function_scope(raw, target.chain[-1][1])
            changed = body != target.scope[0]
            outside = rest != target.scope[1]
        reason = None
        if outside:
            reason = "Changes outside the allowed function body or to its signature."
        elif self.protected.intersection(wrappers):
            reason = (
                "A protected forwarding file changed: "
                + ", ".join(sorted(self.protected.intersection(wrappers)))[:300]
            )
        elif (
            target.scope and not changed and re.match(r"Implement\b", self.request.spec.task, re.I)
        ):
            reason = "The requested function body is unchanged."
        elif not target.scope:
            reason = self._check(revision)
        self.events.append(
            dict(
                status="inspected",
                revision=revision,
                call=call,
                changed=changed,
                wrappers=wrappers,
                outside=outside,
            )
        )
        if not reason or self.repairs >= 2 or reason in self.warned:
            return None
        if self.trial is not None and not self.trial.begin(revision, digest):
            return None
        self.warned.add(reason)
        self.repairs += 1
        _, symbol, _ = target.chain[-1]
        self.events.append(dict(status="repair", call=call, revision=revision, reason=reason))
        return (
            f"{reason}\nReview {symbol} in {target.path}. "
            "Preserve the declared interface and use one command per turn."
        )
