"""Bounded development feedback for an unambiguous public Python edit."""

import ast
import json
import re
import time
from dataclasses import dataclass

from infinicoder.analysis.qualified_symbols import forwarding_chain
from infinicoder.execution.native_cpu import CpuExecution
from infinicoder.execution.native_delivery import source_bytes
from infinicoder.execution.workspace_tools import Workspace, sha256
from infinicoder.models.model_client import ProviderError
from infinicoder.models.native_delivery_policy import (
    ConfirmedNotDispatched,
    NativeDeliveryExhausted,
)
from infinicoder.verification.behavior_examples import check_endpoint, examples_from_task


@dataclass(frozen=True)
class BehaviorTarget:
    chain: tuple
    entry: str | None
    scope: tuple | None = None
    parameters: tuple | None = None

    @property
    def path(self):
        return self.chain[-1][0]

    @property
    def implementation(self):
        return self.path[:-3].replace("/", ".") + "." + self.chain[-1][1]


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
                params = _parameters(read(target.path), target.chain[-1][1])
                return BehaviorTarget(target.chain, target.entry, parameters=params)
    except (ValueError, SyntaxError, OSError, RecursionError, StopIteration):
        return None
    return None


class BehaviorReview:
    """A model example is a hypothesis. Only the caller can accept a solution."""

    @classmethod
    def bind(cls, request, review, auxiliary):
        if review is None or not isinstance(request.execution_adapter, CpuExecution):
            return None
        target = locate_target(review, request.spec.task)
        return cls(request, target, auxiliary) if target else None

    def __init__(self, request, target, auxiliary):
        self.request = request
        self.target = target
        self.auxiliary = auxiliary
        self.events = []
        self.cases = None
        self.last = None
        self.last_digest = None
        self.repairs = 0
        self.checks = 0
        self.warned = set()

    def _examples(self):
        if self.cases is None:
            self.cases = []
            try:
                self.cases = examples_from_task(
                    self.request.spec.task,
                    self.auxiliary,
                    self.auxiliary.deadline,
                    self.target.parameters,
                )
            except (
                OSError,
                ValueError,
                TypeError,
                IndexError,
                KeyError,
                RecursionError,
                ProviderError,
                ConfirmedNotDispatched,
                NativeDeliveryExhausted,
            ) as exc:
                self.events.append(dict(status="examples_unavailable", error=type(exc).__name__))
            else:
                self.events.append(dict(status="examples", cases=self.cases))
        return self.cases

    def _check(self, revision):
        cases = self._examples()
        if not cases or self.checks >= 3:
            return None
        self.checks += 1
        deadline = min(self.auxiliary.deadline, time.monotonic() + 6)
        for endpoint in dict.fromkeys((self.target.entry, self.target.implementation)):
            result = check_endpoint(
                self.request.execution_adapter, self.request.workspace, endpoint, cases, deadline
            )
            self.events.append(dict(revision=revision, **result))
            if result["status"] == "mismatch":
                case = json.dumps(result["case"], ensure_ascii=True)[:480]
                actual = json.dumps(result["actual"], ensure_ascii=True)[:220]
                return (
                    f"Possible counterexample for {endpoint}: {case}. Observed {actual}. "
                    "The example was inferred from the task. Check the specification first. "
                    "If the example is wrong, keep your code and submit."
                )
        return None

    def observe(self, call, *, submitting=False, diagnostic=False):
        if len(self.events) >= 16 or self.auxiliary.deadline - time.monotonic() < 4:
            return None
        try:
            return self._observe(call, submitting, diagnostic)
        except (ValueError, OSError, SyntaxError, RecursionError, OverflowError) as exc:
            self.events.append(dict(status="unavailable", call=call, error=type(exc).__name__))
            return None

    def _observe(self, call, submitting, diagnostic):
        target = self.target
        raw = source_bytes(self.request.workspace, target.path)
        digest = sha256(raw)
        changed = digest != target.chain[-1][2]
        if not (submitting or diagnostic or (changed and digest != self.last_digest)):
            return None
        self.last_digest = digest
        wrappers = []
        for path, _, original in target.chain[:-1]:
            if sha256(source_bytes(self.request.workspace, path)) != original:
                wrappers.append(path)
        # A single-function structural check depends on exactly one file.
        revision = (
            digest
            if target.scope
            else Workspace(self.request.workspace).revision(
                deadline=min(self.auxiliary.deadline, time.monotonic() + 1)
            )
        )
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
            reason = "Check for changes outside the allowed function body or to its signature."
        elif wrappers:
            reason = f"Forwarding files changed: {', '.join(wrappers)[:300]}. Check the original interfaces."
        elif not changed:
            reason = "The implementation is unchanged. Test scripts alone do not deliver the requested fix."
        if (
            self.request.loop_policy.propose_examples
            and target.parameters is not None
            and not outside
            and not wrappers
        ):
            mismatch = self._check(revision)
            if mismatch:
                reason = (reason + " " if reason else "") + mismatch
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
        self.warned.add(reason)
        self.repairs += 1
        _, symbol, _ = target.chain[-1]
        self.events.append(dict(status="repair", call=call, revision=revision, reason=reason))
        inspect = f"Inspect the function in {target.path}"
        if target.entry:
            inspect = f"Run tail -n 35 {target.path}"
        return (
            f"{reason}\nReview {symbol} in {target.path}. "
            f"{inspect}, edit the implementation if needed, "
            "then verify via the public entry. Use one command per turn."
        )
