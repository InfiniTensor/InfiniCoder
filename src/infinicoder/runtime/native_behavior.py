"""Bounded development feedback for an unambiguous public Python edit."""

import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from inspect import Parameter, Signature
from pathlib import Path

from infinicoder.analysis.qualified_symbols import forwarding_chain, function_scope, public_signature
from infinicoder.execution.native_cpu import CpuExecution
from infinicoder.execution.native_delivery import source_bytes
from infinicoder.execution.workspace_tools import Workspace, sha256
from infinicoder.verification.behavior_examples import check_endpoint
from infinicoder.verification.public_examples import public_examples


@dataclass(frozen=True)
class BehaviorTarget:
    chain: tuple
    entry: str | None
    scope: tuple | None = None
    signature: Signature | None = None
    shared_module: str | None = None
    preserve_signature: bool = False
    declared_parameters: tuple[str, ...] | None = None

    @property
    def parameters(self):
        if self.signature is None:
            return None
        args = [
            p for p in self.signature.parameters.values()
            if p.kind <= Parameter.POSITIONAL_OR_KEYWORD
        ]
        return tuple(p.name for p in args), sum(p.default is Parameter.empty for p in args)

    def signature_changed(self, root):
        names = self.declared_parameters
        if not self.preserve_signature and names is None:
            return False
        current = public_signature(self.chain, lambda path: source_bytes(root, path))
        if self.preserve_signature and self.signature != current:
            return True
        if names is None:
            return False
        if current is None or tuple(current.parameters)[:len(names)] != names:
            return True
        if self.preserve_signature:
            # The original parameter kinds define which call forms are legal.
            return False
        # A newly declared API must support both positional and named calls.
        try:
            current.bind(*names)
            current.bind(**dict.fromkeys(names))
        except TypeError:
            return True
        return False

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
                if function_scope(raw, self.chain[-1][1])[1] != self.shared_module:
                    changed.append(path)
            elif sha256(raw) != digest:
                changed.append(path)
        return changed


def locate_target(review, task):
    cutoff = min(review.deadline, time.monotonic() + 0.25)

    def read(path):
        if time.monotonic() >= cutoff:
            raise TimeoutError
        return source_bytes(review.workspace, path)

    if len(task) > 4000 or review.ambiguous_scope:
        return None
    try:
        scoped = None
        if review.function:
            path, = review.sources
            name = review.function
            if not path.endswith(".py"):
                return None
            raw = read(path)
            scoped = BehaviorTarget(
                ((path, name, sha256(raw)),), None, function_scope(raw, name)
            )
        entries = review.contract.entries() if review.sources or review.directories else review.entries
        matches = []
        for entry in entries:
            boundary = scoped.chain[-1][:2] if scoped else None
            chain = forwarding_chain(entry, read, stop_at=boundary)
            if not chain:
                continue
            if scoped and scoped.chain[-1] != chain[-1]:
                continue
            path = chain[-1][0]
            if not review.permits_repair(path):
                continue
            matches.append((chain, entry))
        if len(matches) == 1:
            chain, entry = matches[0]
            path, name, _ = chain[-1]
            shared = any(p == path for p, _, _ in chain[:-1])
            return BehaviorTarget(
                chain, entry, scope=scoped.scope if scoped else None,
                signature=public_signature(chain, read),
                preserve_signature=review.preserve_interfaces,
                declared_parameters=review.contract.parameters.get(entry),
                shared_module=function_scope(read(path), name)[1] if shared else None,
            )
        return scoped if scoped and review.permits_repair(scoped.path) else None
    except (ValueError, SyntaxError, OSError, RecursionError, StopIteration):
        return None


def _test_setup(root, test):
    for parent in Path(test).parents:
        folder = Path(root) / parent
        initializer = folder / "__init__.py"
        if (folder / "conftest.py").exists() or (
            initializer.exists() and initializer.stat().st_size
        ):
            return True
    return False


@dataclass(frozen=True)
class RepairEvidence:
    """A literal failure confirmed in both environments for one submission."""

    path: str
    revision: str
    digest: str
    case_index: int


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
        bound = cls(request, target, deadline, review)
        if target.parameters is not None:

            def read(path):
                data = source_bytes(request.workspace, path)
                if _test_setup(request.workspace, path):
                    bound.omissions.add("external_test_setup")
                return data

            try:
                contract = review.contract
                bound.omissions.update(contract.omissions)
                if contract.targets - {target.entry}:
                    bound.omissions.add("conflicting_entry")
                bound.cases, bound.origins, bound.hashes = public_examples(
                    contract.statements, target.entry, None, read,
                    signature=target.signature if target.preserve_signature else None,
                    omissions=bound.omissions,
                )
                required_keywords = any(
                    p.kind == Parameter.KEYWORD_ONLY and p.default is Parameter.empty
                    for p in target.signature.parameters.values()
                )
                contract.inputs.bind(
                    target.parameters, bound.cases, bound.origins, bound.omissions,
                    allow_stream=target.preserve_signature and not required_keywords,
                )
            except (OSError, ValueError, SyntaxError, RecursionError, OverflowError) as exc:
                bound.events.append(dict(status="unsupported", error=type(exc).__name__))
            if bound.cases:
                bound.events.append(
                    dict(
                        status="examples",
                        cases=bound.cases,
                        sources=bound.origins,
                        hashes=bound.hashes,
                        omissions=sorted(bound.omissions),
                    )
                )
        return bound

    def __init__(self, request, target, deadline, edit_review):
        self.request = request
        self.target = target
        self.deadline = deadline
        self.events = []
        self.cases = []
        self.origins = []
        self.hashes = {}
        self.omissions = set()
        self.edit_review = edit_review
        self.last = None
        self.repairs = 0
        self.checks = 0
        self.warned = set()
        self.trial = None
        self.pending = None

    def verify_pending(self):
        """Consume the only final check after the coding sandbox has closed."""
        pending, self.pending = self.pending, None
        event = dict(status="repair_discarded", reason="verification_error", path=pending.path)
        try:
            if pending.path != self.target.path or not self.edit_review.permits_repair(pending.path):
                event["reason"] = "scope"
                raise ValueError("pending repair outside the original edit scope")
            final = pending.verify(self.request, self.request.state_dir, lambda: self.deadline)
            if final.passed:
                event = dict(
                    status="repair_published", path=pending.path, before=pending.before,
                    after=sha256(pending.data), original_revision=pending.revision,
                )
            else:
                event["reason"] = "independent_rejection"
            return final
        finally:
            self.events.append(event)

    def repair_exhausted(self):
        return self.trial is not None and self.trial.exhausted()

    @property
    def root(self):
        if self.trial is not None and self.trial.draft is not None:
            return self.trial.draft
        return self.request.workspace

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

    def _check(self, revision, digest):
        if not self.cases or self.checks >= 3:
            return None, None
        self.checks += 1
        deadline = min(self.deadline - 2, time.monotonic() + 6)

        def probe(*, replay=False):
            return check_endpoint(
                self.request.execution_adapter,
                self.root,
                self.target.entry,
                self.cases,
                deadline,
                replay=replay,
            )

        result = probe()
        if result["status"] != "mismatch":
            self.events.append(dict(revision=revision, **result))
            return None, None
        if (
            probe(replay=True) != result
            or Workspace(self.root).input_revision(deadline=deadline) != revision
        ):
            self.events.append(dict(revision=revision, status="unconfirmed"))
            return None, None
        index = result["case_index"]
        origin = self.origins[index]
        self.events.append(dict(revision=revision, source=origin, **result))
        case = json.dumps(result["case"], ensure_ascii=True)[:480]
        actual = json.dumps(result["actual"], ensure_ascii=True)[:220]
        hint = ""
        if "iterator" in result["case"]:
            hint = " The iterable is single-pass. Check for a second traversal or an early read."
        message = (
            f"Public example from {origin['source']}:{origin['line']} failed twice "
            f"at {self.target.entry}: {case}. Observed {actual}.{hint}"
        )
        # Only this gate can promote an observation into permission to try a repair.
        if (
            self.omissions or result.get("assertion_failed") is not True
            or "expect" not in self.cases[index] or not self.edit_review.permits_repair(self.target.path)
        ):
            return message, None
        return message, RepairEvidence(self.target.path, revision, digest, index)

    def observe(self, call, *, submitting=False, include_advice=True):
        if not submitting or len(self.events) >= 16 or self.deadline - time.monotonic() < 10:
            return None
        try:
            return self._observe(call, include_advice)
        except (ValueError, OSError, SyntaxError, RecursionError, OverflowError) as exc:
            self.events.append(dict(status="unavailable", call=call, error=type(exc).__name__))
            return None

    def _observe(self, call, include_advice):
        target = self.target
        root = self.root
        raw = source_bytes(root, target.path)
        digest = sha256(raw)
        changed = digest != target.chain[-1][2]
        wrappers = target.changed_forwarders(root)
        protected_changes = set(filter(self.edit_review.contract.protects, wrappers))
        if target.scope and not self.cases:
            revision = digest
        else:
            if not self.cases and not protected_changes:
                return None
            if any(
                sha256(source_bytes(root, path)) != h
                or (_test_setup(root, path) and "external_test_setup" not in self.omissions)
                for path, h in self.hashes.items()
            ):
                self.events.append(dict(status="stale", call=call))
                return None
            revision = Workspace(root).input_revision(deadline=min(self.deadline, time.monotonic() + 1))
        if revision == self.last:
            return None
        self.last = revision
        outside = False
        if target.scope:
            body, rest = function_scope(raw, target.chain[-1][1])
            changed = body != target.scope[0]
            outside = rest != target.scope[1]
        reason = None
        evidence = None
        if outside:
            reason = "Changes outside the allowed function body or to its signature."
        elif protected_changes:
            reason = (
                "A protected forwarding file changed: "
                + ", ".join(sorted(protected_changes))[:300]
            )
        elif (
            target.scope and not changed and re.match(r"Implement\b", self.request.spec.task, re.I)
        ):
            reason = "The requested function body is unchanged."
        elif target.signature_changed(root):
            reason = "Honor the public signature required by the task, including keyword names and defaults."
        if self.cases:
            # Scope and signature advice cannot replace the executable check.
            failure, evidence = self._check(revision, digest)
            if failure:
                reason = failure if not reason else f"{reason} {failure}"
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
        if evidence is None:
            self.warned.add(reason)
            self.events.append(dict(status="advisory", call=call, revision=revision, reason=reason))
            # Inspection callers can display advice. A live submission must
            # not be deferred on the strength of a heuristic alone.
            return reason if include_advice else None
        if self.trial is not None and not self.trial.begin(evidence):
            return None
        self.warned.add(reason)
        self.repairs += 1
        _, symbol, _ = target.chain[-1]
        self.events.append(dict(status="repair", call=call, revision=revision, reason=reason))
        return (
            f"{reason}\nReview {symbol} in {target.path}. "
            "Follow the requested interface. Use one foreground command per turn, without && or ||."
        )
