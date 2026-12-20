"""Isolate a post-submission repair without starting a second agent loop."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import time

from infinicoder.analysis.qualified_symbols import function_scope
from infinicoder.execution.native_delivery import EditCheckpoint, PendingEdit, source_bytes
from infinicoder.execution.workspace_tools import Workspace, sha256
from infinicoder.verification.behavior_examples import check_endpoint
from infinicoder.verification.verification import SNAPSHOT_IGNORE, Snapshot


def _checkout(root, destination, deadline):
    """Limit speculative copies to small, ordinary source trees."""
    remaining = 16 * 1024**2
    entries = 2048
    for folder, dirs, files in os.walk(root):
        ignored = SNAPSHOT_IGNORE(folder, dirs + files)
        dirs[:] = [d for d in dirs if d not in ignored]
        for name in dirs + files:
            if name in ignored:
                continue
            entries -= 1
            path = Path(folder, name)
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("unsupported repair tree")
            remaining -= path.stat().st_size
            if remaining < 0 or entries < 0 or time.monotonic() >= deadline:
                raise ValueError("repair checkout exceeds budget")
    return Snapshot(root, destination).dir


class RepairTrial(ExitStack):
    """The original submission stays in place until one verified atomic write."""

    def __init__(self, review, agent):
        super().__init__()
        self.review = review
        self.agent = agent
        self.original = Workspace(review.root, [review.target.path], preserve_mode=True)
        self.draft = None

    def exhausted(self):
        if self.draft is None:
            return False
        remaining = self.review.request.transport_adapter.remaining_physical_calls()
        return remaining <= self.floor or self.agent.n_calls >= self.stop_at

    def begin(self, evidence, digest, failed_case):
        if self.draft is not None:
            return not self.exhausted()
        review = self.review
        target = review.target
        if review.omissions or not 0 <= failed_case < len(review.cases):
            return False
        if "expect" not in review.cases[failed_case]:
            return False
        if not review.edit_review.permits_repair(target.path):
            return False
        request = review.request
        transport = request.transport_adapter
        available = transport.remaining_physical_calls()
        limit = min(12, request.budget.max_model_calls // 5, available)
        if limit < 2:
            review.events.append(dict(status="repair_skipped", reason="budget"))
            return False
        deadline = min(review.deadline - 5, time.monotonic() + 2)
        state = Path(review.request.state_dir).resolve()
        folder = self.enter_context(TemporaryDirectory(dir=state, prefix="repair-"))
        self.folder = Path(folder)
        draft = _checkout(self.original.root, self.folder / "source", deadline)
        revision = self.original.input_revision(deadline=deadline)
        self.checkout_revision = self.original.input_revision(deadline=deadline, snapshot=True)
        if (
            revision != evidence
            or Workspace(draft).input_revision(deadline=deadline) != self.checkout_revision
            or sha256(source_bytes(draft, target.path)) != digest
            or target.changed_forwarders(draft)
            or time.monotonic() >= deadline
        ):
            review.events.append(dict(status="repair_skipped", reason="source_changed"))
            return False
        self.floor = available - limit
        self.stop_at = self.agent.n_calls + limit
        self.enter_context(
            transport.limit_request(
                output_tokens=request.model_profile.output_reserve,
                absolute_deadline=review.deadline,
                max_physical_calls=limit,
            )
        )
        self.checkpoint = EditCheckpoint(draft, target.path, digest)
        self.enter_context(self.agent.env.bind_repair(draft, self.checkpoint))
        for obj, attr in (
            (review, "root"),
            (self.agent.edit_review, "workspace"),
            (self.agent.progress, "workspace"),
            (getattr(request, "context_adapter", None), "workspace"),
        ):
            if obj is not None:
                self.callback(setattr, obj, attr, getattr(obj, attr))
                setattr(obj, attr, draft)
        self.draft = draft
        self.revision = revision
        self.digest = digest
        review.events.append(
            dict(
                status="repair_isolated", revision=revision, before=digest,
                call_limit=limit, failed_case=failed_case,
            )
        )
        return True

    def finish(self):
        if self.draft is None:
            return
        try:
            result = self._select()
        except (ValueError, OSError, SyntaxError, RecursionError, OverflowError) as exc:
            result = dict(status="repair_discarded", reason=type(exc).__name__)
        self.review.events.append(dict(original_revision=self.revision, **result))

    def _select(self):
        review = self.review
        target = review.target
        deadline = min(review.deadline - 1, time.monotonic() + 8)
        data = source_bytes(self.draft, target.path)
        if sha256(data) == self.digest:
            return dict(status="repair_discarded", reason="unchanged")
        if not self.checkpoint.matches(data):
            return dict(status="repair_discarded", reason="incomplete_edit")
        if self.original.input_revision(deadline=deadline) != self.revision:
            return dict(status="repair_discarded", reason="source_changed")
        # Never validate against edited tests, altered imports or draft-only helpers.
        clean = _checkout(self.original.root, self.folder / "verify", deadline)
        overlay = Workspace(clean, [target.path], preserve_mode=True)
        if overlay.input_revision(deadline=deadline) != self.checkout_revision:
            return dict(status="repair_discarded", reason="stale_checkout")
        overlay.replace_source(target.path, self.digest, data, deadline=deadline)
        compile(data, target.path, "exec", dont_inherit=True)
        if target.scope:
            body, rest = function_scope(data, target.chain[-1][1])
            if body == target.scope[0] or rest != target.scope[1]:
                return dict(status="repair_discarded", reason="scope")
        if target.changed_forwarders(clean):
            return dict(status="repair_discarded", reason="forwarder_changed")
        for _ in range(2):
            result = check_endpoint(
                review.request.execution_adapter, clean, target.entry, review.cases, deadline
            )
            if result["status"] != "matched":
                return dict(status="repair_discarded", reason=result["status"])
        if target.signature_changed(clean):
            return dict(status="repair_discarded", reason="signature")
        if self.original.input_revision(deadline=deadline) != self.revision:
            return dict(status="repair_discarded", reason="source_changed")
        review.pending = PendingEdit(target.path, self.revision, self.digest, data)
        check = "scope_and_examples" if target.scope else "examples"
        return dict(status="repair_pending", check=check, path=target.path, after=sha256(data))
