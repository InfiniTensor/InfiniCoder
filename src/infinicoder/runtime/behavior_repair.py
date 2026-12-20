"""Isolate a post-submission repair without starting a second agent loop."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from infinicoder.analysis.qualified_symbols import function_scope
from infinicoder.execution.native_delivery import EditCheckpoint, PendingEdit, source_bytes
from infinicoder.execution.workspace_tools import Workspace, sha256
from infinicoder.verification.behavior_examples import behavior_checkout, check_endpoint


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

    @contextmanager
    def _bind_checkout(self, draft):
        """Move the editor and observers together for the lifetime of the draft."""
        clients = (
            self.agent.edit_review,
            self.agent.progress,
            getattr(self.review.request, "context_adapter", None),
        )
        bindings = [(client, client.workspace) for client in clients if client is not None]
        if any(Path(root).resolve() != self.original.root.resolve() for _, root in bindings):
            raise ValueError("repair observers must share the submitted workspace")
        with self.agent.env.bind_repair(draft, self.checkpoint):
            try:
                for client, _ in bindings:
                    client.workspace = draft
                yield
            finally:
                for client, root in reversed(bindings):
                    client.workspace = root

    def begin(self, evidence):
        if self.draft is not None:
            return not self.exhausted()
        review = self.review
        target = review.target
        if target.path != evidence.path or not review.edit_review.permits_repair(target.path):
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
        draft = behavior_checkout(self.original.root, self.folder / "source", deadline)
        revision = self.original.input_revision(deadline=deadline)
        self.checkout_revision = self.original.input_revision(deadline=deadline, snapshot=True)
        if (
            revision != evidence.revision
            or Workspace(draft).input_revision(deadline=deadline) != self.checkout_revision
            or sha256(source_bytes(draft, target.path)) != evidence.digest
            or target.changed_forwarders(draft)
            or time.monotonic() >= deadline
        ):
            review.events.append(dict(status="repair_skipped", reason="source_changed"))
            return False
        self.floor = available - limit
        self.stop_at = self.agent.n_calls + limit
        self.checkpoint = EditCheckpoint(draft, target.path, evidence.digest)
        with ExitStack() as bindings:
            bindings.enter_context(transport.limit_request(
                output_tokens=request.model_profile.output_reserve,
                absolute_deadline=review.deadline,
                max_physical_calls=limit,
            ))
            bindings.enter_context(self._bind_checkout(draft))
            self.enter_context(bindings.pop_all())
        self.draft = draft
        self.revision = revision
        self.digest = evidence.digest
        review.events.append(
            dict(
                status="repair_isolated", revision=revision, before=evidence.digest,
                call_limit=limit, failed_case=evidence.case_index,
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
        clean = behavior_checkout(self.original.root, self.folder / "verify", deadline)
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
        for replay in (False, True):
            result = check_endpoint(
                review.request.execution_adapter, clean, target.entry, review.cases, deadline, replay=replay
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
