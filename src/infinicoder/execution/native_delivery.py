"""Separate exploratory writes from one explicitly declared source deliverable."""

from dataclasses import dataclass, replace
from pathlib import Path
import time

from infinicoder.execution.workspace_tools import Workspace, sha256
from infinicoder.runtime.agent_execution import (
    FinalAcceptance,
    UnsupportedCore,
    validate_native_request,
    validate_observation_path,
)
from infinicoder.verification.verification import Snapshot, public_report_status


def source_bytes(root, path):
    validate_observation_path(path)
    file = Workspace(root).path(path, write=True)
    if not file.is_file() or file.stat().st_nlink != 1 or file.stat().st_size > 1_000_000:
        raise UnsupportedCore("delivery requires an existing unlinked source file up to 1 MB")
    data = file.read_bytes()
    if b"\0" in data:
        raise UnsupportedCore("binary delivery is unsupported")
    data.decode("utf-8")
    return data


class EditCheckpoint:
    """Bind publication to the action that last changed the target bytes."""

    def __init__(self, root, path, original):
        self.root = root
        self.path = path
        self.original = self.seen = original
        self._certified = original
        self._available = True

    @property
    def completed(self):
        return self._certified if self._available else None

    def accept_repair(self, change):
        if self.completed is not None and change["before"] == self.completed:
            if Path(change["path"]) == Path(self.path):
                self._certified = self.seen = change["after"]

    def observe(self, output):
        try:
            data = source_bytes(self.root, self.path)
        except (OSError, ValueError, UnsupportedCore):
            # A temporary move hides the checkpoint. Keep the provenance of
            # the last readable bytes, including a previously failed write.
            self._available = False
            return None
        self._available = True
        digest = sha256(data)
        # A read can neither invalidate a good edit nor certify a partial write.
        if digest != self.seen:
            self.seen = digest
            code = output.get("returncode")
            failed = (
                output.get("exception_info")
                or output.get("timed_out")
                or output.get("output_limit_exceeded")
                or type(code) is not int
                or code != 0
            )
            self._certified = None if failed else digest
        return data if self.completed and digest != self.original else None

    def matches(self, data):
        return self.completed == sha256(data)


@dataclass(frozen=True)
class PendingEdit:
    """Immutable single-file overlay awaiting the caller's independent verdict."""

    path: str
    revision: str
    before: str
    data: bytes

    def verify(self, request, directory, deadline_at):
        from infinicoder.execution.native_cpu import ScriptAcceptance

        deadline = deadline_at()
        origin = Workspace(request.workspace, [self.path], preserve_mode=True)

        def check_origin():
            if (
                origin.revision(deadline=deadline) != self.revision
                or sha256(source_bytes(request.workspace, self.path)) != self.before
            ):
                raise ValueError("workspace changed during isolated execution")

        check_origin()
        clean = Snapshot(request.workspace, directory)
        target = Workspace(clean.dir, [self.path], preserve_mode=True)
        if target.revision(deadline=deadline) != self.revision:
            raise ValueError("workspace changed during checkout")
        changed = sha256(self.data) != self.before
        if changed:
            target.replace_source(self.path, self.before, self.data, deadline=deadline)
        revision = target.revision(deadline=deadline)
        checker = request.acceptance_adapter
        kwargs = {"deadline": deadline} if isinstance(checker, ScriptAcceptance) else {}
        final = checker.verify(replace(request, workspace=clean.dir), **kwargs)
        if not isinstance(final, FinalAcceptance) or type(final.passed) is not bool:
            raise TypeError("independent final verdict required")
        # The owner may shorten the remaining budget during verification.
        deadline = min(deadline, deadline_at())
        if (
            target.revision(deadline=deadline) != revision
            or source_bytes(clean.dir, self.path) != self.data
        ):
            raise ValueError("delivery changed during verification")
        check_origin()
        if final.passed and changed:
            origin.replace_source(self.path, self.before, self.data, deadline=deadline)
        return final


class FileDelivery:
    """The verifier sees a clean checkout with only the tested source replaced."""

    def __init__(self, request, directory, deadline):
        self.deadline = deadline
        # Keep checkout, acceptance and publication inside the original wall budget.
        self.reserve = min(180.0, request.budget.wall_seconds * 0.2)
        self.coding_deadline = deadline - self.reserve
        self.recovery = None
        self._pre_recovery = None
        self.request = request
        self.directory = Path(directory)
        self.path = request.delivery_path
        self.origin = Workspace(request.workspace, [self.path], preserve_mode=True)
        self.before = source_bytes(request.workspace, self.path)
        self.revision = self.origin.revision(deadline=deadline)
        work = Snapshot(request.workspace, self.directory / "draft").dir
        if source_bytes(work, self.path) != self.before:
            raise ValueError("source changed during checkout")
        self.draft = replace(request, workspace=work, delivery_path=None, draft_factory=None)
        self.edits = EditCheckpoint(work, self.path, sha256(self.before))
        if request.draft_factory is not None:
            # Memory, public probes and the sandbox must all bind the same checkout.
            draft = request.draft_factory(work)
            if (
                draft.workspace != work
                or draft.state_dir != request.state_dir
                or draft.spec != request.spec
                or draft.budget != request.budget
                or draft.model_profile != request.model_profile
                or draft.delivery_path is not None
            ):
                raise UnsupportedCore("draft changed the original run contract")
            validate_native_request(draft)
            for key in ("raw", "public_raw"):
                if getattr(request.acceptance_adapter, key, None) != getattr(
                    draft.acceptance_adapter, key, None
                ):
                    raise UnsupportedCore("checker changed during checkout")
            self.draft = replace(draft, loop_policy=request.loop_policy)

    @property
    def checkpoint(self):
        if self.edits.completed != self.edits.original:
            return self.edits.completed
        return None

    def observe(self, action, output):
        data = self.edits.observe(output)
        if self.recovery is not None and self.recovery.failure is None:
            self._pre_recovery = data

    def accept_repair(self, change):
        """Advance only via a controller-owned edit of the completed revision."""
        self.edits.accept_repair(change)

    def _select(self, data):
        """Compare two fixed overlays on the original tree before spending the final."""
        from infinicoder.verification.candidate_public_cpu import CandidateScriptAcceptance

        prior = self._pre_recovery
        checker = self.request.acceptance_adapter
        if (
            prior is None
            or prior == data
            or self.recovery.failure is None
            or type(checker) is not CandidateScriptAcceptance
            or checker.feedback != "reports"
            or checker.observed_paths != (self.path,)
            or checker.workspace != Path(self.request.workspace).resolve()
        ):
            return data, None
        # Never borrow from the time reserved for the independent final.
        remaining = self.coding_deadline - time.monotonic()
        record = dict(
            before_recovery=sha256(prior),
            after_recovery=sha256(data),
            public_script=sha256(checker.public_raw),
            selected="after",
            checks=[],
        )
        if remaining <= 0:
            record["reason"] = "no_comparison_budget"
            return data, record
        coverage = set()
        try:
            for source, expected in ((data, "failed"), (prior, "passed")):
                cutoff = min(self.coding_deadline, time.monotonic() + remaining / 2)
                code, report = checker.probe_source(source, cutoff)
                if time.monotonic() >= cutoff:
                    raise TimeoutError("comparison timeout")
                result = public_report_status(code, report)
                record["checks"].append(dict(source=sha256(source), status=result))
                if result != expected:
                    return data, record
                coverage.add(
                    (report.get("passed", 0) + report.get("failed", 0), report.get("skipped", 0))
                )
        except (OSError, ValueError) as error:
            record["reason"] = type(error).__name__
            return data, record
        if len(coverage) != 1:
            record["reason"] = "different_test_counts"
            return data, record
        self._check_origin()
        record["selected"] = "before"
        return prior, record

    def _check_origin(self):
        if (
            self.origin.revision(deadline=self.deadline) != self.revision
            or source_bytes(self.request.workspace, self.path) != self.before
        ):
            raise ValueError("workspace changed during isolated execution")

    def verify(self, *, recovery=None):
        self._check_origin()
        data = source_bytes(self.draft.workspace, self.path)
        if not self.edits.matches(data) or (recovery and self.checkpoint is None):
            raise ValueError("no current completed edit for interrupted delivery")
        data, comparison = self._select(data)
        digest = sha256(self.before)
        pending = PendingEdit(self.path, self.revision, digest, data)
        final = pending.verify(self.request, self.directory / "delivery", lambda: self.deadline)
        return final, dict(
            path=self.path,
            before=digest,
            candidate=sha256(data),
            comparison=comparison,
            published=final.passed and data != self.before,
            recovery=recovery,
            reserved_seconds=self.reserve,
        )
