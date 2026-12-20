"""Separate exploratory writes from one explicitly declared source deliverable."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from infinicoder.execution.workspace_tools import Workspace, sha256
from infinicoder.execution.write_evidence import file_identity, record_outputs, watch_failed_files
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
    """Certify a successful write, not every file with the same content."""

    def __init__(self, root, path, original):
        self.root = root
        self.path = path
        self.original = self.seen = original
        self._identity = file_identity((Path(root) / path).stat())
        self._certified = original
        self._available = True
        self._failed_outputs = {}
        self._read_failures = set()
        self._rewritten = set()

    def record_failed_outputs(self, scratch, started_ns, deadline):
        """A later mv/cp is not proof that a failed generator finished.

        Inspect recent ordinary files only, after the sandbox has stopped.
        If the scan cannot finish, retain the last certified edit but don't
        authorize new bytes of unknown provenance.
        """
        if self._failed_outputs is None:
            return
        try:
            record_outputs(self._failed_outputs, (self.root, scratch), started_ns, deadline)
        except (OSError, ValueError):
            self._failed_outputs = None

    @property
    def provenance_complete(self):
        return self._failed_outputs is not None

    @property
    def completed(self):
        return self._certified if self._available else None

    @contextmanager
    def watch_retry(self):
        """Observe reads and actual rewrites of failed files during one Linux action.

        File events follow renames. A timestamp change alone is not a write,
        and copying then removing the input must not erase the read evidence.
        """
        self._read_failures.clear()
        self._rewritten.clear()
        if not self._failed_outputs:
            yield
            return
        with watch_failed_files(self._failed_outputs) as evidence:
            yield
        self._read_failures, self._rewritten = evidence

    def _can_certify(self, identity, digest):
        if not self.provenance_complete or digest in self._read_failures:
            return False
        return (identity, digest) not in self._failed_outputs.values()

    def accept_repair(self, change):
        if (
            self.completed is not None and change["before"] == self.completed
            and Path(change["path"]) == Path(self.path)
        ):
            self.observe({"returncode": 0})
            if self.completed != change["after"]:
                self._certified = None

    def observe(self, output):
        try:
            data = source_bytes(self.root, self.path)
            identity = file_identity((Path(self.root) / self.path).stat())
        except (OSError, ValueError, UnsupportedCore):
            # A temporary move hides the checkpoint. Keep the provenance of
            # the last readable bytes, including a previously failed write.
            self._available = False
            return None
        self._available = True
        digest = sha256(data)
        code = output.get("returncode")
        success = (
            type(code) is int and code == 0 and not output.get("exception_info")
            and not output.get("timed_out") and not output.get("output_limit_exceeded")
        )
        if success and self._rewritten and self.provenance_complete:
            self._failed_outputs = {
                path: item for path, item in self._failed_outputs.items()
                if item[0] not in self._rewritten or item[1] in self._read_failures
            }
        # A read can neither invalidate a good edit nor certify a partial write.
        if digest != self.seen or identity != self._identity or identity in self._rewritten:
            self.seen = digest
            self._identity = identity
            failed = not success or not self._can_certify(identity, digest)
            self._certified = None if failed else digest
            if failed and self.provenance_complete:
                self._failed_outputs[Path(self.root) / self.path] = (identity, digest)
        self._rewritten.clear()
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
        deadline = deadline_at()
        origin = Workspace(request.workspace, [self.path], preserve_mode=True)

        def check_origin():
            if (
                origin.revision(deadline=deadline) != self.revision
                or sha256(source_bytes(request.workspace, self.path)) != self.before
            ):
                raise ValueError("workspace changed during isolated execution")

        check_origin()
        with TemporaryDirectory(dir=directory, prefix="accept-") as folder:
            final = self._check_overlay(request, origin, Path(folder) / "source", deadline)
        # Release the checkout before committing. No cleanup failure may turn a
        # successful replacement into a reported rejection.
        deadline = min(deadline, deadline_at())
        check_origin()
        if final.passed and sha256(self.data) != self.before:
            origin.replace_source(self.path, self.before, self.data, deadline=deadline)
        return final

    def _check_overlay(self, request, origin, directory, deadline):
        from infinicoder.execution.native_cpu import ScriptAcceptance

        clean = Snapshot(request.workspace, directory)
        target = Workspace(clean.dir, [self.path], preserve_mode=True)
        if target.revision(deadline=deadline) != origin.revision(deadline=deadline, snapshot=True):
            raise ValueError("workspace changed during checkout")
        changed = sha256(self.data) != self.before
        if changed:
            target.replace_source(self.path, self.before, self.data, deadline=deadline)
        revision = target.revision(deadline=deadline)
        checker = request.acceptance_adapter
        kwargs = {"deadline": deadline} if isinstance(checker, ScriptAcceptance) else {}
        if getattr(type(checker), "verify", None) is ScriptAcceptance.verify:
            kwargs["pending_path"] = self.path
            kwargs["pending_revision"] = revision
        final = checker.verify(replace(request, workspace=clean.dir), **kwargs)
        if not isinstance(final, FinalAcceptance) or type(final.passed) is not bool:
            raise TypeError("independent final verdict required")
        if (
            target.revision(deadline=deadline) != revision
            or source_bytes(clean.dir, self.path) != self.data
        ):
            raise ValueError("delivery changed during verification")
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
        final = pending.verify(self.request, self.directory, lambda: self.deadline)
        return final, dict(
            path=self.path,
            before=digest,
            candidate=sha256(data),
            comparison=comparison,
            published=final.passed and data != self.before,
            recovery=recovery,
            reserved_seconds=self.reserve,
        )
