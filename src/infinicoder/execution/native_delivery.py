"""Separate exploratory writes from one explicitly declared source deliverable."""

from dataclasses import replace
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


class FileDelivery:
    """The verifier sees a clean checkout with only the tested source replaced."""

    def __init__(self, request, directory, deadline):
        self.deadline = deadline
        # Keep checkout, acceptance and publication inside the original wall budget.
        self.reserve = min(180.0, request.budget.wall_seconds * 0.2)
        self.coding_deadline = deadline - self.reserve
        self.checkpoint = None
        self.incomplete = False
        self._partial = None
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

    def observe(self, action, output):
        """Never let a later read turn a timed-out write into a completed edit."""
        self.checkpoint = None
        ordinary = self.recovery is not None and self.recovery.failure is None
        if ordinary:
            self._pre_recovery = None
        code = output.get("returncode")
        try:
            data = source_bytes(self.draft.workspace, self.path)
        except (OSError, ValueError, UnsupportedCore):
            self.incomplete = True
            return  # A tool may temporarily remove or replace the target.
        digest = sha256(data)
        if (
            output.get("exception_info")
            or output.get("timed_out")
            or type(code) is not int
            or code < 0
        ):
            self.incomplete = True
            self._partial = digest
            return
        if digest == self._partial:
            return
        self.incomplete = False
        self._partial = None
        if data != self.before:
            self.checkpoint = digest
            if ordinary:
                self._pre_recovery = data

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
        from infinicoder.execution.native_cpu import ScriptAcceptance

        self._check_origin()
        data = source_bytes(self.draft.workspace, self.path)
        if self.incomplete or (recovery and sha256(data) != self.checkpoint):
            raise ValueError("no current completed edit for interrupted delivery")
        data, comparison = self._select(data)
        clean = Snapshot(self.request.workspace, self.directory / "delivery")
        target = Workspace(clean.dir, [self.path], preserve_mode=True)
        digest = sha256(self.before)
        if data != self.before:
            target.replace_source(self.path, digest, data)
        revision = clean.revision()
        if time.monotonic() >= self.deadline:
            raise TimeoutError("delivery deadline exhausted before final check")
        checker = self.request.acceptance_adapter
        kwargs = {"deadline": self.deadline} if isinstance(checker, ScriptAcceptance) else {}
        final = checker.verify(replace(self.request, workspace=clean.dir), **kwargs)
        if not isinstance(final, FinalAcceptance) or type(final.passed) is not bool:
            raise TypeError("independent final verdict required")
        if clean.revision() != revision or source_bytes(clean.dir, self.path) != data:
            raise ValueError("delivery changed during verification")
        self._check_origin()
        if final.passed and data != self.before:
            self.origin.replace_source(self.path, digest, data, deadline=self.deadline)
        return final, dict(
            path=self.path,
            before=digest,
            candidate=sha256(data),
            comparison=comparison,
            published=final.passed and data != self.before,
            recovery=recovery,
            reserved_seconds=self.reserve,
        )
