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
from infinicoder.verification.verification import Snapshot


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
        """Only a completed action can supply a candidate for interrupted delivery."""
        self.checkpoint = None
        if output.get("exception_info") or output.get("returncode") is None:
            return
        try:
            data = source_bytes(self.draft.workspace, self.path)
        except (OSError, ValueError, UnsupportedCore):
            return  # A tool may temporarily remove or replace the target.
        if data != self.before:
            self.checkpoint = sha256(data)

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
        if recovery and sha256(data) != self.checkpoint:
            raise ValueError("no current completed edit for interrupted delivery")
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
            published=final.passed and data != self.before,
            recovery=recovery,
            reserved_seconds=self.reserve,
        )
