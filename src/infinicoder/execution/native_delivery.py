"""Separate exploratory writes from one explicitly declared source deliverable."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import os
import shutil
import stat
from tempfile import TemporaryDirectory
import time

from infinicoder.execution.workspace_tools import Workspace, sha256, tree_copier, write_run_record
from infinicoder.runtime.agent_execution import (
    CoreDeadline,
    FinalAcceptance,
    UnsupportedCore,
    validate_native_request,
    validate_observation_path,
)
from infinicoder.verification.verification import Snapshot, link_store, public_cases, public_report_status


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


def _validate_draft(roots, check_time):
    """Only commit trees that the next action can back up without following links."""
    links = {}
    pending = list(roots)
    while pending:
        check_time()
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                check_time()
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    continue
                if stat.S_ISDIR(info.st_mode):
                    pending.append(entry.path)
                elif stat.S_ISREG(info.st_mode) and os.access(entry.path, os.R_OK):
                    if info.st_nlink > 1:
                        key = info.st_dev, info.st_ino
                        links[key] = links.get(key, info.st_nlink) - 1
                else:
                    raise ValueError("draft requires readable regular files")
    if any(links.values()):
        raise ValueError("draft hard link leaves the writable mounts")


class EditCheckpoint:
    """Commit successful actions on a private draft. Failed actions leave no files behind."""

    def __init__(self, root, path, original):
        self.root = Path(root)
        self.path = path
        self.original = self.seen = self._certified = original
        self._available = True
        self.managed = False

    @property
    def completed(self):
        return self._certified if self._available else None

    @contextmanager
    def action(self, scratch, deadline):
        """Snapshot both writable mounts before launch, outside the sandbox.

        Only private checkout roots are admitted. A rollback error aborts this
        run with publication disabled, even when the target still looks valid.
        """
        self.managed = True

        def check_time():
            if time.monotonic() >= deadline:
                raise CoreDeadline("action snapshot deadline exceeded")

        def entries(folder, names):
            check_time()
            return ()

        copy = tree_copier(check_time)
        with ExitStack() as stack:
            backups = []
            roots = [self.root, Path(scratch)]
            aliases = link_store(self.root)
            if aliases.exists():
                roots.append(aliases)
            for root in roots:
                temp = stack.enter_context(TemporaryDirectory(dir=root.parent, prefix=".action-"))
                backup = Path(temp) / "before"
                shutil.copytree(root, backup, symlinks=True, copy_function=copy, ignore=entries)
                backups.append((root, backup))
            result = {}
            commit = False
            try:
                yield result
                if self._success(result):
                    try:
                        _validate_draft(roots, check_time)
                    except (OSError, ValueError) as exc:
                        result.update(returncode=1, exception_info=f"Unusable draft: {exc}")
                    else:
                        commit = True
            finally:
                if not commit:
                    available, self._available = self._available, False
                    for root, backup in backups:
                        root.rename(backup.parent / "discard")
                        backup.rename(root)
                    self._available = available
                else:
                    self.observe(result)

    @staticmethod
    def _success(output):
        code = output.get("returncode")
        return (
            type(code) is int and code == 0 and not output.get("exception_info")
            and not output.get("timed_out") and not output.get("output_limit_exceeded")
        )

    def accept_repair(self, change):
        if (
            self.completed is not None and change["before"] == self.completed
            and Path(change["path"]) == Path(self.path)
        ):
            self.observe({"returncode": 0})
            if self.completed != change["after"]:
                self._certified = None

    def observe(self, output):
        """Record a controller edit or an adapter result without a managed transaction."""
        try:
            data = source_bytes(self.root, self.path)
        except (OSError, ValueError, UnsupportedCore):
            self._available = False
            return
        self._available = True
        digest = sha256(data)
        if digest != self.seen:
            self.seen = digest
            self._certified = digest if self._success(output) else None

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
                origin.input_revision(deadline=deadline) != self.revision
                or sha256(source_bytes(request.workspace, self.path)) != self.before
            ):
                raise ValueError("workspace changed during isolated execution")

        check_origin()
        with TemporaryDirectory(dir=directory, prefix="accept-") as folder:
            final = self._check_overlay(request, origin, Path(folder) / "source", deadline)
        # Release the checkout before committing. No cleanup failure may turn a
        # successful replacement into a reported rejection.
        deadline = min(deadline, deadline_at())
        if final.passed and sha256(self.data) != self.before:
            # A managed run has already claimed this marker. Persist the two
            # possible states before the atomic source replacement, so a crash
            # before the final receipt can be reconciled without replay.
            marker = Path(request.state_dir) / "native-run.json"
            if marker.is_file():
                write_run_record(marker, dict(
                    status="publishing", path=self.path, before=self.before,
                    candidate=sha256(self.data), revision=self.revision,
                ))
            origin.replace_source(
                self.path, self.before, self.data, deadline=deadline, expected_revision=self.revision
            )
        else:
            check_origin()
        return final

    def _check_overlay(self, request, origin, directory, deadline):
        from infinicoder.execution.native_cpu import ScriptAcceptance

        clean = Snapshot(request.workspace, directory, native=True)
        target = Workspace(clean.dir, [self.path], preserve_mode=True)
        if target.input_revision(deadline=deadline) != origin.input_revision(deadline=deadline, snapshot=True):
            raise ValueError("workspace changed during checkout")
        changed = sha256(self.data) != self.before
        if changed:
            target.replace_source(self.path, self.before, self.data, deadline=deadline)
        revision = target.input_revision(deadline=deadline)
        checker = request.acceptance_adapter
        kwargs = {"deadline": deadline} if isinstance(checker, ScriptAcceptance) else {}
        if getattr(type(checker), "verify", None) is ScriptAcceptance.verify:
            kwargs["pending_path"] = self.path
            kwargs["pending_revision"] = revision
        final = checker.verify(replace(request, workspace=clean.dir), **kwargs)
        if not isinstance(final, FinalAcceptance) or type(final.passed) is not bool:
            raise TypeError("independent final verdict required")
        if (
            target.input_revision(deadline=deadline) != revision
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
        self.revision = self.origin.input_revision(deadline=deadline)
        checkout = Snapshot(request.workspace, self.directory / "draft", native=True)
        checkout.mount_at("/workspace")
        work = checkout.dir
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
        if not self.edits.managed:
            self.edits.observe(output)
        if self.recovery is not None and self.recovery.failure is None:
            self._pre_recovery = source_bytes(self.draft.workspace, self.path) if self.checkpoint else None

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
        identities = []
        try:
            for source, expected in ((data, "failed"), (prior, "passed")):
                cutoff = min(self.coding_deadline, time.monotonic() + remaining / 2)
                code, report = checker.probe_source(source, cutoff)
                if time.monotonic() >= cutoff:
                    raise TimeoutError("comparison timeout")
                result = public_report_status(code, report, require_counts=True)
                record["checks"].append(dict(source=sha256(source), status=result))
                if result != expected:
                    return data, record
                detailed = "witnesses" in report or "passed_cases" in report
                identities.append(public_cases(code, report)[0] if detailed else None)
                coverage.add(
                    (report.get("passed", 0) + report.get("failed", 0), report.get("skipped", 0))
                )
        except (OSError, ValueError, KeyError, TypeError) as error:
            record["reason"] = type(error).__name__
            return data, record
        if len(coverage) != 1:
            record["reason"] = "different_test_counts"
            return data, record
        if identities[0] != identities[1]:
            record["reason"] = "different_test_cases"
            return data, record
        self._check_origin()
        record["selected"] = "before"
        return prior, record

    def _check_origin(self):
        if (
            self.origin.input_revision(deadline=self.deadline) != self.revision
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
