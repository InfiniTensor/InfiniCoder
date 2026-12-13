"""Bounded, caller-authorized alternatives for publicly failing Native results."""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Callable

from infinicoder.analysis.source_analogies import MAX_ALTERNATIVES, alternatives, recovery_options
from infinicoder.execution.workspace_tools import ProcessCancelled, Workspace
from infinicoder.runtime.agent_execution import UnsupportedCore


class _StaleWorkspace(Exception):
    pass


def _target(workspace, path):
    if not isinstance(path, str) or not path.endswith(".py"):
        raise UnsupportedCore("one Python implementation path required")
    target = Workspace(workspace).path(path, write=True)
    if not target.is_file() or target.stat().st_nlink != 1:
        raise UnsupportedCore("expected a regular unlinked implementation file")
    return target


def validate_repair_inputs(workspace, paths, public_script, final_script):
    if len(paths) != 1:
        raise UnsupportedCore("source analogies require exactly one implementation path")
    _target(workspace, paths[0])
    for script in (public_script, final_script):
        if not script or not Path(script).is_file():
            raise UnsupportedCore("public and final scripts required outside the workspace")
        path = Path(script).absolute()
        if path.resolve().is_relative_to(Path(workspace).resolve()) or any(
            p.is_symlink() for p in (path, *path.parents)
        ):
            raise UnsupportedCore("expected standalone scripts outside the workspace")
    if Path(public_script).samefile(final_script):
        raise UnsupportedCore("public and independent scripts must be distinct")


def _cases(code, report):
    """Pin both test identity and oracle across the complete search."""
    if not isinstance(report, dict) or type(code) is not int:
        raise ValueError("invalid public result")
    cases = {}
    failures = set()
    for count, key, label in (
        ("passed", "passed_cases", "case_id"),
        ("failed", "witnesses", "case"),
    ):
        rows = report.get(key, [])
        if (
            not isinstance(rows, list)
            or type(report.get(count)) is not int
            or report[count] != len(rows)
        ):
            raise ValueError("incomplete public cases")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("invalid public case")
            name = row.get(label)
            if not isinstance(name, str) or not name.strip() or len(name) > 128 or name in cases:
                raise ValueError("missing or duplicate case identity")
            cases[name] = json.dumps(
                [row["input"], row["expected"]], sort_keys=True, allow_nan=False
            )
            actual = json.dumps(row["actual"], sort_keys=True, allow_nan=False)
            expected = json.dumps(row["expected"], sort_keys=True, allow_nan=False)
            if (actual == expected) != (count == "passed"):
                raise ValueError("case outcome contradicts its observation")
            if count == "failed":
                failures.add(name)
    if (
        not cases
        or code != int(bool(failures))
        or report.get("status") != ("failed" if failures else "passed")
        or any(report.get(key) for key in ("error", "errors", "skipped", "timed_out", "truncated"))
    ):
        raise ValueError("inconsistent public outcome")
    return cases, failures


@dataclass(frozen=True)
class AnalogyRepair:
    """The caller grants one file and a trusted read-only, isolated public probe.

    The probe receives full replacement bytes and an absolute monotonic deadline.
    It must bind those bytes over the target in the same exclusive workspace.
    """

    path: str
    probe: Callable[[bytes, float], tuple[int, dict]]

    def validate(self, request):
        if not callable(self.probe):
            raise UnsupportedCore("public probe required")
        if (
            request.spec.allowed_paths
            or getattr(getattr(request.context_adapter, "handoff_policy", None), "enabled", False)
            or any(
                item is not None
                for item in (
                    request.repair_adapter,
                    request.candidate_search,
                    request.implementation_proposal,
                )
            )
        ):
            raise UnsupportedCore("source analogies require the ordinary unscoped Native loop")
        _target(request.workspace, self.path)

    def capture(self, request):
        """Read the small authorized file without modifying the agent's input."""
        try:
            file = _target(request.workspace, self.path)
            if file.stat().st_size <= 128_000:
                return file.read_bytes()
        except (ValueError, OSError):
            pass
        return None

    def run(self, request, deadline, *, original=None):
        started = time.monotonic()
        cutoff = started + min(45, (deadline - started) / 4)
        attempts = []
        receipt = dict(path=self.path, attempts=attempts)
        try:
            if started >= deadline:
                raise TimeoutError
            receipt["status"] = self._try(request, cutoff, receipt, original)
        except _StaleWorkspace:
            receipt["status"] = "stale"
        except TimeoutError:
            receipt["status"] = "expired"
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            SyntaxError,
            RecursionError,
        ) as exc:
            receipt.update(status="inconclusive", error=type(exc).__name__)
        receipt["seconds"] = time.monotonic() - started
        return receipt

    def _try(self, request, cutoff, receipt, original):
        workspace = Workspace(
            request.workspace, [self.path], validate_python=True, preserve_mode=True
        )
        file = _target(request.workspace, self.path)
        if file.stat().st_size > 128_000:
            return "unsupported"
        raw = file.read_bytes()
        if original is None:
            original = raw
        current = raw.decode("utf-8")
        if not current.strip():
            return "unsupported"
        source = original.decode("utf-8")
        edits = alternatives(source)
        receipt.update(
            source_sha256=sha256(raw).hexdigest(),
            original_sha256=sha256(original).hexdigest(),
            candidates=len(edits),
        )
        if not edits:
            return "no_pattern"
        revision = workspace.revision(deadline=cutoff)

        def check(data, rule, line):
            if time.monotonic() >= cutoff:
                raise TimeoutError
            record = dict(rule=rule, line=line, sha256=sha256(data).hexdigest())
            receipt["attempts"].append(record)
            try:
                result = self.probe(data, cutoff)
            except ProcessCancelled:
                raise
            except (RuntimeError, subprocess.SubprocessError) as exc:
                record["probe_error"] = type(exc).__name__
                raise ValueError("public probe unavailable") from exc
            if time.monotonic() >= cutoff:
                raise TimeoutError
            cases, failed = _cases(*result)
            if workspace.revision(deadline=cutoff) != revision:
                raise _StaleWorkspace
            record.update(failed=sorted(failed), total=len(cases))
            return cases, failed

        cases_before, agent_failures = check(raw, "agent", None)
        if not agent_failures:
            return "agent_passed"
        failures = agent_failures
        if raw != original:
            base_cases, failures = check(original, "original", None)
            if base_cases != cases_before:
                return "case_drift"
        if not failures or len(failures) == len(cases_before):
            return "no_contrast"
        proposals = {}
        for edit in edits:
            candidate = edit.on_current(source, current)
            if candidate is not None:
                proposals[candidate] = edit
        if not proposals:
            return "conflict"
        # If the model already made the inferred edit, its remaining failures
        # may be caused by a different change. Only consider proven regressions.
        tested = set()
        winners = []

        def evaluate(options):
            for candidate, (edit, reverted) in options.items():
                if candidate == current or candidate in tested:
                    continue
                tested.add(candidate)
                compile(candidate, self.path, "exec", dont_inherit=True)
                cases, failed = check(candidate.encode(), edit.rule, edit.line)
                if reverted:
                    receipt["attempts"][-1]["reverted_lines"] = reverted
                if cases != cases_before:
                    return False
                if not failed:
                    winners.append((candidate, edit, reverted))
            return True

        if current not in proposals and not evaluate({c: (e, ()) for c, e in proposals.items()}):
            return "case_drift"
        if not winners and agent_failures - failures:
            reversals = {}
            for restored, option in recovery_options(source, current, proposals):
                if restored not in tested and restored != current:
                    reversals[restored] = option
                if len(tested) + len(reversals) > MAX_ALTERNATIVES:
                    return "ambiguous"
            if not evaluate(reversals):
                return "case_drift"
        if len(winners) != 1:
            return "ambiguous" if winners else "rejected"
        ((accepted, winner, reverted),) = winners
        if file.stat().st_nlink != 1:
            return "stale"
        if time.monotonic() >= cutoff:
            return "expired"
        if raw != original:
            backup = Path(request.state_dir) / "pre-repair-source.bin"
            fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            receipt["backup"] = backup.name
            if time.monotonic() >= cutoff:
                return "expired"
            if workspace.revision(deadline=cutoff) != revision:
                return "stale"
        receipt["change"] = workspace.edit(
            self.path,
            receipt["source_sha256"],
            old=current,
            new=accepted,
            deadline=cutoff,
        )
        receipt.update(line=winner.line, rule=winner.rule, reverted_lines=reverted)
        return "delivered"
