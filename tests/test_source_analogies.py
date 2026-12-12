"""Source inference, isolated public checks and conservative delivery."""

from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from infinicoder.analysis.source_analogies import alternatives
from infinicoder.app.task_solver import SolvePolicy, inspect_task
from infinicoder.execution.workspace_tools import Workspace
from infinicoder.models.budget import ModelProfile
from infinicoder.planning.task_contract import TaskSpec
from infinicoder.runtime.agent_execution import CoreBudget, CoreRequest, UnsupportedCore
from infinicoder.search.analogy_repair import AnalogyRepair

SOURCE = b"""def display(item):
    return "%s/%s" % (item.site, item.title)


def lookup(item):
    return "%s/%s" % (item.site, item.key)
"""


def report(ok):
    result = dict(
        passed_cases=[dict(case_id="simple", input=1, expected=2, actual=2)],
        passed=1,
        failed=int(not ok),
        status="passed" if ok else "failed",
    )
    if ok:
        result["passed_cases"].append(dict(case_id="other", input=2, expected=4, actual=4))
        result["passed"] += 1
    else:
        result["witnesses"] = [dict(case="other", input=2, expected=4, actual=3)]
    return int(not ok), result


class SourceAnalogies(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name) / "workspace"
        root.mkdir()
        self.file = root / "impl.py"
        self.file.write_bytes(SOURCE)
        self.request = CoreRequest(
            TaskSpec("repair"), root, root.parent, ModelProfile(8192, 1024), CoreBudget(8, 60, 10)
        )

    def run_probe(self, probe, seconds=60):
        repair = AnalogyRepair("impl.py", probe)
        repair.validate(self.request)
        return repair.run(self.request, time.monotonic() + seconds)

    def test_unique_green_preserves_exact_bytes(self):
        source = SOURCE.replace(b"\n", b"\r\n").rstrip()
        self.file.write_bytes(source)
        self.file.chmod(0o750)
        mode = self.file.stat().st_mode

        def probe(trial, deadline):
            self.assertEqual(self.file.read_bytes(), source)
            return report(trial.count(b"item.key") == 2)

        result = self.run_probe(probe)
        self.assertEqual(result["status"], "delivered")
        self.assertEqual(len(result["attempts"]), 3)
        self.assertEqual(self.file.read_bytes(), source.replace(b"item.title", b"item.key"))
        self.assertEqual(self.file.stat().st_mode, mode)

    def test_passing_model_solution_wins_over_simpler_public_alternative(self):
        solution = SOURCE.replace(b"item.title", b"item.key or item.title")
        seen = []

        def check(data, deadline):
            seen.append(data)
            return report(b"item.key" in data.split(b"def lookup")[0])

        repair = AnalogyRepair("impl.py", check)
        original = repair.capture(self.request)
        self.file.write_bytes(solution)
        result = repair.run(self.request, time.monotonic() + 10, original=original)
        self.assertEqual(result["status"], "agent_passed")
        self.assertEqual(seen, [solution])
        self.assertEqual(self.file.read_bytes(), solution)

    def test_failed_model_solution_is_backed_up_before_verified_replacement(self):
        model = SOURCE.replace(b"item.title", b"item.other")
        repair = AnalogyRepair("impl.py", lambda data, _: report(data.count(b"item.key") == 2))
        original = repair.capture(self.request)
        self.file.write_bytes(model)
        result = repair.run(self.request, time.monotonic() + 10, original=original)
        self.assertEqual(result["status"], "delivered")
        self.assertEqual((self.request.state_dir / result["backup"]).read_bytes(), model)
        self.assertEqual(self.file.read_bytes(), SOURCE.replace(b"item.title", b"item.key"))

    def test_probe_failures_abstain_without_swallowing_cancellation(self):
        def fail(data, deadline):
            raise problem

        for problem in (RuntimeError("offline"), subprocess.CalledProcessError(1, "checker")):
            result = self.run_probe(fail)
            self.assertEqual(result["status"], "inconclusive")
            self.assertEqual(self.file.read_bytes(), SOURCE)
        problem = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_probe(fail)

    def test_revision_deadline_interrupts_large_file_reads(self):
        with self.file.open("wb") as stream:
            stream.truncate(3 * 1024**2)
        workspace = Workspace(self.request.workspace)
        with patch(
            "infinicoder.execution.workspace_tools.time.monotonic", side_effect=[0, 0, 0, 2]
        ):
            with self.assertRaises(TimeoutError):
                workspace.revision(deadline=1)

    def test_inspection_requires_target_and_separate_checkers(self):
        public = self.request.state_dir / "public.py"
        final = self.request.state_dir / "final.py"
        public.touch()
        final.touch()

        def selected(**inputs):
            result = inspect_task(
                self.request.spec,
                self.request.workspace,
                policy=SolvePolicy(backend="native", verify_analogies=True),
                **inputs,
            )
            return result["modules"]["source_analogies"]["selected"]

        self.assertFalse(selected())
        options = dict(implementation_paths=["impl.py"], public_check_script=public)
        self.assertFalse(selected(check_script=public, **options))
        self.assertTrue(selected(check_script=final, **options))

    def test_missing_contrast_ambiguity_and_expiry_leave_source_alone(self):
        for check, status in (
            (lambda data, _: report(True), "agent_passed"),
            (lambda data, _: report(False), "rejected"),
            (lambda data, _: report(data != SOURCE), "ambiguous"),
            (lambda data, _: (1, {"status": "failed"}), "inconclusive"),
        ):
            self.assertEqual(self.run_probe(check)["status"], status)
            self.assertEqual(self.file.read_bytes(), SOURCE)
        result = self.run_probe(lambda *_: self.fail("expired probe"), seconds=-1)
        self.assertFalse(result["attempts"])

    def test_changed_oracle_or_dependency_invalidates_delivery(self):
        def contradiction(data, deadline):
            code, result = report(data != SOURCE)
            if not code:
                result["passed_cases"][0]["actual"] = -1
            return code, result

        def drift(data, deadline):
            code, result = report(data != SOURCE)
            if not code:
                result["passed_cases"][0].update(expected=9, actual=9)
            return code, result

        def stale(data, deadline):
            self.file.with_name("helper.py").write_text("n = 2")
            return report(data.count(b"item.key") == 2)

        self.assertEqual(self.run_probe(contradiction)["status"], "inconclusive")
        self.assertEqual(self.run_probe(drift)["status"], "case_drift")
        self.assertEqual(self.run_probe(stale)["status"], "stale")
        self.assertEqual(self.file.read_bytes(), SOURCE)

    def test_sibling_copy_is_local_and_handles_byte_offsets(self):
        source = "def pack(a, b, out):\n    out[:a.size] = a\n    out[-b.size:] = 0  # tail\n"
        (edit,) = alternatives(source)
        self.assertEqual(edit.apply(source), source.replace("= 0", "= b"))
        self.assertFalse(
            alternatives(source.replace("    out[-", "    def nested():\n        out[-"))
        )
        unicode_source = SOURCE.decode().replace("%s/", "路径%s/")
        self.assertTrue(any("item.key" in e.replacement for e in alternatives(unicode_source)))

    def test_opt_in_requires_native_and_an_explicit_existing_target(self):
        self.assertFalse(SolvePolicy(backend="native").verify_analogies)
        with self.assertRaises(UnsupportedCore):
            SolvePolicy(backend="runtime", verify_analogies=True)
        with self.assertRaises(UnsupportedCore):
            AnalogyRepair("missing.py", report).validate(self.request)
        with self.assertRaises(ValueError):
            AnalogyRepair("../other.py", report).validate(self.request)
