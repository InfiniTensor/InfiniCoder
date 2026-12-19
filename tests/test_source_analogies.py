"""Source inference, isolated public checks and conservative delivery."""

from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import py_compile
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from infinicoder.analysis.source_analogies import alternatives
from infinicoder.app.task_solver import SolvePolicy, inspect_task
from infinicoder.execution.workspace_tools import ProcessCancelled, Workspace
from infinicoder.models.budget import ModelProfile
from infinicoder.planning.task_contract import TaskSpec
from infinicoder.runtime.agent_execution import (
    CoreBudget,
    CoreRequest,
    ModelBinding,
    UnsupportedCore,
)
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
        if os.name == "posix":
            self.assertEqual((self.request.state_dir / result["backup"]).stat().st_mode & 0o077, 0)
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
        problem = ProcessCancelled("stop")
        with self.assertRaises(ProcessCancelled):
            self.run_probe(fail)

    def test_preserve_independent_changes_and_reject_overlapping_edits(self):
        original = SOURCE + b"\ndef total(a,b): return a-b\n"
        model = original.replace(b"a-b", b"a+b")
        self.file.write_bytes(model)
        repair = AnalogyRepair("impl.py", lambda data, _: report(data.count(b"item.key") == 2))
        result = repair.run(self.request, time.monotonic() + 30, original=original)
        self.assertEqual(result["status"], "delivered")
        self.assertEqual(self.file.read_bytes(), model.replace(b"item.title", b"item.key"))
        conflict = model.replace(b"item.title", b"item.title or item.alias")
        self.file.write_bytes(conflict)
        result = repair.run(self.request, time.monotonic() + 30, original=original)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(self.file.read_bytes(), conflict)

    def test_reverse_only_a_public_regression_and_keep_other_changes(self):
        original = SOURCE + b"\ndef extra(x): return x.ok\ndef total(a,b): return a-b\n"
        model = original.replace(b"x.ok", b"x.broken").replace(b"a-b", b"a+b")
        self.file.write_bytes(model)

        def check(data, deadline):
            _, result = report(data.count(b"item.key") == 2)
            if b"x.broken" in data:
                result["passed_cases"].pop(0)
                result["passed"] -= 1
                result["failed"] += 1
                result["status"] = "failed"
                result.setdefault("witnesses", []).append(
                    dict(case="simple", input=1, expected=2, actual=0)
                )
            return int(bool(result["failed"])), result

        repair = AnalogyRepair("impl.py", check)
        result = repair.run(self.request, time.monotonic() + 30, original=original)
        self.assertEqual(result["status"], "delivered")
        self.assertLessEqual(len(result["attempts"]), 6)
        self.assertEqual(
            self.file.read_bytes(),
            original.replace(b"item.title", b"item.key").replace(b"a-b", b"a+b"),
        )

    def test_narrow_a_bulk_rename_to_the_inferred_site(self):
        original = SOURCE + (
            b"\ndef caption(item): return item.title\n"
            b"def description(item): return item.title\n"
            b"def total(a,b): return a-b\n"
        )
        model = original.replace(b"item.title", b"item.key").replace(b"a-b", b"a+b")
        self.file.write_bytes(model)

        def check(data, deadline):
            if b"return item.key" not in data:
                return report(b"item.key" in data.split(b"def lookup")[0])
            code, result = report(False)
            result["passed_cases"] = [dict(case_id="other", input=2, expected=4, actual=4)]
            result["witnesses"] = [dict(case="simple", input=1, expected=2, actual=0)]
            return code, result

        result = AnalogyRepair("impl.py", check).run(
            self.request, time.monotonic() + 30, original=original
        )
        self.assertEqual(result["status"], "delivered")
        self.assertEqual(len(result["reverted_lines"]), 2)
        self.assertEqual(
            self.file.read_bytes(),
            original.replace(b"item.title", b"item.key", 1).replace(b"a-b", b"a+b"),
        )

    def test_existing_backup_is_not_overwritten(self):
        model = SOURCE.replace(b"item.title", b"item.other")
        self.file.write_bytes(model)
        backup = self.request.state_dir / "pre-repair-source.bin"
        backup.write_bytes(b"existing")
        result = AnalogyRepair("impl.py", lambda data, _: report(data.count(b"item.key") == 2)).run(
            self.request, time.monotonic() + 30, original=SOURCE
        )
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(backup.read_bytes(), b"existing")
        self.assertEqual(self.file.read_bytes(), model)

    def test_expiry_during_sync_does_not_commit(self):
        clock = SimpleNamespace(now=0)

        def slow_sync(fd):
            clock.now = 61

        with (
            patch("time.monotonic", side_effect=lambda: clock.now),
            patch("os.fsync", side_effect=slow_sync),
        ):
            result = self.run_probe(lambda data, _: report(data.count(b"item.key") == 2))
        self.assertEqual(result["status"], "expired")
        self.assertEqual(self.file.read_bytes(), SOURCE)
        self.assertFalse(list(self.file.parent.glob(".ic-edit-*")))

    def test_revision_deadline_interrupts_large_file_reads(self):
        with self.file.open("wb") as stream:
            stream.truncate(3 * 1024**2)
        workspace = Workspace(self.request.workspace)
        with patch(
            "infinicoder.execution.workspace_tools.time.monotonic", side_effect=[0, 0, 0, 2]
        ):
            with self.assertRaises(TimeoutError):
                workspace.revision(deadline=1)

    def test_timeout_setting_is_distinct_from_an_interrupted_run(self):
        from infinicoder.verification.verification import parse_test_summary, public_report_status

        code, result = report(True)
        result["timeout"] = 30
        self.assertEqual(public_report_status(code, result), "passed")
        self.assertEqual(parse_test_summary(json.dumps(result))["error"], 0)
        result["timeout"] = True
        self.assertEqual(public_report_status(code, result), "unknown")

    def test_incomplete_public_results_are_never_repair_evidence(self):
        from infinicoder.search.analogy_repair import _cases
        from infinicoder.verification.verification import parse_test_summary, public_report_status

        for flag in ("collection_error", "zero_tests", "timed_out", "truncated", "errors"):
            for ok in (False, True):
                code, result = report(ok)
                result[flag] = True
                with self.subTest(flag=flag, ok=ok):
                    self.assertEqual(public_report_status(code, result), "unknown")
                    self.assertTrue(parse_test_summary(json.dumps(result))["error"])
                    with self.assertRaises(ValueError):
                        _cases(code, result)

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
        self.assertFalse(
            selected(check_script=final, **dict(options, implementation_paths=["./impl.py"]))
        )
        self.assertFalse(selected(check_script=final, state_dir=public.parent, **options))
        for script in (public, final):
            with script.open("wb") as stream:
                stream.truncate(1024**2)
                self.assertTrue(selected(check_script=final, **options))
                stream.truncate(1024**2 + 1)
                self.assertFalse(selected(check_script=final, **options))
                stream.truncate(0)

    def test_cli_inspection_matches_api_without_creating_state(self):
        from infinicoder.app.solve_cli import main

        root = self.request.state_dir
        state = root / "new-state"
        spec, public, final = root / "spec.json", root / "public.py", root / "final.py"
        spec.write_text('{"task": "repair"}')
        public.touch()
        final.touch()
        for path in ("impl.py", "./impl.py"):
            api = inspect_task(
                self.request.spec,
                self.request.workspace,
                policy=SolvePolicy(backend="native", verify_analogies=True),
                implementation_paths=[path],
                public_check_script=public,
                check_script=final,
                state_dir=state,
            )
            args = [
                "inspect",
                "--workspace",
                str(self.request.workspace),
                "--spec",
                str(spec),
                "--state-dir",
                str(state),
                "--backend",
                "native",
                "--verify-analogies",
                "--implementation-path",
                path,
                "--public-check-script",
                str(public),
                "--check-script",
                str(final),
            ]
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(args), 0)
            modules = json.loads(stdout.getvalue())["modules"]
            self.assertEqual(modules, api["modules"])
            self.assertTrue(modules["public_feedback"]["selected"])
            self.assertTrue(modules["final_acceptance"]["selected"])
            self.assertEqual(modules["source_analogies"]["selected"], path == "impl.py")
            self.assertFalse(state.exists())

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


class NativePublicRepair(unittest.TestCase):
    def setUp(self):
        from namespace_support import require_namespace
        from infinicoder.verification.candidate_public_cpu import (
            CandidateCpuExecution,
            CandidateScriptAcceptance,
        )

        require_namespace()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        work = root / "work"
        work.mkdir()
        self.file = work / "impl.py"
        self.file.write_bytes(SOURCE)
        state = root / "state"
        public = root / "public.py"
        public.write_text(
            """import impl, json, sys
from types import SimpleNamespace
print("warning", file=sys.stderr)
ok, bad = [], []
for value in ["a", "b"]:
    item = SimpleNamespace(site="s", title="a", key=value)
    row = dict(input=value, expected="s/"+value, actual=impl.display(item))
    if row["actual"] == row["expected"]:
        ok.append(dict(case_id=value, **row))
    else:
        bad.append(dict(case=value, **row))
print(json.dumps(dict(status="failed" if bad else "passed", passed=len(ok), failed=len(bad),
                      passed_cases=ok, witnesses=bad)))
raise SystemExit(int(bool(bad)))
"""
        )
        final = root / "final.py"
        final.write_text(
            "from impl import display, lookup\n"
            "from types import SimpleNamespace\n"
            "item = SimpleNamespace(site='q', title='old', key='new')\n"
            "assert display(item) == lookup(item) == 'q/new'\n"
            "print('1 passed')\n"
        )
        execution = CandidateCpuExecution(root / "scratch", state)
        acceptance = CandidateScriptAcceptance(
            final,
            execution,
            public_script=public,
            workspace=work,
            state=state,
            coverage="display key",
            observed_paths=("impl.py",),
            feedback="reports",
        )
        binding = ModelBinding("test", {"api_base": "http://localhost"}, "unused")
        self.request = CoreRequest(
            TaskSpec("repair display"),
            work,
            state,
            ModelProfile(8192, 1024),
            CoreBudget(8, 60, 10),
            execution,
            SimpleNamespace(
                identity="fixed",
                validate=lambda req: None,
                open=lambda req, deadline: nullcontext(binding),
            ),
            acceptance,
        )

    def test_overlay_ignores_old_bytecode_and_preserves_mode(self):
        request = self.request
        request.state_dir.mkdir()
        self.file.chmod(0o755)
        py_compile.compile(
            str(self.file),
            doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
        )
        checker = request.acceptance_adapter
        probe = checker.public_raw.replace(
            b"ok, bad = [], []",
            b"import os\nassert os.stat(impl.__file__).st_mode & 0o777 == 0o755\nok, bad = [], []",
        )
        (request.state_dir / "caller-public-check.py").write_bytes(probe)
        with patch.object(checker, "public_raw", probe):
            code, result = checker.probe_source(
                SOURCE.replace(b"item.title", b"item.key"), time.monotonic() + 10
            )
        self.assertEqual((code, result["passed"]), (0, 2))
        self.assertEqual(self.file.read_bytes(), SOURCE)

    def test_reports_close_before_repair_and_independent_acceptance(self):
        try:
            from infinicoder.runtime.native_agent import NativeAgent
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        from infinicoder.runtime.native_run import NativeRunCore

        request = self.request
        checker = request.acceptance_adapter

        def probe(data, deadline):
            lifecycle = request.state_dir / "public-reports" / "lifecycle.json"
            self.assertTrue(json.loads(lifecycle.read_bytes())["closed"])
            return checker.probe_source(data, deadline)

        request = replace(request, analogy_repair=AnalogyRepair("impl.py", probe))
        with patch.object(NativeAgent, "run", return_value={"exit_status": "Submitted"}):
            outcome = NativeRunCore().run(request)
        self.assertTrue(outcome.success, outcome)
        self.assertEqual(outcome.native_result["analogy_repair"]["status"], "delivered")
        self.assertEqual(outcome.agent_calls, 0)

    def test_probe_cancellation_skips_final_acceptance(self):
        try:
            from infinicoder.runtime.native_agent import NativeAgent
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        from infinicoder.runtime.native_run import NativeRunCore

        def cancel(data, deadline):
            raise ProcessCancelled("stop")

        request = replace(self.request, analogy_repair=AnalogyRepair("impl.py", cancel))
        with patch.object(NativeAgent, "run", return_value={"exit_status": "Submitted"}):
            outcome = NativeRunCore().run(request)
        self.assertEqual(outcome.exit_reason, "Interrupted")
        self.assertIsNone(outcome.final_acceptance)
        self.assertEqual(self.file.read_bytes(), SOURCE)
