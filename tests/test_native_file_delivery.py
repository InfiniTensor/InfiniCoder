import tempfile
from contextlib import contextmanager
from dataclasses import replace
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from infinicoder.execution.native_delivery import FileDelivery
from infinicoder.models.budget import ModelProfile
from infinicoder.planning.task_contract import TaskSpec
from infinicoder.runtime.agent_execution import CoreBudget, CoreRequest, FinalAcceptance


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.workspace = root / "project"
        self.workspace.mkdir()
        self.source = self.workspace / "api.py"
        self.source.write_bytes(b"old")
        (self.workspace / "test_user.py").write_bytes(b"user")
        self.check = Mock()
        request = CoreRequest(
            TaskSpec("Fix api.py"),
            self.workspace,
            root / "state",
            ModelProfile(16384, 4096),
            CoreBudget(),
            acceptance_adapter=self.check,
            delivery_path="api.py",
        )
        self.delivery = FileDelivery(request, root / "private", time.monotonic() + 30)
        draft = self.delivery.draft.workspace
        (draft / "api.py").write_bytes(b"new")
        (draft / "test_debug.py").write_bytes(b"temporary")
        (draft / "test_user.py").unlink()

    def test_only_clean_verified_bytes_reach_original(self):
        def verify(request):
            self.assertFalse((request.workspace / "test_debug.py").exists())
            self.assertEqual((request.workspace / "test_user.py").read_bytes(), b"user")
            self.assertEqual((request.workspace / "api.py").read_bytes(), b"new")
            self.assertEqual(self.source.read_bytes(), b"old")
            return FinalAcceptance(True, "external")

        self.check.verify.side_effect = verify
        self.delivery.observe({}, dict(returncode=0))
        result, receipt = self.delivery.verify()
        self.assertTrue(result.passed and receipt["published"])
        self.check.verify.assert_called_once()
        self.assertEqual(self.source.read_bytes(), b"new")
        self.assertFalse((self.workspace / "test_debug.py").exists())
        self.assertEqual((self.workspace / "test_user.py").read_bytes(), b"user")

    def test_delivery_target_is_also_the_observed_implementation(self):
        from infinicoder.app.task_solver import SolvePolicy, inspect_task
        from infinicoder.runtime.agent_execution import UnsupportedCore

        policy = SolvePolicy(backend="native", delivery_path="api.py")
        spec = self.delivery.request.spec
        report = inspect_task(spec, self.workspace, policy=policy)
        self.assertEqual(report["source_paths"], ["api.py"])
        with self.assertRaises(UnsupportedCore):
            inspect_task(spec, self.workspace, policy=policy, implementation_paths=["other.py"])
        with self.assertRaises(ValueError):
            SolvePolicy(backend="native", delivery_path="../api.py")

    def test_rejected_candidate_is_private(self):
        self.check.verify.return_value = FinalAcceptance(False, "external")
        self.delivery.observe({}, dict(returncode=0))
        result, receipt = self.delivery.verify()
        self.assertFalse(result.passed)
        self.assertFalse(receipt["published"])
        self.assertEqual(self.source.read_bytes(), b"old")

    def test_recovery_never_publishes_stale_or_partial_edits(self):
        draft = self.delivery.draft.workspace / "api.py"
        self.delivery.observe({}, {"returncode": 0})
        draft.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "completed edit"):
            self.delivery.verify(recovery="coding_deadline")
        self.delivery.observe({}, {"returncode": -1, "exception_info": "timeout"})
        with self.assertRaisesRegex(ValueError, "completed edit"):
            self.delivery.verify(recovery="coding_deadline")
        self.check.verify.assert_not_called()
        self.assertEqual(self.source.read_bytes(), b"old")

    def test_late_verdict_cannot_publish(self):
        def late(request):
            self.delivery.deadline = time.monotonic() - 1
            return FinalAcceptance(True, "late")

        self.check.verify.side_effect = late
        self.delivery.observe({}, dict(returncode=0))
        with self.assertRaises(TimeoutError):
            self.delivery.verify()
        self.assertEqual(self.source.read_bytes(), b"old")

    def test_runtime_rejects_native_delivery_contract(self):
        from infinicoder.runtime.agent_execution import UnsupportedCore, validate_runtime_request

        request = replace(self.delivery.request, acceptance_adapter=None)
        with self.assertRaises(UnsupportedCore):
            validate_runtime_request(request, object())
        with self.assertRaises(UnsupportedCore):
            validate_runtime_request(replace(request, delivery_path=None, draft_factory=Mock()), object())

    def test_failed_writes_stay_unpublishable_after_a_successful_read(self):
        draft = self.delivery.draft.workspace / "api.py"
        for result in (
            dict(returncode=1), dict(returncode=124), dict(returncode=143),
            dict(returncode=-1, exception_info="timeout"),
            dict(returncode=125, output_limit_exceeded=True),
        ):
            with self.subTest(result=result):
                draft.write_text(f"partial {result['returncode']}")
                self.delivery.observe({}, result)
                self.delivery.observe({}, dict(returncode=0))
                with self.assertRaisesRegex(ValueError, "completed edit"):
                    self.delivery.verify()
        self.check.verify.assert_not_called()
        self.assertEqual(self.source.read_bytes(), b"old")

    def test_temporary_move_preserves_the_status_of_the_restored_bytes(self):
        draft = self.delivery.draft.workspace / "api.py"
        for code in (1, 0):
            with self.subTest(code=code):
                draft.write_text(f"change {code}")
                self.delivery.observe({}, dict(returncode=code))
                checkpoint = self.delivery.checkpoint
                self.assertEqual(checkpoint is None, code != 0)
                moved = draft.rename(draft.with_suffix(".tmp"))
                self.delivery.observe({}, dict(returncode=0))
                self.assertIsNone(self.delivery.checkpoint)
                moved.rename(draft)
                self.delivery.observe({}, dict(returncode=0))
                self.assertEqual(self.delivery.checkpoint, checkpoint)

    def test_interrupted_read_preserves_the_last_completed_edit(self):
        self.check.verify.return_value = FinalAcceptance(True, "external")
        self.delivery.observe({}, dict(returncode=0))
        self.delivery.observe({}, dict(returncode=124, timed_out=True))
        _, receipt = self.delivery.verify(recovery="coding_deadline")
        self.assertTrue(receipt["published"])
        self.assertEqual(self.source.read_bytes(), b"new")

    def test_unobserved_changes_cannot_be_delivered_on_normal_exit(self):
        self.delivery.observe({}, dict(returncode=0))
        (self.delivery.draft.workspace / "api.py").write_bytes(b"unobserved")
        with self.assertRaisesRegex(ValueError, "completed edit"):
            self.delivery.verify()
        self.check.verify.assert_not_called()

    def test_recovery_compares_the_same_public_check_before_one_final(self):
        from namespace_support import require_namespace
        from infinicoder.memory.native_window import NativeWindow
        from infinicoder.runtime.native_progress import NativeProgress
        from infinicoder.verification.candidate_public_cpu import (
            CandidateCpuExecution,
            CandidateScriptAcceptance,
        )

        require_namespace()
        root = self.workspace.parent
        state = root / "state"
        state.mkdir()
        public = root / "public.py"
        public.write_text(
            "import api, json\n"
            "bad = int(api.value != 42)\n"
            "print(json.dumps(dict(status='failed' if bad else 'passed', passed=1-bad, failed=bad)))\n"
            "raise SystemExit(bad)\n"
        )
        final = root / "final.py"
        final.write_text("import api\nassert api.value == 42\nprint('1 passed')\n")
        execution = CandidateCpuExecution(root / "scratch", state)
        checker = CandidateScriptAcceptance(
            final,
            execution,
            public_script=public,
            workspace=self.workspace,
            state=state,
            coverage="value",
            observed_paths=("api.py",),
            feedback="reports",
        )
        request = replace(
            self.delivery.request, acceptance_adapter=checker, budget=CoreBudget(8, 30, 10)
        )
        deadline = time.monotonic() + request.budget.wall_seconds
        delivery = FileDelivery(request, root / "selection", deadline)
        window = NativeWindow(
            lambda packet, _: sum(len(m["content"]) for m in packet), lambda p: p, 512, deadline
        )
        delivery.recovery = window.recovery
        draft = delivery.draft.workspace
        monitor = NativeProgress(draft, delivery, window=window)
        source = draft / "api.py"
        source.write_bytes(b"value = 42\n")
        monitor.observe({}, dict(returncode=0))
        prefix = [dict(role="system", content="rules"), dict(role="user", content="task")]
        window(
            prefix + [dict(role="assistant", content="read"), dict(role="user", content="x" * 2000)]
        )
        source.write_bytes(b"value = 41\n")
        monitor.observe({}, dict(returncode=0))
        with checker.public_command(request, deadline):
            pass
        with patch.object(checker, "probe_source", return_value=(0, {"status": "passed"})):
            current, evidence = delivery._select(source.read_bytes())
            self.assertEqual(current, source.read_bytes())
            self.assertEqual(evidence["checks"][0]["status"], "unknown")
        with patch.object(
            checker,
            "probe_source",
            side_effect=[
                (1, {"status": "failed", "failed": 2, "passed": 0}),
                (0, {"status": "passed", "passed": 1, "failed": 0}),
            ],
        ):
            _, evidence = delivery._select(source.read_bytes())
            self.assertEqual(evidence["reason"], "different_test_counts")
        with patch.object(checker, "probe_source", side_effect=[
            (1, {"status": "failed", "failed": 1}),
            (0, {"status": "passed", "passed": 1}),
        ]):
            current, evidence = delivery._select(source.read_bytes())
            self.assertEqual(current, source.read_bytes())
            self.assertEqual(evidence["selected"], "after")
        with patch.object(checker, "verify", wraps=checker.verify) as verify:
            result, receipt = delivery.verify()
        verify.assert_called_once()
        self.assertTrue(result.passed)
        self.assertEqual(receipt["comparison"]["selected"], "before")
        self.assertEqual(self.source.read_bytes(), b"value = 42\n")
        self.assertEqual(source.read_bytes(), b"value = 41\n")

    @unittest.skipUnless(sys.platform == "linux", "Linux Native loop")
    def test_submission_through_native_loop(self):
        result = self.run_delivery().native_result
        self.assertTrue(result["stall_monitor_bound"])
        self.assertEqual(result["delivery_path"], "api.py")

    @unittest.skipUnless(sys.platform == "linux", "Linux Native loop")
    def test_request_timeout_still_requires_final_verification(self):
        from infinicoder.models.model_client import ProviderError

        outcome = self.run_delivery(ProviderError(504, "http_error"))
        self.assertTrue(outcome.native_result["loop_policy"]["detect_stalls"])
        self.assertEqual(outcome.native_result["delivery"]["recovery"], "request_timeout")
        self.assertEqual(outcome.exit_reason, "ProviderError")

    @unittest.skipUnless(sys.platform == "linux", "Linux Native loop")
    def test_cancel_after_edit_does_not_publish(self):
        self.run_delivery(KeyboardInterrupt(), cancelled=True)

    @unittest.skipUnless(sys.platform == "linux", "Linux Native loop")
    def test_last_command_timeout_blocks_publication_even_at_step_limit(self):
        self.run_delivery(partial=True)

    @unittest.skipUnless(sys.platform == "linux", "Linux Native loop")
    def test_local_window_overflow_keeps_completed_edit_for_final(self):
        from infinicoder.memory.native_memory import MemoryCapacityError

        result = self.run_delivery(MemoryCapacityError("no room"))
        self.assertEqual(result.native_result["delivery"]["recovery"], "context_overflow")

    def run_delivery(self, interruption=None, cancelled=False, partial=False):
        from namespace_support import require_native_text

        require_native_text()
        from infinicoder.app.native_api import run_native
        from infinicoder.execution.native_sandbox import NativeSandboxExecution
        from infinicoder.runtime.agent_execution import ModelBinding
        from infinicoder.runtime.native_environment import NativeEnvironment

        class Adapter:
            identity = "local-test"

            def validate(self, request):
                pass

            @contextmanager
            def open(self, request, deadline):
                yield ModelBinding("example", {"api_base": "http://127.0.0.1:1/v1"}, "test-ledger")

            @contextmanager
            def public_command(self, request, deadline):
                yield "check"

            def verify(self, request):
                root = request.workspace
                clean = (root / "api.py").read_bytes() == b"new" and not (root / "x.py").exists()
                return FinalAcceptance(clean, "verified")

        class Execution(NativeSandboxExecution):
            @contextmanager
            def open(self, request, deadline):
                class Environment(NativeEnvironment):
                    def execute(self, action, **kwargs):
                        (request.workspace / "x.py").touch()
                        (request.workspace / "api.py").write_bytes(b"new")
                        if partial:
                            return dict(output="", returncode=-1, exception_info="command deadline exceeded")
                        if interruption is not None:
                            return dict(output="", returncode=0, exception_info="")
                        self._check_finished(
                            dict(output="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", returncode=0)
                        )

                yield Environment()

        request = replace(
            self.delivery.request,
            budget=CoreBudget(1 if partial else 3, 30, 10),
            execution_adapter=Execution(lambda *_: [], self.workspace.parent / "scratch"),
            transport_adapter=Adapter(),
            acceptance_adapter=Adapter(),
        )
        response = dict(role="assistant", content="done", extra=dict(actions=[{"command": "edit"}]))
        with patch(
            "infinicoder.models.infinilm_client.InfiniLMTextModel.query",
            side_effect=[response, interruption],
        ):
            outcome = run_native(request)
        if partial:
            self.assertEqual(outcome.exit_reason, "LimitsExceeded")
            self.assertIsNone(outcome.final_acceptance)
            self.assertIn("completed edit", outcome.acceptance_error)
            self.assertEqual(self.source.read_bytes(), b"old")
            return
        if cancelled:
            self.assertEqual(outcome.exit_reason, "Interrupted")
            self.assertIsNone(outcome.final_acceptance)
            self.assertEqual(self.source.read_bytes(), b"old")
            return
        self.assertTrue(outcome.success, outcome)
        self.assertEqual(outcome.agent_calls, 1 + int(interruption is not None))
        self.assertEqual(self.source.read_bytes(), b"new")
        self.assertFalse((self.workspace / "x.py").exists())
        return outcome

    def test_disposable_sqlite_indexes_are_not_business_inputs(self):
        from contextlib import closing
        import shutil
        import sqlite3
        from namespace_support import require_namespace
        from infinicoder.execution.native_cpu import CpuExecution, ScriptAcceptance

        require_namespace()
        root = self.workspace.parent
        with closing(sqlite3.connect(root / "source.db")) as db:
            db.executescript("pragma journal_mode=wal; create table rates(n); insert into rates values(2);")
            for suffix in ("", "-wal"):
                shutil.copyfile(root / ("source.db" + suffix), self.workspace / ("rates" + suffix))
            db.execute("pragma wal_checkpoint(TRUNCATE)").fetchall()
            for suffix in ("", "-shm"):
                shutil.copyfile(root / ("source.db" + suffix), self.workspace / ("settled" + suffix))
        index = self.workspace / "rates-shm"
        index.touch()
        state = root / "state"
        state.mkdir()
        script = root / "final.py"
        script.write_text(
            "import sqlite3\n"
            "for name in ('rates', 'settled'):\n"
            "    db = sqlite3.connect(f'file:{name}?mode=ro', uri=True)\n"
            "    assert db.execute('select n from rates').fetchone() == (2,)\n"
            "    db.close()\nprint('2 passed')\n"
        )
        checker = ScriptAcceptance(script, CpuExecution(root / "scratch"))
        request = replace(self.delivery.request, acceptance_adapter=checker)
        deadline = time.monotonic() + 30
        delivery = FileDelivery(request, root / "database", deadline)
        (delivery.draft.workspace / "api.py").write_bytes(b"new")
        delivery.observe({}, dict(returncode=0))
        with checker.public_command(request, deadline):
            result, receipt = delivery.verify()
        self.assertTrue(result.passed and receipt["published"])
        self.assertEqual(index.read_bytes(), b"")
        self.assertFalse((self.workspace / "settled-wal").exists())

    def test_dependency_change_invalidates_verdict(self):
        def concurrent(request):
            (self.workspace / "test_user.py").write_bytes(b"edit")
            return FinalAcceptance(True, "external")

        self.check.verify.side_effect = concurrent
        self.delivery.observe({}, dict(returncode=0))
        with self.assertRaisesRegex(ValueError, "workspace changed"):
            self.delivery.verify()
        self.assertEqual(self.source.read_bytes(), b"old")
        self.assertEqual((self.workspace / "test_user.py").read_bytes(), b"edit")

    def test_checkout_comparison_respects_worktree_metadata_and_internal_links(self):
        from infinicoder.verification.verification import Snapshot

        (self.workspace / ".git").write_text("gitdir: ../repo/.git/worktrees/project\n")
        (self.workspace / "data").mkdir()
        business = self.workspace / "data/state.sqlite"
        business.write_bytes(b"business input")
        if sys.platform == "linux":
            (self.workspace / "alias.py").symlink_to(self.source)
            (self.workspace / "data/v1").mkdir()
            (self.workspace / "current").symlink_to("data/v1", target_is_directory=True)
            (self.workspace / "state.sqlite").write_bytes(b"different input")
            (self.workspace / "config").symlink_to("current/../state.sqlite")
            (self.workspace / "primary").symlink_to("current/../../state.sqlite")
            (self.workspace / "latest").hardlink_to(business)
            (self.workspace.parent / "cache").hardlink_to(business)
            snapshot = Snapshot(self.workspace, self.workspace.parent / "view", native=True)
            alias = snapshot.dir / "alias.py"
            before = snapshot.revision()
            with snapshot.mounted_at("/workspace"):
                self.assertEqual(alias.readlink(), Path("/workspace/api.py"))
            self.assertTrue(alias.samefile(snapshot.dir / "api.py"))
            self.assertEqual(snapshot.revision(), before)
        delivery = FileDelivery(
            self.delivery.request, self.workspace.parent / "second", time.monotonic() + 30
        )
        (delivery.draft.workspace / "api.py").write_bytes(b"new")
        delivery.observe({}, dict(returncode=0))

        def verify(request):
            self.assertFalse((request.workspace / ".git").exists())
            if sys.platform == "linux":
                self.assertEqual((request.workspace / "config").read_bytes(), business.read_bytes())
                self.assertEqual((request.workspace / "primary").read_bytes(), b"different input")
                latest = request.workspace / "latest"
                self.assertTrue(latest.samefile(request.workspace / "config"))
                self.assertFalse(latest.samefile(business))
                self.assertEqual(latest.stat().st_nlink, business.stat().st_nlink)
                self.assertTrue((request.workspace / "alias.py").readlink().is_absolute())
            self.assertEqual(
                (request.workspace / "data/state.sqlite").read_bytes(), business.read_bytes()
            )
            return FinalAcceptance(True, "external")

        self.check.verify.side_effect = verify
        result, receipt = delivery.verify()
        self.assertTrue(result.passed and receipt["published"])
        self.assertEqual(self.source.read_bytes(), b"new")
