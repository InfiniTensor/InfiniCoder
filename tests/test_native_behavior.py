import json
import tempfile
import time
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from infinicoder.execution.native_cpu import CpuExecution
from infinicoder.planning.task_contract import TaskSpec
from infinicoder.runtime.native_behavior import BehaviorReview
from infinicoder.runtime.native_edit_review import NativeEditReview


class BehaviorReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "project"
        self.root.mkdir()
        self.api = self.root / "layout.py"
        self.api.write_text("from totals import size\n")
        self.source = self.root / "totals.py"
        self.source.write_text("def size(values): return 0\n")

    def review(self, task):
        spec = TaskSpec(task)
        editor = NativeEditReview(spec, self.root, time.monotonic() + 60)
        request = SimpleNamespace(
            workspace=self.root, spec=spec, execution_adapter=CpuExecution(self.root.parent / "tmp")
        )
        return BehaviorReview.bind(request, editor, editor.deadline)

    def test_ambiguous_targets_do_not_start_checks(self):
        self.assertIsNone(self.review("Keep interfaces of layout.size and totals.size."))
        self.assertIsNone(self.review("Preserve public interfaces."))

    def test_diagnostic_limit_is_local_to_the_sandbox(self):
        from namespace_support import require_namespace, require_native_text

        require_native_text()
        require_namespace()
        import resource

        parent = resource.getrlimit(resource.RLIMIT_AS)
        limit = 128 * 1024**2
        request = SimpleNamespace(workspace=self.root, state_dir=self.root.parent / "state")
        execution = CpuExecution(self.root.parent / "scratch", command_address_space_bytes=limit)
        with execution.open(request, time.monotonic() + 30) as env:
            failed = env.execute({"command": "python -c 'bytearray(256 * 1024**2)'"})
            self.assertNotEqual(failed["returncode"], 0)
            self.assertIn("MemoryError", failed["output"])
            ok = env.execute({"command": "python -c 'print(2+2)'"})
            self.assertEqual(ok["returncode"], 0)
            pipeline = env.execute({"command": 'yes | head -n1; echo "${PIPESTATUS[@]}"'})
            self.assertEqual(pipeline["output"].splitlines(), ["y", "141 0"])
        self.assertEqual(resource.getrlimit(resource.RLIMIT_AS), parent)
        records = (request.state_dir / "native-execution.jsonl").read_text().splitlines()
        self.assertEqual(
            [json.loads(line)["command_address_space_bytes"] for line in records], [limit] * 3
        )

    def test_ordinary_work_is_uninterrupted_without_evidence(self):
        review = self.review("Fix layout.size. Keep the public interface.")
        self.assertIsNone(review.observe(1))
        self.assertIsNone(review.observe(2, submitting=True))
        self.assertEqual(review.events, [])

    @contextmanager
    def isolated(self):
        from namespace_support import require_namespace, require_native_text

        require_native_text()
        require_namespace()
        review = self.review("Fix layout.size. Preserve interfaces.\nassert layout.size([1]) == 1")
        request = review.request
        request.state_dir = self.root.parent / "state"
        request.budget = SimpleNamespace(max_model_calls=20)
        request.model_profile = SimpleNamespace(output_reserve=1024)
        request.transport_adapter = SimpleNamespace(
            remaining_physical_calls=lambda: 18, limit_request=lambda **kwargs: nullcontext()
        )
        with request.execution_adapter.open(request, review.deadline) as env:
            editor = NativeEditReview(request.spec, self.root, review.deadline)
            agent = SimpleNamespace(env=env, edit_review=editor, progress=None, n_calls=2)
            with review.protect(agent):
                self.assertIn("failed twice", review.observe(2, submitting=True))
                self.assertNotEqual(review.root, self.root)
                self.assertEqual(editor.workspace, review.root)
                yield review, env
            self.assertEqual(editor.workspace, self.root)
            self.assertEqual(review.root, self.root)

    def test_second_hint_does_not_refresh_the_shared_repair_allowance(self):
        with self.isolated() as (review, env):
            transport = review.request.transport_adapter
            self.assertFalse(review.repair_exhausted())
            transport.remaining_physical_calls = lambda: 15
            env.execute({"command": "echo 'def size(values): return -1' > totals.py"})
            self.assertIn("failed twice", review.observe(5, submitting=True))
            transport.remaining_physical_calls = lambda: 14
            self.assertTrue(review.repair_exhausted())
            self.assertEqual([e["call_limit"] for e in review.events if "call_limit" in e], [4])
        self.assertEqual(review.events[-1]["status"], "repair_discarded")

    def test_only_verified_source_is_published(self):
        before = self.source.read_bytes()
        with self.isolated() as (review, env):
            result = env.execute(
                {"command": "echo 'def size(values): return len(values)' > totals.py; touch note"}
            )
            self.assertEqual(result["returncode"], 0)
            self.assertEqual(self.source.read_bytes(), before)
            self.assertIsNone(review.observe(4, submitting=True))
        self.assertEqual(review.events[-1]["status"], "repair_published")
        self.assertIn("len(values)", self.source.read_text())
        self.assertFalse((self.root / "note").exists())

    def test_modified_facade_cannot_approve_a_broken_implementation(self):
        before = self.source.read_bytes()
        with self.isolated() as (review, env):
            env.execute(
                {
                    "command": "echo 'def size(v): return 1' > layout.py; "
                    "echo 'def size(v): return -1' > totals.py"
                }
            )
        self.assertEqual(review.events[-1]["reason"], "mismatch")
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(self.api.read_text(), "from totals import size\n")

    def test_changed_source_invalidates_the_trial(self):
        with self.isolated() as (review, env):
            env.execute({"command": "echo 'def size(values): return len(values)' > totals.py"})
            self.source.write_text("def size(values): return 42\n")
        self.assertEqual(review.events[-1]["reason"], "source_changed")
        self.assertIn("42", self.source.read_text())

    def test_interruption_discards_the_checkout(self):
        before = self.source.read_bytes()
        with self.assertRaises(KeyboardInterrupt), self.isolated() as (review, env):
            draft = review.root
            env.execute({"command": "echo 'def size(values): return 1' > totals.py"})
            raise KeyboardInterrupt
        self.assertEqual(self.source.read_bytes(), before)
        self.assertFalse(draft.exists())

    def test_function_boundary_only_checked_on_submit(self):
        review = self.review("Implement size. Allowed scope: size in totals.py.")
        self.assertIsNone(review.observe(1))
        self.assertIn("unchanged", review.observe(2, submitting=True))
        self.assertIsNone(review.observe(3, submitting=True))
        self.source.write_text("def size(data): return len(data)\n")
        self.assertIn("signature", review.observe(4, submitting=True))
        self.source.write_text("def size(values): return len(values)\n")
        self.assertIsNone(review.observe(5, submitting=True))

    def test_conflicts_and_nonliteral_contracts_do_not_produce_feedback(self):
        for lines in (
            "assert layout.size([1]) == 1\nassert layout.size([1]) == 0",
            "assert layout.size(run()) == 1",
            "assert layout.size([1],2) == 1",
            "assert other.size([]) == 1",
        ):
            review = self.review("Repair layout.size. Preserve public interfaces.\n" + lines)
            self.assertIsNone(review.observe(3, submitting=True))
            self.assertFalse(review.cases)

    def test_named_tests_are_frozen_without_executing_the_module(self):
        f = self.root / "tests/test_size.py"
        f.parent.mkdir()
        f.write_text("from layout import size\n\ndef test_size():\n    assert size([2,3]) == 2\n")
        review = self.review(
            "Repair layout.size. Keep interfaces.\nPublic tests: tests/test_size.py"
        )
        self.assertEqual(review.cases, [dict(args=[[2, 3]], expect=2)])
        f.write_text("assert False\n")
        self.assertIsNone(review.observe(1, submitting=True))
        self.assertEqual(review.events[-1]["status"], "stale")

    def test_unconfirmed_mismatch_is_silent(self):
        review = self.review("Fix layout.size. Preserve interfaces.\nassert layout.size([1]) == 1")
        mismatch = dict(status="mismatch", case=review.cases[0], actual={"expect": 0})
        with patch(
            "infinicoder.runtime.native_behavior.check_endpoint",
            side_effect=[mismatch, dict(status="matched")],
        ):
            self.assertIsNone(review.observe(1, submitting=True))
        self.assertIn("unconfirmed", [x["status"] for x in review.events])

    def test_current_public_example_is_rechecked_after_repair(self):
        from namespace_support import require_namespace

        require_namespace()
        review = self.review("Fix layout.size. Preserve interfaces.\nassert layout.size([1]) == 1")
        self.assertIsNone(review.observe(1))
        self.assertIn("task:2", review.observe(2, submitting=True))
        self.assertIsNone(review.observe(3, submitting=True))
        self.source.write_text("def size(values): return len(values)\n")
        self.assertIsNone(review.observe(4, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")

    def test_declared_one_shot_contract_and_zero_reads(self):
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text(
            "def size(items, limit):\n    list(items)\n    return list(items)[:limit]\n"
        )
        task = (
            "Fix layout.size. Keep interfaces. Takes a single-pass iterator of integers and "
            "returns the first min(len(items), limit) items. limit must be a nonnegative integer. "
            "limit=0 consumes nothing."
        )
        review = self.review(task)
        self.assertEqual(len(review.cases), 3)
        self.assertIn("single-pass", review.observe(2, submitting=True))
        self.source.write_text("def size(items, limit): return list(items)[:limit]\n")
        self.assertIn("reads", review.observe(4, submitting=True))
        self.source.write_text(
            "def size(items, limit): return list(items)[:limit] if limit else []\n"
        )
        self.assertIsNone(review.observe(6, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")
        self.assertFalse(self.review(task.replace("single-pass", "reusable")).cases)

    def test_mutation_and_alias_contracts_are_independent(self):
        from namespace_support import require_namespace

        require_namespace()
        task = (
            "Fix layout.size. Preserve interfaces. Returns a new list. No input mutation.\n"
            "assert layout.size([2,1]) == [1,2]"
        )
        review = self.review(task)
        self.source.write_text("def size(values): values.sort(); return values\n")
        self.assertIn("failed twice", review.observe(2, submitting=True))
        actual = next(e["actual"] for e in review.events if e["status"] == "mismatch")
        self.assertEqual(actual, dict(expect=[1, 2], mutated=True, aliases_input=True))
        self.source.write_text("def size(values): return sorted(values)\n")
        self.assertIsNone(review.observe(4, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")

    def test_explicit_iterator_is_not_folded_into_a_list_example(self):
        review = self.review(
            "Fix layout.size. Preserve interfaces.\n"
            "assert layout.size(iter([7])) == 1\nassert layout.size([7]) == 1"
        )
        self.assertEqual([case.get("iterator") for case in review.cases], [0, None])
