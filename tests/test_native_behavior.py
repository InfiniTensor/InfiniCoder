import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from infinicoder.planning.task_contract import TaskSpec
from infinicoder.runtime.native_behavior import BehaviorReview
from infinicoder.runtime.native_edit_review import NativeEditReview
from infinicoder.verification.behavior_examples import parse_examples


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
        self.aux = Mock(deadline=time.monotonic() + 60)
        self.aux.request.model_profile.output_reserve = 2048
        self.aux.query_once.return_value = {"content": '[{"args":[[5,6]],"iterator":0,"expect":2}]'}

    def review(self, task, *, examples=True):
        from infinicoder.execution.native_cpu import CpuExecution
        from infinicoder.runtime.agent_execution import NativeLoopPolicy

        spec = TaskSpec(task)
        editor = NativeEditReview(spec, self.root, self.aux.deadline)
        request = SimpleNamespace(
            loop_policy=NativeLoopPolicy(propose_examples=examples),
            workspace=self.root, spec=spec, execution_adapter=CpuExecution(self.root.parent / "tmp")
        )
        return BehaviorReview.bind(request, editor, self.aux)

    def test_structural_review_needs_no_model_examples(self):
        review = self.review("Repair layout.size. Preserve public interfaces.", examples=False)
        self.assertIn("unchanged", review.observe(1, diagnostic=True))
        self.source.write_text("def size(values): return len(values)\n")
        self.assertIsNone(review.observe(2, submitting=True))
        self.aux.query_once.assert_not_called()

    def test_only_consistent_data_examples(self):
        self.assertFalse(parse_examples('[{"args":[],"expect":0,"command":"ls"}]'))
        self.assertFalse(parse_examples('[{"args":[],"expect":0},{"args":[],"expect":2}]'))
        self.assertFalse(parse_examples('[{"args":[1],"iterator":0,"expect":2}]'))
        self.assertEqual(len(parse_examples('[{"args":[-1],"raises":"ValueError"}]')), 1)

    def test_ambiguous_targets_do_not_start_checks(self):
        self.assertIsNone(self.review("Keep interfaces of layout.size and totals.size."))
        self.assertIsNone(self.review("Preserve public interfaces."))

    def test_filter_malformed_argument_lists_against_original_signature(self):
        self.source.write_text("def size(values, extra=0): return 0\n")
        review = self.review("Fix layout.size. Keep the public interface.")
        self.aux.query_once.return_value = {
            "content": '[{"args":[],"expect":0},{"args":[[1]],"expect":1},'
            '{"args":[[1],2],"expect":3},{"args":[[],1,2],"expect":3}]'
        }
        self.source.write_text("def size(): return 0\n")
        self.assertEqual([c["args"] for c in review._examples()], [[[1]], [[1], 2]])

    def test_function_boundary_and_unchanged_source(self):
        review = self.review("Implement size. Allowed scope: size in totals.py.")
        self.assertIn("unchanged", review.observe(1, submitting=True))
        self.assertIsNone(review.observe(2, submitting=True))
        self.source.write_text("def size(data): return len(data)\n")
        self.assertIn("signature", review.observe(3))
        self.source.write_text("def size(values): return len(values)\n")
        self.assertIsNone(review.observe(4))
        self.aux.query_once.assert_not_called()

    def test_examples_are_reused_but_verdict_is_bound_to_source(self):
        from namespace_support import require_namespace

        require_namespace()
        review = self.review("Repair layout.size. Preserve public interfaces.")
        self.assertIn("counterexample", review.observe(2, diagnostic=True))
        self.assertIsNone(review.observe(3, submitting=True))
        self.source.write_text("def size(values): return sum(1 for _ in values)\n")
        self.assertIsNone(review.observe(4))
        self.assertEqual(
            [e["endpoint"] for e in review.events if e["status"] == "matched"],
            ["layout.size", "totals.size"],
        )
        self.aux.query_once.assert_called_once()
        self.api.write_text("def size(values): return len(values)\n")
        self.assertIn("Forwarding files", review.observe(5, submitting=True))
        self.assertIsNone(review.observe(6, submitting=True))

    def test_incomplete_generation_does_not_approve_unchanged_source(self):
        self.aux.query_once.return_value = {"content": "incomplete"}
        review = self.review("Repair layout.size. Preserve public interfaces.")
        self.assertIn("unchanged", review.observe(4, submitting=True))
        self.assertIsNone(review.observe(5, submitting=True))
        self.assertEqual(review.events[0]["status"], "examples_unavailable")
