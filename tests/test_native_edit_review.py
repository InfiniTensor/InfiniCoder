import importlib.util
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from infinicoder.planning.task_contract import TaskSpec
from infinicoder.runtime.native_edit_review import NativeEditReview, write_target


def overwrite(path):
    return {"command": f"cat <<'END' > {path}\nvalue = 1\nEND"}


class EditReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "client.py").write_text("from service.bridge import total\n")
        (self.root / "service").mkdir()
        self.bridge = self.root / "service/bridge.py"
        self.bridge.write_text("from .impl import add as calc\ndef total(x): return calc(x)\n")
        (self.root / "service/impl.py").write_text("def add(x): return x + 1\n")
        self.task = "Fix client.total. Preserve the public interface."

    def reviewer(self, task, **options):
        return NativeEditReview(TaskSpec(task, **options), self.root, time.monotonic() + 5)

    def test_literal_destinations_and_opaque_commands(self):
        for example in (
            "cat > ./worker.py << 'EOF'\nx\nEOF",
            "cat <<END >> /workspace/worker.py\nv\nEND\npython worker.py",
            "sed -i 's/x/y/g' 'worker.py'",
        ):
            self.assertEqual(write_target(example), "worker.py")
        for command in (
            "cat worker.py",
            "echo 'cat > worker.py'",
            "cat <<END > $dest\nx\nEND",
            "cat <<END > ../worker.py\nx\nEND",
            "cd sub && sed -i 's/x/y/' worker.py",
            "python - <<'PY'\nprint('> worker.py')\nPY",
        ):
            self.assertIsNone(write_target(command))

    def test_staged_write_reviews_only_the_effective_destination(self):
        rule = self.reviewer("Only edit service/impl.py.")
        script = overwrite("/tmp/draft.py")["command"]
        for cmd in (
            'mv -- "/tmp/draft.py" /workspace/client.py',
            script + "\ncp /tmp/draft.py client.py",
        ):
            decision = rule.review({"command": cmd}, 1, can_retry=True)
            self.assertEqual((decision.path, decision.reason), ("client.py", "source_scope"))
        for cmd in (
            script + "\ncp /tmp/draft.py service/impl.py",
            script + "\ncp /tmp/other.py client.py",
            script + "\ncp /tmp/draft.py $dest",
            script + "\ncp /tmp/draft.py service",
            "cat >/tmp/draft.py <<END\ncp /tmp/draft.py client.py\nEND",
            "mv /tmp/../workspace/service/impl.py client.py",
        ):
            self.assertIsNone(rule.review({"command": cmd}, 2, can_retry=True))

    def test_qualified_symbol_is_not_a_file_restriction(self):
        rule = self.reviewer("Only edit billing.total. Preserve public interfaces.")
        self.assertFalse(rule.sources)
        self.assertIsNone(rule.review(overwrite("billing.py"), 1, can_retry=True))
        self.assertEqual(self.reviewer("Only edit client.py.").sources, ("client.py",))
        for path in ("./client.sql", "/workspace/client.sql", "`client.sql`"):
            self.assertEqual(self.reviewer(f"Only edit {path}.").sources, ("client.sql",))
        for prefix in ("Fix client.total. ", "Fix client.total。", "Fix **client.total.** ", "Constraints:"):
            rule = self.reviewer(f"{prefix}**Please only edit new.py.**")
            self.assertEqual(rule.sources, ("new.py",))
        for clause in (
            "Only edit Makefile.", "Only edit .gitignore.", "Only edit `new.sql`.",
            "Only edit client.py?; preserve interfaces.",
            "Constraints: Only edit service/impl.py!", "Do not modify client.total.",
            "Only edit **service/impl.py**.", "**Only edit service/impl.py.**",
            "**Only edit service/impl.py. Preserve interfaces**.", "**Only edit** service/impl.py.",
            "Only edit new.py.", "Do not modify **client.py**.", "Only edit `src/*/client*.py`.",
        ):
            review = self.reviewer(f"Fix client.total. {clause}")
            self.assertFalse(review.permits_repair("client.py"), clause)
            self.assertIsNotNone(review.review(overwrite("client.py"), 1, can_retry=True), clause)

        for clause in ("Keep input/output format unchanged.", "Only change the return value.",
                       "Only change formatting.", "Only change whitespace.",
                       "Keep Python 3.11 compatibility.", "Only edit client.py; preserve public interfaces."):
            rule = self.reviewer(clause)
            self.assertIsNone(rule.review(overwrite("client.py"), 1, can_retry=True), clause)
        for path in ("./inputs", "`inputs`"):
            rule = self.reviewer(f"Do not modify {path}.")
            self.assertFalse(rule.permits_repair("inputs"))
            self.assertFalse(rule.contract.inputs.immutable)
        (self.root / "inputs").touch()
        rule = self.reviewer("Do not modify inputs.")
        self.assertFalse(rule.permits_repair("inputs"))
        self.assertIn("unverified_instruction", rule.contract.omissions)
        rule = self.reviewer("Fix client.total. **Constraints:** Do not edit service/**.")
        self.assertFalse(rule.permits_repair("service/impl.py"))
        self.assertTrue(rule.permits_repair("service_old/impl.py"))

    def test_independent_restrictions_share_one_scope(self):
        for clause in (
            "Keep client.py and the service/bridge adapter interfaces unchanged.",
            "Keep the service/bridge adapter interfaces and `client.py` unchanged.",
            "Keep client.py unchanged. Keep the service/bridge adapter interfaces unchanged.",
        ):
            with self.subTest(clause=clause):
                rule = self.reviewer(clause)
                self.assertTrue(rule.preserve_interfaces)
                self.assertIn("unverified_instruction", rule.contract.omissions)
                self.assertEqual(rule.review(overwrite("client.py"), 1, can_retry=True).reason, "protected_file")
                for path in ("service/impl.py", "diagnostic.py"):
                    self.assertIsNone(rule.review(overwrite(path), 2, can_retry=True))

        rule = self.reviewer("Do not modify inputs, tests, client.py and assets/**. Only edit service/impl.py.")
        self.assertTrue(rule.contract.inputs.immutable)
        self.assertTrue(all(rule.contract.protects(p) for p in ("client.py", "tests/a.py", "assets/a.css")))
        self.assertTrue(rule.permits_repair("service/impl.py"))
        self.assertFalse(rule.permits_repair("other.py"))
        for clause in ("Only edit client.py and service/impl.py.", "Keep client.py and src/*/api.py unchanged."):
            rule = self.reviewer(clause)
            self.assertTrue(rule.ambiguous_scope, clause)
            self.assertFalse(rule.permits_repair("other.py"))

    def test_scope_distinguishes_project_edits_scratch_and_requested_artifacts(self):
        rule = self.reviewer("Only edit service/impl.py.", required_artifacts=["result.json"])
        for path in ("service/impl.py", "/tmp/check.py", "result.json"):
            self.assertIsNone(rule.review(overwrite(path), 1, can_retry=True))
        decision = rule.review(overwrite("scratch.py"), 2, can_retry=True)
        self.assertEqual(decision.reason, "source_scope")
        rule = self.reviewer("Fix the bug.", allowed_paths=["service/"])
        self.assertIsNone(rule.review(overwrite("service/a.py"), 1, can_retry=True))
        self.assertEqual(
            rule.review(overwrite("service_old/a.py"), 1, can_retry=True).reason, "directory_scope"
        )

    def test_forwarding_is_one_advisory_with_current_source_evidence(self):
        rule = self.reviewer(self.task)
        proposal = overwrite("client.py")
        self.assertIsNone(rule.review(overwrite("service/impl.py"), 1, can_retry=True))
        self.assertIsNone(rule.review(proposal, 2, can_retry=False))
        decision = rule.review(proposal, 3, can_retry=True)
        self.assertEqual(decision.evidence[-1][:2], ("service/impl.py", "add"))
        self.assertIsNone(rule.review(proposal, 4, can_retry=True))
        self.bridge.write_text("def total(x): return 2 * x\n")
        self.assertIsNone(rule.review(overwrite("service/bridge.py"), 5, can_retry=True))
        self.assertEqual(len(rule.events), 1)

    def test_consecutive_scope_rejections_do_not_include_intervening_tools(self):
        rule = self.reviewer("Modify only service/impl.py.")
        proposal = overwrite("extra.py")
        for step in (1, 2, 3):
            self.assertFalse(rule.review(proposal, step, can_retry=True).stop)
        self.assertIsNone(rule.review({"command": "ls"}, 4, can_retry=True))
        for step in (5, 6, 7, 8):
            self.assertEqual(rule.review(proposal, step, can_retry=True).stop, step == 8)

    def test_ambiguous_or_cyclic_forwarders_do_not_trigger(self):
        for source in (
            "from client import total\n",
            "if active:\n    from .impl import add as total\n",
            "from .impl import add\ndef total(x): return add(x * 2)\n",
            "def total(:",
        ):
            self.bridge.write_text(source)
            rule = self.reviewer(self.task)
            self.assertIsNone(rule.review(overwrite("client.py"), 1, can_retry=True))

    @unittest.skipUnless(
        importlib.util.find_spec("pydantic") and importlib.util.find_spec("jinja2"),
        "Native text dependencies required",
    )
    def test_blocked_write_consumes_a_turn_and_never_reaches_executor(self):
        from infinicoder.runtime.native_agent import NativeAgent

        rule = self.reviewer("Do not modify client.py.")
        model, env, progress = Mock(), Mock(), Mock()
        model.format_message.side_effect = lambda **kwargs: kwargs
        model.query.return_value = dict(
            role="assistant", extra=dict(actions=[overwrite("client.py")])
        )
        agent = NativeAgent(
            model,
            env,
            edit_review=rule,
            progress=progress,
            step_limit=1,
            system_template="",
            instance_template="",
        )
        (feedback,) = agent.step()
        self.assertFalse(feedback["extra"]["dispatched"])
        self.assertNotIn("returncode", feedback["extra"])
        self.assertEqual(agent.n_calls, 1)
        self.assertEqual(rule.events[0]["reason"], "protected_file")
        env.execute.assert_not_called()
        progress.observe.assert_not_called()
