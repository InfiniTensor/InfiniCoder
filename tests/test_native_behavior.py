import json
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing, contextmanager, nullcontext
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

    def test_signature_policy_respects_sentence_boundaries(self):
        for separator in (" ", "\n", "  "):
            task = (
                "Only edit totals.py. Do not modify tests." + separator
                + "Extend the public API.\nassert totals.size([1], scale=3) == 3"
            )
            review = self.review(task)
            self.assertFalse(review.target.preserve_signature)
            self.assertEqual(review.cases[0]["kwargs"], {"scale": 3})
        review = self.review(
            "Fix layout.size. Preserve the public signature.\nassert layout.size([1]) == 1"
        )
        self.source.write_text("def size(data): return len(data)\n")
        self.assertTrue(review.target.signature_changed(self.root))

    def test_negation_does_not_create_a_fresh_list_requirement(self):
        for wording in (
            "Do not return a new list.", "Never return a new list.", "Return a new list if requested.",
            "Return a new list, except for empty input.", "Return a new list with values if needed.",
        ):
            review = self.review(
                "Only edit totals.py. Sort in place. " + wording + "\nassert totals.size([2,1]) == [1,2]"
            )
            self.assertNotIn("aliases_input", review.cases[0])

    def test_inferred_failure_cannot_open_a_repair_or_defer_submission(self):
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text("def size(values): return values[0]['child']\n")
        review = self.review(
            "Only edit totals.py. Return a new list.\nassert totals.size([{'child': [1]}]) == [1]"
        )
        with review.protect(SimpleNamespace()):
            self.assertIsNone(review.observe(2, submitting=True, include_advice=False))
            self.assertIsNone(review.trial.draft)
        self.assertEqual(review.events[-1]["status"], "advisory")
        mismatch = next(e for e in review.events if e["status"] == "mismatch")
        self.assertTrue(mismatch["actual"]["aliases_input"])
        self.assertFalse(mismatch["assertion_failed"])

    def test_partial_public_examples_only_produce_advice(self):
        from namespace_support import require_namespace

        require_namespace()
        task = "Only edit totals.py.\nassert totals.size([1]) == 1\n"
        for extra, reason in (
            ("assert totals.size(make_items()) == 4", "unsupported_assertion"),
            ("\n".join(f"assert totals.size([{n}]) == 1" for n in range(2, 6)), "case_limit"),
        ):
            review = self.review(task + extra)
            self.assertIn(reason, review.omissions)
            with review.protect(SimpleNamespace()):
                self.assertIsNone(review.observe(2, submitting=True, include_advice=False))
                self.assertIsNone(review.trial.draft)
            self.assertEqual(review.events[-1]["status"], "advisory")

    def test_stream_inference_requires_the_original_signature_to_be_preserved(self):
        self.source.write_text("def size(items, limit): return []\n")
        task = (
            "Only edit totals.py. Takes a single-pass iterator of integers and returns "
            "the first min(len(items), limit) items. limit must be a nonnegative integer.\n"
            "assert totals.size(iter([1]), limit=1) == [1]"
        )
        review = self.review(task)
        self.assertEqual(len(review.cases), 1)
        self.assertEqual(review.cases[0]["kwargs"], {"limit": 1})

    def test_explicit_file_must_allow_the_resolved_implementation(self):
        task = "Fix layout.size. Preserve interfaces. Only edit {}.\nassert layout.size([1]) == 1"
        review = self.review(task.format("totals.py"))
        self.assertEqual(review.target.path, "totals.py")
        self.assertEqual(len(review.cases), 1)
        for path in ("layout.py", "./layout.py", "`layout.py`", "`./*/totals*.py`"):
            self.assertIsNone(self.review(task.format(path)))
        for restriction in (
            "- Only edit layout.py.", "- [ ] Only edit layout.py.", "*Only edit layout.py.*",
            "Do not modify `totals.py`.", "Constraint: Do not modify totals.py.",
        ):
            self.assertIsNone(self.review(f"Fix layout.size. Preserve interfaces.\n{restriction}"))
        for new_path in ("config.toml", "./config.toml", "assets/settings.cfg"):
            self.assertIsNone(self.review(f"Only edit {new_path}. Preserve interfaces. Fix layout.size."))
        explicit = self.review("Only edit totals.py.\nassert layout.size([1]) == 1")
        self.assertEqual(explicit.cases, review.cases)

    def test_function_scope_does_not_replace_public_examples(self):
        review = self.review("Allowed scope: size in totals.py.\nassert layout.size([1]) == 1")
        before = self.source.read_bytes()
        with self.isolated(review) as (review, env):
            env.execute({"command": "echo 'def size(values): return -1' > totals.py"})
        self.assertEqual(review.events[-1]["reason"], "mismatch")
        self.assertEqual(self.source.read_bytes(), before)

    def test_named_forwarder_is_checked_at_the_public_entry(self):
        self.api.write_text("from totals import size as inner\ndef size(xs): return inner(xs)\n")
        before = self.api.read_bytes()
        review = self.review(
            "Only edit layout.py. Allowed scope: size in layout.py.\nassert layout.size([1]) == 1"
        )
        self.assertEqual(review.target.path, "layout.py")
        self.assertEqual(len(review.cases), 1)
        with self.isolated(review) as (review, env):
            env.execute({"command": "sed -i 's/return inner(xs)/return -1/' layout.py"})
        self.assertEqual(review.events[-1]["reason"], "mismatch")
        self.assertEqual(self.api.read_bytes(), before)

    def test_scoped_standard_library_forwarder_keeps_public_assertions(self):
        self.source.write_text("import math\ndef size(x): return math.floor(x)\n")
        review = self.review("Allowed scope: size in totals.py.\nassert totals.size(1.5) == 2")
        self.assertEqual(review.target.entry, "totals.size")
        before = self.source.read_bytes()
        with self.isolated(review) as (review, env):
            env.execute({"command": "sed -i 's/math.floor(x)/0/' totals.py"})
        self.assertEqual(review.events[-1]["reason"], "mismatch")
        self.assertEqual(self.source.read_bytes(), before)

    def test_file_scope_allows_an_explicit_extension_and_keeps_both_examples(self):
        from namespace_support import require_namespace

        require_namespace()
        review = self.review(
            "Only edit totals.py. Add optional keyword scale.\n"
            "assert totals.size([1, 2]) == 2\nassert totals.size([1, 2], scale=3) == 6"
        )
        self.assertEqual(len(review.cases), 2)
        self.source.write_text("def size(values, *, scale=1): return len(values) * scale\n")
        self.assertIsNone(review.observe(2, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")
        self.source.write_text("def size(values): return len(values)\n")
        self.assertIn("scale", review.observe(4, submitting=True))

    def test_wrapper_defaults_and_keyword_names_define_the_public_contract(self):
        self.api.write_text("from totals import size as inner\ndef size(items=1): return inner(items)\n")
        review = self.review(
            "Fix layout.size. Preserve interfaces.\n"
            "assert layout.size() == 1\nassert layout.size(items=2) == 2\n"
            "assert layout.size(values=3) == 3"
        )
        self.assertEqual(review.target.implementation, "totals.size")
        self.assertEqual(review.cases, [
            dict(args=[], expect=1), dict(args=[], kwargs={"items": 2}, expect=2),
        ])
        self.source.write_text("def size(n): return n\n")
        self.assertFalse(review.target.signature_changed(self.root))
        self.api.write_text("DEFAULT = 1\ndef size(items=DEFAULT): return items\n")
        review = self.review("Fix layout.size(items). Preserve signatures.")
        self.assertFalse(review.target.signature_changed(self.root))
        self.api.write_text("DEFAULT = 2\ndef size(items=DEFAULT): return items\n")
        self.assertTrue(review.target.signature_changed(self.root))

    def test_positional_examples_cannot_authorize_renaming_a_public_parameter(self):
        before = self.source.read_bytes()
        with self.isolated() as (review, env):
            env.execute({"command": "echo 'def size(items): return len(items)' > totals.py"})
            self.assertIn("signature", review.observe(4, submitting=True))
        self.assertEqual(review.events[-1]["reason"], "signature")
        self.assertEqual(self.source.read_bytes(), before)

    def test_mapping_order_distinguishes_public_inputs(self):
        review = self.review(
            "Fix layout.size. Preserve interfaces.\n"
            "assert layout.size({'a': 1, 'b': 2}) == 'a'\n"
            "assert layout.size({'b': 2, 'a': 1}) == 'b'"
        )
        self.assertEqual([list(c["args"][0]) for c in review.cases], [["a", "b"], ["b", "a"]])

    def test_probe_imports_current_source_despite_cached_bytecode(self):
        import py_compile
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text("def size(values): return 1\n")
        py_compile.compile(
            str(self.source), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
        )
        self.source.write_text("def size(values): return 0\n")
        review = self.review("Fix layout.size. Preserve interfaces.\nassert layout.size([1]) == 1")
        self.assertIn("failed twice", review.observe(2, submitting=True))

    def test_keyword_iterator_and_other_inputs_are_checked_independently(self):
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text("def size(*, values, options): return 0\n")
        review = self.review(
            "Fix layout.size. Preserve interfaces. No input mutation.\n"
            "assert layout.size(values=iter([1,2]), options=[]) == 3"
        )
        self.assertEqual(review.cases[0]["iterator"], "values")
        self.source.write_text(
            "def size(*, values, options): options.append(1); return sum(values)\n"
        )
        self.assertIn("mutated", review.observe(2, submitting=True))
        self.source.write_text("def size(*, values, options): return sum(values)\n")
        self.assertIsNone(review.observe(4, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")

    def test_nested_mapping_reordering_is_an_input_mutation(self):
        from namespace_support import require_namespace

        require_namespace()
        review = self.review(
            "Fix layout.size. Preserve interfaces. Do not mutate inputs.\n"
            "assert layout.size([{'a': 1, 'b': 2}]) == 2"
        )
        self.source.write_text(
            "def size(values):\n    d = values[0]\n    d['a'] = d.pop('a')\n    return len(d)\n"
        )
        self.assertIn("mutated", review.observe(2, submitting=True))

    def test_probe_uses_native_iterator_and_keyword_binding(self):
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text(
            "import operator\ndef size(values, *, scale): return operator.length_hint(values) * scale\n"
        )
        review = self.review(
            "Fix layout.size. Preserve interfaces.\nassert layout.size(iter([1,2]), scale=3) == 6"
        )
        self.assertIsNone(review.observe(2, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")

    def test_shared_forwarder_pins_everything_except_the_implementation_body(self):
        prefix = "def size(values): return count(values)\n"
        self.api.write_text(prefix + "def count(values): return 0\n")
        target = self.review("Fix layout.size. Preserve interfaces.").target
        self.assertEqual(target.implementation, "layout.count")
        for body in (" return len(values)", "\n    # count\n    return len(values)  # public"):
            self.api.write_text(prefix + "def count(values):" + body + "\n")
            self.assertEqual(target.changed_forwarders(self.root), [])
        self.api.write_text("def size(values): return 1\ndef count(values): return 0\n")
        self.assertEqual(target.changed_forwarders(self.root), ["layout.py"])

    def test_python_equality_survives_the_probe_transport(self):
        from namespace_support import require_namespace

        require_namespace()
        for value, expected, match in (
            ("(1,)", "[1]", False),
            ("1.0000001", "1.0", False),
            ("1", "1.0", True),
            ("[1]", "[1]", True),
        ):
            with self.subTest(value=value, expected=expected):
                self.source.write_text(f"def size(values): return {value}\n")
                review = self.review(
                    f"Fix layout.size. Preserve interfaces.\nassert layout.size([1]) == {expected}"
                )
                self.assertEqual(review.observe(1, submitting=True) is None, match)
                status = "matched" if match else "mismatch"
                self.assertIn(status, [event["status"] for event in review.events])

    def test_solve_defers_a_failing_submission_and_verifies_the_repair(self):
        from namespace_support import require_namespace, require_native_text
        from infinicoder import ModelConfig, SolvePolicy, solve
        from infinicoder.runtime.agent_execution import CoreBudget

        require_native_text()
        require_namespace()

        class Counter:
            identity = "scripted"

            def __call__(self, messages, remaining):
                return len(json.dumps(messages))

        def reply(command):
            return dict(role="assistant", content=command, extra=dict(actions=[dict(command=command)]))

        submit = reply("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        repair = reply("echo 'def size(values): return len(values)' > totals.py; touch scratch")
        final = self.root.parent / "final.py"
        check = "import layout\nassert layout.size([3, 4]) == 2\nprint('1 passed')\n"
        task = TaskSpec("Fix layout.size. Preserve interfaces.\nassert layout.size([1]) == 1")
        # Hold a reader open so a committed update stays in a new WAL.
        database = self.root / "rates.db"
        with closing(sqlite3.connect(database)) as db:
            db.executescript("pragma journal_mode=wal; create table rates(n); insert into rates values(2);")
        overfit = reply("echo 'def size(values): return 1' > totals.py")
        for mode, proposal in (
            ("baseline", repair), ("reject", overfit), ("regenerate", overfit),
            ("forwarder", overfit), ("shadow", overfit), ("wal", repair), ("accept", repair)
        ):
            setup = "open('build.log', 'w').close()\n"
            if mode in ("wal", "accept"):
                setup += (
                    "import sqlite3\n"
                    "r = sqlite3.connect('file:rates.db?mode=ro', uri=True)\n"
                    "assert r.execute('select n from rates').fetchone() == (2,)\n"
                )
                if mode == "wal":
                    setup += "sqlite3.connect('rates.db').executescript('update rates set n=3;')\n"
            if mode == "shadow":
                setup += "import os\nos.mkdir('layout')\nopen('layout/__init__.py','w').write('size=len')\n"
            if mode in ("regenerate", "forwarder"):
                path = "layout.py" if mode == "forwarder" else "totals.py"
                setup += f"with open('{path}', 'w') as f: f.write('def size(x): return len(x)')\n"
            final.write_text(setup + check)
            enhanced = mode != "baseline"
            before = self.source.read_bytes()
            with self.subTest(mode=mode), patch(
                "infinicoder.models.native_transport.LocalChatCounter", return_value=Counter()
            ), patch(
                "infinicoder.models.infinilm_client.InfiniLMTextModel.query",
                side_effect=[submit, proposal, submit],
            ):
                result = solve(
                    task, self.root, self.root.parent / f"state-{mode}",
                    policy=SolvePolicy(backend="native", enhancements=enhanced),
                    model_config=ModelConfig("http://127.0.0.1:1/v1", "scripted", max_output_tokens=512),
                    budget=CoreBudget(15, 60, 10), tokenizer_path="unused", check_script=final,
                )
                self.assertEqual(result.success, mode == "accept", result)
                self.assertEqual(result.agent_calls, 3 if enhanced else 1)
                self.assertEqual(result.native_result["behavior_review_bound"], enhanced)
                self.assertFalse((self.root / "scratch").exists())
                if enhanced:
                    events = result.native_result["behavior_reviews"]
                    self.assertIn("repair_isolated", [e["status"] for e in events])
                    self.assertEqual(events[-2]["status"], "repair_pending")
                    if mode == "accept":
                        self.assertEqual(events[-1]["status"], "repair_published")
                        self.assertIn("len(values)", self.source.read_text())
                    else:
                        self.assertEqual(events[-1]["reason"], "independent_rejection")
                        self.assertEqual(self.source.read_bytes(), before)
                else:
                    self.assertFalse(any(result.native_result["loop_policy"].values()))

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
    def isolated(self, review=None):
        from namespace_support import require_namespace, require_native_text

        require_native_text()
        require_namespace()
        if review is None:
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

    def test_public_checks_stage_only_the_target_for_independent_acceptance(self):
        before = self.source.read_bytes()
        with self.isolated() as (review, env):
            result = env.execute(
                {"command": "echo 'def size(values): return len(values)' > totals.py; touch note"}
            )
            self.assertEqual(result["returncode"], 0)
            self.assertEqual(self.source.read_bytes(), before)
            self.assertIsNone(review.observe(4, submitting=True))
        self.assertEqual(review.events[-1]["status"], "repair_pending")
        self.assertIn(b"len(values)", review.pending.data)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertFalse((self.root / "note").exists())

    def test_timeout_then_submission_cannot_publish_a_partial_repair(self):
        from infinicoder.runtime.native_protocol import Submitted

        before = self.source.read_bytes()
        with self.isolated() as (review, env):
            result = env.execute(
                {"command": "echo 'def size(values): return len(values)' > totals.py; sleep 5"},
                timeout=0.5,
            )
            self.assertEqual(result["returncode"], 124)
            self.assertEqual((review.root / "totals.py").read_bytes(), before)
            with self.assertRaises(Submitted):
                env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
        self.assertIsNone(review.pending)
        self.assertEqual(review.events[-1]["reason"], "unchanged")
        self.assertEqual(self.source.read_bytes(), before)

    def test_only_completed_generations_can_supply_a_repair(self):
        before = self.source.read_bytes()
        with self.isolated() as (review, env):
            def run(command):
                return env.execute({"command": command})["returncode"]

            checkpoint = review.trial.checkpoint
            producer = """python -c "print('def size(values): return 1'); exit(7)" """
            for command in (
                producer + "| cat > totals.py; true",
                producer + "> totals.tmp",
                producer + "> /tmp/task-scratch/staged",
            ):
                self.assertNotEqual(run(command), 0)
                self.assertEqual(run("test ! -e totals.tmp; test ! -e /tmp/task-scratch/staged"), 0)
                self.assertEqual((review.root / "totals.py").read_bytes(), before)
                self.assertTrue(checkpoint.matches(before))
            self.assertEqual(run("echo 'def size(values): return 1' > totals.py"), 0)
            complete = (review.root / "totals.py").read_bytes()
            self.assertNotEqual(run("echo broken > totals.py; false"), 0)
            self.assertEqual((review.root / "totals.py").read_bytes(), complete)
            self.assertTrue(checkpoint.matches(complete))
        self.assertIsNotNone(review.pending)
        self.assertEqual(self.source.read_bytes(), before)

    def test_guarded_commands_distinguish_data_from_unchecked_producers(self):
        with self.isolated() as (review, env):
            for command in (
                "env bash -c 'echo partial > totals.py; false; true'",
                r"env -u PYTHONPATH timeout -k 1 5 find . -name totals.py -exec false {} \; > totals.py",
                "env --unknown cp totals.py copy",
                "builtin set +e; false; true",
                "find . -name totals.py <<'END' > totals.py -exec false {} \\;\nEND",
                "cat <(echo 'def size(values): return 1'; exit 7) > totals.py",
                'out=totals.py; printf %s "$(false)" > "${out}"',
                "cat > totals.py <<EOF\n$(false)\nEOF",
            ):
                result = env.execute({"command": command})
                self.assertNotEqual(result["returncode"], 0)
                self.assertEqual((review.root / "totals.py").read_bytes(), self.source.read_bytes())
            for command in (
                "echo text > source",
                "[ -s source ]; command -v cp; env | grep PATH",
                "find . -regex '.*/source$' -exec cat '{}' + > copy",
                "env -u X LC_ALL=C timeout --kill-after=1 5 cp source copy",
                "env -u X timeout 5 find . -name '*.py' -exec cat '{}' + > out",
            ):
                self.assertEqual(env.execute({"command": command})["returncode"], 0)
            result = env.execute({"command": (
                "out=totals.py; cat > \"${out}\" <<'PY'\n"
                "def size(values): return len(values)  # $(literal)\nPY\necho $((2+1))"
            )})
            self.assertEqual(result["output"].strip(), "3")
        self.assertIsNotNone(review.pending)

    def test_spool_limit_aborts_an_otherwise_passing_repair(self):
        from functools import partial
        from infinicoder.execution.workspace_tools import run_process

        before = self.source.read_bytes()
        with self.isolated() as (review, env), patch(
            "infinicoder.execution.native_sandbox.run_process", partial(run_process, spool_cap=4096)
        ):
            result = env.execute({"command": "echo 'def size(values): return 1' > totals.py; yes"})
            self.assertEqual(result["returncode"], 125)
            self.assertTrue(result["output_limit_exceeded"])
        self.assertIsNone(review.pending)
        self.assertEqual(review.events[-1]["reason"], "unchanged")
        self.assertEqual(self.source.read_bytes(), before)

    def test_near_miss_cannot_be_published(self):
        before = self.source.read_bytes()
        with self.isolated() as (review, env):
            env.execute({"command": "echo 'def size(values): return 1.0000001' > totals.py"})
        self.assertEqual(review.events[-1]["status"], "repair_discarded")
        self.assertEqual(self.source.read_bytes(), before)

    def test_edited_body_below_a_same_file_wrapper_can_be_repaired(self):
        prefix = "def size(values): return count(values)\n"
        self.api.write_text(prefix + "def count(values): return 0\n")
        review = self.review("Fix layout.size. Preserve interfaces.\nassert layout.size([1]) == 1")
        self.api.write_text(prefix + "def count(values): return -1\n")
        with self.isolated(review) as (review, env):
            env.execute({"command": "sed -i 's/return -1/return len(values)/' layout.py"})
        self.assertEqual(review.events[-1]["status"], "repair_pending")
        self.assertEqual(review.pending.data.decode(), prefix + "def count(values): return len(values)\n")
        self.assertEqual(self.api.read_text(), prefix + "def count(values): return -1\n")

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
        for encoding in ("utf-8", "utf-8-sig"):
            self.source.write_bytes("def size(x=1): return 0\n".encode(encoding))
            review = self.review("Allowed scope: size in totals.py.")
            self.source.write_bytes("def size(x=2): return x\n".encode(encoding))
            self.assertIn("signature", review.observe(1, submitting=True))

    def test_nonliteral_or_unrelated_contracts_do_not_produce_feedback(self):
        for lines in (
            "assert layout.size(run()) == 1",
            "assert layout.size([1],2) == 1",
            "assert other.size([]) == 1",
        ):
            review = self.review("Repair layout.size. Preserve public interfaces.\n" + lines)
            self.assertIsNone(review.observe(3, submitting=True))
            self.assertFalse(review.cases)

    def test_repeated_calls_preserve_order_and_state(self):
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text(
            "last = 0\ndef size(values):\n    global last\n"
            "    last, previous = sum(values), last\n    return previous + last\n"
        )
        review = self.review(
            "Only edit totals.py.\nassert(totals.size([5]) == 5)\n"
            "assert totals.size([]) == 5\nassert totals.size([5]) == 5\n"
            "assert totals.size([2]) == 7"
        )
        self.assertEqual([row["line"] for row in review.origins], [2, 3, 4, 5])
        self.assertIsNone(review.observe(2, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")
        self.source.write_text(
            "n = 0\ndef size(values):\n    global n\n    n += sum(values)\n    return n\n"
        )
        self.assertIn("task:4", review.observe(3, submitting=True))

    def test_exception_tests_without_assert_nodes_prevent_partial_approval(self):
        path = self.root / "tests/test_size.py"
        path.parent.mkdir()
        path.write_text(
            "from layout import size\nimport pytest\n"
            "def test_value():\n    assert size([1]) == 1\n"
            "def test_error():\n    with pytest.raises(ValueError):\n        size(None)\n"
        )
        review = self.review("Fix layout.size. Keep interfaces.\nPublic tests: tests/test_size.py")
        self.assertIn("unsupported_test_body", review.omissions)
        self.assertEqual(len(review.cases), 1)

    def test_stateful_examples_require_complete_setup_and_stable_bindings(self):
        example = "assert totals.size([1]) == 1"
        declaration = "Implement `totals.size(values)`. Keep totals.size compatible with existing callers."
        regular = self.review(f"{declaration}\n{example}\n# Negative values are allowed.\n{example}")
        self.assertEqual(len(regular.cases), 2)
        self.assertFalse(regular.omissions)
        legacy = self.review(f'{declaration}\nold = """\n{example}\n"""')
        self.assertFalse(legacy.cases)
        literal = self.review("Only edit totals.py. Count customers' items.\nassert totals.size(r'abc') == 3")
        self.assertEqual(literal.cases[0]["args"], ["abc"])
        self.assertIn("unverified_instruction", literal.omissions)
        assertion = "assert totals.size([]) == 1"
        for body in (
            f"totals.reset(\n    1\n)\n{assertion}",
            f"Don't change tests. First call `totals.size([1])`.\n{assertion}",
            f"First call `bootstrap.seed()`.\n{assertion}",
            f"First set `totals.offset = 1`.\n{assertion}",
            f"{assertion}  # Only after setting totals.offset",
            f"{assertion}, 'after initialization'",
            r"assert totals.size('\ud83d\ude00') == 2",
            f"Fix totals.size, but do not modify totals.py.\n{assertion}",
            f"{assertion}\ntotals.reset()\n{assertion}",
            f"for _ in range(2):\n    {assertion}\n{assertion}",
        ):
            self.assertTrue(self.review("Only edit totals.py.\n" + body).omissions)
        path = self.root / "tests/test_size.py"
        path.parent.mkdir()
        path.write_text(
            "import totals\ndef setup_function(): totals.reset()\n"
            f"def test_a(): {assertion}\ndef test_b(): {assertion}\n"
        )
        review = self.review("Fix totals.size. Preserve interfaces.\nPublic tests: tests/test_size.py")
        self.assertTrue(review.omissions)
        path.write_text(f"import totals\ndef test_a(): {assertion}\n")
        task = "Fix totals.size. Preserve interfaces.\nPublic tests: tests/test_size.py"
        for setup in ("import initial_state", "from totals import size as iter"):
            path.write_text(f"import totals\n{setup}\ndef test_a(): {assertion}\n")
            self.assertTrue(self.review(task).omissions)
        path.write_text(f"import totals\ndef test_a() -> totals.size([]): {assertion}\n")
        self.assertTrue(self.review(task).omissions)
        path.write_text(f"import totals\ndef test_a(): {assertion}\n")
        self.assertFalse(self.review(task).omissions)
        for mixed in (task + "\n" + assertion, assertion + "\n" + task):
            self.assertIn("multiple_test_scopes", self.review(mixed).omissions)
        path.with_name("conftest.py").write_text("import totals\n")
        review = self.review("Fix totals.size. Preserve interfaces.\nPublic tests: tests/test_size.py")
        self.assertIn("external_test_setup", review.omissions)

    def test_a_rebound_endpoint_cannot_certify_later_examples(self):
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text(
            "def size(values):\n    global size\n    size = lambda xs: 2\n    return 1\n"
        )
        review = self.review(
            "Only edit totals.py.\nassert totals.size([]) == 1\nassert totals.size([]) == 2"
        )
        self.assertIsNone(review.observe(1, submitting=True))
        self.assertEqual(review.events[-2]["status"], "unavailable")

    def test_read_only_mount_failure_invalidates_the_entire_probe(self):
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text(
            "def size(values):\n    if values: open('probe.tmp', 'w').close()\n    return 0\n"
        )
        review = self.review(
            "Only edit totals.py.\nassert totals.size([]) == 1\nassert totals.size([1]) == 1"
        )
        self.assertIsNone(review.observe(1, submitting=True))
        self.assertEqual(review.events[-2]["status"], "unavailable")
        self.assertEqual(review.repairs, 0)
        self.assertFalse((self.root / "probe.tmp").exists())

        # An application can translate mount failures into exceptions or
        # ordinary fallback values. Neither may create a false contradiction.
        for fallback in ("raise RuntimeError from exc", "return -1"):
            self.source.write_text(
                "def size(values):\n    try: open('probe.tmp', 'w').close()\n"
                f"    except OSError as exc: {fallback}\n    return len(values)\n"
            )
            review = self.review("Only edit totals.py.\nassert totals.size([1]) == 1")
            self.assertIsNone(review.observe(1, submitting=True))
            self.assertEqual(review.repairs, 0)
            self.assertFalse((self.root / "probe.tmp").exists())

    def test_scope_and_signature_advice_do_not_mask_actual_failures(self):
        from namespace_support import require_namespace

        require_namespace()
        case = "\nassert totals.size([2]) == 1"
        unchanged = self.review("Implement size. Allowed scope: size in totals.py." + case)
        self.assertIn("failed twice", unchanged.observe(1, submitting=True))
        renamed = self.review("Fix totals.size. Preserve interfaces." + case)
        self.source.write_text("def size(data): return -1\n")
        self.assertIn("failed twice", renamed.observe(1, submitting=True))

    def test_new_list_constraint_accepts_descriptive_suffixes(self):
        for suffix in (" containing the sorted values.", ", preserving the input."):
            review = self.review(
                "Only edit totals.py. Return a new list" + suffix + "\nassert totals.size([]) == []"
            )
            self.assertIs(review.cases[0]["aliases_input"], False)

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

    def test_confirmation_requires_the_same_occurrence(self):
        review = self.review("Only edit totals.py." + "\nassert totals.size([]) == 1" * 2)
        outputs = [
            json.dumps(dict(matched=True)),
            json.dumps(dict(matched=False, actual={"expect": 0}, assertion_failed=True)),
        ]
        with patch(
            "infinicoder.verification.behavior_examples.run_process",
            side_effect=[
                SimpleNamespace(output="\n".join(rows), exit_code=0, timed_out=False, truncated=False)
                for rows in (outputs, outputs[::-1])
            ],
        ), patch.object(review.request.execution_adapter, "program", "/usr/bin/bwrap"):
            self.assertIsNone(review.observe(1, submitting=True))
        self.assertEqual(review.events[-2]["status"], "unconfirmed")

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
        self.assertFalse(review.omissions)
        combined = task.replace("and returns the first", "and returns a new list. Return the first")
        declared = self.review(combined + "\nassert layout.size([1], 1) == [1]")
        self.assertFalse(declared.omissions)
        for case in declared.cases:
            self.assertIs(case["aliases_input"], False)
            self.assertIs(case["list_result"], True)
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
            "Fix layout.size. Preserve interfaces.\n- Please return a new list.\n- **No input mutation.**\n"
            "assert layout.size([2,1]) == [1,2]"
        )
        for phrase in ("Do not modify inputs.", "Keep inputs unchanged.", "Do not change arguments."):
            contract = self.review(task.replace("No input mutation.", phrase))
            self.assertFalse(contract.omissions)
            self.assertIs(contract.cases[0]["mutated"], False)
        review = self.review(task)
        self.source.write_text("def size(values): values.sort(); return values\n")
        self.assertIn("failed twice", review.observe(2, submitting=True))
        actual = next(e["actual"] for e in review.events if e["status"] == "mismatch")
        self.assertEqual(actual, dict(expect=[1, 2], mutated=True, aliases_input=True))
        repeated = self.review(task + "\nassert layout.size([2,1]) == [1,2]")
        self.source.write_text("cache = {}\ndef size(values): return cache.setdefault(tuple(values), sorted(values))\n")
        self.assertIn("aliases_input", repeated.observe(3, submitting=True))
        nested = self.review(task.replace("size([2,1])", "size({'x':[1,2]})"))
        self.source.write_text("def size(values): values['x'] = list(values['x']); return values['x']\n")
        nested.observe(2, submitting=True)
        self.assertEqual(next(e["actual"] for e in nested.events if e["status"] == "mismatch"), actual)
        self.source.write_text("def size(values): return sorted(values)\n")
        self.assertIsNone(review.observe(4, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")

    def test_multiple_iterators_are_independent_in_a_single_call(self):
        from namespace_support import require_namespace

        require_namespace()
        self.source.write_text("def size(a, b): return next(a) + next(b)\n")
        review = self.review(
            "Only edit totals.py.\nassert totals.size(iter([2]), b=iter([3])) == 5"
        )
        self.assertEqual(len(review.cases), 1)
        self.assertIsNone(review.observe(2, submitting=True))
        self.assertEqual(review.events[-2]["status"], "matched")
        self.source.write_text("def size(a, b): return next(a)\n")
        self.assertIn("failed twice", review.observe(4, submitting=True))

    def test_explicit_iterator_is_not_folded_into_a_list_example(self):
        review = self.review(
            "Fix layout.size. Preserve interfaces.\n"
            "assert layout.size(iter([7])) == 1\nassert layout.size([7]) == 1"
        )
        self.assertEqual([case.get("iterator") for case in review.cases], [0, None])
