import copy
import time
import unittest

from infinicoder.memory.native_memory import MemoryCapacityError
from infinicoder.memory.native_window import NativeWindow
from infinicoder.runtime.agent_execution import NativeLoopPolicy


def count(packet, remaining):
    assert remaining > 0
    return sum(len(m["content"]) for m in packet)


def turn(command, output, code=0):
    return [
        dict(role="assistant", content=command, extra=dict(actions=[dict(command=command)])),
        dict(role="user", content=output, extra=dict(raw_output=output, returncode=code)),
    ]


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.prefix = [dict(role="system", content="protocol"), dict(role="user", content="task")]
        self.window = NativeWindow(count, lambda p: p, 1024, time.monotonic() + 5)

    def test_complete_turns_and_failure_pointers(self):
        messages = self.prefix + turn("sed -i s/x/y/ a", "ok") + turn("make", "bad input", 1)
        self.assertIs(self.window(messages), messages)
        messages += turn("cat a", "source " * 140) + turn("pwd", "/workspace")
        original = copy.deepcopy(messages)
        packet = self.window(messages)
        self.assertEqual(packet[:2], self.prefix)
        self.assertEqual(packet[-2], messages[-2])
        self.assertIn("bad input", packet[-1]["content"])
        self.assertIn("sed -i", packet[-1]["content"])
        self.assertLessEqual(count(packet, 1), 1024)
        self.assertEqual(messages, original)

    def test_single_long_log_and_follow_up(self):
        messages = self.prefix + turn("make", "begin" + "x" * 8000 + "last error", 1)
        packet = self.window(messages)
        self.assertEqual(packet[:3], messages[:3])
        self.assertIn("omitted", packet[-1]["content"])
        self.assertTrue(packet[-1]["content"].endswith("last error"))
        self.assertLessEqual(count(packet, 1), 1024)
        messages += turn("pwd", "here")
        self.assertEqual(self.window(messages)[-2], messages[-2])

    def test_repeated_length_limit_refocuses_only_the_retry(self):
        error = dict(
            role="user",
            content="truncated",
            extra=dict(response=dict(choices=[dict(finish_reason="length")])),
        )
        previous = self.prefix + turn("ls", "listing") + turn("cat a", "body")
        previous += turn("python check.py", "bad input", 1)
        one = previous + [error]
        self.assertIs(self.window(one), one)
        history = one + [error]
        self.assertIs(self.window(history), history)
        self.assertEqual(self.window.format_retries, 0)
        history[3]["content"] = "a" * 2000
        original = copy.deepcopy(history)
        packet = self.window(history)
        self.assertEqual(self.window.format_retries, 1)
        self.assertEqual(packet[:-1], self.prefix + previous[-4:])
        self.assertIn("cut off", packet[-1]["content"])
        self.assertEqual(history, original)
        next_turn = history + turn("pwd", "/workspace")
        self.assertEqual(self.window(next_turn)[-2], next_turn[-2])
        self.assertEqual([e["route"] for e in self.window.recovery.events], ["refocus", "compact"])

    def test_never_shorten_task_for_feedback(self):
        self.prefix[1]["content"] = "a" * 1000
        with self.assertRaises(MemoryCapacityError):
            self.window(self.prefix + turn("foo", "x" * 500))

    def test_recovery_starts_only_beyond_the_exact_limit(self):
        from infinicoder.runtime.native_progress import NativeProgress

        history = self.prefix + turn("cat a", "a" * 1024)
        self.window.limit = count(history, 1)
        monitor = NativeProgress(None, window=self.window)
        self.assertIs(self.window(history), history)
        for _ in range(10):
            self.assertIsNone(monitor.observe({"command": "ls"}, {"returncode": 0, "output": "a"}))
        self.assertIsNone(self.window.recovery.report()["first_overflow"])
        history += turn("cat b", "b")
        packet = self.window(history)
        report = self.window.recovery.report()
        self.assertEqual(report["first_overflow"]["input_tokens"], count(history, 1))
        self.assertEqual(report["first_overflow"]["limit"], self.window.limit)
        self.assertEqual(packet[:2], self.prefix)
        self.assertLessEqual(count(packet, 1), self.window.limit)

    def test_projection_controls_are_independent(self):
        listing = "-rw-r--r-- 1 user user 48 Dec 13 16:32 api.py\n"
        messages = self.prefix + turn("cat a", "a" * 2000) + turn("ls -la", listing)
        for compact in (False, True):
            for normalize in (False, True):
                policy = NativeLoopPolicy(compact_history=compact, normalize_listings=normalize)
                window = NativeWindow(count, lambda p: p, 1024, time.monotonic() + 5, policy=policy)
                packet = window(messages)
                self.assertEqual("[mtime]" in packet[-1]["content"], normalize)
                self.assertEqual(count(packet, 1) <= 1024, compact)
                self.assertEqual(window.compressions, int(compact))
                self.assertEqual(window.normalized_queries, int(normalize))
                self.assertEqual(messages[-1]["content"], listing)
        with self.assertRaises(TypeError):
            NativeLoopPolicy(compact_history="false")

    def test_listing_dates_do_not_change_model_input(self):
        line = "drwxr-xr-x 2 user user 48 Dec 13 16:32 Jan 12 09:35 logs\n"
        original = self.prefix + turn("ls -la", line)
        self.assertIs(self.window(original), original)
        self.window = NativeWindow(
            count,
            lambda p: p,
            1024,
            time.monotonic() + 5,
            policy=NativeLoopPolicy(normalize_listings=True),
        )
        later = self.prefix + turn("ls -la", line.replace("Dec 13 16:32", "May  1  2023"))
        projected = self.window(original)[-1]["content"]
        self.assertEqual(projected, self.window(later)[-1]["content"])
        self.assertIn("Jan 12 09:35 logs", projected)
        self.assertEqual(original[-1]["content"], line)
        for command in ("cat output", "ls -lt", "ls -la | head", "ls -la --full-time"):
            packet = self.prefix + turn(command, line)
            self.assertIs(self.window(packet), packet)
        self.prefix[1]["content"] = "Inspect file timestamps"
        self.assertIs(self.window(original), original)
