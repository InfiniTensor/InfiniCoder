import copy
import time
import unittest

from infinicoder.memory.native_memory import MemoryCapacityError
from infinicoder.memory.native_window import NativeWindow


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

    def test_never_shorten_task_for_feedback(self):
        self.prefix[1]["content"] = "a" * 1000
        with self.assertRaises(MemoryCapacityError):
            self.window(self.prefix + turn("foo", "x" * 500))
