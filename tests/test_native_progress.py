import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from infinicoder.runtime.native_progress import NativeProgress


class ProgressTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.monitor = NativeProgress(self.root)
        self.source = self.root / "api.py"
        self.source.write_bytes(b"ok\n")
        self.write = "cat <<'EOF' > api.py\nok\nEOF"

    def observe(self, command, output="", code=0):
        return self.monitor.observe({"command": command}, {"output": output, "returncode": code})

    def test_literal_overwrite_warns_before_stop(self):
        self.assertIsNone(self.observe(self.write))
        self.assertFalse(self.observe(self.write.replace("EOF", "END"))["stop"])
        self.assertTrue(self.observe(self.write)["stop"])

    def test_changed_results_and_other_actions_break_the_streak(self):
        for command in (
            "cat api.py",
            "sleep 1",
            self.write.replace(">", ">>"),
            self.write + "\npython test.py",
            self.write.replace("'EOF'", "EOF"),
        ):
            for _ in range(4):
                self.assertIsNone(self.observe(command))
        self.assertIsNone(self.observe(self.write))
        self.assertIsNone(self.observe(self.write, "new observation"))
        self.assertIsNone(self.observe(self.write))
        self.source.write_bytes(b"changed\n")
        self.assertIsNone(self.observe(self.write))
        self.assertIsNone(self.observe(self.write.replace("ok", "changed")))

    def test_only_unchanged_temporary_setup_failure_after_edit_counts(self):
        command = "python /tmp/probe.py"
        log = '  File "/tmp/probe.py", line 2\nNameError: missing x'
        for _ in range(3):
            self.assertIsNone(self.observe(command, log, 1))
        self.monitor.delivery = Mock(checkpoint="edit")
        self.assertIsNone(self.observe(command, log, 1))
        self.assertIsNone(self.observe(command, log + "2", 1))
        self.assertIsNone(self.observe(command, log, 1))
        self.assertFalse(self.observe(command, log, 1)["stop"])
        self.monitor.delivery.checkpoint = "another"
        self.assertIsNone(self.observe(command, log, 1))
        for _ in range(3):
            self.assertIsNone(self.observe(command, '  File "api.py", line 1\n' + log, 1))
