"""Detect consecutive actions with no useful effect in the plain Native loop."""

import re
import time

from infinicoder.execution.native_delivery import source_bytes
from infinicoder.execution.workspace_tools import Workspace, sha256


# Only literal, single-command overwrites have a known postcondition. Never
# interpret expansions, appends, pipelines, or the rest of a shell program.
_WRITE = re.compile(r"cat[ \t]+<<[ \t]*'(?P<tag>\w+)'[ \t]+>[ \t]*(?P<file>[\w./-]+)[ \t]*")
_SCRIPT = re.compile(r"python3? +(?P<path>/(?:tmp/[\w./-]+|tmp[\w.-]+)\.py)")
_FRAME = re.compile(r'^  File "([^"]+)"', re.MULTILINE)
_SETUP = re.compile(r"^(?:NameError|ModuleNotFoundError|ImportError): .+$", re.MULTILINE)


def _literal_write(command):
    header, _, body = command.partition("\n")
    match = _WRITE.fullmatch(header)
    if not match:
        return None
    tag = match["tag"]
    contents, _, end = body.rpartition("\n")
    if end != tag or tag in contents.split("\n"):
        return None
    return match["file"].removeprefix("/workspace/"), (contents + "\n").encode()


def _broken_probe(command, output, checkpoint):
    """Only count failures confined to an ephemeral Python diagnostic."""
    if not checkpoint or not output.get("returncode"):
        return None
    run = _SCRIPT.fullmatch(command.rsplit("\n", 1)[-1])
    if not run or ".." in run["path"].split("/"):
        return None
    log = output.get("output", "")
    frames = _FRAME.findall(log)
    error = _SETUP.search(log)
    if not error or not frames or run["path"] not in frames:
        return None
    if set(frames) - {run["path"], "<string>"}:
        return None
    return ("probe_setup", checkpoint, run["path"], sha256(log.encode()))


class NativeProgress:
    """One warning, then return to the caller's independent verifier."""

    def __init__(self, workspace, delivery=None, *, window=None):
        self.workspace = workspace
        self.delivery = delivery
        self.window = window
        self.revision = None
        self.last = None
        self.count = 0
        self.events = []

    def _repeated_observation(self, command, output, checkpoint):
        if not self.window.compressions or not command:
            return None
        code, text = output.get("returncode"), output.get("output")
        if type(code) is not int or not isinstance(text, str):
            return None
        return (
            "repeated_observation",
            checkpoint,
            sha256(command.encode()),
            code,
            sha256(text.encode()),
        )

    def _compare_workspace(self):
        """Warn before stopping. Lost evidence must start a fresh streak."""
        if self.count % 4:
            return None
        try:
            revision = Workspace(self.workspace).revision(
                deadline=min(self.window.deadline, time.monotonic() + 1)
            )
        except (OSError, ValueError):
            self.last = self.revision = None
            self.count = 0
            return None
        previous, self.revision = self.revision, revision
        if previous is None:
            return False
        return True if previous == revision else None

    def observe(self, action, output):
        command = action.get("command", "").strip()
        checkpoint = None
        if self.delivery is not None:
            self.delivery.observe(action, output)
            checkpoint = self.delivery.checkpoint
        if self.window is None or not self.window.recovery.monitor_stalls:
            return None
        key = None
        if not output.get("exception_info"):
            if output.get("returncode") == 0 and not output.get("output"):
                write = _literal_write(command)
                if write:
                    path, data = write
                    try:
                        if source_bytes(self.workspace, path) == data:
                            key = ("identical_write", checkpoint, path, sha256(data))
                    except (OSError, ValueError):
                        pass
            else:
                key = _broken_probe(command, output, checkpoint)
            if key is None:
                key = self._repeated_observation(command, output, checkpoint)
        if key != self.last:
            self.revision = None
        self.count = self.count + 1 if key and self.last == key else int(bool(key))
        self.last = key
        if self.count < 2:
            return None
        if key[0] == "repeated_observation":
            # Shell output alone cannot distinguish a loop from incremental work.
            stop = self._compare_workspace()
            if stop is None:
                return None
        else:
            stop = self.count >= 3
        event = dict(reason=key[0], repetitions=self.count, stop=stop)
        self.events.append(event)
        return event
