"""Bound ordinary Native requests without modifying the recorded trajectory."""

import re
import time

from infinicoder.memory.native_memory import MemoryCapacityError
from infinicoder.runtime.agent_execution import CoreDeadline, NativeLoopPolicy
from infinicoder.runtime.native_recovery import NativeRecovery


_LIST = re.compile(r"ls[ \t]+-(?:la?|al|lA|Al)(?:[ \t]+[\w./][\w./-]*)?")
_STAMP = re.compile(
    r"^([d\-l][rwxstST\-]{9}[.+]?\s+\d+\s+\S+\s+\S+\s+\d+\s+)"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +\d{1,2} +"
    r"(?:\d{2}:\d{2}|\d{4})(?= )",
    re.MULTILINE,
)
_TIME_TASK = re.compile(
    r"\b(?:mtime|atime|ctime|timestamps?|dates?|newest|oldest|modified time|modification time)\b"
    r"|时间戳|修改时间|日期|最新文件|最旧文件",
    re.IGNORECASE,
)


def stable_listings(messages, start):
    """Hide incidental checkout dates only in the view of plain directory listings."""
    if _TIME_TASK.search(messages[1]["content"]):
        return messages
    view = messages
    for i in range(start + 1, len(messages)):
        item = messages[i]
        if item["role"] != "user" or item.get("extra", {}).get("returncode") != 0:
            continue
        actions = messages[i - 1].get("extra", {}).get("actions", ())
        if len(actions) != 1 or not _LIST.fullmatch(actions[0].get("command", "").strip()):
            continue
        content, count = _STAMP.subn(r"\1[mtime]", item["content"])
        if count:
            if view is messages:
                view = messages.copy()
            view[i] = dict(item, content=content)
    return view


def _excerpt(text, size):
    if len(text) <= size:
        return text
    return text[: size // 2] + "\n[... omitted ...]\n" + text[-(size // 2) :]


def _truncated_action(item):
    if item["role"] != "user":
        return False
    choices = (item.get("extra", {}).get("response") or {}).get("choices") or []
    return bool(choices and choices[0].get("finish_reason") == "length")


def _retry_view(messages, start):
    """Refocus the last format retry without replaying partial model output."""
    turns = [i for i in range(start, len(messages) - 2) if messages[i]["role"] == "assistant"]
    first = turns[-2] if len(turns) >= 2 else start
    note = _evidence(messages[2:first])
    instruction = (
        "Two replies were cut off. Neither action ran. Give one short action now. "
        "Use a single focused command, with at most one sentence before the code block."
    )
    retry = dict(messages[-1], content=(note + "\n" + instruction).strip())
    return messages[:2] + messages[first:-2] + [retry]


def _evidence(messages):
    """Keep pointers to the latest failure and likely edit outside the live window."""
    failure = edit = ""
    for item in reversed(messages):
        extra = item.get("extra", {})
        if not failure and extra.get("returncode") not in (None, 0):
            failure = "Earlier failure (may be stale): " + _excerpt(item["content"], 480)
        if not edit:
            for action in extra.get("actions", ()):
                command = action.get("command", "")
                if any(
                    op in command for op in (">", "sed -i", "write_text", "apply_patch", "patch ")
                ):
                    edit = "Earlier command (verify effects): " + _excerpt(command, 260)
                    break
        if failure and edit:
            break
    return "\n".join(s for s in (edit, failure) if s)


class NativeWindow:
    """Project only the plain text loop. Adapters retain their own context contracts."""

    def __init__(self, counter, prepare, limit, deadline, *, policy=NativeLoopPolicy()):
        self.policy = policy
        self.recovery = NativeRecovery(policy)
        self.counter = counter
        self.prepare = prepare
        self.limit = limit
        self.deadline = deadline
        self.start = 2
        self.compressions = 0
        self.normalized_queries = 0

    @property
    def format_retries(self):
        return sum(e["route"] == "refocus" for e in self.recovery.events)

    def count(self, packet):
        try:
            count = self.counter(self.prepare(packet), self.deadline - time.monotonic())
        except TimeoutError as exc:
            if time.monotonic() >= self.deadline:
                raise CoreDeadline("coding deadline exhausted during token counting") from exc
            raise
        if type(count) is not int or count < 0:
            raise ValueError("invalid chat token count")
        return count

    def _fits(self, packet):
        return self.count(packet) <= self.limit

    def __call__(self, messages):
        if len(messages) <= 2:
            return messages  # Initial contract is indivisible. The relay checks it.
        start = self.start
        view = stable_listings(messages, start) if self.policy.normalize_listings else messages
        self.normalized_queries += int(view is not messages)
        return self.recovery.project(self, view)

    def truncation_retry(self, messages):
        if all(_truncated_action(m) for m in messages[-2:]):
            return _retry_view(messages, self.start)
        return None

    def compact(self, messages):
        start = self.start
        prefix = messages[:2]
        self.compressions += 1
        # Never start a retained turn in the middle of an assistant action.
        starts = [i for i in range(start, len(messages)) if messages[i]["role"] == "assistant"]
        if not starts or starts[0] != start:
            starts.insert(0, start)
        while True:
            first = starts[0]
            tail = messages[first:]
            if first > 2:
                note = _evidence(messages[2:first])
                history = f"[Earlier history shortened. {note}]\n"
                tail = tail[:-1] + [dict(tail[-1], content=history + tail[-1]["content"])]
                if self._fits(prefix + tail):
                    self.start = first
                    return prefix + tail
                if len(starts) == 1 and self._fits(prefix + messages[first:]):
                    self.start = first
                    return prefix + messages[first:]
            if len(starts) == 1:
                break
            starts = starts[max(1, len(starts) // 4) :]

        # One tool response can exceed the remaining budget by itself. Preserve
        # both ends (including the last traceback) before shortening the action.
        self.start = first
        latest = messages[first:]
        for size in (8192, 4096, 2048, 1024, 512, 256, 96):
            tail = [
                dict(m, content=_excerpt(m["content"], size if m["role"] == "user" else size * 2))
                for m in latest
            ]
            if self._fits(prefix + tail):
                return prefix + tail
        raise MemoryCapacityError("task and minimum action feedback exceed the input budget")
