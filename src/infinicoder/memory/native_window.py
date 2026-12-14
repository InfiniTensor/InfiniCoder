"""Bound ordinary Native requests without modifying the recorded trajectory."""

import time

from infinicoder.memory.native_memory import MemoryCapacityError


def _excerpt(text, size):
    if len(text) <= size:
        return text
    return text[: size // 2] + "\n[... omitted ...]\n" + text[-(size // 2) :]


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

    def __init__(self, counter, prepare, limit, deadline):
        self.counter = counter
        self.prepare = prepare
        self.limit = limit
        self.deadline = deadline
        self.start = 2
        self.compressions = 0

    def _fits(self, packet):
        count = self.counter(self.prepare(packet), self.deadline - time.monotonic())
        if type(count) is not int or count < 0:
            raise ValueError("invalid chat token count")
        return count <= self.limit

    def __call__(self, messages):
        if len(messages) <= 2:
            return messages  # Initial contract is indivisible. The relay checks it.
        prefix = messages[:2]
        start = self.start
        if start == 2 and self._fits(messages):
            return messages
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
