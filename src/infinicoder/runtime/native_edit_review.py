"""Review unambiguous write proposals before dispatching a plain Native action.

This is feedback for the agent. The execution adapter remains the authority on
permissions, including for commands whose effects cannot be inferred here.
"""

from dataclasses import dataclass, replace
from pathlib import PurePosixPath
import re
import time

from infinicoder.analysis.qualified_symbols import forwarding_chain
from infinicoder.execution.native_delivery import source_bytes
from infinicoder.runtime.edit_contract import EditContract, relative_path


_PATH = r"[\w./-]+"
_DEST = rf"""(?P<quote>['"]?)(?P<path>{_PATH})(?P=quote)"""
_DOC = r"""<<[ \t]*(?P<delimiter>['"]?)(?P<tag>\w+)(?P=delimiter)"""
_WRITES = (
    re.compile(rf"cat[ \t]+{_DOC}[ \t]+>>?[ \t]*{_DEST}"),
    re.compile(rf"cat[ \t]+>>?[ \t]*{_DEST}[ \t]+{_DOC}"),
)
_SED = re.compile(rf"sed[ \t]+-i[ \t]+'[^'\n]+'[ \t]+{_DEST}")
_INSTALL = re.compile(
    rf"""(?:cp|mv)[ \t]+(?:--[ \t]+)?(?P<q>['"]?)(?P<tmp>/tmp/{_PATH})(?P=q)[ \t]+{_DEST}"""
)
def _staged_target(command, expected=None):
    """Recognize a single literal copy or move out of scratch space."""
    match = _INSTALL.fullmatch(command)
    if not match or (expected is not None and match["tmp"] != expected):
        return None
    source = PurePosixPath(match["tmp"])
    if ".." in source.parts or source == PurePosixPath("/tmp"):
        return None
    if match["path"].endswith("/") or match["path"].split("/")[-1] == ".":
        return None
    return relative_path(match["path"])


def write_target(command):
    """Read only a single literal destination, never execute or rewrite shell."""
    header, sep, body = command.strip().partition("\n")
    if not sep:
        match = _SED.fullmatch(header)
        return relative_path(match["path"]) if match else _staged_target(header)
    for pattern in _WRITES:
        match = pattern.fullmatch(header.rstrip())
        if match:
            lines = body.split("\n")
            # A trailing command does not cancel the first redirection. Reject
            # the entire action on conflict, never execute a selected fragment.
            if match["tag"] in lines:
                target = relative_path(match["path"])
                if target is not None:
                    return target
                # Never scan the document body for commands. A staged write
                # must transfer the very same file after the closing delimiter.
                tail = "\n".join(lines[lines.index(match["tag"]) + 1 :]).strip()
                return _staged_target(tail, match["path"])
    return None


@dataclass(frozen=True)
class EditDecision:
    reason: str
    path: str
    guidance: str
    evidence: tuple = ()
    stop: bool = False


class NativeEditReview:
    """One task-local reviewer. Never turn an inferred target into a write grant."""

    def __init__(self, spec, workspace, deadline):
        self.workspace = workspace
        self.deadline = deadline
        self.directories = tuple(spec.allowed_paths)
        self.contract = EditContract.parse(spec.task, workspace)
        self.ambiguous_scope = self.contract.ambiguous_scope
        self.sources = self.contract.sources if not self.ambiguous_scope else ()
        self.function = self.contract.function
        self.protect_tests = self.contract.protect_tests
        self.protected = frozenset(self.contract.protected)
        self.artifacts = tuple(spec.required_artifacts)
        self.preserve_interfaces = self.contract.preserve_interfaces
        self.entries = self.contract.entries() if self.preserve_interfaces else ()
        self.events = []
        self.advised = set()

    def _protected(self, path):
        if path in self.protected:
            return True
        file = PurePosixPath(path)
        return self.protect_tests and (
            any(part in ("test", "tests") for part in file.parts)
            or file.stem.startswith("test_") or file.stem.endswith("_test")
            or file.name in ("test.py", "tests.py", "conftest.py")
        )

    def permits_repair(self, path):
        """Narrow automatic edits within the caller's existing permissions."""
        return (
            not self.ambiguous_scope
            and (not self.directories or path.startswith(self.directories))
            and (not self.sources or path in self.sources)
            and not self._protected(path)
        )

    def review(self, action, call, *, can_retry):
        if not (self.directories or self.sources or self.entries or self.protected
                or self.protect_tests or self.ambiguous_scope):
            return None
        path = write_target(action.get("command", ""))
        if not path:
            return None
        try:
            if (self.workspace / path).is_dir():
                return None
        except OSError:
            return None
        decision = self._decide(path, can_retry)
        if decision:
            streak = 1
            if self.events:
                last = self.events[-1]
                if (
                    last["call"] + 1 == call
                    and last["path"] == path
                    and last["reason"] == decision.reason
                ):
                    streak += last["consecutive"]
            if streak > 1:
                decision = replace(
                    decision,
                    guidance=decision.guidance
                    + " This path is still blocked. Change approach or submit existing work. "
                    "Four consecutive rejections of the same path end this run.",
                    stop=streak >= 4,
                )
            self.events.append(
                dict(
                    call=call,
                    path=path,
                    reason=decision.reason,
                    evidence=decision.evidence,
                    consecutive=streak,
                    stop=decision.stop,
                )
            )
        return decision

    def _decide(self, path, can_retry):
        if self.directories and not path.startswith(self.directories):
            return self._scope(path, self.directories, "directory_scope")
        if path in self.artifacts:
            return None
        if self._protected(path):
            return EditDecision("protected_file", path, f"The task requires {path} unchanged.")
        if self.ambiguous_scope:
            return EditDecision(
                "ambiguous_scope", path,
                "The file restrictions are ambiguous or unsupported. Clarify the scope before editing.",
            )
        if self.sources:
            if path not in self.sources:
                return self._scope(path, self.sources, "source_scope")
            return None
        if not can_retry or not self.entries or not path.endswith(".py") or path in self.advised:
            return None
        if self.directories:
            return None

        cutoff = min(self.deadline, time.monotonic() + 0.25)

        def read(name):
            if time.monotonic() >= cutoff:
                raise TimeoutError("edit review deadline")
            return source_bytes(self.workspace, name)

        for name in self.entries:
            chain = forwarding_chain(name, read)
            if len(chain) < 3 or path not in {item[0] for item in chain[:-1]}:
                continue
            target, symbol, _ = chain[-1]
            if target == path:
                continue
            self.advised.add(path)
            return EditDecision(
                "forwarding_interface",
                path,
                f"Review the implementation, not the public wrapper. Next run: cat {target}\n"
                f"{name} delegates through {path} to {symbol} in {target}. "
                f"Apply the intended logic to {target} if confirmed. Keep the wrapper unchanged "
                "and test via the original public entry.",
                tuple(chain),
            )
        return None

    @staticmethod
    def _scope(path, allowed, reason):
        hint = (
            "For a Python check, send the test body to python - <<'PY' and close it with "
            "PY on a separate line. Do not redirect it to a project file."
            if path.endswith(".py")
            else "Run diagnostics inline instead of adding files to the project."
        )
        return EditDecision(
            reason,
            path,
            f"{path} is outside the declared edit scope ({', '.join(allowed)[:500]}). " + hint,
        )
