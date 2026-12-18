"""Review unambiguous write proposals before dispatching a plain Native action.

This is feedback for the agent. The execution adapter remains the authority on
permissions, including for commands whose effects cannot be inferred here.
"""

import ast
from dataclasses import dataclass, replace
import json
from pathlib import PurePosixPath
import re
import time

from infinicoder.analysis.qualified_symbols import forwarding_chain
from infinicoder.execution.native_delivery import source_bytes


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
_FILE = r"[\w/-]+(?:\.[\w-]+)+"
_ONLY = re.compile(
    rf"(?:^|[.!?]\s+|\n)(?:only (?:edit|modify|change)|(?:edit|modify|change) only|"
    rf"allowed scope:\s*[\w.]+ in)\s+({_FILE})(?=\.?(?:\s*$|\s*\n)|\.\s)",
    re.IGNORECASE,
)
_FILES = re.compile(r"(?im)(?:^|[.!?]\s+)allowed source paths:\s*(\[[^\]\n]{1,2048}\])")
_PROTECTED = re.compile(
    rf"(?:^|[.!?]\s+|\n)(?:(?:do not (?:edit|modify|change)|never edit)\s+({_FILE})"
    rf"|keep\s+({_FILE})\s+(?:unchanged|read-only))(?=\.?(?:\s*$|\s*\n)|\.\s)",
    re.IGNORECASE,
)
_PRESERVE = re.compile(
    r"\b(?:keep|preserve|do not (?:modify|change))\b[^\n!?]{0,160}"
    r"\b(?:interfaces?|wrappers?|adapters?|facades?|public api)\b|"
    r"(?:保持|保留|不得修改|不要修改).{0,60}(?:接口|转发层|入口)",
    re.IGNORECASE,
)


def _relative(name):
    path = PurePosixPath(name.removeprefix("/workspace/"))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        return None
    return str(path)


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
    return _relative(match["path"])


def write_target(command):
    """Read only a single literal destination, never execute or rewrite shell."""
    header, sep, body = command.strip().partition("\n")
    if not sep:
        match = _SED.fullmatch(header)
        return _relative(match["path"]) if match else _staged_target(header)
    for pattern in _WRITES:
        match = pattern.fullmatch(header.rstrip())
        if match:
            lines = body.split("\n")
            # A trailing command does not cancel the first redirection. Reject
            # the entire action on conflict, never execute a selected fragment.
            if match["tag"] in lines:
                target = _relative(match["path"])
                if target is not None:
                    return target
                # Never scan the document body for commands. A staged write
                # must transfer the very same file after the closing delimiter.
                tail = "\n".join(lines[lines.index(match["tag"]) + 1 :]).strip()
                return _staged_target(tail, match["path"])
    return None


def _source_scope(task):
    """Accept explicit, unambiguous file declarations only as task guidance."""
    groups = [[p] for p in _ONLY.findall(task)]
    for raw in _FILES.findall(task):
        try:
            groups.append(json.loads(raw))
        except ValueError:
            return ()
    if len(groups) != 1 or not groups[0]:
        return ()
    paths = groups[0]
    if any(not isinstance(p, str) or not re.fullmatch(_FILE, p) for p in paths):
        return ()
    normalized = tuple(_relative(p) for p in paths)
    return normalized if all(normalized) else ()


def _implementation_overwrite(command, chain, path, read):
    """Recognize a complete definition about to replace a forwarding module."""
    if len(command) > 32768:
        return False
    header, _, body = command.strip().partition("\n")
    if ">>" in header:
        return False
    match = next((m for pattern in _WRITES if (m := pattern.fullmatch(header))), None)
    if not match or not match["delimiter"] or _relative(match["path"]) != path:
        return False
    lines = body.splitlines()
    if not lines or lines[-1] != match["tag"] or match["tag"] in lines[:-1]:
        return False
    target, symbol, _ = chain[-1]
    if not all(name == symbol for file, name, _ in chain if file == path):
        return False
    try:
        proposal = ast.parse("\n".join(lines[:-1])).body
        original = ast.parse(read(target)).body
    except (SyntaxError, ValueError, OSError, RecursionError, OverflowError):
        return False
    if not proposal or not all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in proposal[:-1]):
        return False
    functions = [n for n in original if isinstance(n, ast.FunctionDef) and n.name == symbol]
    new = proposal[-1]
    return (
        len(functions) == 1
        and isinstance(new, ast.FunctionDef)
        and new.name == symbol
        and not new.decorator_list
        and ast.dump(new.args) == ast.dump(functions[0].args)
    )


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
        self.sources = () if self.directories else _source_scope(spec.task)
        self.protected = {_relative(a or b) for a, b in _PROTECTED.findall(spec.task)}
        self.protected.discard(None)
        self.artifacts = tuple(spec.required_artifacts)
        self.entries = ()
        if _PRESERVE.search(spec.task):
            self.entries = tuple(
                dict.fromkeys(re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b", spec.task))
            )[:12]
        self.events = []
        self.advised = {}

    def review(self, action, call, *, can_retry):
        if not (self.directories or self.sources or self.entries or self.protected):
            return None
        path = write_target(action.get("command", ""))
        if not path:
            return None
        try:
            if (self.workspace / path).is_dir():
                return None
        except OSError:
            return None
        decision = self._decide(path, can_retry, action["command"])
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

    def _decide(self, path, can_retry, command):
        if self.directories and not path.startswith(self.directories):
            return self._scope(path, self.directories, "directory_scope")
        if path in self.artifacts:
            return None
        if path in self.protected:
            return EditDecision("protected_file", path, f"The task requires {path} unchanged.")
        if self.sources:
            if path not in self.sources:
                return self._scope(path, self.sources, "source_scope")
            return None
        if not can_retry or not self.entries or not path.endswith(".py"):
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
            if path in self.advised:
                if (
                    self.advised[path] != chain
                    or target in self.protected
                    or not _implementation_overwrite(command, chain, path, read)
                ):
                    return None
                self.advised[path] = None
                return EditDecision(
                    "repeated_wrapper_overwrite",
                    path,
                    f"This replaces the forwarding module {path}. Its callers share "
                    f"{symbol} in {target}. Keep {path} intact. Edit the function in "
                    f"{target}, preserving its other definitions. Verify via {name}.",
                    tuple(chain),
                )
            self.advised[path] = chain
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
