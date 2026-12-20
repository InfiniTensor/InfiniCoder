"""Review unambiguous write proposals before dispatching a plain Native action.

This is feedback for the agent. The execution adapter remains the authority on
permissions, including for commands whose effects cannot be inferred here.
"""

from dataclasses import dataclass, replace
import json
from pathlib import PurePosixPath
import re
import time

from infinicoder.analysis.qualified_symbols import forwarding_chain
from infinicoder.execution.native_delivery import source_bytes
from infinicoder.verification.input_semantics import describes_io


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
_INSTRUCTION = r"(?:^|[.!?;]\s+|\n)(?:please[ \t]+)?"
_SCOPE_HEADER = (
    _INSTRUCTION + r"(?:only (?:edit|modify|change)|(?:edit|modify|change) only|"
    r"allowed scope:\s*([\w.]+) in)"
)
_ONLY = re.compile(
    _SCOPE_HEADER +
    rf"\s+([`'\"]?)((?:\./|/workspace/)?{_FILE})\2(?=\.?(?:\s*$|\s*\n)|\.\s)",
    re.IGNORECASE,
)
_FILES = re.compile(r"(?im)(?:^|[.!?]\s+)allowed source paths:\s*(\[[^\]\n]{1,2048}\])")
_DENY = _INSTRUCTION + r"(?:(?:do not|don't|never) (?:edit|modify|change)|keep)\s+"
_PROTECTED = re.compile(
    _DENY + rf"([`'\"]?)((?:\./|/workspace/)?{_FILE})\1"
    r"(?:\s+(?:unchanged|read-only))?(?=\.?(?:\s*$|\s*\n)|\.\s)",
    re.IGNORECASE,
)
_DENY_PATH = re.compile(_DENY + r"[`'\"]?[\w./-]+\.\w+", re.IGNORECASE)
_TEST_EXCLUSION = re.compile(_DENY + r"(?:the )?tests(?=\.?\s*$|\.\s)", re.I | re.M)
_PRESERVE = re.compile(
    r"(?:^|[.!?;。！？；\n])\s*(?:please[ \t]+)?"
    r"(?:(?:keep|preserve|do not (?:modify|change|alter))[ \t]+"
    r"(?:(?:the|existing|original|public|function|method)[ \t]+)*"
    r"(?:signatures?|interfaces?|wrappers?|adapters?|facades?|api)\b"
    r"(?:[ \t]+(?:unchanged|intact))?"
    r"|(?:保持|保留|不得修改|不要修改)(?:原有|已有|公开|公共|函数|方法)*(?:接口|转发层|入口|签名))"
    r"(?=[ \t]*(?:[.!?;。！？；\n]|$))",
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


def _instructions(task):
    """Apply the same Markdown boundaries to grants and exclusions."""
    text = re.sub(r"(?m)^[ \t]*(?:(?:[-*+>]|\d+[.)]|#{1,6})[ \t]+)*", "", task)
    return re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)


def _source_scope(task, workspace):
    """Accept explicit, unambiguous file declarations only as task guidance."""
    groups = []
    declarations = _ONLY.findall(task)
    functions = [name for name, _, _ in declarations if name]
    if (
        len(declarations) != len(re.findall(_SCOPE_HEADER + r"\b", task, re.I))
        or len(set(functions)) > 1
        or len(functions) != len(re.findall(r"(?i)\ballowed scope:", task))
        or len(_FILES.findall(task)) != len(re.findall(r"(?i)\ballowed source paths:", task))
    ):
        return None
    for name, quote, literal in declarations:
        # Preserve explicit path syntax before normalization. A bare dotted
        # identifier without a file on disk might instead name a symbol.
        if not name and not quote and re.fullmatch(r"\w+(?:\.\w+)+", literal):
            try:
                if not (workspace / literal).is_file():
                    return None
            except OSError:
                return None
        groups.append([literal])
    for raw in _FILES.findall(task):
        try:
            groups.append(json.loads(raw))
        except ValueError:
            return None
    # Absence is unrestricted guidance. Ambiguity must never broaden a
    # declared edit boundary when the controller chooses a repair target.
    scopes = set()
    for paths in groups:
        if not isinstance(paths, list) or not paths or any(not isinstance(p, str) for p in paths):
            return None
        normalized = frozenset(_relative(p) for p in paths)
        if any(not path or not re.fullmatch(_FILE, path) for path in normalized):
            return None
        scopes.add(tuple(sorted(normalized)))
    if len(scopes) > 1:
        return None
    return next(iter(scopes), ()), functions[0] if functions else None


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
        instructions = _instructions(spec.task)
        scope = _source_scope(instructions, workspace)
        protected = [_relative(path) for _, path in _PROTECTED.findall(instructions)]
        self.ambiguous_scope = (
            scope is None or None in protected or len(protected) != len(_DENY_PATH.findall(instructions))
        )
        self.sources, self.function = scope or ((), None)
        self.protect_tests = bool(_TEST_EXCLUSION.search(instructions))
        self.protected = frozenset(path for path in protected if path is not None)
        self.artifacts = tuple(spec.required_artifacts)
        self.entries = ()
        self.preserve_interfaces = bool(_PRESERVE.search(instructions))
        if self.preserve_interfaces:
            self.entries = tuple(
                dict.fromkeys(re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b", spec.task))
            )[:12]
        self.events = []
        self.advised = set()

    def covers_instruction(self, text, entry):
        """Only understood declarations can accompany an executable example.

        A recognized fragment inside free prose is useful for hints, but it
        cannot rule out additional setup or a conflicting edit boundary.
        """
        instructions = _instructions(text).strip()
        for sentence in re.split(r"(?<=\.)[ \t]+", instructions):
            clause = sentence.removesuffix(".")
            if self.sources and (_ONLY.fullmatch(clause) or _FILES.fullmatch(clause)):
                continue
            if self.protected and _PROTECTED.fullmatch(clause):
                continue
            if self.preserve_interfaces and _PRESERVE.fullmatch(clause):
                continue
            if re.fullmatch(r"(?i:fix|implement) " + re.escape(entry), clause):
                continue
            if describes_io(clause):
                continue
            if self.protect_tests and _TEST_EXCLUSION.fullmatch(clause):
                continue
            return False
        return True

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
        if not (self.directories or self.sources or self.entries or self.protected or self.protect_tests):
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
