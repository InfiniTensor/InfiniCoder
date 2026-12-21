"""Compile the supported task language once for edit guidance and repair evidence."""

from dataclasses import dataclass, field
import json
from pathlib import PurePosixPath
import re

from infinicoder.verification.input_semantics import InputContract
from infinicoder.verification.public_examples import task_statements


_SYMBOL = r"[^\W\d]\w*(?:\.[^\W\d]\w*)+"
_FILE = r"[\w/-]+(?:\.[\w-]+)+"
# Unquoted names can denote either a file to create or a Python symbol.
_FILE_SUFFIXES = frozenset(
    ".py .pyi .c .cc .cpp .cxx .h .hpp .cu .cuh .rs .js .ts .go .java .sh "
    ".toml .cfg .ini .json .yaml .yml .md .txt".split()
)
_PATH = re.compile(rf"""([`'"]?)((?:\./|/workspace/)?{_FILE})\1""")
_ONLY = re.compile(
    r"(?:only (?:edit|modify|change)|(?:edit|modify|change) only|allowed scope:\s*([\w.]+) in)\s+(.+)", re.I
)
_DENY = re.compile(r"(?:(?:do not|don't|never) (?:edit|modify|change)|keep)\s+(.+?)"
                   r"(?:\s+(?:unchanged|read-only))?", re.I)
_PRESERVE = re.compile(
    r"(?:(?:keep|preserve|do not (?:modify|change|alter))[ \t]+"
    r"(?:(?:the|existing|original|public|function|method)[ \t]+)*"
    r"(?:signatures?|interfaces?|wrappers?|adapters?|facades?|api)"
    r"(?:[ \t]+(?:unchanged|intact))?"
    r"|(?:保持|保留|不得修改|不要修改)(?:原有|已有|公开|公共|函数|方法)*(?:接口|转发层|入口|签名))", re.I
)
# A symbol in a compatibility clause is an interface, not a file exclusion.
_INTERFACE = re.compile(
    rf"keep (?:this function|({_SYMBOL})) compatible with existing callers"
    rf"|(?:do not|don't|never) (?:change|modify|alter) "
    rf"(?:(?:the )?signature of ({_SYMBOL})|({_SYMBOL})'s signature)", re.I
)
# Parameters are names only. Arguments with values would be setup calls.
_TARGET = re.compile(
    rf"(?:fix|implement|repair) (`?)({_SYMBOL})(?:\(\s*((?:[^\W\d]\w*(?:\s*,\s*[^\W\d]\w*)*)?)\s*\))?\1", re.I
)
_MARKER = re.compile(r"^(?:(?:[-*+>]|\d+[.)]|#{1,6}|\[[ xX]\])\s+)*")


def relative_path(name):
    path = PurePosixPath(name.removeprefix("/workspace/"))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        return None
    return str(path)


# Emphasis is presentation only when it encloses complete prose tokens.
# Requiring both boundaries preserves path globs, including "*name*.py".
_EMPHASIS = re.compile(
    r"(?<![^\s:：。！？；])(\*{1,2})([^*\n]+)\1(?=$|\s|[:：。！？；]|[.!?;](?:$|\s))"
)


def _clauses(text):
    """Normalize prose once before splitting, even if punctuation is emphasized."""
    text = _MARKER.sub("", text.strip())
    text = _EMPHASIS.sub(r"\2", text)
    text = re.sub(r"(?i)^constraints?[:：]\s*", "", text)
    for clause in re.split(r"(?<=[.!?;])\s+|[。！？；]", text):
        clause = re.sub(r"(?i)^please\s+", "", clause.strip()).removesuffix(".")
        if clause:
            yield clause


@dataclass
class EditContract:
    """Keep file authority separate from a description of the public API."""

    sources: tuple[str, ...] = ()
    function: str | None = None
    protected: set[str] = field(default_factory=set)
    protect_tests: bool = False
    preserve_interfaces: bool = False
    ambiguous_scope: bool = False
    omissions: set[str] = field(default_factory=set)
    targets: set[str] = field(default_factory=set)
    parameters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    inputs: InputContract = field(default_factory=InputContract)
    statements: list[tuple[int, str]] = field(default_factory=list)

    def entries(self):
        """Derive lookup hints from declarations and actual assertion heads."""
        names = sorted(self.targets)
        for _, line in self.statements:
            match = re.match(rf"\s*assert\b[ \t(]*({_SYMBOL})\s*\(", line)
            if match:
                names.append(match[1])
        return tuple(dict.fromkeys(names))[:12]

    @classmethod
    def parse(cls, task, workspace):
        result = cls()
        interrupted = False
        for number, statement in task_statements(task, result.omissions):
            text = statement.strip()
            if not text:
                continue
            if re.match(r"assert\b|(?i:public tests?\s*:)", text):
                if interrupted:
                    result.omissions.add("interrupted_sequence")
                result.statements.append((number, statement))
                continue
            for clause in _clauses(text):
                if not result._declare(clause, workspace):
                    result.omissions.add("unverified_instruction")
            # Comments do not execute between assertions. Their contents
            # still have to be understood before a replay can authorize edits.
            if not text.startswith("#") and result.statements:
                interrupted = True
        return result

    def _allow(self, paths, function=None):
        if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
            return False
        paths = {relative_path(p) for p in paths}
        if not all(p and re.fullmatch(_FILE, p) for p in paths):
            return False
        scope = tuple(sorted(paths))
        if self.sources and self.sources != scope:
            return False
        if function and self.function and self.function != function:
            return False
        self.sources = scope
        self.function = function or self.function
        return True

    def _declare(self, clause, workspace):
        target = _TARGET.fullmatch(clause)
        if target:
            self.targets.add(target[2])
            if target[3] is not None:
                names = tuple(part.strip() for part in target[3].split(",")) if target[3] else ()
                if len(set(names)) != len(names) or self.parameters.setdefault(target[2], names) != names:
                    return False
            return True
        interface = _INTERFACE.fullmatch(clause)
        if interface or _PRESERVE.fullmatch(clause):
            if interface:
                self.targets.update(name for name in interface.groups() if name)
            self.preserve_interfaces = True
            return True
        if clause.lower().startswith("allowed source paths:"):
            try:
                paths = json.loads(clause.partition(":")[2])
            except (ValueError, RecursionError):
                paths = None
            if self._allow(paths):
                return True
            self.ambiguous_scope = True
            return False
        allow, deny = _ONLY.fullmatch(clause), _DENY.fullmatch(clause)
        if not (allow or deny):
            return self.inputs.declare(clause)
        literal = allow[2] if allow else deny[1]
        if deny and literal.lower() in ("tests", "the tests"):
            self.protect_tests = True
            return True
        path = _PATH.fullmatch(literal)
        if path:
            name = relative_path(path[2])
            if deny and name:
                self.protected.add(name)
                return True
            if allow and name:
                explicit = path[1] or "/" in literal or allow[1] or PurePosixPath(name).suffix in _FILE_SUFFIXES
                try:
                    known_file = explicit or (workspace / name).is_file()
                except OSError:
                    known_file = False
                if known_file and self._allow([name], allow[1]):
                    return True
                if not known_file and re.fullmatch(_SYMBOL, name):
                    # A bare qualified function is not a filesystem permission.
                    self.targets.add(name)
                    return False
        if allow or "." in literal:
            self.ambiguous_scope = True
        return False
