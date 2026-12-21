"""Compile the supported task language once for edit guidance and repair evidence."""

from dataclasses import dataclass, field
import json
from pathlib import PurePosixPath
import re

from infinicoder.verification.input_semantics import InputContract
from infinicoder.verification.public_examples import task_statements


_SYMBOL = r"[^\W\d]\w*(?:\.[^\W\d]\w*)+"
_FILE = r"(?:[\w.-]+/)*[\w.-]+"
# Unquoted names can denote either a file to create or a Python symbol.
_FILE_SUFFIXES = frozenset(
    ".py .pyi .c .cc .cpp .cxx .h .hpp .cu .cuh .rs .js .ts .go .java .sh "
    ".toml .cfg .ini .json .yaml .yml .md .txt".split()
)
_PATH = re.compile(rf"""([`'"]?)((?:\./|/workspace/)?{_FILE})\1""")
_ONLY = re.compile(
    r"(?:only (?:edit|modify|change)|(?:edit|modify|change) only|allowed scope:\s*([\w.]+) in)\s+(.+)", re.I
)
_DENY = re.compile(
    r"((?:do not|don't|never) (?:edit|modify|change)|keep)\s+(.+?)"
    r"(\s+(?:unchanged|read-only))?", re.I,
)
_COORDINATOR = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+", re.I)
_NAMED_INTERFACE = re.compile(r"(?:[\w/-]+[ \t]+)+(?:interfaces?|signatures?|api)", re.I)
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
    for clause in re.split(r"(?<=[.!?;])\s+|[。！？；]", text):
        clause = re.sub(r"(?i)^(?:constraints?[:：]\s*)?(?:please\s+)?", "", clause.strip())
        if clause.endswith((".", "!", ";")):
            clause = clause[:-1]
        if clause:
            yield clause


@dataclass
class EditContract:
    """Keep file authority separate from a description of the public API."""

    sources: tuple[str, ...] = ()
    function: str | None = None
    protected: set[str] = field(default_factory=set)
    protected_dirs: set[str] = field(default_factory=set)
    protect_tests: bool = False
    preserve_interfaces: bool = False
    ambiguous_scope: bool = False
    omissions: set[str] = field(default_factory=set)
    targets: set[str] = field(default_factory=set)
    parameters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    inputs: InputContract = field(default_factory=InputContract)
    statements: list[tuple[int, str]] = field(default_factory=list)

    def protects(self, path):
        file = PurePosixPath(path)
        if path in self.protected or any(str(p) in self.protected_dirs for p in file.parents):
            return True
        return self.protect_tests and (
            any(part in ("test", "tests") for part in file.parts)
            or file.stem.startswith("test_") or file.stem.endswith("_test")
            or file.name in ("test.py", "tests.py", "conftest.py")
        )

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
        allow = _ONLY.fullmatch(clause)
        if allow:
            # Never turn a list of restrictions into a broader write grant.
            return self._scope_operand(allow[2], workspace, False, allow[1])
        deny = _DENY.fullmatch(clause)
        if not deny:
            return self.inputs.declare(clause)

        # A shared verb can govern objects of different kinds. Compile every
        # object, even when another one cannot authorize automatic repair.
        verb, subjects, suffix = deny.groups(default="")
        complete = True
        for subject in _COORDINATOR.split(subjects):
            if not self._protect(subject, f"{verb} {subject}{suffix}", workspace):
                complete = False
        return complete

    def _protect(self, literal, clause, workspace):
        if literal.lower() in ("tests", "the tests"):
            self.protect_tests = True
            return True
        if self.inputs.declare(clause):
            if (workspace / literal).is_file():
                # Preserve both interpretations of an existing input name.
                self.protected.add(literal)
                return False
            return True
        if _PRESERVE.fullmatch(clause):
            self.preserve_interfaces = True
            return True
        if _NAMED_INTERFACE.fullmatch(literal):
            # A descriptive interface name is a hint, not a resolved symbol.
            # Keep ordinary edits available but withhold automatic repair.
            self.preserve_interfaces = True
            return False
        return self._scope_operand(literal, workspace, True, None)

    def _scope_operand(self, literal, workspace, deny, function):
        """Classify one operand, keeping unsupported patterns distinct from prose."""
        operand = literal.strip("`'\"")
        if deny and operand.endswith(("/*", "/**", "/")):
            directory = relative_path(operand.rsplit("/", 1)[0])
            if directory and re.fullmatch(_FILE, directory):
                self.protected_dirs.add(directory)
                return True
        path = _PATH.fullmatch(literal)
        name = relative_path(path[2]) if path else None
        if not name:
            # Only complete path tokens are operands. A slash or version
            # number in an ordinary business sentence is not a file grant.
            if (function or not any(c.isspace() for c in literal)
                    or re.search(r"[`*?\\]|\b[^\W\d][\w-]*\.[\w-]+", literal)):
                self.ambiguous_scope = True
            return False

        # Classify before losing spelling information to path normalization.
        # Neither "./module.ext" nor a quoted file grant denotes a Python API.
        qualified = ("/" not in path[2] and (deny or not path[1])
                     and not function and re.fullmatch(_SYMBOL, name)
                     and PurePosixPath(name).suffix not in _FILE_SUFFIXES)
        module = name.rpartition(".")[0].replace(".", "/") + ".py"
        try:
            known_file = (workspace / name).is_file()
            known_module = qualified and (workspace / module).is_file()
        except OSError:
            self.ambiguous_scope = True
            return False
        # A bare word can describe a property of the change. Keep explicit
        # filenames and existing entries authoritative, even without a suffix.
        bare = not function and not known_file and literal == name and name.isalpha()
        if bare and name.casefold() in {"formatting", "whitespace"}:
            return False
        if qualified and not known_file:
            # Unknown qualified names cannot grant automatic edits. A known
            # module still bounds ordinary suggestions to the containing file.
            if deny:
                self.protected.update((module, name))
            else:
                self.targets.add(name)
                if known_module and not self._allow([module]):
                    self.ambiguous_scope = True
            return False
        if deny:
            self.protected.add(name)
            return not bare
        if self._allow([name], function):
            return not bare
        self.ambiguous_scope = True
        return False
