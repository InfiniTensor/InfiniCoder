"""Conservative shell syntax checks for diagnostics and isolated edits.

This never executes or rewrites a command. Foreground syntax does not prove
that an external program cannot fork, or authorize stopping an agent task.
Unsupported shell constructs remain unknown, rather than guessed safe.
"""

import getopt
import re


_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_COMPOUND = frozenset(
    (
        "if",
        "then",
        "elif",
        "else",
        "fi",
        "for",
        "while",
        "until",
        "do",
        "done",
        "case",
        "esac",
        "select",
        "function",
        "coproc",
        "[[",
        "]]",
    )
)
_SHELLS = frozenset(("sh", "bash", "dash", "zsh", "ksh", "fish"))
# Only these utilities treat shell names as data, never as a nested command.
_DATA_COMMANDS = frozenset("cat cp mv ls grep echo printf tee head tail wc diff cmp".split())
_VALUE = re.compile(r"\$\{[A-Za-z_]\w*\}|\$\(\([0-9 \t+*/%<>&|^~!-]+\)\)")
_HERE = re.compile(
    r"""<<[ \t]*(['"]?)([A-Za-z_]\w*)\1(?=[ \t\n|<>])([^\n]*)\n"""
)


# Option arity belongs to the utility, not to the shell lexer. getopt stops
# at the first operand. Unrecognized options must never become executables.
_WRAPPERS = {
    "env": ("iu:C:0", ("ignore-environment", "unset=", "chdir=", "null")),
    "timeout": ("vk:s:", ("verbose", "foreground", "preserve-status", "kill-after=", "signal=")),
    "command": ("pvV", ()),
    "nice": ("n:", ("adjustment=",)),
    "nohup": ("", ()),
}
_FIND_ACTIONS = {"-exec", "-execdir", "-ok", "-okdir"}
_EXPANSION = re.compile(r"\$(?=[\w@*#?$!(){}\-])")
_DYNAMIC = re.compile(_EXPANSION.pattern + r"|[*?]|\[.+\]")


def _invocation(argv):
    """Resolve a statically identified utility and its own operands."""
    while argv:
        name, args = argv[0].rsplit("/", 1)[-1], argv[1:]
        if not name or _DYNAMIC.search(argv[0]):
            return None
        if name not in _WRAPPERS:
            return name, args
        try:
            options, argv = getopt.getopt(args, *_WRAPPERS[name])
        except getopt.GetoptError:
            return None
        if name == "command" and any(flag in ("-v", "-V") for flag, _ in options):
            return name, argv  # Query operands are names, not child commands.
        if name == "env":
            while argv and _ASSIGNMENT.match(argv[0]):
                argv = argv[1:]
        elif name == "timeout":
            if not argv or not re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", argv[0]):
                return None
            argv = argv[1:]
        # Check only consumed wrapper fields. Operands belong to the child.
        if any(_DYNAMIC.search(arg) for arg in args[:len(args) - len(argv)]):
            return None
        if not argv and name == "env":
            return name, []
    return None


def _reports_failure(argv):
    """Check status propagation at each execution boundary, not in data words."""
    invocation = _invocation(argv)
    if not invocation:
        return False
    name, args = invocation
    if name in _DATA_COMMANDS or name in ("[", "test", "command"):
        return True
    if name in _COMPOUND or name in _SHELLS or name in {
        "!", ".", "builtin", "eval", "exec", "set", "shopt", "source", "trap",
    }:
        return False
    if name == "find":
        # Only the batch form propagates a child failure to find's exit
        # status. Validate its child as a command, including nested wrappers.
        # A trailing regex anchor is literal even without quotes.
        if any(_EXPANSION.search(arg) for arg in args):
            return False
        for i, arg in enumerate(args):
            if arg not in _FIND_ACTIONS:
                continue
            if arg not in ("-exec", "-execdir") or ";" in args[i + 1:]:
                return False
            end = next((j for j in range(i + 2, len(args))
                        if args[j - 1:j + 1] == ["{}", "+"]), None)
            if end is None or not _reports_failure(args[i + 1:end - 1]):
                return False
        return True
    # An opaque launcher may itself dispatch a shell or a find predicate.
    return not any(arg.rsplit("/", 1)[-1] in _SHELLS or arg in _FIND_ACTIONS
                   or arg in ("eval", "source") for arg in args)


def _literal_document(command, start):
    """Skip only a complete, non-executable here-document, never later commands."""
    header = _HERE.match(command, start)
    if not header:
        return None
    if "<<" in header[3] or header[3].endswith("\\"):
        return None
    end = re.compile(r"^" + re.escape(header[2]) + r"$", re.M).search(command, header.end())
    if not end:
        return None
    body = command[header.end():end.start()]
    if not header[1] and any(c in body for c in ("$", "`", "\\\n")):
        return None
    # Resume lexing immediately after the delimiter. Only the body is data.
    return header.start(3), header.end() - 1, end.end()


def classify_shell_control(command):
    """Return status, reason and the offending operator's original position.

    Supported: ordinary words, quotes/escapes/comments, foreground lists and
    pipes, and ordinary redirections. Substitutions, heredocs, compound syntax
    and explicit nested shell executors are deliberately unsupported. This is
    an opportunity filter, not a shell validator or a process safety boundary.
    """
    return _classify(command, guarded=False)


def checked_shell_command(command):
    """Require a foreground command whose producer status Bash can propagate.

    Allow simple data expansions in guarded edits. Unknown syntax anywhere in
    the command cannot serve as proof that a writer completed successfully.
    """
    return _classify(command, guarded=True)["status"] == "foreground_syntax"


def _classify(command, *, guarded):
    def result(status, reason, position=None, operator=None):
        return dict(status=status, reason=reason, position=position, operator=operator)

    if not isinstance(command, str) or not command.strip():
        return result("unknown", "missing_command")
    words = []
    word = []
    word_start = None
    command_start = True
    redirect = False
    quote = None
    quote_start = None
    background = None
    document = None
    i = 0

    def literal(c):
        # Keep quoted dollars distinct from expansion syntax in the status
        # analysis only. NUL cannot occur in a real command argument.
        word.append("\0" if guarded and c == "$" else c)

    def finish_word():
        nonlocal word_start, command_start, redirect
        if word_start is not None:
            value = "".join(word)
            if guarded and redirect:
                redirect = False
            else:
                words.append((value, word_start, command_start))
            if not (command_start and _ASSIGNMENT.match(value)):
                command_start = False
            word.clear()
            word_start = None

    while i < len(command):
        if document is not None and i >= document[0]:
            finish_word()
            if i != document[0] or quote is not None or redirect:
                return result("unknown", "unsupported_heredoc", i)
            command_start = True
            i = document[1]
            document = None
            continue
        c = command[i]
        if quote == "'":
            if c == "'":
                quote = None
            else:
                literal(c)
            i += 1
            continue
        if c == "\\":
            if i + 1 == len(command):
                return result("unknown", "dangling_escape", i, c)
            if word_start is None:
                word_start = i
            if command[i + 1] != "\n":
                literal(command[i + 1])
            i += 2
            continue
        if guarded and c == "$":
            value = _VALUE.match(command, i)
            if value:
                if word_start is None:
                    word_start = i
                word.append(value[0])
                i = value.end()
                continue
        if c == "`" or (c == "$" and command[i : i + 2] in ("$(", "${", "$'", '$"')):
            return result("unknown", "unsupported_substitution", i, command[i : i + 2])
        if quote == '"':
            if c == '"':
                quote = None
            else:
                word.append(c)
            i += 1
            continue
        if c in ("'", '"'):
            if word_start is None:
                word_start = i
            quote = c
            quote_start = i
            i += 1
            continue
        if c == "#" and word_start is None:
            end = command.find("\n", i)
            i = len(command) if end < 0 else end
            continue
        if guarded and document is None and command.startswith("<<", i):
            block = _literal_document(command, i)
            if block is not None:
                finish_word()
                i, newline, end = block
                document = (newline, end)
                continue
        if guarded and command.startswith("{}", i):
            if word_start is None:
                word_start = i
            word.append("{}")
            i += 2
            continue
        if c in "(){}" or command.startswith("<<", i):
            return result("unknown", "unsupported_compound_or_heredoc", i, command[i : i + 2])
        if c.isspace():
            finish_word()
            if c == "\n":
                command_start = True
            i += 1
            continue
        if c in "&|;<>":
            finish_word()
            if guarded and command_start and c in "<>":
                return result("unknown", "redirect_before_executable", i, c)
            if command.startswith((";&", ";;&"), i):
                return result("unknown", "unsupported_case_control", i, command[i : i + 3])
            operator = next(
                (
                    op
                    for op in ("&>>", "&&", "||", "|&", ">&", "<&", "&>", ">>", "<>", ">|")
                    if command.startswith(op, i)
                ),
                c,
            )
            if guarded and operator in ("||", "&&"):
                return result("unknown", "conditional_exit_status", i, operator)
            if operator == "&" and background is None:
                background = i
            if operator in ("&", "&&", "||", "|", "|&", ";"):
                command_start = True
            elif guarded:
                redirect = True
            i += len(operator)
            continue
        if word_start is None:
            word_start = i
        word.append(c)
        i += 1
    if document is not None:
        return result("unknown", "unsupported_heredoc", i)
    if quote is not None:
        return result("unknown", "unclosed_quote", quote_start, quote)
    finish_word()
    if guarded:
        argv = []
        for value, position, first in words:
            if first and argv:
                if not _reports_failure(argv):
                    return result("unknown", "unverified_exit_status")
                argv = []
            if not (first and _ASSIGNMENT.match(value)):
                argv.append(value)
        if argv and not _reports_failure(argv):
            return result("unknown", "unverified_exit_status")
    else:
        for value, position, first in words:
            if value.rsplit("/", 1)[-1] in _SHELLS or value in ("eval", "source"):
                return result("unknown", "unsupported_shell_executor_word", position, value)
            if first and (value in _COMPOUND or value in (".", "trap")):
                return result("unknown", "unsupported_compound_command", position, value)
    if background is not None:
        return result("explicit_background", "asynchronous_list_operator", background, "&")
    if not words:
        return result("unknown", "no_command_word")
    return result("foreground_syntax", "supported_foreground_syntax")
