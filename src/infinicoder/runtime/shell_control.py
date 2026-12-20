"""Conservative shell syntax checks for diagnostics and isolated edits.

This never executes or rewrites a command. Foreground syntax does not prove
that an external program cannot fork, or authorize stopping an agent task.
Unsupported shell constructs remain unknown, rather than guessed safe.
"""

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
    r"""<<[ \t]*(['"]?)([A-Za-z_]\w*)\1[ \t]*([^\n]*)\n"""
)


def _literal_document_end(command, start):
    """Skip only a complete, non-executable here-document, never later commands."""
    header = _HERE.match(command, start)
    if not header:
        return None
    # Check the whole trailing pipeline/redirection as command syntax,
    # never as part of the literal body.
    tail = header[3]
    if tail and (
        not tail.startswith(("|", ">")) or "<<" in tail
        or not checked_shell_command("cat " + tail)
    ):
        return None
    end = re.compile(r"^" + re.escape(header[2]) + r"$", re.M).search(command, header.end())
    if not end:
        return None
    body = command[header.end():end.start()]
    if not header[1] and any(c in body for c in ("$", "`", "\\\n")):
        return None
    return end.end()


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
    i = 0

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
        c = command[i]
        if quote == "'":
            if c == "'":
                quote = None
            else:
                word.append(c)
            i += 1
            continue
        if c == "\\":
            if i + 1 == len(command):
                return result("unknown", "dangling_escape", i, c)
            if word_start is None:
                word_start = i
            if command[i + 1] != "\n":
                word.append(command[i + 1])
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
        if guarded and command.startswith("<<", i):
            end = _literal_document_end(command, i)
            if end is not None:
                finish_word()
                i = end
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
    if quote is not None:
        return result("unknown", "unclosed_quote", quote_start, quote)
    finish_word()
    executor = None
    find_action = False
    for value, position, first in words:
        if guarded:
            if first:
                executor = None
                find_action = False
            elif executor == "env" and (value == "--" or _ASSIGNMENT.match(value)):
                continue
            elif executor == "timeout" and re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", value):
                executor = None
                continue
            first = first or executor in (None, "env")
        if guarded and first and value in ("!", "set", "shopt", "exec"):
            return result("unknown", "unverified_exit_status", position, value)
        name = value.rsplit("/", 1)[-1]
        if first:
            executor = name
        if guarded and executor == "find":
            if value in ("-exec", "-execdir", "-ok", "-okdir"):
                find_action = True
            elif find_action and value == ";":
                # The semicolon form only sets a predicate, not find's status.
                return result("unknown", "unverified_child_status", position, value)
        data_arguments = guarded and executor in _DATA_COMMANDS
        if not data_arguments and (name in _SHELLS or value in ("eval", "source")):
            return result("unknown", "unsupported_shell_executor_word", position, value)
        if first and (value in _COMPOUND or value in (".", "trap")):
            return result("unknown", "unsupported_compound_command", position, value)
    if background is not None:
        return result("explicit_background", "asynchronous_list_operator", background, "&")
    if not words:
        return result("unknown", "no_command_word")
    return result("foreground_syntax", "supported_foreground_syntax")
