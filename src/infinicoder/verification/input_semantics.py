"""Compile a narrow set of explicit input and output invariants into data probes."""

import re


# Keep descriptions of the supplied data and result separate from arbitrary
# instructions. Only a single nominal phrase is supported, never code, paths,
# conditional clauses, a state transition or a sequence of actions.
_NOUN = r"[a-z]+(?:-[a-z]+)*(?:'s|')?"
_DESCRIPTION = re.compile(
    rf"(?:returns?|use|support) (?:(?:a|an|the) )?(?:{_NOUN} ){{0,2}}"
    r"(?:lists?|dicts?|dictionaries|arrays?|sets?|strings?|values?|items?|data|"
    r"inputs?|outputs?|results?|totals?|sums?|counts?|averages?|lengths?)"
    r"(?: (?:containing|of|with) (?:the )?(?:input )?(?:items|elements|values|keys|dictionary|list)){0,2}",
    re.I,
)
_IMMUTABLE = re.compile(r"do not mutate (?:arguments|inputs)|no (?:input )?mutation", re.I)


_DOMAIN = re.compile(
    r"(?:negative|positive|empty|zero|duplicate|nonnegative) (?:inputs?|values?|numbers?|items?) "
    r"(?:is|are) (?:allowed|supported|valid)", re.I,
)


def describes_io(clause):
    return any(pattern.fullmatch(clause) for pattern in (_DESCRIPTION, _IMMUTABLE, _DOMAIN))


def _stream_probes(task, parameters):
    """Bind a declared one-shot integer stream and a nonnegative size argument.

    Measure only lengths and reads. Never infer the expected elements or ordering.
    """
    names, minimum = parameters
    if len(names) != 2 or minimum != 2:
        return []
    if not re.search(
        r"\b(?:consumes|takes|accepts) (?:an? )?(?:one-shot|single-pass) "
        r"(?:iterable|iterator) of integers\b",
        task,
        re.I,
    ):
        return []
    size = re.escape(names[1])
    if not re.search(rf"\b{size} (?:must be|is) (?:a )?non[- ]?negative int(?:eger)?\b", task):
        return []
    seq = re.escape(names[0])
    length = rf"(?:n|len\(\s*{seq}\s*\))"
    expression = rf"min\(\s*(?:{size}\s*,\s*{length}|{length}\s*,\s*{size})\s*\)"
    count = re.search(
        rf"\breturns? (?:the )?(?:(?:first|last|smallest|largest|top|bottom) )?"
        rf"{expression} (?:items|values|elements|integers)\b",
        task,
        re.I,
    )
    if not count:
        return []
    probes = []
    for values, limit in [([1, 3, 2], 2), ([2], 3)]:
        probes.append(dict(args=[values, limit], iterator=0, length=min(limit, len(values))))
    if re.search(rf"\b{size}\s*=\s*0 consumes nothing\b", task):
        probes.append(dict(args=[[1], 0], iterator=0, length=0, reads=0))
    return probes


def add_invariants(task, parameters, cases, origins, *, allow_stream=True):
    """Augment only explicitly constrained inputs. Respect the shared case limit."""
    for case in cases:
        inputs = [*case["args"], *case.get("kwargs", {}).values()]
        if any(isinstance(a, (list, dict)) for a in inputs):
            if re.search(
                rf"(?:^|[.;]\s+)(?:{_IMMUTABLE.pattern})"
                r"(?=[.;]|$)",
                task,
                re.I,
            ):
                case["mutated"] = False
            if isinstance(case["expect"], list) and re.search(
                r"(?:^|[.;!?\n])\s*(?:(?:the function|it) )?(?:must )?returns? a new list"
                r"(?![^.;!?\n]*\b(?:if|when|unless|except|otherwise|but)\b)"
                r"(?=[ \t]*(?:[.;!?,\n]|$)|[ \t]+(?:containing|with|of|that|which|"
                r"holding|consisting|including|sorted|in|without|rather than|instead of)\b)",
                task, re.I,
            ):
                case["aliases_input"] = False
    if not allow_stream:
        return
    for probe in _stream_probes(task, parameters):
        if len(cases) >= 4:
            break
        cases.append(probe)
        origins.append(dict(source="one-shot input contract", line=1))
