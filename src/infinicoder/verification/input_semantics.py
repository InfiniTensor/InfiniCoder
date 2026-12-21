"""Compile a narrow set of explicit input and output invariants into data probes."""

from dataclasses import dataclass, field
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
_IMMUTABLE = re.compile(
    r"(?:(?:do not|don't|never) (?:mutate|modify|change|alter) (?:the )?(?:arguments?|inputs?)"
    r"|keep (?:the )?(?:arguments?|inputs?) (?:unchanged|read-only)"
    r"|no (?:input )?mutation)", re.I,
)


_DOMAIN = re.compile(
    r"(?:negative|positive|empty|zero|duplicate|nonnegative) (?:inputs?|values?|numbers?|items?) "
    r"(?:is|are) (?:allowed|supported|valid)", re.I,
)


_LIST_RESULT = re.compile(
    r"(?:(?:the function|it) )?(?:must )?returns? a (?:(new|fresh) )?"
    r"(?:(?:sorted|result|ordered|output) )?list"
    r"(?:(?:, | (?:containing|with|of|that|which|holding|consisting|including|sorted|in|"
    r"without|rather than|instead of)\b)(?!.*\b(?:if|when|unless|except|otherwise|but)\b).*)?", re.I,
)
_STREAM = re.compile(
    r"(?:it )?(?:consumes|takes|accepts) (?:an? )?(?:one-shot|single-pass) "
    r"(?:iterable|iterator) of integers(?: and (returns? .+))?", re.I,
)
_SIZE = re.compile(r"(\w+) (?:must be|is) (?:a )?non[- ]?negative int(?:eger)?")
_ZERO = re.compile(r"(\w+)\s*=\s*0 consumes nothing")
_COUNT = re.compile(
    r"(?i:returns? (?:the )?(?:(?:first|last|smallest|largest|top|bottom) )?)"
    r"min\(\s*(\w+|len\(\s*\w+\s*\))\s*,\s*(\w+|len\(\s*\w+\s*\))\s*\) "
    r"(?i:items|values|elements|integers)"
)


@dataclass
class InputContract:
    """Compile normalized declarations once, then bind them to the actual public API."""

    immutable: bool = False
    list_result: bool = False
    new_list: bool = False
    stream: bool = False
    sizes: set[str] = field(default_factory=set)
    zero_reads: set[str] = field(default_factory=set)
    counts: set[tuple[str, str]] = field(default_factory=set)

    def declare(self, clause):
        if _IMMUTABLE.fullmatch(clause):
            self.immutable = True
            return True
        stream = _STREAM.fullmatch(clause)
        if stream:
            self.stream = True
            if not stream[1]:
                return True
            # The second half has the same contract as a standalone return clause.
            clause = stream[1]
        if result := _LIST_RESULT.fullmatch(clause):
            self.list_result = True
            self.new_list |= bool(result[1])
            # Descriptive tails outside our grammar can inform advice only.
        if count := _COUNT.fullmatch(clause):
            self.counts.add(tuple(re.sub(r"\s+", "", v) for v in count.groups()))
            return True
        if size := _SIZE.fullmatch(clause):
            self.sizes.add(size[1])
            return True
        if zero := _ZERO.fullmatch(clause):
            self.zero_reads.add(zero[1])
            return True
        if _DESCRIPTION.fullmatch(clause):
            # An unsupported modifier must not silently discard an ownership rule.
            return bool(result) or not re.search(r"\b(?:new|fresh)\b.*\blist\b", clause, re.I)
        return bool(_DOMAIN.fullmatch(clause))

    def bind(self, parameters, cases, origins, omissions, *, allow_stream):
        self._add_stream_cases(parameters, cases, origins, omissions, allow_stream)
        for case in cases:
            if self.immutable:
                case["mutated"] = False
            if self.list_result:
                case["list_result"] = True
            if self.new_list:
                case["aliases_input"] = False

    def _add_stream_cases(self, parameters, cases, origins, omissions, allow_stream):
        if not (self.stream or self.sizes or self.zero_reads or self.counts):
            return
        names, minimum = parameters
        if not allow_stream or not self.stream or len(names) != 2 or minimum != 2:
            omissions.add("unbound_stream")
            return
        seq, size = names
        lengths = {"n", f"len({seq})"}
        if (
            self.sizes != {size} or self.zero_reads - {size} or not self.counts
            or not all((a == size and b in lengths) or (b == size and a in lengths)
                       for a, b in self.counts)
        ):
            omissions.add("unbound_stream")
            return
        # Derived probes measure length and consumption, never inferred ordering.
        probes = [
            dict(args=[values, limit], iterator=0, length=min(limit, len(values)))
            for values, limit in [([1, 3, 2], 2), ([2], 3)]
        ]
        if self.zero_reads:
            probes.append(dict(args=[[1], 0], iterator=0, length=0, reads=0))
        for probe in probes:
            if len(cases) >= 4:
                omissions.add("case_limit")
                break
            cases.append(probe)
            origins.append(dict(source="one-shot input contract", line=1))
