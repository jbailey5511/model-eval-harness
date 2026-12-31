"""Deterministic graders.

Every grader is a pure function of (output, expected) -> bool. Same input,
same verdict, forever. No judge model, no sampling noise. That makes scores
comparable across models and across time.

Graders:
    exact         normalized output equals expected
    contains      expected appears somewhere in the output
    not_contains  expected appears nowhere in the output
    one_of        output matches one of the pipe-separated alternatives
    regex         expected is a regular expression that must match
    numeric       first number in the output is within tolerance
    numeric_last  last number in the output is within tolerance
    json          output contains JSON that includes the expected shape
"""
from __future__ import annotations

import json
import math
import re
import unicodedata


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text.strip().lower())


def exact(output: str, expected: str) -> bool:
    return _normalize(output) == _normalize(expected)


def contains(output: str, expected: str) -> bool:
    return _normalize(expected) in _normalize(output)


def not_contains(output: str, expected: str) -> bool:
    return _normalize(expected) not in _normalize(output)


def one_of(output: str, expected: str) -> bool:
    """Expected holds alternatives separated by '|', e.g. 'yes|yeah|yep'.

    The whole normalized output must equal one alternative. Use contains
    instead if the answer is allowed to appear inside a sentence.
    """
    got = _normalize(output)
    return any(got == _normalize(alt) for alt in expected.split("|") if alt.strip())


def regex(output: str, pattern: str) -> bool:
    return re.search(pattern, output, re.IGNORECASE | re.DOTALL) is not None


_NUMBER = re.compile(
    r"-?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _numbers(text: str) -> list[float]:
    # Models like to use a unicode minus. Treat it as a plain hyphen.
    text = text.replace("\u2212", "-")
    found = []
    for match in _NUMBER.finditer(text):
        try:
            found.append(float(match.group().replace(",", "")))
        except ValueError:
            continue
    return found


def _numeric(output: str, expected: str, tolerance: float, last: bool) -> bool:
    got_numbers, want_numbers = _numbers(output), _numbers(expected)
    if not got_numbers or not want_numbers:
        return False
    got = got_numbers[-1] if last else got_numbers[0]
    want = want_numbers[0]
    if want == 0:
        return abs(got) <= tolerance
    return abs(got - want) / abs(want) <= tolerance


def numeric(output: str, expected: str, tolerance: float = 0.01) -> bool:
    """Pass if the first number in the output is within tolerance (relative,
    or absolute when the expected value is 0) of the expected number."""
    return _numeric(output, expected, tolerance, last=False)


def numeric_last(output: str, expected: str, tolerance: float = 0.01) -> bool:
    """Like numeric, but checks the last number in the output.

    Handy when the prompt lets the model show its work before answering,
    so the answer is the final number rather than the first one mentioned.
    """
    return _numeric(output, expected, tolerance, last=True)


def _extract_json_values(text: str) -> list:
    """Pull every top level JSON value out of model output, in order.

    The whole output counts when it parses on its own. Otherwise each
    '{' or '[' starts a parse attempt, and a value that parses is
    skipped over so nested objects do not count as separate answers.
    Stray braces in prose, like a "{draft}" note before the real
    answer, fail their attempt and the scan moves past them.
    """
    try:
        return [json.loads(text.strip())]
    except (json.JSONDecodeError, ValueError):
        pass
    decoder = json.JSONDecoder()
    values = []
    index = 0
    while index < len(text):
        if text[index] not in "{[":
            index += 1
            continue
        try:
            value, end = decoder.raw_decode(text, index)
        except (json.JSONDecodeError, ValueError):
            index += 1
            continue
        values.append(value)
        index = end
    return values


def _extract_json(text: str):
    """First JSON value in the output, or None if nothing parses."""
    values = _extract_json_values(text)
    return values[0] if values else None


def _is_subset(got, want) -> bool:
    """True if want is contained in got.

    Dicts match key by key (extra keys in got are fine), lists must match
    element for element, and scalars must be equal. Numbers compare by
    value, so 408 and 408.0 count as the same.
    """
    if isinstance(want, dict):
        return isinstance(got, dict) and all(
            key in got and _is_subset(got[key], value)
            for key, value in want.items()
        )
    if isinstance(want, list):
        return (isinstance(got, list) and len(got) == len(want)
                and all(_is_subset(g, w) for g, w in zip(got, want)))
    if isinstance(want, bool) or isinstance(got, bool):
        return got is want
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return float(got) == float(want)
    if isinstance(want, str) and isinstance(got, str):
        return _normalize(got) == _normalize(want)
    return got == want


def json_subset(output: str, expected: str) -> bool:
    """Pass if the output contains JSON that includes the expected shape.

    Expected is a JSON string, for example '{"city": "Paris"}'. Extra
    keys in the model's answer do not fail the case, which makes this
    good for extraction prompts where you only care about a few fields.
    """
    try:
        want = json.loads(expected)
    except (json.JSONDecodeError, ValueError):
        return False
    # Any top level JSON value in the output may be the answer, so a
    # corrected second object still counts.
    return any(_is_subset(got, want) for got in _extract_json_values(output))


GRADERS = {
    "exact": exact,
    "contains": contains,
    "not_contains": not_contains,
    "one_of": one_of,
    "regex": regex,
    "numeric": numeric,
    "numeric_last": numeric_last,
    "json": json_subset,
}

# Graders that take a tolerance argument.
TOLERANCE_GRADERS = {"numeric", "numeric_last"}


def validate_expected(kind: str, expected: str) -> str | None:
    """Check an expected value makes sense for its grader.

    Returns an error message, or None if the pair looks fine. Used when
    prompt files load, so a broken regex or JSON blob fails before any
    endpoint gets called.
    """
    if kind == "regex":
        try:
            re.compile(expected)
        except re.error as exc:
            return f"invalid regex {expected!r}: {exc}"
    elif kind == "json":
        try:
            json.loads(expected)
        except (json.JSONDecodeError, ValueError):
            return f"expected is not valid JSON: {expected!r}"
    elif kind == "one_of":
        if not any(alt.strip() for alt in expected.split("|")):
            return "one_of needs at least one alternative, separated by '|'"
    elif kind in TOLERANCE_GRADERS:
        if not _numbers(expected):
            return f"expected has no number to compare against: {expected!r}"
    elif not expected.strip():
        return "expected is empty"
    return None


def grade(kind: str, output: str, expected: str, tolerance: float = 0.01) -> bool:
    # A NaN tolerance fails every numeric case and an infinite one
    # passes every case. Both look like model results, so refuse them.
    if (isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError("tolerance must be a finite number, 0 or more")
    if kind not in GRADERS:
        raise ValueError(f"unknown grader {kind!r}; choose from {sorted(GRADERS)}")
    if kind in TOLERANCE_GRADERS:
        return GRADERS[kind](output, expected, tolerance)
    return GRADERS[kind](output, expected)
