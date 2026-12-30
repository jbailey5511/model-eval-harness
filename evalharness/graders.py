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


def _extract_json(text: str):
    """Pull a JSON value out of model output.

    Tries the whole output first, then a fenced code block, then the
    outermost {...} or [...] span. Returns None if nothing parses.
    """
    candidates = [text.strip()]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1).strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if 0 <= start < end:
            candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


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
    got = _extract_json(output)
    return got is not None and _is_subset(got, want)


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
