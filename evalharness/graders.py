"""Deterministic graders.

Every grader is a pure function of (output, expected) -> bool. Same input,
same verdict, forever — no judge model, no sampling noise. That makes scores
comparable across models and across time.
"""
from __future__ import annotations

import re


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def exact(output: str, expected: str) -> bool:
    return _normalize(output) == _normalize(expected)


def contains(output: str, expected: str) -> bool:
    return _normalize(expected) in _normalize(output)


def regex(output: str, pattern: str) -> bool:
    return re.search(pattern, output, re.IGNORECASE | re.DOTALL) is not None


_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def _first_number(text: str) -> float | None:
    m = _NUMBER.search(text.replace(",", ""))
    return float(m.group()) if m else None


def numeric(output: str, expected: str, tolerance: float = 0.01) -> bool:
    """Pass if the first number in the output is within tolerance (relative,
    or absolute when the expected value is 0) of the expected number."""
    got, want = _first_number(output), _first_number(expected)
    if got is None or want is None:
        return False
    if want == 0:
        return abs(got) <= tolerance
    return abs(got - want) / abs(want) <= tolerance


GRADERS = {
    "exact": exact,
    "contains": contains,
    "regex": regex,
    "numeric": numeric,
}


def grade(kind: str, output: str, expected: str, tolerance: float = 0.01) -> bool:
    if kind not in GRADERS:
        raise ValueError(f"unknown grader {kind!r}; choose from {sorted(GRADERS)}")
    if kind == "numeric":
        return numeric(output, expected, tolerance)
    return GRADERS[kind](output, expected)
