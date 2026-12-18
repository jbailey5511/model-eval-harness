"""Render eval results as JSON and Markdown."""
from __future__ import annotations

import json
from dataclasses import asdict

from .client import Result
from .runner import summarize


def to_json(results: list[Result]) -> str:
    return json.dumps(
        {"summary": summarize(results), "results": [asdict(r) for r in results]},
        indent=2,
    )


def to_markdown(results: list[Result]) -> str:
    summary = summarize(results)
    lines = [
        "# Eval report",
        "",
        "| Endpoint | Model | Pass rate | Passed | Errors | Mean latency (s) | Tokens (in/out) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["pass_rate"]):
        lines.append(
            f"| {name} | {s['model']} | {s['pass_rate']:.1%} "
            f"| {s['passed']}/{s['total']} | {s['errors']} "
            f"| {s['mean_latency_s']} "
            f"| {s['prompt_tokens']}/{s['completion_tokens']} |"
        )
    failures = [r for r in results if r.passed is False or r.error]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            detail = r.error or f"output: {r.output[:160]!r}"
            lines.append(f"- `{r.endpoint}` / `{r.prompt_id}` — {detail}")
    return "\n".join(lines) + "\n"
