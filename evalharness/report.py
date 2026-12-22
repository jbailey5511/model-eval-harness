"""Render eval results as JSON and Markdown."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone

from .client import Result
from .runner import summarize


def to_json(results: list[Result], meta: dict | None = None) -> str:
    """JSON report: summary plus every result.

    The meta block records when the run happened and how, so a report
    found months later still says what produced it. Compare ignores it.
    """
    from . import __version__

    return json.dumps(
        {
            "meta": {
                "tool": "model-eval-harness",
                "version": __version__,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                **(meta or {}),
            },
            "summary": summarize(results),
            "results": [asdict(r) for r in results],
        },
        indent=2,
    )


def _cell(text: str) -> str:
    """Make arbitrary model output safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _snippet(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def to_markdown(results: list[Result]) -> str:
    summary = summarize(results)
    priced = any(s["cost_usd"] for s in summary.values())
    header = ("| Endpoint | Model | Pass rate | 95% CI | Passed | Errors "
              "| Median latency (s) | p95 latency (s) | Tokens (in/out) |")
    divider = "|---|---|---|---|---|---|---|---|---|"
    if priced:
        header = header[:-1] + " Cost (USD) |"
        divider += "---|"
    lines = ["# Eval report", "", header, divider]
    ranked = sorted(summary.items(),
                    key=lambda kv: (-kv[1]["pass_rate"], kv[0]))
    for name, s in ranked:
        low, high = s["pass_rate_ci95"]
        row = (
            f"| {_cell(name)} | {_cell(s['model'])} | {s['pass_rate']:.1%} "
            f"| {low:.0%} to {high:.0%} "
            f"| {s['passed']}/{s['total']} | {s['errors']} "
            f"| {s['median_latency_s']} | {s['p95_latency_s']} "
            f"| {s['prompt_tokens']}/{s['completion_tokens']} |"
        )
        if priced:
            row = row[:-1] + f" ${s['cost_usd']:.4f} |"
        lines.append(row)

    for name, s in ranked:
        categories = s.get("categories")
        if categories:
            lines += ["", f"## {name} by category", "",
                      "| Category | Pass rate | Passed | Errors |",
                      "|---|---|---|---|"]
            for category, c in categories.items():
                lines.append(
                    f"| {_cell(category)} | {c['pass_rate']:.1%} "
                    f"| {c['passed']}/{c['total']} | {c['errors']} |")
        if s.get("flaky_cases"):
            lines += ["", f"## {name} flaky cases", "",
                      "Passed on some repeats and failed on others: "
                      + ", ".join(f"`{pid}`" for pid in s["flaky_cases"])]

    failures = [r for r in results if r.passed is False or r.error]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            label = f"`{r.endpoint}` / `{r.prompt_id}`"
            if r.repeat:
                label += f" (repeat {r.repeat + 1})"
            if r.error:
                lines.append(f"- {label}: error: {_snippet(r.error)}")
            else:
                wanted = (f", expected {_snippet(r.expected, 80)!r}"
                          if r.expected else "")
                lines.append(
                    f"- {label}: output {_snippet(r.output)!r}{wanted}")
    return "\n".join(lines) + "\n"
