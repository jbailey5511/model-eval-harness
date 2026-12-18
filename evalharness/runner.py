"""Load a prompt set, run it across endpoints, summarize."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .client import ChatClient, Endpoint, Result, Transport, http_transport
from .graders import grade


@dataclass
class PromptCase:
    id: str
    prompt: str
    expected: str
    grader: str = "contains"
    tolerance: float = 0.01


def load_prompts(path: str | Path) -> list[PromptCase]:
    """Load .jsonl (one case per line) or .json (list of cases)."""
    text = Path(path).read_text()
    if str(path).endswith(".jsonl"):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)
    return [
        PromptCase(
            id=str(r.get("id") or i),
            prompt=r["prompt"],
            expected=str(r["expected"]),
            grader=r.get("grader", "contains"),
            tolerance=float(r.get("tolerance", 0.01)),
        )
        for i, r in enumerate(rows)
    ]


def run_eval(
    cases: list[PromptCase],
    endpoints: list[Endpoint],
    transport: Transport = http_transport,
) -> list[Result]:
    results: list[Result] = []
    for endpoint in endpoints:
        client = ChatClient(endpoint, transport=transport)
        for case in cases:
            result = client.complete(case.prompt, prompt_id=case.id)
            if not result.error:
                result.passed = grade(
                    case.grader, result.output, case.expected, case.tolerance
                )
            results.append(result)
    return results


def summarize(results: list[Result]) -> dict[str, dict]:
    """Per-endpoint: pass rate, mean latency, total tokens, errors."""
    summary: dict[str, dict] = {}
    for r in results:
        s = summary.setdefault(r.endpoint, {
            "model": r.model, "total": 0, "passed": 0, "errors": 0,
            "latency_s_total": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
        })
        s["total"] += 1
        s["passed"] += 1 if r.passed else 0
        s["errors"] += 1 if r.error else 0
        s["latency_s_total"] += r.latency_s
        s["prompt_tokens"] += r.prompt_tokens
        s["completion_tokens"] += r.completion_tokens
    for s in summary.values():
        s["pass_rate"] = round(s["passed"] / s["total"], 4) if s["total"] else 0.0
        s["mean_latency_s"] = (
            round(s["latency_s_total"] / s["total"], 3) if s["total"] else 0.0
        )
        del s["latency_s_total"]
    return summary
