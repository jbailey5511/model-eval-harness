"""Load a prompt set, run it across endpoints, summarize."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .client import ChatClient, Endpoint, Result, Transport, http_transport
from .graders import GRADERS, grade


@dataclass
class PromptCase:
    id: str
    prompt: str
    expected: str
    grader: str = "contains"
    tolerance: float = 0.01


def load_prompts(path: str | Path) -> list[PromptCase]:
    """Load .jsonl (one case per line) or .json (list of cases).

    Bad rows fail here, before any endpoint gets called. A typo in a
    grader name or a duplicated id would otherwise show up halfway
    through a run, or worse, quietly skew the comparison between runs.
    """
    text = Path(path).read_text()
    if str(path).endswith(".jsonl"):
        rows = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {lineno}: not valid JSON") from exc
    else:
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise ValueError(f"{path}: expected a JSON list of cases")
    cases: list[PromptCase] = []
    seen: set[str] = set()
    for i, r in enumerate(rows):
        where = f"{path} case {i + 1}"
        if not isinstance(r, dict):
            raise ValueError(f"{where}: expected an object")
        for field_name in ("prompt", "expected"):
            if field_name not in r:
                raise ValueError(f"{where}: missing {field_name!r}")
        grader = r.get("grader", "contains")
        if grader not in GRADERS:
            raise ValueError(
                f"{where}: unknown grader {grader!r}, "
                f"choose from {sorted(GRADERS)}"
            )
        case_id = str(r.get("id") or i)
        if case_id in seen:
            raise ValueError(f"{where}: duplicate id {case_id!r}")
        seen.add(case_id)
        cases.append(PromptCase(
            id=case_id,
            prompt=r["prompt"],
            expected=str(r["expected"]),
            grader=grader,
            tolerance=float(r.get("tolerance", 0.01)),
        ))
    return cases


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
