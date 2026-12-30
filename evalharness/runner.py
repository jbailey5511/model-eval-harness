"""Load a prompt set, run it across endpoints, summarize."""
from __future__ import annotations

import json
import math
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .client import ChatClient, Endpoint, Result, Transport, http_transport
from .graders import GRADERS, grade, validate_expected


@dataclass
class PromptCase:
    id: str
    prompt: str
    expected: str
    grader: str = "contains"
    tolerance: float = 0.01
    category: str = ""  # optional grouping, e.g. "math"; used in reports


KNOWN_FIELDS = {"id", "prompt", "expected", "grader", "tolerance", "category"}


def load_prompts(path: str | Path) -> list[PromptCase]:
    """Load .jsonl (one case per line) or .json (list of cases).

    Bad rows fail here, before any endpoint gets called. A typo in a
    grader name or a duplicated id would otherwise show up halfway
    through a run, or worse, quietly skew the comparison between runs.
    The expected value is checked against its grader too, so a broken
    regex or a JSON blob that does not parse fails at load time.
    """
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        rows = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {lineno}: not valid JSON") from exc
    else:
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: not valid JSON") from exc
        if not isinstance(rows, list):
            raise ValueError(f"{path}: expected a JSON list of cases")
    if not rows:
        raise ValueError(f"{path}: no cases found")
    cases: list[PromptCase] = []
    seen: set[str] = set()
    for i, r in enumerate(rows):
        where = f"{path} case {i + 1}"
        if not isinstance(r, dict):
            raise ValueError(f"{where}: expected an object")
        unknown = sorted(set(r) - KNOWN_FIELDS)
        if unknown:
            raise ValueError(
                f"{where}: unknown field(s) {unknown}, "
                f"known fields are {sorted(KNOWN_FIELDS)}"
            )
        for field_name in ("prompt", "expected"):
            if field_name not in r:
                raise ValueError(f"{where}: missing {field_name!r}")
        if not isinstance(r["prompt"], str) or not r["prompt"].strip():
            raise ValueError(f"{where}: prompt must be a non-empty string")
        grader = r.get("grader", "contains")
        if grader not in GRADERS:
            raise ValueError(
                f"{where}: unknown grader {grader!r}, "
                f"choose from {sorted(GRADERS)}"
            )
        expected = r["expected"]
        if isinstance(expected, (dict, list)):
            # Let JSON cases write the expected shape as real JSON
            # instead of an escaped string.
            expected = json.dumps(expected)
        expected = str(expected)
        problem = validate_expected(grader, expected)
        if problem:
            raise ValueError(f"{where}: {problem}")
        raw_tolerance = r.get("tolerance", 0.01)
        if isinstance(raw_tolerance, bool):
            raise ValueError(f"{where}: tolerance must be a number")
        try:
            tolerance = float(raw_tolerance)
        except (TypeError, ValueError):
            raise ValueError(f"{where}: tolerance must be a number") from None
        # JSON files can carry NaN and Infinity, and float() accepts
        # them as strings too. Either one would silently decide every
        # numeric case before the model answers.
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError(
                f"{where}: tolerance must be finite and not negative")
        case_id = str(r.get("id") or i)
        if case_id in seen:
            raise ValueError(f"{where}: duplicate id {case_id!r}")
        seen.add(case_id)
        cases.append(PromptCase(
            id=case_id,
            prompt=r["prompt"],
            expected=expected,
            grader=grader,
            tolerance=tolerance,
            category=str(r.get("category") or ""),
        ))
    return cases


def _result_key(result: Result) -> tuple[str, str, int]:
    return (result.endpoint, result.prompt_id, result.repeat)


def load_checkpoint(path: str | Path) -> list[Result]:
    """Read results saved by an earlier run, one JSON object per line."""
    results = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        known = {f for f in Result.__dataclass_fields__}
        results.append(Result(**{k: v for k, v in row.items() if k in known}))
    return results


def run_eval(
    cases: list[PromptCase],
    endpoints: list[Endpoint],
    transport: Transport = http_transport,
    *,
    concurrency: int = 1,
    repeats: int = 1,
    progress: Callable[[Result, int, int], None] | None = None,
    checkpoint: str | Path | None = None,
    resume: bool = False,
    **client_options,
) -> list[Result]:
    """Run every case against every endpoint and grade the answers.

    concurrency runs cases in parallel threads (results still come back
    in endpoint, case, repeat order). repeats runs each case that many
    times, which is how you spot a model that only passes sometimes.
    progress, if given, is called with (result, done, total) as each
    case finishes. checkpoint appends each finished result to a JSONL
    file as it lands; with resume=True, results already in that file
    are reused instead of calling the endpoint again, so a crashed or
    interrupted run picks up where it left off. Extra keyword arguments
    (temperature, system, retries, timeout, ...) go to ChatClient.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    names = [e.name for e in endpoints]
    if len(set(names)) != len(names):
        raise ValueError(f"endpoint names must be unique, got {names}")

    jobs = [(endpoint, case, repeat)
            for endpoint in endpoints
            for case in cases
            for repeat in range(repeats)]
    done: dict[tuple[str, str, int], Result] = {}
    if checkpoint and resume and Path(checkpoint).exists():
        for result in load_checkpoint(checkpoint):
            done[_result_key(result)] = result
    todo = [job for job in jobs
            if (job[0].name, job[1].id, job[2]) not in done]

    clients = {e.name: ChatClient(e, transport=transport, **client_options)
               for e in endpoints}
    lock = threading.Lock()
    finished = len(jobs) - len(todo)

    def work(job) -> Result:
        nonlocal finished
        endpoint, case, repeat = job
        result = clients[endpoint.name].complete(case.prompt, prompt_id=case.id)
        result.category = case.category
        result.expected = case.expected
        result.grader = case.grader
        result.repeat = repeat
        if not result.error:
            result.passed = grade(
                case.grader, result.output, case.expected, case.tolerance)
        with lock:
            finished += 1
            if checkpoint:
                with open(checkpoint, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(result)) + "\n")
            if progress:
                progress(result, finished, len(jobs))
        return result

    if concurrency == 1:
        fresh = [work(job) for job in todo]
    else:
        fresh = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(work, job) for job in todo]
            for future in as_completed(futures):
                fresh.append(future.result())
    for result in fresh:
        done[_result_key(result)] = result
    return [done[(e.name, c.id, r)] for e, c, r in jobs]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _wilson_interval(passed: int, total: int) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate.

    Small evals lie. 9/10 and 90/100 are both 90%, but only one of them
    means much. The interval says how much.
    """
    if total == 0:
        return (0.0, 0.0)
    z = 1.96
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total
                           + z * z / (4 * total * total)) / denom
    return (round(max(0.0, centre - margin), 4),
            round(min(1.0, centre + margin), 4))


def summarize(results: list[Result]) -> dict[str, dict]:
    """Per-endpoint summary: pass rate with a confidence interval,
    latency spread, tokens, cost, errors, and a per-category breakdown
    when cases carry categories."""
    grouped: dict[str, list[Result]] = {}
    for r in results:
        grouped.setdefault(r.endpoint, []).append(r)
    summary: dict[str, dict] = {}
    for name, rows in grouped.items():
        total = len(rows)
        passed = sum(1 for r in rows if r.passed)
        latencies = [r.latency_s for r in rows]
        low, high = _wilson_interval(passed, total)
        entry = {
            "model": rows[0].model,
            "total": total,
            "passed": passed,
            "errors": sum(1 for r in rows if r.error),
            "pass_rate": round(passed / total, 4) if total else 0.0,
            "pass_rate_ci95": [low, high],
            "mean_latency_s": round(statistics.fmean(latencies), 3)
            if latencies else 0.0,
            "median_latency_s": round(statistics.median(latencies), 3)
            if latencies else 0.0,
            "p95_latency_s": round(_percentile(latencies, 95), 3),
            "prompt_tokens": sum(r.prompt_tokens for r in rows),
            "completion_tokens": sum(r.completion_tokens for r in rows),
            "cost_usd": round(sum(r.cost_usd for r in rows), 6),
        }
        categories: dict[str, dict] = {}
        for r in rows:
            if not r.category:
                continue
            c = categories.setdefault(
                r.category, {"total": 0, "passed": 0, "errors": 0})
            c["total"] += 1
            c["passed"] += 1 if r.passed else 0
            c["errors"] += 1 if r.error else 0
        for c in categories.values():
            c["pass_rate"] = round(c["passed"] / c["total"], 4)
        if categories:
            entry["categories"] = dict(sorted(categories.items()))
        # With repeats, a case that passes sometimes is its own signal.
        repeats = max((r.repeat for r in rows), default=0) + 1
        if repeats > 1:
            by_case: dict[str, list[Result]] = {}
            for r in rows:
                by_case.setdefault(r.prompt_id, []).append(r)
            entry["repeats"] = repeats
            entry["flaky_cases"] = sorted(
                pid for pid, rs in by_case.items()
                if 0 < sum(1 for r in rs if r.passed) < len(rs))
            entry["always_passed"] = sum(
                1 for rs in by_case.values() if all(r.passed for r in rs))
        summary[name] = entry
    return summary
