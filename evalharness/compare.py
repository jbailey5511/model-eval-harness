"""Compare two saved eval reports (the JSON written by --json-out).

The point of deterministic grading is that scores are comparable across
time. This turns "did the new model regress?" into a per-prompt diff:
which cases flipped pass->fail or fail->pass, and how each endpoint's
pass rate and latency moved.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_report(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text())
    if "results" not in data or "summary" not in data:
        raise ValueError(f"{path} is not an evalharness JSON report")
    return data


def _index(report: dict) -> dict[tuple[str, str], dict]:
    return {(r["endpoint"], r["prompt_id"]): r for r in report["results"]}


def compare_reports(old: dict, new: dict) -> dict:
    """Diff two report dicts. Returns endpoint deltas + per-prompt flips."""
    old_idx, new_idx = _index(old), _index(new)
    endpoints = {}
    for name in sorted(set(old["summary"]) | set(new["summary"])):
        o, n = old["summary"].get(name), new["summary"].get(name)
        endpoints[name] = {
            "old_pass_rate": o["pass_rate"] if o else None,
            "new_pass_rate": n["pass_rate"] if n else None,
            "pass_rate_delta": (
                round(n["pass_rate"] - o["pass_rate"], 4) if o and n else None
            ),
            "old_mean_latency_s": o["mean_latency_s"] if o else None,
            "new_mean_latency_s": n["mean_latency_s"] if n else None,
        }
    flips = []
    for key in sorted(set(old_idx) & set(new_idx)):
        o, n = old_idx[key], new_idx[key]
        if bool(o.get("passed")) != bool(n.get("passed")):
            flips.append({
                "endpoint": key[0],
                "prompt_id": key[1],
                "was": "pass" if o.get("passed") else "fail",
                "now": "pass" if n.get("passed") else "fail",
                "new_output": (n.get("output") or "")[:160],
                "new_error": n.get("error"),
            })
    return {
        "endpoints": endpoints,
        "flips": flips,
        "regressions": [f for f in flips if f["now"] == "fail"],
        "improvements": [f for f in flips if f["now"] == "pass"],
        "only_in_old": sorted(f"{e}/{p}" for e, p in set(old_idx) - set(new_idx)),
        "only_in_new": sorted(f"{e}/{p}" for e, p in set(new_idx) - set(old_idx)),
    }


def compare_to_markdown(diff: dict) -> str:
    lines = [
        "# Eval comparison",
        "",
        "| Endpoint | Pass rate (old -> new) | Delta | Mean latency (old -> new) |",
        "|---|---|---|---|",
    ]
    for name, e in diff["endpoints"].items():
        def pct(v):
            return f"{v:.1%}" if v is not None else "n/a"
        delta = (f"{e['pass_rate_delta']:+.1%}"
                 if e["pass_rate_delta"] is not None else "n/a")
        lines.append(
            f"| {name} | {pct(e['old_pass_rate'])} -> {pct(e['new_pass_rate'])} "
            f"| {delta} | {e['old_mean_latency_s']}s -> "
            f"{e['new_mean_latency_s']}s |"
        )
    for title, flips in (("Regressions (pass -> fail)", diff["regressions"]),
                         ("Improvements (fail -> pass)", diff["improvements"])):
        lines += ["", f"## {title} ({len(flips)})", ""]
        if flips:
            for f in flips:
                detail = f["new_error"] or f"output: {f['new_output']!r}"
                lines.append(f"- `{f['endpoint']}` / `{f['prompt_id']}`: {detail}")
        else:
            lines.append("None.")
    if diff["only_in_old"] or diff["only_in_new"]:
        lines += ["", "## Coverage changes", ""]
        if diff["only_in_old"]:
            lines.append(f"- Only in old run: {', '.join(diff['only_in_old'])}")
        if diff["only_in_new"]:
            lines.append(f"- Only in new run: {', '.join(diff['only_in_new'])}")
    return "\n".join(lines) + "\n"
