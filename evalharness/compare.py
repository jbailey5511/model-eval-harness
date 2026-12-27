"""Compare two saved eval reports (the JSON written by --json-out).

The point of deterministic grading is that scores are comparable across
time. This turns "did the new model regress?" into a per-prompt diff:
which cases flipped pass to fail or fail to pass, and how each endpoint's
pass rate, latency, and cost moved.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_report(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON") from exc
    if (not isinstance(data, dict) or "results" not in data
            or "summary" not in data
            or not isinstance(data["results"], list)
            or not isinstance(data["summary"], dict)):
        raise ValueError(f"{path} is not an evalharness JSON report")
    return data


def _index(report: dict) -> dict[tuple[str, str, int], dict]:
    index = {}
    for row in report["results"]:
        key = (row["endpoint"], row["prompt_id"], row.get("repeat", 0))
        if key in index:
            # Two rows for one case would silently drop one verdict and
            # could hide a regression, so refuse the report instead.
            raise ValueError(
                f"duplicate result for {key[0]}/{key[1]} repeat {key[2]}")
        index[key] = row
    return index


def _verdict(row: dict) -> str:
    if row.get("error"):
        return "error"
    return "pass" if row.get("passed") else "fail"


def _delta(old: dict | None, new: dict | None, key: str):
    if not old or not new or old.get(key) is None or new.get(key) is None:
        return None
    return round(new[key] - old[key], 6)


def compare_reports(old: dict, new: dict) -> dict:
    """Diff two report dicts. Returns endpoint deltas + per-prompt flips."""
    old_idx, new_idx = _index(old), _index(new)
    endpoints = {}
    for name in sorted(set(old["summary"]) | set(new["summary"])):
        o, n = old["summary"].get(name), new["summary"].get(name)
        endpoints[name] = {
            "old_pass_rate": o["pass_rate"] if o else None,
            "new_pass_rate": n["pass_rate"] if n else None,
            "pass_rate_delta": _delta(o, n, "pass_rate"),
            "old_mean_latency_s": o.get("mean_latency_s") if o else None,
            "new_mean_latency_s": n.get("mean_latency_s") if n else None,
            "mean_latency_delta_s": _delta(o, n, "mean_latency_s"),
            "old_cost_usd": o.get("cost_usd") if o else None,
            "new_cost_usd": n.get("cost_usd") if n else None,
            "cost_delta_usd": _delta(o, n, "cost_usd"),
            "old_errors": o.get("errors") if o else None,
            "new_errors": n.get("errors") if n else None,
        }
    flips = []
    for key in sorted(set(old_idx) & set(new_idx)):
        o, n = old_idx[key], new_idx[key]
        was, now = _verdict(o), _verdict(n)
        if was != now:
            flips.append({
                "endpoint": key[0],
                "prompt_id": key[1],
                "repeat": key[2],
                "was": was,
                "now": now,
                "new_output": (n.get("output") or "")[:160],
                "new_error": n.get("error") or None,
            })
    return {
        "endpoints": endpoints,
        "flips": flips,
        # A case that passed before and does not pass now counts as a
        # regression, whether it failed the grader or errored out.
        "regressions": [f for f in flips
                        if f["was"] == "pass" and f["now"] != "pass"],
        "improvements": [f for f in flips
                         if f["now"] == "pass" and f["was"] != "pass"],
        "only_in_old": sorted(
            f"{e}/{p}" + (f"#{r + 1}" if r else "")
            for e, p, r in set(old_idx) - set(new_idx)),
        "only_in_new": sorted(
            f"{e}/{p}" + (f"#{r + 1}" if r else "")
            for e, p, r in set(new_idx) - set(old_idx)),
    }


def compare_to_markdown(diff: dict) -> str:
    lines = [
        "# Eval comparison",
        "",
        "| Endpoint | Pass rate (old to new) | Delta "
        "| Mean latency (old to new) | Cost (old to new) |",
        "|---|---|---|---|---|",
    ]
    for name, e in diff["endpoints"].items():
        def pct(v):
            return f"{v:.1%}" if v is not None else "n/a"

        def secs(v):
            return f"{v}s" if v is not None else "n/a"

        def money(v):
            return f"${v:.4f}" if v is not None else "n/a"

        delta = (f"{e['pass_rate_delta']:+.1%}"
                 if e["pass_rate_delta"] is not None else "n/a")
        lines.append(
            f"| {name} | {pct(e['old_pass_rate'])} to "
            f"{pct(e['new_pass_rate'])} | {delta} "
            f"| {secs(e['old_mean_latency_s'])} to "
            f"{secs(e['new_mean_latency_s'])} "
            f"| {money(e['old_cost_usd'])} to {money(e['new_cost_usd'])} |"
        )
    for title, flips in (("Regressions", diff["regressions"]),
                         ("Improvements", diff["improvements"])):
        lines += ["", f"## {title} ({len(flips)})", ""]
        if flips:
            for f in flips:
                label = f"`{f['endpoint']}` / `{f['prompt_id']}`"
                if f.get("repeat"):
                    label += f" (repeat {f['repeat'] + 1})"
                detail = f["new_error"] or f"output: {f['new_output']!r}"
                lines.append(
                    f"- {label}: {f['was']} to {f['now']}, {detail}")
        else:
            lines.append("None.")
    if diff["only_in_old"] or diff["only_in_new"]:
        lines += ["", "## Coverage changes", ""]
        if diff["only_in_old"]:
            lines.append(f"- Only in old run: {', '.join(diff['only_in_old'])}")
        if diff["only_in_new"]:
            lines.append(f"- Only in new run: {', '.join(diff['only_in_new'])}")
    return "\n".join(lines) + "\n"
