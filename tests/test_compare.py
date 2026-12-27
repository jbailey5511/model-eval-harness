import json
import os
import tempfile
import unittest

from evalharness.compare import compare_reports, compare_to_markdown, load_report


def report(rows):
    """rows: list of (endpoint, prompt_id, passed)"""
    results = [{
        "endpoint": e, "model": "m1", "prompt_id": p,
        "output": "ok" if passed else "wrong", "passed": passed,
        "error": None, "latency_s": 0.5,
        "prompt_tokens": 10, "completion_tokens": 2,
    } for e, p, passed in rows]
    total = len(rows)
    passed = sum(1 for _, _, ok in rows if ok)
    return {
        "summary": {"grok": {
            "model": "m1", "total": total, "passed": passed, "errors": 0,
            "pass_rate": round(passed / total, 4), "mean_latency_s": 0.5,
            "prompt_tokens": 10 * total, "completion_tokens": 2 * total,
        }},
        "results": results,
    }


OLD = report([("grok", "a", True), ("grok", "b", True), ("grok", "c", False)])
NEW = report([("grok", "a", True), ("grok", "b", False), ("grok", "c", True),
              ("grok", "d", True)])


class TestCompare(unittest.TestCase):
    def test_flips_detected(self):
        diff = compare_reports(OLD, NEW)
        self.assertEqual([f["prompt_id"] for f in diff["regressions"]], ["b"])
        self.assertEqual([f["prompt_id"] for f in diff["improvements"]], ["c"])

    def test_pass_rate_delta(self):
        diff = compare_reports(OLD, NEW)
        self.assertAlmostEqual(
            diff["endpoints"]["grok"]["pass_rate_delta"], 0.75 - 2 / 3, places=3)

    def test_coverage_changes(self):
        diff = compare_reports(OLD, NEW)
        self.assertEqual(diff["only_in_new"], ["grok/d"])
        self.assertEqual(diff["only_in_old"], [])

    def test_identical_reports_no_flips(self):
        diff = compare_reports(OLD, OLD)
        self.assertEqual(diff["flips"], [])
        self.assertEqual(diff["endpoints"]["grok"]["pass_rate_delta"], 0.0)

    def test_markdown_mentions_regression(self):
        md = compare_to_markdown(compare_reports(OLD, NEW))
        self.assertIn("## Regressions (1)", md)
        self.assertIn("`grok` / `b`", md)

    def test_duplicate_result_rows_raise(self):
        dup = report([("grok", "a", True), ("grok", "a", False)])
        with self.assertRaises(ValueError):
            compare_reports(dup, OLD)

    def test_zero_cost_is_shown_not_na(self):
        old = report([("grok", "a", True)])
        old["summary"]["grok"]["cost_usd"] = 0.0
        new = report([("grok", "a", True)])
        new["summary"]["grok"]["cost_usd"] = 0.0
        md = compare_to_markdown(compare_reports(old, new))
        self.assertIn("$0.0000 to $0.0000", md)

    def test_load_report_round_trip_and_validation(self):
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as fh:
            json.dump(OLD, fh)
            path = fh.name
        try:
            self.assertEqual(load_report(path)["summary"]["grok"]["total"], 3)
        finally:
            os.unlink(path)
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as fh:
            json.dump({"nope": True}, fh)
            bad = fh.name
        try:
            with self.assertRaises(ValueError):
                load_report(bad)
        finally:
            os.unlink(bad)


if __name__ == "__main__":
    unittest.main()
