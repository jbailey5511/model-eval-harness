import json
import unittest

from evalharness import Endpoint, grade, load_prompts, run_eval, summarize
from evalharness.__main__ import mock_transport, parse_endpoint
from evalharness.report import to_json, to_markdown
from evalharness.runner import PromptCase


class TestGraders(unittest.TestCase):
    def test_exact_normalizes(self):
        self.assertTrue(grade("exact", "  Ready\n", "ready"))
        self.assertFalse(grade("exact", "ready now", "ready"))

    def test_contains(self):
        self.assertTrue(grade("contains", "The capital is Paris.", "paris"))
        self.assertFalse(grade("contains", "London", "Paris"))

    def test_regex(self):
        self.assertTrue(grade("regex", "answer: 42", r"answer:\s*\d+"))

    def test_numeric_tolerance(self):
        self.assertTrue(grade("numeric", "about 408", "408"))
        self.assertTrue(grade("numeric", "410", "408", tolerance=0.01))
        self.assertFalse(grade("numeric", "500", "408"))
        self.assertFalse(grade("numeric", "no numbers here", "408"))

    def test_unknown_grader(self):
        with self.assertRaises(ValueError):
            grade("vibes", "x", "x")


class TestRunEval(unittest.TestCase):
    def setUp(self):
        self.cases = [
            PromptCase("a", "What is the capital of France?", "Paris"),
            PromptCase("b", "What is 17 * 24?", "408", grader="numeric"),
            PromptCase("c", "Unanswerable?", "something", grader="contains"),
        ]
        self.endpoints = [Endpoint("mock", "https://mock.invalid/v1", "mock-1")]

    def test_mock_run_and_summary(self):
        results = run_eval(self.cases, self.endpoints, transport=mock_transport)
        summary = summarize(results)
        self.assertEqual(summary["mock"]["total"], 3)
        self.assertEqual(summary["mock"]["passed"], 2)
        self.assertAlmostEqual(summary["mock"]["pass_rate"], 2 / 3, places=3)
        self.assertEqual(summary["mock"]["prompt_tokens"], 36)

    def test_transport_error_recorded_not_raised(self):
        def boom(url, headers, payload):
            raise RuntimeError("connection refused")
        results = run_eval(self.cases[:1], self.endpoints, transport=boom)
        self.assertIn("connection refused", results[0].error)
        self.assertIsNone(results[0].passed)

    def test_reports_render(self):
        results = run_eval(self.cases, self.endpoints, transport=mock_transport)
        md = to_markdown(results)
        self.assertIn("| mock |", md)
        self.assertIn("## Failures", md)
        parsed = json.loads(to_json(results))
        self.assertEqual(parsed["summary"]["mock"]["passed"], 2)

    def test_parse_endpoint_with_url_colons(self):
        ep = parse_endpoint("grok=https://api.x.ai/v1:grok-4:XAI_API_KEY")
        self.assertEqual(ep.base_url, "https://api.x.ai/v1")
        self.assertEqual(ep.model, "grok-4")
        self.assertEqual(ep.api_key_env, "XAI_API_KEY")

    def test_load_sample_prompts(self):
        import os
        path = os.path.join(os.path.dirname(__file__), "..", "examples", "prompts.jsonl")
        cases = load_prompts(path)
        self.assertEqual(len(cases), 5)
        self.assertEqual(cases[1].grader, "numeric")


if __name__ == "__main__":
    unittest.main()
