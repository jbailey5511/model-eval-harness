import os
import tempfile
import threading
import time
import unittest

from evalharness import Endpoint, load_checkpoint, run_eval, summarize
from evalharness.runner import PromptCase

CASES = [
    PromptCase("a", "capital?", "Paris", category="geo"),
    PromptCase("b", "planet?", "Jupiter", category="sci"),
    PromptCase("c", "symbol?", "H2O", category="sci"),
]
ENDPOINTS = [Endpoint("mock", "https://mock.invalid/v1", "mock-1")]


def answer_transport(url, headers, payload):
    prompt = payload["messages"][-1]["content"]
    answers = {"capital?": "Paris", "planet?": "Mars", "symbol?": "H2O"}
    return {"choices": [{"message": {"content": answers[prompt]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1}}


class TestConcurrency(unittest.TestCase):
    def test_results_keep_order_and_match_sequential(self):
        sequential = run_eval(CASES, ENDPOINTS, transport=answer_transport)
        parallel = run_eval(CASES, ENDPOINTS, transport=answer_transport,
                            concurrency=3)
        self.assertEqual([r.prompt_id for r in parallel], ["a", "b", "c"])
        self.assertEqual([r.passed for r in parallel],
                         [r.passed for r in sequential])

    def test_concurrency_actually_overlaps(self):
        barrier = threading.Barrier(3, timeout=5)

        def slow(url, headers, payload):
            barrier.wait()  # only passes if all three run at once
            return answer_transport(url, headers, payload)

        results = run_eval(CASES, ENDPOINTS, transport=slow, concurrency=3)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(not r.error for r in results))

    def test_bad_arguments_rejected(self):
        with self.assertRaises(ValueError):
            run_eval(CASES, ENDPOINTS, transport=answer_transport,
                     concurrency=0)
        with self.assertRaises(ValueError):
            run_eval(CASES, ENDPOINTS * 2, transport=answer_transport)


class TestRepeatsAndProgress(unittest.TestCase):
    def test_repeats_and_flaky_detection(self):
        calls = {"n": 0}

        def sometimes(url, headers, payload):
            calls["n"] += 1
            text = "Paris" if calls["n"] % 2 else "London"
            return {"choices": [{"message": {"content": text}}],
                    "usage": {}}

        results = run_eval(CASES[:1], ENDPOINTS, transport=sometimes,
                           repeats=4)
        self.assertEqual([r.repeat for r in results], [0, 1, 2, 3])
        summary = summarize(results)["mock"]
        self.assertEqual(summary["repeats"], 4)
        self.assertEqual(summary["flaky_cases"], ["a"])
        self.assertEqual(summary["always_passed"], 0)

    def test_progress_callback_counts_up(self):
        seen = []
        run_eval(CASES, ENDPOINTS, transport=answer_transport,
                 progress=lambda r, done, total: seen.append((done, total)))
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])


class TestCheckpointResume(unittest.TestCase):
    def test_resume_skips_finished_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = os.path.join(tmp, "run.jsonl")
            first = run_eval(CASES[:2], ENDPOINTS,
                             transport=answer_transport,
                             checkpoint=checkpoint)
            self.assertEqual(len(load_checkpoint(checkpoint)), 2)

            calls = {"n": 0}

            def counting(url, headers, payload):
                calls["n"] += 1
                return answer_transport(url, headers, payload)

            resumed = run_eval(CASES, ENDPOINTS, transport=counting,
                               checkpoint=checkpoint, resume=True)
            self.assertEqual(calls["n"], 1)  # only case c was left
            self.assertEqual([r.prompt_id for r in resumed],
                             ["a", "b", "c"])
            self.assertEqual([r.passed for r in resumed],
                             [r.passed for r in first] + [True])

    def test_without_resume_checkpoint_still_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = os.path.join(tmp, "run.jsonl")
            run_eval(CASES, ENDPOINTS, transport=answer_transport,
                     checkpoint=checkpoint)
            self.assertEqual(len(load_checkpoint(checkpoint)), 3)


class TestSummarize(unittest.TestCase):
    def test_categories_and_interval(self):
        results = run_eval(CASES, ENDPOINTS, transport=answer_transport)
        summary = summarize(results)["mock"]
        self.assertEqual(summary["categories"]["geo"]["pass_rate"], 1.0)
        self.assertEqual(summary["categories"]["sci"]["passed"], 1)
        low, high = summary["pass_rate_ci95"]
        self.assertLess(low, summary["pass_rate"])
        self.assertGreater(high, summary["pass_rate"])

    def test_latency_spread(self):
        def timed(url, headers, payload):
            time.sleep(0.01)
            return answer_transport(url, headers, payload)

        summary = summarize(
            run_eval(CASES, ENDPOINTS, transport=timed))["mock"]
        self.assertGreater(summary["median_latency_s"], 0)
        self.assertGreaterEqual(summary["p95_latency_s"],
                                summary["median_latency_s"])

    def test_cost_rolls_up(self):
        priced = [Endpoint("mock", "https://mock.invalid/v1", "mock-1",
                           price_in_per_m=1.0, price_out_per_m=1.0)]
        summary = summarize(
            run_eval(CASES, priced, transport=answer_transport))["mock"]
        # 3 cases, 6 tokens each, at $1 per million
        self.assertAlmostEqual(summary["cost_usd"], 0.000018)


if __name__ == "__main__":
    unittest.main()
