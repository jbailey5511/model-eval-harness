import unittest
import urllib.error

from evalharness import Endpoint
from evalharness.client import ChatClient, HttpError


def ok_transport(text="Paris", prompt_tokens=10, completion_tokens=2):
    def transport(url, headers, payload):
        return {
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens},
        }
    return transport


class TestRetries(unittest.TestCase):
    def setUp(self):
        self.endpoint = Endpoint("mock", "https://mock.invalid/v1", "mock-1")
        self.sleeps = []

    def client(self, transport, **kwargs):
        kwargs.setdefault("sleep", self.sleeps.append)
        kwargs.setdefault("backoff_s", 0.5)
        return ChatClient(self.endpoint, transport=transport, **kwargs)

    def test_rate_limit_retried_then_succeeds(self):
        calls = {"n": 0}

        def flaky(url, headers, payload):
            calls["n"] += 1
            if calls["n"] < 3:
                raise HttpError(429, '{"error": {"message": "slow down"}}')
            return ok_transport()(url, headers, payload)

        result = self.client(flaky).complete("hi", prompt_id="a")
        self.assertEqual(result.output, "Paris")
        self.assertEqual(result.attempts, 3)
        self.assertEqual(self.sleeps, [0.5, 1.0])  # exponential backoff

    def test_retry_after_header_wins_over_backoff(self):
        calls = {"n": 0}

        def flaky(url, headers, payload):
            calls["n"] += 1
            if calls["n"] == 1:
                raise HttpError(429, "{}", retry_after=7)
            return ok_transport()(url, headers, payload)

        self.client(flaky).complete("hi")
        self.assertEqual(self.sleeps, [7])

    def test_bad_key_not_retried(self):
        calls = {"n": 0}

        def denied(url, headers, payload):
            calls["n"] += 1
            raise HttpError(401, '{"error": {"message": "bad key"}}')

        result = self.client(denied).complete("hi")
        self.assertEqual(calls["n"], 1)
        self.assertIn("HTTP 401: bad key", result.error)

    def test_network_error_retried_until_retries_run_out(self):
        def down(url, headers, payload):
            raise urllib.error.URLError("connection refused")

        result = self.client(down, retries=2).complete("hi")
        self.assertEqual(result.attempts, 3)
        self.assertIn("connection refused", result.error)

    def test_retries_zero_means_one_attempt(self):
        def down(url, headers, payload):
            raise HttpError(503, "{}")

        result = self.client(down, retries=0).complete("hi")
        self.assertEqual(result.attempts, 1)


class TestClientOptions(unittest.TestCase):
    def setUp(self):
        self.endpoint = Endpoint("mock", "https://mock.invalid/v1", "mock-1")
        self.seen = {}

    def capture(self, url, headers, payload):
        self.seen = {"url": url, "headers": headers, "payload": payload}
        return ok_transport()(url, headers, payload)

    def test_defaults_temperature_zero_no_system(self):
        ChatClient(self.endpoint, transport=self.capture).complete("hi")
        payload = self.seen["payload"]
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["messages"],
                         [{"role": "user", "content": "hi"}])
        self.assertNotIn("max_tokens", payload)

    def test_system_temperature_and_max_tokens(self):
        client = ChatClient(self.endpoint, transport=self.capture,
                            temperature=0.7, max_tokens=50,
                            system="Answer briefly.")
        client.complete("hi")
        payload = self.seen["payload"]
        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["max_tokens"], 50)
        self.assertEqual(payload["messages"][0],
                         {"role": "system", "content": "Answer briefly."})

    def test_cost_from_endpoint_prices(self):
        priced = Endpoint("mock", "https://mock.invalid/v1", "mock-1",
                          price_in_per_m=2.0, price_out_per_m=10.0)
        result = ChatClient(priced, transport=ok_transport()).complete("hi")
        # 10 input tokens at $2/M plus 2 output tokens at $10/M
        self.assertAlmostEqual(result.cost_usd, 0.00004)

    def test_endpoint_prices_must_be_finite(self):
        for kwargs in ({"price_in_per_m": float("nan")},
                       {"price_out_per_m": float("inf")},
                       {"price_in_per_m": -1.0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                Endpoint("mock", "https://mock.invalid/v1", "mock-1",
                         **kwargs)

    def test_unpriced_endpoint_costs_zero(self):
        result = ChatClient(self.endpoint,
                            transport=ok_transport()).complete("hi")
        self.assertEqual(result.cost_usd, 0.0)

    def test_content_parts_list_flattened(self):
        def parts(url, headers, payload):
            return {"choices": [{"message": {"content": [
                {"type": "text", "text": "Par"},
                {"type": "text", "text": "is"},
            ]}}], "usage": {}}

        result = ChatClient(self.endpoint, transport=parts).complete("hi")
        self.assertEqual(result.output, "Paris")

    def test_unexpected_shape_recorded(self):
        result = ChatClient(self.endpoint,
                            transport=lambda u, h, p: {"nope": 1}).complete("hi")
        self.assertIn("unexpected response shape", result.error)


if __name__ == "__main__":
    unittest.main()
