"""Minimal client for any OpenAI-compatible chat endpoint.

Works with OpenAI, xAI Grok (https://api.x.ai/v1), OpenRouter, DeepInfra,
and anything else speaking the /chat/completions dialect. The transport is
injectable so tests (and the --mock demo) never touch the network.

Flaky endpoints get retried with backoff: rate limits (429), server
errors (5xx), and network failures. A 4xx like a bad key or an unknown
model fails straight away, because retrying it would just waste time.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

# transport(url, headers, payload_dict) -> response_dict
Transport = Callable[[str, dict, dict], dict]

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class HttpError(Exception):
    """An HTTP error response from an endpoint, body included."""

    def __init__(self, status: int, body: str = "", retry_after: float | None = None):
        self.status = status
        self.body = body
        self.retry_after = retry_after
        message = _error_message(body) or body.strip()[:200]
        super().__init__(f"HTTP {status}" + (f": {message}" if message else ""))

    @property
    def retryable(self) -> bool:
        return self.status in RETRYABLE_STATUS


def _error_message(body: str) -> str:
    """Pull the human-readable part out of a provider error body."""
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return ""
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or "")
    if isinstance(error, str):
        return error
    return str(data.get("message") or "") if isinstance(data, dict) else ""


def http_transport(url: str, headers: dict, payload: dict,
                   timeout: float = 120) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        retry_after = None
        header = exc.headers.get("Retry-After") if exc.headers else None
        if header:
            try:
                retry_after = float(header)
            except ValueError:
                retry_after = None
        raise HttpError(exc.code, body, retry_after) from exc


@dataclass
class Endpoint:
    name: str            # label used in reports, e.g. "grok"
    base_url: str        # e.g. "https://api.x.ai/v1"
    model: str           # model id at that provider
    api_key_env: str = ""  # env var holding the key; never hard-code keys
    # Optional prices in USD per million tokens. Leave at 0 and reports
    # just show tokens. Set them and reports include what the run cost.
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0

    def __post_init__(self) -> None:
        for label, price in (("price_in_per_m", self.price_in_per_m),
                             ("price_out_per_m", self.price_out_per_m)):
            if (isinstance(price, bool)
                    or not isinstance(price, (int, float))
                    or not math.isfinite(price) or price < 0):
                raise ValueError(
                    f"{label} must be a finite number, 0 or more")

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""

    @property
    def priced(self) -> bool:
        return self.price_in_per_m > 0 or self.price_out_per_m > 0

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in_per_m
                + completion_tokens * self.price_out_per_m) / 1_000_000


@dataclass
class Result:
    endpoint: str
    model: str
    prompt_id: str
    output: str
    passed: bool | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""
    attempts: int = 1        # how many tries this case took
    cost_usd: float = 0.0    # 0 unless the endpoint has prices set
    category: str = ""       # copied from the prompt case, if it had one
    expected: str = ""       # what the grader wanted, for failure reports
    grader: str = ""
    repeat: int = 0          # which repetition this was, when repeats > 1


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, HttpError):
        return exc.retryable
    return isinstance(exc, (urllib.error.URLError, TimeoutError,
                            ConnectionError, OSError))


class ChatClient:
    def __init__(
        self,
        endpoint: Endpoint,
        transport: Transport = http_transport,
        temperature: float = 0,
        max_tokens: int | None = None,
        system: str = "",
        timeout: float = 120,
        retries: int = 2,
        backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.endpoint = endpoint
        self.transport = transport
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system = system
        self.timeout = timeout
        self.retries = max(0, retries)
        self.backoff_s = backoff_s
        self.sleep = sleep

    def _payload(self, prompt: str) -> dict:
        messages = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.endpoint.model,
            "messages": messages,
            # Evals should be as reproducible as possible by default.
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        return payload

    def _call(self, url: str, headers: dict, payload: dict) -> dict:
        # The real transport takes a timeout. Injected test transports
        # usually take just (url, headers, payload), so only pass the
        # timeout to the built-in one.
        if self.transport is http_transport:
            return http_transport(url, headers, payload, timeout=self.timeout)
        return self.transport(url, headers, payload)

    def complete(self, prompt: str, prompt_id: str = "") -> Result:
        payload = self._payload(prompt)
        headers = {}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        url = self.endpoint.base_url.rstrip("/") + "/chat/completions"
        start = time.monotonic()
        attempts = 0
        while True:
            attempts += 1
            try:
                data = self._call(url, headers, payload)
                break
            except Exception as exc:  # record, don't crash the whole run
                if attempts > self.retries or not _is_retryable(exc):
                    return Result(
                        self.endpoint.name, self.endpoint.model, prompt_id,
                        "", latency_s=round(time.monotonic() - start, 3),
                        error=str(exc), attempts=attempts)
                delay = self.backoff_s * (2 ** (attempts - 1))
                if isinstance(exc, HttpError) and exc.retry_after:
                    delay = max(delay, exc.retry_after)
                self.sleep(min(delay, 60))
        latency = round(time.monotonic() - start, 3)
        try:
            output = data["choices"][0]["message"]["content"] or ""
            if not isinstance(output, str):
                # Some providers return content as a list of parts.
                output = "".join(
                    part.get("text", "") for part in output
                    if isinstance(part, dict))
        except (KeyError, IndexError, TypeError, AttributeError):
            return Result(self.endpoint.name, self.endpoint.model, prompt_id,
                          "", latency_s=latency, attempts=attempts,
                          error=f"unexpected response shape: {str(data)[:200]}")
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        return Result(
            self.endpoint.name, self.endpoint.model, prompt_id, output,
            latency_s=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            attempts=attempts,
            cost_usd=round(
                self.endpoint.cost_usd(prompt_tokens, completion_tokens), 6),
        )
