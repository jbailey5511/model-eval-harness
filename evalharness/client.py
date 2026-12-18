"""Minimal client for any OpenAI-compatible chat endpoint.

Works with OpenAI, xAI Grok (https://api.x.ai/v1), OpenRouter, DeepInfra,
and anything else speaking the /chat/completions dialect. The transport is
injectable so tests (and the --mock demo) never touch the network.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable

# transport(url, headers, payload_dict) -> response_dict
Transport = Callable[[str, dict, dict], dict]


def http_transport(url: str, headers: dict, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


@dataclass
class Endpoint:
    name: str            # label used in reports, e.g. "grok"
    base_url: str        # e.g. "https://api.x.ai/v1"
    model: str           # model id at that provider
    api_key_env: str = ""  # env var holding the key; never hard-code keys

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""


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


class ChatClient:
    def __init__(self, endpoint: Endpoint, transport: Transport = http_transport):
        self.endpoint = endpoint
        self.transport = transport

    def complete(self, prompt: str, prompt_id: str = "") -> Result:
        payload = {
            "model": self.endpoint.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,  # evals should be as reproducible as possible
        }
        headers = {}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        url = self.endpoint.base_url.rstrip("/") + "/chat/completions"
        start = time.monotonic()
        try:
            data = self.transport(url, headers, payload)
        except Exception as exc:  # record, don't crash the whole run
            return Result(self.endpoint.name, self.endpoint.model, prompt_id,
                          "", latency_s=time.monotonic() - start, error=str(exc))
        latency = time.monotonic() - start
        try:
            output = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            return Result(self.endpoint.name, self.endpoint.model, prompt_id,
                          "", latency_s=latency,
                          error=f"unexpected response shape: {str(data)[:200]}")
        usage = data.get("usage") or {}
        return Result(
            self.endpoint.name, self.endpoint.model, prompt_id, output,
            latency_s=latency,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
