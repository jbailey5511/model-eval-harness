# model-eval-harness

[![CI](https://github.com/jbailey5511/model-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/jbailey5511/model-eval-harness/actions/workflows/ci.yml)
Run the same prompt set across any OpenAI-compatible endpoints — OpenAI,
xAI Grok, OpenRouter, DeepInfra, a local server — grade the answers
deterministically, and get a JSON + Markdown score report with pass rate,
latency, and token usage per model.

Zero dependencies. Python 3.10+ standard library only.

## Why deterministic grading?

LLM-as-judge is flexible, but it adds a second model's noise, cost, and bias
to every score — run the same eval twice, get two numbers. For questions with
a checkable answer (facts, math, formats, extraction), deterministic graders
(`exact`, `contains`, `regex`, `numeric` with tolerance) give you scores that
are reproducible, free, and comparable across models and across time. Use
judges for open-ended quality; use this for everything you can check.

## Quickstart

Try it with no API key (built-in mock model):

```bash
git clone https://github.com/jbailey5511/model-eval-harness
cd model-eval-harness
python -m evalharness examples/prompts.jsonl --mock
```

Real run — keys are read from the env vars you name, never hard-coded
(see `.env.example`):

```bash
export OPENAI_API_KEY=...   # your keys
export XAI_API_KEY=...

python -m evalharness examples/prompts.jsonl \
  --endpoint openai=https://api.openai.com/v1:gpt-4o-mini:OPENAI_API_KEY \
  --endpoint grok=https://api.x.ai/v1:grok-4:XAI_API_KEY \
  --endpoint openrouter=https://openrouter.ai/api/v1:openai/gpt-4o-mini:OPENROUTER_API_KEY \
  --out report.md --json-out report.json
```

Endpoint format: `name=base_url:model:KEY_ENV_VAR`.

## Prompt format

JSONL, one case per line (a JSON list works too):

```json
{"id": "math-1", "prompt": "What is 17 * 24? Just the number.", "expected": "408", "grader": "numeric"}
{"id": "geo-1", "prompt": "Capital of France?", "expected": "Paris", "grader": "contains"}
```

Graders: `exact` (normalized), `contains`, `regex`, `numeric`
(first number in the output, relative `tolerance`, default 1%).

## Library use

```python
from evalharness import Endpoint, load_prompts, run_eval, summarize
from evalharness.report import to_markdown

cases = load_prompts("examples/prompts.jsonl")
endpoints = [Endpoint("grok", "https://api.x.ai/v1", "grok-4", "XAI_API_KEY")]
results = run_eval(cases, endpoints)
print(to_markdown(results))
```

Notes: requests use `temperature: 0` for reproducibility; a failing endpoint
records an error per case instead of crashing the run; latency and token
usage are tracked per result.

## Compare two runs (regression diff)

Save JSON reports over time, then diff them — per-endpoint pass-rate delta
plus every prompt that flipped pass->fail or fail->pass:

```bash
python -m evalharness --compare report-old.json report-new.json
```

Exits non-zero if anything regressed, so it works as a CI gate when you
swap models or prompts. In code: `compare_reports(load_report(a),
load_report(b))`.

## Tests

```bash
python -m unittest discover -s tests -v   # fully mocked, no network
```

## License

MIT
