# model-eval-harness

[![CI](https://github.com/jbailey5511/model-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/jbailey5511/model-eval-harness/actions/workflows/ci.yml)

Runs the same set of prompts against a few models and scores the answers.
Works with anything OpenAI-compatible: OpenAI, xAI Grok, OpenRouter,
DeepInfra, a local server, whatever. You get a Markdown and JSON report
with pass rate, latency, and token counts per model.

No dependencies. Python 3.10+, standard library only.

## Why not just use an LLM judge?

Judges are fine for open-ended stuff. But they add a second model's noise
to every score, so the same eval run twice gives you two different
numbers. And you pay for the judge on top of the model you're testing.

Plenty of questions have a checkable answer though. Facts, math, format,
extraction. For those, a deterministic grader gives the same verdict every
time, costs nothing, and lets you compare models months apart. That's
what this does. Graders: `exact`, `contains`, `regex`, and `numeric`
with a tolerance.

## Quickstart

There's a mock model built in, so you can try it with no API key:

```bash
git clone https://github.com/jbailey5511/model-eval-harness
cd model-eval-harness
python -m evalharness examples/prompts.jsonl --mock
```

Real run. Keys come from env vars you name in the endpoint spec, they're
never hard-coded (see `.env.example`):

```bash
export OPENAI_API_KEY=...
export XAI_API_KEY=...

python -m evalharness examples/prompts.jsonl \
  --endpoint openai=https://api.openai.com/v1:gpt-4o-mini:OPENAI_API_KEY \
  --endpoint grok=https://api.x.ai/v1:grok-4:XAI_API_KEY \
  --endpoint openrouter=https://openrouter.ai/api/v1:openai/gpt-4o-mini:OPENROUTER_API_KEY \
  --out report.md --json-out report.json
```

Endpoint format is `name=base_url:model:KEY_ENV_VAR`.

## Prompt format

JSONL, one case per line. A JSON list works too.

```json
{"id": "math-1", "prompt": "What is 17 * 24? Just the number.", "expected": "408", "grader": "numeric"}
{"id": "geo-1", "prompt": "Capital of France?", "expected": "Paris", "grader": "contains"}
```

Prompt files are checked when they load. An unknown grader, a
missing field, or a duplicated id fails right away with the line
to fix, instead of halfway through a run.

The `numeric` grader takes the first number in the output and checks it
against `expected` with a relative `tolerance` (default 1%).

## Using it as a library

```python
from evalharness import Endpoint, load_prompts, run_eval
from evalharness.report import to_markdown

cases = load_prompts("examples/prompts.jsonl")
endpoints = [Endpoint("grok", "https://api.x.ai/v1", "grok-4", "XAI_API_KEY")]
results = run_eval(cases, endpoints)
print(to_markdown(results))
```

Requests go out at `temperature: 0`. If an endpoint errors on a case, that
case gets recorded as an error and the run keeps going instead of
crashing halfway through.

## Comparing two runs

If you save the JSON reports, you can diff two of them later:

```bash
python -m evalharness --compare report-old.json report-new.json
```

You get the pass rate change per endpoint and a list of every prompt that
flipped, pass to fail or fail to pass. It exits non-zero if anything
regressed, so you can put it in CI when you swap models or edit prompts.

In code: `compare_reports(load_report(a), load_report(b))`.

## Tests

```bash
python -m unittest discover -s tests -v   # fully mocked, no network
```

## License

MIT
