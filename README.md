# model-eval-harness

[![CI](https://github.com/jbailey5511/model-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/jbailey5511/model-eval-harness/actions/workflows/ci.yml)

Runs the same set of prompts against a few models and scores the answers.
Works with anything OpenAI-compatible: OpenAI, xAI Grok, OpenRouter,
DeepInfra, a local server, whatever. You get a Markdown and JSON report
with pass rate, a confidence interval, latency spread, token counts, and
what the run cost.

No dependencies. Python 3.10+, standard library only.

## Why not just use an LLM judge?

Judges are fine for open-ended stuff. But they add a second model's noise
to every score, so the same eval run twice gives you two different
numbers. And you pay for the judge on top of the model you're testing.

Plenty of questions have a checkable answer though. Facts, math, format,
extraction. For those, a deterministic grader gives the same verdict every
time, costs nothing, and lets you compare models months apart. That's
what this does.

## Quickstart

There's a mock model built in, so you can try it with no API key:

```bash
git clone https://github.com/jbailey5511/model-eval-harness
cd model-eval-harness
python -m evalharness examples/prompts.jsonl --mock
```

Or install it and get an `evalharness` command:

```bash
pip install .
evalharness examples/prompts.jsonl --mock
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
  --price openai=0.15,0.60 \
  --concurrency 8 \
  --out report.md --json-out report.json
```

Endpoint format is `name=base_url:model:KEY_ENV_VAR`. Leave the key env
empty for a local server that needs no key:
`local=http://localhost:11434/v1:llama3:`.

`--price name=input,output` takes USD per million tokens and puts a cost
column in the report.

## Prompt format

JSONL, one case per line. A JSON list works too, and `#` lines are
comments.

```json
{"id": "math-1", "category": "math", "prompt": "What is 17 * 24? Just the number.", "expected": "408", "grader": "numeric"}
{"id": "geo-1", "category": "geography", "prompt": "Capital of France?", "expected": "Paris", "grader": "contains"}
{"id": "ext-1", "prompt": "Extract the city as JSON: 'She moved to Paris.'", "expected": {"city": "Paris"}, "grader": "json"}
```

Prompt files are checked when they load. An unknown grader, a missing
field, a duplicated id, a broken regex, or an expected value that does
not fit its grader fails right away with the case to fix, instead of
halfway through a run. `--validate-only` runs just that check.

Cases can carry a `category`. Reports break the pass rate down by
category, which is where the interesting differences usually hide.

## Graders

| Grader | Passes when |
|---|---|
| `exact` | normalized output equals expected |
| `contains` | expected appears in the output |
| `not_contains` | expected appears nowhere in the output |
| `one_of` | output equals one of the `\|` separated alternatives |
| `regex` | the expected pattern matches the output |
| `numeric` | first number in the output is within `tolerance` (default 1%) |
| `numeric_last` | last number is within tolerance, for show-your-work answers |
| `json` | output contains JSON including the expected shape, extra keys allowed |

## Running bigger evals

A few flags earn their keep once the prompt set grows:

- `--concurrency 8` runs cases in parallel. Results still come back in
  order.
- `--repeats 3` runs each case three times. The report calls out flaky
  cases that pass sometimes and fail others.
- `--checkpoint run.jsonl` saves each result as it lands. Add
  `--resume` and an interrupted run reuses what it already has instead
  of paying for those calls again.
- `--only math` runs just the cases whose id or category matches.
- `--fail-under 0.9` exits non-zero if any endpoint passes under 90%,
  for CI.
- `--system`, `--temperature`, `--max-tokens`, `--timeout`, and
  `--retries` do what they say.

Rate limits, server errors, and network failures are retried with
backoff automatically. A bad key or unknown model fails immediately,
with the provider's actual error message in the report.

Requests go out at `temperature: 0` unless you say otherwise. If an
endpoint errors on a case, that case gets recorded as an error and the
run keeps going instead of crashing halfway through.

The pass rate comes with a 95% confidence interval. 9/10 and 90/100 are
both 90%, but only one of them means much, and the interval says so.

## Using it as a library

```python
from evalharness import Endpoint, load_prompts, run_eval
from evalharness.report import to_markdown

cases = load_prompts("examples/prompts.jsonl")
endpoints = [Endpoint("grok", "https://api.x.ai/v1", "grok-4", "XAI_API_KEY",
                      price_in_per_m=2.0, price_out_per_m=10.0)]
results = run_eval(cases, endpoints, concurrency=8, repeats=3)
print(to_markdown(results))
```

## Comparing two runs

If you save the JSON reports, you can diff two of them later:

```bash
python -m evalharness --compare report-old.json report-new.json
```

You get the pass rate, latency, and cost change per endpoint, plus a
list of every prompt that flipped. It exits non-zero if anything
regressed, so you can put it in CI when you swap models or edit prompts.

In code: `compare_reports(load_report(a), load_report(b))`.

## Tests

```bash
python -m unittest discover -s tests -v   # fully mocked, no network
```

## License

MIT
