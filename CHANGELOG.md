# Changelog

## Unreleased

- Non-finite numbers are refused instead of quietly deciding results:
  a NaN or infinite tolerance in a prompt file, passed to `grade()`,
  or given as a `--price` now fails with a clear error. Endpoint
  prices are validated the same way. A NaN tolerance used to fail
  every numeric case and an infinite one passed them all.
- The numeric graders now read leading-dot decimals, so ".5" grades as
  0.5 instead of 5.
- Comparing reports refuses duplicate result rows for the same case
  instead of silently dropping one verdict, and a real $0.0000 cost
  shows as $0.0000 instead of n/a.

## 0.3.0

- New graders: `json` (expected shape inside the output, extra keys
  allowed), `one_of`, `not_contains`, and `numeric_last` for answers
  that show their work first.
- Prompt files are validated harder at load time: broken regexes,
  invalid JSON expectations, unknown fields, empty prompts, and bad
  tolerances all fail before any endpoint is called. Cases can carry a
  `category`, and JSONL files can have `#` comment lines.
- Rate limits, server errors, and network failures are retried with
  exponential backoff, honoring `Retry-After`. Real provider error
  messages show up in reports instead of a bare status code.
- Runs can go parallel with `--concurrency`, repeat each case with
  `--repeats` to spot flaky passes, and checkpoint to a JSONL file so
  `--resume` picks up an interrupted run instead of starting over.
- Reports show a 95% confidence interval on the pass rate, median and
  p95 latency, a per-category breakdown, flaky cases, and what the run
  cost when you pass `--price`.
- CLI grew up: progress on stderr, `--only`, `--limit`,
  `--validate-only`, `--fail-under` for CI gates, `--system`,
  `--temperature`, `--max-tokens`, `--list-graders`, and clean error
  messages instead of tracebacks.
- Installable now: `pip install .` gives you an `evalharness` command.
  Still zero dependencies.

## 0.2.0

- Compare two saved reports with `--compare`, with a non-zero exit
  code when anything regressed.
- Prompt files validated at load: unknown grader, missing field, and
  duplicate ids fail early.

## 0.1.0

- First version. Same prompts against a few OpenAI-compatible
  endpoints, deterministic graders, Markdown and JSON reports.
