# Contributing

Thanks for looking. The harness exists to make model scores reproducible —
contributions that add noise (unseeded randomness, judge models in the core
path) will get pushback; contributions that add checkable graders won't.

## Good first contributions

- New deterministic graders in `evalharness/graders.py` (e.g. JSON-schema
  shape, set membership) with tests.
- Prompt sets for specific skills (math, extraction, instruction-following)
  under `examples/`.
- Retry/backoff options for flaky endpoints in `evalharness/client.py`.

## Ground rules

- **Zero dependencies.** Standard library only — a PR that adds a package
  needs a very good reason.
- **Tests with every change.** The suite is fully offline/mocked; keep it
  that way. Run it before pushing:

  ```bash
  python -m unittest discover -s tests -v
  ```

- **No real API keys** in code, tests, or examples — env var names only.
- Small, focused PRs with a clear description beat big rewrites.
