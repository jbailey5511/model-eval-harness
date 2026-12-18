# Contributing

The point of this harness is scores you can reproduce. So: new checkable
graders, yes. Anything that adds randomness or a judge model to the core
path, probably not.

Things that would help:

- New deterministic graders in `evalharness/graders.py`, with tests.
  JSON shape checking and set membership are two obvious gaps.
- Prompt sets for specific skills under `examples/`. Math, extraction,
  instruction following, whatever you have.
- Retry with backoff for flaky endpoints in `evalharness/client.py`.

## Ground rules

No dependencies. Standard library only. If a PR adds a package it needs a
really good reason.

Tests with every change, and keep them offline. The suite mocks the
network, so there's no excuse for a test that needs a key:

```bash
python -m unittest discover -s tests -v
```

No real API keys anywhere in code, tests, or examples. Env var names only.

Small PRs, please. One thing at a time, with a description that says what
changed and why.
