"""CLI.

Demo without any API key:
    python -m evalharness examples/prompts.jsonl --mock

Real run (keys come from env vars named in --endpoint):
    OPENAI_API_KEY=... XAI_API_KEY=... python -m evalharness examples/prompts.jsonl \
        --endpoint openai=https://api.openai.com/v1:gpt-4o-mini:OPENAI_API_KEY \
        --endpoint grok=https://api.x.ai/v1:grok-4:XAI_API_KEY \
        --out report.md --json-out report.json
"""
import argparse
import sys

from .client import Endpoint
from .compare import compare_reports, compare_to_markdown, load_report
from .report import to_json, to_markdown
from .runner import load_prompts, run_eval


def parse_endpoint(spec: str) -> Endpoint:
    # name=base_url:model:KEY_ENV  (base_url contains ':', so split carefully)
    name, rest = spec.split("=", 1)
    parts = rest.rsplit(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"endpoint must be name=base_url:model:KEY_ENV, got {spec!r}"
        )
    base_url, model, key_env = parts
    return Endpoint(name=name, base_url=base_url, model=model, api_key_env=key_env)


def mock_transport(url, headers, payload):
    """Deterministic fake model: answers a few sample prompts, else echoes."""
    prompt = payload["messages"][-1]["content"].lower()
    answers = [
        ("capital of france", "Paris"),
        ("17 * 24", "408"),
        ("chemical symbol for water", "H2O"),
        ("largest planet", "Jupiter"),
    ]
    text = next((a for k, a in answers if k in prompt), "I don't know.")
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="evalharness")
    parser.add_argument("prompts", nargs="?",
                        help="prompts .jsonl or .json file")
    parser.add_argument("--compare", nargs=2, metavar=("OLD.json", "NEW.json"),
                        help="diff two saved JSON reports instead of running")
    parser.add_argument("--endpoint", action="append", type=parse_endpoint,
                        default=[], help="name=base_url:model:KEY_ENV (repeatable)")
    parser.add_argument("--mock", action="store_true",
                        help="run against a built-in fake model (no key needed)")
    parser.add_argument("--out", help="write Markdown report to this path")
    parser.add_argument("--json-out", help="write JSON report to this path")
    args = parser.parse_args(argv)

    if args.compare:
        diff = compare_reports(load_report(args.compare[0]),
                               load_report(args.compare[1]))
        md = compare_to_markdown(diff)
        print(md)
        if args.out:
            open(args.out, "w").write(md)
        # Non-zero exit on regressions: usable as a CI gate.
        return 1 if diff["regressions"] else 0
    if not args.prompts:
        parser.error("give a prompts file, or --compare OLD.json NEW.json")

    cases = load_prompts(args.prompts)
    if args.mock:
        endpoints = [Endpoint("mock", "https://mock.invalid/v1", "mock-1")]
        results = run_eval(cases, endpoints, transport=mock_transport)
    elif args.endpoint:
        results = run_eval(cases, args.endpoint)
    else:
        parser.error("give at least one --endpoint, or use --mock")

    md = to_markdown(results)
    print(md)
    if args.out:
        open(args.out, "w").write(md)
    if args.json_out:
        open(args.json_out, "w").write(to_json(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
