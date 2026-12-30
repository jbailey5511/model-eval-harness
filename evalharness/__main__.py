"""CLI.

Demo without any API key:
    python -m evalharness examples/prompts.jsonl --mock

Real run (keys come from env vars named in --endpoint):
    OPENAI_API_KEY=... XAI_API_KEY=... python -m evalharness examples/prompts.jsonl \\
        --endpoint openai=https://api.openai.com/v1:gpt-4o-mini:OPENAI_API_KEY \\
        --endpoint grok=https://api.x.ai/v1:grok-4:XAI_API_KEY \\
        --out report.md --json-out report.json
"""
import argparse
import math
import re
import sys

from . import __version__
from .client import Endpoint
from .compare import compare_reports, compare_to_markdown, load_report
from .graders import GRADERS
from .report import to_json, to_markdown
from .runner import load_prompts, run_eval, summarize


def parse_endpoint(spec: str) -> Endpoint:
    # name=base_url:model:KEY_ENV  (base_url contains ':', so split carefully)
    # KEY_ENV may be left empty for local servers that need no key:
    #   local=http://localhost:11434/v1:llama3:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"endpoint must be name=base_url:model:KEY_ENV, got {spec!r}")
    name, rest = spec.split("=", 1)
    parts = rest.rsplit(":", 2)
    if len(parts) != 3 or not name or not parts[0] or not parts[1]:
        raise argparse.ArgumentTypeError(
            f"endpoint must be name=base_url:model:KEY_ENV, got {spec!r}")
    base_url, model, key_env = parts
    if not base_url.startswith(("http://", "https://")):
        raise argparse.ArgumentTypeError(
            f"endpoint base_url must start with http:// or https://, "
            f"got {base_url!r}")
    return Endpoint(name=name, base_url=base_url, model=model,
                    api_key_env=key_env)


def parse_price(spec: str) -> tuple[str, float, float]:
    # name=input_per_million,output_per_million  in USD
    try:
        name, prices = spec.split("=", 1)
        price_in, price_out = (float(p) for p in prices.split(",", 1))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"price must be name=input_per_m,output_per_m, got {spec!r}"
        ) from None
    if not (math.isfinite(price_in) and math.isfinite(price_out)):
        raise argparse.ArgumentTypeError("prices must be finite numbers")
    if price_in < 0 or price_out < 0:
        raise argparse.ArgumentTypeError("prices must not be negative")
    return name, price_in, price_out


def mock_transport(url, headers, payload):
    """Deterministic fake model: answers a few sample prompts, else echoes."""
    prompt = payload["messages"][-1]["content"].lower()
    answers = [
        ("show your work", "17 times 20 is 340, plus 68. The answer is 408."),
        ("capital of france", "Paris"),
        ("17 * 24", "408"),
        ("chemical symbol for water", "H2O"),
        ("largest planet", "Jupiter"),
        ("exactly the word", "ready"),
        ("extract the city", '{"city": "Paris", "country": "France"}'),
        ("yes or no", "yes"),
    ]
    text = next((a for k, a in answers if k in prompt), "I don't know.")
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalharness",
        description="Run the same prompts against a few models and score "
                    "the answers with deterministic graders.")
    parser.add_argument("prompts", nargs="?",
                        help="prompts .jsonl or .json file")
    parser.add_argument("--compare", nargs=2, metavar=("OLD.json", "NEW.json"),
                        help="diff two saved JSON reports instead of running")
    parser.add_argument("--endpoint", action="append", type=parse_endpoint,
                        default=[], metavar="SPEC",
                        help="name=base_url:model:KEY_ENV (repeatable)")
    parser.add_argument("--price", action="append", type=parse_price,
                        default=[], metavar="SPEC",
                        help="name=input_per_m,output_per_m in USD, so the "
                             "report can show what the run cost")
    parser.add_argument("--mock", action="store_true",
                        help="run against a built-in fake model (no key needed)")
    parser.add_argument("--out", help="write Markdown report to this path")
    parser.add_argument("--json-out", help="write JSON report to this path")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="cases to run in parallel (default 1)")
    parser.add_argument("--repeats", type=int, default=1,
                        help="run each case this many times (default 1)")
    parser.add_argument("--retries", type=int, default=2,
                        help="retries on rate limits and server errors "
                             "(default 2)")
    parser.add_argument("--timeout", type=float, default=120,
                        help="seconds to wait per request (default 120)")
    parser.add_argument("--temperature", type=float, default=0,
                        help="sampling temperature (default 0)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="cap output tokens per request")
    parser.add_argument("--system", default="",
                        help="system prompt sent with every case")
    parser.add_argument("--only", metavar="REGEX",
                        help="only run cases whose id or category matches")
    parser.add_argument("--limit", type=int, default=None,
                        help="only run the first N cases")
    parser.add_argument("--checkpoint", metavar="PATH",
                        help="append each finished result to this JSONL file")
    parser.add_argument("--resume", action="store_true",
                        help="with --checkpoint, reuse results already in "
                             "the file instead of calling again")
    parser.add_argument("--fail-under", type=float, default=None,
                        metavar="RATE",
                        help="exit non-zero if any endpoint passes less "
                             "than this fraction, e.g. 0.9")
    parser.add_argument("--validate-only", action="store_true",
                        help="check the prompt file loads, then stop")
    parser.add_argument("--list-graders", action="store_true",
                        help="print the available graders, then stop")
    parser.add_argument("--quiet", action="store_true",
                        help="no progress lines on stderr")
    parser.add_argument("--version", action="version",
                        version=f"evalharness {__version__}")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_graders:
        for name in sorted(GRADERS):
            print(name)
        return 0

    if args.compare:
        try:
            diff = compare_reports(load_report(args.compare[0]),
                                   load_report(args.compare[1]))
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        md = compare_to_markdown(diff)
        print(md)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(md)
        # Non-zero exit on regressions: usable as a CI gate.
        return 1 if diff["regressions"] else 0

    if not args.prompts:
        parser.error("give a prompts file, or --compare OLD.json NEW.json")
    try:
        cases = load_prompts(args.prompts)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.only:
        try:
            pattern = re.compile(args.only)
        except re.error as exc:
            print(f"error: bad --only regex: {exc}", file=sys.stderr)
            return 2
        cases = [c for c in cases
                 if pattern.search(c.id) or pattern.search(c.category)]
        if not cases:
            print("error: --only matched no cases", file=sys.stderr)
            return 2
    if args.limit is not None:
        cases = cases[:args.limit]
    if args.validate_only:
        print(f"{args.prompts}: {len(cases)} cases, all valid")
        return 0

    if args.mock:
        endpoints = [Endpoint("mock", "https://mock.invalid/v1", "mock-1")]
        transport = mock_transport
    elif args.endpoint:
        endpoints = args.endpoint
        transport = None
    else:
        parser.error("give at least one --endpoint, or use --mock")
    for name, price_in, price_out in args.price:
        match = [e for e in endpoints if e.name == name]
        if not match:
            print(f"error: --price names unknown endpoint {name!r}",
                  file=sys.stderr)
            return 2
        match[0].price_in_per_m = price_in
        match[0].price_out_per_m = price_out
    for endpoint in endpoints:
        if endpoint.api_key_env and not endpoint.api_key:
            print(f"warning: {endpoint.api_key_env} is not set, "
                  f"{endpoint.name} will run without a key",
                  file=sys.stderr)

    def progress(result, done, total):
        if args.quiet:
            return
        verdict = "error" if result.error else (
            "pass" if result.passed else "fail")
        print(f"[{done}/{total}] {result.endpoint}/{result.prompt_id} "
              f"{verdict}", file=sys.stderr)

    run_kwargs = dict(
        concurrency=args.concurrency,
        repeats=args.repeats,
        progress=progress,
        checkpoint=args.checkpoint,
        resume=args.resume,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        system=args.system,
        timeout=args.timeout,
        retries=args.retries,
    )
    if transport is not None:
        run_kwargs["transport"] = transport
    try:
        results = run_eval(cases, endpoints, **run_kwargs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    md = to_markdown(results)
    print(md)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(md)
    if args.json_out:
        meta = {"prompts": args.prompts, "repeats": args.repeats,
                "temperature": args.temperature}
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(to_json(results, meta=meta))
    if args.fail_under is not None:
        summary = summarize(results)
        below = [name for name, s in summary.items()
                 if s["pass_rate"] < args.fail_under]
        if below:
            print(f"below {args.fail_under:.0%}: {', '.join(below)}",
                  file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
