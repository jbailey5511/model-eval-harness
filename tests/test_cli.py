import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from evalharness.__main__ import main, parse_endpoint, parse_price

PROMPTS = os.path.join(os.path.dirname(__file__), "..",
                       "examples", "prompts.jsonl")


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestParsing(unittest.TestCase):
    def test_endpoint_without_key_for_local_servers(self):
        ep = parse_endpoint("local=http://localhost:11434/v1:llama3:")
        self.assertEqual(ep.api_key_env, "")
        self.assertEqual(ep.model, "llama3")

    def test_endpoint_rejects_garbage(self):
        import argparse
        for spec in ("nonsense", "x=ftp://host:model:KEY", "=https://h:m:K"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_endpoint(spec)

    def test_parse_price(self):
        self.assertEqual(parse_price("grok=2,10"), ("grok", 2.0, 10.0))
        import argparse
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_price("grok=cheap")
        # float() accepts these spellings and neither is negative, so
        # they used to reach the report as NaN or infinite costs.
        for spec in ("grok=nan,10", "grok=2,inf", "grok=-1,10"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=spec):
                parse_price(spec)


class TestCli(unittest.TestCase):
    def test_mock_run(self):
        code, out, err = run_cli([PROMPTS, "--mock"])
        self.assertEqual(code, 0)
        self.assertIn("# Eval report", out)
        self.assertIn("pass", err)  # progress went to stderr

    def test_mock_quiet_and_fail_under(self):
        code, out, err = run_cli(
            [PROMPTS, "--mock", "--quiet", "--fail-under", "1.01"])
        self.assertEqual(code, 1)
        self.assertEqual(err.count("pass"), 0)

    def test_validate_only(self):
        code, out, _ = run_cli([PROMPTS, "--validate-only"])
        self.assertEqual(code, 0)
        self.assertIn("all valid", out)

    def test_only_filter_and_limit(self):
        code, out, _ = run_cli([PROMPTS, "--mock", "--only", "math",
                                "--quiet"])
        self.assertEqual(code, 0)
        self.assertIn("2/2", out)
        code, _, err = run_cli([PROMPTS, "--mock", "--only", "zzz"])
        self.assertEqual(code, 2)

    def test_bad_prompt_file_is_a_clean_error(self):
        with tempfile.NamedTemporaryFile(
                "w", suffix=".jsonl", delete=False) as fh:
            fh.write('{"prompt": "p"}\n')
            path = fh.name
        try:
            code, _, err = run_cli([path, "--mock"])
            self.assertEqual(code, 2)
            self.assertIn("missing 'expected'", err)
        finally:
            os.unlink(path)

    def test_json_out_has_meta_and_compare_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = os.path.join(tmp, "report.json")
            code, _, _ = run_cli([PROMPTS, "--mock", "--quiet",
                                  "--json-out", report])
            self.assertEqual(code, 0)
            data = json.load(open(report))
            self.assertEqual(data["meta"]["tool"], "model-eval-harness")
            code, out, _ = run_cli(["--compare", report, report])
            self.assertEqual(code, 0)
            self.assertIn("## Regressions (0)", out)

    def test_list_graders(self):
        code, out, _ = run_cli(["--list-graders"])
        self.assertEqual(code, 0)
        self.assertIn("json", out.split())
        self.assertIn("numeric_last", out.split())


if __name__ == "__main__":
    unittest.main()
