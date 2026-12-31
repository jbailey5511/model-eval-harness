import json
import os
import tempfile
import unittest

from evalharness import grade, load_prompts
from evalharness.graders import validate_expected


def load_text(content, suffix=".jsonl"):
    with tempfile.NamedTemporaryFile(
            "w", suffix=suffix, delete=False) as fh:
        fh.write(content)
        path = fh.name
    try:
        return load_prompts(path)
    finally:
        os.unlink(path)


class TestNewGraders(unittest.TestCase):
    def test_not_contains(self):
        self.assertTrue(grade("not_contains", "The answer is Paris.", "London"))
        self.assertFalse(grade("not_contains", "London, obviously.", "london"))

    def test_one_of(self):
        self.assertTrue(grade("one_of", "  Yeah\n", "yes|yeah|yep"))
        self.assertFalse(grade("one_of", "yeah, sure", "yes|yeah|yep"))
        self.assertFalse(grade("one_of", "no", "yes|yeah|yep"))

    def test_numeric_last_checks_final_number(self):
        output = "First 17 times 20 is 340, plus 68 gives 408."
        self.assertTrue(grade("numeric_last", output, "408"))
        self.assertFalse(grade("numeric", output, "408"))

    def test_numeric_leading_dot_decimal(self):
        self.assertTrue(grade("numeric", "the answer is .5", "0.5"))
        self.assertFalse(grade("numeric", "the answer is .5", "5"))

    def test_numeric_unicode_minus_and_commas(self):
        self.assertTrue(grade("numeric", "the result is \u22125", "-5"))
        self.assertTrue(grade("numeric", "about 1,250 total", "1250"))

    def test_json_subset_plain_and_fenced(self):
        expected = '{"city": "Paris", "country": "France"}'
        self.assertTrue(grade(
            "json", '{"city": "paris", "country": "France", "pop": 2}', expected))
        self.assertTrue(grade(
            "json", 'Here you go:\n```json\n{"city": "Paris", '
                    '"country": "France"}\n```', expected))
        self.assertTrue(grade(
            "json", 'Answer: {"city": "Paris", "country": "France"} done',
            expected))

    def test_json_subset_rejects_wrong_or_missing(self):
        expected = '{"city": "Paris"}'
        self.assertFalse(grade("json", '{"city": "London"}', expected))
        self.assertFalse(grade("json", '{"town": "Paris"}', expected))
        self.assertFalse(grade("json", "Paris", expected))
        self.assertFalse(grade("json", "not json at all", expected))

    def test_json_subset_skips_stray_braces_and_earlier_objects(self):
        expected = '{"city": "Paris"}'
        # Braces in prose before the answer are not JSON.
        self.assertTrue(grade(
            "json", 'Sure! {draft} final: {"city": "Paris"}', expected))
        # A corrected second object counts, not just the first one.
        self.assertTrue(grade(
            "json", '{"city": "London"} corrected: {"city": "Paris"}',
            expected))
        # A nested object is part of its parent answer, not its own.
        self.assertFalse(grade(
            "json", '{"result": {"city": "Paris"}}', expected))

    def test_json_nested_and_numbers(self):
        expected = '{"items": [1, 2], "meta": {"ok": true}}'
        self.assertTrue(grade(
            "json", '{"items": [1.0, 2], "meta": {"ok": true, "x": 1}}',
            expected))
        self.assertFalse(grade(
            "json", '{"items": [1, 2, 3], "meta": {"ok": true}}', expected))
        # true is not 1 for grading purposes
        self.assertFalse(grade("json", '{"ok": 1}', '{"ok": true}'))

    def test_exact_smart_quotes(self):
        self.assertTrue(grade("exact", "\u201cready\u201d", '"ready"'))


class TestValidateExpected(unittest.TestCase):
    def test_problems_reported(self):
        self.assertIn("invalid regex", validate_expected("regex", "(["))
        self.assertIn("not valid JSON", validate_expected("json", "{nope"))
        self.assertIn("no number", validate_expected("numeric", "abc"))
        self.assertIn("empty", validate_expected("contains", "  "))

    def test_good_values_pass(self):
        self.assertIsNone(validate_expected("regex", r"\d+"))
        self.assertIsNone(validate_expected("json", '{"a": 1}'))
        self.assertIsNone(validate_expected("one_of", "yes|no"))


class TestLoadValidation(unittest.TestCase):
    def test_broken_regex_fails_at_load(self):
        with self.assertRaises(ValueError) as ctx:
            load_text('{"prompt": "p", "expected": "([", "grader": "regex"}\n')
        self.assertIn("invalid regex", str(ctx.exception))

    def test_unknown_field_fails_at_load(self):
        with self.assertRaises(ValueError) as ctx:
            load_text('{"prompt": "p", "expected": "e", "graderr": "exact"}\n')
        self.assertIn("unknown field", str(ctx.exception))

    def test_empty_prompt_and_bad_tolerance(self):
        with self.assertRaises(ValueError):
            load_text('{"prompt": " ", "expected": "e"}\n')
        with self.assertRaises(ValueError):
            load_text('{"prompt": "p", "expected": "1", '
                      '"grader": "numeric", "tolerance": -1}\n')

    def test_non_finite_tolerance_fails_at_load(self):
        # NaN fails every numeric case and Infinity passes them all,
        # so both have to stop at load time, in either spelling.
        for raw in ("NaN", "Infinity", '"nan"', '"inf"', "true"):
            with self.assertRaises(ValueError, msg=raw):
                load_text('{"prompt": "p", "expected": "1", '
                          '"grader": "numeric", "tolerance": '
                          + raw + '}\n')

    def test_grade_rejects_non_finite_tolerance(self):
        for bad in (float("nan"), float("inf"), -0.5):
            with self.assertRaises(ValueError):
                grade("numeric", "408", "408", tolerance=bad)

    def test_json_expected_as_real_json_and_category(self):
        cases = load_text(
            '{"id": "x", "prompt": "p", "category": "extract", '
            '"grader": "json", "expected": {"city": "Paris"}}\n')
        self.assertEqual(cases[0].category, "extract")
        self.assertEqual(json.loads(cases[0].expected), {"city": "Paris"})

    def test_comments_and_blank_lines_skipped(self):
        cases = load_text(
            '# a comment\n\n{"prompt": "p", "expected": "e"}\n')
        self.assertEqual(len(cases), 1)

    def test_empty_file_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            load_text("\n")
        self.assertIn("no cases", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
