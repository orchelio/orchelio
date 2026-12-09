"""Regression tests for orchelio_daemon.extract (through the tests/answer_extraction.py shim). They pin
the current extraction rules as the specification, so that a change to a regex cannot alter unnoticed
what counts as an answer — and with it what "the two models agree" means.
"""

import unittest

from answer_extraction import (
    MCZeroShot,
    parse_choices_cell,
    extract_gen_number,
    extract_cls_yes_no,
    extract_code_block,
)


def make_builder(n_choices=4):
    b = MCZeroShot("You are given a multiple-choice question.")
    b.make_prompt("What is X?", [f"choice{i}" for i in range(n_choices)])
    return b


class TestMCExtract(unittest.TestCase):
    def test_single_letter(self):
        self.assertEqual(make_builder().extract("B"), "B")

    def test_lowercase_letter(self):
        self.assertEqual(make_builder().extract("b"), "B")

    def test_letter_with_punctuation(self):
        self.assertEqual(make_builder().extract("C."), "C")

    def test_bold_letter(self):
        self.assertEqual(make_builder().extract("**D**"), "D")

    def test_answer_prefix(self):
        self.assertEqual(make_builder().extract("Answer: C"), "C")

    def test_answer_is_phrase(self):
        self.assertEqual(make_builder().extract("The answer is B"), "B")

    def test_parenthesized(self):
        self.assertEqual(make_builder().extract("(D)"), "D")

    def test_numeric_only_output_maps_to_letter(self):
        # the whole output is a number → read as the option number (counted from 1)
        self.assertEqual(make_builder().extract("2"), "B")

    def test_numeric_only_two_choices(self):
        self.assertEqual(make_builder(n_choices=2).extract("2"), "B")

    def test_numeric_out_of_range_rejected(self):
        self.assertEqual(make_builder().extract("42"), "")

    def test_numeric_inside_sentence_not_mapped(self):
        # a digit inside reasoning prose is not read as an option number
        self.assertEqual(make_builder().extract("I choose 2"), "")

    def test_letter_out_of_range_rejected(self):
        self.assertEqual(make_builder().extract("E"), "")

    def test_empty_output(self):
        self.assertEqual(make_builder().extract(""), "")

    def test_no_letters_configured(self):
        b = MCZeroShot("sys")  # make_prompt was not called
        self.assertEqual(b.extract("A"), "")

    def test_code_fence_stripped_before_extraction(self):
        self.assertEqual(make_builder().extract("```python\nprint(1)\n```\nA"), "A")


class TestParseChoicesCell(unittest.TestCase):
    def test_python_list_string(self):
        self.assertEqual(parse_choices_cell("['apple', 'banana']"), ["apple", "banana"])

    def test_numpy_style_no_commas(self):
        self.assertEqual(parse_choices_cell("['A' 'B']"), ["A", "B"])

    def test_curly_quotes(self):
        self.assertEqual(parse_choices_cell("‘a’ ‘b’"), ["a", "b"])

    def test_list_passthrough(self):
        self.assertEqual(parse_choices_cell([1, 2]), ["1", "2"])

    def test_empty_string(self):
        self.assertEqual(parse_choices_cell(""), [])

    def test_nan_string(self):
        self.assertEqual(parse_choices_cell("nan"), [])

    def test_unparsable_falls_back_to_single_element(self):
        self.assertEqual(parse_choices_cell("plain text"), ["plain text"])


class TestExtractGenNumber(unittest.TestCase):
    def test_hash_format(self):
        self.assertEqual(extract_gen_number("Some reasoning.\n#### 72"), "72")

    def test_hash_format_with_commas(self):
        self.assertEqual(extract_gen_number("#### 1,200"), "1200")

    def test_hash_format_negative_decimal(self):
        self.assertEqual(extract_gen_number("#### -3.5"), "-3.5")

    def test_answer_marker(self):
        self.assertEqual(extract_gen_number("The answer is 42."), "42")

    def test_result_marker_with_currency_and_commas(self):
        self.assertEqual(extract_gen_number("Result: $1,234"), "1234")

    def test_last_line_fallback(self):
        self.assertEqual(
            extract_gen_number("step one 3+4\nthe total is 7 apples"), "7"
        )

    def test_last_line_without_digits_returns_none(self):
        # the last resort reads the final line only: numbers in earlier lines (years, intermediate
        # sums) are not picked up
        self.assertIsNone(
            extract_gen_number("I think 5 is relevant\nno digits in final line")
        )

    def test_empty_returns_none(self):
        self.assertIsNone(extract_gen_number(""))

    # \boxed{} answers (real output of a maths-tuned model, and of qwen3 with thinking off)
    def test_boxed_on_own_line(self):
        raw = "The final answer is:\n\\[\n\\boxed{54}\n\\]"
        self.assertEqual(extract_gen_number(raw), "54")

    def test_boxed_with_commas(self):
        raw = "### Final Answer:\n$$\n\\boxed{1,244}\n$$"
        self.assertEqual(extract_gen_number(raw), "1244")

    def test_boxed_with_text_inside(self):
        raw = "Thus the savings are\n\\[\n\\boxed{7 \\text{ dollars}}\n\\]"
        self.assertEqual(extract_gen_number(raw), "7")

    def test_boxed_takes_last_occurrence(self):
        raw = "First try \\(\\boxed{3}\\) was wrong.\nCorrect:\n\\[\n\\boxed{9}\n\\]"
        self.assertEqual(extract_gen_number(raw), "9")

    def test_hash_format_beats_boxed(self):
        # the #### form wins over boxed (the first stage decides before the later ones run)
        raw = "reasoning \\boxed{99}\n#### 36"
        self.assertEqual(extract_gen_number(raw), "36")

    # The "#### NUMBER" placeholder copied from the prompt. A weak model sometimes ends by copying
    # the format instruction literally (a 1B model did so on about a quarter of a maths set). When
    # nothing numeric follows ####, the later extraction stages are applied to the text before it.
    def test_placeholder_number_falls_back_to_last_line_before_hash(self):
        raw = "Cost of shoes = $24\nTotal cost = $16 + $24 = $40\n\n#### NUMBER"
        self.assertEqual(extract_gen_number(raw), "40")

    def test_placeholder_number_falls_back_to_answer_marker(self):
        raw = "Some steps.\nThe answer is 42.\nExtra prose without digits.\n#### NUMBER"
        self.assertEqual(extract_gen_number(raw), "42")

    def test_placeholder_number_falls_back_to_boxed(self):
        raw = "Thus:\n\\[\n\\boxed{54}\n\\]\nDone.\n#### NUMBER"
        self.assertEqual(extract_gen_number(raw), "54")

    def test_placeholder_with_no_number_anywhere_returns_none(self):
        # no number anywhere in the body either → still no answer (nothing to rescue)
        self.assertIsNone(extract_gen_number("I cannot solve this.\n#### NUMBER"))

    def test_placeholder_does_not_scan_mid_text(self):
        # after the cut the final-line-only rule still holds: numbers in earlier lines are not picked up
        raw = "I think 5 is relevant\nno digits in this final line\n#### NUMBER"
        self.assertIsNone(extract_gen_number(raw))

    def test_hash_with_number_unaffected_by_placeholder_rule(self):
        # a #### with a number at the end comes first, placeholder or not
        raw = "#### NUMBER\nrecomputed\n#### 12"
        self.assertEqual(extract_gen_number(raw), "12")


class TestExtractClsYesNo(unittest.TestCase):
    def test_yes(self):
        self.assertEqual(extract_cls_yes_no("Yes"), "1")

    def test_yes_with_punctuation(self):
        self.assertEqual(extract_cls_yes_no("Yes."), "1")

    def test_no_uppercase(self):
        self.assertEqual(extract_cls_yes_no("NO"), "0")

    def test_yes_in_sentence(self):
        self.assertEqual(extract_cls_yes_no("The answer is yes"), "1")

    def test_yes_with_comma_then_prose(self):
        # "Yes," followed by prose must read as yes (a real output pattern of a small model)
        self.assertEqual(
            extract_cls_yes_no("Yes, both sentences convey similar information."), "1"
        )

    def test_first_verdict_wins_over_later_mention(self):
        # first match wins: the opening verdict is the answer; a "no" later in the explanation does
        # not overturn it
        self.assertEqual(
            extract_cls_yes_no("Yes, they match. There is no major difference."), "1"
        )

    def test_no_first(self):
        self.assertEqual(
            extract_cls_yes_no("No. The sentences differ, yes they share words."), "0"
        )

    def test_markdown_bold_verdict(self):
        self.assertEqual(extract_cls_yes_no("**Yes** — they are paraphrases."), "1")

    def test_unclear_returns_none(self):
        # there is no "when unclear, yes" fallback
        self.assertIsNone(extract_cls_yes_no("unclear"))

    def test_substring_not_matched(self):
        # a token match, not a substring match ("Yesterday" is not a yes)
        self.assertIsNone(extract_cls_yes_no("Yesterday"))

    def test_essay_without_verdict_returns_none(self):
        # a comparison essay that gives no verdict (a real output pattern) stays without an answer
        self.assertIsNone(
            extract_cls_yes_no("The correct answer is **sentence2**.")
        )

    def test_empty_returns_none(self):
        self.assertIsNone(extract_cls_yes_no(""))


class TestExtractCodeBlock(unittest.TestCase):
    def test_fenced_python_block(self):
        raw = "```python\ndef f():\n    return 1\n```"
        self.assertEqual(extract_code_block(raw), "def f():\n    return 1")

    def test_fenced_block_with_surrounding_text(self):
        raw = "Here is the code:\n```python\ndef f():\n    return 1\n```\nHope it helps!"
        self.assertEqual(extract_code_block(raw), "def f():\n    return 1")

    def test_no_fence_returns_as_is(self):
        self.assertEqual(extract_code_block("def f(): pass"), "def f(): pass")

    def test_fence_without_language_tag_stripped(self):
        result = extract_code_block("```\ncode_here\n```")
        self.assertIn("code_here", result)
        self.assertNotIn("```", result)


if __name__ == "__main__":
    unittest.main()
