"""Format inference on real-world requests: natural-language coding requests are `code`; the
benchmark shapes (mc / cls / code / gen) keep their formats; look-alikes stay `gen` / `cls`."""

import pytest

from orchelio_core.format import infer_format

CODE = [
    "Write a Python function that reverses a string.",
    "Implement a class LRUCache with get and put.",
    "Fix this regex so it matches dates like 2026-09-29.",
    "Can you convert this loop into a SQL query?",
    "How do I read a file line by line in JavaScript?",
    "Generate unit tests for the parser module.",
    "Debug the following program: it crashes on empty input.",
    "write a bash script that renames all .txt files",
]
NOT_CODE_GEN = [
    "Explain photosynthesis in two sentences.",
    "What is the function of the mitochondria?",
    "Translate to French: good morning.",
    "Write a short poem about autumn.",
    "Solve: a train travels 60 km in 45 minutes. What is its speed in km/h?",
    "Say hello in one word.",
    "Describe the class structure of feudal Japan.",
]


@pytest.mark.parametrize("text", CODE)
def test_natural_language_coding_requests_are_code(text):
    assert infer_format(text) == "code"


@pytest.mark.parametrize("text", NOT_CODE_GEN)
def test_look_alikes_stay_gen(text):
    assert infer_format(text) == "gen"


def test_precedence_mc_and_cls_win_over_code_words():
    mc = "Which language should you write a function in?\nA) Python\nB) French\nAnswer:"
    assert infer_format(mc) == "mc"
    cls = ('Answer with only "yes" or "no". Is the second sentence a paraphrase of the first?\n'
           "sentence1: He decided to write a program. sentence2: He chose to code an application.")
    assert infer_format(cls) == "cls"
