"""Output-format inference from the final prompt.

Order: mc → cls → code → gen (default). Inferred from the prompt alone, so it works on live requests.
"""

from __future__ import annotations

import re

from .format_i18n import RE_CLS_I18N, RE_CODE_I18N, RE_MC_I18N

_RE_MC_OPTIONS = re.compile(r"^\s*Options:\s*\{", re.M)
_RE_MC_LINES = re.compile(r"^\s*A[.)]\s+\S.*\n(?:.*\n)?\s*B[.)]\s+\S", re.M)
_RE_CLS = re.compile(
    r"(?i)(?:[\"'“]yes[\"'”]\s*or\s*[\"'“]no[\"'”])"
    r"|(?:\b(?:respond|answer|reply)\s+with\s+(?:only\s+)?"
    r"(?:the\s+word\s+|one\s+of\s+|a\s+single\s+label\s+)?"
    r"[\"'“]?(?:yes|no|true|false|entailment|positive|negative)\b)"
    r"|(?:\bexpert\s+(?:sentence|text)\s+classifier\b)")
# Note: the case-insensitive parts are scoped flags `(?i:...)`. A mid-pattern global flag `(?i)` would
# mean the same, but Python >= 3.11 rejects it ("global flags not at the start").
_RE_CODE = re.compile(
    r"(?:^\s*def\s+\w+\s*\(.*\)\s*(?:->.*)?:)"       # function definition
    r"|(?:```)"                                      # code fence
    r"|(?:^\s*assert\s+\w+\s*\()"                    # a test assertion
    r"|(?i:\bexpert\s+\w*\s*programmer\b)"           # implementation instruction
    r"|(?i:\bcomplete\s+the\s+function\b)"
    r"|(?i:\bmust\s+pass\s+this\s+test\b)"
    # natural-language coding requests: "write a Python function that …",
    # "implement a class …", "fix this regex", "convert it to a SQL query", "… in JavaScript"
    r"|(?i:\b(?:write|implement|create|build|generate|fix|refactor|debug|optimi[sz]e|rewrite|convert)\b"
    r"[^\n]{0,80}?\b(?:function|method|class|script|program|module|regex|regular expression|sql query|"
    r"snippet|unit test|test case|endpoint|algorithm|code)\b)"
    r"|(?i:\b(?:in|using|with)\s+(?:python|javascript|typescript|java|c\+\+|c#|golang|bash|kotlin|php|sql)\b)",
    re.M)

FORMATS = ("mc", "cls", "gen", "code")


def infer_format(prompt: str, *, code_text: str | None = None) -> str:
    """Final prompt string (system instruction + body) → 'mc' | 'cls' | 'code' | 'gen'.

    `code_text` is the text the *code* patterns are matched against, when it differs from the whole
    prompt. The daemon passes **the latest user turn**, because two other parts of a chat request
    would otherwise decide the format instead of the request itself:

      - a coding assistant's own system prompt ("You are an expert software developer… when asked to
        write code, output a single code block") matches the code patterns, so every request through
        such a tool would come out `code` — a question about a temple included;
      - once the model has answered with a code block, that block stays in the conversation history,
        so every later turn of the same chat would come out `code` too ("1233+432は？" included).

    Both happen with coding assistants such as Continue. The format is the shape of the answer *this*
    request asks for, which is what the latest user turn says; the category classifier still reads the
    whole conversation, where context helps. The multiple-choice and classification patterns keep
    seeing the whole prompt: "Options: {A, B}" and "respond with only yes or no" are the caller
    declaring the shape it wants, which is what an instruction prefix is for.
    """
    if not isinstance(prompt, str) or not prompt:
        return "gen"
    if _RE_MC_OPTIONS.search(prompt) or _RE_MC_LINES.search(prompt) or RE_MC_I18N.search(prompt):
        return "mc"
    if _RE_CLS.search(prompt) or RE_CLS_I18N.search(prompt):
        return "cls"
    text = prompt if code_text is None else code_text
    if _RE_CODE.search(text) or RE_CODE_I18N.search(text):      # English, then the 10 other languages
        return "code"
    return "gen"


def format_agreement(fmts: list[str], expected: str) -> tuple[float, dict]:
    """Share of inferred formats equal to `expected`, and the distribution (for logs)."""
    counts: dict[str, int] = {}
    for f in fmts:
        counts[f] = counts.get(f, 0) + 1
    agree = counts.get(expected, 0) / len(fmts) if fmts else float("nan")
    return agree, counts
