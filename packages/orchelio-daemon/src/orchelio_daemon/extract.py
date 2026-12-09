"""Answer extraction.

Used by the executor to compare answers (agreement gates), locate the answer span (confidence
gates) and pull code out of completions (cascades). Changing these rules changes what "agree" means,
so keep them stable; `tests/test_answer_extraction_ported.py` pins them.
"""

from __future__ import annotations

import ast
import logging
import re

logger = logging.getLogger(__name__)


# ── multiple choice

class MCZeroShot:
    """Prompt builder + letter extractor for multiple-choice questions."""

    def __init__(self, system_prompt: str):
        self.system = system_prompt
        self.letters: list[str] = []
        self._last_choices: list[str] = []

    def make_prompt(self, stem: str, choices: list[str]) -> str:
        self.letters = [chr(ord("A") + i) for i in range(len(choices))]
        self._last_choices = [str(c) for c in choices]
        if len(self.letters) == 1:
            opt = self.letters[0]
        elif len(self.letters) == 2:
            opt = f"{self.letters[0]} or {self.letters[1]}"
        else:
            opt = ", ".join(self.letters[:-1]) + f", or {self.letters[-1]}"
        lines = [self.system.strip(), "", f"Options: {{{opt}}}", stem.strip()]
        for L, C in zip(self.letters, self._last_choices, strict=True):
            lines.append(f"{L}. {C}")
        lines.append("")
        lines.append(
            "Return ONLY the single capital letter of your choice on its own line.\n"
            f"Valid answers: {{{opt}}}.\n"
            "No explanation. No punctuation. Just the letter."
        )
        lines.append("Answer:")
        return "\n".join(lines)

    def extract(self, raw: str) -> str:
        if not self.letters:
            return ""
        text = normalize_mc_symbols(normalize_digits(raw.strip()))
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        up = text.upper()
        allowed = set(self.letters)
        m = re.match(r"^\s*([A-Z])\s*([)\].:,-])?\s*$", up)              # 1) single letter
        if m and m.group(1) in allowed:
            return m.group(1)
        m = re.search(r"\*\*\s*([A-Z])\s*\*\*", up)                       # 2) **A**
        if m and m.group(1) in allowed:
            return m.group(1)
        patterns = [                                                     # 3) common phrases
            r'"FINAL_?ANSWER"\s*:\s*"([A-Z])"',
            r'FINAL[_\s-]*ANSWER["\s:]*([A-Z])\b',
            r'\bANSWER[^A-Z0-9]{0,10}([A-Z])\b',
            r'[\(\[\{]\s*([A-Z])\s*[\)\]\}]',
            r'\bOPTION\s+([A-Z])\b',
            r'^\s*([A-Z])\s*(?:\)|\.|:|-)\s',
            r'\bIS\s+([A-Z])\b',
        ]
        for pat in patterns:
            m = re.search(pat, up)
            if m and m.group(1) in allowed:
                return m.group(1)
        m = re.match(r"^\s*([1-9][0-9]?)\s*[.)]?\s*$", up)               # 4) whole output is a number
        if m:
            k = int(m.group(1))
            if 1 <= k <= len(self.letters):
                return self.letters[k - 1]
        m = re.search(r"^\s*([A-Z])\b", up)                              # 5) first allowed letter at start
        if m and m.group(1) in allowed:
            return m.group(1)
        for ch in re.findall(r"\b([A-Z])\b", up):                        # 6) any standalone letter
            if ch in allowed:
                return ch
        return ""                                                        # 7) no blind fallback


def letters_for(n_choices: int) -> list[str]:
    return [chr(ord("A") + i) for i in range(n_choices)]


def extract_mc_letter(raw: str, n_choices: int) -> str:
    """Convenience for the executor: letter or '' given only the number of options."""
    mc = MCZeroShot("")
    mc.letters = letters_for(n_choices)
    return mc.extract(raw)


# ── choices cell parser

_QUOTE_NORMALIZE = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"', "＂": '"',
    "‘": "'", "’": "'", "‚": "'", "‹": "'", "›": "'", "＇": "'",
})
_QSTR = re.compile(r"'([^']*)'|\"([^\"]*)\"|‘([^’]*)’|“([^”]*)”")


def parse_choices_cell(cell, *, _warn_once=[False]) -> list[str]:  # noqa: B006 (one-shot warning)
    """Parse the 'choices' cell of a dataset row. Priority: (1) quoted chunks from the original string
    (handles numpy-style "['A' 'B']"), (2) literal_eval on a quote-normalised string, (3) "[ ... ]" split
    on 2+ spaces. Never eval(). Logs one example if nothing parses."""
    if isinstance(cell, (list, tuple)):
        return [str(x) for x in cell]
    s = str(cell).strip()
    if not s or s.lower() == "nan":
        return []
    parts_orig = [a or b or c or d for (a, b, c, d) in _QSTR.findall(s)]
    if len(parts_orig) >= 2:
        return [str(x) for x in parts_orig]
    s_norm = s.translate(_QUOTE_NORMALIZE)
    try:
        val = ast.literal_eval(s_norm)
        if isinstance(val, (list, tuple)):
            if len(val) >= 2:
                return [str(x) for x in val]
            inner = str(val[0]) if len(val) == 1 else ""
            parts_norm = [a or b or c or d for (a, b, c, d) in _QSTR.findall(s_norm)]
            if len(parts_norm) >= 2:
                return [str(x) for x in parts_norm]
            toks = [t.strip() for t in re.split(r"\s{2,}", inner) if t.strip()]
            if len(toks) >= 2:
                return toks
    except Exception:  # noqa: BLE001 (any parse failure falls through)
        pass
    m = re.match(r"^\[\s*(.*?)\s*\]$", s_norm)
    if m:
        inner = m.group(1)
        toks = [t.strip().strip("'\"") for t in re.split(r"\s{2,}", inner) if t.strip()]
        if len(toks) >= 2:
            return toks
    if not _warn_once[0]:
        logger.warning("[choices-parser] Could not parse choices cell example: %r", s[:200])
        _warn_once[0] = True
    return [s_norm]


# ── free-form numeric answer (GSM8K style)

def extract_gen_number(raw: str):
    """Final numeric answer in three stages ('#### N' → 'Answer: N' marker → \\boxed{} → last line).
    None if nothing found (caller treats as extraction failure)."""
    clean_raw = normalize_digits(raw.strip())
    pred_val = None
    search_text = clean_raw
    parts = clean_raw.split("####")
    if len(parts) >= 2:
        last_part = parts[-1]
        m = re.search(r"-?\d+(?:\.\d+)?", last_part.replace(",", ""))
        if m:
            pred_val = m.group(0)
        else:
            # placeholder "#### NUMBER" copied from the prompt: retry the later stages on the text before it
            search_text = "####".join(parts[:-1]).strip()
    if pred_val is None:
        prefix_pat = r"(?i)(?:answer|number|value|result)\s*[:=is\-]*\s*[\$]?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)"
        matches = re.findall(prefix_pat, search_text)
        if matches:
            pred_val = matches[-1].replace(",", "")
    if pred_val is None:
        for content in reversed(re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", search_text)):
            nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", content)
            if nums:
                pred_val = nums[0].replace(",", "")
                break
    if pred_val is None:
        body_lines = [ln for ln in search_text.splitlines() if ln.strip()]
        if body_lines:
            nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", body_lines[-1])
            if nums:
                pred_val = nums[-1].replace(",", "")
    return pred_val


# ── yes / no classification

def extract_cls_yes_no(raw: str):
    """First yes/no token → '1'/'0'; None if neither appears (no label-prior fallback).

    English first (whitespace tokens); then the same answer in the 10 other languages of the
    format inference, matched as a standalone word — CJK answers have no spaces around them."""
    for tok in raw.strip().lower().split():
        t = tok.strip(".,;:!?*\"'`()[]{}<>")
        if t == "yes":
            return "1"
        if t == "no":
            return "0"
    m = _YESNO_RE.search(raw.strip())
    if m is None:
        return None
    return "0" if m.group(1).lower() in _NO_SET else "1"



# ── answers in other languages (the counterpart of the multilingual format inference in orchelio_core.format_i18n)  # noqa: E501
# Only the composite plans read answers (agreement gate, cascades): a yes/no, a choice letter or a number has
# to be comparable across two models' outputs whatever language they answered in.
_DIGITS = str.maketrans("０１２３４５６７８９٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 3)


def normalize_digits(text: str) -> str:
    """Full-width, Arabic-Indic and Persian digits → ASCII, so the numeric extractors see them."""
    return text.translate(_DIGITS)


_YES = ("yes", "はい", "ええ", "イエス", "不是", "是", "对", "對", "네", "예", "sí", "si", "sim", "ja", "oui",  # noqa: E501
        "да", "نعم", "بله", "آری", "true", "verdadero", "verdadeiro", "wahr", "vrai", "верно", "正しい", "真")  # noqa: E501
_NO = ("no", "いいえ", "ノー", "否", "错", "錯", "不对", "不對", "아니오", "아니요", "não", "nao", "nein", "non",  # noqa: E501
       "нет", "لا", "خیر", "نه", "false", "falso", "falsch", "faux", "неверно", "誤り", "偽")  # noqa: E501
_NO_SET = {"不是", *_NO}            # 不是 ("is not") carries 是 inside it: the longer token wins by position
# \w matches CJK characters, so "是的" / "答案是乙" would never clear a word boundary: the boundary only cares
# about Latin / Cyrillic / Arabic / Hangul letters and digits (CJK answers butt against other CJK characters)
_ALNUM = r"A-Za-z0-9\u00c0-\u024f\u0400-\u04ff\u0600-\u06ff\u1100-\u11ff\uac00-\ud7af"
_YESNO_RE = re.compile(
    r"(?<![" + _ALNUM + r"])(" + "|".join(sorted({*_YES, *_NO}, key=len, reverse=True)) + r")(?![" + _ALNUM + r"])",  # noqa: E501
    re.I)
_MC_SYMBOLS = {
    "①②③④⑤⑥⑦⑧⑨⑩": "ABCDEFGHIJ", "アイウエオカキクケコ": "ABCDEFGHIJ", "あいうえお": "ABCDE",
    "가나다라마바사": "ABCDEFG", "甲乙丙丁戊己庚辛": "ABCDEFGH", "ＡＢＣＤＥＦＧＨＩＪ": "ABCDEFGHIJ",
    "АБВГДЕ": "ABCDEF", "أبجدهو": "ABCDEF",
}
_MC_MAP = {sym: letter for syms, letters in _MC_SYMBOLS.items() for sym, letter in zip(syms, letters, strict=True)}  # noqa: E501
# a choice symbol counts only when it stands alone: start / space / bracket before, end / space / punctuation after  # noqa: E501
# (ア inside アルゴリズム or ب as the Arabic preposition must not become an answer)
_MC_SYM_RE = re.compile(r"(?<![^\s(（\[「『*:：是为為は])([" + "".join(_MC_MAP) + r"])(?=$|[\s)）\]」』*.．。、,:：\-です])", re.M)  # noqa: E501


def normalize_mc_symbols(text: str) -> str:
    """①/ア/가/甲/Ａ/А/أ … standing alone → ' (A) ' so the Latin-letter extractor can read them."""
    return _MC_SYM_RE.sub(lambda m: f" ({_MC_MAP[m.group(1)]}) ", text)


# ── code

def extract_code_block(raw: str) -> str:
    """Python code from a completion: the first ```python block, else the whole output minus fences."""
    raw_clean = raw.strip()
    match = re.search(r"```python\s*(.*?)\s*```", raw_clean, re.DOTALL)
    if match:
        return match.group(1)
    return raw_clean.replace("```", "")
