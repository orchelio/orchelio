# ruff: noqa: E501  (one sentence per entry reads better than wrapped lists)
"""Answers in the 10 other languages: what the composite plans compare across two models."""

import pytest

from orchelio_daemon.extract import extract_cls_yes_no, extract_gen_number, extract_mc_letter

YES = ["Yes.", "はい、素数です。", "是的", "对", "네, 맞습니다", "예", "Sí, es primo.", "Sim.", "Ja.", "Oui.", "Да", "نعم", "بله"]
NO = ["The answer is no", "いいえ、違います", "不是。", "错", "아니요", "No.", "Não.", "Nein, das stimmt nicht", "Non.", "Нет", "لا", "خیر"]
NONE = ["これは判定できません", "Nonsense answer", "Javascript", "判断できる材料がありません"]


@pytest.mark.parametrize("text", YES)
def test_yes_in_any_language(text):
    assert extract_cls_yes_no(text) == "1"


@pytest.mark.parametrize("text", NO)
def test_no_in_any_language(text):
    assert extract_cls_yes_no(text) == "0"


@pytest.mark.parametrize("text", NONE)
def test_no_answer_stays_none(text):
    assert extract_cls_yes_no(text) is None


@pytest.mark.parametrize("text,letter", [
    ("答えは ③ です", "C"), ("ウ", "C"), ("アルゴリズムは速い。答え: イ", "B"), ("정답: 나", "B"), ("答案是乙", "B"),
    ("Ответ: В", "C"), ("الإجابة: ب", "B"), ("B", "B"), ("The answer is (C).", "C"), ("Ａ", "A"),
])
def test_choice_symbols_map_to_letters(text, letter):
    assert extract_mc_letter(text, 4) == letter


def test_a_katakana_inside_a_word_is_not_a_choice():
    assert extract_mc_letter("アイデアはありません", 4) == ""


@pytest.mark.parametrize("text,value", [("答えは ８０ km/h です", "80"), ("#### ٤٢", "42"), ("#### ۴۲", "42"), ("#### 42", "42")])
def test_digits_of_other_scripts(text, value):
    assert extract_gen_number(text) == value
