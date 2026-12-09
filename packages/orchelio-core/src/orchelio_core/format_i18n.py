# ruff: noqa: E501  (regex tables per language: one pattern per line is easier to review than wrapped ones)
"""Output-format patterns for languages other than English (without them 「関数を書いて」 comes out `gen`).

The category classifier is multilingual (MiniLM-L12, ~50 languages); the format regexes in `format.py`
are English-only. This module adds, per language, the same three signals the English patterns use:

  code  — a coding verb and a coding object within a short span, in either order (Japanese, Korean and
          Persian put the object first; Chinese, the Romance languages, German, Russian and Arabic put
          the verb first), or "in <programming language>" in that language's phrasing. `関数` / `函数` /
          `함수` also mean a mathematical function, so those are not counted when a maths word is next
          to them ("二次関数のグラフ") — precision over recall, as in English.
  cls   — "answer with only yes or no" and its local shapes (「はい」か「いいえ」で, 只回答是或否, …).
  mc    — a local "Options:" header or the local choice markers listed at the top of lines
          (①②③, ア イ ウ, 가 나 다, 甲 乙 丙, أ ب ج, …). "A. / B." lines are language-neutral already.

Languages (10): Japanese, Chinese (simplified + traditional), Korean, Spanish, Portuguese, German, French,
Russian, Arabic (Modern Standard), Persian. The Japanese and Chinese sentences were checked by a fluent
reader; the other eight have not been reviewed by native speakers yet. Sentences live in
`tests/test_format_i18n.py` as the executable spec.
"""

from __future__ import annotations

import re

# ── code: verbs, objects, "in <language>" per language ───────────────────────────────────────────────
# (verbs, objects, language-phrase, object-first?)  The span between verb and object is up to 40 chars.
_PL = r"(?:python|パイソン|javascript|typescript|java|c\+\+|c#|golang|go|bash|kotlin|php|sql|rust|ruby|swift"
_PL += r"|파이썬|자바스크립트|자바|питоне|python3)"

_CODE_LANGS: list[tuple[str, str, str, bool]] = [
    # Japanese: object + を/も + verb; "Python で"
    (r"(?:書いて|書け|書く|書き直して|作って|作成して|作成|実装して|実装|生成して|直して|修正して|修正|変換して|リファクタ(?:リング)?して|デバッグして|最適化して)",
     r"(?:(?<!三角)(?<!指数)(?<!対数)(?<!二次)(?<!一次)(?<!逆)関数(?!の(?:グラフ|値|極限|連続))|メソッド|クラス|スクリプト|プログラム|モジュール|正規表現|SQL|クエリ|スニペット|ユニットテスト|テストケース|テストコード|エンドポイント|アルゴリズム|コード)",
     _PL + r"\s*(?:で|を使って|を用いて)", True),
    # Chinese (simplified + traditional): verb + object; "用 Python"
    (r"(?:写一个|写个|写|编写|編寫|实现|實現|实作|實作|创建|創建|生成|修复|修復|修改|重构|重構|调试|調試|优化|優化|改写|改寫|转换|轉換|帮我写|幫我寫)",
     r"(?:(?<!三角)(?<!指数)(?<!对数)(?<!二次)(?<!一次)(?<!反)函数(?!的(?:图像|图象|值|极限))|(?<!三角)(?<!指數)(?<!對數)(?<!二次)(?<!一次)(?<!反)函數(?!的(?:圖像|值|極限))|方法|类|類|脚本|腳本|程序|程式|模块|模組|正则(?:表达式)?|正則(?:表達式)?|SQL|查询|查詢|代码|程式碼|单元测试|單元測試|测试用例|測試用例|接口|介面|算法|演算法)",
     r"(?:用|使用|以)\s*" + _PL, False),
    # Korean: object + verb; "파이썬으로"
    (r"(?:작성해|작성|만들어|구현해|구현|생성해|수정해|고쳐|리팩토링|디버그|디버깅|최적화|변환해|짜\s?줘|짜줘|짜)",
     r"(?:(?<!이차)(?<!이차 )(?<!삼각)(?<!삼각 )(?<!지수)(?<!지수 )(?<!로그)(?<!로그 )(?<!역)함수(?!의\s?(?:그래프|값|극한))|메서드|메소드|클래스|스크립트|프로그램|모듈|정규식|정규\s?표현식|SQL|쿼리|코드|단위\s?테스트|테스트\s?케이스|엔드포인트|알고리즘)",
     _PL + r"\s*(?:으로|로|를\s?사용해서|을\s?사용해서)", True),
    # Spanish
    (r"\b(?:escrib[ea]|escribir|implementa|implementar|crea|crear|genera|generar|arregla|corrige|corregir|refactoriza|depura|optimiza|reescribe|convierte)\b",
     r"\b(?:funci[oó]n|m[eé]todo|clase|script|programa|m[oó]dulo|expresi[oó]n regular|regex|consulta sql|fragmento|prueba unitaria|caso de prueba|endpoint|algoritmo|c[oó]digo)\b",
     r"\b(?:en|con|usando)\s+" + _PL + r"\b", False),
    # Portuguese
    (r"\b(?:escrev[ae]|escrever|implemente|implementar|crie|criar|gere|gerar|conserte|corrija|corrigir|refatore|depure|otimize|reescreva|converta)\b",
     r"\b(?:fun[cç][aã]o|m[eé]todo|classe|script|programa|m[oó]dulo|express[aã]o regular|regex|consulta sql|trecho|teste unit[aá]rio|caso de teste|endpoint|algoritmo|c[oó]digo)\b",
     r"\b(?:em|com|usando)\s+" + _PL + r"\b", False),
    # German
    (r"\b(?:schreib(?:e|en)?|implementier(?:e|en)?|erstell(?:e|en)?|generier(?:e|en)?|beheb(?:e|en)?|korrigier(?:e|en)?|refaktorier(?:e|en)?|debugg(?:e|en)?|optimier(?:e|en)?|konvertier(?:e|en)?)\b",
     r"\b(?:funktion|methode|klasse|skript|programm|modul|regex|regul[aä]ren? ausdruck|sql-abfrage|snippet|unit-test|testfall|endpunkt|algorithmus|code)\b",
     r"\b(?:in|mit)\s+" + _PL + r"\b", False),
    # French
    (r"\b(?:[eé]cri[sr](?:e|ez)?|impl[eé]mente[rz]?|cr[eé]e[rz]?|g[eé]n[eè]re[rz]?|corrige[rz]?|refactorise[rz]?|d[eé]bogue[rz]?|optimise[rz]?|r[eé][eé]cri[sr](?:e|ez)?|converti[sr](?:sez)?)\b",
     r"\b(?:fonction|m[eé]thode|classe|script|programme|module|expression r[eé]guli[eè]re|regex|requ[eê]te sql|extrait|test unitaire|cas de test|endpoint|algorithme|code)\b",
     r"\b(?:en|avec)\s+" + _PL + r"\b", False),
    # Russian
    (r"\b(?:напиши(?:те)?|написать|реализуй(?:те)?|реализовать|создай(?:те)?|создать|сгенерируй(?:те)?|исправь(?:те)?|исправить|отрефактори|отладь(?:те)?|оптимизируй(?:те)?|перепиши(?:те)?|преобразуй(?:те)?|конвертируй(?:те)?)\b",
     r"\b(?:функци[юяи]|метод|класс|скрипт|программ[ауы]|модуль|регулярное выражение|регулярк[уа]|sql-запрос|запрос sql|фрагмент|юнит-тест|тест|эндпоинт|алгоритм|код)\b",
     r"\b(?:на)\s+" + _PL + r"\b", False),
    # Arabic (MSA): verb + object; "بلغة بايثون"
    (r"(?:اكتب|أكتب|اكتبي|نفّذ|نفذ|أنشئ|انشئ|ولّد|ولد|أصلح|اصلح|صحّح|صحح|أعد كتابة|اعد كتابة|حوّل|حول|حسّن|حسن)",
     r"(?:دالة|دالّة|تابع|طريقة|صنف|كلاس|سكربت|سكريبت|برنامج|وحدة|تعبير (?:ال)?نمطي|استعلام sql|مقتطف|اختبار وحدة|حالة اختبار|نقطة نهاية|خوارزمية|كود|شفرة)",
     r"(?:بلغة|باستخدام|بـ|ب)\s*(?:بايثون|python|جافا\s?سكريبت|javascript|جافا|java|سي\+\+|c\+\+)", False),
    # Persian: object + verb; "با پایتون"
    (r"(?:بنویس(?:ید)?|پیاده[\s‌]?سازی\s?کن(?:ید)?|پیاده[\s‌]?سازی|بساز(?:ید)?|ایجاد\s?کن(?:ید)?|تولید\s?کن(?:ید)?|درست\s?کن(?:ید)?|اصلاح\s?کن(?:ید)?|بازنویسی\s?کن(?:ید)?|تبدیل\s?کن(?:ید)?|بهینه\s?کن(?:ید)?|دیباگ\s?کن(?:ید)?)",
     r"(?:تابع|متد|کلاس|اسکریپت|برنامه|ماژول|عبارت منظم|regex|کوئری sql|قطعه کد|تست واحد|نمونه تست|اندپوینت|الگوریتم|کد)",
     r"(?:با|به|در)\s*(?:پایتون|python|جاوااسکریپت|جاوا\s?اسکریپت|javascript|جاوا|java)", True),
]


def _code_regex() -> re.Pattern:
    parts = []
    for verb, obj, lang, obj_first in _CODE_LANGS:
        both = f"(?:{obj}[^\\n]{{0,40}}?{verb})" if obj_first else f"(?:{verb}[^\\n]{{0,40}}?{obj})"
        other = f"(?:{verb}[^\\n]{{0,40}}?{obj})" if obj_first else f"(?:{obj}[^\\n]{{0,40}}?{verb})"
        parts.append(f"{both}|{other}|(?:{lang})")
    return re.compile("|".join(parts), re.I | re.M)


RE_CODE_I18N = _code_regex()

# ── cls: "answer with only yes / no" in each language ────────────────────────────────────────────────
_Q = r"[\"'“”「」『』«»‹›]?"
RE_CLS_I18N = re.compile(
    "|".join([
        # Japanese
        r"(?:はい|イエス|yes)\s*" + _Q + r"\s*(?:か|または|もしくは|／|/|・)\s*" + _Q + r"\s*(?:いいえ|ノー|no)",
        r"(?:正しい|誤り|真|偽|肯定|否定)\s*" + _Q + r"\s*(?:か|または|／|/)\s*" + _Q + r"\s*(?:正しい|誤り|真|偽|肯定|否定)\s*" + _Q + r"\s*(?:だけ|のみ)?で答え",
        # Chinese
        r"只(?:需|用)?回答[^\n]{0,6}?(?:是|否|对|错|對|錯|yes|no)",
        r"(?:回答|用)[^\n]{0,4}?" + _Q + r"(?:是|对|對|yes)" + _Q + r"\s*(?:或|还是|還是|/)\s*" + _Q + r"(?:否|错|錯|不是|no)",
        # Korean
        r"(?:예|네|yes)\s*" + _Q + r"\s*(?:또는|혹은|/|·|나|이나)\s*" + _Q + r"\s*(?:아니오|아니요|no)",
        # Spanish
        r"\brespond[ea]s?\s+(?:solo|sólo|únicamente)?\s*(?:con)?\s*" + _Q + r"(?:sí|si|no|verdadero|falso)\b",
        r"\b" + _Q + r"sí" + _Q + r"\s+o\s+" + _Q + r"no\b",
        # Portuguese
        r"\brespond[ae]s?\s+(?:apenas|somente|só)?\s*(?:com)?\s*" + _Q + r"(?:sim|não|nao|verdadeiro|falso)\b",
        r"\b" + _Q + r"sim" + _Q + r"\s+ou\s+" + _Q + r"n[aã]o\b",
        # German
        r"\bantworte(?:n sie)?\s+(?:nur\s+)?mit\s+" + _Q + r"(?:ja|nein|wahr|falsch)\b",
        r"\b" + _Q + r"ja" + _Q + r"\s+oder\s+" + _Q + r"nein\b",
        # French
        r"\br[eé]pond(?:s|ez)\s+(?:uniquement|seulement)?\s*(?:par)?\s*" + _Q + r"(?:oui|non|vrai|faux)\b",
        r"\b" + _Q + r"oui" + _Q + r"\s+ou\s+" + _Q + r"non\b",
        # Russian
        r"\bответь(?:те)?\s+(?:только\s+)?" + _Q + r"(?:да|нет|верно|неверно)\b",
        r"\b" + _Q + r"да" + _Q + r"\s+или\s+" + _Q + r"нет\b",
        # Arabic
        r"أجب\s+(?:فقط\s+)?(?:بـ|ب)?\s*" + _Q + r"(?:نعم|لا)",
        r"(?:بـ|ب)?" + _Q + r"نعم" + _Q + r"\s+أو\s+" + _Q + r"لا",
        # Persian
        r"(?:فقط\s+)?(?:با\s+)?" + _Q + r"(?:بله|خیر|آری|نه)" + _Q + r"\s+(?:یا|/)\s+" + _Q + r"(?:خیر|نه|بله|آری)",
        r"جواب\s+(?:بده|بدهید)[^\n]{0,12}?(?:بله|خیر)",
    ]),
    re.I,
)

# ── mc: local "Options:" headers and choice markers at the start of lines ───────────────────────────
_MARK = r"(?:[①②③④⑤⑥⑦⑧⑨⑩]|[アイウエオ]|[가나다라마]|[甲乙丙丁戊]|[أبجد]|[АБВГД])"
RE_MC_I18N = re.compile(
    "|".join([
        r"^\s*(?:選択肢|选项|選項|보기|선택지|opciones|opções|opcoes|optionen|options|варианты(?: ответа)?|الخيارات|گزینه‌ها|گزینه ها)\s*[:：]",
        r"^\s*" + _MARK + r"\s*[.．)）、:：-]?\s*\S.*\n(?:.*\n)?\s*" + _MARK + r"\s*[.．)）、:：-]?\s*\S",
    ]),
    re.I | re.M,
)

LANGUAGES = ("ja", "zh", "ko", "es", "pt", "de", "fr", "ru", "ar", "fa")

__all__ = ["LANGUAGES", "RE_CLS_I18N", "RE_CODE_I18N", "RE_MC_I18N"]
