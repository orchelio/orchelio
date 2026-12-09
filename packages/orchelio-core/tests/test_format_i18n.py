# ruff: noqa: E501  (one sentence per entry reads better than wrapped lists)
"""Format inference in ten languages besides English. One list per language and format; the negatives
are look-alikes that must stay `gen` (a mathematical 関数 / 函数 / 함수, a recipe to 作って, a poem to
escribir).

The Japanese and Chinese sentences were checked by a fluent reader; the other eight languages have not
been reviewed by native speakers yet. Keep this file as the executable spec: add a sentence here first
when a user reports a miss."""

import pytest

from orchelio_core.format import infer_format

CODE = {
    "ja": ["素数を判定する関数を書いて", "文字列を反転するスクリプトを作って", "このクラスを実装して", "Python でリストを並べ替えて",
           "この正規表現を直して: 日付にマッチしない", "SQL のクエリに変換して"],
    "zh": ["写一个函数判断素数", "帮我写一个脚本重命名文件", "用 Python 实现快速排序", "修复这个正则表达式", "把这段代码转换成 SQL 查询"],
    "ko": ["소수를 판별하는 함수를 작성해 주세요", "파일 이름을 바꾸는 스크립트를 만들어줘", "파이썬으로 리스트를 정렬해줘", "이 정규식을 고쳐줘",
           "이 클래스를 구현해"],
    "es": ["Escribe una función en Python que invierta una cadena", "Implementa una clase LRUCache", "Arregla este regex",
           "Convierte este bucle en una consulta SQL", "Genera pruebas unitarias para el módulo"],
    "pt": ["Escreva uma função que some dois números", "Implemente uma classe de fila", "Corrija esta expressão regular",
           "Converta este laço em uma consulta SQL", "Gere testes unitários para o módulo"],
    "de": ["Schreibe eine Funktion, die eine Liste sortiert", "Implementiere eine Klasse für einen Stack",
           "Korrigiere diesen Regex", "Konvertiere die Schleife in eine SQL-Abfrage", "Erstelle ein Skript in Python"],
    "fr": ["Écris une fonction qui calcule la factorielle", "Implémente une classe Pile", "Corrige cette expression régulière",
           "Convertis cette boucle en requête SQL", "Génère des tests unitaires pour le module"],
    "ru": ["Напиши функцию на питоне для сортировки списка", "Реализуй класс очереди", "Исправь это регулярное выражение",
           "Преобразуй цикл в SQL-запрос", "Создай скрипт, который переименует файлы"],
    "ar": ["اكتب دالة بلغة بايثون تعكس سلسلة نصية", "نفّذ صنفاً لقائمة انتظار", "أصلح هذا التعبير النمطي",
           "حوّل هذه الحلقة إلى استعلام SQL", "أنشئ سكربت لإعادة تسمية الملفات"],
    "fa": ["یک تابع به پایتون بنویس که لیست را مرتب کند", "یک کلاس صف پیاده‌سازی کن", "این عبارت منظم را اصلاح کن",
           "این حلقه را به کوئری SQL تبدیل کن", "یک اسکریپت برای تغییر نام فایل‌ها بساز"],
}
CLS = {
    "ja": ["「はい」か「いいえ」で答えて：東京は日本の首都ですか", "はい か いいえ だけで答えてください。7 は素数ですか"],
    "zh": ["只回答是或否：地球是圆的吗", "请用“是”或“否”回答：7 是质数吗"],
    "ko": ["예 또는 아니오로만 답하세요: 서울은 한국의 수도입니까", "네/아니오로 답해: 7은 소수인가요"],
    "es": ["Responde solo con sí o no: ¿es 7 primo?", "Contesta \"sí\" o \"no\": ¿París está en Francia?"],
    "pt": ["Responda apenas com sim ou não: 7 é primo?", "Diga \"sim\" ou \"não\": Lisboa fica em Portugal?"],
    "de": ["Antworte nur mit ja oder nein: Ist 7 eine Primzahl?", "Sag \"ja\" oder \"nein\": Liegt Berlin in Deutschland?"],
    "fr": ["Réponds uniquement par oui ou non : 7 est-il premier ?", "Dis \"oui\" ou \"non\" : Paris est-elle en France ?"],
    "ru": ["Ответь только да или нет: 7 — простое число?", "Скажи \"да\" или \"нет\": Москва в России?"],
    "ar": ["أجب فقط بنعم أو لا: هل باريس عاصمة فرنسا؟", "قل نعم أو لا: هل 7 عدد أولي؟"],
    "fa": ["فقط با بله یا خیر جواب بده: آیا زمین گرد است؟", "بله یا خیر: آیا ۷ عدد اول است؟"],
}
MC = {
    "ja": ["次のうち正しいのはどれ？\n① 水は H2O\n② 水は CO2\n③ 水は O2", "選択肢:\nア. 東京\nイ. 大阪\nウ. 京都"],
    "zh": ["选项:\n甲. 北京\n乙. 上海\n丙. 广州", "下列哪项正确？\n① 水是 H2O\n② 水是 CO2"],
    "ko": ["선택지:\n가. 사과\n나. 배\n다. 포도", "보기:\n가) 서울\n나) 부산"],
    "es": ["Opciones:\nA. Madrid\nB. Lisboa\nC. Roma"],
    "pt": ["Opções:\nA. Lisboa\nB. Porto\nC. Braga"],
    "de": ["Optionen:\nA. Berlin\nB. Hamburg\nC. München"],
    "fr": ["Options :\nA. Paris\nB. Lyon\nC. Nice"],
    "ru": ["Варианты ответа:\nА. Москва\nБ. Казань\nВ. Тула"],
    "ar": ["الخيارات:\nأ. القاهرة\nب. الرياض\nج. دبي"],
    "fa": ["گزینه‌ها:\nالف. تهران\nب. شیراز\nج. مشهد"],
}
GEN = {
    "ja": ["光合成を二文で説明して", "二次関数のグラフを書いて", "料理のレシピを作って", "この文を翻訳して: hello", "秋についての短い詩を書いて",
           "三角関数の極限を求めて"],
    "zh": ["用两句话解释光合作用", "画出二次函数的图像", "写一首关于秋天的短诗", "把这句话翻译成英文"],
    "ko": ["광합성을 두 문장으로 설명해줘", "이차 함수의 그래프를 그려줘", "가을에 관한 짧은 시를 써줘"],
    "es": ["Explica la fotosíntesis en dos frases", "Escribe un poema corto sobre el otoño", "Dibuja la gráfica de la función cuadrática"],
    "pt": ["Explique a fotossíntese em duas frases", "Escreva um poema curto sobre o outono"],
    "de": ["Erkläre die Photosynthese in zwei Sätzen", "Schreibe ein kurzes Gedicht über den Herbst"],
    "fr": ["Explique la photosynthèse en deux phrases", "Écris un court poème sur l'automne"],
    "ru": ["Объясни фотосинтез в двух предложениях", "Напиши короткое стихотворение об осени"],
    "ar": ["اشرح التمثيل الضوئي في جملتين", "اكتب قصيدة قصيرة عن الخريف"],
    "fa": ["فتوسنتز را در دو جمله توضیح بده", "یک شعر کوتاه درباره پاییز بنویس"],
}


def _cases(table, fmt):
    return [pytest.param(text, fmt, id=f"{lang}-{fmt}-{i}") for lang, texts in table.items() for i, text in enumerate(texts)]


@pytest.mark.parametrize("text,expected", _cases(CODE, "code") + _cases(CLS, "cls") + _cases(MC, "mc") + _cases(GEN, "gen"))
def test_format_in_ten_languages(text, expected):
    assert infer_format(text) == expected


def test_english_is_unchanged():
    assert infer_format("Write a Python function that reverses a string.") == "code"
    assert infer_format("Explain photosynthesis in two sentences.") == "gen"
    assert infer_format("Respond with only yes or no: is 7 prime?") == "cls"
