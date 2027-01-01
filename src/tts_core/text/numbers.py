"""Russian number declension and TTS text normalization for digits (stdlib only)."""
from __future__ import annotations

import re

FORMS = ("nom", "gen", "dat", "prep")

_UNITS = {
    "nom": ["", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"],
    "gen": ["", "одного", "двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти"],
    "dat": ["", "одному", "двум", "трём", "четырём", "пяти", "шести", "семи", "восьми", "девяти"],
    "prep": ["", "одном", "двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти"],
}
_UNITS_FEM = {
    "nom": ["", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"],
    "gen": ["", "одной", "двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти"],
    "dat": ["", "одной", "двум", "трём", "четырём", "пяти", "шести", "семи", "восьми", "девяти"],
    "prep": ["", "одной", "двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти"],
}
_TEENS_NOM = [
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
]
_TEENS_OBL = [
    "десяти", "одиннадцати", "двенадцати", "тринадцати", "четырнадцати", "пятнадцати",
    "шестнадцати", "семнадцати", "восемнадцати", "девятнадцати",
]
_TEENS = {"nom": _TEENS_NOM, "gen": _TEENS_OBL, "dat": _TEENS_OBL, "prep": _TEENS_OBL}
_TENS_NOM = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
_TENS_OBL = ["", "", "двадцати", "тридцати", "сорока", "пятидесяти", "шестидесяти", "семидесяти", "восьмидесяти", "девяноста"]
_TENS = {"nom": _TENS_NOM, "gen": _TENS_OBL, "dat": _TENS_OBL, "prep": _TENS_OBL}
_HUNDREDS = {
    "nom": ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"],
    "gen": ["", "ста", "двухсот", "трёхсот", "четырёхсот", "пятисот", "шестисот", "семисот", "восьмисот", "девятисот"],
    "dat": ["", "ста", "двумстам", "трёмстам", "четырёмстам", "пятистам", "шестистам", "семистам", "восьмистам", "девятистам"],
    "prep": ["", "ста", "двухстах", "трёхстах", "четырёхстах", "пятистах", "шестистах", "семистах", "восьмистах", "девятистах"],
}
_SCALES = (
    (
        1_000_000_000,
        False,
        {
            "nom": ("миллиард", "миллиарда", "миллиардов"),
            "gen": ("миллиарда", "миллиардов", "миллиардов"),
            "dat": ("миллиарду", "миллиардам", "миллиардам"),
            "prep": ("миллиарде", "миллиардах", "миллиардах"),
        },
    ),
    (
        1_000_000,
        False,
        {
            "nom": ("миллион", "миллиона", "миллионов"),
            "gen": ("миллиона", "миллионов", "миллионов"),
            "dat": ("миллиону", "миллионам", "миллионам"),
            "prep": ("миллионе", "миллионах", "миллионах"),
        },
    ),
    (
        1000,
        True,
        {
            "nom": ("тысяча", "тысячи", "тысяч"),
            "gen": ("тысячи", "тысяч", "тысяч"),
            "dat": ("тысяче", "тысячам", "тысячам"),
            "prep": ("тысяче", "тысячах", "тысячах"),
        },
    ),
)


def _plural_index(n: int) -> int:
    last2 = n % 100
    last1 = n % 10
    if last1 == 1 and last2 != 11:
        return 0
    if 2 <= last1 <= 4 and not (12 <= last2 <= 14):
        return 1
    return 2


def _under1000(n: int, form: str, feminine: bool = False) -> str:
    units = _UNITS_FEM if feminine else _UNITS
    if n < 10:
        return units[form][n]
    if n < 20:
        return _TEENS[form][n - 10]
    if n < 100:
        tens = _TENS[form][n // 10]
        return f"{tens} {units[form][n % 10]}" if n % 10 else tens
    h = _HUNDREDS[form][n // 100]
    rem = n % 100
    if not rem:
        return h
    if rem < 10:
        return f"{h} {units[form][rem]}"
    if rem < 20:
        return f"{h} {_TEENS[form][rem - 10]}"
    return f"{h} {_under1000(rem, form, feminine)}"


def _decline(n: int, form: str) -> str:
    if n == 0:
        return {"nom": "ноль", "gen": "нулЯ", "dat": "нулЮ", "prep": "нулЕ"}[form]
    if n >= 1_000_000_000_000:
        return str(n)
    parts: list[str] = []
    rest = n
    for value, feminine, forms in _SCALES:
        k = rest // value
        if not k:
            continue
        rest %= value
        parts.append(f"{_under1000(k, form, feminine)} {forms[form][_plural_index(k)]}")
    if rest:
        parts.append(_under1000(rest, form))
    return " ".join(parts)


def cardinal(n: int) -> str:
    return _decline(n, "nom")


def dative(n: int) -> str:
    return _decline(n, "dat")


def genitive(n: int) -> str:
    return _decline(n, "gen")


def prepositional(n: int) -> str:
    return _decline(n, "prep")


def genitive_after_iz(n: int) -> str:
    if n in (1000, 1_000_000, 1_000_000_000):
        word = genitive(n)
        return word.split(" ", 1)[1] if " " in word else word
    return genitive(n)


_IZ_RE = re.compile(r"из (\d+) (элементов|чисел|значений)", flags=re.ASCII)
_OKOLO_RE = re.compile(r"около (\d+)", flags=re.ASCII)
_RAVEN_RE = re.compile(r"равен (\d+)", flags=re.ASCII)
_RAVNO_RE = re.compile(r"равно (\d+)", flags=re.ASCII)
_PREP_NOUN_RE = re.compile(r"(?<![А-Яа-яЁё])(на|в|во|при|о|об|обо)\s+(\d+)\s+([А-Яа-яЁё-]+)", flags=re.ASCII)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", flags=re.ASCII)


def normalize_numbers(text: str) -> str:
    """Spell out numbers in Russian words before TTS (port of ttsNormalizeNumbers from TS)."""
    s = text
    # Genitive after «из»; genitive after «около»; dative after «равен/равно».
    s = _IZ_RE.sub(lambda m: f"из {genitive_after_iz(int(m.group(1)))} {m.group(2)}", s)
    s = _OKOLO_RE.sub(lambda m: f"около {genitive(int(m.group(1)))}", s)
    s = _RAVEN_RE.sub(lambda m: f"равен {dative(int(m.group(1)))}", s)
    s = _RAVNO_RE.sub(lambda m: f"равно {dative(int(m.group(1)))}", s)

    # Prepositional case after «на/в/при/о/об» when the following noun is in a prepositional form
    # (plural -ах/-ях or singular -е/-ии): «на 9 тестах» → «на девяти тестах».
    def prep_repl(m: re.Match[str]) -> str:
        prep, digits, noun = m.group(1), m.group(2), m.group(3)
        if not re.search(r"(?:ах|ях|е|ии)$", noun, flags=re.IGNORECASE):
            return m.group(0)
        return f"{prep} {prepositional(int(digits))} {noun}"

    s = _PREP_NOUN_RE.sub(prep_repl, s)
    # Do not touch digits glued to Latin letters (e.g. "A1b2b1a") — those tokens are read as characters.
    s = _NUMBER_RE.sub(lambda m: cardinal(int(m.group(0))), s)
    return s
