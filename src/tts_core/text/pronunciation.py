r"""Pronunciation dictionary for text sent to TTS (port of src/voice/pronunciation.ts).

Both layers preserve the exact JavaScript regex semantics used before the Python migration:
`\b` and `\s` are translated to their JS equivalents and replacement strings keep the JS
`$1` / `$2` group syntax so the exported rules table matches the historical docs/VOICE.md.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

TTS_ENGINES = ("qwen-clone", "qwen-custom", "silero")

_JS_WS = r"[\t\n\x0b\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]"
_JS_BOUNDARY = r"(?:(?<=[A-Za-z0-9_])(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])(?=[A-Za-z0-9_]))"


@dataclass(frozen=True)
class Rule:
    source: str
    flags: str
    replacement: str | None = None
    func: Callable[[re.Match[str]], str] | None = None

    def display(self) -> dict[str, Any]:
        return {
            "pattern": f"/{self.source}/{self.flags}",
            "replacement": self.replacement,
            "function": self.func is not None,
        }


@lru_cache(maxsize=None)
def _compile(source: str, flags: str) -> re.Pattern[str]:
    translated = source.replace("\\s", _JS_WS).replace("\\b", _JS_BOUNDARY)
    re_flags = re.UNICODE
    if "i" in flags:
        re_flags |= re.IGNORECASE
    return re.compile(translated, re_flags)


_SUB_REF = re.compile(r"\$(\d+)")


def _expand_replacement(match: re.Match[str], replacement: str) -> str:
    def sub_ref(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        try:
            value = match.group(idx)
        except IndexError:
            return ""
        return value if value is not None else ""

    return _SUB_REF.sub(sub_ref, replacement)


def apply_pronunciation_rules(text: str, rules: list[Rule]) -> str:
    out = text
    for rule in rules:
        rx = _compile(rule.source, rule.flags)
        if rule.func is not None:
            out = rx.sub(rule.func, out)
        else:
            replacement = rule.replacement or ""
            out = rx.sub(lambda m, rep=replacement: _expand_replacement(m, rep), out)
    return out


_HEIGHT_GENITIVE_PREPOSITIONS = {
    "до", "от", "из", "без", "для", "около", "после", "возле", "кроме", "вместо", "у", "среди", "напротив", "выше", "ниже",
}
_HEIGHT_GENITIVE_NOUNS = {
    "удаление", "добавление", "счётчик", "счетчик", "значение", "изменение", "смена", "обновление", "хранение", "максимум", "минимум", "список",
}


def height_form_is_genitive(previous_word: str) -> bool:
    """"высоты" is either plural ("что? высОты") or genitive singular ("чего? высотЫ")."""
    word = previous_word.lower()
    return bool(re.search(r"(?:ой|ей|ейся|ойся)$", word)) or word in _HEIGHT_GENITIVE_PREPOSITIONS or word in _HEIGHT_GENITIVE_NOUNS


def _repl_bulev(m: re.Match[str]) -> str:
    b = m.group(1)
    ending = m.group(2) or ""
    return f"{'Б' if b == 'Б' else 'б'}Улев{ending}"


def _repl_golovy(m: re.Match[str]) -> str:
    return "ГОловы" if m.group(1) == "Г" else "гОловы"


def _repl_golovu(m: re.Match[str]) -> str:
    return "ГОлову" if m.group(1) == "Г" else "гОлову"


def _repl_obrabotali(m: re.Match[str]) -> str:
    return "ОбрабОтали" if m.group(0)[0] == "О" else "обрабОтали"


def _repl_vysoty_prev(m: re.Match[str]) -> str:
    previous, space, initial = m.group(1), m.group(2), m.group(3)
    if height_form_is_genitive(previous):
        stressed = "ВысотЫ" if initial == "В" else "высотЫ"
    else:
        stressed = "ВысОты" if initial == "В" else "высОты"
    return f"{previous}{space}{stressed}"


def _repl_vysoty(m: re.Match[str]) -> str:
    return "ВысОты" if m.group(0)[0] == "В" else "высОты"


def _repl_vysota(m: re.Match[str]) -> str:
    return "ВысотА" if m.group(0)[0] == "В" else "высотА"


def _repl_vysote(m: re.Match[str]) -> str:
    return "ВысотЕ" if m.group(0)[0] == "В" else "высотЕ"


def _repl_vysotu(m: re.Match[str]) -> str:
    return "ВысотУ" if m.group(0)[0] == "В" else "высотУ"


def _repl_vysotoy(m: re.Match[str]) -> str:
    return "ВысотОй" if m.group(0)[0] == "В" else "высотОй"


def _repl_vysotami(m: re.Match[str]) -> str:
    return "ВысОтами" if m.group(0)[0] == "В" else "высОтами"


def _repl_vysotakh(m: re.Match[str]) -> str:
    return "ВысОтах" if m.group(0)[0] == "В" else "высОтах"


def _repl_sweepline(m: re.Match[str]) -> str:
    return "СвИплайн" if m.group(0)[0] == "S" else "свИплайн"


COMMON_RULES = [
    Rule("\\bYouTube Video Factory\\b", "g", "Ютуб Видео Фэктори"),
    Rule("с LeetCode\\b", "g", "с Литкода"),
    Rule("для YouTube\\b", "g", "для Ютуба"),
    Rule("на YouTube\\b", "g", "на Ютубе"),
    Rule("\\bLeetCode\\b", "g", "Литкод"),
    Rule("\\bYouTube\\b", "g", "Ютуб"),
    Rule("\\b(?:HashMap|hashMap)\\b", "g", "хэш-мапа"),
    Rule("\\.env\\.example\\b", "g", "точка энв пример"),
    Rule("\\.env\\b", "g", "точка энв"),
    Rule("\\.gitignore\\b", "g", "гит игнор"),
    Rule("\\byoutube-auth\\b", "g", "ютуб авторизация"),
    Rule("\\byoutube-upload\\b", "g", "ютуб загрузка"),
    Rule("\\bdry-run\\b", "g", "дри ран"),
    Rule("\\bclient id\\b", "g", "клиент айди"),
    Rule("\\bclient secret\\b", "g", "клиент сикрет"),
    Rule("refresh-токен", "g", "рефреш токен"),
    Rule("\\bOAuth-клиент\\b", "g", "клиент для авторизации"),
    Rule("\\bH\\.264\\b", "g", "аш двести шестьдесят четыре"),
    Rule("\\bAAC\\b", "g", "эй эй си"),
    Rule("\\bBUILD FAILURE\\b", "g", "билд фэйлур"),
    Rule("\\bBUILD SUCCESS\\b", "g", "билд саксес"),
    Rule("\\bheadless\\b", "g", "хэдлесс"),
    Rule("\\bStudio\\b", "g", "Студио"),
    Rule("\\bAndrei\\b", "g", "Андрей"),
    Rule("\\batSegment\\b", "g", "эт сэгмэнт"),
    Rule("\\bJava\\b", "g", "Джава"),
    Rule("\\bPython\\b", "g", "Пайтон"),
    Rule("\\bJetBrains Mono\\b", "g", "ДжетБрейнс Моно"),
    Rule("\\bInter\\b", "g", "Интэр"),
    Rule("\\bStress\\b", "g", "стресс"),
    Rule("\\bprompt\\b", "g", "промпт"),
    Rule("\\bCrossfade\\b", "g", "кроссфэйд"),
    Rule("\\bafter\\b", "g", "афтэр"),
    Rule("\\bfetch\\b", "g", "фэтч"),
    Rule("\\bgenerate\\b", "g", "дженерэйт"),
    Rule("\\bvalidate\\b", "g", "валидейт"),
    Rule("\\bvoice\\b", "g", "войс"),
    Rule("\\btimeline\\b", "g", "таймлайн"),
    Rule("\\bpublish\\b", "g", "паблиш"),
    Rule("\\brender\\b", "g", "рэндер"),
    Rule("\\bbuild\\b", "g", "билд"),
    Rule("\\bvariant\\b", "g", "вариант"),
    Rule("\\bapply\\b", "g", "эпплай"),
    Rule("\\bgit\\b", "g", "гит"),
    Rule("\\bOpenCode\\b", "g", "Опенкод"),
    Rule("\\bRemotion\\b", "g", "Ремоушен"),
    Rule("\\bQwen3-TTS\\b", "g", "Куэн три ти ти эс"),
    Rule("\\bQwen\\b", "g", "Куэн"),
    Rule("\\bfaster-whisper\\b", "g", "фастэр виспер"),
    Rule("\\bWhisper\\b", "g", "Виспер"),
    Rule("\\bMaven\\b", "g", "Мэйвен"),
    Rule("\\bJUnit\\b", "g", "джей юнит"),
    Rule("\\bffmpeg\\b", "g", "эфэфэмпэг"),
    Rule("\\bRED\\b", "g", "рэд"),
    Rule("\\bGREEN\\b", "g", "грин"),
    Rule("\\btrue\\b", "gi", "тру"),
    Rule("\\bfalse\\b", "gi", "фолс"),
    Rule("\\bLUFS\\b", "g", "луфс"),
    Rule("\\bTypeScript\\b", "g", "Тайпскрипт"),
    Rule("\\bReact\\b", "g", "Реакт"),
    Rule("\\bZod\\b", "g", "Зод"),
    Rule("\\bShiki\\b", "g", "Шики"),
    Rule("\\bSilero\\b", "g", "Силеро"),
    Rule("\\bedge-tts\\b", "g", "эдж ти ти эс"),
    Rule("\\bNode\\b", "g", "Нод"),
    Rule("\\bAPI\\b", "g", "эй пи ай"),
    Rule("\\bOAuth\\b", "g", "о-авторизация"),
    Rule("\\bGoogle Cloud\\b", "g", "Гугл клауд"),
    Rule("\\bGitHub\\b", "g", "Гитхаб"),
    Rule("\\bRTX\\b", "g", "эр ти икс"),
    Rule("\\bFull HD\\b", "g", "фул эйч ди"),
    Rule("\\bWAV\\b", "g", "вэйв"),
    Rule("\\bMP3\\b", "g", "эм пэ три"),
    Rule("\\bSRT\\b", "g", "эс эр ти"),
    Rule("\\bJSON\\b", "g", "джейсон"),
    Rule("\\bGPU\\b", "g", "гэ пэ у"),
    Rule("\\bCPU\\b", "g", "цэ пэ у"),
    Rule("(о неподдерживаемой операции)\\s+UnsupportedOperationException", "g", "$1"),
    Rule("\\bUnsupportedOperationException\\b", "g", "о неподдерживаемой операции"),
    Rule("(исключение)\\s+IllegalArgumentException", "g", "$1 о недопустимом аргументе"),
    Rule("\\bIllegalArgumentException\\b", "g", "исключение о недопустимом аргументе"),
    Rule("\\bTDD\\b", "g", "ти ди ди"),
]

QWEN_ACCENT_RULES = [
    Rule("\\bYouTube Video Factory\\b", "g", "Ютуб Видео ФЭктори"),
    Rule("с LeetCode\\b", "g", "с Литкода"),
    Rule("для YouTube\\b", "g", "для Ютуба"),
    Rule("на YouTube\\b", "g", "на Ютубе"),
    Rule("\\bTwo Sum\\b", "g", "ту сам"),
    Rule("\\btwoSum\\b", "g", "ту сам"),
    Rule("Best Time to Buy and Sell Stock", "g", "Бэст Тайм ту Бай энд Сэлл Сток"),
    Rule("Remove Duplicates from Sorted Array", "g", "Римув Дюпликэйтс фром Сортид Эррэй"),
    Rule("String to Integer \\(atoi\\)", "g", "Стринг ту Интэджэр, эй-тоу-ай"),
    Rule("Maximum Depth of Binary Tree", "g", "Максимум Дэпс ов Байнари Три"),
    Rule("Regular Expression Matching", "g", "Рэгьюлар Экспрэшн Мэтчинг"),
    Rule("Merge Two Sorted Lists", "g", "Мёрдж Ту Сортид Листс"),
    Rule("Reverse Linked List", "g", "Ривёрс Линкт Лист"),
    Rule("\\bLinked List Cycle\\b", "g", "ЛИнкед Лист САйкл"),
    Rule("Search Insert Position", "g", "Сёрч Инсёрт Позишн"),
    Rule("Invert Binary Tree", "g", "Инвёрт Байнари Три"),
    Rule("Max Consecutive Ones", "g", "Макс Консекьютив Уанс"),
    Rule("Majority Element", "g", "Маджорити Элемент"),
    Rule("Contains Duplicate", "g", "Контэйнс Дюпликэйт"),
    Rule("Longest Substring Without Repeating Characters", "g", "ЛОнгэст САбстринг УизАут РипИтинг КЭрэктэрс"),
    Rule("Median of Two Sorted Arrays", "g", "МИдиан ов Ту Сортид ЭррЭйс"),
    Rule("Longest Palindromic Substring", "g", "ЛОнгэст ПалиндрОмик САбстринг"),
    Rule("Add Two Numbers", "g", "Эдд Ту НАмбэрс"),
    Rule("Zigzag Conversion", "g", "Зигзаг КонвЁршн"),
    Rule("Valid Parentheses", "g", "Вэлид Пэрэнтэсис"),
    Rule("Palindrome Number", "g", "Палиндроум Намбэр"),
    Rule("Reverse Integer", "g", "Ривёрс Интэджэр"),
    Rule("Binary Search", "g", "Байнари Сёч"),
    Rule("Move Zeroes", "g", "Мув зИроус"),
    Rule("Single Number", "g", "Сингл Намбэр"),
    Rule("Valid Palindrome", "g", "Вэлид Палиндроум"),
    Rule("\\bIsland Perimeter\\b", "g", "Айланд ПерИметер"),
    Rule("\\bislandPerimeter\\b", "g", "айланд перИметер"),
    Rule("\\bEasy\\b", "g", "Изи"),
    Rule("\\bMedium\\b", "g", "Медиум"),
    Rule("\\bHard\\b", "g", "Хард"),
    Rule("\\bSolution\\b", "g", "солЮшн"),
    Rule("\\bLeetCode\\b", "g", "Литкод"),
    Rule("\\.env\\.example\\b", "g", "точка энв пример"),
    Rule("\\.env\\b", "g", "точка энв"),
    Rule("\\.gitignore\\b", "g", "гит игнор"),
    Rule("\\byoutube-auth\\b", "g", "ютуб авторизация"),
    Rule("\\byoutube-upload\\b", "g", "ютуб загрузка"),
    Rule("\\bdry-run\\b", "g", "дри ран"),
    Rule("\\bclient id\\b", "g", "клиент айди"),
    Rule("\\bclient secret\\b", "g", "клиент сикрет"),
    Rule("refresh-токен", "g", "рефреш токен"),
    Rule("\\bOAuth-клиент\\b", "g", "клиент для авторизации"),
    Rule("\\bH\\.264\\b", "g", "аш двести шестьдесят четыре"),
    Rule("\\bAAC\\b", "g", "эй эй си"),
    Rule("\\bBUILD FAILURE\\b", "g", "билд фэйлур"),
    Rule("\\bBUILD SUCCESS\\b", "g", "билд саксес"),
    Rule("\\bheadless\\b", "g", "хэдлесс"),
    Rule("\\bStudio\\b", "g", "Студио"),
    Rule("\\bAndrei\\b", "g", "АндрЕй"),
    Rule("\\batSegment\\b", "g", "эт сэгмэнт"),
    Rule("\\bJava\\b", "g", "Джава"),
    Rule("\\bPython\\b", "g", "Пайтон"),
    Rule("\\bJetBrains Mono\\b", "g", "ДжетБрэйнс Моно"),
    Rule("\\bInter\\b", "g", "Интэр"),
    Rule("\\bStress\\b", "g", "стресс"),
    Rule("\\bprompt\\b", "g", "промпт"),
    Rule("\\bCrossfade\\b", "g", "кроссфэйд"),
    Rule("\\bafter\\b", "g", "афтэр"),
    Rule("\\bfetch\\b", "g", "фэтч"),
    Rule("\\bgenerate\\b", "g", "дженерэйт"),
    Rule("\\bvalidate\\b", "g", "валидейт"),
    Rule("\\bvoice\\b", "g", "войс"),
    Rule("\\btimeline\\b", "g", "таймлайн"),
    Rule("\\bpublish\\b", "g", "паблиш"),
    Rule("\\brender\\b", "g", "рэндер"),
    Rule("\\bbuild\\b", "g", "билд"),
    Rule("\\bvariant\\b", "g", "вариант"),
    Rule("\\bapply\\b", "g", "эпплай"),
    Rule("\\bgit\\b", "g", "гит"),
    Rule("\\bOpenCode\\b", "g", "ОпенКод"),
    Rule("\\bRemotion\\b", "g", "Ремоушен"),
    Rule("\\bQwen3-TTS\\b", "g", "Куэн три ти ти эс"),
    Rule("\\bQwen\\b", "g", "Куэн"),
    Rule("\\bfaster-whisper\\b", "g", "фастэр виспер"),
    Rule("\\bWhisper\\b", "g", "ВИспер"),
    Rule("\\bMaven\\b", "g", "Мэйвен"),
    Rule("\\bJUnit\\b", "g", "джей юнит"),
    Rule("\\bffmpeg\\b", "g", "эфэфэмпэг"),
    Rule("\\bYouTube\\b", "g", "Ютуб"),
    Rule("\\bRED\\b", "g", "рэд"),
    Rule("\\bGREEN\\b", "g", "грин"),
    Rule("\\btrue\\b", "gi", "тру"),
    Rule("\\bfalse\\b", "gi", "фолс"),
    Rule("\\bLUFS\\b", "g", "луфс"),
    Rule("\\bTypeScript\\b", "g", "ТайпскрИпт"),
    Rule("\\bReact\\b", "g", "Реакт"),
    Rule("\\bZod\\b", "g", "Зод"),
    Rule("\\bShiki\\b", "g", "Шики"),
    Rule("\\bSilero\\b", "g", "СилЕро"),
    Rule("\\bedge-tts\\b", "g", "эдж ти ти эс"),
    Rule("\\bNode\\b", "g", "Нод"),
    Rule("\\bAPI\\b", "g", "эй пи ай"),
    Rule("\\bOAuth\\b", "g", "о-авторизация"),
    Rule("\\bGoogle Cloud\\b", "g", "Гугл клауд"),
    Rule("\\bGitHub\\b", "g", "ГитхАб"),
    Rule("\\bRTX\\b", "g", "эр ти икс"),
    Rule("\\bFull HD\\b", "g", "фул эйч ди"),
    Rule("\\bWAV\\b", "g", "вэйв"),
    Rule("\\bMP3\\b", "g", "эм пэ три"),
    Rule("\\bSRT\\b", "g", "эс эр ти"),
    Rule("\\bJSON\\b", "g", "джейсон"),
    Rule("\\bGPU\\b", "g", "гэ пэ у"),
    Rule("\\bCPU\\b", "g", "цэ пэ у"),
    Rule("(о неподдерживаемой операции)\\s+UnsupportedOperationException", "g", "$1"),
    Rule("\\bUnsupportedOperationException\\b", "g", "о неподдерживаемой операции"),
    Rule("(исключение)\\s+IllegalArgumentException", "g", "$1 о недопустимом аргументе"),
    Rule("\\bIllegalArgumentException\\b", "g", "исключение о недопустимом аргументе"),
    Rule("(?<![А-Яа-яЁё])тест", "g", "тэст"),
    Rule("(?<![А-Яа-яЁё])Тест", "g", "Тэст"),
    Rule("(?<![А-Яа-яЁё])([сС])тек(а|у|ом|е|и|ов|ам|ами|ах)?(?![А-Яа-яЁё])", "g", "$1тэк$2"),
    Rule("([хХ])эш\\s*-\\s*(таблиц)", "g", "$1эш$2"),
    Rule("\\b(?:HashMap|hashMap)\\b", "g", "хэш-мапа"),
    Rule("([хХ])эш\\s*-\\s*(мап)([а-яё]*)", "g", "$1эшмАп$3"),
    Rule("([сС])овп(а)(сть|л|ла|ло|ли|вш[а-яё]*|в)", "g", "$1овпА$3"),
    Rule("([сС])овпад(а)(ет|ют|ешь|ем|ете|ть|я|л|ла|ло|ли|вш[а-яё]*|в)", "g", "$1овпадА$3"),
    Rule("([сС])овпад(е)(ни[а-яё]*)", "g", "$1овпадЕ$3"),
    Rule("(?<![А-Яа-яЁё])([сС])вязн([а-яё]*)(?![А-Яа-яЁё])", "g", "$1вЯзн$2"),
    Rule("([сС]ортир)у", "g", "$1У"),
    Rule("(?<![А-Яа-яЁё])все\\s+([пП])одстроки(?![А-Яа-яЁё])", "g", "все $1одстрОки"),
    Rule("(?<![А-Яа-яЁё])([вВ])се\\s+нули(?![А-Яа-яЁё])", "g", "$1сЕ нули"),
    Rule("(?<![А-Яа-яЁё])([вВ])се(?![А-Яа-яЁё])", "g", "$1сЕ"),
    Rule("(?<![А-Яа-яЁё])о(?=\\s+от(?![А-Яа-яЁё]))", "g", "О"),
    Rule("(?<![А-Яа-яЁё])([бБ])улев(о|а|ы|у|ым|ой)?(?![А-Яа-яЁё])", "g", func=_repl_bulev),
    Rule("(?<![А-Яа-яЁё])([уУ])злу(?![А-Яа-яЁё])", "g", "$1злУ"),
    Rule("(?<![А-Яа-яЁё])([уУ])зла(?![А-Яа-яЁё])", "g", "$1злА"),
    Rule("(?<![А-Яа-яЁё])([уУ])зле(?![А-Яа-яЁё])", "g", "$1злЕ"),
    Rule("(?<![А-Яа-яЁё])([уУ])злом(?![А-Яа-яЁё])", "g", "$1злОм"),
    Rule("(?<![А-Яа-яЁё])([уУ])злы(?![А-Яа-яЁё])", "g", "$1злЫ"),
    Rule("(?<![А-Яа-яЁё])([уУ])злов(?![А-Яа-яЁё])", "g", "$1злОв"),
    Rule("(?<![А-Яа-яЁё])([уУ])злам(?![А-Яа-яЁё])", "g", "$1злАм"),
    Rule("(?<![А-Яа-яЁё])([уУ])злами(?![А-Яа-яЁё])", "g", "$1злАми"),
    Rule("(?<![А-Яа-яЁё])([уУ])злах(?![А-Яа-яЁё])", "g", "$1злАх"),
    Rule("([пП])одстрока(?![А-Яа-яЁё])", "g", "$1одстрокА"),
    Rule("([пП])одстроку(?![А-Яа-яЁё])", "g", "$1одстрокУ"),
    Rule("([пП])одстроке(?![А-Яа-яЁё])", "g", "$1одстрокЕ"),
    Rule("([пП])одстрокой(?![А-Яа-яЁё])", "g", "$1одстрокОй"),
    Rule("([пП])одстроки(?![А-Яа-яЁё])", "g", "$1одстрокИ"),
    Rule("([пП])одстрок(?![А-Яа-яЁё])", "g", "$1одстрОк"),
    Rule("(?<![А-Яа-яЁё])([нН])уле(?![А-Яа-яЁё])", "g", "$1улЕ"),
    Rule("(?<![А-Яа-яЁё])([нН])улю(?![А-Яа-яЁё])", "g", "$1улЮ"),
    Rule("(?<![А-Яа-яЁё])([нН])уля(?![А-Яа-яЁё])", "g", "$1улЯ"),
    Rule("(?<![А-Яа-яЁё])([нН])ули(?![А-Яа-яЁё])", "g", "$1улИ"),
    Rule("(?<![А-Яа-яЁё])([нН])улей(?![А-Яа-яЁё])", "g", "$1улЕй"),
    Rule("(?<![А-Яа-яЁё])([нН])улям(?![А-Яа-яЁё])", "g", "$1улЯм"),
    Rule("(?<![А-Яа-яЁё])([нН])улями(?![А-Яа-яЁё])", "g", "$1улЯми"),
    Rule("(?<![А-Яа-яЁё])([нН])улях(?![А-Яа-яЁё])", "g", "$1улЯх"),
    Rule("(?<![А-Яа-яЁё])([сС])\\s+головы(?![А-Яа-яЁё])", "g", "$1 головЫ"),
    Rule("(?<![А-Яа-яЁё])([гГ])оловы(?![А-Яа-яЁё])", "g", func=_repl_golovy),
    Rule("(?<![А-Яа-яЁё])([гГ])олову(?![А-Яа-яЁё])", "g", func=_repl_golovu),
    Rule("(?<![А-Яа-яЁё])([гГ])ол(о)в(?![А-Яа-яЁё])", "g", "$1олОв"),
    Rule("(?<![А-Яа-яЁё])обработали(?![А-Яа-яЁё])", "gi", func=_repl_obrabotali),
    Rule("(?<![А-Яа-яЁё])([А-Яа-яЁё]+)(\\s+)([вВ])ысоты(?![А-Яа-яЁё])", "g", func=_repl_vysoty_prev),
    Rule("(?<![А-Яа-яЁё])высоты(?![А-Яа-яЁё])", "g", func=_repl_vysoty),
    Rule("(?<![А-Яа-яЁё])высота(?![А-Яа-яЁё])", "gi", func=_repl_vysota),
    Rule("(?<![А-Яа-яЁё])высоте(?![А-Яа-яЁё])", "gi", func=_repl_vysote),
    Rule("(?<![А-Яа-яЁё])высоту(?![А-Яа-яЁё])", "gi", func=_repl_vysotu),
    Rule("(?<![А-Яа-яЁё])высотой(?![А-Яа-яЁё])", "gi", func=_repl_vysotoy),
    Rule("(?<![А-Яа-яЁё])высотами(?![А-Яа-яЁё])", "gi", func=_repl_vysotami),
    Rule("(?<![А-Яа-яЁё])высотах(?![А-Яа-яЁё])", "gi", func=_repl_vysotakh),
    Rule("\\bsweepline\\b", "gi", func=_repl_sweepline),
    Rule("\\bTDD\\b", "g", "ти ди ди"),
]

def rules_for_engine(engine: str) -> list[Rule]:
    return COMMON_RULES if engine == "silero" else QWEN_ACCENT_RULES


def export_rules() -> dict[str, list[dict[str, Any]]]:
    return {
        "common": [r.display() for r in COMMON_RULES],
        "qwen": [r.display() for r in QWEN_ACCENT_RULES],
    }
